import torch
import torch.nn as nn
from torch.autograd import Function

torch.set_default_dtype(torch.float64)

import hashlib
from copy import deepcopy
import scipy.io as spio
import time
import copy
from pypower import idx_gen, idx_bus, idx_brch
from pypower.makeYbus import makeYbus
from pypower.makeB import makeB
import os

# DEVICE = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")

import numpy as np


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {"false", "f", "0", "no", "n"}:
        return False
    elif value.lower() in {"true", "t", "1", "yes", "y"}:
        return True
    raise ValueError("{value} is not a valid boolean value")


def my_hash(string):
    return hashlib.sha1(bytes(string, "utf-8")).hexdigest()


###################################################################
# ACOPF
###################################################################


def extract_power_grid_info_from_mat(mat_data):
    mat_data_clone = deepcopy(mat_data)
    # bus id start from 0
    mat_data_clone["bus"][:, 0] = mat_data["bus"][:, 0] - 1

    mat_data_clone["branch"][:, 0] = mat_data["branch"][:, 0] - 1
    mat_data_clone["branch"][:, 1] = mat_data["branch"][:, 1] - 1

    mat_data_clone["gen"][:, 0] = mat_data["gen"][:, 0] - 1

    return mat_data_clone


class ACOPFProblem:
    """
    minimize_{p_g, q_g, vmag, vang} p_g^T A p_g + b p_g + c
    s.t.                  p_g min   <= p_g  <= p_g max
                          q_g min   <= q_g  <= q_g max
                          vmag min  <= vmag <= vmag max
                          vang_slack = \theta_slack   # voltage angle
                          (p_g - p_d) + (q_g - q_d)i = diag(vmag e^{i*vang}) conj(Y) (vmag e^{-i*vang})
    """

    def __init__(self, filename, nbus, test_frac=0.2):
        data = spio.loadmat(filename)
        import pickle

        # data = pickle.load(open(filename, 'rb'))
        # self.nbus = int(filename.split('_')[-1][4:-4])
        self.nbus = nbus
        """
        CONTINGENCY SETTING
        """
        ## Define useful power network quantities and indices
        self.ppc = extract_power_grid_info_from_mat(data)
        ppc = self.ppc
        self.genbase = ppc["gen"][:, idx_gen.MBASE]
        self.baseMVA = ppc["baseMVA"].item()
        # self.baseMVA = ppc['MVA_base'].item()

        self.slack = np.where(ppc["bus"][:, idx_bus.BUS_TYPE] == 3)[0]
        # self.pv: generator idx (start from 0)
        # self.pv = np.where(ppc['bus'][:, idx_bus.BUS_TYPE] == 2)[0]
        active_gen = ppc["gen"][:, idx_gen.GEN_BUS].astype(np.int32)
        # self.pv keeps all active pv nodes, but excludes the ref node

        self.pv = active_gen[active_gen != self.slack[0]]
        # self.spv: slack bus + pv bus
        self.spv = np.concatenate([self.slack, self.pv])
        self.spv.sort()
        # self.pq: power demand bus idx
        self.pq = np.setdiff1d(range(self.nbus), self.spv)
        # self.nonslack_idxes: power demand bus idx and power generation bus
        self.nonslack_idxes = np.sort(np.concatenate([self.pq, self.pv]))

        # indices within gens
        self.slack_ = np.array([np.where(x == self.spv)[0][0] for x in self.slack])
        self.pv_ = np.array([np.where(x == self.spv)[0][0] for x in self.pv])
        """
        in case57, slack bus is also the generator
        """
        # number of generator, slack, power demand bus
        self.ng = ppc["gen"].shape[0]
        self.nl = ppc["branch"].shape[0]
        self.nslack = len(self.slack)
        self.npv = len(self.pv)

        self.quad_costs = torch.tensor(
            ppc["gencost"][:, 4], dtype=torch.get_default_dtype()
        )
        self.lin_costs = torch.tensor(
            ppc["gencost"][:, 5], dtype=torch.get_default_dtype()
        )
        self.const_cost = ppc["gencost"][:, 6].sum()

        self.pmax = torch.tensor(
            ppc["gen"][:, idx_gen.PMAX] / self.genbase, dtype=torch.get_default_dtype()
        )
        self.pmin = torch.tensor(
            ppc["gen"][:, idx_gen.PMIN] / self.genbase, dtype=torch.get_default_dtype()
        )
        self.qmax = torch.tensor(
            ppc["gen"][:, idx_gen.QMAX] / self.genbase, dtype=torch.get_default_dtype()
        )
        self.qmin = torch.tensor(
            ppc["gen"][:, idx_gen.QMIN] / self.genbase, dtype=torch.get_default_dtype()
        )
        # Convert between generator-base pu and system-base pu for AC power flow equations.
        self.gen_to_base = torch.tensor(
            self.genbase / self.baseMVA, dtype=torch.get_default_dtype()
        )
        self.base_to_gen = torch.tensor(
            self.baseMVA / self.genbase, dtype=torch.get_default_dtype()
        )
        self.vmax = torch.tensor(
            ppc["bus"][:, idx_bus.VMAX], dtype=torch.get_default_dtype()
        )
        self.vmin = torch.tensor(
            ppc["bus"][:, idx_bus.VMIN], dtype=torch.get_default_dtype()
        )
        self.smax = (
            torch.tensor(
                ppc["branch"][:, idx_brch.RATE_A], dtype=torch.get_default_dtype()
            )
            / self.baseMVA
        )  # Convert MVA to per-unit value

        # the voltage angle of the slack bus
        self.smax = torch.where(self.smax == 0.0, float("inf"), self.smax)
        self.slackva = torch.tensor(
            [np.deg2rad(ppc["bus"][self.slack, idx_bus.VA])],
            dtype=torch.get_default_dtype(),
        ).squeeze(-1)

        ppc2 = deepcopy(ppc)
        # ppc2 = ext2int(ppc2)
        # ppc2['bus'][:, 0] -= 1
        # ppc2['branch'][:, [0, 1]] -= 1
        self.fbus = ppc2["branch"][:, idx_brch.F_BUS].astype(int)
        self.tbus = ppc2["branch"][:, idx_brch.T_BUS].astype(int)
        """
        Ybus is a matrix with size 57*57, all elements are complex number
        self.Ybusr = real part of Ybus
        self.Ybusi = imaginary part of Ybus
        """
        Ybus, Yf, Yt = makeYbus(self.baseMVA, ppc2["bus"], ppc2["branch"])
        Ybus, Yf, Yt = Ybus.todense(), Yf.todense(), Yt.todense()
        Bp, Bpp = makeB(self.baseMVA, ppc2["bus"], ppc2["branch"], alg=3)

        self.Bp = torch.tensor(Bp.todense(), dtype=torch.get_default_dtype())
        self.Bpp = torch.tensor(Bpp.todense(), dtype=torch.get_default_dtype())
        # Factorize B matrices
        pv = self.pv
        pq = self.pq

        pvpq = np.concatenate((pv, pq))
        Bp_reduced = self.Bp[pvpq][:, pvpq]
        Bpp_reduced = self.Bpp[pq][:, pq]
        self.Bp_LU, self.Bp_piv = torch.linalg.lu_factor(Bp_reduced)
        self.Bpp_LU, self.Bpp_piv = torch.linalg.lu_factor(Bpp_reduced)

        # case118 has 185 lines
        self.Ybusr = torch.tensor(np.real(Ybus), dtype=torch.get_default_dtype())
        self.Ybusi = torch.tensor(np.imag(Ybus), dtype=torch.get_default_dtype())

        self.Yrf = torch.tensor(np.real(Yf), dtype=torch.get_default_dtype())
        self.Yif = torch.tensor(np.imag(Yf), dtype=torch.get_default_dtype())

        self.Yrt = torch.tensor(np.real(Yt), dtype=torch.get_default_dtype())
        self.Yit = torch.tensor(np.imag(Yt), dtype=torch.get_default_dtype())

        # TODO: Define optimization problem input and output variables
        # demand, gen, voltage are all complex numbers, some of them are input, the other are output
        demand = data["Dem"].T / self.baseMVA
        gen = data["Gen"].T / self.genbase
        voltage = data["Vol"].T
        # TODO: remove the infeasible samples
        X = np.concatenate([np.real(demand), np.imag(demand)], axis=1)
        Y = np.concatenate(
            [np.real(gen), np.imag(gen), np.abs(voltage), np.angle(voltage)], axis=1
        )
        feas_mask = ~np.isnan(Y).any(axis=1)
        # feas_mask = np.ones_like(feas_mask, dtype=bool)
        self._X = torch.tensor(X[feas_mask], dtype=torch.get_default_dtype())
        self._Y = torch.tensor(Y[feas_mask], dtype=torch.get_default_dtype())
        self._xdim = X.shape[1]
        self._ydim = Y.shape[1]
        self._num = feas_mask.sum()
        """
        for each bus, we have active power balance (one equation) and reactive power balance (one equation)
        so self._neq = 2 * self.nbus
        
        for each generator, we have Pg upper bound and lower bound (two equations) and Qg upper bound and lower bound (two equations): 4 * self.ng
        for each nbus, we have Vm upper bound and lower bound (two equations): 2 * self.nbus
        for each line, we have flow limits at from/to side (two equations): 2 * self.nl
        """
        self._neq = 2 * self.nbus
        self._nineq = 4 * self.ng + 2 * self.nbus + 2 * self.nl
        self._nknowns = self.nslack

        # indices of useful quantities in full solution
        """
        becase we set the sequence of all variables: 
        Y = np.concatenate([np.real(gen), np.imag(gen), np.abs(voltage), np.angle(voltage)], axis=1)
        0 -> self.ng : pg
        self.ng -> 2* self.ng  : qg
        2 * self.ng -> 2 * self.ng + self.nbus : vm
        2 * self.ng + self.nbus ->  2 * self.ng + 2* self.nbus -1: v_angle
        """
        self.pg_start_yidx = 0
        self.qg_start_yidx = self.ng
        self.vm_start_yidx = 2 * self.ng
        self.va_start_yidx = 2 * self.ng + self.nbus

        ## Keep parameters indicating how data was generated
        self.EPS_INTERIOR = data["EPS_INTERIOR"][0][0]
        self.CorrCoeff = data["CorrCoeff"][0][0]
        self.MaxChangeLoad = data["MaxChangeLoad"][0][0]
        self.Obj = data["Obj"][0]
        self.Time = data["Time"][0]

        ## Define train/test split
        self._test_frac = test_frac

        ## Define variables and indices for "partial completion" neural network

        # pg (non-slack) and |v|_g (including slack)
        """
        self.pv_, self.spv, self.slack are all the list, 
        self.pg_start_yidx, self.vm_start_yidx, self.va_start_yidx are all the offset.
        """
        # TODO: why there has no slack bus power generation
        # TODO: generator pg,6;
        #  generator and slack Vm, 7;
        #  slack Va, 1;
        #  Total, 14;
        self._partial_vars = np.concatenate(
            [
                self.pg_start_yidx + self.pv_,
                self.vm_start_yidx + self.spv,
                self.va_start_yidx + self.slack,
            ]
        )

        self._other_vars = np.setdiff1d(np.arange(self.ydim), self._partial_vars)
        self._partial_unknown_vars = np.concatenate(
            [self.pg_start_yidx + self.pv_, self.vm_start_yidx + self.spv]
        )

        # initial values for solver
        self.vm_init = ppc["bus"][:, idx_bus.VM]
        self.va_init = np.deg2rad(ppc["bus"][:, idx_bus.VA])
        self.pg_init = ppc["gen"][:, idx_gen.PG] / self.genbase
        self.qg_init = ppc["gen"][:, idx_gen.QG] / self.genbase

        # voltage angle at slack buses (known)
        self.slack_va = self.va_init[self.slack]

        # indices of useful quantities in partial solution
        self.pg_pv_zidx = np.arange(self.npv)
        self.vm_spv_zidx = np.arange(self.npv, 2 * self.npv + self.nslack)

        # useful indices for equality constraints
        self.pflow_start_eqidx = 0
        self.qflow_start_eqidx = self.nbus

        ### For Pytorch
        self._device = None

    def __str__(self):
        return "ACOPF-{}-{}-{}-{}-{}-{}".format(
            self.nbus,
            self.EPS_INTERIOR,
            self.CorrCoeff,
            self.MaxChangeLoad,
            self.valid_frac,
            self.test_frac,
        )

    @property
    def X(self):
        return self._X

    @property
    def Y(self):
        return self._Y

    @property
    def partial_vars(self):
        return self._partial_vars

    @property
    def other_vars(self):
        return self._other_vars

    @property
    def partial_unknown_vars(self):
        return self._partial_unknown_vars

    @property
    def xdim(self):
        return self._xdim

    @property
    def ydim(self):
        return self._ydim

    @property
    def num(self):
        return self._num

    @property
    def neq(self):
        return self._neq

    @property
    def nineq(self):
        return self._nineq

    @property
    def nknowns(self):
        return self._nknowns

    @property
    def test_frac(self):
        return self._test_frac

    @property
    def train_frac(self):
        return 1 - self.test_frac

    @property
    def trainX(self):
        return self.X[: int(self.num * self.train_frac)]

    @property
    def testX(self):
        return self.X[int(self.num * self.train_frac) :]

    @property
    def trainY(self):
        return self.Y[: int(self.num * self.train_frac)]

    @property
    def testY(self):
        return self.Y[int(self.num * self.train_frac) :]

    @property
    def device(self):
        return self._device

    def get_yvars(self, Y):
        # Y = Y.clone()
        pg = Y[:, : self.ng]
        qg = Y[:, self.ng : 2 * self.ng]
        vm = Y[:, -2 * self.nbus : -self.nbus]
        va = Y[:, -self.nbus :]
        return pg, qg, vm, va

    def obj_fn(self, Y):
        pg, _, _, _ = self.get_yvars(Y)
        pg_mw = pg * torch.tensor(self.genbase).to(self.device)
        cost = (
            (self.quad_costs * pg_mw**2).sum(dim=1)
            + (self.lin_costs * pg_mw).sum(dim=1)
            + self.const_cost
        )
        return cost / (self.genbase.mean() ** 2)

    def eq_resid(self, X, Y):
        """
        return power balance residual of slack and generator buses
        """
        pg, qg, vm, va = self.get_yvars(Y)
        gen_to_base = self.gen_to_base
        # AC network equations are in system base pu; pg/qg decision vars are in generator-base pu.
        pg_base = pg * gen_to_base.unsqueeze(0)
        qg_base = qg * gen_to_base.unsqueeze(0)

        vr = vm * torch.cos(va)
        vi = vm * torch.sin(va)

        ## power balance equations
        """
        (Ybus v)^T = v^T Ybus^T, since Ybus is an symmetric matrix, we have  v^T Ybus, 
        Do not forget the size of vr is batch * nbus. 
        """
        tmp1 = vr @ self.Ybusr - vi @ self.Ybusi
        tmp2 = -vr @ self.Ybusi - vi @ self.Ybusr

        """
        we have notice that we give all the buses a attribute, but only generator needs Pg and Qg, 
        so other buses Pg=0 and Qg=0
        usually, pg.shape[0] is equal to qg.shape[0], they all represent the batch_size
        """

        # real power
        pg_expand = torch.zeros(pg.shape[0], self.nbus, device=self.device)
        pg_expand[:, self.spv] = pg_base
        # here "*" means dot product, vr * tmp1: (batch*nbus) dot prod (batch*nbus)
        real_resid = (pg_expand - X[:, : self.nbus]) - (vr * tmp1 - vi * tmp2)

        # reactive power
        qg_expand = torch.zeros(qg.shape[0], self.nbus, device=self.device)
        qg_expand[:, self.spv] = qg_base
        react_resid = (qg_expand - X[:, self.nbus :]) - (vr * tmp2 + vi * tmp1)

        ## all residuals
        resids = torch.cat([real_resid, react_resid], dim=1)

        return resids

    def solve_qg_from_resid(self, X, Y):
        base_to_gen = self.base_to_gen
        qg_base = -self.eq_resid(X, Y)[:, self.qflow_start_eqidx + self.spv]
        return qg_base * base_to_gen.unsqueeze(0)

    def solve_slack_pg_from_resid(self, X, Y):
        base_to_gen = self.base_to_gen
        pg_base = -self.eq_resid(X, Y)[:, self.pflow_start_eqidx + self.slack]
        return pg_base * base_to_gen[self.slack_].unsqueeze(0)

    def ineq_resid(self, X, Y):
        pg, qg, vm, va = self.get_yvars(Y)
        resid_sf, resid_st = self.ineq_resid_with_line_capacity(Y)
        resids = torch.cat(
            [
                pg - self.pmax,
                self.pmin - pg,
                qg - self.qmax,
                self.qmin - qg,
                vm - self.vmax,
                self.vmin - vm,
                resid_sf,
                resid_st,
            ],
            dim=1,
        )
        return resids

    def ineq_dist(self, X, Y):
        """
        ineq_dist very similar to ReLU function
        """
        resids = self.ineq_resid(X, Y)
        return torch.clamp(resids, 0)

    def eq_grad(self, X, Y):
        eq_jac = self.eq_jac(Y)
        eq_resid = self.eq_resid(X, Y)
        return 2 * eq_jac.transpose(1, 2).bmm(eq_resid.unsqueeze(-1)).squeeze(-1)

    def ineq_grad(self, X, Y):
        ineq_jac = self.ineq_jac(Y)
        ineq_dist = self.ineq_dist(X, Y)
        ineq_grad = 2 * ineq_jac.transpose(1, 2).bmm(ineq_dist.unsqueeze(-1)).squeeze(
            -1
        )
        return ineq_grad

    def ineq_partial_grad(self, X, Y):
        eq_jac = self.eq_jac(Y)
        # print('torch.linalg.cond(eq_jac[:, :, self.other_vars].clone().detach())', torch.linalg.cond(eq_jac[:, :, self.other_vars].clone().detach()))
        # import pickle
        # with open("case_{}_ineq_jac_part.jac".format(self.nbus), 'wb') as f:
        #     pickle.dump(eq_jac[:, :, self.other_vars], f)
        # raise RuntimeError
        # self.GRAD_MATRIX_INFO('-torch.inverse(eq_jac[:, :, self.other_vars])', torch.inverse(eq_jac[:, :, self.other_vars]))

        dynz_dz = -torch.inverse(eq_jac[:, :, self.other_vars]).bmm(
            eq_jac[:, :, self.partial_vars]
        )

        # self.GRAD_MATRIX_INFO('dynz_dz', dynz_dz)
        # low_rank_approximation(newton_jac_inv, k=approx_k)
        # print('torch.max(dynz_dz), torch.min(dynz_dz)', torch.max(dynz_dz.clone().detach()), torch.min(dynz_dz.clone().detach()))
        direct_grad = self.ineq_grad(X, Y)
        # self.GRAD_MATRIX_INFO('direct_grad', direct_grad)

        indirect_partial_grad = (
            dynz_dz.transpose(1, 2)
            .bmm(direct_grad[:, self.other_vars].unsqueeze(-1))
            .squeeze(-1)
        )

        # self.GRAD_MATRIX_INFO('indirect_partial_grad', indirect_partial_grad)

        full_partial_grad = indirect_partial_grad + direct_grad[:, self.partial_vars]
        # self.GRAD_MATRIX_INFO('full_partial_grad', full_partial_grad)

        full_grad = torch.zeros(X.shape[0], self.ydim, device=self.device)
        full_grad[:, self.partial_vars] = full_partial_grad
        # somthing wrong here, dynz_dz @ full_partial_grad will have a big number, but their values are normal.
        full_grad[:, self.other_vars] = dynz_dz.bmm(
            full_partial_grad.unsqueeze(-1)
        ).squeeze(-1)
        # self.GRAD_MATRIX_INFO('full_grad[:, self.other_vars]', full_grad[:, self.other_vars])
        # self.GRAD_MATRIX_INFO('full_grad', full_grad)
        full_grad = self.grad_clip_correction(full_grad, clip_threshold=5000.0 * 10.0)
        return full_grad

    def eq_jac(self, Y):
        gen_to_base = self.gen_to_base
        _, __, vm, va = self.get_yvars(Y)
        """
        >>> a = tensor([[-0.9863,  0.2610],
                        [-0.9273, -1.4446]])
        >>> b = torch.diag_embed(a)
        >>> b = tensor([
                            [[-0.9863,  0.0000],
                             [ 0.0000,  0.2610]],
                             
                            [[-0.9273,  0.0000],
                             [ 0.0000, -1.4446]]
                        ])
        we can see that torch.diag_embed is a batched version of the diagonalization

        """

        # helper functions
        """
        mdiag(v1, v2): Creates a diagonal matrix product from v1 and v2.
        Ydiagv(Y, v): Multiplies matrix Y with the diagonal matrix formed by vector v.
        dtm(v, M): Multiplies the diagonal matrix formed by vector v with matrix M.
        """
        mdiag = lambda v1, v2: torch.diag_embed(v1).bmm(torch.diag_embed(v2))
        # get the batched version of Ybus, then multiply with diagonalization of v
        Ydiagv = (
            lambda Y, v: Y.unsqueeze(0)
            .expand(v.shape[0], *Y.shape)
            .bmm(torch.diag_embed(v))
        )
        dtm = lambda v, M: torch.diag_embed(v).bmm(M)

        # helper quantities
        cosva = torch.cos(va)
        sinva = torch.sin(va)
        """
        vr = vm * torch.cos(va)
        vi = vm * torch.sin(va)
        This is a dot product between two vectors, so the order does not matter. The final jac result is a matrix.

        # 例如, z= x.dot(y)

        """
        vr = vm * torch.cos(va)
        vi = vm * torch.sin(va)
        Yr = self.Ybusr
        Yi = self.Ybusi
        YrvrYivi = vr @ Yr - vi @ Yi
        YivrYrvi = vr @ Yi + vi @ Yr

        # real power equations
        # \partial real / \partial pg
        dreal_dpg = torch.zeros(self.nbus, self.ng, device=self.device)
# The derivative of generator nodes with respect to generation is 1, while other nodes have a derivative of 0)

        dreal_dpg[self.spv, :] = torch.diag(gen_to_base)
        """
        (f*g)' = f'*g + f*g'
        real = -(diag(vm * cosva) @ (Wr @ vr-Wi @ vi)-(diag(vm * sinva) @ (Wi @ vr + Wr @ vi); 
        vr = vm * cosva; vi = vm * sinva
        dreal_dvm = -(diag(cosva) @ (Wr @ vr-Wi @ vi)+diag(vr) @ (Wr @ cosva + Wi @ sinva))-(diag(sinva) @ (Wi @ vr + Wr @ vi)+diag(vi) @ (Wi @ cosva + Wr @ sinva))
        cosva: batch * nbus * nbus
        YrvrYivi: batch * nbus * nbus
        # dtm(Yr, cosva)

        """
        dreal_dvm = (
            -mdiag(cosva, YrvrYivi)
            - dtm(vr, Ydiagv(Yr, cosva) - Ydiagv(Yi, sinva))
            - mdiag(sinva, YivrYrvi)
            - dtm(vi, Ydiagv(Yi, cosva) + Ydiagv(Yr, sinva))
        )
        dreal_dva = (
            -mdiag(-vi, YrvrYivi)
            - dtm(vr, Ydiagv(Yr, -vi) - Ydiagv(Yi, vr))
            - mdiag(vr, YivrYrvi)
            - dtm(vi, Ydiagv(Yi, -vi) + Ydiagv(Yr, vr))
        )

        # reactive power equations
        dreact_dqg = torch.zeros(self.nbus, self.ng, device=self.device)
        # NOTE, here self.spv == self.ng, they are equal in this power case.
        dreact_dqg[self.spv, :] = torch.diag(gen_to_base)

        dreact_dvm = (
            mdiag(cosva, YivrYrvi)
            + dtm(vr, Ydiagv(Yi, cosva) + Ydiagv(Yr, sinva))
            - mdiag(sinva, YrvrYivi)
            - dtm(vi, Ydiagv(Yr, cosva) - Ydiagv(Yi, sinva))
        )
        dreact_dva = (
            mdiag(-vi, YivrYrvi)
            + dtm(vr, Ydiagv(Yi, -vi) + Ydiagv(Yr, vr))
            - mdiag(vr, YrvrYivi)
            - dtm(vi, Ydiagv(Yr, -vi) - Ydiagv(Yi, vr))
        )

        """
        jacobian: [
                    [dreal_dpg, 0, dreal_dvm, dreal_dva],
                    [0, dreact_dqg, dreact_dvm, dreact_dva] 
                  ]
        variables: [pg, qg, vm, va]^T
        """

        jac = torch.cat(
            [
                torch.cat(
                    [
                        dreal_dpg.unsqueeze(0).expand(vr.shape[0], *dreal_dpg.shape),
                        torch.zeros(
                            vr.shape[0], self.nbus, self.ng, device=self.device
                        ),
                        dreal_dvm,
                        dreal_dva,
                    ],
                    dim=2,
                ),
                torch.cat(
                    [
                        torch.zeros(
                            vr.shape[0], self.nbus, self.ng, device=self.device
                        ),
                        dreact_dqg.unsqueeze(0).expand(vr.shape[0], *dreact_dqg.shape),
                        dreact_dvm,
                        dreact_dva,
                    ],
                    dim=2,
                ),
            ],
            dim=1,
        )

        return jac

    def eq_jac_reduced(self, y_single):
        """
        Single-sample NR simplified Jacobian (without reusing eq_jac, directly derived).
        Row order: [P@pv, P@pq, Q@pq]
        Column order: [Vm@pq, Va@pv, Va@pq]
        y_single: (ydim,) = [pg, qg, vm, va]
        Returns: Tensor[(len(pv)+len(pq)+len(pq), len(pq)+len(pv)+len(pq))]
        """
        assert (
            y_single.dim() == 1 and y_single.numel() == self.ydim
        ), "y_single should be a 1D (ydim,) vector"
        device = self.device

        # Extract vm, va (pg, qg are not needed) (Extract vm, va - pg and qg are not needed)
        vm = y_single[self.vm_start_yidx : self.vm_start_yidx + self.nbus]
        va = y_single[self.va_start_yidx : self.va_start_yidx + self.nbus]

        # Pre-computation (Pre-computation)
        cosva = torch.cos(va)
        sinva = torch.sin(va)
        vr = vm * cosva
        vi = vm * sinva

        Yr = self.Ybusr  # (n,n)
        Yi = self.Ybusi  # (n,n)

        # Helper functions (single-sample version) (Helper functions (single-sample version))
        def diag(v):  # diag(v)
            return torch.diag(v)

        def Ydiagv(Y, v):  # Y @ diag(v)
            return Y @ diag(v)

        def dtm(v, M):  # diag(v) @ M
            return diag(v) @ M

        # I = Y * V (rectangular form) (I = Y * V (rectangular form))
        Ir_bus = Yr @ vr - Yi @ vi  # (n,)
        Ii_bus = Yi @ vr + Yr @ vi  # (n,)

        # Injection power P, Q (for diagonal block formula) (Injection power P, Q (for diagonal block formula))
        P_bus = vr * Ir_bus + vi * Ii_bus
        Q_bus = vi * Ir_bus - vr * Ii_bus

        # Construct four blocks according to the derived formulas (consistent with existing eq_jac derivation, but not reusing it here) (Construct four blocks according to the derived formulas)
        YrvrYivi = vr @ Yr - vi @ Yi  # (n,)
        YivrYrvi = vr @ Yi + vi @ Yr  # (n,)

        # dP/dVm
        dreal_dvm = (
            -diag(cosva * YrvrYivi)
            - dtm(vr, Ydiagv(Yr, cosva) - Ydiagv(Yi, sinva))
            - diag(sinva * YivrYrvi)
            - dtm(vi, Ydiagv(Yi, cosva) + Ydiagv(Yr, sinva))
        )

        # dP/dVa
        dreal_dva = (
            -diag(-vi * YrvrYivi)
            - dtm(vr, Ydiagv(Yr, -vi) - Ydiagv(Yi, vr))
            - diag(vr * YivrYrvi)
            - dtm(vi, Ydiagv(Yi, -vi) + Ydiagv(Yr, vr))
        )

        # dQ/dVm
        dreact_dvm = (
            diag(cosva * YivrYrvi)
            + dtm(vr, Ydiagv(Yi, cosva) + Ydiagv(Yr, sinva))
            - diag(sinva * YrvrYivi)
            - dtm(vi, Ydiagv(Yr, cosva) - Ydiagv(Yi, sinva))
        )

        # dQ/dVa
        dreact_dva = (
            diag(-vi * YivrYrvi)
            + dtm(vr, Ydiagv(Yi, -vi) + Ydiagv(Yr, vr))
            - diag(vr * YrvrYivi)
            - dtm(vi, Ydiagv(Yr, -vi) - Ydiagv(Yi, vr))
        )

        # Only keep rows and columns required for NR (Only keep rows and columns required for NR)
        pv_idx = torch.tensor(self.pv, device=device, dtype=torch.long)
        pq_idx = torch.tensor(self.pq, device=device, dtype=torch.long)

        # Row: P@pv, P@pq
        rowP_idx = torch.cat([pv_idx, pq_idx], dim=0)
        # Row: Q@pq
        rowQ_idx = pq_idx

        # Column: Vm@pq, Va@pv, Va@pq
        colVm_idx = pq_idx
        colVa_pv_idx = pv_idx
        colVa_pq_idx = pq_idx

        # P row sub-block
        JP_Vm = dreal_dvm.index_select(0, rowP_idx).index_select(
            1, colVm_idx
        )  # (|pv|+|pq|, |pq|)
        JP_Va_pv = dreal_dva.index_select(0, rowP_idx).index_select(
            1, colVa_pv_idx
        )  # (|pv|+|pq|, |pv|)
        JP_Va_pq = dreal_dva.index_select(0, rowP_idx).index_select(
            1, colVa_pq_idx
        )  # (|pv|+|pq|, |pq|)

        # Q row sub-block
        JQ_Vm = dreact_dvm.index_select(0, rowQ_idx).index_select(
            1, colVm_idx
        )  # (|pq|, |pq|)
        JQ_Va_pv = dreact_dva.index_select(0, rowQ_idx).index_select(
            1, colVa_pv_idx
        )  # (|pq|, |pv|)
        JQ_Va_pq = dreact_dva.index_select(0, rowQ_idx).index_select(
            1, colVa_pq_idx
        )  # (|pq|, |pq|)

        # Concatenate columns: [Vm@pq, Va@pv, Va@pq]
        JP = torch.cat([JP_Vm, JP_Va_pv, JP_Va_pq], dim=1)
        JQ = torch.cat([JQ_Vm, JQ_Va_pv, JQ_Va_pq], dim=1)

        # Vertically concatenate P row and Q row
        J_reduced = torch.cat([JP, JQ], dim=0).contiguous()
        return J_reduced

    def eq_jac_reduced_batch(self, Y):
        """
        Batch version of simplified Jacobian, preferentially using torch.vmap for parallelism; if unavailable, falls back to per-sample stacking.
        Input: Y (B, ydim)
        Returns: (B, len(keep_constr), len(newton_guess_inds))
        """
        assert (
            Y.dim() == 2 and Y.size(1) == self.ydim
        ), "Y should be a 2D tensor of shape (B, ydim)"
        if hasattr(torch, "vmap"):
            return torch.vmap(lambda y: self.eq_jac_reduced(y))(Y)
        else:
            return torch.stack([self.eq_jac_reduced(y) for y in Y], dim=0)

    def ineq_jac(self, Y):
        """
        there are 6 equations:
        ineq1: pg-pg^max
        ineq2: pg^min-pg
        ineq3: qg-qg^max
        ineq4: qg^min-qg
        ineq5: |v|-v^max
        ineq6: v^min-|v|

        ineq7: (p^f)^2 + (q^f)^2 - Sf^2, input: vm, va, input size: nbus *2; output: Sf, St, output size:
        ineq8: (p^t)^2 + (q^t)^2 - St^2

        variables are pg,qg,vm,va
        d_ineq1

        """
        ineq_line_jac = self.ineq_jac_resid_with_line_capacity(Y)
        jac = torch.cat(
            [
                torch.cat(
                    [
                        torch.eye(self.ng, device=self.device),
                        torch.zeros(self.ng, self.ng, device=self.device),
                        torch.zeros(self.ng, self.nbus, device=self.device),
                        torch.zeros(self.ng, self.nbus, device=self.device),
                    ],
                    dim=1,
                ),
                torch.cat(
                    [
                        -torch.eye(self.ng, device=self.device),
                        torch.zeros(self.ng, self.ng, device=self.device),
                        torch.zeros(self.ng, self.nbus, device=self.device),
                        torch.zeros(self.ng, self.nbus, device=self.device),
                    ],
                    dim=1,
                ),
                torch.cat(
                    [
                        torch.zeros(self.ng, self.ng, device=self.device),
                        torch.eye(self.ng, device=self.device),
                        torch.zeros(self.ng, self.nbus, device=self.device),
                        torch.zeros(self.ng, self.nbus, device=self.device),
                    ],
                    dim=1,
                ),
                torch.cat(
                    [
                        torch.zeros(self.ng, self.ng, device=self.device),
                        -torch.eye(self.ng, device=self.device),
                        torch.zeros(self.ng, self.nbus, device=self.device),
                        torch.zeros(self.ng, self.nbus, device=self.device),
                    ],
                    dim=1,
                ),
                torch.cat(
                    [
                        torch.zeros(self.nbus, self.ng, device=self.device),
                        torch.zeros(self.nbus, self.ng, device=self.device),
                        torch.eye(self.nbus, device=self.device),
                        torch.zeros(self.nbus, self.nbus, device=self.device),
                    ],
                    dim=1,
                ),
                torch.cat(
                    [
                        torch.zeros(self.nbus, self.ng, device=self.device),
                        torch.zeros(self.nbus, self.ng, device=self.device),
                        -torch.eye(self.nbus, device=self.device),
                        torch.zeros(self.nbus, self.nbus, device=self.device),
                    ],
                    dim=1,
                ),
            ],
            dim=0,
        )
        jac = jac.unsqueeze(0).expand(Y.shape[0], *jac.shape)
        jac_all = torch.cat([jac, ineq_line_jac], dim=1)
        return jac_all
        # return jac.unsqueeze(0).expand(Y.shape[0], *jac.shape)

    def ineq_resid_with_line_capacity(self, Y):
        """
        Return the residual of the line flow limits.
        """
        _, _, vm, va = self.get_yvars(Y)
        # Calculate real and imaginary parts of voltage at all buses
        vr = vm * torch.cos(va)  # real part of voltage
        vi = vm * torch.sin(va)  # imaginary part of voltage
        # ======================== from line ==========================
        # Compute the real and imaginary parts of the power flow on the lines
        # S = V * conj(I), where I = Yf * V
        # Yrf: n_line * n_bus
        # vr: batch * n_bus
        # Ir_f: batch * n_line, (Yrf @ vr.T)^T  = vr @ Yrf.T
        Ir_f = vr @ self.Yrf.t() - vi @ self.Yif.t()  # real part of current
        Ii_f = vi @ self.Yrf.t() + vr @ self.Yif.t()  # imaginary part of current

        # Real and imaginary parts of complex power on the lines
        # P = Vr * Ir + Vi * Ii
        # Q = Vi * Ir - Vr * Ii
        # vr[:, self.fbus]: batch * n_line
        Pl_f = vr[:, self.fbus] * Ir_f + vi[:, self.fbus] * Ii_f
        Ql_f = vi[:, self.fbus] * Ir_f - vr[:, self.fbus] * Ii_f

        # Compute the squared apparent power flow on each line
        # |S|^2 = P^2 + Q^2
        Sf = Pl_f**2 + Ql_f**2
        # Check line flow limits
        Sf_limit = self.smax**2  # squared line limits for comparison
        resid_sf = Sf - Sf_limit  # residual for line flow constraint
        inf_limit_mask = torch.isinf(Sf_limit)
        if inf_limit_mask.any():
            # Keep unlimited lines always inactive with finite residuals.
            resid_sf[:, inf_limit_mask] = -1.0

        # ======================== to line ==========================
        # Compute the real and imaginary parts of the power flow on the lines
        # S = V * conj(I), where I = Yf * V
        # Yrf: n_line * n_bus
        # vr: batch * n_bus
        # Ir_f: batch * n_line, (Yrf @ vr.T)^T  = vr @ Yrf.T
        Ir_t = vr @ self.Yrt.t() - vi @ self.Yit.t()  # real part of current
        Ii_t = vi @ self.Yrt.t() + vr @ self.Yit.t()  # imaginary part of current

        # Real and imaginary parts of complex power on the lines
        # P = Vr * Ir + Vi * Ii
        # Q = Vi * Ir - Vr * Ii
        # vr[:, self.fbus]: batch * n_line
        Pl_t = vr[:, self.tbus] * Ir_t + vi[:, self.tbus] * Ii_t
        Ql_t = vi[:, self.tbus] * Ir_t - vr[:, self.tbus] * Ii_t

        # Compute the squared apparent power flow on each line
        # |S|^2 = P^2 + Q^2
        St = Pl_t**2 + Ql_t**2
        # Check line flow limits
        St_limit = self.smax**2  # squared line limits for comparison
        resid_st = St - St_limit  # residual for line flow constraint
        if inf_limit_mask.any():
            resid_st[:, inf_limit_mask] = -1.0

        return resid_sf, resid_st

    def ineq_jac_resid_with_line_capacity(self, Y):
        pg, qg, vm, va = self.get_yvars(Y)
        """
        mdiag(v1, v2): Creates a diagonal matrix product from v1 and v2.
        Ydiagv(Y, v): Multiplies matrix Y with the diagonal matrix formed by vector v.
        dtm(v, M): Multiplies the diagonal matrix formed by vector v with matrix M.
        """
        mdiag = lambda v1, v2: torch.diag_embed(v1).bmm(torch.diag_embed(v2))
        # get the batched version of Ybus, then multiply with diagonalization of v
        Ydiagv = (
            lambda Y, v: Y.unsqueeze(0)
            .expand(v.shape[0], *Y.shape)
            .bmm(torch.diag_embed(v))
        )
        dtm = lambda v, M: torch.diag_embed(v).bmm(M)

        # helper quantities
        cosva = torch.cos(va)
        sinva = torch.sin(va)

        cosva_f = cosva[:, self.fbus]
        sinva_f = sinva[:, self.fbus]

        cosva_t = cosva[:, self.tbus]
        sinva_t = sinva[:, self.tbus]
        """
        vr = vm * torch.cos(va)
        vi = vm * torch.sin(va)
        This is a dot product between two vectors, so the order does not matter. The final jac result is a matrix.)

        """
        vr = vm * torch.cos(va)
        vi = vm * torch.sin(va)

        Ir_f = vr @ self.Yrf.t() - vi @ self.Yif.t()  # real part of current
        Ii_f = vi @ self.Yrf.t() + vr @ self.Yif.t()  # imaginary part of current

        Ir_t = vr @ self.Yrt.t() - vi @ self.Yit.t()  # real part of current
        Ii_t = vi @ self.Yrt.t() + vr @ self.Yit.t()  # imaginary part of current

        vr_f = vr[:, self.fbus]
        vi_f = vi[:, self.fbus]

        vr_t = vr[:, self.tbus]
        vi_t = vi[:, self.tbus]

        FBUS = torch.zeros(self.nl, self.nbus, device=self.device)
        TBUS = torch.zeros(self.nl, self.nbus, device=self.device)

        # Set up FBUS matrix according to fbus to create mapping between nline from bus and bus (Set up FBUS matrix according to fbus to create mapping between nline from bus and bus)
        for i in range(self.nl):
            FBUS[i, self.fbus[i]] = 1
        for i in range(self.nl):
            TBUS[i, self.tbus[i]] = 1

        FBUS = FBUS.unsqueeze(0).expand(vr.shape[0], *FBUS.shape)
        TBUS = TBUS.unsqueeze(0).expand(vr.shape[0], *TBUS.shape)

        """
        (f*g)' = f'*g + f*g'
        Sf = [vr_f * ( Yrf @ vr-Yif @ vi)+ vi_f (Yif @ vr + Yrf @ vi)]^2 + [vi_f * ( Yrf @ vr-Yif @ vi)- vr_f (Yif @ vr + Yrf @ vi)]^2 
        dsf_dvm = ((Wr * vr-Wi * vi)+diag(vr)(Wr * cosva + Wi * sinva))-(diag(sinva)(Wi * vr + Wr * vi)+diag(vi)(Wi * cosva + Wr * sinva))
        cosva: batch * nbus * nbus
        YrvrYivi: batch * nbus * nbus
        # dtm(Yr, cosva)

        """
        dplf_dvm = (
            mdiag(cosva_f, Ir_f).bmm(FBUS)
            + dtm(vr_f, Ydiagv(self.Yrf, -sinva) - Ydiagv(self.Yif, cosva))
            + mdiag(sinva_f, Ii_f).bmm(FBUS)
            + dtm(vi_f, Ydiagv(self.Yrf, cosva) + Ydiagv(self.Yif, -sinva))
        )
        dplt_dvm = (
            mdiag(cosva_t, Ir_t).bmm(TBUS)
            - dtm(vr_t, Ydiagv(self.Yrt, -sinva) - Ydiagv(self.Yit, cosva))
            + mdiag(sinva_t, Ii_t).bmm(TBUS)
            - dtm(vi_t, Ydiagv(self.Yrt, cosva) + Ydiagv(self.Yit, -sinva))
        )

        dplf_dva = (
            mdiag(-vi_f, Ir_f).bmm(FBUS)
            + dtm(vr_f, Ydiagv(self.Yrf, -vi) - Ydiagv(self.Yif, vr))
            + mdiag(vr_f, Ii_f).bmm(FBUS)
            + dtm(vi_f, Ydiagv(self.Yrf, vr) + Ydiagv(self.Yif, -vi))
        )
        dplt_dva = (
            mdiag(-vi_t, Ir_t).bmm(TBUS)
            + dtm(vr_t, Ydiagv(self.Yrt, -vi) - Ydiagv(self.Yit, vr))
            + mdiag(vr_t, Ii_t).bmm(TBUS)
            + dtm(vi_t, Ydiagv(self.Yrt, vr) + Ydiagv(self.Yit, -vi))
        )

        dqlf_dvm = (
            mdiag(sinva_f, Ir_f).bmm(FBUS)
            + dtm(vi_f, Ydiagv(self.Yrf, -sinva) - Ydiagv(self.Yif, cosva))
            - mdiag(cosva_f, Ii_f).bmm(FBUS)
            - dtm(vr_f, Ydiagv(self.Yrf, cosva) + Ydiagv(self.Yif, -sinva))
        )
        dqlt_dvm = (
            mdiag(sinva_t, Ir_t).bmm(TBUS)
            + dtm(vi_t, Ydiagv(self.Yrt, -sinva) - Ydiagv(self.Yit, cosva))
            - mdiag(cosva_t, Ii_t).bmm(TBUS)
            - dtm(vr_t, Ydiagv(self.Yrt, cosva) + Ydiagv(self.Yit, -sinva))
        )

        dqlf_dva = (
            mdiag(vr_f, Ir_f).bmm(FBUS)
            + dtm(vi_f, Ydiagv(self.Yrf, -vi) - Ydiagv(self.Yif, vr))
            - mdiag(-vi_f, Ii_f).bmm(FBUS)
            - dtm(vr_f, Ydiagv(self.Yrf, vr) + Ydiagv(self.Yif, -vi))
        )
        dqlt_dva = (
            mdiag(vr_t, Ir_t).bmm(TBUS)
            + dtm(vi_t, Ydiagv(self.Yrt, -vi) - Ydiagv(self.Yit, vr))
            - mdiag(-vi_t, Ii_t).bmm(TBUS)
            - dtm(vr_t, Ydiagv(self.Yrt, vr) + Ydiagv(self.Yit, -vi))
        )

        dsf_dvm = 2 * dplf_dvm + 2 * dqlf_dvm
        dsf_dva = 2 * dplf_dva + 2 * dqlf_dva

        dst_dvm = 2 * dplt_dvm + 2 * dqlt_dvm
        dst_dva = 2 * dplt_dva + 2 * dqlt_dva
        finite_limit_mask = torch.isfinite(self.smax)
        if not finite_limit_mask.all():
            inf_mask = ~finite_limit_mask
            dsf_dvm[:, inf_mask, :] = 0.0
            dsf_dva[:, inf_mask, :] = 0.0
            dst_dvm[:, inf_mask, :] = 0.0
            dst_dva[:, inf_mask, :] = 0.0

        """
        jacobian: [
                    [dsf_dpg = 0, dsf_dqg = 0, dsf_dvm, dsf_dva],
                    [dst_dpg = 0, dst_dqg = 0, dst_dvm, dst_dva] 
                  ]
        variables: [pg, qg, vm, va]^T
        """

        jac = torch.cat(
            [
                torch.cat(
                    [
                        torch.zeros(vr.shape[0], self.nl, self.ng, device=self.device),
                        torch.zeros(vr.shape[0], self.nl, self.ng, device=self.device),
                        dsf_dvm,
                        dsf_dva,
                    ],
                    dim=2,
                ),
                torch.cat(
                    [
                        torch.zeros(vr.shape[0], self.nl, self.ng, device=self.device),
                        torch.zeros(vr.shape[0], self.nl, self.ng, device=self.device),
                        dst_dvm,
                        dst_dva,
                    ],
                    dim=2,
                ),
            ],
            dim=1,
        )

        return jac

    # Processes intermediate neural network output
    # the neural network output the value of all variables (we not use this function here)
    def process_output(self, X, out):
        out2 = nn.Sigmoid()(out[:, : -self.nbus + self.nslack])
        # scaling the pg, qg, vm.
        pg = (
            out2[:, : self.qg_start_yidx] * self.pmax
            + (1 - out2[:, : self.qg_start_yidx]) * self.pmin
        )

        qg = (
            out2[:, self.qg_start_yidx : self.vm_start_yidx] * self.qmax
            + (1 - out2[:, self.qg_start_yidx : self.vm_start_yidx]) * self.qmin
        )

        vm = (
            out2[:, self.vm_start_yidx :] * self.vmax
            + (1 - out2[:, self.vm_start_yidx :]) * self.vmin
        )

        va = torch.zeros(X.shape[0], self.nbus, device=self.device)
        va[:, self.nonslack_idxes] = out[:, self.va_start_yidx :]
        # the va of the slack bus has the default value
        va[:, self.slack] = (
            torch.tensor(self.slack_va, device=self.device)
            .unsqueeze(0)
            .expand(X.shape[0], self.nslack)
        )

        return torch.cat([pg, qg, vm, va], dim=1)

    # Solves for the full set of variables
    #
    def complete_partial(self, X, Z):
        Y_partial = torch.zeros(Z.shape, device=self.device)

        # Re-scale real powers
        Y_partial[:, self.pg_pv_zidx] = (
            Z[:, self.pg_pv_zidx] * self.pmax[self.pv_]
            + (1 - Z[:, self.pg_pv_zidx]) * self.pmin[self.pv_]
        )

        # Re-scale real parts of voltages
        # NOTE!: index is just index, it is not the bus id,
        # we have to use the index to extract the value of the output of the neural network
        Y_partial[:, self.vm_spv_zidx] = (
            Z[:, self.vm_spv_zidx] * self.vmax[self.spv]
            + (1 - Z[:, self.vm_spv_zidx]) * self.vmin[self.spv]
        )

        mode = os.environ.get("COMPLETE_PARTIAL_MODE", "unknown")

        if mode == "WARMUP":
            return Y_partial
        elif "PQ_NR" in mode:
            parts = mode.split("_")
            max_iters = int(parts[2])
            return PFFunction_PQ_NR_one_step(self, X, Y_partial, max_iters=max_iters)
        elif "PQ_MS" in mode:
            # print("PQ")
            # Split string by "_" (Split string by "_")
            parts = mode.split("_")
            guide_iter = int(parts[2])
            refine_iter = int(parts[3])
            # print("guide_iter, refine_iter",guide_iter, refine_iter)
            return PFFunction_PQ_multi_steps(
                self, X, Y_partial, guide_iters=guide_iter, refine_iters=refine_iter
            )
        elif "DeepLDE" in mode:
            parts = mode.split("_")
            max_iters = int(parts[1])
            return PFFunction(self, max_iters=max_iters)(
                X,
                Y_partial,
            )
        elif "DC3" in mode:
            # print("dc3")
            parts = mode.split("_")
            max_iters = int(parts[1])
            return PFFunction(self, max_iters=max_iters)(
                X,
                Y_partial,
            )
        else:
            raise RuntimeError(f"Unknown mode: {mode}")

    #
    def grad_clip_correction(self, Y_step, clip_threshold):
        # clip threshold
        # clip_threshold = 5000.

        # compute the grad norm for each sample
        grad_norms = torch.norm(Y_step, p=1, dim=1, keepdim=True)
        # the threshold is based on the size of grad vector
        clip_threshold = Y_step.shape[1] * 1.0
        # find the place we need scaling
        should_clip = grad_norms > clip_threshold

        # scaling factor
        scaling_factors = clip_threshold / (grad_norms + 1e-8)
        # z =  torch.where(condition, x, y), condition is a boolean Tensor,
        # if condition[i] is True, then z[i] = x[i], else z[i] = y[i]
        scaling_factors = torch.where(
            should_clip, scaling_factors, torch.tensor(1.0).to(Y_step.device)
        )
        # do scaling
        Y_step_clipped = Y_step * scaling_factors

        return Y_step_clipped


def PFFunction_PQ_NR_one_step(data, X, Z, tol=1e-5, bsz=200, max_iters=50):
    """
    Solves the power flow using a fast decoupled method (FDPF) with PyTorch.

    Args:
        Ybus (torch.Tensor): Complex bus admittance matrix (n x n).
        Sbus (torch.Tensor): Complex bus power injection vector (n x 1).
        V0 (torch.Tensor): Initial complex voltage vector (n x 1).
        Bp (torch.Tensor): FDPF matrix B' (n x n, real).
        Bpp (torch.Tensor): FDPF matrix B'' (n x n, real).
        ref (list): Indices of reference buses (1-based).
        pv (list): Indices of PV buses (1-based).
        pq (list): Indices of PQ buses (1-based).
        mpopt (dict): Options dictionary with keys:
            - 'pf.tol': Tolerance for convergence.
            - 'pf.fd.max_it': Maximum iterations.
            - 'verbose': Verbosity level.

    Returns:
        V (torch.Tensor): Final complex voltages.
        converged (bool): True if converged.
        i (int): Number of iterations.
    """
    # Here, data means the class itself
    # X: the pd and qd
    # Z: the pg of generators, the vm of generators and the slack bus
    """
    G+(D U R) = B, in case 57, slack bus is also a generator bus, BUT NOT in set G, so B = R+G+D

    In total, the remaining variables are: (Pg)_R, (Qg)_B\D, (Vm)_D, (Va)_B\R
    so (Pg)_G, (Vm)_B\D, (Va)_R are all known variables.
    """
    ## Step 1: Newton's method
    # ydim = len([pg, qg, vm, va])
    DEVICE = data.device
    Y = torch.zeros(X.shape[0], data.ydim, device=DEVICE)

    # known/estimated values (pg at pv buses, vm at all gens, va at slack bus)
    Y[:, data.pg_start_yidx + data.pv_] = Z[
        :, data.pg_pv_zidx
    ]  # pg at non-slack gens, (Pg)_G
    Y[:, data.vm_start_yidx + data.spv] = Z[
        :, data.vm_spv_zidx
    ]  # vm at gens, (Vm)_G = (Vm)_B\D

    Y[:, data.va_start_yidx + data.slack] = torch.tensor(
        data.slack_va, device=DEVICE
    )  # va at slack bus , (Va)_R

    # init guesses for remaining values
    Y[:, data.vm_start_yidx + data.pq] = torch.tensor(
        data.vm_init[data.pq], device=DEVICE
    )  # vm at load buses, (Vm)_D
    # (Va)_B/R = (Va)_G/R + (Va)_{B-slack-generator}
    Y[:, data.va_start_yidx + data.pv] = torch.tensor(
        data.va_init[data.pv], device=DEVICE
    )  # va at non-slack gens, (Va)_G/R
    Y[:, data.va_start_yidx + data.pq] = torch.tensor(
        data.va_init[data.pq], device=DEVICE
    )  # va at load buses, (Va)_{B-slack-generator}
    Y[:, data.qg_start_yidx : data.qg_start_yidx + data.ng] = (
        0  # qg at gens (not used in Newton upd)
    )
    Y[:, data.pg_start_yidx + data.slack_] = 0  # pg at slack (not used in Newton upd)
    #
    #  the size of keep_constr = len((Pg)_B\R))+ len((Pg)_D))+ len((Qg)_D))
    keep_constr = np.concatenate(
        [
            # real power at all buses except slack bus (pv+pq): (Pg)_B\R
            data.pflow_start_eqidx + data.pv,  # real power flow at non-slack gens
            data.pflow_start_eqidx + data.pq,  # real power flow at load buses
            # load bus: all buses except generator buses, 57-7 = 50, (Qg)_{B-G} = (Qg)_D
            data.qflow_start_eqidx + data.pq,
        ]
    )  # reactive power flow at load buses

    newton_guess_inds = np.concatenate(
        [
            data.vm_start_yidx + data.pq,  # vm at load buses, (Vm)_D
            # (Va)_B/R = (Va)_G/R + (Va)_D
            data.va_start_yidx + data.pv,  # va at non-slack gens, (Va)_G\R
            data.va_start_yidx + data.pq,
        ]
    )  # va at load buses, (Va)_D

    va_pvpq_inds = np.concatenate(
        [
            data.va_start_yidx + data.pv,  # va at non-slack gens, (Va)_G\R
            data.va_start_yidx + data.pq,
        ]
    )
    vm_pq_inds = data.vm_start_yidx + data.pq

    converged = torch.zeros(X.shape[0])
    YY = Y.clone()

    # Get reduced system indices
    pv = data.pv
    pq = data.pq

    pvpq = np.concatenate((pv, pq))

    # Precompute reduced B matrices
    # Bp_reduced = data.Bp[pvpq][:, pvpq]
    # Bpp_reduced = data.Bpp[pq][:, pq]
    #
    # # Factorize B matrices
    # Bp_LU, Bp_piv = torch.linalg.lu_factor(Bp_reduced)
    # Bpp_LU, Bpp_piv = torch.linalg.lu_factor(Bpp_reduced)
    Bp_LU, Bp_piv = data.Bp_LU, data.Bp_piv
    Bpp_LU, Bpp_piv = data.Bpp_LU, data.Bpp_piv

    for b in range(0, X.shape[0], bsz):
        X_b = X[b : b + bsz]
        Y_b = Y[b : b + bsz]
        with torch.no_grad():
            for i in range(max_iters):
                _, _, vm, va = data.get_yvars(Y_b)
                # Update P mismatch
                # mis_P = -data.eq_resid(X_b, Y_b)[:, 0:data.nbus] / vm
                mis_P = data.eq_resid(X_b, Y_b)[:, 0 : data.nbus].div_(vm).neg_()
                P = mis_P[:, pvpq]
                # Q = mis_P[:, pq]

                # --- P iteration: Update voltage angles ---
                dva = -torch.linalg.lu_solve(Bp_LU, Bp_piv, P.transpose(0, 1))
                Y_b[:, va_pvpq_inds] += dva.transpose(0, 1)

                # Update Q mismatch
                mis_Q = data.eq_resid(X_b, Y_b)[:, data.nbus :].div_(vm).neg_()
                # P = mis_Q[:, pvpq]
                Q = mis_Q[:, pq]

                # --- Q iteration: Update voltage magnitudes ---
                dvm = -torch.linalg.lu_solve(Bpp_LU, Bpp_piv, Q.transpose(0, 1))
                Y_b[:, vm_pq_inds] += dvm.transpose(0, 1)

                mis = data.eq_resid(X_b, Y_b)
                P = mis[:, pvpq]
                Q = mis[:, data.nbus + pq]

                normP = torch.norm(P, float("inf"), dim=1)
                normQ = torch.norm(Q, float("inf"), dim=1)

                if normP.max() < 100 * tol and normQ.max() < 100 * tol:
                    # print(f"FDPF converged in {i} iterations.")
                    # print('converged normP.max()', normP.max())
                    # print('converged normQ.max()', normQ.max())
                    break
        with torch.enable_grad():
            # start_event = torch.cuda.Event(enable_timing=True)
            # eq_resid_event = torch.cuda.Event(enable_timing=True)
            # eq_jac_event = torch.cuda.Event(enable_timing=True)
            # jac_inverse_event = torch.cuda.Event(enable_timing=True)
            # end_event = torch.cuda.Event(enable_timing=True)

            # start_event.record()

            gy = data.eq_resid(X_b, Y_b)[:, keep_constr]

            # eq_resid_event.record()

            jac = data.eq_jac(Y_b)[:, keep_constr, :]

            # eq_jac_event.record()
            # delta = torch.linalg.lstsq(jac[:, :, newton_guess_inds], gy).solution
            try:
                delta = torch.linalg.solve(jac[:, :, newton_guess_inds], gy)
            except RuntimeError as e:
                print(f"ERROR: {e}, use least square instead")
                delta = torch.linalg.lstsq(jac[:, :, newton_guess_inds], gy).solution
            # delta = torch.linalg.solve(jac[:, :, newton_guess_inds], gy)
            # delta = newton_jac_inv.bmm(gy.unsqueeze(-1)).squeeze(-1)

            # end_event.record()
            # torch.cuda.synchronize()

            # Newton update, step size is 1.0
            Y_b_temp = Y_b.clone()
            # Y_b[:, newton_guess_inds]: x_{k}
            Y_b_temp[:, newton_guess_inds] = Y_b[:, newton_guess_inds] - delta
            # Y_b = Y_b_temp

            # converged[b:b + bsz] = (delta.abs() < tol).all(dim=1)
            # Y[b:b + bsz] = Y_b_temp
            YY[b : b + bsz] = Y_b_temp

            # eq_resid_t = start_event.elapsed_time(eq_resid_event)
            # eq_jac_t = eq_resid_event.elapsed_time(eq_jac_event)
            # jac_inv_t = eq_jac_event.elapsed_time(jac_inverse_event)
            # delta_t = jac_inverse_event.elapsed_time(end_event)

            # print('eq_resid_t,eq_jac_t,jac_inv_t,delta_t', eq_resid_t, eq_jac_t, jac_inv_t, delta_t)

    ## Step 2: Solve for remaining variables
    # print('delta.abs()',delta.abs())
    # solve for qg values at all gens (note: requires qg in Y to equal 0 at start of computation)
    # Y[:, data.qg_start_yidx:data.qg_start_yidx + data.ng] = -data.eq_resid(X, Y.clone())[:, data.qflow_start_eqidx + data.spv]
    YY[:, data.qg_start_yidx : data.qg_start_yidx + data.ng] = data.solve_qg_from_resid(
        X, YY.clone()
    )
    # solve for pg at slack bus (note: requires slack pg in Y to equal 0 at start of computation)
    # Y[:, data.pg_start_yidx + data.slack_] = -data.eq_resid(X, Y.clone())[:, data.pflow_start_eqidx + data.slack]
    YY[:, data.pg_start_yidx + data.slack_] = data.solve_slack_pg_from_resid(
        X, YY.clone()
    )

    return YY


def PFFunction(data, tol=1e-5, bsz=200, max_iters=50):
    # Here, data means the class itself
    class PFFunctionFn(Function):
        @staticmethod
        def forward(ctx, X, Z):
            DEVICE = data.device
            # X: the pd and qd
            # Z: the pg of generators, the vm of generators and the slack bus
            """
            G+(D U R) = B, in case 57, slack bus is also a generator bus, BUT NOT in set G, so B = R+G+D

            In total, the remaining variables are: (Pg)_R, (Qg)_B\D, (Vm)_D, (Va)_B\R
            so (Pg)_G, (Vm)_B\D, (Va)_R are all known variables.
            """
            ## Step 1: Newton's method
            # ydim = len([pg, qg, vm, va])
            Y = torch.zeros(X.shape[0], data.ydim, device=DEVICE)

            # known/estimated values (pg at pv buses, vm at all gens, va at slack bus)
            Y[:, data.pg_start_yidx + data.pv_] = Z[
                :, data.pg_pv_zidx
            ]  # pg at non-slack gens, (Pg)_G
            Y[:, data.vm_start_yidx + data.spv] = Z[
                :, data.vm_spv_zidx
            ]  # vm at gens, (Vm)_G = (Vm)_B\D
            Y[:, data.va_start_yidx + data.slack] = torch.tensor(
                data.slack_va, device=DEVICE
            )  # va at slack bus , (Va)_R

            # init guesses for remaining values
            Y[:, data.vm_start_yidx + data.pq] = torch.tensor(
                data.vm_init[data.pq], device=DEVICE
            )  # vm at load buses, (Vm)_D
            # (Va)_B/R = (Va)_G/R + (Va)_{B-slack-generator}
            Y[:, data.va_start_yidx + data.pv] = torch.tensor(
                data.va_init[data.pv], device=DEVICE
            )  # va at non-slack gens, (Va)_G/R
            Y[:, data.va_start_yidx + data.pq] = torch.tensor(
                data.va_init[data.pq], device=DEVICE
            )  # va at load buses, (Va)_{B-slack-generator}
            Y[:, data.qg_start_yidx : data.qg_start_yidx + data.ng] = (
                0  # qg at gens (not used in Newton upd)
            )
            Y[:, data.pg_start_yidx + data.slack_] = (
                0  # pg at slack (not used in Newton upd)
            )
            #
            #  the size of keep_constr = len((Pg)_B\R))+ len((Pg)_D))+ len((Qg)_D))
            keep_constr = np.concatenate(
                [
                    # real power at all buses except slack bus (pv+pq): (Pg)_B\R
                    data.pflow_start_eqidx
                    + data.pv,  # real power flow at non-slack gens
                    data.pflow_start_eqidx + data.pq,  # real power flow at load buses
                    # load bus: all buses except generator buses, 57-7 = 50, (Qg)_{B-G} = (Qg)_D
                    data.qflow_start_eqidx + data.pq,
                ]
            )  # reactive power flow at load buses

            newton_guess_inds = np.concatenate(
                [
                    data.vm_start_yidx + data.pq,  # vm at load buses, (Vm)_D
                    # (Va)_B/R = (Va)_G/R + (Va)_D
                    data.va_start_yidx + data.pv,  # va at non-slack gens, (Va)_G\R
                    data.va_start_yidx + data.pq,
                ]
            )  # va at load buses, (Va)_D

            converged = torch.zeros(X.shape[0])
            jacs = []
            newton_jacs_inv = []
            # spilt the large batch to small one
            for b in range(0, X.shape[0], bsz):
                # print('batch: {}'.format(b))
                X_b = X[b : b + bsz]
                Y_b = Y[b : b + bsz]

                for i in range(max_iters):
                    # here we select len(keep_constr) equations from all equations.
                    gy = data.eq_resid(X_b, Y_b)[:, keep_constr]
                    # print('DC3 NR iter ', i, 'gy_new', gy)
                    jac_full = data.eq_jac(Y_b)
                    jac = jac_full[:, keep_constr, :]
                    
                    JAC_SHAPE = jac[:, :, newton_guess_inds].shape
                    N = JAC_SHAPE[-1]
                    EPS = torch.eye(N,device=jac.device).unsqueeze(0).expand(*JAC_SHAPE) * 0.001
                    
                    newton_jac_inv = torch.inverse(jac[:, :, newton_guess_inds]+EPS)
                    delta = newton_jac_inv.bmm(gy.unsqueeze(-1)).squeeze(-1)
                    # Newton update, step size is 1.0
                    Y_b[:, newton_guess_inds] -= delta

                    if torch.norm(delta, dim=1).abs().max() < tol:
                        # print('iter i %d' % (i + 1))
                        # print('torch.norm(gy, dim=1).abs().max()', torch.norm(gy, dim=1).abs().max())
                        break
                converged[b : b + bsz] = (delta.abs() < tol).all(dim=1)
                jacs.append(jac_full)
                newton_jacs_inv.append(newton_jac_inv)

            ## Step 2: Solve for remaining variables
            # print('dc3 delta.abs()', delta.abs())
            # solve for qg values at all gens (note: requires qg in Y to equal 0 at start of computation)
            # Y[:, data.qg_start_yidx:data.qg_start_yidx + data.ng] = \
            #     -data.eq_resid(X, Y)[:, data.qflow_start_eqidx + data.spv]
            Y[:, data.qg_start_yidx : data.qg_start_yidx + data.ng] = (
                data.solve_qg_from_resid(X, Y)
            )
            # solve for pg at slack bus (note: requires slack pg in Y to equal 0 at start of computation)
            # Y[:, data.pg_start_yidx + data.slack_] = \
            #     -data.eq_resid(X, Y)[:, data.pflow_start_eqidx + data.slack]
            Y[:, data.pg_start_yidx + data.slack_] = data.solve_slack_pg_from_resid(
                X, Y
            )

            ctx.data = data
            ctx.save_for_backward(
                torch.cat(jacs),
                torch.cat(newton_jacs_inv),
                torch.tensor(newton_guess_inds, device=DEVICE),
                torch.tensor(keep_constr, device=DEVICE),
            )

            return Y

        @staticmethod
        def backward(ctx, dl_dy):
            """
            size of dl_dy: batch * data.ydim, since dl_dy is a grad of scalar w.r.t. a vector
            """
            data = ctx.data
            DEVICE = data._device
            jac, newton_jac_inv, newton_guess_inds, keep_constr = ctx.saved_tensors

            ## Step 2 (calc pg at slack and qg at gens)

            # gradient of all voltages through step 3 outputs
            # last_eqs means the rest equation, in case57, we select 106 equations to build an equation matrix, but we still have 8 rest equations.
            """
            according to the index in keep_constr, we select len(B\R)+len(D) equations, 
            according to the index in newton_guess_inds, we select len(B\R)+len(D) variables.
            But here are len(R)+len(G) equations remained and len(R)+len(G) variables remained
            """
            # [data.pflow_start_eqidx + data.slack, data.qflow_start_eqidx + data.spv]:  [Pg_R, Qg_B\D]
            last_eqs = np.concatenate(
                [data.pflow_start_eqidx + data.slack, data.qflow_start_eqidx + data.spv]
            )
            # data.pg_start_yidx + data.slack_: slack bus is also a generator, so it denotes the slack bus pg, (Pg)_R
            # np.arange(data.qg_start_yidx, data.qg_start_yidx + data.ng): all generators' Qg, (Qg)_B\D

            # NOTE: in original paper, z_2 denotes the [(pg)_R, (qg)_B\D], 'last_vars' in code
            # NOTE: in original paper, -J_step2 denotes the [(pg)_R, (qg)_B\D]
            last_vars = np.concatenate(
                [
                    data.pg_start_yidx + data.slack_,
                    np.arange(data.qg_start_yidx, data.qg_start_yidx + data.ng),
                ]
            )
            # get the remained jacobian.
            jac3 = jac[:, last_eqs, :]
            """
            NOTE: -jac3[:, :, data.vm_start_yidx:] means that we select vm, va variables.
            -jac3[:, :, data.vm_start_yidx:].transpose(1, 2) means {∂last_vars/ ∂{vm, va}}^T
            NOTE: in original paper, -J_step2 denotes -jac3[:, :, data.vm_start_yidx:].transpose(1, 2) 
            """
            dl_dvmva_3 = (
                -jac3[:, :, data.vm_start_yidx :]
                .transpose(1, 2)
                .bmm(dl_dy[:, last_vars].unsqueeze(-1))
                .squeeze(-1)
            )

            # gradient of pd at slack and qd at gens through step 3 outputs
            # dl_dpdqd_3: ∂l / ∂z_2
            dl_dpdqd_3 = dl_dy[:, last_vars]

            """
            Note, this layer has 2 inputs (the input (pd, qd) of neural network and the output (pg_G, |v|_B\D) of neural network)
            """
            # insert into correct places in x and y loss vectors
            dl_dy_3 = torch.zeros(dl_dy.shape, device=DEVICE)
            dl_dy_3[:, data.vm_start_yidx :] = dl_dvmva_3

            dl_dx_3 = torch.zeros(dl_dy.shape[0], data.xdim, device=DEVICE)
            # # [data.slack, data.nbus + data.spv] means [Pd_R, Qd_G]
            dl_dx_3[:, np.concatenate([data.slack, data.nbus + data.spv])] = dl_dpdqd_3

            ## Step 1
            dl_dy_total = (
                dl_dy_3 + dl_dy
            )  # Backward pass vector including result of last step

            # Use precomputed inverse jacobian
            jac2 = jac[:, keep_constr, :]
            # d_int: 'K' in original paper
            d_int = (
                newton_jac_inv.transpose(1, 2)
                .bmm(dl_dy_total[:, newton_guess_inds].unsqueeze(-1))
                .squeeze(-1)
            )
            # size of dl_dz_2: dl_dy.shape[0] * (data.npv + data.ng)
            dl_dz_2 = torch.zeros(dl_dy.shape[0], data.npv + data.ng, device=DEVICE)
            """
            data.pg_pv_zidx: (Pg)_G
            data.vm_spv_zidx: (Vm)_B\D
            z = [(Pg)_G, (Vm)_B\D]
            """
            # There is an identity matrix and a zero matrix here. In jac2, the column of (Pg)_G with respect to variable (Pg)_G has an identity Jacobian, so this part can be omitted.
            # The other columns in jac2 have a zero Jacobian with respect to (Pg)_G, so this part can also be omitted.
            dl_dz_2[:, data.pg_pv_zidx] = -d_int[:, : data.npv]  # dl_dpg at pv buses
            # jac2: 'J_Step1b' in original paper
            dl_dz_2[:, data.vm_spv_zidx] = (
                -jac2[:, :, data.vm_start_yidx + data.spv]
                .transpose(1, 2)
                .bmm(d_int.unsqueeze(-1))
                .squeeze(-1)
            )
            # we first check
            dl_dx_2 = torch.zeros(dl_dy.shape[0], data.xdim, device=DEVICE)
            dl_dx_2[:, data.pv] = d_int[:, : data.npv]  # dl_dpd at pv buses
            dl_dx_2[:, data.pq] = d_int[
                :, data.npv : data.npv + len(data.pq)
            ]  # dl_dpd at pq buses
            dl_dx_2[:, data.nbus + data.pq] = d_int[
                :, -len(data.pq) :
            ]  # dl_dqd at pq buses
            # # Final quantities
            dl_dx_total = dl_dx_3 + dl_dx_2
            # [data.pg_start_yidx + data.pv_, data.vm_start_yidx + data.spv]: [(Pg)_G, (Vm)_B\D]
            dl_dz_total = (
                dl_dz_2
                + dl_dy_total[
                    :,
                    np.concatenate(
                        [data.pg_start_yidx + data.pv_, data.vm_start_yidx + data.spv]
                    ),
                ]
            )

            return dl_dx_total, dl_dz_total

    return PFFunctionFn.apply


def PFFunction_PQ_multi_steps(
    data, X, Z, tol=1e-5, bsz=200, guide_iters=1, refine_iters=5
):
    """
    Multi-step PQ decoupling method (FDPF) with each step included in the computation graph, making the final result differentiable with respect to X and Z.

    Args:
        data: ACOPFProblem instance containing network and index information plus B'/B'' LU decomposition.
        X (Tensor): [B, 2*nbus], load (Pd, Qd).
        Z (Tensor): [B, len(partial_unknown_vars)], known partial variables (Pg at pv, Vm at spv).
        refine_iters (int): Number of unrolled FDPF iteration steps.
        bsz (int): Batch size.

    Returns:
        Y (Tensor): [B, ydim], containing (pg, qg, vm, va).
    """
    # guide_iters = 0
    # refine_iters = 7

    prev_resid_norm = None
    diverge_count = 0
    diverge_patience = 5  # How many consecutive enlargements are allowed before diverge
    diverge_ratio = 2  # This iteration's residual norm enlargement ratio threshold compared to the previous iteration 
    resid_abs_max = 1e6  # Absolute explosion threshold (can be adjusted according to data scale)

    DEVICE = data.device
    Y = torch.zeros(X.shape[0], data.ydim, device=DEVICE)

    # Known/initialization (Known/initialization)
    Y[:, data.pg_start_yidx + data.pv_] = Z[:, data.pg_pv_zidx]  # Pg (non-slack generators) 
    Y[:, data.vm_start_yidx + data.spv] = Z[
        :, data.vm_spv_zidx
    # Vm (all generators including slack)
    Y[:, data.va_start_yidx + data.slack] = torch.tensor(
        data.slack_va, device=DEVICE
    )  # Va (slack)

# Initial values for remaining variables 
    Y[:, data.vm_start_yidx + data.pq] = torch.tensor(
        data.vm_init[data.pq], device=DEVICE
    )  # Vm at PQ
    Y[:, data.va_start_yidx + data.pv] = torch.tensor(
        data.va_init[data.pv], device=DEVICE
# Va at PV (non-slack)
    Y[:, data.va_start_yidx + data.pq] = torch.tensor(
        data.va_init[data.pq], device=DEVICE
    )  # Va at PQ
    Y[:, data.qg_start_yidx : data.qg_start_yidx + data.ng] = 0  # Qg initial value (Qg initial value)
    Y[:, data.pg_start_yidx + data.slack_] = 0  # Pg(slack) initial value

# Index sets (Index sets)
    pv = data.pv
    pq = data.pq
    pvpq = np.concatenate((pv, pq))
    va_pvpq_inds = np.concatenate(
        [data.va_start_yidx + data.pv, data.va_start_yidx + data.pq]
    )
    vm_pq_inds = data.vm_start_yidx + data.pq

# Precompute LU (constants, gradients only propagate through RHS) 
    Bp_LU, Bp_piv = data.Bp_LU, data.Bp_piv
    Bpp_LU, Bpp_piv = data.Bpp_LU, data.Bpp_piv

# Batch decoupled iterations, all operations retained in computation graph 
    for b in range(0, X.shape[0], bsz):
        X_b = X[b : b + bsz]
        Y_b = Y[b : b + bsz].clone()  # Clone batch to avoid modifying original Y

        with torch.no_grad():
            for i in range(guide_iters):
                _, _, vm, va = data.get_yvars(Y_b)
                # Update P mismatch
                mis_P = data.eq_resid(X_b, Y_b)[:, 0 : data.nbus].div_(vm).neg_()
                P = mis_P[:, pvpq]

                # --- P iteration: Update voltage angles ---
                dva = -torch.linalg.lu_solve(Bp_LU, Bp_piv, P.transpose(0, 1))
                Y_b[:, va_pvpq_inds] += dva.transpose(0, 1)

                # Update Q mismatch
                mis_Q = data.eq_resid(X_b, Y_b)[:, data.nbus :].div_(vm).neg_()
                Q = mis_Q[:, pq]

                # --- Q iteration: Update voltage magnitudes ---
                dvm = -torch.linalg.lu_solve(Bpp_LU, Bpp_piv, Q.transpose(0, 1))
                Y_b[:, vm_pq_inds] += dvm.transpose(0, 1)

                mis = data.eq_resid(X_b, Y_b)
                P = mis[:, pvpq]
                Q = mis[:, data.nbus + pq]

                normP = torch.norm(P, float("inf"), dim=1)
                normQ = torch.norm(Q, float("inf"), dim=1)

                if normP.max() < 100 * tol and normQ.max() < 100 * tol:
                    # print(f"FDPF converged in {i} iterations.")
                    # print('converged normP.max()', normP.max())
                    # print('converged normQ.max()', normQ.max())
                    break

        # Unroll refine_iters steps: each step first updates Va (P loop), then updates Vm (Q loop) 
        for i in range(refine_iters):
            _, __, vm, va = data.get_yvars(Y_b)

            # P loop: ΔVa
            mis_P = -data.eq_resid(X_b, Y_b)[:, 0 : data.nbus] / vm  # [B, nbus]
            P_rhs = mis_P[:, pvpq]  # [B, |pv|+|pq|]
            dva = -torch.linalg.lu_solve(
                Bp_LU, Bp_piv, P_rhs.transpose(0, 1)
            ).transpose(
                0, 1
            )  # [B, |pvpq|]

            # Create new Y_b_new instead of in-place modification
            Y_b_new = Y_b.clone()
            Y_b_new[:, va_pvpq_inds] = Y_b[:, va_pvpq_inds] + dva
            Y_b = Y_b_new

            # Q loop: ΔVm
            _, __, vm, va = data.get_yvars(Y_b)  # Re-fetch updated vm
            mis_Q = -data.eq_resid(X_b, Y_b)[:, data.nbus :] / vm  # [B, nbus]
            Q_rhs = mis_Q[:, pq]  # [B, |pq|]
            dvm = -torch.linalg.lu_solve(
                Bpp_LU, Bpp_piv, Q_rhs.transpose(0, 1)
            ).transpose(
                0, 1
            )  # [B, |pq|]

            # Create new Y_b_new instead of in-place modification
            Y_b_new = Y_b.clone()
            Y_b_new[:, vm_pq_inds] = Y_b[:, vm_pq_inds] + dvm
            Y_b = Y_b_new

            # Divergence check: performed after each P/Q update
            with torch.no_grad():
                resid = data.eq_resid(X_b, Y_b)  # [B, 2*nbus]
                resid_norm = torch.norm(resid, dim=1).mean()  # scalar: mean L2 mismatch

                #  Break immediately on NaN/Inf or absolute explosion (or absolute explosion, interrupt immediately)
                if (
                    torch.isnan(resid_norm)
                    or torch.isinf(resid_norm)
                    or resid_norm > resid_abs_max
                ):
                    break

                # Relative enlargement check (with configurable patience)
                if (
                    prev_resid_norm is not None
                    and resid_norm > prev_resid_norm * diverge_ratio
                ):
                    diverge_count += 1
                    if diverge_count >= diverge_patience:
                        break
                else:
                    diverge_count = 0

                prev_resid_norm = resid_norm

        #  Write back this batch
        Y[b : b + bsz] = Y_b

    # Compute supplementary variables: Qg (all generators)

    #  Note: Keep in graph, no_grad not needed 
    Y_new = Y.clone()
    Y_new[:, data.qg_start_yidx : data.qg_start_yidx + data.ng] = (
        data.solve_qg_from_resid(X, Y)
    )
    Y_new[:, data.pg_start_yidx + data.slack_] = data.solve_slack_pg_from_resid(X, Y)

    return Y_new
