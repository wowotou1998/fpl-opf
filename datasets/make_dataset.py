import os
import pickle
import torch

import sys
# sys.path[0]: usually the directory where the current script is located (when running the script) or an empty string (interactive environment).

# os.pardir: the parent directory indicator, which is '..' in most systems.

# os.path.join(sys.path[0], os.pardir): gets the parent directory's absolute (or relative) path of the current script's directory.

# sys.path.insert(1, ...): inserts this parent directory into sys.path at index 1, i.e., the second element position.

# Effect: when Python imports modules, it searches in the order of sys.path:

# First search the current script's directory (index 0)

# Then search the newly added parent directory (index 1)

# Then search other existing paths (such as PYTHONPATH, standard library, site-packages, etc.)

# This allows modules in the parent directory to be properly imported without overriding the current directory's priority. Commonly used when common modules are placed in the parent directory and scripts in subdirectories need to import them.
# i = os.path.join(sys.path[0], os.pardir)
# j = os.path.dirname(os.path.dirname(__file__))
# sys.path.insert(1, os.path.join(sys.path[0], os.pardir))
sys.path.insert(1, os.path.dirname(os.path.dirname(__file__)))
from utils import ACOPFProblem

torch.set_default_dtype(torch.float64)
# num = 2000
# num = 5000
num = 10000
# num = 1000
# num = 500
# num = 15000
# num = 600
# num = 5000
# num = 10000
# filepath = os.path.join('matlab_datasets', 'FeasiblePairs_Case{}.mat'.format(nbus))
# filepath = os.path.join('matlab_datasets', 'case57', 'gnn_dataset(N1000)_line9_13.pt')

# nbus = 57
# nbus = 89
# nbus = 162
# nbus = 118
# nbus = 89
nbus = 189
# nbus = 162
# nbus = 89
# nbus = 141
# nbus = 2383
# nbus = 588 # Multiple generators on one bus, abandoned (Multiple generators on one bus, abandoned)
# nbus = 162  # Poor convergence
# nbus = 200
# nbus = 500
# nbus = 1354

# filepath = os.path.join('acopf{}(N{})_gaurantee_dataset_for_train.mat'.format(nbus, num))
filepath = f'datasets/acopf{nbus}(N{num})_gaurantee_dataset_for_train.mat'

# print('filepath', filepath)

# files = os.listdir(os.getcwd())
# print('files', files)

problem = ACOPFProblem(filepath, nbus=nbus)
# problem.eq_resid(X=torch.randn((33, 2 * problem.nbus)), Y=torch.randn((33, 2 * problem.nbus + 2 * problem.ng)))
# problem.ineq_resid(X=None, Y=torch.randn((33, 2 * problem.nbus + 2 * problem.ng)))
# problem.ineq_jac(Y=torch.randn((33, 2 * problem.nbus + 2 * problem.ng)))
# problem.ineq_grad(X=torch.randn((33, 2 * problem.nbus)), Y=torch.randn((33, 2 * problem.nbus + 2 * problem.ng)))
# Cut down number of samples if needed
# num = 2000
problem._X = problem.X[:num, :]
problem._Y = problem.Y[:num, :]
problem._num = problem.X.shape[0]

with open("./datasets/acopf{}_dataset.dat".format(nbus), 'wb') as f:
    pickle.dump(problem, f)

data_i = pickle.load(open("./datasets/acopf{}_dataset.dat".format(nbus), 'rb'))

print('case %s, Sample N %d, All have been done!' % (str(nbus), problem.X.shape[0]))
