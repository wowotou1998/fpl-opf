import torch


torch.set_default_dtype(torch.float64)

from torch.utils.data import TensorDataset, DataLoader

import pickle
import time
# from setproctitle import setproctitle
import os
import sys

# import default_args

import numpy as np
from torch import optim

import torch
from torch.utils.data import Dataset

from models.NNSolver import FC_NNSolver


# Modifies stats in place
def dict_agg(stats, key, value, op='concat'):
    if key in stats.keys():
        if op == 'sum':
            stats[key] += value
        elif op == 'concat':
            stats[key] = np.concatenate((stats[key], value), axis=0)
        else:
            raise NotImplementedError
    else:
        stats[key] = value


# Modifies stats in place
def eval_net(data, X, Y_true, lambda_, solver_net, args, prefix, stats):
    eps_converge = args['corrEps']
    make_prefix = lambda x: "{}_{}".format(prefix, x)

    start_time = time.time()

    Y = solver_net(X)
    Ycorr, steps = grad_steps_all(data, X, Y, args)

    end_time = time.time()

    dict_agg(stats, make_prefix('time'), end_time - start_time, op='sum')
    # dict_agg(stats, make_prefix('steps'), np.array([steps]))
    dict_agg(stats, make_prefix('loss'), total_loss(data, X, Ycorr, args).detach().cpu().numpy())
    coef = (data.genbase.mean() ** 2)
    a = data.obj_fn(Ycorr).detach().cpu().numpy() * coef
    b = data.obj_fn(Y_true).detach().cpu().numpy() * coef
    c = (a - b) / (b + 1e-9)
    dict_agg(stats, make_prefix('obj_cost'), a)
    # dict_agg(stats, make_prefix('obj_cost_dist'), a - b)
    dict_agg(stats, make_prefix('obj_cost_dist_rate'), c * 100.)
    # dict_agg(stats, make_prefix('dist'), torch.norm(Ycorr - Y, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_max'), torch.max(data.ineq_dist(X, Ycorr), dim=1)[0].detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_mean'), torch.mean(data.ineq_dist(X, Ycorr), dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_num_viol_0'),
             torch.sum(data.ineq_dist(X, Ycorr) > eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_num_viol_1'),
             torch.sum(data.ineq_dist(X, Ycorr) > 10 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_num_viol_2'),
             torch.sum(data.ineq_dist(X, Ycorr) > 100 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_max'),
             torch.max(torch.abs(data.eq_resid(X, Ycorr)), dim=1)[0].detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_mean'),
             torch.mean(torch.abs(data.eq_resid(X, Ycorr)), dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_num_viol_0'),
             torch.sum(torch.abs(data.eq_resid(X, Ycorr)) > eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_num_viol_1'),
             torch.sum(torch.abs(data.eq_resid(X, Ycorr)) > 10 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_num_viol_2'),
             torch.sum(torch.abs(data.eq_resid(X, Ycorr)) > 100 * eps_converge, dim=1).detach().cpu().numpy())

    return stats


def total_loss(data, X, Y, args):
    obj_cost = data.obj_fn(Y)
    ineq_dist = data.ineq_dist(X, Y)
    ineq_cost = torch.norm(ineq_dist, dim=1)
    eq_cost = torch.norm(data.eq_resid(X, Y), dim=1)
    return obj_cost + args['softWeight'] * (1 - args['softWeightEqFrac']) * ineq_cost + \
        args['softWeight'] * args['softWeightEqFrac'] * eq_cost



def grad_steps(data, X, Y, args):
    take_grad_steps = args['useTrainCorr']
    if take_grad_steps:
        lr = args['corrLr']
        num_steps = args['corrTrainSteps']
        momentum = args['corrMomentum']
        partial_var = args['useCompl']
        partial_corr = True if args['corrMode'] == 'partial' else False
        if partial_corr and not partial_var:
            assert False, "Partial correction not available without completion."
        Y_new = Y
        old_Y_step = 0
        for i in range(num_steps):
            if partial_corr:
                Y_step = data.ineq_partial_grad(X, Y_new)
            else:
                ineq_step = data.ineq_grad(X, Y_new)
                eq_step = data.eq_grad(X, Y_new)
                Y_step = (1 - args['softWeightEqFrac']) * ineq_step + args['softWeightEqFrac'] * eq_step

            new_Y_step = lr * Y_step + momentum * old_Y_step
            Y_new = Y_new - new_Y_step

            old_Y_step = new_Y_step

        return Y_new
    else:
        return Y


# Used only at test time, so let PyTorch avoid building the computational graph
def grad_steps_all(data, X, Y, args):
    take_grad_steps = args['useTestCorr']
    if take_grad_steps:
        lr = args['corrLr']
        eps_converge = args['corrEps']
        max_steps = args['corrTestMaxSteps']
        momentum = args['corrMomentum']
        partial_var = args['useCompl']
        partial_corr = True if args['corrMode'] == 'partial' else False
        if partial_corr and not partial_var:
            assert False, "Partial correction not available without completion."
        Y_new = Y
        i = 0
        old_Y_step = 0
        old_ineq_step = 0
        old_eq_step = 0
        with torch.no_grad():
            while (i == 0 or torch.max(torch.abs(data.eq_resid(X, Y_new))) > eps_converge or
                   torch.max(data.ineq_dist(X, Y_new)) > eps_converge) and i < max_steps:
                if partial_corr:
                    Y_step = data.ineq_partial_grad(X, Y_new)
                else:
                    ineq_step = data.ineq_grad(X, Y_new)
                    eq_step = data.eq_grad(X, Y_new)
                    Y_step = (1 - args['softWeightEqFrac']) * ineq_step + args['softWeightEqFrac'] * eq_step

                new_Y_step = lr * Y_step + momentum * old_Y_step
                Y_new = Y_new - new_Y_step

                old_Y_step = new_Y_step
                i += 1

        return Y_new, i
    else:
        return Y, 0


def dc3(data, args, save_dir, nn_type='NN'):
    mode = os.environ.get("COMPLETE_PARTIAL_MODE", "PFFunction")

    save_dir = os.path.join(save_dir, mode)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # torch.autograd.set_detect_anomaly(True)
    DEVICE = torch.device("cuda:%d" % args['gpu_id']) if torch.cuda.is_available() else torch.device("cpu")

    solver_step = args['lr']
    total_epoch = args['total_epoch']
    batch_size = args['batchSize']

    train_dataset = TensorDataset(data.trainX, data.trainY)
    test_dataset = TensorDataset(data.testX, data.testY)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))

    if nn_type == 'NN':
        solver_net = FC_NNSolver(data, args)
        solver_net.to(DEVICE)
    else:
        print('Unknown nn type')
        raise NotImplementedError
    # print('solver_net.name', solver_net.name)
    optimizer = optim.Adam(solver_net.parameters(), lr=solver_step)
    # milestones = [10, 20, 30]
    milestones = [100]
    schedulerlr = optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.9)
    stats = {}
    n_ineq = args['n_ineq']
    lambda_ = args['lambda'] * torch.ones(n_ineq, device=DEVICE)

    for i in range(total_epoch):
        epoch_stats = {}
        # # Get test loss
        solver_net.eval()
        for XYtest in test_loader:
            Xtest, Ytest = XYtest[0].to(DEVICE), XYtest[1].to(DEVICE)
            eval_net(data, Xtest, Ytest, lambda_, solver_net, args, 'test', epoch_stats)

        print('\r dc3 iter %d' % (i))
        solver_net.train()
        for XYtrain in train_loader:
            start_time = time.time()
            optimizer.zero_grad()
            Xtrain, Y_true = XYtrain[0].to(DEVICE), XYtrain[1].to(DEVICE)

            Yhat_train = solver_net(Xtrain)

            Ynew_train = grad_steps(data, Xtrain, Yhat_train, args)

            train_loss = total_loss(data, Xtrain, Ynew_train, args)

            train_loss.sum().backward()

            optimizer.step()

            # if we reach the last epoch of inner loop, we start to record training info
            train_time = time.time() - start_time
            dict_agg(epoch_stats, 'train_loss', train_loss.detach().cpu().numpy())
            coef = (data.genbase.mean() ** 2)
            a = data.obj_fn(Ynew_train).detach().cpu().numpy() * coef
            b = data.obj_fn(Y_true).detach().cpu().numpy() * coef
            c = (a - b) / (b + 1e-9)
            dict_agg(epoch_stats, 'train_obj_cost', a)
            # dict_agg(epoch_stats, 'train_obj_cost_dist', a - b)
            dict_agg(epoch_stats, 'train_obj_cost_dist_rate', c * 100.)
            dict_agg(epoch_stats, 'train_time', train_time, op='sum')
            dict_agg(epoch_stats, 'train_ineq_max',
                     torch.max(data.ineq_dist(Xtrain, Ynew_train), dim=1)[0].detach().cpu().numpy())

        print(f"Epoch {i}, Learning Rate: {optimizer.param_groups[0]['lr']}")

        # eq_mean, eq_num_viol  are  important
        print(
            'Epoch {}, base train loss, {:.4f}, base test loss, {:.4f}, '
            'base test opt gap, {:.2f}%, '
            'base train ineq max, {:.4f},'
            'base test ineq max, {:.4f}, base test ineq num, {:.4f}, '
            'base test eq max, {:.4f},  base test eq num, {:.4f}, '

            .format(
                i,
                np.mean(epoch_stats['train_loss']), np.mean(epoch_stats['test_loss']),
                np.mean(epoch_stats['test_obj_cost_dist_rate']),
                np.max(epoch_stats['train_ineq_max']),
                np.mean(epoch_stats['test_ineq_max']), np.mean(epoch_stats['test_ineq_num_viol_1']),
                np.mean(epoch_stats['test_eq_max']), np.mean(epoch_stats['test_eq_num_viol_1']),
            )
        )

        args['saveAllStats'] = True
        if args['saveAllStats']:
            if i == 0:
                for key in epoch_stats.keys():
                    stats[key] = np.expand_dims(np.array(epoch_stats[key]), axis=0)
            else:
                for key in epoch_stats.keys():
                    stats[key] = np.concatenate((stats[key], np.expand_dims(np.array(epoch_stats[key]), axis=0)))
        else:
            stats = epoch_stats

        # if (i % args['resultsSaveFreq'] == 0):
        #     with open(os.path.join(save_dir, 'stats.dict'), 'wb') as f:
        #         pickle.dump(stats, f)
        #     with open(os.path.join(save_dir, 'solver_net.dict'), 'wb') as f:
        #         torch.save(solver_net.state_dict(), f)

    print('Save results in %s' % save_dir)
    with open(os.path.join(save_dir, 'args.dict'), 'wb') as f:
        pickle.dump(args, f)
    with open(os.path.join(save_dir, 'stats.dict'), 'wb') as f:
        pickle.dump(stats, f)
    with open(os.path.join(save_dir, 'solver_net.dict'), 'wb') as f:
        torch.save(solver_net.state_dict(), f)


def main():
    from omegaconf import OmegaConf
    # power_grid = 57
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--power_grid', type=int, default=189, help='Power grid value')
    parser.add_argument('--complete_mode', type=str, default='DC3_18',  help='Complete mode selection')
    parser.add_argument('--gpu', type=int, default=None, help='GPU device')
    parser.add_argument('--bsz', type=int, default=None, help='bsz')

    args = parser.parse_args()

    power_grid = args.power_grid
    complete_mode = args.complete_mode
    
    gpu = args.gpu
    bsz = args.bsz
    
    os.environ["COMPLETE_PARTIAL_MODE"] = complete_mode

    # load config file
    args = OmegaConf.load("dc3_gnn_case%d_conf.yaml" % power_grid)
    
    if gpu is not None:
        args['gpu_id'] = int(gpu)
    
    if bsz is not None:
        args['batchSize'] = int(bsz)

    print('DC3-{}'.format(args['probType']))

    DEVICE = torch.device("cuda:%d" % args['gpu_id']) if torch.cuda.is_available() else torch.device("cpu")
    print('Device', DEVICE)
    # Load data, and put on GPU if needed

    print('prob_type', args['probType'])

    filepath = os.path.join('datasets', f'acopf{power_grid}_dataset.dat')

    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    for attr in dir(data):
        var = getattr(data, attr)
        if not callable(var) and not attr.startswith("__") and torch.is_tensor(var):
            try:
                setattr(data, attr, var.to(DEVICE))
            except AttributeError:
                pass

    data._device = DEVICE

    import datetime
    time_stamp = datetime.datetime.now().strftime("%Y%m%d__%H%M%S")
    # time_stamp = datetime.datetime.now().strftime("%Y%m%d")
    save_dir = os.path.join('results', f'case{power_grid}_{time_stamp}')

    dc3(data, args, save_dir, nn_type='NN')

    # with open(os.path.join('results','acopf57_20250831_162615','PFFunction','stats.dict'),'rb') as f:
    #     a = pickle.load(f)
    #     print(a)


if __name__ == '__main__':
    import random

    # fix random numbers for reproducibility
    # seed_n = 123
    seed_n = 1024
    random.seed(seed_n)
    np.random.seed(seed_n)
    torch.manual_seed(seed_n)
    torch.cuda.manual_seed(seed_n)

    main()
