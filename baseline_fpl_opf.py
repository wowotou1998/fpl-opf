
import torch 
torch.set_default_dtype(torch.float64)



from torch.utils.data import TensorDataset, DataLoader

import pickle
import time
import os
import datetime
import sys
import numpy as np
from torch import optim


from torch.utils.data import Dataset
from models.NNSolver import FC_NNSolver


def log(mesg, logfile='++log_file.log'):
    mesg = f'[{datetime.datetime.now().strftime("%Y-%m-%d--%H-%M-%S")}] {mesg}'
    print(mesg)
    if logfile is not None:
        with open(logfile, mode='a') as f:
            # print(str, file=f)

            print(mesg, file=f)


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
def eval_net(data, X, Y_true, lambda_, mu_, solver_net, args, prefix, stats):
    solver_net.eval()

    eps_converge = args['corrEps']
    make_prefix = lambda x: "{}_{}".format(prefix, x)

    start_time = time.time()
    Yhat_test = solver_net(X)
    end_time = time.time()

    dict_agg(stats, make_prefix('time'), end_time - start_time, op='sum')
    # dict_agg(stats, make_prefix('steps'), np.array([steps]))
    dict_agg(stats, make_prefix('loss'), total_loss(data, X, Yhat_test, lambda_, mu_, args)[0].detach().cpu().numpy())
    coef = (data.genbase.mean() ** 2)
    a = data.obj_fn(Yhat_test).detach().cpu().numpy() * coef
    b = data.obj_fn(Y_true).detach().cpu().numpy() * coef
    c = (a - b) / (b + 1e-9)
    dict_agg(stats, make_prefix('obj_cost'), a)
    # dict_agg(stats, make_prefix('obj_cost_dist'), a - b)
    dict_agg(stats, make_prefix('obj_cost_dist_rate'), c * 100.)
    # dict_agg(stats, make_prefix('dist'), torch.norm(Yhat_test - Y, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_max'), torch.max(data.ineq_dist(X, Yhat_test), dim=1)[0].detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_mean'), torch.mean(data.ineq_dist(X, Yhat_test), dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_num_viol_0'),
             torch.sum(data.ineq_dist(X, Yhat_test) > eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_num_viol_1'),
             torch.sum(data.ineq_dist(X, Yhat_test) > 10 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_num_viol_2'),
             torch.sum(data.ineq_dist(X, Yhat_test) > 100 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_max'),
             torch.max(torch.abs(data.eq_resid(X, Yhat_test)), dim=1)[0].detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_mean'),
             torch.mean(torch.abs(data.eq_resid(X, Yhat_test)), dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_num_viol_0'),
             torch.sum(torch.abs(data.eq_resid(X, Yhat_test)) > eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_num_viol_1'),
             torch.sum(torch.abs(data.eq_resid(X, Yhat_test)) > 10 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_num_viol_2'),
             torch.sum(torch.abs(data.eq_resid(X, Yhat_test)) > 100 * eps_converge, dim=1).detach().cpu().numpy())

    return stats


def total_loss(data, X, Y, lambda_, mu_, args):
    obj_cost = data.obj_fn(Y)

    ineq_dist = data.ineq_dist(X, Y)
    eq_resid = data.eq_resid(X, Y)

    # ineq : λ^T * max(g(y), 0)
    ineq_cost = torch.sum(ineq_dist * lambda_.unsqueeze(0), dim=1)

    # eq: μ^T * |h(y)|
    eq_cost = torch.sum(torch.abs(eq_resid) * mu_.unsqueeze(0), dim=1)

    final_cost = obj_cost + ineq_cost + eq_cost
    return final_cost, ineq_dist, eq_resid


######### Models




def fpl_primal_dual(data, args, save_dir, nn_type='nn'):
    mode = os.environ.get("COMPLETE_PARTIAL_MODE")
    log(f'COMPLETE_PARTIAL_MODE, {mode}')
    save_dir = os.path.join(save_dir, mode)
    
    # torch.autograd.set_detect_anomaly(True)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # torch.autograd.set_detect_anomaly(True)
    DEVICE = torch.device("cuda:%d" % args['gpu_id']) if torch.cuda.is_available() else torch.device("cpu")

    solver_step = args['lr']
    outer_epoch = args['outer_epoch']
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
    # optimizer = optim.SGD(solver_net.parameters(), lr=solver_step,momentum=0.8)
    # milestones = [10, 20, 30]
    milestones = [100]
    schedulerlr = optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.9)
    stats = {}
    inner_epoch = args['inner_epoch']

    rho = args['init_rho']  # Step size for inequality constraints
    s = args['init_s']  # Step size for inequality constraints

    n_ineq = args['n_ineq']
    n_eq = data.neq  # Number of equality constraints

    lambda_ = args['lambda'] * torch.ones(n_ineq, device=DEVICE)  # Initial value for inequality constraint multiplier

    mu_ = args['mu'] * torch.ones(n_eq, device=DEVICE)  # Initial value for inequality constraint multiplier

    inner_epoch_delta = args['inner_epoch_delta']
    
    accumulation_steps = args.get('accumulation_steps')
    
    log(f'accumulation_steps, {accumulation_steps}')

    # --------------Warm up stage----------
    warm_up_epoch = args['warm_up_epoch']
    
    log(f'starting warm_up_epoch, {warm_up_epoch}')
    
    solver_net.train()
    
    for warm_i in range(warm_up_epoch):
        loss_per_iter = 0.
        for k, XYtrain in enumerate(train_loader):
            optimizer.zero_grad()
            Xtrain, Y_true = XYtrain[0].to(DEVICE), XYtrain[1].to(DEVICE)

            Yhat_train = solver_net(Xtrain)

            train_loss = data.obj_fn(Yhat_train)
            
            if accumulation_steps is not None:
                train_loss = train_loss/int(accumulation_steps)

            train_loss.sum().backward()

            if accumulation_steps is not None :
                if ((k+1)% int(accumulation_steps)) == 0:
                    optimizer.step()
                    optimizer.zero_grad()
            else:
                optimizer.step()
                optimizer.zero_grad()
                
            loss_per_iter += train_loss.sum().item()
        log('warm up epoch %d, train loss %.2f' % (warm_i, loss_per_iter))

    total_epoch = 0
    for i in range(outer_epoch):
        # At the beginning of outer loop, flush the grad_for_lambda and grad_for_mu
        grad_for_lambda = None
        grad_for_mu = None

        for j in range(inner_epoch):
            epoch_stats = {}
            # # Get test loss
            solver_net.eval()
            for XYtest in test_loader:
                Xtest, Ytest = XYtest[0].to(DEVICE), XYtest[1].to(DEVICE)
                eval_net(data, Xtest, Ytest, lambda_, mu_, solver_net, args, 'test', epoch_stats)

            solver_net.train()
            for k, XYtrain in enumerate(train_loader):
                start_time = time.time()
                
                Xtrain, Y_true = XYtrain[0].to(DEVICE), XYtrain[1].to(DEVICE)

                Yhat_train = solver_net(Xtrain)

                train_loss, ineq_dist, eq_resid = total_loss(data, Xtrain, Yhat_train, lambda_, mu_, args)
                
                if accumulation_steps is not None:
                    train_loss = train_loss/int(accumulation_steps)

                train_loss.sum().backward()
                
                if accumulation_steps is not None :
                    if ((k+1)% int(accumulation_steps)) == 0:
                        optimizer.step()
                        optimizer.zero_grad()
                else:
                    optimizer.step()
                    optimizer.zero_grad()
                # record
                train_time = time.time() - start_time
                dict_agg(epoch_stats, 'train_loss', train_loss.detach().cpu().numpy())
                coef = (data.genbase.mean() ** 2)
                a = data.obj_fn(Yhat_train).detach().cpu().numpy() * coef
                b = data.obj_fn(Y_true).detach().cpu().numpy() * coef
                c = (a - b) / (b + 1e-9)
                dict_agg(epoch_stats, 'train_obj_cost', a)
                dict_agg(epoch_stats, 'train_obj_cost_dist', a - b)
                dict_agg(epoch_stats, 'train_obj_cost_dist_rate', c * 100.)
                dict_agg(epoch_stats, 'train_time', train_time, op='sum')
                dict_agg(epoch_stats, 'train_ineq_max', torch.max(ineq_dist, dim=1)[0].detach().cpu().numpy())

                # if we reach the last epoch of inner loop, we start to record training info
                if j == inner_epoch - 1:
                    if grad_for_lambda is None:
                        grad_for_lambda = ineq_dist.detach().clone()
                        grad_for_mu = torch.abs(eq_resid).detach().clone()
                    else:
                        grad_for_lambda = torch.concat([grad_for_lambda, ineq_dist.detach().clone()], dim=0)
                        grad_for_mu = torch.concat([grad_for_mu, torch.abs(eq_resid).detach().clone()], dim=0)
            optimizer.zero_grad()
            # for each epoch, we print training info
            log(
                'Epoch outer/inner {}/{}, train loss, {:.4f}, test loss, {:.4f}, '
                'test opt gap, {:.2f}%, '
                'train ineq max, {:.4f},'
                'test ineq max, {:.4f}, test ineq num, {:.4f}, '
                'test eq max, {:.4f}, test eq num, {:.4f},  '
                .format(
                    i, j,
                    np.mean(epoch_stats['train_loss']), np.mean(epoch_stats['test_loss']),
                    np.mean(epoch_stats['test_obj_cost_dist_rate']),
                    np.max(epoch_stats['train_ineq_max']),
                    np.mean(epoch_stats['test_ineq_max']), np.mean(epoch_stats['test_ineq_num_viol_1']),
                    np.mean(epoch_stats['test_eq_max']), np.mean(epoch_stats['test_eq_num_viol_1']),
                )
            )
            # for each epoch, we record the training info
            args['saveAllStats'] = True
            if args['saveAllStats']:
                if total_epoch == 0:
                    for key in epoch_stats.keys():
                        stats[key] = np.expand_dims(np.array(epoch_stats[key]), axis=0)
                else:
                    for key in epoch_stats.keys():
                        stats[key] = np.concatenate((stats[key], np.expand_dims(np.array(epoch_stats[key]), axis=0)))
            else:
                stats = epoch_stats
            total_epoch += 1

        # update dual multiplier
        # grad_for_mu.sum(dim=0)

        if 'acopf89' in args['probType']:
            lambda_ += rho * grad_for_lambda.sum(dim=0)
        else:
            lambda_ += rho * grad_for_lambda.mean(dim=0)
        # lambda_.clamp_(min=0, max=5)
        lambda_ = lambda_.detach().clone()

        # update equality constraint multiplier
        # grad_for_mu.sum(dim=0)

        mu_ += s * grad_for_mu.sum(dim=0)
        # mu_.clamp_(min=0, max=10)
        mu_ = mu_.detach().clone()

        log(f'lambda min {lambda_.min()}, max {lambda_.max()}')
        log(f'mu min {mu_.min()}, max {mu_.max()}')

        inner_epoch += inner_epoch_delta

        rho = args['init_rho'] / (1 + args['gamma'] * i)
        s = args['init_s'] / (1 + args['gamma'] * i)

        schedulerlr.step()

        log(f"Epoch {i}, Learning Rate: {optimizer.param_groups[0]['lr']}")

        if (i+1) in [int(0.2*outer_epoch), int(0.4*outer_epoch), int(0.6*outer_epoch), int(0.8*outer_epoch), outer_epoch]:
            checkpoint_path = os.path.join(save_dir, f'solver_net_epoch_{i+1}.dict')
            with open(checkpoint_path, 'wb') as f:
                torch.save(solver_net.state_dict(), f)
            log(f'Saved neural network parameters at {((i+1)/outer_epoch)*100}% progress (epoch {i+1}) to {checkpoint_path}')

    # Traing is over, save the info
    print('Save results in %s' % save_dir)
    with open(os.path.join(save_dir, 'args.dict'), 'wb') as f:
        pickle.dump(args, f)
    with open(os.path.join(save_dir, f'stats.dict'), 'wb') as f:
        pickle.dump(stats, f)
    with open(os.path.join(save_dir, f'solver_net.dict'), 'wb') as f:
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

    for key, item in args.items():
        log(f"{key}, {item}")

    log('DC3-{}'.format(args['probType']))

    DEVICE = torch.device("cuda:%d" % args['gpu_id']) if torch.cuda.is_available() else torch.device("cpu")
    
    print('DEVICE', DEVICE)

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

    log(f"train dataset samples: {data.X.shape[0]}")

    import datetime
    time_stamp = datetime.datetime.now().strftime("%Y%m%d__%H%M%S")
    # time_stamp = datetime.datetime.now().strftime("%Y%m%d")
    save_dir = os.path.join('results', f'case{power_grid}_{time_stamp}')
    os.makedirs(save_dir, exist_ok=True)

    # Run method
    fpl_primal_dual(data, args, save_dir, nn_type='NN')

    # with open(os.path.join('results', 'acopf57_20250831_194920','PQ', 'stats.dict'), 'rb') as f:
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

    # Mode is controlled by --complete_mode (default: PQ_MS_10_10).
    main()

