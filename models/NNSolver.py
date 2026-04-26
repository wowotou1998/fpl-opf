import torch.nn as nn
import operator
from functools import reduce

class FC_NNSolver(nn.Module):
    def __init__(self, data, args):
        super().__init__()
        self.name = f'NNSolver_{args['probType']}'
        self._data = data
        self._args = args
        if '500' in args['probType']:
            layer_sizes = [data.xdim, self._args['hiddenSize'], self._args['hiddenSize'], 
                        #    self._args['hiddenSize'], 
                        #    self._args['hiddenSize'], 
                           
                        #    self._args['hiddenSize'], 
                        #    self._args['hiddenSize'], 
                        #    self._args['hiddenSize'], 
                        #    self._args['hiddenSize'], 
                           ]
        
        else:
            layer_sizes = [data.xdim, self._args['hiddenSize'], self._args['hiddenSize'], ]
        layers = reduce(operator.add,
                        [[nn.Linear(a, b),
                          nn.LayerNorm(b),
                          nn.ELU(),
                          nn.Dropout(p=0.2)]
                         for a, b in zip(layer_sizes[0:-1], layer_sizes[1:])])
        print('layer_sizes', layer_sizes)
        output_dim = data.ydim - data.nknowns

        if self._args['useCompl']:
            layers += [nn.Linear(layer_sizes[-1], output_dim - data.neq)]
        else:
            layers += [nn.Linear(layer_sizes[-1], output_dim)]

        for layer in layers:
            if type(layer) == nn.Linear:
                nn.init.kaiming_normal_(layer.weight)

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # print('x shape', x.shape)
        out = self.net(x)
        if self._args['useCompl']:
            out = nn.Sigmoid()(out)  # used to interpolate between max and min values
            # print('NN output has INF ?', torch.isinf(out).any())
            # x: batch * 236, out: batch * 107
            return self._data.complete_partial(x, out)
        else:
            return self._data.process_output(x, out)