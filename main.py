import os
from option import args
import os
os.environ['CUDA_VISIBLE_DEVICES'] = "3,6"
import utility
import data
import model
import loss
from trainer import Trainer

import torch

def print_network(net):
    num_params = 0
    for param in net.parameters():
        num_params += param.numel()
    print(net)
    print('Total number of parameters: %d' % num_params)

if __name__ == '__main__':
    #os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    torch.manual_seed(args.seed)
    checkpoint = utility.checkpoint(args)
    if checkpoint.ok:
        loader = data.Data(args)
        model = model.Model(args, checkpoint)
        #print_network(model, args)
        loss = loss.Loss(args, checkpoint) if not args.test_only else None
        t = Trainer(args, loader, model, loss, checkpoint)
        while not t.terminate():
            t.train()

        checkpoint.done()
