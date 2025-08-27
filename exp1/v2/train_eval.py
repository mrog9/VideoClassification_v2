from train import *
from evaluate import *
import torch
import os

def go(dir_path, learning_rate, iter_num = 1):

    for i in range(1, iter_num+1):

        print(f'Iteration {i}')
        print('----------------------')

        if (os.path.exists(dir_path + 'checkpoint.pth')):

            index = int(torch.load(dir_path + 'checkpoint.pth')['index'])

            train(dir_path, learning_rate=learning_rate, continue_bool=1, index = index)
            pred_list, test_df = evaluate(dir_path)
            curr_acc = getAccuracy(dir_path, pred_list, test_df)
            judge(dir_path, curr_acc)

        else:

            train(dir_path, learning_rate=learning_rate)
            pred_list, test_df = evaluate(dir_path)
            getAccuracy(dir_path, pred_list, test_df)

if __name__ == '__main__':

    torch.manual_seed(1990)

    dir_path = 'exp1/v2/'

    go(dir_path, 5e-5, 2)  