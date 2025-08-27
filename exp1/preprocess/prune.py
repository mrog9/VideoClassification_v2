import torch
import numpy as np
import random
import os
import pandas as pd

class VideoClassification(torch.nn.Module):
    
    def __init__(self):

        super().__init__()

        self.bn0 = torch.nn.BatchNorm2d(num_features=3)
        self.conv1 = torch.nn.Conv2d(in_channels=3,
                                    out_channels=10,
                                    kernel_size=3,
                                    padding=1,
                                    stride=1)
        self.mxpool1 = torch.nn.MaxPool2d(kernel_size=(3,4),
                                          padding=0,
                                          stride=(3,4))
        self.bn1 = torch.nn.BatchNorm2d(num_features=10)
        self.conv2 = torch.nn.Conv2d(in_channels=10,
                                     out_channels=25,
                                     kernel_size=5,
                                     padding=2)
        self.mxpool2 = torch.nn.MaxPool2d(kernel_size=5,
                                          padding=0,
                                          stride=5)
        self.bn2 = torch.nn.BatchNorm2d(num_features=25)
        self.conv3 = torch.nn.Conv2d(in_channels=25,
                                     out_channels=50,
                                     kernel_size=7,
                                     padding=3,
                                     stride=1)
        self.mxpool3 = torch.nn.MaxPool2d(kernel_size=8,
                                          stride=8)
        self.layer1 = torch.nn.LayerNorm(normalized_shape=200)
        self.linear1 = torch.nn.Linear(in_features=200,
                                       out_features=100)
        self.lstm = torch.nn.LSTM(input_size=100,
                                   hidden_size=100,
                                   num_layers=1,
                                   batch_first=True)
        self.layer2 = torch.nn.LayerNorm(normalized_shape=100)
        self.linear2 = torch.nn.Linear(100, 11)
        self.relu = torch.nn.ReLU()
        self.soft = torch.nn.Softmax(dim=-1)

    def forward(self, X, batch, seq_len):

        # input => (5, 25, 240, 320, 3)
        
        x = X.reshape(X.shape[0]*X.shape[1], X.shape[2], X.shape[3], X.shape[4])

        # (250, 240, 320, 3)

        x = self.bn0(x)

        x = self.relu(self.conv1(x))

        # (250, 240, 320, 10)

        x = self.mxpool1(x)

        # (250, 80, 80, 10)

        x = self.bn1(x)

        x = self.relu(self.conv2(x))

        # (250, 80, 80, 25)

        x = self.mxpool2(x)

        # (250, 16, 16, 25)

        x = self.bn2(x)

        x = self.relu(self.conv3(x))

        # (250, 16, 16, 50)

        x = self.mxpool3(x)

        # (250, 2, 2, 50)

        x = x.reshape(x.shape[0], x.shape[1]*x.shape[2]*x.shape[3])
        
        # (250,200)

        x = self.layer1(x)

        x = self.relu(self.linear1(x))

        # (250, 100)

        x = x.reshape(batch, seq_len, x.shape[-1])

        x, _, = self.lstm(x)
        
        # (5, 1, 100)

        x = x.reshape(batch,-1)

        # (5,100)

        x = self.layer2(x)
        outputs = self.soft(self.linear2(x))
        
        return outputs
    
# --------------------------------------------------------------------------------

def prune():

    student = VideoClassification()
    student_state = student.state_dict()

    teacher = torch.load('exp1/teacher.pth', weights_only=True)['model']
    teach_keys=['conv1.weight',
                'conv1.bias',
               'conv2.weight',
                'conv2.bias',
               'conv3.weight',
                'conv3.bias',
               'lstm2.weight_ih_l0',
               'lstm2.weight_hh_l0',
               'lstm2.bias_ih_l0',
               'lstm2.bias_hh_l0']
    
    student_keys = ['conv1.weight',
                'conv1.bias',
               'conv2.weight',
                'conv2.bias',
               'conv3.weight',
                'conv3.bias',
               'lstm.weight_ih_l0',
               'lstm.weight_hh_l0',
               'lstm.bias_ih_l0',
               'lstm.bias_hh_l0']

    for i in range(len(teach_keys)):

        student_state[student_keys[i]] = teacher[teach_keys[i]]

    torch.save(student_state,
               'exp1/base_student.pth')

        

# ---------------------------------------------------------------------------------

if __name__ == '__main__':

    prune()