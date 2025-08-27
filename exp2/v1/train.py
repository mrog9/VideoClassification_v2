import torch
import numpy as np
import random
import os
import pandas as pd

class VideoClassification_new(torch.nn.Module):
    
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

        x = x[:, -1, :]
        
        # (5, 1, 100)

        x = x.reshape(batch,-1)

        # (5,100)

        x = self.layer2(x)
        outputs = self.soft(self.linear2(x))
        
        return outputs
    
# --------------------------------------------------------------------------------

def split_video(np_arr, frame_num):

    X_arr = np.transpose(np_arr, (0, 3, 1, 2))
    frame_cnt = X_arr.shape[0]

    short_inds = np.random.randint(0, 50, size=frame_num)
    long_inds = np.random.randint(0, frame_cnt-1, size = frame_num)

    short_X = X_arr[short_inds]
    long_X = X_arr[long_inds]

    return short_X, long_X




# ///////////////////////////////////////////////////////////////////////////

def get_X_Y(batch, ind, files_df):

    short_arr_list = []
    long_arr_list = []
    y_list = []

    for i in range(ind, ind+batch):

        file_pth = files_df.iloc[i, -2]
        y_list.append(torch.tensor(files_df.iloc[i, -1]))

        np_arr = np.load(file_pth)

        short_arr, long_arr = split_video(np_arr, 25)

        short_arr_list.append(short_arr)
        long_arr_list.append(long_arr)

    short_batch_arr = np.stack(short_arr_list, axis=0)
    long_batch_arr = np.stack(long_arr_list, axis=0)

    X_arr = np.concat([short_batch_arr, long_batch_arr], axis=0)

    batch_X_tens = torch.from_numpy(X_arr).float()
    batch_Y_tens = torch.stack(y_list, dim = 0).long()

    return batch_X_tens, batch_Y_tens


# ------------------------------------------------------------------------------

def train(dir_path, learning_rate, batch = 5, frame_amt=25, continue_bool = 0, index = 0):

    student_model = VideoClassification_new()
    opt = torch.optim.Adam(params = student_model.parameters(), lr = learning_rate)

    loss_df = None
    loss_list = []

    if continue_bool:

        checkpoint = torch.load(dir_path + 'checkpoint.pth', weights_only = True)
        student_model.load_state_dict(checkpoint['model'])
        opt.load_state_dict(checkpoint['optimizer'])

        for param_group in opt.param_groups:

            param_group['lr'] = learning_rate
    
    loss_func = torch.nn.CrossEntropyLoss()

    train_df = pd.read_csv('dataset/UCF101/UCF-101/training_set.csv')

    batch_ind = 1

    for i in range(index, len(train_df), batch):

        X, Y = get_X_Y(batch, i, train_df)
        longX = X[batch:]

        student_outputs = student_model(longX, batch, frame_amt)

        loss = loss_func(student_outputs, Y)
        
        opt.zero_grad()
        loss.backward()
        opt.step()

        loss_list.append(loss.item())

        if ((i+batch) % 80 == 0) and i>0:

            last_ind = -1

            if (i + batch) == len(train_df['class_index']):

                last_ind = 0

            else:

                last_ind = i + batch

            print(last_ind)


            torch.save({
                        'model':student_model.state_dict(),
                        'optimizer': opt.state_dict(),
                        'index': last_ind},
                        dir_path + 'checkpoint.pth')

            if (os.path.exists(dir_path + 'loss.csv')):

                curr_loss_df = pd.DataFrame(data=loss_list, columns=['loss'])
                loss_df = pd.read_csv(dir_path + 'loss.csv')

                loss_df = pd.concat([loss_df, curr_loss_df], axis=0, ignore_index=True)

            else: 
                
                loss_df = pd.DataFrame(data=loss_list, columns=['loss'])

            loss_df.to_csv(dir_path + 'loss.csv', index=False)
            loss_df = None
            loss_list = []

        batch_ind += 1

# //////////////////////////////////////////////////////////////////////
    