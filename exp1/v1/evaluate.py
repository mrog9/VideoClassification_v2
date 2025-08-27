import pandas as pd
import torch
import numpy as np
import shutil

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
    
    
# ///////////////////////////////////////////////////////////////////////////

def split_video(np_arr, frame_num):

    X_arr = np.transpose(np_arr, (0, 3, 1, 2))
    frame_cnt = X_arr.shape[0]

    long_inds = np.random.randint(0, frame_cnt-1, size = frame_num)

    long_X = X_arr[long_inds]

    return long_X




# -------------------------------------------------------------------------

def get_X_Y(batch, ind, files_df):

    long_arr_list = []
    y_list = []

    for i in range(ind, ind+batch):

        file_pth = files_df.iloc[i, -2]
        y_list.append(torch.tensor(files_df.iloc[i, -1]))

        np_arr = np.load(file_pth)

        long_arr = split_video(np_arr, 25)
        long_arr_list.append(long_arr)

    long_batch_arr = np.stack(long_arr_list, axis=0)

    batch_X_tens = torch.from_numpy(long_batch_arr).float()
    batch_Y_tens = torch.stack(y_list, dim = 0).long()

    return batch_X_tens, batch_Y_tens


# //////////////////////////////////////////////////////////////////////

def getAccuracy(dir_path, pred_list, test_df):

    targ_list = test_df['class_index']
    pred_size = len(pred_list)

    hits = 0

    for i in range(pred_size):

        if int(targ_list[i]) == pred_list[i]:

            hits += 1

    acc = hits/pred_size

    print(acc)

    loss_df = pd.read_csv(dir_path + 'loss.csv')

    epoch_cnt = len(loss_df)/176

    del loss_df

    text = str(epoch_cnt) + '\t' + str(acc) + '\n'

    with open(dir_path + 'acc.txt', 'a') as f:

        f.write(text)

    return acc

# //////////////////////////////////////////////////////////////////////

def evaluate(dir_path, batch=5, frame_amt=25):

    student_model = VideoClassification_new()

    student_model.load_state_dict(torch.load(dir_path + 'checkpoint.pth', weights_only=True)['model'])
    student_model.eval()

    test_df = pd.read_csv('dataset/UCF101/UCF-101/testing_set.csv')

    batches = len(test_df)//batch

    pred_list = []

    with torch.no_grad():

        for i in range(batches):

            X,_ = get_X_Y(batch, i*batch, test_df)
            outputs = student_model(X, batch, frame_amt)

            preds = torch.argmax(outputs, dim=-1)

            for pred in preds:

                pred_list.append(pred.item())

    pred_df = pd.DataFrame(data=pred_list, columns=['predictions'])
    pred_df.to_csv(dir_path + 'predictions.csv', index=False)

    return pred_list, test_df

# //////////////////////////////////////////////////////////////////////////////////////////////

def judge(dir_path, curr_acc):

    acc_list = []

    with open(dir_path + 'acc.txt', 'r') as f:

        lines = f.readlines()

        for line in lines:

            acc = float(line.strip().split()[-1])

            acc_list.append(acc)

    
    if curr_acc >= max(acc_list):

        shutil.copy(dir_path + 'checkpoint.pth', dir_path + 'checkpoint_best.pth')

        print('updated')

    else:

        print('staying')

# /////////////////////////////////////////////////////////



