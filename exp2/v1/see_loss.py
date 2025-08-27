import pandas as pd
import matplotlib.pyplot as plt
import statistics as st
import numpy as np

loss_df = pd.read_csv('exp2/v1/loss.csv')

epochs = len(loss_df) // 176

mean_list = []
med_list = []
loss_min_list = []
loss_max_list = []

plt.ylim(0, 2.0)
plt.xlim(0, epochs+1)

for i in range(1, epochs+1):

    mean_list.append(st.mean(loss_df['loss'][(i-1)*176 : i*176]))
    loss_min_list.append(min(loss_df['loss'][(i-1)*176 : i*176]))
    loss_max_list.append(max(loss_df['loss'][(i-1)*176 : i*176]))
    std = round(st.stdev(loss_df['loss'][(i-1)*176 : i*176]),2)
    med_list.append(st.median(loss_df['loss'][(i-1)*176 : i*176]))

    plt.text(x = i, y=0.5, s = str(std))

mean_arr = np.array(mean_list)
lmin_arr = np.array(loss_min_list)
lmax_arr = np.array(loss_max_list)
xpos_arr = np.array(range(1,epochs+1))

plt.plot(range(1,epochs+1), mean_list, linestyle= '--', color= 'blue')
plt.plot(range(1,epochs+1), med_list, color='blue', )

plt.vlines(x = xpos_arr, ymin = lmin_arr, ymax = lmax_arr, colors = 'black')
plt.rcParams['font.size'] = 3

plt.show()