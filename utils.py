import numpy as np
import pandas as pd
import os
import torch
import json
from scipy.signal import resample
import yaml
from munch import Munch
from torch.utils.data import Dataset, DataLoader

seed=0
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)



def sampling_rate(df1, df = None):
    try:
        t = (df1['durationMillis'].to_numpy())/1000 
    except:
        t = (df['time'].to_numpy())/1000 
    xdiff = [t[n]-t[n-1] for n in range(1,len(t))]
    dt = np.mean(xdiff) 
    F = 1 / dt
    
    return F

def read_imu(files):
    with open(files, 'r') as f:
            data = json.load(f)
    try:
        df = pd.DataFrame(data)
        df1 = pd.json_normalize(df['current'])
        df1.drop(['metering'], axis = 1, inplace = True)
        fs = sampling_rate(df1)
    except:
        try:
            # print(files)
            df = pd.DataFrame(data['accelerometer'])
            if len(df) == 0:
                return [], 0
            df1 = pd.json_normalize(df['current'])
            fs = sampling_rate(df1, df)
        except:
            try:
                df = pd.DataFrame(data['accelerometer'])
                df1 = pd.json_normalize(df['data'])
                fs = sampling_rate(df1, df)
            except:
                df = pd.DataFrame(data)
                df.drop(['metering'], axis = 1, inplace = True)
                df2 = pd.json_normalize(df['accelerometerData'])
                df2.columns = ['accelerometerData.x', 'accelerometerData.y', 'accelerometerData.z']
                df3 = pd.json_normalize(df['gyroscopeData'])
                df3.columns = ['gyroscopeData.x', 'gyroscopeData.y', 'gyroscopeData.z']
                df.drop(['accelerometerData', 'gyroscopeData'], axis = 1, inplace = True)
                df1 = pd.concat([df, df2, df3], axis = 1)
                fs = sampling_rate(df1)
        
    return df1, fs

def read_imu_gyro(files):
    with open(files, 'r') as f:
            data = json.load(f)
    try:
        df = pd.DataFrame(data)
        df1 = pd.json_normalize(df['current'])
        df1.drop(['metering'], axis = 1, inplace = True)
        fs = sampling_rate(df1)
    except:
        try:
            # print(files)
            df = pd.DataFrame(data['gyroscope'])
            if len(df) == 0:
                return [], 0
            df1 = pd.json_normalize(df['current'])
            fs = sampling_rate(df1, df)
        except:
            try:
                df = pd.DataFrame(data['gyroscope'])
                df1 = pd.json_normalize(df['data'])
                fs = sampling_rate(df1, df)
            except:
                df = pd.DataFrame(data)
                df.drop(['metering'], axis = 1, inplace = True)
                df2 = pd.json_normalize(df['accelerometerData'])
                df2.columns = ['accelerometerData.x', 'accelerometerData.y', 'accelerometerData.z']
                df3 = pd.json_normalize(df['gyroscopeData'])
                df3.columns = ['gyroscopeData.x', 'gyroscopeData.y', 'gyroscopeData.z']
                df.drop(['accelerometerData', 'gyroscopeData'], axis = 1, inplace = True)
                df1 = pd.concat([df, df2, df3], axis = 1)
                fs = sampling_rate(df1)
        
    return df1, fs

# def read_test_files(file):
#     with open(file, 'r') as f:
#         data = json.load(f)
        
#     # meta = data['csv']
#     # s_start = meta['sessionStart']
#     # s_end = meta['sessionEnd']
#     # duration = meta["sessionTimeInSeconds"]
#     # sid = meta["sessionId"]
#     # sname = meta["sessionName"]
#     # print(data)
    
#     try:
#         df = pd.DataFrame(data['accelerometer'])
#         if len(df) == 0:
#             return [], 0
#         # print(df.head)
#         df1 = pd.json_normalize(df['current'])
# #     df1.drop(['metering'], axis = 1, inplace = True)
    
# #     print(df1.head())
#     except:
#         df = pd.DataFrame(data['accelerometer'])
#         df1 = pd.json_normalize(df['data'])
#     fs = sampling_rate(df1, df)

#     return df1, fs

def resample_data(data, fs, target_sampling_rate):
    x_or = data['x'].values
    y_or = data['y'].values
    z_or = data['z'].values
#     y_or, z_or = [], [], []
#     for elememt in data:
#         x_or.append(elememt["data"]["x"])
#         y_or.append(elememt["data"]["y"])
#         z_or.append(elememt["data"]["z"])

    if fs == target_sampling_rate:
        x = x_or
        y = y_or
        z = z_or
    else:
        x = resample(x_or, round(len(x_or)/fs*target_sampling_rate))
        y = resample(y_or, round(len(y_or)/fs*target_sampling_rate))
        z = resample(z_or, round(len(z_or)/fs*target_sampling_rate))

    return z

def resample_data_mindfulness(data, fs, target_fs = 100):
    data = resample(data, round(len(data)/fs*target_fs))
    return data

def get_id(files):
    df1, fs, s_start, s_end, duration, sid, sname = read_test_files(files)

    return sid

def data_making_rr(files, target_sampling_rate = 10): 
    df1, fs = read_imu(files)
#     print(df1.head())
#     df1 = df1.values
    if len(df1) == 0:
        return [] , 0
    data = resample_data(df1, fs, target_sampling_rate)
    return data, fs

def data_making_gyro(files, target_sampling_rate = 100): 
    df1, fs = read_imu_gyro(files)
#     print(df1.head())
#     df1 = df1.values
    if len(df1) == 0:
        return [] , 0
    data = resample_data_mindfulness(df1, fs, target_sampling_rate)
    return data, fs

def data_making(files, target_sampling_rate = 100): 
    df1, fs = read_imu(files)
#     print(df1.head())
#     df1 = df1.values
    if len(df1) == 0:
        return [] , 0
    data = resample_data_mindfulness(df1, fs, target_sampling_rate)
    
#     df_rr = pd.read_csv(bpm_filename, index_col = 0)
#     df_rr = df_rr.reset_index()
#     respiration_rate = df_rr['breathing_rate [rpm](/api/datatype/33/)']
    
#     if len(respiration_rate) < len(data)/target_sampling_rate:
#         data = data[:int(len(respiration_rate)*target_sampling_rate)]
#     else:
#         respiration_rate = respiration_rate[:int(len(data)/target_sampling_rate)]


    return data, fs

def read_all_subdir(root_dir):
    all_acc_data = []
    all_sids = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
    # print("Current directory:", dirpath)

    # for dirname in dirnames:
    #     print("Subdirectory:", os.path.join(dirpath, dirname))

        for filename in filenames:
            if filename.endswith('accelerometer.json') or filename.endswith('accelerometer_data.json'):
                full_file = os.path.join(dirpath, filename)
                # sid = filename.split('__')[1].split('-')[1]
                sid = filename.split('-')[-2]
                all_sids.append(sid)
                all_acc_data.append(full_file)

                
    return all_acc_data, all_sids

def read_yaml(filepath):
    with open(filepath, 'r') as file:
        data = yaml.safe_load(file)
    return data


def munchify_dict(raw_dict):
    for k, v in raw_dict.items():
        if isinstance(v, dict):
            raw_dict[k] = munchify_dict(v)
    return Munch(raw_dict)

def load_data(dataset, config, shuffle=False):
    batch_size = config.training.batch_size
    sampler = dataset.sampler
    if sampler is not None:
        loader = DataLoader(
            dataset = dataset,
            # sampler=sampler,
            batch_size=batch_size,
            shuffle=True
        )
    else:
        loader = DataLoader(
            dataset = dataset,
            batch_size=batch_size
        )
    return loader

class Pipeline():
    """ Pre-process Pipeline Class : callable """
    def __init__(self):
        super().__init__()

    def __call__(self, instance):
        raise NotImplementedError


class Preprocess4Normalization(Pipeline):
    """ Pre-processing steps for pretraining transformer """
    def __init__(self, config, norm_acc=True, norm_mag=True, gamma=1.0):
        super().__init__()
        self.mean_ = config.stat.mean
        self.std_ = config.stat.std
        self.norm_acc = norm_acc
        self.norm_mag = norm_mag
        self.eps = 1e-5
        self.gamma = gamma

    def __call__(self, instance):
        instance_new = instance.copy()
        instance_new = (instance_new-self.mean_)/self.std_
        # if instance_new.shape[1] >= 6 and self.norm_acc:
        #     instance_new[:, :3] = instance_new[:, :3] / self.acc_norm
        # if instance_new.shape[1] == 9 and self.norm_mag:
        #     mag_norms = np.linalg.norm(instance_new[:, 6:9], axis=1) + self.eps
        #     mag_norms = np.repeat(mag_norms.reshape(mag_norms.size, 1), 3, axis=1)
        #     instance_new[:, 6:9] = instance_new[:, 6:9] / mag_norms * self.gamma
        return instance_new
    
class Preprocess4Normalization_v2(Pipeline):
    """ Pre-processing steps for pretraining transformer """
    def __init__(self, config, norm_acc=True, norm_mag=True, gamma=1.0):
        super().__init__()
        self.axmean_ = config.stat.axmean
        self.axstd_ = config.stat.axstd
        self.aymean_ = config.stat.aymean
        self.aystd_ = config.stat.aystd
        self.azmean_ = config.stat.azmean
        self.azstd_ = config.stat.azstd
        self.gxmean_ = config.stat.gxmean
        self.gxstd_ = config.stat.gxstd
        self.gymean_ = config.stat.gymean
        self.gystd_ = config.stat.gystd
        self.gzmean_ = config.stat.gzmean
        self.gzstd_ = config.stat.gzstd
        self.norm_acc = norm_acc
        self.norm_mag = norm_mag
        self.eps = 1e-5
        self.gamma = gamma

    def __call__(self, instance):
        if torch.is_tensor(instance):
            instance_new = instance.clone()
        else:
            instance_new = instance.copy()
        # for in range(instance_new.shape[-1]):
        instance_new[:, 0] = (instance_new[:, 0]-self.axmean_)/self.axstd_
        instance_new[:, 1] = (instance_new[:, 1]-self.aymean_)/self.aystd_
        instance_new[:, 2] = (instance_new[:, 2]-self.azmean_)/self.azstd_
        instance_new[:, 3] = (instance_new[:, 3]-self.gxmean_)/self.gxstd_
        instance_new[:, 4] = (instance_new[:, 4]-self.gymean_)/self.gystd_
        instance_new[:, 5] = (instance_new[:, 5]-self.gzmean_)/self.gzstd_
        # if instance_new.shape[1] >= 6 and self.norm_acc:
        #     instance_new[:, :3] = instance_new[:, :3] / self.acc_norm
        # if instance_new.shape[1] == 9 and self.norm_mag:
        #     mag_norms = np.linalg.norm(instance_new[:, 6:9], axis=1) + self.eps
        #     mag_norms = np.repeat(mag_norms.reshape(mag_norms.size, 1), 3, axis=1)
        #     instance_new[:, 6:9] = instance_new[:, 6:9] / mag_norms * self.gamma
        return instance_new