import torch
from torch.utils.data import Dataset

class Volume_diff_Dataset(Dataset):
    def __init__(self, volume_data, train_idxs): 
        self.data = volume_data
        self.columns_idx = train_idxs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        from data_processing.data_utils import make_volume_diff_matrix
        return make_volume_diff_matrix(self.data[idx], self.columns_idx)
    

class Train_Test_Dataset(Dataset):
    def __init__(self, trainOrtest_data):
        self.for_q = trainOrtest_data[0]
        self.for_k = trainOrtest_data[1]
        self.for_v = trainOrtest_data[2]
        self.labels = trainOrtest_data[-1]

    def __len__(self):
        return len(self.for_q)

    def __getitem__(self, idx):
        for_q = self.for_q[idx]
        for_k = self.for_k[idx]
        for_v = self.for_v[idx]
        label = self.labels[idx]
        return [for_q, for_k, for_v, label] 