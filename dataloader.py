import os
import numpy as np
import torch
from torch.utils.data import Dataset

class IMUDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        """
        Args:
            root_dir (str): path to dataset root
            split (str): 'train' or 'test'
            transform (callable, optional): optional transform on IMU data
        """
        self.data_dir = os.path.join(root_dir, split)
        self.transform = transform

        self.files = [
            f for f in os.listdir(self.data_dir)
            if f.endswith(".npy")
        ]
        # self.files.sort()  # deterministic ordering
        self.files.sort(key=lambda f: int(''.join(filter(str.isdigit, f))))


    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        filepath = os.path.join(self.data_dir, filename)

        # Load IMU data
        imu = np.load(filepath)  # shape: [T, C] or [C, T]

        # Extract label from filename: "1001_1.npy" → 1
        label = int(filename.split("_")[-1].replace(".npy", ""))

        # Convert to torch tensors
        imu = torch.from_numpy(imu).float()
        label = torch.tensor(label, dtype=torch.long)

        if self.transform:
            imu = self.transform[0](imu)

        return imu, label
