import numpy as np
import torch
from torch.utils.data import Dataset


class FashionNPZDataset(Dataset):
    def __init__(self, npz_path):
        data = np.load(npz_path)
        self.images = data['images']
        self.labels = data['labels'].astype(np.int64)
        if self.images.ndim == 3:
            self.images = self.images[:, None, :, :]
        if self.images.shape[1:] != (1, 28, 28):
            raise ValueError(f'Expected [N,1,28,28], got {self.images.shape}')

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].astype(np.float32) / 255.0)
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return image, label
