import torch
from torchvision import datasets, transforms
import numpy as np
from jpeg import jpeg_compress

class CIFAR10Dataset(torch.utils.data.Dataset):
    def __init__(self, train=True, jpeg_quality=None):
        self.train = train
        self.jpeg_quality = jpeg_quality

        self.dataset = datasets.CIFAR10(
            root="./data",
            train=train,
            download=True,
            transform=transforms.ToTensor()
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        img = img.numpy().transpose(1, 2, 0)

        if (not self.train) and (self.jpeg_quality is not None):
            img = jpeg_compress(img, self.jpeg_quality)

        img = torch.tensor(img).permute(2, 0, 1).float()
        return img, label
