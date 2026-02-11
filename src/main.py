import numpy as np
from dataset import CIFAR10Dataset
from model import SimpleCNN
from train import train_model
import torch

def run(use_scg, seed, jpeg_quality=None):
    train_set = CIFAR10Dataset(train=True)
    test_set = CIFAR10Dataset(train=False, jpeg_quality=jpeg_quality)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=64, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=64, shuffle=False
    )

    model = SimpleCNN(use_scg=use_scg)
    return train_model(model, train_loader, test_loader, seed)

if __name__ == "__main__":
    seeds = [0, 1, 2]

    print("\n=== CLEAN (MEAN ± STD) ===")
    for use_scg in [False, True]:
        accs = []
        for seed in seeds:
            accs.append(run(use_scg, seed))
        name = "SCG" if use_scg else "Baseline"
        print(f"{name}: {np.mean(accs):.2f} ± {np.std(accs):.2f}")

    print("\n=== JPEG Q=70 (MEAN ± STD) ===")
    for use_scg in [False, True]:
        accs = []
        for seed in seeds:
            accs.append(run(use_scg, seed, jpeg_quality=70))
        name = "SCG" if use_scg else "Baseline"
        print(f"{name}: {np.mean(accs):.2f} ± {np.std(accs):.2f}")
