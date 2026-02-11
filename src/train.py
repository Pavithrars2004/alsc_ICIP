import torch
import torch.optim as optim
import torch.nn as nn
import random
import numpy as np

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            _, pred = out.max(1)
            total += y.size(0)
            correct += pred.eq(y).sum().item()
    model.train()
    return 100 * correct / total

def train_model(model, train_loader, test_loader, seed, epochs=20):
    set_seed(seed)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_test_acc = 0.0

    for epoch in range(epochs):
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

        test_acc = evaluate(model, test_loader)
        best_test_acc = max(best_test_acc, test_acc)

    return best_test_acc
