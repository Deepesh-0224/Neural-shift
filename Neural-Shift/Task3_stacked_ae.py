import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

from models.autoencoder import AutoEncoder
from models.dfnn import DFNN
from utils.metrics import compute_confusion

device = torch.device("cpu")
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)

X_unlabeled = pd.read_csv('data/task3/training_data_set_14_unlabeled.csv', header=None).to_numpy().astype(np.float32)
X_train = pd.read_csv('data/task3/training_data_set_14_labeled_data.csv', header=None).to_numpy().astype(np.float32)
y_train = pd.read_csv('data/task3/training_data_set_14_labeled_labels.csv', header=None).to_numpy().flatten().astype(np.int64)
X_test = pd.read_csv('data/task3/testing_data_set_14_data.csv', header=None).to_numpy().astype(np.float32)
y_test = pd.read_csv('data/task3/testing_data_set_14_labels.csv', header=None).to_numpy().flatten().astype(np.int64)

batch_size = 64
unlabeled_loader = DataLoader(TensorDataset(torch.tensor(X_unlabeled)), batch_size=batch_size, shuffle=True)
train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(TensorDataset(torch.tensor(X_test), torch.tensor(y_test)), batch_size=batch_size, shuffle=False)

def pretrain_autoencoder(model, loader, lr=0.001, threshold=1e-4, max_epochs=200):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    prev_loss = float('inf')
    for epoch in range(max_epochs):
        total_loss = 0
        for (x,) in loader:
            x = x.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        if abs(prev_loss - avg_loss) < threshold:
            break
        prev_loss = avg_loss
    return model

# Train Stacked Autoencoder (3 layers: 128, 64, 32)
ae1 = pretrain_autoencoder(AutoEncoder(X_train.shape[1], 128), unlabeled_loader)
encoded1 = torch.cat([ae1.encoder(x.to(device)).cpu() for (x,) in unlabeled_loader])

ae2 = pretrain_autoencoder(AutoEncoder(128, 64), DataLoader(TensorDataset(encoded1), batch_size=64, shuffle=True))
encoded2 = torch.cat([ae2.encoder(x.to(device)).cpu() for (x,) in DataLoader(TensorDataset(encoded1), batch_size=64)])

ae3 = pretrain_autoencoder(AutoEncoder(64, 32), DataLoader(TensorDataset(encoded2), batch_size=64, shuffle=True))

def train_classifier(model, train_loader, lr=0.001, threshold=1e-4, max_epochs=200):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    prev_loss, losses = float('inf'), []
    for epoch in range(max_epochs):
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        losses.append(avg_loss)
        if abs(prev_loss - avg_loss) < threshold:
            break
        prev_loss = avg_loss
    return model, losses

# Baseline DFNN
torch.manual_seed(seed)
baseline, _ = train_classifier(DFNN(X_train.shape[1], len(np.unique(y_train))), train_loader)

# Pretrained DFNN initialization
torch.manual_seed(seed)
pretrained = DFNN(X_train.shape[1], len(np.unique(y_train)))
pretrained.net[0].weight.data = ae1.encoder[0].weight.data.clone()
pretrained.net[0].bias.data = ae1.encoder[0].bias.data.clone()
pretrained.net[2].weight.data = ae2.encoder[0].weight.data.clone()
pretrained.net[2].bias.data = ae2.encoder[0].bias.data.clone()
pretrained.net[4].weight.data = ae3.encoder[0].weight.data.clone()
pretrained.net[4].bias.data = ae3.encoder[0].bias.data.clone()

pretrained, _ = train_classifier(pretrained, train_loader)

print("Baseline Test CM:\n", compute_confusion(baseline, test_loader, device))
print("Pretrained Test CM:\n", compute_confusion(pretrained, test_loader, device))