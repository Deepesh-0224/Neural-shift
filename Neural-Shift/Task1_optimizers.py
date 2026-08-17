import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

from models.mlffnn import MLFFNN
from utils.metrics import compute_confusion

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_data_1 = pd.read_csv('data/task1/train_data.csv').to_numpy()
train_label_1 = pd.read_csv('data/task1/train_label.csv').to_numpy()
test_data_1 = pd.read_csv('data/task1/test_data.csv').to_numpy()
test_label_1 = pd.read_csv('data/task1/test_label.csv').to_numpy()
val_data_1 = pd.read_csv('data/task1/val_data.csv').to_numpy()
val_label_1 = pd.read_csv('data/task1/val_label.csv').to_numpy()

batch_size = 64
Xtr1 = torch.from_numpy(train_data_1).float()
ytr1 = torch.from_numpy(train_label_1).long().squeeze()
Xte1 = torch.from_numpy(test_data_1).float()
yte1 = torch.from_numpy(test_label_1).long().squeeze()
Xval1 = torch.from_numpy(val_data_1).float()
yval1 = torch.from_numpy(val_label_1).long().squeeze()

train_loader = DataLoader(TensorDataset(Xtr1, ytr1), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(TensorDataset(Xte1, yte1), batch_size=batch_size, shuffle=False)
val_loader = DataLoader(TensorDataset(Xval1, yval1), batch_size=batch_size, shuffle=False)

initial_weights_fc1 = np.random.randn(20, 36)
initial_weights_fc2 = np.random.randn(10, 20)
initial_weights_fc3 = np.random.randn(5, 10)

def train_model(optimizer_name, lr=0.01, threshold=1e-4, max_epochs=200):
    model = MLFFNN().to(device)
    model.fc1.weight.data = torch.from_numpy(initial_weights_fc1).float().to(device)
    model.fc2.weight.data = torch.from_numpy(initial_weights_fc2).float().to(device)
    model.fc3.weight.data = torch.from_numpy(initial_weights_fc3).float().to(device)
    nn.init.zeros_(model.fc1.bias)
    nn.init.zeros_(model.fc2.bias)
    nn.init.zeros_(model.fc3.bias)

    criterion = nn.CrossEntropyLoss()
    opts = {
        "delta": optim.SGD(model.parameters(), lr=lr),
        "gdr": optim.SGD(model.parameters(), lr=lr),
        "adagrad": optim.Adagrad(model.parameters(), lr=lr),
        "rmsprop": optim.RMSprop(model.parameters(), lr=lr),
        "adam": optim.Adam(model.parameters(), lr=lr)
    }
    optimizer = opts[optimizer_name]

    errors = []
    for epoch in range(max_epochs):
        total_loss = 0
        num_samples = 0
        for images, labels in train_loader:
            images, labels = images.to(device).float(), labels.to(device).long()
            output = model(images)
            loss = criterion(output, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            num_samples += images.size(0)

        avg_error = total_loss / num_samples
        errors.append(avg_error)
        if epoch > 0 and abs(errors[-1] - errors[-2]) < threshold:
            break

    return model, errors, epoch + 1

optimizers = ["delta", "gdr", "adagrad", "rmsprop", "adam"]
results = {}

for opt in optimizers:
    print(f"Training with {opt}")
    model, errors, epochs = train_model(opt)
    results[opt] = (model, errors, epochs)

for opt in optimizers:
    model = results[opt][0]
    print(f"\n{opt} Train CM:\n", compute_confusion(model, train_loader, device))
    print(f"{opt} Test CM:\n", compute_confusion(model, test_loader, device))

    plt.figure()
    plt.plot(results[opt][1])
    plt.title(f"{opt} - Avg Error vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Average Error")
    plt.savefig(f"task1_{opt}_loss.png")