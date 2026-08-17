import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

from models.mlffnn import MLFFNN_NoNorm, MLFFNN_LayerNorm, MLFFNN_BatchNorm
from utils.metrics import compute_confusion

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_data_2 = pd.read_csv('data/task2/train_data.csv', header=None).to_numpy().astype(np.float32)
train_label_2 = pd.read_csv('data/task2/train_label.csv', header=None).to_numpy().flatten().astype(np.int64)
test_data_2 = pd.read_csv('data/task2/test_data.csv', header=None).to_numpy().astype(np.float32)
test_label_2 = pd.read_csv('data/task2/test_label.csv', header=None).to_numpy().flatten().astype(np.int64)

batch_size = 64
train_loader = DataLoader(TensorDataset(torch.from_numpy(train_data_2), torch.from_numpy(train_label_2)), batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(TensorDataset(torch.from_numpy(test_data_2), torch.from_numpy(test_label_2)), batch_size=batch_size, shuffle=False)

torch.manual_seed(0)
_ref = MLFFNN_NoNorm()
initial_w1, initial_b1 = _ref.fc1.weight.data.clone(), _ref.fc1.bias.data.clone()
initial_w2, initial_b2 = _ref.fc2.weight.data.clone(), _ref.fc2.bias.data.clone()
initial_w3, initial_b3 = _ref.fc3.weight.data.clone(), _ref.fc3.bias.data.clone()

def train_model(model_class, lr=0.001, threshold=1e-4, max_epochs=500, seed=0):
    torch.manual_seed(seed)
    model = model_class().to(device)

    with torch.no_grad():
        model.fc1.weight.copy_(initial_w1.to(device))
        model.fc1.bias.copy_(initial_b1.to(device))
        model.fc2.weight.copy_(initial_w2.to(device))
        model.fc2.bias.copy_(initial_b2.to(device))
        model.fc3.weight.copy_(initial_w3.to(device))
        model.fc3.bias.copy_(initial_b3.to(device))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    losses, prev = [], None

    for epoch in range(1, max_epochs+1):
        model.train()
        total_loss, n_batches = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            loss = criterion(out, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        losses.append(avg_loss)
        if prev is not None and abs(prev - avg_loss) < threshold:
            break
        prev = avg_loss

    return model, losses, epoch

models = {"NoNorm": MLFFNN_NoNorm, "LayerNorm": MLFFNN_LayerNorm, "BatchNorm": MLFFNN_BatchNorm}
results = {}

for name, ModelClass in models.items():
    model, losses, epochs = train_model(ModelClass)
    results[name] = {"model": model, "losses": losses, "epochs": epochs}
    print(f"{name} Finished - Epochs: {epochs}, Final Loss: {losses[-1]:.6f}")
    
    train_cm = compute_confusion(model, train_loader, device)
    test_cm = compute_confusion(model, test_loader, device)
    print(f"{name} Train Acc: {np.trace(train_cm)/np.sum(train_cm):.4f}, Test Acc: {np.trace(test_cm)/np.sum(test_cm):.4f}")