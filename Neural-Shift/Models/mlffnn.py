import torch
import torch.nn as nn

class MLFFNN(nn.Module):
    """Standard MLFFNN used in Task 1[cite: 2]."""
    def __init__(self, input_dim=36, hidden1=20, hidden2=10, num_classes=5):
        super(MLFFNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.fc1(x))
        x = self.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

class MLFFNN_NoNorm(nn.Module):
    """Task 2 MLFFNN without normalization[cite: 2]."""
    def __init__(self, input_dim=36, num_classes=5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 20)
        self.fc2 = nn.Linear(20, 10)
        self.fc3 = nn.Linear(10, num_classes)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.fc1(x))
        x = self.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

class MLFFNN_LayerNorm(nn.Module):
    """Task 2 MLFFNN with Layer Normalization[cite: 2]."""
    def __init__(self, input_dim=36, num_classes=5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 20)
        self.ln1 = nn.LayerNorm(20)
        self.fc2 = nn.Linear(20, 10)
        self.ln2 = nn.LayerNorm(10)
        self.fc3 = nn.Linear(10, num_classes)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.fc1(x))
        x = self.ln1(x)
        x = self.tanh(self.fc2(x))
        x = self.ln2(x)
        x = self.fc3(x)
        return x

class MLFFNN_BatchNorm(nn.Module):
    """Task 2 MLFFNN with Batch Normalization[cite: 2]."""
    def __init__(self, input_dim=36, num_classes=5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 20)
        self.bn1 = nn.BatchNorm1d(20)
        self.fc2 = nn.Linear(20, 10)
        self.bn2 = nn.BatchNorm1d(10)
        self.fc3 = nn.Linear(10, num_classes)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.fc1(x))
        x = self.bn1(x)
        x = self.tanh(self.fc2(x))
        x = self.bn2(x)
        x = self.fc3(x)
        return x