import torch.nn as nn

class DFNN(nn.Module):
    """Deep Feedforward Neural Network for Task 3 classification[cite: 2]."""
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.net(x)