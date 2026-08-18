"""
Task 2: Image Classification using Custom CNN

This task implements and trains a custom Convolutional Neural Network from scratch
for image classification on 5 different classes.

Architecture:
- Conv Layer 1: 3 -> 4 channels, 3x3 kernel
- Avg Pool 1: 2x2 kernel
- Conv Layer 2: 4 -> 8 channels, 3x3 kernel
- Avg Pool 2: 2x2 kernel
- Fully Connected: 8*56*56 -> num_classes

Dataset: team_14_image_dataset (5 classes)
Output: Accuracy, Classification Report, Confusion Matrix
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Paths
data_dir = os.path.join('data', 'team_14_image_dataset')
train_dir = os.path.join(data_dir, 'train')
test_dir = os.path.join(data_dir, 'test')

# Verify dataset exists
if not os.path.exists(train_dir) or not os.path.exists(test_dir):
    print(f"Error: Dataset not found at {data_dir}")
    print("Please follow the setup instructions in data/README.md")
    exit(1)

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize to 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load datasets
print("Loading datasets...")
train_dataset = ImageFolder(root=train_dir, transform=transform)
test_dataset = ImageFolder(root=test_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"Train samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")
print(f"Number of classes: {len(train_dataset.classes)}")


class SimpleCNN(nn.Module):
    """
    Simple Convolutional Neural Network for image classification.
    
    Architecture:
    - Conv1: 3 channels -> 4 channels, 3x3 kernel, no padding
    - Pool1: Average pooling 2x2
    - Conv2: 4 channels -> 8 channels, 3x3 kernel
    - Pool2: Average pooling 2x2
    - FC: Fully connected layer
    
    Input size: 224x224x3
    After Conv1: 224x224x4
    After Pool1: 112x112x4
    After Conv2: 112x112x8
    After Pool2: 56x56x8
    FC input: 8*56*56 = 25088
    """
    
    def __init__(self, num_classes=5):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 4, kernel_size=3, stride=1, padding=1)  # CL1
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)  # PL1
        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, stride=1, padding=1)  # CL2
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)  # PL2
        self.flatten = nn.Flatten()
        # Calculate the size after convs and pools
        # 224 -> conv1 (224) -> pool1 (112) -> conv2 (112) -> pool2 (56)
        # So 8 * 56 * 56 = 25088
        self.fc = nn.Linear(8 * 56 * 56, num_classes)

    def forward(self, x):
        """Forward pass through the network."""
        x = torch.relu(self.conv1(x))
        x = self.pool1(x)
        x = torch.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


# Create model
print("\nInitializing Custom CNN...")
model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
print("Starting training...")
epochs = 20
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    batch_count = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        batch_count += 1
    
    avg_loss = running_loss / batch_count
    print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}')

# Evaluation
print("\nEvaluating on test set...")
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# Metrics
accuracy = accuracy_score(all_labels, all_preds)
print(f"\n{'='*60}")
print(f"Accuracy: {accuracy:.4f}")
print(f"{'='*60}")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds))
print("\nConfusion Matrix:")
cm = confusion_matrix(all_labels, all_preds)
print(cm)

print(f"\n{'='*60}")
print("Task 2 Complete")
print(f"{'='*60}")
