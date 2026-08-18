"""
Task 1: Image Classification using CNN Features + MLFFNN

This task extracts features from images using pre-trained models (VGG16 and GoogLeNet)
and uses these features to train a Multi-Layer Feedforward Neural Network (MLFFNN)
for image classification.

Models:
- VGG16: Extract 4096-dim features from pre-trained model
- GoogLeNet: Extract features from pre-trained model
- MLFFNN: 3-layer feedforward network with dropout

Dataset: team_14_image_dataset (5 classes)
Output: Accuracy, Classification Report, Confusion Matrix
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.models as models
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

# Transforms for VGG16 and GoogLeNet (224x224)
vgg_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

googlenet_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load datasets
vgg_train_dataset = ImageFolder(root=train_dir, transform=vgg_transform)
vgg_test_dataset = ImageFolder(root=test_dir, transform=vgg_transform)

googlenet_train_dataset = ImageFolder(root=train_dir, transform=googlenet_transform)
googlenet_test_dataset = ImageFolder(root=test_dir, transform=googlenet_transform)

# Data loaders
batch_size = 32
vgg_train_loader = DataLoader(vgg_train_dataset, batch_size=batch_size, shuffle=False)
vgg_test_loader = DataLoader(vgg_test_dataset, batch_size=batch_size, shuffle=False)

googlenet_train_loader = DataLoader(googlenet_train_dataset, batch_size=batch_size, shuffle=False)
googlenet_test_loader = DataLoader(googlenet_test_dataset, batch_size=batch_size, shuffle=False)


def extract_features(model, dataloader):
    """
    Extract features from images using a pre-trained model.
    
    Args:
        model: Pre-trained model to extract features from
        dataloader: DataLoader for images
        
    Returns:
        features: Numpy array of extracted features
        labels: Numpy array of labels
    """
    model.eval()
    features = []
    labels = []
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            features.append(outputs.cpu().numpy())
            labels.append(targets.numpy())
    features = np.concatenate(features)
    labels = np.concatenate(labels)
    return features, labels


# Load pre-trained models
print("Loading pre-trained VGG16...")
vgg_model = models.vgg16(pretrained=True)
vgg_model.classifier = nn.Identity()  # Remove classifier, keep features only
vgg_model = vgg_model.to(device)

print("Loading pre-trained GoogLeNet...")
googlenet_model = models.googlenet(pretrained=True, aux_logits=True)
googlenet_model.aux_logits = False
googlenet_model.fc = nn.Identity()  # Remove classifier, keep features only
googlenet_model = googlenet_model.to(device)

# Extract features for VGG
print("\nExtracting features with VGG16...")
vgg_train_features, vgg_train_labels = extract_features(vgg_model, vgg_train_loader)
vgg_test_features, vgg_test_labels = extract_features(vgg_model, vgg_test_loader)
print(f"VGG16 features shape: {vgg_train_features.shape}")

# Extract features for GoogLeNet
print("\nExtracting features with GoogLeNet...")
googlenet_train_features, googlenet_train_labels = extract_features(googlenet_model, googlenet_train_loader)
googlenet_test_features, googlenet_test_labels = extract_features(googlenet_model, googlenet_test_loader)
print(f"GoogLeNet features shape: {googlenet_train_features.shape}")


class MLFFNN(nn.Module):
    """
    Multi-Layer Feedforward Neural Network for classification.
    
    Architecture:
    - Input layer: variable size
    - Hidden layer 1: 512 units with ReLU
    - Hidden layer 2: 256 units with ReLU
    - Output layer: num_classes units
    - Dropout: 0.5 between layers
    """
    
    def __init__(self, input_size, hidden1, hidden2, num_classes):
        super(MLFFNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def train_and_evaluate(train_features, train_labels, test_features, test_labels, model_name):
    """
    Train MLFFNN on extracted features and evaluate on test set.
    
    Args:
        train_features: Training features from CNN
        train_labels: Training labels
        test_features: Test features from CNN
        test_labels: Test labels
        model_name: Name of the feature extractor (for printing)
    """
    print(f"\n{'='*60}")
    print(f"Training MLFFNN with {model_name} features")
    print(f"{'='*60}")
    
    # Convert to tensors
    train_X = torch.tensor(train_features, dtype=torch.float32)
    train_y = torch.tensor(train_labels, dtype=torch.long)
    test_X = torch.tensor(test_features, dtype=torch.float32)
    test_y = torch.tensor(test_labels, dtype=torch.long)
    
    # Create model
    input_size = train_features.shape[1]
    num_classes = len(np.unique(train_labels))
    model = MLFFNN(input_size, 512, 256, num_classes).to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    epochs = 50
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        train_X_device = train_X.to(device)
        train_y_device = train_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(train_X_device)
        loss = criterion(outputs, train_y_device)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}')
    
    # Evaluation
    print("\nEvaluating on test set...")
    model.eval()
    test_X_device = test_X.to(device)
    
    with torch.no_grad():
        outputs = model(test_X_device)
        _, preds = torch.max(outputs, 1)
        preds = preds.cpu().numpy()
    
    # Metrics
    accuracy = accuracy_score(test_y, preds)
    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(test_y, preds))
    print("\nConfusion Matrix:")
    print(confusion_matrix(test_y, preds))
    
    return accuracy, preds


# Train and evaluate for both models
vgg_acc, vgg_preds = train_and_evaluate(
    vgg_train_features, vgg_train_labels, 
    vgg_test_features, vgg_test_labels, 
    "VGG16"
)

googlenet_acc, googlenet_preds = train_and_evaluate(
    googlenet_train_features, googlenet_train_labels, 
    googlenet_test_features, googlenet_test_labels, 
    "GoogLeNet"
)

# Summary
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"VGG16 + MLFFNN Accuracy: {vgg_acc:.4f}")
print(f"GoogLeNet + MLFFNN Accuracy: {googlenet_acc:.4f}")
