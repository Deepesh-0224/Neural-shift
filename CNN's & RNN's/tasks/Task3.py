"""
Task 3: Sentiment Analysis using RNN with GloVe Embeddings

This task performs sentiment analysis on tweets, classifying them as Positive or Negative
using a Recurrent Neural Network (RNN/LSTM) with GloVe word embeddings.

Components:
- GloVe embeddings: Pre-trained 200-dimensional word vectors
- LSTM layer: 128 units for sequence processing
- Classification: Binary classification (Positive/Negative)

Dataset: Team_14_sentiment (CSV with tweet and sentiment columns)
Output: Accuracy, Classification Report, Confusion Matrix
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import os
import sys

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def download_glove_if_needed():
    """Download GloVe embeddings if not present."""
    glove_path = 'glove.6B.200d.txt'
    if not os.path.exists(glove_path):
        print("GloVe embeddings not found!")
        print("Please run: python utils/download_glove.py")
        print("Or manually download from: https://nlp.stanford.edu/projects/glove/")
        sys.exit(1)
    return glove_path


# Download GloVe if not present
glove_path = download_glove_if_needed()

# Load GloVe embeddings
def load_glove_embeddings(glove_path):
    """
    Load pre-trained GloVe embeddings from file.
    
    Args:
        glove_path: Path to glove.6B.200d.txt file
        
    Returns:
        Dictionary mapping words to embedding vectors
    """
    print("Loading GloVe embeddings...")
    embeddings = {}
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embeddings[word] = vector
    print(f"Loaded {len(embeddings)} word embeddings")
    return embeddings


glove_embeddings = load_glove_embeddings(glove_path)
embedding_dim = 200

# Function to tokenize
def tokenize(text):
    """
    Tokenize text: remove special characters and convert to lowercase.
    
    Args:
        text: Input text string
        
    Returns:
        List of tokens
    """
    text = re.sub(r'[^\w\s]', '', text.lower())
    return text.split()


# Build vocab
print("Building vocabulary...")
vocab = {word: i+1 for i, word in enumerate(glove_embeddings.keys())}
vocab['<unk>'] = 0  # Unknown words
vocab['<pad>'] = len(vocab)  # Padding token

# Embedding matrix
embedding_matrix = np.zeros((len(vocab), embedding_dim))
for word, idx in vocab.items():
    if word in glove_embeddings:
        embedding_matrix[idx] = glove_embeddings[word]
    else:
        # Random embedding for <unk> and <pad>
        embedding_matrix[idx] = np.random.normal(scale=0.6, size=(embedding_dim,))

print(f"Vocabulary size: {len(vocab)}")

# Load sentiment dataset
data_dir = os.path.join('data', 'Team_14_sentiment')
train_csv = os.path.join(data_dir, 'train.csv')
test_csv = os.path.join(data_dir, 'test.csv')

if not os.path.exists(train_csv) or not os.path.exists(test_csv):
    print(f"Error: Dataset not found at {data_dir}")
    print("Please follow the setup instructions in data/README.md")
    exit(1)

print(f"\nLoading sentiment data from {data_dir}...")
train_df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)

print(f"Training samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")


# Preprocess
def preprocess_sentiment(df):
    """
    Preprocess sentiment data: tokenize and convert to indices.
    
    Args:
        df: Pandas DataFrame with 'tweet' and 'sentiment' columns
        
    Returns:
        texts: List of token indices sequences
        labels: List of binary labels (1 for Positive, 0 for Negative)
    """
    texts = []
    labels = []
    for _, row in df.iterrows():
        text = tokenize(row['tweet'])
        indices = [vocab.get(word, vocab['<unk>']) for word in text]
        texts.append(indices)
        labels.append(1 if row['sentiment'] == 'Positive' else 0)
    return texts, labels


print("Preprocessing data...")
train_texts, train_labels = preprocess_sentiment(train_df)
test_texts, test_labels = preprocess_sentiment(test_df)


# Pad sequences
max_len = max(len(t) for t in train_texts + test_texts)
print(f"Max sequence length: {max_len}")


def pad_sequences(sequences, maxlen):
    """
    Pad sequences to fixed length.
    
    Args:
        sequences: List of sequences
        maxlen: Maximum length
        
    Returns:
        Numpy array of padded sequences
    """
    padded = []
    for seq in sequences:
        if len(seq) < maxlen:
            seq += [vocab['<pad>']] * (maxlen - len(seq))
        else:
            seq = seq[:maxlen]
        padded.append(seq)
    return np.array(padded)


train_texts = pad_sequences(train_texts, max_len)
test_texts = pad_sequences(test_texts, max_len)

print(f"Padded sequence shape: {train_texts.shape}")


class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment analysis."""
    
    def __init__(self, texts, labels):
        self.texts = torch.tensor(texts, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]


# Create datasets and dataloaders
train_dataset = SentimentDataset(train_texts, train_labels)
test_dataset = SentimentDataset(test_texts, test_labels)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


class SentimentRNN(nn.Module):
    """
    Sentiment classification using LSTM with GloVe embeddings.
    
    Architecture:
    - Embedding layer: Pre-trained GloVe embeddings
    - LSTM layer: 128 hidden units
    - Fully connected: Output layer for binary classification
    """
    
    def __init__(self, embedding_matrix, hidden_dim=128):
        super(SentimentRNN, self).__init__()
        num_embeddings, embedding_dim = embedding_matrix.shape
        
        # Pre-trained embedding layer
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix))
        self.embedding.weight.requires_grad = False
        
        # LSTM layer
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        
        # Fully connected layer
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, text):
        """Forward pass through the network."""
        embedded = self.embedding(text)
        _, (hidden, _) = self.lstm(embedded)
        output = self.fc(hidden.squeeze(0))
        return self.sigmoid(output)


# Create model
print("\nInitializing SentimentRNN...")
model = SentimentRNN(embedding_matrix).to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
print("Starting training...")
epochs = 20
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    batch_count = 0
    
    for texts, labels in train_loader:
        texts = texts.to(device)
        labels = labels.float().unsqueeze(1).to(device)
        
        optimizer.zero_grad()
        outputs = model(texts)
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
    for texts, labels in test_loader:
        texts = texts.to(device)
        outputs = model(texts)
        preds = (outputs > 0.5).int().cpu().numpy().flatten()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

# Metrics
accuracy = accuracy_score(all_labels, all_preds)
print(f"\n{'='*60}")
print(f"Accuracy: {accuracy:.4f}")
print(f"{'='*60}")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=['Negative', 'Positive']))
print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_preds))

print(f"\n{'='*60}")
print("Task 3 Complete")
print(f"{'='*60}")
