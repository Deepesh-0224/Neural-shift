"""
Task 4: Part-of-Speech (POS) Tagging using RNN with GloVe Embeddings

This task performs POS tagging on sentences, predicting the part-of-speech tag for each word
using a Recurrent Neural Network (RNN/LSTM) with GloVe word embeddings.

Components:
- GloVe embeddings: Pre-trained 200-dimensional word vectors
- LSTM layer: 128 units for sequence processing
- CRF or Classification layer: Predict POS tag for each word

Dataset: Team_14_POS (CSV with Sentence and Tags columns)
Output: Accuracy, Tag Accuracies, Classification Report
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import os
import sys

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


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


# GloVe path
glove_path = 'glove.6B.200d.txt'
if not os.path.exists(glove_path):
    print("Error: GloVe embeddings not found!")
    print("Please run: python utils/download_glove.py")
    print("Or manually download from: https://nlp.stanford.edu/projects/glove/")
    sys.exit(1)

glove_embeddings = load_glove_embeddings(glove_path)
embedding_dim = 200


# Tokenize
def tokenize(text):
    """
    Tokenize text by splitting on whitespace.
    
    Args:
        text: Input text string
        
    Returns:
        List of tokens
    """
    return [w.lower() for w in text.split()]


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

# Load POS dataset
data_dir = os.path.join('data', 'Team_14_POS')
train_csv = os.path.join(data_dir, 'train.csv')
test_csv = os.path.join(data_dir, 'test.csv')

if not os.path.exists(train_csv) or not os.path.exists(test_csv):
    print(f"Error: Dataset not found at {data_dir}")
    print("Please follow the setup instructions in data/README.md")
    exit(1)

print(f"\nLoading POS data from {data_dir}...")
train_df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)

print(f"Training samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")


# Collect all tags
all_tags = set()
for _, row in train_df.iterrows():
    tags = row['Tags'].split()
    all_tags.update(tags)
for _, row in test_df.iterrows():
    tags = row['Tags'].split()
    all_tags.update(tags)

tag_to_idx = {tag: i for i, tag in enumerate(sorted(all_tags))}
tag_to_idx['<pad>'] = len(tag_to_idx)
idx_to_tag = {idx: tag for tag, idx in tag_to_idx.items()}

print(f"Number of unique tags: {len(tag_to_idx)}")
print(f"Tags: {sorted(all_tags)}")


# Preprocess
def preprocess_pos(df):
    """
    Preprocess POS data: tokenize and convert to indices.
    
    Args:
        df: Pandas DataFrame with 'Sentence' and 'Tags' columns
        
    Returns:
        texts: List of token indices sequences
        tag_seqs: List of tag indices sequences
    """
    texts = []
    tag_seqs = []
    for _, row in df.iterrows():
        sentence = row['Sentence']
        tags = row['Tags'].split()
        words = tokenize(sentence)
        
        # Skip if mismatch between words and tags
        if len(words) != len(tags):
            print(f"Skipping: word/tag mismatch - {sentence}")
            continue
        
        indices = [vocab.get(word, vocab['<unk>']) for word in words]
        tag_indices = [tag_to_idx[tag] for tag in tags]
        texts.append(indices)
        tag_seqs.append(tag_indices)
    
    return texts, tag_seqs


print("Preprocessing data...")
train_texts, train_tags = preprocess_pos(train_df)
test_texts, test_tags = preprocess_pos(test_df)

print(f"Training sequences: {len(train_texts)}")
print(f"Test sequences: {len(test_texts)}")


# Pad
max_len = max(len(t) for t in train_texts + test_texts)
print(f"Max sequence length: {max_len}")


def pad_sequences(sequences, maxlen, pad_val):
    """
    Pad sequences to fixed length.
    
    Args:
        sequences: List of sequences
        maxlen: Maximum length
        pad_val: Padding value
        
    Returns:
        Numpy array of padded sequences
    """
    padded = []
    for seq in sequences:
        if len(seq) < maxlen:
            seq += [pad_val] * (maxlen - len(seq))
        else:
            seq = seq[:maxlen]
        padded.append(seq)
    return np.array(padded)


train_texts = pad_sequences(train_texts, max_len, vocab['<pad>'])
train_tags = pad_sequences(train_tags, max_len, tag_to_idx['<pad>'])
test_texts = pad_sequences(test_texts, max_len, vocab['<pad>'])
test_tags = pad_sequences(test_tags, max_len, tag_to_idx['<pad>'])

print(f"Padded sequence shape: {train_texts.shape}")


class POSDataset(Dataset):
    """PyTorch Dataset for POS tagging."""
    
    def __init__(self, texts, tags):
        self.texts = torch.tensor(texts, dtype=torch.long)
        self.tags = torch.tensor(tags, dtype=torch.long)

    def __len__(self):
        return len(self.tags)

    def __getitem__(self, idx):
        return self.texts[idx], self.tags[idx]


# Create datasets and dataloaders
train_dataset = POSDataset(train_texts, train_tags)
test_dataset = POSDataset(test_texts, test_tags)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)


class POSRNN(nn.Module):
    """
    POS tagging using LSTM with GloVe embeddings.
    
    Architecture:
    - Embedding layer: Pre-trained GloVe embeddings
    - LSTM layer: 128 hidden units, bidirectional
    - Fully connected: Output layer for tag classification
    """
    
    def __init__(self, embedding_matrix, num_tags, hidden_dim=128):
        super(POSRNN, self).__init__()
        num_embeddings, embedding_dim = embedding_matrix.shape
        
        # Pre-trained embedding layer
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix))
        self.embedding.weight.requires_grad = False
        
        # Bidirectional LSTM layer
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        
        # Fully connected layer (bidirectional, so 2*hidden_dim input)
        self.fc = nn.Linear(hidden_dim * 2, num_tags)

    def forward(self, text):
        """Forward pass through the network."""
        embedded = self.embedding(text)
        lstm_out, _ = self.lstm(embedded)
        output = self.fc(lstm_out)
        return output


# Create model
print("\nInitializing POSRNN...")
num_tags = len(tag_to_idx)
model = POSRNN(embedding_matrix, num_tags).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=tag_to_idx['<pad>'])
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
print("Starting training...")
epochs = 20
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    batch_count = 0
    
    for texts, tags in train_loader:
        texts = texts.to(device)
        tags = tags.to(device)
        
        optimizer.zero_grad()
        outputs = model(texts)
        # Reshape for cross entropy: (batch * seq_len, num_tags)
        loss = criterion(outputs.view(-1, num_tags), tags.view(-1))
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
all_preds_tags = []

with torch.no_grad():
    for texts, tags in test_loader:
        texts = texts.to(device)
        outputs = model(texts)
        preds = torch.argmax(outputs, dim=2).cpu().numpy()
        
        # Flatten predictions and tags (excluding padding)
        for pred_seq, tag_seq in zip(preds, tags.numpy()):
            for pred, tag in zip(pred_seq, tag_seq):
                if tag != tag_to_idx['<pad>']:  # Ignore padding
                    all_preds.append(pred)
                    all_labels.append(tag)
                    all_preds_tags.append(idx_to_tag[pred])

# Metrics
accuracy = accuracy_score(all_labels, all_preds)
print(f"\n{'='*60}")
print(f"Overall Accuracy: {accuracy:.4f}")
print(f"{'='*60}")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=sorted(all_tags)))

# Per-tag accuracy
print("\nPer-Tag Accuracy:")
tag_accuracies = {}
for tag in sorted(all_tags):
    tag_idx = tag_to_idx[tag]
    mask = np.array(all_labels) == tag_idx
    if mask.sum() > 0:
        tag_acc = np.mean(np.array(all_preds)[mask] == tag_idx)
        tag_accuracies[tag] = tag_acc
        print(f"  {tag}: {tag_acc:.4f} ({mask.sum()} samples)")

print(f"\n{'='*60}")
print("Task 4 Complete")
print(f"{'='*60}")
