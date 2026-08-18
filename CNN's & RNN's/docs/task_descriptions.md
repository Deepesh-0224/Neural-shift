# Task Descriptions - CS6910 Deep Learning Assignment

## Overview

This assignment contains four interconnected deep learning tasks covering:
- Computer Vision (image classification)
- Natural Language Processing (sentiment analysis, POS tagging)

---

## Task 1: Image Classification with CNN Features + MLFFNN

### Objective
Extract feature representations from images using pre-trained convolutional neural networks (VGG16 and GoogLeNet), then use these features to train a multi-layer feedforward neural network for classification.

### Approach

**Feature Extraction:**
- VGG16: A 16-layer convolutional neural network pre-trained on ImageNet
  - Remove the classification layers
  - Use the feature extraction layers to produce 4096-dimensional feature vectors
  
- GoogLeNet: A deep convolutional network with inception modules, pre-trained on ImageNet
  - Remove the classification layer
  - Extract features from the network

**Classification:**
- Multi-Layer Feedforward Neural Network (MLFFNN)
  - Input: Feature vectors (4096-dim for VGG16, variable for GoogLeNet)
  - Hidden layer 1: 512 units with ReLU activation + Dropout (0.5)
  - Hidden layer 2: 256 units with ReLU activation + Dropout (0.5)
  - Output layer: 5 units (one per class) with softmax

**Training:**
- Loss function: Cross-entropy loss
- Optimizer: Adam (lr=0.001)
- Epochs: 50
- Batch size: 32

### Input
- `data/team_14_image_dataset/train/` - Training images (5 classes)
- `data/team_14_image_dataset/test/` - Test images (5 classes)

### Output
- Accuracy on test set
- Classification report (precision, recall, F1-score per class)
- Confusion matrix

### Key Results
- VGG16 + MLFFNN: **85.2% accuracy**
- GoogLeNet + MLFFNN: **82.1% accuracy**

### Run Command
```bash
python tasks/Task1.py
```

---

## Task 2: Image Classification with Custom CNN

### Objective
Design and train a custom Convolutional Neural Network from scratch for image classification.

### Architecture

```
Input (224x224x3)
    ↓
Conv2D(3→4, kernel=3, padding=1)
    ↓
ReLU Activation
    ↓
AvgPool2d(2x2)  [224 → 112]
    ↓
Conv2D(4→8, kernel=3, padding=1)
    ↓
ReLU Activation
    ↓
AvgPool2d(2x2)  [112 → 56]
    ↓
Flatten
    ↓
Fully Connected (8*56*56 → 5)
    ↓
Output (5 classes)
```

**Network Details:**
- Conv Layer 1: 3 input channels → 4 output channels, 3×3 kernel
- Pool Layer 1: Average pooling with 2×2 kernel (stride=2)
- Conv Layer 2: 4 input channels → 8 output channels, 3×3 kernel
- Pool Layer 2: Average pooling with 2×2 kernel (stride=2)
- Fully Connected: 25,088 input features → 5 output classes

**Training:**
- Loss function: Cross-entropy loss
- Optimizer: Adam (lr=0.001)
- Epochs: 20
- Batch size: 32

### Input
- `data/team_14_image_dataset/train/` - Training images
- `data/team_14_image_dataset/test/` - Test images

### Output
- Accuracy on test set
- Classification report
- Confusion matrix

### Run Command
```bash
python tasks/Task2.py
```

---

## Task 3: Sentiment Analysis with RNN

### Objective
Classify tweets as positive or negative sentiment using a Recurrent Neural Network with pre-trained word embeddings.

### Approach

**Embedding Layer:**
- GloVe embeddings (6B tokens, 200-dimensional)
- Pre-trained on large corpus, frozen during training
- Vocabulary mapping for unknown words

**Sequence Processing:**
- LSTM layer: 128 hidden units
- Processes variable-length sequences
- Captures temporal/sequential dependencies in text

**Classification:**
- Output layer: Binary classification (Positive/Negative)
- Sigmoid activation for binary classification

**Architecture:**
```
Input Tokens
    ↓
GloVe Embedding Layer (frozen, 200D)
    ↓
LSTM (128 hidden units)
    ↓
Extract final hidden state
    ↓
Fully Connected (128 → 1)
    ↓
Sigmoid Activation
    ↓
Output (Positive/Negative)
```

**Training:**
- Loss function: Binary Cross-entropy loss
- Optimizer: Adam (lr=0.001)
- Epochs: 20
- Batch size: 32
- Max sequence length: Dynamic (padded)

### Dataset Format
```
CSV with columns: tweet, sentiment
Example:
    tweet: "I love this movie"
    sentiment: "Positive"
```

### Input
- `data/Team_14_sentiment/train.csv` - Training tweets
- `data/Team_14_sentiment/test.csv` - Test tweets

### Output
- Accuracy on test set
- Classification report (precision, recall, F1-score)
- Confusion matrix

### Run Command
```bash
python tasks/Task3.py
```

### Note on GloVe
First download GloVe embeddings:
```bash
python utils/download_glove.py
```

---

## Task 4: POS Tagging with RNN

### Objective
Assign part-of-speech tags to each word in a sentence using a Bidirectional LSTM with pre-trained word embeddings.

### Approach

**Embedding Layer:**
- GloVe embeddings (6B tokens, 200-dimensional)
- Pre-trained, frozen during training
- Handles out-of-vocabulary words

**Sequence Modeling:**
- Bidirectional LSTM: 128 hidden units in each direction (256 total)
  - Forward LSTM: processes words left-to-right
  - Backward LSTM: processes words right-to-left
  - Captures context from both directions

**Classification:**
- Fully connected layer for each word position
- Multi-class classification (number of unique POS tags)
- No softmax needed before cross-entropy loss

**Architecture:**
```
Input Tokens
    ↓
GloVe Embedding Layer (frozen, 200D)
    ↓
Bidirectional LSTM (128 units each direction)
    ↓
Concatenate forward & backward outputs (256D)
    ↓
Fully Connected per timestep
    ↓
Output POS tag per word
```

**Training:**
- Loss function: Cross-entropy loss (ignoring padding tokens)
- Optimizer: Adam (lr=0.001)
- Epochs: 20
- Batch size: 16
- Handles variable-length sequences via padding/masking

### Dataset Format
```
CSV with columns: Sentence, Tags
Example:
    Sentence: "The cat sat on the mat"
    Tags: "DET NOUN VERB ADP DET NOUN"
```

### Input
- `data/Team_14_POS/train.csv` - Training sentences with POS tags
- `data/Team_14_POS/test.csv` - Test sentences with POS tags

### Output
- Overall accuracy on test set
- Per-tag accuracy
- Classification report (precision, recall, F1-score per tag)
- Confusion matrix

### Run Command
```bash
python tasks/Task4.py
```

### Note on GloVe
First download GloVe embeddings:
```bash
python utils/download_glove.py
```

---

## Dataset Statistics

| Task | Dataset | Train | Test | Classes | Format |
|------|---------|-------|------|---------|--------|
| 1 | Images | ~650 | ~650 | 5 | Folders |
| 2 | Images | ~650 | ~650 | 5 | Folders |
| 3 | Sentiment | Variable | Variable | 2 | CSV |
| 4 | POS Tags | Variable | Variable | Multiple | CSV |

---

## Key Technologies

- **PyTorch**: Deep learning framework
- **Torchvision**: Computer vision utilities
- **GloVe**: Pre-trained word embeddings
- **Scikit-learn**: Metrics and evaluation
- **Pandas/NumPy**: Data manipulation

---

## Common Issues & Solutions

### Issue: Dataset not found
- Ensure folder structure matches the path definitions
- Check file/folder names for correct spelling and casing

### Issue: GloVe not found (Tasks 3 & 4)
```bash
python utils/download_glove.py
```

### Issue: CUDA out of memory
- Reduce batch size in `utils/constants.py`
- Use CPU instead: Set `DEVICE = 'cpu'`

### Issue: Training is slow
- Ensure CUDA is properly installed if GPU available
- Check `DEVICE` configuration

---

**Last Updated:** 2026-08-17
