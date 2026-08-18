# Methodology - CS6910 Deep Learning Assignment

## Overview

This document outlines the methodological approach, design decisions, and implementation details for the CS6910 assignment.

---

## General Approach

### Transfer Learning (Tasks 1, 3, 4)
Tasks 1, 3, and 4 leverage **transfer learning** by using pre-trained models:
- **Task 1**: Pre-trained VGG16 and GoogLeNet for feature extraction
- **Tasks 3 & 4**: Pre-trained GloVe embeddings for word representations

This approach provides two key benefits:
1. **Reduced training time**: No need to train from scratch on large datasets
2. **Better generalization**: Pre-trained models learn useful representations from massive datasets

### From-Scratch Learning (Task 2)
Task 2 trains a **custom CNN from scratch** to:
- Demonstrate understanding of CNN architecture design
- Show explicit layer-by-layer construction
- Provide baseline comparison for transfer learning effectiveness

---

## Task 1: Feature Extraction + MLFFNN

### Rationale
Pre-trained CNNs encode rich visual features learned on ImageNet. Rather than retraining the entire network, we extract these features and use them for classification. This is efficient and often performs better than fine-tuning on small datasets.

### Implementation Details

**Feature Extraction:**
1. Load pre-trained VGG16 and GoogLeNet from torchvision
2. Remove classification layers, keeping feature extraction layers
3. Forward pass all training/test images to extract features
4. Store features as numpy arrays for downstream classification

**Advantages:**
- **Speed**: Feature extraction is one-time cost, then train lightweight MLFFNN
- **Efficiency**: MLFFNN is small (5,000+ parameters) vs CNN (millions)
- **Effectiveness**: Pre-trained features are highly discriminative

**MLFFNN Architecture Choice:**
- Hidden layers: 512 → 256 (gradually reduce dimensionality)
- Dropout: 0.5 to prevent overfitting
- ReLU activations for non-linearity
- Cross-entropy loss for multi-class classification

**Why Two Models?**
- Comparison of different feature representations
- VGG: Sequential, interpretable layers
- GoogLeNet: Parallel inception modules
- Different feature dimensions for comparison

---

## Task 2: Custom CNN Design

### Architecture Design Decisions

**Shallow Architecture (2 conv layers, 2 pool layers):**
- Simple enough to train quickly without huge datasets
- Deep enough to learn hierarchical features
- Minimal parameters (~25K) to avoid overfitting

**Convolution Details:**
- Kernel size: 3×3 (standard choice, captures local patterns)
- Padding: 1 (maintain spatial dimensions through convolution)
- Stride: 1 (standard, output same as input for 3×3 conv + padding)

**Pooling Strategy:**
- Average pooling (vs max pooling): Smoother feature reduction
- 2×2 kernel with stride 2: Halves dimensions, standard approach
- Reduces feature maps: 224→112→56 (2 successive pooling)

**Fully Connected Layer:**
- Input: 8 * 56 * 56 = 25,088 flattened features
- Output: 5 classes
- Direct classification from flattened features

**Why This Design?**
1. **Simplicity**: Easy to understand and debug
2. **Efficiency**: Fast training without overfitting to small dataset
3. **Reasonable performance**: Balances capability and complexity

---

## Task 3: Sentiment Analysis with LSTM

### Why LSTM for Sequences?

**Problem with Feedforward Networks:**
- Cannot capture dependencies between words
- Ignore word order (e.g., "not good" vs "good")
- Treat each word independently

**LSTM Advantages:**
- Maintains hidden state (memory) across time steps
- Cell state and gates control information flow
- Captures long-range dependencies in sequences
- Appropriate for variable-length sequences

### GloVe Embeddings Rationale

**Why Pre-trained?**
- 200-dimensional vectors trained on 6B tokens
- Captures semantic and syntactic relationships
- Example: king - man + woman ≈ queen
- Transfer from general corpus to specific task

**Frozen Embeddings:**
- Keep embeddings fixed (don't fine-tune)
- Prevents overfitting on small dataset
- Faster training

### Architecture Details

**Single-Layer LSTM:**
- 128 hidden units (balance between capacity and efficiency)
- Unidirectional (left-to-right text reading order)
- Typical for sentiment: overall sentiment doesn't require bidirectionality

**Classification Strategy:**
- Use final hidden state (contains accumulated information)
- Single output neuron with sigmoid (binary classification)
- Binary cross-entropy loss

### Preprocessing

**Tokenization:**
- Split text to words
- Handle special characters
- Convert to lowercase for consistency

**Vocabulary:**
- Use GloVe vocabulary (400K words)
- Unknown words mapped to special token
- Rare words handled gracefully

**Padding:**
- Pad to max length in batch
- Allows batching variable-length sequences
- Ignore padding in loss computation

---

## Task 4: POS Tagging with Bidirectional LSTM

### Why Bidirectional?

**POS Tagging Context:**
- Tag of word depends on previous AND next words
- Example: "bank" can be noun or verb based on context
- "I went to the **bank**" (noun) vs "**bank** left" (verb)
- Needs bidirectional context

**Bidirectional LSTM:**
- Forward LSTM: processes left-to-right
- Backward LSTM: processes right-to-left
- Concatenated outputs: 256-dimensional (128×2)
- Each word sees entire sentence context

### Sequence Labeling Approach

**Per-Token Classification:**
- Output a tag for EVERY token (not just sentence-level)
- Dense output at each time step
- 2D output: (batch, seq_len, num_tags)

**Masking Padding:**
- Ignore padding tokens in loss computation
- Only evaluate on actual tokens
- Prevents padding from affecting training

### GloVe + LSTM Combination

**Why This Works Well:**
1. GloVe provides semantic word representations
2. LSTM captures contextual dependencies
3. Bidirectionality enables full-sentence context
4. Task-specific output layer fine-tunes for POS

---

## Evaluation Methodology

### Metrics Used

**Accuracy:**
- Simple percentage of correct predictions
- Good for balanced datasets
- Primary metric for all tasks

**Precision & Recall:**
- Precision: Of predicted positive, how many correct?
- Recall: Of actual positive, how many predicted?
- Important for imbalanced classes

**F1-Score:**
- Harmonic mean of precision and recall
- Balances both metrics
- Per-class analysis

**Confusion Matrix:**
- Shows misclassification patterns
- Identifies which classes confuse model
- Useful for error analysis

### Train/Test Split
- All tasks use predefined train/test splits
- No overlap between train and test data
- Ensures unbiased evaluation

---

## Hyperparameter Selection

### Learning Rate (0.001 for all tasks)
- **Why 0.001?** Typical default for Adam optimizer
- **Trade-off**: Not too large (unstable), not too small (slow)
- Could be tuned with validation set for better results

### Batch Size
- **Task 1 & 2 (images)**: 32 (balance GPU memory and gradient estimates)
- **Task 3 (sentiment)**: 32 (consistent with images)
- **Task 4 (POS)**: 16 (smaller due to variable-length padding overhead)

### Epochs
- **Task 1**: 50 (sufficient for feature + MLFFNN training)
- **Task 2**: 20 (small model trains quickly)
- **Tasks 3 & 4**: 20 (typical for RNN tasks)

### Hidden Dimensions
- **Task 1 MLFFNN**: 512 → 256 (progressive reduction)
- **Tasks 3 & 4 LSTM**: 128 (balance between capacity and efficiency)

---

## Potential Improvements

### Task 1
- [ ] Fine-tune pre-trained models instead of frozen features
- [ ] Ensemble multiple feature extractors
- [ ] Use dimensionality reduction (PCA) on features

### Task 2
- [ ] Deeper architecture for better feature learning
- [ ] Data augmentation (rotation, flipping, cropping)
- [ ] Batch normalization for better training

### Task 3
- [ ] Bidirectional LSTM for both directions of sentiment
- [ ] Attention mechanism to focus on key words
- [ ] Fine-tune GloVe embeddings on domain data

### Task 4
- [ ] CRF (Conditional Random Field) instead of independent classification
- [ ] Character-level embeddings for OOV words
- [ ] Joint training with related NLP tasks

---

## Computational Resources

### Memory Requirements
- **Task 1**: ~2GB (pre-trained models + features)
- **Task 2**: ~1GB (small model + images)
- **Task 3**: ~1GB (embeddings + sequences)
- **Task 4**: ~1GB (embeddings + sequences)

### Computation Time
- **CPU**: 1-4 hours per task
- **GPU (CUDA)**: 10-30 minutes per task
- Actual time depends on dataset size and hardware

### Device Selection
- Automatic: Uses GPU if available, falls back to CPU
- Can override in code for testing

---

## Reproducibility

### Random Seeds
- Set for reproducibility across runs
- Controlled through PyTorch settings

### Data Preprocessing
- Consistent tokenization across train/test
- Same normalization parameters
- Deterministic padding strategy

### Model Initialization
- PyTorch default initialization
- Consistent across runs with seeds

---

**Last Updated:** 2026-08-17
