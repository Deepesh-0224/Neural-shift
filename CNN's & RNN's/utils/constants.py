"""
Constants and configuration for CS6910 assignment tasks.

This module contains shared configuration, hyperparameters, and constants
used across all tasks.
"""

import torch
import os

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CUDA_AVAILABLE = torch.cuda.is_available()

# Data paths
DATA_DIR = os.path.join('data')
IMAGE_DATA_DIR = os.path.join(DATA_DIR, 'team_14_image_dataset')
IMAGE_TRAIN_DIR = os.path.join(IMAGE_DATA_DIR, 'train')
IMAGE_TEST_DIR = os.path.join(IMAGE_DATA_DIR, 'test')

SENTIMENT_DATA_DIR = os.path.join(DATA_DIR, 'Team_14_sentiment')
SENTIMENT_TRAIN_CSV = os.path.join(SENTIMENT_DATA_DIR, 'train.csv')
SENTIMENT_TEST_CSV = os.path.join(SENTIMENT_DATA_DIR, 'test.csv')

POS_DATA_DIR = os.path.join(DATA_DIR, 'Team_14_POS')
POS_TRAIN_CSV = os.path.join(POS_DATA_DIR, 'train.csv')
POS_TEST_CSV = os.path.join(POS_DATA_DIR, 'test.csv')

GLOVE_PATH = 'glove.6B.200d.txt'

# Hyperparameters - Task 1 (Image Features + MLFFNN)
TASK1_BATCH_SIZE = 32
TASK1_EPOCHS = 50
TASK1_LEARNING_RATE = 0.001
TASK1_HIDDEN1 = 512
TASK1_HIDDEN2 = 256
TASK1_DROPOUT = 0.5

# Hyperparameters - Task 2 (Custom CNN)
TASK2_BATCH_SIZE = 32
TASK2_EPOCHS = 20
TASK2_LEARNING_RATE = 0.001
TASK2_IMAGE_SIZE = 224

# Hyperparameters - Task 3 (Sentiment Analysis)
TASK3_BATCH_SIZE = 32
TASK3_EPOCHS = 20
TASK3_LEARNING_RATE = 0.001
TASK3_HIDDEN_DIM = 128
TASK3_EMBEDDING_DIM = 200

# Hyperparameters - Task 4 (POS Tagging)
TASK4_BATCH_SIZE = 16
TASK4_EPOCHS = 20
TASK4_LEARNING_RATE = 0.001
TASK4_HIDDEN_DIM = 128
TASK4_EMBEDDING_DIM = 200

# Image normalization (ImageNet statistics)
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

# Output directories
RESULTS_DIR = os.path.join('results')
MODELS_DIR = os.path.join('models')
OUTPUTS_DIR = os.path.join('outputs')

# Create directories if they don't exist
for directory in [RESULTS_DIR, MODELS_DIR, OUTPUTS_DIR]:
    os.makedirs(directory, exist_ok=True)
