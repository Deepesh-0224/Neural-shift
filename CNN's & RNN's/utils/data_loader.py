"""
Data loading utilities for CS6910 assignment tasks.

This module provides helper functions for loading and preprocessing data
across different tasks.
"""

import os
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import pandas as pd
import numpy as np
from constants import *


def load_image_datasets():
    """
    Load image datasets for Tasks 1 and 2.
    
    Returns:
        tuple: (train_loader, test_loader, num_classes)
    """
    if not os.path.exists(IMAGE_TRAIN_DIR) or not os.path.exists(IMAGE_TEST_DIR):
        raise FileNotFoundError(f"Image dataset not found at {IMAGE_DATA_DIR}")
    
    transform = transforms.Compose([
        transforms.Resize((TASK2_IMAGE_SIZE, TASK2_IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])
    
    train_dataset = ImageFolder(root=IMAGE_TRAIN_DIR, transform=transform)
    test_dataset = ImageFolder(root=IMAGE_TEST_DIR, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=TASK1_BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=TASK1_BATCH_SIZE, shuffle=False)
    
    return train_loader, test_loader, len(train_dataset.classes)


def load_sentiment_data():
    """
    Load sentiment analysis datasets.
    
    Returns:
        tuple: (train_texts, train_labels, test_texts, test_labels)
    """
    if not os.path.exists(SENTIMENT_TRAIN_CSV) or not os.path.exists(SENTIMENT_TEST_CSV):
        raise FileNotFoundError(f"Sentiment dataset not found at {SENTIMENT_DATA_DIR}")
    
    train_df = pd.read_csv(SENTIMENT_TRAIN_CSV)
    test_df = pd.read_csv(SENTIMENT_TEST_CSV)
    
    return train_df, test_df


def load_pos_data():
    """
    Load POS tagging datasets.
    
    Returns:
        tuple: (train_df, test_df)
    """
    if not os.path.exists(POS_TRAIN_CSV) or not os.path.exists(POS_TEST_CSV):
        raise FileNotFoundError(f"POS dataset not found at {POS_DATA_DIR}")
    
    train_df = pd.read_csv(POS_TRAIN_CSV)
    test_df = pd.read_csv(POS_TEST_CSV)
    
    return train_df, test_df
