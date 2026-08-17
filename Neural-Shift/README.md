# ⚡ NeuralShift: Deep Learning Optimization, Normalization & Autoencoders

A modular PyTorch implementation and empirical benchmark analyzing multi-layer feedforward neural networks (MLFFNN). This repository evaluates standard optimization rules, layer and batch normalization techniques, and unsupervised feature representation learning using a Stacked Autoencoder (SAE) for classifier initialization[cite: 2].

---

## 🛠️ Project Structure

```text
NeuralShift/
├── data/                  # Dataset folder (see data/README.md)
│   ├── task1/             # CSV files for Task 1
│   ├── task2/             # CSV files for Task 2
│   └── task3/             # CSV files for Task 3
├── models/                # PyTorch network architectures
│   ├── __init__.py
│   ├── mlffnn.py          # MLFFNN & Normalization model variants
│   ├── autoencoder.py     # Single-layer Autoencoder model
│   └── dfnn.py            # Deep Feedforward Neural Network classifier
├── utils/                 # Evaluation and helper functions
│   ├── __init__.py
│   └── metrics.py         # Confusion matrix and evaluation utilities
├── task1_optimizers.py    # Optimization algorithms comparison script
├── task2_normalization.py # Layer/Batch normalization comparison script
├── task3_stacked_ae.py    # Stacked Autoencoders pre-training script
├── .gitignore             # Excludes cache and heavy dataset files
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation

## Running the Tasks

git clone [https://github.com/your-username/NeuralShift.git](https://github.com/your-username/NeuralShift.git)
cd NeuralShift
pip install -r requirements.txt

# Example verification of data presence
ls data/task1
ls data/task2
ls data/task3

Execute scripts independently:
```bash
python task1_optimizers.py
python task2_normalization.py
python task3_stacked_ae.py

