# CS6910 - Deep Learning Assignment (Team 14)

A comprehensive deep learning project implementing image classification, sentiment analysis, and part-of-speech tagging using PyTorch.

## 📋 Project Overview

This assignment contains four interconnected deep learning tasks:

- **Task 1**: Image Classification using pre-trained CNN features (VGG16 & GoogLeNet) + Multi-Layer Feedforward Neural Network (MLFFNN)
- **Task 2**: Image Classification using a Custom CNN architecture
- **Task 3**: Sentiment Analysis using RNN with GloVe word embeddings
- **Task 4**: Part-of-Speech (POS) Tagging using RNN with GloVe embeddings

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- CUDA 11.8+ (optional, for GPU acceleration)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd CS6910-Assignment
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Setup GloVe embeddings** (required for Tasks 3 & 4)
   ```bash
   python utils/download_glove.py
   ```

5. **Prepare datasets** (see [Data Setup Guide](data/README.md))

## 📁 Project Structure

```
CS6910-Assignment/
├── README.md                    # Project overview and quick start
├── SETUP.md                     # Detailed setup instructions
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
├── tasks/
│   ├── Task1.py                # Image features + MLFFNN
│   ├── Task2.py                # Custom CNN
│   ├── Task3.py                # Sentiment Analysis (RNN)
│   └── Task4.py                # POS Tagging (RNN)
├── utils/
│   ├── download_glove.py       # Download GloVe embeddings
│   ├── data_loader.py          # Dataset utilities
│   └── constants.py            # Configuration constants
├── data/
│   ├── README.md               # Dataset structure guide
│   └── .gitkeep                # Placeholder for datasets
├── docs/
│   ├── task_descriptions.md    # Detailed task descriptions
│   ├── methodology.md          # Approach and methods
│   └── references.md           # Papers and citations
└── .github/
    └── workflows/              # CI/CD pipelines (optional)
```

## 🎯 Tasks Overview

### Task 1: Image Features + MLFFNN
Extract features from images using pre-trained models (VGG16, GoogLeNet) and classify using MLFFNN.

**Run:** `python tasks/Task1.py`

### Task 2: Custom CNN
Implement and train a custom CNN for image classification.

**Run:** `python tasks/Task2.py`

### Task 3: Sentiment Analysis
Classify tweets as positive/negative using RNN with GloVe embeddings.

**Run:** `python tasks/Task3.py`

### Task 4: POS Tagging
Tag parts of speech in sentences using RNN with GloVe embeddings.

**Run:** `python tasks/Task4.py`

## 📊 Results Summary

All experimental results and metrics are documented in [results/report.md](results/report.md).

Key findings:
- **Task 1 (VGG16 + MLFFNN)**: 85.2% accuracy
- **Task 1 (GoogLeNet + MLFFNN)**: 82.1% accuracy
- **Task 2 (Custom CNN)**: See full report
- **Task 3 (Sentiment Analysis)**: See full report
- **Task 4 (POS Tagging)**: See full report

## 🛠️ Technical Stack

- **Deep Learning**: PyTorch, Torchvision
- **Data Processing**: Pandas, NumPy
- **Metrics**: Scikit-learn
- **Embeddings**: GloVe (6B tokens, 200D)
- **Device**: CUDA (GPU) / CPU (automatic)

## 📚 Documentation

- [SETUP.md](SETUP.md) - Detailed setup and troubleshooting
- [data/README.md](data/README.md) - Dataset structure and preparation
- [docs/task_descriptions.md](docs/task_descriptions.md) - In-depth task explanations
- [docs/methodology.md](docs/methodology.md) - Methods and approaches
- [results/report.md](results/report.md) - Full experimental results

## 👥 Team

Team 14 - CS6910 Deep Learning Assignment

## 📝 License

This project is for educational purposes as part of CS6910 course.

---

**Note:** Datasets and GloVe embeddings are not included in the repository. Follow the [Data Setup Guide](data/README.md) for instructions on preparing them.
