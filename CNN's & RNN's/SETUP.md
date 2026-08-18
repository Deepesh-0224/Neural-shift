# Setup Guide - CS6910 Assignment

## 📋 Step-by-Step Setup Instructions

### 1. Environment Setup

#### 1.1 Python Version
- Ensure you have Python 3.8 or higher installed
- Check version:
  ```bash
  python --version
  ```

#### 1.2 Virtual Environment (Recommended)

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. GPU Support (Optional)

If you have an NVIDIA GPU and want to use CUDA:

```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify GPU support:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 4. Setup GloVe Embeddings (Required for Tasks 3 & 4)

#### Option A: Automatic Download
```bash
python utils/download_glove.py
```

#### Option B: Manual Download
1. Download from [Stanford NLP](https://nlp.stanford.edu/projects/glove/)
2. Download `glove.6B.zip`
3. Extract `glove.6B.200d.txt`
4. Place in project root directory

**Note:** The GloVe file is ~300MB and will be automatically excluded from git by `.gitignore`.

### 5. Prepare Datasets

See [data/README.md](data/README.md) for detailed instructions on dataset structure and organization.

**Quick structure:**
```
data/
├── team_14_image_dataset/
│   ├── train/
│   │   ├── class1/
│   │   ├── class2/
│   │   └── ...
│   └── test/
│       ├── class1/
│       ├── class2/
│       └── ...
├── Team_14_sentiment/
│   ├── train.csv
│   └── test.csv
└── Team_14_POS/
    ├── train.csv
    └── test.csv
```

## 🚀 Running the Tasks

### Run All Tasks
```bash
python tasks/Task1.py
python tasks/Task2.py
python tasks/Task3.py
python tasks/Task4.py
```

### Run Individual Tasks

**Task 1 - Image Features + MLFFNN:**
```bash
python tasks/Task1.py
```

**Task 2 - Custom CNN:**
```bash
python tasks/Task2.py
```

**Task 3 - Sentiment Analysis:**
```bash
python tasks/Task3.py
```

**Task 4 - POS Tagging:**
```bash
python tasks/Task4.py
```

## ⚙️ Configuration

Edit `utils/constants.py` to modify:
- Batch sizes
- Learning rates
- Epochs
- Model architectures
- Device settings (CPU/GPU)

## 🐛 Troubleshooting

### Issue: "torch not found"
```bash
pip install torch torchvision torchaudio
```

### Issue: CUDA out of memory
- Reduce batch size in `utils/constants.py`
- Use CPU instead: Set `device = 'cpu'`

### Issue: GloVe download fails
- Download manually from Stanford NLP
- Place `glove.6B.200d.txt` in project root

### Issue: Dataset not found
- Ensure folder structure matches [data/README.md](data/README.md)
- Check file paths in task scripts
- Verify data directory location

### Issue: "ModuleNotFoundError: No module named 'pandas'"
```bash
pip install -r requirements.txt --force-reinstall
```

### Issue: Python path issues (on Linux/Mac)
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## 💡 Performance Tips

1. **Use GPU**: If available, processing is 10-20x faster
2. **Batch processing**: Larger batches utilize GPU better (up to memory limit)
3. **Fewer epochs**: Start with 5-10 epochs for testing
4. **Mixed precision**: Consider using torch.cuda.amp for faster training

## 📦 Dependency Versions

See `requirements.txt` for exact versions. Key packages:
- PyTorch >= 2.0.0
- NumPy >= 1.24.0
- Pandas >= 2.0.0
- Scikit-learn >= 1.3.0
- Torchvision >= 0.15.0

## 🔄 Updating Dependencies

```bash
# Check for outdated packages
pip list --outdated

# Upgrade specific package
pip install --upgrade torch

# Reinstall all from requirements
pip install -r requirements.txt --force-reinstall
```

## 📊 Monitoring Training

The scripts print:
- Epoch and loss at each epoch
- Accuracy after training
- Classification report
- Confusion matrix

Outputs are also saved in the `results/` directory.

## 🆘 Getting Help

1. Check the [task_descriptions.md](docs/task_descriptions.md) for task details
2. Review [methodology.md](docs/methodology.md) for approach explanations
3. Check console output for error messages
4. Verify dataset paths and structure

---

**Last Updated:** 2026-08-17
