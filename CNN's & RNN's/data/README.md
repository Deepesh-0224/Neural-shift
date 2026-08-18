# Dataset Structure Guide

This document explains how to organize your datasets for the CS6910 assignment.

## 📁 Required Directory Structure

Create the following folder structure in the project root:

```
data/
├── team_14_image_dataset/
│   ├── train/
│   │   ├── n01514859/          # Class 0
│   │   ├── n01667114/          # Class 1
│   │   ├── n01770081/          # Class 2
│   │   ├── n01914609/          # Class 3
│   │   └── n02012849/          # Class 4
│   └── test/
│       ├── n01514859/          # Class 0
│       ├── n01667114/          # Class 1
│       ├── n01770081/          # Class 2
│       ├── n01914609/          # Class 3
│       └── n02012849/          # Class 4
├── Team_14_sentiment/
│   ├── train.csv
│   └── test.csv
└── Team_14_POS/
    ├── train.csv
    └── test.csv
```

## 🖼️ Image Dataset (team_14_image_dataset)

### Structure
- **Training set**: `data/team_14_image_dataset/train/`
- **Test set**: `data/team_14_image_dataset/test/`
- **Classes**: 5 different classes (folders named by class ID)
- **Format**: Image files (.jpg, .png, etc.)

### Expected Format
```
train/
├── n01514859/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
├── n01667114/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
└── ... (other classes)
```

### Task Usage
- **Task 1**: Used by VGG16 and GoogLeNet feature extraction
- **Task 2**: Used by custom CNN model

---

## 📝 Sentiment Analysis Dataset (Team_14_sentiment)

### File Format
CSV files with the following columns:

| tweet | sentiment |
|-------|-----------|
| "I love this movie" | Positive |
| "This is terrible" | Negative |
| ... | ... |

### train.csv
- Contains training tweets and their sentiment labels
- Format: `tweet, sentiment`
- Labels: "Positive", "Negative"

### test.csv
- Contains test tweets (same format as train.csv)
- Used for evaluation

### Task Usage
- **Task 3**: Used by RNN sentiment classifier

---

## 🏷️ POS Tagging Dataset (Team_14_POS)

### File Format
CSV files with the following columns:

| Sentence | Tags |
|----------|------|
| "The cat sat on the mat" | DET NOUN VERB ADP DET NOUN |
| ... | ... |

### train.csv
- Column 1: `Sentence` - The input sentence
- Column 2: `Tags` - Space-separated POS tags
- Example:
  ```csv
  Sentence,Tags
  "The cat sat down","DET NOUN VERB ADV"
  "She runs quickly","PRON VERB ADV"
  ```

### test.csv
- Same format as train.csv
- Used for evaluation

### Task Usage
- **Task 4**: Used by RNN POS tagger

---

## 📥 Downloading/Preparing Datasets

### Image Dataset
1. Obtain the image dataset files
2. Create folder structure as shown above
3. Place class images in respective folders
4. Ensure consistent image format and size

### Sentiment Dataset
1. Obtain sentiment tweets
2. Create CSV with columns: `tweet`, `sentiment`
3. Save as `Team_14_sentiment/train.csv` and `Team_14_sentiment/test.csv`
4. Ensure consistent labeling ("Positive"/"Negative")

### POS Dataset
1. Obtain POS tagged sentences
2. Create CSV with columns: `Sentence`, `Tags`
3. Save as `Team_14_POS/train.csv` and `Team_14_POS/test.csv`
4. Ensure tags are space-separated

---

## ✅ Verification Checklist

- [ ] `data/team_14_image_dataset/train/` exists with 5 class folders
- [ ] `data/team_14_image_dataset/test/` exists with 5 class folders
- [ ] All class folders contain image files
- [ ] `data/Team_14_sentiment/train.csv` exists with proper format
- [ ] `data/Team_14_sentiment/test.csv` exists with proper format
- [ ] `data/Team_14_POS/train.csv` exists with proper format
- [ ] `data/Team_14_POS/test.csv` exists with proper format
- [ ] CSV files have correct column names and data format

---

## 🚨 Common Issues

### Issue: "No such file or directory: team_14_image_dataset"
- **Solution**: Ensure the folder structure is created in the project root's `data/` directory
- Check spelling and casing of folder names (case-sensitive on Linux/Mac)

### Issue: "No such file or directory: Team_14_sentiment/train.csv"
- **Solution**: Verify CSV files are in the correct location
- Check that folder and file names match exactly

### Issue: Image loading fails
- **Solution**: Verify image format is supported (.jpg, .png, etc.)
- Ensure images are valid and not corrupted
- Check file paths in task scripts

### Issue: CSV parsing errors
- **Solution**: Ensure CSV has correct headers
- Check for encoding issues (UTF-8 recommended)
- Verify data doesn't have extra commas or quotes

---

## 📊 Dataset Statistics (Expected)

| Dataset | Train Samples | Test Samples | Classes/Tags |
|---------|---------------|--------------|--------------|
| Images | ~650 | ~650 | 5 |
| Sentiment | Variable | Variable | 2 (Pos/Neg) |
| POS | Variable | Variable | Multiple tags |

---

## 🔐 Important Notes

- **Not in Git**: Datasets are excluded from version control (see `.gitignore`)
- **Large Files**: Image datasets can be 1-5+ GB
- **Local Only**: Keep datasets only in your local `data/` folder
- **Sharing**: Share dataset structure info, not actual data files

---

**Note**: This directory is a placeholder. Add actual datasets here following the structure guidelines above.
