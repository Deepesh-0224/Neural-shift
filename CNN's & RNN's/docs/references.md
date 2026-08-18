# References and Resources - CS6910 Deep Learning Assignment

## Deep Learning Frameworks

### PyTorch
- **Official Website**: https://pytorch.org/
- **Documentation**: https://pytorch.org/docs/stable/
- **Tutorials**: https://pytorch.org/tutorials/

### Torchvision
- **Documentation**: https://pytorch.org/vision/stable/
- **Pre-trained Models**: https://pytorch.org/vision/stable/models.html

---

## Computer Vision

### Pre-trained Models

**VGG16**
- Paper: "Very Deep Convolutional Networks for Large-Scale Image Recognition"
- Authors: Simonyan, K., & Zisserman, A. (2014)
- ImageNet Top-1 accuracy: ~71.3%
- Reference: https://arxiv.org/abs/1409.1556

**GoogLeNet (Inception)**
- Paper: "Going Deeper with Convolutions"
- Authors: Szegedy, C., et al. (2014)
- ImageNet Top-1 accuracy: ~69.8%
- Reference: https://arxiv.org/abs/1409.4842

### Image Classification
- ImageNet Dataset: http://www.image-net.org/
- ILSVRC Challenge: http://www.image-net.org/challenges/LSVRC/

### CNN Architectures
- AlexNet: https://en.wikipedia.org/wiki/AlexNet
- ResNet: "Deep Residual Learning for Image Recognition" (He et al., 2015)
- LeNet: Classic convolutional architecture

---

## Natural Language Processing

### Word Embeddings

**GloVe (Global Vectors for Word Representation)**
- Paper: "GloVe: Global Vectors for Word Representation"
- Authors: Pennington, J., Socher, R., & Manning, C. D. (2014)
- Official Website: https://nlp.stanford.edu/projects/glove/
- Embeddings used: 6B tokens, 200-dimensional vectors
- Reference: https://www.aclweb.org/anthology/D14-1162.pdf

### Word2Vec (Alternative)
- Paper: "Efficient Estimation of Word Representations in Vector Space"
- Authors: Mikolov, T., et al. (2013)
- Reference: https://arxiv.org/abs/1301.3781

### Recurrent Neural Networks

**LSTM (Long Short-Term Memory)**
- Paper: "Long Short-Term Memory"
- Authors: Hochreiter, S., & Schmidhupper, J. (1997)
- Reference: https://www.bioinformatics.oxfordjournals.org/content/13/5/735

**Improved LSTM**
- Paper: "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"
- Authors: Cho, K., et al. (2014)
- Introduced GRU variant

### Bidirectional LSTM
- Paper: "Bidirectional LSTM-CRF Models for Tagging"
- Authors: Huang, Z., Xu, W., & Yu, K. (2015)
- Reference: https://arxiv.org/abs/1508.01991

### Sentiment Analysis
- Paper: "Sentiment Analysis and Opinion Mining" (Review)
- Authors: Pang, B., & Lee, L. (2008)
- Reference: https://www.morganclaypool.com/doi/abs/10.2200/S00139ED1V01Y200809HLT004

### Sequence Labeling & POS Tagging
- Paper: "Natural Language Processing (almost) from Scratch"
- Authors: Collobert, R., et al. (2011)
- Reference: https://arxiv.org/abs/1103.0398

---

## Optimization

### Adam Optimizer
- Paper: "Adam: A Method for Stochastic Optimization"
- Authors: Kingma, D. P., & Ba, J. (2014)
- Reference: https://arxiv.org/abs/1412.6980

### Learning Rate Scheduling
- Paper: "SGDR: Stochastic Gradient Descent with Warm Restarts"
- Authors: Loshchilov, I., & Hutter, F. (2016)

---

## Regularization Techniques

### Dropout
- Paper: "Dropout: A Simple Way to Prevent Neural Networks from Overfitting"
- Authors: Srivastava, N., et al. (2014)
- Reference: https://jmlr.org/papers/v15/srivastava14a.html

### Batch Normalization
- Paper: "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift"
- Authors: Ioffe, S., & Szegedy, C. (2015)
- Reference: https://arxiv.org/abs/1502.03167

---

## Evaluation Metrics

### Classification Metrics
- Accuracy, Precision, Recall, F1-Score
- Reference: https://en.wikipedia.org/wiki/Precision_and_recall

### Confusion Matrix
- Understanding classification errors
- Reference: https://en.wikipedia.org/wiki/Confusion_matrix

### ROC and AUC
- For binary classification performance
- Reference: https://en.wikipedia.org/wiki/Receiver_operating_characteristic

---

## Transfer Learning

### Overview Paper
- "A Survey on Transfer Learning"
- Authors: Zhuang, F., et al. (2020)
- Reference: https://ieeexplore.ieee.org/document/9134370

### Fine-tuning Strategy
- Paper: "How transferable are features in deep neural networks?"
- Authors: Yosinski, J., et al. (2014)
- Reference: https://arxiv.org/abs/1411.1792

---

## Courses and Tutorials

### Stanford CS231n: Convolutional Neural Networks for Visual Recognition
- Website: http://cs231n.stanford.edu/
- Comprehensive CNN course with assignments

### Fast.ai Deep Learning Courses
- Website: https://www.fast.ai/
- Practical deep learning for practitioners

### DeepLearning.AI Courses
- Andrew Ng's deep learning specialization
- Website: https://www.deeplearning.ai/

---

## Datasets Used

### ImageNet
- Large-scale visual database
- 1,000+ categories, 14 million images
- Reference: http://www.image-net.org/

### Sentiment Analysis Datasets
- Movie Reviews: https://www.cs.cornell.edu/people/pabo/movie-review-data/
- Twitter Sentiment: Various sources (check data/README.md)
- SemEval challenges: http://alt.qcri.org/semeval/

### Universal Dependencies POS Dataset
- Multilingual POS tagged corpus
- 100+ languages
- Reference: https://universaldependencies.org/

---

## PyTorch/Python Specific Resources

### PyTorch Recipes
- https://pytorch.org/recipes/
- Common patterns and best practices

### Scikit-learn Documentation
- Metrics: https://scikit-learn.org/stable/modules/model_evaluation/
- Used for evaluation metrics

### NumPy Documentation
- Array operations: https://numpy.org/doc/

### Pandas Documentation
- Data manipulation: https://pandas.pydata.org/docs/

---

## Tools and Libraries Used

| Library | Version | Purpose |
|---------|---------|---------|
| PyTorch | 2.0+ | Deep learning framework |
| Torchvision | 0.15+ | Computer vision utilities |
| NumPy | 1.24+ | Numerical computations |
| Pandas | 2.0+ | Data manipulation |
| Scikit-learn | 1.3+ | ML metrics and utilities |
| Matplotlib | 3.7+ | Visualization (optional) |

---

## Helpful Blog Posts and Articles

### Medium Articles
- "Understanding LSTM Networks" - Christopher Olah
- "A Beginner's Guide to Deep Learning" - Various authors

### Real Python
- https://realpython.com/ - Python tutorials and guides

### Towards Data Science
- https://towardsdatascience.com/ - ML/DL articles

---

## Academic Databases

- **arXiv**: https://arxiv.org/ - Preprints of research papers
- **Google Scholar**: https://scholar.google.com/ - Academic search
- **ACL Anthology**: https://www.aclweb.org/anthology/ - NLP papers
- **IEEE Xplore**: https://ieeexplore.ieee.org/ - Engineering papers

---

## Important Concepts (Quick Review)

### Convolutional Neural Networks
- Exploit spatial structure in images
- Shared weights reduce parameters
- Hierarchical feature learning

### Recurrent Neural Networks
- Process sequences of variable length
- Maintain internal state (memory)
- LSTM: Advanced RNN with gates

### Transfer Learning
- Leverage knowledge from source task
- Reduce training data requirements
- Often pre-trained on large datasets (ImageNet, BERT, etc.)

### Pre-trained Models
- VGG: Deep sequential architecture
- GoogLeNet: Parallel inception modules
- GloVe: Word embeddings capturing semantic relationships

---

## Citation Format

If using this work, cite as:

```bibtex
@misc{cs6910_assignment,
  title={CS6910 Deep Learning Assignment - Team 14},
  author={Team 14},
  year={2026},
  howpublished={\url{https://github.com/...}},
  note={Image Classification, Sentiment Analysis, POS Tagging}
}
```

---

**Last Updated:** 2026-08-17
