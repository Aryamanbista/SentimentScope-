# 🎬 SentimentScope

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A transformer-based deep learning model for sentiment analysis on IMDB movie reviews, achieving **>75% accuracy** on test data.

## 📋 Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [Technical Stack](#technical-stack)
- [Project Architecture](#project-architecture)
- [Dataset](#dataset)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Results](#results)
- [Future Improvements](#future-improvements)
- [Contact](#contact)

## 🎯 Overview

**SentimentScope** is a machine learning project that leverages transformer-based neural networks to perform binary sentiment classification on movie reviews. Built as a demonstration of modern NLP techniques, this project showcases end-to-end implementation of a deep learning pipeline—from data preprocessing to model deployment.

### The Business Context
Developed from the perspective of a Machine Learning Engineer at CineScope, an entertainment company, this project addresses the real-world challenge of understanding user sentiment to enhance recommendation systems and improve user engagement.

## ✨ Key Features

- **Custom Transformer Architecture**: Modified BERT-base model adapted for binary sentiment classification
- **Efficient Data Pipeline**: PyTorch DataLoader implementation with custom tokenization
- **Comprehensive Training Framework**: Complete training loop with validation and early stopping capabilities
- **High Performance**: Achieves >75% accuracy on unseen test data
- **Production-Ready Code**: Clean, modular, and well-documented implementation

## 🛠️ Technical Stack

| Technology | Purpose |
|-----------|---------|
| **Python 3.8+** | Core programming language |
| **PyTorch** | Deep learning framework |
| **Transformers (Hugging Face)** | Pre-trained BERT models and tokenizers |
| **pandas & NumPy** | Data manipulation and numerical operations |
| **Matplotlib & Seaborn** | Data visualization |
| **Jupyter Notebook** | Interactive development environment |

## 🏗️ Project Architecture

The project implements five core components:

### 1. **Data Preparation**
- Loading and exploring the IMDB dataset
- Analyzing sentiment distribution and review length patterns
- Splitting data into train/validation/test sets with stratification

### 2. **Custom Data Loader**
- PyTorch Dataset class implementation
- BERT tokenization with padding and truncation
- Efficient batching and shuffling

### 3. **Transformer Model**
- Modified BERT-base-uncased architecture
- Custom classification head for binary sentiment output
- Optimized hyperparameter configuration

### 4. **Training Pipeline**
- Iterative weight updates with Adam optimizer
- Loss calculation and gradient descent
- Validation monitoring to prevent overfitting
- Model checkpointing for best performance

### 5. **Evaluation Framework**
- Comprehensive testing on held-out dataset
- Accuracy metrics and confusion matrix analysis
- Performance visualization

## 📊 Dataset

**IMDB Movie Reviews Dataset**
- **Source**: Stanford AI Lab
- **Size**: 50,000 labeled reviews
- **Classes**: Binary (Positive/Negative sentiment)
- **Split**: 
  - Training: 25,000 reviews
  - Validation: Custom split from training data
  - Test: 25,000 reviews (pre-defined subset used for evaluation)

### Data Distribution
The dataset is balanced with equal representation of positive and negative sentiments, ensuring unbiased model training.

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| **Test Accuracy** | **>75%** |
| Architecture | BERT-base-uncased (Modified) |
| Training Time | ~2-3 hours (GPU) |
| Parameters | ~110M |

*Model checkpoint included in repository*

## 🚀 Installation

### Prerequisites
```bash
Python 3.8 or higher
CUDA-capable GPU (recommended)
```

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/Aryamanbista/SentimentScope-.git
cd SentimentScope-
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install torch torchvision torchaudio
pip install transformers datasets
pip install pandas numpy matplotlib seaborn
pip install jupyter notebook
```

## 💻 Usage

### Running the Notebook

1. **Launch Jupyter Notebook**
```bash
jupyter notebook SentimentScope_starter.ipynb
```

2. **Execute cells sequentially** to:
   - Load and explore the dataset
   - Preprocess and tokenize text data
   - Build and train the transformer model
   - Evaluate performance on test data

### Quick Start Example

```python
from transformers import BertTokenizer
import torch

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Example prediction
text = "This movie was absolutely fantastic! Great acting and plot."
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)

# Load model and predict
model = torch.load('sentiment_model.pth')
model.eval()
with torch.no_grad():
    outputs = model(**inputs)
    prediction = torch.argmax(outputs.logits, dim=1)
    
print(f"Sentiment: {'Positive' if prediction == 1 else 'Negative'}")
```

## 📁 Project Structure

```
SentimentScope-/
├── SentimentScope_starter.ipynb    # Main implementation notebook
├── README.md                        # Project documentation
├── aclImdb/                        # IMDB dataset directory
├── aclImdb_v1.tar                  # Dataset archive
├── sentiment_model.pth             # Trained model checkpoint (if included)
├── Screenshot 2025-11-24 at 11.13.50 PM.png  # Results visualization
├── Screenshot 2025-11-24 at 11.14.06 PM.png  # Performance metrics
└── .gitattributes                  # Git configuration
```

## 🎯 Results

### Key Achievements
✅ Successfully implemented a custom transformer-based sentiment classifier  
✅ Achieved >75% accuracy on test dataset  
✅ Built scalable data processing pipeline  
✅ Created reusable training and evaluation framework  
✅ Demonstrated understanding of modern NLP architectures  

### Visualizations
The repository includes performance visualizations showing:
- Training/validation loss curves
- Accuracy progression over epochs
- Confusion matrix for test predictions

## 🔮 Future Improvements

- [ ] Implement multi-class sentiment analysis (e.g., 1-5 star ratings)
- [ ] Experiment with other transformer architectures (RoBERTa, DistilBERT)
- [ ] Add model interpretability with attention visualization
- [ ] Deploy as REST API using FastAPI
- [ ] Create web interface for real-time sentiment prediction
- [ ] Implement data augmentation techniques
- [ ] Add support for other languages

## 🎓 Skills Demonstrated

This project showcases proficiency in:
- **Deep Learning**: Neural network architecture design and implementation
- **Natural Language Processing**: Tokenization, text preprocessing, transformer models
- **PyTorch**: Custom datasets, data loaders, training loops
- **Software Engineering**: Clean code, modular design, documentation
- **Machine Learning Operations**: Model evaluation, checkpointing, performance optimization

## 📧 Contact

**Aryaman Bista**

- GitHub: [@Aryamanbista](https://github.com/Aryamanbista)
- Project Link: [SentimentScope](https://github.com/Aryamanbista/SentimentScope-)

---

<div align="center">

### ⭐ If you find this project interesting, please consider giving it a star!

**Built with 🧠 and PyTorch**

</div>
