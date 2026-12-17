# 🎬 IMDb Movie Review Sentiment Analysis
### 🧠 Deep Learning Practical Report – 5 (PR5)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow" />
  <img src="https://img.shields.io/badge/Deep%20Learning-NLP-purple" />
  <img src="https://img.shields.io/badge/Dataset-IMDb%2050K-yellow" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

---

## 📌 Project Overview

This project focuses on **Sentiment Analysis of IMDb Movie Reviews using Deep Learning and Natural Language Processing (NLP)**.

The objective is to develop and compare multiple neural network architectures to classify movie reviews as either **Positive 😊 or Negative 😞** based on their textual content.

The project explores how different deep learning models understand sequential text data and how their performance varies in terms of accuracy, precision, recall, F1-score, and ROC-AUC.

The following models are implemented and evaluated:

- 🧠 Artificial Neural Network (ANN)
- 🔄 Simple Recurrent Neural Network (SimpleRNN)
- 📝 Long Short-Term Memory Network (LSTM)
- 🏗️ Stacked LSTM
- ⚡ Gated Recurrent Unit (GRU)

---

## 🎯 Project Objectives

- 📚 Understand and implement NLP-based sentiment classification.
- 🧹 Perform data cleaning and preprocessing on movie review text.
- 🔠 Convert textual reviews into numerical sequences using Tokenization.
- 📏 Apply sequence padding to prepare text data for neural networks.
- 🧠 Build and train multiple deep learning architectures.
- 📊 Evaluate models using standard classification metrics.
- 📈 Compare model performance and identify the most suitable architecture.
- 🔍 Analyze model predictions, confusion matrix, ROC curves, and review-length performance.
- 💬 Test trained models using custom movie review examples.

---

## 📂 Dataset

**IMDb 50K Movie Reviews Dataset**

The dataset contains 50,000 movie reviews labeled as Positive or Negative.

| Attribute | Description |
|---|---|
| Dataset | IMDb 50K Movie Reviews |
| Total Reviews | 50,000 |
| Input Feature | Movie Review Text |
| Target Label | Sentiment |
| Classes | Positive, Negative |
| Original Distribution | 25,000 Positive and 25,000 Negative |

### 📥 Dataset Source

[Kaggle – IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

The dataset is downloaded programmatically using **KaggleHub** within the notebook.

---

## 🛠️ Technologies & Libraries

| Technology | Purpose |
|---|---|
| 🐍 Python | Programming Language |
| 📓 Jupyter Notebook | Development Environment |
| 🧮 NumPy | Numerical Computation |
| 🐼 Pandas | Data Manipulation |
| 📊 Matplotlib | Data Visualization |
| 🎨 Seaborn | Statistical Visualization |
| 🤖 TensorFlow | Deep Learning Framework |
| 🧠 Keras | Neural Network Implementation |
| 🔤 NLP | Text Processing and Sentiment Analysis |
| 📈 Scikit-learn | Model Evaluation and Data Splitting |
| 📦 KaggleHub | Dataset Download |

---

## 🔄 Project Workflow

```text
IMDb Movie Review Dataset
          │
          ▼
   Data Loading
          │
          ▼
 Data Exploration
          │
          ▼
 Data Cleaning
          │
          ▼
 Text Preprocessing
          │
          ▼
 Train-Test Split
          │
          ▼
 Tokenization
          │
          ▼
 Sequence Padding
          │
          ▼
  Deep Learning Models
          │
          ├── ANN
          ├── SimpleRNN
          ├── LSTM
          ├── Stacked LSTM
          └── GRU
          │
          ▼
 Model Training
          │
          ▼
 Model Evaluation
          │
          ▼
 Performance Comparison
          │
          ▼
 Sentiment Prediction
```

---

## 🧹 Data Preprocessing

The dataset undergoes several preprocessing steps to improve the quality of the input data.

- 🔎 Dataset exploration and class distribution analysis
- 🧼 Removal of duplicate reviews
- ✂️ Text cleaning and normalization
- 🔤 Tokenization of review text
- 🔢 Conversion of text into numerical sequences
- 📏 Sequence padding for consistent input dimensions
- 🎯 Stratified Train-Test Split
- 🛡️ Tokenizer fitting on training data only to prevent data leakage

### 📊 Final Dataset Statistics

| Parameter | Value |
|---|---:|
| Original Reviews | 50,000 |
| Final Cleaned Reviews | 49,577 |
| Training Samples | 39,661 |
| Testing Samples | 9,916 |
| Vocabulary Limit | 10,000 |
| Maximum Sequence Length | 585 |
| Train-Test Ratio | 80:20 |

---

## 🧠 Deep Learning Models

### 1️⃣ Artificial Neural Network (ANN)

Architecture:

```text
Embedding Layer
      ↓
Flatten Layer
      ↓
Dense Layer (64 Neurons, ReLU)
      ↓
Output Layer (Sigmoid)
```

ANN provides a baseline deep learning approach for sentiment classification.

### 2️⃣ Simple Recurrent Neural Network (SimpleRNN)

Architecture:

```text
Embedding Layer
      ↓
SimpleRNN (64 Units)
      ↓
Dense Output Layer (Sigmoid)
```

SimpleRNN processes sequential text and learns basic contextual patterns.

### 3️⃣ Long Short-Term Memory (LSTM)

LSTM is designed to capture long-term dependencies in sequential text data and helps address the vanishing gradient problem associated with traditional RNNs.

### 4️⃣ Stacked LSTM

Stacked LSTM uses multiple LSTM layers to learn richer sequential representations and more complex patterns in review text.

### 5️⃣ Gated Recurrent Unit (GRU)

GRU uses gating mechanisms to control information flow through the network.

It provides an efficient recurrent architecture for learning sequential dependencies in text data.

---

## 📊 Model Performance Comparison

The following results were obtained from the reported model evaluation.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| ANN | 87.46% | 90.39% | 83.95% | 87.05% | 95.21% |
| SimpleRNN | 82.09% | 80.00% | 85.75% | 82.78% | 88.87% |
| LSTM | 87.66% | 85.55% | 90.74% | 88.07% | 94.26% |
| Stacked LSTM | 88.29% | 88.19% | 88.53% | 88.36% | 94.52% |
| GRU | 88.10% | 86.71% | 90.09% | 88.37% | 94.88% |

### 🏆 Key Findings

- 🥇 **Best Accuracy:** Stacked LSTM – 88.29%
- 🎯 **Best Precision:** ANN – 90.39%
- 🔍 **Best Recall:** LSTM – 90.74%
- ⚖️ **Best F1-Score:** GRU – 88.37%
- 📈 **Best ROC-AUC:** ANN – 95.21%

### 💡 Conclusion from Model Comparison

Stacked LSTM achieved the highest classification accuracy among the evaluated models.

GRU achieved the highest F1-score, indicating a strong balance between precision and recall.

ANN achieved the highest ROC-AUC, showing strong discrimination between positive and negative reviews.

Overall, **GRU is a strong balanced model**, while Stacked LSTM is the best model in terms of overall accuracy in this experiment.

---

## 📈 Evaluation & Analysis

The project includes:

- 📊 Accuracy comparison across models
- ⚖️ F1-score comparison
- 🎯 Precision and Recall evaluation
- 📈 ROC-AUC analysis
- 🧩 Confusion Matrix visualization
- 🔍 GRU review-length analysis
- 💬 Custom review sentiment prediction
- ⏱️ Model training and prediction-time analysis

---

## 💬 Custom Sentiment Prediction

The trained GRU model is tested on custom movie review examples.

| Review | Predicted Sentiment |
|---|---|
| This movie was absolutely fantastic. I loved every moment. | Positive 😊 |
| The movie was boring and disappointing. | Negative 😞 |
| Excellent acting, wonderful direction and a beautiful story. | Positive 😊 |
| Worst movie I have ever watched. Completely waste of time. | Negative 😞 |
| The film was average but some scenes were interesting. | Negative 😞 |
| A masterpiece with outstanding performances. | Positive 😊 |

The model predicts sentiment based on the learned patterns in the training dataset.

---

## 📁 Project Structure

```text
Deep-Learning-PR5-IMDb-Sentiment-Analysis/
│
├── 📓 Deep_Learning_Project_5.ipynb
│
├── 📄 README.md
│
├── 📋 requirements.txt
│
├── 📊 Deep_Learning_PR5_IMDb_Sentiment_Report.html
│
└── 📁 task7_outputs/
    │
    ├── 📁 CSV_Files/
    │   ├── model_comparison.csv
    │   ├── gru_confusion_matrix.csv
    │   ├── gru_sequence_length_analysis.csv
    │   └── custom_prediction_examples.csv
    │
    ├── 📁 JSON_Files/
    │   └── project_results_summary.json
    │
    └── 📁 PNG_Files/
        ├── model_accuracy_comparison.png
        ├── model_f1_comparison.png
        └── gru_confusion_matrix.png
```

---

## ⚙️ Installation & Execution

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
```

### 2️⃣ Navigate to the Project Directory

```bash
cd YOUR_REPOSITORY_NAME
```

### 3️⃣ Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4️⃣ Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5️⃣ Open the Project Notebook

Open:

```text
Deep_Learning_Project_5.ipynb
```

### 6️⃣ Execute the Notebook

Run the notebook cells sequentially from beginning to end.

The notebook downloads the IMDb dataset through KaggleHub as part of its execution.

**Note:** Internet access is required for dataset downloading. Model training may take considerable time depending on the system's hardware and available resources.

---

## 📦 Output Files

The `task7_outputs` directory contains organized project results.

### 📄 CSV Files
Structured tabular results for model comparison, confusion matrix, review-length analysis, and prediction examples.

### 🗂️ JSON Files
Machine-readable project summary and reported evaluation metrics.

### 🖼️ PNG Files
Visual representations of model performance and confusion matrix.

**Note:** Saved summary outputs represent previously reported project results. Re-running the notebook is recommended to regenerate and verify outputs in the current environment.

---

## 🎓 Learning Outcomes

Through this project, the following concepts were explored:

- Fundamentals of Natural Language Processing
- Text cleaning and preprocessing
- Tokenization and sequence padding
- Word Embedding
- Neural Network classification
- Recurrent Neural Networks
- LSTM and GRU architectures
- Deep Learning model training and evaluation
- Classification metrics and performance analysis
- Sentiment prediction on unseen text

---

## 🔮 Future Improvements

Potential future enhancements include:

- 🚀 Improving performance through hyperparameter tuning
- 🧠 Experimenting with Bidirectional LSTM and GRU
- 🔤 Using pretrained Word Embeddings
- 🤖 Exploring Transformer-based models such as BERT
- 🌐 Developing a web-based sentiment prediction application
- 📱 Creating an interactive user interface for review analysis
- 📊 Improving interpretability using explainable AI techniques

---

## 👨‍💻 Author

**Het Patel**

🎓 M.Sc. IT  
🏫 SKIPS University

📌 Deep Learning Practical Report 5

---

## ⭐ Acknowledgement

Thanks to the IMDb dataset contributors, Kaggle, TensorFlow, Keras, and the open-source community for providing the resources and tools used in this project.

---

<p align="center">
  <b>🎬 Turning Movie Reviews into Meaningful Insights with Deep Learning! 🧠</b>
</p>
