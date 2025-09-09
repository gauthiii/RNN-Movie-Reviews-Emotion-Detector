# IMDB Sentiment Analysis with Simple RNN

## 📌 Project Overview
This project demonstrates an end-to-end **sentiment analysis pipeline** using a **Simple Recurrent Neural Network (RNN)** on the IMDB movie reviews dataset. The model classifies movie reviews as either **positive** or **negative**.

---

## 🔑 Key Components

### 1. Dataset
- **IMDB Movie Reviews Dataset** (25,000 training, 25,000 testing samples).
- Reviews are pre-tokenized into integers.
- Limited to the **10,000 most frequent words** for efficiency.

### 2. Preprocessing
- Reviews converted into sequences of integers.
- Padded to a uniform length (`max_len = 500`).
- Reverse word index mapping created to decode tokens back into words.

### 3. Model Architecture
- **Embedding Layer**: Maps word indices → dense vectors (128 dimensions).
- **SimpleRNN Layer (128 units, ReLU activation)**: Learns sequential dependencies.
- **Dense Output Layer**: Single neuron with sigmoid activation → predicts probability of positive sentiment.

### 4. Training
- Optimizer: **Adam**
- Loss: **Binary Crossentropy**
- Metric: **Accuracy**
- EarlyStopping with patience = 5 to prevent overfitting.
- Validation split: 20% of training data.

### 5. Results
- Training accuracy climbed above **90%**.
- Validation accuracy plateaued around **78–79%**, showing signs of **overfitting**.
- Some instability in training loss due to RNN + ReLU.

### 6. Saving & Reuse
- Model saved as **`simple_rnn_imdb.h5`** for later inference.
- Helper functions included for decoding reviews and preprocessing new text.

---

## ⚖️ Strengths
- Provides a **clear end-to-end workflow**.
- Great **educational example** of how RNNs handle text data.
- Includes **helper functions** for easier extension into applications (e.g., Streamlit).

---

## 🚩 Limitations
- **SimpleRNN + ReLU** can cause exploding gradients and unstable training.
- Padding tokens are not masked (`mask_zero=True` not used).
- Evidence of **overfitting** (train acc ~0.95 vs val acc ~0.79).
- Model saved in legacy `.h5` format, which may cause issues in newer Keras versions.

---

## 🎯 Possible Improvements
1. Replace SimpleRNN with **LSTM/GRU** or **Bidirectional LSTM**.
2. Enable **masking** in the embedding layer to ignore padding tokens.
3. Add **Dropout layers** for regularization.
4. Save in the modern **`.keras` format** instead of `.h5`.
5. Include richer evaluation metrics (confusion matrix, precision, recall, F1, ROC-AUC).
6. Enhance preprocessing with better tokenization to handle raw user-written reviews.

---

## 🗣️ How to Present This Project
- *“This project demonstrates how to build a sentiment analysis model using recurrent neural networks. I worked with the IMDB dataset, preprocessed the reviews into fixed-length sequences, and trained a SimpleRNN-based classifier. The model achieves around 79% validation accuracy, which highlights the challenges of using basic RNNs for long sequences. I also implemented early stopping, helper functions for decoding and prediction, and model saving for later deployment. While this setup is great as a learning baseline, future iterations could use LSTMs or GRUs to improve stability and accuracy.”*

---

## 📂 File Structure
- `simpleRNN_small.ipynb` → Jupyter Notebook containing the full workflow.
- `simple_rnn_imdb.h5` → Trained model file.
- `README.txt` → This documentation file.

---

## 🚀 Next Steps
- Deploy the model as a **web app using Streamlit** for interactive sentiment prediction.
- Experiment with **modern NLP approaches** like Transformers for comparison.
