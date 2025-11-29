# Sentimind: Professional YouTube Sentiment Analysis Dashboard

Welcome to **Sentimind**, a comprehensive Data Science solution for analyzing sentiment in YouTube comments and text data. This project features a robust backend, advanced NLP techniques (SVM + VADER), and a professional-grade Streamlit dashboard.

## 🚀 Features

### 1. Professional Analyzer App (`analyzer-app.py`)

The premium interface designed for power users.

- **Batch Analysis**: Upload CSV files to process thousands of comments instantly.
- **Advanced Dashboard**: Interactive Plotly charts for deep insights.
- **YouTube Intelligence**: Analyze video engagement, sentiment trends over time, and more.
- **Secure**: API Keys are handled securely via backend configuration.

### 2. Standard App (`sentiment_analysis.py`)

The unified end-to-end application.

- **Model Studio**: Train custom SVM models using your own datasets.
- **Real-time Prediction**: Analyze single text inputs with confidence scores.
- **Visualizations**: Word Clouds, Pie Charts, and Trend Lines.

## 📂 Project Structure

```
sentiment_dashboard/
├── analyzer-app.py        # 🏆 Professional App (Start here!)
├── sentiment_analysis.py  # 🛠️ Standard App & Model Trainer
├── requirements.txt       # 📦 Project Dependencies
├── .env                   # 🔑 API Keys (Create this file)
├── data/                  # 📊 Datasets
├── eda_plots/             # 📈 Generated EDA Images
├── SVM_sentiment_model.pkl # 🧠 Trained Model
└── tfidf_vectorizer.pkl   # 🔤 Vectorizer
```

## 🛠️ Installation

1. **Clone the repository** (or navigate to the project folder):

    ```bash
    cd sentiment_dashboard
    ```

2. **Install Dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

3. **Set up API Key**:
    - Create a file named `.env` in this directory.
    - Add your YouTube Data API Key:

        ```
        YOUTUBE_API_KEY=your_api_key_here
        ```

## ▶️ Usage

### Run the Professional App

```bash
streamlit run analyzer-app.py
```

### Run the Standard App (for Training)

```bash
streamlit run sentiment_analysis.py
```

## 🧠 Model Details

- **Algorithm**: Support Vector Machine (SVM) with Linear Kernel.
- **Vectorization**: TF-IDF (Unigrams + Bigrams).
- **Lexicon**: NLTK VADER for rule-based sentiment scoring.
