import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import joblib
import os
from dotenv import load_dotenv
import io

# --- Configuration & Setup ---
st.set_page_config(page_title="Sentimind: Pro Sentiment Analysis", page_icon="🧠", layout="wide")
load_dotenv()

# Ensure NLTK data is downloaded
@st.cache_resource
def download_nltk_data():
    resources = ['stopwords', 'wordnet', 'omw-1.4', 'vader_lexicon']
    for r in resources:
        try:
            nltk.download(r, quiet=True)
        except:
            pass

download_nltk_data()

# --- Custom CSS ---
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; font-weight: bold; }
    .stMetric { background-color: white; padding: 15px; border-radius: 10px; box-shadow: 0 2px 5px rgba(0,0,0,0.05); }
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; color: #2c3e50; }
    .sidebar .sidebar-content { background-color: #ffffff; }
</style>
""", unsafe_allow_html=True)

# --- Classes ---

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        if not isinstance(text, str): return ""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\@\w+|\#','', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = text.split()
        filtered_tokens = [self.lemmatizer.lemmatize(token) for token in tokens if token not in self.stop_words]
        return " ".join(filtered_tokens)

class YouTubeClient:
    def __init__(self, api_key):
        self.api_key = api_key
        self.youtube = build("youtube", "v3", developerKey=api_key) if api_key else None

    def get_comments(self, video_id, max_results=100):
        if not self.youtube:
            return {"error": "API Key missing. Please check your .env file."}
        
        comments_data = []
        try:
            request = self.youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=min(max_results, 100),
                textFormat="plainText"
            )
            response = request.execute()

            for item in response.get("items", []):
                snippet = item["snippet"]["topLevelComment"]["snippet"]
                comments_data.append({
                    "text": snippet["textDisplay"],
                    "publishedAt": snippet["publishedAt"],
                    "likeCount": snippet["likeCount"]
                })
            return comments_data
        except HttpError as e:
            return {"error": f"YouTube API Error: {e}"}
        except Exception as e:
            return {"error": f"Error: {e}"}

class SentimentModel:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.model_path = "SVM_sentiment_model.pkl"
        self.vect_path = "tfidf_vectorizer.pkl"
        self.load_model()

    def load_model(self):
        try:
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vect_path)
            return True
        except FileNotFoundError:
            return False

    def train(self, df, text_col, label_col):
        preprocessor = TextPreprocessor()
        df['cleaned_text'] = df[text_col].apply(preprocessor.clean_text)
        
        tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        X = tfidf.fit_transform(df['cleaned_text'])
        y = df[label_col]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        svm = SVC(kernel='linear', probability=True)
        svm.fit(X_train, y_train)
        
        y_pred = svm.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred, average='weighted'),
            "report": classification_report(y_test, y_pred, output_dict=True)
        }
        
        # Save
        joblib.dump(svm, self.model_path)
        joblib.dump(tfidf, self.vect_path)
        self.model = svm
        self.vectorizer = tfidf
        
        return metrics

    def predict(self, text):
        if not self.model or not self.vectorizer:
            return None, None
        X = self.vectorizer.transform([text])
        pred = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]
        return pred, proba

# --- Main Application ---

def main():
    st.sidebar.image("https://img.icons8.com/fluency/96/brain.png", width=60)
    st.sidebar.title("Sentimind")
    st.sidebar.markdown("End-to-End Sentiment Analysis Solution")
    
    app_mode = st.sidebar.selectbox("Navigate", ["Dashboard", "Model Training", "About"])
    
    model_handler = SentimentModel()
    
    if app_mode == "Dashboard":
        dashboard_ui(model_handler)
    elif app_mode == "Model Training":
        training_ui(model_handler)
    elif app_mode == "About":
        about_ui()

def dashboard_ui(model_handler):
    st.title("📊 Sentiment Dashboard")
    
    tab1, tab2 = st.tabs(["Single Prediction", "YouTube Analysis"])
    
    with tab1:
        st.subheader("Real-time Text Analysis")
        col1, col2 = st.columns([2, 1])
        with col1:
            user_text = st.text_area("Enter text to analyze:", height=150, placeholder="Type something...")
            if st.button("Analyze Text", type="primary"):
                if not user_text:
                    st.warning("Please enter some text.")
                else:
                    # SVM
                    pred, proba = model_handler.predict(user_text)
                    if pred is not None:
                        sentiment = "Positive" if pred == 1 else "Negative"
                        color = "#2ecc71" if pred == 1 else "#e74c3c"
                        conf = proba[pred]
                        
                        with col2:
                            st.markdown(f"### Result")
                            st.markdown(f"<div style='background-color:{color}; padding:10px; border-radius:5px; color:white; text-align:center;'><h2>{sentiment}</h2></div>", unsafe_allow_html=True)
                            st.progress(conf)
                            st.caption(f"Confidence: {conf:.2%}")
                    else:
                        st.error("Model not loaded. Please train a model first.")
                    
                    # VADER
                    sid = SentimentIntensityAnalyzer()
                    scores = sid.polarity_scores(user_text)
                    st.divider()
                    st.write("VADER Lexicon Analysis:")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Positive", scores['pos'])
                    c2.metric("Neutral", scores['neu'])
                    c3.metric("Negative", scores['neg'])
                    c4.metric("Compound", scores['compound'])

    with tab2:
        st.subheader("YouTube Video Intelligence")
        api_key = os.getenv("YOUTUBE_API_KEY")
        if not api_key:
            st.error("API Key not found. Please set `YOUTUBE_API_KEY` in your `.env` file.")
        else:
            yt_client = YouTubeClient(api_key)
            vid_id = st.text_input("Enter YouTube Video ID:", placeholder="e.g., dQw4w9WgXcQ")
            
            if st.button("Fetch & Analyze", type="primary"):
                with st.spinner("Mining comments..."):
                    data = yt_client.get_comments(vid_id)
                
                if isinstance(data, dict) and "error" in data:
                    st.error(data["error"])
                elif data:
                    df = pd.DataFrame(data)
                    df['publishedAt'] = pd.to_datetime(df['publishedAt'])
                    
                    # Sentiment Analysis
                    sid = SentimentIntensityAnalyzer()
                    df['vader_compound'] = df['text'].apply(lambda x: sid.polarity_scores(x)['compound'])
                    
                    if model_handler.model:
                        pred_labels = []
                        for txt in df['text']:
                            p, _ = model_handler.predict(txt)
                            pred_labels.append("Positive" if p == 1 else "Negative")
                        df['svm_label'] = pred_labels
                    else:
                        df['svm_label'] = df['vader_compound'].apply(lambda x: "Positive" if x > 0.05 else "Negative" if x < -0.05 else "Neutral")

                    # Metrics
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total Comments", len(df))
                    m2.metric("Avg Sentiment", f"{df['vader_compound'].mean():.2f}")
                    m3.metric("Pos/Neg Ratio", f"{(df['svm_label']=='Positive').sum()}/{(df['svm_label']=='Negative').sum()}")
                    
                    # Visualizations
                    st.divider()
                    c_a, c_b = st.columns([2, 1])
                    
                    with c_a:
                        st.write("#### Sentiment Trend")
                        df_daily = df.set_index('publishedAt').resample('D')['vader_compound'].mean().reset_index()
                        fig = px.line(df_daily, x='publishedAt', y='vader_compound', markers=True, line_shape='spline')
                        st.plotly_chart(fig, use_container_width=True)
                        
                    with c_b:
                        st.write("#### Distribution")
                        fig_pie = px.pie(df, names='svm_label', hole=0.4, color='svm_label', color_discrete_map={'Positive':'#2ecc71', 'Negative':'#e74c3c', 'Neutral':'#95a5a6'})
                        st.plotly_chart(fig_pie, use_container_width=True)
                        
                    # Engagement
                    st.write("#### Engagement vs Sentiment")
                    fig_scat = px.scatter(df, x='vader_compound', y='likeCount', hover_data=['text'], color='svm_label')
                    st.plotly_chart(fig_scat, use_container_width=True)
                    
                    # Data Table
                    with st.expander("View Raw Data"):
                        st.dataframe(df)

def training_ui(model_handler):
    st.title("🛠️ Model Training Studio")
    st.write("Train a custom Sentiment Analysis model using your own data.")
    
    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Data Preview:", df.head())
        
        c1, c2 = st.columns(2)
        text_col = c1.selectbox("Select Text Column", df.columns)
        label_col = c2.selectbox("Select Label Column", df.columns)
        
        if st.button("Start Training"):
            with st.spinner("Training in progress... This may take a moment."):
                metrics = model_handler.train(df, text_col, label_col)
            
            st.success("Training Complete!")
            st.json(metrics)
            st.balloons()

def about_ui():
    st.title("About Sentimind")
    st.info("This application demonstrates a professional end-to-end Data Science workflow.")
    st.markdown("""
    **Tech Stack:**
    - **Frontend**: Streamlit
    - **NLP**: NLTK, Scikit-learn (TF-IDF)
    - **Model**: Support Vector Machine (SVM)
    - **Visualization**: Plotly, WordCloud
    - **API**: YouTube Data API v3
    
    **Created by**: Antigravity Agent
    """)

if __name__ == "__main__":
    main()
