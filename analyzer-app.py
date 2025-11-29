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
from sklearn.metrics import classification_report, accuracy_score, f1_score
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import joblib
import os
from dotenv import load_dotenv
import io
from typing import Tuple, Optional, Dict, List, Any

# --- Configuration & Setup ---
st.set_page_config(
    page_title="Sentimind Pro",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)
load_dotenv()

# --- Caching Resources ---
@st.cache_resource
def download_nltk_data():
    """Download necessary NLTK data."""
    resources = ['stopwords', 'wordnet', 'omw-1.4', 'vader_lexicon']
    for r in resources:
        try:
            nltk.download(r, quiet=True)
        except:
            pass

download_nltk_data()

# --- Custom CSS ---
def load_css():
    st.markdown("""
    <style>
        .main { background-color: #f8f9fa; }
        .stButton>button { width: 100%; border-radius: 8px; height: 3em; font-weight: 600; transition: all 0.3s; }
        .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
        .stMetric { background-color: white; padding: 20px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); border: 1px solid #e9ecef; }
        h1, h2, h3 { font-family: 'Inter', sans-serif; color: #1e293b; }
        .sidebar .sidebar-content { background-color: #ffffff; border-right: 1px solid #e2e8f0; }
        .css-1d391kg { padding-top: 3rem; }
        .stTabs [data-baseweb="tab-list"] { gap: 24px; }
        .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: transparent; border-radius: 4px 4px 0px 0px; gap: 1px; padding-top: 10px; padding-bottom: 10px; }
        .stTabs [aria-selected="true"] { background-color: transparent; border-bottom: 2px solid #3b82f6; color: #3b82f6; }
    </style>
    """, unsafe_allow_html=True)

load_css()

# --- Classes ---

class TextPreprocessor:
    """Handles text cleaning and preprocessing."""
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str): return ""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\@\w+|\#','', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = text.split()
        filtered_tokens = [self.lemmatizer.lemmatize(token) for token in tokens if token not in self.stop_words]
        return " ".join(filtered_tokens)

class YouTubeClient:
    """Handles interactions with the YouTube Data API."""
    def __init__(self, api_key: Optional[str]):
        self.api_key = api_key
        self.youtube = build("youtube", "v3", developerKey=api_key) if api_key else None

    def get_comments(self, video_id: str, max_results: int = 100) -> List[Dict[str, Any]]:
        if not self.youtube:
            return [{"error": "API Key missing."}]
        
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
            return [{"error": f"YouTube API Error: {e}"}]
        except Exception as e:
            return [{"error": f"Error: {e}"}]

class SentimentModel:
    """Manages the Machine Learning model."""
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.model_path = "SVM_sentiment_model.pkl"
        self.vect_path = "tfidf_vectorizer.pkl"
        self.load_model()

    def load_model(self) -> bool:
        try:
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vect_path)
            return True
        except FileNotFoundError:
            return False

    def train(self, df: pd.DataFrame, text_col: str, label_col: str) -> Dict[str, Any]:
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
        
        joblib.dump(svm, self.model_path)
        joblib.dump(tfidf, self.vect_path)
        self.model = svm
        self.vectorizer = tfidf
        
        return metrics

    def predict(self, text: str) -> Tuple[Optional[int], Optional[np.ndarray]]:
        if not self.model or not self.vectorizer:
            return None, None
        X = self.vectorizer.transform([text])
        pred = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]
        return pred, proba

# --- UI Components ---

def sidebar_settings():
    st.sidebar.image("https://img.icons8.com/fluency/96/brain.png", width=60)
    st.sidebar.title("Sentimind Pro")
    
    st.sidebar.divider()
    
    st.sidebar.subheader("⚙️ Settings")
    confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.5, 1.0, 0.6, 0.05, help="Minimum confidence to classify as Positive/Negative")
    
    st.sidebar.divider()
    st.sidebar.info("v2.0.0 | Professional Edition")
    
    return confidence_threshold

def home_page():
    st.title("Welcome to Sentimind Pro 🚀")
    st.markdown("### The Ultimate Sentiment Intelligence Platform")
    
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div style='background-color:white; padding:20px; border-radius:10px; border:1px solid #ddd;'>
            <h3>🤖 AI-Powered</h3>
            <p>State-of-the-art SVM models combined with VADER lexicon for robust analysis.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div style='background-color:white; padding:20px; border-radius:10px; border:1px solid #ddd;'>
            <h3>📺 YouTube Integration</h3>
            <p>Deep dive into video comments with engagement and time-series analytics.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div style='background-color:white; padding:20px; border-radius:10px; border:1px solid #ddd;'>
            <h3>📦 Batch Processing</h3>
            <p>Upload large datasets and get bulk predictions instantly.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("#### Quick Start")
    st.markdown("1. Go to **Dashboard** to analyze text or videos.\n2. Use **Batch Analysis** for CSV files.\n3. Visit **Model Studio** to retrain the AI.")

def dashboard_page(model_handler, api_key, threshold):
    st.title("📊 Analytics Dashboard")
    
    tab1, tab2 = st.tabs(["💬 Single Prediction", "📺 YouTube Intelligence"])
    
    with tab1:
        st.subheader("Real-time Text Analysis")
        col1, col2 = st.columns([2, 1])
        with col1:
            user_text = st.text_area("Enter text to analyze:", height=150, placeholder="Type something amazing...")
            if st.button("Analyze Text", type="primary"):
                if not user_text:
                    st.warning("Please enter some text.")
                else:
                    # SVM
                    pred, proba = model_handler.predict(user_text)
                    if pred is not None:
                        conf = proba[pred]
                        
                        if conf >= threshold:
                            sentiment = "Positive" if pred == 1 else "Negative"
                            color = "#2ecc71" if pred == 1 else "#e74c3c"
                        else:
                            sentiment = "Uncertain"
                            color = "#f1c40f"
                        
                        with col2:
                            st.markdown(f"### Result")
                            st.markdown(f"<div style='background-color:{color}; padding:15px; border-radius:8px; color:white; text-align:center; box-shadow:0 4px 6px rgba(0,0,0,0.1);'><h2>{sentiment}</h2></div>", unsafe_allow_html=True)
                            st.progress(conf)
                            st.caption(f"Confidence: {conf:.2%}")
                    else:
                        st.error("Model not loaded. Please train a model first.")
                    
                    # VADER
                    sid = SentimentIntensityAnalyzer()
                    scores = sid.polarity_scores(user_text)
                    st.divider()
                    st.write("VADER Lexicon Breakdown:")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Positive", f"{scores['pos']:.2f}")
                    c2.metric("Neutral", f"{scores['neu']:.2f}")
                    c3.metric("Negative", f"{scores['neg']:.2f}")
                    c4.metric("Compound", f"{scores['compound']:.2f}")

    with tab2:
        st.subheader("YouTube Video Analytics")
        if not api_key:
            st.error("API Key missing. Please set YOUTUBE_API_KEY in your .env file.")
        else:
            yt_client = YouTubeClient(api_key)
            vid_id = st.text_input("Enter YouTube Video ID:", placeholder="e.g., dQw4w9WgXcQ")
            
            if st.button("Fetch & Analyze", type="primary"):
                with st.status("Processing...", expanded=True) as status:
                    st.write("Fetching comments from YouTube...")
                    data = yt_client.get_comments(vid_id)
                    
                    if isinstance(data, list) and data and "error" in data[0]:
                        status.update(label="Error", state="error")
                        st.error(data[0]["error"])
                    elif data:
                        st.write("Analyzing sentiment...")
                        df = pd.DataFrame(data)
                        df['publishedAt'] = pd.to_datetime(df['publishedAt'])
                        
                        sid = SentimentIntensityAnalyzer()
                        df['vader_compound'] = df['text'].apply(lambda x: sid.polarity_scores(x)['compound'])
                        
                        if model_handler.model:
                            pred_labels = []
                            for txt in df['text']:
                                p, prob = model_handler.predict(txt)
                                if prob[p] >= threshold:
                                    pred_labels.append("Positive" if p == 1 else "Negative")
                                else:
                                    pred_labels.append("Neutral")
                            df['svm_label'] = pred_labels
                        else:
                            df['svm_label'] = df['vader_compound'].apply(lambda x: "Positive" if x > 0.05 else "Negative" if x < -0.05 else "Neutral")

                        status.update(label="Analysis Complete!", state="complete")
                        
                        # Metrics
                        st.divider()
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Total Comments", len(df))
                        m2.metric("Avg Sentiment", f"{df['vader_compound'].mean():.2f}")
                        m3.metric("Positive", (df['svm_label']=='Positive').sum())
                        m4.metric("Negative", (df['svm_label']=='Negative').sum())
                        
                        # Visualizations
                        st.divider()
                        c_a, c_b = st.columns([2, 1])
                        
                        with c_a:
                            st.write("#### Sentiment Trend Over Time")
                            if not df['publishedAt'].isnull().all():
                                df_daily = df.set_index('publishedAt').resample('D')['vader_compound'].mean().reset_index()
                                fig = px.line(df_daily, x='publishedAt', y='vader_compound', markers=True, line_shape='spline', template="plotly_white")
                                fig.update_traces(line_color='#3b82f6', line_width=3)
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.info("No timestamp data available.")
                            
                        with c_b:
                            st.write("#### Sentiment Distribution")
                            fig_pie = px.pie(df, names='svm_label', hole=0.5, color='svm_label', 
                                             color_discrete_map={'Positive':'#2ecc71', 'Negative':'#e74c3c', 'Neutral':'#95a5a6'})
                            st.plotly_chart(fig_pie, use_container_width=True)
                            
                        # Engagement
                        st.write("#### Engagement vs Sentiment")
                        fig_scat = px.scatter(df, x='vader_compound', y='likeCount', hover_data=['text'], color='svm_label', 
                                              color_discrete_map={'Positive':'#2ecc71', 'Negative':'#e74c3c', 'Neutral':'#95a5a6'}, size_max=40)
                        st.plotly_chart(fig_scat, use_container_width=True)
                        
                        # Data Table
                        with st.expander("View Raw Data"):
                            st.dataframe(df)

def batch_page(model_handler):
    st.title("📦 Batch Analysis")
    st.write("Upload a CSV file containing a text column to perform bulk sentiment analysis.")
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Preview:", df.head())
        
        text_col = st.selectbox("Select Text Column", df.columns)
        
        if st.button("Run Batch Analysis", type="primary"):
            if model_handler.model:
                with st.spinner("Analyzing..."):
                    preds = []
                    confs = []
                    for txt in df[text_col]:
                        p, prob = model_handler.predict(str(txt))
                        preds.append("Positive" if p == 1 else "Negative")
                        confs.append(prob[p])
                    
                    df['sentiment_pred'] = preds
                    df['confidence'] = confs
                
                st.success("Analysis Complete!")
                st.dataframe(df)
                
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Results CSV", csv, "batch_results.csv", "text/csv", key='download-csv')
            else:
                st.error("Model not loaded. Please train a model first.")

def training_page(model_handler):
    st.title("🛠️ Model Studio")
    st.markdown("Train a custom **Support Vector Machine (SVM)** model using your own labeled dataset.")
    
    uploaded_file = st.file_uploader("Upload Labeled CSV", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Data Preview:", df.head())
        
        c1, c2 = st.columns(2)
        text_col = c1.selectbox("Select Text Column", df.columns)
        label_col = c2.selectbox("Select Label Column", df.columns)
        
        if st.button("Train Model", type="primary"):
            with st.status("Training Model...", expanded=True) as status:
                st.write("Preprocessing text...")
                st.write("Vectorizing (TF-IDF)...")
                st.write("Fitting SVM...")
                metrics = model_handler.train(df, text_col, label_col)
                status.update(label="Training Successful!", state="complete")
            
            st.success("Model trained and saved successfully!")
            
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
            c2.metric("F1 Score", f"{metrics['f1']:.2%}")
            
            with st.expander("Detailed Classification Report"):
                st.json(metrics['report'])
            st.balloons()

# --- Main Entry Point ---

def main():
    threshold = sidebar_settings()
    api_key = os.getenv("YOUTUBE_API_KEY")
    
    model_handler = SentimentModel()
    
    # Top Navigation
    pages = {
        "Home": home_page,
        "Dashboard": lambda: dashboard_page(model_handler, api_key, threshold),
        "Batch Analysis": lambda: batch_page(model_handler),
        "Model Studio": lambda: training_page(model_handler)
    }
    
    selection = st.sidebar.radio("Navigate", list(pages.keys()))
    
    pages[selection]()

if __name__ == "__main__":
    main()
