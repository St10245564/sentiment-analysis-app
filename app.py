import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import json
import io
import base64
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
import numpy as np
from wordcloud import WordCloud
import plotly.express as px
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from lime.lime_text import LimeTextExplainer
from sklearn.pipeline import Pipeline
import re
import time

# Download NLTK data safely
for pkg in ["punkt", "stopwords"]:
    try:
        nltk.data.find(pkg)
    except LookupError:
        nltk.download(pkg)

# Streamlit config
st.set_page_config(
    page_title="Sentiment Analysis Pro", 
    page_icon="😊", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with modern design
st.markdown("""
<style>
    /* Main background with subtle animation */
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    .stApp {
        background: linear-gradient(-45deg, #f5f7fa, #e4edf5, #f0f5ff, #e8f4f8);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
    }
    
    /* Headers */
    .main-header {
        font-size: 3.5rem;
        background: linear-gradient(90deg, #4f46e5, #7c3aed, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 800;
        padding: 10px;
        text-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
    
    .section-header {
        font-size: 1.8rem;
        color: #1e293b;
        margin-bottom: 1.5rem;
        font-weight: 700;
        border-left: 5px solid #4f46e5;
        padding-left: 15px;
        background: rgba(255,255,255,0.7);
        padding: 15px;
        border-radius: 0 10px 10px 0;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);
    }
    
    /* Cards */
    .card {
        background: rgba(255, 255, 255, 0.85);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid rgba(255,255,255,0.5);
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.12);
    }
    
    /* Sentiment styling */
    .sentiment-positive {
        color: #10b981;
        font-weight: 800;
        background: rgba(16, 185, 129, 0.1);
        padding: 5px 12px;
        border-radius: 20px;
        display: inline-block;
    }
    
    .sentiment-negative {
        color: #ef4444;
        font-weight: 800;
        background: rgba(239, 68, 68, 0.1);
        padding: 5px 12px;
        border-radius: 20px;
        display: inline-block;
    }
    
    .sentiment-neutral {
        color: #f59e0b;
        font-weight: 800;
        background: rgba(245, 158, 11, 0.1);
        padding: 5px 12px;
        border-radius: 20px;
        display: inline-block;
    }
    
    /* Progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(79, 70, 229, 0.2);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(79, 70, 229, 0.3);
    }
    
    /* Sidebar */
    .css-1d391kg, .css-1lcbmhc {
        background: rgba(255, 255, 255, 0.9);
        box-shadow: 2px 0 10px rgba(0,0,0,0.05);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.7);
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        font-weight: 600;
        border: 1px solid rgba(0,0,0,0.05);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        color: white;
    }
    
    /* Text areas */
    .stTextArea textarea {
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        padding: 15px;
        font-size: 16px;
        transition: all 0.3s ease;
    }
    
    .stTextArea textarea:focus {
        border-color: #4f46e5;
        box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.2);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 1.5rem;
    }
    
    /* Dataframes */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    
    /* Success message */
    .stSuccess {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 10px;
        color: #065f46;
    }
    
    /* Warning message */
    .stWarning {
        background: rgba(245, 158, 11, 0.1);
        border: 1px solid rgba(245, 158, 11, 0.2);
        border-radius: 10px;
        color: #92400e;
    }
    
    /* Error message */
    .stError {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.2);
        border-radius: 10px;
        color: #991b1b;
    }
    
    /* Info message */
    .stInfo {
        background: rgba(59, 130, 246, 0.1);
        border: 1px solid rgba(59, 130, 246, 0.2);
        border-radius: 10px;
        color: #1e40af;
    }
</style>
""", unsafe_allow_html=True)


# ======================  SENTIMENT ANALYZER  ======================
class SentimentAnalyzer:
    def __init__(self, api_key):
        self.api_key = api_key
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.api_url = "https://router.huggingface.co/hf-inference/models/cardiffnlp/twitter-roberta-base-sentiment-latest"

    @st.cache_data(show_spinner=False)
    def analyze_sentiment(_self, text):
        """Cached sentiment analysis to avoid duplicate API calls."""
        try:
            payload = {"inputs": text}
            response = requests.post(_self.api_url, headers=_self.headers, json=payload)
            if response.status_code == 200:
                result = response.json()
                return _self._process_sentiment_result(result)
            elif response.status_code == 429:
                st.warning("⏳ Rate limit reached. Try again later.")
                return None
            else:
                st.error(f"🚨 API Error {response.status_code}: {response.text}")
                return None
        except Exception as e:
            st.error(f"🚨 Error analyzing sentiment: {e}")
            return None

    def _process_sentiment_result(self, result):
        if isinstance(result, list) and len(result) > 0:
            sentiment_data = result[0]
            label_map = {'LABEL_0': 'negative', 'LABEL_1': 'neutral', 'LABEL_2': 'positive'}
            processed = [{'label': label_map.get(i['label'], i['label']), 'score': i['score']} for i in sentiment_data]
            return sorted(processed, key=lambda x: x['score'], reverse=True)
        return None

    def batch_analyze(self, texts):
        results = []
        for text in texts:
            if text.strip():
                r = self.analyze_sentiment(text)
                if r:
                    results.append({
                        'text': text,
                        'sentiment': r[0]['label'],
                        'confidence': r[0]['score'],
                        'all_scores': r
                    })
        return results


# ======================  TEXT PROCESSOR  ======================
class TextProcessor:
    @staticmethod
    def extract_keywords(text, max_keywords=10):
        try:
            tokens = word_tokenize(text.lower())
            sw = set(stopwords.words("english"))
            words = [t for t in tokens if t.isalpha() and t not in sw and len(t) > 2]
            freq = {}
            for w in words:
                freq[w] = freq.get(w, 0) + 1
            return [w for w, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:max_keywords]]
        except Exception as e:
            st.warning(f"⚠️ Keyword extraction failed: {e}")
            return []

    @staticmethod
    def generate_lime_explanation(text, analyzer, num_features=10):
        """Generate a LIME explanation with improved rendering."""
        try:
            def predict_proba(texts):
                probs = []
                for t in texts:
                    res = analyzer.analyze_sentiment(t)
                    if res:
                        pdict = {i['label']: i['score'] for i in res}
                        probs.append([pdict.get('negative', 0),
                                      pdict.get('neutral', 0),
                                      pdict.get('positive', 0)])
                    else:
                        probs.append([0.33, 0.33, 0.33])
                return np.array(probs)

            explainer = LimeTextExplainer(class_names=['negative', 'neutral', 'positive'])
            explanation = explainer.explain_instance(
                text[:512], predict_proba, num_features=num_features, labels=[0, 1, 2], num_samples=100
            )

            # Render explanation as a table with highlighted words
            explanation_html = "<div style='font-family: Poppins, sans-serif; line-height: 1.5;'>"
            explanation_html += "<h4>🎯 Prediction Probabilities</h4>"
            explanation_html += "<ul>"
            for label, prob in zip(['Negative', 'Neutral', 'Positive'], explanation.predict_proba):
                explanation_html += f"<li><strong>{label}:</strong> {prob:.2%}</li>"
            explanation_html += "</ul>"

            explanation_html += "<h4>🔍 Highlighted Words</h4>"
            explanation_html += "<p>"
            for word, weight in explanation.as_list():
                color = "#10b981" if weight > 0 else "#ef4444"
                explanation_html += f"<span style='background-color: {color}; color: white; padding: 2px 4px; margin: 2px; border-radius: 4px;'>{word} ({weight:.2f})</span> "
            explanation_html += "</p></div>"

            return explanation_html
        except Exception as e:
            st.warning(f"⚠️ LIME explanation failed: {e}")
            return None


# ======================  VISUALIZATIONS  ======================
class VisualizationGenerator:
    @staticmethod
    def create_sentiment_distribution(df):
        if df.empty: return None
        counts = df['sentiment'].value_counts()
        fig = px.pie(
            values=counts.values,
            names=counts.index,
            title="📊 Sentiment Distribution",
            color=counts.index,
            color_discrete_map={'positive': '#10b981', 'negative': '#ef4444', 'neutral': '#f59e0b'}
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(
            font=dict(size=14),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        return fig

    @staticmethod
    def create_confidence_histogram(df):
        if df.empty: return None
        fig = px.histogram(
            df, x='confidence', color='sentiment',
            title="📈 Confidence Score Distribution",
            color_discrete_map={'positive': '#10b981', 'negative': '#ef4444', 'neutral': '#f59e0b'}
        )
        fig.update_layout(
            font=dict(size=14),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        return fig

    @staticmethod
    def create_wordcloud(keyword_lists):
        if not keyword_lists: return None
        all_words = ' '.join([' '.join(lst) for lst in keyword_lists])
        if not all_words.strip(): return None
        wc = WordCloud(width=800, height=400, background_color='white', 
                      colormap='viridis', max_words=50).generate(all_words)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        ax.set_title('☁️ Frequent Keywords Word Cloud')
        return fig


# ======================  EXPORT HANDLER  ======================
class ExportHandler:
    @staticmethod
    def export_to_csv(df):
        return df.to_csv(index=False).encode('utf-8')

    @staticmethod
    def export_to_json(results):
        return json.dumps(results, indent=2).encode('utf-8')

    @staticmethod
    def export_to_pdf(df):
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=letter)
        styles = getSampleStyleSheet()
        story = [Paragraph("Sentiment Analysis Report", styles['Title']), Spacer(1, 12)]
        summary = [
            ['Metric', 'Value'],
            ['Total Texts', len(df)],
            ['Positive', len(df[df.sentiment == 'positive'])],
            ['Negative', len(df[df.sentiment == 'negative'])],
            ['Neutral', len(df[df.sentiment == 'neutral'])],
            ['Avg Confidence', f"{df.confidence.mean():.3f}"]
        ]
        t = Table(summary)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(t)
        doc.build(story)
        buf.seek(0)
        return buf


# ======================  MAIN APP  ======================
def main():
    st.markdown('<h1 class="main-header">😊 Sentiment Analysis Pro</h1>', unsafe_allow_html=True)
    
    # Sidebar with improved design
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        api_key = st.text_input(
            "🔑 Hugging Face API Key", 
            value= os.environ.get('api_key'), 
            type="password",
            help="Enter your Hugging Face API key with 'read' permission"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("### ℹ️ About")
        st.info("""
        This app analyzes text sentiment using:
        - 🤖 Advanced AI models
        - 📊 Interactive visualizations
        - 🔍 Detailed explanations
        - 📥 Multiple export options
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    if not api_key:
        st.warning("⚠️ Enter your Hugging Face API key to continue.")
        st.info("🔗 Create one at https://huggingface.co/settings/tokens with 'read' permission.")
        return

    analyzer = SentimentAnalyzer(api_key)
    processor = TextProcessor()
    viz = VisualizationGenerator()
    exporter = ExportHandler()

    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Single Text", "📚 Batch Analysis", "📊 Visualizations", "📥 Export"])

    # ----- SINGLE TEXT -----
    with tab1:
        st.markdown('<div class="section-header">🔍 Single Text Analysis</div>', unsafe_allow_html=True)
        
        
        txt = st.text_area(
            "Enter text to analyze:", 
            height=120,
            placeholder="Type or paste your text here for sentiment analysis..."
        )
        
        if st.button("🚀 Analyze Sentiment", key="single_analyze"):
            if txt.strip():
                with st.spinner("🔮 Analyzing sentiment..."):
                    # Add a small delay for better UX
                    time.sleep(0.5)
                    res = analyzer.analyze_sentiment(txt)
                    if res:
                        top = res[0]
                        color_class = {
                            'positive': 'sentiment-positive',
                            'negative': 'sentiment-negative', 
                            'neutral': 'sentiment-neutral'
                        }[top['label']]
                        
                        st.markdown(f"### Sentiment: <span class='{color_class}'>{top['label'].upper()} 😊</span>", unsafe_allow_html=True)
                        st.write(f"**Confidence:** {top['score']:.3f}")
                        st.progress(float(top['score']))
                        
                        st.subheader("📋 Detailed Scores:")
                        cols = st.columns(3)
                        for i, r in enumerate(res):
                            with cols[i]:
                                emoji = "😊" if r['label'] == 'positive' else "😐" if r['label'] == 'neutral' else "😞"
                                st.metric(
                                    label=f"{emoji} {r['label'].title()}", 
                                    value=f"{r['score']:.3f}"
                                )

                        # Keywords
                        st.subheader("🔑 Extracted Keywords:")
                        kw = processor.extract_keywords(txt)
                        if kw:
                            st.write(", ".join([f"`{k}`" for k in kw]))
                        else:
                            st.info("No significant keywords found.")

                        # LIME Explanation
                        st.subheader("🧠 LIME Explanation:")
                        with st.spinner("Generating explanation..."):
                            exp = processor.generate_lime_explanation(txt, analyzer)
                            if exp:
                                st.markdown(exp, unsafe_allow_html=True)
                            else:
                                st.info("Could not generate explanation.")
            else:
                st.error("❌ Please enter text first.")
        st.markdown('</div>', unsafe_allow_html=True)

    # ----- BATCH -----
    with tab2:
        st.markdown('<div class="section-header">📚 Batch Analysis</div>', unsafe_allow_html=True)
        
        
        text_input = st.text_area(
            "Enter multiple texts (one per line):", 
            height=200,
            placeholder="Enter each text on a new line..."
        )
        
        if st.button("🚀 Analyze Batch", key="batch_analyze"):
            if text_input.strip():
                texts = [t.strip() for t in text_input.splitlines() if t.strip()]
                with st.spinner(f"🔮 Analyzing {len(texts)} texts..."):
                    # Add progress for better UX
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)
                    
                    results = analyzer.batch_analyze(texts)
                    df = pd.DataFrame(results)
                    df["keywords"] = df["text"].apply(lambda x: processor.extract_keywords(x))
                    st.session_state.batch_results = df
                    
                    st.success(f"✅ Batch analysis complete! Processed {len(results)} texts.")
                    
                    # Display results in a nice dataframe
                    st.subheader("📋 Analysis Results")
                    display_df = df[["text", "sentiment", "confidence"]].copy()
                    display_df["sentiment"] = display_df["sentiment"].apply(
                        lambda x: f"😊 {x}" if x == "positive" else f"😐 {x}" if x == "neutral" else f"😞 {x}"
                    )
                    st.dataframe(display_df, use_container_width=True)
            else:
                st.error("❌ Enter at least one line of text.")
        st.markdown('</div>', unsafe_allow_html=True)

    # ----- VISUALIZATIONS -----
    with tab3:
        st.markdown('<div class="section-header">📊 Visualizations</div>', unsafe_allow_html=True)
        
        if "batch_results" in st.session_state and not st.session_state.batch_results.empty:
            df = st.session_state.batch_results
            
            # Create two columns for charts
            col1, col2 = st.columns(2)
            
            with col1:
               
                st.subheader("📊 Sentiment Distribution")
                dist_fig = viz.create_sentiment_distribution(df)
                if dist_fig:
                    st.plotly_chart(dist_fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
               
                st.subheader("📈 Confidence Distribution")
                conf_fig = viz.create_confidence_histogram(df)
                if conf_fig:
                    st.plotly_chart(conf_fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Word cloud in full width
            
            st.subheader("☁️ Keyword Word Cloud")
            wc_fig = viz.create_wordcloud(df["keywords"].tolist())
            if wc_fig:
                st.pyplot(wc_fig)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("ℹ️ Run a batch analysis first to see visualizations.")

    # ----- EXPORT -----
    with tab4:
        st.markdown('<div class="section-header">📥 Export Results</div>', unsafe_allow_html=True)
        
        if "batch_results" in st.session_state and not st.session_state.batch_results.empty:
            df = st.session_state.batch_results
            
            
            st.subheader("💾 Download Options")
            
            # Create three columns for download buttons
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.download_button(
                    "📥 Download CSV", 
                    exporter.export_to_csv(df),
                    file_name="sentiment_results.csv", 
                    mime="text/csv"
                )
            
            with col2:
                st.download_button(
                    "📥 Download JSON",
                    exporter.export_to_json(df.to_dict('records')),
                    file_name="sentiment_results.json", 
                    mime="application/json"
                )
            
            with col3:
                if st.button("📄 Generate PDF Report"):
                    with st.spinner("Creating PDF..."):
                        pdf = exporter.export_to_pdf(df)
                        st.download_button(
                            "📥 Download PDF", 
                            pdf, 
                            file_name="sentiment_report.pdf", 
                            mime="application/pdf"
                        )
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Display the data
            
            st.subheader("📋 Full Results Table")
            st.dataframe(df, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("ℹ️ Run a batch analysis first to enable exports.")


if __name__ == "__main__":
    main()