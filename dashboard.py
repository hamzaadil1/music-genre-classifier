# 🎵 Beautiful Music Genre Classification Dashboard 🎵

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
import numpy as np
import os
import tempfile
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

try:
    from predict import GenrePredictor
    from config import RESULTS_DIR, FEATURES_CSV, GENRES
except ImportError as e:
    st.error(f"Import error: {e}. Please make sure all required files are present.")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="🎵 Music Genre AI", 
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Beautiful Custom CSS with gradients and modern styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    .main {
        font-family: 'Poppins', sans-serif;
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .subtitle {
        text-align: center;
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 3rem;
        font-weight: 300;
    }
    
    .metric-container {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        border: 1px solid rgba(255,255,255,0.2);
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 2rem;
        border-radius: 20px;
        margin: 1rem 0;
        box-shadow: 0 10px 40px rgba(0,0,0,0.15);
        border: 1px solid rgba(255,255,255,0.3);
    }
    
    .genre-badge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1.2rem;
        display: inline-block;
        margin: 0.5rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .confidence-score {
        font-size: 2rem;
        font-weight: 700;
        color: #2e7d32;
        text-align: center;
    }
    
    .sidebar .stSelectbox > div > div {
        background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
        border-radius: 10px;
    }
    
    .stProgress .st-bo {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .chart-container {
        background: rgba(255,255,255,0.9);
        padding: 1rem;
        border-radius: 15px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main Header with beautiful styling
st.markdown('<h1 class="main-header">🎵 AI Music Genre Classifier 🎵</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Powered by Machine Learning • Identify music genres instantly</p>', unsafe_allow_html=True)

# Load model metrics
@st.cache_data
def load_model_metrics():
    metrics_path = os.path.join(RESULTS_DIR, 'model_metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None

# Initialize predictor with error handling
@st.cache_resource
def load_predictor():
    try:
        return GenrePredictor()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

predictor = load_predictor()
model_metrics = load_model_metrics()

# Sidebar with beautiful styling
st.sidebar.markdown("## 🎼 Upload Audio File")
st.sidebar.markdown("*Upload an audio file to classify its genre*")

uploaded_file = st.sidebar.file_uploader(
    "Choose an audio file", 
    type=["wav", "mp3", "m4a", "flac", "ogg"],
    help="Supported formats: WAV, MP3, M4A, FLAC, OGG"
)

# Add model info to sidebar
if model_metrics:
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 🤖 Model Performance")
    best_model = model_metrics.get('best_model', 'Unknown')
    best_accuracy = model_metrics.get('best_accuracy', 0.0)
    st.sidebar.success(f"**Best Model:** {best_model}")
    st.sidebar.info(f"**Accuracy:** {best_accuracy:.1%}")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    # Dataset Overview
    st.markdown("### 📊 Dataset Overview")
    if os.path.exists(FEATURES_CSV):
        df = pd.read_csv(FEATURES_CSV)
        
        # Dataset stats in beautiful cards
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        
        with metric_col1:
            st.markdown(
                f"""
                <div class="metric-container">
                    <h3 style="margin:0; color:#667eea;">📁 Total Samples</h3>
                    <h2 style="margin:0; color:#2c3e50;">{df.shape[0]:,}</h2>
                </div>
                """, unsafe_allow_html=True
            )
        
        with metric_col2:
            st.markdown(
                f"""
                <div class="metric-container">
                    <h3 style="margin:0; color:#667eea;">🎵 Genres</h3>
                    <h2 style="margin:0; color:#2c3e50;">{df['label'].nunique()}</h2>
                </div>
                """, unsafe_allow_html=True
            )
        
        with metric_col3:
            st.markdown(
                f"""
                <div class="metric-container">
                    <h3 style="margin:0; color:#667eea;">🔊 Features</h3>
                    <h2 style="margin:0; color:#2c3e50;">{df.shape[1]-1}</h2>
                </div>
                """, unsafe_allow_html=True
            )
        
        # Beautiful Genre Distribution Chart
        st.markdown("### 🎨 Genre Distribution")
        genre_counts = df['label'].value_counts()
        
        fig_dist = px.bar(
            x=genre_counts.index,
            y=genre_counts.values,
            title="Distribution of Music Genres in Dataset",
            labels={'x': 'Music Genre', 'y': 'Number of Samples'},
            color=genre_counts.values,
            color_continuous_scale='viridis'
        )
        fig_dist.update_layout(
            template='plotly_white',
            title_font_size=16,
            height=400
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Model Performance Comparison
        if model_metrics:
            st.markdown("### 🏆 Model Performance Comparison")
            
            # Extract model data for visualization
            models = []
            accuracies = []
            cv_means = []
            
            for model_name, metrics in model_metrics.items():
                if isinstance(metrics, dict) and 'accuracy' in metrics:
                    models.append(model_name)
                    accuracies.append(metrics['accuracy'])
                    cv_means.append(metrics.get('cv_mean', 0))
            
            if models:
                # Create comparison chart
                fig_models = go.Figure()
                
                fig_models.add_trace(go.Bar(
                    name='Test Accuracy',
                    x=models,
                    y=accuracies,
                    marker_color='rgba(102, 126, 234, 0.8)'
                ))
                
                fig_models.add_trace(go.Bar(
                    name='CV Mean',
                    x=models,
                    y=cv_means,
                    marker_color='rgba(118, 75, 162, 0.8)'
                ))
                
                fig_models.update_layout(
                    title='Model Performance Comparison',
                    xaxis_title='Models',
                    yaxis_title='Accuracy',
                    template='plotly_white',
                    height=400,
                    barmode='group'
                )
                
                st.plotly_chart(fig_models, use_container_width=True)
    else:
        st.warning("🚨 Features dataset not found. Please run feature extraction first.")

with col2:
    # Audio Classification Section
    st.markdown("### 🎯 Audio Classification")
    
    if uploaded_file is not None:
        st.markdown(
            """
            <div class="prediction-card">
                <h4 style="margin:0; text-align:center;">🎵 Audio File Uploaded</h4>
            </div>
            """, unsafe_allow_html=True
        )
        
        # Audio player
        st.audio(uploaded_file, format="audio/wav")
        
        if predictor:
            # Save uploaded file temporarily
            temp_file_path = os.path.join(RESULTS_DIR, 'temp_upload.wav')
            with open(temp_file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            try:
                # Get prediction
                genre, confidence = predictor.predict_genre(temp_file_path)
                
                # Beautiful prediction display
                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <h4 style="margin:0; text-align:center; color:#2c3e50;">🎯 Predicted Genre</h4>
                        <div class="genre-badge" style="text-align:center; margin:1rem 0;">
                            {genre.upper()}
                        </div>
                        <div class="confidence-score">
                            {confidence:.1%}
                        </div>
                        <p style="text-align:center; margin:0; color:#666;">Confidence Score</p>
                    </div>
                    """, unsafe_allow_html=True
                )
                
                # Genre probability distribution
                st.markdown("#### 📈 Genre Probabilities")
                probabilities = predictor.get_genre_probabilities(temp_file_path)
                
                # Create beautiful probability chart
                prob_df = pd.DataFrame.from_dict(probabilities, orient='index', columns=['Probability'])
                prob_df = prob_df.sort_values('Probability', ascending=True)
                
                fig_prob = px.bar(
                    prob_df,
                    x='Probability',
                    y=prob_df.index,
                    orientation='h',
                    color='Probability',
                    color_continuous_scale='viridis',
                    title="Genre Prediction Probabilities"
                )
                fig_prob.update_layout(
                    template='plotly_white',
                    height=400,
                    showlegend=False
                )
                st.plotly_chart(fig_prob, use_container_width=True)
                
                # Clean up temp file
                os.remove(temp_file_path)
                
            except Exception as e:
                st.error(f"Error during prediction: {e}")
                if os.path.exists(temp_file_path):
                    os.remove(temp_file_path)
        else:
            st.error("Model not loaded properly. Please check your setup.")
    else:
        st.markdown(
            """
            <div style="text-align:center; padding:2rem; background:linear-gradient(135deg, #f093fb 0%, #f5576c 100%); border-radius:15px; color:white;">
                <h3>🎵 Ready to Classify!</h3>
                <p>Upload an audio file to see the magic happen</p>
                <p style="font-size:3rem; margin:1rem 0;">🎼</p>
            </div>
            """, unsafe_allow_html=True
        )

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#666; padding:1rem;">
        <p>🎵 Built with Streamlit & Machine Learning • Music Genre Classification Dashboard</p>
    </div>
    """, unsafe_allow_html=True
)
