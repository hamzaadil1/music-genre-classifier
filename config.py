"""
Configuration file for Music Genre Classification Project
Contains all constants, parameters, and settings
"""

import os

# =============================================================================
# PROJECT SETTINGS
# =============================================================================

# Project directories
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'Data')  # Updated to match your dataset folder
RAW_DATA_DIR = os.path.join(DATA_DIR, 'genres_original')  # Path to audio files
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, 'processed_data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# =============================================================================
# DATASET SETTINGS
# =============================================================================

# GTZAN Dataset information
GENRES = [
    'blues', 'classical', 'country', 'disco', 'hiphop',
    'jazz', 'metal', 'pop', 'reggae', 'rock'
]

# Audio file settings
SAMPLE_RATE = 22050  # Standard sample rate for audio processing
DURATION = 30  # Duration of each audio file in seconds
AUDIO_FORMAT = '.wav'

# =============================================================================
# FEATURE EXTRACTION SETTINGS
# =============================================================================

# MFCC (Mel-Frequency Cepstral Coefficients) parameters
N_MFCC = 13  # Number of MFCC features to extract
N_FFT = 2048  # Length of the FFT window
HOP_LENGTH = 512  # Number of samples between successive frames

# Mel-spectrogram parameters
N_MELS = 128  # Number of Mel bands

# Chroma features
N_CHROMA = 12  # Number of chroma features

# Spectral features
N_SPECTRAL_FEATURES = 7  # Number of spectral features (centroid, bandwidth, etc.)

# =============================================================================
# MODEL SETTINGS
# =============================================================================

# Train-test split
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2
RANDOM_STATE = 42

# Cross-validation
N_FOLDS = 5

# Model parameters
MODELS_CONFIG = {
    'random_forest': {
        'n_estimators': 100,
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    },
    'svm': {
        'kernel': 'rbf',
        'random_state': RANDOM_STATE
    },
    'xgboost': {
        'n_estimators': 100,
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    },
    'gradient_boosting': {
        'n_estimators': 100,
        'random_state': RANDOM_STATE
    }
}

# =============================================================================
# DEEP LEARNING SETTINGS (Optional)
# =============================================================================

# CNN parameters for spectrogram classification
IMG_HEIGHT = 128
IMG_WIDTH = 128
CHANNELS = 3  # RGB channels for spectrogram images

CNN_CONFIG = {
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
    'dropout_rate': 0.5
}

# =============================================================================
# VISUALIZATION SETTINGS
# =============================================================================

# Plot settings
FIGURE_SIZE = (12, 8)
DPI = 300
STYLE = 'seaborn-v0_8'

# =============================================================================
# FILE PATHS
# =============================================================================

# Processed data files
FEATURES_CSV = os.path.join(PROCESSED_DATA_DIR, 'audio_features.csv')
LABELS_CSV = os.path.join(PROCESSED_DATA_DIR, 'labels.csv')
DATASET_CSV = os.path.join(PROCESSED_DATA_DIR, 'complete_dataset.csv')

# Model files
BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.joblib')
MODEL_METRICS_PATH = os.path.join(RESULTS_DIR, 'model_metrics.json')

# Visualization files
CONFUSION_MATRIX_PATH = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
FEATURE_IMPORTANCE_PATH = os.path.join(RESULTS_DIR, 'feature_importance.png')
CLASSIFICATION_REPORT_PATH = os.path.join(RESULTS_DIR, 'classification_report.txt')
