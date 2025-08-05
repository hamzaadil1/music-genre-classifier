"""
Music Genre Prediction Script
Predicts genre of new audio files using trained model
"""

import os
import librosa
import numpy as np
import joblib
from config import *

class GenrePredictor:
    def __init__(self):
        """Initialize the predictor with trained model and preprocessing objects"""
        try:
            self.model = joblib.load(BEST_MODEL_PATH)
            self.scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
            self.label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.joblib'))
            print("Model and preprocessing objects loaded successfully!")
        except FileNotFoundError as e:
            print(f"Error loading model files: {e}")
            print("Please run the training script first to create the model.")
            raise
    
    def extract_features(self, file_path):
        """Extract features from an audio file"""
        try:
            # Load audio file
            y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
            
            # Extract features (same as in training)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            mel = librosa.feature.melspectrogram(y=y, sr=sr)
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
            
            # Combine features
            features = np.concatenate((
                np.mean(mfcc, axis=1),
                np.mean(chroma, axis=1),
                np.mean(mel, axis=1),
                np.mean(contrast, axis=1),
                np.mean(tonnetz, axis=1)
            ), axis=0)
            
            return features
            
        except Exception as e:
            print(f"Error extracting features from {file_path}: {e}")
            return None
    
    def predict_genre(self, file_path):
        """Predict the genre of a single audio file"""
        # Extract features
        features = self.extract_features(file_path)
        if features is None:
            return None, None
        
        # Reshape for prediction
        features = features.reshape(1, -1)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Make prediction
        prediction = self.model.predict(features_scaled)[0]
        confidence = self.model.predict_proba(features_scaled)[0].max()
        
        # Convert back to genre name
        genre = self.label_encoder.inverse_transform([prediction])[0]
        
        return genre, confidence
    
    def predict_batch(self, audio_files):
        """Predict genres for multiple audio files"""
        results = []
        
        for file_path in audio_files:
            if not os.path.exists(file_path):
                print(f"File not found: {file_path}")
                continue
                
            genre, confidence = self.predict_genre(file_path)
            if genre is not None:
                results.append({
                    'file': os.path.basename(file_path),
                    'predicted_genre': genre,
                    'confidence': confidence
                })
                print(f"{os.path.basename(file_path)}: {genre} (confidence: {confidence:.3f})")
        
        return results
    
    def get_genre_probabilities(self, file_path):
        """Get probability distribution over all genres"""
        features = self.extract_features(file_path)
        if features is None:
            return None
        
        features = features.reshape(1, -1)
        features_scaled = self.scaler.transform(features)
        
        probabilities = self.model.predict_proba(features_scaled)[0]
        genre_names = self.label_encoder.inverse_transform(range(len(GENRES)))
        
        return dict(zip(genre_names, probabilities))

def predict_single_file(file_path):
    """Helper function to predict a single file"""
    predictor = GenrePredictor()
    genre, confidence = predictor.predict_genre(file_path)
    
    if genre:
        print(f"\nPrediction for {os.path.basename(file_path)}:")
        print(f"Predicted Genre: {genre}")
        print(f"Confidence: {confidence:.3f}")
        
        # Show probability distribution
        probabilities = predictor.get_genre_probabilities(file_path)
        print("\nGenre Probabilities:")
        for genre_name, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
            print(f"  {genre_name}: {prob:.3f}")
    else:
        print("Failed to predict genre for the file.")

def main():
    """Main function for command-line usage"""
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python predict.py <audio_file_path>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        sys.exit(1)
    
    predict_single_file(file_path)

if __name__ == "__main__":
    main()
