import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, GENRES, SAMPLE_RATE, DURATION, AUDIO_FORMAT


def extract_features(file_path):
    """
    Extracts audio features from a file path using librosa.
    Returns MFCCs, Chroma, Mel Spectrogram, Spectral Contrast, Tonnetz.
    """
    try:
        # Load audio file
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)

        # Extract features
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)

        features = np.concatenate((np.mean(mfcc, axis=1),
                                   np.mean(chroma, axis=1),
                                   np.mean(mel, axis=1),
                                   np.mean(contrast, axis=1),
                                   np.mean(tonnetz, axis=1)), axis=0)

        return features
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def create_dataset():
    """
    Generates a CSV file with extracted features for all audio files.
    """
    dataset = []

    for genre in GENRES:
        genre_path = os.path.join(RAW_DATA_DIR, genre)

        # Process each file in genre directory
        for file_name in tqdm(os.listdir(genre_path), desc=f"Processing {genre}"):
            if file_name.endswith(AUDIO_FORMAT):
                file_path = os.path.join(genre_path, file_name)
                features = extract_features(file_path)
                if features is not None:
                    dataset.append([*features, genre])

    # Convert dataset to Pandas DataFrame
    columns = [f'feature_{i+1}' for i in range(len(dataset[0]) - 1)] + ['label']
    features_df = pd.DataFrame(dataset, columns=columns)

    # Save to CSV
    features_df.to_csv(os.path.join(PROCESSED_DATA_DIR, 'audio_features.csv'), index=False)
    print("Dataset created and saved to 'audio_features.csv'.")


if __name__ == "__main__":
    create_dataset()  # Extract features from all audio files and save to CSV
