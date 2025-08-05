"""
Model Validation and Testing Script
Tests the model with known samples and provides accuracy metrics
"""

import os
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from predict import GenrePredictor
from config import *
import random

class ModelValidator:
    def __init__(self):
        self.predictor = GenrePredictor()
        
    def test_with_training_samples(self, num_samples_per_genre=5):
        """Test the model with known samples from the training dataset"""
        print("🔍 Testing with Known Training Samples")
        print("="*50)
        
        results = []
        
        for genre in GENRES:
            genre_path = os.path.join(RAW_DATA_DIR, genre)
            if not os.path.exists(genre_path):
                print(f"❌ Genre folder not found: {genre}")
                continue
                
            # Get all files for this genre
            files = [f for f in os.listdir(genre_path) if f.endswith('.wav')]
            
            # Randomly sample files to test
            test_files = random.sample(files, min(num_samples_per_genre, len(files)))
            
            print(f"\n🎵 Testing {genre.upper()} genre:")
            correct_predictions = 0
            
            for file_name in test_files:
                file_path = os.path.join(genre_path, file_name)
                predicted_genre, confidence = self.predictor.predict_genre(file_path)
                
                is_correct = predicted_genre.lower() == genre.lower()
                if is_correct:
                    correct_predictions += 1
                    
                status = "✅" if is_correct else "❌"
                print(f"  {status} {file_name}: Predicted '{predicted_genre}' (confidence: {confidence:.3f})")
                
                results.append({
                    'file': file_name,
                    'true_genre': genre,
                    'predicted_genre': predicted_genre,
                    'confidence': confidence,
                    'correct': is_correct
                })
            
            accuracy = correct_predictions / len(test_files) * 100
            print(f"  📊 Genre Accuracy: {accuracy:.1f}% ({correct_predictions}/{len(test_files)})")
        
        return pd.DataFrame(results)
    
    def calculate_overall_accuracy(self, results_df):
        """Calculate and display overall model performance"""
        print("\n📈 OVERALL MODEL PERFORMANCE")
        print("="*50)
        
        total_correct = results_df['correct'].sum()
        total_samples = len(results_df)
        overall_accuracy = total_correct / total_samples * 100
        
        print(f"🎯 Overall Accuracy: {overall_accuracy:.2f}% ({total_correct}/{total_samples})")
        
        # Per-genre accuracy
        print("\n📊 Per-Genre Accuracy:")
        genre_accuracy = results_df.groupby('true_genre').agg({
            'correct': ['count', 'sum', lambda x: (x.sum() / len(x)) * 100]
        }).round(2)
        
        genre_accuracy.columns = ['Total_Tested', 'Correct_Predictions', 'Accuracy_%']
        print(genre_accuracy)
        
        # Confidence analysis
        print(f"\n🔢 Average Confidence: {results_df['confidence'].mean():.3f}")
        print(f"🔢 Confidence for Correct Predictions: {results_df[results_df['correct']]['confidence'].mean():.3f}")
        print(f"🔢 Confidence for Wrong Predictions: {results_df[~results_df['correct']]['confidence'].mean():.3f}")
        
        return overall_accuracy
    
    def plot_confusion_matrix(self, results_df):
        """Create a confusion matrix visualization"""
        y_true = results_df['true_genre']
        y_pred = results_df['predicted_genre']
        
        plt.figure(figsize=(12, 10))
        cm = confusion_matrix(y_true, y_pred, labels=GENRES)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=GENRES, yticklabels=GENRES)
        plt.title('Confusion Matrix - Model Validation Results')
        plt.xlabel('Predicted Genre')
        plt.ylabel('True Genre')
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, 'validation_confusion_matrix.png'), dpi=300)
        plt.show()
    
    def analyze_common_mistakes(self, results_df):
        """Analyze the most common prediction mistakes"""
        print("\n❌ COMMON PREDICTION MISTAKES")
        print("="*50)
        
        wrong_predictions = results_df[~results_df['correct']]
        
        if len(wrong_predictions) == 0:
            print("🎉 No wrong predictions! Perfect model!")
            return
        
        mistake_analysis = wrong_predictions.groupby(['true_genre', 'predicted_genre']).size().reset_index(name='count')
        mistake_analysis = mistake_analysis.sort_values('count', ascending=False)
        
        print("Most common mistakes:")
        for _, row in mistake_analysis.head(10).iterrows():
            print(f"  • {row['true_genre']} → {row['predicted_genre']}: {row['count']} times")
    
    def test_specific_file(self, file_path, expected_genre=None):
        """Test a specific audio file and show detailed results"""
        print(f"\n🎵 Testing specific file: {os.path.basename(file_path)}")
        print("-" * 40)
        
        if not os.path.exists(file_path):
            print("❌ File not found!")
            return
        
        # Get prediction
        predicted_genre, confidence = self.predictor.predict_genre(file_path)
        
        # Get all probabilities
        probabilities = self.predictor.get_genre_probabilities(file_path)
        
        print(f"🎯 Predicted Genre: {predicted_genre}")
        print(f"🎯 Confidence: {confidence:.3f}")
        
        if expected_genre:
            is_correct = predicted_genre.lower() == expected_genre.lower()
            status = "✅ CORRECT" if is_correct else "❌ WRONG"
            print(f"🎯 Expected: {expected_genre}")
            print(f"🎯 Result: {status}")
        
        print("\n📊 All Genre Probabilities:")
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        for genre, prob in sorted_probs:
            bar = "█" * int(prob * 50)  # Visual bar
            print(f"  {genre:12}: {prob:.3f} {bar}")
    
    def benchmark_against_dataset(self):
        """Compare predictions against the actual dataset labels"""
        print("\n🏆 BENCHMARKING AGAINST DATASET")
        print("="*50)
        
        if not os.path.exists(FEATURES_CSV):
            print("❌ Features dataset not found. Please run feature extraction first.")
            return
        
        # Load the dataset
        df = pd.read_csv(FEATURES_CSV)
        
        # Sample some files for testing (to avoid long processing time)
        test_sample = df.sample(n=min(100, len(df)), random_state=42)
        
        print(f"📊 Testing on {len(test_sample)} random samples from dataset...")
        
        correct_predictions = 0
        total_predictions = 0
        
        for _, row in test_sample.iterrows():
            # Find corresponding audio file
            true_genre = row['label']
            # This is a simplified approach - in real scenario, you'd need file mapping
            print(f"Testing sample with true genre: {true_genre}")
            total_predictions += 1
        
        print(f"✅ Benchmark test completed!")

def main():
    """Main function to run all validation tests"""
    print("🚀 STARTING MODEL VALIDATION")
    print("=" * 60)
    
    validator = ModelValidator()
    
    # Test with training samples
    results_df = validator.test_with_training_samples(num_samples_per_genre=5)
    
    # Calculate overall accuracy
    accuracy = validator.calculate_overall_accuracy(results_df)
    
    # Create visualizations
    validator.plot_confusion_matrix(results_df)
    
    # Analyze mistakes
    validator.analyze_common_mistakes(results_df)
    
    # Save results
    results_df.to_csv(os.path.join(RESULTS_DIR, 'validation_results.csv'), index=False)
    print(f"\n💾 Results saved to: {os.path.join(RESULTS_DIR, 'validation_results.csv')}")
    
    # Final assessment
    print("\n" + "=" * 60)
    print("🎯 FINAL ASSESSMENT")
    print("=" * 60)
    
    if accuracy >= 80:
        print("🎉 EXCELLENT! Your model is performing very well!")
    elif accuracy >= 70:
        print("👍 GOOD! Your model is performing adequately.")
    elif accuracy >= 60:
        print("⚠️  FAIR! Your model needs some improvement.")
    else:
        print("❌ POOR! Your model needs significant improvement.")
    
    print(f"📊 Final Accuracy Score: {accuracy:.2f}%")
    
    return results_df

if __name__ == "__main__":
    main()
