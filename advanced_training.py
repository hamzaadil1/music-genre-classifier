"""
Advanced Music Genre Classification Training Script
Trains multiple models and provides comprehensive evaluation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import joblib
import json
import os
from config import *

class MusicGenreClassifier:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.best_model = None
        self.best_score = 0
        
    def load_data(self):
        """Load and preprocess the feature dataset"""
        print("Loading dataset...")
        df = pd.read_csv(FEATURES_CSV)
        
        # Separate features and labels
        X = df.iloc[:, :-1].values
        y = df['label'].values
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def initialize_models(self):
        """Initialize different models for comparison"""
        self.models = {
            'Random Forest': RandomForestClassifier(**MODELS_CONFIG['random_forest']),
            'SVM': SVC(**MODELS_CONFIG['svm']),
            'XGBoost': xgb.XGBClassifier(**MODELS_CONFIG['xgboost']),
            'Gradient Boosting': GradientBoostingClassifier(**MODELS_CONFIG['gradient_boosting'])
        }
    
    def train_and_evaluate_models(self, X_train, X_test, y_train, y_test):
        """Train all models and evaluate their performance"""
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train the model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=N_FOLDS)
            
            # Store results
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred
            }
            
            print(f"{name} - Accuracy: {accuracy:.4f}, CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            # Check if this is the best model
            if accuracy > self.best_score:
                self.best_score = accuracy
                self.best_model = model
                self.best_model_name = name
        
        return results
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Perform hyperparameter tuning for the best model"""
        print(f"\nPerforming hyperparameter tuning for {self.best_model_name}...")
        
        if self.best_model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            }
        elif self.best_model_name == 'SVM':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            }
        elif self.best_model_name == 'XGBoost':
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2]
            }
        else:
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2]
            }
        
        grid_search = GridSearchCV(
            self.best_model, param_grid, cv=3, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        self.best_model = grid_search.best_estimator_
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    def save_model(self):
        """Save the best model and preprocessing objects"""
        joblib.dump(self.best_model, BEST_MODEL_PATH)
        joblib.dump(self.scaler, os.path.join(MODELS_DIR, 'scaler.joblib'))
        joblib.dump(self.label_encoder, os.path.join(MODELS_DIR, 'label_encoder.joblib'))
        print(f"Best model ({self.best_model_name}) saved successfully!")
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot and save confusion matrix"""
        plt.figure(figsize=FIGURE_SIZE)
        cm = confusion_matrix(y_true, y_pred)
        
        # Convert back to genre names
        genre_names = self.label_encoder.inverse_transform(range(len(GENRES)))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=genre_names, yticklabels=genre_names)
        plt.title('Confusion Matrix - Music Genre Classification')
        plt.xlabel('Predicted Genre')
        plt.ylabel('True Genre')
        plt.tight_layout()
        plt.savefig(CONFUSION_MATRIX_PATH, dpi=DPI)
        plt.show()
    
    def plot_model_comparison(self, results):
        """Plot model performance comparison"""
        plt.figure(figsize=FIGURE_SIZE)
        
        models = list(results.keys())
        accuracies = [results[model]['accuracy'] for model in models]
        cv_scores = [results[model]['cv_mean'] for model in models]
        
        x = np.arange(len(models))
        width = 0.35
        
        plt.bar(x - width/2, accuracies, width, label='Test Accuracy', alpha=0.8)
        plt.bar(x + width/2, cv_scores, width, label='CV Score', alpha=0.8)
        
        plt.xlabel('Models')
        plt.ylabel('Accuracy')
        plt.title('Model Performance Comparison')
        plt.xticks(x, models, rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, 'model_comparison.png'), dpi=DPI)
        plt.show()
    
    def generate_classification_report(self, y_true, y_pred):
        """Generate and save classification report"""
        genre_names = self.label_encoder.inverse_transform(range(len(GENRES)))
        report = classification_report(y_true, y_pred, target_names=genre_names)
        
        print("\nDetailed Classification Report:")
        print(report)
        
        # Save report to file
        with open(CLASSIFICATION_REPORT_PATH, 'w') as f:
            f.write("Music Genre Classification Report\n")
            f.write("="*50 + "\n\n")
            f.write(f"Best Model: {self.best_model_name}\n")
            f.write(f"Best Accuracy: {self.best_score:.4f}\n\n")
            f.write(report)
    
    def save_metrics(self, results):
        """Save all metrics to JSON file"""
        # Convert results to JSON-serializable format
        metrics = {}
        for name, result in results.items():
            metrics[name] = {
                'accuracy': float(result['accuracy']),
                'cv_mean': float(result['cv_mean']),
                'cv_std': float(result['cv_std'])
            }
        
        metrics['best_model'] = self.best_model_name
        metrics['best_accuracy'] = float(self.best_score)
        
        with open(MODEL_METRICS_PATH, 'w') as f:
            json.dump(metrics, f, indent=4)
        
        print(f"Metrics saved to {MODEL_METRICS_PATH}")

def main():
    """Main function to run the complete training pipeline"""
    # Check if feature file exists
    if not os.path.exists(FEATURES_CSV):
        print(f"Feature file not found at {FEATURES_CSV}")
        print("Please run extract_features.py first to extract features from audio files.")
        return
    
    # Initialize classifier
    classifier = MusicGenreClassifier()
    
    # Load data
    X_train, X_test, y_train, y_test = classifier.load_data()
    
    # Initialize models
    classifier.initialize_models()
    
    # Train and evaluate all models
    results = classifier.train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # Perform hyperparameter tuning on the best model
    classifier.hyperparameter_tuning(X_train, y_train)
    
    # Final evaluation with tuned model
    y_pred_final = classifier.best_model.predict(X_test)
    final_accuracy = accuracy_score(y_test, y_pred_final)
    print(f"\nFinal accuracy after hyperparameter tuning: {final_accuracy:.4f}")
    
    # Save the best model
    classifier.save_model()
    
    # Generate visualizations and reports
    classifier.plot_confusion_matrix(y_test, y_pred_final)
    classifier.plot_model_comparison(results)
    classifier.generate_classification_report(y_test, y_pred_final)
    classifier.save_metrics(results)
    
    print("\n" + "="*50)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print(f"Best Model: {classifier.best_model_name}")
    print(f"Final Accuracy: {final_accuracy:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()
