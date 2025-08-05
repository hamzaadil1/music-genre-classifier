import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from config import FEATURES_CSV, BEST_MODEL_PATH, RANDOM_STATE


def load_data():
    """
    Loads the extracted features dataset and splits it into train/test sets.
    """
    df = pd.read_csv(FEATURES_CSV)
    X = df.iloc[:, :-1].values  # Features
    y = df['label'].values      # Labels
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def train_model(X_train, y_train):
    """
    Trains a Random Forest Classifier and saves the best model.
    """
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    joblib.dump(model, BEST_MODEL_PATH)
    print(f"Model trained and saved to {BEST_MODEL_PATH}")


def evaluate_model(model, X_test, y_test):
    """
    Evaluates the trained model on the test set.
    """
    y_pred = model.predict(X_test)
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    train_model(X_train, y_train)
    loaded_model = joblib.load(BEST_MODEL_PATH)
    evaluate_model(loaded_model, X_test, y_test)
