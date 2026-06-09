import os
import argparse
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def train_model(n_estimators, max_depth):
    # Load dataset
    data_path = os.path.join("iris_preprocessing", "iris_cleaned.csv")
    if not os.path.exists(data_path):
        # Fallback if run from different cwd
        data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "iris_preprocessing", "iris_cleaned.csv")
        
    print(f"Loading preprocessed dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Split features and target
    X = df.drop(columns=["target"])
    y = df["target"]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Enable autolog
    mlflow.sklearn.autolog()
    
    print(f"Training model with n_estimators={n_estimators}, max_depth={max_depth}...")
    
    # Define and train model with passed arguments
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict on test set
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(f"Model trained. Test Accuracy: {acc:.4f}")

    # Log custom metrics
    mlflow.log_metric("test_accuracy", acc)
    mlflow.log_param("model_type", "RandomForestClassifier")
    
    print("Training complete! Metrics and model logged to MLflow.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Iris Classifier via MLProject")
    parser.add_argument("--n-estimators", type=int, default=100, help="Number of trees in forest")
    parser.add_argument("--max-depth", type=int, default=5, help="Max depth of tree")
    
    args = parser.parse_args()
    train_model(args.n_estimators, args.max_depth)
