import os
import argparse
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def train_model(n_estimators, max_depth):
    # Set the MLflow tracking URI
    dagshub_username = os.environ.get("DAGSHUB_USERNAME")
    dagshub_repo = os.environ.get("DAGSHUB_REPO")
    dagshub_token = os.environ.get("DAGSHUB_TOKEN")
    
    if dagshub_username and dagshub_repo:
        print(f"DagsHub configuration found! Setting up MLflow tracking for remote repo: {dagshub_username}/{dagshub_repo}")
        if dagshub_token:
            os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
        os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_username
        mlflow.set_tracking_uri(f"https://dagshub.com/{dagshub_username}/{dagshub_repo}.mlflow")
    else:
        print("Using local tracking URI.")
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        mlflow.set_tracking_uri("file:./mlruns")
        
    mlflow.set_experiment("Iris_MLProject_Experiment")
    mlflow.sklearn.autolog()
    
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
    
    print("Starting MLflow run...")
    with mlflow.start_run(run_name="MLProject_RF_Run") as run:
        # Define and train model with passed arguments
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        print(f"Training model with n_estimators={n_estimators}, max_depth={max_depth}...")
        model.fit(X_train, y_train)
        
        # Predict on test set
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        print(f"Model trained. Test Accuracy: {acc:.4f}")
        print(f"MLProject run successfully logged under Run ID: {run.info.run_id}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Iris Classifier via MLProject")
    parser.add_argument("--n-estimators", type=int, default=100, help="Number of trees in forest")
    parser.add_argument("--max-depth", type=int, default=5, help="Max depth of tree")
    
    args = parser.parse_args()
    train_model(args.n_estimators, args.max_depth)
