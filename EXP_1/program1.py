import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def run_ai_workflow():
    print("=== GENERAL AI PROJECT WORKFLOW ===\n")

    # Stage 1: Data Collection
    print("[Stage 1] Collecting Data...")
    X, y = make_classification(
        n_samples=500, n_features=5, n_informative=3, random_state=42
    )
    df = pd.DataFrame(X, columns=[f"Feature_{i+1}" for i in range(5)])
    df["Target"] = y
    print(f" -> Dataset loaded with shape: {df.shape}\n")

    # Stage 2: Data Preprocessing & Cleaning
    print("[Stage 2] Preprocessing & Cleaning Data...")
    df.dropna(inplace=True)  # Handle missing values
    X_clean = df.drop("Target", axis=1)
    y_clean = df["Target"]
    print(" -> Missing values checked and removed.\n")

    # Stage 3: Feature Engineering & Train-Test Split
    print("[Stage 3] Splitting & Scaling Features...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f" -> Training samples: {len(X_train)}, Testing samples: {len(X_test)}\n")

    # Stage 4: Model Selection & Training
    print("[Stage 4] Training AI Model (Random Forest)...")
    model = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
    model.fit(X_train_scaled, y_train)
    print(" -> Initial model training complete.\n")

    # Stage 5: Model Evaluation & Decision Loop
    print("[Stage 5] Evaluating Model...")
    predictions = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, predictions)
    print(f" -> Initial Accuracy: {acc * 100:.2f}%")

    # Decision Check: Accuracy >= 85%
    if acc < 0.85:
        print(" -> Accuracy below threshold (85%). Running Hyperparameter Tuning...")
        model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, predictions)
        print(f" -> Tuned Accuracy: {acc * 100:.2f}%\n")
    else:
        print(" -> Accuracy threshold met! Proceeding to deployment.\n")

    # Stage 6: Model Deployment & Monitoring
    print("[Stage 6] Exporting & Deploying Model...")
    joblib.dump(model, "trained_ai_model.pkl")
    print(" -> Model saved as 'trained_ai_model.pkl' for production inference.")
    print("\n=== WORKFLOW EXECUTION COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    run_ai_workflow()
