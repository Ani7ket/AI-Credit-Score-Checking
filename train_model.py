# train_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import joblib
import os

def create_dummy_data(num_samples=2000):
    """Generates a synthetic dataset for training the credit scoring model."""
    print(f"Creating a dummy dataset with {num_samples} samples...")
    data = {
        'avg_monthly_income': np.random.uniform(15000, 85000, num_samples),
        'income_stability_score': np.random.uniform(0.2, 1.0, num_samples),
        'utility_bill_payment_ratio': np.random.uniform(0.3, 1.0, num_samples),
    }
    df = pd.DataFrame(data)

    # Create a more realistic target variable 'loan_default'
    # Good candidates (high income, stable, pay bills) are less likely to default
    score = (df['avg_monthly_income'] / 85000) + df['income_stability_score'] + df['utility_bill_payment_ratio']
    # Default probability is inversely related to the score
    prob_default = 1 - (score / 3.0)
    df['loan_default'] = (np.random.rand(num_samples) < prob_default).astype(int)
    
    print("Dummy dataset created successfully.")
    return df

def train_and_save_model(df, model_path="models/credit_scoring_model.joblib"):
    """Trains an XGBoost model and saves it to the specified path."""
    
    # 1. Define Features (X) and Target (y)
    # These MUST match the features created in your Streamlit app's feature_engineering function
    features = ['avg_monthly_income', 'income_stability_score', 'utility_bill_payment_ratio']
    target = 'loan_default'
    
    X = df[features]
    y = df[target]

    # 2. Split Data for Training and Testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    print(f"Data split into training ({len(X_train)} rows) and testing ({len(X_test)} rows).")

    # 3. Initialize and Train the XGBoost Model
    print("Training XGBoost model...")
    model = XGBClassifier(
        objective='binary:logistic',
        n_estimators=150,
        learning_rate=0.1,
        max_depth=4,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    print("Model training complete.")

    # 4. (Optional) Evaluate Model Accuracy
    accuracy = model.score(X_test, y_test)
    print(f"Model Accuracy on Test Data: {accuracy:.2%}")

    # 5. Save the Trained Model
    # Ensure the 'models' directory exists
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved successfully to '{model_path}'")


if __name__ == "__main__":
    print("--- Starting Model Training Pipeline ---")
    
    # Step 1: Generate data (or load from a real CSV)
    dataset = create_dummy_data()
    
    # Step 2: Train the model and save it
    train_and_save_model(dataset)
    
    print("--- Model Training Finished ---")