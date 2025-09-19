# app.py

import pandas as pd
import numpy as np
import joblib
from flask import Flask, request, jsonify

# Initialize the Flask application
app = Flask(__name__)

# Load the pre-trained model
try:
    model = joblib.load('credit_scoring_model.joblib')
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: Model file not found. Please run train_model.py first.")
    model = None

def feature_engineering(data):
    """
    Processes raw transaction data to create features for the model.
    In a real app, this would be much more complex.
    """
    # Convert list of transactions to a DataFrame
    df = pd.DataFrame(data['transactions'])
    df['date'] = pd.to_datetime(df['date'])

    # Calculate features
    monthly_income = df[df['type'] == 'CREDIT'].resample('M', on='date')['amount'].sum()
    avg_monthly_income = monthly_income.mean()
    
    # Calculate income stability (coefficient of variation)
    income_stability_score = 1 - (monthly_income.std() / monthly_income.mean()) if monthly_income.mean() > 0 else 0
    
    # Calculate bill payment ratio (dummy logic)
    utility_payments = df[df['description'].str.contains("Bill Pay", case=False)]
    utility_bill_payment_ratio = len(utility_payments) / 6 if len(utility_payments) > 0 else 0 # Assuming a 6-month period

    features = {
        'avg_monthly_income': avg_monthly_income,
        'income_stability_score': np.nan_to_num(income_stability_score),
        'utility_bill_payment_ratio': utility_bill_payment_ratio
    }
    
    print("Engineered Features:", features)
    return pd.DataFrame([features])


@app.route('/score', methods=['POST'])
def get_credit_score():
    """
    API endpoint to calculate the credit score.
    It expects a JSON payload with a 'transactions' key.
    """
    if model is None:
        return jsonify({"error": "Model not loaded. Please check server logs."}), 500

    # Get data from the POST request
    data = request.get_json()
    if not data or 'transactions' not in data:
        return jsonify({"error": "Invalid input: 'transactions' key missing."}), 400

    # 1. Feature Engineering
    try:
        features_df = feature_engineering(data)
    except Exception as e:
        return jsonify({"error": f"Failed to process data: {e}"}), 400

    # 2. Prediction
    # model.predict_proba returns [[prob_of_0, prob_of_1]]
    probability_of_default = model.predict_proba(features_df)[0][1]
    
    # 3. Convert probability to a score (300-900 scale)
    # This is a simple linear conversion. Real scoring is more complex.
    financial_inclusion_score = 300 + (1 - probability_of_default) * 600
    
    # 4. Generate Reason Codes (dummy logic)
    reason_codes = []
    if features_df['avg_monthly_income'].iloc[0] > 35000:
        reason_codes.append("Consistent Monthly Income")
    if features_df['utility_bill_payment_ratio'].iloc[0] > 0.8:
        reason_codes.append("Reliable Utility Payments")
    if not reason_codes:
        reason_codes.append("Score based on overall financial behavior")


    # Prepare the response
    response = {
        'financial_inclusion_score': int(financial_inclusion_score),
        'probability_of_default': round(probability_of_default, 4),
        'reason_codes': reason_codes
    }

    return jsonify(response)


if __name__ == '__main__':
    # Run the Flask app
    app.run(debug=True, port=5000)