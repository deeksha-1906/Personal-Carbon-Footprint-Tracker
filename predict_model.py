import pickle
import numpy as np
import pandas as pd

# Path to your saved model
MODEL_PATH = "carbon_footprint_model.pkl"

# The correct feature order from your training
feature_names = [
    'Electricity Usage (kWh)', 'Water Usage (Liters)', 'Food Waste (kg)',
    'Location_Bangalore', 'Location_Chennai', 'Location_Delhi', 'Location_Kolkata', 'Location_Mumbai'
]

def load_model(model_path=MODEL_PATH):
    """Load the trained model from a .pkl file."""
    with open(model_path, "rb") as f:
        scaler, model = pickle.load(f)
    return scaler, model

def predict_carbon_footprint(model, scaler, input_data):
    """
    Predict carbon footprint.
    
    Parameters:
    - model: trained ML model
    - scaler: trained scaler for feature scaling
    - input_data: dictionary of features {feature_name: value}
    
    Returns:
    - predicted carbon footprint
    """
    # Convert to DataFrame with correct column order
    input_df = pd.DataFrame([input_data], columns=feature_names)
    
    # Scale the input data
    input_scaled = scaler.transform(input_df)
    
    # Make prediction
    prediction = model.predict(input_scaled)
    return prediction[0]

if __name__ == "__main__":
    # Example input: electricity, water, food_waste
    user_input = {
        'Electricity Usage (kWh)': 300,
        'Water Usage (Liters)': 500,
        'Food Waste (kg)': 2,
        'Location_Bangalore': 0,
        'Location_Chennai': 1,  # Set this to 1 for Chennai, 0 for others
        'Location_Delhi': 0,
        'Location_Kolkata': 0,
        'Location_Mumbai': 0
    }
    
    # Load model and scaler
    scaler, model = load_model()
    
    # Make prediction
    predicted_cf = predict_carbon_footprint(model, scaler, user_input)
    
    print(f"Predicted Carbon Footprint: {predicted_cf:.2f} kg CO₂")
