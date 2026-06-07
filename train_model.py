import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# 1. Load Cleaned Dataset
data = pd.read_csv("cleaned_sustainability_dataset.csv")
# Remove any accidental header row in data
if isinstance(data.iloc[0][0], str) and data.iloc[0][0].startswith("Electricity Usage"):
    data = data.iloc[1:].reset_index(drop=True)

# Fix missing values: drop rows with any missing values
data = data.dropna()
# Alternatively, to fill numeric columns with mean and categorical with mode, use:
# data = data.fillna(data.mean(numeric_only=True))
# if "Location" in data.columns:
#     data["Location"] = data["Location"].fillna(data["Location"].mode()[0])

# 2. Check for missing values
print("Missing values:\n", data.isnull().sum())

# 3. Split Features (X) and Target (y)
target_col = "Carbon Footprint (kg CO₂)"
X = data.drop(target_col, axis=1)
y = data[target_col]

# One-hot encode Location (handles string-to-numeric conversion)
X = pd.get_dummies(X, columns=["Location"])
# Remove any non-numeric columns or header rows
X = X.apply(pd.to_numeric, errors='coerce')
X = X.dropna()
# Align target variable y with cleaned X
y = y.loc[X.index]
print("Feature order for prediction:", X.columns.tolist())

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Train Model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# 7. Test Model
y_pred = model.predict(X_test_scaled)

# 8. Evaluate Performance
print("Model Performance:")
print("R² Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# 9. Save Model + Scaler
with open("carbon_footprint_model.pkl", "wb") as f:
    pickle.dump((scaler, model), f)

print("✅ Model trained and saved as carbon_footprint_model.pkl")

# 10. Example Test with New Data
with open("carbon_footprint_model.pkl", "rb") as f:
    scaler_loaded, model_loaded = pickle.load(f)

# Example input: [Electricity Usage (kWh), Water Usage (Liters), Food Waste (kg), Location_<city>...]
sample_input = [[300, 500, 2] + [0]* (len(X.columns)-3)]  # Update as needed for your one-hot columns
sample_input_scaled = scaler_loaded.transform(sample_input)
prediction = model_loaded.predict(sample_input_scaled)

print("Predicted Carbon Footprint for sample:", prediction[0])

# Recommendations based on predicted value
def get_recommendations(predicted_cf):
    recs = []
    if predicted_cf < 100:
        recs.append("Excellent! Your carbon footprint is very low. Keep up your sustainable habits!")
        recs.append("Share your achievements to inspire others.")
        recs.append("Continue using public transport, cycling, or walking.")
        recs.append("Maintain a plant-rich diet and minimize food waste.")
    elif predicted_cf < 300:
        recs.append("Good job! You're doing well, but there's room for improvement.")
        recs.append("Try to further reduce your energy usage by switching off appliances when not in use.")
        recs.append("Consider using solar panels or renewable energy sources.")
        recs.append("Limit meat and dairy consumption and opt for more plant-based meals.")
        recs.append("Recycle and compost to reduce waste.")
    elif predicted_cf < 600:
        recs.append("Your carbon footprint is moderate. Let's work together to lower it.")
        recs.append("Use public transport, carpool, or bike instead of driving alone.")
        recs.append("Upgrade to energy-efficient appliances and LED lighting.")
        recs.append("Reduce shower time and water usage.")
        recs.append("Plan meals to avoid food waste and buy local produce.")
        recs.append("Monitor your monthly footprint and set reduction goals.")
    else:
        recs.append("Your carbon footprint is high. Take action to reduce it!")
        recs.append("Minimize flights and choose trains or buses for long-distance travel.")
        recs.append("Switch to renewable energy providers if possible.")
        recs.append("Reduce meat and dairy intake, and try vegetarian or vegan days.")
        recs.append("Unplug devices and avoid standby mode.")
        recs.append("Join community sustainability initiatives and challenges.")
        recs.append("Track your progress and celebrate improvements.")
    if predicted_cf > 300:
        recs.append("Switch to energy-efficient appliances and LED lighting.")
        recs.append("Unplug devices when not in use to avoid phantom energy loss.")
        recs.append("Consider renewable energy sources if possible.")
        recs.append("Limit car travel and use greener transport modes.")
        recs.append("Reduce single-use plastics and recycle more.")
    return recs

recommendations = get_recommendations(prediction[0])
print("Recommendations:")
for rec in recommendations:
    print("-", rec)

