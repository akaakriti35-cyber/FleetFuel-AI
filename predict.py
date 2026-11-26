
import joblib
import pandas as pd

# Load the saved model
artifact = joblib.load("mpg_model.joblib")

model = artifact["model"]
features = artifact["features"]

print("=== Vehicle MPG Predictor ===")

# Enter vehicle specifications
cylinders = float(input("Number of cylinders (e.g. 4): "))
displacement = float(input("Engine displacement (e.g. 140): "))
horsepower = float(input("Horsepower (e.g. 90): "))
weight = float(input("Vehicle weight in lbs (e.g. 2500): "))
acceleration = float(input("Acceleration (e.g. 15): "))
model_year = float(input("Model year code (e.g. 80): "))
origin = float(input("Origin code (1, 2, or 3): "))

# Create input using the exact training feature names and order
vehicle = pd.DataFrame([{
    "cylinders": cylinders,
    "displacement": displacement,
    "horsepower": horsepower,
    "weight": weight,
    "acceleration": acceleration,
    "model year": model_year,
    "origin": origin
}])[features]

# Predict MPG
predicted_mpg = model.predict(vehicle)[0]

print(f"\nPredicted fuel economy: {predicted_mpg:.2f} MPG")
print(f"Approximate fuel economy: {predicted_mpg * 0.425144:.2f} km/L")