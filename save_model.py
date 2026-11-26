
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor

# Load the cleaned dataset
df = pd.read_csv("cleaned_mpg.csv")
df.columns = df.columns.str.strip()

features = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model year",
    "origin"
]

df["horsepower"] = pd.to_numeric(
    df["horsepower"], errors="coerce"
)

df = df.dropna(subset=features + ["mpg"])

X = df[features]
y = df["mpg"]

# Train a final model on all available cleaned rows
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Save both the model and its feature order
artifact = {
    "model": model,
    "features": features
}

joblib.dump(artifact, "mpg_model.joblib")

print("Model saved successfully as mpg_model.joblib")
print("Features:", features)
