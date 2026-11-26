
# ==========================================
# FIRST MACHINE LEARNING MODEL: MPG PREDICTION
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the cleaned dataset
df = pd.read_csv("cleaned_mpg.csv")

# Remove accidental spaces from column names
df.columns = df.columns.str.strip()

print("Dataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())

# 2. Feature engineering / feature selection
# Target = the value we want to predict
# Features = information used to make the prediction

df["horsepower"] = pd.to_numeric(df["horsepower"], errors="coerce")

# Remove rows with missing values in relevant columns
features = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model year",
    "origin"
]

df = df.dropna(subset=features + ["mpg"])

X = df[features]
y = df["mpg"]

print("\nInput features:", X.columns.tolist())
print("Target: mpg")
print("Rows used:", len(df))

# 3. Split data into training and testing sets
# 80% training data, 20% testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

# 4. Train a baseline model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 5. Make predictions on unseen test data
predictions = model.predict(X_test)

# 6. Evaluate the model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")
print(f"MAE:  {mae:.2f} MPG")
print(f"RMSE: {rmse:.2f} MPG")
print(f"R²:   {r2:.3f}")

# 7. Display feature importance
importance = pd.Series(
    model.feature_importances_,
    index=features
).sort_values(ascending=False)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance)

importance.plot(kind="bar", title="Feature Importance for MPG Prediction")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("eda_outputs/feature_importance.png")
plt.show()

# 8. Compare actual MPG with predicted MPG
comparison = pd.DataFrame({
    "Actual MPG": y_test.values,
    "Predicted MPG": predictions
})

print("\n========== SAMPLE PREDICTIONS ==========")
print(comparison.head(10).round(2))

comparison.head(10).plot(
    kind="bar",
    figsize=(10, 5)
)
plt.title("Actual vs Predicted MPG (First 10 Test Samples)")
plt.ylabel("Miles per Gallon")
plt.xlabel("Test Sample")
plt.tight_layout()
plt.savefig("eda_outputs/actual_vs_predicted.png")
plt.show()









from sklearn.dummy import DummyRegressor

baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_mae = mean_absolute_error(
    y_test, baseline_predictions
)

print(f"Baseline MAE: {baseline_mae:.2f} MPG")
print(f"Random Forest MAE: {mae:.2f} MPG")










from sklearn.dummy import DummyRegressor

# Baseline: always predict the average MPG from training data
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_mae = mean_absolute_error(y_test, baseline_predictions)

print("\n========== BASELINE COMPARISON ==========")
print(f"Baseline MAE: {baseline_mae:.2f} MPG")
print(f"Random Forest MAE: {mae:.2f} MPG")

if mae < baseline_mae:
    print("Result: Random Forest performs better than the baseline.")
else:
    print("Result: Random Forest does not beat the baseline yet.")









from sklearn.model_selection import KFold, cross_val_score
from sklearn.base import clone

# 5-fold cross-validation on the full cleaned dataset
X_cv = X.reset_index(drop=True)
y_cv = y.reset_index(drop=True)

cv = KFold(n_splits=5, shuffle=True, random_state=42)

cv_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

scores = cross_val_score(
    cv_model,
    X_cv,
    y_cv,
    cv=cv,
    scoring="neg_mean_absolute_error"
)

mae_scores = -scores

print("\n========== 5-FOLD CROSS-VALIDATION ==========")
print("MAE for each fold:", mae_scores.round(2))
print(f"Mean CV MAE: {mae_scores.mean():.2f} MPG")
print(f"Std. deviation: {mae_scores.std():.2f} MPG")
