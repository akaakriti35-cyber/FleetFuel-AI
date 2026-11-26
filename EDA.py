
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt

# Load the cleaned datasets
mpg = pd.read_csv("cleaned_mpg.csv")
co2 = pd.read_csv("cleaned_co2.csv")

# Create a folder for EDA outputs
Path("eda_outputs").mkdir(exist_ok=True)

# -------------------------------
# 1. BASIC DATASET OVERVIEW
# -------------------------------
print("\n========== AUTO MPG DATASET ==========")
print("Shape:", mpg.shape)
print("\nColumns:\n", mpg.columns.tolist())
print("\nData types:\n", mpg.dtypes)
print("\nSummary statistics:\n", mpg.describe(include="all"))

print("\n========== CO2 DATASET ==========")
print("Shape:", co2.shape)
print("\nColumns:\n", co2.columns.tolist())
print("\nData types:\n", co2.dtypes)
print("\nSummary statistics:\n", co2.describe(include="all"))

# -------------------------------
# 2. DISTRIBUTION OF MPG
# -------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(data=mpg, x="mpg", bins=20, kde=True)
plt.title("Distribution of Fuel Economy (MPG)")
plt.xlabel("Miles per Gallon")
plt.ylabel("Number of Vehicles")
plt.tight_layout()
plt.savefig("eda_outputs/mpg_distribution.png")
plt.show()

# -------------------------------
# 3. ENGINE SIZE VS MPG
# -------------------------------
plt.figure(figsize=(8, 5))
sns.scatterplot(data=mpg, x="displacement", y="mpg")
plt.title("Engine Displacement vs Fuel Economy")
plt.tight_layout()
plt.savefig("eda_outputs/displacement_vs_mpg.png")
plt.show()

# -------------------------------
# 4. CORRELATION BETWEEN NUMERIC FEATURES
# -------------------------------
numeric_mpg = mpg.select_dtypes(include="number")
correlation = numeric_mpg.corr()

plt.figure(figsize=(9, 7))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Auto MPG Feature Correlation")
plt.tight_layout()
plt.savefig("eda_outputs/mpg_correlation.png")
plt.show()

# -------------------------------
# 5. ENGINE SIZE VS CO2 EMISSIONS
# -------------------------------
# The Canadian CO2 dataset uses "CO2 Emissions(g/km)"
# and "Engine Size(L)" as column names.
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=co2,
    x="Engine Size(L)",
    y="CO2 Emissions(g/km)"
)
plt.title("Engine Size vs CO2 Emissions")
plt.tight_layout()
plt.savefig("eda_outputs/engine_size_vs_co2.png")
plt.show()

print("\nEDA complete. Charts saved in eda_outputs/")

