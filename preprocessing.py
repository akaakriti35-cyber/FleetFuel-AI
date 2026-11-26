
import pandas as pd

mpg = pd.read_csv("auto-mpg.csv")
co2 = pd.read_csv("CO2 Emissions_Canada.csv")

# MPG dataset
print(" AUTO MPG DATASET")
print("Shape:", mpg.shape)
print(mpg.head())
print("\nMissing values:\n", mpg.isnull().sum())
print("Duplicates:", mpg.duplicated().sum())

# CO2 dataset
print("\n CO2 EMISSIONS DATASET ")
print("Shape:", co2.shape)
print(co2.head())
print("\nMissing values:\n", co2.isnull().sum())
print("Duplicates:", co2.duplicated().sum())


import pandas as pd

mpg = pd.read_csv("auto-mpg.csv")
co2 = pd.read_csv("CO2 Emissions_Canada.csv")

for name, df in [("Auto MPG", mpg), ("CO2 Emissions", co2)]:
    print(f"\n===== {name} =====")
    print("Rows and columns:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())


co2_clean = co2.drop_duplicates()

print("\n===== AFTER REMOVING DUPLICATES =====")
print("Original rows:", len(co2))
print("Rows after cleaning:", len(co2_clean))
print("Duplicates remaining:", co2_clean.duplicated().sum())

# cleaned dataset
co2_clean.to_csv("cleaned_co2.csv", index=False)

print("Cleaned dataset saved successfully!")


print("\nAUTO MPG DATASET")

print("Original shape:", mpg.shape)

print("\nFirst 5 rows:")
print(mpg.head())

print("\nColumn names:")
print(mpg.columns.tolist())

print("\nMissing values:")
print(mpg.isnull().sum())

print("\nDuplicate rows:", mpg.duplicated().sum())

print("\nData types:")
print(mpg.dtypes)





print("\n HORSEPOWER CLEANING ")

#  unusual horsepower values
print("Question marks before cleaning:",
      (mpg["horsepower"].astype(str).str.strip() == "?").sum())

# Convert ? into missing values
mpg["horsepower"] = mpg["horsepower"].replace(
    "?", pd.NA
)

# Convert horsepower to numeric
mpg["horsepower"] = pd.to_numeric(
    mpg["horsepower"], errors="coerce"
)


median_hp = mpg["horsepower"].median()

mpg["horsepower"] = mpg["horsepower"].fillna(median_hp)

print("Missing horsepower after cleaning:",
      mpg["horsepower"].isnull().sum())

print("Horsepower data type:",
      mpg["horsepower"].dtype)

# Save cleaned dataset
mpg.to_csv("cleaned_mpg.csv", index=False)

print("Cleaned Auto MPG dataset saved!")



print("\n CO2 DATASET VALIDATION ")
print("Shape:", co2_clean.shape)
print("Missing values:", co2_clean.isnull().sum().sum())
print("Duplicate rows:", co2_clean.duplicated().sum())

print("\n AUTO MPG DATASET VALIDATION")
print("Shape:", mpg.shape)
print("Missing values:", mpg.isnull().sum().sum())
print("Duplicate rows:", mpg.duplicated().sum())

print("\nAll preprocessing steps completed!")
