# FleetFuel AI

### AI-Powered Telematics Analytics for Fuel Optimization and Carbon Mitigation

FleetFuel AI is an academic machine learning project that explores vehicle fuel-efficiency prediction and CO₂ emissions analysis using historical automotive datasets.

## Features

- Exploratory Data Analysis (EDA)
- Data preprocessing and cleaning
- Fuel economy prediction using Random Forest Regression
- Historical CO₂ emissions analysis
- Interactive Streamlit dashboard
- Visualizations for vehicle performance and emissions

## Machine Learning

**Model:** Random Forest Regressor

**Target:** Miles Per Gallon (MPG)

**Evaluation metrics:**
- MAE: 1.58 MPG
- RMSE: 2.14 MPG
- R² Score: 0.915
- 5-Fold Cross-Validation MAE: 1.96 ± 0.20 MPG

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
tele_lab/
├── app.py
├── model.py
├── predict.py
├── preprocessing.py
├── EDA.py
├── save_model.py
├── auto-mpg.csv
├── CO2 Emissions_Canada.csv
├── cleaned_mpg.csv
├── cleaned_co2.csv
├── mpg_model.joblib
├── eda_outputs/
└── .streamlit/
```

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
python -m streamlit run app.py
```

## Project Scope

This is an academic prototype developed using historical vehicle datasets. It demonstrates predictive fuel-efficiency modelling and emissions analysis. Live vehicle tracking, sensor integration, and real-time fleet optimization are potential future enhancements.

## Contributors

Developed as part of a Statistical Machine Learning academic project.