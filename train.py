import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Ensure output directories exist
os.makedirs("dataset", exist_ok=True)
os.makedirs("models", exist_ok=True)

dataset_path = "dataset/tea_production.csv"

def generate_tea_dataset(num_samples=1000):
    """Generates synthetic tea production dataset based on real-world tea plantation yields & climate factors."""
    np.random.seed(42)
    
    soil_types = ["Loamy", "Clay", "Sandy Loam", "Silty Loam", "Red Soil"]
    
    plantation_area = np.random.uniform(5.0, 150.0, num_samples) # Acres
    rainfall = np.random.uniform(1200.0, 3500.0, num_samples)    # mm annual
    temperature = np.random.uniform(14.0, 32.0, num_samples)     # °C average
    humidity = np.random.uniform(60.0, 95.0, num_samples)        # %
    soil_type = np.random.choice(soil_types, size=num_samples, p=[0.35, 0.20, 0.25, 0.10, 0.10])
    fertilizer = np.random.uniform(50.0, 300.0, num_samples)     # Kg per acre
    plant_age = np.random.uniform(2.0, 45.0, num_samples)        # Years
    
    # Formula for tea yield (Kg per acre)
    # Optimum temp: 18-25°C, Optimum rainfall: 2000-3000 mm, Loamy/Sandy Loam soil is best
    soil_multiplier = {"Loamy": 1.2, "Sandy Loam": 1.15, "Silty Loam": 1.0, "Clay": 0.85, "Red Soil": 0.90}
    
    tea_yield = []
    for area, rain, temp, hum, stype, fert, age in zip(plantation_area, rainfall, temperature, humidity, soil_type, fertilizer, plant_age):
        # Base yield per acre ~ 800 - 1800 Kg/acre
        base_yield = 1000.0
        
        # Temp factor
        temp_factor = 1.0 - (abs(temp - 22.0) / 20.0)
        # Rain factor
        rain_factor = 1.0 - (abs(rain - 2500.0) / 3000.0)
        # Fert factor
        fert_factor = np.log1p(fert) / 4.0
        # Age factor (peak productivity at 8-25 years)
        age_factor = 1.2 if 8 <= age <= 25 else (0.8 if age < 5 else 0.95)
        
        sm = soil_multiplier[stype]
        
        yield_per_acre = base_yield * temp_factor * rain_factor * fert_factor * age_factor * sm
        yield_per_acre += np.random.normal(0, 50.0) # noise
        yield_per_acre = max(300.0, yield_per_acre)
        
        total_production = round(yield_per_acre * area, 2)
        tea_yield.append(total_production)
        
    df = pd.DataFrame({
        "Plantation_Area": np.round(plantation_area, 2),
        "Rainfall": np.round(rainfall, 2),
        "Temperature": np.round(temperature, 2),
        "Humidity": np.round(humidity, 2),
        "Soil_Type": soil_type,
        "Fertilizer_Used": np.round(fertilizer, 2),
        "Plant_Age": np.round(plant_age, 1),
        "Tea_Production_Kg": tea_yield
    })
    
    return df

print("=== TEA PRODUCTION PREDICTION MACHINE LEARNING REGRESSION PIPELINE ===")

if not os.path.exists(dataset_path):
    print("Generating tea yield dataset...")
    df = generate_tea_dataset(1200)
    df.to_csv(dataset_path, index=False)
    print(f"Saved dataset to {dataset_path}")
else:
    df = pd.read_csv(dataset_path)

print(f"\n[1/5] Dataset Loaded Successfully! Shape: {df.shape}")
print(df.head())

# Check missing values
print("\n[2/5] Missing Values Check:")
print(df.isnull().sum())

# Categorical Encoding
print("\n[3/5] Preprocessing Categorical Features...")
soil_encoder = LabelEncoder()
df["Soil_Type_Encoded"] = soil_encoder.fit_transform(df["Soil_Type"])

# Features (X) & Target (y)
X = df.drop(columns=["Soil_Type", "Tea_Production_Kg"])
y = df["Tea_Production_Kg"]

# Train-Test Split (80% Train / 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data Split: Train samples = {len(X_train)}, Test samples = {len(X_test)}")

# Train Random Forest Regressor
print("\n[4/5] Training Random Forest Regressor...")
rf_regressor = RandomForestRegressor(n_estimators=150, random_state=42)
rf_regressor.fit(X_train, y_train)

# Evaluate Model
y_pred_rf = rf_regressor.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_rf)
mse = mean_squared_error(y_test, y_pred_rf)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred_rf)

print("\n=== REGRESSION EVALUATION METRICS (Random Forest) ===")
print(f"Mean Absolute Error (MAE)  : {mae:.2f} Kg")
print(f"Mean Squared Error (MSE)   : {mse:.2f}")
print(f"Root Mean Sq Error (RMSE)  : {rmse:.2f} Kg")
print(f"R-Squared (R2 Score)       : {r2:.4f} ({r2*100:.2f}% Variance Explained)")

# Save Trained Regressor and Encoders
print("\n[5/5] Saving model and encoder artifacts...")
joblib.dump(rf_regressor, "models/tea_model.pkl")
joblib.dump(soil_encoder, "models/soil_encoder.pkl")
print("SUCCESS: Saved 'models/tea_model.pkl' & 'models/soil_encoder.pkl'")
