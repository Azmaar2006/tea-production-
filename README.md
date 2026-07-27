# 🍃 Tea Production Prediction System (ML Regression)

A Supervised Machine Learning regression project predicting the quantity of tea leaves produced (in Kilograms and Metric Tonnes) based on plantation area, climate conditions (rainfall, temperature, humidity), soil characteristics, fertilizer usage, and tea plant age.

Includes automated dataset generation, categorical preprocessing (`LabelEncoder`), regression training (`RandomForestRegressor`), metrics evaluation (MAE, MSE, RMSE, $R^2$ Score), model serialization (`.pkl`), and an interactive Streamlit GUI web application.

---

## 📁 Directory Structure

```text
tea_production_prediction/
├── dataset/
│   └── tea_production.csv     # Tea Plantation & Weather Yield Dataset
├── models/
│   ├── tea_model.pkl          # Saved Trained Random Forest Regressor
│   └── soil_encoder.pkl       # LabelEncoder for Soil Type
├── train.py                   # Data processing, training & evaluation script
├── app.py                     # Interactive Streamlit Web GUI
├── requirements.txt           # Python dependencies
└── README.md                  # Documentation
```

---

## 🌾 Model Input Features

- **Plantation_Area**: Total plantation size in Acres
- **Rainfall**: Annual rainfall in mm
- **Temperature**: Average annual temperature in °C
- **Humidity**: Average relative humidity (%)
- **Soil_Type**: Categorical (`Loamy`, `Sandy Loam`, `Silty Loam`, `Clay`, `Red Soil`)
- **Fertilizer_Used**: Fertilizer application rate in Kg per Acre
- **Plant_Age**: Age of tea plants in Years

**Target Variable (`Tea_Production_Kg`)**: Continuous numerical output in Kilograms.

---

## 🚀 How to Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train Model & Generate `.pkl` Artifacts
```bash
python train.py
```

### Step 3: Run Streamlit Web Application
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.
