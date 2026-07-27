import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Set Page Config
st.set_page_config(
    page_title="Tea Production Predictor",
    page_icon="🍃",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .header-box {
        background: linear-gradient(135deg, #14532d 0%, #15803d 50%, #22c55e 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px rgba(20, 83, 45, 0.3);
    }
    .metric-card {
        background-color: #1e293b;
        padding: 1.2rem;
        border-radius: 8px;
        border: 1px solid #334155;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Banner
st.markdown("""
<div class="header-box">
    <h1>🍃 Tea Production Prediction System (ML Regression)</h1>
    <p>Yield Forecasting & Harvest Optimization Tool using Random Forest Regressor</p>
</div>
""", unsafe_allow_html=True)

# Load Model & Label Encoder
MODEL_PATH = "models/tea_model.pkl"
ENCODER_PATH = "models/soil_encoder.pkl"

@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    soil_encoder = joblib.load(ENCODER_PATH)
    return model, soil_encoder

model, soil_encoder = load_artifacts()

if model is None or soil_encoder is None:
    st.error("⚠️ Model or Encoder file missing! Please run `python train.py` first to generate the `.pkl` files.")
    st.stop()

# Sidebar Setup
with st.sidebar:
    st.image("https://img.icons8.com/color/96/tea-leaf.png", width=60)
    st.title("🌱 Plantation Portal")
    mode = st.radio("Select Tool", ["Yield Calculator", "Batch CSV Prediction", "Model Performance & Insights"])
    
    st.divider()
    st.markdown("### 📌 Plantation Optimal Guidelines")
    st.markdown("""
    - **Optimum Temp**: 18°C – 25°C
    - **Optimum Rainfall**: 2,000 – 3,000 mm/year
    - **Ideal Soil**: Loamy & Sandy Loam
    - **Peak Plant Age**: 8 – 25 Years
    """)

# TOOL 1: Yield Calculator
if mode == "Yield Calculator":
    st.subheader("🌾 Enter Tea Plantation & Environmental Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        plantation_area = st.number_input("Plantation Area (Acres)", min_value=1.0, max_value=500.0, value=50.0, step=1.0)
        rainfall = st.number_input("Annual Rainfall (mm)", min_value=500.0, max_value=5000.0, value=2400.0, step=50.0)
        temperature = st.number_input("Average Temperature (°C)", min_value=5.0, max_value=45.0, value=22.5, step=0.5)
        
    with col2:
        humidity = st.number_input("Relative Humidity (%)", min_value=30.0, max_value=100.0, value=82.0, step=1.0)
        soil_type = st.selectbox("Soil Type", soil_encoder.classes_)
        
    with col3:
        fertilizer = st.number_input("Fertilizer Applied (Kg / Acre)", min_value=10.0, max_value=500.0, value=150.0, step=10.0)
        plant_age = st.number_input("Tea Plant Age (Years)", min_value=1.0, max_value=60.0, value=12.0, step=0.5)
        
    st.divider()
    
    if st.button("🔮 Predict Tea Production", type="primary", use_container_width=True):
        soil_encoded = soil_encoder.transform([soil_type])[0]
        
        input_df = pd.DataFrame({
            "Plantation_Area": [plantation_area],
            "Rainfall": [rainfall],
            "Temperature": [temperature],
            "Humidity": [humidity],
            "Fertilizer_Used": [fertilizer],
            "Plant_Age": [plant_age],
            "Soil_Type_Encoded": [soil_encoded]
        })
        
        # Ensure column order matches training feature set
        feature_cols = ["Plantation_Area", "Rainfall", "Temperature", "Humidity", "Fertilizer_Used", "Plant_Age", "Soil_Type_Encoded"]
        input_df = input_df[feature_cols]
        
        predicted_kg = model.predict(input_df)[0]
        predicted_tonnes = predicted_kg / 1000.0
        yield_per_acre = predicted_kg / plantation_area
        
        st.success("🎉 **Tea Production Forecast Generated Successfully!**")
        
        mcol1, mcol2, mcol3 = st.columns(3)
        with mcol1:
            st.metric("📦 Total Expected Production (Kg)", f"{predicted_kg:,.2f} Kg")
        with mcol2:
            st.metric("🚜 Total Production (Metric Tonnes)", f"{predicted_tonnes:,.2f} Tonnes")
        with mcol3:
            st.metric("📈 Estimated Yield per Acre", f"{yield_per_acre:,.2f} Kg/Acre")

# TOOL 2: Batch CSV Prediction
elif mode == "Batch CSV Prediction":
    st.subheader("📂 Upload CSV for Bulk Tea Production Prediction")
    
    uploaded_file = st.file_uploader("Upload Plantation CSV", type=["csv"])
    
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
        st.write("### Data Preview:", df_batch.head())
        
        req_cols = ["Plantation_Area", "Rainfall", "Temperature", "Humidity", "Soil_Type", "Fertilizer_Used", "Plant_Age"]
        missing = [c for c in req_cols if c not in df_batch.columns]
        
        if missing:
            st.error(f"Missing required columns in CSV: {missing}")
        else:
            if st.button("🚀 Calculate Batch Predictions"):
                df_proc = df_batch.copy()
                df_proc["Soil_Type_Encoded"] = soil_encoder.transform(df_proc["Soil_Type"])
                
                feature_cols = ["Plantation_Area", "Rainfall", "Temperature", "Humidity", "Fertilizer_Used", "Plant_Age", "Soil_Type_Encoded"]
                X_batch = df_proc[feature_cols]
                
                predictions_kg = model.predict(X_batch)
                
                df_batch["Predicted_Production_Kg"] = np.round(predictions_kg, 2)
                df_batch["Predicted_Production_Tonnes"] = np.round(predictions_kg / 1000.0, 2)
                
                st.success("✅ Batch predictions computed!")
                st.dataframe(df_batch)
                
                csv = df_batch.to_csv(index=False).encode('utf-8')
                st.download_button("📥 Download Forecast CSV", data=csv, file_name="tea_production_predictions.csv", mime="text/csv")

# TOOL 3: Model Performance & Insights
elif mode == "Model Performance & Insights":
    st.subheader("📊 Regression Feature Importance & Correlation")
    
    if hasattr(model, "feature_importances_"):
        feature_names = ["Plantation Area", "Rainfall", "Temperature", "Humidity", "Fertilizer Used", "Plant Age", "Soil Type"]
        importances = model.feature_importances_
        
        fi_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 4.5))
        sns.barplot(x="Importance", y="Feature", data=fi_df, palette="Greens_r", ax=ax)
        ax.set_title("Random Forest Regressor Feature Importance for Tea Yield")
        st.pyplot(fig)
        
        st.dataframe(fi_df)
