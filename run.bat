@echo off
cd /d "%~dp0"
title Tea Production Prediction System (Port 8530)
echo ============================================================
echo 🍃  Starting Tea Production Prediction System (ML Regression)...
echo 🔗 Web Port: 8530 (http://localhost:8530)
echo ============================================================
echo Working Directory: %CD%
echo Installing/Verifying Python dependencies...
pip install -r requirements.txt
echo.
if not exist "models\tea_model.pkl" (
    echo Model file missing. Running automated training pipeline...
    python train.py
)
echo.
echo Launching Tea Production Predictor on Port 8530...
streamlit run app.py --server.port 8530
pause
