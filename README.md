# Real Estate Property Valuation & Predictive Analytics System

An end-to-end Machine Learning web application built with **Python**, **Scikit-learn**, **Pandas**, **Plotly**, and **Streamlit** for residential property valuation, multi-model benchmarking, residual diagnostics, feature importance analysis, and batch CSV scoring.

---

## Author & Institute Details

- Submitted By: Golla Vinusha
- College: Dr. K.V. Subba Reddy Institute of Technology,kurnool
- Internship Institute: Shyam Technologies, Hyderabad
- Project Type: Internship Capstone Project (Machine Learning & Predictive Analytics)

---

## Project Overview

This project provides a complete workflow for real estate price prediction based on the Ames Housing dataset schema:
- **Exploratory Data Analysis (EDA):** Inspects dataset dimensions, missing values, living area vs. build quality relationships, and neighborhood distributions.
- **Automated Feature Engineering:** Computes domain-specific real estate features (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, `IsRemodeled`, `QualXArea`, and `LivingToLotRatio`) inside a `ColumnTransformer` preprocessing pipeline.
- **Multi-Model Training & Benchmarking:** Trains and compares **Ridge Regression**, **Random Forest Regressor**, **Extra Trees Regressor**, and **Gradient Boosting Regressor** using log-transformed targets (`np.log1p` / `np.expm1`), K-Fold cross-validation, and holdout evaluation (`RMSLE`, `RMSE`, `MAE`, and `R²`).
- **Model Explainability & Diagnostics:** Displays top valuation drivers, Actual vs. Predicted scatter plots, and residual error distributions.
- **Single Property Valuation & Batch CSV Scoring:** Estimates individual property prices interactively and supports bulk CSV uploads with downloadable prediction files (`submission_predictions.csv`).

> **Dataset Note:** If `train.csv` (with `SalePrice`) is provided, the pipeline trains on supervised ground-truth prices. If only `test.csv` is present, it automatically generates a domain-calibrated benchmark target so the full training, validation, diagnostic, and batch-scoring pipeline can still be demonstrated end-to-end.

---

## Project Structure

```text
house-price-valuation-system/
├── data/
│   └── test.csv                 # Dataset file (add train.csv here when available)
├── artifacts/
│   └── valuation_artifact.joblib # Generated after training models
├── src/
│   ├── __init__.py
│   ├── features.py              # Feature engineering & ColumnTransformer preprocessing
│   └── train.py                 # Multi-model training, CV evaluation, saving & inference
├── app.py                       # Multi-page Streamlit application
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation

##Tech Stack
Programming Language: Python
Data Processing: Pandas, NumPy
Machine Learning: Scikit-learn, Joblib
Visualization & UI: Streamlit, Plotly

