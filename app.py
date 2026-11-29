from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.train import (
    load_available_dataset,
    load_saved_artifact,
    predict_properties,
    run_training_pipeline,
)

st.set_page_config(
    page_title="Real Estate Valuation & ML Analytics Platform",
    page_icon="🏛️",
    layout="wide",
)

# Custom subtle styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 14px 18px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    df, dataset_path = load_available_dataset()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

artifact = load_saved_artifact()

# --- Sidebar Navigation & Pipeline Controls ---
st.sidebar.title("🏛️ Valuation System")
st.sidebar.caption("Internship Project • ML Regression Suite")
page = st.sidebar.radio(
    "Navigation",
    [
        "1. Executive Overview & EDA",
        "2. Model Benchmarking & Diagnostics",
        "3. Feature Importance & Explainability",
        "4. Property Valuation & Batch Scoring",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("Training Controls")
val_split = st.sidebar.slider("Validation Split (%)", 10, 30, 20, step=5) / 100.0
cv_folds = st.sidebar.selectbox("Cross-Validation Folds", [3, 5, 10], index=1)

if st.sidebar.button("Train / Retrain All Models", type="primary", use_container_width=True):
    with st.spinner("Running feature engineering, 5-fold CV, and model benchmarking..."):
        artifact = run_training_pipeline(df, test_size=val_split, cv_folds=cv_folds)
    st.sidebar.success(f"Best Model: {artifact['best_model_name']}")
    st.rerun()

# Header Banner
st.title("Real Estate Property Valuation & Predictive Analytics System")
c_info1, c_info2, c_info3 = st.columns(3)
c_info1.markdown(f"**Active Dataset:** `{dataset_path}` (`{len(df):,}` records)")
c_info2.markdown(
    f"**Selected Champion Model:** `{artifact['best_model_name']}`"
    if artifact
    else "**Model Status:** `Not Trained Yet`"
)
c_info3.markdown(
    f"**Target Mode:** `{artifact['target_mode']}`"
    if artifact
    else "**Action:** Click *Train / Retrain All Models* in sidebar"
)
st.divider()

# ==============================================================================
# PAGE 1: EXECUTIVE OVERVIEW & EDA
# ==============================================================================
if page == "1. Executive Overview & EDA":
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Records", f"{len(df):,}")
    m2.metric("Raw Features", f"{df.shape[1]}")
    m3.metric(
        "Median Living Area",
        f"{df['GrLivArea'].median():,.0f} sq ft" if "GrLivArea" in df.columns else "N/A",
    )
    m4.metric(
        "Median Quality Index",
        f"{df['OverallQual'].median():.1f} / 10" if "OverallQual" in df.columns else "N/A",
    )

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Data Completeness Audit (Top Missing Columns)")
        missing = df.isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False).head(12)
        if not missing.empty:
            fig_miss = px.bar(
                x=missing.values,
                y=missing.index,
                orientation="h",
                labels={"x": "Missing Value Count", "y": "Feature"},
                color=missing.values,
                color_continuous_scale="Blues",
            )
            fig_miss.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False, height=380)
            st.plotly_chart(fig_miss, use_container_width=True)
        else:
            st.success("Zero missing values detected in the active dataset.")

    with col_right:
        st.subheader("Living Area vs. Overall Build Quality")
        if {"GrLivArea", "OverallQual"}.issubset(df.columns):
            fig_scatter = px.scatter(
                df,
                x="GrLivArea",
                y="OverallQual",
                color="Neighborhood" if "Neighborhood" in df.columns else None,
                opacity=0.65,
                labels={"GrLivArea": "Above-Grade Living Area (sq ft)", "OverallQual": "Overall Quality (1-10)"},
            )
            fig_scatter.update_layout(height=380)
            st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader("Neighborhood Property Distribution")
    if "Neighborhood" in df.columns:
        nb_counts = df["Neighborhood"].value_counts().reset_index()
        nb_counts.columns = ["Neighborhood", "Property Count"]
        fig_nb = px.bar(nb_counts, x="Neighborhood", y="Property Count", color="Property Count")
        fig_nb.update_layout(height=320)
        st.plotly_chart(fig_nb, use_container_width=True)

    st.subheader("Raw Dataset Explorer")
    st.dataframe(df.head(50), use_container_width=True)

# ==============================================================================
# PAGE 2: MODEL BENCHMARKING & DIAGNOSTICS
# ==============================================================================
elif page == "2. Model Benchmarking & Diagnostics":
    if not artifact:
        st.warning("Click **Train / Retrain All Models** in the left sidebar to run the ML benchmark.")
        st.stop()

    st.subheader("Multi-Model Cross-Validation & Holdout Leaderboard")
    st.dataframe(artifact["leaderboard"], use_container_width=True, hide_index=True)

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        fig_rmsle = px.bar(
            artifact["leaderboard"],
            x="Model",
            y="Validation RMSLE",
            color="Model",
            text="Validation RMSLE",
            title="Validation RMSLE by Algorithm (Lower is Better)",
        )
        fig_rmsle.update_traces(textposition="outside")
        fig_rmsle.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_rmsle, use_container_width=True)

    with col_c2:
        selected_diag_model = st.selectbox(
            "Inspect Residual Diagnostics For:",
            list(artifact["val_predictions"].keys()),
            index=list(artifact["val_predictions"].keys()).index(artifact["best_model_name"]),
        )
        diag_data = artifact["val_predictions"][selected_diag_model]
        actual_vals = diag_data["actual"]
        pred_vals = diag_data["predicted"]

        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=actual_vals,
                y=pred_vals,
                mode="markers",
                marker=dict(opacity=0.6, color="#2563eb"),
                name="Validation Samples",
            )
        )
        min_v, max_v = float(min(actual_vals.min(), pred_vals.min())), float(max(actual_vals.max(), pred_vals.max()))
        fig_avp.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                line=dict(color="#dc2626", dash="dash"),
                name="Ideal Fit (y = x)",
            )
        )
        fig_avp.update_layout(
            title=f"Actual vs. Predicted Valuation ({selected_diag_model})",
            xaxis_title="Actual Price ($)",
            yaxis_title="Predicted Price ($)",
            height=340,
        )
        st.plotly_chart(fig_avp, use_container_width=True)

    residuals = actual_vals - pred_vals
    fig_res = px.histogram(
        x=residuals,
        nbins=35,
        labels={"x": "Prediction Error / Residual ($)"},
        title=f"Residual Error Distribution ({selected_diag_model})",
    )
    fig_res.update_layout(height=300)
    st.plotly_chart(fig_res, use_container_width=True)

# ==============================================================================
# PAGE 3: FEATURE IMPORTANCE & EXPLAINABILITY
# ==============================================================================
elif page == "3. Feature Importance & Explainability":
    if not artifact:
        st.warning("Click **Train / Retrain All Models** in the left sidebar first.")
        st.stop()

    st.subheader("Top 20 Valuation Drivers (Global Feature Importance)")
    imp_df = artifact["feature_importance"]
    fig_imp = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Teal",
    )
    fig_imp.update_layout(yaxis={"categoryorder": "total ascending"}, height=520)
    st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown(
        """
        **Engineered Domain Features Included in Pipeline:**
        - **`TotalSF`**: Combined above-grade living area and basement square footage.
        - **`TotalBath`**: Weighted sum of full and half bathrooms across all levels.
        - **`HouseAge` & `RemodAge`**: Effective structural age at the time of sale.
        - **`QualXArea`**: Interaction term capturing quality-adjusted living space.
        - **`LivingToLotRatio`**: Footprint density relative to total lot size.
        """
    )

# ==============================================================================
# PAGE 4: PROPERTY VALUATION & BATCH SCORING
# ==============================================================================
elif page == "4. Property Valuation & Batch Scoring":
    if not artifact:
        st.warning("Click **Train / Retrain All Models** in the left sidebar first.")
        st.stop()

    st.subheader("Single Property Valuation Estimator")
    meta = artifact["ui_metadata"]
    meds = meta["medians"]

    col1, col2, col3 = st.columns(3)
    with col1:
        overall_qual = st.slider("Overall Material & Finish Quality (1-10)", 1, 10, int(round(meds.get("OverallQual", 6))))
        overall_cond = st.slider("Overall Condition Rating (1-10)", 1, 10, int(round(meds.get("OverallCond", 5))))
        gr_liv_area = st.number_input("Above-Grade Living Area (sq ft)", 350, 6000, int(round(meds.get("GrLivArea", 1500))), step=50)
        total_bsmt_sf = st.number_input("Basement Area (sq ft)", 0, 4000, int(round(meds.get("TotalBsmtSF", 850))), step=50)

    with col2:
        garage_cars = st.selectbox("Garage Capacity (Cars)", [0, 1, 2, 3, 4], index=min(max(int(round(meds.get("GarageCars", 2))), 0), 4))
        full_bath = st.selectbox("Full Bathrooms", [0, 1, 2, 3, 4], index=min(max(int(round(meds.get("FullBath", 2))), 0), 4))
        half_bath = st.selectbox("Half Bathrooms", [0, 1, 2], index=min(max(int(round(meds.get("HalfBath", 0))), 0), 2))
        year_built = st.slider("Year Built", 1875, 2025, int(round(meds.get("YearBuilt", 1998))))

    with col3:
        neighborhood = st.selectbox("Neighborhood", meta["neighborhoods"])
        house_style = st.selectbox("House Style", meta["house_styles"])
        kitchen_qual = st.selectbox("Kitchen Quality", meta["kitchen_quals"])
        exter_qual = st.selectbox("Exterior Quality", meta["exter_quals"])

    input_record = pd.DataFrame(
        [
            {
                "OverallQual": overall_qual,
                "OverallCond": overall_cond,
                "GrLivArea": gr_liv_area,
                "TotalBsmtSF": total_bsmt_sf,
                "1stFlrSF": meds.get("1stFlrSF", gr_liv_area),
                "2ndFlrSF": meds.get("2ndFlrSF", 0.0),
                "GarageCars": garage_cars,
                "GarageArea": meds.get("GarageArea", garage_cars * 240.0),
                "FullBath": full_bath,
                "HalfBath": half_bath,
                "BsmtFullBath": meds.get("BsmtFullBath", 0.0),
                "BsmtHalfBath": meds.get("BsmtHalfBath", 0.0),
                "BedroomAbvGr": meds.get("BedroomAbvGr", 3.0),
                "TotRmsAbvGrd": meds.get("TotRmsAbvGrd", 6.0),
                "Fireplaces": meds.get("Fireplaces", 1.0),
                "YearBuilt": year_built,
                "YearRemodAdd": max(year_built, int(round(meds.get("YearRemodAdd", year_built)))),
                "YrSold": int(round(meds.get("YrSold", 2010))),
                "LotArea": meds.get("LotArea", 8500.0),
                "Neighborhood": neighborhood,
                "HouseStyle": house_style,
                "BldgType": meta["bldg_types"][0] if meta["bldg_types"] else "1Fam",
                "KitchenQual": kitchen_qual,
                "ExterQual": exter_qual,
                "Foundation": meta["foundations"][0] if meta["foundations"] else "PConc",
                "CentralAir": "Y" if "Y" in meta["central_air"] else meta["central_air"][0],
            }
        ]
    )

    predicted_price = float(predict_properties(artifact, input_record)[0])
    total_area = gr_liv_area + total_bsmt_sf

    k1, k2, k3 = st.columns(3)
    k1.metric("Estimated Market Valuation", f"${predicted_price:,.0f}")
    k2.metric("Valuation per Total Sq Ft", f"${predicted_price / max(total_area, 1):,.2f}")
    k3.metric("Active Production Model", artifact["best_model_name"])

    st.divider()
    st.subheader("Batch CSV Valuation (Upload `test.csv`)")
    uploaded_file = st.file_uploader("Upload property CSV for bulk valuation", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        batch_df["Predicted_SalePrice"] = np.round(predict_properties(artifact, batch_df), 2)
        st.dataframe(batch_df.head(30), use_container_width=True)

        # Provide Kaggle-style submission format if Id column exists
        export_df = (
            batch_df[["Id", "Predicted_SalePrice"]].rename(columns={"Predicted_SalePrice": "SalePrice"})
            if "Id" in batch_df.columns
            else batch_df
        )
        st.download_button(
            label="Download Valuation Predictions (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="submission_predictions.csv",
            mime="text/csv",
        )