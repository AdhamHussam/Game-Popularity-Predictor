import os
import sys
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)

# Ensure the src folder is accessible for our imports
sys.path.append(os.path.abspath("."))
from src.preprocessing import Preprocessor

# Set up the page
st.set_page_config(page_title="Game Popularity ML Tester", layout="centered", page_icon="🎮")

st.title("🎮 ML Model Tester")
st.divider()

# --- UI: User Inputs ---
# Task Selection
task = st.radio(
    "Select the Milestone Task:", 
    ["Regression (Milestone 1 - RecommendationCount)", "Classification (Milestone 2 - GamePopularity)"],
    horizontal=True
)
is_classification = "Classification" in task

# Smart defaults based on task selection
default_model = "models/best_classification_model.pkl" if is_classification else "models/best_regression_model.pkl"
default_target = "GamePopularity" if is_classification else "RecommendationCount"

col1, col2 = st.columns(2)
with col1:
    model_path = st.text_input("Model Path (.pkl)", value=default_model)
with col2:
    target_col = st.text_input("Target Column", value=default_target)

# File uploader is much better than typing a path manually!
test_file = st.file_uploader("Upload Unseen Test Data (CSV)", type=["csv"])

# --- UI: Execution ---
if st.button("🚀 Run Predictions", type="primary", use_container_width=True):
    if not test_file:
        st.error("Please upload a test CSV file first!")
    elif not os.path.exists(model_path):
        st.error(f"Could not find the model file at: {model_path}. Did you run the training script?")
    else:
        with st.spinner("Crunching the numbers..."):
            try:
                # 1. Load Model
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)

                # 2. Preprocess Data
                # Preprocessor._load_data uses pd.read_csv, which naturally accepts Streamlit's file uploader objects
                preprocessor = Preprocessor(file_path=test_file, target_col=target_col)
                df_processed = preprocessor.preprocess(drop_problematic=False)
                X_test, y_true = preprocessor.prepare_for_feature_selection(df_processed)

                # 3. Align features to match the trained model
                if hasattr(model, "feature_names_in_"):
                    expected_features = list(model.feature_names_in_)
                    missing_cols = set(expected_features) - set(X_test.columns)
                    for col in missing_cols:
                        X_test[col] = 0
                    X_test = X_test[expected_features]

                # 4. Predict
                y_pred = model.predict(X_test)
                
                st.success("✅ Predictions Generated Successfully!")
                st.divider()

                # --- UI: Display Results ---
                st.subheader("📊 Evaluation Metrics")
                
                if is_classification:
                    acc = accuracy_score(y_true, y_pred)
                    f1_w = f1_score(y_true, y_pred, average="weighted")
                    
                    # Display metrics side-by-side
                    m1, m2 = st.columns(2)
                    m1.metric("Accuracy", f"{acc:.4f}")
                    m2.metric("Weighted F1", f"{f1_w:.4f}")
                    
                    st.text("Classification Report:")
                    st.code(classification_report(y_true, y_pred, zero_division=0))
                else:
                    r2 = r2_score(y_true, y_pred)
                    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
                    mae = mean_absolute_error(y_true, y_pred)
                    
                    m1, m2, m3 = st.columns(3)
                    m1.metric("R² Score", f"{r2:.4f}")
                    m2.metric("RMSE", f"{rmse:.4f}")
                    m3.metric("MAE", f"{mae:.4f}")

                st.divider()

                # --- UI: Data Table & Download ---
                st.subheader("👀 Prediction Preview")
                output_df = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
                
                # Show an interactive table
                st.dataframe(output_df, use_container_width=True, height=250)

                # Create a download button for the CSV
                csv_data = output_df.to_csv(index=False).encode('utf-8')
                task_name = "classification" if is_classification else "regression"
                st.download_button(
                    label=f"⬇️ Download {task_name.title()} Predictions CSV",
                    data=csv_data,
                    file_name=f"test_predictions_{task_name}.csv",
                    mime="text/csv",
                    type="secondary",
                    use_container_width=True
                )

            except Exception as e:
                st.error(f"An error occurred during processing: {e}")