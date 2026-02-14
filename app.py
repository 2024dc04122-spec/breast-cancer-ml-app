import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(page_title="Breast Cancer Predictor", layout="wide")

st.title("🩺 Breast Cancer Classification Dashboard")
st.write("Upload a CSV file to get diagnostic predictions from 6 different ML models.")

# --- SIDEBAR: Model Selection ---
st.sidebar.header("Settings")
model_option = st.sidebar.selectbox(
    "Select Model", 
    ["logistic_regression", "decision_tree", "knn", "naive_bayes", "random_forest", "gradient_boosting"]
)

# --- LOAD MODEL AND SCALER ---
# Note: We point to the models/ folder
try:
    model_path = f"models/{model_option}.pkl"
    scaler_path = "models/scaler.pkl"
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
except Exception as e:
    st.error(f"Error loading models: {e}. Ensure you ran train_models.py first!")

# --- MAIN INTERFACE: File Upload ---
uploaded_file = st.file_uploader("Choose a CSV file (e.g., mldata.csv)", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("### Data Preview", data.head())

    # Preprocessing (matching the training script)
    df_clean = data.copy()
    if "Unnamed: 32" in df_clean.columns:
        df_clean.drop("Unnamed: 32", axis=1, inplace=True)
    if "id" in df_clean.columns:
        df_clean.drop("id", axis=1, inplace=True)

    if "diagnosis" in df_clean.columns:
        # Separate features and target
        y_true = df_clean["diagnosis"].map({'M': 1, 'B': 0})
        X = df_clean.drop("diagnosis", axis=1)
        
        # Scale the input data
        X_scaled = scaler.transform(X)
        
        # Make Predictions
        predictions = model.predict(X_scaled)
        
        # --- DISPLAY RESULTS ---
        st.divider()
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Classification Report")
            report = classification_report(y_true, predictions)
            st.text(report)
            
        with col2:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_true, predictions)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=ax)
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            st.pyplot(fig)
    else:
        st.warning("The uploaded CSV must contain a 'diagnosis' column for evaluation.")