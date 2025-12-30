import streamlit as st
import joblib
import pandas as pd
import os
import traceback

MODEL_PATH = "credit_risk_model.pkl"
ENCODER_COLS = ['Sex', 'Housing', 'Saving accounts', 'Checking account']

model = None
encoders = {}
load_error = None
try:
    # Load model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    # Load encoders
    for col in ENCODER_COLS:
        p = f"{col}_encoder.pkl"
        if os.path.exists(p):
            encoders[col] = joblib.load(p)
        else:
            raise FileNotFoundError(f"Encoder file not found: {p}")
except Exception as e:
    load_error = e
    # Keep traceback for logs
    tb = traceback.format_exc()
    print(tb)

st.title("Credit Risk Prediction App")
st.write("Enter applicant information to predict if the credit risk is good or bad")

if load_error is not None:
    st.error("Failed to load model or encoder files.")
    st.write(f"Error: {load_error}")
    st.write("Make sure the following files exist in the app folder:")
    st.write("- credit_risk_model.pkl")
    for col in ENCODER_COLS:
        st.write(f"- {col}_encoder.pkl")
    st.stop()

# Input fields
age = st.number_input("Age", min_value=18, max_value=80, value=30)
sex = st.selectbox("Sex", options=['male', 'female'])
job = st.number_input("Job(0-3)", min_value=0, max_value=3, value=1)
housing = st.selectbox("Housing", options=['own', 'free', 'rent'])
saving_accounts = st.selectbox("Saving accounts", options=['little', 'moderate', 'quite rich', 'rich'])
checking_account = st.selectbox("Checking account", options=['little', 'moderate', 'rich'])
credit_amount = st.number_input("Credit Amount", min_value=0.0, value=1000.0)
duration = st.number_input("Duration (in months)", min_value=1, value=12)

# Build input dataframe (use encoders to transform categorical values)
input_df = pd.DataFrame({
    'Age': [age],
    'Sex': [encoders['Sex'].transform([sex])[0]],
    'Job': [job],
    'Housing': [encoders['Housing'].transform([housing])[0]],
    'Saving accounts': [encoders['Saving accounts'].transform([saving_accounts])[0]],
    'Checking account': [encoders['Checking account'].transform([checking_account])[0]],
    'Credit amount': [credit_amount],
    'Duration': [duration]
})

if st.button("Predict Risk"):
    try:
        pred = model.predict(input_df)[0]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
    else:
        if pred == 1:
            st.success("The predicted credit risk is: **GOOD**")
        else:
            st.error("The predicted credit risk is: **BAD**")