import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("model.pkl")

# Title
st.title("Student Score Prediction App")

st.write("Predict score based on study hours")

# User input
hours = st.number_input(
    "Enter Study Hours",
    min_value=0.0,
    max_value=24.0,
    step=0.5
)

# Prediction button
if st.button("Predict Score"):

    prediction = model.predict([[hours]])

    st.success(
        f"Predicted Score: {prediction[0]:.2f}"
    )