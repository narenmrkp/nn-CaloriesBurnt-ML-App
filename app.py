import streamlit as st
import pandas as pd
import os
from model import full_calorie_model_pipeline, load_model

st.set_page_config(page_title="Calories Burn Predictor", layout="centered")

st.title("🔥 Calories Burn Prediction App")
st.write("Predict calories burned based on body metrics & exercise details")

# Train model if not already saved
if not os.path.exists("pipeline.pkl"):
    st.info("Training Model... Please Wait")
    result = full_calorie_model_pipeline("calories.csv", "exercise.csv")
    st.success(f"Best Model Selected: {result['best_model']}")

model = load_model()

# ================================
# User Inputs
# ================================

gender = st.selectbox("Gender", ["male", "female"])
age = st.number_input("Age", 10, 100, 25)
height = st.number_input("Height (cm)", 120.0, 220.0, 170.0)
weight = st.number_input("Weight (kg)", 30.0, 150.0, 70.0)
duration = st.number_input("Exercise Duration (minutes)", 1.0, 120.0, 30.0)
heart_rate = st.number_input("Heart Rate", 60.0, 200.0, 100.0)
body_temp = st.number_input("Body Temperature (°C)", 35.0, 42.0, 38.0)

if st.button("Predict Calories Burned"):

    sample = pd.DataFrame({
        "Gender": [gender],
        "Age": [age],
        "Height": [height],
        "Weight": [weight],
        "Duration": [duration],
        "Heart_Rate": [heart_rate],
        "Body_Temp": [body_temp]
    })

    prediction = model.predict(sample)

    st.success(f"Estimated Calories Burned: {round(prediction[0],2)} kcal")
