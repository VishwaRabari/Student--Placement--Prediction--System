import streamlit as st
import pandas as pd
import pickle

st.title("🎓 Student Placement Prediction System")
st.write("Predict student placement using Machine Learning.")

data = pd.read_csv("student_placement.csv")

with open("placement_model.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
features = saved["feature_columns"]
target = saved["target"]
encoders = saved["encoders"]

st.subheader("Enter Student Details")

inputs = {}
for col in features:
    if col not in data.columns:
        continue
    if data[col].dtype == "object":
        value = st.selectbox(col, sorted(data[col].dropna().astype(str).unique()))
        if col in encoders:
            value = encoders[col].transform([value])[0]
        inputs[col] = value
    else:
        default = float(data[col].median())
        inputs[col] = st.number_input(col, value=default)

if st.button("Predict Placement"):
    row = pd.DataFrame([inputs])
    row = row[features]
    result = model.predict(row)[0]

    if "__target__" in encoders:
        result = encoders["__target__"].inverse_transform([result])[0]

    st.success(f"Placement Prediction: {result}")
