import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.pkl")
pipeline = joblib.load("pipeline.pkl")

FEATURES = [
    "Hour", "DayOfWeek",
    "PRB_DL_Util_percent", "PRB_UL_Util_percent",
    "Num_Active_UEs", "DL_Throughput", "UL_Throughput"
]

st.title("📡 Telecom Traffic Prediction")

hour = st.slider("Hour", 0, 23, 12)
day = st.selectbox("Day", range(7))
dl_util = st.slider("DL Util %", 0, 100, 50)
ul_util = st.slider("UL Util %", 0, 100, 30)
users = st.number_input("Users", 0, 5000, 100)
dl = st.number_input("DL Throughput", 0.0, 500.0, 50.0)
ul = st.number_input("UL Throughput", 0.0, 500.0, 20.0)

if st.button("Predict"):
    data = pd.DataFrame([{
        "Hour": hour,
        "DayOfWeek": day,
        "PRB_DL_Util_percent": dl_util,
        "PRB_UL_Util_percent": ul_util,
        "Num_Active_UEs": users,
        "DL_Throughput": dl,
        "UL_Throughput": ul
    }])[FEATURES]

    X = pipeline.transform(data)
    X = pd.DataFrame(X, columns=FEATURES)

    pred = model.predict(X)[0]

    st.success(f"Predicted Traffic: {pred:.2f} MB")