import streamlit as st
import requests

API_URL = "http://localhost:8000/explain"

st.set_page_config(page_title="💳 Fraud Detection AI", layout="centered")
st.title("💳 AI-Powered Fraud Detection System")
st.caption("Enter only the transaction details; model fills internal features automatically.")

time = st.number_input("Transaction Time (seconds since first tx)", value=10000, step=100)
amount = st.number_input("Transaction Amount (€)", value=100.0, step=10.0)

if st.button("🔍 Analyze Transaction"):
    with st.spinner("Predicting & generating explanation..."):
        payload = {"Time": time, "Amount": amount}
        try:
            res = requests.post(API_URL, json=payload)
            if res.status_code == 200:
                data = res.json()
                st.success(f"Prediction: {data['prediction']}")
                st.metric("Fraud Probability", f"{data['fraud_probability']*100:.2f}%")
                st.divider()
                st.subheader("🧠 LLM Explanation")
                st.write(data["explanation"])
            else:
                st.error(f"API error: {res.text}")
        except Exception as e:
            st.error(f"Connection error: {e}")
