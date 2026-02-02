import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import time
from utils import clean_total_charges
# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="centered"
)

# ----------------------------
# Load Model (cached)
# ----------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ----------------------------
# Title & Description
# ----------------------------
st.title("📉 Customer Churn Prediction & Retention Insights")
st.write(
    "This application predicts the likelihood of customer churn based on "
    "subscription and usage details to support data-driven retention decisions."
)

st.markdown("---")

# ----------------------------
# User Inputs
# ----------------------------
st.header("🧾 Enter Customer Details")

gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Has Partner?", ["Yes", "No"])
dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
tenure = st.slider("Tenure (months)", 0, 72, 12)

phone = st.selectbox("Phone Service", ["Yes", "No"])
multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

online_sec = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)

monthly_charge = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charge = st.number_input("Total Charges", min_value=0.0, value=2000.0)

# ----------------------------
# Input DataFrame
# ----------------------------
input_df = pd.DataFrame({
    "gender": [gender],
    "SeniorCitizen": [senior],
    "Partner": [partner],
    "Dependents": [dependents],
    "tenure": [tenure],
    "PhoneService": [phone],
    "MultipleLines": [multiple],
    "InternetService": [internet],
    "OnlineSecurity": [online_sec],
    "OnlineBackup": [online_backup],
    "DeviceProtection": [device_protection],
    "TechSupport": [tech_support],
    "StreamingTV": [streaming_tv],
    "StreamingMovies": [streaming_movies],
    "Contract": [contract],
    "PaperlessBilling": [paperless],
    "PaymentMethod": [payment_method],
    "MonthlyCharges": [monthly_charge],
    "TotalCharges": [total_charge],
})

# ----------------------------
# Prediction
# ----------------------------
st.markdown("---")

if st.button("🔍 Predict Churn"):
    y_prob = model.predict_proba(input_df)[0]
    churn_prob = y_prob[1]
    prediction = model.predict(input_df)[0]

    # Animated probability bar
    st.subheader("📊 Churn Probability")
    progress_bar = st.progress(0)
    for i in range(int(churn_prob * 100) + 1):
        progress_bar.progress(i / 100)
        time.sleep(0.01)

    st.success(f"**Churn Probability: {churn_prob:.2%}**")

    # Business decision
    if prediction == 1:
        st.error("❌ High churn risk detected")
        st.warning(
            "📌 **Recommended Action:** Consider retention offers, service upgrades, "
            "or proactive customer support outreach."
        )
    else:
        st.success("✅ Low churn risk detected")
        st.info(
            "📌 **Recommended Action:** Maintain engagement through loyalty programs "
            "and consistent service quality."
        )

    # Probability visualization
    st.subheader("📈 Probability Breakdown")
    fig, ax = plt.subplots()
    ax.bar(["Stay", "Churn"], y_prob)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    st.pyplot(fig)

    st.caption(
        "Prediction uses a probability threshold of 0.5. "
        "Thresholds may be adjusted based on business strategy."
    )

# ----------------------------
# Footer
# ----------------------------
st.markdown("---")
st.caption(
    "This tool demonstrates how predictive analytics can support customer retention "
    "and product decision-making."
)
