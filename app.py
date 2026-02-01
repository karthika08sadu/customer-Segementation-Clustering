import streamlit as st
import numpy as np
import joblib

# Page Configuration

st.set_page_config(page_title="Customer Segmentation System", layout="centered")


# Load Trained Scaler & Model

scaler = joblib.load("scaler.pkl")   
kmeans = joblib.load("kmeans.pkl")   


# App Title

st.title("🚀 Customer Segmentation System")
st.caption("Predict customer segment using trained K-Means model")
st.divider()


st.subheader("📥 Customer Details")

# input details
age = st.number_input("Age", 18, 100, 30)
family_size = st.selectbox("Family Size", [1, 2, 3, 4, 5, 6])
income = st.number_input("Annual Income", min_value=0, value=50000)
cx_loyalty = st.slider("Customer Loyalty Score", 0, 100, 50)
numdealspurchases = st.slider("Deals Purchases Count", 0, 50, 5)
total_amnt = st.number_input("Total Amount Spent", min_value=0.0, value=1000.0)
total_purchases = st.slider("Total Purchases", 0, 100, 10)
accepted_any_offer = st.selectbox("Accepted Any Offer?", [0, 1])

st.divider()


# Prediction

if st.button("🔍 Predict Segment"):
    # 1) Scale 
    numeric_features = np.array([[
        age,
        family_size,
        income,
        cx_loyalty,
        numdealspurchases,
        total_amnt,
        total_purchases
    ]])

    numeric_scaled = scaler.transform(numeric_features)

    # 2) Append accepted_any_offer 
    final_input = np.concatenate(
        [numeric_scaled, np.array([[accepted_any_offer]])],
        axis=1
    )

    # 3) Predict cluster
    cluster = kmeans.predict(final_input)[0]

    segment_labels = {
        0: "💎 High-Value Loyal Customers",
        1: "👨‍👩‍👧 Medium-Value Customers",
        2: "🛍️ Price-Sensitive Customers"
    }

    st.success(
        f"🎯 Customer belongs to **Segment {cluster} — {segment_labels.get(cluster)}**"
    )
