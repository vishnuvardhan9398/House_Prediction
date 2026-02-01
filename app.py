import streamlit as st
import numpy as np
import pickle

# Load model
with open("model.pkl", "rb") as f:
    model, le = pickle.load(f)

st.title("🏠 House Price Prediction App")

st.write("Predict house prices for Chennai, Hyderabad, and Bangalore")

# User inputs
city = st.selectbox("Select City", ["Chennai", "Hyderabad", "Bangalore"])
area = st.number_input("Area (sqft)", min_value=300, max_value=3000, value=1000)
bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4])
bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4, 5])
age = st.slider("House Age (years)", 0, 30, 10)
metro_distance = st.slider("Distance from Metro (km)", 0.1, 15.0, 5.0)

# Encode city
city_encoded = le.transform([city])[0]

# Prediction
if st.button("Predict Price"):
    input_data = np.array([[city_encoded, area, bedrooms, bathrooms, age, metro_distance]])
    prediction = model.predict(input_data)[0]

    st.success(f"💰 Estimated House Price: ₹ {int(prediction):,}")
