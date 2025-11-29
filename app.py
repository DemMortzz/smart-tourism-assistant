import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import datetime

# -------------------------------
# LOAD MODELS
# -------------------------------
@st.cache_resource
def load_models():
    with open("holt_winters_model.pkl", "rb") as f:
        hw_model = pickle.load(f)

    with open("knn_segment_model.pkl", "rb") as f:
        knn_model = pickle.load(f)

    with open("logreg_model.pkl", "rb") as f:
        logreg_model = pickle.load(f)

    return hw_model, knn_model, logreg_model

hw_model, knn_model, logreg_model = load_models()

# -------------------------------
# APP TITLE
# -------------------------------
st.title("🧭 Smart Tourism Assistant")
st.write("Get footfall prediction, spending segment, and travel recommendations — powered by ML.")

st.markdown("---")

# -------------------------------
# SECTION 1: FOOTFALL FORECAST
# -------------------------------
st.header("📈 Footfall Forecast")

travel_date = st.date_input("Select your travel date:")
current_date = datetime.now().date()

if travel_date <= current_date:
    st.warning("Please select a future date for forecasting.")
else:
    days_ahead = (travel_date - current_date).days
    try:
        forecast = hw_model.forecast(days_ahead)
        predicted_footfall = int(forecast.iloc[-1])
        st.metric("Expected Tourist Footfall", f"{predicted_footfall:,}")
    except Exception as e:
        st.error("Error generating forecast. Ensure the model supports forecasting.")
        st.error(e)

st.markdown("---")

# -------------------------------
# SECTION 2: SPENDING SEGMENT (KNN)
# -------------------------------
st.header("💰 Tourist Spending Segment")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=90, value=30)
    trip_len = st.number_input("Trip Length (days)", min_value=1, max_value=60, value=5)
    group_size = st.number_input("Group Size", min_value=1, max_value=20, value=2)

with col2:
    hotel_star = st.selectbox("Hotel Star Rating", [1, 2, 3, 4, 5])
    avg_daily_spend = st.number_input("Estimated Avg Daily Spend (₹)", min_value=200, max_value=50000, value=2500)
    country = st.selectbox("Nationality", ["India", "USA", "UK", "Germany", "China", "France", "Japan", "Australia"])

# Convert to model input format
seg_input = pd.DataFrame({
    "age": [age],
    "trip_len": [trip_len],
    "hotel_star": [hotel_star],
    "group_size": [group_size],
    "avg_daily_spend": [avg_daily_spend],
})

# Add categorical encodings (must match your training)
seg_input_full = pd.get_dummies(seg_input, drop_first=True)

# Align columns to model
missing_cols = set(knn_model[0].feature_names_in_) - set(seg_input_full.columns)
for col in missing_cols:
    seg_input_full[col] = 0
seg_input_full = seg_input_full[knn_model[0].feature_names_in_]

if st.button("Predict Spending Segment"):
    segment_pred = knn_model.predict(seg_input_full)[0]
    st.success(f"Predicted Spending Segment: **{segment_pred}**")

st.markdown("---")

# -------------------------------
# SECTION 3: MODE & ACCOMMODATION
# -------------------------------
st.header("🚗 Travel & Stay Recommendation")

col3, col4 = st.columns(2)

with col3:
    distance = st.number_input("Travel Distance (km)", min_value=1, max_value=5000, value=500)
    budget = st.number_input("Trip Budget (₹)", min_value=500, max_value=200000, value=15000)
    season = st.selectbox("Season", ["winter", "spring", "summer", "autumn"])

with col4:
    purpose = st.selectbox("Purpose", ["leisure", "business", "family", "adventure", "pilgrimage"])
    lead_days = st.number_input("Booking Lead Time (days)", min_value=0, max_value=365, value=10)
    age2 = st.number_input("Traveller Age", min_value=18, max_value=90, value=30)

# Prepare input
rec_input = pd.DataFrame({
    "distance_km": [distance],
    "budget": [budget],
    "group_size": [group_size],   # reused from earlier
    "age": [age2],
    "lead_days": [lead_days],
    "season": [season],
    "purpose": [purpose],
})

rec_input = pd.get_dummies(rec_input, drop_first=True)

# Align columns
missing_cols_r = set(logreg_model.feature_names_in_) - set(rec_input.columns)
for col in missing_cols_r:
    rec_input[col] = 0
rec_input = rec_input[logreg_model.feature_names_in_]

if st.button("Get Travel Recommendation"):
    predictions = logreg_model.predict(rec_input)[0]

    # If you predict both in same model change mapping here
    mode_pred = predictions.split("_")[0] if "_" in predictions else predictions
    accom_pred = "3-star"  # optional placeholder if your model predicts only mode

    st.success(f"Recommended Mode: **{mode_pred}**")
    st.info(f"Suggested Accommodation: **{accom_pred}**")

st.markdown("---")

# -------------------------------
# END
# -------------------------------
st.write("Built with ❤️ using Streamlit + Machine Learning")
