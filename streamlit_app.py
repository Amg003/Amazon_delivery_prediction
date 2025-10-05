import streamlit as st
import pandas as pd
import numpy as np
import joblib 
from datetime import datetime, date, time
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "best_pipeline_RandomForest.joblib" 

st.set_page_config(page_title="Amazon Delivery Time Prediction", layout="centered")

st.title("Amazon Delivery Time Prediction")
st.write("Enter order details — model returns predicted delivery time (hours and minutes).")

@st.cache_resource  # caches the loaded model
def load_model(path):
    try:
        m = joblib.load(path)
        return m
    except Exception as e:
        st.error(f"Could not load model from {path}: {e}")
        return None

pipe = load_model(MODEL_PATH)
if pipe is None:
    st.stop()

# helper: haversine distance
def haversine_np_scalar(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    R = 6371.0
    return R * c


st.sidebar.header("Pre-filled delivery example — update details as per your case:")

with st.form("input_form"):
    st.subheader("Pickup & Drop Location")
    col1, col2 = st.columns(2)
    with col1:
        store_lat = st.number_input("Store latitude", value=22.5726, format="%.6f")
        store_lon = st.number_input("Store longitude", value=88.3639, format="%.6f")
    with col2:
        drop_lat = st.number_input("Drop latitude", value=22.5736, format="%.6f")
        drop_lon = st.number_input("Drop longitude", value=88.3649, format="%.6f")

    st.subheader("Order / Pickup Time")
    order_date = st.date_input("Order date", value=date.today())
    order_time = st.time_input("Order time", value=time(hour=12, minute=0))
    pickup_time = st.time_input("Pickup time", value=time(hour=12, minute=10))

    st.subheader("Agent & Context")
    agent_age = st.number_input("Agent age", min_value=16, max_value=80, value=30)
    agent_rating = st.number_input("Agent rating (0-5)", min_value=0.0, max_value=5.0, value=4.5, step=0.1)

    weather = st.text_input("Weather (e.g., Clear, Rainy)", value="Clear")
    traffic = st.text_input("Traffic (e.g., Low, Medium, High)", value="Medium")
    vehicle = st.text_input("Vehicle (e.g., Bike, Car, Van)", value="Bike")
    area = st.text_input("Area (e.g., Urban, Suburban)", value="Urban")
    category = st.text_input("Category (e.g., Grocery, Electronics)", value="Grocery")

    submit = st.form_submit_button("Predict delivery time")

if submit:
    # compute derived features
    distance_km = haversine_np_scalar(store_lat, store_lon, drop_lat, drop_lon)

    order_dt = datetime.combine(order_date, order_time)
    pickup_dt = datetime.combine(order_date, pickup_time)
    if pickup_dt < order_dt:
        # assume pickup next day
        pickup_dt = pickup_dt + pd.Timedelta(days=1)

    order_to_pickup_min = (pickup_dt - order_dt).total_seconds() / 60.0
    order_hour = order_dt.hour
    order_dayofweek = order_dt.weekday()
    order_month = order_dt.month
    is_weekend = 1 if order_dayofweek in [5,6] else 0

    X_user = pd.DataFrame([{
        'distance_km': distance_km,
        'Agent_Age': agent_age,
        'Agent_Rating': agent_rating,
        'order_to_pickup_min': order_to_pickup_min,
        'order_hour': order_hour,
        'order_dayofweek': order_dayofweek,
        'order_month': order_month,
        'is_weekend': is_weekend,
        'Weather': weather,
        'Traffic': traffic,
        'Vehicle': vehicle,
        'Area': area,
        'Category': category
    }])

    try:
        pred_hours = float(pipe.predict(X_user)[0])
        pred_minutes = int(round(pred_hours * 60))
        hours_part = pred_minutes // 60
        mins_part = pred_minutes % 60
        st.success(f"Predicted delivery time: {pred_hours:.2f} hours ({hours_part} h {mins_part} min — {pred_minutes} minutes total)")
        st.write("Model used:", MODEL_PATH.name)
    except Exception as e:
        st.error(f"Prediction error: {e}")