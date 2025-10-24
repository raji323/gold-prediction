import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# --- Configuration ---
# Setting the page config to always use the wide layout
st.set_page_config(layout="wide")

# Load Models
# NOTE: Ensure these files exist in your 'models' directory:
# 'models/linear_regression.pkl' and 'models/random_forest.pkl'
try:
    lr_model = joblib.load('models/linear_regression.pkl')
    rf_model = joblib.load('models/random_forest.pkl')
except FileNotFoundError:
    st.error("Error: Model files not found. Please ensure 'models/linear_regression.pkl' and 'models/random_forest.pkl' exist.")
    st.stop()

# Load Dataset
data_path = 'data/gold_price_data.csv'
try:
    df = pd.read_csv(data_path)
    # Renaming column for consistency and selecting required columns
    df = df.rename(columns={'GLD':'Close'})
    df = df[['Date', 'Close']]
    df['Date'] = pd.to_datetime(df['Date'])
    df['Timestamp'] = df['Date'].map(pd.Timestamp.toordinal)
except FileNotFoundError:
    st.error("Error: Data file not found. Please ensure 'data/gold_price_data.csv' exists.")
    st.stop()
except KeyError:
    st.error("Error: The 'GLD' column was not found in the dataset. Please check your CSV file structure.")
    st.stop()
    

# --- Streamlit UI ---
st.title("💰 Gold Price Prediction System (ML Powered)")
st.write("Select a model and number of days to predict future gold prices:")

# Model selection
model_choice = st.selectbox(
    "Choose your prediction model:", 
    ("Linear Regression", "Random Forest")
)

# Days input
days = st.number_input(
    "Enter number of future days to predict:", 
    min_value=1, 
    max_value=365, 
    value=10
)

# Predict Button - Added 'key' to resolve StreamlitDuplicateElementId error
if st.button("Predict", key="predict_button"):
    
    # 1. Prepare Historical Test Data
    # Use the last 90 days of the dataset as the historical test set for plotting model fit
    TEST_SIZE = 90 
    
    # Check if data is long enough for the test size
    if len(df) < TEST_SIZE:
        st.warning(f"Data is too short (only {len(df)} days) to show model fit over {TEST_SIZE} days.")
        historical_test_df = df.copy()
    else:
        # Use .copy() to ensure we are working with a separate DataFrame
        historical_test_df = df.iloc[-TEST_SIZE:].copy() 
    
    # Select Model
    if model_choice == "Linear Regression":
        model = lr_model
    else:
        model = rf_model

    # 2. Generate Historical Predictions (to show Actual vs. Predicted performance)
    historical_timestamps = historical_test_df['Timestamp'].values.reshape(-1, 1)
    historical_predictions = model.predict(historical_timestamps)
    
    # 3. Generate Future Forecast (the new prediction)
    last_date = df['Date'].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, days + 1)]
    future_timestamps = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)
    future_predictions = model.predict(future_timestamps)

    # 4. Plotting
    st.subheader(f"📊 Gold Price Prediction Chart ({model_choice})")
    plt.style.use('dark_background') # Use dark background for better visualization in dark theme
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot Actual Prices (full history)
    ax.plot(df['Date'], df['Close'], label="Historical Actual Prices", color='#5DADE2', linewidth=2)
    
    # Plot Historical Predicted Prices (showing model performance on test data)
    ax.plot(historical_test_df['Date'], historical_predictions, 
            label="Model Fit on Test Data", linestyle='dotted', color='#F7DC6F', linewidth=2)

    # Prepare data for continuous Forecast line (starting from the last actual point)
    # FIX: Use .values[-1] to get the underlying NumPy datetime object, 
    # then convert it to a standard Python datetime object, which is required
    # for clean concatenation with the 'future_dates' list.
    last_actual_date = historical_test_df['Date'].values[-1].astype('M8[ms]').astype(object).date()
    
    # We need to manually convert the Pandas Timestamp to a Python datetime object
    # The .date() call gets the standard datetime.date, which is compatible
    # Concatenate the last actual date with the list of future dates.
    forecast_dates = np.concatenate([[last_actual_date], future_dates])
    forecast_prices = np.concatenate([historical_test_df['Close'].iloc[-1:], future_predictions])
    
    # Plot Future Predictions (the actual forecast)
    ax.plot(forecast_dates, forecast_prices, 
            label="Future Forecast", linestyle='dashed', color='#EB984E', linewidth=3)
    
    ax.set_title("Gold Price Prediction", fontsize=16)
    ax.set_xlabel("Date")
    ax.set_ylabel("Gold Price")
    ax.legend(loc='upper left')
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    
    st.pyplot(fig)

    # Display Future Predictions Table
    st.subheader(f"🗓️ Future Price Forecast for Next {days} Days")
    result_df = pd.DataFrame({
        "Date": future_dates, 
        "Predicted Price ($)": [f"{p:,.2f}" for p in future_predictions]
    })
    # Display the DataFrame cleanly in Streamlit
    st.dataframe(result_df, use_container_width=True)
