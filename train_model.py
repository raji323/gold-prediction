import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import matplotlib.pyplot as plt
import os

# Load dataset
data_path = 'data/gold_price_data.csv'
df = pd.read_csv(data_path)

# Display first few rows to confirm
print("Data Loaded Successfully!")
print(df.head())


# Preprocessing
df = df[['Date', 'GLD']]  # Gold price column
df = df.rename(columns={'GLD':'Close'})  # Rename to 'Close' for code compatibility
df['Date'] = pd.to_datetime(df['Date'])
df['Timestamp'] = df['Date'].map(pd.Timestamp.toordinal)


X = df[['Timestamp']]
y = df['Close']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize models
lr_model = LinearRegression()
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

# Train models
lr_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# Predictions
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# Accuracy
print("\nModel Performance:")
print(f"Linear Regression R² Score: {r2_score(y_test, lr_pred):.4f}")
print(f"Random Forest R² Score: {r2_score(y_test, rf_pred):.4f}")

# Save models
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(lr_model, 'models/linear_regression.pkl')
joblib.dump(rf_model, 'models/random_forest.pkl')

print("\n✅ Models Saved Successfully in 'models/' folder")
