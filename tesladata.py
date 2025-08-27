import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Step 1: Load Data
data = pd.read_csv("Tesla_Stock.csv")
print(data.head())
print(data.info())
print(data.describe())

# Step 2: Convert Date column to datetime
data["Date"] = pd.to_datetime(data["Date"])

# Step 3: Plot Closing Price over Time
plt.figure(figsize=(12,6))
plt.plot(data["Date"], data["Close"], label="Tesla Closing Price", color="blue")
plt.xlabel("Date")
plt.ylabel("Closing Price (USD)")
plt.title("Tesla Stock Closing Price Over Time")
plt.legend()
plt.show()

# Step 4: Feature Engineering (Date -> numeric features)
data["Year"] = data["Date"].dt.year
data["Month"] = data["Date"].dt.month
data["Day"] = data["Date"].dt.day
data["DayOfWeek"] = data["Date"].dt.dayofweek

# Step 5: Drop unwanted columns
if "Unnamed: 0" in data.columns:
    data = data.drop(columns=["Unnamed: 0"])
data = data.drop(columns=["Date"])

# Step 6: Train-Test Split (80% train, 20% test)
train_size = int(0.8 * len(data))
train = data[:train_size]
test = data[train_size:]

# Step 7: Prepare Features (X) and Target (y)
X_train = train.drop(columns=["Close"])
y_train = train["Close"]

X_test = test.drop(columns=["Close"])
y_test = test["Close"]

# Step 8: Train Linear Regression Model (Multi-feature)
model = LinearRegression()
model.fit(X_train, y_train)

# Step 9: Predict
predictions = model.predict(X_test)

# Step 10: Print Predictions vs Actual
print("First 10 Predictions (Multi-feature):", predictions[:10])
print("First 10 Actual:", y_test[:10].values)

# --- Graph 1: Actual vs Predicted Price (Line Plot) ---
plt.figure(figsize=(10,6))
plt.plot(y_test.values, label="Actual Price", color="green")
plt.plot(predictions, label="Predicted Price (Linear Regression)", color="red")
plt.title("Tesla Stock Price Prediction (Linear Regression)")
plt.xlabel("Time (Test Data Index)")
plt.ylabel("Stock Price (USD)")
plt.legend()
plt.show()

# --- Graph 2: Scatter Plot (Actual vs Predicted) ---
plt.figure(figsize=(6,6))
plt.scatter(y_test.values, predictions, alpha=0.6, color="purple")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="green", linestyle="--")
plt.title("Actual vs Predicted Tesla Stock Price")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.show()

# Step 11: Evaluate Model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R² Score:", r2)

plt.figure(figsize=(10,6))
plt.plot(y_test[:50].values, label='Actual Price', marker='o')
plt.plot(predictions[:50], label='Predicted Price', marker='x')
plt.xlabel("Index")
plt.ylabel("Tesla Stock Price")
plt.title("Tesla Stock Price Prediction (Actual vs Predicted)")
plt.legend()
plt.show()

# ================================
# EXTRA MODEL: Polynomial Regression
# ================================
poly = PolynomialFeatures(degree=3)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)
y_pred_poly = poly_model.predict(X_test_poly)

print("Polynomial Regression R2 Score:", r2_score(y_test, y_pred_poly))
print("Polynomial Regression MSE:", mean_squared_error(y_test, y_pred_poly))

plt.figure(figsize=(10,6))
plt.plot(y_test.values[:50], label="Actual Price", color="blue")
plt.plot(y_pred_poly[:50], label="Predicted Price (Poly)", color="red")
plt.title("Tesla Stock Price Prediction (Polynomial Regression)")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()
plt.show()

# ================================
# SIMPLE MODEL FOR FUTURE PREDICTION
# ================================
# Use only day index as feature
X_index = np.arange(len(data)).reshape(-1,1)
y_close = data["Close"].values

X_train_idx, X_test_idx, y_train_idx, y_test_idx = train_test_split(X_index, y_close, test_size=0.2, shuffle=False)

simple_model = LinearRegression()
simple_model.fit(X_train_idx, y_train_idx)

# Predict next 30 days
last_index = X_index[-1][0]
future_days = np.arange(last_index+1, last_index+31).reshape(-1,1)
future_predictions = simple_model.predict(future_days)

print("Next 30 Days Predicted Prices (Simple Model):")
print(future_predictions)

# Plot
plt.figure(figsize=(10,6))
plt.plot(y_close, label="Historical Price", color="blue")
plt.plot(range(last_index+1, last_index+31), future_predictions, label="Future Predicted Price", color="orange")
plt.title("Tesla Stock Price Prediction (Next 30 Days)")
plt.xlabel("Days")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()
