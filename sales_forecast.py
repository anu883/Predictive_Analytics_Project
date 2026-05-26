import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import os

# Create outputs folder if it doesn't exist
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("data/train.csv")

# Show first 5 rows
print("FIRST 5 ROWS:")
print(df.head())

# Show column names
print("\nCOLUMN NAMES:")
print(df.columns)

# Convert Order Date into datetime format
df['Order Date'] = pd.to_datetime(
    df['Order Date'],
    dayfirst=True,
    errors='coerce'
)

# Remove invalid dates
df = df.dropna(subset=['Order Date'])

# Group sales month-wise
monthly_sales = df.groupby(
    df['Order Date'].dt.to_period('M')
)['Sales'].sum()

# Convert to dataframe
monthly_sales = monthly_sales.reset_index()

# Convert date to string
monthly_sales['Order Date'] = monthly_sales['Order Date'].astype(str)

# Create month numbers
monthly_sales['Month_Number'] = range(len(monthly_sales))

# Show monthly sales
print("\nMONTHLY SALES:")
print(monthly_sales.head())

# Features and target
X = monthly_sales[['Month_Number']]
y = monthly_sales['Sales']

# Create Linear Regression model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict existing sales
y_pred = model.predict(X)

# Create future months dataframe
future_months = pd.DataFrame({
    'Month_Number': range(
        len(monthly_sales),
        len(monthly_sales) + 12
    )
})

# Predict future sales
future_predictions = model.predict(future_months)

# Print future predictions
print("\nFUTURE SALES PREDICTIONS:")
print(future_predictions)

# Calculate accuracy
mae = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)

print("\nMODEL ACCURACY:")
print("MAE:", mae)
print("R2 Score:", r2)

# Save forecast data
forecast_df = pd.DataFrame({
    'Month_Number': future_months['Month_Number'],
    'Predicted_Sales': future_predictions
})

forecast_df.to_csv(
    "outputs/future_sales_forecast.csv",
    index=False
)

print("\nForecast CSV saved successfully!")

# Create graph
plt.figure(figsize=(12, 6))

# Actual sales
plt.plot(
    monthly_sales['Month_Number'],
    y,
    marker='o',
    label='Actual Sales'
)

# Regression line
plt.plot(
    monthly_sales['Month_Number'],
    y_pred,
    label='Regression Line'
)

# Future forecast
plt.plot(
    future_months['Month_Number'],
    future_predictions,
    marker='o',
    linestyle='dashed',
    label='Future Forecast'
)

# Labels and title
plt.xlabel("Month Number")
plt.ylabel("Sales")
plt.title("Sales Forecast Prediction")

# Show legend
plt.legend()

# Grid
plt.grid(True)

# Save graph
plt.savefig(
    "outputs/sales_forecast_graph.png",
    bbox_inches='tight'
)

print("Forecast graph saved successfully!")

# Show graph
plt.show()
