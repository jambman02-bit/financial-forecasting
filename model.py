import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense

# Load the tab-separated dataset
df = pd.read_csv("financial_data.csv", sep="\t")
df.columns = df.columns.str.strip()  # Clean whitespace from column names

print("Columns:", df.columns)

# Scale the 'Close' prices
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[['Close']])

# Use smaller window since dataset is small
window_size = 2
x_train, y_train = [], []

# Prepare the training sequences
for i in range(window_size, len(scaled_data)):
    x_train.append(scaled_data[i - window_size:i, 0])
    y_train.append(scaled_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)

# Debug shape before reshape
print("x_train shape before reshape:", x_train.shape)

# Reshape input to 3D (samples, time_steps, features) for LSTM
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# Build LSTM model
model = Sequential()
model.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
model.add(LSTM(units=50))
model.add(Dense(units=1))  # Output layer

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')


# Train the model (just 5 epochs for demo)
model.fit(x_train, y_train, epochs=5, batch_size=1)
# Predict on training data
predicted = model.predict(x_train)

# Inverse transform the scaled values to original price range
predicted_prices = scaler.inverse_transform(predicted.reshape(-1, 1))
actual_prices = scaler.inverse_transform(y_train.reshape(-1, 1))

# Output as printed list
print("\nActual vs Predicted:")
for i in range(len(actual_prices)):
    print(f"Day {i+1} - Actual: {actual_prices[i][0]:.2f}, Predicted: {predicted_prices[i][0]:.2f}")

# Optional: Save to CSV
output_df = pd.DataFrame({
    'Actual': actual_prices.flatten(),
    'Predicted': predicted_prices.flatten()
})
output_df.to_csv("output_predictions.csv", index=False)
print("\nResults saved to output_predictions.csv")

# Optional: Plotting
import matplotlib.pyplot as plt

plt.plot(actual_prices, color='blue', label='Actual Price')
plt.plot(predicted_prices, color='red', label='Predicted Price')
plt.title('Actual vs Predicted Prices')
plt.xlabel('Time Step')
plt.ylabel('Price')
plt.legend()
plt.tight_layout()
plt.show()

print("Model training complete.")
