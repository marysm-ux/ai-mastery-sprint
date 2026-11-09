import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("--- 1. Generating Market Data ---")
# Simulating 1000 past trades. 
# Feature 1: Market Volatility (0.0 to 1.0)
# Feature 2: Trade Volume (in thousands)
np.random.seed(42)
volatility = np.random.rand(1000)
volume = np.random.rand(1000) * 100

# Rule for our synthetic data: High volume + low volatility usually means a profitable trade (1). Otherwise, loss (0).
# We add some random noise so the model has to "learn" the pattern.
profitable = ((volume > 50) & (volatility < 0.5)).astype(int) 

# Load into a Pandas DataFrame
data = pd.DataFrame({'Volatility': volatility, 'Volume': volume, 'Profitable': profitable})
print(data.head())

print("\n--- 2. Training the Machine Learning Model ---")
# Split data: 80% for the model to learn, 20% to test if it actually learned
X = data[['Volatility', 'Volume']] # The features (inputs)
y = data['Profitable']             # The target (output)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train) # This is where the AI "learns" the math

print("Model training complete.")

print("\n--- 3. Evaluating the Model ---")
# Ask the model to predict outcomes on the 20% of data it has never seen
predictions = model.predict(X_test)

# Check how many it got right
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# See the math it learned
print(f"Learned Weight for Volatility: {model.coef_[0][0]:.4f}")
print(f"Learned Weight for Volume: {model.coef_[0][1]:.4f}")