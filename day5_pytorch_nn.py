import torch
import torch.nn as nn
import torch.optim as optim

print("--- 1. Initializing Data & Neural Network ---")
# The pattern is y = 2x + 1. We provide the data, but NOT the formula.
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float32)
y = torch.tensor([[3.0], [5.0], [7.0], [9.0]], dtype=torch.float32)

# Build a simple 1-layer Neural Network
model = nn.Sequential(
    nn.Linear(1, 1) # 1 input feature, 1 output prediction
)

# Define the Loss Function (Mean Squared Error) and Optimizer (Stochastic Gradient Descent)
criterion = nn.MSELoss() 
optimizer = optim.SGD(model.parameters(), lr=0.02) 

print("\n--- 2. Training the Network (Backpropagation) ---")
# Train for 200 cycles (epochs)
for epoch in range(200):
    # Forward Pass: Make a prediction
    predictions = model(X)
    
    # Calculate how wrong the prediction is
    loss = criterion(predictions, y)
    
    # Backward Pass: Update the weights to be more accurate next time
    optimizer.zero_grad() # Clear old math
    loss.backward()       # Calculate the error gradients
    optimizer.step()      # Nudge the weights in the right direction

    if (epoch + 1) % 40 == 0:
        print(f"Epoch [{epoch+1}/200], Error (Loss): {loss.item():.4f}")

print("\n--- 3. Testing the AI ---")
# Ask the AI to predict 'y' when 'x' is 5.0. 
# If it learned y = 2x + 1 correctly, it should guess roughly 11.0.
test_input = torch.tensor([[5.0]], dtype=torch.float32)
predicted_output = model(test_input)

print(f"Input: 5.0 -> AI Predicted Output: {predicted_output.item():.4f} (Expected: ~11.0)")