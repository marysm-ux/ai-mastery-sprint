import numpy as np
import time

print("--- 1. Memory Strides & Cache Misses ---")
# Create a massive 10,000 x 10,000 matrix
matrix = np.ones((10000, 10000), dtype=np.float32)

# Summing along rows (Cache friendly - reads contiguous memory)
start = time.time()
row_sum = matrix.sum(axis=1)
row_time = time.time() - start
print(f"Row-wise sum (Fast)   : {row_time:.4f} seconds")

# Summing along columns (Cache misses - jumps around in memory)
start = time.time()
col_sum = matrix.sum(axis=0)
col_time = time.time() - start
print(f"Column-wise sum (Slow): {col_time:.4f} seconds")

print("\n--- 2. Matrix Math: Neural Network Layer ---")
# Simulating y = Wx + b (The core equation of Deep Learning)
x = np.random.rand(3, 1)  # Input vector: 3 features
W = np.random.rand(4, 3)  # Weight matrix: 4 Neurons, 3 connections each
b = np.random.rand(4, 1)  # Bias vector: 4 biases

# The '@' operator performs matrix multiplication in NumPy
y = W @ x + b 

print(f"Input Shape: {x.shape} | Weights Shape: {W.shape} | Output Shape: {y.shape}")
print("Final Output Vector:")
print(y)