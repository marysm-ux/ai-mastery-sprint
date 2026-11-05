import numpy as np
import time
import random

SIZE = 5000000

print(f"Generating random data ({SIZE} elements)...")

# Generate standard Python lists
list_a = [random.random() for _ in range(SIZE)]
list_b = [random.random() for _ in range(SIZE)]

# Convert to NumPy C-contiguous arrays
array_a = np.array(list_a)
array_b = np.array(list_b)

print("\n--- Starting Benchmark ---")

# 1. Pure Python Calculation
start_time = time.time()
python_dot = sum(a * b for a, b in zip(list_a, list_b))
python_duration = time.time() - start_time
print(f"Pure Python For-Loop : {python_duration:.4f} seconds")

# 2. NumPy Vectorized Calculation
start_time = time.time()
numpy_dot = np.dot(array_a, array_b)
numpy_duration = time.time() - start_time
print(f"NumPy Vectorization  : {numpy_duration:.4f} seconds")

# 3. Results
speedup = python_duration / numpy_duration
print(f"\nResult: NumPy is {speedup:.1f}x faster!")