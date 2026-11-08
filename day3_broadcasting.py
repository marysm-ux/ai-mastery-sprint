import numpy as np
import time

print("--- 1. The Broadcasting Advantage ---")
# Imagine a batch of 1,000,000 images, each with 3 color channels (RGB)
image_batch = np.ones((1000000, 3), dtype=np.float32)

# We want to subtract the mean color value from every single image
mean_colors = np.array([100.0, 150.0, 200.0], dtype=np.float32)

# Bad Way: Looping (Uncommenting this would take forever)
# for i in range(len(image_batch)):
#     image_batch[i] -= mean_colors

# Good Way: NumPy Broadcasting
start = time.time()
# NumPy automatically "broadcasts" the (3,) array across the (1000000, 3) array
normalized_images = image_batch - mean_colors 
duration = time.time() - start

print(f"Broadcasting completed in: {duration:.5f} seconds")
print(f"Original shape: {image_batch.shape}, Mean shape: {mean_colors.shape}")
print(f"Output shape: {normalized_images.shape}")
print("First image after normalization:", normalized_images[0])