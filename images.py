import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import random

# Load the CSV
data = pd.read_csv(r"C:\Abhay Jasaiwal\Downloads\MNIST_Dataset\mnist_train.csv")

# Display 9 random images in a 3x3 grid
plt.figure(figsize=(6, 6))
indices = [0, 10, 50, 100, 500, 1000, 2000, 5000, 6000] # Total 42,000 {Put any value from 0 - 41,999}
for i, index in enumerate(indices):
    label = data.iloc[index, 0]
    pixels = data.iloc[index, 1:].values.reshape(28, 28)
    plt.subplot(3, 3, i + 1)
    plt.imshow(pixels, cmap='gray')
    plt.title(f"{label}")
    plt.axis('off')
plt.tight_layout()
plt.show()
