import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report

print("All imports work!")


import cv2
print("OpenCV version:", cv2.__version__)

img = cv2.imread("digit.png")
if img is not None:
    cv2.imshow("Test Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Image not found or cannot be opened.")
