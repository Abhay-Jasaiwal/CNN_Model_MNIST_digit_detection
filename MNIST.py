import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist
from sklearn.metrics import classification_report
import os
import random
import cv2
from tensorflow.keras.models import load_model

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape((-1, 28, 28, 1)).astype("float32") / 255.0
x_test = x_test.reshape((-1, 28, 28, 1)).astype("float32") / 255.0
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

print("Train shape:", x_train.shape)
print("Test shape:", x_test.shape)

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

EPOCHS = 5
history = model.fit(x_train, y_train_cat, epochs=EPOCHS, batch_size=128, validation_split=0.1, verbose=2)

os.makedirs("models", exist_ok=True)
model.save("models/mnist_cnn.h5")
print("✅ Model saved to models/mnist_cnn.h5")

test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"\n📊 Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")

plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

y_pred = np.argmax(model.predict(x_test), axis=1)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

indices = random.sample(range(len(x_test)), 9)
plt.figure(figsize=(6, 6))
for i, idx in enumerate(indices):
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_test[idx].reshape(28, 28), cmap='gray')
    plt.title(f"True: {y_test[idx]}  Pred: {y_pred[idx]}")
    plt.axis('off')
plt.tight_layout()
plt.show()

def predict_digit(image_path):
    model = load_model("models/mnist_cnn.h5")
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Could not read image. Check the file path.")
        return
    img_resized = cv2.resize(img, (28, 28))
    if np.mean(img_resized) > 127:
        img_resized = 255 - img_resized
    img_final = img_resized.astype("float32") / 255.0
    img_final = img_final.reshape(1, 28, 28, 1)
    prediction = model.predict(img_final)
    predicted_class = np.argmax(prediction)
    plt.imshow(img_resized, cmap='gray')
    plt.title(f"Predicted Digit: {predicted_class}")
    plt.axis('off')
    plt.show()
    print(f"✅ Predicted Digit: {predicted_class}")
