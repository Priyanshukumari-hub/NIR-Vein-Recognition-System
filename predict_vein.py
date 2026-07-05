import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

IMG_SIZE = 128

# Load trained model
model = load_model("vein_model.h5")

# IMPORTANT:
# Load class names exactly like training
class_names = sorted(os.listdir("Veins_Dataset"))

print("Loaded Classes:")
for i, name in enumerate(class_names):
    print(f"Class {i} --> {name}")

# Input image
img_path = input("Enter image path: ")

# Read image
img = cv2.imread(img_path)

if img is None:
    print("Image not found!")
    exit()

# Preprocess
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=0)

# Predict
prediction = model.predict(img, verbose=0)

class_id = np.argmax(prediction)

subject = class_names[class_id]

confidence = np.max(prediction) * 100

print("\nPredicted Subject:", subject)
print("Confidence: {:.2f}%".format(confidence))