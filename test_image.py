import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = 128

model = load_model("vein_model.h5")

class_names = [
    's1','s10','s11','s12','s13','s14','s15','s16','s17','s18',
    's19','s2','s20','s21','s22','s23','s24','s25','s26','s27',
    's28','s29','s3','s30','s31','s32','s33','s34','s35','s36',
    's37','s38','s39','s4','s40','s41','s42','s43','s44','s45',
    's46','s47','s48','s49','s5','s50','s51','s52','s53','s54',
    's55','s56','s57','s58','s59','s6','s60','s7','s8','s9'
]

path = input("Enter image path: ")

img = cv2.imread(path)

img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img, verbose=0)

class_id = np.argmax(prediction)
confidence = np.max(prediction) * 100

print("\nPredicted Subject:", class_names[class_id])
print("Confidence:", f"{confidence:.2f}%")