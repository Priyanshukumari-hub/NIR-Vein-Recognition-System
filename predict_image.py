import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = 128

model = load_model("vein_model.h5")

path = input("Enter image path: ")

img = cv2.imread(path)

if img is None:
    print("Image not found!")
    exit()

display = img.copy()

img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img, verbose=0)

class_id = np.argmax(prediction)
confidence = np.max(prediction) * 100

print(f"\nPredicted Subject: s{class_id+1}")
print(f"Confidence: {confidence:.2f}%")

cv2.putText(
    display,
    f"s{class_id+1} ({confidence:.2f}%)",
    (10, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.imshow("Prediction", display)
cv2.waitKey(0)
cv2.destroyAllWindows()