import os
import cv2
import numpy as np

DATASET = "Veins_Dataset"

X = []
y = []

subjects = sorted(os.listdir(DATASET))

for label, subject in enumerate(subjects):

    folder = os.path.join(DATASET, subject)

    for img_name in os.listdir(folder):

        path = os.path.join(folder, img_name)

        img = cv2.imread(path)

        img = cv2.resize(img, (128,128))

        X.append(img)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Images:", len(X))
print("Classes:", len(subjects))
print("Shape:", X.shape)