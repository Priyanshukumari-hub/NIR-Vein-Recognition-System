import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Dense, Flatten, Dropout

DATASET = "Veins_Dataset"

X = []
y = []

subjects = sorted(os.listdir(DATASET))

for label, subject in enumerate(subjects):

    folder = os.path.join(DATASET, subject)

    for img_name in os.listdir(folder):

        path = os.path.join(folder, img_name)

        img = cv2.imread(path)

        img = cv2.resize(img, (128, 128))

        X.append(img)
        y.append(label)

X = np.array(X, dtype=np.float32) / 255.0
y = np.array(y)

print("Images:", len(X))
print("Classes:", len(subjects))

y = to_categorical(y, num_classes=60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Sequential([
    Conv2D(32, (3,3), activation='relu',
           input_shape=(128,128,3)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),

    Dense(256, activation='relu'),
    Dropout(0.5),

    Dense(60, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=16
)

# Check training accuracy
loss, acc = model.evaluate(X_train, y_train)

print("Training Accuracy:", acc * 100)

model.save("vein_model.h5")

print("Model saved successfully!")