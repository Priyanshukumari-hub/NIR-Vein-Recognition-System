import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# --------------------------
# Settings
# --------------------------

IMG_SIZE = 128

class_names = [
    's1','s10','s11','s12','s13','s14','s15','s16','s17','s18',
    's19','s2','s20','s21','s22','s23','s24','s25','s26','s27',
    's28','s29','s3','s30','s31','s32','s33','s34','s35','s36',
    's37','s38','s39','s4','s40','s41','s42','s43','s44','s45',
    's46','s47','s48','s49','s5','s50','s51','s52','s53','s54',
    's55','s56','s57','s58','s59','s6','s60','s7','s8','s9'
]

model = load_model("vein_model.h5")

selected_image = None

# --------------------------
# Browse Image
# --------------------------

def browse_image():
    global selected_image

    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.bmp *.jpg *.jpeg *.png")]
    )

    if not file_path:
        return

    selected_image = file_path

    img = Image.open(file_path)
    img.thumbnail((300, 300))

    photo = ImageTk.PhotoImage(img)

    image_label.config(image=photo)
    image_label.image = photo

    result_label.config(text="Image Loaded")
    confidence_label.config(text="")

# --------------------------
# Predict
# --------------------------

def predict_image():

    if selected_image is None:
        result_label.config(text="Please select an image")
        return

    img = cv2.imread(selected_image)

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)

    class_id = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    subject = class_names[class_id]

    result_label.config(
        text=f"Predicted Subject: {subject}"
    )

    confidence_label.config(
        text=f"Confidence: {confidence:.2f}%"
    )

# --------------------------
# GUI
# --------------------------

root = tk.Tk()

root.title("Hand Vein Recognition System")

root.geometry("700x650")

title = tk.Label(
    root,
    text="Hand Vein Recognition System",
    font=("Arial", 20, "bold")
)

title.pack(pady=15)

image_label = tk.Label(root)
image_label.pack(pady=10)

browse_btn = tk.Button(
    root,
    text="Browse Image",
    font=("Arial", 12),
    command=browse_image,
    width=20
)

browse_btn.pack(pady=10)

predict_btn = tk.Button(
    root,
    text="Predict",
    font=("Arial", 12),
    command=predict_image,
    width=20
)

predict_btn.pack(pady=10)

result_label = tk.Label(
    root,
    text="No Image Selected",
    font=("Arial", 16)
)

result_label.pack(pady=20)

confidence_label = tk.Label(
    root,
    text="",
    font=("Arial", 16)
)

confidence_label.pack()

exit_btn = tk.Button(
    root,
    text="Exit",
    command=root.destroy,
    width=20
)

exit_btn.pack(pady=20)

root.mainloop()