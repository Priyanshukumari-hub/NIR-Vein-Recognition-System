import streamlit as st
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from PIL import Image
from datetime import datetime
import os

# ==================================================
# CONFIG
# ==================================================

IMG_SIZE = 128

st.set_page_config(
    page_title="NIR Vein Recognition System",
    page_icon="🩸",
    layout="wide"
)

# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_my_model():
    return load_model("vein_model.h5")

model = load_my_model()

# ==================================================
# SUBJECT LABELS
# ==================================================

subject_names = [
's1','s10','s11','s12','s13','s14','s15','s16','s17','s18',
's19','s2','s20','s21','s22','s23','s24','s25','s26','s27',
's28','s29','s3','s30','s31','s32','s33','s34','s35','s36',
's37','s38','s39','s4','s40','s41','s42','s43','s44','s45',
's46','s47','s48','s49','s5','s50','s51','s52','s53','s54',
's55','s56','s57','s58','s59','s6','s60','s7','s8','s9'
]

# ==================================================
# PREPROCESS
# ==================================================

def preprocess(img):

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    img = img.astype(np.float32) / 255.0

    img = np.expand_dims(img, axis=0)

    return img


# ==================================================
# PREDICTION
# ==================================================

def predict_image(img):

    processed = preprocess(img)

    prediction = model.predict(processed, verbose=0)

    class_id = np.argmax(prediction)

    confidence = float(np.max(prediction) * 100)

    subject = subject_names[class_id]

    return subject, confidence, prediction


# ==================================================
# SAVE HISTORY
# ==================================================

def save_history(subject, confidence, image_name):

    file_name = "patient_history.csv"

    record = {
        "Date": datetime.now().strftime("%Y-%m-%d"),
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Patient_ID": subject,
        "Confidence": round(confidence, 2),
        "Image": image_name
    }

    df_new = pd.DataFrame([record])

    if os.path.exists(file_name):

        df_old = pd.read_csv(file_name)

        df_final = pd.concat(
            [df_old, df_new],
            ignore_index=True
        )

    else:

        df_final = df_new

    df_final.to_csv(file_name, index=False)


# ==================================================
# HEADER
# ==================================================

st.title("🩸 NIR Vein Recognition System")

st.markdown("""
This system identifies individuals using hand-vein biometric patterns
and deep learning based recognition.""")

st.divider()

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("Navigation")
st.sidebar.markdown("---")

if "camera_index" in st.session_state:
    st.sidebar.success(
        f"🟢 Device Connected (Camera {st.session_state['camera_index']})"
    )
else:
    st.sidebar.warning("🔴 No Device Connected")

menu = st.sidebar.radio(
    "Choose Option",
    [
        "Upload Vein Image",
        "Live Camera",
        "Patient History",
        "About Project",
        "Connect Device"
    ]
)
# ==================================================
# CONNECT DEVICE
# ==================================================

if menu == "Connect Device":

    st.subheader("🔌 Connect Camera Device")

    st.write(
        "Connect a USB Webcam or Infrared/NIR Camera."
    )

    camera_index = st.selectbox(
        "Select Camera",
        [0, 1, 2, 3]
    )

    if st.button("Connect Device"):

        cap = cv2.VideoCapture(camera_index)

        if cap.isOpened():

            st.session_state["camera_index"] = camera_index

            st.success(
                f"Camera {camera_index} connected successfully!"
            )

            ret, frame = cap.read()

            if ret:

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                st.image(
                    frame,
                    caption="Camera Preview",
                    use_container_width=True
                )

            cap.release()

        else:

            st.error(
                "Unable to connect to selected camera."
            )

# ==================================================
# UPLOAD IMAGE
# ==================================================

elif menu == "Upload Vein Image":


    st.subheader("📤 Upload Vein Image")

    uploaded = st.file_uploader(
        "Select BMP/JPG/PNG Image",
        type=["bmp", "jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        image = Image.open(uploaded)

        img_np = np.array(image)

        if len(img_np.shape) == 2:
            img_np = cv2.cvtColor(
                img_np,
                cv2.COLOR_GRAY2RGB
            )

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                img_np,
                caption="Uploaded Image",
                use_container_width=True
            )

        subject, confidence, prediction = predict_image(img_np)

        save_history(
            subject,
            confidence,
            uploaded.name
        )

        with col2:

            st.success(
                f"Predicted Subject: {subject}"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            st.subheader("Top 5 Predictions")

            top5_idx = np.argsort(
                prediction[0]
            )[::-1][:5]

            for idx in top5_idx:

                st.write(
                    f"{subject_names[idx]} : "
                    f"{prediction[0][idx]*100:.2f}%"
                )

## ==================================================
# LIVE CAMERA
# ==================================================

elif menu == "Live Camera":

    st.subheader("📷 Live Camera Recognition")

    # Use selected camera from Connect Device page
    camera_index = st.session_state.get(
        "camera_index",
        0
    )

    st.info(
        f"Using Camera Index: {camera_index}"
    )

    picture = st.camera_input(
        "Capture Hand / Vein Image"
    )

    if picture:

        file_bytes = np.asarray(
            bytearray(picture.read()),
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        st.image(
            cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            ),
            caption="Captured Image",
            use_container_width=True
        )

        subject, confidence, prediction = predict_image(frame)

        save_history(
            subject,
            confidence,
            "Live Camera"
        )

        st.success(
            f"Predicted Subject: {subject}"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.subheader(
            "Top 5 Predictions"
        )

        top5_idx = np.argsort(
            prediction[0]
        )[::-1][:5]

        for idx in top5_idx:

            st.write(
                f"{subject_names[idx]} : "
                f"{prediction[0][idx] * 100:.2f}%"
            )
# ==================================================
# HISTORY
# ==================================================

elif menu == "Patient History":

    st.subheader("📋 Patient History")

    if os.path.exists(
        "patient_history.csv"
    ):

        df = pd.read_csv(
            "patient_history.csv"
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        csv = df.to_csv(
            index=False
        )

        st.download_button(
            "⬇ Download History",
            csv,
            "patient_history.csv",
            "text/csv"
        )

    else:

        st.warning(
            "No patient records found."
        )

# ==================================================
# ABOUT
# ==================================================

else:

    st.subheader("ℹ About Project")

    st.markdown("""
### NIR Vein Recognition System

This system identifies individuals using unique hand vein patterns
captured under Near Infrared (NIR) illumination.

The recognition process is performed using a Convolutional Neural Network (CNN)
trained on a hand vein biometric dataset.

---

### Features

✅ Upload Vein Image

✅ Live Camera Recognition

✅ Patient History Storage

✅ Confidence Score

✅ Top 5 Predictions

✅ Deep Learning Classification

✅ Future Infrared Camera Support

---

### Dataset Information

- Total Subjects : 60
- Total Vein Images : 600
- Image Format : BMP
- Biometric Type : Hand Vein Recognition

---

### Technology Stack

- Python
- TensorFlow / Keras
- OpenCV
- Streamlit
- NumPy
- Pandas

---

### Future Scope

- Infrared Camera Integration
- Real-Time Vein Detection
- Automatic ROI Extraction
- Attendance Management
- Hospital Patient Identification
- Secure Biometric Authentication
""")