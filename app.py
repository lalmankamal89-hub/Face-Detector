import streamlit as st
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from PIL import Image

st.set_page_config(page_title="Face Detector", page_icon="😀")
st.title("😀 Face Detector with MediaPipe")

# Download the model file if it does not exist
model_path = "blaze_face_short_range.tflite"
url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
try:
    with open(model_path, "rb"):
        pass
except FileNotFoundError:
    with st.spinner("Downloading model..."):
        urllib.request.urlretrieve(url, model_path)

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# IMAGE mode works best for uploaded files (LIVE_STREAM needs a camera feed)
options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    min_detection_confidence=0.5,
)

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Detect faces"):
        rgb = np.array(image)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with FaceDetector.create_from_options(options) as detector:
            result = detector.detect(mp_image)
        st.success(f"Detected {len(result.detections)} face(s)")
        for i, det in enumerate(result.detections):
            bbox = det.bounding_box
            st.write(f"Face {i+1}: x={bbox.origin_x}, y={bbox.origin_y}, "
                     f"w={bbox.width}, h={bbox.height}, "
                     f"confidence={det.categories[0].score:.2f}")
