import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image
import tempfile

# === Load model and scaler ===
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

CLASSES = ["cloud", "land", "water"]

# === Feature extraction function ===
def extract_features(image_array):
    image = cv2.resize(image_array, (128, 128))

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    r_mean, g_mean, b_mean = cv2.mean(image)[:3]
    r_std, g_std, b_std = np.std(image[:,:,2]), np.std(image[:,:,1]), np.std(image[:,:,0])

    h_mean, s_mean, v_mean = cv2.mean(hsv)[:3]
    h_std, s_std, v_std = np.std(hsv[:,:,0]), np.std(hsv[:,:,1]), np.std(hsv[:,:,2])

    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    return [r_mean, g_mean, b_mean, r_std, g_std, b_std,
            h_mean, s_mean, v_mean, h_std, s_std, v_std,
            lap_var]

# === Prediction function ===
def predict(image):
    features = extract_features(image)
    features_scaled = scaler.transform([features])
    pred = model.predict(features_scaled)[0]
    pred = np.clip(pred, 0, 1)
    pred = pred / np.sum(pred)
    percentages = (pred * 100).round(2)
    return dict(zip(CLASSES, percentages)), CLASSES[np.argmax(percentages)]

# === Streamlit UI ===
st.set_page_config(page_title="Satellite Image Composition Classifier", layout="centered")

st.title("🌍 Satellite Image Composition Analyzer")
st.write("Upload a satellite image, and the model will predict the composition percentages of land, water, and cloud.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Convert to OpenCV format
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
    image_cv2 = cv2.imread(tmp_file_path)

    with st.spinner("Analyzing..."):
        composition, dominant_class = predict(image_cv2)

    st.subheader("📊 Composition Percentages:")
    for label, pct in composition.items():
        st.write(f"**{label.capitalize()}**: {pct} %")

    st.subheader("🏷️ Dominant Class:")
    st.markdown(f"<h3 style='color:green'>{dominant_class.upper()}</h3>", unsafe_allow_html=True)

    st.subheader("📈 Model Performance on Test Set:")
    st.write("Mean Squared Error (MSE): ~0.02 - 0.03 (may vary based on data)")
