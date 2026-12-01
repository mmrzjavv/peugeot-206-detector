import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

model_path = os.path.join("..", "models", "peugeot_206_model.keras")
model = load_model(model_path)

st.title("Peugeot 206 Detector")
st.write("Upload a car photo")

labels = ["other", "peugeot_206"]
img_size = 128

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_column_width=True)

    img = image.resize((img_size, img_size))
    x = np.array(img).astype("float32") / 255.0
    x = np.expand_dims(x, axis=0)

    prediction = model.predict(x, verbose=0)
    predicted_class = np.argmax(prediction[0])

    st.write("Prediction:", labels[predicted_class])
    st.write("other:", round(float(prediction[0][0] * 100), 2), "%")
    st.write("peugeot_206:", round(float(prediction[0][1] * 100), 2), "%")