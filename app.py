# app_streamlit.py
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
# Ensure you have a 'preprocess.py' file with the preprocess_hand_image function
from preprocess import preprocess_hand_image


# --- Load model ---
@st.cache_resource
def load_model():
    # Load the trained model
    model = tf.keras.models.load_model("Model/asl_cnn_model.keras")
    return model


model = load_model()

# --- Label mapping (same as training) ---
LABELS = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I',
    9: 'K', 10: 'L', 11: 'M', 12: 'N', 13: 'O', 14: 'P', 15: 'Q', 16: 'R',
    17: 'S', 18: 'T', 19: 'U', 20: 'V', 21: 'W', 22: 'X', 23: 'Y'
}

# --- Streamlit UI ---
st.set_page_config(page_title="ASL Gesture Predictor", page_icon="🤟", layout="centered")

st.title("🤟 American Sign Language (ASL) Word Recognition")
st.markdown("""
Upload **multiple images** of hand gestures (A–Y, excluding J & Z) to form a word.
**⚠️ Note:** To ensure correct word spelling, please **upload images in the exact order** you want the letters to appear (A then C for "AC").
""")

# Use accept_multiple_files=True
uploaded_files = st.file_uploader(
    "📤 Upload Hand Images (in word order)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:

    predicted_word = ""
    st.subheader("🖼️ Individual Letter Predictions (Processing Order)")

    # Use columns to display predictions neatly
    cols = st.columns(3)

    # The loop processes files sequentially based on the order Streamlit received them
    for i, uploaded_file in enumerate(uploaded_files):
        # --- Read and decode image ---
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # --- Preprocess image ---
        # NOTE: Make sure your preprocess.py is in the same directory
        input_tensor, preview_img = preprocess_hand_image(image)

        # --- Prediction ---
        preds = model.predict(input_tensor, verbose=0)
        label_idx = np.argmax(preds)
        confidence = preds[0][label_idx]
        label = LABELS[label_idx]

        # This concatenates the letters in the correct sequence
        predicted_word += label

        # --- Display individual results in a column ---
        with cols[i % 3]:
            st.markdown(f"**Step {i + 1}** (Received First)")

            # Replaced deprecated use_column_width with use_container_width
            # Added filename to the caption to clarify the input file
            st.image(
                image_rgb,
                caption=f"File: {uploaded_file.name} | Predicts **{label}**",
                use_container_width=True
            )

            st.success(f"Predicted Letter: **{label}**")
            st.caption(f"Confidence: {confidence * 100:.2f}%")

    # --- Display Final Word ---
    st.markdown("---")
    st.header("✨ Final Word Prediction")
    st.markdown(f"The model processed **{len(uploaded_files)}** images in sequence.")
    st.info(f"The ASL gestures spell out the word:")
    st.success(f"## **{predicted_word}**")

else:
    st.info("Please upload a sequence of hand gesture images to form a word.")