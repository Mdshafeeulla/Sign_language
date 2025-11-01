import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import os

# --- Configuration Constants ---
IMG_SIZE = 28
MODEL_PATH = 'Model/asl_cnn_model.h5'
PREDICTION_SIZE = 200  # Size for the sub-window showing the processed hand

# The 24 continuous categories (0-23) mapped back to ASL letters (A-I, K-Y)
ASL_LABELS = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I',
    9: 'K', 10: 'L', 11: 'M', 12: 'N', 13: 'O', 14: 'P', 15: 'Q', 16: 'R',
    17: 'S', 18: 'T', 19: 'U', 20: 'V', 21: 'W', 22: 'X', 23: 'Y'
}


def load_prediction_model():
    """Loads the pre-trained Keras model."""
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found at '{MODEL_PATH}'.")
        print("Please ensure your training script was run successfully and 'asl_cnn_model.h5' exists.")
        return None
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"✅ Successfully loaded model from {MODEL_PATH}")
        return model
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return None


def preprocess_and_predict(model, hand_image_grayscale):
    """
    Preprocess hand image to match training data style (smooth grayscale, not binary).
    """

    # 1. Crop centering and padding to make square
    h, w = hand_image_grayscale.shape
    max_side = max(h, w)
    square_img = np.zeros((max_side, max_side), dtype=np.uint8)
    x_start = (max_side - w) // 2
    y_start = (max_side - h) // 2
    square_img[y_start:y_start + h, x_start:x_start + w] = hand_image_grayscale

    # 2. Resize to 28x28 (smooth interpolation)
    resized_img = cv2.resize(square_img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # 3. Enhance contrast / normalize lighting
    resized_img = cv2.equalizeHist(resized_img)

    # 4. Normalize pixel values (0.0 - 1.0)
    normalized_img = resized_img.astype('float32') / 255.0

    # 5. Add dimensions for CNN input
    input_tensor = np.expand_dims(normalized_img, axis=[0, 3])

    # 6. Predict
    predictions = model.predict(input_tensor, verbose=0)
    predicted_index = np.argmax(predictions)
    predicted_letter = ASL_LABELS.get(predicted_index, 'Unknown')
    confidence = predictions[0][predicted_index]

    return predicted_letter, confidence, normalized_img


def main():
    """Initializes camera, runs the real-time prediction loop."""

    # Load Model
    model = load_prediction_model()
    if model is None:
        return

    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )

    mp_drawing = mp.solutions.drawing_utils

    # Initialize Camera (usually 0 is default)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ ERROR: Could not open camera. Check permissions or device index.")
        return

    print("\n--- Real-Time ASL Predictor Active ---")
    print("Press 'Q' to exit.\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Ignoring empty camera frame.")
            break

        # Mirror for natural feel
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process with MediaPipe
        results = hands.process(rgb_frame)

        predicted_letter = "No Hand Detected"
        confidence_text = ""

        # Create placeholder sub-window
        hand_sub_window = np.zeros((PREDICTION_SIZE, PREDICTION_SIZE, 3), dtype=np.uint8)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                h, w, _ = frame.shape
                x_min, y_min, x_max, y_max = w, h, 0, 0

                # Find bounding box
                for lm in hand_landmarks.landmark:
                    x, y = int(lm.x * w), int(lm.y * h)
                    x_min, y_min = min(x_min, x), min(y_min, y)
                    x_max, y_max = max(x_max, x), max(y_max, y)

                # Add padding
                buffer = 30
                x_min, y_min = max(0, x_min - buffer), max(0, y_min - buffer)
                x_max, y_max = min(w, x_max + buffer), min(h, y_max + buffer)

                # Crop ROI
                hand_roi = frame[y_min:y_max, x_min:x_max]
                if hand_roi.size > 0:
                    hand_gray = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)

                    # Predict
                    predicted_letter, confidence, processed_img = preprocess_and_predict(model, hand_gray)
                    confidence_text = f"Confidence: {confidence * 100:.2f}%"

                    # Prepare display image (enlarged processed view)
                    display_img = (processed_img * 255).astype(np.uint8)
                    display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
                    hand_sub_window = cv2.resize(display_img, (PREDICTION_SIZE, PREDICTION_SIZE),
                                                 interpolation=cv2.INTER_AREA)

                    # Draw bounding box and landmarks
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # --- Display results ---
        cv2.putText(frame, f"ASL: {predicted_letter}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
        cv2.putText(frame, confidence_text, (50, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(hand_sub_window, "Processed Input (28x28)", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('ASL Predictor', frame)
        cv2.imshow('Hand Sub-Window', hand_sub_window)

        # Quit on 'Q'
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    hands.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
