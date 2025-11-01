import cv2
import numpy as np

IMG_SIZE = 28

def preprocess_hand_image(hand_image):
    """Match webcam hand image style to Sign Language MNIST images."""

    gray = cv2.cvtColor(hand_image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    h, w = gray.shape
    size = max(h, w)
    square = np.zeros((size, size), dtype=np.uint8)
    x_offset = (size - w) // 2
    y_offset = (size - h) // 2
    square[y_offset:y_offset+h, x_offset:x_offset+w] = gray

    resized = cv2.resize(square, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0
    normalized = np.expand_dims(normalized, axis=(0, 3))  # shape (1,28,28,1)
    return normalized, resized
