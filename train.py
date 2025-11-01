import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
import os

# --- Configuration Constants ---
IMG_SIZE = 28
CHANNELS = 1  # Grayscale
NUM_CLASSES = 24  # A-Z excluding J and Z
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, CHANNELS)

# Define mapping of labels (0-23) to ASL letters
LABEL_MAPPING = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R',
    18: 'S', 19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y'
}


# --- Load Data ---
def load_real_data():
    """
    Load Sign Language MNIST dataset from ./Data folder.
    """
    print("📂 Loading Sign Language MNIST data from './Data' folder...")
    train_df = pd.read_csv("./Data/sign_mnist_train.csv")
    test_df = pd.read_csv("./Data/sign_mnist_test.csv")

    y_train = train_df['label'].values
    X_train = train_df.drop('label', axis=1).values
    y_test = test_df['label'].values
    X_test = test_df.drop('label', axis=1).values

    return X_train, y_train, X_test, y_test


# --- Preprocessing ---
def preprocess_data(X_data, y_data):
    print("\n🔧 Preprocessing data...")

    valid_labels = np.array(list(LABEL_MAPPING.keys()))
    label_to_cat = {label: i for i, label in enumerate(sorted(valid_labels))}

    # Filter invalid labels (9, 25)
    valid_indices = np.isin(y_data, valid_labels)
    X_data = X_data[valid_indices]
    y_data = y_data[valid_indices]

    print(f"✔ Valid samples: {len(y_data)}")

    # Map to 0–23 range
    y_data = np.array([label_to_cat[label] for label in y_data])

    # Reshape and normalize
    X_data = X_data.reshape(-1, IMG_SIZE, IMG_SIZE, CHANNELS).astype("float32") / 255.0

    # One-hot encode labels
    y_data = to_categorical(y_data, NUM_CLASSES)

    return X_data, y_data


# --- Build CNN Model ---
def create_cnn_model():
    print("\n🧱 Building CNN model...")
    model = Sequential([
        Input(shape=INPUT_SHAPE),

        Conv2D(32, (5, 5), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),

        Dense(NUM_CLASSES, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    return model


# --- Main ---
def main():
    X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_real_data()

    X_train, y_train = preprocess_data(X_train_raw, y_train_raw)
    X_test, y_test = preprocess_data(X_test_raw, y_test_raw)

    model = create_cnn_model()

    print("\n🚀 Training model...")
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=128,
        validation_data=(X_test, y_test),
        callbacks=[early_stopping]
    )

    print("\n✅ Evaluating model...")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # Save in modern format
    os.makedirs("Model", exist_ok=True)
    model.save("Model/asl_cnn_model.keras")
    print("💾 Model saved successfully as 'Model/asl_cnn_model.keras'")

    return model


# --- Run ---
if __name__ == "__main__":
    try:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("✅ GPU detected and configured.")
        else:
            print("⚠️ No GPU detected, running on CPU.")
    except Exception as e:
        print(f"GPU configuration failed: {e}")

    model = main()
