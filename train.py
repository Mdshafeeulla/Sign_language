import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import os

# --- Configuration Constants ---
IMG_SIZE = 28
CHANNELS = 1  # Grayscale
NUM_CLASSES = 24  # A-Z excluding J and Z
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, CHANNELS)

# Define the mapping of labels (0-23) to ASL letters (A-I, K-Y)
# J (9) and Z (25) are excluded from the dataset
LABEL_MAPPING = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R',
    18: 'S', 19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y'
}


def load_real_data(train_csv_path, test_csv_path):
    """
    Loads and separates the labels and pixel data from the Sign Language MNIST CSV files.

    INSTRUCTIONS:
    1. Place your 'sign_mnist_train.csv' and 'sign_mnist_test.csv' in the same directory as this script.
    2. Uncomment the three lines below and comment out the call to 'generate_mock_data'
       in the main execution block at the bottom.

    :param train_csv_path: Path to the training CSV file.
    :param test_csv_path: Path to the testing CSV file.
    :return: X_train, y_train, X_test, y_test (numpy arrays).
    """
    try:
        print("Loading data from Data folder")
        train_df = pd.read_csv("./Data/sign_mnist_train.csv")
        test_df = pd.read_csv("./Data/sign_mnist_test.csv")

        # Separate labels (first column) and pixel data
        y_train = train_df['label'].values
        X_train = train_df.drop('label', axis=1).values

        y_test = test_df['label'].values
        X_test = test_df.drop('label', axis=1).values

        return X_train, y_train, X_test, y_test

    except FileNotFoundError as e:
        print(f"ERROR: File not found: {e.filename}. Please check the file path.")
        print("Using mock data instead. Please update the paths or ensure files exist to use real data.")
        return generate_mock_data()
    except Exception as e:
        print(f"An error occurred during file loading: {e}")
        return generate_mock_data()


# def generate_mock_data(n_train=27455, n_test=7172):
#     """
#     Generates mock data with the correct shape for demonstration.
#     This function should be replaced by 'load_real_data' when you have the CSV files.
#     """
#     print("--- Generating mock data for demonstration purposes ---")
#     print("Shape (Total Samples, Pixels):")
#     # Generate pixel data (784 columns, random values 0-255)
#     X_train = np.random.randint(0, 256, size=(n_train, IMG_SIZE * IMG_SIZE), dtype=np.uint8)
#     X_test = np.random.randint(0, 256, size=(n_test, IMG_SIZE * IMG_SIZE), dtype=np.uint8)
#
#     # Generate labels (random values from the 24 classes 0-23, simulating the ASL indices)
#     # Note: In the real dataset, the labels are 0-25 excluding 9 (J) and 25 (Z).
#     # Here we simplify to 0-23 for mock data. The preprocessing step will handle the full range.
#     mock_labels = np.array(list(LABEL_MAPPING.keys()))
#
#     y_train = np.random.choice(mock_labels, size=n_train)
#     y_test = np.random.choice(mock_labels, size=n_test)
#
#     print(f"  Training Data: {X_train.shape}, Labels: {y_train.shape}")
#     print(f"  Testing Data: {X_test.shape}, Labels: {y_test.shape}")
#
#     return X_train, y_train, X_test, y_test
#
#
# def preprocess_data(X_data, y_data):
#     """
#     Reshapes, normalizes, and one-hot encodes the data.
#     """
#     print("\n--- Preprocessing Data ---")
#
#     # --- 1. Map Labels and Filter Out Excluded Classes (J and Z) ---
#     # The labels in the CSV are 0-25, but 9 (J) and 25 (Z) are empty.
#     # We must map the remaining 24 labels (0-8, 10-24) to a continuous range (0-23).
#
#     # Filter out labels 9 (J) and 25 (Z) if they were present (important for real data)
#     # For mock data, we already ensure only valid labels are used.
#     valid_labels = np.array(list(LABEL_MAPPING.keys()))
#
#     # Create the label mapping for one-hot encoding
#     # {0: 0, 1: 1, ..., 8: 8, 10: 9, 11: 10, ..., 24: 23}
#     label_to_cat = {label: i for i, label in enumerate(sorted(valid_labels))}
#
#     # Find indices where labels are valid
#     valid_indices = np.isin(y_data, valid_labels)
#     X_data_filtered = X_data[valid_indices]
#     y_data_filtered = y_data[valid_indices]
#
#     print(f"Original samples: {len(y_data)}. Valid samples: {len(y_data_filtered)}")
#
#     # Map raw labels (0-24 excluding 9, 25) to continuous categories (0-23)
#     y_categories = np.array([label_to_cat[label] for label in y_data_filtered])
#
#     # --- 2. Reshape Image Data ---
#     # Reshape from (N, 784) to (N, 28, 28, 1) - required for Conv2D layer
#     X_images = X_data_filtered.reshape(-1, IMG_SIZE, IMG_SIZE, CHANNELS)
#     print(f"Reshaped image data to: {X_images.shape}")
#
#     # --- 3. Normalization ---
#     # Scale pixel values from 0-255 to 0.0-1.0
#     X_images = X_images.astype('float32') / 255.0
#     print("Normalized pixel values (0-1).")
#
#     # --- 4. One-Hot Encoding ---
#     # Convert labels from class integers (0-23) to binary vectors (e.g., 5 -> [0,0,0,0,0,1,0...])
#     y_one_hot = to_categorical(y_categories, num_classes=NUM_CLASSES)
#     print(f"Labels one-hot encoded to: {y_one_hot.shape}")
#
#     return X_images, y_one_hot
#
#
# def create_cnn_model():
#     """
#     Defines the Convolutional Neural Network (CNN) architecture.
#     A common and effective architecture for MNIST-style tasks.
#     """
#     print("\n--- Building CNN Model ---")
#     model = Sequential([
#         # First Conv Layer: 32 filters, 5x5 kernel, ReLU activation
#         Conv2D(32, (5, 5), activation='relu', input_shape=INPUT_SHAPE, padding='same'),
#         MaxPooling2D((2, 2)),
#         Dropout(0.25),
#
#         # Second Conv Layer: 64 filters, 3x3 kernel
#         Conv2D(64, (3, 3), activation='relu', padding='same'),
#         MaxPooling2D((2, 2)),
#         Dropout(0.25),
#
#         # Third Conv Layer: 128 filters, 3x3 kernel
#         Conv2D(128, (3, 3), activation='relu', padding='same'),
#         MaxPooling2D((2, 2)),
#         Dropout(0.25),
#
#         # Flatten the 3D output to 1D vector for the Dense layers
#         Flatten(),
#
#         # Dense Layer 1
#         Dense(512, activation='relu'),
#         Dropout(0.5),
#
#         # Output Layer: 24 classes, using softmax for classification probability
#         Dense(NUM_CLASSES, activation='softmax')
#     ])
#
#     # Compile the model
#     model.compile(
#         optimizer='adam',
#         loss='categorical_crossentropy',
#         metrics=['accuracy']
#     )
#
#     model.summary()
#     return model
#
#
# def main():
#     """
#     Main function to run the data loading, preprocessing, model training, and evaluation.
#     """
#     # --- 1. Load Data ---
#     # IMPORTANT: Use the line below to load your real CSV files
#     # X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_real_data('sign_mnist_train.csv', 'sign_mnist_test.csv')
#
#     # Using mock data for immediate execution. REPLACE THIS LINE LATER.
#     X_train_raw, y_train_raw, X_test_raw, y_test_raw = generate_mock_data()
#
#     # --- 2. Preprocess Data ---
#     X_train, y_train = preprocess_data(X_train_raw, y_train_raw)
#     X_test, y_test = preprocess_data(X_test_raw, y_test_raw)
#
#     # --- 3. Create Model ---
#     model = create_cnn_model()
#
#     # --- 4. Train Model ---
#     print("\n--- Training Model (This will take a few minutes for real data) ---")
#
#     # Set up a simple early stopping callback to prevent overfitting
#     early_stopping = tf.keras.callbacks.EarlyStopping(
#         monitor='val_loss',
#         patience=5,
#         restore_best_weights=True
#     )
#
#     history = model.fit(
#         X_train, y_train,
#         epochs=5,  # Start with a small number of epochs; increase to 20-50 for real training
#         batch_size=128,
#         validation_data=(X_test, y_test),
#         callbacks=[early_stopping]
#     )
#
#     # --- 5. Evaluate Model ---
#     print("\n--- Evaluating Model ---")
#     loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
#     print(f"Test Loss: {loss:.4f}")
#     print(f"Test Accuracy: {accuracy * 100:.2f}%")
#
#     # --- 6. Save Model ---
#     model_filename = 'asl_cnn_model.h5'
#     model.save(model_filename)
#     print(f"\nModel saved successfully as '{model_filename}'")
#
#
# if __name__ == '__main__':
#     # Ensure TensorFlow uses necessary resources (helpful on some systems)
#     try:
#         gpus = tf.config.experimental.list_physical_devices('GPU')
#         if gpus:
#             for gpu in gpus:
#                 tf.config.experimental.set_memory_growth(gpu, True)
#     except Exception as e:
#         print(f"Could not configure GPU: {e}")
#
#     main()
