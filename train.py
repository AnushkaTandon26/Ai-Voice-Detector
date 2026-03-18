import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

# =============================
# FORCE GPU USAGE (IMPORTANT)
# =============================

# Force TensorFlow to see GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

print("Available GPUs:", tf.config.list_physical_devices('GPU'))

gpus = tf.config.experimental.list_physical_devices('GPU')

if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU ENABLED ✅")
    except RuntimeError as e:
        print(e)
else:
    print("WARNING: GPU NOT DETECTED ❌")

# =============================
# SETTINGS
# =============================

DATASET_PATH = "audio_dataset"
SAMPLE_RATE = 16000
DURATION = 3
N_MELS = 128
BATCH_SIZE = 8
EPOCHS = 10

# =============================
# LOAD DATA
# =============================

def load_data(dataset_path):

    X = []
    y = []

    labels = ["real", "fake"]

    for label in labels:

        folder = os.path.join(dataset_path, label)
        label_id = labels.index(label)

        for file in os.listdir(folder):

            if file.endswith(".wav"):

                file_path = os.path.join(folder, file)

                try:
                    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

                    max_length = SAMPLE_RATE * DURATION

                    if len(audio) > max_length:
                        audio = audio[:max_length]
                    else:
                        audio = np.pad(audio, (0, max_length - len(audio)))

                    mel = librosa.feature.melspectrogram(
                        y=audio,
                        sr=sr,
                        n_mels=N_MELS
                    )

                    mel_db = librosa.power_to_db(mel, ref=np.max)

                    # NORMALIZATION
                    mel_db = (mel_db - np.mean(mel_db)) / (np.std(mel_db) + 1e-6)

                    X.append(mel_db)
                    y.append(label_id)

                except Exception as e:
                    print("Skipping:", file_path, e)
                    continue

    X = np.array(X)
    y = np.array(y)

    X = X[..., np.newaxis]

    return X, y

print("Loading dataset...")
X, y = load_data(DATASET_PATH)

print("Dataset loaded:", X.shape)

# =============================
# TRAIN TEST SPLIT
# =============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True,
    stratify=y
)

# =============================
# CNN MODEL
# =============================

model = models.Sequential([

    layers.Conv2D(32, (3,3), activation="relu", input_shape=X_train.shape[1:]),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =============================
# TRAIN
# =============================

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test)
)

# =============================
# SAVE MODEL
# =============================

os.makedirs("models", exist_ok=True)

model.save("models/cnn_fakeavceleb.h5")

print("Training finished and model saved.")
