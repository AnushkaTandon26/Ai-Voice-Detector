import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

# ==================================================
# FORCE GPU ENABLE
# ==================================================

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

gpus = tf.config.list_physical_devices('GPU')

if not gpus:
    raise RuntimeError(" GPU NOT DETECTED — STOPPING")

print("GPU DETECTED:", gpus)

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("✅ GPU FORCE ENABLED")

# ==================================================
# SETTINGS
# ==================================================

DATASET_PATH = "audio_dataset_asvspoof"

SAMPLE_RATE = 16000
DURATION = 3
N_MELS = 128
BATCH_SIZE = 8
EPOCHS = 10

# ==================================================
# LOAD DATA
# ==================================================

def load_data(dataset_path):

    X=[]
    y=[]

    labels=["real","fake"]

    for label in labels:

        folder=os.path.join(dataset_path,label)
        label_id=labels.index(label)

        for file in os.listdir(folder):

            if file.endswith(".flac"):

                path=os.path.join(folder,file)

                audio,_=librosa.load(path,sr=SAMPLE_RATE)

                max_len=SAMPLE_RATE*DURATION

                if len(audio)>max_len:
                    audio=audio[:max_len]
                else:
                    audio=np.pad(audio,(0,max_len-len(audio)))

                mel=librosa.feature.melspectrogram(
                    y=audio,
                    sr=SAMPLE_RATE,
                    n_mels=N_MELS
                )

                mel=librosa.power_to_db(mel,ref=np.max)

                X.append(mel)
                y.append(label_id)

    X=np.array(X)[...,np.newaxis]
    y=np.array(y)

    return X,y

print("Loading ASVspoof dataset...")
X,y=load_data(DATASET_PATH)

print("Dataset shape:",X.shape)

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,stratify=y,random_state=42
)

input_shape=X_train.shape[1:]

os.makedirs("models",exist_ok=True)

# ==================================================
# TRAIN FUNCTION
# ==================================================

def train_model(model,name):

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    print("\n## Training:",name)

    model.fit(
        X_train,
        y_train,
        validation_data=(X_test,y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )

    model.save(f"models/{name}_asvspoof.h5")

# ==================================================
# 1️⃣ CNN + LSTM
# ==================================================

inp=layers.Input(shape=input_shape)
x=layers.Conv2D(32,(3,3),activation="relu")(inp)
x=layers.MaxPooling2D()(x)
x=layers.Reshape((-1,x.shape[-1]))(x)
x=layers.LSTM(64)(x)
out=layers.Dense(1,activation="sigmoid")(x)

train_model(models.Model(inp,out),"cnn_lstm")

# ==================================================
# 2️⃣ CNN + Transformer
# ==================================================

inp=layers.Input(shape=input_shape)
x=layers.Conv2D(32,(3,3),activation="relu")(inp)
x=layers.MaxPooling2D()(x)
x=layers.Reshape((-1,x.shape[-1]))(x)

attn=layers.MultiHeadAttention(num_heads=2,key_dim=32)(x,x)
x=layers.Add()([x,attn])
x=layers.GlobalAveragePooling1D()(x)
out=layers.Dense(1,activation="sigmoid")(x)

train_model(models.Model(inp,out),"cnn_transformer")

# ==================================================
# 3️⃣ CNN + BiLSTM + Transformer
# ==================================================

inp=layers.Input(shape=input_shape)
x=layers.Conv2D(32,(3,3),activation="relu")(inp)
x=layers.MaxPooling2D()(x)
x=layers.Reshape((-1,x.shape[-1]))(x)

x=layers.Bidirectional(layers.LSTM(32,return_sequences=True))(x)

attn=layers.MultiHeadAttention(num_heads=2,key_dim=32)(x,x)
x=layers.Add()([x,attn])
x=layers.GlobalAveragePooling1D()(x)
out=layers.Dense(1,activation="sigmoid")(x)

train_model(models.Model(inp,out),"cnn_bilstm_transformer")

# ==================================================
# 4️⃣ CNN + Conformer
# ==================================================

inp=layers.Input(shape=input_shape)
x=layers.Conv2D(32,(3,3),activation="relu")(inp)
x=layers.MaxPooling2D()(x)
x=layers.Reshape((-1,x.shape[-1]))(x)

conv=layers.Conv1D(64,3,padding="same",activation="relu")(x)
attn=layers.MultiHeadAttention(num_heads=2,key_dim=32)(conv,conv)
x=layers.Add()([conv,attn])
x=layers.GlobalAveragePooling1D()(x)
out=layers.Dense(1,activation="sigmoid")(x)

train_model(models.Model(inp,out),"cnn_conformer")

print("\nALL ASVSPOOF MODELS TRAINED SUCCESSFULLY !!!!!!!!!!!!!!!")
