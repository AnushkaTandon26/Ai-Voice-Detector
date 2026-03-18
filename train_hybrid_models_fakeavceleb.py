import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

# =============================
# GPU ENABLE
# =============================

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

print("Available GPUs:", tf.config.list_physical_devices('GPU'))

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU ENABLED ✅")

# =============================
# SETTINGS
# =============================

DATASET_PATH="audio_dataset"
SAMPLE_RATE=16000
DURATION=3
N_MELS=128
BATCH_SIZE=8
EPOCHS=10

# =============================
# LOAD DATA
# =============================

def load_data(path):

    X,y=[],[]
    labels=["real","fake"]

    for label in labels:

        folder=os.path.join(path,label)
        label_id=labels.index(label)

        for file in os.listdir(folder):

            if file.endswith(".wav"):

                audio,_=librosa.load(os.path.join(folder,file),sr=SAMPLE_RATE)

                max_len=SAMPLE_RATE*DURATION

                if len(audio)>max_len:
                    audio=audio[:max_len]
                else:
                    audio=np.pad(audio,(0,max_len-len(audio)))

                mel=librosa.feature.melspectrogram(
                    y=audio,sr=SAMPLE_RATE,n_mels=N_MELS
                )

                mel=librosa.power_to_db(mel,ref=np.max)
                mel=(mel-np.mean(mel))/(np.std(mel)+1e-6)

                X.append(mel)
                y.append(label_id)

    X=np.array(X)[...,np.newaxis]
    y=np.array(y)

    return X,y

print("Loading dataset...")
X,y=load_data(DATASET_PATH)

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,stratify=y,random_state=42
)

input_shape=X_train.shape[1:]

os.makedirs("models",exist_ok=True)

# =============================
# TRAIN FUNCTION
# =============================

def train_model(model,name):

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    print("\nTraining:",name)

    model.fit(
        X_train,y_train,
        validation_data=(X_test,y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )

    model.save(f"models/{name}_fakeavceleb.h5")

# =============================
# 1️⃣ CNN + LSTM
# =============================

inputs=layers.Input(shape=input_shape)
x=layers.Conv2D(32,(3,3),activation='relu')(inputs)
x=layers.MaxPooling2D()(x)
x=layers.Reshape((-1,x.shape[-1]))(x)
x=layers.LSTM(64)(x)
outputs=layers.Dense(1,activation='sigmoid')(x)

cnn_lstm=models.Model(inputs,outputs)
train_model(cnn_lstm,"cnn_lstm")

# =============================
# 2️⃣ CNN + Transformer
# =============================

inputs=layers.Input(shape=input_shape)
x=layers.Conv2D(32,(3,3),activation='relu')(inputs)
x=layers.MaxPooling2D()(x)
x=layers.Reshape((-1,x.shape[-1]))(x)

attn=layers.MultiHeadAttention(num_heads=2,key_dim=32)(x,x)
x=layers.Add()([x,attn])
x=layers.GlobalAveragePooling1D()(x)

outputs=layers.Dense(1,activation='sigmoid')(x)

cnn_transformer=models.Model(inputs,outputs)
train_model(cnn_transformer,"cnn_transformer")

# =============================
# 3️⃣ CNN + BiLSTM + Transformer
# =============================

inputs=layers.Input(shape=input_shape)
x=layers.Conv2D(32,(3,3),activation='relu')(inputs)
x=layers.MaxPooling2D()(x)
x=layers.Reshape((-1,x.shape[-1]))(x)

x=layers.Bidirectional(layers.LSTM(32,return_sequences=True))(x)

attn=layers.MultiHeadAttention(num_heads=2,key_dim=32)(x,x)
x=layers.Add()([x,attn])
x=layers.GlobalAveragePooling1D()(x)

outputs=layers.Dense(1,activation='sigmoid')(x)

cnn_bilstm_transformer=models.Model(inputs,outputs)
train_model(cnn_bilstm_transformer,"cnn_bilstm_transformer")

# =============================
# 4️⃣ CNN + Conformer (Simplified)
# =============================

inputs=layers.Input(shape=input_shape)
x=layers.Conv2D(32,(3,3),activation='relu')(inputs)
x=layers.MaxPooling2D()(x)
x=layers.Reshape((-1,x.shape[-1]))(x)

conv=layers.Conv1D(64,3,padding='same',activation='relu')(x)
attn=layers.MultiHeadAttention(num_heads=2,key_dim=32)(conv,conv)

x=layers.Add()([conv,attn])
x=layers.GlobalAveragePooling1D()(x)

outputs=layers.Dense(1,activation='sigmoid')(x)

cnn_conformer=models.Model(inputs,outputs)
train_model(cnn_conformer,"cnn_conformer")

print("\nALL HYBRID MODELS TRAINED ")
