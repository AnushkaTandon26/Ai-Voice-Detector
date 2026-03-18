import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# =============================
# GPU FORCE ENABLE
# =============================

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU ENABLED ✅")
    except RuntimeError as e:
        print(e)

# =============================
# SETTINGS
# =============================

DATASET_PATH = "audio_dataset_asvspoof"
MODELS_PATH = "models"
SAMPLE_RATE = 16000
DURATION = 3
N_MELS = 128

# =============================
# LOAD DATA
# =============================

def load_data():

    X=[]
    y=[]
    labels=["real","fake"]

    for label in labels:

        folder=os.path.join(DATASET_PATH,label)
        label_id=labels.index(label)

        for file in os.listdir(folder):

            if file.endswith(".flac"):

                path=os.path.join(folder,file)

                try:
                    audio,_=librosa.load(path,sr=SAMPLE_RATE)

                    max_length=SAMPLE_RATE*DURATION

                    if len(audio)>max_length:
                        audio=audio[:max_length]
                    else:
                        audio=np.pad(audio,(0,max_length-len(audio)))

                    mel=librosa.feature.melspectrogram(
                        y=audio,
                        sr=SAMPLE_RATE,
                        n_mels=N_MELS
                    )

                    mel_db=librosa.power_to_db(mel,ref=np.max)

                    X.append(mel_db)
                    y.append(label_id)

                except:
                    continue

    X=np.array(X)[...,np.newaxis]
    y=np.array(y)

    return X,y

print("Loading evaluation dataset...")
X,y=load_data()

# =============================
# EVALUATE ALL MODELS
# =============================

for model_file in os.listdir(MODELS_PATH):

    if "asvspoof" in model_file:

        print("\nEvaluating:",model_file)

        model=tf.keras.models.load_model(
            os.path.join(MODELS_PATH,model_file)
        )

        preds=model.predict(X)

        preds=(preds>0.5).astype(int).flatten()

        print("Accuracy:",accuracy_score(y,preds))
        print("Precision:",precision_score(y,preds))
        print("Recall:",recall_score(y,preds))
        print("F1 Score:",f1_score(y,preds))
