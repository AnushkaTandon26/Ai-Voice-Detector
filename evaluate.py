import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# =====================
# DATA PATH
# =====================

DATA_PATH = "dataset/for-original/for-original/training"

REAL_PATH = os.path.join(DATA_PATH,"real")
FAKE_PATH = os.path.join(DATA_PATH,"fake")

# =====================
# FEATURE EXTRACTION
# =====================

def extract_features(file):

    audio, sr = librosa.load(file, sr=16000)

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=128
    )

    mel_db = librosa.power_to_db(mel)

    if mel_db.shape[1] < 128:
        pad = 128 - mel_db.shape[1]
        mel_db = np.pad(mel_db,((0,0),(0,pad)))

    mel_db = mel_db[:, :128]

    return mel_db

# =====================
# LOAD DATASET
# =====================

X=[]
y=[]

print("Loading dataset for evaluation...")

for f in os.listdir(REAL_PATH):
    try:
        X.append(extract_features(os.path.join(REAL_PATH,f)))
        y.append(0)
    except:
        pass

for f in os.listdir(FAKE_PATH):
    try:
        X.append(extract_features(os.path.join(FAKE_PATH,f)))
        y.append(1)
    except:
        pass

X=np.array(X)
y=np.array(y)

X = X[...,np.newaxis]

# =====================
# EVALUATE ALL MODELS
# =====================

models_folder="models"

for model_file in os.listdir(models_folder):

    if model_file.endswith(".h5"):

        print("\nEvaluating:",model_file)

        model=tf.keras.models.load_model(
            os.path.join(models_folder,model_file)
        )

        preds=model.predict(X)

        preds=(preds>0.5).astype(int)

        acc=accuracy_score(y,preds)
        prec=precision_score(y,preds)
        rec=recall_score(y,preds)
        f1=f1_score(y,preds)

        print("Accuracy:",acc)
        print("Precision:",prec)
        print("Recall:",rec)
        print("F1 Score:",f1)
