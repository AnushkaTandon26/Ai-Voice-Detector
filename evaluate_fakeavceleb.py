import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# =============================
# SETTINGS
# =============================

DATASET_PATH = "audio_dataset"
MODELS_FOLDER = "models"
SAMPLE_RATE = 16000
DURATION = 3
N_MELS = 128

# =============================
# LOAD DATA (same preprocessing)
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

print("Loading evaluation dataset...")
X,y = load_data(DATASET_PATH)

# =============================
# EVALUATE ALL MODELS
# =============================

for model_file in os.listdir(MODELS_FOLDER):

    if "fakeavceleb" in model_file:

        print("\nEvaluating:",model_file)

        model_path=os.path.join(MODELS_FOLDER,model_file)

        model=tf.keras.models.load_model(model_path)

        preds=model.predict(X)

        preds=(preds>0.5).astype(int).flatten()

        acc=accuracy_score(y,preds)
        precision=precision_score(y,preds)
        recall=recall_score(y,preds)
        f1=f1_score(y,preds)

        print("Accuracy:",acc)
        print("Precision:",precision)
        print("Recall:",recall)
        print("F1 Score:",f1)
