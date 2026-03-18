import os
import shutil

# =============================
# PATHS (matching your structure)
# =============================

protocol_file = "PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
audio_folder = "PA/PA/ASVspoof2019_PA_train/flac"

real_folder = "audio_dataset_asvspoof/real"
fake_folder = "audio_dataset_asvspoof/fake"

# =============================
# CREATE OUTPUT FOLDERS
# =============================

os.makedirs(real_folder, exist_ok=True)
os.makedirs(fake_folder, exist_ok=True)

# =============================
# COPY FILES BASED ON LABEL
# =============================

with open(protocol_file) as f:

    for line in f:

        parts = line.strip().split()

        file_id = parts[1]
        label = parts[-1]

        src = os.path.join(audio_folder, file_id + ".flac")

        if label == "bonafide":
            dst = os.path.join(real_folder, file_id + ".flac")
        else:
            dst = os.path.join(fake_folder, file_id + ".flac")

        if os.path.exists(src):
            shutil.copy(src, dst)

print("ASVspoof dataset prepared successfully ✅")
