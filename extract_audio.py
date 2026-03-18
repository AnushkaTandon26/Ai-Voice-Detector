import os
import subprocess

dataset_path = "FakeAVCeleb_v1.2"
output_path = "audio_dataset"

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".mp4"):

            video_file = os.path.join(root, file)

            # label logic
            label = "fake" if "FakeAudio" in root else "real"

            save_dir = os.path.join(output_path, label)
            os.makedirs(save_dir, exist_ok=True)

            audio_file = os.path.join(save_dir, file.replace(".mp4", ".wav"))

            cmd = [
                "ffmpeg", "-y", "-i", video_file,
                "-ar", "16000", "-ac", "1",
                audio_file
            ]

            subprocess.run(cmd)
