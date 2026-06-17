# deepfake
major project on deepfake detction
project code structure

Cell 1 — Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')
Output: Mounted at /content/drive
Cell 2 — Create Folder Structure
import os
base = '/content/drive/MyDrive/Deepfake_Detection'
folders = [
    'dataset/audio/real',
    'dataset/audio/fake',
    'dataset/video/real',
    'dataset/video/fake',
    'models',
    'results'
]
for folder in folders:
    os.makedirs(os.path.join(base, folder), exist_ok=True)
print("All folders created successfully.")
Output: All folders created successfully.
Cell 3 — Install Libraries
!pip install librosa gradio tensorflow opencv-python-headless matplotlib scikit-learn -q
print("All libraries installed successfully.")
Output: All libraries installed successfully.
Cell 4 — Download ASVspoof Dataset
!wget -q --show-progress https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip -O /content/drive/MyDrive/Deepfake_Detection/dataset/audio/LA.zip
print("Download started!")
Output: 100%[====>] 7.12G   Download started!
Cell 5 — Check How Many Audio Files Are Inside
import zipfile
import os

zip_path = '/content/drive/MyDrive/Deepfake_Detection/dataset/audio/LA.zip'
extract_path = '/content/LA_temp'

os.makedirs(extract_path, exist_ok=True)

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    all_files = zip_ref.namelist()
    flac_files = [f for f in all_files if f.endswith('.flac')]
    print(f"Total audio files found: {len(flac_files)}")
    print("First 5 files:")
    for f in flac_files[:5]:
        print(f)
Output: Total audio files found: 122299
Cell 6 — Extract 2000 Audio Files
import zipfile
import os

zip_path = '/content/drive/MyDrive/Deepfake_Detection/dataset/audio/LA.zip'
extract_path = '/content/LA_temp'

os.makedirs(extract_path, exist_ok=True)

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    all_files = zip_ref.namelist()
    flac_files = [f for f in all_files if f.endswith('.flac')]
    selected = flac_files[:2000]
    for i, f in enumerate(selected):
        zip_ref.extract(f, extract_path)
        if i % 200 == 0:
            print(f"Extracted {i}/2000 files...")

print("Done extracting 2000 files.")
Output: Extracted 0/2000... Extracted 200/2000... Done extracting 2000 files.
Cell 7 — Find Label File Inside Zip
import zipfile

zip_path = '/content/drive/MyDrive/Deepfake_Detection/dataset/audio/LA.zip'

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    all_files = zip_ref.namelist()
    txt_files = [f for f in all_files if f.endswith('.txt')]
    for f in txt_files:
        print(f)
Output: List of .txt files inside the zip
Cell 8 — Extract Label File and Separate Real vs Fake
import zipfile

zip_path = '/content/drive/MyDrive/Deepfake_Detection/dataset/audio/LA.zip'
label_file = 'LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt'

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extract(label_file, '/content/LA_temp')

with open('/content/LA_temp/' + label_file, 'r') as f:
    lines = f.readlines()

real_files = []
fake_files = []

for line in lines:
    parts = line.strip().split()
    filename = parts[1]
    label = parts[4]
    if label == 'bonafide':
        real_files.append(filename)
    else:
        fake_files.append(filename)

print(f"Real files: {len(real_files)}")
print(f"Fake files: {len(fake_files)}")
Output: Real files: 2580   Fake files: 22800
import os
import shutil

audio_dir = '/content/LA_temp/LA/ASVspoof2019_LA_train/flac/'
real_dest = '/content/drive/MyDrive/Deepfake_Detection/dataset/audio/real/'
fake_dest = '/content/drive/MyDrive/Deepfake_Detection/dataset/audio/fake/'

real_set = set(real_files)
copied_real = 0
copied_fake = 0

extracted = os.listdir(audio_dir)
print(f"Files available to copy: {len(extracted)}")

for fname in extracted:
    if not fname.endswith('.flac'):
        continue
    file_id = fname.replace('.flac', '')
    src = os.path.join(audio_dir, fname)
    if file_id in real_set:
        shutil.copy(src, real_dest)
        copied_real += 1
    else:
        shutil.copy(src, fake_dest)
        copied_fake += 1

print(f"Copied real: {copied_real}")
print(f"Copied fake: {copied_fake}")
Files available to copy: 2000
Copied real: 250
Copied fake: 1750
Cell 10 — Convert Audio to Mel Spectrogram Features
What it does: Loads each audio file, converts it into a visual representation of sound called mel spectrogram (128x128 image), stores all of them as arrays for the CNN to learn from. We use max 1000 real and 1000 fake to keep it balanced.
import librosa
import numpy as np
import os

def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, sr=16000, duration=3.0)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = librosa.util.fix_length(mel_db, size=128, axis=1)
        return mel_db
    except:
        return None

real_dir = '/content/drive/MyDrive/Deepfake_Detection/dataset/audio/real/'
fake_dir = '/content/drive/MyDrive/Deepfake_Detection/dataset/audio/fake/'

X = []
y_labels = []

print("Processing real files...")
real_files_list = [f for f in os.listdir(real_dir) if f.endswith('.flac')][:1000]
for i, fname in enumerate(real_files_list):
    features = extract_features(os.path.join(real_dir, fname))
    if features is not None:
        X.append(features)
        y_labels.append(0)
    if i % 200 == 0:
        print(f"Real: {i}/{len(real_files_list)}")

print("Processing fake files...")
fake_files_list = [f for f in os.listdir(fake_dir) if f.endswith('.flac')][:1000]
for i, fname in enumerate(fake_files_list):
    features = extract_features(os.path.join(fake_dir, fname))
    if features is not None:
        X.append(features)
        y_labels.append(1)
    if i % 200 == 0:
        print(f"Fake: {i}/{len(fake_files_list)}")

X = np.array(X)[..., np.newaxis]
y_labels = np.array(y_labels)

print(f"Features shape: {X.shape}")
print(f"Labels shape: {y_labels.shape}")
Cell 11 — Save Features to Google Drive
What it does: Saves the processed features and labels as .npy files to Google Drive so next time we don't have to process audio again — just load directly.
