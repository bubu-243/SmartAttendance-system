# Smart Attendance System (Face Recognition)

A lightweight, local face-recognition attendance app using OpenCV (LBPH) + Haar Cascade.

## Quick Start
1) Create venv & install:
```
python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
# Mac/Linux
source .venv/bin/activate

pip install -r requirements.txt
```
2) Collect images:
```
python collect_images.py --person_id 1 --name "Your_Name"
```
- Press **c** to capture (when face box shows), **q** to quit. Aim 25–40 images.
3) Train:
```
python train_model.py
```
4) Take attendance:
```
python attend.py
```
- Recognized faces are logged to `attendance/attendance.csv`.

## Files
- collect_images.py — capture & save face images to dataset/
- train_model.py — trains LBPH model, saves to models/lbph_model.xml and labels.json
- attend.py — recognizes faces and appends rows to attendance/attendance.csv
