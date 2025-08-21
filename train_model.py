import os, re, json, cv2, numpy as np

DATASET_DIR = "dataset"
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "lbph_model.xml")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def parse_name_id(fname):
    m = re.match(r"(.+?)_(\d+)_\d+\.jpg$", fname, re.I)
    if not m: return None
    return m.group(1), int(m.group(2))

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    images, labels = [], []
    id_to_name = {}

    for f in os.listdir(DATASET_DIR):
        if not f.lower().endswith(".jpg"): continue
        parsed = parse_name_id(f)
        if not parsed: print("[SKIP malformed]", f); continue
        name, pid = parsed
        img = cv2.imread(os.path.join(DATASET_DIR, f), cv2.IMREAD_GRAYSCALE)
        if img is None: print("[SKIP unreadable]", f); continue
        faces = face_cascade.detectMultiScale(img, 1.1, 5, minSize=(120,120))
        if len(faces):
            x,y,w,h = faces[0]; roi = img[y:y+h, x:x+w]
        else:
            roi = img
        roi = cv2.resize(roi, (200,200))
        images.append(roi); labels.append(pid); id_to_name[pid] = name

    if len(images) < 2:
        print("ERROR: Need at least 2 images to train."); return

    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(np.array(images), np.array(labels))
    recognizer.save(MODEL_PATH)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(id_to_name, f, indent=2, ensure_ascii=False)
    print("[OK] Model:", MODEL_PATH)
    print("[OK] Labels:", LABELS_PATH)
    print("[INFO] People:", id_to_name)

if __name__ == "__main__":
    main()
