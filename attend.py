import os, json, cv2, pandas as pd
from datetime import datetime

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "lbph_model.xml")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")
ATT_DIR = "attendance"
ATT_CSV = os.path.join(ATT_DIR, "attendance.csv")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def append_attendance(pid, name, conf):
    os.makedirs(ATT_DIR, exist_ok=True)
    now = datetime.now()
    row = {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "person_id": pid,
        "name": name,
        "confidence": round(float(conf), 2)
    }
    try:
        df = pd.read_csv(ATT_CSV)
    except Exception:
        df = pd.DataFrame(columns=["date","time","person_id","name","confidence"])
    # avoid duplicate within same minute
    if not df.empty:
        last = df[df["person_id"]==pid].tail(1)
        if not last.empty and last.iloc[0]["date"]==row["date"] and last.iloc[0]["time"][:5]==row["time"][:5]:
            return
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(ATT_CSV, index=False)
    print("[ATTENDANCE]", row)

def main():
    if not os.path.exists(MODEL_PATH):
        print("ERROR: Train the model first (run train_model.py)."); return
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    rec = cv2.face.LBPHFaceRecognizer_create(); rec.read(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("ERROR: Webcam not found."); return
    print("[INFO] Press 'q' to quit.")
    seen = set()
    while True:
        ok, frame = cap.read()
        if not ok: print("Frame error."); break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(120,120))
        for (x,y,w,h) in faces:
            face = cv2.resize(gray[y:y+h, x:x+w], (200,200))
            label, conf = rec.predict(face)
            name = labels.get(str(label)) or labels.get(int(label)) or f"ID_{label}"
            thresh = 70.0
            if conf < thresh:
                text, color = f"{name} ({conf:.1f})", (0,255,0)
                if label not in seen:
                    append_attendance(label, name, conf); seen.add(label)
            else:
                text, color = f"Unknown ({conf:.1f})", (0,0,255)
            cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Smart Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
