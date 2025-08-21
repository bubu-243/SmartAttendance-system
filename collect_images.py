import cv2
import os
import argparse

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person_id", type=int, required=True)
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    os.makedirs("dataset", exist_ok=True)
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Could not open webcam."); return

    print("[INFO] Press 'c' to capture, 'q' to quit.")
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok: print("Frame grab failed."); break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(120,120))
        for (x,y,w,h) in faces:
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.putText(frame, f"ID:{args.person_id} Name:{args.name} Samples:{count}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.imshow("Collect Faces", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('c'):
            if len(faces)==0: print("No face detected."); continue
            x,y,w,h = faces[0]
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200,200))
            fname = f"dataset/{args.name}_{args.person_id}_{count:03d}.jpg"
            cv2.imwrite(fname, face); count += 1
            print("[SAVED]", fname)
        elif k == ord('q'):
            break

    cap.release(); cv2.destroyAllWindows()
    print(f"[DONE] Collected {count} images.")

if __name__ == "__main__":
    main()
