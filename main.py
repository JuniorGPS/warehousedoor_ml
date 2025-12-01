import cv2
import numpy as np
import os
import time

# --- CONFIGURATION ---
FACES_DIR = "/home/pi/warehousedoor_ml/faces"
MATCH_THRESHOLD = 0.36
CONFIDENCE_THRESHOLD = 0.8
DETECTION_MODEL = "/home/pi/warehousedoor_ml/models/face_detection_yunet_2023mar.onnx"
RECOGNITION_MODEL = "/home/pi/warehousedoor_ml/models/face_recognition_sface_2021dec.onnx"

# --- CHECK MODELS ---
if not os.path.exists(DETECTION_MODEL) or not os.path.exists(RECOGNITION_MODEL):
    print("❌ ERROR: Missing Model Files!")
    exit()

# --- INIT AI ---
detector = cv2.FaceDetectorYN.create(DETECTION_MODEL, "", (320, 320), CONFIDENCE_THRESHOLD, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(RECOGNITION_MODEL, "")

known_faces = {}

def get_embedding(image):
    height, width, _ = image.shape
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None: return None
    aligned_face = recognizer.alignCrop(image, faces[0])
    return recognizer.feature(aligned_face)

# --- LOAD FACES ---
print("Loading faces...")
if not os.path.exists(FACES_DIR): os.makedirs(FACES_DIR)

for filename in os.listdir(FACES_DIR):
    path = os.path.join(FACES_DIR, filename)
    try:
        img = cv2.imread(path)
        if img is not None:
            emb = get_embedding(img)
            if emb is not None:
                known_faces[os.path.splitext(filename)[0].capitalize()] = emb
                print(f"✅ Loaded: {filename}")
    except:
        pass

print(f"System Ready. Loaded {len(known_faces)} faces.")

# --- MAIN LOOP (EMERGENCY MODE) ---
print("--- STARTING CAMERA (BYPASS MODE) ---")

while True:
    start_time = time.time()
    
    # 1. TAKE PHOTO (System Command - Bypasses Broken Python Libs)
    # Takes ~0.2 seconds
    os.system("rpicam-still -o snap_temp.jpg -t 1 --width 640 --height 480 -n --immediate")
    
    # 2. READ IMAGE
    frame = cv2.imread("snap_temp.jpg")
    
    if frame is None:
        print("⚠️ Camera busy, retrying...")
        time.sleep(0.1)
        continue

    # 3. DETECT
    height, width, _ = frame.shape
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)

    if faces is not None:
        for face in faces:
            box = face[0:4].astype(int)
            
            # Recognition
            aligned_face = recognizer.alignCrop(frame, face)
            feature = recognizer.feature(aligned_face)
            
            best_score = 0.0
            best_name = "Unknown"
            
            for name, known_emb in known_faces.items():
                score = recognizer.match(feature, known_emb, cv2.FaceRecognizerSF_FR_COSINE)
                if score > best_score:
                    best_score = score
                    best_name = name
            
            # Draw
            if best_score > MATCH_THRESHOLD:
                color = (0, 255, 0) # Green
                label = f"{best_name} ({int(best_score*100)}%)"
            else:
                color = (0, 0, 255) # Red
                label = "Unknown"
            
            cv2.rectangle(frame, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), color, 2)
            cv2.putText(frame, label, (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            print(f"Found: {label}")

    # 4. SHOW
    try:
        cv2.imshow("Emergency Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    except:
        pass # Ignore errors if no monitor is connected

    # Speed Control
    if time.time() - start_time < 0.1: time.sleep(0.05)

cv2.destroyAllWindows()