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
                # This logic uses the FILENAME as the person's name
                # "Beam.jpg" -> "Beam"
                known_faces[os.path.splitext(filename)[0].capitalize()] = emb
                print(f"✅ Loaded: {filename}")
    except:
        pass

print(f"System Ready. Loaded {len(known_faces)} faces.")
print("------------------------------------------------")

# --- MAIN LOOP ---
while True:
    print("\n--- NEW SCAN CYCLE ---")
    
    # 1. COUNTDOWN
    for i in range(5, 0, -1):
        print(f" >> SCANNING IN: {i}")
        time.sleep(1)
    
    print("📸 SNAPPING PHOTO...")

    # 2. CLEANUP OLD FILE
    if os.path.exists("snap_temp.jpg"):
        os.remove("snap_temp.jpg")

    # 3. TAKE PHOTO
    os.system("rpicam-still -o snap_temp.jpg -t 1 --width 640 --height 480 --nopreview")
    
    # 4. WAIT FOR FILE
    wait_count = 0
    while not os.path.exists("snap_temp.jpg"):
        time.sleep(0.05)
        wait_count += 1
        if wait_count > 40: break # Wait max 2 seconds

    # 5. READ IMAGE
    if os.path.exists("snap_temp.jpg"):
        frame = cv2.imread("snap_temp.jpg")
    else:
        print("⚠️ Camera Error: No photo taken.")
        continue
    
    if frame is None:
        print("⚠️ Error: Could not read image.")
        continue

    # 6. DETECT & IDENTIFY
    height, width, _ = frame.shape
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)

    print("🔎 RESULT:")
    if faces is None:
        print("   [FAILED] No face detected.")
    else:
        for face in faces:
            # Recognize
            aligned_face = recognizer.alignCrop(frame, face)
            feature = recognizer.feature(aligned_face)
            
            best_score = 0.0
            best_name = "Unknown"
            
            for name, known_emb in known_faces.items():
                score = recognizer.match(feature, known_emb, cv2.FaceRecognizerSF_FR_COSINE)
                if score > best_score:
                    best_score = score
                    best_name = name
            
            # Print Result
            if best_score > MATCH_THRESHOLD:
                print(f"   ✅ ACCESS GRANTED: {best_name} ({int(best_score*100)}%)")
                
                # Visuals (Green Box)
                box = face[0:4].astype(int)
                cv2.rectangle(frame, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), (0, 255, 0), 2)
                cv2.putText(frame, best_name, (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                print(f"   ❌ ACCESS DENIED: Unknown Person ({int(best_score*100)}%)")
                
                # Visuals (Red Box)
                box = face[0:4].astype(int)
                cv2.rectangle(frame, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), (0, 0, 255), 2)
                cv2.putText(frame, "Unknown", (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # 7. SHOW (Optional)
    try:
        cv2.imshow("Scanner Result", frame)
        cv2.waitKey(2000) # Show result for 2 seconds before next loop
    except:
        pass