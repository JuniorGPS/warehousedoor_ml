import cv2
import numpy as np
import os
import time

# --- CONFIGURATION ---
FACES_DIR = "faces"
# Match Threshold: 0.36 is standard for SFace. 
# Higher = Stricter (e.g., 0.4 is very strict, 0.3 is loose)
MATCH_THRESHOLD = 0.36
CONFIDENCE_THRESHOLD = 0.8 # Only detect faces if AI is 80% sure

# COOLING LOGIC: Sleep between frames to save CPU/Heat
# 0.0 = Max Speed (Hot) | 0.15 = ~6 FPS (Cool & Stable)
FRAME_DELAY = 0.15 

# Model Paths (Must match your folder structure exactly)
DETECTION_MODEL = "models/face_detection_yunet_2023mar.onnx"
RECOGNITION_MODEL = "models/face_recognition_sface_2021dec.onnx"

# --- CHECK FOR MODELS ---
if not os.path.exists(DETECTION_MODEL) or not os.path.exists(RECOGNITION_MODEL):
    print("❌ ERROR: Missing Model Files in 'models/' folder!")
    exit()

# Initialize AI Engines
# Input size (320, 320) is a balance between speed and accuracy
detector = cv2.FaceDetectorYN.create(DETECTION_MODEL, "", (320, 320), CONFIDENCE_THRESHOLD, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(RECOGNITION_MODEL, "")

known_faces = {}

def get_embedding(image):
    """ Helper to get face numbers (embedding) from an image """
    # 1. Detect
    height, width, _ = image.shape
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    
    if faces is None:
        return None
        
    # 2. Align & Recognize (Using first face found)
    aligned_face = recognizer.alignCrop(image, faces[0])
    feature = recognizer.feature(aligned_face)
    return feature

# --- 1. LOAD KNOWN FACES ---
print("--- INITIALIZING FAST SYSTEM ---")
print(f"Loading references from '{FACES_DIR}/'...")

if not os.path.exists(FACES_DIR):
    os.makedirs(FACES_DIR)

for filename in os.listdir(FACES_DIR):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        try:
            path = os.path.join(FACES_DIR, filename)
            img = cv2.imread(path)
            
            if img is not None:
                embedding = get_embedding(img)
                if embedding is not None:
                    name = os.path.splitext(filename)[0].capitalize()
                    known_faces[name] = embedding
                    print(f"✅ Loaded: {name}")
                else:
                    print(f"⚠️ Warning: No face found in {filename}")
        except Exception as e:
            print(f"❌ Error loading {filename}: {e}")

print(f"System Ready. Loaded {len(known_faces)} faces.")
print("---------------------------------------")

# --- 2. START CAMERA ---
video_capture = cv2.VideoCapture(0)

# Optional: Lower resolution for Pi Camera speed
video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

try:
    while True:
        start_time = time.time() # Start timer for cooling logic

        # Grab frame
        ret, frame = video_capture.read()
        if not ret:
            print("❌ Error: Could not read from camera.")
            break

        # Get frame dimensions
        height, width, _ = frame.shape
        detector.setInputSize((width, height))

        # 1. INFERENCE: Detect Faces
        _, faces = detector.detect(frame)

        if faces is not None:
            for face in faces:
                # Get box coordinates
                box = face[0:4].astype(int)
                
                # 2. INFERENCE: Recognize
                aligned_face = recognizer.alignCrop(frame, face)
                feature = recognizer.feature(aligned_face)
                
                best_score = 0.0
                best_name = "Unknown"
                status = "DENIED"
                color = (0, 0, 255) # Red

                # 3. Compare with known faces
                for name, known_emb in known_faces.items():
                    # Cosine Similarity: Higher score = Better match
                    score = recognizer.match(feature, known_emb, cv2.FaceRecognizerSF_FR_COSINE)
                    
                    if score > best_score:
                        best_score = score
                        best_name = name

                # 4. Decision Logic
                if best_score > MATCH_THRESHOLD:
                    status = "AUTHORIZED"
                    color = (0, 255, 0) # Green
                    label_text = f"{best_name} ({int(best_score*100)}%)"
                else:
                    label_text = f"Unknown ({int(best_score*100)}%)"

                # Terminal Log
                print(f" >> Detected: {best_name} | Score: {round(best_score, 2)} | Status: {status}")

                # Draw Visuals
                cv2.rectangle(frame, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), color, 2)
                
                # Label Background
                cv2.rectangle(frame, (box[0], box[1]-30), (box[0]+box[2], box[1]), color, cv2.FILLED)
                cv2.putText(frame, label_text, (box[0]+5, box[1]-5), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        cv2.imshow('Fast Face Monitor', frame)

        # Hit 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # --- COOLING LOGIC ---
        # Calculate how long the processing took
        processing_time = time.time() - start_time
        # If we have time left over, sleep to let CPU cool down
        if processing_time < FRAME_DELAY:
            time.sleep(FRAME_DELAY - processing_time)

finally:
    video_capture.release()
    cv2.destroyAllWindows()
    print("--- SYSTEM SHUTDOWN ---")