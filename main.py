import cv2
import numpy as np
import os
import time
from picamera2 import Picamera2 # Import the new library

# --- CONFIGURATION ---
FACES_DIR = "/home/pi/warehousedoor_ml/faces"
MATCH_THRESHOLD = 0.36
CONFIDENCE_THRESHOLD = 0.8
FRAME_DELAY = 0.15 

# Model Paths
DETECTION_MODEL = "/home/pi/warehousedoor_ml/models/face_detection_yunet_2023mar.onnx"
RECOGNITION_MODEL = "/home/pi/warehousedoor_ml/models/face_recognition_sface_2021dec.onnx"

# --- CHECK FOR MODELS ---
if not os.path.exists(DETECTION_MODEL) or not os.path.exists(RECOGNITION_MODEL):
    print("❌ ERROR: Missing Model Files in '/home/pi/warehousedoor_ml/models/' folder!")
    exit()

# Initialize AI Engines
detector = cv2.FaceDetectorYN.create(DETECTION_MODEL, "", (320, 320), CONFIDENCE_THRESHOLD, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(RECOGNITION_MODEL, "")

known_faces = {}

def setup_camera():
    """Configures Picamera2 for fast array capture"""
    picam2 = Picamera2()
    # Configure for 640x480 (Fastest for AI)
    config = picam2.create_still_configuration(main={"size": (640, 480), "format": "RGB888"})
    picam2.configure(config)
    picam2.start()
    return picam2

def get_embedding(image):
    """ Helper to get face numbers (embedding) from an image """
    height, width, _ = image.shape
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    
    if faces is None:
        return None
        
    aligned_face = recognizer.alignCrop(image, faces[0])
    feature = recognizer.feature(aligned_face)
    return feature

# --- 1. LOAD KNOWN FACES ---
print("--- INITIALIZING PICAMERA SYSTEM ---")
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

# --- 2. START CAMERA (PICAMERA2) ---
try:
    picam2 = setup_camera()
    print("Camera Started. Warming up...")
    time.sleep(2) # Allow auto-exposure to settle

    while True:
        start_time = time.time() 

        # --- A. CAPTURE FRAME ---
        # Capture raw RGB data
        frame = picam2.capture_array()
        
        # --- B. CONVERT RGB TO BGR ---
        # OpenCV expects BGR (Blue-Green-Red). Picamera gives RGB.
        # If we skip this, faces look blue and detection often fails.
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # Get frame dimensions
        height, width, _ = frame.shape
        detector.setInputSize((width, height))

        # --- C. INFERENCE: Detect Faces ---
        _, faces = detector.detect(frame)

        if faces is not None:
            for face in faces:
                box = face[0:4].astype(int)
                
                # Recognize
                aligned_face = recognizer.alignCrop(frame, face)
                feature = recognizer.feature(aligned_face)
                
                best_score = 0.0
                best_name = "Unknown"
                status = "DENIED"
                color = (0, 0, 255) # Red

                # Compare
                for name, known_emb in known_faces.items():
                    score = recognizer.match(feature, known_emb, cv2.FaceRecognizerSF_FR_COSINE)
                    if score > best_score:
                        best_score = score
                        best_name = name

                # Decision
                if best_score > MATCH_THRESHOLD:
                    status = "AUTHORIZED"
                    color = (0, 255, 0) # Green
                    label_text = f"{best_name} ({int(best_score*100)}%)"
                else:
                    label_text = f"Unknown ({int(best_score*100)}%)"

                # Log & Draw
                print(f" >> Detected: {best_name} | Score: {round(best_score, 2)} | Status: {status}")
                
                cv2.rectangle(frame, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), color, 2)
                cv2.rectangle(frame, (box[0], box[1]-30), (box[0]+box[2], box[1]), color, cv2.FILLED)
                cv2.putText(frame, label_text, (box[0]+5, box[1]-5), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        cv2.imshow('Fast Face Monitor', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # --- COOLING LOGIC ---
        processing_time = time.time() - start_time
        if processing_time < FRAME_DELAY:
            time.sleep(FRAME_DELAY - processing_time)

except Exception as e:
    print(f"Runtime Error: {e}")

finally:
    # Cleanup Picamera safely
    try:
        picam2.stop()
        print("Camera stopped.")
    except:
        pass
    cv2.destroyAllWindows()
    print("--- SYSTEM SHUTDOWN ---")