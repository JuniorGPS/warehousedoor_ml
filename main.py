import face_recognition
import cv2
import os
import numpy as np
import time
from src.hardware import unlock_door, lock_door, cleanup

# 1. Setup Known Faces
known_encodings = []
known_names = []

print("Loading staff faces...")
for filename in os.listdir("faces"):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        # Load image
        img_path = f"faces/{filename}"
        img = face_recognition.load_image_file(img_path)
        
        # Encode (Get the measurements)
        encoding = face_recognition.face_encodings(img)[0]
        
        known_encodings.append(encoding)
        # Name is filename without extension (e.g., "pun")
        known_names.append(os.path.splitext(filename)[0]) 

print(f"System Ready. Authorized Staff: {known_names}")

# 2. Start Camera
video_capture = cv2.VideoCapture(0)

# Variables to prevent spamming the lock
door_unlocked = False
unlock_timer = 0

try:
    while True:
        ret, frame = video_capture.read()
        if not ret: break

        # Resize for speed (1/4th size)
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for face_encoding in face_encodings:
            # Compare face with known staff
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            
            # Find the best match index
            best_match_index = np.argmin(face_distances)
            
            # STRICT RULE: Distance must be less than 0.5 to be a match
            # Lower number = stricter. 0.6 is standard, 0.4 is very strict.
            if face_distances[best_match_index] < 0.5:
                name = known_names[best_match_index]
                
                # ACCESS GRANTED
                if not door_unlocked:
                    print(f"✅ Access Granted: {name}")
                    unlock_door()
                    door_unlocked = True
                    unlock_timer = time.time()
            else:
                name = "Unknown"
                # ACCESS DENIED
                print(f"⛔ Access Denied: Unrecognized Individual")

        # Auto-lock door after 5 seconds
        if door_unlocked and (time.time() - unlock_timer > 5):
            lock_door()
            door_unlocked = False

        # (Optional) Display Logic...
        # ... Add cv2.imshow code here if you want to see the video feed

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cleanup()
    video_capture.release()
    cv2.destroyAllWindows()