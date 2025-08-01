import cv2
import numpy as np
import face_recognition
import time


# Load reference image and encode face
reference_image = face_recognition.load_image_file("/home/lukasus/Pictures/Images_input/image-input1.png")
reference_encodings = face_recognition.face_encodings(reference_image)
if not reference_encodings:
    print("No face found in reference image.")
    exit()
reference_encoding = reference_encodings[0]

prev_time = time.time()
frame_count = 0
fps = 0

# Start webcam
cap = cv2.VideoCapture('/dev/video0')
if not cap.isOpened():
    print("Error: Could not open video device.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Ensure frame is uint8 and convert BGR to RGB
    if frame is None or frame.dtype != np.uint8:
        print("Invalid frame format!")
        continue
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


    # Find faces and encodings in the current frame
    #rgb_frame = frame[:, :, ::-1]  # Convert BGR to RGB
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    frame_count += 1
    current_time = time.time()
    if current_time - prev_time >= 1.0:
        fps = frame_count
        frame_count = 0
        prev_time = current_time

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        match = face_recognition.compare_faces([reference_encoding], face_encoding)[0]
        # Draw rectangle and label  around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0) if match else (0, 0, 255), 2)
        # Label the face as "Match" or "No Match"
        color = (0, 255, 0) if match else (0, 0, 255)
        label = "Match" if match else "No Match"
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
    cv2.putText(frame, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.imshow("Face Compare", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()