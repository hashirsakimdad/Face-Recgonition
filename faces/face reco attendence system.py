import face_recognition
import cv2
import numpy as np
import csv
from datetime import datetime
import time

# Initialize video capture from the laptop camera
video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    print("Error: Could not access the camera.")
    exit()

# Load known faces and encodings
try:
    hashir_image = face_recognition.load_image_file("faces/hashir.png")
    hashir_encoding = face_recognition.face_encodings(hashir_image)[0]

    saidullah_image = face_recognition.load_image_file("faces/saidullah.png")
    saidullah_encoding = face_recognition.face_encodings(saidullah_image)[0]

    omer_saeed_image = face_recognition.load_image_file("faces/omer_saeed.png")
    omer_saeed_encoding = face_recognition.face_encodings(omer_saeed_image)[0]

    noor_bahu_image = face_recognition.load_image_file("faces/noor_bahu.png")
    noor_bahu_encoding = face_recognition.face_encodings(noor_bahu_image)[0]

    # Store known face encodings and their names
    known_faces_encoding = [hashir_encoding, saidullah_encoding, omer_saeed_encoding, noor_bahu_encoding]
    known_faces_names = ["hashir", "saidullah", "omer saeed", "noor bahu"]
except Exception as e:
    print(f"Error loading face data: {e}")
    exit()

# List of expected students
students = known_faces_names.copy()

# Get the current date for the attendance file
now = datetime.now()
current_date = now.strftime("%Y-%m-%d")

# Open a CSV file to record attendance
csv_filename = f"{current_date}_attendance.csv"
with open(csv_filename, "w", newline="") as f:
    lnwriter = csv.writer(f)
    lnwriter.writerow(["Name", "Time"])

    # Initialize variables
    frame_count = 0
    start_time = time.time()
    appearance_counter = {name: 0 for name in known_faces_names}

    while True:
        # Capture a frame from the camera
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to capture frame. Exiting.")
            break

        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Process every 5th frame for performance
        if frame_count % 5 == 0:
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            for face_location, face_encoding in zip(face_locations, face_encodings):
                face_distances = face_recognition.face_distance(known_faces_encoding, face_encoding)
                best_match_index = np.argmin(face_distances)

                # Define match tolerance
                tolerance = 0.5
                top, right, bottom, left = [v * 4 for v in face_location]  # Scale back to original frame size

                if face_distances[best_match_index] <= tolerance:
                    name = known_faces_names[best_match_index]

                    if name in students:
                        students.remove(name)
                        appearance_counter[name] += 1
                        current_time = datetime.now().strftime("%H:%M:%S")
                        lnwriter.writerow([name, current_time])
                        print(f"Marked attendance for {name} at {current_time}")

                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.putText(frame, f"{name} ({face_distances[best_match_index]:.2f})",
                                (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
                else:
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                    cv2.putText(frame, "Unknown", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

         # fps counter
        frame_count += 1
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)

        # Display appearance counters
        y_offset = 60
        for name, count in appearance_counter.items():
            cv2.putText(frame, f"{name}: {count}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            y_offset += 30

        # Show video feed
        cv2.imshow("Attendance System", frame)

        # Exit from program by pressing 'q' 
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# Release resources
video_capture.release()
cv2.destroyAllWindows()
print(f"Attendance saved to {csv_filename}")
