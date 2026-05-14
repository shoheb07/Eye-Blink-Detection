import cv2
import mediapipe as mp

# Initialize Face Mesh
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True
)

# Webcam
cap = cv2.VideoCapture(0)

# Eye Landmark IDs
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

blink_counter = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    # Flip Frame
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Detect Face Mesh
    results = face_mesh.process(rgb_frame)

    frame_height, frame_width, _ = frame.shape

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            # Draw Eye Points
            for id in LEFT_EYE + RIGHT_EYE:

                x = int(
                    face_landmarks.landmark[id].x
                    * frame_width
                )

                y = int(
                    face_landmarks.landmark[id].y
                    * frame_height
                )

                cv2.circle(
                    frame,
                    (x, y),
                    2,
                    (0, 255, 0),
                    -1
                )

            # Simple Blink Detection
            left_top =
                face_landmarks.landmark[159].y

            left_bottom =
                face_landmarks.landmark[145].y

            eye_distance =
                abs(left_top - left_bottom)

            if eye_distance < 0.01:

                blink_counter += 1

                cv2.putText(
                    frame,
                    "Blink Detected",
                    (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

    # Display Blink Count
    cv2.putText(
        frame,
        f"Blinks: {blink_counter}",
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow(
        "Eye Blink Detection",
        frame
    )

    # Press Q to Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
