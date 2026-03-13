import cv2
import mediapipe as mp
import numpy as np
import screen_brightness_control as sbc

# Initialize webcam
cap = cv2.VideoCapture(0)

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Brightness range
min_dist = 30
max_dist = 200

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            h, w, _ = frame.shape

            # Thumb tip (4) & Index finger tip (8)
            x1 = int(hand_landmarks.landmark[4].x * w)
            y1 = int(hand_landmarks.landmark[4].y * h)
            x2 = int(hand_landmarks.landmark[8].x * w)
            y2 = int(hand_landmarks.landmark[8].y * h)

            # Draw points & line
            cv2.circle(frame, (x1, y1), 10, (255, 0, 255), -1)
            cv2.circle(frame, (x2, y2), 10, (255, 0, 255), -1)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

            # Distance
            distance = np.hypot(x2 - x1, y2 - y1)

            # Map distance to brightness (0–100)
            brightness = np.interp(distance, [min_dist, max_dist], [0, 100])
            brightness = int(brightness)

            # Set brightness
            sbc.set_brightness(brightness)

            # Display brightness
            cv2.putText(frame, f'Brightness: {brightness}%',
                        (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 3)

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Brightness Control Using Hand Gesture", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
