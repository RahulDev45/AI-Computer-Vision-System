import pickle
import cv2
import mediapipe as mp
import numpy as np


# =========================================
# LOAD MODEL
# =========================================

model_dict = pickle.load(open('Sign Language Detection/model.p', 'rb'))
model = model_dict['model']


# =========================================
# WEBCAM
# =========================================

cap = cv2.VideoCapture(0)


# =========================================
# MEDIAPIPE HANDS
# =========================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# =========================================
# LABELS
# =========================================

labels_dict = {
    'HI': 'HI 👋',
    'OK': 'OK 👌',
    'YES': 'YES 👍',
    'NO': 'NO 👎',
    'PEACE': 'PEACE ✌️',
    'FIST': 'FIST ✊'
}


# =========================================
# MAIN LOOP
# =========================================

while True:

    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    frame = cv2.resize(frame, (680, 480))

    H, W, _ = frame.shape

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Extract landmarks
            for landmark in hand_landmarks.landmark:

                x_.append(landmark.x)
                y_.append(landmark.y)

            for landmark in hand_landmarks.landmark:

                data_aux.append(landmark.x - min(x_))
                data_aux.append(landmark.y - min(y_))

            # Prediction
            # Predict only if landmarks are complete
            if len(data_aux) == 42:

                prediction = model.predict([np.asarray(data_aux)])

                predicted_character = prediction[0]

                # Bounding box
                x1 = int(min(x_) * W) - 10
                y1 = int(min(y_) * H) - 10

                x2 = int(max(x_) * W) - 10
                y2 = int(max(y_) * H) - 10

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3
                )

                cv2.putText(
                    frame,
                    labels_dict[predicted_character],
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.3,
                    (0, 0, 255),
                    3,
                    cv2.LINE_AA
                )

            # Bounding box
            x1 = int(min(x_) * W) - 10
            y1 = int(min(y_) * H) - 10

            x2 = int(max(x_) * W) - 10
            y2 = int(max(y_) * H) - 10

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            # Display text
            cv2.putText(
                frame,
                labels_dict[predicted_character],
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 0, 255),
                3,
                cv2.LINE_AA
            )

    cv2.imshow('Sign Language Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# =========================================
# RELEASE
# =========================================

cap.release()
cv2.destroyAllWindows()