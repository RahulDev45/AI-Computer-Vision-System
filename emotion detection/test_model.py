import cv2
from deepface import DeepFace


# =========================================
# WEBCAM
# =========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 680)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# =========================================
# MAIN LOOP
# =========================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    try:

        # =====================================
        # ANALYZE EMOTION
        # =====================================

        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False,
            detector_backend='opencv'
        )

        emotions = result[0]['emotion']

        # =====================================
        # GET ONLY 3 EMOTIONS
        # =====================================

        happy = emotions['happy']

        angry = emotions['angry']

        surprise = emotions['surprise']

        # =====================================
        # FIND BEST EMOTION
        # =====================================

        max_emotion = max(happy, angry, surprise)

        emotion_text = ""

        # =====================================
        # THRESHOLD
        # =====================================

        if max_emotion > 40:

            if max_emotion == happy:

                emotion_text = "HAPPY "

            elif max_emotion == angry:

                emotion_text = "ANGRY "

            elif max_emotion == surprise:

                emotion_text = "SURPRISED "

        # =====================================
        # SHOW RESULT
        # =====================================

        if emotion_text != "":

            cv2.putText(
                frame,
                emotion_text,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3
            )

    except:
        pass

    # =====================================

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# =========================================

cap.release()

cv2.destroyAllWindows()