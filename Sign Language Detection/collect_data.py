import cv2
import os

# =========================================
# ENTER CLASS NAME HERE
# =========================================

CLASS_NAME = "FIST"

# =========================================

SAVE_DIR = f'./data/{CLASS_NAME}'

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

cap = cv2.VideoCapture(0)

counter = 0

print("\nPress 's' to save image")
print("Press 'q' to quit\n")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize
    frame = cv2.resize(frame, (680, 480))

    # Flip for mirror view
    frame = cv2.flip(frame, 1)

    # Show count
    cv2.putText(
        frame,
        f"Images Saved: {counter}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Collecting Data", frame)

    key = cv2.waitKey(1)

    # SAVE IMAGE
    if key == ord('s'):

        img_path = os.path.join(
            SAVE_DIR,
            f'{counter}.jpg'
        )

        cv2.imwrite(img_path, frame)

        counter += 1

        print(f"Saved: {img_path}")

    # QUIT
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()