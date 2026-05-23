import cv2
import mediapipe as mp
import os


# =========================================================
# FACE PROCESSING FUNCTION
# =========================================================

def process_img(img, face_detection, effect):

    H, W, _ = img.shape

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = face_detection.process(img_rgb)

    if results.detections is not None:

        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            x1 = int(bbox.xmin * W)
            y1 = int(bbox.ymin * H)
            w = int(bbox.width * W)
            h = int(bbox.height * H)

            # Prevent negative values
            x1 = max(0, x1)
            y1 = max(0, y1)

            # ================= BLUR FACE =================

            if effect == "blur":

                face = img[y1:y1 + h, x1:x1 + w]

                blurred_face = cv2.GaussianBlur(face, (99, 99), 30)

                img[y1:y1 + h, x1:x1 + w] = blurred_face

            # ================= BOUNDING BOX =================

            elif effect == "box":

                cv2.rectangle(
                    img,
                    (x1, y1),
                    (x1 + w, y1 + h),
                    (0, 255, 0),
                    3
                )

    return img


# =========================================================
# USER CHOICES
# =========================================================

print("\n========== FACE ANALYZER ==========\n")

print("Choose Detection Effect:")
print("1. Blur Face")
print("2. Bounding Box")

effect_choice = input("\nEnter choice (1 or 2): ")

if effect_choice == "1":
    effect = "blur"

elif effect_choice == "2":
    effect = "box"

else:
    print("Invalid choice")
    exit()


print("\nChoose Mode:")
print("1. Image")
print("2. Video")
print("3. Webcam")

mode_choice = input("\nEnter choice (1/2/3): ")


if mode_choice == "1":
    mode = "image"

elif mode_choice == "2":
    mode = "video"

elif mode_choice == "3":
    mode = "webcam"

else:
    print("Invalid choice")
    exit()


# =========================================================
# OUTPUT FOLDER
# =========================================================

output_dir = "./output"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)


# =========================================================
# MEDIAPIPE
# =========================================================

mp_face_detection = mp.solutions.face_detection


with mp_face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.5) as face_detection:

    # =====================================================
    # IMAGE MODE
    # =====================================================

    if mode == "image":

        image_name = input("\nEnter image name: ")

        image_path = os.path.join(
            "Face Anomyzer/data",
            image_name
        )

        img = cv2.imread(image_path)

        if img is None:
            print("Cannot read image")
            exit()

        img = cv2.resize(img, (680, 480))

        img = process_img(img, face_detection, effect)

        cv2.imshow("Image Output", img)

        cv2.imwrite(
            os.path.join(output_dir, "output.png"),
            img
        )

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # =====================================================
    # VIDEO MODE
    # =====================================================

    elif mode == "video":

        video_name = input("\nEnter video name: ")

        video_path = os.path.join(
            "Face Anomyzer/data",
            video_name
        )

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("Cannot open video")
            exit()

        ret, frame = cap.read()

        if not ret:
            print("Cannot read video")
            exit()

        height, width = 480, 680

        fps = cap.get(cv2.CAP_PROP_FPS)

        output_video = cv2.VideoWriter(
            os.path.join(output_dir, "output.avi"),
            cv2.VideoWriter_fourcc(*'XVID'),
            fps,
            (width, height)
        )

        print("\nProcessing video...")

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.resize(frame, (680, 480))

            frame = process_img(frame, face_detection, effect)

            output_video.write(frame)

            cv2.imshow("Video Output", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        output_video.release()
        cv2.destroyAllWindows()

        print("\nDone. Check output folder.")

    # =====================================================
    # WEBCAM MODE
    # =====================================================

    elif mode == "webcam":

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Cannot open webcam")
            exit()

        print("\nWebcam started... Press Q to quit")

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.resize(frame, (680, 480))

            frame = process_img(frame, face_detection, effect)

            cv2.imshow("Webcam Output", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()