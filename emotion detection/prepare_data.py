import os
import numpy as np
import cv2
from utils import get_face_landmarks

data_dir = './data'
output = []

for emotion_indx, emotion in enumerate(sorted(os.listdir(data_dir))):

    emotion_path = os.path.join(data_dir, emotion)

    
    if not os.path.isdir(emotion_path):
        continue

    for image_path in os.listdir(emotion_path):

        image_path_full = os.path.join(emotion_path, image_path)
        image = cv2.imread(image_path_full)

        if image is None:
            continue

        face_landmarks = get_face_landmarks(image)

        if len(face_landmarks) > 0:
            face_landmarks.append(emotion_indx)
            output.append(face_landmarks)

print("Total samples:", len(output))

np.savetxt('data.txt', np.asarray(output))