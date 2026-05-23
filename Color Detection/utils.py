import numpy as np
import cv2

def get_limits(color):
    c = np.uint8([[color]]) # here insert the bgr values which u wnat to convert to hsv
    hsvC = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)       # hue saturation value (hsv)

    lowerLimit = hsvC[0][0][0] - 10, 100, 100
    upperLimit = hsvC[0][0][0] + 10, 255, 255   #range for different lighting conditions

    lowerLimit = np.array(lowerLimit, dtype=np.uint8)
    upperLimit = np.array(upperLimit, dtype=np.uint8)

    return lowerLimit, upperLimit