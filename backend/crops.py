"""Подготовка квадратной вырезки лица с сохранением масштаба по обеим осям."""

import math

import cv2
import numpy as np


def square_patch(image, box, size, *, eyes=None, scale=1.0):
    x, y, right, bottom = box
    side = max(right - x, bottom - y) * scale
    center = ((x + right - 1) / 2, (y + bottom - 1) / 2)
    angle = 0.0
    if eyes is not None:
        left_eye, right_eye = sorted(eyes, key=lambda point: (point[0], point[1]))
        angle = math.degrees(math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
    matrix = cv2.getRotationMatrix2D(center, angle, size / side)
    matrix[:, 2] += (size - 1) / 2 - np.asarray(center)
    return cv2.warpAffine(image, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE)
