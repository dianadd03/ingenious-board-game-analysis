import cv2 as cv
import numpy as np

COLORS = ("R", "G", "O", "B", "Y", "P")

def get_hues(img):
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, (0, 60, 120), (179, 255, 255))
    return hsv[:, :, 0][mask != 0].astype(int)


def load_template_hues(template_dir):
    template_hues = {}
    for color in COLORS:
        path = template_dir / f"{color}.png"
        img = cv.imread(str(path))
        hues = get_hues(img)
        template_hues[color] = int(np.bincount(hues).argmax())

    return template_hues


def hue_dist(a, b):
    diff = abs(a - b)
    return min(diff, 180 - diff) #cercul hsv


def detect_color(patch, template_hues):
    hues = get_hues(patch)

    votes = dict.fromkeys(template_hues, 0)
    for hue in hues:
        color = min(template_hues, key=lambda color: hue_dist(hue, template_hues[color]))
        votes[color] += 1

    return max(votes, key=votes.get)
