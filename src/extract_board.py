import cv2 as cv
import numpy as np


def extract_board(img, size=(1024, 1024), v_max=255, *, h_range=(82, 176)):
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    h_min, h_max = h_range
    mask = cv.inRange(hsv, (h_min, 0, 0), (h_max, 255, v_max))

    contours, _ = cv.findContours(
        mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    max_area = 0

    for contour in contours:
        if len(contour) > 3:
            pts = contour.squeeze()
            poss_tl = None
            poss_br = None

            for pt in pts:
                if poss_tl is None or pt[0] + pt[1] < poss_tl[0] + poss_tl[1]:
                    poss_tl = pt

                if poss_br is None or pt[0] + pt[1] > poss_br[0] + poss_br[1]:
                    poss_br = pt

            diff = np.diff(pts, axis=1)
            poss_tr = pts[np.argmin(diff)]
            poss_bl = pts[np.argmax(diff)]

            board = np.array([[poss_tl], [poss_tr], [poss_br], [poss_bl]])
            area = cv.contourArea(board)

            if area > max_area:
                max_area = area
                tl = poss_tl
                tr = poss_tr
                br = poss_br
                bl = poss_bl


    w, h = size

    src = np.array([tl, tr, br, bl], dtype="float32")
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype="float32")

    mat = cv.getPerspectiveTransform(src, dst)
    board = cv.warpPerspective(img, mat, (w, h))

    return board
