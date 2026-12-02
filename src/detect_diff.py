import cv2 as cv


def detect_diff(prev_cells, curr_cells):
    scores = {}
    for cell_id, prev_patch in prev_cells.items():
        curr_patch = curr_cells[cell_id]
        diff = cv.absdiff(prev_patch, curr_patch)
        scores[cell_id] = float(diff.mean())

    return scores
