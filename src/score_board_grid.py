from pathlib import Path

import cv2 as cv
import numpy as np

from detect_color import COLORS
from extract_board import extract_board


BOARD_SIZE = (360, 900)
COLS = 6
ROWS = 19
PATCH_HALF = 8
MIN_SAT = 55
HUE_TOL = 8


def extract_score_board(img):
    return extract_board(img, BOARD_SIZE, v_max=145, h_range=(75, 179))


def line_positions(profile, min_fraction):
    indices = np.flatnonzero(profile >= min_fraction)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    positions = []
    for group in groups:
        if group.size:
            positions.append(int(group[profile[group].argmax()]))
    return positions


def score_grid_lines(empty_board):
    gray = cv.cvtColor(empty_board, cv.COLOR_BGR2GRAY)
    # show_image("Empty scoreboard - grayscale", gray)
    bright = gray > 150
    # show_image("Empty scoreboard - binary mask", bright.astype(np.uint8) * 255, interpolation=cv.INTER_NEAREST)

    ys = line_positions(bright.mean(axis=1), 0.5)[:ROWS + 1]
    zone_V = bright[ys[0] + 1:ys[-1]]
    xs = line_positions(zone_V.mean(axis=0), 0.5)

    return xs, ys


def grid_centers(xs, ys):
    col_centers = []
    for i in range(len(xs) - 1):
        col_centers.append((xs[i] + xs[i+1]) // 2)

    row_centers = []
    for i in range(len(ys) - 1):
        row_centers.append((ys[i] + ys[i+1]) // 2)
    row_centers.reverse()
    return col_centers, row_centers



def get_marker_hues(zero_board, centers):
    cols, rows = centers
    hsv = cv.cvtColor(zero_board, cv.COLOR_BGR2HSV)
    hues = []

    for x in cols:
        patch = hsv[rows[0] - PATCH_HALF:rows[0] + PATCH_HALF, x - PATCH_HALF:x + PATCH_HALF]
        hue = np.bincount(patch[:, :, 0].ravel()).argmax() # nuanta cea mai frecventa
        hues.append(int(hue))

    return hues


def read_score_board(board, centers, marker_hues):
    cols, rows = centers
    hsv = cv.cvtColor(board, cv.COLOR_BGR2HSV)
    scores = []

    for i in range(min(len(cols), len(marker_hues))):
        x = cols[i]
        ref_hue = marker_hues[i]
        votes = []
        for y in rows:
            patch = hsv[y-PATCH_HALF : y+PATCH_HALF, x-PATCH_HALF : x+PATCH_HALF]
            sat = patch[:, :, 1]
            delta = np.abs(patch[:, :, 0].astype(int) - ref_hue)
            dist = np.minimum(delta, 180 - delta)
            matches = (dist <= HUE_TOL) & (sat >= MIN_SAT)

            votes.append((int(np.count_nonzero(matches)), int(sat[matches].sum())))

        score = max(range(len(rows)), key=lambda i: votes[i])
        scores.append(score)

    return tuple(scores)


def draw_grid(board, xs, ys, horizontal=True, vertical=True):
    preview = board.copy()
    red = (0, 0, 255)
    if horizontal:
        for y in ys:
            cv.line(preview, (xs[0], y), (xs[-1], y), red, 1)
    if vertical:
        for x in xs:
            cv.line(preview, (x, ys[0]), (x, ys[-1]), red, 1)

    return preview


def show_image(title, img, interpolation=cv.INTER_AREA):
    preview = cv.resize(img, (252, 630), interpolation=interpolation)
    cv.imshow(title, preview)
    cv.waitKey(0)
    cv.destroyAllWindows()


def main():
    base_dir = Path(__file__).resolve().parent
    aux_dir = base_dir / "imagini_auxiliare"
    img_path = base_dir / "antrenare" / "table-scor" / "0050.jpg"
    img = cv.imread(aux_dir / "tabla_scor_1.jpg")
    empty_board = extract_score_board(img)
    img = cv.imread(aux_dir / "tabla_scor_2.jpg")
    zero_board = extract_score_board(img)
    img = cv.imread(img_path)
    board = extract_score_board(img)

    # show_image("Extracted scoreboard", board)

    lines = score_grid_lines(empty_board)

    xs, ys = lines
    # show_image("Horizontal lines", draw_grid(board, xs, ys, vertical=False))
    # show_image("Vertical lines", draw_grid(board, xs, ys, horizontal=False))
    grid = draw_grid(board, xs, ys)
    # out_path = base_dir / f"{img_path.stem}_score_grid.png"
    # if cv.imwrite(str(out_path), grid):
    #     print(f"Saved: {out_path}")
    # show_image("Scoreboard grid", grid)

    centers = grid_centers(xs, ys)
    marker_hues = get_marker_hues(zero_board, centers)
    scores = read_score_board(board, centers, marker_hues)

    print(f"{COLORS}: {scores}")
    markers = grid.copy()
    cols, rows = centers
    for i in range(min(len(cols), len(scores))):
        x = cols[i]
        score = scores[i]
        y = rows[score]
        cv.rectangle(markers, (x - PATCH_HALF, y - PATCH_HALF), (x + PATCH_HALF - 1, y + PATCH_HALF - 1),
                     (0, 255, 255), 2)
    # cv.imwrite(str(base_dir / f"{img_path.stem}_score_markers.png"), markers)
    # show_image("Detected markers", markers)


if __name__ == "__main__":
    main()
