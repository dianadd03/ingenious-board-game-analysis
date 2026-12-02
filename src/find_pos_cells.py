import json
from pathlib import Path
import cv2 as cv

CELL_HALF = 18
ANCHOR_CELLS = {
    "TL": (0, -5),
    "TR": (5, -5),
    "L": (-5, 0),
    "R": (5, 0),
    "BL": (-5, 5),
    "BR": (0, 5),
}


def cell_coords():
    coords = {}
    for row in range(-5, 6):
        first_col = max(-5, -5 - row)
        last_col = min(5, 5 - row)

        skip = 1 if row in (-5, 0, 5) else 0
        for col in range(first_col + skip, last_col - skip + 1):
            coords[len(coords) + 1] = (col, row)

    return coords


def get_cell_boxes(board_shape=None):
    path = Path(__file__).with_name("grid_calibration.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    pts=data["centers"]
    step_x, step_y = data["step_x"], data["step_y"]

    anchors = []
    for label, (col, row) in ANCHOR_CELLS.items():
        x = col + row / 2
        y = row
        anchor = (x, y, label)
        anchors.append(anchor)

    boxes = {}
    for cell_id, (col, row) in cell_coords().items():
        u = col + row / 2
        ring = max(abs(col), abs(row), abs(col + row))

        if ring <= 2:
            ref_u, ref_row, label = 0, 0, "C43"
        else:
            ref_u, ref_row, label = min(anchors, key=lambda anchor: ((u - anchor[0]) * step_x) ** 2 + ((row - anchor[1]) * step_y) ** 2)

        ref_x, ref_y = pts[label]
        x = round(ref_x + (u - ref_u) * step_x)
        y = round(ref_y + (row - ref_row) * step_y)
        boxes[cell_id] = (x - CELL_HALF, y - CELL_HALF, x + CELL_HALF, y + CELL_HALF)

    return boxes


def draw_grid(board, boxes, highlighted_cells=()):
    preview = board.copy()
    for cell_id, (x0, y0, x1, y1) in boxes.items():
        color, thickness = (20, 170, 225), 2
        if cell_id in highlighted_cells:
            color, thickness = (255, 0, 255), 4
        cv.rectangle(preview, (x0, y0), (x1 - 1, y1 - 1), color, thickness)
        cv.putText(preview, str(cell_id), (x0 + 3, y0 + 14), cv.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv.LINE_AA)

    return preview


def extract_cells(board, boxes):
    cells = {}
    for cell_id, box in boxes.items():
        x0, y0, x1, y1 = box
        cells[cell_id] = board[y0:y1, x0:x1]

    return cells
