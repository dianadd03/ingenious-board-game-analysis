from pathlib import Path
import cv2 as cv

from detect_color import COLORS, detect_color, load_template_hues
from detect_diff import detect_diff
from extract_board import extract_board
from find_pos_cells import ANCHOR_CELLS, cell_coords, draw_grid, extract_cells, get_cell_boxes
from match_score_boards import match_score_boards
from score import DIRECTIONS, score_move


FIXED_COLORS = {"TL": "R", "TR": "G", "L": "P", "R": "B", "BL": "Y", "BR": "O"}
No_games = 5


def load_board(img_path):
    img = cv.imread(str(img_path))
    return extract_board(img)


def writetxt_move(new_cells, points):
    lines = [f"{cell_id} {new_cells[cell_id]}" for cell_id in sorted(new_cells)]
    score = " ".join(f"{points[color]}{color}" for color in COLORS if color in points)
    lines.append(score or "-")
    return "\n".join(lines) + "\n"


def main():
    base_dir = Path(__file__).resolve().parent
    img_dir = base_dir / "antrenare" / "table-joc"
    out_dir = base_dir / "rezultate_antrenare"

    template_hues = load_template_hues(base_dir / "templates")
    empty_path = base_dir / "imagini_auxiliare" / "tabla_joc_1.jpg"
    boxes = get_cell_boxes()
    empty_cells = extract_cells(load_board(empty_path), boxes)

    coords = cell_coords()
    cell_by_pos = {pos: cell_id for cell_id, pos in coords.items()}
    adj_pairs = []

    for cell_id, (col, row) in coords.items():
        for dc, dr in DIRECTIONS:
            neighbor_id = cell_by_pos.get((col + dc, row + dr))
            if neighbor_id is not None and cell_id < neighbor_id:
                adj_pairs.append((cell_id, neighbor_id))
    out_dir.mkdir(exist_ok=True)

    for game in range(1, No_games + 1):
        board_state = {}
        for label, pos in ANCHOR_CELLS.items():
            color = FIXED_COLORS[label]
            board_state[pos] = color
        prev_cells = empty_cells

        for move in range(1, 21):
            img_path = img_dir / f"{game}_{move:02d}.jpg"
            board = load_board(img_path)
            curr_cells = extract_cells(board, boxes)
            scores = detect_diff(prev_cells, curr_cells)

            free_pairs = ((fst, snd) for fst, snd in adj_pairs if coords[fst] not in board_state and coords[snd] not in board_state)
            top_cells = max(free_pairs, key=lambda pair: scores[pair[0]] + scores[pair[1]],default=None,)

            new_cells = {}
            for cell_id in top_cells:
                cell_image = curr_cells[cell_id]
                color = detect_color(cell_image, template_hues)
                new_cells[cell_id] = color

            points = score_move(board_state, new_cells)
            out_path = out_dir / f"{img_path.stem}.txt"
            move_output = writetxt_move(new_cells, points)
            out_path.write_text(move_output, encoding="utf-8")

            # if img_path.name == "1_20.jpg":
            #     title = f"Tabla de joc - {img_path.name}"
            #     grid = draw_grid(board, boxes, highlighted_cells=new_cells)
            #     cv.imwrite(str(base_dir / f"{img_path.stem}_grid.png"), grid)
            #     cv.namedWindow(title, cv.WINDOW_NORMAL)
            #     cv.resizeWindow(title, 640, 640)
            #     cv.imshow(title, grid)
            #     cv.waitKey(0)
            #     cv.destroyWindow(title)

            for cell_id, color in new_cells.items():
                pos = coords[cell_id]
                board_state[pos] = color
            prev_cells = curr_cells

        print(f"Game {game}: saved 20 moves in {out_dir.name}.")

    match_score_boards(img_dir.parent / "table-scor", out_dir, base_dir / "imagini_auxiliare", No_games)


if __name__ == "__main__":
    main()
