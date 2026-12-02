import cv2 as cv

from detect_color import COLORS
from score_board_grid import (
    extract_score_board,
    get_marker_hues,
    grid_centers,
    read_score_board,
    score_grid_lines,
)


def cumulative_scores(results_dir, game):
    player1 = [0] * len(COLORS)
    player2 = [0] * len(COLORS)
    scores = {}

    for move in range(1, 21):
        filename = f"{game}_{move:02d}"
        path = results_dir / f"{filename}.txt"
        lines = path.read_text(encoding="utf-8").splitlines()

        if move % 2 == 1:
            active = player1
        else:
            active = player2

        for w in lines[2].split():
            if w != "-":
                color_index = COLORS.index(w[-1])
                active[color_index] += int(w[:-1])
        scores[f"{filename}.jpg"] = tuple(active)

    return scores


def read_photo_scores(photo_dir, aux_dir):
    img = cv.imread(str(aux_dir / "tabla_scor_1.jpg"))
    empty = extract_score_board(img)
    img = cv.imread(str(aux_dir / "tabla_scor_2.jpg"))
    zero = extract_score_board(img)

    lines = score_grid_lines(empty)

    xs, ys = lines
    centers = grid_centers(xs, ys)
    marker_hues = get_marker_hues(zero, centers)
    photo_scores = {}
    for path in sorted(photo_dir.glob("*.jpg")):
        img = cv.imread(str(path))
        board = extract_score_board(img)
        vector = read_score_board(board, centers, marker_hues)
        photo_scores[path.name] = vector

    return photo_scores


def match_score_boards(photo_dir, results_dir, aux_dir, no_games):
    print("Matching score board photos to moves...", flush=True)
    photo_scores = read_photo_scores(photo_dir, aux_dir)

    mappings = {}
    for game in range(1, no_games + 1):
        scores = cumulative_scores(results_dir, game)

        lines = []
        for move_name, vector in scores.items():
            matches = []
            for photo_name, photo_vector in photo_scores.items():
                if photo_vector == vector:
                    matches.append(photo_name)

            photo_name = matches[0] if matches else "-"
            lines.append(f"{move_name}\t{photo_name}")


        mappings[game] = lines

    for game, lines in mappings.items():
        path = results_dir / f"{game}_mapare_table_scor.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Game {game}: saved {len(lines)} score board matches in {path.name}.")
