from find_pos_cells import cell_coords


DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))

def score_segment(board_state, pos, color):
    col, row = pos
    points = 0

    for dc, dr in DIRECTIONS:
        x, y = col + dc, row + dr
        while (x, y) in board_state and board_state[x, y] == color:
            points += 1
            x += dc
            y += dr

    return points


def score_move(board_state, new_cells):
    coords = cell_coords()
    points = {}

    for cell_id, color in new_cells.items():
        segment_points = score_segment(board_state, coords[cell_id], color)
        if segment_points:
            points[color] = points.get(color, 0) + segment_points

    return points
