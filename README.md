# Ingenious Board Game Analysis

Given a sequence of **Ingenious** game-board photos and a separate collection of scoreboard photos, the goal was to recover each tile's position and colors, calculate the points it earned, and find the photo showing the active player's cumulative score. I built the solution with **Python, OpenCV, and NumPy** for a computer vision course at the University of Bucharest.

## Example detection

![A rectified game board with cells 35 and 45 highlighted, alongside the matched scoreboard with its six markers outlined](docs/images/move-and-scoreboard.png)

*Game 1, move 20. The tile covers cells 35 (yellow) and 45 (orange) and earns one yellow point. The player's six cumulative scores match photo `0024.jpg`.*

## How I approached the problem

### 1. Align the board and locate its cells

I used an HSV mask to separate the blue board from the wooden background. From the contours in the mask, I selected the largest candidate quadrilateral and warped its four corners to a 1024 × 1024 square. This makes the cell positions comparable across camera angles.

![Source photo, binary HSV mask, and isolated game board](docs/images/board-hsv-mask.png)

*The panels show the original photo, the HSV mask, and the isolated board from left to right.*

I marked the six printed starting symbols once and used their positions to estimate the center and spacing of the staggered hex grid. Each of the 85 playable cells is represented by a 36 × 36 pixel patch centered on the symbol area, which reduces the influence of the cell borders.

![Six calibration anchors and the estimated center on the left, with numbered cell patches overlaid on a rectified board on the right](docs/images/hex-grid-calibration.png)

*The six fixed symbols anchor the numbered cell patches.*

### 2. Detect the newly placed tile

For each cell, I measured the mean absolute pixel difference between consecutive rectified photos. For the first move, I used a reference photo of the board before any tiles were placed. The detector adds the change scores for each **adjacent, unoccupied pair** and selects the highest-scoring pair. Adjacency enforces the shape of the tile, while the tracked board state rules out cells occupied on earlier turns.

### 3. Identify the symbols and score the move

I took the most common hue in each of the six symbol templates as its reference value. In a detected cell, bright, saturated pixels vote for the closest reference hue. Hue wraps around, so values near either end of the hue scale can still represent similar colors.

![Reference crops for the red, green, orange, blue, yellow, and purple symbols](docs/images/symbol-templates.png)

![Three views of the orange symbol showing the original patch, the binary mask, and the pixels used for voting](docs/images/symbol-hsv-filter.png)

*Above are the six reference symbols and an example of HSV filtering on an orange patch.*

For each new symbol, I counted consecutive symbols of the same color in all six hex-grid directions, stopping at an empty cell, a different color, or the edge of the board. I added the two new symbols to the tracked board state after scoring.

### 4. Read the scoreboards and match photos to moves

I recovered the scoreboard grid from the bright lines on a rectified photo of an empty scoreboard. A second reference photo, with all six markers at zero, provided one hue per color column. In each scoreboard photo, I counted matching pixels in a patch at the center of every grid cell. The row with the strongest match gives the score for that color.

![Thresholded empty scoreboard, grid overlay, and detected colored markers in three panels](docs/images/scoreboard-marker-detection.png)

*The panels show the grid line mask, the grid overlay, and the detected markers from left to right.*

I accumulated points separately for the two players using their alternating turns. A photo matches a move when **all six values** agree with the active player's totals after that turn. If multiple photos match, the program picks the first by filename. If none match, it records a dash.

## Reproducibility

The repository includes the training dataset used for the example above. With Python 3.14, OpenCV 5.0.0.93, and NumPy 2.5.3, run the [main script](src/main.py) to process the five training games and generate move scores and scoreboard matches.
