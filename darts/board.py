"""Regulation dartboard geometry (mm, from the centre) and the score of any point."""
import numpy as np

ORDER = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]   # clockwise from the top
R_BULL, R_OUTER_BULL = 6.35, 15.9
R_TREBLE_IN, R_TREBLE_OUT = 99.0, 107.0
R_DOUBLE_IN, R_DOUBLE_OUT = 162.0, 170.0


def score(x, y):
    """Vectorised score for points (x right, y up). Off the board scores 0."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    r = np.hypot(x, y)
    ang = (np.degrees(np.arctan2(x, y)) + 9) % 360          # 0 deg = straight up, clockwise; 20 spans -9..9
    seg = np.array(ORDER)[(ang // 18).astype(int) % 20]
    s = np.where(r <= R_BULL, 50, np.where(r <= R_OUTER_BULL, 25, seg))
    mult = np.where((r >= R_TREBLE_IN) & (r <= R_TREBLE_OUT), 3, np.where((r >= R_DOUBLE_IN) & (r <= R_DOUBLE_OUT), 2, 1))
    s = np.where(r <= R_OUTER_BULL, s, s * mult)
    return np.where(r > R_DOUBLE_OUT, 0, s)


def grid(half: float = 200.0, step: float = 1.0):
    ax = np.arange(-half, half + step / 2, step)
    X, Y = np.meshgrid(ax, ax)          # Y increases with row index; flip when plotting
    return ax, X, Y, score(X, Y)
