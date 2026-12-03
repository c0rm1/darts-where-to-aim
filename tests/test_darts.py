import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from darts.board import score
from darts.model import best_aim, fit_sigma_mle, posterior_sigma, sigma_for_average, three_dart_average


def test_board_scores():
    assert score(0, 103) == 60 and score(0, 166) == 40 and score(0, 0) == 50 and score(0, 10) == 25
    assert score(103, 0) == 18 and score(0, -103) == 9 and score(0, 180) == 0 and score(-103, 0) == 33   # 11 treble on the left


def test_expected_score_of_a_perfect_thrower_is_the_board():
    b = best_aim(1.0)
    assert b["best"] > 55 and abs(b["aim_y"] - 103) <= 2 and abs(b["aim_x"]) <= 1


def test_good_players_aim_at_t20_and_poor_ones_do_not():
    assert abs(best_aim(8)["aim_x"]) < 3
    far = best_aim(30); assert far["aim_y"] < 0 and far["best"] > far["t20"]


def test_average_inverts():
    s = sigma_for_average(60.0); assert abs(three_dart_average(s) - 60) < 0.5


def test_mle_sigma():
    rng = np.random.default_rng(0); xy = rng.normal(0, 20, (5000, 2)) + np.array([0, 103])
    assert abs(fit_sigma_mle(xy) - 20) < 0.5


def test_posterior_concentrates_on_truth():
    rng = np.random.default_rng(1); d = rng.normal(0, 30, (80, 2)) + np.array([0, 103])
    s, p = posterior_sigma(score(d[:, 0], d[:, 1]))
    assert abs((s * p).sum() - 30) < 6
