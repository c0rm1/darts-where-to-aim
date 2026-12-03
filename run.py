"""Rebuild every number and figure (no downloads).    python run.py  ->  figures/*.png, results.json"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.spatial import cKDTree

from darts.board import ORDER, R_DOUBLE_IN, R_DOUBLE_OUT, R_OUTER_BULL, R_TREBLE_IN, R_TREBLE_OUT, score
from darts.model import best_aim, expected_map, posterior_sigma

ROOT = Path(__file__).parent; FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
NAVY, NIGHT, CHALK, ORANGE, BLUE, GREY = "#10223a", "#0c1522", "#e8edf5", "#ff5a1f", "#5aa9ff", "#8a97ab"
plt.rcParams.update({"figure.facecolor": NIGHT, "axes.facecolor": NAVY, "axes.edgecolor": GREY, "axes.labelcolor": CHALK,
                     "xtick.color": CHALK, "ytick.color": CHALK, "text.color": CHALK, "font.size": 11,
                     "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 160})


def outline(ax, col=CHALK, lw=.6):
    for r in (R_OUTER_BULL, R_TREBLE_IN, R_TREBLE_OUT, R_DOUBLE_IN, R_DOUBLE_OUT):
        ax.add_patch(Circle((0, 0), r, fill=False, color=col, lw=lw, alpha=.7))
    for k in range(20):
        a = np.radians(9 + 18 * k); ax.plot([R_OUTER_BULL * np.sin(a), R_DOUBLE_OUT * np.sin(a)], [R_OUTER_BULL * np.cos(a), R_DOUBLE_OUT * np.cos(a)], color=col, lw=lw, alpha=.5)
        b = np.radians(18 * k); ax.text(185 * np.sin(b), 185 * np.cos(b), str(ORDER[k]), ha="center", va="center", fontsize=8, color=col)
    ax.set_xlim(-200, 200); ax.set_ylim(-200, 200); ax.set_aspect("equal"); ax.axis("off")


def label_of(x, y):
    s = int(score(x, y)); r = np.hypot(x, y)
    if r <= R_OUTER_BULL:
        return "bull"
    seg = s // 3 if R_TREBLE_IN <= r <= R_TREBLE_OUT else s // 2 if R_DOUBLE_IN <= r <= R_DOUBLE_OUT else s
    zone = "T" if R_TREBLE_IN <= r <= R_TREBLE_OUT else "D" if R_DOUBLE_IN <= r <= R_DOUBLE_OUT else ("inner " if r < R_TREBLE_IN else "outer ")
    return f"{zone}{seg}"


def main():
    res = {}
    sig = np.arange(3, 81, 1.0)
    sweep = [best_aim(s) for s in sig]
    for b in sweep:
        b["avg_t20"] = 3 * b["t20"]; b["avg_best"] = 3 * b["best"]; b["gain_per_visit"] = 3 * (b["best"] - b["t20"]); b["where"] = label_of(b["aim_x"], b["aim_y"])
    res["sweep"] = sweep
    leave = next(b for b in sweep if "20" not in b["where"])
    res["t20_stops_being_best"] = {"sigma_mm": leave["sigma_mm"], "three_dart_average": round(leave["avg_t20"], 1), "moves_to": leave["where"]}
    print("T20 stops being the best aim at sigma", leave["sigma_mm"], "mm, a", round(leave["avg_t20"], 1), "average; best becomes", leave["where"])

    # headline: three players
    players = [("Tour pro", 8), ("Pub league", 25), ("Beginner", 55)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.6))
    for ax, (name, s) in zip(axs, players):
        xs, E = expected_map(s); b = best_aim(s)
        ax.imshow(E, extent=[xs[0], xs[-1], xs[0], xs[-1]], origin="lower", cmap="magma", vmin=0, vmax=E.max())
        outline(ax)
        ax.scatter([0], [103], marker="x", s=80, color=BLUE, lw=2.5, zorder=5)
        ax.scatter([b["aim_x"]], [b["aim_y"]], marker="*", s=320, color=ORANGE, edgecolor=NIGHT, zorder=6)
        ax.set_title(f"{name} (σ = {s} mm, ~{3 * b['t20']:.0f} avg)\nbest: {label_of(b['aim_x'], b['aim_y'])}, {3 * b['best']:.1f} per visit (T20: {3 * b['t20']:.1f})", fontsize=11)
    fig.suptitle("Expected score of every aim point. ★ = best aim, ✕ = treble 20", fontweight="bold", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .9)); fig.savefig(FIG / "where_to_aim.png"); plt.close(fig)

    # the path of the best aim
    fig, ax = plt.subplots(figsize=(6.4, 6.4)); outline(ax, GREY)
    pts = np.array([[b["aim_x"], b["aim_y"]] for b in sweep])
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=[b["avg_t20"] for b in sweep], cmap="plasma", s=26, zorder=5)
    cb = fig.colorbar(sc, ax=ax, fraction=.04); cb.set_label("3-dart average")
    ax.set_title("Where to aim as your average falls"); fig.tight_layout(); fig.savefig(FIG / "aim_path.png"); plt.close(fig)

    # gain from aiming right
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    avg = np.array([b["avg_t20"] for b in sweep]); gain = np.array([b["gain_per_visit"] for b in sweep])
    ax.plot(avg, gain, color=ORANGE, lw=2.5); ax.invert_xaxis()
    ax.set_xlabel("Your 3-dart average when you aim at treble 20"); ax.set_ylabel("Extra points per visit\nfrom aiming at the best spot")
    ax.set_title("The worse you are, the more aiming at T20 costs you"); ax.grid(color=GREY, alpha=.15)
    fig.tight_layout(); fig.savefig(FIG / "gain.png"); plt.close(fig)
    res["gain_examples"] = {f"{int(a)}_avg": round(float(np.interp(a, avg[::-1], gain[::-1])), 2) for a in (90, 60, 45, 35)}

    # Bayes: how many darts until we know your sigma?
    rng = np.random.default_rng(7); true_s = 25.0
    darts = rng.normal(0, true_s, (60, 2)) + np.array([0, 103]); obs = score(darts[:, 0], darts[:, 1])
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); post_summary = {}
    for n, col in ((6, GREY), (15, BLUE), (60, ORANGE)):
        s, p = posterior_sigma(obs[:n]); ax.plot(s, p, color=col, lw=2.2, label=f"after {n} darts")
        cdf = np.cumsum(p); post_summary[n] = {"mean": float((s * p).sum()), "ci90": (float(s[np.searchsorted(cdf, .05)]), float(s[np.searchsorted(cdf, .95)]))}
    ax.axvline(true_s, color=CHALK, ls=":", label="true σ = 25 mm"); ax.set_xlabel("σ (mm)"); ax.set_ylabel("Posterior probability")
    ax.set_title("Bayes: your accuracy from your scores alone"); ax.legend(); ax.grid(color=GREY, alpha=.15)
    fig.tight_layout(); fig.savefig(FIG / "bayes_sigma.png"); plt.close(fig)
    res["bayes"] = {"true_sigma": true_s, "posterior": post_summary}

    # kNN: "players with an average like yours aim here" from the sweep table (KD-tree, distance-weighted)
    tree = cKDTree(avg[:, None]); aims = pts
    def knn_aim(a, k=5):
        d, i = tree.query([[a]], k=k); w = 1 / (d[0] + 1e-9); return (aims[i[0]] * w[:, None]).sum(0) / w.sum()
    # leave-one-out CV for k
    cv = {}
    for k in (1, 3, 5, 9):
        err = []
        for j in range(len(avg)):
            d, i = tree.query([[avg[j]]], k=k + 1); i = i[0][1:]; dd = d[0][1:]; w = 1 / (dd + 1e-9)
            err.append(np.hypot(*((aims[i] * w[:, None]).sum(0) / w.sum() - aims[j])))
        cv[k] = float(np.mean(err))
    res["knn"] = {"loo_cv_mean_error_mm": cv, "example_45_avg": knn_aim(45).round(1).tolist()}
    (ROOT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    print(res["gain_examples"]); print(res["bayes"]); print(res["knn"])


if __name__ == "__main__":
    main()
