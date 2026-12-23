"""Build 3D from hand-held sides: the camera was not at exact quarter turns and leaned a little."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import app as app_mod  # noqa: E402
import solve_3d  # noqa: E402

NAMES = ["front", "right", "back", "left"]
COUNTS = {"A": 150, "B": 150}


def scan(angles, rolls=(0, 0, 0, 0), noise=0.004, wrong=0.02, seed=0, D=1.6, names=NAMES):
    """(true positions, views): every side sees the lights on its half of the tree, some misread."""
    rng = np.random.default_rng(seed)
    P = []
    for turns in (7, 9):
        a = np.linspace(0, 1, 150)
        rad = .3 * (1.05 - a) * (0.75 + .25 * np.sin(a * 40))
        P.append(np.column_stack([rad * np.cos(a * turns * 6.283), rad * np.sin(a * turns * 6.283), a]))
    P = np.vstack(P)
    views = []
    for name, ang, roll in zip(names, angles, rolls):
        ph, ro = np.radians(ang), np.radians(roll)
        toward = P[:, 0] * np.sin(ph) - P[:, 1] * np.cos(ph)
        k = (D - toward) / D
        h, z = (P[:, 0] * np.cos(ph) + P[:, 1] * np.sin(ph)) / k, (P[:, 2] - .5) / k
        h, z = h * np.cos(ro) - z * np.sin(ro), h * np.sin(ro) + z * np.cos(ro)
        px = np.column_stack([1080 + 2400 * h, 1920 - 2400 * z]) + rng.normal(0, noise * 2400, (300, 2))
        bad = rng.random(300) < wrong
        px[bad] = np.column_stack([rng.uniform(500, 1600, 300), rng.uniform(700, 3100, 300)])[bad]
        rows = [{"node": "AB"[i // 150], "index": i % 150, "x": px[i, 0], "y": px[i, 1], "peak": 200.0}
                for i in range(300) if toward[i] > -.08 and rng.random() < .9]
        views.append({"name": name, "angle_deg": float(solve_3d.VIEW_ANGLES[name]), "rows": rows,
                      "frame_w": 2160, "frame_h": 3840})
    return P, views


def error(res, P):
    """Median distance to the truth, after the best turn, size and shift (a map has no absolute ones)."""
    Q = np.column_stack([res["x"], res["y"], res["z"]])
    ok = res["nviews"] >= 2
    A, B = Q[ok] - Q[ok].mean(0), P[ok] - P[ok].mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return float(np.median(np.linalg.norm(A @ R * (S.sum() / (A ** 2).sum()) - B, axis=1)))


@pytest.mark.parametrize("seed", range(3))
def test_measures_where_the_person_stood(seed):
    true = [0, 97, 150, 248]
    P, views = scan(true, (3, -2, 4, -3), seed=seed)
    kw = dict(threshold=40.0, camera_distance=1.0, node_counts=COUNTS)
    res = solve_3d.solve_captures(views, **kw)
    old = solve_3d.solve_views(views, verbose=False, fix_angles=True, **kw)
    assert res["angles_measured"]
    assert np.abs(res["angles_deg"] - true).max() < 10, res["angles_deg"]
    assert error(res, P) < 0.7 * error(old, P), (error(res, P), error(old, P))


def lean(res, P):
    """How far the map's vertical is off the true one, in degrees."""
    Q = np.column_stack([res["x"], res["y"], res["z"]])
    ok = res["nviews"] >= 2
    A, B = Q[ok] - Q[ok].mean(0), P[ok] - P[ok].mean(0)
    U, _, Vt = np.linalg.svd(A.T @ B)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


@pytest.mark.parametrize("rolls", [(0, 0, 0, 0), (3, -2, 4, -3), (2, 2, 2, 2), (-3, 1, 0, 3)])
@pytest.mark.parametrize("seed", range(2))
def test_map_stands_upright(rolls, seed):
    P, views = scan([0, 97, 150, 248], rolls, seed=seed)
    res = solve_3d.solve_captures(views, 40.0, False, 1.0, COUNTS)
    assert res["angles_measured"] and lean(res, P) < 4, lean(res, P)


def test_exact_quarter_turns_are_not_made_worse():
    P, views = scan([0, 90, 180, 270], seed=5)
    kw = dict(threshold=40.0, camera_distance=1.0, node_counts=COUNTS)
    res, old = solve_3d.solve_captures(views, **kw), solve_3d.solve_views(views, verbose=False, fix_angles=True, **kw)
    assert error(res, P) <= error(old, P) + 0.004, (error(res, P), error(old, P))


def test_two_sides_keep_quarter_turns():
    _, views = scan([0, 75], names=NAMES[:2])
    res = solve_3d.solve_captures(views, camera_distance=1.0, node_counts=COUNTS)
    assert not res["angles_measured"] and np.allclose(res["angles_deg"], [0, 90])


def test_impossible_angles_fall_back():
    _, views = scan([0, 90, 180, 270])
    views[1]["rows"], views[3]["rows"] = views[3]["rows"], views[1]["rows"]      # walked the wrong way round
    res = solve_3d.solve_captures(views, camera_distance=1.0, node_counts=COUNTS)
    assert np.isfinite(res["x"]).all() and len(res["x"]) == 300
    if res["angles_measured"]:
        assert np.abs(res["angles_deg"] - [0, 90, 180, 270]).max() <= 44


def test_api_reports_angles(tmp_path, monkeypatch):
    _, views = scan([0, 97, 150, 248])

    class Ctl:
        captures_dir, coords_path = tmp_path, tmp_path / "tree_coords.csv"
        _coords_gen, solved = 0, None
        lock = __import__("threading").RLock()

        def get_config(self):
            return {"nodes": [{"name": k, "count": n} for k, n in COUNTS.items()]}

        def _reapply_refine(self):
            return 0
    for v in views:
        with open(tmp_path / f"{v['name']}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow("node,index,x,y,peak,width,height".split(","))
            w.writerows([r["node"], r["index"], r["x"], r["y"], r["peak"], 2160, 3840] for r in v["rows"])
    cls = next(c for c in vars(app_mod).values() if isinstance(c, type) and "solve" in vars(c) and "coords_json" in vars(c))
    r = cls.solve(Ctl(), 40, False, "views")
    assert r["count"] == 300 and set(r["angles"]) == set(NAMES) and abs(r["angles"]["back"] - 150) < 10
    assert cls.solve(Ctl(), 40, False, None)["angles"] is None
