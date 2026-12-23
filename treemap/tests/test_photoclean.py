"""AI cleanup: reflections outside the tree outline are left out, unless that makes the map worse."""
import csv
import json
import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as app_mod  # noqa: E402
import llm  # noqa: E402
import photoclean  # noqa: E402
from test_camera_angles import COUNTS, NAMES, scan  # noqa: E402

KW = dict(threshold=40.0, mirror=False, camera_distance=1.0, node_counts=COUNTS)
Ctl0 = next(c for c in vars(app_mod).values() if isinstance(c, type) and "ai_cleanup" in vars(c))


def hull(v, grow=1.06):
    p = np.array([(r["x"], r["y"]) for r in v["rows"]], np.float32)
    h = cv2.convexHull(p)[:, 0]
    return np.clip(((h - h.mean(0)) * grow + h.mean(0)) / [v["frame_w"], v["frame_h"]], 0, 1)


def scene(fakes=22):
    """Clean views, their outlines, and the same views with `fakes` lights of the back seen in a window."""
    _, views = scan([0, 95, 150, 250], (2, -2, 3, 0), wrong=0, seed=1)
    outlines = {v["name"]: {"outline": hull(v), "nearby": ["window"]} for v in views}
    rng = np.random.default_rng(4)
    back = views[2]
    have = {(r["node"], r["index"]) for r in back["rows"]}
    free = [(n, i) for n in "AB" for i in range(150) if (n, i) not in have]
    pick = [free[j] for j in rng.permutation(len(free))[:fakes]]
    back["rows"] = back["rows"] + [{"node": n, "index": i, "x": 2000 + rng.uniform(-60, 60),
                                    "y": 2000 + rng.uniform(-250, 250), "peak": 180.0} for n, i in pick]
    return views, outlines, set(pick)


def reply(outlines, **over):
    return json.dumps({"photos": [{"view": v, "outline": (over.get(v, o["outline"]) * 1000).round().tolist(),
                                   "nearby": ["dark window"]} for v, o in outlines.items()]})


@pytest.fixture
def ctl(tmp_path, monkeypatch):
    views, outlines, fakes = scene()

    class Ctl(Ctl0):
        def __init__(self):
            self.captures_dir, self.coords_path = tmp_path, tmp_path / "tree_coords.csv"
            self.secrets_path = tmp_path / "secrets.json"
            self._coords_gen, self.solved, self.lock = 0, None, threading.RLock()

        def get_config(self):
            return {"threshold": 40.0, "nodes": [{"name": k, "count": n} for k, n in COUNTS.items()]}

        def _llm_creds(self):
            return "k", "m"

        def _reapply_refine(self):
            return 0
    for v in views:
        write(tmp_path, v)
        cv2.imwrite(str(tmp_path / f"{v['name']}_frame.jpg"), np.full((640, 360, 3), 60, np.uint8))
    c = Ctl()
    c.sent, c.answer, c.outlines, c.fakes = [], reply(outlines), outlines, fakes

    def call(key, model, system, messages, **kw):
        c.sent.append(messages)
        return c.answer
    monkeypatch.setattr(llm, "call_claude", call)
    return c


def write(folder, v):
    with open(folder / f"{v['name']}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("node,index,x,y,peak,width,height".split(","))
        w.writerows([r["node"], r["index"], r["x"], r["y"], r["peak"], 2160, 3840] for r in v["rows"])


def test_plan_finds_only_the_fakes():
    views, outlines, fakes = scene()
    drop, _, ignored = photoclean.plan(views, outlines)
    assert not ignored and drop["back"] == fakes and not any(drop[v] for v in NAMES if v != "back")
    before, after = photoclean.compare(views, drop, **KW)
    assert photoclean.no_worse(before, after)
    assert not photoclean.no_worse(0.03, 0.034) and not photoclean.no_worse(0.008, 0.035)


def test_wrong_outline_is_ignored():
    views, outlines, _ = scene()
    outlines["front"]["outline"] = np.array([(.45, .3), (.5, .3), (.55, .5), (.55, .6), (.5, .7), (.45, .5)])
    drop, _, ignored = photoclean.plan(views, outlines)
    assert ignored == ["front"] and "front" not in drop and drop["back"]


def test_cleanup_applies_and_undoes(ctl):
    raw = (ctl.captures_dir / "back.csv").read_bytes()
    r = ctl.ai_cleanup(40, False)
    assert r["used"] and r["removed"] == len(ctl.fakes) and r["build"]["left_out"] == len(ctl.fakes)
    assert (ctl.captures_dir / "back.csv").read_bytes() == raw                 # scans are never changed
    assert cv2.imread(str(ctl.captures_dir / "back_cleanup.jpg")) is not None
    assert sum(b["type"] == "image" for b in ctl.sent[0][0]["content"]) == 4
    assert ctl.solve(40, False, "views")["left_out"] == len(ctl.fakes)         # a plain rebuild keeps it
    assert ctl.ai_cleanup_undo(40, False)["build"]["left_out"] == 0


def test_rescan_voids_the_list(ctl):
    ctl.ai_cleanup(40, False)
    p = ctl.captures_dir / "back.csv"
    os.utime(p, ns=(p.stat().st_mtime_ns + 10 ** 9,) * 2)
    assert ctl.solve(40, False, "views")["left_out"] == 0


def test_nothing_changes_when_the_map_gets_worse(ctl, monkeypatch):
    monkeypatch.setattr(photoclean, "compare", lambda *a, **k: (0.03, 0.034))
    r = ctl.ai_cleanup(40, False)
    assert not r["used"] and r["removed"] and r["build"] is None
    assert not (ctl.captures_dir / photoclean.FILE).exists() and not ctl.coords_path.exists()


@pytest.mark.parametrize("answer", ["sorry", "[]", '{"photos": 3}', '{"photos": [{"view": "front", "outline": [[1, 2]]}]}',
                                    '{"photos": [{"view": "front", "outline": "x"}, 4]}'])
def test_unusable_answers(ctl, answer):
    ctl.answer = answer
    with pytest.raises(Exception) as e:
        ctl.ai_cleanup(40, False)
    assert "outlines could not be read" in str(getattr(e.value, "detail", e.value))
    assert not (ctl.captures_dir / photoclean.FILE).exists()
