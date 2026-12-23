"""Recorded hand-held scan -> decoder: drifting picture, parallax, a warm string that is always on, a dead strand."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import blinkmap  # noqa: E402
import offline_api  # noqa: E402
import videodecode  # noqa: E402

W, H, FPS, N = 540, 960, 30, 40


def record(folder, counts=(N, N), dead=(), late=0.0, drift=1.0):
    """A synthetic recording; returns {global id: (x, y) in the middle group's first picture}."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(3)
    nodes = [{"name": chr(65 + i), "ip": "127.0.0.1", "count": c} for i, c in enumerate(counts)]
    sch = blinkmap.build_schedule(nodes, symbol_ms=133.0, repeats=3, pilot_symbols=8, t0_epoch_ms=1_001_500.0, groups=2)
    n, G = sch["n"], sch["groups"]
    wall = cv2.GaussianBlur(rng.integers(20, 120, (H + 200, W + 200)).astype(np.uint8), (0, 0), 2.0)
    wall = cv2.normalize(wall, None, 10, 110, cv2.NORM_MINMAX)
    a = np.linspace(0, 1, n)
    led = np.column_stack([W * (.5 + .3 * np.sin(a * 50) * (1.1 - a)), H * (.88 - .75 * a)])
    warm = np.column_stack([rng.uniform(.2, .8, 60) * W, rng.uniform(.1, .9, 60) * H])
    owner = np.repeat(np.arange(len(counts)), counts)
    P, book = sch["symbols_per_repeat"], blinkmap.make_codebook(sch["group_size"])
    total = blinkmap.total_ms(sch) + 2500
    vw = cv2.VideoWriter(str(folder / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    shift = lambda ms: drift * np.array([22 * np.sin(ms / 5200.0), -28 * ms / total])       # noqa: E731
    for i in range(int(total * FPS / 1000)):
        ms = i * 1000.0 / FPS
        d = shift(ms)
        M = np.float32([[1, 0, d[0] - 100], [0, 1, d[1] - 100]])
        img = cv2.cvtColor(cv2.warpAffine(wall, M, (W, H)), cv2.COLOR_GRAY2BGR)
        for p in warm + d * 1.15:                                      # nearer than the wall: moves more
            cv2.circle(img, tuple(int(round(v)) for v in p), 3, (60, 190, 255), -1, cv2.LINE_AA)
        for k in range(n):
            g, code = k % G, k // G
            t = (ms - late - (blinkmap.group_t0(sch, g) - 1_000_000.0)) / sch["symbol_ms"]
            on = 0
            if 0 <= t < 3 * P:
                on = book[code][int(t) % P]
            if on and owner[k] not in dead:
                p = led[k] + d * 1.15
                cv2.circle(img, tuple(int(round(v)) for v in p), 3, (255, 250, 240), -1, cv2.LINE_AA)
        vw.write(cv2.GaussianBlur(img, (0, 0), 0.8))
    vw.release()
    (folder / "meta.json").write_text(json.dumps(
        {"view": "front", "mode": "blink", "width": W, "height": H, "rec_start_epoch_ms": 1_000_000.0,
         "clock_offset_ms": 0.0, "schedule": sch, "frames": []}))
    home = min(range(G), key=lambda g: abs(g - (G - 1) / 2))
    at = shift(blinkmap.group_t0(sch, home) - 1_000_000.0 - 2 * sch["symbol_ms"])
    return {k: led[k] + at * 1.15 for k in range(n) if owner[k] not in dead}


def check(res, truth, share):
    err = [np.hypot(r["x"] - truth[r["global"]][0], r["y"] - truth[r["global"]][1]) if r["global"] in truth else 999
           for r in res["rows"]]
    assert len(err) >= share * len(truth), (len(err), res["stats"])
    assert sum(e > 8 for e in err) <= 1, sorted(err)[-5:]


def test_handheld_with_steady_string_and_late_clock(tmp_path):
    truth = record(tmp_path / "r", late=280.0)
    res = videodecode.decode(tmp_path / "r")
    check(res, truth, 0.85)
    assert abs(res["stats"]["clock_ms"] - 280) <= 60


def test_api_run_apply_and_dead_strand(tmp_path, monkeypatch):
    root = tmp_path / "media"
    truth = record(root / "rec1", dead=(1,))
    monkeypatch.setattr(offline_api, "_recordings_root", lambda: root)

    class Ctl:
        captures_dir = tmp_path / "captures"
        coords_path = None
    app = FastAPI()
    app.include_router(offline_api.make_router(Ctl()))
    c = TestClient(app)
    assert c.post("/api/offline/rec1/run").status_code == 200
    import time
    for _ in range(600):
        s = c.get("/api/offline/rec1/status").json()
        if s["state"] != "running":
            break
        time.sleep(0.1)
    assert s["state"] == "done", s
    a, b = s["stats"]["strands"]
    assert a["found"] >= 0.85 * N and b["found"] == 0
    check(json.loads((root / "rec1" / "result_offline.json").read_text()), truth, 0.85)
    r = c.post("/api/offline/rec1/apply", json={"view": "front"})
    assert r.status_code == 200, r.text
    cap = tmp_path / "captures"
    assert len((cap / "front.csv").read_text().splitlines()) == a["found"] + 1
    assert all(float(q.split(",")[4]) >= 100 for q in (cap / "front.csv").read_text().splitlines()[1:])
    assert all((cap / f).stat().st_size for f in ("front_frame.jpg", "front_overlay.png"))
    dbg = json.loads((cap / "blink_front_debug.json").read_text())
    assert dbg["saved"] and dbg["found"] == a["found"]
    import coach
    f = coach.facts(cap, [{"name": "A", "count": N}, {"name": "B", "count": N}], 40.0)
    assert f["views"]["front"]["scanned"]


def test_recording_without_schedule(tmp_path):
    record(tmp_path / "r", counts=(4,), drift=0)
    m = json.loads((tmp_path / "r" / "meta.json").read_text())
    del m["schedule"]
    (tmp_path / "r" / "meta.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="no blink schedule"):
        videodecode.decode(tmp_path / "r")
