"""Matched blink decoder on a simulated tree with known truth: glow, reflections, overexposure, slips, two strands."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import blinkdecode  # noqa: E402
import blinkmap  # noqa: E402

W, H, SYM, OFFSET = 2160, 3840, 133.0, 5000.0


def tree(n, turns, phase):
    """Pixel position and front/back of a strand wound round a cone, with some wobble."""
    rng = np.random.default_rng(int(phase * 10) + n)
    t = np.linspace(0.03, 0.95, n)
    a = 2 * np.pi * turns * t + phase
    r = 850 * (1 - t) + 40
    x = W / 2 + r * np.cos(a) + rng.normal(0, 25, n)
    y = 3500 - 3100 * t + rng.normal(0, 25, n)
    return np.column_stack([x, y]), np.sin(a) > -0.15


def scan(seed=0, strands=(300,), noise=6.0, glow=4, mirror=0.0, slip=0.0, mixed=0.0, gain=300.0):
    """-> (tracks, schedule, truth {global: (x, y)} of the visible LEDs)."""
    rng = np.random.default_rng(seed)
    parts = [tree(c, max(1, round(9 * c / 300)), 2 * math.pi * k / len(strands)) for k, c in enumerate(strands)]
    pos, vis = np.vstack([p for p, _ in parts]), np.concatenate([v for _, v in parts])
    vis &= rng.random(len(vis)) < 0.85
    sch = blinkmap.build_schedule([{"name": chr(65 + k), "count": c} for k, c in enumerate(strands)],
                                  symbol_ms=SYM, repeats=3, pilot_symbols=8, t0_epoch_ms=20000.0, groups=4)
    G, P, R = sch["groups"], sch["symbols_per_repeat"], sch["repeats"]
    book = blinkmap.make_codebook(sch["group_size"])
    tracks = []

    def light(gi, ts):
        k = np.floor((ts - blinkmap.group_t0(sch, gi % G)) / SYM).astype(int)
        on = np.zeros(len(ts))
        ok = (k >= 0) & (k < R * P)
        on[ok] = book[gi // G][k[ok] % P]
        return on

    def add(gi, x, y, amp, other=None, slide_to=None):
        g = gi % G
        t0 = blinkmap.group_t0(sch, g)
        ts = np.arange(t0 - SYM, t0 + (R * P + 1) * SYM, 40.0) + rng.normal(0, 3, 1)
        s = light(gi, ts)
        if slide_to is not None:                                  # the disc slides to another bulb half way
            s = np.where(ts > t0 + 0.5 * R * P * SYM, light(slide_to, ts), s)
        if other is not None:
            s = s + 0.8 * light(other, ts)
        v = np.clip(12 + amp * s + rng.normal(0, noise, len(ts)), 0, 255)
        tracks.append({"x": x, "y": y, "group": g, "samples": np.column_stack([ts - OFFSET, v.round()]).tolist()})

    seen = np.nonzero(vis)[0]
    for gi in seen:
        x, y = pos[gi]
        peers = [j for j in seen if j != gi and j % G == gi % G]
        amp = gain * rng.uniform(0.35, 1.0)
        u = rng.random()
        if u < slip:
            add(gi, x, y, amp, slide_to=int(rng.choice(peers)))
        elif u < slip + mixed:
            add(gi, x, y, amp, other=int(rng.choice(peers)))
        else:
            add(gi, x, y, amp)
        for _ in range(rng.integers(0, glow + 1)):
            a, r = rng.uniform(0, 2 * np.pi), rng.uniform(15, 70)
            add(gi, x + r * np.cos(a), y + r * np.sin(a), amp * rng.uniform(0.08, 0.5))
        if rng.random() < mirror:                                 # a picture frame on the wall
            add(gi, W - 60 - 0.1 * x, y, amp * rng.uniform(0.2, 0.6))
    order = rng.permutation(len(tracks))
    return [tracks[i] for i in order], sch, {int(i): pos[i] for i in seen}


def grade(rows, truth, tol=120.0):
    wrong = [r["global"] for r in rows if r["global"] not in truth
             or math.dist((r["x"], r["y"]), truth[r["global"]]) > tol]
    return len(rows) - len(wrong), wrong


CASES = {"clean": {}, "two_strands": {"strands": (300, 300)}, "mirror": {"mirror": 0.25}, "noisy": {"noise": 28.0},
         "overexposed": {"gain": 900.0}, "slips": {"slip": 0.15}, "mixed": {"mixed": 0.15},
         "uneven": {"strands": (50, 100, 300, 7, 200)}, "six": {"strands": (300,) * 6},
         "everything": {"strands": (300, 300), "noise": 18.0, "mirror": 0.15, "slip": 0.08, "mixed": 0.08, "gain": 500.0}}


@pytest.mark.parametrize("name", CASES)
def test_simulated_tree(name):
    good = bad = visible = strict = 0
    for seed in range(1 if name == "six" else 3):
        tracks, sch, truth = scan(seed, **CASES[name])
        info = {}
        rows = blinkdecode.decode(tracks, sch, OFFSET, W, H, info)
        g, wrong = grade(rows, truth)
        good, bad, visible, strict = good + g, bad + len(wrong), visible + len(truth), strict + info["strict_decoded"]
    print(f"{name}: visible {visible}, right {good}, wrong {bad}, old decoder {strict}")
    assert bad <= 0.01 * visible
    assert good >= (0.75 if name in ("slips", "mixed", "everything") else 0.93) * visible
    assert good > strict


def test_noise_gives_no_bulbs():
    tracks, sch, _ = scan(1)
    rng = np.random.default_rng(0)
    for t in tracks:
        for s in t["samples"]:
            s[1] = float(rng.uniform(0, 255))
    assert blinkdecode.decode(tracks, sch, OFFSET, W, H, {}) == []


def test_bad_input_is_ignored():
    tracks, sch, truth = scan(2)
    n = len(blinkdecode.decode(tracks, sch, OFFSET, W, H, {}))
    junk = [{"x": 1, "y": 1, "group": 9, "samples": []}, {"x": 1, "y": 1, "group": 0, "samples": None},
            {"x": 5, "y": 5, "group": 0, "samples": [[0, 1], [1, None]]}]
    assert abs(len(blinkdecode.decode(tracks + junk, sch, OFFSET, W, H, {})) - n) <= 1
    assert blinkdecode.decode([], sch, OFFSET, W, H, {}) == []
