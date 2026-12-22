"""Two strands on one WLED controller, map completeness, Claude request handling. No hardware or network."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import app as app_mod  # noqa: E402
import blinkmap  # noqa: E402
import effects  # noqa: E402
import llm  # noqa: E402
import map_tree  # noqa: E402
import solve_3d  # noqa: E402
import wled  # noqa: E402

NODES = [{"name": "A", "ip": "10.0.0.9", "count": 300},
         {"name": "B", "ip": "10.0.0.9", "count": 300, "start": 300}]


class FakeWled:
    """Minimal WLED receiver: keeps 600 LEDs, counts how often a frame is shown."""
    def __init__(self):
        self.led = np.zeros((600, 4), np.uint8)
        self.shows = 0

    def sendto(self, pkt, addr):
        if addr[1] == 4048:                                    # DDP
            bpp = 4 if pkt[2] == 0x1B else 3
            off, n = int.from_bytes(pkt[4:8], "big"), int.from_bytes(pkt[8:10], "big")
            assert off % bpp == 0 and n == len(pkt) - 10
            data = np.frombuffer(pkt[10:], np.uint8).reshape(-1, bpp)
            self.led[off // bpp:off // bpp + len(data), :bpp] = data
            self.shows += pkt[0] & 1
        else:                                                  # DNRGB
            assert pkt[0] == wled.DNRGB
            first = pkt[2] << 8 | pkt[3]
            data = np.frombuffer(pkt[4:], np.uint8).reshape(-1, 3)
            self.led[first:first + len(data), :3] = data
            self.shows += 1

    def close(self):
        pass


@pytest.fixture
def dev(monkeypatch):
    d = FakeWled()
    monkeypatch.setattr(wled.socket, "socket", lambda *a, **k: d)
    return d


def lit(dev):
    return np.nonzero(dev.led.any(axis=1))[0].tolist()


def test_lighter_addresses_each_strand(dev):
    L = map_tree.Lighter(NODES, 21324, False)
    L.light(1, 5, (255, 255, 255))
    assert lit(dev) == [305]
    L.light(0, 5, (255, 255, 255))
    assert lit(dev) == [5]
    L.light_many(1, {0: (255, 0, 0), 299: (0, 255, 0)})
    assert lit(dev) == [300, 599]
    L.all_on((9, 9, 9))
    assert len(lit(dev)) == 600
    L.all_off()
    assert lit(dev) == []


@pytest.mark.parametrize("rgbw", [True, False])
def test_effect_frames_do_not_overwrite_each_other(dev, rgbw):
    c = {"node": np.array(["A"] * 300 + ["B"] * 300), "index": np.r_[np.arange(300), np.arange(300)]}
    out = effects.build_outputs(NODES, c, 21324, rgbw)
    rgb8 = np.zeros((600, 4 if rgbw else 3), np.uint8)
    rgb8[:, 0] = np.arange(600) % 251 + 1
    effects.send_frame(out, rgb8)
    assert (dev.led[:, 0] == rgb8[:, 0]).all()
    if rgbw:
        assert dev.shows == 1                                  # both strands appear in the same refresh
    effects.close_outputs(out)
    assert lit(dev) == []


def test_blink_codes_cover_both_strands(dev):
    p = blinkmap.BlinkPlayer(NODES, None, groups=4)
    p.lighter = map_tree.Lighter(NODES, 21324, False)
    for k in (0, p.pilot_symbols + 5, p.schedule["slot_symbols"] * 3 + p.pilot_symbols + 7):
        on = p._on_vector(k)
        p._send(on)
        assert lit(dev) == np.nonzero(on)[0].tolist()


def test_config_accepts_strands_and_rejects_overlap():
    cfg = app_mod.validate_config({"nodes": NODES}, {})
    assert cfg["nodes"] == NODES
    with pytest.raises(app_mod.ApiError, match="same LEDs"):
        app_mod.validate_config({"nodes": [NODES[0], dict(NODES[1], start=299)]}, {})


def write_views(d, seen_b):
    t = np.arange(300) / 300
    d.mkdir()
    for v, ang in solve_3d.VIEW_ANGLES.items():
        th = np.radians(ang)
        with open(d / f"{v}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(blinkmap.CSV_HEADER)
            for nm, ph, n in (("A", 0.0, 300), ("B", np.pi, seen_b)):
                r, a = 0.4 * (1 - t), 2 * np.pi * 8 * t + ph
                h = r * np.cos(a) * np.cos(th) + r * np.sin(a) * np.sin(th)
                for i in range(n):
                    w.writerow([nm, i, 360 + 900 * h[i], 1100 - 900 * t[i], 200, 720, 1280])


@pytest.mark.parametrize("joint", [False, True])
def test_unseen_end_of_strand_stays_in_map(tmp_path, joint):
    d = tmp_path / "cap"
    write_views(d, seen_b=280)
    counts = {"A": 300, "B": 300, "C": 50}                     # C was never seen: must not be invented
    if joint:
        views = solve_3d.views_from_captures(d)
        kw = dict(verbose=False, camera_distance=1.0, fix_angles=True)
        old, res = solve_3d.solve_views(views, **kw), solve_3d.solve_views(views, node_counts=counts, **kw)
    else:
        old, res = solve_3d.solve(d, verbose=False), solve_3d.solve(d, verbose=False, node_counts=counts)
    b = res["node"] == "B"
    assert (old["node"] == "B").sum() == 280                   # the tail used to be missing = dark
    assert b.sum() == 300 and (res["node"] == "A").sum() == 300 and not (res["node"] == "C").any()
    assert res["interp"][b][280:].all()
    assert (res["interp"][:580] == old["interp"]).all()        # LEDs that were seen are unaffected
    for k in "xyz":
        assert np.abs(res[k][:575] - old[k][:575]).max() < 0.02


class Resp:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body


def test_claude_reply_handling(monkeypatch):
    sent = []
    replies = [Resp({"error": {"message": "This model does not support the effort parameter."}}, 400),
               Resp({"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "hi"}],
                     "stop_reason": "end_turn"}),
               Resp({"content": [{"type": "thinking", "thinking": ""}], "stop_reason": "max_tokens"}),
               Resp({"content": [], "stop_reason": "refusal"})]

    def post(url, headers, json, timeout):
        sent.append(dict(json))
        return replies.pop(0)
    monkeypatch.setattr(llm.requests, "post", post)
    assert llm.call_claude("k", None, "s", [], effort="low") == "hi"
    assert "output_config" in sent[0] and "output_config" not in sent[1]
    assert sent[0]["max_tokens"] >= 8000
    with pytest.raises(llm.LLMError, match="cut off"):
        llm.call_claude("k", None, "s", [])
    with pytest.raises(llm.LLMError, match="declined"):
        llm.call_claude("k", None, "s", [])
