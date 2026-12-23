"""Scan coach: facts and rules from saved scans, handling of Claude's reply.  No network."""
import csv
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as app_mod  # noqa: E402
import blinkmap  # noqa: E402
import coach  # noqa: E402
import llm  # noqa: E402
from test_blinkdecode import H, OFFSET, W, scan  # noqa: E402

A, B = {"name": "A", "count": 300}, {"name": "B", "count": 300}


def save(d, view, leds):
    with open(d / f"{view}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(blinkmap.CSV_HEADER)
        for n, i in leds:
            w.writerow([n, i, 500 + i, 1000 + 5 * i, 200.0, W, H])


def test_strand_added_after_the_scan(tmp_path):
    for v in ("front", "right"):
        save(tmp_path, v, [("A", i) for i in range(0, 300, 2)])
    save(tmp_path, "back", [(n, i) for n in "AB" for i in range(1, 300, 2)])
    f = coach.facts(tmp_path, [A, B], 40)
    assert (f["never_seen"], f["seen_from_2_or_more_sides"]) == (150, 150)
    got = {r["view"]: r for r in coach.rules(f)}
    assert set(got) == {"front", "right", "left"} and all(r["must"] for r in got.values())
    assert "strand B" in got["front"]["why"] and "not been scanned" in got["left"]["why"]


def test_complete_scan_is_ready(tmp_path):
    for k, v in enumerate(coach.VIEW_ORDER):
        save(tmp_path, v, [("A", i) for i in range(300) if (i // 10 + k) % 4 < 2])
    f = coach.facts(tmp_path, [A], 40)
    assert f["never_seen"] == 0 and coach.rules(f) == [] and coach.offline(f)["ready"]


def test_gap_points_to_the_side_that_sees_its_neighbours(tmp_path):
    for v in coach.VIEW_ORDER:
        save(tmp_path, v, [("A", i) for i in range(100)] + ([("A", i) for i in range(160, 300)] if v == "back" else []))
    f = coach.facts(tmp_path, [A], 40)
    assert f["longest_never_seen_runs"] == [{"strand": "A", "from": 100, "to": 159, "lights": 60, "of_4_neighbours_seen_from":
                                             {"front": 2, "right": 2, "back": 4, "left": 2}}]
    assert coach.rules(f)[0]["view"] == "back"


def test_claude_cannot_drop_a_must_or_invent_a_side():
    must = [{"view": "left", "why": "x", "how": "", "must": True}]
    r = coach.merge(must, {"ready": True, "summary": "All good", "tips": "no list",
                           "next": [{"view": "top"}, "junk", {"view": "left", "how": "Move the chair"}, {"view": "Back", "why": "window"}]})
    assert r["ready"] is False and [n["view"] for n in r["next"]] == ["left", "back"]
    assert r["next"][0]["how"] == "Move the chair" and r["tips"] == []
    assert coach.merge([], {"next": None})["next"] == []


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """A key in the developer's shell must never turn a test into a real request."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    def blocked(*a, **k):
        raise AssertionError("test tried to reach the network")
    monkeypatch.setattr(llm.requests, "post", blocked)


@pytest.fixture
def client(tmp_path):
    a = app_mod.create_app(config_path=tmp_path / "config.json", captures_dir=tmp_path / "captures",
                           coords_path=tmp_path / "tree_coords.csv", background=False)
    (tmp_path / "captures").mkdir(exist_ok=True)
    c = TestClient(a)
    cfg = c.get("/api/config").json()
    cfg["nodes"] = [dict(A, ip="127.0.0.1"), dict(B, ip="127.0.0.1", start=300)]
    assert c.post("/api/config", json=cfg).status_code == 200
    return c


def finish(tmp_path, view):
    """A simulated blink scan saved through the real finish step."""
    tracks, sch, truth = scan(3, strands=(300, 300))
    s = blinkmap.BlinkSession([A, B], lambda *a, **k: None, symbol_ms=133, repeats=3, pilot_symbols=8, groups=4)
    s.player.schedule = sch
    res = s.finish({"view": view, "tracks": tracks, "frame_w": W, "frame_h": H, "clock_offset_ms": OFFSET},
                   tmp_path / "captures")
    return res, truth


def test_blink_scan_to_coach(tmp_path, client, monkeypatch):
    res, truth = finish(tmp_path, "front")
    assert res["saved"] and res["found"] >= 0.9 * len(truth)
    json.dumps(res)
    r = client.post("/api/scan/coach").json()                       # no key: rules only
    assert r["source"] == "rules" and [n["view"] for n in r["next"]] == ["right", "back", "left"]
    d = r["facts"]["views"]["front"]
    assert d["found"] == res["found"] and d["found_per_strand"]["B"] > 50 and d["overexposed_fraction"] is not None

    monkeypatch.setattr(llm, "load_key", lambda p: "test")
    sent = {}

    def fake(key, model, system, messages, **kw):
        sent["content"] = messages[0]["content"]
        return '{"ready": true, "summary": "Fine", "next": [], "tips": ["Close the curtain"]}'
    monkeypatch.setattr(llm, "call_claude", fake)
    r = client.post("/api/scan/coach").json()
    assert r["source"] == "claude" and not r["ready"] and len(r["next"]) == 3 and r["tips"] == ["Close the curtain"]
    assert [c["type"] for c in sent["content"]] == ["text", "image", "text"]

    def down(*a, **k):
        raise llm.LLMError("offline")
    monkeypatch.setattr(llm, "call_claude", down)
    r = client.post("/api/scan/coach").json()
    assert r["source"] == "rules" and "offline" in r["note"]
