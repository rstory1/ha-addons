"""Ornaments: Claude's list becomes groups of lights, and scenes can name them."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import app as app_mod  # noqa: E402
import effects  # noqa: E402
import llm  # noqa: E402
import ornaments  # noqa: E402
import scene  # noqa: E402

W, H = 720, 1280


def tree(n=200):
    z = np.linspace(0, 1, n)
    th = np.radians(np.arange(n) * 47 % 360)
    r = 0.35 * (1 - z) + 0.02
    return {"node": np.array(["A", "B"] * (n // 2)), "index": np.arange(n) // 2,
            "x": r * np.cos(th), "y": r * np.sin(th), "z": z, "r": r, "theta": th}


def pixel(c, side):
    """Where a camera at the front / back sees every light."""
    s = 1 if side == "front" else -1
    return 360 + s * c["x"] * 1000, 1140 - c["z"] * 1000


def views(c):
    out = []
    for side in ("front", "back"):
        px, py = pixel(c, side)
        near = c["y"] < 0.05 if side == "front" else c["y"] > -0.05
        out.append({"name": side, "frame_w": W, "frame_h": H, "rows": [
            {"node": c["node"][i], "index": int(c["index"][i]), "x": px[i], "y": py[i]} for i in np.nonzero(near)[0]]})
    return out


def reply(*items):
    by = {}
    for view, name, x, y, color in items:
        by.setdefault(view, []).append({"name": name, "x": round(x / W * 1000), "y": round(y / H * 1000), "color": color})
    return {"photos": [{"view": v, "ornaments": o} for v, o in by.items()]}


def test_lights_are_the_nearest_ones_and_sides_merge():
    c = tree()
    f = ornaments.parse(reply(("front", "Football!", 540, 700, "#7a3b1e"), ("back", "football", 180, 700, "#7a3b1e"),
                              ("front", "red ball", 300, 1000, "#cc0000"), ("back", "red ball", 300, 300, "#cc0000"),
                              ("front", "cloud", 20, 20, "#ffffff")), ["front", "back"])
    out = ornaments.locate(f, views(c), c)
    names = [o["name"] for o in out]
    assert sorted(names) == ["football", "red ball", "red ball 2"], names          # off the tree: gone; far apart: two
    ball = next(o for o in out if o["name"].startswith("football"))
    assert set(ball["views"]) == {"front", "back"}
    n, i = ball["lights"][0]
    z = c["z"][(c["node"] == n) & (c["index"] == i)][0]
    assert abs(z - 0.44) < 0.05 and len(ball["lights"]) <= ornaments.MAX_LIGHTS


def test_bad_replies_are_left_out():
    f = ornaments.parse({"photos": [{"view": "front", "ornaments": [
        {"name": "ok", "x": 1, "y": 2, "color": "blue-ish"}, {"name": "", "x": 1, "y": 1}, {"name": "all", "x": 1, "y": 1},
        {"name": "far", "x": 2000, "y": 1}, {"name": "none"}, "x"]}, {"view": "roof", "ornaments": []}, 5]}, ["front"])
    assert [q["name"] for q in f] == ["ok"] and ornaments.parse([], ["front"]) == []
    assert ornaments.glow_color([120, 120, 120]) == [255, 190, 110]                 # gray: warm white
    r, g, b = ornaments.glow_color([90, 10, 10])
    assert r == 255 and g < 60 and b < 60


ORN = {"football": {"color": [255, 80, 0], "lights": [["A", 10], ["B", 10], ["A", 11]]},
       "red hat": {"color": [255, 0, 0], "lights": [["B", 50], ["A", 51]]}}


def show(layer, t=0.0):
    c = tree()
    rec, _ = scene.validate_recipe({"layers": [layer]}, None, ORN)
    scene.ACTIVE.set(rec)
    f = effects.render("scene", t, c)
    return {(str(n), int(i)) for n, i, v in zip(c["node"], c["index"], f.max(1)) if v > 0.02}, f, c


def test_scene_lights_only_the_ornament():
    on, f, c = show({"type": "ornaments", "names": ["Football"], "lights": 2, "color": "red"})
    assert on == {("A", 10), ("B", 10)} and f[:, 0].max() == 1 and f[:, 1].max() == 0
    on, f, c = show({"type": "ornaments", "names": "all"})
    assert len(on) == 5
    j = np.nonzero((c["node"] == "A") & (c["index"] == 10))[0][0]
    assert np.allclose(f[j], [1, 80 / 255, 0], atol=0.01)                            # its own colour
    on, _, _ = show({"type": "fire", "intensity": 1, "where": {"ornaments": {"names": ["red hat"]}}})
    assert on and on <= {("B", 50), ("A", 51)}


def test_tour_visits_each_ornament():
    layer = {"type": "ornaments", "names": "all", "motion": "tour", "period_s": 2}
    hat, ball = {("B", 50), ("A", 51)}, {("A", 10), ("B", 10), ("A", 11)}
    assert show(layer, 0.0)[0] == ball and show(layer, 2.0)[0] == hat and show(layer, 4.0)[0] == ball
    for m in ("pulse", "twinkle", "steady"):
        for t in (0.0, 0.7, 5.3, 1e5):
            f = show(dict(layer, motion=m), t)[1]
            assert np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1


def test_saved_scene_survives_a_new_search():
    rec, _ = scene.validate_recipe({"layers": [{"type": "ornaments", "names": ["football"]}]}, None, ORN)
    again, _ = scene.validate_recipe(json.loads(json.dumps(rec)))                    # loading a preset: no list at hand
    assert again["layers"][0]["spots"] == rec["layers"][0]["spots"]
    other, _ = scene.validate_recipe(rec, None, {"star": ORN["red hat"]})            # the football is gone from the list
    assert other["layers"][0]["spots"][0]["name"] == "football"
    assert "spots" not in json.dumps(scene.without_spots(rec))
    for orn in (None, ORN):
        with pytest.raises(ValueError, match="ornament"):
            scene.validate_recipe({"layers": [{"type": "ornaments", "names": ["penguin"]}]}, None, orn)


def test_find_name_and_remove(tmp_path, monkeypatch):
    c = tree()
    cap = tmp_path / "captures"
    cap.mkdir()
    with open(tmp_path / "tree_coords.csv", "w") as f:
        f.write("node,index,x,y,z,r,theta_deg,detected_views,interpolated\n")
        for i in range(len(c["z"])):
            f.write(f"{c['node'][i]},{c['index'][i]},{c['x'][i]},{c['y'][i]},{c['z'][i]},{c['r'][i]},{np.degrees(c['theta'][i])},2,0\n")
    app = app_mod.create_app(config_path=tmp_path / "config.json", captures_dir=cap, coords_path=tmp_path / "tree_coords.csv", background=False)
    client = TestClient(app)
    monkeypatch.setattr(llm, "load_key", lambda p: "test")
    monkeypatch.setattr(app_mod.solve_3d, "views_from_captures", lambda d: views(c))
    assert client.get("/api/ornaments").json() == {"ornaments": [], "pictures": []}
    assert client.post("/api/ornaments/find").status_code == 400                     # no photos
    for v in ("front", "back"):
        cv2.imwrite(str(cap / f"{v}_frame.jpg"), np.full((H, W, 3), 60, np.uint8))
    asked = []
    answers = [json.dumps(reply(("front", "football", 360, 700, "#7a3b1e"), ("back", "star", 380, 400, "#ffff00"))),
               '{"layers": [{"type": "ornaments", "names": ["penguin"]}]}',
               '{"name": "Glow", "layers": [{"type": "ornaments", "names": ["football"], "color": "red"}]}', "sorry"]

    def fake(key, model, system, messages, **kw):
        asked.append((system, messages))
        return answers[len(asked) - 1]
    monkeypatch.setattr(llm, "call_claude", fake)
    r = client.post("/api/ornaments/find")
    assert r.status_code == 200, r.text
    assert {o["name"] for o in r.json()["ornaments"]} == {"football", "star"} and r.json()["pictures"] == ["front", "back"]
    assert sum(b["type"] == "image" for b in asked[0][1][0]["content"]) == 2
    assert client.get("/api/ornaments/front.jpg").status_code == 200 and client.get("/api/ornaments/left.jpg").status_code == 404
    monkeypatch.setattr(app_mod.Controller, "_activate_scene", lambda self, recipe, prompt: {"recipe": recipe})
    r = client.post("/api/scene/generate", json={"prompt": "football red"})
    assert r.status_code == 200, r.text
    assert r.json()["recipe"]["layers"][0]["spots"][0]["lights"]
    assert '"football"' in asked[1][1][0]["content"] and "no ornament 'penguin'" in asked[2][1][-1]["content"]
    r = client.post("/api/ornaments/remove", json={"name": "star"}).json()
    assert [o["name"] for o in r["ornaments"]] == ["football"]
    assert client.post("/api/ornaments/remove", json={"name": "star"}).status_code == 404
    assert client.post("/api/ornaments/find").status_code == 502                     # unreadable: the old list stays
    assert len(client.get("/api/ornaments").json()["ornaments"]) == 1
