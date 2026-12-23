"""Claude gets the real tree for scenes, and scene layers can be aimed at strands, lights, heights and sides."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import app as app_mod  # noqa: E402
import effects  # noqa: E402
import llm  # noqa: E402
import scene  # noqa: E402

NODES = [{"name": "A", "ip": "127.0.0.1", "count": 40}, {"name": "Porch", "ip": "127.0.0.2", "count": 7},
         {"name": "New", "ip": "127.0.0.3", "count": 5}]


def coords():
    n = 46                                                             # A complete, Porch without light 3, New unmapped
    node = np.array(["A"] * 40 + ["Porch"] * 6)
    index = np.array(list(range(40)) + [0, 1, 2, 4, 5, 6])
    z, th = np.linspace(0, 1, n), np.radians((np.arange(n) * 30) % 360)
    r = 0.4 * (1 - z) + 0.01
    return {"node": node, "index": index, "x": r * np.cos(th), "y": r * np.sin(th), "z": z, "r": r, "theta": th}


def lit(where, c=None):
    c = c or coords()
    rec, _ = scene.validate_recipe({"layers": [{"type": "solid", "color": "white", "where": where}]})
    scene.ACTIVE.set(rec)
    return effects.render("scene", 0.0, c).max(1) > 0.5, c


def test_description_lists_every_light():
    d = scene.describe_tree(NODES, coords())
    assert d["strands"] == [{"name": "A", "lights": 40, "mapped": 40}, {"name": "Porch", "lights": 7, "mapped": 6},
                            {"name": "New", "lights": 5, "mapped": 0}]
    assert [len(d["positions"][k]) for k in ("A", "Porch")] == [40, 7] and "New" not in d["positions"]
    assert d["positions"]["Porch"][3] is None and d["positions"]["A"][0] == [0, 0, 100] and d["list_every"] == 1
    assert scene.describe_tree(NODES)["strands"][0]["mapped"] == 0
    json.dumps(d)


def test_big_tree_is_thinned():
    c = coords()
    d = scene.describe_tree([dict(NODES[0], count=6000)], c)
    assert d["list_every"] == 3 and len(d["positions"]["A"]) == 2000


def test_layers_hit_only_their_target():
    m, c = lit({"strands": ["Porch"]})
    assert (m == (c["node"] == "Porch")).all()
    m, c = lit({"lights": [{"strand": "A", "from": 5, "to": 3}, {"strand": "Porch", "from": 6, "to": 6}]})
    assert m.sum() == 4 and set(c["index"][m]) == {3, 4, 5, 6}
    m, c = lit({"height": [0.8, 1]})
    assert (m == (c["z"] >= 0.8)).all()
    m, c = lit({"side": {"angle": 0, "width": 60}})                     # wraps around 360
    assert set(np.degrees(c["theta"][m]).round()) == {0, 30, 330}
    m, c = lit({"strands": ["A"], "height": [0, 0.5]})
    assert (m == ((c["node"] == "A") & (c["z"] <= 0.5))).all()
    assert lit(None)[0].all()


def test_bad_targets():
    for w in ("A", {"height": 3}, {"side": 5}, {"lights": [{"strand": "A"}]}, {"height": [0, None]}):
        with pytest.raises(ValueError):
            scene.validate_recipe({"layers": [{"type": "solid", "where": w}]})
    layer = {"layers": [{"type": "solid", "where": {"strands": ["Gone"]}}]}
    scene.validate_recipe(layer)                                        # a saved scene still loads
    with pytest.raises(ValueError, match="no strand 'Gone'"):
        scene.validate_recipe(layer, {"A": 40})


def test_claude_gets_the_tree_and_is_corrected(tmp_path, monkeypatch):
    c = coords()
    with open(tmp_path / "tree_coords.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "index", "x", "y", "z", "r", "theta_deg", "detected_views", "interpolated"])
        for i in range(len(c["z"])):
            w.writerow([c["node"][i], c["index"][i], c["x"][i], c["y"][i], c["z"][i], c["r"][i], np.degrees(c["theta"][i]), 2, 0])
    app = app_mod.create_app(config_path=tmp_path / "config.json", captures_dir=tmp_path / "captures",
                             coords_path=tmp_path / "tree_coords.csv", background=False)
    client = TestClient(app)
    cfg = client.get("/api/config").json()
    cfg["nodes"] = NODES
    assert client.post("/api/config", json=cfg).status_code == 200
    asked = []
    replies = ['{"layers": [{"type": "solid", "where": {"strands": ["Z"]}}]}',
               '{"name": "Ok", "layers": [{"type": "solid", "color": "red", "where": {"strands": ["Porch"]}}]}']

    def fake(key, model, system, messages, **kw):
        asked.append([m["content"] for m in messages])
        return replies[len(asked) - 1]
    monkeypatch.setattr(llm, "call_claude", fake)
    monkeypatch.setattr(llm, "load_key", lambda p: "test")
    monkeypatch.setattr(app_mod.Controller, "_activate_scene", lambda self, recipe, prompt: {"recipe": recipe})
    r = client.post("/api/scene/generate", json={"prompt": "porch strand red"})
    assert r.status_code == 200, r.text
    assert r.json()["recipe"]["layers"][0]["where"] == {"strands": ["Porch"]}
    data = json.loads(asked[0][0].split("This tree:\n")[1].split("\n\n")[0])
    assert data["strands"][1] == {"name": "Porch", "lights": 7, "mapped": 6} and len(data["positions"]["A"]) == 40
    assert "no strand 'Z'" in asked[1][-1] and "A, Porch, New" in asked[1][-1]
