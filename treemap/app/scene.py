"""Scene recipes: a small, safe JSON description of a light show, plus an interpreter.

A recipe is data, never code. `validate_recipe()` clamps and normalises it, and
`render_recipe()` / `Scene` turn it into an effect function f(t, x, y, z, r, theta) -> (N,3)
floats 0..1, i.e. the same signature as everything in effects.EFFECTS. Everything is a
pure, vectorised function of t and the LED coordinates (no state between frames).

Recipe format::

    {"name": str, "description": str,
     "layers": [ {"type": ..., "blend": "add"|"max"|"over"|"multiply", "opacity": 0..1,
                  "where": {...}, ...}, ... ]}

`where` (optional) limits a layer to some lights: strands, ranges of lights on a strand, a height
range, a side of the tree, the lights around named ornaments.  A light must satisfy every part that is given (see _clean_where).

Up to 6 layers are composited in order onto black. Layer types and their parameters are
listed in LAYER_SPECS / SCHEMA_TEXT below (SCHEMA_TEXT is also what the LLM is told).
`theta` is in radians as passed by effects.render (degrees are auto-detected for safety).
"""

import json
import threading

import numpy as np

MAX_LAYERS = 6
BLENDS = ("add", "max", "over", "multiply")

COLOR_NAMES = {
    "warm": (255, 147, 41), "white": (255, 255, 255), "red": (255, 0, 0),
    "green": (0, 255, 0), "blue": (0, 0, 255), "gold": (255, 180, 40),
    "silver": (200, 200, 210), "orange": (255, 100, 0), "purple": (150, 0, 255),
    "pink": (255, 80, 160), "cyan": (0, 255, 255), "ice": (150, 200, 255),
    "candy red": (230, 10, 30), "forest green": (10, 120, 40),
}


# --------------------------------------------------------------------------
# Parsing helpers (validation side)
# --------------------------------------------------------------------------
def parse_color(v):
    """'#rrggbb' | [r,g,b] 0..255 | a name from COLOR_NAMES -> [r,g,b] ints. ValueError if bad."""
    if isinstance(v, str):
        s = v.strip().lower()
        if s in COLOR_NAMES:
            return list(COLOR_NAMES[s])
        h = s.lstrip("#")
        if s.startswith("#") and len(h) == 6:
            try:
                return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
            except ValueError:
                pass
        raise ValueError(f"unknown color {v!r} (use #rrggbb, [r,g,b], or one of: "
                         + ", ".join(sorted(COLOR_NAMES)) + ")")
    if isinstance(v, (list, tuple)) and len(v) == 3 and \
            all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in v):
        return [int(np.clip(round(c), 0, 255)) for c in v]
    raise ValueError(f"bad color {v!r} (use #rrggbb, [r,g,b], or a color name)")


class _Ctx:
    """Collects warnings/errors while cleaning one layer."""

    def __init__(self, label, warnings, errors):
        self.label, self.warnings, self.errors = label, warnings, errors

    def num(self, d, key, lo, hi, default, as_int=False):
        v = d.get(key, None)
        if v is None:
            return default
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            self.warnings.append(f"{self.label}: '{key}' must be a number; using {default}")
            return default
        out = min(max(v, lo), hi)
        if out != v:
            self.warnings.append(f"{self.label}: '{key}' {v} clamped to {out}")
        return int(round(out)) if as_int else float(out)

    def choice(self, d, key, options, default):
        v = d.get(key, None)
        if v is None:
            return default
        if isinstance(v, str) and v.strip().lower() in options:
            return v.strip().lower()
        self.warnings.append(f"{self.label}: '{key}' must be one of {list(options)}; using '{default}'")
        return default

    def color(self, d, key, default):
        v = d.get(key, None)
        if v is None:
            return list(default)
        try:
            return parse_color(v)
        except ValueError as e:
            self.errors.append(f"{self.label}: '{key}': {e}")
            return list(default)

    def colors(self, d, key, lo, hi, default):
        v = d.get(key, None)
        if v is None:
            return [list(c) for c in default]
        if not isinstance(v, list):
            self.errors.append(f"{self.label}: '{key}' must be a list of {lo}-{hi} colors")
            return [list(c) for c in default]
        if len(v) > hi:
            self.warnings.append(f"{self.label}: '{key}' truncated to {hi} colors")
            v = v[:hi]
        out = []
        for c in v:
            try:
                out.append(parse_color(c))
            except ValueError as e:
                self.errors.append(f"{self.label}: '{key}': {e}")
        if len(out) < lo and not self.errors:
            self.errors.append(f"{self.label}: '{key}' needs at least {lo} colors")
        return out or [list(c) for c in default]


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


ORNAMENT_LIGHTS = 8          # lights around an ornament when the recipe does not say


def _spots(d, c):
    """The ornaments of a layer or a `where`, with their lights written into the recipe ("spots"), so that a saved
    scene keeps working when the ornaments are searched again.  d: {"names": [..] | "all", "lights": n, "spots"?}"""
    names = d.get("names", "all")
    names = [str(n).strip().lower()[:44] for n in (names if isinstance(names, list) else [names])][:100]
    n = c.num(d, "lights", 1, 30, ORNAMENT_LIGHTS, as_int=True)
    known = c.ornaments
    old = [s for s in d.get("spots") or [] if isinstance(s, dict)] if isinstance(d.get("spots"), list) else []
    if known and (not old or "all" in names or all(q in known for q in names)):
        if "all" in names:
            names = list(known)
        gone = [q for q in names if q not in known]
        if gone:
            c.errors.append(f"{c.label}: there is no ornament {gone[0]!r} (ornaments: {', '.join(known)})")
        spots = [{"name": q, "color": list(known[q]["color"]), "lights": known[q]["lights"][:n]} for q in names if q in known]
    else:
        spots = []
        for s in old[:100]:
            try:
                spots.append({"name": str(s["name"])[:44], "color": list(parse_color(s["color"])),
                              "lights": [[str(a)[:60], int(b)] for a, b in s["lights"]][:30]})
            except (KeyError, TypeError, ValueError):
                continue
        if not spots:
            c.errors.append(f"{c.label}: no ornaments are known yet - use Find my ornaments first")
    return {"names": [s["name"] for s in spots], "lights": n, "spots": spots}


def without_spots(recipe):
    """The recipe as Claude sees it: ornament names only, not the lights they stand for."""
    def strip(d):
        return {k: v for k, v in d.items() if k != "spots"}
    layers = []
    for L in recipe["layers"]:
        L = strip(L)
        if "ornaments" in (L.get("where") or {}):
            L["where"] = dict(L["where"], ornaments=strip(L["where"]["ornaments"]))
        layers.append(L)
    return dict(recipe, layers=layers)


def _clean_where(w, c, strands=None):
    """{"strands": [name], "lights": [{"strand", "from", "to"}], "height": [lo, hi], "side": {"angle", "width"}}
    -> cleaned dict, or None when there is nothing to limit.  strands {name: count} (optional): the names that exist."""
    if w is None or w == {}:
        return None
    if not isinstance(w, dict):
        c.errors.append(f"{c.label}: 'where' must be an object")
        return None
    out = {}

    def known(name):
        if strands is not None and name not in strands:
            c.errors.append(f"{c.label}: there is no strand {name!r} (strands: {', '.join(strands) or 'none'})")

    if w.get("strands") is not None:
        names = w["strands"] if isinstance(w["strands"], list) else [w["strands"]]
        out["strands"] = [str(n)[:60] for n in names][:100]
        for n in out["strands"]:
            known(n)
    if w.get("lights") is not None:
        out["lights"] = []
        for q in (w["lights"] if isinstance(w["lights"], list) else [w["lights"]])[:60]:
            if not isinstance(q, dict) or not (_is_num(q.get("from")) and _is_num(q.get("to"))) or "strand" not in q:
                c.errors.append(f"{c.label}: each of 'where.lights' must be {{strand, from, to}}")
                continue
            a, b = sorted((int(q["from"]), int(q["to"])))
            known(str(q["strand"]))
            out["lights"].append({"strand": str(q["strand"])[:60], "from": a, "to": b})
    if w.get("height") is not None:
        h = w["height"]
        if isinstance(h, list) and len(h) == 2 and all(map(_is_num, h)):
            out["height"] = sorted(min(max(float(v), 0.0), 1.0) for v in h)
        else:
            c.errors.append(f"{c.label}: 'where.height' must be [low, high] between 0 and 1")
    if w.get("side") is not None:
        s = w["side"]
        if isinstance(s, dict) and _is_num(s.get("angle")):
            out["side"] = {"angle": float(s["angle"]) % 360.0, "width": c.num(s, "width", 1, 360, 180.0)}
        else:
            c.errors.append(f"{c.label}: 'where.side' must be {{angle, width}} in degrees")
    if w.get("ornaments") is not None:
        o = w["ornaments"]
        out["ornaments"] = _spots(o if isinstance(o, dict) else {"names": o}, c)
    for k in w:
        if k not in ("strands", "lights", "height", "side", "ornaments"):
            c.warnings.append(f"{c.label}: 'where.{k}' is not known and was ignored")
    return out or None


def _clean_solid(d, c):
    return {"color": c.color(d, "color", COLOR_NAMES["warm"])}


def _clean_height_gradient(d, c):
    raw = d.get("stops")
    stops = []
    if raw is None:
        stops = [[0.0, list(COLOR_NAMES["forest green"])], [1.0, list(COLOR_NAMES["gold"])]]
    elif not isinstance(raw, list) or len(raw) < 2:
        c.errors.append(f"{c.label}: 'stops' must be a list of 2-6 [pos, color] pairs")
        stops = [[0.0, list(COLOR_NAMES["warm"])], [1.0, list(COLOR_NAMES["warm"])]]
    else:
        if len(raw) > 6:
            c.warnings.append(f"{c.label}: 'stops' truncated to 6")
            raw = raw[:6]
        for s in raw:
            if not (isinstance(s, (list, tuple)) and len(s) == 2):
                c.errors.append(f"{c.label}: each stop must be [pos, color]")
                continue
            pos = s[0]
            if isinstance(pos, bool) or not isinstance(pos, (int, float)) or not np.isfinite(pos):
                c.errors.append(f"{c.label}: stop position {pos!r} must be a number 0..1")
                continue
            p = min(max(float(pos), 0.0), 1.0)
            if p != pos:
                c.warnings.append(f"{c.label}: stop position {pos} clamped to {p}")
            try:
                stops.append([p, parse_color(s[1])])
            except ValueError as e:
                c.errors.append(f"{c.label}: stop color: {e}")
        stops.sort(key=lambda s: s[0])
    return {"stops": stops, "scroll_speed": c.num(d, "scroll_speed", -1, 1, 0.0)}


def _clean_band(d, c):
    return {"axis": c.choice(d, "axis", ("z", "x", "y", "r"), "z"),
            "motion": c.choice(d, "motion", ("sweep", "bounce", "static"), "sweep"),
            "position": c.num(d, "position", 0, 1, 0.5),
            "speed": c.num(d, "speed", 0, 2, 0.2),
            "width": c.num(d, "width", 0.02, 0.5, 0.15),
            "softness": c.num(d, "softness", 0, 1, 0.5),
            "color": c.color(d, "color", COLOR_NAMES["warm"])}


def _clean_spiral(d, c):
    return {"colors": c.colors(d, "colors", 2, 4, [COLOR_NAMES["candy red"], COLOR_NAMES["white"]]),
            "turns": c.num(d, "turns", 0.5, 8, 2.0),
            "speed": c.num(d, "speed", -2, 2, 0.2),
            "sharpness": c.num(d, "sharpness", 0, 1, 0.7),
            "arms": c.num(d, "arms", 1, 6, 1, as_int=True)}


def _clean_rotating_plane(d, c):
    return {"color": c.color(d, "color", COLOR_NAMES["gold"]),
            "speed": c.num(d, "speed", -2, 2, 0.2),
            "width": c.num(d, "width", 5, 180, 40.0),
            "softness": c.num(d, "softness", 0, 1, 0.5)}


def _clean_twinkle(d, c):
    return {"color": c.color(d, "color", COLOR_NAMES["warm"]),
            "density": c.num(d, "density", 0, 1, 0.3),
            "speed": c.num(d, "speed", 0.1, 5, 1.0),
            "min": c.num(d, "min", 0, 1, 0.2)}


def _clean_snow(d, c):
    return {"color": c.color(d, "color", COLOR_NAMES["white"]),
            "density": c.num(d, "density", 0, 1, 0.5),
            "fall_speed": c.num(d, "fall_speed", 0.05, 1, 0.15),
            "flake_size": c.num(d, "flake_size", 0.02, 0.2, 0.06)}


def _clean_fire(d, c):
    return {"intensity": c.num(d, "intensity", 0, 1, 0.8),
            "speed": c.num(d, "speed", 0.1, 4, 1.0),
            "base_color": c.color(d, "base_color", (255, 140, 20)),
            "tip_color": c.color(d, "tip_color", (200, 30, 0))}


def _clean_pulse(d, c):
    return {"color": c.color(d, "color", COLOR_NAMES["warm"]),
            "period_s": c.num(d, "period_s", 0.5, 20, 4.0),
            "min": c.num(d, "min", 0, 1, 0.2)}


def _clean_rainbow(d, c):
    return {"axis": c.choice(d, "axis", ("z", "theta"), "z"),
            "speed": c.num(d, "speed", -2, 2, 0.1),
            "cycles": c.num(d, "cycles", 0.5, 4, 1.0)}


def _clean_ornaments(d, c):
    own = d.get("color") is None or str(d["color"]).strip().lower() == "own"
    return dict(_spots(d, c), color="own" if own else c.color(d, "color", "warm"),
                motion=c.choice(d, "motion", ("steady", "pulse", "twinkle", "tour"), "steady"),
                period_s=c.num(d, "period_s", 0.5, 30, 3.0))


CLEANERS = {"ornaments": _clean_ornaments, "solid": _clean_solid, "height_gradient": _clean_height_gradient, "band": _clean_band,
            "spiral": _clean_spiral, "rotating_plane": _clean_rotating_plane,
            "twinkle": _clean_twinkle, "snow": _clean_snow, "fire": _clean_fire,
            "pulse": _clean_pulse, "rainbow": _clean_rainbow}
LAYER_TYPES = tuple(CLEANERS)


def validate_recipe(obj, strands=None, ornaments=None):
    """Return (clean_recipe, warnings). Clamps numbers, normalises colors to [r,g,b],
    fills defaults. Raises ValueError (message lists every problem) if unusable.
    strands {name: count}: reject layers aimed at a strand that does not exist (new scenes only: a saved
    scene must keep loading after a strand was removed).
    ornaments {name: {"color", "lights"}}: the ornaments that layers can name."""
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except ValueError as e:
            raise ValueError(f"recipe is not valid JSON: {e}")
    if not isinstance(obj, dict):
        raise ValueError("recipe must be a JSON object with a 'layers' list")
    warnings, errors = [], []
    layers_in = obj.get("layers")
    if not isinstance(layers_in, list) or not layers_in:
        raise ValueError("recipe needs a non-empty 'layers' list")
    if len(layers_in) > MAX_LAYERS:
        warnings.append(f"only the first {MAX_LAYERS} layers are used ({len(layers_in)} given)")
        layers_in = layers_in[:MAX_LAYERS]
    layers = []
    for i, ly in enumerate(layers_in):
        label = f"layer {i + 1}"
        if not isinstance(ly, dict):
            errors.append(f"{label}: must be an object")
            continue
        typ = ly.get("type")
        if not isinstance(typ, str) or typ.strip().lower() not in CLEANERS:
            errors.append(f"{label}: unknown type {typ!r} (valid: {', '.join(LAYER_TYPES)})")
            continue
        typ = typ.strip().lower()
        label = f"layer {i + 1} ({typ})"
        c = _Ctx(label, warnings, errors)
        c.ornaments = ornaments or {}
        clean = {"type": typ,
                 "blend": c.choice(ly, "blend", BLENDS, "add"),
                 "opacity": c.num(ly, "opacity", 0, 1, 1.0)}
        clean.update(CLEANERS[typ](ly, c))
        where = _clean_where(ly.get("where"), c, strands)
        if where:
            clean["where"] = where
        layers.append(clean)
    if errors:
        raise ValueError("; ".join(errors))
    name = obj.get("name")
    name = name.strip()[:60] if isinstance(name, str) and name.strip() else "Untitled scene"
    desc = obj.get("description")
    desc = desc.strip()[:300] if isinstance(desc, str) else ""
    return {"name": name, "description": desc, "layers": layers}, warnings


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------
def _smoothstep(e0, e1, v):
    e1 = np.maximum(e1, e0 + 1e-4)
    t = np.clip((v - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _hsv_to_rgb(h):
    """Fully saturated, full-value hue (N,) 0..1 -> (N,3)."""
    h6 = (h % 1.0) * 6.0
    return np.clip(np.stack([np.abs(h6 - 3) - 1, 2 - np.abs(h6 - 2), 2 - np.abs(h6 - 4)], axis=-1), 0, 1)


def _c01(rgb):
    return np.asarray(rgb, float) / 255.0


def _hash01(i, k):
    """Cheap deterministic hash of float arrays -> [0,1)."""
    s = np.sin(i * 12.9898 + k * 78.233) * 43758.5453
    return s - np.floor(s)


def _axis_value(axis, x, y, z, r):
    """Coordinate along `axis`, normalised to 0..1 over the LEDs given."""
    if axis == "z":
        return z
    v = {"x": x, "y": y, "r": r}[axis]
    lo, hi = float(np.min(v)), float(np.max(v))
    return (v - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(v)


def _cyclic_palette(u, pos, cols):
    """Interpolate colors `cols` (K,3) at positions `pos` (K,), wrapping around u in [0,1)."""
    p = np.concatenate([[pos[-1] - 1.0], pos, [pos[0] + 1.0]])
    cc = np.concatenate([cols[-1:], cols, cols[:1]])
    u = u % 1.0
    return np.stack([np.interp(u, p, cc[:, k]) for k in range(3)], axis=-1)


# --------------------------------------------------------------------------
# Layer renderers: each returns (rgb (N,3) 0..1, alpha (N,) 0..1)
# --------------------------------------------------------------------------
def _r_solid(L, t, x, y, z, r, th):
    return np.tile(_c01(L["color"]), (len(z), 1)), np.ones(len(z))


def _r_height_gradient(L, t, x, y, z, r, th):
    pos = np.array([s[0] for s in L["stops"]], float)
    cols = np.array([_c01(s[1]) for s in L["stops"]])
    if L["scroll_speed"] != 0:
        rgb = _cyclic_palette(z - L["scroll_speed"] * t, pos, cols)
    else:
        rgb = np.stack([np.interp(z, pos, cols[:, k]) for k in range(3)], axis=-1)
    return rgb, np.ones(len(z))


def _r_band(L, t, x, y, z, r, th):
    v = _axis_value(L["axis"], x, y, z, r)
    w = L["width"]
    ph = t * L["speed"]
    if L["motion"] == "static":
        c = L["position"]
    elif L["motion"] == "bounce":
        c = 1.0 - abs(2.0 * (ph % 1.0) - 1.0)
    else:
        c = (ph % 1.0) * (1.0 + w) - w / 2.0           # enters and leaves fully
    d = np.abs(v - c)
    half = w / 2.0
    a = 1.0 - _smoothstep(half * (1.0 - L["softness"]), half, d)
    return np.tile(_c01(L["color"]), (len(z), 1)), a


def _r_spiral(L, t, x, y, z, r, th):
    cols = np.array([_c01(c) for c in L["colors"]])
    k = len(cols)
    p = (L["arms"] * th / (2 * np.pi) + L["turns"] * z - L["speed"] * t) % 1.0
    pos = p * k
    i = np.floor(pos).astype(int) % k
    f = pos - np.floor(pos)
    s = L["sharpness"]
    f2 = _smoothstep(0.5 * s, 1.0 - 0.5 * s, f) if s < 1.0 else (f >= 0.5).astype(float)
    # hard edges sit at f = 0 / 0.5 boundaries: blend from colour i to i+1 around f = 1
    rgb = cols[i] * (1 - f2)[:, None] + cols[(i + 1) % k] * f2[:, None]
    return rgb, np.ones(len(z))


def _r_rotating_plane(L, t, x, y, z, r, th):
    a0 = L["speed"] * t * 2 * np.pi
    dd = (th - a0 + np.pi / 2) % np.pi - np.pi / 2           # plane through trunk: period pi
    half = np.radians(L["width"]) / 2.0
    a = 1.0 - _smoothstep(half * (1.0 - L["softness"]), half, np.abs(dd))
    return np.tile(_c01(L["color"]), (len(z), 1)), a


def _r_twinkle(L, t, x, y, z, r, th):
    n = len(z)
    idx = np.arange(n, dtype=float)
    period = 1.5 + 3.5 * _hash01(idx, 0.37)                  # 1.5..5 s per LED at speed 1
    u = t * L["speed"] / period + _hash01(idx, 1.91)
    k = np.floor(u)
    f = u - k
    active = _hash01(idx, k + 5.123) < L["density"]
    env = np.sin(np.pi * f) ** 2 * active
    a = L["min"] + (1.0 - L["min"]) * env
    return np.tile(_c01(L["color"]), (n, 1)), a


_SNOW_CACHE = {}


def _snow_flakes(m):
    if m not in _SNOW_CACHE:
        rng = np.random.default_rng(777)
        _SNOW_CACHE[m] = (rng.random(m), rng.random(m) * 2 * np.pi, rng.uniform(0.7, 1.3, m))
    return _SNOW_CACHE[m]


def _r_snow(L, t, x, y, z, r, th):
    m = 6 + int(round(L["density"] * 44))
    phase, ang, mult = _snow_flakes(m)
    zf = 1.0 - ((phase + L["fall_speed"] * mult * t) % 1.0)  # (M,) falling top -> bottom
    dz = (z[:, None] - zf[None, :]) / L["flake_size"]
    da = np.abs((th[:, None] - ang[None, :] + np.pi) % (2 * np.pi) - np.pi) / (0.35 + 4.0 * L["flake_size"])
    a = np.exp(-0.5 * (dz * dz + da * da)).max(axis=1)
    return np.tile(_c01(L["color"]), (len(z), 1)), a


def _r_fire(L, t, x, y, z, r, th):
    n = len(z)
    idx = np.arange(n, dtype=float)
    p1, p2, p3 = (_hash01(idx, s) * 2 * np.pi for s in (2.1, 4.7, 8.3))
    w = 2 * np.pi * L["speed"] * t
    noise = 0.5 + 0.5 * (0.5 * np.sin(1.1 * w + p1 + 7 * z) + 0.3 * np.sin(2.3 * w + p2 + 13 * z)
                         + 0.2 * np.sin(4.7 * w + p3))
    amp = 0.25 + 0.6 * (1.0 - z)                              # stronger flicker at the bottom
    level = np.clip(L["intensity"] * (1.0 - 0.7 * z) * (1.0 - amp * (1.0 - noise)), 0, 1)
    mix = np.clip(z + (0.5 - noise) * 0.25, 0, 1)             # hotter low, cooler/redder high
    rgb = _c01(L["base_color"]) * (1 - mix)[:, None] + _c01(L["tip_color"]) * mix[:, None]
    return rgb, level


def _r_pulse(L, t, x, y, z, r, th):
    a = L["min"] + (1.0 - L["min"]) * (0.5 - 0.5 * np.cos(2 * np.pi * t / L["period_s"]))
    return np.tile(_c01(L["color"]), (len(z), 1)), np.full(len(z), a)


def _r_rainbow(L, t, x, y, z, r, th):
    base = z if L["axis"] == "z" else th / (2 * np.pi)
    return _hsv_to_rgb(base * L["cycles"] - L["speed"] * t), np.ones(len(z))


_MEMBER_CACHE = {}


def _members(spots, node, index):
    """(ornaments, lights) weights: 1 for the nearest light of an ornament, less for the outer ones, 0 elsewhere."""
    key = id(spots), id(node)
    hit = _MEMBER_CACHE.get(key)
    if hit is not None and hit[0] is spots and hit[1] is node:
        return hit[2]
    at = {(str(n), int(i)): j for j, (n, i) in enumerate(zip(node, index))}
    W = np.zeros((len(spots), len(node)))
    for a, s in enumerate(spots):
        for b, (n, i) in enumerate(s["lights"]):
            j = at.get((n, i))
            if j is not None:
                W[a, j] = 1.0 - 0.55 * b / max(len(s["lights"]) - 1, 1)
    if len(_MEMBER_CACHE) > 24:
        _MEMBER_CACHE.clear()
    _MEMBER_CACHE[key] = spots, node, W
    return W


def _r_ornaments(L, t, x, y, z, r, th, node=None, index=None):
    n, N = len(L["spots"]), len(z)
    if node is None or index is None or not n:
        return np.zeros((N, 3)), np.zeros(N)
    W, k, p = _members(L["spots"], node, index), np.arange(n), L["period_s"]
    if L["motion"] == "pulse":
        lev = 0.55 - 0.45 * np.cos(2 * np.pi * t / p) * np.ones(n)
    elif L["motion"] == "twinkle":
        lev = 0.12 + 0.88 * (0.5 + 0.5 * np.sin(2 * np.pi * (t / p * (0.7 + 0.6 * _hash01(k, 3)) + _hash01(k, 7)))) ** 2
    elif L["motion"] == "tour":                         # one after the other: hold, then fade into the next
        off = np.abs((t / p - k + n / 2.0) % n - n / 2.0)
        lev = _smoothstep(0.0, 1.0, np.clip(1.5 - 2.0 * off, 0, 1)) if n > 1 else np.ones(1)
    else:
        lev = np.ones(n)
    A = W * np.asarray(lev)[:, None]
    best = A.argmax(0)                                   # a light between two ornaments belongs to the brighter one
    a = A[best, np.arange(N)]
    if L["color"] == "own":
        rgb = _c01([s["color"] for s in L["spots"]])[best]
    else:
        rgb = np.tile(_c01(L["color"]), (N, 1))
    return rgb, a


RENDERERS = {"ornaments": _r_ornaments, "solid": _r_solid, "height_gradient": _r_height_gradient, "band": _r_band,
             "spiral": _r_spiral, "rotating_plane": _r_rotating_plane, "twinkle": _r_twinkle,
             "snow": _r_snow, "fire": _r_fire, "pulse": _r_pulse, "rainbow": _r_rainbow}


def _blend(canvas, rgb, a, mode, opacity):
    a = np.clip(a, 0.0, 1.0)[:, None] * opacity
    if mode == "add":
        return canvas + rgb * a
    if mode == "max":
        return np.maximum(canvas, rgb * a)
    if mode == "over":
        return canvas * (1.0 - a) + rgb * a
    return canvas * (1.0 - a) + canvas * rgb * a              # multiply


def _where_mask(w, z, theta, node, index):
    """Bool mask of the lights a layer applies to.  Without node / index the strand parts do not limit anything."""
    m = np.ones(len(z), bool)
    if "height" in w:
        m &= (z >= w["height"][0] - 1e-9) & (z <= (w["height"][1] if w["height"][1] < 1 else np.inf))
    if "side" in w:
        off = (np.degrees(theta) - w["side"]["angle"] + 180.0) % 360.0 - 180.0
        m &= np.abs(off) <= w["side"]["width"] / 2.0 + 1e-9
    if node is not None:
        if "ornaments" in w and index is not None:
            m &= _members(w["ornaments"]["spots"], node, index).max(0) > 0
        if "strands" in w:
            m &= np.isin(node, w["strands"])
        if "lights" in w and index is not None:
            pick = np.zeros(len(z), bool)
            for q in w["lights"]:
                pick |= (node == q["strand"]) & (index >= q["from"]) & (index <= q["to"])
            m &= pick
    return m


def render_recipe(recipe, t, x, y, z, r, theta, node=None, index=None):
    """Render a *validated* recipe -> (N,3) floats in 0..1.  node / index: strand name and light number per LED."""
    x, y, z, r, theta = (np.asarray(v, float) for v in (x, y, z, r, theta))
    if theta.size and np.max(np.abs(theta)) > 2 * np.pi + 1e-6:   # degrees slipped in
        theta = np.radians(theta)
    canvas = np.zeros((len(z), 3))
    for L in recipe["layers"]:
        more = (node, index) if L["type"] == "ornaments" else ()
        rgb, a = RENDERERS[L["type"]](L, float(t), x, y, z, r, theta, *more)
        if L.get("where"):
            a = a * _where_mask(L["where"], z, theta, node, index)
        canvas = _blend(canvas, rgb, a, L["blend"], L["opacity"])
    return np.clip(np.nan_to_num(canvas), 0.0, 1.0)


# --------------------------------------------------------------------------
# The real tree, described for the LLM
# --------------------------------------------------------------------------
MAX_LISTED = 2500           # lights listed one by one; a bigger tree lists every 2nd, 3rd, ... light


def describe_tree(nodes, coords=None, ornaments=()):
    """{"strands": [{name, lights, mapped}], "list_every", "positions": {strand: [[height %, angle deg, radius %] | null]}}
    nodes: config nodes; coords: effects.load_coords() or None when the tree is not mapped yet."""
    out = {"strands": [], "total_lights": sum(int(n["count"]) for n in nodes)}
    if ornaments:
        out["ornaments"] = [{"name": o["name"], "height": int(round(100 * o["height"])), "angle": int(o["angle"]),
                             "color": "#%02x%02x%02x" % tuple(o["color"])} for o in ornaments]
    if coords is None or not len(coords["z"]):
        out["strands"] = [{"name": n["name"], "lights": int(n["count"]), "mapped": 0} for n in nodes]
        return out
    step = max(1, -(-out["total_lights"] // MAX_LISTED))
    rmax = max(float(np.max(coords["r"])), 1e-9)
    out.update(list_every=step, positions={})
    for n in nodes:
        rows = np.nonzero((coords["node"] == n["name"]) & (coords["index"] < int(n["count"])))[0]
        at = {int(coords["index"][i]): i for i in rows}
        out["strands"].append({"name": n["name"], "lights": int(n["count"]), "mapped": len(at)})
        if at:
            out["positions"][n["name"]] = [
                [int(round(100 * coords["z"][at[k]])), int(round(np.degrees(coords["theta"][at[k]]))) % 360,
                 int(round(100 * coords["r"][at[k]] / rmax))] if k in at else None
                for k in range(0, int(n["count"]), step)]
    return out


# --------------------------------------------------------------------------
# The live "scene" effect (holds the currently loaded recipe)
# --------------------------------------------------------------------------
DEFAULT_RECIPE = {"name": "Warm glow", "description": "Steady warm white.",
                  "layers": [{"type": "solid", "color": "warm", "opacity": 0.8}]}


class Scene:
    """Thread-safe holder of the active recipe; `effect` has the EFFECTS signature."""

    def __init__(self):
        self._lock = threading.Lock()
        self._recipe, _ = validate_recipe(DEFAULT_RECIPE)

    def set(self, recipe):
        clean, warnings = validate_recipe(recipe)
        with self._lock:
            self._recipe = clean
        return clean, warnings

    def get(self):
        with self._lock:
            return self._recipe

    def effect(self, t, x, y, z, r, theta, node=None, index=None):
        """Scene from prompt: renders the currently loaded scene recipe."""
        return render_recipe(self.get(), t, x, y, z, r, theta, node, index)


ACTIVE = Scene()
