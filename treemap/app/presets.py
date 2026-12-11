"""Preset + playlist library for the tree lights.

A preset is either an effect (name from effects.EFFECTS + params dict, e.g. {"color": [r,g,b]}
or {"speed": 0.5}) or a scene (a recipe validated by scene.validate_recipe), plus a brightness.
Built-in presets are read-only (they can be favorited); user presets and playlists get CRUD.
`PlaylistRunner` steps through a playlist: call tick() about once a second.
"""

import copy
import json
import os
import random
import tempfile
import threading
import time
import uuid

import effects
import effects3d
import scene

KINDS = ("effect", "scene")


class PresetError(ValueError):
    """Bad input (400-ish)."""


class NotFound(KeyError):
    """Unknown id (404-ish)."""


# --------------------------------------------------------------------------
# Built-in library
# --------------------------------------------------------------------------
def _fx(pid, name, icon, effect, brightness=0.6, **params):
    return {"id": pid, "name": name, "kind": "effect", "effect": effect, "params": params,
            "recipe": None, "brightness": brightness, "favorite": False, "builtin": True, "icon": icon}


def _sc(pid, name, icon, layers, brightness=0.6, desc=""):
    return {"id": pid, "name": name, "kind": "scene", "effect": "scene", "params": {},
            "recipe": {"name": name, "description": desc, "layers": layers},
            "brightness": brightness, "favorite": False, "builtin": True, "icon": icon}


def _builtin_list():
    return [
        _fx("classic-warm-white", "Classic warm white", "🕯️", "solid_warm", 0.6),
        _sc("warm-twinkle", "Warm twinkle", "✨",
            [{"type": "solid", "color": "warm", "opacity": 0.45},
             {"type": "twinkle", "color": "warm", "density": 0.45, "speed": 1.0, "min": 0.0}], 0.65,
            "Warm white with soft twinkling bulbs."),
        _sc("multicolor-classic", "Multicolor classic", "🎄",
            [{"type": "spiral", "colors": ["#ff0000", "#00c800", "#0050ff", "#ffb428"], "turns": 6,
              "arms": 3, "speed": 0.0, "sharpness": 1.0, "opacity": 0.6},
             {"type": "twinkle", "color": "white", "density": 0.3, "speed": 0.7, "min": 0.0, "opacity": 0.3}],
            0.6, "Old-fashioned C9 multicolor bulbs, fixed pattern with a little shimmer."),
        _fx("candy-cane-spiral", "Candy cane spiral", "🍭", "spiral", 0.6),
        _fx("rainbow-spin", "Rainbow spin", "🌈", "rainbow_height", 0.55),
        _sc("rainbow-rotating", "Rainbow swirl", "🌀",
            [{"type": "rainbow", "axis": "theta", "speed": 0.15, "cycles": 1.0}], 0.55,
            "Rainbow hues rotating around the tree."),
        _sc("snowfall", "Snowfall", "❄️",
            [{"type": "solid", "color": "#0a1a50", "opacity": 0.25},
             {"type": "snow", "color": "white", "density": 0.6, "fall_speed": 0.15, "flake_size": 0.06}],
            0.6, "Soft white flakes drifting down over a deep blue."),
        _sc("blizzard", "Blizzard", "🌨️",
            [{"type": "solid", "color": "ice", "opacity": 0.2},
             {"type": "snow", "color": "white", "density": 1.0, "fall_speed": 0.4, "flake_size": 0.08}],
            0.7, "Dense, fast snow."),
        _sc("fireplace-glow", "Fireplace glow", "🔥",
            [{"type": "fire", "intensity": 0.8, "speed": 1.0, "base_color": [255, 140, 20],
              "tip_color": [200, 30, 0]}], 0.65, "Flickering embers, hottest at the bottom."),
        _sc("red-green-alternating", "Red / green alternating", "🔴",
            [{"type": "spiral", "colors": ["#ff0000", "#00c800"], "turns": 8, "arms": 2, "speed": 0.0,
              "sharpness": 1.0}], 0.6, "Static red and green stripes."),
        _sc("red-green-chase", "Red / green chase", "🎅",
            [{"type": "spiral", "colors": ["#ff0000", "#00c800"], "turns": 4, "arms": 2, "speed": 0.2,
              "sharpness": 0.9}], 0.6, "Red and green stripes slowly climbing."),
        _sc("icy-blue", "Icy blue", "🧊",
            [{"type": "height_gradient", "stops": [[0, "blue"], [0.6, "ice"], [1, "white"]], "scroll_speed": 0.0,
              "opacity": 0.8},
             {"type": "twinkle", "color": "white", "density": 0.3, "speed": 1.2, "min": 0.0, "opacity": 0.6}],
            0.6, "Cold blue-to-white with frosty sparkle."),
        _sc("gold-shimmer", "Gold shimmer", "🌟",
            [{"type": "solid", "color": "gold", "opacity": 0.4},
             {"type": "twinkle", "color": "gold", "density": 0.6, "speed": 1.5, "min": 0.0}], 0.65,
            "Glittering gold."),
        _sc("slow-color-cycle", "Slow color cycle", "🎨",
            [{"type": "rainbow", "axis": "z", "speed": 0.02, "cycles": 0.5}], 0.55,
            "Very slow, calm shifting colors."),
        _sc("forest-gradient", "Forest to gold", "🌲",
            [{"type": "height_gradient", "stops": [[0, "forest green"], [0.7, "forest green"], [1, "gold"]]}],
            0.6, "Green tree with a golden crown."),
        _sc("candy-cane-slow", "Candy cane (slow)", "🍬",
            [{"type": "spiral", "colors": ["candy red", "white"], "turns": 3, "arms": 2, "speed": 0.1,
              "sharpness": 0.8}], 0.6, "Gentle barber-pole stripes."),
        _sc("red-white-pulse", "Red & white pulse", "❤️",
            [{"type": "pulse", "color": "red", "period_s": 4.0, "min": 0.15, "opacity": 0.9},
             {"type": "twinkle", "color": "white", "density": 0.25, "speed": 1.0, "min": 0.0, "opacity": 0.4}],
            0.6, "Heartbeat red with white sparkles."),
        _sc("warm-breathe", "Warm breathe", "🌙",
            [{"type": "pulse", "color": "warm", "period_s": 8.0, "min": 0.25}], 0.55,
            "Slow breathing warm white."),
        _fx("rotating-greens", "Green & gold carousel", "🎠", "rotate_plane", 0.6),
        _fx("sweep-warm", "Warm sweep", "⬆️", "sweep", 0.6),
        _fx("sparkle-warm", "Warm sparkle", "💫", "twinkle", 0.6),
        _fx("auto-cycle", "Auto cycle", "🔁", "cycle", 0.6),
        _fx("solid-red", "Solid red", "🟥", "solid_color", 0.5, color=[255, 0, 0]),
        _fx("solid-green", "Solid green", "🟩", "solid_color", 0.5, color=[0, 200, 0]),
        _fx("solid-blue", "Solid blue", "🟦", "solid_color", 0.5, color=[0, 60, 255]),
        _fx("solid-white", "Cool white", "⚪", "solid_color", 0.5, color=[255, 255, 255]),
        _sc("blue-white-twinkle", "Blue & white twinkle", "🥶",
            [{"type": "solid", "color": "#0020a0", "opacity": 0.5},
             {"type": "twinkle", "color": "white", "density": 0.5, "speed": 1.3, "min": 0.0}], 0.6,
            "Winter night sky."),
        _sc("aurora", "Aurora", "🌌",
            [{"type": "height_gradient", "stops": [[0, "#003c28"], [0.5, "#00c878"], [1, "purple"]],
              "scroll_speed": 0.03},
             {"type": "band", "axis": "z", "motion": "bounce", "speed": 0.05, "width": 0.3, "softness": 1.0,
              "color": "cyan", "opacity": 0.4}], 0.6, "Slowly shifting green and purple curtains."),
        _sc("golden-sweep", "Golden sweep", "🔆",
            [{"type": "solid", "color": "warm", "opacity": 0.25},
             {"type": "band", "axis": "z", "motion": "sweep", "speed": 0.15, "width": 0.2, "softness": 0.8,
              "color": "gold"}], 0.65, "A golden glow rising up the tree."),
        _sc("party", "Party", "🎉",
            [{"type": "rainbow", "axis": "theta", "speed": 0.4, "cycles": 2.0, "opacity": 0.8},
             {"type": "rotating_plane", "color": "white", "speed": 0.5, "width": 30, "softness": 0.5},
             {"type": "twinkle", "color": "white", "density": 0.4, "speed": 2.5, "min": 0.0, "opacity": 0.5}],
            0.65, "Fast and colorful."),
    ]


BUILTIN_PRESETS = _builtin_list() + [dict(p, group="3D") for p in effects3d.PRESETS3D]
_BUILTIN_IDS = {p["id"] for p in BUILTIN_PRESETS}
assert len(_BUILTIN_IDS) == len(BUILTIN_PRESETS)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def _num01(v, what="brightness", default=0.6):
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise PresetError(f"{what} must be a number 0..1")
    return float(min(max(v, 0.0), 1.0))


def clean_preset(raw, base=None):
    """Validate/normalise a user preset dict (merged over `base`). Returns the stored form."""
    if not isinstance(raw, dict):
        raise PresetError("preset must be an object")
    d = dict(base or {})
    d.update({k: v for k, v in raw.items() if k in
              ("name", "kind", "effect", "params", "recipe", "brightness", "favorite", "icon")})
    name = d.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PresetError("preset needs a name")
    kind = d.get("kind") or ("scene" if d.get("recipe") else "effect")
    if kind not in KINDS:
        raise PresetError(f"kind must be one of {KINDS}")
    out = {"name": name.strip()[:60], "kind": kind, "brightness": _num01(d.get("brightness")),
           "favorite": bool(d.get("favorite", False)), "builtin": False,
           "icon": (d.get("icon") or "")[:8] if isinstance(d.get("icon") or "", str) else ""}
    if kind == "scene":
        try:
            recipe, _ = scene.validate_recipe(d.get("recipe"))
        except ValueError as e:
            raise PresetError(f"bad recipe: {e}")
        out.update(effect="scene", params={}, recipe=recipe)
    else:
        eff = d.get("effect")
        if eff not in effects.EFFECTS:
            raise PresetError(f"unknown effect {eff!r}")
        params = d.get("params") or {}
        if not isinstance(params, dict):
            raise PresetError("params must be an object")
        try:
            json.dumps(params)
        except TypeError:
            raise PresetError("params must be JSON-serialisable")
        out.update(effect=eff, params=copy.deepcopy(params), recipe=None)
    return out


def _clean_random_seconds(v):
    """None, or [min_s, max_s] ints with 10 <= min <= max <= 86400."""
    if v is None:
        return None
    if not isinstance(v, (list, tuple)) or len(v) != 2 or any(
            isinstance(x, bool) or not isinstance(x, int) for x in v):
        raise PresetError("random_seconds must be null or [min_s, max_s] integers")
    lo, hi = v
    if not 10 <= lo <= hi <= 86400:
        raise PresetError("random_seconds must satisfy 10 <= min <= max <= 86400")
    return [lo, hi]


def clean_playlist(raw, store, base=None):
    if not isinstance(raw, dict):
        raise PresetError("playlist must be an object")
    d = dict(base or {})
    d.update({k: v for k, v in raw.items() if k in ("name", "items", "shuffle", "random_seconds")})
    name = d.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PresetError("playlist needs a name")
    items = d.get("items") or []
    if not isinstance(items, list):
        raise PresetError("items must be a list")
    clean = []
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get("preset_id"), str):
            raise PresetError("each item needs a preset_id")
        if store is not None and not store.has_preset(it["preset_id"]):
            raise PresetError(f"unknown preset {it['preset_id']!r}")
        s = it.get("seconds", 60)
        if isinstance(s, bool) or not isinstance(s, (int, float)) or s <= 0:
            raise PresetError("seconds must be a positive number")
        clean.append({"preset_id": it["preset_id"], "seconds": float(min(max(s, 1), 86400))})
    return {"name": name.strip()[:60], "items": clean, "shuffle": bool(d.get("shuffle", False)),
            "random_seconds": _clean_random_seconds(d.get("random_seconds"))}


# --------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------
def atomic_write_json(path, data):
    path = str(path)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class PresetStore:
    """JSON file: {"presets": [user presets], "playlists": [...], "favorites": [builtin ids]}."""

    def __init__(self, path):
        self.path = str(path)
        self._lock = threading.RLock()
        self._presets, self._playlists, self._fav = [], [], set()
        self._load()

    def reload(self):
        """Re-read the file (after a restore); an unreadable file leaves an empty store."""
        with self._lock:
            self._presets, self._playlists, self._fav = [], [], set()
            self._load()

    def _load(self):
        try:
            with open(self.path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        self._presets = [p for p in data.get("presets", []) if isinstance(p, dict) and p.get("id")]
        self._playlists = [p for p in data.get("playlists", []) if isinstance(p, dict) and p.get("id")]
        self._fav = {f for f in data.get("favorites", []) if f in _BUILTIN_IDS}

    def _save(self):
        atomic_write_json(self.path, {"presets": self._presets, "playlists": self._playlists,
                                      "favorites": sorted(self._fav)})

    # ---- presets
    def _builtin(self, p):
        p = copy.deepcopy(p)
        p["favorite"] = p["id"] in self._fav
        return p

    def list_presets(self, favorites_only=False):
        with self._lock:
            out = [self._builtin(p) for p in BUILTIN_PRESETS] + copy.deepcopy(self._presets)
        return [p for p in out if p["favorite"]] if favorites_only else out

    def has_preset(self, pid):
        with self._lock:
            return pid in _BUILTIN_IDS or any(p["id"] == pid for p in self._presets)

    def get_preset(self, pid):
        with self._lock:
            for p in BUILTIN_PRESETS:
                if p["id"] == pid:
                    return self._builtin(p)
            for p in self._presets:
                if p["id"] == pid:
                    return copy.deepcopy(p)
        raise NotFound(f"no preset {pid!r}")

    def create_preset(self, raw):
        with self._lock:
            p = clean_preset(raw)
            p["id"] = "u-" + uuid.uuid4().hex[:10]
            self._presets.append(p)
            self._save()
            return copy.deepcopy(p)

    def update_preset(self, pid, raw):
        with self._lock:
            if pid in _BUILTIN_IDS:
                raise PresetError("built-in presets are read-only (you can favorite them)")
            for i, old in enumerate(self._presets):
                if old["id"] == pid:
                    p = clean_preset(raw, base=old)
                    p["id"] = pid
                    self._presets[i] = p
                    self._save()
                    return copy.deepcopy(p)
        raise NotFound(f"no preset {pid!r}")

    def delete_preset(self, pid):
        with self._lock:
            if pid in _BUILTIN_IDS:
                raise PresetError("built-in presets cannot be deleted")
            n = len(self._presets)
            self._presets = [p for p in self._presets if p["id"] != pid]
            if len(self._presets) == n:
                raise NotFound(f"no preset {pid!r}")
            for pl in self._playlists:   # drop dangling playlist items
                pl["items"] = [it for it in pl["items"] if it["preset_id"] != pid]
            self._save()

    def set_favorite(self, pid, value=True):
        with self._lock:
            if pid in _BUILTIN_IDS:
                (self._fav.add if value else self._fav.discard)(pid)
            else:
                for p in self._presets:
                    if p["id"] == pid:
                        p["favorite"] = bool(value)
                        break
                else:
                    raise NotFound(f"no preset {pid!r}")
            self._save()
            return self.get_preset(pid)

    # ---- playlists
    def list_playlists(self):
        with self._lock:
            return copy.deepcopy(self._playlists)

    def get_playlist(self, plid):
        with self._lock:
            for p in self._playlists:
                if p["id"] == plid:
                    return copy.deepcopy(p)
        raise NotFound(f"no playlist {plid!r}")

    def create_playlist(self, raw):
        with self._lock:
            p = clean_playlist(raw, self)
            p["id"] = "pl-" + uuid.uuid4().hex[:10]
            self._playlists.append(p)
            self._save()
            return copy.deepcopy(p)

    def update_playlist(self, plid, raw):
        with self._lock:
            for i, old in enumerate(self._playlists):
                if old["id"] == plid:
                    p = clean_playlist(raw, self, base=old)
                    p["id"] = plid
                    self._playlists[i] = p
                    self._save()
                    return copy.deepcopy(p)
        raise NotFound(f"no playlist {plid!r}")

    def delete_playlist(self, plid):
        with self._lock:
            n = len(self._playlists)
            self._playlists = [p for p in self._playlists if p["id"] != plid]
            if len(self._playlists) == n:
                raise NotFound(f"no playlist {plid!r}")
            self._save()


# --------------------------------------------------------------------------
# Playlist runner
# --------------------------------------------------------------------------
class PlaylistRunner:
    """Plays a playlist: apply_fn(preset) is called at start and whenever an item's time is up."""

    def __init__(self, store, apply_fn, clock=time.monotonic, rng=None):
        self.store, self.apply_fn, self.clock = store, apply_fn, clock
        self.rng = rng or random.Random()
        self._lock = threading.RLock()
        self._playlist = None
        self._order = []
        self._pos = 0
        self._deadline = 0.0

    def _make_order(self, pl):
        idx = [i for i, it in enumerate(pl["items"]) if self.store.has_preset(it["preset_id"])]
        if pl.get("shuffle"):
            self.rng.shuffle(idx)
        return idx

    def start(self, playlist_id):
        with self._lock:
            pl = self.store.get_playlist(playlist_id)
            order = self._make_order(pl)
            if not order:
                raise PresetError("playlist has no playable items")
            self._playlist, self._order, self._pos = pl, order, 0
            self._play_current()

    def _play_current(self):
        item = self._playlist["items"][self._order[self._pos]]
        rs = self._playlist.get("random_seconds")
        dur = self.rng.uniform(rs[0], rs[1]) if rs else item["seconds"]
        self._deadline = self.clock() + dur
        self.apply_fn(self.store.get_preset(item["preset_id"]))

    def stop(self):
        with self._lock:
            self._playlist = None
            self._order = []

    @property
    def running(self):
        return self._playlist is not None

    def tick(self):
        """Advance if the current item has run its time. Returns True if it advanced."""
        with self._lock:
            if self._playlist is None or self.clock() < self._deadline:
                return False
            self._pos += 1
            if self._pos >= len(self._order):
                try:   # pick up edits to the playlist between rounds
                    self._playlist = self.store.get_playlist(self._playlist["id"])
                except NotFound:
                    self.stop()
                    return False
                self._order = self._make_order(self._playlist)
                self._pos = 0
                if not self._order:
                    self.stop()
                    return False
            self._play_current()
            return True

    def current(self):
        with self._lock:
            if self._playlist is None:
                return None
            idx = self._order[self._pos]
            return {"playlist_id": self._playlist["id"], "index": idx,
                    "preset_id": self._playlist["items"][idx]["preset_id"],
                    "remaining_s": max(0.0, self._deadline - self.clock())}
