"""Live-preview helpers (no FastAPI): FrameTap holds the latest display frame,
render_preview renders one frame without touching WLED."""

import base64
import threading

import numpy as np

import effects

WARM_RGB = np.array([255.0, 147.0, 41.0]) / 255.0


def to_display_rgb(frame):
    """uint8 (n,3) or (n,4 RGBW) -> uint8 (n,3) approximate display colour."""
    a = np.asarray(frame)
    if a.ndim != 2 or a.shape[1] not in (3, 4):
        raise ValueError(f"frame must be (n,3) or (n,4), got {a.shape}")
    a = a.astype(np.float32)
    if a.shape[1] == 4:
        a = a[:, :3] + a[:, 3:4] * WARM_RGB[None, :]
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


class FrameTap:
    """Thread-safe holder for the newest display frame."""

    def __init__(self):
        self._lock = threading.Lock()
        self._seq = 0
        self._n = 0
        self._b64 = ""

    def push(self, frame):
        rgb = to_display_rgb(frame)
        b64 = base64.b64encode(np.ascontiguousarray(rgb).tobytes()).decode("ascii")
        with self._lock:
            self._seq += 1
            self._n = int(rgb.shape[0])
            self._b64 = b64

    def clear(self):
        with self._lock:
            self._seq += 1
            self._n = 0
            self._b64 = ""

    def latest(self):
        with self._lock:
            return {"seq": self._seq, "n": self._n, "rgb_b64": self._b64}


def _as_coord_dict(coords):
    """Accept effects.load_coords() dict, or the /api/coords JSON ({'points': [...]})."""
    if isinstance(coords, dict) and "points" in coords:
        pts = coords["points"]
        x = np.array([p["x"] for p in pts], float)
        y = np.array([p["y"] for p in pts], float)
        z = np.array([p["z"] for p in pts], float)
        return {"x": x, "y": y, "z": z, "r": np.hypot(x, y), "theta": np.arctan2(y, x)}
    return coords


def render_preview(effect_name, params, coords, t):
    """One frame, uint8 (n,3) display colours, never sent to WLED.
    params: dict with optional brightness (0.6), gamma (2.2), color ([R,G,B] 0..255).
    Uses RGB output (display colours; RGBW is only a hardware split)."""
    params = params or {}
    c = _as_coord_dict(coords)
    rgb = effects.render(effect_name, float(t), c, params.get("color"))
    return effects.to_uint8(rgb, params.get("gamma", 2.2), params.get("brightness", 0.6), False)
