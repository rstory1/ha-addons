#!/usr/bin/env python3
"""3D-aware tree effects: fireworks, shooting_stars, ornaments, countdown, snow_globe, paint.

Same conventions as effects.EFFECTS: f(t, x, y, z, r, theta, **params) -> (N,3) floats 0..1
(linear, before gamma/brightness; the RGBW warm-white split happens later in effects.to_uint8).
`t` is the virtual effect time in seconds (speed already integrated, restarts at 0 when an
effect is (re)started). Every function accepts and ignores unknown keyword params, so the
caller may pass the whole params dict (+ color=...).

Common params: seed (int, default 7) and inst (str, default "default"). Stateful effects keep
their state in _STATES[(effect_name, inst)], and reset when the coords, seed or t (going
backwards) change. Run two copies of an effect by giving them different `inst` values.

Geometry is derived from the coords (cone height h = max z - min z, ~1.0 in the app's
normalised coordinates, base radius ~0.4), so everything scales with the tree.

Effect params
  fireworks       rate=0.9 shells/s
  shooting_stars  rate=1.3 stars/s
  ornaments       count=11 (8..14), radius=0.11
  countdown       target_epoch=<next local midnight>, tz=<IANA name, default local>,
                  fill_s=60, show_s=60, now=<epoch override, for tests/preview>
  snow_globe      gx, gy, gz = gravity vector in tree coords (default 0,0,-1), flakes=110
  paint           fade_s=0 (0 = hold), base=[r,g,b] 0..1, canvas=<PaintCanvas, default PAINT>
"""

import colorsys
import math
import threading
import time
from datetime import datetime, timedelta

import numpy as np

TAU = 2.0 * math.pi
WARM = np.array([255.0, 147.0, 41.0]) / 255.0

_STATES = {}
_STATES_LOCK = threading.Lock()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _sstep(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _hsv(h, s=1.0, v=1.0):
    return np.array(colorsys.hsv_to_rgb(h % 1.0, s, v), float)


def _num(v, default, lo, hi):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return min(max(v, lo), hi)


def _int(v, default):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _unit(v, default=(0.0, 0.0, -1.0)):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 and math.isfinite(n) else np.asarray(default, float)


class _Geom:
    """Tree geometry derived from the LED coords."""

    def __init__(self, x, y, z):
        self.P = np.stack([x, y, z], axis=1).astype(float)
        self.n = len(x)
        self.zlo = float(self.P[:, 2].min())
        self.h = max(float(self.P[:, 2].max()) - self.zlo, 1e-6)
        self.zn = (self.P[:, 2] - self.zlo) / self.h
        rr = np.hypot(self.P[:, 0], self.P[:, 1])
        self.Rb = max(float(np.percentile(rr / np.clip(1 - self.zn, 0.1, 1), 90)), 1e-3)
        self.c0 = np.array([0.0, 0.0, self.zlo + 0.45 * self.h])
        self.U = self.P - self.c0
        self.Rs = float(np.linalg.norm(self.U, axis=1).max()) + 0.05 * self.h

    def cone_r(self, zn):
        return self.Rb * (1.0 - zn)


def _state(name, inst, seed, x, y, z):
    """Per-instance state dict, rebuilt when coords or seed change."""
    key = (name, str(inst))
    with _STATES_LOCK:
        st = _STATES.get(key)
        if st is not None and st["seed"] == seed and st["n"] == len(x):
            ox, oy, oz = st["xyz"]
            if (ox is x and oy is y and oz is z) or (
                    np.array_equal(ox, x) and np.array_equal(oy, y) and np.array_equal(oz, z)):
                return st
        st = {"seed": seed, "n": len(x),
              "xyz": (np.array(x, float), np.array(y, float), np.array(z, float)),
              "G": _Geom(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)),
              "ev": {}, "last_t": None}
        st["rng"] = np.random.default_rng((seed, 99))
        st["hash"] = st["rng"].random(len(x))
        st["hash2"] = st["rng"].random(len(x))
        _STATES[key] = st
        return st


def reset_state():
    """Forget all effect state (tests / manual reset)."""
    with _STATES_LOCK:
        _STATES.clear()


def _event(st, kind, k, make):
    ev = st["ev"]
    key = (kind, k)
    e = ev.get(key)
    if e is None:
        e = ev[key] = make(np.random.default_rng((st["seed"], hash(kind) & 0xFFFF, int(k) + 7)))
        if len(ev) > 64:  # prune oldest
            for old in sorted(ev, key=lambda kk: kk[1])[:len(ev) - 48]:
                del ev[old]
    return e


# --------------------------------------------------------------------------
# fireworks
# --------------------------------------------------------------------------
_FW_HUES = [0.0, 0.07, 0.13, 0.30, 0.50, 0.60, 0.72, 0.85, 0.95]
_FW_DUR = 2.5


def _fw_make(rng, launch):
    h1 = _FW_HUES[rng.integers(len(_FW_HUES))] + rng.uniform(-0.02, 0.02)
    two = rng.random() < 0.4
    return {"launch": launch, "rise": rng.uniform(0.75, 1.05), "phi": rng.uniform(0, TAU),
            "zb": rng.uniform(0.48, 0.82), "Rmax": rng.uniform(0.26, 0.40),
            "c1": _hsv(h1, rng.uniform(0.75, 1.0)), "two": two,
            "c2": _hsv(h1 + rng.choice([0.33, 0.5, 0.17]), 0.9), "w": rng.uniform(0.9, 1.1)}


def _fireworks_core(st, t, rate):
    G = st["G"]
    P, h = G.P, G.h
    out = np.zeros((G.n, 3))
    period = 1.0 / rate
    life = 1.05 + _FW_DUR
    k0 = max(0, int(math.floor((t - life) / period)) - 1)
    k1 = int(math.floor(t / period)) + 1
    for k in range(k0, k1 + 1):
        def mk(rng, k=k):
            return _fw_make(rng, k * period + rng.random() * 0.6 * period)
        e = _event(st, "fw", k, mk)
        tau = t - e["launch"]
        if tau < 0 or tau > e["rise"] + _FW_DUR:
            continue
        cphi = np.array([math.cos(e["phi"]), math.sin(e["phi"])])
        rf = 0.72

        def path(zn):
            rad = rf * G.cone_r(zn)
            return np.array([cphi[0] * rad, cphi[1] * rad, G.zlo + zn * h])

        if tau < e["rise"]:           # rocket with a spark tail
            s = tau / e["rise"]
            zn = 0.03 + (e["zb"] - 0.03) * (1 - (1 - s) ** 2)
            hp = path(zn)
            dxy2 = (P[:, 0] - hp[0]) ** 2 + (P[:, 1] - hp[1]) ** 2
            dz = hp[2] - P[:, 2]
            head = np.exp(-(dxy2 + dz ** 2) / (2 * (0.05 * h) ** 2))
            tail = np.where(dz > 0, np.exp(-dz / (0.13 * h)), 0.0) * np.exp(-dxy2 / (2 * (0.07 * h) ** 2))
            flick = 0.7 + 0.3 * np.sin(st["hash"] * 50 + tau * 40)
            inten = head * 1.3 + tail * 0.8 * flick
            out += inten[:, None] * np.array([1.0, 0.8, 0.45])
            continue
        ts = tau - e["rise"]
        c = path(e["zb"]).copy()
        c[2] -= 0.5 * 0.10 * h * ts * ts                       # gravity sag of the whole shell
        R = e["Rmax"] * h * (1 - math.exp(-ts * 3.4)) + 0.01
        d = np.linalg.norm(P - c, axis=1)
        width = (0.055 + 0.03 * ts) * h
        front = np.exp(-((d - R) / width) ** 2)
        inner = np.where(d < R, 0.35 * np.exp(-(R - d) / (0.17 * h)), 0.0)
        fade = max(0.0, 1 - ts / (_FW_DUR * e["w"])) ** 1.5
        sp = np.sin(st["hash"] * 61.0 + ts * (13.0 + 12.0 * st["hash2"]))
        spark = 0.45 + 0.55 * np.clip(2.2 * sp - 0.2, 0, 1) if ts > 0.5 else 0.8 + 0.2 * sp
        inten = 1.5 * (front + inner) * fade * spark
        cols = e["c1"][None, :] * np.ones((G.n, 1))
        if e["two"]:
            m = _sstep(0.35 * R, 0.95 * R, d)[:, None]
            cols = cols * (1 - m) + e["c2"][None, :] * m
        ember = np.array([1.0, 0.45, 0.1])
        mix = min(ts / _FW_DUR, 1.0) * 0.35
        cols = cols * (1 - mix) + ember * mix
        out += inten[:, None] * cols
        if ts < 0.35:                                          # initial white flash
            fl = 1.3 * math.exp(-ts / 0.09) * np.exp(-(d / (0.3 * h)) ** 2)
            out += fl[:, None] * np.array([1.0, 0.95, 0.85])
    return out


def fireworks(t, x, y, z, r, theta, seed=7, rate=0.9, inst="default", **_):
    """Rockets rise inside the cone and burst into expanding, sagging, sparkling shells."""
    st = _state("fireworks", inst, _int(seed, 7), x, y, z)
    rate = _num(rate, 0.9, 0.1, 4.0)
    out = _fireworks_core(st, float(t), rate)
    out += np.array([0.012, 0.014, 0.04])                      # dark navy night
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------
# shooting stars
# --------------------------------------------------------------------------
def _star_make(rng, start):
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    a = rng.normal(size=3)
    e1 = a - n * (a @ n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return {"start": start, "n": n, "e1": e1, "e2": e2, "omega": rng.uniform(2.2, 3.4),
            "span": rng.uniform(2.2, 3.4), "tint": rng.choice([0.0, 0.5, 1.0]),
            "tail": rng.uniform(1.0, 1.5)}


def shooting_stars(t, x, y, z, r, theta, seed=7, rate=1.3, inst="default", **_):
    """Bright streaks with fading tails racing along random great-circle paths."""
    st = _state("shooting_stars", inst, _int(seed, 7), x, y, z)
    G = st["G"]
    rate = _num(rate, 1.3, 0.1, 6.0)
    t = float(t)
    nslot = 3
    per = nslot / rate
    out = np.zeros((G.n, 3))
    Un = G.U / np.linalg.norm(G.U, axis=1, keepdims=True)
    for slot in range(nslot):
        kmax = int(math.floor(t / per)) + 1
        for k in range(max(0, kmax - 2), kmax + 1):
            def mk(rng, k=k, slot=slot):
                return _star_make(rng, (k + slot / nslot) * per + rng.random() * 0.45 * per)
            e = _event(st, "star%d" % slot, k, mk)
            tau = t - e["start"]
            dur = e["span"] / e["omega"] + 0.3
            if tau < 0 or tau > dur:
                continue
            head = min(e["omega"] * tau, e["span"])
            u1 = Un @ e["e1"]
            u2 = Un @ e["e2"]
            perp = Un @ e["n"]
            phi = np.arctan2(u2, u1) % TAU
            behind = head - phi
            on = (behind >= -0.03) & (phi <= e["span"])
            wid = 0.20 + 0.10 * np.clip(behind, 0, 2) / 2          # tail widens slightly
            lat = np.exp(-(perp / wid) ** 2)
            along = np.where(behind >= 0, np.exp(-behind / e["tail"]), np.exp(-(behind / 0.03) ** 2))
            life = float(np.clip((dur - tau) / 0.4, 0, 1)) if tau > dur - 0.4 else 1.0
            inten = np.where(on, lat * along, 0.0) * life
            hot = np.exp(-np.clip(behind, 0, 5) / 0.18)            # head is white-hot
            tint = np.array([0.55, 0.75, 1.0]) * e["tint"] + np.array([1.0, 0.8, 0.45]) * (1 - e["tint"])
            col = tint[None, :] * (1 - hot[:, None]) + hot[:, None]
            out += (2.2 * inten)[:, None] * col
    tw = 0.5 + 0.5 * np.sin(st["hash"] * 40 + t * (0.8 + 1.6 * st["hash2"]))
    base = (0.03 + 0.05 * tw * (st["hash2"] > 0.5))[:, None] * np.array([0.55, 0.7, 1.0])
    return np.clip(out + base + np.array([0.004, 0.006, 0.02]), 0.0, 1.0)


# --------------------------------------------------------------------------
# ornaments
# --------------------------------------------------------------------------
_ORN_COLORS = [(1.0, 0.04, 0.06), (1.0, 0.62, 0.05), (0.08, 0.2, 1.0), (0.8, 0.05, 0.9),
               (0.0, 0.85, 0.75), (1.0, 0.12, 0.5), (0.95, 0.9, 0.2), (0.15, 1.0, 0.2)]


def _ornament_setup(st, count, radius):
    G = st["G"]
    rng = np.random.default_rng((st["seed"], 5))
    # farthest-point sampling over LED positions -> evenly spread baubles
    idx = [int(rng.integers(G.n))]
    dmin = np.linalg.norm(G.P - G.P[idx[0]], axis=1)
    for _ in range(count - 1):
        cand = np.argsort(-dmin)[:max(3, G.n // 25)]
        j = int(rng.choice(cand))
        idx.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(G.P - G.P[j], axis=1))
    C = G.P[idx] + rng.normal(0, 0.012 * G.h, (count, 3))
    cols = np.array([_ORN_COLORS[i % len(_ORN_COLORS)] for i in rng.permutation(count)], float)
    st["orn"] = {"key": (count, round(radius, 4)), "C": C, "cols": cols,
                 "period": rng.uniform(2.6, 5.6, count), "phase": rng.random(count),
                 "rad": radius * G.h * rng.uniform(0.85, 1.2, count)}


def ornaments(t, x, y, z, r, theta, seed=7, count=11, radius=0.11, inst="default", **_):
    """8-14 glowing baubles of saturated colour that gently pulse over a dim warm base."""
    st = _state("ornaments", inst, _int(seed, 7), x, y, z)
    G = st["G"]
    count = int(min(max(_int(count, 11), 8), 14))
    radius = _num(radius, 0.11, 0.03, 0.3)
    if st.get("orn", {}).get("key") != (count, round(radius, 4)):
        _ornament_setup(st, count, radius)
    o = st["orn"]
    d = np.linalg.norm(G.P[:, None, :] - o["C"][None, :, :], axis=2)         # (n, m)
    w = np.clip(1.0 - d / o["rad"][None, :], 0.0, 1.0)
    soft = w * w * (3 - 2 * w)
    pulse = 0.62 + 0.38 * np.sin(TAU * (float(t) / o["period"] + o["phase"]))
    core = np.exp(-(d / (0.3 * o["rad"][None, :])) ** 2)                      # glassy highlight
    inten = soft * pulse[None, :]
    rgb = inten @ o["cols"] + (0.28 * core * pulse[None, :]).sum(axis=1)[:, None]
    shimmer = 0.85 + 0.15 * np.sin(st["hash"] * 30 + float(t) * (0.5 + st["hash2"]))
    base = (0.16 * shimmer)[:, None] * WARM
    return np.clip(base + rgb, 0.0, 1.0)


# --------------------------------------------------------------------------
# countdown
# --------------------------------------------------------------------------
def next_local_midnight(now, tz=None):
    """Epoch seconds of the next local midnight after `now` (tz = IANA name or None for local)."""
    zone = None
    if tz:
        try:
            from zoneinfo import ZoneInfo
            zone = ZoneInfo(str(tz))
        except Exception:
            zone = None
    dt = datetime.fromtimestamp(now, zone) if zone else datetime.fromtimestamp(now).astimezone()
    nxt = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    if zone is None:
        nxt = nxt.replace(tzinfo=None).astimezone()
    return nxt.timestamp()


def countdown(t, x, y, z, r, theta, target_epoch=None, tz=None, fill_s=60.0, show_s=60.0,
              now=None, seed=7, inst="default", **_):
    """Tree fills bottom to top over the last minute before the target, ring each second, then fireworks."""
    st = _state("countdown", inst, _int(seed, 7), x, y, z)
    G = st["G"]
    fill_s = _num(fill_s, 60.0, 5.0, 3600.0)
    show_s = _num(show_s, 60.0, 5.0, 3600.0)
    now = time.time() if now is None else float(now)
    try:
        target = float(target_epoch) if target_epoch not in (None, "") else next_local_midnight(now, tz)
    except (TypeError, ValueError):
        target = next_local_midnight(now, tz)
    rem = target - now
    zn = G.zn
    wait = (0.07 + 0.03 * np.sin(st["hash"] * 30 + float(t) * (0.4 + st["hash2"])))[:, None] * WARM
    if rem < -show_s:
        return np.clip(wait, 0, 1)
    if rem <= 0:                                              # zero: grand finale
        out = _fireworks_core(st, now - target, 2.0)
        return np.clip(out + np.array([0.012, 0.014, 0.04]), 0.0, 1.0)
    if rem > fill_s:
        return np.clip(wait, 0, 1)
    frac = 1.0 - rem / fill_s
    sf = 1.0 - (rem % 1.0)                                    # 0 right after each tick -> 1
    pulse = (1 - sf) ** 2
    urgent = 1.0 if rem > 10 else 1.6
    front = frac
    inside = 1.0 - _sstep(front - 0.02, front + 0.02, zn)
    hue = 0.0 + 0.11 * zn                                     # red at the bottom -> gold higher
    cols = _hsv_arr(hue)
    body = inside[:, None] * cols * (0.7 + 0.3 * pulse)
    ring_w = 0.035 + 0.16 * sf
    ring = np.exp(-((zn - front) / ring_w) ** 2) * pulse * urgent
    ring_col = np.array([1.0, 0.92, 0.7])
    unlit = (0.03 + 0.02 * np.sin(st["hash"] * 20 + t))[:, None] * np.array([0.5, 0.65, 1.0])
    out = body + ring[:, None] * ring_col + unlit * (1 - inside)[:, None]
    if rem <= 10:                                             # whole-tree heartbeat each second
        out += (0.25 * pulse) * ring_col[None, :] * inside[:, None]
    return np.clip(out, 0.0, 1.0)


def _hsv_arr(h):
    h = np.asarray(h, float)
    return np.stack([np.array(colorsys.hsv_to_rgb(float(v), 1.0, 1.0)) for v in h])


# --------------------------------------------------------------------------
# snow globe
# --------------------------------------------------------------------------
def _snow_init(st, nflakes):
    G = st["G"]
    rng = np.random.default_rng((st["seed"], 31))
    # start populated: points uniformly inside the bounding sphere
    pts = rng.normal(size=(nflakes, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    pts *= (rng.random(nflakes) ** (1 / 3))[:, None] * G.Rs
    st["snow"] = {"rng": rng, "p": G.c0 + pts, "v": np.zeros((nflakes, 3)),
                  "f": rng.uniform(0.8, 2.6, (nflakes, 3)), "ph": rng.uniform(0, TAU, (nflakes, 3)),
                  "bright": rng.uniform(0.6, 1.0, nflakes),
                  "g_s": np.array([0.0, 0.0, -1.0]), "g_raw": None, "amp": 0.0,
                  "pile": 0.06, "last_t": None, "t_mem": 0.0}


def _snow_respawn(S, G, idx, ghat):
    """Re-enter flakes `idx` on the upstream hemisphere of the bounding sphere."""
    rng = S["rng"]
    m = len(idx)
    a = np.cross(ghat, [1.0, 0.0, 0.0] if abs(ghat[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(ghat, a)
    rad = G.Rs * np.sqrt(rng.random(m))
    ang = rng.uniform(0, TAU, m)
    w = a[None, :] * (rad * np.cos(ang))[:, None] + b[None, :] * (rad * np.sin(ang))[:, None]
    depth = np.sqrt(np.maximum(G.Rs ** 2 - rad ** 2, 0.0))
    S["p"][idx] = G.c0 + w - ghat[None, :] * depth[:, None] * 0.98
    S["v"][idx] = ghat * 0.1 * G.h


def snow_globe(t, x, y, z, r, theta, gx=0.0, gy=0.0, gz=-1.0, flakes=110, seed=7, inst="default", **_):
    """Flakes fall along a (smoothed) gravity vector, pile up on the floor, and swirl when gravity jumps."""
    st = _state("snow_globe", inst, _int(seed, 7), x, y, z)
    G = st["G"]
    nfl = int(min(max(_int(flakes, 110), 10), 300))
    if "snow" not in st or len(st["snow"]["p"]) != nfl:
        _snow_init(st, nfl)
    S = st["snow"]
    t = float(t)
    if S["last_t"] is not None and t < S["last_t"] - 1e-9:   # effect restarted
        _snow_init(st, nfl)
        S = st["snow"]
    dt = 0.0 if S["last_t"] is None else min(max(t - S["last_t"], 0.0), 0.1)
    S["last_t"] = t
    graw = np.array([_num(gx, 0.0, -1e6, 1e6), _num(gy, 0.0, -1e6, 1e6), _num(gz, -1.0, -1e6, 1e6)])
    graw = _unit(graw)
    if S["g_raw"] is None:
        S["g_raw"], S["g_s"] = graw.copy(), graw.copy()
    if dt > 0:
        rate = float(np.linalg.norm(graw - S["g_raw"])) / dt                 # raw gravity change per second
        S["amp"] = max(S["amp"] * math.exp(-dt / 1.4), float(np.clip((rate - 0.6) / 1.6, 0, 1)))
        if rate > 0.6:   # a kick: add a random impulse so the flakes visibly get shaken
            imp = S["rng"].normal(size=S["v"].shape)
            S["v"] += imp * (0.35 * G.h * float(np.clip((rate - 0.6) / 1.6, 0, 1)))
        S["g_raw"] = graw
        S["g_s"] = _unit(S["g_s"] + (graw - S["g_s"]) * (1 - math.exp(-dt / 0.35)), graw)
    ghat = S["g_s"]
    amp = S["amp"]
    p, v = S["p"], S["v"]
    if dt > 0:
        vt = 0.15 * G.h
        wob = np.sin(S["f"] * t + S["ph"])
        tgt = ghat[None, :] * vt + (0.025 + 0.2 * amp) * G.h * wob
        if amp > 0.02:                                       # vortex around the gravity axis
            rel = p - G.c0
            tgt += np.cross(ghat, rel) * (2.2 * amp)
        v += (tgt - v) * (1 - math.exp(-dt * 1.8))
        p += v * dt
        gone = np.nonzero(np.linalg.norm(p - G.c0, axis=1) > G.Rs + 0.05 * G.h)[0]
        if len(gone):
            _snow_respawn(S, G, gone, ghat)
            S["pile"] = min(S["pile"] + 0.0016 * len(gone), 0.09)
        S["pile"] *= math.exp(-dt * 3.0 * amp)               # shaking knocks the pile loose
        S["pile"] = max(S["pile"], 0.0)
    # render
    d2 = ((G.P[:, None, :] - p[None, :, :]) ** 2).sum(axis=2)
    sig = 0.07 * G.h
    tw = 0.75 + 0.25 * np.sin(S["f"][:, 0] * 3.0 * t + S["ph"][:, 1])
    lum = (np.exp(-d2 / (2 * sig * sig)) * (S["bright"] * tw)[None, :]).sum(axis=1)
    proj = G.P @ ghat
    lo, hi = float(proj.min()), float(proj.max())
    s = (proj - lo) / max(hi - lo, 1e-6)
    level = S["pile"]
    pile = _sstep(1.0 - level - 0.035, 1.0 - level, s) if level > 1e-4 else np.zeros(G.n)
    pile *= 0.55 + 0.25 * np.sin(st["hash"] * 40 + t * 1.3)
    flake = np.array([0.9, 0.96, 1.0])
    bg = (0.05 + 0.05 * (1 - G.zn))[:, None] * np.array([0.1, 0.25, 1.0])     # deep midnight blue
    out = bg + np.clip(1.3 * lum, 0, 1.2)[:, None] * flake + pile[:, None] * np.array([0.8, 0.9, 1.0])
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------
# paint
# --------------------------------------------------------------------------
class PaintCanvas:
    """Thread-safe per-LED paint layer shared between the API (brush strokes) and the effect.

    Colours are RGB 0..255 on input. Positions come from coords bound with bind() (done
    automatically each frame by the paint effect, or via PaintCanvas(x, y, z)). A stroke
    painted before any coords are known is ignored.
    """

    def __init__(self, x=None, y=None, z=None):
        self._lock = threading.Lock()
        self._P = None
        self._col = None      # (n,3) 0..1
        self._a = None        # (n,) 0..1 paint strength
        self._last_t = None
        self.version = 0
        if x is not None:
            self.bind(x, y, z)

    def bind(self, x, y, z):
        """Attach LED positions; the canvas is cleared when the LED set changes."""
        P = np.stack([np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)], axis=1)
        with self._lock:
            if self._P is not None and self._P.shape == P.shape and np.array_equal(self._P, P):
                return
            self._P = P
            self._col = np.zeros((len(P), 3))
            self._a = np.zeros(len(P))
            self.version += 1

    @property
    def n(self):
        return 0 if self._P is None else len(self._P)

    @staticmethod
    def _rgb(rgb):
        c = np.clip(np.asarray(rgb, float).reshape(3) / 255.0, 0.0, 1.0)
        return c

    def brush(self, center_xyz, radius, rgb):
        """Paint LEDs within `radius` (tree units) of center_xyz with soft falloff.
        Returns the number of LEDs touched."""
        c = self._rgb(rgb)
        radius = max(float(radius), 1e-6)
        with self._lock:
            if self._P is None:
                return 0
            d2 = ((self._P - np.asarray(center_xyz, float).reshape(3)) ** 2).sum(axis=1)
            q = d2 / (radius * radius)
            m = q < 1.0
            if not m.any():
                return 0
            w = (1.0 - q[m]) ** 2
            a0 = self._a[m]
            a1 = a0 + w * (1 - a0)
            self._col[m] = (self._col[m] * (a0 * (1 - w))[:, None] + c[None, :] * w[:, None]) \
                / np.maximum(a1, 1e-9)[:, None]
            self._a[m] = a1
            self.version += 1
            return int(m.sum())

    def brush_led(self, index, radius, rgb):
        """Brush centred on LED `index` (handy for tap-to-paint in the 3D view)."""
        with self._lock:
            if self._P is None or not 0 <= int(index) < len(self._P):
                return 0
            c = self._P[int(index)].copy()
        return self.brush(c, radius, rgb)

    def fill(self, rgb):
        c = self._rgb(rgb)
        with self._lock:
            if self._P is None:
                return
            self._col[:] = c
            self._a[:] = 1.0
            self.version += 1

    def clear(self):
        with self._lock:
            if self._a is not None:
                self._a[:] = 0.0
                self.version += 1

    def render(self, base, t=None, fade_s=0.0):
        """(n,3) 0..1: base blended with paint; paint decays linearly to base over fade_s (0 = hold)."""
        with self._lock:
            if self._P is None:
                return None
            if t is not None:
                if self._last_t is not None and fade_s > 0 and t > self._last_t:
                    self._a = np.maximum(self._a - (t - self._last_t) / fade_s, 0.0)
                self._last_t = t
            a = self._a[:, None]
            return base * (1 - a) + self._col * a


PAINT = PaintCanvas()   # the shared canvas the app's /api/paint endpoints should talk to


def paint(t, x, y, z, r, theta, fade_s=0.0, base=None, canvas=None, **_):
    """Free-hand paint: colours brushed onto the tree stay (or fade to the base over fade_s)."""
    cv = canvas if isinstance(canvas, PaintCanvas) else PAINT
    cv.bind(x, y, z)
    b = np.asarray(base if base is not None else (0.05, 0.03, 0.01), float).reshape(3)
    out = cv.render(b[None, :] * np.ones((len(x), 1)), float(t), _num(fade_s, 0.0, 0.0, 3600.0))
    if out is None:
        out = np.tile(b, (len(x), 1))
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------
# registry + presets
# --------------------------------------------------------------------------
EFFECTS3D = {"fireworks": fireworks, "shooting_stars": shooting_stars, "ornaments": ornaments,
             "countdown": countdown, "snow_globe": snow_globe, "paint": paint}


def _fx(pid, name, icon, effect, brightness=0.6, **params):
    return {"id": pid, "name": name, "kind": "effect", "effect": effect, "params": params,
            "recipe": None, "brightness": brightness, "favorite": False, "builtin": True, "icon": icon}


PRESETS3D = [
    _fx("fireworks", "Fireworks", "🎆", "fireworks", 0.7),
    _fx("shooting-stars", "Shooting stars", "🌠", "shooting_stars", 0.7),
    _fx("ornaments", "Ornaments", "🔮", "ornaments", 0.65),
    _fx("new-year-countdown", "New Year countdown", "🥂", "countdown", 0.7),
    _fx("snow-globe", "Snow globe", "⛄", "snow_globe", 0.65, gx=0.0, gy=0.0, gz=-1.0),
]
