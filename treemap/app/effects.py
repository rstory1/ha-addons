#!/usr/bin/env python3
"""Stream effects to the tree using tree_coords.csv.

Usage:  python effects.py --effect spiral [--brightness 0.6] [--fps 30] [--duration 0]
Effects: sweep spiral rainbow_height twinkle rotate_plane test_axes cycle
         solid_warm solid_color (use --color R,G,B)

Notes: realtime UDP is RGB only. On RGBW strips WLED uses its own white
auto-calculation if enabled. WLED may also apply its own gamma to realtime
data; if colors look too dark/contrasty, try --gamma 1.0.
"""

import argparse
import csv
import json
import time

import numpy as np

import effects3d as _fx3d
import scene as _scene
import wled


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def smoothstep(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def hsv_to_rgb(h, s, v):
    """Vectorized HSV (0..1) -> RGB (N,3)."""
    h, s, v = np.broadcast_arrays(np.asarray(h, float), np.asarray(s, float), np.asarray(v, float))
    h6 = (h % 1.0) * 6.0
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def col(*rgb):
    return np.array(rgb, float)


# --------------------------------------------------------------------------
# Effects: f(t, x, y, z, r, theta) -> (N,3) floats 0..1   (theta in radians)
# --------------------------------------------------------------------------
def sweep(t, x, y, z, r, theta):
    """Warm band rising bottom -> top with soft edges, looping."""
    period = 6.0
    center = (t % period) / period * 1.5 - 0.25
    band = 1.0 - smoothstep(0.04, 0.18, np.abs(z - center))
    warm = col(1.0, 0.55, 0.12)
    return 0.04 * warm + band[:, None] * warm


def spiral(t, x, y, z, r, theta):
    """Candy-cane barber pole: red/white stripes winding up the tree."""
    phase = (theta / (2 * np.pi)) * 2 + z * 3.0 - t * 0.25  # 2 stripes, 3 twists/height
    m = np.clip(0.5 + 2.0 * np.sin(2 * np.pi * phase), 0.0, 1.0)  # soft-edged stripe mask
    return m[:, None] * col(1, 0, 0) + (1 - m)[:, None] * col(1, 1, 1)


def rainbow_height(t, x, y, z, r, theta):
    return hsv_to_rgb(z * 0.8 - t * 0.1, 1.0, 1.0)


_twinkle_state = {}


def twinkle(t, x, y, z, r, theta):
    """Warm white base at 40% plus random sparkles that fade out."""
    n = len(x)
    if n not in _twinkle_state:  # per-LED random phase and period (stateless in t)
        rng = np.random.default_rng(1234)
        _twinkle_state[n] = (rng.random(n), rng.uniform(1.5, 5.0, n))
    phase, period = _twinkle_state[n]
    u = (t / period + phase) % 1.0
    spark = np.where(u < 0.15, (1 - u / 0.15) ** 2, 0.0)
    base = 0.4 * col(255, 147, 41) / 255.0
    return base + spark[:, None] * col(1, 1, 1)


def rotate_plane(t, x, y, z, r, theta):
    """A vertical plane through the trunk rotating around it; green low, gold high."""
    a = t * 0.8
    d = -x * np.sin(a) + y * np.cos(a)  # signed distance to the plane
    band = 1.0 - smoothstep(0.03, 0.12, np.abs(d))
    green, gold = col(0.0, 0.8, 0.1), col(1.0, 0.7, 0.1)
    c = green * (1 - z)[:, None] + gold * z[:, None]
    return 0.05 * green + band[:, None] * c


def test_axes(t, x, y, z, r, theta):
    """x>0 red, y>0 green, top 10% blue. Both -> yellow; neither -> off."""
    out = np.zeros((len(x), 3))
    out[:, 0] = x > 0
    out[:, 1] = y > 0
    out[z > 0.9] = col(0, 0, 1)
    return out


def solid_warm(t, x, y, z, r, theta):
    """Warm white (255,147,41) on every LED."""
    return np.tile(col(255, 147, 41) / 255.0, (len(x), 1))


def solid_color(t, x, y, z, r, theta, color=(1.0, 1.0, 1.0)):
    """One solid color everywhere (color is RGB 0..1, chosen live in the GUI)."""
    return np.tile(np.asarray(color, float), (len(x), 1))


def pulse_color(t, x, y, z, r, theta, color=(1.0, 1.0, 1.0)):
    """One color breathing in and out (used for Home Assistant reaction alerts)."""
    k = 0.55 + 0.45 * np.sin(2 * np.pi * t * 1.2)
    return np.tile(np.asarray(color, float) * k, (len(x), 1))


# Registry: name -> f(t, x, y, z, r, theta) -> (N,3) floats 0..1
EFFECTS = {"sweep": sweep, "spiral": spiral, "rainbow_height": rainbow_height,
           "twinkle": twinkle, "rotate_plane": rotate_plane, "test_axes": test_axes,
           "solid_warm": solid_warm, "solid_color": solid_color,
           "pulse_color": pulse_color}
COLOR_EFFECTS = {"solid_color", "pulse_color"}  # effects that take a color= keyword
CYCLE_LIST = ["sweep", "spiral", "rainbow_height", "twinkle", "rotate_plane"]


def cycle(t, x, y, z, r, theta, slot=20.0, fade=2.0):
    """Run each effect for `slot` seconds, crossfading over the last `fade` s."""
    k = int(t // slot)
    local = t - k * slot
    cur = EFFECTS[CYCLE_LIST[k % len(CYCLE_LIST)]](t, x, y, z, r, theta)
    if local > slot - fade:
        nxt = EFFECTS[CYCLE_LIST[(k + 1) % len(CYCLE_LIST)]](t, x, y, z, r, theta)
        a = (local - (slot - fade)) / fade
        return (1 - a) * cur + a * nxt
    return cur


EFFECTS["cycle"] = cycle
EFFECTS.update(_fx3d.EFFECTS3D)      # fireworks, shooting_stars, ornaments, countdown, snow_globe, paint
# "scene" renders whatever recipe is currently loaded in scene.ACTIVE (set live from the GUI)
EFFECTS["scene"] = _scene.ACTIVE.effect


def list_effects():
    """[{name, description, uses_color}] for the GUI, registry order."""
    out = []
    for name, fn in EFFECTS.items():
        doc = (fn.__doc__ or "").strip().splitlines()
        out.append({"name": name, "description": doc[0] if doc else "",
                    "uses_color": name in COLOR_EFFECTS})
    return out


# Extra per-effect params the 3D effects understand (snow globe gravity, paint fade, countdown...).
EXTRA_PARAM_KEYS = ("gx", "gy", "gz", "fade_s", "target_epoch", "tz", "seed")


def render(name, t, c, color=None, extra=None):
    """Evaluate effect `name` at time t over coords dict `c`; color is RGB 0..255.
    `extra` (dict) is passed through to the 3D effects only (keys in EXTRA_PARAM_KEYS)."""
    fn = EFFECTS[name]
    kw = {}
    if name in COLOR_EFFECTS and color is not None:
        kw["color"] = np.asarray(color, float) / 255.0
    if extra and name in _fx3d.EFFECTS3D:
        kw.update({k: v for k, v in extra.items() if k in EXTRA_PARAM_KEYS and v is not None})
    if name == "scene":                       # layers can be aimed at strands / lights
        kw.update(node=c.get("node"), index=c.get("index"))
    return fn(t, c["x"], c["y"], c["z"], c["r"], c["theta"], **kw)


WARM_LIN = np.array([255.0, 147.0, 41.0]) / 255.0  # warm-white LED colour, linear 0..1


def to_uint8(rgb, gamma, brightness, rgbw=False):
    """Linear float RGB -> uint8. With rgbw=True returns (N,4): the part of each
    colour that matches the warm-white LED is moved to W *before* gamma, so
    'warm' (255,147,41) lands entirely on the real white LED."""
    lin = np.clip(rgb, 0.0, 1.0)
    if rgbw:
        w = np.min(lin / WARM_LIN, axis=1).clip(0.0, 1.0)
        rest = np.clip(lin - w[:, None] * WARM_LIN, 0.0, 1.0)
        lin = np.concatenate([rest, w[:, None]], axis=1)
    out = lin ** gamma * brightness
    return np.clip(np.rint(out * 255), 0, 255).astype(np.uint8)


def build_outputs(nodes, c, port, rgbw=False):
    """For each node: (coord rows feeding it, LED index per row, count, RealtimeUDP)."""
    outputs = []
    last_on_ip = {n["ip"]: i for i, n in enumerate(nodes)}   # strands sharing a controller: show once
    for i, n in enumerate(nodes):
        start = int(n.get("start", 0))
        rows = np.where(c["node"] == n["name"])[0]
        if len(rows) == 0:
            print(f"warning: no coords for node {n['name']}")
        leds = c["index"][rows]
        keep = leds < n["count"]
        outputs.append((rows[keep], leds[keep], n["count"],
                        wled.RealtimeDDP(n["ip"], n["count"], True, start, last_on_ip[n["ip"]] == i) if (rgbw or n.get("rgbw"))
                        else wled.RealtimeUDP(n["ip"], n["count"], port, start)))
    return outputs


def send_frame(outputs, rgb8):
    for rows, leds, count, udp in outputs:
        frame = np.zeros((count, rgb8.shape[1]), np.uint8)
        frame[leds] = rgb8[rows]
        udp.send(frame)


def close_outputs(outputs):
    for *_, udp in outputs:
        try:
            udp.blackout()
        except OSError as e:
            print("blackout warning:", e)
        udp.close()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def load_coords(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    f64 = lambda k: np.array([float(r[k]) for r in rows])
    return {
        "node": np.array([r["node"] for r in rows]),
        "index": np.array([int(r["index"]) for r in rows]),
        "x": f64("x"), "y": f64("y"), "z": f64("z"), "r": f64("r"),
        "theta": np.radians(f64("theta_deg")),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--effect", default="spiral", choices=sorted(EFFECTS))
    ap.add_argument("--brightness", type=float, default=0.6)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--duration", type=float, default=0, help="seconds; 0 = forever")
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--color", default="255,255,255", help="R,G,B for solid_color")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--coords", default="tree_coords.csv")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    c = load_coords(args.coords)
    color = [int(v) for v in args.color.split(",")]
    outputs = build_outputs(cfg["nodes"], c, cfg.get("udp_port", 21324), cfg.get("rgbw", False))

    dt = 1.0 / args.fps
    print(f"Streaming '{args.effect}' at {args.fps:g} fps. Ctrl+C to stop.")
    t0 = time.perf_counter()
    next_t = t0
    try:
        while True:
            t = time.perf_counter() - t0
            if args.duration and t >= args.duration:
                break
            rgb = render(args.effect, t, c, color)
            send_frame(outputs, to_uint8(rgb, args.gamma, args.brightness, cfg.get("rgbw", False)))
            next_t += dt
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()  # fell behind; don't try to catch up
    except KeyboardInterrupt:
        pass
    finally:
        close_outputs(outputs)
        print("Stopped; lights off (WLED returns to its own state after ~2 s).")


if __name__ == "__main__":
    main()
