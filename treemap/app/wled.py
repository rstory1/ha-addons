"""Small WLED helper: device info, realtime UDP (DNRGB) streaming, JSON fallback.

WLED setup notes
----------------
* Realtime UDP must be enabled in WLED:  Config > Sync Interfaces > Realtime >
  "Receive UDP realtime" (on by default).  Default UDP port is 21324.
* While WLED is receiving realtime packets it overrides its own effects.  When
  packets stop for `timeout` seconds (we use 2) it falls back to whatever it
  was doing before, so the lights will NOT stay dark after we stop sending.
* Realtime UDP carries RGB only.  On RGBW strips WLED derives the white channel
  itself if "Auto-calculate white channel from RGB" is enabled (Config > LED
  Preferences).
"""

import socket

import numpy as np
import requests

DNRGB = 4                 # WLED realtime protocol id: DNRGB (start index + RGB)
TIMEOUT_S = 2             # seconds WLED keeps the realtime override alive
MAX_LEDS_PER_PACKET = 489  # 489*3 + 4 header bytes = 1471 <= 1472 (1500 MTU)

_session = requests.Session()  # reuse the TCP connection for the JSON fallback


# --------------------------------------------------------------------------
# Device info
# --------------------------------------------------------------------------
def get_info(ip, timeout=3.0):
    """GET http://ip/json/info and return the parsed dict (raises on failure)."""
    r = _session.get(f"http://{ip}/json/info", timeout=timeout)
    r.raise_for_status()
    return r.json()


def led_summary(info):
    """Return (led_count, is_rgbw) from an info dict; tolerates missing keys."""
    leds = info.get("leds") or {}
    count = int(leds.get("count") or 0)
    rgbw = bool(leds.get("rgbw", False))
    return count, rgbw


# --------------------------------------------------------------------------
# Realtime UDP (DNRGB)
# --------------------------------------------------------------------------
def get_outputs(ip, timeout=2.5):
    """[{start, count, reversed}] of the LED outputs configured in WLED (one per strand on a
    multi-output controller), sorted by start. [] if WLED does not say (old version, PIN lock)."""
    try:
        r = _session.get(f"http://{ip}/json/cfg", timeout=timeout)
        r.raise_for_status()
        ins = r.json()["hw"]["led"]["ins"]
        out = [{"start": int(o["start"]), "count": int(o["len"]), "reversed": bool(o.get("rev"))}
               for o in ins if int(o.get("len") or 0) > 0]
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        return []
    return sorted(out, key=lambda o: o["start"])


def build_dnrgb_packets(frame, timeout=TIMEOUT_S, first=0):
    """Split an (N,3) uint8 frame into DNRGB packets (list of bytes).
    `first` = controller LED index of frame[0] (a strand that does not start at 0).

    Packet layout: [4, timeout, start_hi, start_lo, R, G, B, R, G, B, ...]
    """
    frame = np.ascontiguousarray(frame, dtype=np.uint8)
    if frame.ndim != 2 or frame.shape[1] != 3:
        raise ValueError("frame must have shape (count, 3)")
    packets = []
    for start in range(0, len(frame), MAX_LEDS_PER_PACKET):
        chunk = frame[start:start + MAX_LEDS_PER_PACKET]
        pos = first + start
        header = bytes([DNRGB, timeout, (pos >> 8) & 0xFF, pos & 0xFF])
        packets.append(header + chunk.tobytes())
    return packets


class RealtimeUDP:
    """Streams frames for one strand (LEDs start..start+count-1 of a WLED controller) over UDP.
    Only those LEDs are written, so several strands can share a controller."""

    def __init__(self, ip, count, port=21324, start=0):
        self.addr = (ip, port)
        self.count = count
        self.start = int(start)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, frame):
        """frame: uint8 array of shape (count, 3)."""
        for pkt in build_dnrgb_packets(np.asarray(frame)[:, :3], first=self.start):
            self.sock.sendto(pkt, self.addr)

    def blackout(self):
        self.send(np.zeros((self.count, 3), dtype=np.uint8))

    def close(self):
        self.sock.close()


# Warm-white LED colour expressed in RGB (approx 2200-2700 K). Used to move the
# "warm white part" of an RGB colour onto the dedicated W LED.
WARM_RGB = np.array([255.0, 147.0, 41.0])


def rgb_to_rgbw(frame):
    """(N,3) uint8 RGB -> (N,4) uint8 RGBW. Whatever part of the colour matches the
    warm-white LED is sent to W instead of being mixed from R+G+B."""
    f = frame.astype(np.float32)
    w = np.min(f / WARM_RGB, axis=1).clip(0, 1)           # how much warm white fits
    rgb = (f - w[:, None] * WARM_RGB).clip(0, 255)
    out = np.empty((len(f), 4), np.uint8)
    out[:, :3] = rgb.round()
    out[:, 3] = (w * 255).round()
    return out


class RealtimeDDP:
    """Streams full frames over DDP (UDP 4048). With rgbw=True each LED is sent as
    R,G,B,W (DDP data type 0x1B), so WLED drives the real white LED.
    start: controller LED index of the strand's first LED. push: tell WLED to show the frame
    after this strand; with several strands on one controller only the last one pushes."""
    PORT = 4048
    MAX_DATA = 1440

    def __init__(self, ip, count, rgbw=True, start=0, push=True):
        self.addr = (ip, self.PORT)
        self.count = count
        self.start = int(start)
        self.push = bool(push)
        self.rgbw = rgbw
        self.seq = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def packets(self, frame):
        frame = np.asarray(frame, np.uint8)
        if self.rgbw:
            data = (frame if frame.shape[1] == 4 else rgb_to_rgbw(frame)).tobytes()
        else:
            data = frame[:, :3].tobytes()
        dtype = 0x1B if self.rgbw else 0x0B          # RGBW 8-bit / RGB 8-bit
        step = self.MAX_DATA - (self.MAX_DATA % (4 if self.rgbw else 3))
        self.seq = (self.seq % 15) + 1
        base = self.start * (4 if self.rgbw else 3)      # DDP offsets are in bytes
        out = []
        for off in range(0, len(data), step):
            chunk = data[off:off + step]
            last = self.push and off + step >= len(data)
            flags = 0x40 | (0x01 if last else 0)        # version 1, push on last
            hdr = bytes([flags, self.seq, dtype, 1]) + (base + off).to_bytes(4, "big") + len(chunk).to_bytes(2, "big")
            out.append(hdr + chunk)
        return out

    def send(self, frame):
        for pkt in self.packets(frame):
            self.sock.sendto(pkt, self.addr)

    def blackout(self):
        self.send(np.zeros((self.count, 3), dtype=np.uint8))

    def close(self):
        self.sock.close()


# --------------------------------------------------------------------------
# JSON fallback (slow: one HTTP request per change). Only used with --json.
# --------------------------------------------------------------------------
def _hex(rgb):
    return "%02X%02X%02X" % tuple(int(c) for c in rgb)


def _post_state(ip, payload):
    _session.post(f"http://{ip}/json/state", json=payload, timeout=3.0).raise_for_status()


def set_single(ip, idx, rgb, count):
    """Turn everything off, then light only LED `idx` (idx=None -> all off).

    "frz": True keeps WLED's running effect from overwriting our pixels.
    Call unfreeze() when you are done.
    """
    i = [0, count, "000000"]
    if idx is not None:
        i += [int(idx), _hex(rgb)]
    _post_state(ip, {"on": True, "bri": 255, "tt": 0,
                     "seg": [{"id": 0, "frz": True, "i": i}]})


def set_all(ip, count, rgb):
    """Light every LED with one color (used by --preview in JSON mode)."""
    _post_state(ip, {"on": True, "bri": 255, "tt": 0,
                     "seg": [{"id": 0, "frz": True, "i": [0, count, _hex(rgb)]}]})


def set_power(ip, on, timeout=1.5):
    """Turn a WLED node on/off via the JSON API ({"on": bool}); raises on failure."""
    _session.post(f"http://{ip}/json/state", json={"on": bool(on)}, timeout=timeout).raise_for_status()


def unfreeze(ip):
    """Undo the segment freeze applied by set_single/set_all."""
    _post_state(ip, {"seg": [{"id": 0, "frz": False}]})
