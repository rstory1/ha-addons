#!/usr/bin/env python3
"""Local web GUI for the tree mapper.   Run:  py app.py   (serves on 0.0.0.0:8080)

One background worker at a time owns the camera and the lights. Modes:
    idle, preview, capturing, refining, effects   (+ "flash" for the 3 s spot-check)
All OpenCV / UDP work happens in plain threads; FastAPI only reads shared state.
"""

import argparse
import base64
import contextlib
import json
import os
import re
import shutil
import socket
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import blinkmap
import coach
import datadir
import effects
import effects3d
import ha_events
import ha_mqtt
import llm
import map_tree
import mapfix
import ornaments
import phone_map
import photoclean
import presets
import preview
import reactions
import recordings
import refine
import scene
import scheduler
import solve_3d
import testset
import walkaround
import wled

BASE = Path(__file__).resolve().parent
WEB = BASE / "web"
VIEWS = list(map_tree.VALID_VIEWS)
PREVIEW_RGB = (60, 40, 15)   # dim warm, for aiming the camera
FLASH_SECONDS = 3.0
EFFECT_FPS = 30.0
DEFAULT_CONFIG = {
    "nodes": [{"name": "A", "ip": "192.168.1.50", "count": 300},
              {"name": "B", "ip": "192.168.1.51", "count": 300}],
    "camera_index": 0, "udp_port": 21324, "settle_ms": 250, "threshold": 40, "rotate": 0,
    "views": VIEWS,
    "location": {"lat": 41.6611, "lon": -91.5302, "tz": "America/Chicago"},
    "mqtt": {"enabled": True},
    "default_preset": "classic-warm-white",
    # blink scan: G interleaved groups (LED i in group i % G, played one after another), see blinkmap.py
    "blink_groups": 4, "blink_symbol_ms": 133, "blink_repeats": 3, "blink_pilot_symbols": 8,
    "blink_min_frac": 0.35,
}
APP_VERSION = "0.3.1"
BACKUP_TOP_FILES = ("config.json", "tree_coords.csv", "tree_coords_unrefined.csv",
                    "presets.json", "schedules.json", "scenes.json", "reactions.json")
BACKUP_CAPTURE_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(csv|json|png|jpg)")   # incl. blink_<view>_debug.json, <view>_frame.jpg
BACKUP_MAX_BYTES = 64 * 1024 * 1024
BUSY_MODES = ("capturing", "refining", "phonemap", "blinkmap")
PLACEHOLDER_IPS = {"192.168.1.50", "192.168.1.51"}   # the shipped example nodes
PHONEMAP_MAX_S = 20 * 60                              # auto-cancel an abandoned phone session
BLINKMAP_MAX_S = 10 * 60                              # blink scan / walk-around: auto-cancel
WALK_MAX_SAMPLES = 400
# per-path request body limits (bytes) for the big blink-scan uploads; other paths are unlimited
BODY_LIMITS = {"/api/blinkmap/finish": 48 * 1024 * 1024, "/api/walk/sample": 2 * 1024 * 1024}   # finish carries tracks + 3 images
WLED_TIMEOUT_S = 1.5
DEFAULT_PARAMS = {"brightness": 0.6, "speed": 1.0, "gamma": 2.2, "color": [255, 147, 41],
                  # extra params for the 3D effects (effects.EXTRA_PARAM_KEYS)
                  "gx": 0.0, "gy": 0.0, "gz": -1.0, "fade_s": 0.0, "target_epoch": None,
                  "tz": None, "seed": 7}


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


# --------------------------------------------------------------------------
# Config validation
# --------------------------------------------------------------------------
def _num(v, name, lo, hi, kind=float):
    try:
        x = kind(v)
    except (TypeError, ValueError):
        raise ApiError(400, f"{name} must be a number")
    if not lo <= x <= hi:
        raise ApiError(400, f"{name} must be between {lo} and {hi}")
    return x


def validate_config(raw, base):
    """Return a cleaned config (keeps unknown keys from `base`) or raise ApiError(400)."""
    if not isinstance(raw, dict):
        raise ApiError(400, "config must be a JSON object")
    cfg = dict(base)
    if "nodes" in raw:
        if not isinstance(raw["nodes"], list):
            raise ApiError(400, "nodes must be a list")
        nodes, seen = [], set()
        for n in raw["nodes"]:
            name = str(n.get("name", "")).strip() if isinstance(n, dict) else ""
            ip = str(n.get("ip", "")).strip() if isinstance(n, dict) else ""
            if not name or not ip:
                raise ApiError(400, "every node needs a name and an ip")
            if name in seen:
                raise ApiError(400, f"duplicate node name '{name}'")
            seen.add(name)
            node = {"name": name, "ip": ip,
                    "count": _num(n.get("count"), f"node {name} count", 1, 5000, int)}
            start = _num(n.get("start") or 0, f"node {name} first LED", 0, 10000, int)
            if start:                       # a further strand on the same controller
                node["start"] = start
            for o in nodes:
                if o["ip"] == ip and start < o.get("start", 0) + o["count"] \
                        and o.get("start", 0) < start + node["count"]:
                    raise ApiError(400, f"nodes '{o['name']}' and '{name}' use the same LEDs of {ip} - "
                                        f"set 'First LED' of '{name}' to where it starts on the controller")
            nodes.append(node)
        cfg["nodes"] = nodes
    if "camera_index" in raw:
        cam = raw["camera_index"]
        if isinstance(cam, str) and cam.strip().lower().startswith(("http://", "https://", "rtsp://")):
            cfg["camera_index"] = cam.strip()  # network stream, e.g. DroidCam http://<phone-ip>:4747/video
        else:
            cfg["camera_index"] = _num(cam, "camera_index", 0, 20, int)
    if "settle_ms" in raw:
        cfg["settle_ms"] = _num(raw["settle_ms"], "settle_ms", 10, 5000, int)
    if "threshold" in raw:
        cfg["threshold"] = _num(raw["threshold"], "threshold", 1, 255)
    if "blink_groups" in raw:
        cfg["blink_groups"] = _num(raw["blink_groups"], "blink_groups", 1, blinkmap.MAX_GROUPS, int)
    if "blink_symbol_ms" in raw:
        cfg["blink_symbol_ms"] = _num(raw["blink_symbol_ms"], "blink_symbol_ms", 50, 400)
    if "blink_repeats" in raw:
        cfg["blink_repeats"] = _num(raw["blink_repeats"], "blink_repeats", 1, 6, int)
    if "blink_pilot_symbols" in raw:
        cfg["blink_pilot_symbols"] = _num(raw["blink_pilot_symbols"], "blink_pilot_symbols", 4, 16, int)
    if "blink_min_frac" in raw:
        cfg["blink_min_frac"] = _num(raw["blink_min_frac"], "blink_min_frac", 0.0, 1.0)
    if "udp_port" in raw:
        cfg["udp_port"] = _num(raw["udp_port"], "udp_port", 1, 65535, int)
    if "scan_mode" in raw:
        if raw["scan_mode"] not in ("gray", "parallel", "sequential"):
            raise ApiError(400, "scan_mode must be gray, parallel or sequential")
        cfg["scan_mode"] = raw["scan_mode"]
    if "rgbw" in raw:
        cfg["rgbw"] = bool(raw["rgbw"])
    if "parallel" in raw:
        cfg["parallel"] = _num(raw["parallel"], "parallel", 1, 3, int)
    if "rotate" in raw:
        r = _num(raw["rotate"], "rotate", 0, 270, int)
        if r not in (0, 90, 180, 270):
            raise ApiError(400, "rotate must be 0, 90, 180 or 270")
        cfg["rotate"] = r
    if "llm_model" in raw:
        m = str(raw["llm_model"] or "").strip()
        if not m:
            cfg.pop("llm_model", None)      # empty -> back to the default model
        elif len(m) > 100 or not re.fullmatch(r"[A-Za-z0-9._:/-]+", m):
            raise ApiError(400, "llm_model must be a model name like claude-sonnet-5-5")
        else:
            cfg["llm_model"] = m
    if "location" in raw:
        loc = raw["location"]
        if not isinstance(loc, dict):
            raise ApiError(400, "location must be an object {lat, lon, tz}")
        merged = dict(cfg.get("location") or DEFAULT_CONFIG["location"])
        merged.update({k: loc[k] for k in ("lat", "lon", "tz") if k in loc})
        tz = str(merged.get("tz") or "")
        try:
            from zoneinfo import ZoneInfo
            ZoneInfo(tz)
        except Exception:
            raise ApiError(400, "location.tz must be an IANA time zone like America/Chicago")
        cfg["location"] = {"lat": _num(merged.get("lat"), "location.lat", -90, 90),
                           "lon": _num(merged.get("lon"), "location.lon", -180, 180), "tz": tz}
    if "mqtt" in raw:
        m = raw["mqtt"]
        if not isinstance(m, dict):
            raise ApiError(400, "mqtt must be an object")
        merged = dict(cfg.get("mqtt") or {})
        merged.update({k: v for k, v in m.items() if k in ("enabled", "host", "port", "user", "pass")})
        merged["enabled"] = bool(merged.get("enabled", True))
        cfg["mqtt"] = merged
    if "default_preset" in raw:
        dp = str(raw["default_preset"] or "").strip()
        cfg["default_preset"] = dp or DEFAULT_CONFIG["default_preset"]
    return cfg


def parse_color(v):
    """'#rrggbb' or [r,g,b] -> [r,g,b] ints 0..255."""
    if isinstance(v, str):
        h = v.strip().lstrip("#")
        if len(h) != 6:
            raise ApiError(400, "color must be #rrggbb")
        try:
            return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
        except ValueError:
            raise ApiError(400, "color must be #rrggbb")
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return [int(np.clip(int(c), 0, 255)) for c in v]
    raise ApiError(400, "color must be #rrggbb or [r,g,b]")


# --------------------------------------------------------------------------
# Controller: the state machine + worker threads
# --------------------------------------------------------------------------
class ReactionAdapter:
    """Implements the ReactionRunner `api` (see reactions.py) on the Controller."""

    def __init__(self, ctl):
        self.ctl = ctl

    def is_on(self):
        c = self.ctl
        return bool(c.power) and c.mode not in BUSY_MODES

    def snapshot(self):
        c = self.ctl
        with c.lock:
            snap = {"power": c.power, "current": dict(c.current) if c.current else None,
                    "params": json.loads(json.dumps(c.params)), "effect": c.effect, "mode": c.mode}
        snap["scene"] = scene.ACTIVE.get() if snap["effect"] == "scene" else None
        return snap

    def play_preset(self, preset_id):
        self.ctl.play_preset(preset_id)

    def play_effect(self, name, params=None):
        self.ctl.play_effect(name)
        if params:
            self.ctl.set_params(params)

    def flash(self, rgb, seconds=0.0, pulse=False):
        c = self.ctl
        c._check_not_busy()
        c.runner.stop()
        c._ensure_on()
        with c.lock:
            c.params["color"] = parse_color(rgb)
            c.params["brightness"] = max(c.params["brightness"], 0.5)
        c.start_effect("pulse_color" if pulse else "solid_color")

    def restore(self, snap):
        c = self.ctl
        if not snap:
            return
        cur, params = snap["current"], snap["params"]
        try:
            if not snap["power"]:
                c.power_off()
            elif cur and cur["kind"] == "playlist" and c.store_has_playlist(cur["id"]):
                c.play_playlist(cur["id"])
            elif cur and cur["kind"] == "preset" and c.store.has_preset(cur["id"]):
                c.play_preset(cur["id"])
            elif snap["effect"] == "scene" and snap.get("scene"):
                scene.ACTIVE.set(snap["scene"])
                c.start_effect("scene")
                c._set_current("scene", None, cur.get("name") if cur else None)
            elif cur and cur["kind"] == "effect":
                c.play_effect(cur["id"])
            elif snap["effect"]:
                c.start_effect(snap["effect"])
            else:
                c.handback()
        finally:
            with c.lock:
                c.params.update(params)
        c.notify()


class Controller:
    def __init__(self, config_path, captures_dir, coords_path):
        self.config_path = Path(config_path)
        self.captures_dir = Path(captures_dir)
        self.coords_path = Path(coords_path)

        self.lock = threading.RLock()       # guards the shared state below
        self.ctl_lock = threading.Lock()    # serialises start/stop/find-camera
        self.cam_lock = threading.Lock()    # only one camera handle at a time
        self.shutdown_evt = threading.Event()

        self.mode = "idle"
        self.last_error = None
        self.fps = 0.0
        self.progress = self._empty_progress()
        self.effect = None
        self.params = dict(DEFAULT_PARAMS)
        self._effect_gen = 0                # bumps when the effect is (re)selected
        self._thread = None
        self._stop = threading.Event()
        self._view_cache = {}
        self.solved = None                  # last solve() result (dict of arrays)
        self._coords_gen = 0                # bumps when tree_coords.csv is rewritten
        self.refine_info = None             # summary of the last refine (None = never)

        self._frame_cond = threading.Condition()
        self._frame = None                  # latest JPEG bytes
        self._frame_seq = 0
        self._placeholder = None

        # Claude features (secrets.json / scenes.json live next to config.json)
        self.secrets_path = self.config_path.with_name("secrets.json")
        self.scenes_path = self.config_path.with_name("scenes.json")
        self._scenes_lock = threading.Lock()
        self.scene_prompt = ""              # prompt that produced the current scene

        # Wave 2: power / presets / playlists / schedules / preview / phone mapping / HA
        self.power = False
        self.current = None                 # {kind: preset|playlist|effect|scene, id, name}
        self.preview_only = False
        self.tap = preview.FrameTap()
        self.lighter_factory = lambda nodes, port: map_tree.Lighter(nodes, port, False)
        self.power_fn = wled.set_power      # replaceable in tests
        self.store = presets.PresetStore(self.config_path.with_name("presets.json"))
        self.runner = presets.PlaylistRunner(self.store, self._playlist_apply)
        self.sched_store = scheduler.ScheduleStore(self.config_path.with_name("schedules.json"))
        self.scheduler = scheduler.Scheduler(self.sched_store, self.get_location(),
                                             on_fn=self._schedule_on, off_fn=self._schedule_off)
        self.ha = None
        self.mqtt_status = "off"
        self.mqtt_error = None
        self._phonemap = None               # active PhoneMapSession (single slot)
        self._blink = None                  # active blink/walk session slot {kind, session, view, samples}
        self._blink_pending = {}            # view -> unsaved blink decode ("Keep anyway")
        self._pm_lock = threading.Lock()    # guards both the phonemap and blink slots
        self.reaction_store = ha_events.ReactionStore(self.config_path.with_name("reactions.json"))
        self.reaction_runner = reactions.ReactionRunner(ReactionAdapter(self))
        self.ha_watcher = ha_events.HAEventWatcher(
            self.reaction_store, self.reaction_runner.trigger, self.reaction_runner.release)
        self._tick_thread = None
        self._bg_started = False

    # ---- config ----------------------------------------------------------
    def get_config(self):
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        try:
            with open(self.config_path) as f:
                cfg.update(json.load(f))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            self._set_error(f"Could not read {self.config_path.name}: {e}")
        return cfg

    def save_config(self, raw):
        cfg = validate_config(raw, self.get_config())
        tmp = self.config_path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(cfg, f, indent=2)
        os.replace(tmp, self.config_path)
        with contextlib.suppress(Exception):
            self.scheduler.location = self.get_location(cfg)
        return cfg

    def get_location(self, cfg=None):
        cfg = cfg or self.get_config()
        try:
            return scheduler.Location.from_dict({**DEFAULT_CONFIG["location"],
                                                 **(cfg.get("location") or {})})
        except Exception:
            return scheduler.DEFAULT_LOCATION

    # ---- state helpers -----------------------------------------------------
    @staticmethod
    def _empty_progress():
        return {"done": 0, "total": 0, "detected": 0, "eta_s": None, "phase": "",
                "view": None, "label": ""}

    def _set_error(self, msg):
        with self.lock:
            self.last_error = msg
        print("ERROR:", msg, flush=True)

    def clear_error(self):
        with self.lock:
            self.last_error = None

    def status(self):
        cfg = self.get_config()
        with self.lock:
            st = {"mode": self.mode, "progress": dict(self.progress), "fps": round(self.fps, 1),
                  "effect": self.effect, "params": dict(self.params),
                  "last_error": self.last_error}
        st["views"] = self.view_statuses(cfg["threshold"])
        with self.lock:
            st["refine"] = dict(self.refine_info) if self.refine_info else None
        st["has_coords"] = self.coords_path.exists()
        st["n_nodes"] = len(cfg["nodes"])
        return st

    def view_statuses(self, threshold):
        out = {}
        for v in VIEWS:
            p = self.captures_dir / f"{v}.csv"
            try:
                stt = p.stat()
            except OSError:
                out[v] = {"exists": False, "detected": 0, "total": 0}
                continue
            key = (stt.st_mtime_ns, stt.st_size, threshold)
            hit = self._view_cache.get(v)
            if not hit or hit[0] != key:
                try:
                    rows = solve_3d.read_capture(p)
                    info = {"exists": True, "total": len(rows),
                            "detected": sum(1 for r in rows if r[4] >= threshold),
                            "modified": stt.st_mtime}
                except Exception as e:  # half-written or corrupt file
                    info = {"exists": True, "detected": 0, "total": 0, "error": str(e)}
                hit = self._view_cache[v] = (key, info)
            out[v] = hit[1]
        return out

    # ---- frames (MJPEG) ------------------------------------------------------
    def publish(self, frame_bgr, max_w=960):
        h, w = frame_bgr.shape[:2]
        if w > max_w:
            frame_bgr = cv2.resize(frame_bgr, (max_w, int(h * max_w / w)))
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._frame_cond:
                self._frame = buf.tobytes()
                self._frame_seq += 1
                self._frame_cond.notify_all()

    def clear_frame(self):
        with self._frame_cond:
            self._frame = None
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def placeholder(self):
        if self._placeholder is None:
            img = np.full((360, 640, 3), 30, np.uint8)
            cv2.putText(img, "No camera feed", (170, 190), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (160, 160, 160), 2)
            self._placeholder = cv2.imencode(".jpg", img)[1].tobytes()
        return self._placeholder

    def mjpeg_frames(self):
        """Generator of multipart chunks; a frame is sent at least once a second."""
        seq = -1
        while not self.shutdown_evt.is_set():
            with self._frame_cond:
                if self._frame_seq == seq:
                    self._frame_cond.wait(timeout=1.0)
                seq = self._frame_seq
                jpg = self._frame
            jpg = jpg or self.placeholder()
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            time.sleep(0.05)

    # ---- worker lifecycle ------------------------------------------------------
    def _stop_worker(self):
        """Ask the running worker to stop and wait for it (caller holds ctl_lock)."""
        t = self._thread
        self._stop.set()
        if t is not None and t.is_alive():
            t.join(timeout=15)
            if t.is_alive():
                raise ApiError(500, "Worker did not stop (camera read stuck?)")
        self._thread = None

    def _launch(self, mode, target, *, interrupt_capture=False, label=""):
        if mode != "effects":
            self.runner.stop()              # before ctl_lock: the tick thread holds the runner lock
        with self.ctl_lock:
            if self.mode in BUSY_MODES and not interrupt_capture:
                raise ApiError(409, "A capture or refine is running - press Stop first.")
            self._stop_worker()
            stop = threading.Event()
            with self.lock:
                self.last_error = None
                self.mode = mode
                self.fps = 0.0
                self.progress = self._empty_progress()
                self.progress["label"] = label
                self._stop = stop
                if mode != "effects":
                    self.current = None

            def runner():
                try:
                    target(stop)
                except Exception as e:  # surface everything in the UI
                    traceback.print_exc()
                    self._set_error(f"{type(e).__name__}: {e}")
                finally:
                    with self.lock:
                        if self._stop is stop:
                            self.mode = "idle"
                            self.fps = 0.0
                            if mode == "effects":
                                self.tap.clear()
                            if mode != "capturing":
                                self.progress = self._empty_progress()
                    if mode in ("preview", "capturing", "refining"):
                        self.clear_frame()

            self._thread = threading.Thread(target=runner, name=f"worker-{mode}", daemon=True)
            self._thread.start()

    def stop(self):
        self.runner.stop()
        with self.ctl_lock:
            self._stop_worker()
            with self.lock:
                if self.mode == "effects":
                    self.current = None
                self.mode = "idle"
                self.fps = 0.0
        self.tap.clear()
        self.notify()

    def shutdown(self):
        self.shutdown_evt.set()
        with contextlib.suppress(Exception):
            self.scheduler.stop()
        with contextlib.suppress(Exception):
            if self.ha is not None:
                self.ha.stop()
        self.stop_reactions()
        t = self._tick_thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=3)
        with contextlib.suppress(Exception):
            self.stop()

    @contextlib.contextmanager
    def _camera(self, cfg):
        if not self.cam_lock.acquire(timeout=10):
            raise RuntimeError("Camera is busy")
        cap = None
        try:
            cap = map_tree.open_camera(cfg["camera_index"], rotate=cfg.get("rotate", 0))
            yield cap
        finally:
            if cap is not None:
                cap.release()
            self.cam_lock.release()

    def _need_nodes(self, cfg):
        if not cfg["nodes"]:
            raise ApiError(400, "No nodes configured - add them in Setup.")

    # ---- preview ---------------------------------------------------------------
    def start_preview(self):
        cfg = self.get_config()
        self._need_nodes(cfg)

        def work(stop):
            with self._camera(cfg) as cap:
                lighter = map_tree.Lighter(cfg["nodes"], cfg["udp_port"], False)
                try:
                    last_send, last_t = 0.0, time.perf_counter()
                    while not stop.is_set():
                        now = time.perf_counter()
                        if now - last_send > 0.5:   # re-send before WLED's 2 s timeout
                            lighter.all_on(PREVIEW_RGB)
                            last_send = now
                        self.publish(map_tree.grab(cap))
                        now = time.perf_counter()
                        inst = 1.0 / max(now - last_t, 1e-3)
                        last_t = now
                        with self.lock:
                            self.fps = 0.8 * self.fps + 0.2 * inst if self.fps else inst
                finally:
                    lighter.close()

        self._launch("preview", work, label="Preview")

    # ---- capture ---------------------------------------------------------------
    def start_capture(self, view):
        if view not in VIEWS:
            raise ApiError(400, f"view must be one of {VIEWS}")
        cfg = self.get_config()
        self._need_nodes(cfg)
        threshold = float(cfg["threshold"])
        settle = cfg["settle_ms"] / 1000.0

        def on_progress(info):
            self.publish(info["frame"])
            done, total = info["done"], info["total"]
            elapsed = time.perf_counter() - info["started"]
            eta = elapsed / done * (total - done) if done else None
            with self.lock:
                self.progress = {"done": done, "total": total, "detected": info["detected"],
                                 "eta_s": None if eta is None else round(eta),
                                 "phase": info["phase"], "view": view,
                                 "label": (f"{info['node']} {info['index'] + 1}/{info['count']}"
                                           if info["phase"] == "led" else "dark reference")}

        def work(stop):
            with self._camera(cfg) as cap:
                lighter = map_tree.Lighter(cfg["nodes"], cfg["udp_port"], False)
                try:
                    aborted, _ = map_tree.capture_view(
                        cap, lighter, cfg["nodes"], (255, 255, 255), settle, threshold,
                        view, self.captures_dir, progress=on_progress, stop=stop,
                        save_on_abort=False, parallel=int(cfg.get("parallel", 3)),
                        mode=cfg.get("scan_mode") or None)
                    if aborted:
                        print(f"Capture of '{view}' stopped; previous capture (if any) kept.")
                finally:
                    lighter.close()

        self._launch("capturing", work, interrupt_capture=False, label=f"Capture {view}")

    # ---- refine heights ----------------------------------------------------------
    REFINE_TOL = 0.08

    def _refine_json(self):
        return self.captures_dir / "refine.json"

    def _bump_coords(self):
        """tree_coords.csv was rewritten: drop the cached solve and tell running effects."""
        with self.lock:
            self.solved = None
            self._coords_gen += 1

    def _refine_apply(self, meas, threshold, source, stamp=None):
        """Compute corrections for the current tree_coords.csv from `meas` and write them.
        Returns (n_corrected, summary). Raises ValueError if the measurement is unusable."""
        import csv as _csv
        with open(self.coords_path, newline="") as f:
            rows = list(_csv.DictReader(f))
        corr, summary = refine.compute_corrections(rows, meas, threshold, self.REFINE_TOL)
        if corr:
            refine.apply_to_coords(self.coords_path, corr)
        self._bump_coords()
        info = {"corrected": len(corr), "fit_mad": round(summary["fit_mad"], 4),
                "measured": summary["measured"], "runs": summary["runs"],
                "timestamp": stamp or time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source}
        with self.lock:
            self.refine_info = info
        return len(corr), summary

    def _reapply_refine(self):
        """After a re-Solve: re-apply saved refine measurements unless the captures are newer."""
        p = self._refine_json()
        try:
            t_ref = p.stat().st_mtime
            caps = [(self.captures_dir / f"{v}.csv").stat().st_mtime for v in VIEWS
                    if (self.captures_dir / f"{v}.csv").exists()]
            if not caps or t_ref <= max(caps):
                return 0                                    # stale: captures are newer
            meta, meas = refine.load_measurements(p)
            n, _ = self._refine_apply(meas, float(meta.get("threshold") or 40), "solve",
                                      meta.get("timestamp"))
            return n
        except FileNotFoundError:
            return 0
        except Exception as e:
            print("refine re-apply skipped:", e, flush=True)
            return 0

    def start_refine(self):
        cfg = self.get_config()
        self._need_nodes(cfg)
        if self.mode in BUSY_MODES:
            raise ApiError(409, "A capture or refine is running - press Stop first.")
        if not self.coords_path.exists():
            raise ApiError(400, "No tree_coords.csv yet - run Solve first.")
        threshold = float(cfg["threshold"])
        settle = cfg["settle_ms"] / 1000.0
        with self.lock:
            resume = self.effect if self.mode == "effects" else None

        def on_progress(info):
            self.publish(info["frame"])
            done, total = info["done"], info["total"]
            elapsed = time.perf_counter() - info["started"]
            eta = elapsed / done * (total - done) if done else None
            with self.lock:
                self.progress = {"done": done, "total": total, "detected": info["detected"],
                                 "eta_s": None if eta is None else round(eta),
                                 "phase": info["phase"], "view": "refine",
                                 "label": (f"{info['node']} {info['index'] + 1}/{info['count']}"
                                           if info["phase"] == "led" else "dark reference")}

        def work(stop):
            with self._camera(cfg) as cap:
                lighter = map_tree.Lighter(cfg["nodes"], cfg["udp_port"], False)
                try:
                    meas = refine.measure(cap, lighter, cfg["nodes"], settle, threshold,
                                          stop=stop, progress=on_progress)
                finally:
                    lighter.close()
            if stop.is_set():
                print("Refine stopped; coordinates unchanged.")
                return
            try:
                n, summary = self._refine_apply(meas, threshold, "refine")
            except ValueError as e:
                raise RuntimeError(f"Refine failed: {e}")
            refine.save_measurements(self._refine_json(), meas, cfg.get("rotate", 0), threshold)
            print(f"Refine: fixed {n} LEDs (fit MAD {summary['fit_mad']:.3f}).")
            if resume:
                threading.Thread(target=self._resume_effect, args=(resume, stop),
                                 daemon=True).start()

        self._launch("refining", work, label="Refine heights")

    def _resume_effect(self, name, stop):
        """Restart the effect that was running before refine (it had to be stopped for the camera pass)."""
        end = time.time() + 10
        while time.time() < end and not self.shutdown_evt.is_set():
            with self.lock:
                idle = self.mode == "idle"
            if idle:
                with contextlib.suppress(ApiError):
                    self.start_effect(name)
                return
            time.sleep(0.05)

    # ---- effects ---------------------------------------------------------------
    def start_effect(self, name):
        if name not in effects.EFFECTS:
            raise ApiError(400, f"unknown effect '{name}'")
        if not self.coords_path.exists():
            raise ApiError(400, "No tree_coords.csv yet - run Solve first.")
        with self.lock:
            running = self.mode == "effects" and self._thread is not None \
                and self._thread.is_alive()
            if running:        # live switch: no restart needed
                self.effect = name
                self._effect_gen += 1
                self.last_error = None
                return
        cfg = self.get_config()
        self._need_nodes(cfg)
        with self.lock:
            cgen0 = self._coords_gen
        coords = effects.load_coords(self.coords_path)
        tz_default = (cfg.get("location") or {}).get("tz")

        def work(stop):
            nonlocal coords
            with self.lock:
                self.effect = name
                self._effect_gen += 1
            outputs = effects.build_outputs(cfg["nodes"], coords, cfg["udp_port"], cfg.get("rgbw", False))
            try:
                vt, gen_seen = 0.0, -1
                cgen_seen = cgen0
                last = prev_start = time.perf_counter()
                next_t = last
                dt = 1.0 / EFFECT_FPS
                while not stop.is_set():
                    start = time.perf_counter()
                    with self.lock:
                        p, name_now, gen = dict(self.params), self.effect, self._effect_gen
                        inst = 1.0 / max(start - prev_start, 1e-3)
                        self.fps = 0.9 * self.fps + 0.1 * inst if self.fps else inst
                    prev_start = start
                    with self.lock:
                        cgen = self._coords_gen
                    if cgen != cgen_seen:      # tree_coords.csv changed (solve / refine)
                        cgen_seen = cgen
                        try:
                            coords = effects.load_coords(self.coords_path)
                            new_out = effects.build_outputs(cfg["nodes"], coords, cfg["udp_port"],
                                                            cfg.get("rgbw", False))
                            effects.close_outputs(outputs)
                            outputs = new_out
                        except Exception as e:      # keep running on the old coords
                            self._set_error(f"Could not reload coordinates: {e}")
                    if gen != gen_seen:
                        vt, gen_seen = 0.0, gen
                    vt += (start - last) * p["speed"]   # integrate: speed changes don't jump
                    last = start
                    ex = {k: p.get(k) for k in effects.EXTRA_PARAM_KEYS}
                    if ex.get("tz") is None:
                        ex["tz"] = tz_default
                    rgb = effects.render(name_now, vt, coords, p["color"], extra=ex)
                    frame8 = effects.to_uint8(rgb, p["gamma"], p["brightness"], bool(cfg.get("rgbw", False)))
                    try:
                        self.tap.push(frame8)
                    except Exception as e:
                        print("frame tap:", e, flush=True)
                    if not self.preview_only:
                        effects.send_frame(outputs, frame8)
                    next_t += dt
                    delay = next_t - time.perf_counter()
                    if delay > 0:
                        stop.wait(delay)
                    else:
                        next_t = time.perf_counter()  # fell behind; don't catch up
            finally:
                if self.preview_only:      # nothing was sent: don't blackout the real lights
                    for *_, udp in outputs:
                        with contextlib.suppress(Exception):
                            udp.close()
                else:
                    effects.close_outputs(outputs)
                with self.lock:
                    self.effect = None

        self._launch("effects", work, label="Effects")

    def set_params(self, raw):
        with self.lock:
            p = self.params
            if raw.get("brightness") is not None:
                p["brightness"] = _num(raw["brightness"], "brightness", 0.0, 1.0)
            if raw.get("speed") is not None:
                p["speed"] = _num(raw["speed"], "speed", 0.1, 3.0)
            if raw.get("gamma") is not None:
                p["gamma"] = _num(raw["gamma"], "gamma", 1.0, 2.8)
            if raw.get("color") is not None:
                p["color"] = parse_color(raw["color"])
            for k in effects.EXTRA_PARAM_KEYS:
                if k in raw:
                    p[k] = self._clean_extra(k, raw[k])
            out = dict(p)
        self.notify()
        return out

    @staticmethod
    def _clean_extra(k, v):
        """Validate one extra 3D-effect param (see effects.EXTRA_PARAM_KEYS). None resets it."""
        if v is None or v == "":
            return DEFAULT_PARAMS[k]
        if k in ("gx", "gy", "gz"):
            return _num(v, k, -50.0, 50.0)
        if k == "fade_s":
            return _num(v, k, 0.0, 3600.0)
        if k == "seed":
            return _num(v, k, 0, 2 ** 31 - 1, int)
        if k == "target_epoch":
            return _num(v, k, 0.0, 4.0e9)
        if k == "tz":
            if not isinstance(v, str) or len(v) > 64:
                raise ApiError(400, "tz must be an IANA time zone name")
            return v
        raise ApiError(400, f"unknown param {k}")

    # ---- power / presets / playlists (wave 2) -------------------------------------
    def notify(self):
        """Push the new state to Home Assistant (never raises, call without holding locks)."""
        ha = self.ha
        if ha is not None:
            try:
                ha.publish_state()
            except Exception as e:
                print("mqtt publish_state:", e, flush=True)

    def _refresh_ha(self):
        ha = self.ha
        if ha is not None:
            try:
                ha.refresh_effects()
            except Exception as e:
                print("mqtt refresh_effects:", e, flush=True)

    def _wled_power(self, on):
        """{"on": on} to every node via the WLED JSON API (parallel, failures ignored)."""
        ips = list(dict.fromkeys(str(n["ip"]) for n in self.get_config()["nodes"]))
        if not ips:
            return

        def one(ip):
            try:
                self.power_fn(ip, on)
            except Exception as e:
                print(f"WLED power {'on' if on else 'off'} {ip}: {e}", flush=True)

        with ThreadPoolExecutor(max_workers=min(8, len(ips))) as ex:
            list(ex.map(one, ips))

    # ---- backup / restore ---------------------------------------------------------
    def _backup_paths(self):
        """{relative name: Path} of the top-level files the app owns (never secrets.json)."""
        base = self.config_path.parent
        return {"config.json": self.config_path,
                "tree_coords.csv": self.coords_path,
                "tree_coords_unrefined.csv": self.coords_path.with_name("tree_coords_unrefined.csv"),
                "presets.json": base / "presets.json",
                "schedules.json": base / "schedules.json",
                "scenes.json": self.scenes_path,
                "ornaments.json": self._ornaments_path(),
                "reactions.json": base / "reactions.json"}

    def make_backup(self):
        import base64
        files = {}

        def add(name, path):
            try:
                raw = Path(path).read_bytes()
            except OSError:
                return
            if name == "config.json":                 # the MQTT password is a secret: leave it out
                with contextlib.suppress(ValueError):
                    cfg = json.loads(raw)
                    if isinstance(cfg, dict) and isinstance(cfg.get("mqtt"), dict):
                        cfg["mqtt"].pop("pass", None)
                        raw = json.dumps(cfg, indent=2).encode()
            try:
                files[name] = {"encoding": "text", "data": raw.decode("utf-8")}
            except UnicodeDecodeError:
                files[name] = {"encoding": "base64", "data": base64.b64encode(raw).decode()}

        for name, path in self._backup_paths().items():
            add(name, path)
        if self.captures_dir.is_dir():
            for p in sorted(self.captures_dir.iterdir()):
                if p.is_file() and BACKUP_CAPTURE_RE.fullmatch(p.name):
                    add("captures/" + p.name, p)
        return {"version": 1, "app_version": APP_VERSION,
                "created": datetime.now().astimezone().isoformat(timespec="seconds"),
                "files": files}

    def restore_backup(self, doc):
        import base64
        import binascii
        if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("files"), dict):
            raise ApiError(400, "Not a Tree backup file (expected version 1).")
        self._check_not_busy()
        with self._pm_lock:
            if self._phonemap is not None or self._blink is not None:
                raise ApiError(409, "A phone mapping session is running - cancel it first.")
        targets = self._backup_paths()
        plan, total = [], 0
        for name, ent in doc["files"].items():
            if not isinstance(name, str) or not isinstance(ent, dict):
                raise ApiError(400, "Malformed backup entry.")
            parts = name.split("/")
            if (name.startswith(("/", "\\")) or "\\" in name or ".." in parts or "" in parts
                    or ":" in name or "\0" in name):
                raise ApiError(400, f"Unsafe path in backup: {name!r}")
            if name in targets:
                dest = targets[name]
            elif len(parts) == 2 and parts[0] == "captures" and BACKUP_CAPTURE_RE.fullmatch(parts[1]):
                dest = self.captures_dir / parts[1]
            else:
                raise ApiError(400, f"File not allowed in a backup: {name!r}")
            data = ent.get("data")
            if ent.get("encoding") not in ("text", "base64") or not isinstance(data, str):
                raise ApiError(400, f"Bad encoding for {name}")
            try:
                raw = data.encode("utf-8") if ent["encoding"] == "text" else base64.b64decode(data, validate=True)
            except (binascii.Error, ValueError):
                raise ApiError(400, f"Bad data for {name}")
            total += len(raw)
            if total > BACKUP_MAX_BYTES:
                raise ApiError(413, "Backup is too large.")
            if name.endswith(".json"):
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    raise ApiError(400, f"{name} is not valid JSON")
                if name == "config.json":
                    if not isinstance(parsed, dict):
                        raise ApiError(400, "config.json must be an object")
                    validate_config(parsed, json.loads(json.dumps(DEFAULT_CONFIG)))
                    cur_pass = (self.get_config().get("mqtt") or {}).get("pass")
                    if cur_pass and isinstance(parsed.get("mqtt"), dict) and "pass" not in parsed["mqtt"]:
                        parsed["mqtt"]["pass"] = cur_pass     # keep this install's own broker password
                        raw = json.dumps(parsed, indent=2).encode()
            elif name.endswith(".csv") and name.startswith("tree_coords"):
                if not raw.startswith(b"node,index,x,y,z"):
                    raise ApiError(400, f"{name} is not a coordinates file")
            elif name.endswith(".png") and not raw.startswith(b"\x89PNG"):
                raise ApiError(400, f"{name} is not a PNG")
            plan.append((name, dest, raw))
        if not plan:
            raise ApiError(400, "The backup contains no files.")

        self.runner.stop()
        for name, dest, raw in plan:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, dest)
        names = [n for n, _, _ in plan]
        # reload the in-memory state
        self.store.reload()
        self.sched_store.reload()
        with contextlib.suppress(Exception):
            self.reaction_store._load()
        with contextlib.suppress(Exception):
            self.scheduler.location = self.get_location()
        with self.lock:
            self._coords_gen += 1
            self._view_cache = {}
            self.solved = None
            self.refine_info = None
        self.scene_prompt = ""
        self._refresh_ha()
        self.notify()
        return {"ok": True, "restored": sorted(names)}

    def _check_not_busy(self):
        if self.mode in BUSY_MODES:
            raise ApiError(409, "A capture, refine or phone mapping is running - press Stop first.")

    def _ensure_on(self):
        """If we think the lights are off, switch WLED on before streaming."""
        with self.lock:
            was_on = self.power
            self.power = True
        if not was_on:
            self._wled_power(True)

    def _set_current(self, kind, cid, name):
        with self.lock:
            self.current = {"kind": kind, "id": cid, "name": name} if kind else None

    def _apply_preset_effect(self, preset):
        """Load a preset into the running state and start/switch the effect (no bookkeeping)."""
        if preset["kind"] == "scene":
            try:
                scene.ACTIVE.set(preset["recipe"])
            except ValueError as e:
                raise ApiError(400, f"preset scene is invalid: {e}")
            self.scene_prompt = ""
            name = "scene"
        else:
            name = preset["effect"]
        with self.lock:
            p = self.params
            if preset.get("brightness") is not None:
                p["brightness"] = float(preset["brightness"])
            pp = preset.get("params") or {}
            if pp.get("color") is not None:
                p["color"] = parse_color(pp["color"])
            if pp.get("speed") is not None:
                p["speed"] = float(min(max(float(pp["speed"]), 0.1), 3.0))
            for k in effects.EXTRA_PARAM_KEYS:      # 3D-effect params: preset value or default
                p[k] = self._clean_extra(k, pp.get(k))
        self.start_effect(name)

    def _playlist_apply(self, preset):
        """PlaylistRunner callback (runs under the runner lock; must not stop the runner)."""
        self._check_not_busy()
        self._ensure_on()
        self._apply_preset_effect(preset)

    def play_preset(self, pid, brightness=None):
        self._check_not_busy()
        preset = self.store.get_preset(pid)
        self.runner.stop()
        self._ensure_on()
        self._apply_preset_effect(preset)
        if brightness is not None:
            self.set_params({"brightness": brightness})
        self._set_current("preset", pid, preset["name"])
        self.notify()
        return self.state()

    def play_playlist(self, plid):
        self._check_not_busy()
        pl = self.store.get_playlist(plid)
        self.runner.stop()
        self._ensure_on()
        self.runner.start(plid)
        self._set_current("playlist", plid, pl["name"])
        self.notify()
        return self.state()

    def stop_playlist(self):
        self.runner.stop()
        with self.lock:
            if self.current and self.current.get("kind") == "playlist":
                self.current = None
        self.notify()
        return self.state()

    def play_effect(self, name):
        """Play a raw effect (the old /api/effects/start path)."""
        self._check_not_busy()
        self.runner.stop()
        self._ensure_on()
        self.start_effect(name)
        self._set_current("effect", name, name.replace("_", " ").capitalize())
        self.notify()

    def playlist_tick(self):
        try:
            if self.runner.tick():
                self.notify()
        except Exception as e:
            print("playlist tick:", e, flush=True)

    def power_off(self):
        self._check_not_busy()
        self.runner.stop()
        with self.ctl_lock:
            self._stop_worker()
            with self.lock:
                self.mode = "idle"
                self.fps = 0.0
                self.power = False
        self.tap.clear()
        self._wled_power(False)
        self.notify()
        return self.state()

    def power_on(self):
        self._check_not_busy()
        with self.lock:
            cur = dict(self.current) if self.current else None
            self.power = True
        self._wled_power(True)
        try:
            if cur and cur["kind"] == "playlist" and self.store_has_playlist(cur["id"]):
                self.play_playlist(cur["id"])
            elif cur and cur["kind"] == "preset" and self.store.has_preset(cur["id"]):
                self.play_preset(cur["id"])
            elif cur and cur["kind"] in ("effect", "scene"):
                self.play_effect("scene" if cur["kind"] == "scene" else cur["id"])
                if cur["kind"] == "scene":
                    self._set_current("scene", None, cur.get("name"))
            else:
                dp = self.get_config().get("default_preset") or DEFAULT_CONFIG["default_preset"]
                if not self.store.has_preset(dp):
                    dp = DEFAULT_CONFIG["default_preset"]
                self.play_preset(dp)
        except ApiError as e:
            if e.status == 409:
                raise
            print("power on: nothing to resume:", e.message, flush=True)  # e.g. not mapped yet
        self.notify()
        return self.state()

    def store_has_playlist(self, plid):
        try:
            self.store.get_playlist(plid)
            return True
        except presets.NotFound:
            return False

    def set_power(self, on):
        return self.power_on() if on else self.power_off()

    def handback(self):
        """Stop streaming and leave the lights on so the WLED/Lumary app is in control."""
        self._check_not_busy()
        self.runner.stop()
        with self.ctl_lock:
            self._stop_worker()
            with self.lock:
                self.mode = "idle"
                self.fps = 0.0
                self.power = True
                self.current = None
        self.tap.clear()
        self._wled_power(True)
        self.notify()
        return self.state()

    def set_preview_only(self, on):
        with self.lock:
            self.preview_only = bool(on)
        self.notify()
        return self.state()

    def state(self):
        with self.lock:
            st = {"power": self.power,
                  "current": dict(self.current) if self.current else None,
                  "brightness": self.params["brightness"], "speed": self.params["speed"],
                  "color": list(self.params["color"]),
                  "preview_only": self.preview_only, "mode": self.mode, "effect": self.effect,
                  "last_error": self.last_error}
        st["mapped"] = self.coords_path.exists()
        st["mqtt"] = self.mqtt_state()
        if self.mqtt_error:
            st["mqtt_error"] = self.mqtt_error
        st["playlist"] = self.runner.current()
        ev = self.upcoming_events(limit=1)
        st["next_event"] = ({"time": ev[0]["time"], "action": ev[0]["action"],
                             "schedule_name": ev[0]["schedule_name"]} if ev else None)
        return st

    def mqtt_state(self):
        if self.ha is None:
            return "error" if self.mqtt_error else "off"
        return "connected" if self.ha.connected else "error"

    # ---- presets API --------------------------------------------------------------
    def list_presets(self):
        return {"presets": self.store.list_presets(), "playlists": self.store.list_playlists()}

    def create_preset(self, body):
        if not isinstance(body, dict):
            raise ApiError(400, "body must be an object")
        if body.get("from_current"):
            raw = self._preset_from_current(body)
        else:
            raw = body
        p = self.store.create_preset(raw)
        self._refresh_ha()
        return p

    def _preset_from_current(self, body):
        with self.lock:
            eff, p = self.effect, dict(self.params)
        if eff is None:
            raise ApiError(400, "Nothing is playing - start an effect or scene first.")
        raw = {"name": body.get("name"), "brightness": p["brightness"]}
        if body.get("icon"):
            raw["icon"] = body["icon"]
        if eff == "scene":
            raw.update(kind="scene", recipe=scene.ACTIVE.get())
        else:
            params = {}
            if eff in effects.COLOR_EFFECTS:
                params["color"] = list(p["color"])
            if abs(p["speed"] - 1.0) > 1e-9:
                params["speed"] = p["speed"]
            raw.update(kind="effect", effect=eff, params=params)
        return raw

    def update_preset(self, pid, body):
        p = self.store.update_preset(pid, body)
        self._refresh_ha()
        return p

    def delete_preset(self, pid):
        self.store.delete_preset(pid)
        self._refresh_ha()
        return {"ok": True}

    def favorite_preset(self, pid, value):
        p = self.store.set_favorite(pid, value)
        self._refresh_ha()
        return p

    def create_playlist(self, body):
        pl = self.store.create_playlist(body)
        self._refresh_ha()
        return pl

    def update_playlist(self, plid, body):
        pl = self.store.update_playlist(plid, body)
        self._refresh_ha()
        return pl

    def delete_playlist(self, plid):
        with self.lock:
            running = self.current and self.current.get("kind") == "playlist" \
                and self.current.get("id") == plid
        if running:
            self.stop_playlist()
        self.store.delete_playlist(plid)
        self._refresh_ha()
        return {"ok": True}

    # ---- schedules ----------------------------------------------------------------
    def _target_name(self, target):
        try:
            if target.get("preset_id"):
                return self.store.get_preset(target["preset_id"])["name"]
            return self.store.get_playlist(target["playlist_id"])["name"]
        except presets.NotFound:
            return None

    def upcoming_events(self, limit=None, days=8):
        names = {s["id"]: s for s in self.sched_store.list()}
        out = []
        for e in self.scheduler.upcoming(days=days):
            s = names.get(e["schedule_id"])
            if s is None:
                continue
            out.append({"time": e["time"].isoformat(), "action": e["action"],
                        "schedule_id": s["id"], "schedule_name": s["name"],
                        "target_name": self._target_name(s["target"])})
            if limit and len(out) >= limit:
                break
        return out

    def _schedule_on(self, s):
        tgt = s["target"]
        if tgt.get("playlist_id"):
            self.play_playlist(tgt["playlist_id"])
        else:
            self.play_preset(tgt["preset_id"], brightness=s.get("brightness"))
        if tgt.get("playlist_id") and s.get("brightness") is not None:
            self.set_params({"brightness": s["brightness"]})

    def _schedule_off(self, s):
        self.power_off()

    # ---- Home Assistant MQTT ------------------------------------------------------
    def _ha_effect_map(self):
        """effect name -> ("preset"|"playlist", id). Playlist names that clash get a suffix."""
        m = {}
        for p in self.store.list_presets():
            m.setdefault(p["name"], ("preset", p["id"]))
        for pl in self.store.list_playlists():
            name = pl["name"] if pl["name"] not in m else f"{pl['name']} (playlist)"
            m.setdefault(name, ("playlist", pl["id"]))
        return m

    def _ha_get_effects(self):
        return list(self._ha_effect_map())

    def _ha_get_state(self):
        with self.lock:
            on, bri, color = self.power, self.params["brightness"], list(self.params["color"])
            cur, eff = (dict(self.current) if self.current else None), self.effect
        out = {"on": on, "brightness": bri}
        if eff == "solid_color":
            out["rgb"] = color
        if cur:
            for name, (kind, tid) in self._ha_effect_map().items():
                if kind == cur["kind"] and tid == cur.get("id"):
                    out["effect"] = name
                    break
        return out

    def _ha_turn_on(self, brightness, rgb, effect):
        try:
            if effect:
                target = self._ha_effect_map().get(effect)
                if target is None:
                    print(f"HA: unknown effect {effect!r}", flush=True)
                elif target[0] == "playlist":
                    self.play_playlist(target[1])
                else:
                    self.play_preset(target[1])
            if rgb:
                self.set_params({"color": list(rgb)})
                self.play_effect("solid_color")
            if not effect and not rgb and not self.power:
                self.power_on()
        except ApiError as e:
            print("HA turn_on:", e.message, flush=True)
        except (presets.PresetError, presets.NotFound) as e:
            print("HA turn_on:", e, flush=True)
        if brightness is not None:
            self.set_params({"brightness": brightness})

    def _ha_turn_off(self):
        try:
            self.power_off()
        except ApiError as e:
            print("HA turn_off:", e.message, flush=True)

    def start_mqtt(self, broker_cfg=None, client_factory=None):
        """Start the HA MQTT light if enabled and a broker is configured. Never raises."""
        try:
            cfg = self.get_config()
            mq = cfg.get("mqtt") or {}
            if not mq.get("enabled", True):
                self.mqtt_status = "off"
                return False
            if broker_cfg is None:
                settings = {"host": os.environ.get("MQTT_HOST"), "port": os.environ.get("MQTT_PORT"),
                            "user": os.environ.get("MQTT_USER"), "pass": os.environ.get("MQTT_PASSWORD")}
                settings.update({k: v for k, v in mq.items() if k in ("host", "port", "user", "pass") and v})
                broker_cfg = ha_mqtt.get_broker_config(settings)
            if not broker_cfg:
                self.mqtt_status = "off"
                return False
            cbs = {"turn_on": self._ha_turn_on, "turn_off": self._ha_turn_off,
                   "get_state": self._ha_get_state, "get_effects": self._ha_get_effects}
            light = ha_mqtt.HAMqttLight(broker_cfg, cbs, client_factory=client_factory)
            light.start()
            self.ha = light
            self.mqtt_status, self.mqtt_error = "on", None
            return True
        except Exception as e:
            self.ha = None
            self.mqtt_error = f"{type(e).__name__}: {e}"
            print("MQTT disabled:", self.mqtt_error, flush=True)
            return False

    # ---- background threads -------------------------------------------------------
    def start_background(self, mqtt=True):
        if self._bg_started:
            return
        self._bg_started = True
        self.scheduler.start()

        def tick():
            while not self.shutdown_evt.wait(1.0):
                self.playlist_tick()

        self._tick_thread = threading.Thread(target=tick, name="playlist-tick", daemon=True)
        self._tick_thread.start()
        if mqtt:
            threading.Thread(target=self.start_mqtt, name="mqtt-start", daemon=True).start()

    # ---- phone-camera mapping -----------------------------------------------------
    def _testset_out(self, testset_id):
        """Folder for a test-set classic scan (instead of captures/); ApiError for a bad/missing/final test set."""
        try:
            return testset.classic_dir(recordings.media_root(), testset_id)
        except testset.TestSetError as e:
            raise ApiError(e.status, e.message)

    def phonemap_start(self, view, only=None, testset_id=None):
        if view not in VIEWS:
            raise ApiError(400, f"view must be one of {VIEWS}")
        out_dir = None
        if testset_id:
            if only is not None:
                raise ApiError(400, "A test-set scan cannot be a touch-up.")
            out_dir = self._testset_out(testset_id)      # never touches captures/
        cfg = self.get_config()
        self._need_nodes(cfg)
        with self._pm_lock:
            if self._phonemap is not None or self._blink is not None:
                raise ApiError(409, "A phone mapping session is already running.")
            self._check_not_busy()
            session = phone_map.PhoneMapSession(
                cfg["nodes"], lambda: self.lighter_factory(cfg["nodes"], cfg["udp_port"]),
                settle_ms=cfg["settle_ms"], parallel=1 if out_dir else int(cfg.get("parallel", 3)), only=only)
            session.out_dir = out_dir                    # None = captures_dir
            if only is not None and len(session.steps) <= 2:
                raise ApiError(400, "None of the requested bulbs exist.")

            def work(stop):
                try:
                    stop.wait(PHONEMAP_MAX_S)
                finally:
                    session.cancel()
                    with self._pm_lock:
                        if self._phonemap is session:
                            self._phonemap = None

            self._launch("phonemap", work, label=f"Phone map {view}")
            self._phonemap = session
        try:
            info = session.start(view)
        except Exception as e:
            self.stop()
            raise ApiError(500, f"Could not start phone mapping: {e}")
        if only is not None:
            info["touchup"] = True
            info["only_count"] = len(session.steps) - 2
        return info

    def _pm_session(self, session_id):
        with self._pm_lock:
            s = self._phonemap
        if s is None or s.session_id != session_id:
            raise ApiError(404, "No such phone mapping session (it may have timed out).")
        return s

    def phonemap_step(self, session_id, n):
        s = self._pm_session(session_id)
        try:
            return s.light_step(int(n))
        except (TypeError, ValueError) as e:
            raise ApiError(400, str(e))
        except RuntimeError as e:
            raise ApiError(409, str(e))

    @staticmethod
    def _b64_bytes(v):
        if not v:
            return None
        if isinstance(v, str) and v.startswith("data:") and "," in v:
            v = v.split(",", 1)[1]
        try:
            return base64.b64decode(v)
        except Exception:
            raise ApiError(400, "invalid base64 image")

    def phonemap_finish(self, body):
        s = self._pm_session(body.get("session_id"))
        view = body.get("view") or s.view
        if view not in VIEWS:
            raise ApiError(400, f"view must be one of {VIEWS}")
        rows = body.get("rows")
        if not isinstance(rows, list):
            raise ApiError(400, "rows must be a list")
        try:
            res = s.finish(view, rows, int(body.get("frame_w") or 0), int(body.get("frame_h") or 0),
                           getattr(s, "out_dir", None) or self.captures_dir,
                           self._b64_bytes(body.get("dark_png_b64")),
                           self._b64_bytes(body.get("overlay_png_b64")))
        except (KeyError, TypeError, ValueError) as e:
            raise ApiError(400, f"bad rows: {e}")
        self.stop()
        return res

    def phonemap_cancel(self, session_id):
        self._pm_session(session_id)
        self.stop()
        return {"ok": True}

    # ---- paint (3D brush painting on the live tree) -------------------------------
    def _paint_canvas(self):
        if not self.coords_path.exists():
            raise ApiError(400, "No tree_coords.csv yet - run Solve first.")
        cv = effects3d.PAINT
        if cv.n == 0:                      # bind now so strokes work before the first frame
            c = effects.load_coords(self.coords_path)
            cv.bind(c["x"], c["y"], c["z"])
        return cv

    @staticmethod
    def _paint_radius(v):
        return _num(v if v is not None else 0.08, "radius", 0.005, 2.0)

    def paint_brush(self, body):
        c = body.get("center")
        if not isinstance(c, (list, tuple)) or len(c) != 3:
            raise ApiError(400, "center must be [x, y, z]")
        center = [_num(v, "center", -10.0, 10.0) for v in c]
        n = self._paint_canvas().brush(center, self._paint_radius(body.get("radius")),
                                       parse_color(body.get("color", [255, 255, 255])))
        return {"touched": int(n)}

    def paint_brush_led(self, body):
        idx = _num(body.get("index"), "index", 0, 1_000_000, int)
        n = self._paint_canvas().brush_led(idx, self._paint_radius(body.get("radius")),
                                           parse_color(body.get("color", [255, 255, 255])))
        return {"touched": int(n)}

    def paint_fill(self, body):
        self._paint_canvas().fill(parse_color(body.get("color", [255, 255, 255])))
        return {"ok": True}

    def paint_clear(self):
        self._paint_canvas().clear()
        return {"ok": True}

    def paint_start(self):
        self._paint_canvas()
        self.play_effect("paint")
        return self.state()

    # ---- blink-code mapping + walk-around scan -------------------------------------
    def _blink_open(self, kind, view, player_kw):
        cfg = self.get_config()
        self._need_nodes(cfg)
        with self._pm_lock:
            if self._phonemap is not None or self._blink is not None:
                raise ApiError(409, "A mapping session is already running.")
            self._check_not_busy()
            session = blinkmap.BlinkSession(
                cfg["nodes"], lambda: self.lighter_factory(cfg["nodes"], cfg["udp_port"]), **player_kw)
            slot = {"kind": kind, "session": session, "view": view, "samples": []}

            def work(stop):
                try:
                    stop.wait(BLINKMAP_MAX_S)
                finally:
                    session.cancel()
                    with self._pm_lock:
                        if self._blink is slot:
                            self._blink = None

            self._launch("blinkmap", work, label=f"Blink {kind} {view or ''}".strip())
            self._blink = slot
        try:
            sched = session.start(view)
        except Exception as e:
            self.stop()
            raise ApiError(500, f"Could not start blink mapping: {e}")
        return slot, dict(sched)

    def _blink_slot(self, kind):
        with self._pm_lock:
            slot = self._blink
        if slot is None or slot["kind"] != kind:
            raise ApiError(404, "No such mapping session (it may have timed out).")
        return slot

    def blinkmap_start(self, view, groups=None, symbol_ms=None, testset_id=None):
        """Start a grouped blink scan.  groups (1-8) / symbol_ms override the config for this scan.
        With testset_id the results (csv, debug, frame, overlay) go to <test set>/blink/, not captures/."""
        if view not in VIEWS:
            raise ApiError(400, f"view must be one of {VIEWS}")
        out_dir = None
        if testset_id:
            out_dir = self._testset_out(testset_id).parent / "blink"
        cfg = self.get_config()
        g = cfg.get("blink_groups", 4) if groups is None else groups
        sym = cfg.get("blink_symbol_ms", 133) if symbol_ms is None else symbol_ms
        kw = {"symbol_ms": _num(sym, "symbol_ms", 50, 400),
              "repeats": int(cfg.get("blink_repeats", 3)),
              "pilot_symbols": int(cfg.get("blink_pilot_symbols", 8)),
              "groups": _num(g, "groups", 1, blinkmap.MAX_GROUPS, int)}
        slot, sched = self._blink_open("blink", view, kw)
        slot["out_dir"] = out_dir
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            sched["testset_id"] = testset_id
        sched["view"] = view
        sched["total_ms"] = blinkmap.total_ms(sched)
        return sched

    def blinkmap_finish(self, body):
        slot = self._blink_slot("blink")
        view = body.get("view") or slot["view"]
        if view not in VIEWS:
            raise ApiError(400, f"view must be one of {VIEWS}")
        if not isinstance(body.get("tracks"), list):
            raise ApiError(400, "tracks must be a list")
        payload = dict(body, view=view)
        images = {"frame": self._b64_bytes(body.get("frame_jpg_b64")),
                  "dark": self._b64_bytes(body.get("dark_png_b64"))}
        min_frac = float(self.get_config().get("blink_min_frac", blinkmap.MIN_SAVE_FRAC))
        out_dir = slot.get("out_dir")                    # test-set scan: its own folder, always saved
        try:
            res = slot["session"].finish(payload, out_dir or self.captures_dir, images=images,
                                         min_frac=min_frac, keep=bool(body.get("keep")) or bool(out_dir))
        except (KeyError, TypeError, ValueError) as e:
            raise ApiError(400, f"bad tracks: {e}")
        if out_dir:
            pass                                         # never touches captures/ or the pending "keep anyway" slot
        elif res.get("saved"):
            self._blink_pending.pop(view, None)
        elif slot["session"].pending:
            self._blink_pending[view] = slot["session"].pending
        self.stop()
        return res

    def blinkmap_replay(self, session, group):
        """Play one group's slot of the running blink scan again (the phone was shaken during it)."""
        slot = self._blink_slot("blink")
        try:
            group = int(group)
        except (TypeError, ValueError):
            raise ApiError(400, "group must be an integer")
        try:
            return slot["session"].replay(group, session)
        except KeyError:
            raise ApiError(404, "No such mapping session (it may have timed out).")
        except ValueError as e:
            raise ApiError(400, str(e))
        except RuntimeError as e:
            raise ApiError(409, str(e))

    def blinkmap_keep(self, view):
        """Save the rows of the last blink scan of `view` that was not saved (too few found)."""
        if view not in VIEWS:
            raise ApiError(400, f"view must be one of {VIEWS}")
        p = self._blink_pending.pop(view, None)
        if not p:
            raise ApiError(404, "Nothing to keep - scan this side again.")
        blinkmap.write_rows_csv(p["rows"], view, self.captures_dir, p["frame_w"], p["frame_h"])
        return {"found": len(p["rows"]), "total": sum(int(n["count"]) for n in self.get_config()["nodes"]),
                "saved": True, "view": view}

    def blinkmap_cancel(self):
        with self._pm_lock:
            slot = self._blink
        if slot is not None:
            slot["session"].cancel()
        self.stop()
        return {"ok": True}

    def walk_start(self):
        cfg = self.get_config()
        # walk-around is a continuous loop of ONE code repeat: always G=1 (a grouped loop would make the
        # period G times longer and each phone window would only see one group)
        kw = {"symbol_ms": float(cfg.get("blink_symbol_ms", 133)), "repeats": 1, "loop": True, "groups": 1}
        slot, sched = self._blink_open("walk", None, kw)
        sched["walk"] = True
        return sched

    def walk_sample(self, body):
        slot = self._blink_slot("walk")
        try:
            heading = float(body.get("heading_deg"))
        except (TypeError, ValueError):
            raise ApiError(400, "heading_deg must be a number")
        fw, fh = body.get("frame_w"), body.get("frame_h")
        info = {}
        if isinstance(body.get("tracks"), list):
            offset = _num(body.get("clock_offset_ms", 0.0), "clock_offset_ms", -1e12, 1e12)
            sch = blinkmap.window_schedule(slot["session"].player.schedule, body["tracks"], offset)
            if sch is None:
                ps = slot["session"].player.schedule
                period = ps["symbol_ms"] * ps["symbols_per_repeat"]
                raise ApiError(400, f"window too short - it must span one full code repeat "
                                    f"({period / 1000:.1f} s)")
            dec = blinkmap.decode_tracks(body["tracks"], sch, offset, fw, fh, info=info)
            rows = [{"node": r["node"], "index": r["index"], "x": r["x"], "y": r["y"], "peak": r["peak"]}
                    for r in dec]
        elif isinstance(body.get("rows"), list):
            rows = []
            for r in body["rows"]:
                try:
                    rows.append({"node": str(r["node"]), "index": int(r["index"]), "x": float(r["x"]),
                                 "y": float(r["y"]), "peak": float(r.get("peak", 255.0))})
                except (KeyError, TypeError, ValueError):
                    raise ApiError(400, "rows need node, index, x, y")
        else:
            raise ApiError(400, "send tracks or rows")
        with self._pm_lock:
            if len(slot["samples"]) >= WALK_MAX_SAMPLES:
                raise ApiError(409, "Too many walk samples - finish the scan.")
            slot["samples"].append({"heading_deg": heading % 360.0, "rows": rows,
                                    "frame_w": fw, "frame_h": fh})
            n = len(slot["samples"])
            bins = sorted({int((s["heading_deg"] % 360.0) // 15) for s in slot["samples"] if len(s["rows"]) >= 10})
        return {"samples": n, "decoded": len(rows), "total": slot["session"].player.n,
                "covered_bins_15deg": bins, "info": info}

    def walk_finish(self):
        slot = self._blink_slot("walk")
        samples = list(slot["samples"])
        slot["session"].cancel()
        self.stop()
        dist = self.get_config().get("camera_distance")
        try:
            res = walkaround.solve_walk(samples, verbose=False,
                                        node_counts={n["name"]: n["count"] for n in self.get_config()["nodes"]},
                                        camera_distance=float(dist) if dist else None)
        except ValueError as e:
            raise ApiError(400, str(e))
        backup = None
        if self.coords_path.exists():
            backup = self.coords_path.with_name("tree_coords_prewalk.csv")
            shutil.copyfile(self.coords_path, backup)
        solve_3d.write_csv(res, self.coords_path)
        with contextlib.suppress(OSError):
            solve_3d.write_preview(res, self.coords_path.with_name("preview.html"))
        with contextlib.suppress(OSError):
            shutil.copyfile(self.coords_path, self.coords_path.with_name("tree_coords_unrefined.csv"))
        with contextlib.suppress(OSError):
            self.coords_path.with_name("tree_coords_precleanup.csv").unlink()
        with self.lock:
            self.solved = res
            self._coords_gen += 1
        angles = res.get("angles_deg")
        return {"count": int(len(res["x"])), "nodes": solve_3d.node_stats(res),
                "samples": len(samples), "views_used": int(len(res.get("used_views", []))
                                                          if res.get("used_views") is not None else 0),
                "angles_deg": [round(float(a), 1) for a in angles] if angles is not None else [],
                "sigma": round(float(res.get("sigma", 0.0)), 4),
                "backup": backup.name if backup else None}

    def walk_cancel(self):
        return self.blinkmap_cancel()

    # ---- touch-up + strand cleanup -----------------------------------------------
    def _cleanup_inputs(self):
        if not self.coords_path.exists():
            raise ApiError(404, "No coordinates yet - run Solve.")
        coords = solve_3d.read_coords_csv(self.coords_path)
        new, report = mapfix.strand_cleanup(coords)
        return coords, new, report

    def touchup_suggest(self):
        _, new, report = self._cleanup_inputs()
        leds = mapfix.suspect_leds(new, report)
        return {"count": len(leds), "leds": [{"node": n, "index": i} for n, i in leds],
                "fixable": len(report["fixed"]), "total": int(len(new["x"]))}

    def touchup_start(self, view, only=None):
        if only is None:
            only = [(n, i) for n, i in mapfix.suspect_leds(*self._cleanup_inputs()[1:])]
        items = []
        for it in only:
            if isinstance(it, dict):
                it = (it.get("node"), it.get("index"))
            items.append(it)
        if not items:
            raise ApiError(400, "No problem bulbs to rescan.")
        try:
            return self.phonemap_start(view, only=items)
        except (TypeError, ValueError) as e:
            raise ApiError(400, f"bad 'only' list: {e}")

    def cleanup_apply(self):
        coords, new, report = self._cleanup_inputs()
        bak = self.coords_path.with_name("tree_coords_precleanup.csv")
        with contextlib.suppress(OSError):
            bak.unlink()                          # undo reverts exactly this apply
        changed = mapfix.apply_to_csv(self.coords_path, new)
        self._bump_coords()
        return {"changed": int(changed), "fixed": len(report["fixed"]),
                "suspect": len(report["suspect"]), "can_undo": bak.exists()}

    def cleanup_undo(self):
        if not mapfix.undo_csv(self.coords_path):
            raise ApiError(404, "Nothing to undo.")
        self.coords_path.with_name("tree_coords_precleanup.csv").unlink(missing_ok=True)
        self._bump_coords()
        return {"restored": True, "can_undo": False}

    # ---- AI cleanup: spots outside the tree, judged from the scan photos -------------
    def ai_cleanup(self, threshold, mirror):
        threshold = _num(threshold, "threshold", 1, 255)
        key, model = self._llm_creds()
        views = solve_3d.views_from_captures(self.captures_dir)
        views = [dict(v, rows=[r for r in v["rows"] if r["peak"] >= threshold]) for v in views]
        views = [v for v in views if v["rows"] and v["frame_w"] and v["frame_h"]]
        photos = [(v["name"], photoclean.photo(self.captures_dir / f"{v['name']}_frame.jpg")) for v in views]
        photos = [(v, p) for v, p in photos if p]
        if len(views) < 2 or not photos:
            raise ApiError(400, "Scan the sides of the tree first.")
        try:
            outlines = photoclean.ask(photos, key, model)
        except llm.LLMError as e:
            raise ApiError(502, str(e))
        drop, rows, ignored = photoclean.plan(views, outlines)
        cfg = self.get_config()
        kw = {"threshold": threshold, "mirror": bool(mirror),
              "camera_distance": float(cfg.get("camera_distance", 1.0)),
              "node_counts": {n["name"]: n["count"] for n in cfg["nodes"]}}
        n = sum(map(len, rows.values()))
        try:
            score = photoclean.compare(views, drop, **kw) if n else None
        except (ValueError, KeyError, np.linalg.LinAlgError):
            score = None
        used = bool(n and score and photoclean.no_worse(*score))
        for v in views:
            if v["name"] in rows:
                photoclean.picture(self.captures_dir, v, outlines[v["name"]]["outline"], rows[v["name"]])
        built = None
        if used:
            photoclean.save(self.captures_dir, drop)
            built = self.solve(threshold, mirror, "views")
        return {"used": used, "removed": n, "ignored": ignored, "build": built,
                "error_before": score and round(score[0], 4), "error_after": score and round(score[1], 4),
                "views": {v: {"removed": [f"{r['node']}{r['index']}" for r in rs],
                              "nearby": outlines[v]["nearby"]} for v, rs in rows.items()}}

    def ai_cleanup_undo(self, threshold, mirror):
        photoclean.clear(self.captures_dir)
        return {"build": self.solve(threshold, mirror, "views")}

    # ---- Home Assistant reactions --------------------------------------------------
    def start_reactions(self):
        self.reaction_runner.start()
        return self.ha_watcher.start()          # False (quietly) without SUPERVISOR_TOKEN

    def stop_reactions(self):
        with contextlib.suppress(Exception):
            self.ha_watcher.stop()
        with contextlib.suppress(Exception):
            self.reaction_runner.stop()

    def reactions_status(self):
        return {"watcher": self.ha_watcher.status(), "runner": self.reaction_runner.status(),
                "count": len(self.reaction_store.list())}

    def reaction_test(self, rid):
        r = self.reaction_store.get(rid)
        return {"ok": True, "queued": bool(self.reaction_runner.test_fire(r))}

    # ---- flash ---------------------------------------------------------------
    def flash(self, node, index):
        cfg = self.get_config()
        names = [n["name"] for n in cfg["nodes"]]
        if node not in names:
            raise ApiError(400, f"unknown node '{node}'")
        ni = names.index(node)
        try:
            index = int(index)
        except (TypeError, ValueError):
            raise ApiError(400, "index must be an integer")
        if not 0 <= index < cfg["nodes"][ni]["count"]:
            raise ApiError(400, f"index must be 0..{cfg['nodes'][ni]['count'] - 1}")

        def work(stop):
            lighter = map_tree.Lighter(cfg["nodes"], cfg["udp_port"], False)
            try:
                end = time.perf_counter() + FLASH_SECONDS
                while time.perf_counter() < end and not stop.is_set():
                    lighter.light(ni, index, (255, 255, 255))
                    stop.wait(0.1)
            finally:
                lighter.close()

        self._launch("flash", work, label=f"Flash {node} #{index}")

    # ---- solve / coords ------------------------------------------------------------
    def solve(self, threshold, mirror, solver=None):
        threshold = _num(threshold, "threshold", 1, 255)
        if solver not in (None, "", "default", "classic", "views"):
            raise ApiError(400, "solver must be 'classic' or 'views'")
        dist = float(self.get_config().get("camera_distance", 1.0))
        counts = {n["name"]: n["count"] for n in self.get_config()["nodes"]}
        angles = None
        try:
            if solver == "views":       # joint solver; measures the real camera angles
                views = solve_3d.views_from_captures(self.captures_dir)
                if not views:
                    raise FileNotFoundError("no captures")
                views = photoclean.without(views, photoclean.load(self.captures_dir))
                try:
                    res = solve_3d.solve_captures(views, threshold, bool(mirror), dist, counts)
                except ValueError as e:
                    raise ApiError(400, str(e))
                if res["angles_measured"]:
                    angles = {views[i]["name"]: round(float(a)) for i, a in
                              zip(res["used_views"], res["angles_deg"])}
            else:
                res = solve_3d.solve(self.captures_dir, threshold, bool(mirror), verbose=False,
                                     camera_distance=dist, node_counts=counts)
        except FileNotFoundError:
            raise ApiError(400, "No captures yet - capture at least one view first.")
        solve_3d.write_csv(res, self.coords_path)
        with contextlib.suppress(OSError):
            solve_3d.write_preview(res, self.coords_path.with_name("preview.html"))
        with contextlib.suppress(OSError):    # pristine copy of this solve (before any refine)
            shutil.copyfile(self.coords_path, self.coords_path.with_name("tree_coords_unrefined.csv"))
        with contextlib.suppress(OSError):    # a cleanup backup of the previous coords is stale now
            self.coords_path.with_name("tree_coords_precleanup.csv").unlink()
        with self.lock:
            self.solved = res
            self._coords_gen += 1
        refined = self._reapply_refine()
        return {"solver": solver or "classic", "count": int(len(res["x"])), "nodes": solve_3d.node_stats(res),
                "views_used": [v for v in VIEWS if (self.captures_dir / f"{v}.csv").exists()],
                "refined": refined, "angles": angles,
                "left_out": sum(map(len, photoclean.load(self.captures_dir).values())) if solver == "views" else 0}

    def coords_json(self):
        with self.lock:
            res = self.solved
        if res is None:
            if not self.coords_path.exists():
                raise ApiError(404, "No coordinates yet - run Solve.")
            res = solve_3d.read_coords_csv(self.coords_path)
        nodes = list(dict.fromkeys(str(n) for n in res["node"]))
        pts = [{"node": str(res["node"][i]), "index": int(res["index"][i]),
                "x": round(float(res["x"][i]), 5), "y": round(float(res["y"][i]), 5),
                "z": round(float(res["z"][i]), 5), "interp": bool(res["interp"][i]),
                "nviews": int(res["nviews"][i])} for i in range(len(res["x"]))]
        return {"count": len(pts), "nodes": nodes, "points": pts,
                "colors": solve_3d.NODE_COLORS}

    # ---- setup helpers -------------------------------------------------------------
    def test_nodes(self, nodes=None):
        cfg = self.get_config()
        nodes = nodes if isinstance(nodes, list) else cfg["nodes"]

        def need(n):        # LEDs the controller must have for all its configured strands
            with contextlib.suppress(TypeError, ValueError):
                return max(int(m.get("start") or 0) + int(m.get("count") or 0)
                           for m in nodes if m.get("ip") == n.get("ip"))
            return n.get("count")

        def one(n):
            r = {"name": n.get("name"), "ip": n.get("ip"), "ok": False,
                 "configured_count": n.get("count")}
            try:
                info = wled.get_info(str(n.get("ip")), timeout=2.5)
                count, rgbw = wled.led_summary(info)
                r.update(ok=True, version=info.get("ver"), count=count, rgbw=rgbw,
                         name_reported=info.get("name"),
                         outputs=wled.get_outputs(str(n.get("ip"))),
                         configured_count=need(n), count_match=(count == need(n)))
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {str(e)[:160]}"
            return r

        with ThreadPoolExecutor(max_workers=max(1, min(8, len(nodes)))) as ex:
            return list(ex.map(one, nodes))

    def find_camera(self):
        with self.ctl_lock:
            if self.mode in BUSY_MODES:
                raise ApiError(409, "A capture or refine is running - press Stop first.")
            self._stop_worker()
            with self.lock:
                self.mode = "idle"
            found = []
            with self.cam_lock:
                for idx in range(6):
                    entry = {"index": idx, "ok": False}
                    cap = None
                    try:
                        cap = cv2.VideoCapture(idx, map_tree.camera_backend())
                        frame = None
                        if cap.isOpened():
                            for _ in range(8):   # first frames are often empty
                                ok, fr = cap.read()
                                if ok and fr is not None:
                                    frame = fr
                        if frame is not None:
                            h, w = frame.shape[:2]
                            thumb = cv2.resize(frame, (320, int(320 * h / w)))
                            jpg = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]
                            entry.update(ok=True, width=w, height=h,
                                         thumbnail="data:image/jpeg;base64,"
                                         + base64.b64encode(jpg.tobytes()).decode())
                    except Exception as e:
                        entry["error"] = str(e)
                    finally:
                        if cap is not None:
                            cap.release()
                    found.append(entry)
            return found


    # ---- Claude: API key ---------------------------------------------------------
    def key_status(self):
        key = llm.load_key(self.secrets_path)
        from_file = False
        try:
            with open(self.secrets_path) as f:
                from_file = bool((json.load(f).get("anthropic_api_key") or "").strip())
        except (OSError, ValueError, AttributeError):
            pass
        return {"set": bool(key), "hint": llm.key_hint(key),
                "source": ("file" if from_file else "env") if key else None}

    def set_key(self, key):
        try:
            llm.save_key(self.secrets_path, key)
        except ValueError as e:
            raise ApiError(400, str(e))
        return self.key_status()

    def clear_key(self):
        llm.delete_key(self.secrets_path)
        return self.key_status()

    def _llm_creds(self):
        key = llm.load_key(self.secrets_path)
        if not key:
            raise ApiError(400, "No Claude API key set - add one in Setup > Claude.")
        return key, (self.get_config().get("llm_model") or llm.DEFAULT_MODEL)

    # ---- Claude: scenes --------------------------------------------------------------
    def current_scene(self):
        return {"recipe": scene.ACTIVE.get(), "prompt": self.scene_prompt}

    def _activate_scene(self, recipe, prompt):
        """Load a validated recipe into the live "scene" effect and start/switch to it."""
        clean, warnings = scene.ACTIVE.set(recipe)
        self.scene_prompt = prompt or ""
        started, note = True, None
        self.runner.stop()
        try:
            self.start_effect("scene")
            self._ensure_on()
            self._set_current("scene", None, clean.get("name") or (prompt or "Scene")[:40])
        except ApiError as e:
            if e.status == 409:
                raise
            started, note = False, e.message
        self.notify()
        return {"recipe": clean, "warnings": warnings, "started": started, "note": note}

    def describe_tree(self):
        """Strands, light counts and every light's position, as Claude gets them for a scene."""
        nodes, coords = self.get_config()["nodes"], None
        if self.coords_path.exists():
            try:
                coords = effects.load_coords(self.coords_path)
            except (OSError, ValueError, KeyError) as e:
                self._set_error(f"Could not read the tree map: {e}")
        return scene.describe_tree(nodes, coords, self.ornaments())

    # ---- ornaments ---------------------------------------------------------------------
    def _ornaments_path(self):
        return self.coords_path.with_name("ornaments.json")

    def ornaments(self):
        return ornaments.load(self._ornaments_path())

    def _ornament_map(self):
        return {o["name"]: o for o in self.ornaments()}

    def list_ornaments(self):
        return {"ornaments": [{k: o[k] for k in ("name", "color", "height", "angle", "views")} for o in self.ornaments()],
                "pictures": [v for v in VIEWS if (self.captures_dir / f"{v}_ornaments.jpg").exists()]}

    def find_ornaments(self):
        key, model = self._llm_creds()
        if not self.coords_path.exists():
            raise ApiError(400, "Build the 3D tree first (Map tab).")
        views = solve_3d.views_from_captures(self.captures_dir)
        views = [v for v in photoclean.without(views, photoclean.load(self.captures_dir)) if v["frame_w"] and v["frame_h"]]
        photos = [(v["name"], photoclean.photo(self.captures_dir / f"{v['name']}_frame.jpg")) for v in views]
        photos = [(v, p) for v, p in photos if p]
        if not photos:
            raise ApiError(400, "There are no scan photos yet. Scan the sides of the tree first (Map tab).")
        try:
            found = ornaments.ask(photos, key, model)
        except llm.LLMError as e:
            raise ApiError(502, str(e))
        items = ornaments.locate(found, views, effects.load_coords(self.coords_path))
        if not items:
            raise ApiError(502, "Claude did not find any ornaments near your lights.")
        ornaments.save(self._ornaments_path(), items)
        for v in VIEWS:
            (self.captures_dir / f"{v}_ornaments.jpg").unlink(missing_ok=True)
        for v, _ in photos:
            ornaments.picture(self.captures_dir, v, found)
        return self.list_ornaments()

    def remove_ornament(self, name):
        items = self.ornaments()
        left = [o for o in items if o["name"] != name]
        if len(left) == len(items):
            raise ApiError(404, f"There is no ornament '{name}'.")
        ornaments.save(self._ornaments_path(), left)
        return self.list_ornaments()

    def generate_scene(self, prompt, refine=False):
        if self.mode in BUSY_MODES:
            raise ApiError(409, "A capture is running - press Stop first.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ApiError(400, "Describe the scene you want first.")
        key, model = self._llm_creds()
        previous = scene.ACTIVE.get() if refine else None
        try:
            recipe, _ = llm.generate_scene(prompt, key, model, previous, tree=self.describe_tree(),
                                           ornaments=self._ornament_map())
        except llm.LLMError as e:
            raise ApiError(502, str(e))
        return self._activate_scene(recipe, prompt)

    def apply_scene(self, recipe):
        try:
            clean, _ = scene.validate_recipe(recipe, None, self._ornament_map())
        except ValueError as e:
            raise ApiError(400, str(e))
        if self.mode in BUSY_MODES:
            raise ApiError(409, "A capture is running - press Stop first.")
        return self._activate_scene(clean, self.scene_prompt)

    def _read_scenes(self):
        try:
            with open(self.scenes_path) as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as e:
            self._set_error(f"Could not read {self.scenes_path.name}: {e}")
            return []

    def _write_scenes(self, items):
        tmp = self.scenes_path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(items, f, indent=2)
        os.replace(tmp, self.scenes_path)

    def list_scenes(self):
        with self._scenes_lock:
            return self._read_scenes()

    def save_scene(self, name):
        name = str(name or "").strip()
        if not name or len(name) > 60:
            raise ApiError(400, "Give the scene a name (1-60 characters).")
        entry = {"name": name, "prompt": self.scene_prompt, "recipe": scene.ACTIVE.get(),
                 "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with self._scenes_lock:
            items = [s for s in self._read_scenes() if s.get("name") != name]
            items.append(entry)
            self._write_scenes(items)
            return items

    def load_scene(self, name):
        with self._scenes_lock:
            hit = next((s for s in self._read_scenes() if s.get("name") == name), None)
        if hit is None:
            raise ApiError(404, f"No saved scene named '{name}'.")
        if self.mode in BUSY_MODES:
            raise ApiError(409, "A capture is running - press Stop first.")
        try:
            clean, _ = scene.validate_recipe(hit.get("recipe"))
        except ValueError as e:
            raise ApiError(400, f"Saved scene is invalid: {e}")
        return self._activate_scene(clean, hit.get("prompt", ""))

    def delete_scene(self, name):
        with self._scenes_lock:
            items = self._read_scenes()
            keep = [s for s in items if s.get("name") != name]
            if len(keep) == len(items):
                raise ApiError(404, f"No saved scene named '{name}'.")
            self._write_scenes(keep)
            return keep

    # ---- Claude: capture check ---------------------------------------------------------
    @staticmethod
    def _spatial_stats(stats, xy, W, H):
        """Where the detections sit (outside-the-main-cluster fraction, bbox as a fraction of the frame)."""
        pts = np.asarray(xy, float).reshape(-1, 2)
        if not len(pts):
            return stats
        med = np.median(pts, axis=0)
        d = np.hypot(*(pts - med).T)
        mad = np.median(np.abs(d - np.median(d)))
        diag = float(np.hypot(W, H)) if W and H else float(np.ptp(pts, axis=0).max())
        limit = max(np.median(d) + 3 * 1.4826 * mad, 0.05 * diag)
        stats["detected_outside_main_cluster_fraction"] = round(float((d > limit).mean()), 3)
        if W and H:
            stats["image_size_px"] = [int(W), int(H)]
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            stats["detections_bbox_fraction_of_frame"] = {
                "x": [round(float(lo[0] / W), 2), round(float(hi[0] / W), 2)],
                "y": [round(float(lo[1] / H), 2), round(float(hi[1] / H), 2)]}
        return stats

    def capture_stats(self, view, threshold):
        """Numbers about <view>.csv that help judge a capture (also sent to Claude)."""
        import csv
        with open(self.captures_dir / f"{view}.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        total = len(rows)
        peak = np.array([float(r["peak"]) for r in rows]) if rows else np.zeros(0)
        xy = np.array([[float(r["x"]), float(r["y"])] for r in rows]) if rows else np.zeros((0, 2))
        det = peak >= threshold
        W = float(rows[0].get("width") or 0) if rows else 0.0
        H = float(rows[0].get("height") or 0) if rows else 0.0
        stats = {"view": view, "leds_total": total, "leds_detected": int(det.sum()),
                 "detected_fraction": round(float(det.mean()), 3) if total else 0.0,
                 "threshold": threshold}
        if total:
            q = np.percentile(peak, [10, 50, 90])
            stats["peak_all_p10_p50_p90"] = [round(float(v), 1) for v in q]
        if det.any():
            dp = peak[det]
            stats["peak_detected_min_median_max"] = [round(float(dp.min()), 1),
                                                     round(float(np.median(dp)), 1),
                                                     round(float(dp.max()), 1)]
            stats["detected_weak_fraction"] = round(float((dp < threshold * 1.5).mean()), 3)
            self._spatial_stats(stats, xy[det], W, H)
        return stats

    def blink_stats(self, view):
        """Stats of the latest blink scan of `view` from captures/blink_<view>_debug.json."""
        dbg = json.loads((self.captures_dir / f"blink_{view}_debug.json").read_text())
        tr = dbg.get("tracks") or []
        W, H = dbg.get("frame_w") or 0, dbg.get("frame_h") or 0
        ok = [(t["x"], t["y"]) for t in tr if t.get("index") is not None]
        bad = [(t["x"], t["y"]) for t in tr if t.get("index") is None]
        sch = dbg.get("schedule") or {}
        total = int(dbg.get("total") or 0)
        found = int(dbg.get("found") or 0)
        stats = {"method": "blink", "view": view, "leds_total": total, "leds_decoded": found,
                 "decoded_fraction": round(found / total, 3) if total else 0.0,
                 "saved_as_capture": bool(dbg.get("saved")), "reason": dbg.get("reason"),
                 "failed_candidates": len(bad),
                 "schedule": {k: sch.get(k) for k in ("groups", "symbol_ms", "repeats", "pilot_symbols", "bits")},
                 "groups": [{k: g.get(k) for k in ("group", "candidates", "tracks", "decoded", "refine_ms")}
                            for g in dbg.get("groups") or []],
                 "decode": {k: v for k, v in (dbg.get("decode") or {}).items()
                            if isinstance(v, (int, float))},
                 "camera": (dbg.get("client") or {}).get("camera"),
                 "client": {k: v for k, v in (dbg.get("client") or {}).items()
                            if k in ("width", "height", "fps", "full_res_sampling", "fell_back", "notes")}}
        if ok:
            self._spatial_stats(stats, ok, W, H)
        return stats

    def scan_coach(self):
        """What to scan next, judged from all sides (Claude with the overlay photos; plain rules without a key)."""
        cfg = self.get_config()
        f = coach.facts(self.captures_dir, cfg["nodes"], float(cfg["threshold"]))
        photos = []
        for v in coach.VIEW_ORDER:
            p = self.captures_dir / f"{v}_overlay.png"
            img = cv2.imread(str(p)) if f["views"][v]["scanned"] and p.exists() else None
            if img is None:
                continue
            k = min(1.0, 1280.0 / max(img.shape[:2]))
            if k < 1:
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                photos.append((v, buf.tobytes()))
        key = llm.load_key(self.secrets_path)
        if not key or not photos:
            res = coach.offline(f, "" if key else "Add a Claude API key in Settings for advice based on your photos.")
        else:
            try:
                res = coach.advise(f, photos, key, cfg.get("llm_model") or llm.DEFAULT_MODEL)
            except llm.LLMError as e:
                res = coach.offline(f, f"Claude was not available: {e}")
        res["facts"] = f
        return res

    def check_capture(self, view):
        if view not in VIEWS:
            raise ApiError(400, f"view must be one of {VIEWS}")
        cap = self.captures_dir
        overlay, frame = cap / f"{view}_overlay.png", cap / f"{view}_frame.jpg"
        csvp, dbg = cap / f"{view}.csv", cap / f"blink_{view}_debug.json"
        # a blink scan newer than (or without) the csv is what the user wants checked, saved or not
        blink = dbg.exists() and (not csvp.exists() or dbg.stat().st_mtime >= csvp.stat().st_mtime - 2)
        if not blink and (not overlay.exists() or not csvp.exists()):
            raise ApiError(404, f"No capture of '{view}' yet.")
        if blink and not overlay.exists() and not frame.exists():
            raise ApiError(404, f"No capture of '{view}' yet.")
        key, model = self._llm_creds()

        def jpeg(path):
            img = cv2.imread(str(path))
            if img is None:
                raise ApiError(500, f"Could not read {path.name}.")
            h, w = img.shape[:2]
            if max(h, w) > 1024:
                k = 1024.0 / max(h, w)
                img = cv2.resize(img, (int(round(w * k)), int(round(h * k))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise ApiError(500, f"Could not encode {path.name}.")
            return buf.tobytes()
        try:
            if blink:
                stats = self.blink_stats(view)
            else:
                stats = self.capture_stats(view, float(self.get_config()["threshold"]))
        except (OSError, ValueError, KeyError) as e:
            raise ApiError(500, f"Could not read the {view} scan data: {e}")
        stats["strands"] = [{"name": n["name"], "lights": n["count"]} for n in self.get_config()["nodes"]]
        main = overlay if overlay.exists() else frame
        extra = [jpeg(frame)] if blink and frame.exists() and main is overlay else []
        try:
            if extra:
                verdict = llm.check_capture(jpeg(main), stats, key, model, extra_images=extra)
            else:
                verdict = llm.check_capture(jpeg(main), stats, key, model)
        except llm.LLMError as e:
            raise ApiError(502, str(e))
        verdict["view"], verdict["stats"] = view, stats
        return verdict


# --------------------------------------------------------------------------
# FastAPI app factory
# --------------------------------------------------------------------------
def create_app(config_path=None, captures_dir=None, coords_path=None, background=True):
    if config_path is None and not os.environ.get("TREEMAP_CONFIG"):
        with contextlib.suppress(OSError):
            datadir.migrate_defaults()
    ctl = Controller(
        config_path or os.environ.get("TREEMAP_CONFIG") or datadir.path("config.json"),
        captures_dir or os.environ.get("TREEMAP_CAPTURES") or datadir.path("captures"),
        coords_path or os.environ.get("TREEMAP_COORDS") or datadir.path("tree_coords.csv"))

    @asynccontextmanager
    async def lifespan(_app):
        if background:                 # scheduler, playlist tick, MQTT (not run by plain TestClient)
            ctl.start_background()
            ctl.start_reactions()
        yield
        ctl.shutdown()

    app = FastAPI(title="Tree mapper", lifespan=lifespan)
    app.state.ctl = ctl
    app.include_router(recordings.make_router(ctl))
    app.include_router(testset.make_router(ctl))
    try:                                   # the offline decoder is a separate module: the app runs without it
        import offline_api
        app.include_router(offline_api.make_router(ctl))
    except ImportError:
        pass
    except Exception as e:                 # half-written / broken module: warn, never block startup
        print("offline_api not loaded:", e)

    @app.exception_handler(ApiError)
    async def api_error(_req, exc):
        return JSONResponse({"detail": exc.message}, status_code=exc.status)

    @app.exception_handler(presets.PresetError)
    async def preset_error(_req, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(presets.NotFound)
    async def not_found(_req, exc):
        return JSONResponse({"detail": str(exc.args[0] if exc.args else exc)}, status_code=404)

    @app.exception_handler(ha_events.ReactionError)
    async def reaction_error(_req, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(ha_events.NotFound)
    async def reaction_not_found(_req, exc):
        return JSONResponse({"detail": f"no reaction {exc.args[0] if exc.args else ''}"}, status_code=404)

    @app.middleware("http")
    async def body_limit(request, call_next):
        lim = BODY_LIMITS.get(request.url.path)
        if lim is not None:
            try:
                n = int(request.headers.get("content-length") or 0)
            except ValueError:
                n = 0
            if n > lim:
                return JSONResponse({"detail": f"Request too large (limit {lim // 1024} KB)."},
                                    status_code=413)
        return await call_next(request)

    @app.middleware("http")
    async def no_cache(request, call_next):
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store"
        return resp

    if WEB.is_dir():
        app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/stream.mjpg")
    def stream():
        return StreamingResponse(ctl.mjpeg_frames(),
                                 media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/config")
    def get_config():
        return ctl.get_config()

    @app.post("/api/config")
    def post_config(body: dict = Body(...)):
        return ctl.save_config(body)

    @app.get("/api/status")
    def status():
        return ctl.status()

    @app.post("/api/clear_error")
    def clear_error():
        ctl.clear_error()
        return {"ok": True}

    @app.post("/api/test_nodes")
    def test_nodes(body: dict | None = Body(None)):
        return {"nodes": ctl.test_nodes((body or {}).get("nodes"))}

    @app.post("/api/scan")
    def scan():
        return {"devices": scan_wled()}

    @app.post("/api/find_camera")
    def find_camera():
        return {"cameras": ctl.find_camera()}

    @app.post("/api/preview/start")
    def preview_start():
        ctl.start_preview()
        return {"ok": True}

    @app.post("/api/stop")
    def stop():
        ctl.stop()
        return {"ok": True}

    @app.post("/api/capture/start")
    def capture_start(body: dict = Body(...)):
        ctl.start_capture(body.get("view"))
        return {"ok": True}

    @app.post("/api/refine/start")
    def refine_start():
        ctl.start_refine()
        return {"ok": True}

    @app.post("/api/solve")
    def solve(body: dict | None = Body(None)):
        body = body or {}
        thr = body.get("threshold", ctl.get_config()["threshold"])
        return ctl.solve(thr, body.get("mirror", False), body.get("solver"))

    @app.get("/api/coords")
    def coords():
        return ctl.coords_json()

    @app.post("/api/import_map")
    def import_map(body: dict = Body(...)):
        """Bring a map from another install: {coords_csv, captures: {filename: text}}."""
        text = body.get("coords_csv")
        if not isinstance(text, str) or not text.startswith("node,index,x,y,z"):
            raise ApiError(400, "coords_csv must be a tree_coords.csv file")
        caps = body.get("captures") or {}
        for name, data in caps.items():
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.(csv|json)", str(name)) or not isinstance(data, str):
                raise ApiError(400, f"bad capture file {name!r}")
        ctl.captures_dir.mkdir(parents=True, exist_ok=True)
        for name, data in caps.items():
            (ctl.captures_dir / name).write_text(data)
        tmp = ctl.coords_path.with_suffix(".tmp")
        tmp.write_text(text)
        os.replace(tmp, ctl.coords_path)
        ctl._coords_gen += 1
        solve_3d.read_coords_csv(ctl.coords_path)  # validates
        return {"ok": True, "captures": sorted(caps), "points": text.count("\n") - 1}

    @app.get("/api/backup")
    def backup():
        return ctl.make_backup()

    @app.post("/api/restore")
    def restore(body: dict = Body(...)):
        return ctl.restore_backup(body)

    @app.post("/api/flash")
    def flash(body: dict = Body(...)):
        ctl.flash(body.get("node"), body.get("index"))
        return {"ok": True, "seconds": FLASH_SECONDS}

    @app.get("/api/effects")
    def get_effects():
        return {"effects": effects.list_effects(), "params": dict(ctl.params)}

    @app.post("/api/effects/start")
    def effects_start(body: dict = Body(...)):
        ctl.play_effect(body.get("name"))
        return {"ok": True}

    @app.post("/api/effects/params")
    def effects_params(body: dict = Body(...)):
        return ctl.set_params(body)

    # ---- Claude features -----------------------------------------------------------
    @app.get("/api/llm/key")
    def llm_key_get():
        return ctl.key_status()

    @app.post("/api/llm/key")
    def llm_key_set(body: dict = Body(...)):
        return ctl.set_key(body.get("key"))

    @app.delete("/api/llm/key")
    def llm_key_delete():
        return ctl.clear_key()

    @app.post("/api/scene/generate")
    def scene_generate(body: dict = Body(...)):
        return ctl.generate_scene(body.get("prompt"), bool(body.get("refine")))

    @app.get("/api/ornaments")
    def list_ornaments():
        return ctl.list_ornaments()

    @app.post("/api/ornaments/find")
    def find_ornaments():
        return ctl.find_ornaments()

    @app.post("/api/ornaments/remove")
    def remove_ornament(body: dict = Body(...)):
        return ctl.remove_ornament(body.get("name"))

    @app.get("/api/ornaments/{view}.jpg")
    def ornaments_picture(view: str):
        p = ctl.captures_dir / f"{view}_ornaments.jpg"
        if view not in VIEWS or not p.exists():
            raise ApiError(404, "No ornament picture of this side.")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/scene/apply")
    def scene_apply(body: dict = Body(...)):
        return ctl.apply_scene(body.get("recipe"))

    @app.get("/api/scene/current")
    def scene_current():
        return ctl.current_scene()

    @app.get("/api/scenes")
    def scenes_list():
        return {"scenes": ctl.list_scenes()}

    @app.post("/api/scenes/save")
    def scenes_save(body: dict = Body(...)):
        return {"scenes": ctl.save_scene(body.get("name"))}

    @app.post("/api/scenes/load")
    def scenes_load(body: dict = Body(...)):
        return ctl.load_scene(body.get("name"))

    @app.delete("/api/scenes/{name}")
    def scenes_delete(name: str):
        return {"scenes": ctl.delete_scene(name)}

    # ---- wave 2: state / power / presets / playlists / schedules ------------------
    @app.get("/api/state")
    def get_state():
        return ctl.state()

    @app.post("/api/power")
    def power(body: dict = Body(...)):
        if not isinstance(body.get("on"), bool):
            raise ApiError(400, "on must be true or false")
        return ctl.set_power(body["on"])

    @app.post("/api/handback")
    def handback():
        return ctl.handback()

    @app.post("/api/preview_only")
    def preview_only(body: dict = Body(...)):
        return ctl.set_preview_only(bool(body.get("on")))

    @app.get("/api/frame")
    def frame():
        return ctl.tap.latest()

    @app.get("/api/presets")
    def presets_list():
        return ctl.list_presets()

    @app.post("/api/presets")
    def presets_create(body: dict = Body(...)):
        return ctl.create_preset(body)

    @app.put("/api/presets/{pid}")
    def presets_update(pid: str, body: dict = Body(...)):
        return ctl.update_preset(pid, body)

    @app.delete("/api/presets/{pid}")
    def presets_delete(pid: str):
        return ctl.delete_preset(pid)

    @app.post("/api/presets/{pid}/favorite")
    def presets_favorite(pid: str, body: dict | None = Body(None)):
        return ctl.favorite_preset(pid, bool((body or {}).get("favorite", True)))

    @app.post("/api/presets/{pid}/play")
    def presets_play(pid: str):
        return ctl.play_preset(pid)

    @app.post("/api/playlists")
    def playlists_create(body: dict = Body(...)):
        return ctl.create_playlist(body)

    @app.post("/api/playlists/stop")
    def playlists_stop():
        return ctl.stop_playlist()

    @app.put("/api/playlists/{plid}")
    def playlists_update(plid: str, body: dict = Body(...)):
        return ctl.update_playlist(plid, body)

    @app.delete("/api/playlists/{plid}")
    def playlists_delete(plid: str):
        return ctl.delete_playlist(plid)

    @app.post("/api/playlists/{plid}/play")
    def playlists_play(plid: str):
        return ctl.play_playlist(plid)

    @app.get("/api/schedules")
    def schedules_list():
        return {"schedules": ctl.sched_store.list()}

    @app.get("/api/schedules/upcoming")
    def schedules_upcoming():
        return {"events": ctl.upcoming_events()}

    @app.post("/api/schedules")
    def schedules_create(body: dict = Body(...)):
        return ctl.sched_store.create(body)

    @app.put("/api/schedules/{sid}")
    def schedules_update(sid: str, body: dict = Body(...)):
        return ctl.sched_store.update(sid, body)

    @app.delete("/api/schedules/{sid}")
    def schedules_delete(sid: str):
        ctl.sched_store.delete(sid)
        return {"ok": True}

    # ---- phone-camera mapping ----------------------------------------------------
    @app.post("/api/phonemap/start")
    def phonemap_start(body: dict = Body(...)):
        return ctl.phonemap_start(body.get("view"), testset_id=body.get("testset_id"))

    @app.post("/api/phonemap/step")
    def phonemap_step(body: dict = Body(...)):
        return ctl.phonemap_step(body.get("session_id"), body.get("n"))

    @app.post("/api/phonemap/finish")
    def phonemap_finish(body: dict = Body(...)):
        return ctl.phonemap_finish(body)

    @app.post("/api/phonemap/cancel")
    def phonemap_cancel(body: dict = Body(...)):
        return ctl.phonemap_cancel(body.get("session_id"))

    # ---- paint -------------------------------------------------------------------
    @app.post("/api/paint/brush")
    def paint_brush(body: dict = Body(...)):
        return ctl.paint_brush(body)

    @app.post("/api/paint/brush_led")
    def paint_brush_led(body: dict = Body(...)):
        return ctl.paint_brush_led(body)

    @app.post("/api/paint/fill")
    def paint_fill(body: dict = Body(...)):
        return ctl.paint_fill(body)

    @app.post("/api/paint/clear")
    def paint_clear():
        return ctl.paint_clear()

    @app.post("/api/paint/start")
    def paint_start():
        return ctl.paint_start()

    # ---- blink mapping + walk-around ---------------------------------------------
    @app.get("/api/blinkmap/time")
    def blinkmap_time():
        return blinkmap.server_time()

    @app.post("/api/blinkmap/start")
    def blinkmap_start(body: dict = Body(...)):
        return ctl.blinkmap_start(body.get("view"), body.get("groups"), body.get("symbol_ms"),
                                  testset_id=body.get("testset_id"))

    @app.post("/api/blinkmap/replay")
    def blinkmap_replay(body: dict = Body(...)):
        return ctl.blinkmap_replay(body.get("session"), body.get("group"))

    @app.post("/api/blinkmap/keep")
    def blinkmap_keep(body: dict = Body(...)):
        return ctl.blinkmap_keep(body.get("view"))

    @app.post("/api/blinkmap/finish")
    def blinkmap_finish(body: dict = Body(...)):
        return ctl.blinkmap_finish(body)

    @app.post("/api/blinkmap/cancel")
    def blinkmap_cancel():
        return ctl.blinkmap_cancel()

    @app.post("/api/walk/start")
    def walk_start():
        return ctl.walk_start()

    @app.post("/api/walk/sample")
    def walk_sample(body: dict = Body(...)):
        return ctl.walk_sample(body)

    @app.post("/api/walk/finish")
    def walk_finish():
        return ctl.walk_finish()

    @app.post("/api/walk/cancel")
    def walk_cancel():
        return ctl.walk_cancel()

    # ---- touch-up / cleanup ------------------------------------------------------
    @app.get("/api/map/touchup/suggest")
    def touchup_suggest():
        return ctl.touchup_suggest()

    @app.post("/api/map/touchup/start")
    def touchup_start(body: dict = Body(...)):
        return ctl.touchup_start(body.get("view"), body.get("only"))

    @app.post("/api/map/cleanup/apply")
    def cleanup_apply():
        return ctl.cleanup_apply()

    @app.post("/api/map/cleanup/undo")
    def cleanup_undo():
        return ctl.cleanup_undo()

    @app.post("/api/map/ai_cleanup")
    def ai_cleanup(body: dict | None = Body(None)):
        body = body or {}
        return ctl.ai_cleanup(body.get("threshold", ctl.get_config()["threshold"]), body.get("mirror", False))

    @app.post("/api/map/ai_cleanup/undo")
    def ai_cleanup_undo(body: dict | None = Body(None)):
        body = body or {}
        return ctl.ai_cleanup_undo(body.get("threshold", ctl.get_config()["threshold"]), body.get("mirror", False))

    @app.get("/api/map/ai_cleanup/{view}.jpg")
    def ai_cleanup_picture(view: str):
        p = ctl.captures_dir / f"{view}_cleanup.jpg"
        if view not in VIEWS or not p.exists():
            raise ApiError(404, "No cleanup picture of this side.")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ---- Home Assistant reactions ------------------------------------------------
    @app.get("/api/reactions")
    def reactions_list():
        return {"reactions": ctl.reaction_store.list()}

    @app.post("/api/reactions")
    def reactions_create(body: dict = Body(...)):
        return ctl.reaction_store.create(body)

    @app.get("/api/reactions/templates")
    def reactions_templates():
        return {"templates": ha_events.templates()}

    @app.get("/api/reactions/status")
    def reactions_status():
        return ctl.reactions_status()

    @app.get("/api/reactions/entities")
    def reactions_entities(domain: str = ""):
        doms = [d.strip() for d in domain.split(",") if d.strip()] or None
        try:
            return {"enabled": ctl.ha_watcher.enabled, "entities": ctl.ha_watcher.list_entities(doms)}
        except Exception as e:
            raise ApiError(502, f"Could not list Home Assistant entities: {e}")

    @app.put("/api/reactions/{rid}")
    def reactions_update(rid: str, body: dict = Body(...)):
        return ctl.reaction_store.update(rid, body)

    @app.delete("/api/reactions/{rid}")
    def reactions_delete(rid: str):
        ctl.reaction_store.delete(rid)
        return {"ok": True}

    @app.post("/api/reactions/{rid}/test")
    def reactions_test(rid: str):
        return ctl.reaction_test(rid)

    @app.post("/api/scan/coach")
    def scan_coach():
        return ctl.scan_coach()

    @app.post("/api/capture/check")
    def capture_check(body: dict = Body(...)):
        return ctl.check_capture(body.get("view"))

    return app


app = create_app()


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def lan_ips():
    ips = []
    try:   # UDP connect sends nothing; it just makes the OS pick the outbound interface
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return [ip for ip in ips if not ip.startswith("127.")]


def scan_wled(timeout=0.8):
    """Find WLED devices on this computer's /24 subnet(s) via GET /json/info."""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    hosts = []
    for ip in lan_ips():
        base = ".".join(ip.split(".")[:3])
        hosts += [f"{base}.{i}" for i in range(1, 255) if f"{base}.{i}" != ip]

    def probe(host):
        try:
            r = requests.get(f"http://{host}/json/info", timeout=timeout)
            info = r.json()
            leds = info.get("leds") or {}
            if "ver" not in info and not leds:
                return None
            return {"ip": host, "name": info.get("name", ""), "version": info.get("ver", ""),
                    "count": leds.get("count"), "rgbw": bool(leds.get("rgbw") or (leds.get("lc", 0) & 0x02)),
                    "mac": info.get("mac", "")}
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=64) as ex:
        found = [d for d in ex.map(probe, hosts) if d]
    for d in found:
        d["outputs"] = wled.get_outputs(d["ip"], timeout=1.5)
    return sorted(found, key=lambda d: tuple(int(x) for x in d["ip"].split(".")))


def apply_env_wled_ip(ctl, ip=None):
    """If config.json has no real nodes and TREEMAP_WLED_IP is set, configure one node from it."""
    ip = (ip if ip is not None else os.environ.get("TREEMAP_WLED_IP") or "").strip()
    if not ip:
        return False
    try:
        with open(ctl.config_path) as f:
            raw = json.load(f)
    except (OSError, ValueError):
        raw = {}
    nodes = raw.get("nodes") if isinstance(raw, dict) else None
    if nodes and any(str(n.get("ip")) not in PLACEHOLDER_IPS for n in nodes if isinstance(n, dict)):
        return False                                    # user already configured nodes
    count, rgbw = 300, None
    try:
        count, rgbw = wled.led_summary(wled.get_info(ip, timeout=3.0))
        count = count or 300
    except Exception as e:
        print(f"TREEMAP_WLED_IP {ip}: could not read WLED info ({e}); assuming 300 LEDs", flush=True)
    raw = dict(raw) if isinstance(raw, dict) else {}
    raw["nodes"] = [{"name": "A", "ip": ip, "count": count}]
    if rgbw is not None:
        raw["rgbw"] = rgbw
    presets.atomic_write_json(ctl.config_path, raw)
    return True


def main():
    import uvicorn
    ap = argparse.ArgumentParser(description="Tree mapper web GUI")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    datadir.migrate_defaults()
    with contextlib.suppress(Exception):
        apply_env_wled_ip(app.state.ctl)
    print("\nTree mapper GUI. Open one of these (phone must be on the same Wi-Fi):")
    print(f"  this computer:  http://localhost:{args.port}")
    for ip in lan_ips():
        print(f"  phone/LAN:      http://{ip}:{args.port}")
    print("Ctrl+C to quit.\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning",
                timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
