"""Schedules: turn the tree on/off by clock time or sunrise/sunset, plus a background checker.

Schedule = {id, name, enabled, days:[0=Mon..6=Sun], on:{type:"time"|"sunset"|"sunrise", time:"HH:MM",
offset_min}, off:{same}|None, target:{preset_id|playlist_id}, brightness (optional)}.
Sun times use the NOAA algorithm (no dependencies).
"""

import copy
import math
import threading
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from presets import NotFound, PresetError, atomic_write_json

import json

TRIGGER_TYPES = ("time", "sunset", "sunrise")
GRACE_S = 120   # an off event this recent (or an on event with no off) still fires after a restart


@dataclass(frozen=True)
class Location:
    lat: float = 41.6611
    lon: float = -91.5302
    tz: str = "America/Chicago"
    name: str = "Iowa City, IA"

    @property
    def zone(self):
        return ZoneInfo(self.tz)

    @classmethod
    def from_dict(cls, d):
        return cls(float(d["lat"]), float(d["lon"]), d.get("tz", "UTC"), d.get("name", ""))


DEFAULT_LOCATION = Location()


# --------------------------------------------------------------------------
# NOAA sun position
# --------------------------------------------------------------------------
def _sun_minutes(d, lat, lon):
    """(sunrise, sunset) as minutes after 00:00 UTC of date d (may be <0 or >1440), or None if no event."""
    jd = d.toordinal() + 1721424.5 + 0.5 - lon / 360.0        # ~ local solar noon
    jc = (jd - 2451545.0) / 36525.0
    rad, deg = math.radians, math.degrees
    l0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    c = (math.sin(rad(m)) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
         + math.sin(rad(2 * m)) * (0.019993 - 0.000101 * jc) + math.sin(rad(3 * m)) * 0.000289)
    true_long = l0 + c
    app = true_long - 0.00569 - 0.00478 * math.sin(rad(125.04 - 1934.136 * jc))
    obl = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    obl_c = obl + 0.00256 * math.cos(rad(125.04 - 1934.136 * jc))
    decl = math.asin(math.sin(rad(obl_c)) * math.sin(rad(app)))
    y = math.tan(rad(obl_c / 2)) ** 2
    eq = 4 * deg(y * math.sin(2 * rad(l0)) - 2 * e * math.sin(rad(m))
                 + 4 * e * y * math.sin(rad(m)) * math.cos(2 * rad(l0))
                 - 0.5 * y * y * math.sin(4 * rad(l0)) - 1.25 * e * e * math.sin(2 * rad(m)))
    cos_ha = (math.cos(rad(90.833)) / (math.cos(rad(lat)) * math.cos(decl))
              - math.tan(rad(lat)) * math.tan(decl))
    if not -1.0 <= cos_ha <= 1.0:
        return None
    ha = deg(math.acos(cos_ha))
    noon = 720 - 4 * lon - eq
    return noon - 4 * ha, noon + 4 * ha


def sun_times(d, loc=DEFAULT_LOCATION, kind=None):
    """Sunrise/sunset on local date d as tz-aware datetimes: (rise, set), or one if kind given.
    None for an event that doesn't happen (polar day/night)."""
    res = _sun_minutes(d, loc.lat, loc.lon)
    base = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    out = (None, None) if res is None else tuple(
        (base + timedelta(minutes=mm)).astimezone(loc.zone) for mm in res)
    return {"sunrise": out[0], "sunset": out[1]}[kind] if kind else out


def sunrise(d, loc=DEFAULT_LOCATION):
    return sun_times(d, loc, "sunrise")


def sunset(d, loc=DEFAULT_LOCATION):
    return sun_times(d, loc, "sunset")


# --------------------------------------------------------------------------
# Trigger / event math
# --------------------------------------------------------------------------
def trigger_time(trig, d, loc):
    """Aware datetime at which `trig` fires on local date d (None if the sun event doesn't occur)."""
    typ = trig["type"]
    off = timedelta(minutes=trig.get("offset_min", 0) or 0)
    if typ == "time":
        hh, mm = (int(x) for x in trig["time"].split(":"))
        return datetime(d.year, d.month, d.day, hh, mm, tzinfo=loc.zone)
    t = sun_times(d, loc, typ)
    return None if t is None else t + off


def schedule_window(s, d, loc):
    """(on_dt, off_dt|None) for the occurrence that starts on local date d; None if undefined."""
    on = trigger_time(s["on"], d, loc)
    if on is None:
        return None
    if not s.get("off"):
        return on, None
    off = trigger_time(s["off"], d, loc)
    if off is None or off <= on:
        off = trigger_time(s["off"], d + timedelta(days=1), loc)
        if off is None or off <= on:
            off = on + timedelta(hours=1)    # degenerate; keep something sane
    return on, off


def next_events(schedules, now, location=DEFAULT_LOCATION, days=8):
    """Sorted [{time, schedule_id, action}] for events in [now, now + days)."""
    loc = location
    now = now.astimezone(loc.zone) if now.tzinfo else now.replace(tzinfo=loc.zone)
    end = now + timedelta(days=days)
    out = []
    for s in schedules:
        if not s.get("enabled", True):
            continue
        for k in range(-1, days + 1):
            d = now.date() + timedelta(days=k)
            if d.weekday() not in s["days"]:
                continue
            w = schedule_window(s, d, loc)
            if not w:
                continue
            for action, t in (("on", w[0]), ("off", w[1])):
                if t is not None and now <= t < end:
                    out.append({"time": t, "schedule_id": s["id"], "action": action})
    out.sort(key=lambda e: (e["time"], e["action"] != "off"))
    return out


# --------------------------------------------------------------------------
# Validation + store
# --------------------------------------------------------------------------
def _clean_trigger(t, what, allow_none=False):
    if t is None:
        if allow_none:
            return None
        raise PresetError(f"{what} is required")
    if not isinstance(t, dict) or t.get("type") not in TRIGGER_TYPES:
        raise PresetError(f"{what}.type must be one of {TRIGGER_TYPES}")
    out = {"type": t["type"], "offset_min": 0}
    off = t.get("offset_min", 0) or 0
    if isinstance(off, bool) or not isinstance(off, (int, float)):
        raise PresetError(f"{what}.offset_min must be a number")
    out["offset_min"] = int(max(-720, min(720, round(off))))
    if t["type"] == "time":
        try:
            hh, mm = str(t.get("time")).split(":")
            hh, mm = int(hh), int(mm)
            assert 0 <= hh < 24 and 0 <= mm < 60
        except (ValueError, AssertionError):
            raise PresetError(f"{what}.time must be HH:MM")
        out["time"] = f"{hh:02d}:{mm:02d}"
    return out


def clean_schedule(raw, base=None):
    if not isinstance(raw, dict):
        raise PresetError("schedule must be an object")
    d = dict(base or {})
    d.update({k: v for k, v in raw.items()
              if k in ("name", "enabled", "days", "on", "off", "target", "brightness")})
    name = d.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PresetError("schedule needs a name")
    days = d.get("days", list(range(7)))
    if (not isinstance(days, list) or not days
            or any(isinstance(x, bool) or not isinstance(x, int) or not 0 <= x <= 6 for x in days)):
        raise PresetError("days must be a non-empty list of ints 0 (Mon) .. 6 (Sun)")
    tgt = d.get("target")
    if not isinstance(tgt, dict) or bool(tgt.get("preset_id")) == bool(tgt.get("playlist_id")):
        raise PresetError("target needs exactly one of preset_id / playlist_id")
    target = {"preset_id": str(tgt["preset_id"])} if tgt.get("preset_id") else \
             {"playlist_id": str(tgt["playlist_id"])}
    out = {"name": name.strip()[:60], "enabled": bool(d.get("enabled", True)),
           "days": sorted(set(days)), "on": _clean_trigger(d.get("on"), "on"),
           "off": _clean_trigger(d.get("off"), "off", allow_none=True), "target": target}
    b = d.get("brightness")
    if b is not None:
        if isinstance(b, bool) or not isinstance(b, (int, float)):
            raise PresetError("brightness must be a number 0..1")
        out["brightness"] = float(min(max(b, 0.0), 1.0))
    return out


class ScheduleStore:
    def __init__(self, path):
        self.path = str(path)
        self._lock = threading.RLock()
        self._items = []
        self.reload()

    def reload(self):
        """Re-read the file (also used after a restore)."""
        items = []
        try:
            with open(self.path) as f:
                data = json.load(f)
            items = [s for s in data.get("schedules", []) if isinstance(s, dict) and s.get("id")]
        except (OSError, ValueError, AttributeError):
            pass
        with self._lock:
            self._items = items

    def _save(self):
        atomic_write_json(self.path, {"schedules": self._items})

    def list(self):
        with self._lock:
            return copy.deepcopy(self._items)

    def get(self, sid):
        with self._lock:
            for s in self._items:
                if s["id"] == sid:
                    return copy.deepcopy(s)
        raise NotFound(f"no schedule {sid!r}")

    def create(self, raw):
        with self._lock:
            s = clean_schedule(raw)
            s["id"] = "s-" + uuid.uuid4().hex[:10]
            self._items.append(s)
            self._save()
            return copy.deepcopy(s)

    def update(self, sid, raw):
        with self._lock:
            for i, old in enumerate(self._items):
                if old["id"] == sid:
                    s = clean_schedule(raw, base=old)
                    s["id"] = sid
                    self._items[i] = s
                    self._save()
                    return copy.deepcopy(s)
        raise NotFound(f"no schedule {sid!r}")

    def delete(self, sid):
        with self._lock:
            n = len(self._items)
            self._items = [s for s in self._items if s["id"] != sid]
            if len(self._items) == n:
                raise NotFound(f"no schedule {sid!r}")
            self._save()


# --------------------------------------------------------------------------
# Scheduler
# --------------------------------------------------------------------------
class Scheduler:
    """Checks every `interval` s; fires on_fn(schedule) / off_fn(schedule) once per event.
    If started inside an on-window, the schedule is turned on. Use check(now) in tests."""

    def __init__(self, store, location=DEFAULT_LOCATION, on_fn=None, off_fn=None,
                 clock=None, interval=20.0):
        self.store = store
        self.location = location
        self.on_fn = on_fn or (lambda s: None)
        self.off_fn = off_fn or (lambda s: None)
        self.clock = clock or (lambda: datetime.now(self.location.zone))
        self.interval = interval
        self._fired = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.last_error = None

    def check(self, now=None):
        """Fire due events; returns [(action, schedule_id)] fired by this call."""
        loc = self.location
        now = now or self.clock()
        now = now.astimezone(loc.zone) if now.tzinfo else now.replace(tzinfo=loc.zone)
        todo = []
        with self._lock:
            for s in self.store.list():
                if not s.get("enabled", True):
                    continue
                for k in (-1, 0):                       # a window may have started yesterday
                    d = now.date() + timedelta(days=k)
                    if d.weekday() not in s["days"]:
                        continue
                    w = schedule_window(s, d, loc)
                    if not w:
                        continue
                    on, off = w
                    kon, koff = (s["id"], d.isoformat(), "on"), (s["id"], d.isoformat(), "off")
                    if off is None:
                        if on <= now and (now - on).total_seconds() < GRACE_S and kon not in self._fired:
                            self._fired.add(kon)
                            todo.append(("on", s))
                    elif on <= now < off:
                        if kon not in self._fired:
                            self._fired.add(kon)
                            todo.append(("on", s))
                    elif off <= now and (now - off).total_seconds() < GRACE_S:
                        if koff not in self._fired:
                            self._fired.add(koff)
                            self._fired.add(kon)        # never turn on after its off
                            todo.append(("off", s))
            cutoff = (now.date() - timedelta(days=3)).isoformat()
            self._fired = {key for key in self._fired if key[1] >= cutoff}
        todo.sort(key=lambda a: a[0] != "off")          # offs first so an overlapping on wins
        fired = []
        for action, s in todo:
            try:
                (self.on_fn if action == "on" else self.off_fn)(s)
            except Exception as e:                      # a bad callback must not kill the thread
                self.last_error = f"{action} {s['id']}: {e}"
            fired.append((action, s["id"]))
        return fired

    def upcoming(self, now=None, days=8):
        return next_events(self.store.list(), now or self.clock(), self.location, days)

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.check()
            except Exception as e:
                self.last_error = str(e)
            self._stop.wait(self.interval)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="scheduler", daemon=True)
        self._thread.start()

    def stop(self, timeout=5.0):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
            self._thread = None
