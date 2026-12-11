"""Home Assistant state-change watcher + reaction store for the tree.

    store = ReactionStore(path)
    w = HAEventWatcher(store, on_trigger, on_release=None)
    w.start()

A reaction fires when `entity_id` (exact, or a glob like "binary_sensor.*") changes to
`to_state` (comma-separated alternatives allowed; empty = any change), optionally from
`from_state`, optionally comparing an `attribute` instead of the state.
hold == "timed" (default): action lasts action.seconds.  hold == "while": on_release(reaction,
new_state) fires when the state leaves to_state (the watcher also re-syncs on every
(re)connect via REST so a held state survives restarts / reconnects).
"""
import copy
import fnmatch
import json
import logging
import os
import tempfile
import threading
import time
import uuid

log = logging.getLogger("ha_events")

WS_URL = "ws://supervisor/core/websocket"
API_URL = "http://supervisor/core/api"
ACTION_TYPES = ("flash", "preset", "effect")
HOLDS = ("timed", "while")


class ReactionError(ValueError):
    """Bad input (400-ish)."""


class NotFound(KeyError):
    """Unknown id (404-ish)."""


# --------------------------------------------------------------------------
# Reactions
# --------------------------------------------------------------------------
def _color(v):
    if isinstance(v, str):
        h = v.lstrip("#")
        if len(h) == 6:
            try:
                return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
            except ValueError:
                pass
    elif isinstance(v, (list, tuple)) and len(v) == 3:
        try:
            return [max(0, min(255, int(x))) for x in v]
        except (TypeError, ValueError):
            pass
    raise ReactionError("action.color must be [r,g,b] or '#rrggbb'")


def normalize(raw, existing=None):
    """Validate + fill defaults. Raises ReactionError."""
    if not isinstance(raw, dict):
        raise ReactionError("reaction must be an object")
    r = dict(existing or {})
    r.update({k: v for k, v in raw.items() if k != "id"})
    out = {"id": (existing or {}).get("id") or raw.get("id") or uuid.uuid4().hex[:10]}
    out["name"] = str(r.get("name") or "Reaction").strip()[:80] or "Reaction"
    out["enabled"] = bool(r.get("enabled", True))
    ent = str(r.get("entity_id") or "").strip()
    if not ent or "." not in ent:
        raise ReactionError("entity_id is required (e.g. binary_sensor.front_door or binary_sensor.*)")
    out["entity_id"] = ent
    for k in ("to_state", "from_state", "attribute"):
        v = r.get(k)
        out[k] = "" if v is None else str(v).strip()
    hold = r.get("hold") or "timed"
    if hold not in HOLDS:
        raise ReactionError(f"hold must be one of {HOLDS}")
    out["hold"] = hold
    if hold == "while" and not out["to_state"]:
        raise ReactionError("a 'while' reaction needs to_state")
    a = r.get("action")
    if not isinstance(a, dict) or a.get("type") not in ACTION_TYPES:
        raise ReactionError(f"action.type must be one of {ACTION_TYPES}")
    act = {"type": a["type"]}
    if a["type"] == "preset":
        if not a.get("preset_id"):
            raise ReactionError("action.preset_id required")
        act["preset_id"] = str(a["preset_id"])
    elif a["type"] == "effect":
        if not a.get("effect"):
            raise ReactionError("action.effect required")
        act["effect"] = str(a["effect"])
        if isinstance(a.get("params"), dict):
            act["params"] = a["params"]
    else:
        act["color"] = _color(a.get("color", [255, 255, 255]))
        act["pulse"] = bool(a.get("pulse", False))
    try:
        act["seconds"] = max(0.0, min(3600.0, float(a.get("seconds", 3))))
        out["cooldown_s"] = max(0.0, min(86400.0, float(r.get("cooldown_s", 10))))
    except (TypeError, ValueError):
        raise ReactionError("seconds / cooldown_s must be numbers")
    out["action"] = act
    out["only_when_on"] = bool(r.get("only_when_on", True))
    return out


class ReactionStore:
    """JSON file of reactions; atomic writes."""

    def __init__(self, path):
        self.path = str(path)
        self._lock = threading.RLock()
        self._items = []
        self._load()

    def _load(self):
        try:
            with open(self.path) as f:
                data = json.load(f)
            self._items = [i for i in data.get("reactions", []) if isinstance(i, dict) and i.get("id")]
        except FileNotFoundError:
            self._items = []
        except (OSError, ValueError) as e:
            log.warning("reactions file unreadable (%s); starting empty", e)
            self._items = []

    def _save(self):
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".reactions-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump({"reactions": self._items}, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def list(self):
        with self._lock:
            return copy.deepcopy(self._items)

    def get(self, rid):
        with self._lock:
            for i in self._items:
                if i["id"] == rid:
                    return copy.deepcopy(i)
        raise NotFound(rid)

    def create(self, raw):
        with self._lock:
            r = normalize(dict(raw, id=None))
            self._items.append(r)
            self._save()
            return copy.deepcopy(r)

    def update(self, rid, raw):
        with self._lock:
            for n, i in enumerate(self._items):
                if i["id"] == rid:
                    self._items[n] = normalize(raw, existing=i)
                    self._save()
                    return copy.deepcopy(self._items[n])
        raise NotFound(rid)

    def delete(self, rid):
        with self._lock:
            n = len(self._items)
            self._items = [i for i in self._items if i["id"] != rid]
            if len(self._items) == n:
                raise NotFound(rid)
            self._save()


def templates():
    """Starter reactions for the UI. entity_id is left blank where the user must pick
    (entity_domain says which domain to list)."""
    return [
        {"template_id": "doorbell", "name": "Doorbell / motion flash", "entity_domain": "binary_sensor",
         "description": "Flash white for 3 s when a binary sensor turns on.",
         "reaction": {"name": "Doorbell / motion flash", "entity_id": "", "to_state": "on",
                      "hold": "timed", "cooldown_s": 10, "only_when_on": True,
                      "action": {"type": "flash", "color": [255, 255, 255], "seconds": 3}}},
        {"template_id": "real_snow", "name": "Real snow outside", "entity_domain": "weather",
         "description": "Play Snowfall while the weather entity says snowy; then go back.",
         "reaction": {"name": "Real snow outside", "entity_id": "", "to_state": "snowy,snowy-rainy",
                      "hold": "while", "cooldown_s": 0, "only_when_on": True,
                      "action": {"type": "preset", "preset_id": "snowfall", "seconds": 0}}},
        {"template_id": "package_alert", "name": "Package / door alert", "entity_domain": "binary_sensor",
         "description": "Pulse amber for 8 s when any binary sensor you pick turns on.",
         "reaction": {"name": "Package / door alert", "entity_id": "binary_sensor.*", "to_state": "on",
                      "hold": "timed", "cooldown_s": 30, "only_when_on": True,
                      "action": {"type": "flash", "color": [255, 160, 0], "seconds": 8, "pulse": True}}},
    ]


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------
def _val(st, attribute):
    if st is None:
        return None
    if attribute:
        v = (st.get("attributes") or {}).get(attribute)
        return None if v is None else str(v)
    v = st.get("state")
    return None if v is None else str(v)


def _in(value, spec):
    """value matches comma-separated spec ('' = anything)."""
    if not spec:
        return True
    return value in [s.strip() for s in spec.split(",")]


def entity_matches(reaction, entity_id):
    pat = reaction["entity_id"]
    return entity_id == pat or ("*" in pat and fnmatch.fnmatchcase(entity_id, pat))


def classify(reaction, old, new):
    """-> 'enter' | 'leave' | None for a state_changed old/new pair."""
    if not reaction.get("enabled", True) or new is None:
        return None
    attr = reaction.get("attribute") or ""
    ov, nv = _val(old, attr), _val(new, attr)
    if ov == nv:
        return None  # attribute-only churn when watching state (or vice versa)
    to = reaction.get("to_state") or ""
    now_in = nv is not None and _in(nv, to)
    was_in = ov is not None and _in(ov, to) if to else False
    if reaction.get("hold") == "while":
        if now_in and not was_in:
            return "enter"
        if was_in and not now_in:
            return "leave"
        return None
    if now_in and (not reaction.get("from_state") or (ov is not None and _in(ov, reaction["from_state"]))):
        return "enter"
    return None


# --------------------------------------------------------------------------
# Watcher
# --------------------------------------------------------------------------
class HAEventWatcher:
    def __init__(self, store, on_trigger, on_release=None, token=None, ws_url=WS_URL,
                 api_url=API_URL, connect_fn=None, http_get=None,
                 backoff=(1, 2, 5, 10, 30, 60)):
        self.store = store
        self.on_trigger = on_trigger
        self.on_release = on_release
        self.token = token if token is not None else os.environ.get("SUPERVISOR_TOKEN")
        self.ws_url, self.api_url = ws_url, api_url
        self._connect = connect_fn or self._default_connect
        self._http_get = http_get or self._default_http_get
        self.backoff = backoff
        self._lock = threading.Lock()
        self._connected = False
        self._last_error = None
        self._last_event = None
        self._stop = threading.Event()
        self._thread = None
        self._ws = None
        self._active = set()          # (reaction id, entity_id) currently "held" by a while reaction

    @property
    def enabled(self):
        return bool(self.token)

    # ---- lifecycle ----
    def start(self):
        if not self.enabled:
            self._last_error = "SUPERVISOR_TOKEN not set (reactions disabled)"
            return False
        if self._thread and self._thread.is_alive():
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="ha-events", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=3)

    def status(self):
        with self._lock:
            return {"enabled": self.enabled, "connected": self._connected,
                    "last_error": self._last_error, "last_event": self._last_event}

    # ---- transport ----
    def _default_connect(self):
        import websocket  # websocket-client
        return websocket.create_connection(self.ws_url, timeout=30)

    def _default_http_get(self, path):
        import requests
        r = requests.get(self.api_url + path, headers={"Authorization": f"Bearer {self.token}"}, timeout=10)
        r.raise_for_status()
        return r.json()

    def list_entities(self, domain_filter=None):
        """[{id, friendly_name, state}] sorted by id. domain_filter: 'weather' or a list."""
        if not self.enabled:
            return []
        doms = None
        if domain_filter:
            doms = {domain_filter} if isinstance(domain_filter, str) else set(domain_filter)
        out = []
        for s in self._http_get("/states") or []:
            eid = s.get("entity_id", "")
            if doms and eid.split(".")[0] not in doms:
                continue
            out.append({"id": eid, "friendly_name": (s.get("attributes") or {}).get("friendly_name") or eid,
                        "state": s.get("state")})
        return sorted(out, key=lambda e: e["id"])

    # ---- loop ----
    def _set(self, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(self, "_" + k, v)

    def _run(self):
        attempt = 0
        while not self._stop.is_set():
            try:
                self._session()
                attempt = 0
            except Exception as e:  # never crash the app
                self._set(last_error=f"{type(e).__name__}: {e}")
                log.warning("ha websocket: %s", e)
            self._set(connected=False)
            self._ws = None
            if self._stop.wait(self.backoff[min(attempt, len(self.backoff) - 1)]):
                break
            attempt += 1

    def _recv(self, ws):
        msg = ws.recv()
        if msg is None or msg == "":
            raise ConnectionError("websocket closed")
        return json.loads(msg)

    def _session(self):
        ws = self._connect()
        self._ws = ws
        try:
            m = self._recv(ws)
            if m.get("type") != "auth_required":
                raise ConnectionError(f"unexpected greeting: {m.get('type')}")
            ws.send(json.dumps({"type": "auth", "access_token": self.token}))
            m = self._recv(ws)
            if m.get("type") != "auth_ok":
                raise PermissionError(f"auth failed: {m.get('message') or m.get('type')}")
            ws.send(json.dumps({"id": 1, "type": "subscribe_events", "event_type": "state_changed"}))
            m = self._recv(ws)
            if m.get("type") != "result" or not m.get("success", False):
                raise ConnectionError(f"subscribe failed: {m}")
            self._set(connected=True, last_error=None)
            self._resync()
            while not self._stop.is_set():
                m = self._recv(ws)
                if m.get("type") == "event":
                    self._handle_event(m.get("event") or {})
        finally:
            try:
                ws.close()
            except Exception:
                pass

    # ---- dispatch ----
    def _handle_event(self, ev):
        if ev.get("event_type") != "state_changed":
            return
        d = ev.get("data") or {}
        eid, old, new = d.get("entity_id"), d.get("old_state"), d.get("new_state")
        if not eid:
            return
        self._set(last_event={"entity_id": eid, "state": (new or {}).get("state"), "time": time.time()})
        self._dispatch(eid, old, new)

    def _dispatch(self, eid, old, new):
        try:
            reactions = self.store.list()
        except Exception:
            return
        for r in reactions:
            if not entity_matches(r, eid):
                continue
            key = (r["id"], eid)
            try:
                kind = classify(r, old, new)
                if kind == "enter":
                    if r.get("hold") == "while":
                        self._active.add(key)
                    self.on_trigger(r, new)
                elif kind == "leave":
                    self._active.discard(key)
                    if self.on_release:
                        self.on_release(r, new)
                elif r.get("hold") == "while" and new is None and key in self._active:
                    self._active.discard(key)  # entity removed while held
                    if self.on_release:
                        self.on_release(r, new)
            except Exception:
                log.exception("reaction %s callback failed", r.get("id"))

    def _resync(self):
        """After (re)connect: align held 'while' reactions with current states."""
        try:
            whiles = [r for r in self.store.list() if r.get("enabled", True) and r.get("hold") == "while"]
            if not whiles and not self._active:
                return
            states = {s["entity_id"]: s for s in (self._http_get("/states") or [])}
        except Exception as e:
            log.warning("resync failed: %s", e)
            return
        seen = set()
        for r in whiles:
            attr = r.get("attribute") or ""
            for eid, st in states.items():
                if not entity_matches(r, eid):
                    continue
                key = (r["id"], eid)
                inside = _val(st, attr) is not None and _in(_val(st, attr), r["to_state"])
                try:
                    if inside:
                        seen.add(key)
                        if key not in self._active:
                            self._active.add(key)
                            self.on_trigger(r, st)
                except Exception:
                    log.exception("resync trigger failed")
        for key in list(self._active - seen):
            self._active.discard(key)
            r = next((x for x in self.store.list() if x["id"] == key[0]), None)
            if r and self.on_release:
                try:
                    self.on_release(r, states.get(key[1]))
                except Exception:
                    log.exception("resync release failed")
