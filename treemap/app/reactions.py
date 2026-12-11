"""ReactionRunner: plays a reaction on the tree briefly, then restores what it was doing.

controller_api (adapter implemented by app.py):
    snapshot() -> opaque       capture what the tree is doing (power, current preset/effect, params)
    play_preset(preset_id)     start a preset (powering on if needed)
    play_effect(name, params)  start an effect by name; params dict may be None
    flash(rgb, seconds)        show a solid color (pulse=True kwarg optional); runner does the timing
    restore(snapshot)          put things back exactly as snapshot() saw them
    is_on() -> bool

Semantics: one worker thread. A trigger opens a "session" (original snapshot taken once). Every
active reaction has a deadline (timed) or is held until release() (while). The newest active
reaction is the one playing; when it ends the previous still-active one is replayed; when none
remain the ORIGINAL snapshot is restored.
"""
import logging
import threading
import time

log = logging.getLogger("reactions")

_INF = float("inf")


class ReactionRunner:
    def __init__(self, api, clock=time.monotonic):
        self.api = api
        self.clock = clock
        self._cond = threading.Condition()
        self._pending = {}          # key -> (reaction, force)   (coalesced)
        self._releases = []         # keys to release
        self._active = {}           # key -> {"reaction", "until", "seq"}
        self._snapshot = None
        self._in_session = False
        self._playing = None        # key currently shown
        self._last_fired = {}       # reaction id -> clock time
        self._seq = 0
        self._stop = False
        self._thread = None
        self.last_error = None

    # ---- public ----
    @staticmethod
    def _key(reaction, state=None):
        eid = (state or {}).get("entity_id") if isinstance(state, dict) else None
        return (reaction["id"], eid if reaction.get("hold") == "while" else None)

    def start(self):
        with self._cond:
            if self._thread and self._thread.is_alive():
                return
            self._stop = False
            self._thread = threading.Thread(target=self._run, name="reactions", daemon=True)
            self._thread.start()

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=3)

    def trigger(self, reaction, state=None, force=False):
        """Queue a reaction. Cooldown / only_when_on / enabled are checked here (unless force).
        Returns True if queued."""
        with self._cond:
            if not force:
                if not reaction.get("enabled", True):
                    return False
                now = self.clock()
                last = self._last_fired.get(reaction["id"])
                key = self._key(reaction, state)
                if key not in self._active and last is not None and now - last < float(reaction.get("cooldown_s", 0)):
                    return False
                if reaction.get("only_when_on", True) and not self._in_session and not self._pending:
                    try:
                        if not self.api.is_on():
                            return False
                    except Exception:
                        return False
            key = self._key(reaction, state)
            self._pending[key] = (reaction, force)
            self._last_fired[reaction["id"]] = self.clock()
            self._cond.notify_all()
        self.start()
        return True

    def test_fire(self, reaction):
        r = dict(reaction)
        if r.get("hold") == "while":     # a test of a held reaction runs as a short timed one
            r["hold"] = "timed"
            r["action"] = dict(r["action"], seconds=float(r["action"].get("seconds") or 0) or 5)
        return self.trigger(r, None, force=True)

    def release(self, reaction, state=None):
        with self._cond:
            self._releases.append(self._key(reaction, state))
            self._pending.pop(self._key(reaction, state), None)
            self._cond.notify_all()

    def status(self):
        with self._cond:
            return {"active": [{"reaction_id": k[0], "entity_id": k[1], "held": v["until"] == _INF}
                               for k, v in self._active.items()],
                    "queued": len(self._pending), "last_error": self.last_error}

    def idle(self):
        with self._cond:
            return not self._active and not self._pending and not self._in_session

    # ---- worker ----
    def _run(self):
        while True:
            with self._cond:
                while not self._stop and not self._work_ready():
                    self._cond.wait(self._next_timeout())
                if self._stop:
                    break
                pending, self._pending = self._pending, {}
                releases, self._releases = self._releases, []
                for k in releases:
                    self._active.pop(k, None)
                now = self.clock()
                for k in [k for k, v in self._active.items() if v["until"] <= now]:
                    del self._active[k]
                want_snapshot = bool(pending) and not self._in_session
            try:
                self._apply(pending, want_snapshot)
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                log.exception("reaction failed")
                self._recover()
        # shutdown: put things back
        with self._cond:
            snap, was = self._snapshot, self._in_session
            self._active.clear(); self._pending.clear()
            self._snapshot, self._in_session, self._playing = None, False, None
        if was:
            self._safe_restore(snap)

    def _work_ready(self):
        if self._pending or self._releases:
            return True
        now = self.clock()
        return any(v["until"] <= now for v in self._active.values()) or (
            self._in_session and not self._active)

    def _next_timeout(self):
        ds = [v["until"] for v in self._active.values() if v["until"] != _INF]
        return max(0.0, min(ds) - self.clock()) if ds else None

    def _apply(self, pending, want_snapshot):
        if want_snapshot:
            self._snapshot = self.api.snapshot()
            self._in_session = True
        newest = None
        for key, (reaction, _force) in pending.items():
            act = reaction["action"]
            secs = float(act.get("seconds") or 0)
            held = reaction.get("hold") == "while"
            with self._cond:
                self._seq += 1
                cur = self._active.get(key)
                until = _INF if held else self.clock() + secs
                if cur and not held:
                    until = max(until, cur["until"])   # re-trigger extends
                self._active[key] = {"reaction": reaction, "until": until, "seq": self._seq}
            newest = key
        with self._cond:
            if not self._active:
                done = self._in_session
                snap = self._snapshot
                self._snapshot, self._in_session, self._playing = None, False, None
                top = None
            else:
                done = False
                top = newest if newest in self._active else max(self._active, key=lambda k: self._active[k]["seq"])
                if newest is None and top == self._playing:
                    return          # nothing changed on screen (e.g. an older one expired)
                reaction = self._active[top]["reaction"]
                secs_left = self._active[top]["until"] - self.clock()
        if top is None:
            if done:
                self.api.restore(snap)
            return
        self._play(reaction, secs_left)
        self._playing = top

    def _play(self, reaction, secs_left):
        a = reaction["action"]
        if a["type"] == "preset":
            self.api.play_preset(a["preset_id"])
        elif a["type"] == "effect":
            self.api.play_effect(a["effect"], a.get("params"))
        else:
            secs = 0.0 if secs_left == _INF else max(0.0, secs_left)
            if a.get("pulse"):
                try:
                    self.api.flash(a.get("color", [255, 255, 255]), secs, pulse=True)
                    return
                except TypeError:
                    pass
            self.api.flash(a.get("color", [255, 255, 255]), secs)

    def _safe_restore(self, snap):
        try:
            self.api.restore(snap)
        except Exception as e:
            self.last_error = f"restore: {type(e).__name__}: {e}"
            log.exception("restore failed")

    def _recover(self):
        with self._cond:
            snap, was = self._snapshot, self._in_session
            self._active.clear()
            self._snapshot, self._in_session, self._playing = None, False, None
        if was:
            self._safe_restore(snap)
