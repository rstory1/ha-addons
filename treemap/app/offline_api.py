"""HTTP API of the offline decoder: routes under /api/offline.

    POST /api/offline/{rec_id}/run          start decoding (one at a time, background thread)
    GET  /api/offline/{rec_id}/status       {state: idle|running|done|error, progress 0..1, found, total, error, stats, ...}
    GET  /api/offline/{rec_id}/overlay.png  live vs offline comparison (green both, blue offline only, red live only, orange disagree)
    GET  /api/offline/{rec_id}/result       full result_offline.json
    POST /api/offline/{rec_id}/apply        write captures/<view>.csv (previous CSV is kept as <view>.bak-<ts>.csv)
app.py: `app.include_router(offline_api.make_router(ctl))`.
"""
import json
import os
import re
import threading
import time
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse

import offline_decode
import videodecode

_ID_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,80}")


def _recordings_root():
    try:                                                    # lazy: recordings.py may not exist
        import recordings
        return Path(recordings.media_root())
    except Exception:
        pass
    env = os.environ.get("TREEMAP_MEDIA")
    if env:
        return Path(env)
    import datadir
    return datadir.DATA_DIR / "recordings"


def _rec_dir(rec_id):
    if not isinstance(rec_id, str) or not _ID_RE.fullmatch(rec_id):
        raise HTTPException(404, "No such recording.")
    root = _recordings_root().resolve()
    d = (root / rec_id).resolve()
    if d.parent != root or not d.is_dir():
        raise HTTPException(404, "No such recording.")
    return d


def make_router(ctl):
    router = APIRouter(prefix="/api/offline")
    lock = threading.Lock()
    state = {}                      # rec_id -> status dict
    running = {"id": None, "stop": None}

    def capture_dir():
        return Path(getattr(ctl, "captures_dir", "captures"))

    def coords_path():
        p = getattr(ctl, "coords_path", None)
        return Path(p) if p else None

    def public(rec_id):
        s = dict(state.get(rec_id) or {"state": "idle", "progress": 0.0})
        s.update(rec_id=rec_id)
        s.setdefault("found", None)
        s.setdefault("total", None)
        s.setdefault("error", None)
        s["status"] = s["state"]
        s["pct"] = s["progress"]
        return s

    def from_disk(rec_id, d):
        """A finished result left by an earlier run (server restart)."""
        p = d / "result_offline.json"
        if p.is_file():
            try:
                r = json.loads(p.read_text())
                return {"state": "done", "progress": 1.0, "found": r.get("found"), "total": r.get("total"),
                        "error": None, "stats": r.get("stats"), "finished": r.get("created")}
            except (OSError, ValueError):
                pass
        return None

    def worker(rec_id, d, opts):
        st = state[rec_id]

        def prog(stage, frac, msg=""):
            w = {"read": (0.0, 0.1), "stabilize": (0.1, 0.4), "align": (0.4, 0.42), "decode": (0.42, 0.97),
                 "done": (1.0, 1.0)}.get(stage, (0.0, 1.0))
            st["progress"] = round(w[0] + (w[1] - w[0]) * frac, 4)
            st["stage"], st["message"] = stage, msg

        try:
            if opts.get("decoder") == "old":
                res = offline_decode.decode_recording(
                    d, coords_path=coords_path(), progress=prog, stop=lambda: running["stop"].is_set(),
                    work_long=int(opts.get("work_long") or offline_decode.WORK_LONG))
            else:
                res = videodecode.decode(d, progress=lambda f, m="": st.update(progress=round(f, 4), message=m),
                                         stop=lambda: running["stop"].is_set())
                videodecode.save(res, d)
            st.update(state="done", progress=1.0, found=res["found"], total=res["total"], stats=res["stats"],
                      error=None, finished=time.time())
        except offline_decode.Cancelled:
            st.update(state="error", error="cancelled")
        except Exception as e:
            st.update(state="error", error=f"{type(e).__name__}: {e}")
        finally:
            with lock:
                running["id"] = None

    @router.post("/{rec_id}/run")
    def run(rec_id: str, body: dict = Body(default=None)):
        d = _rec_dir(rec_id)
        with lock:
            if running["id"] is not None:
                raise HTTPException(409, "Offline decoding is already running" +
                                    ("" if running["id"] == rec_id else f" ({running['id']})") + ".")
            if not (d / "meta.json").is_file():
                raise HTTPException(400, "Recording has no meta.json.")
            running["id"] = rec_id
            running["stop"] = threading.Event()
            state[rec_id] = {"state": "running", "progress": 0.0, "found": None, "total": None, "error": None,
                             "started": time.time(), "stage": "read", "message": ""}
            threading.Thread(target=worker, args=(rec_id, d, body or {}), daemon=True).start()
        return public(rec_id)

    @router.get("/{rec_id}/status")
    def status(rec_id: str):
        d = _rec_dir(rec_id)
        if rec_id not in state:
            disk = from_disk(rec_id, d)
            if disk:
                state[rec_id] = disk
        return public(rec_id)

    @router.get("/{rec_id}/overlay.png")
    def overlay(rec_id: str):
        d = _rec_dir(rec_id)
        p = d / "overlay_offline.png"
        if not p.is_file():
            raise HTTPException(404, "No offline overlay yet.")
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})

    @router.get("/{rec_id}/result")
    def result(rec_id: str):
        d = _rec_dir(rec_id)
        p = d / "result_offline.json"
        if not p.is_file():
            raise HTTPException(404, "No offline result yet.")
        return json.loads(p.read_text())

    @router.post("/{rec_id}/apply")
    def apply(rec_id: str, body: dict = Body(default=None)):
        d = _rec_dir(rec_id)
        if running["id"] is not None:
            raise HTTPException(409, "Offline decoding is running.")
        p = d / "result_offline.json"
        if not p.is_file():
            raise HTTPException(400, "Run the offline decode first.")
        res = json.loads(p.read_text())
        body = body or {}
        out = offline_decode.write_captures(res, capture_dir(), view=body.get("view") or res.get("view"),
                                            backup=True, force=bool(body.get("force")))
        if not out["saved"]:
            raise HTTPException(409, out["reason"])
        if (res.get("stats") or {}).get("decoder") == "video":
            view = body.get("view") or res.get("view")
            videodecode.write_side_files(res, d, capture_dir(), view)
        if hasattr(ctl, "notify"):
            ctl.notify()
        return {"ok": True, "found": out["found"], "total": out["total"], "csv": out["csv"], "backup": out["backup"]}

    return router
