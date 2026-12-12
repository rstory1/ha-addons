"""Scan recordings: the phone uploads its video in chunks, the server stores it next to the
server-side blink send log (blinkmap.BlinkPlayer.send_log) so a scan can be decoded again offline.

Storage root: $TREEMAP_MEDIA, else /media/treemap/recordings when /media exists (the HA media
folder, `map: media:rw`), else DATA_DIR/recordings.  Recordings are never part of the app backup
(app.Controller._backup_paths is an allow-list that does not include them).

    <root>/<rec_id>/video.<mp4|mov|webm>, meta.json, server_log.json,
                    result_live.json, result_offline.json   (the last two written by other modules)

rec_id = YYYYMMDD-HHMMSS-<view>-<4 hex>.

Mount in app.create_app:  import recordings; app.include_router(recordings.make_router(ctl))
"""
import contextlib
import json
import os
import re
import secrets
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

import blinkmap
import datadir

CHUNK_BYTES = 4 * 1024 * 1024
MAX_CHUNK = 8 * 1024 * 1024
MAX_TOTAL = 600 * 1000 * 1000
KEEP_UNPINNED = 20
STALE_PARTIAL_S = 24 * 3600
MAX_META_BYTES = 1024 * 1024

REC_ID_RE = re.compile(r"\d{8}-\d{6}-[a-z0-9_]{1,20}-[0-9a-f]{4}")
MIME_EXT = (("mp4", "mp4"), ("quicktime", "mov"), ("mov", "mov"), ("webm", "webm"))
EXT_MIME = {"mp4": "video/mp4", "mov": "video/quicktime", "webm": "video/webm"}
PROTECTED_KEYS = ("rec_id", "ext", "created", "done", "view")

_LOCK = threading.RLock()


def media_root():
    """Recordings root (created on demand)."""
    env = os.environ.get("TREEMAP_MEDIA")
    if env:
        roots = [Path(env)]
    else:
        roots = ([Path("/media/treemap/recordings")] if Path("/media").is_dir() else [])
        roots.append(datadir.DATA_DIR / "recordings")
    for r in roots:
        try:
            r.mkdir(parents=True, exist_ok=True)
            return r
        except OSError:
            continue
    raise HTTPException(500, "No writable recordings folder.")


def rec_dir(rec_id):
    """Folder of a recording; 404 for a malformed id (path-traversal safe) or a missing folder."""
    if not isinstance(rec_id, str) or not REC_ID_RE.fullmatch(rec_id):
        raise HTTPException(404, "No such recording.")
    root = media_root().resolve()
    d = (root / rec_id).resolve()
    if d.parent != root or not d.is_dir():
        raise HTTPException(404, "No such recording.")
    return d


def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), "utf-8")
    os.replace(tmp, path)


def _meta(d):
    m = _read_json(d / "meta.json", None)
    return m if isinstance(m, dict) else {}


def video_path(d):
    """Path of the video file of recording folder d (may not exist yet)."""
    ext = _meta(d).get("ext", "mp4")
    return d / f"video.{ext if ext in EXT_MIME else 'mp4'}"


def _received(d):
    with contextlib.suppress(OSError):
        return video_path(d).stat().st_size
    return 0


def _is_pinned(m):
    return bool(m.get("pinned")) or bool(m.get("testset_id"))


def _found(path):
    """Number of IDs a result file found (None when there is no result / no count in it)."""
    r = _read_json(path, None)
    if r is None:
        return None
    if isinstance(r, dict):
        f = r.get("found")
        if isinstance(f, bool):
            return None
        if isinstance(f, (int, float)):
            return int(f)
        if isinstance(f, (list, dict)):
            return len(f)
        rows = r.get("rows")
        if isinstance(rows, list):
            return len(rows)
    return None


def _summary(d):
    m = _meta(d)
    return {"rec_id": d.name, "view": m.get("view"), "mode": m.get("mode"), "bytes": _received(d),
            "created": m.get("created"), "done": bool(m.get("done")), "pinned": _is_pinned(m),
            "testset_id": m.get("testset_id"),
            "live_found": _found(d / "result_live.json"), "offline_found": _found(d / "result_offline.json")}


def _all_dirs():
    root = media_root()
    out = []
    with contextlib.suppress(OSError):
        for p in root.iterdir():
            if p.is_dir() and REC_ID_RE.fullmatch(p.name):
                out.append(p)
    return sorted(out, key=lambda p: p.name, reverse=True)      # rec_id starts with the timestamp


def enforce_retention(keep=KEEP_UNPINNED):
    """Keep the newest `keep` finished unpinned recordings; pinned ones never go.  Stale partial uploads too."""
    with _LOCK:
        unpinned = []
        for d in _all_dirs():
            m = _meta(d)
            if _is_pinned(m):
                continue
            if m.get("done"):
                unpinned.append(d)
            else:
                with contextlib.suppress(OSError):
                    if time.time() - d.stat().st_mtime > STALE_PARTIAL_S:
                        shutil.rmtree(d, ignore_errors=True)
        for d in unpinned[keep:]:
            shutil.rmtree(d, ignore_errors=True)


def _safe_view(v):
    v = re.sub(r"[^a-z0-9_]", "", str(v or "").lower())[:20]
    return v or "view"


def _ext_for(mime):
    m = str(mime or "").lower()
    for key, ext in MIME_EXT:
        if key in m:
            return ext
    return None


def _parse_range(header, size):
    """-> (start, end) inclusive, None for no/ignored range; raises ValueError when unsatisfiable."""
    if not header:
        return None
    mt = re.fullmatch(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*", header)
    if not mt:
        return None                                  # multi-range or junk: serve the whole file
    a, b = mt.groups()
    if a == "" and b == "":
        return None
    if a == "":                                       # suffix range
        n = int(b)
        if n == 0:
            raise ValueError
        return max(0, size - n), size - 1
    start = int(a)
    end = int(b) if b else size - 1
    if start >= size or end < start:
        raise ValueError
    return start, min(end, size - 1)


def make_router(ctl=None):
    r = APIRouter(prefix="/api/recordings", tags=["recordings"])

    @r.post("/start")
    def start(body: dict = Body(...)):
        ext = _ext_for(body.get("mime"))
        if ext is None:
            raise HTTPException(400, "Unsupported video type (need mp4, mov or webm).")
        view = _safe_view(body.get("view"))
        sid = body.get("session_id")
        now = datetime.now().astimezone()
        with _LOCK:
            root = media_root()
            for _ in range(20):
                rec_id = f"{now:%Y%m%d-%H%M%S}-{view}-{secrets.token_hex(2)}"
                try:
                    (root / rec_id).mkdir()
                    break
                except FileExistsError:
                    continue
            else:
                raise HTTPException(500, "Could not allocate a recording id.")
            d = root / rec_id
            meta = {"rec_id": rec_id, "view": view, "mode": str(body.get("mode") or "")[:40],
                    "session_id": str(sid)[:64] if sid else None, "mime": str(body.get("mime"))[:100],
                    "ext": ext, "created": now.isoformat(timespec="seconds"), "done": False}
            _write_json(d / "meta.json", meta)
            (d / f"video.{ext}").write_bytes(b"")
        return {"rec_id": rec_id, "chunk_bytes": CHUNK_BYTES}

    @r.put("/{rec_id}/chunk")
    async def chunk(rec_id: str, request: Request, offset: int = 0):
        d = rec_dir(rec_id)
        if offset < 0:
            raise HTTPException(400, "offset must be >= 0")
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > MAX_CHUNK:
            raise HTTPException(413, "Chunk too large (max 8 MiB).")
        parts, n = [], 0
        async for part in request.stream():
            n += len(part)
            if n > MAX_CHUNK:
                raise HTTPException(413, "Chunk too large (max 8 MiB).")
            parts.append(part)
        data = b"".join(parts)
        with _LOCK:                                   # no awaits below: whole check+append is atomic
            m = _meta(d)
            if m.get("done"):
                raise HTTPException(409, "Recording is already finished.")
            vp = video_path(d)
            have = _received(d)
            if offset > have:
                return JSONResponse({"detail": "Gap: chunk starts beyond what was received.",
                                     "received": have}, status_code=409)
            end = offset + len(data)
            if end > MAX_TOTAL:
                raise HTTPException(413, "Recording too large (max 600 MB).")
            if end > have:                            # new bytes (a re-sent / overlapping chunk only adds its tail)
                with open(vp, "ab") as f:
                    f.write(data[have - offset:])
                have = end
        return {"received": have}

    @r.get("/{rec_id}/status")
    def status(rec_id: str):
        d = rec_dir(rec_id)
        return {"received": _received(d), "done": bool(_meta(d).get("done"))}

    @r.post("/{rec_id}/finish")
    def finish(rec_id: str, body: dict = Body(default_factory=dict)):
        d = rec_dir(rec_id)
        extra = body.get("meta") if isinstance(body, dict) else None
        if extra is None:
            extra = {}
        if not isinstance(extra, dict) or len(json.dumps(extra)) > MAX_META_BYTES:
            raise HTTPException(400, "meta must be a JSON object (max 1 MB).")
        with _LOCK:
            m = _meta(d)
            if m.get("done"):
                raise HTTPException(409, "Recording is already finished.")
            have = _received(d)
            want = extra.get("total_bytes")
            if isinstance(want, int) and not isinstance(want, bool) and want != have:
                return JSONResponse({"detail": f"Size mismatch: server has {have} of {want} bytes.",
                                     "received": have}, status_code=409)
            if have == 0:
                raise HTTPException(409, "Nothing was uploaded.")
            for k, v in extra.items():
                if k not in PROTECTED_KEYS:
                    m[k] = v
            sid = m.get("session_id")
            log = None
            if sid:
                with contextlib.suppress(Exception):
                    log = blinkmap.get_send_log(sid)
            if log is not None:
                _write_json(d / "server_log.json", log)
            m["server_log"] = log is not None
            m["bytes"] = have
            m["done"] = True
            m["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
            _write_json(d / "meta.json", m)
            enforce_retention()
        return {"rec_id": rec_id, "done": True, "bytes": have, "server_log": log is not None}

    @r.post("/{rec_id}/abort")
    def abort(rec_id: str):
        d = rec_dir(rec_id)
        with _LOCK:
            if _meta(d).get("done"):
                raise HTTPException(409, "Recording is finished; use DELETE.")
            shutil.rmtree(d, ignore_errors=True)
        return {"ok": True}

    @r.get("")
    def list_recordings():
        with _LOCK:
            return [_summary(d) for d in _all_dirs()]

    @r.get("/{rec_id}")
    def detail(rec_id: str):
        d = rec_dir(rec_id)
        out = _meta(d)
        out.update(_summary(d))
        out["results"] = {"live": _read_json(d / "result_live.json"),
                          "offline": _read_json(d / "result_offline.json")}
        out["has_server_log"] = (d / "server_log.json").is_file()
        return out

    @r.get("/{rec_id}/video")
    def video(rec_id: str, request: Request):
        d = rec_dir(rec_id)
        vp = video_path(d)
        try:
            size = vp.stat().st_size
        except OSError:
            raise HTTPException(404, "No video.")
        mime = EXT_MIME.get(vp.suffix[1:], "application/octet-stream")
        try:
            rng = _parse_range(request.headers.get("range"), size)
        except ValueError:
            return JSONResponse({"detail": "Range not satisfiable"}, status_code=416,
                                headers={"Content-Range": f"bytes */{size}"})
        start, end = rng if rng else (0, size - 1)
        length = end - start + 1 if size else 0

        def gen():
            left = length
            with open(vp, "rb") as f:
                f.seek(start)
                while left > 0:
                    buf = f.read(min(1 << 20, left))
                    if not buf:
                        break
                    left -= len(buf)
                    yield buf

        headers = {"Accept-Ranges": "bytes", "Content-Length": str(length)}
        if rng:
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        return StreamingResponse(gen(), status_code=206 if rng else 200, media_type=mime, headers=headers)

    @r.post("/{rec_id}/pin")
    def pin(rec_id: str, body: dict = Body(...)):
        d = rec_dir(rec_id)
        with _LOCK:
            m = _meta(d)
            m["pinned"] = bool(body.get("pinned", True))
            _write_json(d / "meta.json", m)
        return {"rec_id": rec_id, "pinned": _is_pinned(m)}

    @r.delete("/{rec_id}")
    def delete(rec_id: str):
        d = rec_dir(rec_id)
        with _LOCK:
            shutil.rmtree(d, ignore_errors=True)
        return {"ok": True}

    return r
