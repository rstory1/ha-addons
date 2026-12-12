/* recorder.js - record every scan's raw video + a metadata sidecar and upload it (offline analysis / test sets).
 *
 * window.ScanRecorder:
 *   enabled() / setEnabled(bool)           "Record scans" toggle (localStorage 'treemap.record', default ON)
 *   setExtra(obj|null)                     sticky extra meta merged into every recording ({testset_id, role, ...})
 *   begin(video, info) -> rec|null         what the scan modules call: MediaRecorder on video.srcObject, frame-time log.
 *                                          info = {view, mode:'blink'|'walk'|'classic', session_id?, lens?, extra?}
 *   start(stream, info) -> rec|null        same, on an explicit MediaStream (info.video = the <video> for frame timing)
 *   rec.annotate(fields)                   merge into the meta (session_id, schedule, clock_offset_ms, ...)
 *   rec.end(live_result) -> Promise        stop + queue the background upload (never throws, never blocks the scan)
 *   stop() -> Promise<{blob, mime, bytes, durationMs}>      stops the active recording only
 *   pending() -> [{id, state, bytes, sent, error, view, mode}]   recordings not yet fully uploaded (Blob kept in memory)
 *   resume(id?) -> Promise                 "Finish upload": retry the paused upload(s)
 *   discard(id)
 *   onStatus(fn)                           fn({state:'recording'|'uploading'|'paused'|'done'|'error', sent, bytes, id, ...})
 *
 * Server: POST api/recordings/start {view,mode,session_id,mime} -> {rec_id, chunk_bytes};
 *         PUT api/recordings/{id}/chunk?offset=N (raw body) -> {received}; POST .../finish {meta}; POST .../abort.
 * The upload runs after the scan (not during it) so it cannot disturb the clock sync / blink timing; chunks are
 * retried 3x with backoff and resume from the server's `received`.
 *
 * Time mapping: meta.frames = [[mediaTime_s, perf_ms, presentedFrames], ...] from requestVideoFrameCallback, perf_ms on the
 * performance.now() clock; server epoch = perf_ms + performance.timeOrigin + clock_offset_ms (phone epoch -> server epoch).
 * meta.rec_start_perf_ms is performance.now() right after MediaRecorder.start().  The recorded file's PTS starts at 0 at
 * its first frame; presentedFrames counts up with the frames the page saw, so align by frame index / first_media_time_s.
 */
(function (root) {
  'use strict';

  var MIMES = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
  var KEY = 'treemap.record';
  var DEFAULT_CHUNK = 4 * 1024 * 1024;
  var MAX_FRAMES = 30000;

  function create(env) {
    env = env || root;
    var P = function () { return env.performance || root.performance; };
    var now = function () { return P().now(); };
    var origin = function () { var p = P(); return p.timeOrigin != null ? p.timeOrigin : Date.now() - p.now(); };
    var sleep = env.sleep || function (ms) { return new Promise(function (r) { setTimeout(r, ms); }); };
    var listeners = [], items = [], nextId = 1, active = null, extra = null;

    // ---- settings -------------------------------------------------------------
    function enabled() {
      try { var v = env.localStorage.getItem(KEY); return v == null ? true : v !== '0'; } catch (e) { return true; }
    }
    function setEnabled(on) { try { env.localStorage.setItem(KEY, on ? '1' : '0'); } catch (e) { /* private mode */ } }
    function setExtra(o) { extra = o && typeof o === 'object' ? o : null; }

    function pickMime(MR) {
      MR = MR || env.MediaRecorder;
      if (!MR) return null;
      if (typeof MR.isTypeSupported !== 'function') return '';          // let the browser choose
      for (var i = 0; i < MIMES.length; i++) { try { if (MR.isTypeSupported(MIMES[i])) return MIMES[i]; } catch (e) { /* next */ } }
      return '';
    }
    /** ~25 Mbps at 4K, scaled by pixel count (iOS may ignore it). */
    function bitrate(w, h) {
      var bps = 25e6 * ((w * h) || 1920 * 1080) / (3840 * 2160);
      return Math.round(Math.min(40e6, Math.max(6e6, bps)));
    }
    function status(o) { listeners.forEach(function (f) { try { f(o); } catch (e) { /* ui must not break us */ } }); }
    function onStatus(fn) { listeners.push(fn); }

    // ---- recording ------------------------------------------------------------
    function start(stream, info) {
      info = info || {};
      if (!enabled() || !stream || !env.MediaRecorder) return null;
      if (active) { try { active.discardRecording(); } catch (e) { /* ignore */ } }
      var video = info.video || null;
      var vw = (video && video.videoWidth) || 0, vh = (video && video.videoHeight) || 0;
      if (!vw) {
        var tr = stream.getVideoTracks && stream.getVideoTracks()[0], st = tr && tr.getSettings ? tr.getSettings() : {};
        vw = st.width || 0; vh = st.height || 0;
      }
      var mime = pickMime();
      var opts = { videoBitsPerSecond: bitrate(vw, vh) };
      if (mime) opts.mimeType = mime;
      var mr;
      try { mr = new env.MediaRecorder(stream, opts); }
      catch (e1) { try { mr = new env.MediaRecorder(stream); } catch (e2) { return null; } }
      var rec = {
        id: nextId++, mr: mr, chunks: [], bytes: 0, mime: mime || mr.mimeType || 'video/mp4', t0: 0, t0Epoch: 0,
        frames: [], gyro: [], gyroT: -Infinity, info: info, fields: {}, stopped: null, truncated: false,
        width: vw, height: vh, video: video, rvfc: 0, stopRvfc: false, timer: null, maxBytes: info.maxBytes || 700 * 1048576
      };
      mr.ondataavailable = function (e) {
        if (e && e.data && e.data.size) {
          rec.chunks.push(e.data); rec.bytes += e.data.size;
          if (rec.bytes > rec.maxBytes && !rec.truncated) { rec.truncated = true; try { mr.stop(); } catch (x) { /* ignore */ } }
          status({ state: 'recording', id: rec.id, bytes: rec.bytes });
        }
      };
      mr.onerror = function () { rec.error = 'MediaRecorder error'; };
      rec.done = new Promise(function (res) { mr.onstop = function () { res(); }; });
      try { mr.start(1000); } catch (e3) { return null; }
      rec.t0 = now(); rec.t0Epoch = origin() + rec.t0;
      // frame timing
      if (video && typeof video.requestVideoFrameCallback === 'function') {
        var cb = function (nowArg, md) {
          if (rec.stopRvfc) return;
          if (md && rec.frames.length < MAX_FRAMES) {
            var pf = md.expectedDisplayTime != null ? md.expectedDisplayTime : (nowArg != null ? nowArg : now());
            rec.frames.push([Math.round(md.mediaTime * 1e6) / 1e6, Math.round(pf * 1000) / 1000, md.presentedFrames]);
          }
          try { video.requestVideoFrameCallback(cb); } catch (e) { /* element gone */ }
        };
        try { video.requestVideoFrameCallback(cb); } catch (e4) { /* ignore */ }
      }
      // the gyro buffer only keeps ~10 s: pull it into the recording as we go
      var pollGyro = function () {
        var G = env.Gyro; if (!G || typeof G.samples !== 'function') return;
        try {
          var s = G.samples(rec.gyroT === -Infinity ? rec.t0 - 500 : rec.gyroT, now());
          for (var i = 0; i < s.length; i++) if (s[i][0] > rec.gyroT) { rec.gyro.push(s[i]); rec.gyroT = s[i][0]; }
        } catch (e) { /* optional */ }
      };
      rec.pollGyro = pollGyro;
      rec.timer = (env.setInterval || setInterval)(pollGyro, 2000);
      rec.discardRecording = function () {
        rec.stopRvfc = true; (env.clearInterval || clearInterval)(rec.timer);
        try { if (mr.state !== 'inactive') mr.stop(); } catch (e) { /* ignore */ }
        if (active === rec) active = null;
      };
      rec.annotate = function (f) { if (f) Object.assign(rec.fields, f); return rec; };
      rec.end = function (live, more) { return finishRecording(rec, live, more); };
      rec.stop = function () { return stopRec(rec); };
      active = rec;
      status({ state: 'recording', id: rec.id, bytes: 0 });
      return rec;
    }

    /** What the scan modules call. Uses the stream already feeding the <video>. */
    function begin(video, info) {
      if (!video || !video.srcObject) return null;
      info = Object.assign({}, info || {}, { video: video });
      try { return start(video.srcObject, info); } catch (e) { return null; }
    }

    function stopRec(rec) {
      if (rec.stopped) return rec.stopped;
      rec.stopped = (async function () {
        rec.stopRvfc = true; (env.clearInterval || clearInterval)(rec.timer);
        var t1 = now();
        try { if (rec.mr.state === 'recording' || rec.mr.state === 'paused') { try { rec.mr.requestData(); } catch (e) { /* ok */ } rec.mr.stop(); } } catch (e) { /* already stopped */ }
        await rec.done;
        rec.pollGyro(); rec.t1 = t1;
        if (active === rec) active = null;
        var BlobC = env.Blob || root.Blob;
        rec.blob = new BlobC(rec.chunks, { type: rec.mime });
        rec.chunks = [];
        return { blob: rec.blob, mime: rec.mime, bytes: rec.blob.size, durationMs: Math.round(t1 - rec.t0) };
      })();
      return rec.stopped;
    }
    function stop() { return active ? stopRec(active) : Promise.resolve(null); }

    function buildMeta(rec, live, more) {
      var f = rec.fields, info = rec.info, cam = null;
      try { cam = root.MapCam && root.MapCam.current ? root.MapCam.current() : null; } catch (e) { /* ignore */ }
      var lens = f.lens || info.lens || (cam ? { kind: cam.kind, label: cam.label || cam.name } : { kind: null, label: null });
      var v = rec.video;
      var w = (v && v.videoWidth) || rec.width, h = (v && v.videoHeight) || rec.height;
      var nav = env.navigator || (typeof navigator !== 'undefined' ? navigator : {});
      var meta = {
        view: info.view != null ? info.view : null, mode: info.mode || null,
        session_id: f.session_id != null ? f.session_id : (info.session_id != null ? info.session_id : null),
        lens: { kind: lens.kind || null, label: lens.label || null },
        width: w, height: h, portrait: h > w, mime: rec.mime, bytes: rec.blob ? rec.blob.size : rec.bytes,
        duration_ms: Math.round((rec.t1 || now()) - rec.t0), truncated: rec.truncated,
        rec_start_perf_ms: Math.round(rec.t0 * 1000) / 1000, rec_start_epoch_ms: Math.round(rec.t0Epoch * 1000) / 1000,
        perf_time_origin_ms: Math.round(origin() * 1000) / 1000,
        clock_offset_ms: f.clock_offset_ms != null ? f.clock_offset_ms : null,
        frame_fields: ['media_time_s', 'perf_ms', 'presented_frames'],
        first_media_time_s: rec.frames.length ? rec.frames[0][0] : null,
        frames: rec.frames, gyro_fields: ['perf_ms', 'alpha', 'beta', 'gamma'], gyro: rec.gyro,
        schedule: f.schedule != null ? f.schedule : null,
        live_result: live != null ? live : (f.live_result || null),
        user_agent: nav.userAgent || null,
        app_version: root.APP_VERSION || (root.document && root.document.documentElement && root.document.documentElement.dataset && root.document.documentElement.dataset.version) || null
      };
      var skip = { session_id: 1, lens: 1, clock_offset_ms: 1, schedule: 1, live_result: 1 };
      Object.keys(f).forEach(function (k) { if (!skip[k]) meta[k] = f[k]; });
      Object.assign(meta, extra || {}, info.extra || {}, more || {});   // {testset_id, role, ...}
      return meta;
    }

    async function finishRecording(rec, live, more) {
      var out;
      try { out = await stopRec(rec); } catch (e) { return null; }
      if (!out || !out.bytes) return null;
      var item = { id: rec.id, view: rec.info.view, mode: rec.info.mode, mime: out.mime, blob: out.blob, bytes: out.bytes,
                   meta: buildMeta(rec, live, more), state: 'queued', sent: 0, offset: 0, rec_id: null, chunk: DEFAULT_CHUNK, error: null };
      item.session_id = item.meta.session_id;
      items.push(item);
      startUpload(item);                       // background, deliberately not awaited
      return item.id;
    }

    // ---- upload ---------------------------------------------------------------
    async function http(method, url, body, isBinary) {
      var r = await env.fetch(url, { method: method, headers: isBinary ? { 'Content-Type': 'application/octet-stream' } : { 'Content-Type': 'application/json' },
                                     body: body });
      if (!r.ok) { var e = new Error('HTTP ' + r.status); e.status = r.status; throw e; }
      try { return await r.json(); } catch (e2) { return {}; }
    }
    function publish(item) {
      status({ state: item.state, id: item.id, sent: item.sent, bytes: item.bytes, error: item.error, rec_id: item.rec_id, view: item.view, mode: item.mode });
    }
    async function uploadItem(item) {
      var restarts = 0;
      if (!item.rec_id) {
        var s = await http('POST', 'api/recordings/start', JSON.stringify({ view: item.view, mode: item.mode, session_id: item.session_id, mime: item.mime }));
        item.rec_id = s.rec_id; item.chunk = s.chunk_bytes > 0 ? s.chunk_bytes : DEFAULT_CHUNK; item.offset = 0; item.sent = 0;
      }
      var stalls = 0;
      while (item.offset < item.bytes) {
        var end = Math.min(item.bytes, item.offset + item.chunk), body = item.blob.slice(item.offset, end), resp = null;
        for (var attempt = 0; ; attempt++) {
          try { resp = await http('PUT', 'api/recordings/' + encodeURIComponent(item.rec_id) + '/chunk?offset=' + item.offset, body, true); break; }
          catch (e) {
            if ((e.status === 404 || e.status === 410) && restarts++ < 1) { item.rec_id = null; return uploadItem(item); }  // server lost it
            if (attempt >= 2) throw e;
            await sleep(500 * Math.pow(3, attempt));
          }
        }
        var rcv = resp && typeof resp.received === 'number' ? resp.received : end;
        rcv = Math.max(0, Math.min(item.bytes, rcv));
        stalls = rcv <= item.offset ? stalls + 1 : 0;
        if (stalls >= 3) throw new Error('upload not advancing');
        item.offset = rcv; item.sent = rcv;           // resume from the server's count
        publish(item);
      }
      var fin = await http('POST', 'api/recordings/' + encodeURIComponent(item.rec_id) + '/finish', JSON.stringify({ meta: item.meta }));
      return fin;
    }
    function startUpload(item) {
      if (item.busy) return item.busy;
      item.state = 'uploading'; item.error = null; publish(item);
      item.busy = uploadItem(item).then(function (fin) {
        item.state = 'done'; item.blob = null; item.busy = null; publish(item);
        items = items.filter(function (x) { return x !== item; });
        return fin;
      }, function (e) {
        item.state = 'paused'; item.error = (e && e.message) || 'upload failed'; item.busy = null; publish(item);   // Blob kept
      });
      return item.busy;
    }
    function pending() {
      return items.map(function (x) { return { id: x.id, state: x.state, bytes: x.bytes, sent: x.sent, error: x.error, view: x.view, mode: x.mode, rec_id: x.rec_id }; });
    }
    async function resume(id) {
      var todo = items.filter(function (x) { return x.state === 'paused' && (id == null || x.id === id); });
      for (var i = 0; i < todo.length; i++) await startUpload(todo[i]);
    }
    function discard(id) {
      var it = items.filter(function (x) { return x.id === id; })[0];
      if (!it) return;
      items = items.filter(function (x) { return x !== it; });
      if (it.rec_id) http('POST', 'api/recordings/' + encodeURIComponent(it.rec_id) + '/abort', '{}').catch(function () {});
    }
    /** Await all uploads (tests / diagnostics). */
    function flush() { return Promise.all(items.map(function (x) { return x.busy; }).filter(Boolean)); }

    return { enabled: enabled, setEnabled: setEnabled, setExtra: setExtra, begin: begin, start: start, stop: stop,
             pending: pending, resume: resume, discard: discard, onStatus: onStatus, flush: flush,
             _create: create, _internals: { pickMime: pickMime, bitrate: bitrate, buildMeta: buildMeta } };
  }

  // the live instance reads globals lazily so late-loaded scripts (Gyro) and test mocks are seen
  var live = create({
    get MediaRecorder() { return root.MediaRecorder; }, get fetch() { return root.fetch ? root.fetch.bind(root) : undefined; },
    get performance() { return root.performance; }, get Gyro() { return root.Gyro; }, get localStorage() { return root.localStorage; },
    get navigator() { return root.navigator; }, get Blob() { return root.Blob; },
    setInterval: function (f, ms) { return setInterval(f, ms); }, clearInterval: function (t) { clearInterval(t); }
  });
  root.ScanRecorder = live;
  root.ScanRecorder._create = create;
})(typeof window !== 'undefined' ? window : globalThis);
