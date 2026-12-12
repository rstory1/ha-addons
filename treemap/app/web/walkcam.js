/* WalkCam: walk-around scan. Attaches window.WalkCam. Vanilla JS; needs blinkcam.js (BlinkCam._internals).
 *
 *   WalkCam.run({video, api, getHeading, onWindow, onStatus, signal, overlayCanvas}) -> {windows, ms}
 *
 * api = {start()->schedule, time()->{t_ms}, sample(payload)->{samples, decoded, total, covered_bins_15deg}, cancel()}
 * The server loops the blink code until the walk is finished.  The phone captures back-to-back windows,
 * each one exactly one code repeat long (aligned to the repeat boundaries, +-0.25 s margin), finds the blinking
 * pixels in that window, samples them and posts the tracks tagged with the compass heading.  A window during which the
 * heading moved more than maxSpread degrees (the phone was swinging, blurring the tracks) is dropped.
 * getHeading() -> degrees clockwise from north, or null when unknown.
 * Run until signal aborts; resolves with the number of accepted windows.
 */
(function (root) {
  'use strict';

  var DET_W = 640, DISC_R = 2, PAD_MS = 250, WALK_DRIFT = 0.4;   // walking: the picture legitimately drifts, only fast shake counts

  function circMean(degs) {
    var s = 0, c = 0;
    degs.forEach(function (d) { var r = d * Math.PI / 180; s += Math.sin(r); c += Math.cos(r); });
    return ((Math.atan2(s, c) * 180 / Math.PI) % 360 + 360) % 360;
  }
  /** Largest gap-free angular spread of a set of headings (degrees). */
  function spread(degs) {
    if (degs.length < 2) return 0;
    var m = circMean(degs), mx = 0;
    degs.forEach(function (d) { var e = Math.abs(((d - m + 540) % 360) - 180); if (e > mx) mx = e; });
    return 2 * mx;
  }

  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  async function run(o) {
    var B = root.BlinkCam && root.BlinkCam._internals;
    if (!B) throw new Error('blinkcam.js is required');
    var video = o.video, api = o.api, signal = o.signal, t00 = performance.now();
    var vw = video.videoWidth, vh = video.videoHeight;
    var w = Math.min(DET_W, vw), h = Math.round(vh * w / vw), scale = w / vw, n = w * h;
    var cv = document.createElement('canvas'); cv.width = w; cv.height = h;
    var cx = cv.getContext('2d', { willReadFrequently: true });
    var status = o.onStatus || function () {}, maxSpread = o.maxSpread || 14;
    var stopLoop = null, active = [], queue = [], busy = false, accepted = 0, dropped = 0, failed = 0, nextB = 0, finish;
    var done = new Promise(function (res) { finish = res; });

    status({ phase: 'sync' });
    var clk = await B.syncClock(api);
    var rec = null, winLog = [];
    try { if (o.record !== false && root.ScanRecorder) rec = root.ScanRecorder.begin(video, { view: o.view || 'walk', mode: 'walk', extra: o.recordMeta }); } catch (_) { rec = null; }
    var sch;
    try { sch = await api.start(); } catch (e) { if (rec) rec.end({ error: (e && e.message) || String(e) }); throw e; }
    var off = clk.offset;                                    // server - phone, ms
    if (rec) rec.annotate({ session_id: sch.session_id || sch.session || null, schedule: sch, clock_offset_ms: off });
    var period = sch.symbol_ms * sch.symbols_per_repeat;
    var t0Phone = sch.t0_epoch_ms - off;
    var maxCands = Math.round((sch.n || 300) * 1.15);

    function firstBoundary(tNow) {
      return t0Phone + Math.max(0, Math.ceil((tNow + PAD_MS + 100 - t0Phone) / period)) * period;
    }

    var rw = Math.min(288, w), rh = Math.round(h * rw / w);
    async function processWindow(win) {
      var act = B.newActivity(w, h), i, k;
      // hand-held motion: register every frame of the window against its first frame (small high-passed copy),
      // keep the activity map and the sample discs on the same blinkers; shaken frames are dropped
      var mo = null, mms = null, ok = null, nBad = 0;
      if (o.motion !== false && win.frames.length > 2) {
        var reg = B.makeRegistrar(rw, rh), small = new Uint8Array(rw * rh);
        reg.setRef(B.downscaleGray(win.frames[0].g, w, h, rw, rh, small));
        mo = B.makeMotion(reg, w, h);
        mms = []; ok = [];
        for (i = 0; i < win.frames.length; i++) {
          var mm = mo.update(B.downscaleGray(win.frames[i].g, w, h, rw, rh, small));
          var good = mo.judge(mm, null, WALK_DRIFT);
          mms.push(mm); ok.push(good); if (!good) nBad++;
          if ((i & 15) === 15) await sleep(0);
        }
        if (nBad > B.BAD_FRAC * win.frames.length) {
          dropped++; status({ phase: 'window', ok: false, reason: 'moving - hold still', invalid: nBad });
          return;
        }
      }
      for (i = 0; i < win.frames.length; i++) {
        if (!mo) B.addFrame(act, win.frames[i].g);
        else if (ok[i]) B.addFrameWarp(act, win.frames[i].g, mms[i].dx, mms[i].dy, mms[i].a, mms[i].b, 1);
      }
      var found = B.findCandidates(B.activityImage(act), w, h, { maxCands: maxCands });
      var cands = found.cands;
      if (cands.length < 20) { dropped++; status({ phase: 'window', ok: false, reason: 'few lights seen (' + cands.length + ')' }); return; }
      var discs = B.discIndexes(cands, w, h, DISC_R), buf = new Float32Array(cands.length);
      var tracks = cands.map(function (c) {
        return { x: Math.round(((c.x + 0.5) / scale - 0.5) * 10) / 10, y: Math.round(((c.y + 0.5) / scale - 0.5) * 10) / 10, samples: [] };
      });
      var base = Math.floor(win.frames[0].t);
      for (i = 0; i < win.frames.length; i++) {
        if (mo && !ok[i]) continue;                         // shaken frame: a gap, the decoder votes across the repeats
        var dsc = discs;
        if (mo && !mms[i].unknown) {
          var mmi = mms[i];
          dsc = B.discIndexes(cands.map(function (c) {
            var d = mo.at(mmi, (c.x + 0.5) / scale - 0.5, (c.y + 0.5) / scale - 0.5);
            return { x: c.x + d[0] * scale, y: c.y + d[1] * scale };
          }), w, h, DISC_R);
        }
        B.sampleDiscs(win.frames[i].g, dsc, buf);
        var tr = Math.round(win.frames[i].t - base);
        for (k = 0; k < tracks.length; k++) tracks[k].samples.push([tr, Math.round(buf[k])]);
        if ((i & 15) === 15) await sleep(0);                 // keep the UI responsive
      }
      var heading = circMean(win.heads);
      try {
        var r = await api.sample({ heading_deg: heading, tracks: tracks, frame_w: vw, frame_h: vh, clock_offset_ms: off + base });
        accepted++;
        winLog.push({ window_start_perf_ms: Math.round(win.B - performance.timeOrigin), heading_deg: Math.round(heading * 10) / 10, decoded: r.decoded, total: r.total, samples: r.samples });
        if (o.overlayCanvas) drawDots(o.overlayCanvas, vw, vh, cands, scale);
        status({ phase: 'window', ok: true, heading: heading, decoded: r.decoded, total: r.total, samples: r.samples,
                 bins: r.covered_bins_15deg || [], accepted: accepted });
        if (o.onWindow) o.onWindow({ heading: heading, decoded: r.decoded, total: r.total, bins: r.covered_bins_15deg || [], accepted: accepted });
      } catch (e) {
        if (e && e.status === 404) throw e;                  // session gone
        failed++; status({ phase: 'window', ok: false, reason: (e && e.message) || 'rejected' });
      }
    }
    async function pump() {
      if (busy) return;
      busy = true;
      try {
        while (queue.length) {
          var win = queue.shift();
          await processWindow(win);
        }
      } catch (e) { finish({ error: e }); }
      busy = false;
    }
    function drawDots(cvEl, W, H, cands, sc) {
      if (cvEl.width !== W || cvEl.height !== H) { cvEl.width = W; cvEl.height = H; }
      var g = cvEl.getContext('2d'), lw = Math.max(2, W / 400);
      g.clearRect(0, 0, W, H); g.fillStyle = '#40ff90';
      cands.forEach(function (c) { g.beginPath(); g.arc((c.x + 0.5) / sc, (c.y + 0.5) / sc, lw * 1.3, 0, 6.2832); g.fill(); });
    }

    nextB = firstBoundary(B.epochNow());
    status({ phase: 'running', period_ms: period, n: sch.n });
    stopLoop = B.frameLoop(video, function (tPhone) {
      try {
        if (!active.length && tPhone < nextB - PAD_MS - 1000) return;     // nothing needed yet
        var hd = o.getHeading ? o.getHeading() : null;
        var fr = null;
        // open the next window when its padded start is reached
        if (tPhone >= nextB - PAD_MS && (!active.length || active[active.length - 1].B < nextB)) {
          if (tPhone <= nextB + 0.5 * period) active.push({ B: nextB, frames: [], heads: [] });
          nextB += period;
          if (tPhone > nextB - PAD_MS) nextB = firstBoundary(tPhone);       // fell behind: re-align
        }
        if (active.length) {
          cx.drawImage(video, 0, 0, w, h);
          var g = new Uint8Array(n);
          B.toGray(cx.getImageData(0, 0, w, h).data, n, g);
          fr = { t: tPhone, g: g };
        }
        active = active.filter(function (win) {
          win.frames.push(fr); if (hd != null) win.heads.push(hd);
          if (tPhone < win.B + period + PAD_MS) return true;
          if (hd != null && spread(win.heads) > maxSpread) {
            dropped++; status({ phase: 'window', ok: false, reason: 'moving - hold still', spread: spread(win.heads) });
          } else if (hd == null) {
            dropped++; status({ phase: 'window', ok: false, reason: 'no compass heading' });
          } else queue.push(win);
          return false;
        });
        if (queue.length) pump();
      } catch (e) { finish({ error: e }); }
    });
    if (signal) signal.addEventListener('abort', function () { finish({ aborted: true }); }, { once: true });
    var res = await done;
    if (stopLoop) stopLoop();
    if (res && res.error) { if (rec) rec.end({ error: (res.error && res.error.message) || String(res.error), windows: winLog }); throw res.error; }
    var t1 = Date.now();                                      // let an in-flight upload finish (max 4 s)
    while ((busy || queue.length) && Date.now() - t1 < 4000) await sleep(50);
    if (rec) {
      var last = winLog[winLog.length - 1];
      rec.end({ found: last ? last.decoded : 0, total: last ? last.total : sch.n || 0, windows: winLog, accepted: accepted, dropped: dropped, failed: failed, aborted: !!(res && res.aborted) });
    }
    return { windows: accepted, dropped: dropped, failed: failed, ms: Math.round(performance.now() - t00) };
  }

  root.WalkCam = { run: run, _internals: { circMean: circMean, spread: spread } };
})(typeof window !== 'undefined' ? window : globalThis);
