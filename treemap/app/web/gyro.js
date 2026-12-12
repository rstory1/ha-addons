/* gyro.js - gyroscope-based image-motion predictor for the blink camera.
 *
 * window.Gyro:
 *   start() -> Promise<{ok, reason}>   (call from a user gesture; iOS permission)
 *   setLens(kind, frameW, frameH, portrait)   kind: wide|ultra|tele|front|virtual
 *   predict(t0_ms, t1_ms) -> {dx, dy, roll_deg, conf} | null
 *   spike(t0, t1) -> bool
 *   calibrate(t0, t1, mdx, mdy) -> {used, ...}
 *   status() -> {active, samples, hz, fov_scale:{x,y}, signs, agree_px, bias}
 *   samples(t0, t1) -> [[t_ms, alpha, beta, gamma], ...]   raw buffer (deg/s), for the scan recorder
 *   stop()
 *   configure({spikeDps, spikeAccel, signs:{x,y,roll}, holdMs})
 *
 * Times are performance.now() milliseconds (event.timeStamp is used when it is
 * on that clock, otherwise performance.now() at delivery). Call predict() at
 * least one sample interval (~10-20 ms) after t1 so t1 is interpolated rather
 * than held; holding the last rate is allowed for up to holdMs with lower conf.
 *
 * CONVENTIONS
 *  Device frame (W3C/iOS): x = short axis (right), y = long axis (up), z = out of
 *  screen. rotationRate alpha/beta/gamma = rotation about z/x/y in deg/s, right-
 *  hand rule. Rear camera looks along -z. Image dx>0 = scene moves right, dy>0 =
 *  scene moves down (pixel coordinates), portrait-held phone.
 *    +beta (about x): top of phone tilts toward the user, rear camera looks up,
 *                     scene moves DOWN      -> dy = +f*tan(pitch)
 *    +gamma (about y): rear camera pans left, scene moves RIGHT -> dx = +f*tan(yaw)
 *    +alpha (about z): device turns CCW as seen by the user, scene turns CW:
 *                     roll_deg = -integral(alpha)   (roll_deg > 0 = scene turns
 *                     counter-clockwise on screen)
 *  Front camera (mirrored preview): x +1, y -1, roll -1.
 *  Landscape (portrait=false): image x comes from beta, image y from gamma.
 *  These are only priors: the per-axis model is
 *      m_axis = c0*Fyaw + c1*Fpitch + c2*dt_bias
 *  with Fyaw = f*tan(int gamma), Fpitch = f*tan(int beta), fit by RLS from
 *  calibrate(). Axis swap, sign, FOV error (|c|) and residual bias (c2) are all
 *  learned; roll sign is not learned.
 */
(function (root) {
  'use strict';

  var D2R = Math.PI / 180;
  var FOV = { wide: 69, ultra: 106, tele: 30, front: 70, virtual: 69 };

  function create(env) {
    env = env || root;

    var cfg = {
      bufMs: 10000,
      spikeDps: 60,
      spikeAccel: 1200,   // deg/s^2
      holdMs: 60,         // max extrapolation (hold) beyond the data ends
      signs: null         // {x,y,roll} override of the lens prior
    };

    var buf = [];         // samples {t, a, b, g, iv}
    var head = 0;
    var listening = false;
    var total = 0, nullEvents = 0, sinceStill = 0;
    var bias = { a: 0, b: 0, g: 0, known: false, updates: 0 };

    var lens = { kind: 'wide', w: 1080, h: 1920, portrait: true, f: 0, fov: 69 };
    var th = null;        // {x:[3], y:[3]}
    var P = null;         // {x:3x3, y:3x3}
    var cal = { n: 0, rejected: 0, streak: 0, agree2: NaN, calls: 0 };

    function nowMs() { return (env.performance || root.performance).now(); }

    // ---- lens / model prior -------------------------------------------------
    function priorSigns() {
      if (cfg.signs) {
        return { x: cfg.signs.x || 1, y: cfg.signs.y || 1, roll: cfg.signs.roll || -1 };
      }
      return lens.kind === 'front' ? { x: 1, y: -1, roll: -1 } : { x: 1, y: 1, roll: -1 };
    }
    function resetModel() {
      var s = priorSigns();
      // regressors: [Fyaw (gamma), Fpitch (beta), bias]
      th = lens.portrait
        ? { x: [s.x, 0, 0], y: [0, s.y, 0] }
        : { x: [0, s.x, 0], y: [s.y, 0, 0] };
      P = { x: diag3(1, 1, 1), y: diag3(1, 1, 1) };
      cal.n = 0; cal.rejected = 0; cal.streak = 0; cal.agree2 = NaN;
    }
    function diag3(a, b, c) { return [[a, 0, 0], [0, b, 0], [0, 0, c]]; }

    function setLens(kind, frameW, frameH, portrait) {
      kind = FOV[kind] ? kind : 'virtual';
      var np = portrait !== false;
      var changed = kind !== lens.kind || np !== lens.portrait;
      lens.kind = kind; lens.fov = FOV[kind];
      lens.w = frameW > 0 ? frameW : lens.w;
      lens.h = frameH > 0 ? frameH : lens.h;
      lens.portrait = np;
      var longSide = Math.max(lens.w, lens.h);
      lens.f = (longSide / 2) / Math.tan(lens.fov * D2R / 2);
      if (changed || !th) resetModel();   // theta is relative to nominal f, so a pure resize keeps it
    }
    setLens('wide', 1080, 1920, true);

    function configure(o) {
      o = o || {};
      if (o.spikeDps > 0) cfg.spikeDps = o.spikeDps;
      if (o.spikeAccel > 0) cfg.spikeAccel = o.spikeAccel;
      if (o.holdMs >= 0) cfg.holdMs = o.holdMs;
      if (o.signs) { cfg.signs = o.signs; resetModel(); }
    }

    // ---- sample ingestion ---------------------------------------------------
    function onMotion(e) {
      var rr = e && e.rotationRate;
      if (!rr || rr.alpha == null || rr.beta == null || rr.gamma == null) { nullEvents++; return; }
      var now = nowMs(), ts = e.timeStamp;
      var t = (isFinite(ts) && ts > 0 && Math.abs(ts - now) < 1500) ? ts : now;
      var last = buf.length > head ? buf[buf.length - 1] : null;
      if (last && t <= last.t) return;
      var iv = +e.interval;
      if (iv > 0 && iv < 1) iv *= 1000;   // iOS reports seconds
      buf.push({ t: t, a: +rr.alpha, b: +rr.beta, g: +rr.gamma, iv: iv > 0 ? iv : NaN });
      total++;
      while (buf.length - head > 1 && buf[head].t < t - cfg.bufMs) head++;
      if (head > 2000) { buf = buf.slice(head); head = 0; }
      if (++sinceStill >= 10) { sinceStill = 0; updateStillBias(); }
    }

    // Stillness: last 50 samples within 1.2 s, per-axis std < 1.2 deg/s, mean < 2.5.
    function updateStillBias() {
      var n = 50, len = buf.length;
      if (len - head < n) return;
      if (buf[len - 1].t - buf[len - n].t > 1200) return;
      var sa = 0, sb = 0, sg = 0, i;
      for (i = len - n; i < len; i++) { sa += buf[i].a; sb += buf[i].b; sg += buf[i].g; }
      var ma = sa / n, mb = sb / n, mg = sg / n, va = 0, vb = 0, vg = 0, d;
      for (i = len - n; i < len; i++) {
        d = buf[i].a - ma; va += d * d; d = buf[i].b - mb; vb += d * d; d = buf[i].g - mg; vg += d * d;
      }
      var lim = 1.2;
      if (Math.sqrt(va / n) > lim || Math.sqrt(vb / n) > lim || Math.sqrt(vg / n) > lim) return;
      if (Math.abs(ma) > 2.5 || Math.abs(mb) > 2.5 || Math.abs(mg) > 2.5) return;
      if (!bias.known) { bias.a = ma; bias.b = mb; bias.g = mg; bias.known = true; }
      else {
        bias.a += 0.05 * (ma - bias.a); bias.b += 0.05 * (mb - bias.b); bias.g += 0.05 * (mg - bias.g);
      }
      bias.updates++;
    }

    // ---- buffer helpers -----------------------------------------------------
    function lowerBound(t) { // first index in [head,len] with buf[i].t >= t
      var lo = head, hi = buf.length;
      while (lo < hi) { var m = (lo + hi) >> 1; if (buf[m].t < t) lo = m + 1; else hi = m; }
      return lo;
    }
    function sampleAt(t) {
      var i = lowerBound(t), len = buf.length;
      if (i <= head) { var f0 = buf[head]; return { t: t, a: f0.a, b: f0.b, g: f0.g }; }
      if (i >= len) { var l0 = buf[len - 1]; return { t: t, a: l0.a, b: l0.b, g: l0.g }; }
      var p = buf[i - 1], q = buf[i], u = (t - p.t) / (q.t - p.t);
      return { t: t, a: p.a + u * (q.a - p.a), b: p.b + u * (q.b - p.b), g: p.g + u * (q.g - p.g) };
    }
    function medianDt() {
      var len = buf.length, n = Math.min(41, len - head - 1);
      if (n < 1) return NaN;
      var d = [];
      for (var i = len - n; i < len; i++) d.push(buf[i].t - buf[i - 1].t);
      d.sort(function (x, y) { return x - y; });
      return d[d.length >> 1];
    }

    // Trapezoid integral of bias-corrected rates over [t0,t1] (deg).
    function integrate(t0, t1) {
      var len = buf.length;
      if (len - head < 2 || !(t1 > t0) || !isFinite(t0) || !isFinite(t1)) return null;
      var first = buf[head], last = buf[len - 1];
      if (t0 < first.t - cfg.holdMs || t1 > last.t + cfg.holdMs) return null;
      if (t1 < first.t || t0 > last.t + cfg.holdMs) return null;
      var pts = [sampleAt(t0)], i0 = lowerBound(t0), i = i0;
      while (i < len && buf[i].t < t1) { if (buf[i].t > t0) pts.push(buf[i]); i++; }
      var iEnd = i;                       // first sample with t >= t1 (or len)
      pts.push(sampleAt(t1));
      var A = 0, B = 0, G = 0;
      for (var k = 1; k < pts.length; k++) {
        var h = (pts[k].t - pts[k - 1].t) / 1000;
        A += 0.5 * h * (pts[k].a + pts[k - 1].a);
        B += 0.5 * h * (pts[k].b + pts[k - 1].b);
        G += 0.5 * h * (pts[k].g + pts[k - 1].g);
      }
      var dts = (t1 - t0) / 1000;
      A -= bias.a * dts; B -= bias.b * dts; G -= bias.g * dts;
      // gaps over real samples bracketing the window
      var s = Math.max(head, i0 - 1), e = Math.min(len - 1, iEnd), maxGap = 0;
      for (var j = s; j < e; j++) maxGap = Math.max(maxGap, buf[j + 1].t - buf[j].t);
      var extrap = Math.max(0, first.t - t0, t1 - last.t);
      return { a: A, b: B, g: G, dts: dts, nIn: pts.length - 2, maxGap: maxGap,
               medDt: medianDt(), extrap: extrap };
    }

    function regressors(w) {
      return [lens.f * Math.tan(w.g * D2R),   // yaw   (gamma)
              lens.f * Math.tan(w.b * D2R),   // pitch (beta)
              w.dts * lens.f * D2R];          // bias unit: px per (deg/s)
    }
    function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

    function quality(w) {
      var cN = Math.min(1, (w.nIn + 1) / 3);
      var md = w.medDt > 0 ? w.medDt : 10;
      var ratio = w.maxGap / md;
      var cGap = ratio <= 2.5 ? 1 : Math.max(0, 1 - (ratio - 2.5) / 5);
      var cExt = 1 - 0.6 * Math.min(1, w.extrap / Math.max(1, cfg.holdMs));
      return cN * cGap * cExt;
    }
    function agreeFactor() {
      if (cal.n < 5 || !isFinite(cal.agree2)) return 0.6;
      var a = Math.sqrt(cal.agree2);
      return 1 / (1 + (a / 3) * (a / 3));
    }

    // ---- public: predict / spike -------------------------------------------
    function predict(t0, t1) {
      var w = integrate(t0, t1);
      if (!w) return null;
      var r = regressors(w);
      var conf = quality(w) * agreeFactor();
      return {
        dx: dot3(th.x, r),
        dy: dot3(th.y, r),
        roll_deg: priorSigns().roll * w.a,
        conf: Math.max(0, Math.min(1, conf))
      };
    }

    function spike(t0, t1) {
      var len = buf.length;
      if (len - head < 2 || !(t1 > t0)) return false;
      function mag(s) {
        var a = s.a - bias.a, b = s.b - bias.b, g = s.g - bias.g;
        return Math.sqrt(a * a + b * b + g * g);
      }
      var first = buf[head], last = buf[len - 1];
      if (t1 < first.t || t0 > last.t + cfg.holdMs) return false;
      var peak = Math.max(mag(sampleAt(Math.max(t0, first.t))), mag(sampleAt(Math.min(t1, last.t))));
      var i0 = lowerBound(t0), i, j;
      for (i = i0; i < len && buf[i].t <= t1; i++) peak = Math.max(peak, mag(buf[i]));
      if (peak > cfg.spikeDps) return true;
      // angular acceleration over >= 18 ms baselines
      var s = Math.max(head, i0 - 2);
      for (i = s; i < len - 1 && buf[i].t <= t1; i++) {
        j = i + 1;
        while (j < len - 1 && buf[j].t - buf[i].t < 18) j++;
        var dt = (buf[j].t - buf[i].t) / 1000;
        if (dt <= 0) continue;
        var da = buf[j].a - buf[i].a, db = buf[j].b - buf[i].b, dg = buf[j].g - buf[i].g;
        if (Math.sqrt(da * da + db * db + dg * dg) / dt > cfg.spikeAccel) return true;
      }
      return false;
    }

    // ---- calibration (RLS per image axis) ----------------------------------
    var LAMBDA = 0.998, RNOISE = 0.3, CLIP = 40, OUTLIER_PX = 5, CONVERGED_N = 20;

    function rls(axis, r, e) {
      var Pm = P[axis], t = th[axis], Pr = [0, 0, 0], i, j;
      var lam = (Math.abs(r[0]) + Math.abs(r[1]) > 1) ? LAMBDA : 1;
      for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) Pr[i] += Pm[i][j] * r[j];
      var den = lam * RNOISE + dot3(r, Pr), K = [Pr[0] / den, Pr[1] / den, Pr[2] / den];
      var ec = Math.max(-CLIP, Math.min(CLIP, e));
      for (i = 0; i < 3; i++) t[i] += K[i] * ec;
      var rP = [0, 0, 0];   // r' P
      for (j = 0; j < 3; j++) for (i = 0; i < 3; i++) rP[j] += r[i] * Pm[i][j];
      for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) Pm[i][j] = (Pm[i][j] - K[i] * rP[j]) / lam;
      var tr = Pm[0][0] + Pm[1][1] + Pm[2][2];
      if (tr > 30) for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) Pm[i][j] *= 30 / tr;
    }

    function calibrate(t0, t1, mdx, mdy) {
      cal.calls++;
      if (!isFinite(mdx) || !isFinite(mdy)) return { used: false, why: 'bad measurement' };
      var w = integrate(t0, t1);
      if (!w) return { used: false, why: 'no data' };
      if (quality(w) < 0.5) return { used: false, why: 'gaps' };
      if (spike(t0, t1)) return { used: false, why: 'spike' };
      var r = regressors(w);
      var ex = dot3(th.x, r) - mdx, ey = dot3(th.y, r) - mdy;   // predicted - measured
      if (cal.n >= CONVERGED_N && (Math.abs(ex) > OUTLIER_PX || Math.abs(ey) > OUTLIER_PX)) {
        cal.rejected++;
        if (++cal.streak >= 10) { cal.n = Math.floor(CONVERGED_N / 2); cal.streak = 0; } // model stale: relearn
        return { used: false, why: 'outlier', ex: ex, ey: ey };
      }
      cal.streak = 0;
      var ms = (ex * ex + ey * ey) / 2;
      cal.agree2 = isFinite(cal.agree2) ? 0.95 * cal.agree2 + 0.05 * ms : ms;
      if (Math.abs(r[0]) + Math.abs(r[1]) < 0.8) return { used: true, informative: false, ex: ex, ey: ey };
      rls('x', r, -ex);
      rls('y', r, -ey);
      cal.n++;
      return { used: true, informative: true, ex: ex, ey: ey, n: cal.n };
    }

    // ---- status -------------------------------------------------------------
    function dominant(c) { return Math.abs(c[0]) >= Math.abs(c[1]) ? 0 : 1; }
    function status() {
      var len = buf.length, n = len - head, hz = 0;
      if (n >= 2) {
        var md = medianDt();
        hz = md > 0 ? 1000 / md : 0;
      }
      var kx = dominant(th.x), ky = dominant(th.y);
      var swap = lens.portrait ? (kx === 1 || ky === 0) : (kx === 0 || ky === 1);
      var sg = function (v) { return v < 0 ? -1 : 1; };
      var cx = th.x[kx], cy = th.y[ky];
      return {
        active: listening,
        samples: n,
        hz: hz,
        fov_scale: { x: Math.abs(cx), y: Math.abs(cy) },
        signs: { x: sg(cx), y: sg(cy), swap: swap, roll: priorSigns().roll },
        agree_px: isFinite(cal.agree2) ? Math.sqrt(cal.agree2) : null,
        bias: {
          alpha: bias.a, beta: bias.b, gamma: bias.g, still: bias.known,
          resid_dps: { x: Math.abs(cx) > 1e-6 ? -th.x[2] / cx : 0, y: Math.abs(cy) > 1e-6 ? -th.y[2] / cy : 0 }
        },
        calibrated: cal.n, rejected: cal.rejected, lens: lens.kind, f_px: lens.f
      };
    }

    // ---- lifecycle ----------------------------------------------------------
    function start(opts) {
      opts = opts || {};
      var waitMs = opts.waitMs != null ? opts.waitMs : 1000;
      var DME = env.DeviceMotionEvent;
      if (!DME || typeof env.addEventListener !== 'function') {
        return Promise.resolve({ ok: false, reason: 'DeviceMotionEvent not supported' });
      }
      if (env.isSecureContext === false) {
        return Promise.resolve({ ok: false, reason: 'insecure context (HTTPS required)' });
      }
      var perm;   // requestPermission() is called synchronously inside the tap handler
      try {
        perm = typeof DME.requestPermission === 'function'
          ? Promise.resolve(DME.requestPermission()) : Promise.resolve('granted');
      } catch (ex) { perm = Promise.reject(ex); }
      return perm.then(function (res) {
        if (res !== 'granted') return { ok: false, reason: 'motion permission ' + res };
        stopListening();
        buf = []; head = 0; total = 0; nullEvents = 0; sinceStill = 0;
        bias = { a: 0, b: 0, g: 0, known: false, updates: 0 };
        env.addEventListener('devicemotion', onMotion);
        listening = true;
        if (total > 0 || waitMs <= 0) return { ok: true, reason: '' };
        return new Promise(function (resolve) {
          var st = env.setTimeout || setTimeout, t0 = Date.now();
          (function poll() {
            if (total > 0) return resolve({ ok: true, reason: '' });
            if (Date.now() - t0 >= waitMs) {
              stopListening();
              return resolve({ ok: false, reason: nullEvents ? 'sensor reports no rotationRate' : 'no devicemotion events (no gyro?)' });
            }
            st(poll, 20);
          })();
        });
      }, function (err) {
        return { ok: false, reason: 'permission request failed: ' + (err && err.message || err) };
      });
    }
    function stopListening() {
      if (listening && typeof env.removeEventListener === 'function') env.removeEventListener('devicemotion', onMotion);
      listening = false;
    }
    function stop() { stopListening(); }

    /** Raw rotation-rate samples with t0 <= t <= t1 (performance.now() ms): [[t_ms, alpha, beta, gamma], ...] in deg/s.
     *  The buffer only keeps the last cfg.bufMs, so long recordings must poll this periodically. */
    function samples(t0, t1) {
      var out = [], len = buf.length;
      if (t0 == null) t0 = -Infinity;
      if (t1 == null) t1 = Infinity;
      for (var i = lowerBound(t0); i < len && buf[i].t <= t1; i++) {
        var s = buf[i];
        out.push([Math.round(s.t * 100) / 100, Math.round(s.a * 1000) / 1000, Math.round(s.b * 1000) / 1000, Math.round(s.g * 1000) / 1000]);
      }
      return out;
    }

    return { start: start, stop: stop, samples: samples, setLens: setLens, predict: predict, spike: spike,
             calibrate: calibrate, status: status, configure: configure, _create: create };
  }

  root.Gyro = create(root);
  root.Gyro._create = create;
})(typeof window !== 'undefined' ? window : globalThis);
