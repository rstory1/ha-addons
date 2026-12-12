"use strict";
/* Wave 3 UI: paint view, snow-globe tilt, walk-around scan, "Fix problem bulbs", Home Assistant reactions.
   Loaded after app.js and shares its globals ($, api, run, toast, S, wiz, ...). All URLs are relative. */
(function () {
  const hex2rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const rgb2hex = (c) => "#" + c.map((v) => Math.max(0, Math.min(255, v | 0)).toString(16).padStart(2, "0")).join("");
  const IOS = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const store = { get: (k, d) => { try { const v = localStorage.getItem("treemap." + k); return v == null ? d : v; } catch (e) { return d; } },
                  set: (k, v) => { try { localStorage.setItem("treemap." + k, v); } catch (e) { /* private mode */ } } };

  /* ====================================================================
     PAINT
     ==================================================================== */
  const SWATCHES = ["#ff2d2d", "#ff9329", "#ffe08a", "#33d17a", "#2ec4ff", "#3b5bff", "#b455ff", "#ffffff", "#000000"];
  const P = { open: false, color: store.get("paint.color", "#ff2d2d"), radius: +store.get("paint.radius", 0.1), ptrs: new Map(),
              painting: false, lastSend: 0, lastIdx: -1, pending: -1, timer: 0, inflight: 0, warned: false };
  const SEND_MS = 50;                                     // about 20 requests a second

  function paintSwatches() {
    const box = $("paintSwatches");
    box.replaceChildren(...SWATCHES.map((c) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "sw3" + (c === P.color ? " on" : ""); b.dataset.c = c;
      b.style.background = c; b.setAttribute("role", "radio"); b.setAttribute("aria-checked", String(c === P.color));
      b.setAttribute("aria-label", c === "#000000" ? "Eraser" : "Colour " + c);
      if (c === "#000000") b.textContent = "✕";
      b.onclick = () => setColor(c);
      return b;
    }));
    if (!SWATCHES.includes(P.color)) { /* custom colour: no swatch selected */ }
    $("paintColor").value = /^#[0-9a-f]{6}$/i.test(P.color) ? P.color : "#ff2d2d";
  }
  function setColor(c) { P.color = c; store.set("paint.color", c); paintSwatches(); }
  function dabNow(idx) {
    P.lastSend = performance.now(); P.lastIdx = idx;
    if (P.inflight > 4) return;                           // never queue up behind a slow link
    P.inflight++;
    api("api/paint/brush_led", "POST", { index: idx, radius: P.radius, color: hex2rgb(P.color) })
      .catch((e) => { if (!P.warned) { P.warned = true; toast(friendly(e), "err"); } })
      .finally(() => { P.inflight--; });
  }
  function queueDab(idx) {
    if (idx < 0) return;
    P.pending = idx;
    const wait = SEND_MS - (performance.now() - P.lastSend);
    if (wait <= 0 && !P.timer) { P.pending = -1; dabNow(idx); return; }
    if (!P.timer) P.timer = setTimeout(() => { P.timer = 0; if (P.pending >= 0) { const i = P.pending; P.pending = -1; dabNow(i); } }, Math.max(0, wait));
  }
  function paintDown(e) {
    const cv = e.currentTarget;
    cv.setPointerCapture && cv.setPointerCapture(e.pointerId);
    P.ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (P.ptrs.size === 1) { P.painting = true; queueDab(window.Tree3D.pick(e.clientX, e.clientY)); }
    else P.painting = false;                              // second finger: turn instead of paint
    e.preventDefault();
  }
  function paintMove(e) {
    const p = P.ptrs.get(e.pointerId); if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    if (P.ptrs.size >= 2) {
      // each finger moves half of the shared drag, so use the average motion
      window.Tree3D.rotate((dx / P.ptrs.size) * 0.009, (dy / P.ptrs.size) * 0.006);
    } else if (P.painting) queueDab(window.Tree3D.pick(e.clientX, e.clientY));
  }
  function paintUp(e) {
    P.ptrs.delete(e.pointerId);
    if (P.ptrs.size === 0) { P.painting = false; P.lastIdx = -1; }
  }
  async function openPaint() {
    if (!S || !S.mapped) { toast("Map the tree first.", "err"); return; }
    if (P.open) return;
    try { applyState(await api("api/paint/start", "POST")); } catch (e) { toast(friendly(e), "err"); return; }
    P.open = true; P.warned = false;
    $("paintView").hidden = false;
    document.body.classList.add("painting");
    $("s-brush").value = P.radius; $("o-brush").textContent = P.radius.toFixed(2);
    paintSwatches();
    requestAnimationFrame(() => {
      const cv = $("paintTree");
      window.Tree3D.mount(cv, { getCoords: () => api("api/coords"), getFrame: () => api("api/frame") });
      window.Tree3D.setInput(false); window.Tree3D.hold(true);
      cv.onpointerdown = paintDown; cv.onpointermove = paintMove; cv.onpointerup = paintUp; cv.onpointercancel = paintUp;
    });
  }
  function closePaint() {
    if (!P.open) return;
    P.open = false; clearTimeout(P.timer); P.timer = 0; P.ptrs.clear();
    const cv = $("paintTree");
    cv.onpointerdown = cv.onpointermove = cv.onpointerup = cv.onpointercancel = null;
    if (window.Tree3D) { window.Tree3D.setInput(true); window.Tree3D.hold(false); window.Tree3D.destroy(); }
    $("paintView").hidden = true;
    document.body.classList.remove("painting");
    if (currentTab === "play") mountTree($("tree3d"));
    pollState();
  }
  $("paintBtn").onclick = openPaint;
  $("paintClose").onclick = closePaint;
  $("paintColor").oninput = (e) => setColor(e.target.value);
  $("s-brush").oninput = (e) => { P.radius = +e.target.value; $("o-brush").textContent = P.radius.toFixed(2); store.set("paint.radius", P.radius); };
  $("paintFill").onclick = () => run(() => api("api/paint/fill", "POST", { color: hex2rgb(P.color) }));
  $("paintClear").onclick = () => run(() => api("api/paint/clear", "POST"));

  /* ====================================================================
     SNOW GLOBE TILT
     ==================================================================== */
  const T = { on: false, g: [0, 0, -1], sent: [0, 0, -1], timer: 0, seen: false, watch: 0 };
  const tiltNote = (msg, bad) => { $("tiltNote").textContent = msg; $("tiltNote").className = bad ? "bad" : "muted"; };
  const TILT_HELP = "Hold the phone flat and tip it to pour the snow around the tree. Shake to stir it up.";
  function onMotion(e) {
    const a = e.accelerationIncludingGravity;
    if (!a || a.x == null || a.y == null || a.z == null) return;
    T.seen = true;
    // W3C: the reading points UP (face-up on a table = +z). iOS reports it with the opposite sign.
    const k = IOS ? 1 : -1;                              // gravity in the phone's frame = -reading (iOS: +reading)
    let gx = k * a.x, gy = k * a.y, gz = k * a.z;
    const m = Math.hypot(gx, gy, gz);
    if (m < 3) return;                                   // free fall / bad sample
    gx /= m; gy /= m; gz /= m;
    // flat phone == gravity straight down the tree (0,0,-1); the phone's x/y map onto the tree's x/y
    const s = 0.22;
    T.g = [T.g[0] + (gx - T.g[0]) * s, T.g[1] + (gy - T.g[1]) * s, T.g[2] + (gz - T.g[2]) * s];
  }
  function tiltSend(force) {
    const d = Math.hypot(T.g[0] - T.sent[0], T.g[1] - T.sent[1], T.g[2] - T.sent[2]);
    if (!force && d < 0.015) return;
    T.sent = T.g.slice();
    api("api/effects/params", "POST", { gx: +T.g[0].toFixed(3), gy: +T.g[1].toFixed(3), gz: +T.g[2].toFixed(3) }).catch(() => {});
  }
  async function tiltEnable() {
    if (!window.isSecureContext) {
      tiltNote("Tilt needs the secure HTTPS address (the https://….ts.net one). Open this page from there on your phone.", true);
      return false;
    }
    if (typeof DeviceMotionEvent === "undefined") { tiltNote("This device has no motion sensor.", true); return false; }
    if (typeof DeviceMotionEvent.requestPermission === "function") {    // iOS: must be asked from the tap
      let r = "denied";
      try { r = await DeviceMotionEvent.requestPermission(); } catch (e) { /* denied */ }
      if (r !== "granted") { tiltNote("Motion access was denied. Allow it in Settings > Safari > Motion & Orientation Access, then try again.", true); return false; }
    }
    T.g = [0, 0, -1]; T.sent = [9, 9, 9]; T.seen = false;
    window.addEventListener("devicemotion", onMotion);
    T.timer = setInterval(() => tiltSend(false), 100);     // about 10 requests a second
    T.watch = setTimeout(() => { if (T.on && !T.seen) tiltNote("No motion data is coming from this device.", true); }, 2000);
    tiltNote(TILT_HELP, false);
    return true;
  }
  function tiltDisable() {
    window.removeEventListener("devicemotion", onMotion);
    clearInterval(T.timer); clearTimeout(T.watch); T.timer = 0;
    if (T.on) api("api/effects/params", "POST", { gx: 0, gy: 0, gz: -1 }).catch(() => {});
    T.on = false; $("tiltOn").checked = false;
  }
  $("tiltOn").onchange = async (e) => {
    if (e.target.checked) {
      const ok = await tiltEnable();
      T.on = ok; e.target.checked = ok;
    } else tiltDisable();
  };

  /* ====================================================================
     WALK-AROUND SCAN
     ==================================================================== */
  const WALK_BINS = 24, WALK_MIN_BINS = 10;
  const W = { covered: new Set(), windows: 0, heading: null, headingT: 0, listening: false, finishing: false, n: 0 };
  function renderWalkRing() {
    const svg = $("walkRing");
    const arcs = [];
    const R1 = 92, R0 = 70;
    for (let i = 0; i < WALK_BINS; i++) {
      const a0 = (i * 360 / WALK_BINS - 90 + 1) * Math.PI / 180, a1 = ((i + 1) * 360 / WALK_BINS - 90 - 1) * Math.PI / 180;
      const p = (r, a) => (100 + r * Math.cos(a)).toFixed(1) + " " + (100 + r * Math.sin(a)).toFixed(1);
      arcs.push(`<path d="M${p(R0, a0)} L${p(R1, a0)} A${R1} ${R1} 0 0 1 ${p(R1, a1)} L${p(R0, a1)} A${R0} ${R0} 0 0 0 ${p(R0, a0)}z" class="${W.covered.has(i) ? "cov" : ""}"/>`);
    }
    let needle = "";
    if (W.heading != null) {
      const a = (W.heading - 90) * Math.PI / 180;
      needle = `<line x1="${(100 + 56 * Math.cos(a)).toFixed(1)}" y1="${(100 + 56 * Math.sin(a)).toFixed(1)}" x2="${(100 + 69 * Math.cos(a)).toFixed(1)}" y2="${(100 + 69 * Math.sin(a)).toFixed(1)}" class="needle"/><circle cx="${(100 + 81 * Math.cos(a)).toFixed(1)}" cy="${(100 + 81 * Math.sin(a)).toFixed(1)}" r="5" class="dot"/>`;
    }
    svg.innerHTML = arcs.join("") + needle + '<text x="100" y="53" class="nl">N</text>';
    $("walkCount").textContent = `${W.covered.size} / ${WALK_BINS}`;
    $("walkSub").textContent = W.windows ? `${W.windows} window${W.windows === 1 ? "" : "s"} read` : "headings";
    $("btnWalkFinish").disabled = !(walking && W.covered.size >= WALK_MIN_BINS);
  }
  const compassHeading = (e) => {
    if (e.webkitCompassHeading != null && !isNaN(e.webkitCompassHeading)) return e.webkitCompassHeading;   // iOS
    if (e.alpha == null) return null;
    // direction the back camera points (or the top edge when the phone is flat), clockwise from north
    const r = Math.PI / 180, A = e.alpha * r, B = (e.beta || 0) * r, G = (e.gamma || 0) * r;
    const cA = Math.cos(A), sA = Math.sin(A), cB = Math.cos(B), sB = Math.sin(B), cG = Math.cos(G), sG = Math.sin(G);
    const zx = cG * sA * sB + cA * sG, zy = sA * sG - cA * cG * sB;          // device z axis in earth coords (E, N)
    let vx = -zx, vy = -zy;
    if (Math.hypot(vx, vy) < 0.35) { vx = -cB * sA; vy = cA * cB; }          // flat: use the top edge
    return ((Math.atan2(vx, vy) / r) % 360 + 360) % 360;
  };
  function onOrient(e) {
    const h = compassHeading(e);
    if (h == null) return;
    if (e.type === "deviceorientation" && W.absSeen) return;                 // prefer the absolute event
    if (e.type === "deviceorientationabsolute") W.absSeen = true;
    W.heading = h; W.headingT = performance.now();
  }
  async function walkOrientation() {
    if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
      let r = "denied";
      try { r = await DeviceOrientationEvent.requestPermission(); } catch (e) { /* denied */ }
      if (r !== "granted") throw new Error("Compass access was denied. Allow it in Settings > Safari > Motion & Orientation Access.");
    }
    if (!W.listening) {
      window.addEventListener("deviceorientationabsolute", onOrient, true);
      window.addEventListener("deviceorientation", onOrient, true);
      W.listening = true;
    }
  }
  const walkMsg = (m, cls) => { $("walkMsg").textContent = m; $("walkMsg").className = "muted slot " + (cls || ""); };
  const heading = () => (performance.now() - W.headingT < 1500 ? W.heading : null);
  async function walkStart() {
    gyroBegin();
    if (!window.isSecureContext) { toast("The phone camera needs the HTTPS address."); return; }
    try { await walkOrientation(); } catch (e) { toast(e.message, "err"); return; }
    if (!camOn) { camFailed = false; await startCamera(); if (!camOn) return; }
    gyroLens(); steadyReset();
    await new Promise((r) => setTimeout(r, 250));
    if (heading() == null) {
      walkMsg("No compass reading yet - move the phone a little. (Needs a phone with a compass.)", "warn");
    }
    W.covered = new Set(); W.windows = 0; W.finishing = false;
    walking = true; abortCtl = new AbortController(); setScanUi(true);
    $("btnWalk").hidden = true; $("btnWalkFinish").hidden = false; $("step3Next").disabled = true;
    $("progBar").style.width = "0%"; $("progText").textContent = "Starting...";
    renderWalkRing();
    walkMsg("Walk slowly around the tree. Pause a moment every few steps.");
    const wrap = {
      time: () => api("api/blinkmap/time"),
      start: () => api("api/walk/start", "POST"),
      sample: (p) => api("api/walk/sample", "POST", p),
    };
    const ticker = setInterval(renderWalkRing, 250);
    let res = null, err = null;
    try {
      res = await window.WalkCam.run({ video: $("camVideo"), api: wrap, getHeading: heading, signal: abortCtl.signal, overlayCanvas: $("camOverlay"),
        onProgress: steadyUpdate,
        onStatus: (s) => {
          steadyUpdate(s);
          if (s.phase === "running") $("progText").textContent = `Reading the lights in ${(s.period_ms / 1000).toFixed(1)} s windows`;
          if (s.phase === "window" && !s.ok) walkMsg(s.reason === "moving - hold still" ? "Moving too fast - pause a moment." : "Skipped a window: " + s.reason, "warn");
          if (s.phase === "window" && s.ok) walkMsg(`Read ${s.decoded}/${s.total} lights at ${Math.round(s.heading)}°.`);
        },
        onWindow: (w) => {
          W.windows = w.accepted; (w.bins || []).forEach((b) => W.covered.add(Math.floor(b)));
          $("progBar").style.width = Math.min(100, 100 * W.covered.size / WALK_BINS).toFixed(0) + "%";
          renderWalkRing();
        } });
    } catch (e) { err = e; }
    clearInterval(ticker); steadyReset();
    walking = false; abortCtl = null; setScanUi(false);
    $("btnWalkFinish").hidden = true; $("btnWalk").hidden = false;
    if (W.finishing) { await walkFinish(); }
    else {
      try { await api("api/walk/cancel", "POST"); } catch (e) { /* already gone */ }
      if (err && err.name !== "AbortError") { walkMsg("The walk stopped: " + friendly(err), "bad"); toast(friendly(err), "err"); }
      else walkMsg("Walk stopped.");
      $("progText").textContent = "Stopped";
    }
    renderWalkRing(); renderViewPick(); pollStatus();
  }
  async function walkFinish() {
    $("progText").textContent = "Building the 3D tree...";
    walkMsg("Building the 3D tree from your walk...");
    try {
      const r = await api("api/walk/finish", "POST");
      solved = true;
      $("progBar").style.width = "100%"; $("progText").textContent = "Done";
      walkMsg(`Built ${r.count} lights from ${r.samples} windows.`, "good");
      toast("3D tree built from the walk-around.", "ok");
      pollState(); pollStatus(); fixCheck();
    } catch (e) { walkMsg(friendly(e), "bad"); toast(friendly(e), "err"); }
  }
  $("btnWalk").onclick = walkStart;
  $("btnWalkFinish").onclick = () => { W.finishing = true; $("btnWalkFinish").disabled = true; if (abortCtl) abortCtl.abort(); };

  /* ====================================================================
     FIX PROBLEM BULBS (step 4 of the map wizard)
     ==================================================================== */
  const F = { info: null, scanning: false, abort: null, checkedFor: null, undo: false };
  async function fixCheck() {
    if (!(solved || isMapped())) return;
    $("fixCard").hidden = false;
    $("fixText").textContent = "Checking the map...";
    try { F.info = await api("api/map/touchup/suggest"); } catch (e) { F.info = null; $("fixText").textContent = friendly(e); return; }
    renderFix();
  }
  function renderFix() {
    const i = F.info;
    $("fixCard").hidden = !(solved || isMapped());
    if (!i) return;
    const walk = wiz.mode === "walk", n = i.count;
    $("fixText").textContent = n
      ? `${n} of ${i.total} bulbs look off (broken chain spacing or weak detections).`
      : `All ${i.total} bulbs look good${i.fixable ? `, ${i.fixable} can still be nudged into line` : ""}.`;
    $("btnFixScan").hidden = !n || walk || !window.isSecureContext || F.scanning;
    $("btnFixScan").textContent = `Re-scan ${n} bulb${n === 1 ? "" : "s"} from the ${wiz.view} side`;
    $("btnFixStop").hidden = !F.scanning;
    $("btnFixApply").disabled = F.scanning || !(n || i.fixable);
    $("btnFixUndo").hidden = !F.undo;
  }
  async function fixScan() {
    const i = F.info, v = wiz.view;
    if (!i || !i.count) return;
    if (!(await askConfirm(`Re-scan from the ${v} side?`, `Stand at the ${v} position with the whole tree in view in a dark room. Only the ${i.count} problem bulbs will light, one at a time.`, "Start", false))) return;
    F.scanning = true; renderFix();
    $("fixScanBox").hidden = false; $("fixBar").style.width = "0%"; $("fixProg").textContent = "Starting camera...";
    F.abort = new AbortController();
    let sid = null;
    const wrap = {
      start: async (vw) => { const r = await api("api/map/touchup/start", "POST", { view: vw, only: i.leds }); sid = r.session_id; return r; },
      step: (n) => api("api/phonemap/step", "POST", { session_id: sid, n }),
      finish: (p) => api("api/phonemap/finish", "POST", Object.assign({ session_id: sid }, p)),
      cancel: () => sid ? api("api/phonemap/cancel", "POST", { session_id: sid }) : Promise.resolve(),
    };
    try {
      await window.MapCam.open($("fixVideo"), { facingMode: "environment" });
      await window.MapCam.run({ view: v, api: wrap, threshold: (cfg && +cfg.threshold) || 40, overlayCanvas: $("fixOverlay"), signal: F.abort.signal,
        onProgress: (p) => { $("fixBar").style.width = (100 * p.step / p.steps).toFixed(0) + "%"; $("fixProg").textContent = `Step ${p.step}/${p.steps}`; } });
      $("fixProg").textContent = "Rebuilding the 3D tree...";
      await api("api/solve", "POST", solveBody());
      F.undo = false; toast("Re-scanned and rebuilt.", "ok");
    } catch (e) {
      if (!(e && e.name === "AbortError")) toast(friendly(e), "err");
    } finally {
      try { window.MapCam.close(); } catch (e) { /* ignore */ }
      F.scanning = false; F.abort = null; $("fixScanBox").hidden = true;
    }
    await fixCheck();
  }
  $("btnFixScan").onclick = fixScan;
  $("btnFixStop").onclick = () => run(async () => { if (F.abort) F.abort.abort(); await api("api/stop", "POST"); });
  $("btnFixApply").onclick = () => run(async () => {
    const r = await api("api/map/cleanup/apply", "POST");
    F.undo = !!r.can_undo;
    toast(r.changed ? `Adjusted ${r.changed} bulb${r.changed === 1 ? "" : "s"}.` : "Nothing needed moving.", "ok");
    await fixCheck();
  });
  $("btnFixUndo").onclick = () => run(async () => {
    await api("api/map/cleanup/undo", "POST");
    F.undo = false; toast("Undone.", "ok"); await fixCheck();
  });

  /* ====================================================================
     REACTIONS (Settings)
     ==================================================================== */
  let rx = { list: [], status: null, effects: null };
  const rxActionText = (a) => {
    if (a.type === "flash") return `flash ${rgb2hex(a.color || [255, 255, 255])}${a.pulse ? " (pulse)" : ""} ${a.seconds || 0}s`;
    if (a.type === "preset") { const p = lib.presets.find((x) => x.id === a.preset_id); return `play ${p ? p.name : a.preset_id}`; }
    return `effect ${a.effect}`;
  };
  const rxWhen = (r) => `${r.entity_id} ${r.to_state ? "→ " + r.to_state : "changes"}${r.hold === "while" ? " (while)" : ""}`;
  async function loadReactions() {
    try {
      const [l, st] = await Promise.all([api("api/reactions"), api("api/reactions/status")]);
      rx.list = l.reactions || []; rx.status = st;
    } catch (e) { $("rxStatus").textContent = friendly(e); $("rxStatus").className = "bad rxstat"; return; }
    renderReactions();
  }
  function renderReactions() {
    const st = rx.status && rx.status.watcher, el = $("rxStatus");
    if (!st || !st.enabled) { el.textContent = "Home Assistant: not connected. Reactions work when this runs as the Home Assistant add-on."; el.className = "muted rxstat"; }
    else if (st.connected) { el.textContent = "Home Assistant: connected" + (st.last_event ? ` (last event: ${st.last_event.entity_id})` : ""); el.className = "good rxstat"; }
    else { el.textContent = "Home Assistant: connecting..." + (st.last_error ? " " + st.last_error : ""); el.className = "warn rxstat"; }
    const box = $("rxList");
    if (!rx.list.length) { box.innerHTML = '<div class="muted rxempty">No reactions yet.</div>'; return; }
    box.replaceChildren(...rx.list.map((r) => {
      const d = document.createElement("div");
      d.className = "rxrow" + (r.enabled === false ? " off" : "");
      d.innerHTML = `<div class="tx" role="button" tabindex="0"><b>${esc(r.name)}</b><small>${esc(rxWhen(r))}</small><small>${esc(rxActionText(r.action))}</small></div>
        <button class="small secondary rxtest" type="button">Test</button>
        <button class="sw" role="switch" aria-checked="${r.enabled !== false}" aria-label="Enabled" type="button"></button>`;
      d.querySelector(".tx").onclick = () => rxEditor(r);
      d.querySelector(".rxtest").onclick = () => run(async () => { await api(`api/reactions/${encodeURIComponent(r.id)}/test`, "POST"); toast("Test fired", "ok"); });
      d.querySelector(".sw").onclick = () => run(async () => {
        await api(`api/reactions/${encodeURIComponent(r.id)}`, "PUT", { enabled: r.enabled === false }); await loadReactions();
      });
      return d;
    }));
  }
  async function rxEffects() {
    if (rx.effects) return rx.effects;
    try { rx.effects = (await api("api/effects")).effects.map((e) => e.name); } catch (e) { rx.effects = []; }
    return rx.effects;
  }
  $("rxAdd").onclick = async () => {
    if (!lib.presets.length) await loadLib();
    let tpls = [];
    try { tpls = (await api("api/reactions/templates")).templates || []; } catch (e) { /* custom only */ }
    const sh = openSheet(`<h2>New reaction</h2><p class="muted">Start from a template:</p>
      <div id="rxTpls">${tpls.map((t, i) => `<button class="tplbtn" data-i="${i}" type="button"><b>${esc(t.name)}</b><small>${esc(t.description)}</small></button>`).join("")}
      <button class="tplbtn" data-i="-1" type="button"><b>Custom</b><small>Pick any entity and what the tree does.</small></button></div>
      <button id="rxNo" class="full" type="button">Cancel</button>`);
    sheetResolve = null;
    sh.querySelector("#rxNo").onclick = () => closeSheet(null);
    sh.querySelectorAll(".tplbtn").forEach((b) => b.onclick = () => {
      const t = tpls[+b.dataset.i];
      closeSheet(null);
      rxEditor(t ? Object.assign({}, t.reaction, { _domain: t.entity_domain }) : null);
    });
  };
  async function rxEditor(r) {
    const isNew = !r || !r.id;
    const e = Object.assign({ name: "", entity_id: "", to_state: "on", hold: "timed", cooldown_s: 10, only_when_on: true, enabled: true,
      action: { type: "flash", color: [255, 255, 255], seconds: 3, pulse: false } }, r || {});
    const a = Object.assign({ type: "flash", color: [255, 255, 255], seconds: 3, pulse: false }, e.action);
    const effs = await rxEffects();
    const sh = openSheet(`<h2>${isNew ? "New reaction" : "Edit reaction"}</h2>
      <label>Name<input id="rxName" type="text" maxlength="80" value="${esc(e.name)}" placeholder="Doorbell flash"></label>
      <label>When this entity changes
        <input id="rxEnt" type="text" value="${esc(e.entity_id)}" placeholder="Search or type, e.g. binary_sensor.front_door" autocapitalize="off" autocorrect="off" spellcheck="false" autocomplete="off"></label>
      <div id="rxEntList" class="entlist"></div>
      <div class="grid2">
        <label>To state<input id="rxTo" type="text" value="${esc(e.to_state)}" placeholder="on" autocapitalize="off" autocorrect="off" spellcheck="false"></label>
        <label>Hold<select id="rxHold"><option value="timed">For a set time</option><option value="while">While it matches</option></select></label>
      </div>
      <p class="muted" style="margin-top:-2px">Several states: separate with commas (snowy,snowy-rainy). Leave empty for any change.</p>
      <label>Then the tree will<select id="rxType"><option value="flash">Flash a colour</option><option value="preset">Play a preset</option><option value="effect">Play an effect</option></select></label>
      <div id="rxFlash"><div class="grid2"><label>Colour<input id="rxColor" type="color" value="${rgb2hex(a.color || [255, 255, 255])}"></label>
        <label class="check"><input id="rxPulse" type="checkbox"${a.pulse ? " checked" : ""}> Pulse</label></div></div>
      <div id="rxPreset" hidden><label>Preset<select id="rxPresetSel">${lib.presets.map((p) => `<option value="${esc(p.id)}">${esc((p.icon || "") + " " + p.name)}</option>`).join("")}</select></label></div>
      <div id="rxEffect" hidden><label>Effect<select id="rxEffSel">${effs.map((n) => `<option>${esc(n)}</option>`).join("")}</select></label></div>
      <div class="grid2">
        <label id="rxSecL">Seconds<input id="rxSec" type="number" min="0" max="3600" step="any" inputmode="decimal" value="${esc(a.seconds != null ? a.seconds : 3)}"></label>
        <label>Cooldown (s)<input id="rxCool" type="number" min="0" max="86400" step="any" inputmode="decimal" value="${esc(e.cooldown_s)}"></label>
      </div>
      <label class="check"><input id="rxOnly" type="checkbox"${e.only_when_on !== false ? " checked" : ""}> Only when the tree is on</label>
      <div class="row"><button id="rxCancel" type="button">Cancel</button><button id="rxSave" class="primary" type="button">Save</button></div>
      ${isNew ? "" : '<div class="row"><button id="rxTest" class="secondary" type="button">Test</button><button id="rxDel" class="danger" type="button">Delete</button></div>'}`);
    sheetResolve = null;
    const $s = (id) => sh.querySelector("#" + id);
    $s("rxHold").value = e.hold; $s("rxType").value = a.type;
    if (a.type === "preset" && a.preset_id) $s("rxPresetSel").value = a.preset_id;
    if (a.type === "effect" && a.effect) $s("rxEffSel").value = a.effect;
    const vis = () => {
      const t = $s("rxType").value;
      $s("rxFlash").hidden = t !== "flash"; $s("rxPreset").hidden = t !== "preset"; $s("rxEffect").hidden = t !== "effect";
      $s("rxSecL").style.visibility = $s("rxHold").value === "while" ? "hidden" : "";
    };
    $s("rxType").onchange = vis; $s("rxHold").onchange = vis; vis();
    // entity picker
    let ents = null;
    const drawEnts = () => {
      const q = $s("rxEnt").value.trim().toLowerCase(), list = $s("rxEntList");
      if (ents == null) { list.innerHTML = '<div class="muted">Loading entities...</div>'; return; }
      if (!ents.enabled) { list.innerHTML = '<div class="muted">The entity list needs a Home Assistant connection. You can still type an entity id (a glob like binary_sensor.* works too).</div>'; return; }
      const hit = ents.entities.filter((x) => !q || x.id.toLowerCase().includes(q) || (x.friendly_name || "").toLowerCase().includes(q)).slice(0, 40);
      list.replaceChildren(...(hit.length ? hit : [Object.assign(document.createElement("div"), { className: "muted", textContent: "No matching entities." })]).map((x) => {
        if (x instanceof HTMLElement) return x;
        const b = document.createElement("button");
        b.type = "button"; b.className = "entopt";
        b.innerHTML = `<b>${esc(x.friendly_name)}</b><small>${esc(x.id)} · ${esc(x.state)}</small>`;
        b.onclick = () => { $s("rxEnt").value = x.id; if (!$s("rxName").value) $s("rxName").value = x.friendly_name; list.replaceChildren(); };
        return b;
      }));
    };
    $s("rxEnt").oninput = drawEnts;
    $s("rxEnt").onfocus = drawEnts;
    if (e._domain && !e.entity_id) $s("rxEnt").value = e._domain + ".";
    api("api/reactions/entities").then((x) => { ents = x; if (document.activeElement === $s("rxEnt")) drawEnts(); }).catch(() => { ents = { enabled: false, entities: [] }; });
    const body = () => {
      const type = $s("rxType").value, hold = $s("rxHold").value, secs = hold === "while" ? 0 : (parseFloat($s("rxSec").value) || 0);
      const act = { type, seconds: secs };
      if (type === "flash") { act.color = hex2rgb($s("rxColor").value); act.pulse = $s("rxPulse").checked; }
      else if (type === "preset") act.preset_id = $s("rxPresetSel").value;
      else act.effect = $s("rxEffSel").value;
      return { name: $s("rxName").value.trim() || "Reaction", entity_id: $s("rxEnt").value.trim(), to_state: $s("rxTo").value.trim(), hold,
        cooldown_s: parseFloat($s("rxCool").value) || 0, only_when_on: $s("rxOnly").checked, enabled: e.enabled !== false, action: act };
    };
    $s("rxCancel").onclick = () => closeSheet(null);
    $s("rxSave").onclick = () => run(async () => {
      const b = body();
      if (!b.entity_id) { toast("Pick an entity first."); return; }
      if (isNew) await api("api/reactions", "POST", b); else await api(`api/reactions/${encodeURIComponent(e.id)}`, "PUT", b);
      closeSheet(null); toast("Reaction saved", "ok"); await loadReactions();
    });
    if (!isNew) {
      $s("rxTest").onclick = () => run(async () => {
        await api(`api/reactions/${encodeURIComponent(e.id)}`, "PUT", body());
        await api(`api/reactions/${encodeURIComponent(e.id)}/test`, "POST"); toast("Test fired", "ok");
      });
      $s("rxDel").onclick = async () => {
        closeSheet(null);
        if (!(await askConfirm("Delete reaction?", `"${e.name}" will be removed.`))) return;
        run(async () => { await api(`api/reactions/${encodeURIComponent(e.id)}`, "DELETE"); await loadReactions(); });
      };
    }
  }
  setInterval(() => { if (!document.hidden && currentTab === "settings") loadReactions(); }, 6000);

  /* ====================================================================
     hooks called from app.js
     ==================================================================== */
  function onState(st) {
    $("paintBtn").disabled = !(st && st.mapped);
    const snow = !!(st && st.power && st.current && st.current.kind === "preset" && st.current.id === "snow-globe");
    $("tiltCard").hidden = !snow;
    if (!snow && T.on) tiltDisable();
    if (!snow && !$("tiltCard").hidden) $("tiltCard").hidden = true;
    if (snow && !T.on && !window.isSecureContext) tiltNote("Tilt needs the secure HTTPS address (the https://….ts.net one). Open this page from there on your phone.", true);
  }
  function onWizard() {
    if (wiz.step === 4 && F.checkedFor !== wiz.step + ":" + (solved || isMapped())) {
      F.checkedFor = wiz.step + ":" + (solved || isMapped());
      if (solved || isMapped()) fixCheck();
    }
    if (wiz.step !== 4) F.checkedFor = null;
    if (wiz.step === 3 && wiz.mode === "walk") renderWalkRing();
  }
  window.Wave3 = { onState, onWizard, loadReactions, fixCheck, renderWalkRing,
    _paint: P, _walk: W, _renderFix: renderFix };
})();
