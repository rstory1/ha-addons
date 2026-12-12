"use strict";
/* Dev-only API mock. Active only when the page URL has ?mock=1. Stubs the Wave 2 endpoints with sample data so the UI
   can be reviewed before the backend has them; any other URL falls through to the real fetch. */
(function () {
  if (!/[?&]mock=1\b/.test(location.search)) return;
  const realFetch = window.fetch.bind(window);
  const P = (id, name, icon, extra) => Object.assign({ id, name, icon, kind: "effect", builtin: true, favorite: false, brightness: 0.6 }, extra || {});
  const presets = [
    P("classic-warm-white", "Classic warm white", "🕯️", { favorite: true }), P("warm-twinkle", "Warm twinkle", "✨", { kind: "scene", favorite: true }),
    P("multicolor-classic", "Multicolor classic", "🎄", { kind: "scene" }), P("red-green-alternating", "Red / green", "🔴", { kind: "scene" }),
    P("gold-shimmer", "Gold shimmer", "🌟", { kind: "scene" }), P("icy-blue", "Icy blue", "🧊", { kind: "scene" }),
    P("snowfall", "Snowfall", "❄️", { kind: "scene", favorite: true }), P("fireplace-glow", "Fireplace glow", "🔥", { kind: "scene" }),
    P("rainbow-spin", "Rainbow spin", "🌈"), P("candy-cane-spiral", "Candy cane spiral", "🍭"), P("party", "Party", "🎉", { kind: "scene" }),
    P("aurora", "Aurora", "🌌", { kind: "scene" }), P("my-1", "Porch night", "🎬", { kind: "scene", builtin: false }),
  ];
  const playlists = [{ id: "pl1", name: "Evening mix", shuffle: false, items: [{ preset_id: "warm-twinkle", seconds: 120 }, { preset_id: "snowfall", seconds: 90 }] }];
  let schedules = [
    { id: "s1", name: "Evenings", enabled: true, days: [0, 1, 2, 3, 4, 5, 6], on: { type: "sunset", offset_min: -15 }, off: { type: "time", time: "23:00", offset_min: 0 }, target: { preset_id: "warm-twinkle" } },
    { id: "s2", name: "Weekend show", enabled: false, days: [4, 5], on: { type: "time", time: "18:30", offset_min: 0 }, off: { type: "sunrise", offset_min: 0 }, target: { playlist_id: "pl1" } },
  ];
  const state = { power: true, current: { kind: "preset", id: "warm-twinkle", name: "Warm twinkle" }, brightness: 0.65, speed: 1, preview_only: false, mapped: true, mqtt: "connected", playlist: null,
    next_event: { time: new Date(Date.now() + 3 * 3600e3).toISOString(), action: "off", schedule_name: "Evenings" } };
  const status = { mode: "idle", progress: { done: 0, total: 0, detected: 0, view: "", label: "", eta_s: null }, fps: 15, effect: null, params: { brightness: 0.65, speed: 1, gamma: 2.2, color: [255, 147, 41] }, last_error: null,
    views: { front: { exists: true, detected: 241, total: 300, modified: 1 }, right: { exists: true, detected: 228, total: 300, modified: 2 }, back: { exists: false, detected: 0, total: 0 }, left: { exists: false, detected: 0, total: 0 } },
    refine: null, has_coords: true, n_nodes: 2 };
  const config = { nodes: [{ name: "A", ip: "192.168.1.50", count: 150 }, { name: "B", ip: "192.168.1.51", count: 150 }], camera_index: 0, udp_port: 21324, settle_ms: 250, threshold: 40, rotate: 0, scan_mode: "gray",
    llm_model: "claude-sonnet-5-5", location: { lat: 41.6611, lon: -91.5302, tz: "America/Chicago" }, mqtt: { enabled: true }, default_preset: "classic-warm-white" };
  const N = 300, pts = [];
  for (let i = 0; i < N; i++) {
    const t = i / N, z = t * 2, r = (1 - t) * 0.9 + 0.05, a = i * 0.9;
    pts.push({ node: i < 150 ? "A" : "B", index: i % 150, x: r * Math.cos(a), y: r * Math.sin(a), z, interp: false });
  }
  let tick = 0;
  function frame() {
    tick++; const b = new Uint8Array(N * 3);
    for (let i = 0; i < N; i++) {
      const k = (Math.sin(tick * 0.15 + i * 0.7) + 1) / 2, c = state.power ? 1 : 0;
      b[i * 3] = c * (200 + 55 * k) | 0; b[i * 3 + 1] = c * (130 + 60 * k) | 0; b[i * 3 + 2] = c * (40 + 30 * (1 - k)) | 0;
    }
    let s = ""; for (let i = 0; i < b.length; i++) s += String.fromCharCode(b[i]);
    return { seq: tick, n: N, rgb_b64: btoa(s) };
  }
  let sid = 0;
  const setCur = (id) => { const p = presets.find((x) => x.id === id); state.current = { kind: "preset", id, name: p ? p.name : id }; state.power = true; state.playlist = null; };
  const routes = {
    "GET state": () => state, "POST power": (b) => { state.power = !!b.on; return state; }, "POST handback": () => { state.power = true; state.playlist = null; return state; },
    "GET presets": () => ({ presets, playlists }), "POST presets": (b) => { const p = P("u" + Date.now(), b.name || "New", "🎬", { kind: "scene", builtin: false }); presets.push(p); return p; },
    "POST preview_only": (b) => { state.preview_only = !!b.on; return state; },
    "GET frame": () => frame(), "GET coords": () => ({ nodes: ["A", "B"], colors: ["#f00", "#0f0"], points: pts }),
    "GET schedules": () => ({ schedules }), "POST schedules": (b) => { const s = Object.assign({ id: "s" + Date.now() }, b); schedules.push(s); return s; },
    "GET config": () => config, "POST config": (b) => Object.assign(config, b), "GET status": () => status,
    "POST test_nodes": () => ({ nodes: [{ name: "A", ip: "192.168.1.50", ok: true, version: "0.15.0", count: 150, count_match: true, configured_count: 150, rgbw: false }, { name: "B", ip: "192.168.1.51", ok: true, version: "0.15.0", count: 150, count_match: true, configured_count: 150, rgbw: false }] }),
    "POST scan": () => ({ devices: [] }), "POST find_camera": () => ({ cameras: [] }), "POST stop": () => ({ ok: true }), "POST clear_error": () => ({ ok: true }),
    "GET llm/key": () => ({ set: true, hint: "...a1b2", source: "file" }), "GET effects": () => ({ effects: [{ name: "twinkle", description: "Random sparkles" }, { name: "sweep", description: "Rising band" }], params: status.params }),
    "POST effects/params": (b) => { if (b.brightness != null) state.brightness = b.brightness; if (b.speed != null) state.speed = b.speed; return status.params; },
    "GET scenes": () => ({ scenes: [] }), "GET scene/current": () => ({ prompt: "", recipe: { name: "Warm twinkle", layers: [] } }),
    "POST scene/generate": (b) => ({ recipe: { name: "Snowy gold", description: b.prompt }, warnings: [] }),
    "POST blinkmap/start": () => ({ session_id: "mockblink", t0_epoch_ms: Date.now() + 3000, groups: 3, symbol_ms: 100 }),
    "POST blinkmap/replay": (b) => ({ t0_epoch_ms: Date.now() + 2000, group: b.group, session_id: b.session }),
    "POST blinkmap/finish": () => ({ found: 162, total: 300, saved: true, info: { low_conf: 3, replays: 1 } }),
    "POST phonemap/start": () => ({ session_id: "mock" + (++sid), steps_total: 6, settle_ms: 150, leds_total: 300 }),
    "POST solve": () => ({ count: 300, views_used: ["front", "right"], nodes: [{ node: "A", leds: 150, seen_1plus: 140, seen_2plus: 120, interpolated: 10, never_seen: 0 }, { node: "B", leds: 150, seen_1plus: 138, seen_2plus: 118, interpolated: 12, never_seen: 0 }] }),
  };

  /* recordings / test sets / offline decode mock */
  const recs = [
    { rec_id: "20261211-193012-front-a1b2", view: "front", mode: "blink", bytes: 84.2e6 | 0, created: "2026-12-11T19:30:12-06:00", done: true, pinned: false, testset_id: null, live_found: 162, offline_found: 188 },
    { rec_id: "20261211-192200-front-c3d4", view: "front", mode: "classic", bytes: 61.5e6 | 0, created: "2026-12-11T19:22:00-06:00", done: true, pinned: true, testset_id: "ts_mock1", live_found: 241, offline_found: null },
    { rec_id: "20261210-201500-right-e5f6", view: "right", mode: "blink", bytes: 79.9e6 | 0, created: "2026-12-10T20:15:00-06:00", done: true, pinned: false, testset_id: null, live_found: 118, offline_found: null },
  ];
  const testsets = [{ id: "ts_mock1", view: "front", notes: "porch, 6 ft", created: Date.now() / 1000 - 86400, status: "final", recordings: { blink: recs[0].rec_id, classic: recs[1].rec_id }, n_gt: 241,
    scores: { live: { correct: 150, n_gt: 241, recall: 0.62, wrong: 3, rms_px: 2.4, per_group: {} } },
    alignment: { dx: 1.5, dy: -0.5, method: "phase_corr" }, summary: { n_gt: 241, frame_w: 1080, frame_h: 1920, alignment: { dx: 1.5, dy: -0.5, method: "phase_corr" },
      scores: { live: { correct: 150, n_gt: 241, recall: 0.62, wrong: 3, rms_px: 2.4, per_group: {} } } } },
    { id: "ts_mock2", view: "right", notes: "", created: Date.now() / 1000 - 3600, status: "open", recordings: { blink: null, classic: null } }];
  let offTick = 0;
  routes["GET recordings"] = () => recs;
  routes["GET testsets"] = () => ({ testsets });
  routes["POST testsets"] = (b) => { const t = { id: "ts_new", view: b.view, notes: b.notes || "", created: Date.now() / 1000, status: "open", recordings: { blink: null, classic: null } }; testsets.push(t); return { testset_id: t.id, view: t.view }; };
  window.fetch = async function (url, opt) {
    const u = new URL(url, location.href), m = (opt && opt.method) || "GET", tail = u.pathname.replace(/^.*\/api\//, "");
    if (!/\/api\//.test(u.pathname)) return realFetch(url, opt);
    const body = opt && opt.body ? JSON.parse(opt.body) : {};
    let key = m + " " + tail, out;
    let mm;
    if ((mm = /^POST presets\/([^/]+)\/play$/.exec(key))) { setCur(decodeURIComponent(mm[1])); out = state; }
    else if ((mm = /^POST presets\/([^/]+)\/favorite$/.exec(key))) { const p = presets.find((x) => x.id === mm[1]); if (p) p.favorite = !!body.favorite; out = p; }
    else if ((mm = /^POST playlists\/([^/]+)\/play$/.exec(key))) { state.playlist = { playlist_id: mm[1], index: 0, preset_id: "warm-twinkle", remaining_s: 100 }; out = state; }
    else if (key === "POST playlists/stop") { state.playlist = null; out = state; }
    else if ((mm = /^PUT schedules\/(.+)$/.exec(key))) { const s = schedules.find((x) => x.id === mm[1]); Object.assign(s, body); out = s; }
    else if ((mm = /^GET testsets\/([^/]+)$/.exec(key))) { out = testsets.find((x) => x.id === mm[1]); if (!out) return new Response(JSON.stringify({ detail: "No such test set." }), { status: 404 }); }
    else if ((mm = /^DELETE testsets\/([^/]+)$/.exec(key))) { const i = testsets.findIndex((x) => x.id === mm[1]); if (i >= 0) testsets.splice(i, 1); out = { ok: true }; }
    else if ((mm = /^POST recordings\/([^/]+)\/pin$/.exec(key))) { const r = recs.find((x) => x.rec_id === mm[1]); if (r) r.pinned = !!body.pinned; out = { rec_id: mm[1], pinned: !!body.pinned }; }
    else if ((mm = /^DELETE recordings\/([^/]+)$/.exec(key))) { const i = recs.findIndex((x) => x.rec_id === mm[1]); if (i >= 0) recs.splice(i, 1); out = { ok: true }; }
    else if ((mm = /^GET offline\/([^/]+)\/status$/.exec(key))) { offTick = Math.min(offTick + 1, 100); out = offTick >= 4 ? { state: "done", progress: 1, found: 188 } : { state: "running", progress: offTick / 4, message: "decoding group " + offTick }; }
    else if ((mm = /^POST offline\/([^/]+)\/run$/.exec(key))) { offTick = 0; const r = recs.find((x) => x.rec_id === mm[1]); if (r) r.offline_found = 188; out = { ok: true }; }
    else if (/^POST offline\/[^/]+\/apply$/.test(key)) out = { ok: true, found: 188 };
    else if (/^(PUT|DELETE|POST) (presets|playlists|schedules)/.test(key)) out = {};
    else if (/^POST phonemap\/step$/.test(key)) { const n = body.n; out = n === 0 ? { step: 0, kind: "dark", leds: "all_off" } : n === 1 ? { step: 1, kind: "mask", leds: "all_on" } : { step: n, kind: "par", leds: [{ node: 0, index: n, color: [255, 0, 0] }, { node: 0, index: n + 50, color: [0, 255, 0] }, { node: 0, index: n + 100, color: [0, 0, 255] }] }; }
    else if (/^POST phonemap\/(finish|cancel)$/.test(key)) out = { ok: true, csv: "mock.csv", rows: 300 };
    else if (routes[key]) out = routes[key](body);
    else return new Response(JSON.stringify({ detail: "mock: not implemented " + key }), { status: 404, headers: { "Content-Type": "application/json" } });
    return new Response(JSON.stringify(out), { status: 200, headers: { "Content-Type": "application/json" } });
  };
  /* mocked camera + BlinkCam: cycles steady / amber / red / replaying so the scan UI can be reviewed without a phone.
     ?mock=1&hold=green|amber|red|replay freezes one state (for screenshots). */
  const hold = (/[?&]hold=(\w+)/.exec(location.search) || [])[1];
  function installCam() {
    if (window.MapCam) {
      window.MapCam.open = async (v) => { v.style.background = "linear-gradient(#10261a,#050d08)"; return { width: 1920, height: 1080, deviceId: "mock", kind: "wide", name: "Wide (1x)", cameras: [{ deviceId: "mock", name: "Wide (1x)" }], desc: "1920×1080 · Wide (1x)" }; };
      window.MapCam.current = () => ({ kind: "wide", width: 1920, height: 1080 });
      window.MapCam.close = () => {};
    }
    window.BlinkCam = { run: async (o) => {
      const states = hold ? [hold] : ["green", "green", "amber", "red", "replay", "green"];
      let i = 0;
      await o.api.start(o.view);
      for (let k = 0; k < (hold ? 1e6 : 18); k++) {
        if (o.signal && o.signal.aborted) { const e = new Error("aborted"); e.name = "AbortError"; throw e; }
        const st = states[i++ % states.length], rp = st === "replay";
        const steady = rp ? "red" : st;
        o.onProgress({ phase: "sampling", frac: (k + 1) / 18, group: k % 3, groups: 3, candidates: 120 + k, steady,
          drift_px: { green: 0.8, amber: 3.4, red: 9.7 }[steady], gyro: true, replaying_group: rp ? 1 : null });
        await new Promise((r) => setTimeout(r, hold ? 400 : 700));
      }
      const res = await o.api.finish({ view: o.view, tracks: [] });
      return { found: res.found, total: res.total, saved: true, ms: 12000, replays: 1, notes: [] };
    } };
  }
  if (window.MapCam && document.readyState !== "loading") installCam(); else document.addEventListener("DOMContentLoaded", installCam);
  window.addEventListener("load", installCam);
  console.info("dev_mock active");
})();
