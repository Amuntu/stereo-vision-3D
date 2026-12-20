// STEREO//SCAN control center - front end
import * as THREE from "three";
import { OrbitControls } from "/ui/vendor/OrbitControls.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
let STATE = null;
let selected = localStorage.getItem("scan.selected") || null;
let viewMode = "standby";            // standby | live | result
let matMode = "color";
let lastLiveVersion = -1;
let liveTotal = 0;

// =====================================================================================
//  API helpers
// =====================================================================================
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  if (r.status === 204) throw new Error("no content yet");
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.arrayBuffer();
  if (!r.ok) throw new Error((data && data.error) || r.statusText);
  return data;
}
function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast on" + (err ? " err" : "");
  clearTimeout(t._h); t._h = setTimeout(() => (t.className = "toast"), err ? 7000 : 3200);
}
async function act(fn, okMsg) {
  try { await fn(); if (okMsg) toast(okMsg); } catch (e) { toast(e.message, true); }
}

// =====================================================================================
//  3D viewer
// =====================================================================================
const canvas = $("#gl");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.outputColorSpace = THREE.SRGBColorSpace;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 1, 1, 8000);
camera.up.set(0, 0, 1);
camera.position.set(260, -200, 170);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true; controls.dampingFactor = 0.08;
controls.target.set(0, 0, 45);
// viewpoint: the model is shown from where the scanner's camera looks at it (X = towards the
// cameras in the object frame). In live mode the view follows the turning object like the
// photo inset, until you orbit yourself; FIT returns to the front view.
let viewCam = null, userMoved = false, followAz = null;
controls.addEventListener("start", () => { userMoved = true; followAz = null; });

scene.add(new THREE.HemisphereLight(0xcfe8ff, 0x0b1218, 1.6));
const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(200, -300, 400); scene.add(key);
const rim = new THREE.DirectionalLight(0x3fd0ff, 1.2); rim.position.set(-300, 250, 150); scene.add(rim);

// floor grid (XY plane, Z up) + turntable ring + axis
const grid = new THREE.GridHelper(400, 40, 0x1d8fb8, 0x13212c);
grid.rotation.x = Math.PI / 2; grid.material.transparent = true; grid.material.opacity = 0.55; scene.add(grid);
const ringGeo = new THREE.RingGeometry(88, 90, 128);
const ring = new THREE.Mesh(ringGeo, new THREE.MeshBasicMaterial({ color: 0x3fd0ff, transparent: true, opacity: 0.45, side: THREE.DoubleSide }));
scene.add(ring);
const ticks = new THREE.Group();
for (let i = 0; i < 36; i++) {
  const a = (i / 36) * Math.PI * 2, r0 = i % 9 === 0 ? 92 : 94, r1 = 99;
  const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(Math.cos(a) * r0, Math.sin(a) * r0, 0), new THREE.Vector3(Math.cos(a) * r1, Math.sin(a) * r1, 0)]);
  ticks.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0x1d8fb8 })));
}
scene.add(ticks);
const axisLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, -5), new THREE.Vector3(0, 0, 220)]),
  new THREE.LineDashedMaterial({ color: 0x3fd0ff, dashSize: 4, gapSize: 3, transparent: true, opacity: 0.6 }));
axisLine.computeLineDistances(); scene.add(axisLine);
// scanning sweep (visible in live mode)
const sweep = new THREE.Mesh(new THREE.RingGeometry(60, 61.2, 96),
  new THREE.MeshBasicMaterial({ color: 0x3fd0ff, transparent: true, opacity: 0.0, side: THREE.DoubleSide }));
scene.add(sweep);

const materials = {
  color: new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75, metalness: 0.05 }),
  solid: new THREE.MeshStandardMaterial({ color: 0xa9bccd, roughness: 0.55, metalness: 0.15 }),
  wire: new THREE.MeshBasicMaterial({ color: 0x3fd0ff, wireframe: true, transparent: true, opacity: 0.55 }),
  xray: new THREE.MeshBasicMaterial({ color: 0x3fd0ff, transparent: true, opacity: 0.16, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }),
};
let currentSource = "";
let measuring = false, pending = null, measures = [], downAt = null;   // measuring tool state
let model = null, edges = null, boxHelper = null, showBox = false, spin = false, fitted = false, wasGhost = true;

function decodeMesh(buf) {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "MSH1") throw new Error("bad mesh data");
  const nv = dv.getUint32(4, true), nf = dv.getUint32(8, true);
  let off = 12;
  const V = new Float32Array(buf, off, nv * 3); off += nv * 12;
  const C = new Uint8Array(buf, off, nv * 3); off += Math.ceil((nv * 3) / 4) * 4;
  const F = new Uint32Array(buf, off, nf * 3);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(V), 3));
  const col = new Float32Array(nv * 3);
  for (let i = 0; i < nv * 3; i++) col[i] = Math.pow(C[i] / 255, 2.2);     // sRGB -> linear
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(F), 1));
  g.computeVertexNormals();
  g.computeBoundingBox(); g.computeBoundingSphere();
  return g;
}

function setModel(geo, ghost = false) {
  if (model && !ghost && typeof clearMeasures === "function" && model.userData.source !== currentSource) clearMeasures();
  if (model) { scene.remove(model); model.geometry.dispose(); }
  if (edges) { scene.remove(edges); edges.geometry.dispose(); edges = null; }
  model = new THREE.Mesh(geo, ghost ? materials.xray : materials[matMode]);
  model.userData.source = currentSource;
  scene.add(model);
  if (ghost) {
    edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 35), new THREE.LineBasicMaterial({ color: 0x3fd0ff, transparent: true, opacity: 0.35 }));
    scene.add(edges);
  }
  updateBox();
  $("#vp-empty").style.display = "none";
  if (!fitted) { fit(); fitted = true; }
}
function updateBox() {
  if (boxHelper) { scene.remove(boxHelper); boxHelper = null; }
  if (showBox && model) {
    boxHelper = new THREE.Box3Helper(model.geometry.boundingBox, 0xffb547);
    scene.add(boxHelper);
  }
}
function frontDir(c) {
  // direction from the model centre to the scanner camera (its real elevation), else a 20 deg front view
  if (viewCam) {
    const v = new THREE.Vector3(viewCam[0], viewCam[1], viewCam[2]).sub(c);
    const hor = Math.hypot(v.x, v.y);
    if (hor > 1) {
      const el = Math.max(0.18, Math.min(0.8, v.z / hor));      // never exactly edge-on
      return new THREE.Vector3(v.x / hor, v.y / hor, el).normalize();
    }
  }
  return new THREE.Vector3(1, 0, 0.36).normalize();
}
function fit(resetFollow = true) {
  if (!model) return;
  const s = model.geometry.boundingSphere;
  const c = s.center.clone();
  const d = s.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.5;
  const dir = frontDir(c);
  camera.position.copy(c.clone().add(dir.multiplyScalar(d)));
  controls.target.copy(c);
  if (resetFollow) { userMoved = false; followAz = null; }
  ring.scale.setScalar(Math.max(0.5, (s.radius * 1.25) / 90));
  ticks.scale.copy(ring.scale);
}
function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / r.height; camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
let t0 = performance.now();
function loop() {
  const t = (performance.now() - t0) / 1000;
  if (spin && model) { model.rotation.z += 0.004; if (edges) edges.rotation.z = model.rotation.z; if (model2) model2.rotation.z = model.rotation.z; }
  if (viewMode === "live") {
    ring.rotation.z = t * 0.4; ticks.rotation.z = t * 0.4;
    const h = model ? model.geometry.boundingBox.max.z : 100;
    sweep.position.z = ((Math.sin(t * 1.3) + 1) / 2) * h; sweep.material.opacity = 0.5;
    sweep.scale.copy(ring.scale);
  } else { sweep.material.opacity = 0.0; }
  if (followAz !== null && !userMoved && model) {
    // glide around the vertical axis to the current camera direction (shortest way)
    const off = camera.position.clone().sub(controls.target);
    const az = Math.atan2(off.y, off.x);
    let dA = followAz - az; dA = Math.atan2(Math.sin(dA), Math.cos(dA));
    if (Math.abs(dA) < 0.002) followAz = null;
    else {
      const a = az + dA * 0.12, hor = Math.hypot(off.x, off.y);
      camera.position.set(controls.target.x + hor * Math.cos(a), controls.target.y + hor * Math.sin(a), camera.position.z);
    }
  }
  controls.update();
  renderer.render(scene, camera);
  if (measures.length) updateLabels();
  requestAnimationFrame(loop);
}
resize(); loop();

$$(".toolbar [data-mat]").forEach((b) => b.addEventListener("click", () => {
  matMode = b.dataset.mat;
  $$(".toolbar [data-mat]").forEach((x) => x.classList.toggle("on", x === b));
  if (model && model.material !== materials.xray) model.material = materials[matMode];
  else if (model && viewMode !== "live") model.material = materials[matMode];
  if (model2) model2.material = materials[matMode];
}));
$("#tb-fit").onclick = () => fit(true);
$("#tb-box").onclick = (e) => { showBox = !showBox; e.target.classList.toggle("on", showBox); updateBox(); };
$("#tb-spin").onclick = (e) => { spin = !spin; e.target.classList.toggle("on", spin); };

// working volume: where objects can be reconstructed with the current min/max settings
let volGroup = null, showVol = true, volKey = "";
function drawVolume(v) {
  const key = v && v.corners ? JSON.stringify(v.corners) : "";
  if (key === volKey && volGroup) { volGroup.visible = showVol; return; }
  volKey = key;
  if (volGroup) { scene.remove(volGroup); volGroup.traverse((o) => o.geometry && o.geometry.dispose()); volGroup = null; }
  if (!v || !v.corners) return;
  const c = v.corners.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
  const E = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  const pts = []; E.forEach(([a, b]) => pts.push(c[a], c[b]));
  volGroup = new THREE.Group();
  volGroup.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineDashedMaterial({ color: 0x3fd0ff, dashSize: 6, gapSize: 4, transparent: true, opacity: 0.55 })));
  volGroup.children[0].computeLineDistances();
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(2 * v.radius, 2 * v.radius),
    new THREE.MeshBasicMaterial({ color: 0x3fd0ff, transparent: true, opacity: 0.05, depthWrite: false }));
  floor.position.z = 0.2; volGroup.add(floor);
  volGroup.visible = showVol;
  scene.add(volGroup);
  $("#tb-vol").title = `Working volume ${fmt(2 * v.radius, 0)} x ${fmt(2 * v.radius, 0)} x ${fmt(v.height, 0)} mm ` +
    `from ${fmt(v.bottom, 0)} to ${fmt(v.height, 0)} mm above the plate (cameras see up to ${fmt(v.visible_height, 0)} mm), ` +
    `object distance ${v.near}-${v.far} mm, axis at ${fmt(v.axis_distance, 0)} mm (${v.axis_source})`;
}
$("#tb-vol").onclick = (e) => { showVol = !showVol; e.target.classList.toggle("on", showVol); if (volGroup) volGroup.visible = showVol; };

// =====================================================================================
//  telemetry / viewport state
// =====================================================================================
function setMode(mode, session) {
  viewMode = mode;
  $("#vp-mode").textContent = { standby: "STANDBY", live: "LIVE RECONSTRUCTION", result: "FINAL MODEL" }[mode];
  $(".mode").classList.toggle("live", mode === "live");
  $("#vp-session").textContent = session || "";
}
const fmt = (n, d = 1) => (n === undefined || n === null ? "--" : Number(n).toFixed(d));
function telemetry(st) {
  if (!st) return;
  if (st.total) { $("#t-views").textContent = `${st.views}/${st.total}`; liveTotal = st.total; }
  if (st.coverage !== undefined) $("#t-cov").textContent = `${Math.round(st.coverage * 100)} %`;
  if (st.voxels !== undefined) $("#t-vox").textContent = Number(st.voxels).toLocaleString();
  if (st.process_ms !== undefined) $("#t-ms").textContent = `${st.process_ms + (st.mesh_ms || 0)} ms`;
  if (st.size_mm) $("#t-size").textContent = `${fmt(st.size_mm.x)} x ${fmt(st.size_mm.y)} x ${fmt(st.size_mm.height)} mm`;
  if (st.triangles !== undefined) $("#t-tris").textContent = Number(st.triangles).toLocaleString();
  if (st.total) $("#prog").style.width = `${Math.min(100, (100 * st.views) / st.total)}%`;
  if (st.axis !== undefined) $("#t-axis").textContent = { predicted: "PREDICTED", "estimated-live": "MEASURING",
    estimated: "MEASURED", cache: "CACHED" }[st.axis] || (st.axis || "--");
  if (st.agreement !== undefined) $("#t-frames").textContent = st.frames > 1 ? `${st.frames}x ${fmt(st.agreement * 100, 1)}%` : "1x";
}

async function loadLive(st) {
  if (st.version === undefined || st.version === lastLiveVersion) return;
  lastLiveVersion = st.version;
  try {
    const buf = await api(`/api/mesh?which=live&v=${st.version}`);
    currentSource = "live:" + st.session;
    const ghost = !st.final && (st.coverage || 0) < 0.5;
    if (viewMode !== "live") { setMode("live", st.session); fitted = false; wasGhost = true; userMoved = false; }
    if (st.camera) {
      viewCam = st.camera;
      if (!userMoved && fitted) followAz = Math.atan2(st.camera[1], st.camera[0]);
    }
    if (wasGhost && !ghost) fitted = false;          // re-frame once the shape has converged
    wasGhost = ghost;
    setModel(decodeMesh(buf), ghost);
    if (st.final) { setMode("result", st.session); fitted = false; fit(); fitted = true; toast("Final model ready"); refresh(); }
    telemetry(st);
    if (st.session && st.views) {
      const v = st.view_index !== undefined ? st.view_index : st.views - 1;
      const src = (side) => `/api/image?session=${encodeURIComponent(st.session)}&view=${v}&kind=${side}&w=320&t=${Date.now()}`;
      $("#inset-l").src = src("left"); $("#inset-r").src = src("right");
      $("#inset-v").textContent = `view ${v + 1}${st.total ? " / " + st.total : ""}`;
      $("#inset").style.display = "block";
    }
  } catch (e) { /* mesh may not exist yet */ }
}

let selectedRun = null;               // run id shown for the selected scan (null = newest)
let model2 = null;                     // second model in COMPARE mode
async function loadResult(name, runId = null) {
  exitCompare(false);
  currentSource = "result:" + name + ":" + (runId || "");
  try {
    const q = `session=${encodeURIComponent(name)}${runId ? "&run=" + encodeURIComponent(runId) : ""}`;
    const buf = await api(`/api/mesh?which=result&${q}`);
    fitted = false; viewCam = null;
    let rep = {};
    try { rep = await api(`/api/report?${q}`); if (rep && rep.camera_mm) viewCam = rep.camera_mm; } catch (e) { /* older result */ }
    setModel(decodeMesh(buf), false);
    const r = RUNS.find((x) => x.id === runId) || RUNS.find((x) => x.ok) || {};
    setMode("result", `${name}  |  ${r.version || ""} ${r.calibration ? "· " + r.calibration : ""}`);
    const s = STATE && STATE.scans.find((x) => x.name === name);
    const g = model.geometry; const p = g.attributes.position.count;
    telemetry({ size_mm: rep.size_mm || (s && s.result), triangles: g.index.count / 3, views: s ? s.views : 0, total: s ? s.views : 0, coverage: 1 });
    $("#t-vox").textContent = "--"; $("#t-ms").textContent = rep.timings_s ? `${fmt(rep.timings_s.total, 0)} s` : "--";
    $("#t-axis").textContent = rep.axis_source || "--";
    $("#inset").style.display = "none";
    return p;
  } catch (e) {
    if (model) { scene.remove(model); model = null; }
    if (edges) { scene.remove(edges); edges = null; }
    $("#vp-empty").style.display = "flex";
    setMode("standby", name);
  }
}

// ----------------------------------------------------------------- compare two results side by side
function runLabel(r) { return `${r.version || "?"} · ${r.calibration || "?"} · ${(r.created || "").replace("T", " ").slice(5, 16)}`; }
async function loadCompare(scan, ra, rb) {
  const get = (r) => api(`/api/mesh?which=result&session=${encodeURIComponent(scan)}&run=${encodeURIComponent(r.id)}`);
  const [ba, bb] = await Promise.all([get(ra), get(rb)]);
  exitCompare(false);
  currentSource = `compare:${ra.id}:${rb.id}`;
  fitted = true; viewCam = null;
  setModel(decodeMesh(ba), false);
  model2 = new THREE.Mesh(decodeMesh(bb), materials[matMode]);
  scene.add(model2);
  // side by side, both standing on the plate, centred on their own axes
  const A = model.geometry.boundingBox, B = model2.geometry.boundingBox;
  const wa = A.max.y - A.min.y, wb = B.max.y - B.min.y, gap = 0.25 * Math.max(wa, wb) + 10;
  model.position.set(0, -(A.max.y + gap / 2), 0);
  model2.position.set(0, -B.min.y + gap / 2, 0);
  document.body.classList.add("comparing");
  $("#cmp-a").textContent = "LEFT: " + runLabel(ra);
  $("#cmp-b").textContent = "RIGHT: " + runLabel(rb);
  const both = new THREE.Box3().setFromObject(model).union(new THREE.Box3().setFromObject(model2));
  const sph = both.getBoundingSphere(new THREE.Sphere());
  const d = sph.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.25;
  camera.position.copy(sph.center.clone().add(new THREE.Vector3(1, 0, 0.36).normalize().multiplyScalar(d)));
  controls.target.copy(sph.center); userMoved = false; followAz = null;
  setMode("result", `${scan}  |  COMPARE`);
  const row = (k, f, unit = "", dig = 1) => {
    const x = f(ra), y = f(rb);
    const dd = (x !== undefined && x !== null && y !== undefined && y !== null) ? (y - x) : null;
    return `<tr><td>${k}</td><td>${x === undefined || x === null ? "--" : Number(x).toFixed(dig) + unit}</td>
      <td>${y === undefined || y === null ? "--" : Number(y).toFixed(dig) + unit}</td>
      <td class="d">${dd === null ? "" : (dd > 0 ? "+" : "") + dd.toFixed(dig)}</td></tr>`;
  };
  const sz = (r, k) => (r.size_mm || {})[k];
  $("#cmp-body").innerHTML = `<table><tr><th></th><th>LEFT</th><th>RIGHT</th><th>diff</th></tr>
    <tr><td>version</td><td>${ra.version}</td><td>${rb.version}</td><td></td></tr>
    <tr><td>calibration</td><td>${ra.calibration || "--"}</td><td>${rb.calibration || "--"}</td><td></td></tr>
    ${row("width x (mm)", (r) => sz(r, "x"))}${row("depth y (mm)", (r) => sz(r, "y"))}${row("height (mm)", (r) => sz(r, "height"))}
    ${row("volume (cm3)", (r) => r.volume_cm3)}${row("triangles", (r) => r.triangles, "", 0)}
    ${row("openings kept", (r) => r.openings || 0, "", 0)}${row("time (s)", (r) => r.seconds, "", 0)}
    <tr><td>axis from</td><td>${ra.axis_source || "--"}</td><td>${rb.axis_source || "--"}</td><td></td></tr></table>`;
  $("#cmp-panel").classList.add("on");
}
function exitCompare(reload = true) {
  if (model2) { scene.remove(model2); model2.geometry.dispose(); model2 = null; }
  if (model) model.position.set(0, 0, 0);
  document.body.classList.remove("comparing");
  $("#cmp-panel").classList.remove("on");
  if (reload && selected) loadResult(selected, selectedRun);
}
$("#cmp-close").onclick = () => exitCompare(true);

// =====================================================================================
//  workflow / state rendering
// =====================================================================================
const STEP_DEFS = [
  { id: "camera_check", n: "1.1", t: "Camera check", info: (s) => offline(s) ? "no cameras: check on saved pictures" : "focus + exposure" },
  { id: "calib_capture", n: "1.2", t: "Calibration capture", info: (s) => offline(s) ? `no cameras: review ${s.calib.images} saved pairs`
      : `${s.calib.images} pairs in '${s.active_calibration}'` },
  { id: "calib_solve", n: "1.3", t: "Calibration solve", info: (s) => s.calib.ok && s.calib.rms !== undefined ?
      `RMS ${fmt(s.calib.rms, 2)} px | 3D ${fmt(s.calib.mismatch_3d, 2)} mm | B ${fmt(s.calib.baseline)} mm` : (s.calib.ok ? "calibrated" : "not solved yet") },
  { id: "calib_check", n: "1.4", t: "Calibration check", info: (s) => offline(s) ? "no cameras: rectified saved pictures" : "rectified live view" },
  { id: "scene", n: "1.5", t: "Scene setup", info: (s) => s.scene.plate ? `plate @ ${s.scene.plate.join(", ")} (auto-checked on every scan)` : "click plate centre" },
];
const offline = (s) => s.cameras && s.cameras.connected === false;
function stepStatus(id, s) {
  if (id === "calib_capture") return s.calib.images >= 15 ? "ok" : "warn";
  if (id === "calib_solve") return !s.calib.ok ? "bad" : s.calib.grade === "good" ? "ok" : s.calib.grade === "poor" ? "bad" : "warn";
  if (id === "scene") return s.scene.plate ? "ok" : "warn";
  return "";
}
function stepClick(d, s) {
  if (offline(s) && d.id === "camera_check") return openCalman("check");
  if (offline(s) && d.id === "calib_capture") return openCalman("pairs");
  if (offline(s) && d.id === "calib_check") return openCalman("rect");
  if (offline(s) && d.id === "scene") {
    if (!selected) { toast("select a scan first: its saved picture is used", true); return; }
    return act(() => api("/api/run", { step: "scene_from_scan", session: selected }), "Scene setup on the scan's saved picture");
  }
  act(() => api("/api/run", { step: d.id }), `${d.t} started`);
}
function renderSteps(s) {
  const box = $("#steps");
  box.innerHTML = "";
  for (const d of STEP_DEFS) {
    const run = s.running && s.running.step === d.id;
    const el = document.createElement("div");
    const locked = !!s.running && !run;
    el.className = `step ${stepStatus(d.id, s)} ${run ? "run" : ""} ${locked ? "locked" : ""}`;
    el.innerHTML = `<span class="n">${d.n}</span><span class="t">${d.t}</span><span class="led"></span><span class="s">${run ? "running " + s.running.seconds + " s - STOP to cancel" : d.info(s)}</span>`;
    el.title = locked ? `'${s.running.step}' is running - wait or press STOP` : "";
    el.onclick = () => {
      if (locked) { toast(`'${s.running.step}' is still running - wait until it finishes, or press STOP`, true); return; }
      if (run) { toast("already running - see the log"); return; }
      stepClick(d, s);
    };
    box.appendChild(el);
  }
}
function renderChips(s) {
  const chip = (id, cls, txt) => { const c = $(id); c.className = "chip click " + cls; c.querySelector("span").textContent = txt; };
  chip("#chip-calib", !s.calib.ok ? "bad" : s.calib.grade === "good" ? "ok" : s.calib.grade === "poor" ? "bad" : "warn",
       `${s.active_calibration} · ${s.calib.ok ? (s.calib.grade || "ok").toUpperCase() : "NOT SOLVED"}`);
  const cm = s.cameras || {};
  chip("#chip-cams", cm.connected === true ? "ok" : cm.connected === false ? "warn" : "", cm.connected === true ? "CONNECTED"
       : cm.connected === false ? "OFFLINE" : "CHECKING");
  $("#chip-cams").title = `${cm.detail || ""}${cm.checked ? " (checked " + cm.checked + ")" : ""} - click to check again`;
  document.body.classList.toggle("offline", cm.connected === false);
  $("#btn-scan").disabled = cm.connected === false;
  $("#btn-scan").title = cm.connected === false ? "Connect the cameras to scan (CAMERAS chip checks again)" : "";
  $("#chip-axis").className = "chip " + (s.axis.cached ? "ok" : "warn");
  $("#chip-axis").querySelector("span").textContent = "MEASURED PER SCAN";
  $("#chip-scene").className = "chip " + (s.scene.plate ? "ok" : "warn");
  $("#chip-scene").querySelector("span").textContent = s.scene.plate ? "SET + AUTO" : "AUTO";
  const lv = s.live;
  chip("#chip-engine", lv && lv.alive ? "busy" : "ok", lv && lv.alive ? lv.state.toUpperCase() : "READY");
  $("#chip-engine").classList.remove("click");
  $("#running").textContent = s.running ? `${s.running.step.toUpperCase()}  ${s.running.seconds}s` : "";
  document.body.classList.toggle("busy", !!s.running);
  $("#btn-stop").classList.toggle("armed", !!s.running || !!(lv && lv.alive));
}
$("#chip-cams").onclick = () => act(() => api("/api/cameras/check", {}), "Checking the cameras ...");
$("#chip-calib").onclick = () => openCalman("pairs");

function fillSelect(sel, items, value) {
  const key = JSON.stringify(items);
  if (sel.dataset.key !== key) {
    sel.innerHTML = items.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    sel.dataset.key = key;
  }
  if (value !== undefined && document.activeElement !== sel) sel.value = value;
}
function calItems(s) {
  return s.calibrations.map((c) => [c.name, `${c.name}  (${c.ok ? (c.grade || "ok") : "not solved"}${c.images ? ", " + c.images + " pairs" : ""})`]);
}
function renderCalSelect(s) {
  fillSelect($("#cal-select"), calItems(s).length ? calItems(s) : [["default", "default (empty)"]], s.active_calibration);
  fillSelect($("#ver-select"), s.versions.map((v) => [v.id, `${v.id}${v.current ? " (current)" : ""} - ${v.title}`]),
             localStorage.getItem("version") || "v11");
  $("#ver-select").title = (s.versions.find((v) => v.id === $("#ver-select").value) || {}).notes || "";
  const sc = s.scans.find((x) => x.name === selected);
  fillSelect($("#scan-cal"), calItems(s), sc ? sc.calibration : undefined);
}
$("#cal-select").onchange = (e) => act(() => api("/api/calibration", { action: "select", name: e.target.value }), `Active calibration: ${e.target.value}`);
$("#ver-select").onchange = (e) => { localStorage.setItem("version", e.target.value); renderCalSelect(STATE); };
$("#scan-cal").onchange = (e) => act(() => api("/api/calibration", { action: "scan", name: e.target.value, session: selected }),
  `This scan now uses calibration '${e.target.value}'`);
$("#btn-cal-new").onclick = () => {
  const n = prompt("Name of the new calibration (e.g. rig_2026-12-20):");
  if (n) act(() => api("/api/calibration", { action: "create", name: n }), `Calibration '${n}' created`);
};
$("#btn-cal-manage").onclick = () => openCalman("pairs");

function renderScans(s) {
  const box = $("#scans");
  $("#scan-count").textContent = `${s.scans.length}`;
  if (!s.scans.length) { box.innerHTML = '<div class="muted">No scans yet.</div>'; return; }
  if (!selected || !s.scans.find((x) => x.name === selected)) selected = s.scans[0].name;
  box.innerHTML = "";
  for (const sc of s.scans) {
    const el = document.createElement("div");
    el.className = "scan" + (sc.name === selected ? " sel" : "");
    const res = sc.result ? `<span class="res">&#9632; ${fmt(sc.result.x, 0)}x${fmt(sc.result.y, 0)}x${fmt(sc.result.height, 0)} mm</span>` : "<span>not reconstructed</span>";
    el.innerHTML = `<div class="nm">${sc.name}</div><div class="meta"><span>${sc.views} views</span><span>${sc.calibration}</span>
      <span>${sc.runs} result${sc.runs === 1 ? "" : "s"}</span>${res}</div>`;
    el.onclick = () => {
      if (selected === sc.name) return;
      selected = sc.name; selectedRun = null; localStorage.setItem("scan.selected", selected);
      renderScans(STATE); renderCalSelect(STATE); loadRuns(true);
    };
    box.appendChild(el);
  }
}

// ----------------------------------------------------------------- results (runs) of the selected scan
let RUNS = [], runsKey = "", cmpSel = [];
async function loadRuns(show = false) {
  if (!selected) return;
  try { RUNS = await api(`/api/runs?session=${encodeURIComponent(selected)}`); } catch (e) { RUNS = []; }
  renderRuns();
  if (show && viewMode !== "live") {
    const r = RUNS.find((x) => x.ok);
    selectedRun = r ? r.id : null;
    renderRuns();
    loadResult(selected, selectedRun);
  }
}
function renderRuns() {
  const box = $("#runs");
  $("#run-count").textContent = RUNS.length ? `${RUNS.length}` : "";
  cmpSel = cmpSel.filter((id) => RUNS.find((r) => r.id === id));
  if (!RUNS.length) { box.innerHTML = '<div class="muted">no results yet - choose a version and press RECONSTRUCT</div>'; return; }
  box.innerHTML = "";
  for (const r of RUNS) {
    const el = document.createElement("div");
    el.className = `run ${r.id === selectedRun ? "sel" : ""} ${r.ok ? "" : "bad"}`;
    const sz = r.size_mm ? `${fmt(r.size_mm.x, 1)} x ${fmt(r.size_mm.y, 1)} x ${fmt(r.size_mm.height, 1)} mm` : (r.status === "running" ? "running ..." : (r.error || "failed").slice(0, 70));
    el.innerHTML = `<input type="checkbox" title="tick two results to compare" ${cmpSel.includes(r.id) ? "checked" : ""} ${r.ok ? "" : "disabled"}>
      <span class="v"><b>${r.version || "?"}</b> · ${r.calibration || "?"}${r.mode === "live" ? " · live" : ""}</span>
      <span class="x" title="remove (moved to output/_trash)">${r.id === "legacy" ? "" : "&#10005;"}</span>
      <span class="m">${(r.created || "").replace("T", " ").slice(0, 16)} | ${sz}${r.openings ? " | " + r.openings + " openings" : ""}</span>`;
    el.querySelector("input").onclick = (e) => {
      e.stopPropagation();
      if (e.target.checked) { cmpSel.push(r.id); if (cmpSel.length > 2) cmpSel.shift(); } else cmpSel = cmpSel.filter((x) => x !== r.id);
      renderRuns();
    };
    el.querySelector(".x").onclick = (e) => {
      e.stopPropagation();
      if (r.id === "legacy" || !confirm(`Remove result ${r.id}? (moved to output/_trash)`)) return;
      act(async () => { await api("/api/run_remove", { session: selected, run: r.id }); await loadRuns(); }, "Result removed");
    };
    el.onclick = () => {
      if (!r.ok) { showRunLog(r); return; }
      selectedRun = r.id; renderRuns(); loadResult(selected, r.id);
    };
    box.appendChild(el);
  }
}
async function showRunLog(r) {
  try {
    const l = await api(`/api/runlog?session=${encodeURIComponent(selected)}&run=${encodeURIComponent(r.id)}`);
    logLine(`----- log of ${r.id} -----`);
    (l.log || "(empty)").split("\n").slice(-40).forEach(logLine);
    toast(`${r.version} failed on this scan - its log is in the console`, true);
  } catch (e) { toast(e.message, true); }
}
$("#btn-compare").onclick = () => {
  if (cmpSel.length !== 2) { toast("tick exactly two results (checkboxes) to compare", true); return; }
  const [a, b] = cmpSel.map((id) => RUNS.find((r) => r.id === id));
  act(() => loadCompare(selected, a, b), "Comparing - left and right in the 3D view");
};

// ----------------------------------------------------------------- parameters
let paramsDirty = {};
function renderAdvice(s) {
  const box = $("#advice");
  const key = JSON.stringify(s.advice || []);
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  if (!s.advice || !s.advice.length) { box.innerHTML = ""; return; }
  box.innerHTML = `<div class="advice-box"><h3>SETTINGS CHECK</h3>${s.advice.map((a) => `<div class="adv">
      <b>${a.key.replace("reconstruction.", "")}</b> ${JSON.stringify(a.current)} &rarr; <b>${JSON.stringify(a.recommended)}</b>
      <div>${a.why}</div><button class="btn mini" data-k="${a.key}">APPLY</button></div>`).join("")}
    <button class="btn primary" id="adv-all" style="width:100%">APPLY ALL RECOMMENDED</button></div>`;
  box.querySelectorAll("button[data-k]").forEach((b) => (b.onclick = () => act(async () => {
    await api("/api/advice/apply", { keys: [b.dataset.k] }); await refresh(true); }, "Applied")));
  $("#adv-all").onclick = () => act(async () => { await api("/api/advice/apply", {}); await refresh(true); }, "Recommended values applied");
}
function renderParams(s, force = false) {
  renderAdvice(s);
  const box = $("#params");
  if (!force && box.childElementCount && Object.keys(paramsDirty).length) return;   // keep unsaved edits
  paramsDirty = {};
  const groups = {};
  for (const [k, meta] of Object.entries(s.schema)) (groups[meta.group] ||= []).push([k, meta]);
  box.innerHTML = "";
  for (const [g, items] of Object.entries(groups)) {
    const sec = document.createElement("div"); sec.className = "pgroup";
    sec.innerHTML = `<h3>${g.toUpperCase()}</h3>`;
    for (const [k, meta] of items) {
      const v = s.settings[k];
      const row = document.createElement("div"); row.className = "prow";
      let input;
      if (meta.type.startsWith("choice:")) {
        input = document.createElement("select");
        for (const o of meta.type.slice(7).split(",")) { const op = document.createElement("option"); op.value = o; op.textContent = o; input.appendChild(op); }
        input.value = v;
      } else if (meta.type === "bool") {
        input = document.createElement("select");
        for (const o of ["true", "false"]) { const op = document.createElement("option"); op.value = o; op.textContent = o; input.appendChild(op); }
        input.value = String(v);
      } else if (meta.type.startsWith("range:")) {
        const [lo, hi, st] = meta.type.slice(6).split(":").map(Number);
        input = document.createElement("div"); input.className = "slide";
        const r = document.createElement("input"); r.type = "range"; r.step = st;
        r.min = Math.min(lo, Number(v ?? lo)); r.max = Math.max(hi, Number(v ?? hi));   // never hide a value set in the file
        r.value = v ?? lo;
        const o = document.createElement("output"); o.textContent = v ?? "--";
        r.oninput = r.onchange = () => { o.textContent = r.value; paramsDirty[k] = r.value; o.style.color = "var(--amber)"; };
        input.append(r, o);
      } else {
        input = document.createElement("input");
        input.value = Array.isArray(v) ? v.join(", ") : v ?? "";
        input.spellcheck = false;
      }
      if (!meta.type.startsWith("range:"))
        input.oninput = input.onchange = () => { paramsDirty[k] = input.value; input.classList.add("changed"); };
      row.innerHTML = `<span class="pl">${meta.label}</span>`;
      row.appendChild(input);
      const h = document.createElement("span"); h.className = "ph"; h.textContent = meta.hint; row.appendChild(h);
      sec.appendChild(row);
    }
    box.appendChild(sec);
  }
  if (s.settings["scan.views_per_rev"] && !$("#scan-views").value) $("#scan-views").value = s.settings["scan.views_per_rev"];
}
$("#btn-save").onclick = () => act(async () => {
  if (!Object.keys(paramsDirty).length) throw new Error("nothing changed");
  await api("/api/settings", paramsDirty); paramsDirty = {}; await refresh(true);
}, "Parameters saved");

// ----------------------------------------------------------------- auto-setup
async function renderAuto() {
  const r = await api("/api/autosetup");
  const box = $("#auto-body");
  if (r.status === "running") { box.innerHTML = `<div class="muted">Analysing ${r.session} ...</div>`; return; }
  if (r.status === "error") { box.innerHTML = `<div class="advice">${r.error}</div>`; return; }
  if (r.status !== "done") { box.innerHTML = '<div class="muted">No analysis yet.</div>'; return; }
  const props = r.proposals.map((p, i) => `
    <div class="prop ${p.changed ? "" : "same"}">
      <input type="checkbox" data-key="${p.key}" ${p.changed ? "checked" : ""}>
      <div><div class="k">${p.key.replace("reconstruction.", "")}</div>
        <div class="v">${JSON.stringify(p.current)} &rarr; <b>${JSON.stringify(p.proposed)}</b> &nbsp; conf ${Math.round(p.confidence * 100)}%</div>
        <div class="why">${p.reason}</div>
        <div class="conf"><div style="width:${Math.round(p.confidence * 100)}%"></div></div></div>
    </div>`).join("");
  const adv = r.advice.map((a) => `<div class="advice">${a}</div>`).join("");
  const cands = (r.diagnostics.candidates || []).slice().sort((a, b) => b.score - a.score).slice(0, 8);
  const mx = Math.max(...cands.map((c) => c.score), 1e-6);
  const bars = cands.map((c, i) => `<div class="row ${i === 0 ? "best" : ""}"><span>thr ${c.threshold} ${c.shadow ? "S" : "-"}</span>
      <div class="b"><div style="width:${(100 * c.score) / mx}%"></div></div><span>${c.score.toFixed(3)}</span></div>`).join("");
  box.innerHTML = `<div class="kv"><span>scan</span><span>${r.session}</span><span>analysis time</span><span>${r.diagnostics.total_s} s</span>
      <span>axis</span><span>${r.diagnostics.axis_source} (${r.diagnostics.axis_coherence})</span>
      <span>sharpness L / R</span><span>${r.diagnostics.sharpness_left} / ${r.diagnostics.sharpness_right}</span></div>
    ${adv}${props}
    <button class="btn primary" id="btn-apply" style="width:100%;margin-top:6px">APPLY SELECTED</button>
    <div class="bars"><label>outline candidates (coherence x completeness)</label>${bars}</div>`;
  $("#btn-apply").onclick = () => act(async () => {
    const keys = $$("#auto-body .prop input:checked").map((x) => x.dataset.key);
    const res = await api("/api/autosetup/apply", { keys }); await refresh(true);
    toast(`Applied ${res.applied} settings`);
  });
}

// ----------------------------------------------------------------- system info
function renderInfo(s) {
  const c = s.calib, a = s.axis;
  $("#info").innerHTML = `
    <div class="pgroup"><h3>CALIBRATION</h3><div class="kv">
      <span>active</span><span>${s.active_calibration}</span>
      <span>status</span><span>${c.ok ? (c.grade || "ok") : "missing"}</span>
      <span>3D agreement</span><span>${fmt(c.mismatch_3d, 2)} mm</span>
      <span>camera blur L / R</span><span>${c.blur ? fmt(c.blur.left, 2) + " / " + fmt(c.blur.right, 2) + " px" : "--"}</span>
      <span>stereo RMS</span><span>${fmt(c.rms, 3)} px</span><span>epipolar p95</span><span>${fmt(c.epi95, 2)} px</span>
      <span>baseline</span><span>${fmt(c.baseline, 1)} mm</span><span>pairs used</span><span>${c.pairs ?? "--"}</span></div></div>
    <div class="pgroup"><h3>TURNTABLE AXIS</h3><div class="kv">
      <span>source</span><span>measured from each scan's own pictures</span>
      <span>view pairs</span><span>${a.pairs ?? "--"}</span><span>residual</span><span>${fmt(a.residual, 2)} mm</span>
      <span>coherence</span><span>${fmt(a.coherence, 3)}</span></div></div>
    <div class="pgroup"><h3>SCENE</h3><div class="kv">
      <span>plate centre</span><span>${s.scene.plate ? s.scene.plate.join(", ") : "--"}</span>
      <span>region of interest</span><span>${s.scene.roi ? s.scene.roi.join(", ") : "whole image"}</span></div></div>
    <div class="pgroup"><h3>VIEWER</h3><div class="kv">
      <span>rotate / pan / zoom</span><span>L / R drag, wheel</span><span>X-RAY</span><span>see-through</span>
      <span>BOX</span><span>bounding box</span></div>
      <button class="btn" id="btn-out" style="width:100%">OPEN OUTPUT FOLDER</button></div>`;
  $("#btn-out").onclick = () => act(() => api("/api/open_output", {}));
}

// ----------------------------------------------------------------- calibration capture (browser control)
let calcapTimer = null, calcapOn = false;
function renderCalcap(s) {
  const on = !!(s.running && s.running.step === "calib_capture");
  $("#calcap").classList.toggle("on", on);
  if (on && !calcapOn) {
    let tick = 0;
    calcapTimer = setInterval(() => {
      const im = new Image();                         // swap only complete frames (no flicker / broken icon)
      im.onload = () => { if (im.naturalWidth) $("#cc-img").src = im.src; };
      im.src = `/api/calib_live?t=${Date.now()}`;
      if (++tick % 2 === 0) refresh();                 // status (pairs, still, messages) twice a second
    }, 350);
  } else if (!on && calcapOn) {
    clearInterval(calcapTimer); calcapTimer = null;
  }
  calcapOn = on;
  if (!on) return;
  const st = s.calib.capture;
  if (!st) { $("#cc-status").textContent = "starting cameras ..."; $("#cc-status").className = "cc-status"; return; }
  $("#cc-pairs").textContent = `${st.pairs} / ${st.target} pairs  |  coverage ${fmt(st.coverage, 0)}%  |  sharpness L ${st.sharpness[0]} / R ${st.sharpness[1]}`;
  $("#cc-status").textContent = st.text;
  $("#cc-status").className = "cc-status " + (st.still ? "ok" : st.both ? "" : "bad");
  const m = st.message || (st.blurry ? `${st.blurry} camera is blurry - refocus it or add light` : "");
  $("#cc-msg").textContent = m;
  $("#cc-msg").className = "cc-msg " + (/^NOT|not saved|blurry/i.test(m) ? "bad" : /^SAVED/.test(m) ? "ok" : "");
  $("#cc-cov").style.width = `${Math.min(100, st.coverage)}%`;
  $("#cc-auto").classList.toggle("on", !!st.auto);
  $("#cc-auto").firstChild.textContent = st.auto ? "AUTO ON " : "AUTO OFF ";
}
const calcmd = (cmd, msg) => act(async () => { await api("/api/calib_cmd", { cmd }); setTimeout(() => refresh(), 300); }, msg);
$("#cc-capture").onclick = () => calcmd("capture", "capturing - hold the board still");
$("#cc-auto").onclick = () => calcmd("auto");
$("#cc-new").onclick = () => { if (confirm("Move the existing calibration images to an archive folder and start a new set?")) calcmd("new_set", "new set started"); };
$("#cc-done").onclick = () => calcmd("quit", "capture finished - now run 1.3 Calibration solve");
window.addEventListener("keydown", (e) => {
  if (!calcapOn || e.ctrlKey || e.altKey || e.metaKey) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement && document.activeElement.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === " ") { e.preventDefault(); $("#cc-capture").click(); }
  else if (k === "a") $("#cc-auto").click();
  else if (k === "n") $("#cc-new").click();
  else if (k === "q") $("#cc-done").click();
});

// ----------------------------------------------------------------- calibration manager (works without cameras)
let calmanOn = false, cmCal = null, cmPairs = [], cmIdx = 0, cmTab = "pairs";
function openCalman(tab) {
  calmanOn = true; $("#calman").classList.add("on");
  cmCal = cmCal || (STATE && STATE.active_calibration);
  cmShowTab(tab || cmTab);
  renderCalmanList(STATE); loadCmPairs();
}
$("#cm-close").onclick = () => { calmanOn = false; $("#calman").classList.remove("on"); };
function cmShowTab(t) {
  cmTab = t;
  $$(".cm-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.cm === t));
  $$(".cm-page").forEach((p) => p.classList.toggle("on", p.id === "cm-" + t));
  if (t === "rect") showCmRect();
  if (t === "check" && !$("#cm-checkbody").dataset.done) runCmCheck();
}
$$(".cm-tabs button").forEach((b) => (b.onclick = () => cmShowTab(b.dataset.cm)));
function renderCalmanList(s) {
  if (!s) return;
  const box = $("#cm-list");
  const key = JSON.stringify([s.calibrations, cmCal, s.active_calibration]);
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.innerHTML = "";
  if (!s.calibrations.find((c) => c.name === cmCal)) cmCal = s.active_calibration;
  for (const c of s.calibrations) {
    const el = document.createElement("div");
    el.className = `cm-item ${c.ok ? c.grade || "ok" : ""} ${c.name === cmCal ? "sel" : ""}`;
    el.innerHTML = `<div class="n"><i></i>${c.name}${c.name === s.active_calibration ? "<em>ACTIVE</em>" : ""}</div>
      <div class="d">${c.ok ? `${(c.grade || "ok").toUpperCase()} | RMS ${fmt(c.rms, 2)} px | 3D ${fmt(c.mismatch_3d, 2)} mm` : "not solved"}<br>
      ${c.images} pairs${c.pairs ? ` (${c.pairs} used)` : ""}${c.baseline ? ` | B ${fmt(c.baseline, 1)} mm` : ""}<br>
      ${c.blur ? `blur L ${fmt(c.blur.left, 2)} / R ${fmt(c.blur.right, 2)} px` : ""}${c.solved ? `<br>solved ${c.solved}` : ""}</div>`;
    el.onclick = () => { cmCal = c.name; box.dataset.key = ""; renderCalmanList(STATE); loadCmPairs(); $("#cm-checkbody").dataset.done = ""; cmShowTab(cmTab); };
    el.ondblclick = () => act(() => api("/api/calibration", { action: "select", name: c.name }), `Active calibration: ${c.name}`);
    box.appendChild(el);
  }
  $("#cm-sub").textContent = `${cmCal}${cmCal === s.active_calibration ? " (active)" : " - double-click to make it active"}`;
}
async function loadCmPairs() {
  try {
    const r = await api(`/api/calib_images?calib=${encodeURIComponent(cmCal)}`);
    cmPairs = r.pairs.map((p) => ({ ...p })).concat(r.excluded.map((k) => ({ pair: k, excluded: true })));
    cmIdx = Math.min(cmIdx, Math.max(0, cmPairs.length - 1));
    renderCmStrip(); showCmPair();
  } catch (e) { cmPairs = []; $("#cm-pair").textContent = e.message; }
}
function renderCmStrip() {
  const box = $("#cm-strip"); box.innerHTML = "";
  cmPairs.forEach((p, i) => {
    const sp = document.createElement("span");
    sp.className = (p.excluded ? "x" : p.used ? "u" : p.used === false ? "r" : "") + (i === cmIdx ? " cur" : "");
    sp.title = `pair ${p.pair}${p.excluded ? " (excluded)" : p.used ? " (used)" : p.used === false ? " (rejected by the solve)" : ""}`;
    sp.onclick = () => { cmIdx = i; renderCmStrip(); showCmPair(); };
    box.appendChild(sp);
  });
}
function showCmPair() {
  const p = cmPairs[cmIdx];
  if (!p) { $("#cm-pair").textContent = "no pictures in this calibration yet"; $("#cm-img").removeAttribute("src"); return; }
  $("#cm-pair").textContent = `pair ${p.pair}  (${cmIdx + 1} / ${cmPairs.length})`;
  const st = p.excluded ? ["excluded - not used", "bad"] : p.used ? [`used${p.mismatch_mm !== null && p.mismatch_mm !== undefined ? ` | 3D mismatch ${fmt(p.mismatch_mm, 2)} mm at ${p.distance_mm} mm` : ""}`, "ok"]
    : p.used === false ? ["rejected by the solve (board moved / blurry / far off)", "bad"] : ["not solved yet", ""];
  $("#cm-stat").textContent = st[0]; $("#cm-stat").className = "cm-stat " + st[1];
  $("#cm-excl").textContent = p.excluded ? "RESTORE PAIR" : "EXCLUDE PAIR";
  $("#cm-img").src = `/api/calib_image?calib=${encodeURIComponent(cmCal)}&pair=${p.pair}&mode=corners&w=1100`;
  if (cmTab === "rect") showCmRect();
}
function showCmRect() {
  const p = cmPairs[cmIdx];
  if (p) $("#cm-rimg").src = `/api/calib_image?calib=${encodeURIComponent(cmCal)}&pair=${p.pair}&mode=rectified&w=1100`;
}
$("#cm-prev").onclick = () => { if (cmPairs.length) { cmIdx = (cmIdx - 1 + cmPairs.length) % cmPairs.length; renderCmStrip(); showCmPair(); } };
$("#cm-next").onclick = () => { if (cmPairs.length) { cmIdx = (cmIdx + 1) % cmPairs.length; renderCmStrip(); showCmPair(); } };
$("#cm-excl").onclick = () => {
  const p = cmPairs[cmIdx]; if (!p) return;
  act(async () => { await api("/api/calib_exclude", { calib: cmCal, pair: p.pair, restore: !!p.excluded }); await loadCmPairs(); },
      p.excluded ? "Pair restored - solve again to use it" : "Pair excluded - solve again to update the calibration");
};
async function runCmCheck() {
  const box = $("#cm-checkbody"); box.innerHTML = '<div class="muted">checking saved pictures ...</div>';
  try {
    const r = await api(`/api/image_check?source=calib&calib=${encodeURIComponent(cmCal)}`);
    box.dataset.done = "1";
    const rows = r.rows.map((x) => `<tr><td>${x.name}</td><td>${x.left ? x.left.sharpness : "--"}</td><td>${x.right ? x.right.sharpness : "--"}</td>
      <td>${x.left ? x.left.brightness : "--"}</td><td>${x.right ? x.right.brightness : "--"}</td></tr>`).join("");
    box.innerHTML = `<div class="verdict">${r.verdict || ""}</div>
      <div>measured blur (chessboard edges): ${r.blur_px ? `left ${fmt(r.blur_px.left, 2)} px, right ${fmt(r.blur_px.right, 2)} px` : "solve the calibration to measure it"}</div>
      <table><tr><th>pair</th><th>sharpness L</th><th>sharpness R</th><th>brightness L</th><th>brightness R</th></tr>${rows}
      <tr><th>median</th><th>${r.median_sharpness_left}</th><th>${r.median_sharpness_right}</th><th></th><th></th></tr></table>`;
  } catch (e) { box.innerHTML = `<div class="advice">${e.message}</div>`; }
}
$("#cm-runcheck").onclick = () => { cmShowTab("check"); runCmCheck(); };
const ensureActive = async () => { if (cmCal !== STATE.active_calibration) await api("/api/calibration", { action: "select", name: cmCal }); };
$("#cm-solve").onclick = () => act(async () => { await ensureActive(); await api("/api/run", { step: "calib_solve" }); },
  "Solving - follow the console; the result appears here when done");
$("#cm-capture").onclick = () => act(async () => { await ensureActive(); await api("/api/run", { step: "calib_capture" });
  $("#calman").classList.remove("on"); calmanOn = false; }, "Capture started");
$("#cm-rename").onclick = () => { const n = prompt(`New name for '${cmCal}':`, cmCal); if (n && n !== cmCal)
  act(async () => { await api("/api/calibration", { action: "rename", name: cmCal, new: n }); cmCal = n; }, "Renamed"); };
$("#cm-dup").onclick = () => { const n = prompt(`Name of the copy of '${cmCal}':`, cmCal + "_copy"); if (n)
  act(() => api("/api/calibration", { action: "create", name: n, copy_from: cmCal }), `Copied to '${n}' (now active)`); };
$("#cm-remove").onclick = () => { if (confirm(`Remove calibration '${cmCal}'? It is moved to calibrations/_trash and can be restored from there.`))
  act(async () => { await api("/api/calibration", { action: "remove", name: cmCal }); cmCal = null; }, "Calibration removed (recoverable)"); };
window.addEventListener("keydown", (e) => {
  if (!calmanOn || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement && document.activeElement.tagName)) return;
  if (e.key === "ArrowLeft") $("#cm-prev").click();
  else if (e.key === "ArrowRight") $("#cm-next").click();
  else if (e.key === "Escape") $("#cm-close").click();
});

async function refresh(forceParams = false) {
  try {
    const s = await api("/api/state");
    STATE = s;
    drawVolume(s.volume);
    renderChips(s); renderSteps(s); renderScans(s); renderCalSelect(s); renderParams(s, forceParams); renderInfo(s); renderCalcap(s);
    const sc = s.scans.find((x) => x.name === selected);
    const key = sc ? `${sc.name}:${sc.runs}:${sc.result_run}` : "";
    if (key !== runsKey) { const first = !runsKey; runsKey = key; loadRuns(first); }
    if (calmanOn) renderCalmanList(s);
  } catch (e) { $("#chip-engine").className = "chip bad"; $("#chip-engine span").textContent = "OFFLINE"; }
}

// =====================================================================================
//  actions
// =====================================================================================
$("#btn-scan").onclick = () => act(async () => {
  const live = $("#scan-live").checked;
  await api("/api/run", { step: "scan", name: $("#scan-name").value.trim(), views: +$("#scan-views").value || undefined, live });
  if (live) { setMode("live", "waiting for scan ..."); fitted = false; lastLiveVersion = -1; }
}, "Scan started - follow the camera window");
$("#btn-recon").onclick = () => act(() => api("/api/run", { step: "reconstruct", session: selected, version: $("#ver-select").value,
  calib: $("#scan-cal").value }), `Reconstruction with ${$("#ver-select").value} + '${$("#scan-cal").value}' started - a new result is added`);
$("#btn-replay").onclick = () => act(async () => {
  exitCompare(false);
  await api("/api/live", { session: selected, delay: 0.5 });
  setMode("live", selected); fitted = false; lastLiveVersion = -1;
  if (model) { scene.remove(model); model = null; } if (edges) { scene.remove(edges); edges = null; }
}, "Replaying through the real-time engine");
const runAuto = () => act(async () => {
  await api("/api/autosetup", { session: selected });
  $$(".tab").forEach((t) => t.classList.toggle("on", t.dataset.tab === "auto"));
  $$(".tabpage").forEach((p) => p.classList.toggle("on", p.id === "tab-auto"));
  renderAuto();
}, "Auto-setup running");
$("#btn-auto").onclick = runAuto; $("#btn-auto2").onclick = runAuto;
$("#btn-tune").onclick = () => act(() => api("/api/run", { step: "tune", session: selected }), "Tuning window opened");
$("#btn-stop").onclick = () => act(() => api("/api/stop", {}), "Stopped");
$("#btn-clear").onclick = () => ($("#log").innerHTML = "");
$$(".tab").forEach((t) => t.addEventListener("click", () => {
  $$(".tab").forEach((x) => x.classList.toggle("on", x === t));
  $$(".tabpage").forEach((p) => p.classList.toggle("on", p.id === "tab-" + t.dataset.tab));
  if (t.dataset.tab === "auto") renderAuto();
}));

// =====================================================================================
//  export
// =====================================================================================
$("#tb-export").onclick = (e) => { e.stopPropagation(); $("#export-menu").classList.toggle("on"); };
document.addEventListener("click", () => $("#export-menu").classList.remove("on"));
$$("#export-menu a").forEach((a) => a.addEventListener("click", async () => {
  $("#export-menu").classList.remove("on");
  const s = STATE && STATE.scans.find((x) => x.name === selected);
  if (!selected || !s || !s.result) { toast("Reconstruct the selected scan first", true); return; }
  toast(`Exporting ${a.dataset.fmt.toUpperCase()} ...`);
  const link = document.createElement("a");
  link.href = `/api/export?session=${encodeURIComponent(selected)}&fmt=${a.dataset.fmt}` + (selectedRun ? `&run=${encodeURIComponent(selectedRun)}` : "") +
    (a.dataset.detail ? `&detail=${a.dataset.detail}` : "");
  link.download = a.dataset.fmt === "obj" ? `${selected}_obj.zip` : `${selected}.${a.dataset.fmt}`;
  document.body.appendChild(link); link.click(); link.remove();
}));

// =====================================================================================
//  measuring tool
// =====================================================================================
const ray = new THREE.Raycaster();
const markerMat = new THREE.MeshBasicMaterial({ color: 0xffb547, depthTest: false });
const lineMat = new THREE.LineBasicMaterial({ color: 0xffb547, depthTest: false });
function markerSize() { return model ? Math.max(0.8, model.geometry.boundingSphere.radius * 0.018) : 1; }
function addMarker(p) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(markerSize(), 16, 12), markerMat);
  m.position.copy(p); m.renderOrder = 10; scene.add(m); return m;
}
$("#tb-measure").onclick = (e) => {
  measuring = !measuring; e.target.classList.toggle("on", measuring);
  $("#viewport").classList.toggle("measuring", measuring);
  $("#measure-panel").classList.toggle("on", measuring || measures.length > 0);
  if (!measuring && pending) { scene.remove(pending.marker); pending = null; }
};
canvas.addEventListener("pointerdown", (e) => (downAt = [e.clientX, e.clientY]));
canvas.addEventListener("pointerup", (e) => {
  if (!measuring || !model || !downAt) return;
  if (Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;      // it was a drag (orbit)
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
  const hit = ray.intersectObject(model, false)[0];
  if (!hit) return;
  const p = hit.point.clone();
  if (!pending) { pending = { p, marker: addMarker(p) }; return; }
  const a = pending.p, b = p;
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), lineMat); line.renderOrder = 10;
  scene.add(line);
  const label = document.createElement("div"); label.className = "mlabel"; $("#labels").appendChild(label);
  const m = { a, b, d: a.distanceTo(b), objs: [pending.marker, addMarker(b), line], label };
  label.textContent = `${m.d.toFixed(1)} mm`;
  measures.push(m); pending = null; renderMeasures();
});
window.addEventListener("keydown", (e) => { if (e.key === "Escape" && pending) { scene.remove(pending.marker); pending = null; } });
function renderMeasures() {
  const box = $("#mp-list");
  if (!measures.length) { box.innerHTML = '<div class="mp-hint">click two points on the model</div>'; return; }
  box.innerHTML = "";
  measures.forEach((m, i) => {
    const r = document.createElement("div"); r.className = "mp-row";
    const d = m.b.clone().sub(m.a);
    r.innerHTML = `<b>M${i + 1}</b><span class="d">${m.d.toFixed(2)} mm</span><span class="x" title="delete">&#10005;</span>
      <span class="dx">dx ${Math.abs(d.x).toFixed(1)}  dy ${Math.abs(d.y).toFixed(1)}  dz ${Math.abs(d.z).toFixed(1)}</span>`;
    r.querySelector(".x").onclick = () => { removeMeasure(m); };
    box.appendChild(r);
  });
}
function removeMeasure(m) {
  m.objs.forEach((o) => scene.remove(o)); m.label.remove();
  measures = measures.filter((x) => x !== m); renderMeasures();
  $("#measure-panel").classList.toggle("on", measuring || measures.length > 0);
}
function clearMeasures() { [...measures].forEach(removeMeasure); if (pending) { scene.remove(pending.marker); pending = null; } }
$("#mp-clear").onclick = clearMeasures;
function updateLabels() {
  const r = canvas.getBoundingClientRect();
  for (const m of measures) {
    const v = m.a.clone().add(m.b).multiplyScalar(0.5).project(camera);
    m.label.style.display = v.z > 1 ? "none" : "block";
    m.label.style.left = `${((v.x + 1) / 2) * r.width}px`;
    m.label.style.top = `${((1 - v.y) / 2) * r.height}px`;
  }
}

// =====================================================================================
//  console + events
// =====================================================================================
const logEl = $("#log");
function logLine(line) {
  const span = document.createElement("span");
  let cls = "";
  if (/error|traceback|failed|refused/i.test(line)) cls = "e";
  else if (/warn|note:|blurry|rejected|saturat/i.test(line)) cls = "w";
  else if (/^\[live\]/.test(line)) cls = "c";
  else if (/^\[auto-setup\]/.test(line)) cls = "v";
  else if (/finished, code 0|final model|saved|ready|done/i.test(line)) cls = "g";
  span.className = cls; span.textContent = line + "\n";
  const stick = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 30;
  logEl.appendChild(span);
  while (logEl.childNodes.length > 1500) logEl.removeChild(logEl.firstChild);
  if (stick) logEl.scrollTop = logEl.scrollHeight;
}
function connect() {
  const es = new EventSource("/api/events");
  es.addEventListener("log", (e) => logLine(JSON.parse(e.data).line));
  es.addEventListener("state", () => refresh());
  es.addEventListener("mesh", (e) => { const st = JSON.parse(e.data); telemetry(st); loadLive(st); });
  es.addEventListener("result", async (e) => {
    const d = JSON.parse(e.data || "{}");
    await refresh(); await loadRuns(true);
    toast(d.code === 0 ? "Reconstruction finished - added to the results" : "Reconstruction failed - see the console", d.code !== 0);
  });
  es.addEventListener("autosetup", () => renderAuto());
  es.onerror = () => { es.close(); setTimeout(connect, 2000); };
}

setInterval(() => ($("#clock").textContent = new Date().toLocaleTimeString([], { hour12: false })), 1000);
setInterval(refresh, 5000);
setInterval(() => { if (document.body.classList.contains("busy")) refresh(); }, 1500);
(async () => {
  await refresh(true);
  connect();
})();
