// Live 3DGS stage: renders the example objects' input Gaussians with Spark (three.js), colours the recovered parts
// and drives the recovered joints. Data: static/splats/<name>.splat (Gaussians sorted by part) + <name>.json.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

window.__stageOK = true;

const EXAMPLES = [
  { id: "swivel_chair", label: "Swivel chair" },
  { id: "piano", label: "Piano" },
  { id: "medical_cart", label: "Medical cart" },
  { id: "pallet_jack", label: "Pallet jack" },
  { id: "desk_lamp", label: "Desk lamp" },
  { id: "grill", label: "Grill" },
  { id: "blender", label: "Blender" },
  { id: "toaster", label: "Toaster" },
  { id: "faucet", label: "Faucet" },
  { id: "glasses", label: "Glasses" },
  { id: "teapot", label: "Teapot" },
  { id: "skateboard", label: "Skateboard" },
  { id: "wardrobe", label: "Wardrobe" },
  { id: "coffee_table", label: "Coffee table" },
];
const PALETTE = ["#c2418f", "#8b5cf6", "#2f9bc1", "#ff6b81", "#f08c2e", "#5b8cff", "#e86fd0", "#34b384", "#ffb46b"];
const BASE_TINT = new THREE.Color(0.62, 0.62, 0.68);
const CYCLE = [["static", 3500], ["parts", 3000], ["motion", 8000]];
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const stage = document.getElementById("stage");
const loading = document.getElementById("loading");
const loadbar = document.getElementById("loadbar");
const readout = document.getElementById("readout");
const legend = document.getElementById("legend");
const chips = document.getElementById("chips");
const modeBtns = [...document.querySelectorAll("#modes button")];

function fallback() { stage.classList.add("fallback"); }
if (!document.createElement("canvas").getContext("webgl2")) { fallback(); throw new Error("WebGL2 unavailable"); }

const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true, powerPreference: "high-performance" });
renderer.setClearColor(0x000000, 0);
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
stage.prepend(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
const spark = new SparkRenderer({ renderer });
scene.add(spark);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.enablePan = false;
controls.enableZoom = false;                       // keep the page wheel and pinch for scrolling
controls.minPolarAngle = 0.25;
controls.maxPolarAngle = 1.62;
renderer.domElement.style.touchAction = "pan-y";   // vertical swipes scroll the page, horizontal drags orbit

// ---------------------------------------------------------------- camera: slow sway in front of the object when idle
const RADIUS = 1.12;
let dist = 4, idle = true, idleTimer = 0, phase = 0;
const sph = new THREE.Spherical();
controls.addEventListener("start", () => { idle = false; clearTimeout(idleTimer); stopCycle(); });
controls.addEventListener("end", () => { clearTimeout(idleTimer); idleTimer = setTimeout(() => (idle = true), 6000); });

function fit() {
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  const v = THREE.MathUtils.degToRad(camera.fov) / 2;
  const hz = Math.atan(Math.tan(v) * camera.aspect);
  dist = Math.max(RADIUS / Math.sin(v), RADIUS / Math.sin(hz)) * 1.02;
  // wide stage: shift the image right so the object clears the readout on the left
  // wide stage: shift the image right so the object clears the readout on the left; narrow: shift it up
  if (camera.aspect > 1.3) camera.setViewOffset(w, h, -w * 0.07, 0, w, h);
  else camera.setViewOffset(w, h, 0, h * 0.09, w, h);
}
new ResizeObserver(fit).observe(stage);
fit();
camera.position.setFromSpherical(new THREE.Spherical(dist, Math.PI / 2 - 0.36, 0.55));

// ---------------------------------------------------------------- data
const cache = new Map();
async function fetchObject(id) {
  if (cache.has(id)) return cache.get(id);
  const meta = await (await fetch(`static/splats/${id}.json`)).json();
  const res = await fetch(`static/splats/${id}.splat`);
  const total = meta.count * 32;
  const reader = res.body.getReader();
  const buf = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value.subarray(0, Math.max(0, Math.min(value.length, total - got))), got);
    got += value.length;
    loadbar.style.width = `${Math.min(100, (100 * got) / total)}%`;
  }
  const out = { meta, bytes: buf.buffer };
  cache.set(id, out);
  return out;
}

function jointMatrix(j, amount, spin, out, swing = 0, big = false) {
  out.identity();
  if (!j) return out;
  const ax = new THREE.Vector3(...(j.axis || [0, 0, 1])).normalize();
  const hi = (j.limits_predicted || [0, 0])[1] || 0;
  if (j.type === "prismatic") return out.makeTranslation(ax.x * hi * amount, ax.y * hi * amount, ax.z * hi * amount);
  const ang = j.type === "revolute" ? hi * amount : j.type === "continuous" ? (big ? swing : spin) : 0;
  const o = new THREE.Vector3(...(j.origin || [0, 0, 0]));
  out.makeRotationAxis(ax, ang);
  const ro = o.clone().applyMatrix4(out);
  return out.setPosition(o.x - ro.x, o.y - ro.y, o.z - ro.z);
}

let current = null, token = 0;
const built = new Map();
async function show(id) {
  const my = ++token;
  [...chips.children].forEach((b) => b.classList.toggle("on", b.dataset.id === id));
  loading.classList.remove("done");
  loadbar.style.width = "0%";
  if (built.has(id)) { activate(id); return; }
  let data;
  try { data = await fetchObject(id); } catch (e) { console.error(e); if (!current) fallback(); return; }
  if (my !== token) return;
  const { meta, bytes } = data;

  // asset frame -> view frame: up axis to +y, the side the parts open towards to +z, centred, unit-ish size
  const qUp = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(...meta.up), new THREE.Vector3(0, 1, 0));
  let yaw = 0;
  if (meta.front) { const f = new THREE.Vector3(...meta.front).applyQuaternion(qUp); yaw = Math.atan2(f.x, f.z); }
  const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), -yaw).multiply(qUp);
  const s = Math.min((2 * RADIUS * 0.74) / meta.extent, 1.5 / (meta.height || meta.extent));   // tall objects: cap the height
  const root = new THREE.Group();
  root.matrixAutoUpdate = false;
  root.matrix.compose(new THREE.Vector3(), q, new THREE.Vector3(s, s, s))
    .multiply(new THREE.Matrix4().makeTranslation(-meta.center[0], -meta.center[1], -meta.center[2]));

  // one group per part, nested like the recovered kinematic tree (a child moves with its parent)
  const parts = [], groups = new Map();
  for (const p of meta.parts) {
    const g = new THREE.Group();
    g.matrixAutoUpdate = false;
    groups.set(p.name, g);
  }
  let k = 0;
  const gain = meta.gain || 1;                 // brightens dark objects against the dark stage
  for (const p of meta.parts) {
    const g = groups.get(p.name);
    (groups.get(p.parent) || root).add(g);
    const [a, b] = p.range;
    // part colours: dark parts (a black grill lid) get their own, larger gain so the colour still shows
    const hex = p.label === 0 ? null : PALETTE[k++ % PALETTE.length];
    const color = (hex ? new THREE.Color(hex).multiplyScalar(Math.max(gain, p.gain || 0)) : BASE_TINT.clone().multiplyScalar(gain));
    let mesh = null;
    if (b > a) {
      mesh = new SplatMesh({ fileBytes: bytes.slice(a * 32, b * 32), fileType: "splat", fileName: `${p.name}.splat` });
      g.add(mesh);
    }
    // a continuous joint that carries a lot (a chair seat, a lamp turret with its arm) swings back and forth;
    // small ones (wheels, casters) spin
    const subtree = (name) => meta.parts.filter((q) => q.parent === name)
      .reduce((n, q) => n + subtree(q.name), meta.parts.find((q) => q.name === name).range.reduce((x, y) => y - x));
    const big = subtree(p.name) / meta.count > 0.15;
    const c = new THREE.Vector3();
    if (b > a) {
      const f = new Float32Array(bytes, a * 32, (b - a) * 8);
      const stp = Math.max(1, Math.floor((b - a) / 64));
      let n = 0;
      for (let i = 0; i < b - a; i += stp, n++) c.x += f[i * 8], c.y += f[i * 8 + 1], c.z += f[i * 8 + 2];
      c.divideScalar(n).applyMatrix4(root.matrix);
    }
    parts.push({ g, mesh, p, color, hex, big, c, u: 0, open: 0, white: new THREE.Color(gain, gain, gain) });
  }
  // many movable parts (piano keys): drive them as a wave running across the object instead of all at once
  const movers = parts.filter((x) => x.p.joint && x.p.joint.type !== "continuous" && x.mesh &&
    (x.p.range[1] - x.p.range[0]) / meta.count < 0.03);
  const wave = movers.length >= 24;
  if (wave) {
    const xs = movers.map((x) => x.c.x), lo = Math.min(...xs), hi = Math.max(...xs);
    movers.forEach((x) => { x.u = (x.c.x - lo) / Math.max(1e-6, hi - lo); x.wave = true; });
  }
  await Promise.all(parts.filter((x) => x.mesh).map((x) => x.mesh.initialized));
  built.set(id, { root, parts, meta, wave });
  if (my !== token) return;
  activate(id);
}

// objects stay in the scene once built; switching only toggles visibility
function activate(id) {
  for (const [k, o] of built) {
    if (o.root.parent !== scene) scene.add(o.root);
    o.root.visible = k === id;
  }
  current = built.get(id);
  const { meta, parts } = current;
  loading.classList.add("done");

  const mov = meta.parts.filter((p) => p.joint);
  const types = {};
  mov.forEach((p) => (types[p.joint.type] = (types[p.joint.type] || 0) + 1));
  const label = EXAMPLES.find((e) => e.id === id).label;
  readout.innerHTML = `<b>${label}</b><span class="k">gaussians</span> ${meta.count.toLocaleString("en-US")}<br>` +
    `<span class="k">movable parts</span> ${mov.length} <span class="k">&middot; joints</span> ` +
    Object.entries(types).map(([t, n]) => `${n} ${t}`).join(", ");
  const shown = parts.filter((x) => x.p.label !== 0 && x.mesh), groupsOf = new Map();
  for (const x of shown) {
    const key = shown.length > 10 ? x.p.name.replace(/_?\d+/g, "").replace(/__+/g, "_") : x.p.name;
    if (!groupsOf.has(key)) groupsOf.set(key, { x, n: 0 });
    groupsOf.get(key).n++;
  }
  legend.innerHTML = [...groupsOf].map(([name, { x, n }]) =>
    `<span style="background:${x.hex}">${name}${n > 1 ? ` &times;${n}` : ""}</span>`).join("");
  if (auto) startCycle();
}

// ---------------------------------------------------------------- modes
let mode = "static", auto = !REDUCED, cycleTimer = 0, cycleIdx = 0;
function setMode(m) {
  mode = m;
  modeBtns.forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
  legend.classList.toggle("show", m !== "static");
}
function startCycle() {
  clearTimeout(cycleTimer);
  cycleIdx = 0;
  const step = () => {
    const [m, ms] = CYCLE[cycleIdx % CYCLE.length];
    setMode(m);
    cycleIdx++;
    cycleTimer = setTimeout(step, ms);
  };
  step();
}
function stopCycle() { auto = false; clearTimeout(cycleTimer); }
modeBtns.forEach((b) => b.addEventListener("click", () => { stopCycle(); setMode(b.dataset.mode); }));
EXAMPLES.forEach((e) => {
  const b = document.createElement("button");
  b.textContent = e.label;
  b.dataset.id = e.id;
  b.addEventListener("click", () => { if (current?.meta.name !== e.id) show(e.id); });
  chips.appendChild(b);
});
setMode(REDUCED ? "parts" : "static");

// ---------------------------------------------------------------- frame loop (only while the stage is on screen)
const clock = new THREE.Clock();
const M = new THREE.Matrix4();
const TMP = new THREE.Color();
let open = 0, motionT = 0, spin = 0, swing = 0;
function frame() {
  const dt = Math.min(clock.getDelta(), 0.05);
  if (current) {
    const colored = mode !== "static";
    let target = 0;
    if (mode === "motion") {
      motionT += dt;
      target = 0.5 - 0.5 * Math.cos(motionT * 1.15);
      spin += dt * 3.0;
    } else {
      motionT = 0;
      const rest = Math.round(spin / (2 * Math.PI)) * 2 * Math.PI;   // wheels settle back to their input pose
      spin += (rest - spin) * Math.min(1, dt * 3);
    }
    open += (target - open) * Math.min(1, dt * 6);
    swing += ((mode === "motion" ? 1.1 * Math.sin(motionT * 0.9) : 0) - swing) * Math.min(1, dt * 6);
    for (const x of current.parts) {
      let want = colored ? x.color : x.white;
      if (x.wave && mode === "motion") want = TMP.copy(x.color).multiplyScalar(0.35 + 2.4 * x.open);   // pressed keys light up
      x.mesh?.recolor.lerp(want, Math.min(1, dt * (current.wave ? 14 : 5)));
      let amt = open;
      if (x.wave) {
        const t = mode === "motion" ? Math.pow(Math.max(0, Math.sin(motionT * 3.2 - x.u * 14)), 6) : 0;
        x.open += (t - x.open) * Math.min(1, dt * 12);
        amt = x.open;
      }
      x.g.matrix.copy(jointMatrix(x.p.joint, amt, spin, M, swing, x.big));
      x.g.matrixWorldNeedsUpdate = true;
    }
  }
  if (idle && !REDUCED) {
    phase += dt * 0.22;
    sph.setFromVector3(camera.position.clone().sub(controls.target));
    const want = new THREE.Spherical(dist, Math.PI / 2 - 0.36 - 0.06 * Math.sin(phase * 0.7), 0.62 * Math.sin(phase));
    sph.radius += (want.radius - sph.radius) * 0.04;
    sph.phi += (want.phi - sph.phi) * 0.03;
    sph.theta += (want.theta - sph.theta) * 0.03;
    camera.position.setFromSpherical(sph).add(controls.target);
  } else {
    sph.setFromVector3(camera.position.clone().sub(controls.target));
    sph.radius += (dist - sph.radius) * 0.08;
    camera.position.setFromSpherical(sph).add(controls.target);
  }
  controls.update();
  renderer.render(scene, camera);
}
new IntersectionObserver(([e]) => {
  clock.getDelta();
  renderer.setAnimationLoop(e.isIntersecting ? frame : null);
}).observe(stage);

show(EXAMPLES[0].id);
