import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import "./style.css";

/** One entry of public/scans/scans.json, written by pipeline/scan.py */
type ScanEntry = {
  name: string;
  file: string;
  created?: string | null;
  frames?: number | null;
};

// Shown when you have no scans yet, so you can check the viewer works.
const DEMO: ScanEntry = {
  name: "demo (butterfly)",
  file: "https://sparkjs.dev/assets/splats/butterfly.spz",
};

// ---------------------------------------------------------------- scene setup

const canvasHost = document.querySelector<HTMLDivElement>("#app")!;
const select = document.querySelector<HTMLSelectElement>("#scan-select")!;
const flipBtn = document.querySelector<HTMLButtonElement>("#flip")!;
const resetBtn = document.querySelector<HTMLButtonElement>("#reset")!;
const statusEl = document.querySelector<HTMLSpanElement>("#status")!;
const infoEl = document.querySelector<HTMLDivElement>("#info")!;

const renderer = new THREE.WebGLRenderer({ antialias: false }); // AA doesn't help splats
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
canvasHost.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color("#0b0d12");

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.01, 1000);
camera.position.set(0, 0, 3);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

const spark = new SparkRenderer({ renderer });
scene.add(spark);

let current: SplatMesh | null = null;
let flipped = true; // COLMAP scenes usually load upside-down in three.js (y-down vs y-up)

// ---------------------------------------------------------------- loading

function setStatus(text: string) {
  statusEl.textContent = text;
}

function applyFlip(mesh: SplatMesh) {
  // 180° around X: (x, y, z, w) = (1, 0, 0, 0). Identity when not flipped.
  if (flipped) mesh.quaternion.set(1, 0, 0, 0);
  else mesh.quaternion.identity();
  mesh.updateMatrixWorld(true);
}

/** Point the camera at the middle of the splat, from a sensible distance. */
function frameMesh(mesh: SplatMesh) {
  const box = mesh.getBoundingBox(true).applyMatrix4(mesh.matrixWorld);
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(center);
  camera.near = Math.max(size / 1000, 0.001);
  camera.far = size * 20;
  camera.position.copy(center).add(new THREE.Vector3(0, size * 0.35, size * 0.6));
  camera.updateProjectionMatrix();
  controls.update();
}

async function loadScan(entry: ScanEntry) {
  if (current) {
    scene.remove(current);
    current.dispose();
    current = null;
  }
  setStatus(`Loading ${entry.name}…`);
  const started = performance.now();

  const mesh = new SplatMesh({ url: entry.file });
  applyFlip(mesh);
  scene.add(mesh);
  current = mesh;

  try {
    await mesh.initialized;
  } catch (err) {
    console.error(err);
    setStatus(`Could not load ${entry.file}`);
    return;
  }
  if (current !== mesh) return; // user picked another scan meanwhile

  frameMesh(mesh);
  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  setStatus(`${entry.name} · loaded in ${seconds}s`);
  infoEl.textContent = [
    entry.created ? `scanned ${entry.created.replace("T", " ")}` : null,
    entry.frames ? `${entry.frames} frames` : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

async function loadManifest(): Promise<ScanEntry[]> {
  try {
    const res = await fetch("/scans/scans.json", { cache: "no-store" });
    if (!res.ok) return [];
    const scans = (await res.json()) as ScanEntry[];
    return scans.map((s) => ({ ...s, file: `/${s.file}` }));
  } catch {
    return [];
  }
}

async function init() {
  const scans = await loadManifest();
  const entries = scans.length ? scans : [DEMO];
  if (!scans.length) {
    flipped = false; // the demo splat is already y-up
    infoEl.textContent = "No scans yet. Run: uv run pipeline/scan.py room.mp4 --name scan_001";
  }

  for (const [i, entry] of entries.entries()) {
    select.add(new Option(entry.name, String(i)));
  }
  select.addEventListener("change", () => loadScan(entries[Number(select.value)]));

  // Open the newest scan first.
  select.value = String(entries.length - 1);
  await loadScan(entries[entries.length - 1]);
}

// ---------------------------------------------------------------- UI + render loop

flipBtn.addEventListener("click", () => {
  flipped = !flipped;
  if (current) {
    applyFlip(current);
    frameMesh(current);
  }
});

resetBtn.addEventListener("click", () => current && frameMesh(current));

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

init();
