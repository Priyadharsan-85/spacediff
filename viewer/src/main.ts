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
  demo?: boolean;
};

/** One hit from GET /api/search (pipeline/server.py) */
type SearchResult = {
  id: number;
  label: string;
  score: number;
  probability: number;
  center: [number, number, number];
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  num_splats: number;
};

// Shown when you have no scans yet, so you can check the viewer works.
const DEMO: ScanEntry = {
  name: "demo (butterfly)",
  file: "https://sparkjs.dev/assets/splats/butterfly.spz",
  demo: true,
};

// ---------------------------------------------------------------- scene setup

const canvasHost = document.querySelector<HTMLDivElement>("#app")!;
const select = document.querySelector<HTMLSelectElement>("#scan-select")!;
const flipBtn = document.querySelector<HTMLButtonElement>("#flip")!;
const resetBtn = document.querySelector<HTMLButtonElement>("#reset")!;
const statusEl = document.querySelector<HTMLSpanElement>("#status")!;
const infoEl = document.querySelector<HTMLDivElement>("#info")!;
const searchForm = document.querySelector<HTMLFormElement>("#search-form")!;
const searchInput = document.querySelector<HTMLInputElement>("#search-input")!;
const resultsEl = document.querySelector<HTMLOListElement>("#results")!;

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
let currentEntry: ScanEntry | null = null;
let highlight: THREE.Box3Helper | null = null;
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
  clearSearch();
  currentEntry = entry;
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

// ---------------------------------------------------------------- search

type Flight = {
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  fromTarget: THREE.Vector3;
  toTarget: THREE.Vector3;
  start: number;
};
let flight: Flight | null = null;
const FLIGHT_MS = 900;

function removeHighlight() {
  if (highlight) {
    highlight.removeFromParent();
    highlight.dispose();
    highlight = null;
  }
}

function clearSearch() {
  removeHighlight();
  resultsEl.hidden = true;
  resultsEl.replaceChildren();
}

/** Draw a glowing box around the object and fly the camera to it. */
function showResult(result: SearchResult) {
  if (!current) return;
  removeHighlight();
  // The API returns the box in the scan's own coordinates; apply the splat's transform
  // (e.g. Flip) to get it into the viewer's world space.
  current.updateMatrixWorld(true);
  const box = new THREE.Box3(new THREE.Vector3(...result.bbox_min), new THREE.Vector3(...result.bbox_max))
    .applyMatrix4(current.matrixWorld);
  highlight = new THREE.Box3Helper(box, 0xffcc00);
  const material = highlight.material as THREE.LineBasicMaterial;
  material.depthTest = false; // visible even behind splats
  material.depthWrite = false;
  material.transparent = true; // drawn in the transparent pass...
  highlight.renderOrder = 1e6; // ...and after the splats
  scene.add(highlight);

  const centre = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  // Keep the current viewing side, but look from a bit above so other objects block less.
  const direction = camera.position.clone().sub(controls.target).normalize();
  direction.y = Math.max(direction.y, 0.6);
  direction.normalize();
  flight = {
    fromPos: camera.position.clone(),
    toPos: centre.clone().add(direction.multiplyScalar(size * 2.2 + 0.3)),
    fromTarget: controls.target.clone(),
    toTarget: centre,
    start: performance.now(),
  };
}

function updateFlight(now: number) {
  if (!flight) return;
  const t = Math.min(1, (now - flight.start) / FLIGHT_MS);
  const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  camera.position.lerpVectors(flight.fromPos, flight.toPos, ease);
  controls.target.lerpVectors(flight.fromTarget, flight.toTarget, ease);
  if (t === 1) flight = null;
}

function renderResults(results: SearchResult[]) {
  resultsEl.replaceChildren(
    ...results.map((r, i) => {
      const li = document.createElement("li");
      li.textContent = `${r.label} · object #${r.id}`;
      const score = document.createElement("span");
      score.className = "score";
      score.textContent = `${Math.round(r.probability * 100)}% match`;
      li.append(score);
      li.classList.toggle("active", i === 0);
      li.addEventListener("click", () => {
        resultsEl.querySelectorAll("li").forEach((el) => el.classList.remove("active"));
        li.classList.add("active");
        showResult(r);
      });
      return li;
    }),
  );
  resultsEl.hidden = results.length === 0;
}

async function runSearch(query: string) {
  if (!currentEntry || currentEntry.demo) {
    setStatus("Search needs an indexed scan (run pipeline/index_scan.py)");
    return;
  }
  setStatus(`Searching "${query}"…`);
  let res: Response;
  try {
    const params = new URLSearchParams({ scan: currentEntry.name, q: query, k: "3" });
    res = await fetch(`/api/search?${params}`);
  } catch {
    setStatus("Search server not reachable");
    return;
  }
  if (res.status === 404) {
    const body = await res.json().catch(() => ({}));
    setStatus(body.detail ?? "This scan has no semantic index yet");
    return;
  }
  if (!res.ok) {
    setStatus("Search server not running: uv run uvicorn server:app --app-dir pipeline --port 8000");
    return;
  }
  const { results } = (await res.json()) as { results: SearchResult[] };
  renderResults(results);
  if (results.length) {
    showResult(results[0]);
    setStatus(`"${query}" → ${results[0].label} (${Math.round(results[0].probability * 100)}% match)`);
  } else {
    setStatus(`Nothing found for "${query}"`);
  }
}

searchForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const query = searchInput.value.trim();
  if (query) runSearch(query);
});

// ---------------------------------------------------------------- UI + render loop

flipBtn.addEventListener("click", () => {
  clearSearch(); // the highlight box was placed for the old orientation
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

renderer.setAnimationLoop((now) => {
  updateFlight(now);
  controls.update();
  renderer.render(scene, camera);
});

init();
