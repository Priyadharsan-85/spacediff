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
  /** a real camera of the scan and the point it looked at (pipeline/scan.py start_view) */
  view?: { position: [number, number, number]; target: [number, number, number] } | null;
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

/** One change from GET /api/diff (pipeline/diff_scans.py); coordinates are in the BEFORE scan. */
type Vec3 = [number, number, number];
type DiffChange = {
  type: "moved" | "removed" | "added" | "not_scanned";
  label: string;
  confidence: number;
  distance?: number;
  from?: Vec3;
  to?: Vec3;
  center?: Vec3;
  bbox_before?: [Vec3, Vec3];
  bbox_after?: [Vec3, Vec3];
};
type DiffResult = {
  before: string;
  after: string;
  metres_per_unit: number | null;
  align: {
    fitness: number;
    colour_agreement: number;
    colour_shift?: number | null; // mean |rgb change| of the lighting fix (0 = same light)
    colour_map?: { gain: Vec3; gamma: Vec3 } | null;
    overlap?: string; // "same area" | "after is part of before" | "before is part of after"
    ambiguous?: boolean; // another pose fits almost as well: changes are not trustworthy
    after_to_before: { scale: number; matrix: number[][] };
  };
  objects: { before: number; after: number; matched: number; unchanged: number };
  changes: DiffChange[];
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
const compareSelect = document.querySelector<HTMLSelectElement>("#compare-select")!;
const diffPanel = document.querySelector<HTMLElement>("#diff-panel")!;
const diffTitle = document.querySelector<HTMLHeadingElement>("#diff-title")!;
const mixInput = document.querySelector<HTMLInputElement>("#mix")!;
const changesEl = document.querySelector<HTMLUListElement>("#changes")!;
const diffMetaEl = document.querySelector<HTMLParagraphElement>("#diff-meta")!;
const reportLink = document.querySelector<HTMLAnchorElement>("#report-link")!;

/** " · lighting fixed: after scan was 40% darker" when the rescan's light differed noticeably. */
function coverageNote(a: DiffResult["align"]): string {
  let note = "";
  if (a.overlap && a.overlap !== "same area") note += ` · ${a.overlap.replace("is part of", "covers part of")}`;
  if (a.ambiguous) note += " · WARNING: alignment uncertain, rescan more of the room";
  return note;
}

function lightingNote(a: DiffResult["align"]): string {
  if (!a.colour_map || (a.colour_shift ?? 0) < 0.03) return "";
  // what the fix does to mid-grey: brighter (g > 1) means the after scan was darker.
  // Gain alone would mislead: the curve is gain * x^gamma.
  const { gain, gamma } = a.colour_map;
  const g = [0, 1, 2].reduce((sum, c) => sum + Math.min(1, gain[c] * Math.pow(0.5, gamma[c])), 0) / 3 / 0.5;
  const pct = Math.round(Math.abs(1 - 1 / g) * 100);
  if (pct < 2) return ""; // a fix that barely changed anything is not worth a note
  return ` · lighting fixed: after scan was ${pct}% ${g > 1 ? "darker" : "brighter"}`;
}
const toolbarEl = document.querySelector<HTMLElement>(".toolbar")!;

/** Panels sit just under the toolbar, which wraps onto more lines in narrow windows. */
function layoutPanels() {
  const top = `${Math.round(toolbarEl.getBoundingClientRect().bottom + 8)}px`;
  resultsEl.style.top = top;
  diffPanel.style.top = top;
}
new ResizeObserver(layoutPanels).observe(toolbarEl);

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
let roomSize = 1; // diagonal of the loaded scan, for camera distances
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

/**
 * The box the room is in. A trained splat also scatters faint haze far outside the room (one
 * scan made from video was 52 units wide around a 4-unit room), so the box is the middle 96 % of
 * the solid splats (opacity at least 15 %) on each axis, not all of them.
 */
function roomBox(mesh: SplatMesh): THREE.Box3 {
  const xs: number[] = [], ys: number[] = [], zs: number[] = [];
  const stride = Math.max(1, Math.floor(mesh.numSplats / 50000));
  mesh.forEachSplat((i, center, _scales, _q, opacity) => {
    if (i % stride || opacity < 0.15) return;
    xs.push(center.x); ys.push(center.y); zs.push(center.z);
  });
  if (xs.length < 10) return mesh.getBoundingBox(true);
  const pct = (v: number[], q: number) => v.sort((a, b) => a - b)[Math.floor(q * (v.length - 1))];
  return new THREE.Box3(
    new THREE.Vector3(pct(xs, 0.02), pct(ys, 0.02), pct(zs, 0.02)),
    new THREE.Vector3(pct(xs, 0.98), pct(ys, 0.98), pct(zs, 0.98)),
  );
}

/** Point the camera at the middle of the room, from a sensible distance. */
function frameMesh(mesh: SplatMesh) {
  const box = roomBox(mesh).applyMatrix4(mesh.matrixWorld);
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  roomSize = size;
  camera.near = Math.max(size / 1000, 0.001);
  camera.far = size * 20;
  const view = currentEntry?.view;
  if (view) {
    // start where the phone was: from outside, a trained splat's shell hides the room
    controls.target.copy(mesh.localToWorld(new THREE.Vector3(...view.target)));
    camera.position.copy(mesh.localToWorld(new THREE.Vector3(...view.position)));
  } else {
    controls.target.copy(center);
    camera.position.copy(center).add(new THREE.Vector3(0, size * 0.35, size * 0.6));
  }
  camera.updateProjectionMatrix();
  controls.update();
}

async function loadScan(entry: ScanEntry, keepHistory = false) {
  if (!keepHistory) stopHistory();
  clearSearch();
  stopCompare();
  compareSelect.value = "";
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

let allEntries: ScanEntry[] = [];

async function init() {
  const scans = await loadManifest();
  const entries = scans.length ? scans : [DEMO];
  allEntries = entries;
  if (!scans.length) {
    flipped = false; // the demo splat is already y-up
    infoEl.textContent = "No scans yet. Run: uv run pipeline/scan.py room.mp4 --name scan_001";
  }

  for (const [i, entry] of entries.entries()) {
    select.add(new Option(entry.name, String(i)));
  }
  select.addEventListener("change", () => loadScan(entries[Number(select.value)]));

  compareSelect.add(new Option("— nothing —", ""));
  for (const [i, entry] of entries.entries()) {
    if (!entry.demo) compareSelect.add(new Option(entry.name, String(i)));
  }
  compareSelect.disabled = !scans.length;
  compareSelect.addEventListener("change", () => {
    const value = compareSelect.value;
    if (!value) stopCompare();
    else startCompare(entries[Number(value)]);
  });

  // Open ?scan=<name> if given (the capture page links here), else the newest scan;
  // ?compare=<name> then opens the diff against it.
  const params = new URLSearchParams(location.search);
  const byName = (name: string | null) => (name ? entries.findIndex((e) => e.name === name) : -1);
  const first = byName(params.get("scan"));
  const start = first >= 0 ? first : entries.length - 1;
  select.value = String(start);
  await loadScan(entries[start]);
  const other = byName(params.get("compare"));
  if (other >= 0 && other !== start) {
    compareSelect.value = String(other);
    await startCompare(entries[other]);
  }
  await initHistories();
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

  flyTo(box);
}

/** Ease the camera towards a world-space box. `above` = minimum upward tilt of the view (0..1). */
function flyTo(box: THREE.Box3, above = 0.6) {
  const centre = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  // Keep the current viewing side, but look from a bit above so other objects block less.
  const direction = camera.position.clone().sub(controls.target).normalize();
  direction.y = Math.max(direction.y, above);
  direction.normalize();
  const distance = Math.max(size * 2.2, roomSize * 0.45);
  flight = {
    fromPos: camera.position.clone(),
    toPos: centre.clone().add(direction.multiplyScalar(distance)),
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

/** Below this a search result is only the closest thing, not a match. */
const CLEAR_MATCH = 0.1;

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
    // things that are not in the room score under 3 %; so do vague words ("something round"),
    // so still show the closest object, but say that it is only that
    setStatus(
      results[0].probability >= CLEAR_MATCH
        ? `"${query}" → ${results[0].label} (${Math.round(results[0].probability * 100)}% match)`
        : `Nothing here clearly matches "${query}". Closest: ${results[0].label}`,
    );
  } else {
    setStatus(`Nothing found for "${query}"`);
  }
}

searchForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const query = searchInput.value.trim();
  if (query) runSearch(query);
});

// ---------------------------------------------------------------- diff mode

const COLOURS: Record<DiffChange["type"], number> = {
  moved: 0xffcc00,
  removed: 0xff6b6b,
  added: 0x7ee08a,
  not_scanned: 0x9aa1b2,
};
const ICONS: Record<DiffChange["type"], string> = { moved: "↗", removed: "−", added: "+", not_scanned: "?" };

let other: SplatMesh | null = null; // the snapshot we compare with, placed on top of `current`
let diffData: DiffResult | null = null;
let diffGroup: THREE.Group | null = null; // boxes + arrows, in the BEFORE scan's coordinates
type Marker = { material: THREE.Material & { opacity: number }; side: "before" | "after" | "both" };
let markers: Marker[] = [];
let mixAnimation: { start: number } | null = null;
let compareToken = 0;

/** Matrix from scan coordinates to the viewer's world (just the Flip rotation). */
function scanToWorld(): THREE.Matrix4 {
  return new THREE.Matrix4().makeRotationFromQuaternion(current ? current.quaternion : new THREE.Quaternion());
}

function overlay(material: THREE.Material) {
  material.depthTest = false; // visible through splats
  material.depthWrite = false;
  material.transparent = true;
}

function setMix(m: number) {
  if (current) current.opacity = other ? 1 - m : 1;
  if (other) other.opacity = m;
  for (const mk of markers) {
    mk.material.userData.base = mk.side === "before" ? 0.3 + 0.7 * (1 - m) : mk.side === "after" ? 0.3 + 0.7 * m : 1;
  }
}

function placeCompare() {
  if (!other || !diffData) return;
  const t = diffData.align.after_to_before.matrix.flat();
  const afterToBefore = new THREE.Matrix4().set(...(t as [number, number, number, number, number, number,
    number, number, number, number, number, number, number, number, number, number]));
  other.matrixAutoUpdate = false;
  other.matrix.copy(scanToWorld().multiply(afterToBefore));
  other.updateMatrixWorld(true);
  if (diffGroup) {
    diffGroup.matrixAutoUpdate = false;
    diffGroup.matrix.copy(scanToWorld());
    diffGroup.updateMatrixWorld(true);
  }
}

function addBox(group: THREE.Group, b: [Vec3, Vec3], colour: number, side: Marker["side"]) {
  const helper = new THREE.Box3Helper(new THREE.Box3(new THREE.Vector3(...b[0]), new THREE.Vector3(...b[1])), colour);
  const material = helper.material as THREE.LineBasicMaterial;
  overlay(material);
  helper.renderOrder = 1e6;
  group.add(helper);
  markers.push({ material, side });
}

function buildMarkers(diff: DiffResult): THREE.Group {
  const group = new THREE.Group();
  markers = [];
  for (const c of diff.changes) {
    if (c.type === "not_scanned") continue; // only one scan looked there: not a change, no box
    const colour = COLOURS[c.type];
    if (c.bbox_before) addBox(group, c.bbox_before, colour, c.type === "moved" ? "before" : "both");
    if (c.bbox_after) addBox(group, c.bbox_after, colour, c.type === "moved" ? "after" : "both");
    if (c.type === "moved" && c.from && c.to) {
      const from = new THREE.Vector3(...c.from);
      const delta = new THREE.Vector3(...c.to).sub(from);
      const length = delta.length();
      const arrow = new THREE.ArrowHelper(delta.normalize(), from, length, colour, length * 0.18, length * 0.09);
      for (const part of [arrow.line, arrow.cone]) {
        const material = part.material as THREE.Material & { opacity: number };
        overlay(material);
        part.renderOrder = 1e6;
        markers.push({ material, side: "both" });
      }
      group.add(arrow);
    }
  }
  return group;
}

function changeBox(c: DiffChange): THREE.Box3 | null {
  const b = c.type === "removed" ? c.bbox_before : (c.bbox_after ?? c.bbox_before);
  if (!b) return null;
  const box = new THREE.Box3(new THREE.Vector3(...b[0]), new THREE.Vector3(...b[1]));
  if (c.type === "moved" && c.bbox_before) {
    box.union(new THREE.Box3(new THREE.Vector3(...c.bbox_before[0]), new THREE.Vector3(...c.bbox_before[1])));
  }
  return box.applyMatrix4(scanToWorld());
}

function describeChange(c: DiffChange, mpu: number | null): string {
  const dist = (x: number) => (mpu ? `${(x * mpu).toFixed(2)} m` : `${x.toFixed(2)} units`);
  switch (c.type) {
    case "moved":
      return `${c.label} moved ${dist(c.distance ?? 0)}`;
    case "removed":
      return `${c.label} removed`;
    case "added":
      return `${c.label} added`;
    default:
      return `${c.label}: not scanned in the other snapshot`;
  }
}

function renderChanges(diff: DiffResult) {
  diffTitle.textContent = `${diff.before} → ${diff.after}`;
  const real = diff.changes.filter((c) => c.type !== "not_scanned");
  const unseen = diff.changes.filter((c) => c.type === "not_scanned");
  if (!real.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = "No changes found";
    changesEl.replaceChildren(li);
  } else {
    changesEl.replaceChildren(
      ...real.map((c) => {
        const li = document.createElement("li");
        li.style.setProperty("--c", `#${COLOURS[c.type].toString(16).padStart(6, "0")}`);
        const icon = document.createElement("span");
        icon.className = "icon";
        icon.textContent = ICONS[c.type];
        const what = document.createElement("span");
        what.className = "what";
        what.textContent = describeChange(c, diff.metres_per_unit);
        const conf = document.createElement("span");
        conf.className = "conf";
        conf.textContent = `${Math.round(c.confidence * 100)}%`;
        conf.title = "confidence";
        li.append(icon, what, conf);
        li.addEventListener("click", () => {
          changesEl.querySelectorAll("li").forEach((el) => el.classList.remove("active"));
          li.classList.add("active");
          const box = changeBox(c);
          if (box) flyTo(box, 1.2); // steeper: neighbours hide less of the change
        });
        return li;
      }),
    );
  }
  if (unseen.length) {
    // objects where only one scan looked: can't say if they changed, so not listed as changes
    const li = document.createElement("li");
    li.className = "unseen";
    const names = [...new Set(unseen.map((c) => c.label))].sort();
    li.textContent = `? ${unseen.length} object${unseen.length > 1 ? "s" : ""} only one scan looked at (not counted)`;
    li.title = names.join(", ");
    changesEl.append(li);
  }
  const o = diff.objects;
  diffMetaEl.textContent =
    `${o.matched} of ${o.before} objects matched, ${o.unchanged} unchanged · ` +
    `alignment ${Math.round(diff.align.fitness * 100)}% overlap, scale ×${diff.align.after_to_before.scale.toFixed(3)}` +
    lightingNote(diff.align) +
    coverageNote(diff.align);
  reportLink.href = `/api/report?${new URLSearchParams({ before: diff.before, after: diff.after })}`;
  diffPanel.hidden = false;
}

function stopCompare() {
  compareToken++;
  if (other) {
    scene.remove(other);
    other.dispose();
    other = null;
  }
  if (diffGroup) {
    diffGroup.removeFromParent();
    diffGroup.traverse((obj) => {
      const o = obj as THREE.Object3D & { dispose?: () => void };
      o.dispose?.();
    });
    diffGroup = null;
  }
  markers = [];
  diffData = null;
  mixAnimation = null;
  diffPanel.hidden = true;
  if (current) current.opacity = 1;
}

async function startCompare(entry: ScanEntry) {
  if (!currentEntry || currentEntry.demo) return;
  stopHistory();
  stopCompare();
  const token = compareToken;
  if (entry.name === currentEntry.name) {
    setStatus("Pick a different snapshot to compare with");
    compareSelect.value = "";
    return;
  }
  setStatus(`Comparing ${currentEntry.name} → ${entry.name}… (the first time takes ~20 s)`);
  let res: Response;
  try {
    const params = new URLSearchParams({ before: currentEntry.name, after: entry.name });
    res = await fetch(`/api/diff?${params}`);
  } catch {
    setStatus("Search server not reachable");
    return;
  }
  if (token !== compareToken) return;
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    setStatus(body.detail ?? "Diff server not running: uv run uvicorn server:app --app-dir pipeline --port 8000");
    compareSelect.value = "";
    return;
  }
  diffData = (await res.json()) as DiffResult;

  const mesh = new SplatMesh({ url: entry.file });
  other = mesh;
  scene.add(mesh);
  diffGroup = buildMarkers(diffData);
  scene.add(diffGroup);
  placeCompare();
  renderChanges(diffData);
  setMix(0);
  try {
    await mesh.initialized;
  } catch (err) {
    console.error(err);
    setStatus(`Could not load ${entry.file}`);
    return;
  }
  if (token !== compareToken) return;
  const n = diffData.changes.filter((c) => c.type !== "not_scanned").length;
  setStatus(`${currentEntry.name} → ${entry.name}: ${n} change${n === 1 ? "" : "s"}`);
  mixAnimation = { start: performance.now() }; // sweep before → after once, so the change is seen
}

const MIX_MS = 1800;

function updateMix(now: number) {
  if (mixAnimation) {
    const t = Math.min(1, (now - mixAnimation.start) / MIX_MS);
    const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    mixInput.value = String(Math.round(ease * 1000));
    setMix(ease);
    if (t === 1) mixAnimation = null;
  }
  // gentle pulse so changes catch the eye
  const pulse = 0.75 + 0.25 * Math.sin(now / 260);
  for (const mk of markers) mk.material.opacity = (mk.material.userData.base ?? 1) * pulse;
}

mixInput.addEventListener("input", () => {
  mixAnimation = null;
  setMix(Number(mixInput.value) / 1000);
});

// ---------------------------------------------------------------- history: timeline + ask

/** GET /api/history (pipeline/history.py). Coordinates are in the FIRST snapshot's frame. */
type TrackScan = { id: number; label: string; center: Vec3; bbox: [Vec3, Vec3] } | null;
type HistoryEvent = { step: number; type: DiffChange["type"]; distance?: number; from?: Vec3; to?: Vec3 };
type History = {
  name: string;
  metres_per_unit: number | null;
  scans: { name: string; date: string | null; to_ref: { matrix: number[][] } }[];
  steps: { before: string; after: string; changes: string[] }[];
  tracks: { track: number; label: string; present: boolean[]; scans: TrackScan[]; events: HistoryEvent[] }[];
};
type AskAnswer = { answer: string; intent: string; track: number | null; focus: Vec3 | null; scan: string | null };

const historyLabel = document.querySelector<HTMLLabelElement>("#history-label")!;
const historySelect = document.querySelector<HTMLSelectElement>("#history-select")!;
const historyPanel = document.querySelector<HTMLElement>("#history-panel")!;
const timelineInput = document.querySelector<HTMLInputElement>("#timeline")!;
const ticksEl = document.querySelector<HTMLOListElement>("#timeline-ticks")!;
const askForm = document.querySelector<HTMLFormElement>("#ask-form")!;
const askInput = document.querySelector<HTMLInputElement>("#ask-input")!;
const answerEl = document.querySelector<HTMLParagraphElement>("#answer")!;

let history: History | null = null;
let historyStep = 0;
let historyMeshes = new Map<string, SplatMesh>(); // snapshots other than the first, by name
let historyGroup: THREE.Group | null = null;
let historyToken = 0;

function matrixOf(m: number[][]): THREE.Matrix4 {
  return new THREE.Matrix4().set(...(m.flat() as [number, number, number, number, number, number, number,
    number, number, number, number, number, number, number, number, number]));
}

async function initHistories(attempt = 0) {
  let names: string[] | null = null;
  try {
    const res = await fetch("/api/histories");
    if (res.ok) names = ((await res.json()) as { histories: string[] }).histories;
  } catch {
    // API not reachable (yet)
  }
  if (names === null) {
    // the API may still be starting (the dev proxy answers 502): try again for about a minute
    if (attempt < 20) setTimeout(() => initHistories(attempt + 1), 3000);
    return;
  }
  if (!names.length) return;
  historySelect.add(new Option("— none —", ""));
  for (const n of names) historySelect.add(new Option(n, n));
  historyLabel.hidden = false;
  historySelect.addEventListener("change", () => {
    if (historySelect.value) startHistory(historySelect.value);
    else stopHistory();
  });
}

function clearHistoryMarkers() {
  if (!historyGroup) return;
  historyGroup.removeFromParent();
  historyGroup.traverse((obj) => (obj as THREE.Object3D & { dispose?: () => void }).dispose?.());
  historyGroup = null;
  markers = [];
}

function stopHistory() {
  historyToken++;
  if (!history) return;
  clearHistoryMarkers();
  for (const mesh of historyMeshes.values()) {
    scene.remove(mesh);
    mesh.dispose();
  }
  historyMeshes = new Map();
  history = null;
  historyPanel.hidden = true;
  historySelect.value = "";
  if (current) current.visible = true;
}

async function startHistory(name: string) {
  stopHistory();
  const token = historyToken;
  setStatus(`Loading history ${name}… (the first time computes every diff)`);
  let h: History;
  try {
    const res = await fetch(`/api/history?${new URLSearchParams({ name })}`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? res.statusText);
    h = (await res.json()) as History;
  } catch (err) {
    setStatus(`Could not load history: ${(err as Error).message}`);
    historySelect.value = "";
    return;
  }
  if (token !== historyToken) return;
  const ref = allEntries.find((e) => e.name === h.scans[0].name);
  if (!ref) {
    setStatus(`Snapshot ${h.scans[0].name} is not in the viewer (scans.json)`);
    return;
  }
  // the first snapshot is the main mesh; the others load on demand into its frame
  select.value = String(allEntries.indexOf(ref));
  await loadScan(ref, true);
  if (token !== historyToken) return;
  history = h;
  historySelect.value = name;
  timelineInput.max = String(h.scans.length - 1);
  ticksEl.replaceChildren(
    ...h.scans.map((s, k) => {
      const li = document.createElement("li");
      li.textContent = s.date ? s.date.slice(5, 16).replace("T", " ") : s.name;
      li.title = s.name;
      const n = document.createElement("span");
      n.className = "n";
      const changes = k ? h.steps[k - 1].changes.filter((c) => c !== "not_scanned").length : 0;
      n.textContent = k ? `${changes} change${changes === 1 ? "" : "s"}` : "start";
      li.append(n);
      li.addEventListener("click", () => showStep(k));
      return li;
    }),
  );
  answerEl.textContent = "";
  historyPanel.hidden = false;
  showStep(h.scans.length - 1);
}

/** Show snapshot k, placed in the first snapshot's frame, with the changes that led to it. */
function showStep(k: number) {
  if (!history || !current) return;
  const h = history;
  historyStep = k;
  timelineInput.value = String(k);
  ticksEl.querySelectorAll("li").forEach((li, i) => li.classList.toggle("on", i === k));

  const name = h.scans[k].name;
  // keep the toolbar honest: it names the snapshot on screen (setting .value fires no change event)
  const shown = allEntries.find((e) => e.name === name);
  if (shown) {
    select.value = String(allEntries.indexOf(shown));
    infoEl.textContent = shown.created ? `scanned ${shown.created.replace("T", " ")}` : "";
  }
  current.visible = k === 0;
  for (const [n, mesh] of historyMeshes) mesh.visible = n === name;
  if (k > 0 && !historyMeshes.has(name)) {
    const entry = allEntries.find((e) => e.name === name);
    if (entry) {
      const mesh = new SplatMesh({ url: entry.file });
      historyMeshes.set(name, mesh);
      scene.add(mesh);
      mesh.initialized.then(() => setStatus(`${h.name}: ${name}`)).catch(console.error);
    }
  }
  placeHistory();

  // markers: what changed between k-1 and k
  clearHistoryMarkers();
  const group = new THREE.Group();
  markers = [];
  for (const t of h.tracks) {
    for (const e of t.events) {
      if (e.step !== k || e.type === "not_scanned") continue;
      const colour = COLOURS[e.type];
      const before = t.scans[k - 1];
      const now = t.scans[k];
      if (e.type !== "added" && before) addBox(group, before.bbox, colour, "both");
      if (e.type !== "removed" && now) addBox(group, now.bbox, colour, "both");
      if (e.type === "moved" && e.from && e.to) {
        const from = new THREE.Vector3(...e.from);
        const delta = new THREE.Vector3(...e.to).sub(from);
        const length = delta.length();
        const arrow = new THREE.ArrowHelper(delta.normalize(), from, length, colour, length * 0.18, length * 0.09);
        for (const part of [arrow.line, arrow.cone]) {
          overlay(part.material as THREE.Material);
          part.renderOrder = 1e6;
          markers.push({ material: part.material as THREE.Material & { opacity: number }, side: "both" });
        }
        group.add(arrow);
      }
    }
  }
  historyGroup = group;
  scene.add(group);
  placeHistory();
  const changes = k ? h.steps[k - 1].changes.filter((c) => c !== "not_scanned").length : 0;
  setStatus(k ? `${h.name}: ${name} · ${changes} change${changes === 1 ? "" : "s"} since ${h.scans[k - 1].name}`
    : `${h.name}: ${name} (start)`);
}

function placeHistory() {
  if (!history) return;
  for (const [name, mesh] of historyMeshes) {
    const s = history.scans.find((x) => x.name === name);
    if (!s) continue;
    mesh.matrixAutoUpdate = false;
    mesh.matrix.copy(scanToWorld().multiply(matrixOf(s.to_ref.matrix)));
    mesh.updateMatrixWorld(true);
  }
  if (historyGroup) {
    historyGroup.matrixAutoUpdate = false;
    historyGroup.matrix.copy(scanToWorld());
    historyGroup.updateMatrixWorld(true);
  }
}

timelineInput.addEventListener("input", () => showStep(Number(timelineInput.value)));

askForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const q = askInput.value.trim();
  if (!history || q.length < 2) return;
  answerEl.textContent = "Thinking…";
  let a: AskAnswer;
  try {
    const res = await fetch(`/api/ask?${new URLSearchParams({ history: history.name, q })}`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? res.statusText);
    a = (await res.json()) as AskAnswer;
  } catch (err) {
    answerEl.textContent = `Could not answer: ${(err as Error).message}`;
    return;
  }
  answerEl.textContent = a.answer;
  if (a.scan) {
    const k = history.scans.findIndex((s) => s.name === a.scan);
    if (k >= 0 && k !== historyStep) showStep(k);
  }
  if (a.focus) {
    const half = roomSize * 0.06;
    const c = new THREE.Vector3(...a.focus).applyMatrix4(scanToWorld());
    flyTo(new THREE.Box3(c.clone().subScalar(half), c.clone().addScalar(half)), 1.0);
  }
});

// ---------------------------------------------------------------- UI + render loop

flipBtn.addEventListener("click", () => {
  clearSearch(); // the highlight box was placed for the old orientation
  flipped = !flipped;
  if (current) {
    applyFlip(current);
    placeCompare(); // the compared snapshot and its markers follow the flip
    placeHistory();
    frameMesh(current);
  }
});

resetBtn.addEventListener("click", () => current && frameMesh(current));

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// dev builds only: a handle for poking at the scene from the browser console
if (import.meta.env.DEV) Object.assign(window, { spacediff: { camera, controls, scene, spark, current: () => current } });

renderer.setAnimationLoop((now) => {
  // Spark sorts the splats again only when the view moves. A scan that finishes loading while the
  // camera jumps to it can be left with nothing drawn until the view is dragged: ask again.
  if (current && spark.activeSplats === 0 && !spark.sorting) spark.sortDirty = true;
  updateFlight(now);
  updateMix(now);
  controls.update();
  renderer.render(scene, camera);
});

init();
