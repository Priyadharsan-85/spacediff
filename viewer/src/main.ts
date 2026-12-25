import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import "./style.css";
import { headline, MAYBE_NOTE, maybeTitle, SIGN, title, titles, when, scoreText, type Score } from "./names";

/** One entry of public/scans/scans.json, written by pipeline/scan.py */
type ScanEntry = {
  name: string;
  file: string;
  title?: string | null; // given by a person
  created?: string | null;
  frames?: number | null;
  /** a real camera of the scan and the point it looked at (pipeline/scan.py start_view) */
  view?: { position: [number, number, number]; target: [number, number, number]; up?: [number, number, number] } | null;
};

/** One hit from GET /api/search (pipeline/server.py) */
type SearchResult = {
  id: number;
  label: string;
  score: number;
  probability: number;
  named?: boolean; // SpaceDiff's own guess at its name says it is what was asked for
  seen_from?: [number, number, number] | null; // where the camera stood when it saw it best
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
  doubt?: string; // why this is only a maybe
  answer?: "right" | "wrong"; // what someone who knows the room said
  id_before?: number;
  id_after?: number;
  distance?: number;
  from?: Vec3;
  to?: Vec3;
  center?: Vec3;
  bbox_before?: [Vec3, Vec3];
  bbox_after?: [Vec3, Vec3];
  seen_from_before?: Vec3; // where the camera stood when it saw it best
  seen_from_after?: Vec3;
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
  missed: string[]; // changes it did not report, in someone's words
  score: Score;
};

/** A change someone confirmed is certain, whatever the videos show. */
const isMaybe = (c: DiffChange) => !!c.doubt && c.answer !== "right";

// ---------------------------------------------------------------- scene setup

const canvasHost = document.querySelector<HTMLDivElement>("#app")!;
const scanList = document.querySelector<HTMLUListElement>("#scan-list")!;
const flipBtn = document.querySelector<HTMLButtonElement>("#flip")!;
const resetBtn = document.querySelector<HTMLButtonElement>("#reset")!;
const statusEl = document.querySelector<HTMLElement>("#status")!;
const browseEl = document.querySelector<HTMLElement>("#browse")!;
const emptyEl = document.querySelector<HTMLElement>("#empty")!;
const searchForm = document.querySelector<HTMLFormElement>("#search-form")!;
const searchInput = document.querySelector<HTMLInputElement>("#search-input")!;
const resultsEl = document.querySelector<HTMLOListElement>("#results")!;
const elsewhereEl = document.querySelector<HTMLElement>("#elsewhere")!;
const diffPanel = document.querySelector<HTMLElement>("#diff-panel")!;
const diffTitle = document.querySelector<HTMLHeadingElement>("#diff-title")!;
const diffSub = document.querySelector<HTMLElement>("#diff-sub")!;
const mixBar = document.querySelector<HTMLElement>("#mix-bar")!;
const mixInput = document.querySelector<HTMLInputElement>("#mix")!;
const unseenEl = document.querySelector<HTMLElement>("#unseen")!;
const changesEl = document.querySelector<HTMLUListElement>("#changes")!;
const maybeEl = document.querySelector<HTMLDetailsElement>("#maybe")!;
const maybeList = document.querySelector<HTMLUListElement>("#maybe-list")!;
document.querySelector("#maybe-note")!.textContent = MAYBE_NOTE;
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

const renderer = new THREE.WebGLRenderer({ antialias: false }); // AA doesn't help splats
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
canvasHost.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color("#10181a");

const camera = new THREE.PerspectiveCamera(60, 1, 0.01, 1000);
camera.position.set(0, 0, 3);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

const spark = new SparkRenderer({ renderer });
scene.add(spark);

let current: SplatMesh | null = null;
let currentEntry: ScanEntry | null = null;
let highlight: LineSegments2 | null = null;
let roomSize = 1; // diagonal of the loaded scan, for camera distances
let flipped = false; // turned over by hand

// ---------------------------------------------------------------- loading

function setStatus(text: string) {
  statusEl.textContent = text;
}

function applyFlip(mesh: SplatMesh) {
  // Stand the room upright. Camera solvers put it at any angle; the scan's cameras know which way
  // is up. Without them: half a turn around X, because COLMAP's y points down and three.js's up.
  const halfTurn = new THREE.Quaternion(1, 0, 0, 0);
  const up = currentEntry?.view?.up;
  if (up) mesh.quaternion.setFromUnitVectors(new THREE.Vector3(...up).normalize(), new THREE.Vector3(0, 1, 0));
  else mesh.quaternion.copy(halfTurn);
  if (flipped) mesh.quaternion.premultiply(halfTurn);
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

/**
 * Wait until this scan is in the picture. A loaded scan is drawn only after the graphics card has
 * sorted it. That takes a moment, or many seconds while the card is also building a room, and
 * until then the view is black. Ends as well when the scan is taken away again.
 */
function drawn(mesh: SplatMesh): Promise<void> {
  return new Promise((resolve) => {
    const look = () => {
      const visible = spark.activeSplats > 0 && spark.display.mapping.some((m) => m.node === mesh);
      if (visible || !mesh.parent) resolve();
      else requestAnimationFrame(look);
    };
    look();
  });
}

async function loadScan(entry: ScanEntry, keepHistory = false) {
  if (!keepHistory) stopHistory();
  clearSearch();
  stopCompare();
  currentEntry = entry;
  drawScans();
  if (current) {
    scene.remove(current);
    current.dispose();
    current = null;
  }
  setStatus(`Loading ${title(entry.name)}`);

  const mesh = new SplatMesh({ url: entry.file });
  applyFlip(mesh);
  scene.add(mesh);
  current = mesh;

  try {
    await mesh.initialized;
  } catch (err) {
    console.error(err);
    setStatus(`Could not load ${title(entry.name)}`);
    return;
  }
  if (current !== mesh) return; // user picked another scan meanwhile

  frameMesh(mesh);
  const loading = statusEl.textContent;
  void drawn(mesh).then(() => { // not awaited: a comparison can be fetched meanwhile, and its message stays
    if (current === mesh && statusEl.textContent === loading) setStatus("Drag to look around, scroll to move closer");
  });
}

/** The snapshots there are; null if SpaceDiff does not answer (it needs a few seconds to start). */
async function loadManifest(): Promise<ScanEntry[] | null> {
  let res: Response;
  try {
    res = await fetch("/scans/scans.json", { cache: "no-store" });
  } catch {
    return null;
  }
  if (res.status >= 500) return null;
  try {
    const scans = res.ok ? ((await res.json()) as ScanEntry[]) : [];
    return scans.map((s) => ({ ...s, file: `/${s.file}` }));
  } catch {
    return []; // no list yet: `npm run dev` answers with the page itself
  }
}

let allEntries: ScanEntry[] = []; // oldest first
let shownName = ""; // the snapshot on screen: `currentEntry`, or a later one of a timeline

function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...children: (Node | string)[]) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
}

/** The list of snapshots, newest first. Clicking one opens it; Compare diffs it with the open one. */
function drawScans() {
  if (!history) shownName = currentEntry?.name ?? "";
  scanList.replaceChildren(...[...allEntries].reverse().map((entry) => {
    const on = entry.name === shownName;
    const name = title(entry.name);
    const date = entry.created ? when(new Date(entry.created)) : "";
    const open = el("button", { type: "button", className: "open" }, el("b", { textContent: name }),
      el("small", { textContent: date === name ? `${entry.frames ?? "?"} photos` : date }));
    open.addEventListener("click", () => loadScan(entry));
    const li = el("li", { className: on ? "on" : "" }, open);
    if (on) {
      open.setAttribute("aria-current", "true");
      const edit = el("button", { type: "button", className: "compare", textContent: "Edit" });
      edit.setAttribute("aria-label", `Rename or delete ${name}`);
      edit.addEventListener("click", () => openEdit(entry.name));
      li.append(edit);
    } else if (currentEntry) {
      const compare = el("button", { type: "button", className: "compare", textContent: "Compare" });
      compare.setAttribute("aria-label", `Compare ${name} with the open snapshot`);
      compare.addEventListener("click", () => compareWith(entry));
      li.append(compare);
    }
    return li;
  }));
}

/** Diff a snapshot with the open one. The older of the two is always the "before". */
async function compareWith(entry: ScanEntry) {
  const open = currentEntry;
  if (!open) return;
  if ((entry.created ?? "") >= (open.created ?? "")) return startCompare(entry);
  await loadScan(entry);
  if (currentEntry === entry) await startCompare(open);
}

/** Read the list again; returns the names that are new, or null (and changes nothing) without an answer. */
async function refreshScans(): Promise<string[] | null> {
  const scans = await loadManifest();
  if (!scans) return null;
  const known = new Set(allEntries.map((e) => e.name));
  const fresh = scans.filter((e) => !known.has(e.name)).map((e) => e.name);
  // keep the objects already in use: other code compares them by identity
  allEntries = scans.map((e) => allEntries.find((old) => old.name === e.name) ?? e);
  titles.clear();
  for (const e of scans) if (e.title) titles.set(e.name, e.title);
  const none = !allEntries.length;
  emptyEl.hidden = !none;
  searchForm.hidden = none;
  document.querySelector<HTMLElement>("#scans-title")!.hidden = none;
  document.querySelector<HTMLElement>(".tools")!.hidden = none;
  if (fresh.length) drawScans();
  return fresh;
}

/** Say when a video from the phone is being built, and list the snapshot once it is there. */
async function watchBuilds() {
  const line = document.querySelector<HTMLElement>("#building")!;
  let was = false;
  for (;;) {
    try {
      const res = await fetch("/api/jobs", { cache: "no-store" });
      if (res.ok) {
        const { jobs } = (await res.json()) as { jobs: { label: string; status: string; stage: string }[] };
        const job = jobs.find((j) => j.status === "running");
        line.hidden = !job;
        if (job) line.textContent = `Building ${title(job.label.replace(/ \(\d+ MB\)$/, ""))} from a video`;
        if (was || job) {
          const fresh = await refreshScans();
          if (fresh?.length && !currentEntry) await loadScan(allEntries[allEntries.length - 1]);
          if (was && !job) await initHistories(); // the new snapshot may give its room a timeline
        }
        was = !!job;
      }
    } catch {
      line.hidden = true; // the API is not running (yet)
    }
    await new Promise((r) => setTimeout(r, 5000));
  }
}

async function init() {
  for (let tries = 0; !(await refreshScans()); tries++) {
    setStatus(tries < 30 ? "Starting SpaceDiff. This takes a few seconds." : NO_API); // a minute
    await new Promise((r) => setTimeout(r, 2000));
  }
  watchBuilds();
  if (!allEntries.length) return setStatus("");

  // Open ?scan=<name> if given (the capture page links here), else the newest scan;
  // ?compare=<name> then opens the diff against it.
  const params = new URLSearchParams(location.search);
  const byName = (name: string | null) => allEntries.find((e) => e.name === name);
  const start = byName(params.get("scan")) ?? allEntries[allEntries.length - 1];
  await loadScan(start);
  const against = byName(params.get("compare"));
  if (against && against !== start) await startCompare(against);
  await initHistories();
}

// ---------------------------------------------------------------- rename, delete

const editDialog = document.querySelector<HTMLDialogElement>("#edit")!;
const editName = document.querySelector<HTMLInputElement>("#edit-name")!;
const editSave = document.querySelector<HTMLButtonElement>("#edit-save")!;
const editDelete = document.querySelector<HTMLButtonElement>("#edit-delete")!;
const editNote = document.querySelector<HTMLElement>("#edit-note")!;
let editing = "";

/** Ask the API; the answer, or null with the reason shown in the dialog. */
async function askEdit<T>(url: string, method = "GET", note = editNote): Promise<T | null> {
  try {
    const res = await fetch(url, { method });
    const body = await res.json();
    if (res.ok) return body as T;
    note.textContent = `Not done: ${body.detail ?? res.statusText}.`;
  } catch {
    note.textContent = NO_API;
  }
  return null;
}

const objectDialog = document.querySelector<HTMLDialogElement>("#object")!;
const objectName = document.querySelector<HTMLInputElement>("#object-name")!;
const objectNote = document.querySelector<HTMLElement>("#object-note")!;
let naming: { scan: string; id: number; done: (label: string) => void } | null = null;

/** The button next to an object in a list, to correct its name. `done` gets the name now shown. */
function renameButton(scan: string, id: number, label: string, done: (label: string) => void) {
  const b = el("button", { type: "button", className: "rename", textContent: "Rename" });
  b.setAttribute("aria-label", `Rename ${label}`);
  b.addEventListener("click", () => {
    naming = { scan, id, done };
    objectName.value = label;
    objectNote.textContent = "";
    objectDialog.showModal();
    objectName.select();
  });
  return b;
}

document.querySelector("#object-close")!.addEventListener("click", () => objectDialog.close());

document.querySelector("#object-form")!.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!naming) return;
  const { scan, id, done } = naming;
  const url = `/api/scans/${encodeURIComponent(scan)}/objects/${id}/rename?${new URLSearchParams({ label: objectName.value.trim() })}`;
  const answer = await askEdit<{ label: string }>(url, "POST", objectNote);
  if (!answer) return;
  objectDialog.close();
  done(answer.label);
});

async function openEdit(name: string) {
  editing = name;
  editName.value = title(name);
  editNote.textContent = "";
  editSave.disabled = editDelete.disabled = true;
  editDialog.showModal();
  const info = await askEdit<{ bytes: number; editable: boolean }>(`/api/scans/${encodeURIComponent(name)}`);
  if (!info || editing !== name) return;
  editSave.disabled = editDelete.disabled = !info.editable;
  editNote.textContent = info.editable
    ? `Uses ${Math.max(1, Math.round(info.bytes / 1024 ** 2))} MB with its video and comparisons.`
    : "Renaming and deleting only work on the computer SpaceDiff runs on.";
}

document.querySelector("#edit-close")!.addEventListener("click", () => editDialog.close());

document.querySelector("#edit-form")!.addEventListener("submit", async (event) => {
  event.preventDefault();
  const typed = editName.value.trim();
  if (typed === title(editing)) return editDialog.close();
  if (!(await askEdit(`/api/scans/${encodeURIComponent(editing)}/rename?${new URLSearchParams({ title: typed })}`, "POST"))) return;
  editDialog.close();
  await refreshScans();
  drawScans();
  await initHistories();
});

editDelete.addEventListener("click", async () => {
  const name = editing;
  if (!confirm(`Delete "${title(name)}" with its video and comparisons? This can't be undone.`)) return;
  editNote.textContent = "Deleting";
  if (!(await askEdit(`/api/scans/${encodeURIComponent(name)}`, "DELETE"))) return;
  editDialog.close();
  stopHistory();
  stopCompare();
  await refreshScans();
  const next = allEntries[allEntries.length - 1];
  if (next) await loadScan(next);
  else {
    clearSearch();
    if (current) {
      scene.remove(current);
      current.dispose();
    }
    current = currentEntry = null;
    drawScans();
    setStatus("");
  }
  await initHistories();
});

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
    dispose(highlight);
    highlight = null;
  }
}

let searchToken = 0; // a slow answer must not be drawn in a room opened since

function clearSearch() {
  searchToken++;
  removeHighlight();
  resultsEl.hidden = elsewhereEl.hidden = true;
  resultsEl.replaceChildren();
}

// ---------------------------------------------------------------- boxes around objects

/** A snug, upright box from GET /api/boxes (pipeline/boxes.py). Rows of `axes` are its directions. */
type ObjectBox = { center: Vec3; half: Vec3; axes: [Vec3, Vec3, Vec3] };
const boxCache = new Map<string, Promise<Record<string, ObjectBox>>>();

function boxesOf(scan: string): Promise<Record<string, ObjectBox>> {
  let p = boxCache.get(scan);
  if (!p) {
    p = fetch(`/api/boxes?${new URLSearchParams({ scan })}`)
      .then(async (res) => (res.ok ? ((await res.json()).boxes as Record<string, ObjectBox>) : {}))
      .catch(() => ({})); // the looser boxes of the search or diff result are used instead
    boxCache.set(scan, p);
  }
  return p;
}

/** Matrix that takes the cube from -1 to 1 to this box. */
function boxMatrix(b: ObjectBox | [Vec3, Vec3]): THREE.Matrix4 {
  if (Array.isArray(b)) {
    const box = new THREE.Box3(new THREE.Vector3(...b[0]), new THREE.Vector3(...b[1]));
    const half = box.getSize(new THREE.Vector3()).multiplyScalar(0.5);
    return new THREE.Matrix4().makeScale(half.x, half.y, half.z).setPosition(box.getCenter(new THREE.Vector3()));
  }
  const [x, y, z] = b.axes.map((a, i) => new THREE.Vector3(...a).multiplyScalar(b.half[i]));
  return new THREE.Matrix4().makeBasis(x, y, z).setPosition(...b.center);
}

function lines(points: THREE.Vector3[], colour: number): LineSegments2 {
  const geometry = new LineSegmentsGeometry().setPositions(points.flatMap((p) => p.toArray()));
  const mesh = new LineSegments2(geometry, new LineMaterial({ color: colour, linewidth: 2.5 })); // pixels
  overlay(mesh.material);
  mesh.renderOrder = 1e6; // after the splats
  mesh.frustumCulled = false;
  return mesh;
}

function outline(matrix: THREE.Matrix4, colour: number): LineSegments2 {
  const points: THREE.Vector3[] = [];
  for (const axis of [0, 1, 2]) {
    for (const [u, v] of [[-1, -1], [-1, 1], [1, -1], [1, 1]]) {
      for (const w of [-1, 1]) {
        const p = [0, 0, 0];
        p[axis] = w;
        p[(axis + 1) % 3] = u;
        p[(axis + 2) % 3] = v;
        points.push(new THREE.Vector3(...p).applyMatrix4(matrix));
      }
    }
  }
  return lines(points, colour);
}

function dispose(obj: THREE.Object3D) {
  obj.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    if (m.material) for (const x of [m.material].flat()) x.dispose();
  });
}

const UNIT = () => new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));

/** Draw a box around the object and fly the camera to it. */
async function showResult(result: SearchResult) {
  const scan = currentEntry;
  if (!scan) return;
  const box = (await boxesOf(scan.name))[result.id] ?? ([result.bbox_min, result.bbox_max] as [Vec3, Vec3]);
  if (currentEntry !== scan) return; // another snapshot was opened meanwhile
  removeHighlight();
  const world = scanToWorld().multiply(boxMatrix(box));
  highlight = outline(world, 0xffcc00);
  scene.add(highlight);
  const from = result.seen_from && new THREE.Vector3(...result.seen_from).applyMatrix4(scanToWorld());
  flyTo(UNIT().applyMatrix4(world), 0.6, from ?? undefined);
}

/** Ease the camera towards a world-space box. `above` = minimum upward tilt of the view (0..1).
 * `from` = where it was filmed from: look from there, but closer. Other sides may never have been filmed. */
function flyTo(box: THREE.Box3, above = 0.6, from?: THREE.Vector3) {
  const centre = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  // Keep the current viewing side, but look from a bit above so other objects block less.
  const direction = (from ?? camera.position).clone().sub(from ? centre : controls.target);
  const filmed = direction.length();
  direction.normalize();
  if (!from) direction.y = Math.max(direction.y, above);
  direction.normalize();
  const distance = from ? Math.min(filmed, Math.max(size * 3, filmed * 0.6)) : Math.max(size * 2.2, roomSize * 0.45);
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
const NO_API = "SpaceDiff is not answering. Start it with: uv run pipeline/start.py";

function renderResults(results: SearchResult[], open = results[0]) {
  const scan = currentEntry!.name;
  resultsEl.replaceChildren(
    ...results.map((r) => {
      const b = el("button", { type: "button", className: r === open ? "hit on" : "hit" }, r.label,
        el("span", { textContent: r.probability >= CLEAR_MATCH ? `${Math.round(r.probability * 100)}% match` : r.named ? "maybe" : "unlikely" }));
      b.addEventListener("click", () => {
        resultsEl.querySelectorAll(".hit").forEach((x) => x.classList.toggle("on", x === b));
        showResult(r);
      });
      return el("li", {}, b, renameButton(scan, r.id, r.label, (label) => {
        r.label = label;
        renderResults(results, r);
        setStatus("");
      }));
    }),
  );
  resultsEl.hidden = results.length === 0;
}

async function runSearch(query: string) {
  if (!currentEntry) return;
  if (history) stopHistory(); // the search is in the open snapshot, not in a later one of the timeline
  clearSearch();
  const token = searchToken;
  setStatus(`Looking for "${query}"`);
  const slow = setTimeout(() => setStatus(`Looking for "${query}". The first search takes a few seconds.`), 2500);
  let res: Response;
  try {
    const params = new URLSearchParams({ scan: currentEntry.name, q: query, k: "3" });
    res = await fetch(`/api/search?${params}`);
  } catch {
    if (token === searchToken) setStatus(NO_API);
    return;
  } finally {
    clearTimeout(slow);
  }
  if (token !== searchToken) return;
  if (res.status === 404) {
    const body = await res.json().catch(() => ({}));
    setStatus(body.detail ?? "The objects in this room have not been found yet");
    return;
  }
  if (!res.ok) {
    setStatus(NO_API);
    return;
  }
  const { results } = (await res.json()) as { results: SearchResult[] };
  renderResults(results);
  lookElsewhere(query, token, results[0]?.probability >= CLEAR_MATCH);
  if (results.length) {
    showResult(results[0]);
    // things that are not in the room score under 3 %; so do vague words ("something round"),
    // so still show the closest object, but say that it is only that
    setStatus(
      results[0].probability >= CLEAR_MATCH
        ? `Found: ${results[0].label}`
        : results[0].named
        ? `This may be the ${results[0].label}, but SpaceDiff is not sure.`
        : `Nothing here clearly matches "${query}". The closest is the ${results[0].label}.`,
    );
  } else {
    setStatus(`Nothing found for "${query}"`);
  }
}

type Seen = { scan: string; same_room: boolean; created: string; label: string };

/** Other rooms that have it too; or, when it is not here, where and when it was last seen. */
async function lookElsewhere(query: string, token: number, here: boolean) {
  const scan = currentEntry!.name;
  let found: Seen[];
  try {
    const res = await fetch(`/api/last-seen?${new URLSearchParams({ scan, q: query })}`);
    if (!res.ok) return;
    found = ((await res.json()) as { found: Seen[] }).found;
  } catch {
    return; // the search itself has its answer; this is an extra
  }
  if (token !== searchToken || !found.length) return;
  document.querySelector("#elsewhere-title")!.textContent = here ? "Also in other rooms" : "Last seen";
  document.querySelector("#elsewhere-list")!.replaceChildren(...found.map((f) => {
    const date = f.created ? when(new Date(f.created)) : "";
    const b = el("button", { type: "button", className: "open" }, el("b", { textContent: f.label }),
      el("small", { textContent: `${title(f.scan)}${date && date !== title(f.scan) ? `, ${date}` : ""}${f.same_room ? ", this room" : ""}` }));
    b.addEventListener("click", async () => {
      const entry = allEntries.find((e) => e.name === f.scan);
      if (!entry) return;
      await loadScan(entry);
      if (currentEntry === entry) runSearch(query);
    });
    return el("li", {}, b);
  }));
  elsewhereEl.hidden = false;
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

let other: SplatMesh | null = null; // the snapshot we compare with, placed on top of `current`
let diffData: DiffResult | null = null;
let diffGroup: THREE.Group | null = null; // boxes + arrows, in the BEFORE scan's coordinates
let maybeGroup: THREE.Group | null = null; // the part of it that belongs to the maybes: shown while their list is open
type Marker = { material: THREE.Material & { opacity: number }; side: "before" | "after" | "both"; change?: DiffChange };
let markers: Marker[] = [];
let clicked: DiffChange | null = null; // the change that is looked at: the boxes of the others are dimmed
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
  const afterToBefore = matrixOf(diffData.align.after_to_before.matrix);
  other.matrixAutoUpdate = false;
  other.matrix.copy(scanToWorld().multiply(afterToBefore));
  other.updateMatrixWorld(true);
  if (diffGroup) {
    diffGroup.matrixAutoUpdate = false;
    diffGroup.matrix.copy(scanToWorld());
    diffGroup.updateMatrixWorld(true);
  }
}

function addBox(group: THREE.Group, matrix: THREE.Matrix4, colour: number, side: Marker["side"]) {
  const mesh = outline(matrix, colour);
  group.add(mesh);
  markers.push({ material: mesh.material, side });
}

/** `thing`: the box of what moved. The head is as big as it: one that grew with the distance hid half a room. */
function addArrow(group: THREE.Group, a: Vec3, b: Vec3, colour: number, thing?: THREE.Matrix4) {
  const half = new THREE.Vector3().setFromMatrixScale(thing ?? new THREE.Matrix4());
  const size = thing ? 2 * Math.max(half.x, half.y, half.z) : Infinity;
  const from = new THREE.Vector3(...a), to = new THREE.Vector3(...b);
  const length = from.distanceTo(to);
  const shaft = lines([from, to], colour);
  const tip = Math.min(length * 0.16, size * 0.3);
  const head = new THREE.Mesh(new THREE.ConeGeometry(tip * 0.28, tip, 16), new THREE.MeshBasicMaterial({ color: colour }));
  overlay(head.material);
  head.renderOrder = 1e6;
  head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), to.clone().sub(from).normalize());
  head.position.copy(to).lerp(from, tip / 2 / length); // the cone's middle: its point is on the spot
  group.add(shaft, head);
  for (const m of [shaft.material, head.material]) markers.push({ material: m, side: "both" });
}

type Boxes = Record<string, ObjectBox>;
let diffBoxes: { before: Boxes; after: Boxes } = { before: {}, after: {} };

/** The boxes of a change, as matrices in the BEFORE scan's coordinates. */
function changeBoxes(c: DiffChange): { before?: THREE.Matrix4; after?: THREE.Matrix4 } {
  const a = c.id_before === undefined ? undefined : diffBoxes.before[c.id_before];
  const b = c.id_after === undefined ? undefined : diffBoxes.after[c.id_after];
  return {
    before: c.bbox_before && boxMatrix(a ?? c.bbox_before),
    after: c.bbox_after && (b ? matrixOf(diffData!.align.after_to_before.matrix).multiply(boxMatrix(b)) : boxMatrix(c.bbox_after)),
  };
}

function buildMarkers(diff: DiffResult): THREE.Group {
  const all = new THREE.Group();
  maybeGroup = new THREE.Group();
  maybeGroup.visible = maybeEl.open;
  all.add(maybeGroup);
  markers = [];
  for (const c of diff.changes) {
    if (c.type === "not_scanned") continue; // only one scan looked there: not a change, no box
    if (c.answer === "wrong") continue;
    const group = isMaybe(c) ? maybeGroup : all;
    const first = markers.length;
    const { before, after } = changeBoxes(c);
    if (before) addBox(group, before, COLOURS[c.type], c.type === "moved" ? "before" : "both");
    if (after) addBox(group, after, COLOURS[c.type], c.type === "moved" ? "after" : "both");
    if (c.type === "moved" && c.from && c.to) addArrow(group, c.from, c.to, COLOURS[c.type], after ?? before);
    for (const mk of markers.slice(first)) mk.change = c;
  }
  return all;
}

/** Fly to a change. Of a thing that moved far, only one place fits on the screen: the one in the
 * snapshot the slider is on. */
function showChange(c: DiffChange) {
  const { before, after } = changeBoxes(c);
  const atAfter = !!mixAnimation || Number(mixInput.value) === 1000; // the sweep ends there
  const old = c.type === "removed" || (c.type === "moved" && !atAfter && Number(mixInput.value) < 500);
  const [here, there] = old ? [before ?? after, after] : [after ?? before, before];
  if (!here) return;
  const world = (m: THREE.Matrix4) => UNIT().applyMatrix4(scanToWorld().multiply(m));
  const box = world(here);
  if (c.type === "moved" && there) {
    const both = box.clone().union(world(there));
    const length = (b: THREE.Box3) => b.getSize(new THREE.Vector3()).length();
    if (length(both) < Math.max(3 * length(box), roomSize * 0.2)) box.copy(both);
  }
  const from = old ? c.seen_from_before : c.seen_from_after;
  // not known where it was filmed from: steeply from above, where neighbours hide less of it
  flyTo(box, 1.2, from && new THREE.Vector3(...from).applyMatrix4(scanToWorld()));
  // once there, fade from before to after, so it is seen to happen; not if the slider was put elsewhere
  if (atAfter) mixAnimation = { start: performance.now() + FLIGHT_MS };
}

function renderChanges(diff: DiffResult, open?: DiffChange) {
  const real = diff.changes.filter((c) => c.type !== "not_scanned");
  const sure = real.filter((c) => !isMaybe(c)), maybe = real.filter(isMaybe);
  const counted = (list: DiffChange[]) => list.filter((c) => c.answer !== "wrong").length;
  const unseen = diff.changes.filter((c) => c.type === "not_scanned");
  const mpu = diff.metres_per_unit;
  diffTitle.textContent = headline(counted(sure), counted(maybe));
  diffSub.textContent = `From ${title(diff.before)} to ${title(diff.after)}` + (counted(maybe) ? `. ${counted(maybe)} more under Maybe, below.` : "");
  const rows = (list: DiffChange[]) =>
    list.map((c) => {
      const what = el("button", { type: "button", className: "what" }, el("b", { textContent: c.label }), ` ${c.type}`);
      if (isMaybe(c)) what.append(el("span", { className: "why", textContent: c.doubt }));
      const side = c.type === "moved" && c.distance ? (mpu ? `${(c.distance * mpu).toFixed(2)} m` : "") : "";
      const li = el("li", { className: [c.type, c.answer, c === open && "on"].filter(Boolean).join(" ") },
        el("span", { className: "sign", textContent: SIGN[c.type] }), what, el("span", { className: "side", textContent: side }));
      const [scan, id] = c.id_before !== undefined ? [diff.before, c.id_before] : [diff.after, c.id_after!];
      li.append(renameButton(scan, id, c.label, (label) => {
        c.label = label;
        renderChanges(diff, c);
      }), answerButtons(diff, c));
      what.addEventListener("click", () => {
        diffPanel.querySelectorAll(".changes li").forEach((x) => x.classList.toggle("on", x === li));
        clicked = c;
        showChange(c);
      });
      return li;
    });
  changesEl.replaceChildren(...rows(sure));
  maybeList.replaceChildren(...rows(maybe));
  maybeEl.hidden = !maybe.length;
  renderCheck(diff);
  document.querySelector("#maybe-title")!.textContent = maybeTitle(maybe.length);
  // objects where only one scan looked: can't say if they changed, so not listed as changes
  const names = [...new Set(unseen.map((c) => c.label))].sort().join(", ");
  unseenEl.textContent = `Not counted, because only one scan looked there: ${names}.`;
  unseenEl.hidden = !unseen.length;
  const o = diff.objects;
  diffMetaEl.textContent =
    `${o.matched} of ${o.before} objects matched, ${o.unchanged} unchanged · ` +
    `${Math.round(diff.align.fitness * 100)}% overlap, scale ×${diff.align.after_to_before.scale.toFixed(3)}` +
    lightingNote(diff.align) +
    coverageNote(diff.align);
  reportLink.href = `/api/report?${new URLSearchParams({ before: diff.before, after: diff.after })}`;
  browseEl.hidden = true;
  diffPanel.hidden = mixBar.hidden = false;
  diffPanel.scrollIntoView({ block: "nearest" });
}

/** Right or wrong, on the selected row. Clicking the answer again takes it back. */
function answerButtons(diff: DiffResult, c: DiffChange) {
  const box = el("div", { className: "answers" });
  for (const said of ["right", "wrong"] as const) {
    const b = el("button", { type: "button", textContent: said === "right" ? "Right" : "Wrong" });
    b.setAttribute("aria-pressed", String(c.answer === said));
    b.setAttribute("aria-label", `${c.label} ${c.type}: ${said}`);
    b.addEventListener("click", async () => {
      const next = c.answer === said ? undefined : said;
      const params: Record<string, string> = { type: c.type, said: next ?? "" };
      if (c.id_before !== undefined) params.id_before = String(c.id_before);
      if (c.id_after !== undefined) params.id_after = String(c.id_after);
      if (!(await tell(diff, "answer", params))) return;
      c.answer = next;
      if (diff !== diffData) return; // another comparison was opened meanwhile
      if (isMaybe(c)) maybeEl.open = true;
      redrawMarkers();
      renderChanges(diff, c);
      diffPanel.querySelector<HTMLElement>(".changes li.on .what")?.focus({ preventScroll: true });
    });
    box.append(b);
  }
  return box;
}

const checkNote = document.querySelector<HTMLElement>("#check-note")!;
const missedInput = document.querySelector<HTMLInputElement>("#missed-input")!;

/** Send an answer about a comparison; it comes back with the new score. */
async function tell(diff: DiffResult, what: "answer" | "missed", params: Record<string, string>, method = "POST"): Promise<boolean> {
  checkNote.textContent = "";
  const query = new URLSearchParams({ before: diff.before, after: diff.after, ...params });
  const now = await askEdit<Pick<DiffResult, "score" | "missed">>(`/api/diff/${what}?${query}`, method, checkNote);
  if (now) Object.assign(diff, now);
  return !!now;
}

function renderCheck(diff: DiffResult) {
  document.querySelector("#check-score")!.textContent = scoreText(diff.score);
  document.querySelector("#missed")!.replaceChildren(...diff.missed.map((what) => {
    const b = el("button", { type: "button", className: "btn quiet", textContent: "Remove" });
    b.setAttribute("aria-label", `Remove ${what}`);
    b.addEventListener("click", async () => {
      if ((await tell(diff, "missed", { what }, "DELETE")) && diff === diffData) renderCheck(diff);
    });
    return el("li", {}, el("span", { textContent: `Missed: ${what}` }), b);
  }));
}

document.querySelector("#missed-form")!.addEventListener("submit", async (event) => {
  event.preventDefault();
  const diff = diffData, what = missedInput.value.trim();
  if (!diff || !what || !(await tell(diff, "missed", { what }))) return;
  missedInput.value = "";
  if (diff === diffData) renderCheck(diff);
});

/** The boxes again, after an answer: a wrong change has none. */
function redrawMarkers() {
  if (!diffData) return;
  if (diffGroup) {
    diffGroup.removeFromParent();
    dispose(diffGroup);
  }
  diffGroup = buildMarkers(diffData);
  scene.add(diffGroup);
  placeCompare();
  setMix(Number(mixInput.value) / 1000);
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
    dispose(diffGroup);
    diffGroup = null;
  }
  markers = [];
  clicked = null;
  diffData = null;
  mixAnimation = null;
  checkNote.textContent = missedInput.value = "";
  diffPanel.hidden = mixBar.hidden = true;
  browseEl.hidden = false;
  if (current) current.opacity = 1;
}

maybeEl.addEventListener("toggle", () => {
  if (maybeGroup) maybeGroup.visible = maybeEl.open;
  if (!maybeEl.open && clicked && isMaybe(clicked)) clicked = null; // its box is hidden now
});

async function startCompare(entry: ScanEntry) {
  if (!currentEntry) return;
  stopHistory();
  clearSearch();
  stopCompare();
  const token = compareToken;
  if (entry.name === currentEntry.name) return;
  setStatus(`Comparing with ${title(entry.name)}. The first time takes about 20 seconds.`);
  let res: Response;
  try {
    const params = new URLSearchParams({ before: currentEntry.name, after: entry.name });
    res = await fetch(`/api/diff?${params}`);
  } catch {
    setStatus(NO_API);
    return;
  }
  if (token !== compareToken) return;
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    setStatus(body.detail ?? NO_API);
    return;
  }
  const diff = (await res.json()) as DiffResult;
  const [before, after] = await Promise.all([boxesOf(diff.before), boxesOf(diff.after)]);
  if (token !== compareToken) return;
  diffData = diff;
  diffBoxes = { before, after };
  maybeEl.open = diff.changes.every((c) => isMaybe(c) || c.type === "not_scanned"); // nothing else to show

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
    setStatus(`Could not load ${title(entry.name)}`);
    return;
  }
  if (token !== compareToken) return;
  setStatus(`Loading ${title(entry.name)}`);
  await drawn(mesh);
  if (token !== compareToken) return;
  setStatus(diffData.align.ambiguous ? "These two scans may not line up correctly. Film more of the room to be sure." : "");
  mixAnimation = { start: performance.now() }; // sweep before → after once, so the change is seen
}

const MIX_MS = 1800;

function updateMix(now: number) {
  if (mixAnimation) {
    const t = Math.min(1, Math.max(0, (now - mixAnimation.start) / MIX_MS));
    const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    mixInput.value = String(Math.round(ease * 1000));
    setMix(ease);
    if (t === 1) mixAnimation = null;
  }
  // gentle pulse so changes catch the eye
  const pulse = 0.75 + 0.25 * Math.sin(now / 260);
  const one = clicked && markers.some((mk) => mk.change === clicked); // not if it was called wrong: that has no box
  for (const mk of markers) {
    mk.material.opacity = (mk.material.userData.base ?? 1) * pulse * (one && mk.change !== clicked ? 0.15 : 1);
  }
}

mixInput.addEventListener("input", () => {
  mixAnimation = null;
  setMix(Number(mixInput.value) / 1000);
});

// ---------------------------------------------------------------- history: timeline + ask

/** GET /api/history (pipeline/history.py). Coordinates are in the FIRST snapshot's frame. */
type TrackScan = { id: number; label: string; center: Vec3; bbox: [Vec3, Vec3] } | null;
type HistoryEvent = { step: number; type: DiffChange["type"]; distance?: number; from?: Vec3; to?: Vec3; doubt?: string };
type History = {
  name: string;
  metres_per_unit: number | null;
  scans: { name: string; date: string | null; to_ref: { matrix: number[][] } }[];
  steps: { before: string; after: string; changes: string[] }[];
  tracks: { track: number; label: string; present: boolean[]; scans: TrackScan[]; events: HistoryEvent[] }[];
};
type AskAnswer = { answer: string; intent: string; track: number | null; focus: Vec3 | null; scan: string | null; seen_from?: Vec3 | null };

const historyList = document.querySelector<HTMLUListElement>("#history-list")!;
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
let historyBoxes: Boxes[] = []; // per snapshot

function matrixOf(m: number[][]): THREE.Matrix4 {
  return new THREE.Matrix4().set(...(m.flat() as [number, number, number, number, number, number, number,
    number, number, number, number, number, number, number, number, number]));
}

async function initHistories(attempt = 0) {
  let found: { name: string; snapshots: number }[] | null = null;
  try {
    const res = await fetch("/api/histories");
    if (res.ok) found = ((await res.json()) as { histories: { name: string; snapshots: number }[] }).histories;
  } catch {
    // API not reachable (yet)
  }
  if (found === null) {
    // the API may still be starting (the dev proxy answers 502): try again for about a minute
    if (attempt < 20) setTimeout(() => initHistories(attempt + 1), 3000);
    return;
  }
  document.querySelector<HTMLElement>("#history-block")!.hidden = !found.length;
  historyList.replaceChildren(...found.map(({ name: n, snapshots }) => {
    const b = el("button", { type: "button", className: "open" }, el("b", { textContent: title(n) }), el("small", { textContent: `Every change across ${snapshots} snapshots` }));
    b.addEventListener("click", () => startHistory(n));
    return el("li", {}, b);
  }));
}

function clearHistoryMarkers() {
  if (!historyGroup) return;
  historyGroup.removeFromParent();
  dispose(historyGroup);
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
  drawScans();
  if (current) current.visible = true;
}

async function startHistory(name: string) {
  stopHistory();
  const token = historyToken;
  setStatus(`Loading the timeline of ${title(name)}. The first time takes longer.`);
  let h: History;
  try {
    const res = await fetch(`/api/history?${new URLSearchParams({ name })}`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? res.statusText);
    h = (await res.json()) as History;
  } catch (err) {
    setStatus(`Could not load the timeline: ${(err as Error).message}`);
    return;
  }
  if (token !== historyToken) return;
  const ref = allEntries.find((e) => e.name === h.scans[0].name);
  if (!ref) {
    setStatus(`Snapshot ${h.scans[0].name} is not in the viewer (scans.json)`);
    return;
  }
  // the first snapshot is the main mesh; the others load on demand into its frame
  await loadScan(ref, true);
  if (token !== historyToken) return;
  historyBoxes = await Promise.all(h.scans.map((s) => boxesOf(s.name)));
  if (token !== historyToken) return;
  history = h;
  timelineInput.max = String(h.scans.length - 1);
  ticksEl.replaceChildren(
    ...h.scans.map((s, k) => {
      const [changes, maybe] = changesAt(h, k);
      const b = el("button", { type: "button", title: title(s.name) }, s.date ? when(new Date(s.date)).replace(/ \d{4}/, "") : title(s.name),
        el("small", { textContent: k ? `${changes} change${changes === 1 ? "" : "s"}${andMaybe(maybe)}` : "first" }));
      b.addEventListener("click", () => showStep(k));
      return el("li", {}, b);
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
  shownName = name; // the list marks the snapshot on screen
  drawScans();
  current.visible = k === 0;
  for (const [n, mesh] of historyMeshes) mesh.visible = n === name;
  if (k > 0 && !historyMeshes.has(name)) {
    const entry = allEntries.find((e) => e.name === name);
    if (entry) {
      const mesh = new SplatMesh({ url: entry.file });
      historyMeshes.set(name, mesh);
      scene.add(mesh);
      mesh.initialized.catch(console.error);
    }
  }
  placeHistory();

  // markers: what changed between k-1 and k
  clearHistoryMarkers();
  const group = new THREE.Group();
  markers = [];
  for (const t of h.tracks) {
    for (const e of t.events) {
      if (e.step !== k || e.type === "not_scanned" || e.doubt) continue; // a maybe is counted, not drawn
      const colour = COLOURS[e.type];
      const boxAt = (j: number) => {
        const o = t.scans[j];
        const snug = o && historyBoxes[j]?.[o.id];
        return snug ? matrixOf(h.scans[j].to_ref.matrix).multiply(boxMatrix(snug)) : o && boxMatrix(o.bbox);
      };
      const before = boxAt(k - 1), now = boxAt(k);
      if (e.type !== "added" && before) addBox(group, before, colour, "both");
      if (e.type !== "removed" && now) addBox(group, now, colour, "both");
      if (e.type === "moved" && e.from && e.to) addArrow(group, e.from, e.to, colour, now ?? before ?? undefined);
    }
  }
  historyGroup = group;
  scene.add(group);
  placeHistory();
  const [changes, maybe] = changesAt(h, k);
  setStatus(k ? `${title(name)}: ${changes} change${changes === 1 ? "" : "s"}${andMaybe(maybe)} since the one before` : `${title(name)}: the first snapshot`);
}

/** How many certain changes and how many maybes there are between snapshot k and the one before. */
function changesAt(h: History, k: number): [number, number] {
  const events = h.tracks.flatMap((t) => t.events).filter((e) => e.step === k && e.type !== "not_scanned");
  const maybe = events.filter((e) => e.doubt).length;
  return [events.length - maybe, maybe];
}

const andMaybe = (n: number) => (n ? ` and ${n} maybe` : "");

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
  answerEl.textContent = "Looking through the timeline";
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
    flyTo(new THREE.Box3(c.clone().subScalar(half), c.clone().addScalar(half)), 1.0,
      a.seen_from ? new THREE.Vector3(...a.seen_from).applyMatrix4(scanToWorld()) : undefined);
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

resetBtn.addEventListener("click", () => {
  clicked = null; // all changes again
  if (current) frameMesh(current);
});
document.querySelector("#diff-back")!.addEventListener("click", () => {
  stopCompare();
  setStatus("");
});
document.querySelector("#history-close")!.addEventListener("click", () => {
  stopHistory();
  setStatus("");
});

/** The room fills whatever space the panel leaves it. What the camera looks at is in the middle of the
 * part that can be seen: above the slider or the timeline, not behind it. */
const fitted = new THREE.Vector2();
const fit = new ResizeObserver(() => {
  const { clientWidth: w, clientHeight: h } = canvasHost;
  if (!w || !h) return;
  const covered = Math.max(mixBar.offsetHeight, historyPanel.offsetHeight); // hidden ones are 0
  camera.aspect = w / h;
  camera.setViewOffset(w, h, 0, Math.min(covered, h * 0.7) / 2, w, h);
  if (fitted.x !== w || fitted.y !== h) renderer.setSize(w, h);
  fitted.set(w, h);
});
for (const e of [canvasHost, mixBar, historyPanel]) fit.observe(e);

const phoneDialog = document.querySelector<HTMLDialogElement>("#phone")!;
document.querySelector("#phone-open")!.addEventListener("click", async () => {
  // already on a phone: no need for a code to scan
  if (matchMedia("(pointer: coarse) and (max-width: 820px)").matches) return void (location.href = "/capture.html");
  const text = document.querySelector<HTMLElement>("#phone-text")!;
  const qr = document.querySelector<HTMLElement>("#phone-qr")!;
  text.textContent = "Getting the address";
  qr.replaceChildren();
  phoneDialog.showModal();
  try {
    const url = `/api/phone?${new URLSearchParams({ port: location.port || "80" })}`;
    const res = await fetch(url).catch(() => fetch(url)); // once more, before saying that it failed
    const body = await res.json();
    if (!res.ok) throw new Error(body.detail);
    qr.innerHTML = body.qr; // made by our own server (segno)
    text.textContent = `Scan this with the camera of a phone on the same Wi-Fi, or open ${body.url}`;
  } catch (err) {
    text.textContent = err instanceof SyntaxError || err instanceof TypeError ? NO_API : (err as Error).message;
  }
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
