// Phone capture page: film (or pick) a video, upload it to the SpaceDiff server, follow the job
// (build snapshot -> find objects -> which room -> diff -> report) and show the result.
import "./capture.css";

type Change = { type: string; label: string; distance: number | null; confidence: number };
type Result = {
  dry_run?: boolean;
  new_room?: boolean;
  before?: string | null;
  after: string;
  ambiguous?: boolean;
  changes?: Change[];
  not_scanned?: number;
  metres_per_unit?: number | null;
  steps?: string[];
};
type Job = {
  id: string;
  label: string;
  status: "queued" | "running" | "done" | "failed" | "cancelled";
  step: number;
  steps: number;
  doing: string;
  detail?: string; // which part of a long step
  seconds?: number; // how long it has been at it
  result: Result | null;
  error: string | null;
  log: string[];
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const nameInput = $<HTMLInputElement>("name");
const beforeSelect = $<HTMLSelectElement>("before");
const qualitySelect = $<HTMLSelectElement>("quality");
const filmError = $<HTMLParagraphElement>("film-error");
const steps = { film: $("step-film"), progress: $("step-progress"), result: $("step-result") };
const bar = $<HTMLProgressElement>("bar");
const JOB_KEY = "spacediff-capture-job";

function show(which: keyof typeof steps) {
  for (const [k, el] of Object.entries(steps)) el.hidden = k !== which;
}

function defaultName(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, "0");
  return `scan_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}`;
}

const TOOL_NAMES: Record<string, string> = { ffmpeg: "ffmpeg", colmap: "COLMAP", brush: "Brush" };

/** Warn before filming if the computer can't build snapshots yet (videos would upload, then stop). */
/** GET JSON, retrying a few times: the API takes a while to start (it loads PyTorch). */
async function getJson<T>(url: string, tries = 6): Promise<T> {
  for (let i = 1; ; i++) {
    try {
      const res = await fetch(url, { cache: "no-store" });
      if (res.ok) return (await res.json()) as T;
      if (res.status !== 502 && res.status !== 503) throw new Error(`${res.status}`);
    } catch (e) {
      if (i >= tries) throw e;
    }
    if (i >= tries) throw new Error("server not ready");
    await new Promise((r) => setTimeout(r, 2500));
  }
}

/** Disk space on the computer, in bytes: what is free, and what a build needs besides the video. */
let room: { free: number; build: number } | null = null;

async function checkTools() {
  try {
    const { missing, free_bytes, build_bytes } =
      await getJson<{ missing: string[]; free_bytes: number; build_bytes: number }>("/api/tools");
    room = { free: free_bytes, build: build_bytes };
    if (!missing.length) return;
    const el = $("tools-warning");
    el.textContent =
      `The computer running SpaceDiff is missing ${missing.map((m) => TOOL_NAMES[m] ?? m).join(" and ")}, ` +
      "so it can't build snapshots yet. Install them first (uv run pipeline/scan.py --check lists what is " +
      "missing); a video uploaded now stops at that step, and resumes when you retry with the same name.";
    el.hidden = false;
  } catch {
    // no server: the upload will say so
  }
}

async function loadSnapshots() {
  try {
    const { scans } = await getJson<{ scans: string[] }>("/api/scans");
    for (const s of scans) beforeSelect.add(new Option(s, s));
  } catch {
    // no server: the upload will say so
  }
}

function fail(msg: string) {
  show("film");
  filmError.textContent = msg;
  filmError.hidden = false;
}

async function errorText(res: Response): Promise<string> {
  try {
    const body = await res.json();
    return body.detail ?? res.statusText;
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

function upload(file: File) {
  filmError.hidden = true;
  // checked here too: a refusal in the middle of sending a big file reaches the page as a lost connection
  if (room && room.free < file.size + room.build) {
    const gb = (n: number) => (n / 1024 ** 3).toFixed(1);
    return fail(`Not enough disk space on the computer: this video needs ${gb(file.size + room.build)} GB free, and ${gb(room.free)} GB is.`);
  }
  const name = nameInput.value.trim() || defaultName();
  const ext = (file.name.split(".").pop() || "mp4").toLowerCase();
  const params = new URLSearchParams({ name, ext });
  if (beforeSelect.value) params.set("before", beforeSelect.value);
  params.set("quality", qualitySelect.value);
  if (new URLSearchParams(location.search).has("dry")) params.set("dry_run", "true");

  show("progress");
  $("progress-title").textContent = "Uploading…";
  $("log").textContent = "";
  $("cancel").hidden = true;
  bar.value = 0;
  const mb = (n: number) => (n / 1024 ** 2).toFixed(0);

  // XMLHttpRequest, not fetch: it reports upload progress
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/upload?${params}`);
  xhr.setRequestHeader("Content-Type", file.type || "application/octet-stream");
  xhr.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    bar.value = e.loaded / e.total;
    $("progress-text").textContent = `${mb(e.loaded)} of ${mb(e.total)} MB`;
  };
  xhr.onerror = () => fail("Could not reach the SpaceDiff server. Is it running, and is this phone on the same Wi-Fi?");
  xhr.onload = async () => {
    const res = new Response(xhr.responseText, { status: xhr.status });
    if (!res.ok) return fail(`Upload refused: ${await errorText(res)}`);
    const job = (await res.json()) as Job;
    localStorage.setItem(JOB_KEY, job.id);
    follow(job.id);
  };
  xhr.send(file);
}

function render(job: Job) {
  $("progress-title").textContent =
    job.status === "queued" ? "Waiting for the GPU…" : job.status === "running" ? "Working…" : "Finishing…";
  bar.value = job.steps ? (job.step - (job.status === "running" ? 0.5 : 0)) / job.steps : 0;
  if (!job.steps) bar.removeAttribute("value");
  const minutes = Math.floor((job.seconds ?? 0) / 60);
  $("progress-text").textContent =
    (job.steps ? `Step ${job.step} of ${job.steps}: ${job.doing}` : job.doing) +
    (job.detail ? ` (${job.detail})` : "") +
    (minutes ? `, ${minutes} min so far` : "");
  $("log").textContent = job.log.join("\n");
  $("cancel").hidden = job.status !== "running" && job.status !== "queued";
}

let following = "";

async function follow(id: string) {
  following = id;
  show("progress");
  for (;;) {
    let job: Job;
    try {
      const res = await fetch(`/api/jobs/${id}`, { cache: "no-store" });
      if (res.status === 404) {
        localStorage.removeItem(JOB_KEY);
        return fail("The server doesn't know this job. Send the same video again with the same name: finished steps are skipped.");
      }
      job = (await res.json()) as Job;
    } catch {
      $("progress-text").textContent = "Lost the server for a moment, retrying…";
      await new Promise((r) => setTimeout(r, 4000));
      continue;
    }
    render(job);
    if (job.status !== "queued" && job.status !== "running") {
      localStorage.removeItem(JOB_KEY);
      return finish(job);
    }
    await new Promise((r) => setTimeout(r, 2000));
  }
}

const ICON: Record<string, string> = { moved: "Moved", removed: "Removed", added: "Added" };

function finish(job: Job) {
  show("result");
  const r = job.result;
  const list = $("changes");
  list.innerHTML = "";
  const report = $<HTMLAnchorElement>("open-report");
  const viewer = $<HTMLAnchorElement>("open-viewer");
  report.hidden = viewer.hidden = true;
  $("retry").hidden = job.status === "done";
  const note = $("result-note");
  note.textContent = "";

  if (job.status === "failed" || !r) {
    $("result-title").textContent = job.status === "cancelled" ? "Cancelled" : "Stopped";
    if (job.status === "cancelled") {
      note.textContent = "The video and the finished steps are kept, so you can continue later.";
      return;
    }
    note.textContent = job.error ?? "The pipeline stopped. The log has the details.";
    const li = document.createElement("li");
    li.className = "log-tail";
    li.textContent = job.log.slice(-6).join("\n");
    list.append(li);
    return;
  }
  if (r.dry_run) {
    $("result-title").textContent = "Plan (dry run)";
    for (const s of r.steps ?? []) list.append(Object.assign(document.createElement("li"), { textContent: s }));
    return;
  }
  if (r.new_room) {
    $("result-title").textContent = "A new room";
    note.textContent = `Saved as ${r.after}. No snapshot shows this room yet; your next video of it will be compared with this one.`;
  } else {
    const changes = r.changes ?? [];
    $("result-title").textContent = changes.length
      ? `${changes.length} change${changes.length > 1 ? "s" : ""} since ${r.before}`
      : `Nothing changed since ${r.before}`;
    for (const c of changes) {
      const li = document.createElement("li");
      li.className = c.type;
      const m = r.metres_per_unit;
      const far = c.type !== "moved" || c.distance == null ? ""
        : m ? ` by ${(c.distance * m).toFixed(2)} m` : ` by ${c.distance.toFixed(2)} units`;
      li.innerHTML = `<b></b> <span></span>`;
      li.querySelector("b")!.textContent = ICON[c.type] ?? c.type;
      li.querySelector("span")!.textContent = `${c.label}${far}`;
      list.append(li);
    }
    const notes = [];
    if (r.not_scanned) notes.push(`${r.not_scanned} object(s) only one video looked at were not counted.`);
    if (r.ambiguous) notes.push("Warning: the alignment is uncertain. Film more of the room before trusting this.");
    note.textContent = notes.join(" ");
    report.href = `/api/report?${new URLSearchParams({ before: r.before!, after: r.after })}`;
    // the viewer diffs the snapshot on screen (before) against "Compare with" (after)
    viewer.href = `/?${new URLSearchParams({ scan: r.before!, compare: r.after })}`;
    report.hidden = viewer.hidden = false;
  }
}

for (const id of ["film", "pick"]) {
  $<HTMLInputElement>(id).addEventListener("change", (e) => {
    const input = e.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = ""; // choosing the same file again still fires "change"
    if (file) upload(file);
  });
}
$("cancel").addEventListener("click", async () => {
  if (!confirm("Stop building this snapshot?")) return;
  $("progress-text").textContent = "Stopping…";
  try {
    await fetch(`/api/jobs/${following}/cancel`, { method: "POST" });
  } catch {
    $("progress-text").textContent = "Could not reach the server, so the job is still running.";
  }
});
$("retry").addEventListener("click", async () => {
  try {
    const res = await fetch(`/api/jobs/${following}/retry`, { method: "POST" });
    if (!res.ok) return fail(await errorText(res));
    localStorage.setItem(JOB_KEY, following);
    follow(following);
  } catch {
    $("result-note").textContent = "Could not reach the SpaceDiff server. Is it running?";
  }
});
$("again").addEventListener("click", () => {
  nameInput.value = defaultName();
  show("film");
});

nameInput.value = defaultName();
loadSnapshots();
checkTools();
// a job still running from before the phone was locked or the page reloaded
const pending = localStorage.getItem(JOB_KEY);
if (pending) follow(pending);
