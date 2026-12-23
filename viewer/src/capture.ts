// Phone capture page: film (or pick) a video, look at it, send it to the SpaceDiff server, follow
// the build (snapshot -> objects -> which room -> diff -> report) and show the result.
import "./capture.css";
import { headline, MAYBE_NOTE, maybeTitle, SIGN, title, titles } from "./names";

type Change = { type: string; label: string; distance: number | null; confidence: number; doubt?: string | null };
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
  stage: string; // one of STAGES below (pipeline/jobs.py)
  doing: string;
  detail: string; // which part of a long step
  seconds: number; // how long it has been at it
  result: Result | null;
  error: string | null;
  refused: boolean;
  on_battery?: boolean;
  log: string[];
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const nameInput = $<HTMLInputElement>("name");
const beforeSelect = $<HTMLSelectElement>("before");
const sendBtn = $<HTMLButtonElement>("send");
const preview = $<HTMLVideoElement>("preview");
const notice = $("notice");
const steps = { film: $("step-film"), review: $("step-review"), progress: $("step-progress"), result: $("step-result") };
const JOB_KEY = "spacediff-capture-job";
const CAMERA_KEY = "spacediff-camera-open";

function show(which: keyof typeof steps) {
  for (const [k, el] of Object.entries(steps)) el.hidden = k !== which;
  window.scrollTo(0, 0);
}

function tell(msg: string, bad = false) {
  notice.textContent = msg;
  notice.classList.toggle("bad", bad);
  notice.hidden = !msg;
}

function fail(msg: string) {
  show(video ? "review" : "film");
  tell(msg, true);
  notice.scrollIntoView({ block: "center" });
}

function defaultName(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, "0");
  return `scan_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

/** GET JSON, retrying a few times: the API takes a while to start (it loads PyTorch). */
async function getJson<T>(url: string, tries = 6): Promise<T> {
  for (let i = 1; ; i++) {
    try {
      const res = await fetch(url, { cache: "no-store" });
      if (res.ok) return (await res.json()) as T;
      if (res.status < 500) throw new Error(`${res.status}`);
    } catch (e) {
      if (i >= tries) throw e;
    }
    if (i >= tries) throw new Error("server not ready");
    await new Promise((r) => setTimeout(r, 2500));
  }
}

// ---------------------------------------------------------------- before filming

const TOOL_NAMES: Record<string, string> = { ffmpeg: "ffmpeg", colmap: "COLMAP", brush: "Brush" };

/** Warn before filming if the computer can't build snapshots yet (videos would upload, then stop). */
async function checkComputer() {
  try {
    const { missing } = await getJson<{ missing: string[] }>("/api/tools");
    if (missing.length) {
      tell(`Your computer can't build rooms yet: ${missing.map((m) => TOOL_NAMES[m] ?? m).join(" and ")} is missing. ` +
        "On the computer, run: uv run pipeline/scan.py --check");
    }
    const { scans, titles: given } = await getJson<{ scans: string[]; titles: Record<string, string> }>("/api/scans");
    for (const [name, text] of Object.entries(given)) titles.set(name, text);
    for (const s of scans.reverse()) beforeSelect.add(new Option(title(s), s));
  } catch {
    tell("Can't reach SpaceDiff on your computer. Check that it is running and that this phone is on the same Wi-Fi, then reload this page.", true);
  }
}

const jobName = (job: Job) => title(job.label.replace(/ \(\d+ MB\)$/, ""));

/** Videos sent before, from any phone: a build can be found again after this page was closed. */
async function loadRecent() {
  const { jobs } = await getJson<{ jobs: Job[] }>("/api/jobs").catch(() => ({ jobs: [] as Job[] }));
  $("recent").hidden = !jobs.length;
  $("recent-list").replaceChildren(...jobs.slice(0, 5).map((job) => {
    const li = document.createElement("li");
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: jobName(job) });
    const n = job.result?.changes?.length ?? 0;
    const state = Object.assign(document.createElement("span"), {
      className: job.status,
      textContent: job.status === "running" ? "Building" : job.status === "queued" ? "Waiting"
        : job.status === "failed" ? "Stopped" : job.status === "cancelled" ? "Paused"
        : job.result?.new_room ? "New room" : n ? `${n} change${n > 1 ? "s" : ""}` : "No changes",
    });
    b.append(state);
    b.addEventListener("click", () => follow(job.id));
    li.append(b);
    return li;
  }));
}

// ---------------------------------------------------------------- the chosen video

let video: File | null = null;
const MIN_SECONDS = 10; // pipeline/check_video.py refuses shorter videos and warns under 25
const GOOD_SECONDS = 25;
const GOOD_LINES = 720; // some phones record 640 x 480 when a web page asks for a video

function review(file: File) {
  tell("");
  video = file;
  const verdict = $("verdict");
  const mb = `${Math.max(1, Math.round(file.size / 1024 ** 2))} MB`;
  const say = (cls: string, text: string) => {
    verdict.className = `verdict ${cls}`;
    verdict.textContent = text;
  };
  say("", `Looking at the video (${mb})`);
  const usable = (yes: boolean) => {
    sendBtn.hidden = $("options").hidden = !yes;
    $("review-title").textContent = yes ? "Send this video?" : "This video is too short";
  };
  usable(true);
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.hidden = false;
  preview.onloadedmetadata = () => {
    const s = preview.duration;
    if (!Number.isFinite(s)) return say("", mb);
    const length = `${Math.round(s)} seconds, ${mb}`;
    if (s < MIN_SECONDS) {
      usable(false);
      say("bad", `It is ${Math.floor(s)} seconds long. Building a room takes at least ${MIN_SECONDS}, and 30 to 60 works best.`);
    } else if (preview.videoWidth && Math.min(preview.videoWidth, preview.videoHeight) < GOOD_LINES) {
      say("warn", `${length}, but only ${preview.videoWidth} x ${preview.videoHeight} pixels: small things will be missed. `
        + "Film it with the phone's Camera app at 1080p, then choose that video.");
    } else if (s < GOOD_SECONDS) say("warn", `${length}. This can work, but 30 to 60 seconds is much safer.`);
    else say("ok", `${length}. Good length.`);
  };
  // some phones can't play their own format in the browser; the computer still can
  preview.onerror = () => {
    preview.hidden = true;
    say("", `${file.name}, ${mb}. This browser can't show it, but it can still be sent.`);
  };
  preview.src = URL.createObjectURL(file);
  show("review");
}

for (const id of ["film", "pick"]) {
  const input = $<HTMLInputElement>(id);
  input.addEventListener("click", () => sessionStorage.setItem(CAMERA_KEY, id));
  input.addEventListener("cancel", () => sessionStorage.removeItem(CAMERA_KEY));
  input.addEventListener("change", () => {
    sessionStorage.removeItem(CAMERA_KEY);
    const file = input.files?.[0];
    if (file) review(file);
  });
}

$("discard").addEventListener("click", home);

function home() {
  video = null;
  preview.removeAttribute("src");
  for (const id of ["film", "pick"]) $<HTMLInputElement>(id).value = ""; // the same file can be chosen again
  tell("");
  show("film");
  loadRecent();
}

async function errorText(res: Response): Promise<string> {
  try {
    const body = await res.json();
    return typeof body.detail === "string" ? body.detail : res.statusText;
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

// ---------------------------------------------------------------- sending

/** The computer said no, for a reason that trying again won't change. */
class Refused extends Error {}

let sending: AbortController | null = null;
window.addEventListener("beforeunload", (e) => {
  if (sending) e.preventDefault(); // the rest of the video can only be sent while the page is open
});

const PIECE = 8 * 1024 ** 2;
const QUIET_MS = 20_000; // no bytes moved for this long: the connection is dead, even if nobody said so

/** The same video always gets the same key, so choosing it again continues an upload that was cut off
 *  (cyrb53, a small hash: the browser's own needs https). */
function keyOf(file: File): string {
  const hash = (seed: number) => {
    let a = 0xdeadbeef ^ seed, b = 0x41c6ce57 ^ seed;
    for (const ch of `${file.name}|${file.size}|${file.lastModified}`) {
      a = Math.imul(a ^ ch.codePointAt(0)!, 2654435761);
      b = Math.imul(b ^ ch.codePointAt(0)!, 1597334677);
    }
    a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909);
    b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);
    return [a, b].map((n) => (n >>> 0).toString(16).padStart(8, "0")).join("");
  };
  return hash(1) + hash(2);
}

/** One request. Rejects with Refused if the computer said no, else (lost, too slow, still starting) an Error. */
function call<T>(method: string, url: string, signal: AbortSignal, body?: Blob, progress?: (bytes: number) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest(); // not fetch: it reports upload progress
    let quiet = 0;
    const alive = () => {
      clearTimeout(quiet);
      quiet = window.setTimeout(() => xhr.abort(), QUIET_MS);
    };
    const stop = () => xhr.abort();
    signal.addEventListener("abort", stop);
    xhr.open(method, url);
    xhr.upload.onprogress = (e) => {
      alive();
      progress?.(e.loaded);
    };
    xhr.onload = async () => {
      if (xhr.status < 300) return resolve(JSON.parse(xhr.responseText) as T);
      // 416: the piece doesn't fit; asking again tells where to go on. 5xx: the server is starting.
      const again = xhr.status === 416 || (xhr.status >= 500 && xhr.status !== 507);
      reject(new (again ? Error : Refused)(await errorText(new Response(xhr.responseText, { status: xhr.status }))));
    };
    xhr.onerror = xhr.onabort = () => reject(new Error("lost"));
    xhr.onloadend = () => {
      clearTimeout(quiet);
      signal.removeEventListener("abort", stop);
    };
    alive();
    xhr.send(body);
  });
}

/** Send the video in pieces. A lost connection only pauses it: it goes on from the last whole piece. */
async function sendVideo(file: File, params: URLSearchParams, signal: AbortSignal): Promise<Job> {
  const url = `/api/upload/${keyOf(file)}`;
  const note = $("progress-note");
  const draw = (bytes: number) => {
    note.textContent = "";
    drawStages("send", { fraction: bytes / file.size, time: `${Math.floor((100 * bytes) / file.size)}%` });
  };
  for (;;) {
    try {
      let { received } = await call<{ received: number }>("POST", `${url}?${params}`, signal);
      draw(received);
      while (received < file.size) {
        const from = received;
        const piece = file.slice(from, from + PIECE);
        ({ received } = await call<{ received: number }>("PUT", `${url}?offset=${from}`, signal, piece,
          (n) => draw(Math.min(file.size, from + n))));
      }
      return await call<Job>("POST", `${url}/done${new URLSearchParams(location.search).has("dry") ? "?dry_run=true" : ""}`, signal);
    } catch (e) {
      if (signal.aborted || e instanceof Refused) throw e;
      await file.slice(0, 1).arrayBuffer().catch(() => {
        throw new Refused("your phone no longer lets this page read it. Choose the video again: what was already sent is kept");
      });
      note.textContent = "The connection to your computer was lost. Keep this page open: sending goes on by itself when it is back.";
      await new Promise((r) => setTimeout(r, 3000));
      if (signal.aborted) throw e;
    }
  }
}

sendBtn.addEventListener("click", async () => {
  if (!video) return;
  const file = video;
  // names become folder names: letters, digits, _ and - only
  const typed = nameInput.value.trim().normalize("NFKD").replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^[_-]+|_+$/g, "").slice(0, 48);
  const params = new URLSearchParams({
    name: typed || defaultName(),
    size: String(file.size),
    ext: (file.name.split(".").pop() || "mp4").toLowerCase(),
    quality: document.querySelector<HTMLInputElement>('input[name="quality"]:checked')!.value,
  });
  if (beforeSelect.value) params.set("before", beforeSelect.value);

  tell("");
  preview.pause();
  show("progress");
  $("progress-title").textContent = "Sending the video";
  $("progress-lead").textContent = "Keep this page open until it has been sent.";
  $("progress-note").textContent = "";
  $("log").textContent = "";
  $("cancel").textContent = "Stop sending";
  $("cancel").hidden = false;
  drawStages("send", { fraction: 0 });

  const abort = (sending = new AbortController());
  try {
    const job = await sendVideo(file, params, abort.signal);
    sending = null;
    video = null;
    follow(job.id);
  } catch (e) {
    sending = null;
    if (abort.signal.aborted) {
      fetch(`/api/upload/${keyOf(file)}`, { method: "DELETE" }).catch(() => {});
      show("review");
    } else fail(`Your computer didn't take the video: ${(e as Error).message}`);
  }
});

// ---------------------------------------------------------------- the build

const STAGES: [string, string, string][] = [
  ["send", "Send the video", ""],
  ["check", "Check the video", ""],
  ["camera", "Work out where the camera was", ""],
  ["train", "Build the room in 3D", "The longest part: about 7 min on Quick, 30 on Best."],
  ["objects", "Find the objects", ""],
  ["room", "Recognise the room", ""],
  ["compare", "Compare with last time", ""],
];

function drawStages(now: string, opts: { fraction?: number; time?: string; detail?: string } = {}) {
  const at = STAGES.findIndex(([key]) => key === now);
  $("stages").replaceChildren(...STAGES.map(([key, text, hint], i) => {
    const li = document.createElement("li");
    li.append(text);
    if (i < at) li.className = "done";
    if (key !== now) return li;
    li.className = "now";
    li.setAttribute("aria-current", "step");
    li.append(Object.assign(document.createElement("span"), { className: "time", textContent: opts.time ?? "" }));
    const small = opts.detail || hint;
    if (small) li.append(Object.assign(document.createElement("small"), { textContent: small }));
    if (opts.fraction !== undefined) li.append(Object.assign(document.createElement("progress"), { max: 1, value: opts.fraction }));
    return li;
  }));
}

function clock(seconds: number): string {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}

function render(job: Job) {
  const waiting = job.status === "queued";
  $("progress-title").textContent = waiting ? "Waiting its turn" : "Building your room";
  $("progress-lead").textContent = waiting
    ? "Another video is being built first. You can close this page."
    : "You can lock the phone or close this page. The build goes on, and this page finds it again.";
  const detail = (job.stage === "camera" || job.stage === "objects") && job.detail ? job.detail[0].toUpperCase() + job.detail.slice(1) : "";
  drawStages(waiting ? "check" : job.stage || "check", { time: waiting ? "" : clock(job.seconds), detail });
  $("progress-note").textContent = job.on_battery ? "Your computer is running on battery, which makes this several times slower. Plug it in." : "";
  $("log").textContent = job.log.join("\n");
  $("cancel").textContent = "Stop building";
  $("cancel").hidden = job.status !== "running" && !waiting;
}

let following = "";

async function follow(id: string) {
  following = id;
  localStorage.setItem(JOB_KEY, id);
  tell("");
  while (following === id) {
    let job: Job;
    try {
      const res = await fetch(`/api/jobs/${id}`, { cache: "no-store" });
      if (res.status === 404) {
        localStorage.removeItem(JOB_KEY);
        home();
        return tell("That build is no longer on the computer. Send the video again.", true);
      }
      job = (await res.json()) as Job;
    } catch {
      show("progress");
      $("progress-note").textContent = "Can't reach your computer. Trying again every few seconds.";
      await new Promise((r) => setTimeout(r, 4000));
      continue;
    }
    if (following !== id) return;
    if (job.status !== "queued" && job.status !== "running") {
      localStorage.removeItem(JOB_KEY);
      return finish(job);
    }
    if (steps.progress.hidden) show("progress");
    render(job);
    await new Promise((r) => setTimeout(r, 1500));
  }
}

$("cancel").addEventListener("click", async () => {
  if (sending) return confirm("Stop sending the video?") ? sending?.abort() : undefined;
  if (!confirm("Stop building this room? You can continue later.")) return;
  $("progress-note").textContent = "Stopping";
  try {
    await fetch(`/api/jobs/${following}/cancel`, { method: "POST" });
  } catch {
    $("progress-note").textContent = "Can't reach your computer, so the build is still running.";
  }
});

// ---------------------------------------------------------------- the result

function finish(job: Job) {
  show("result");
  const r = job.result;
  const list = $("changes");
  const report = $<HTMLAnchorElement>("open-report");
  const viewer = $<HTMLAnchorElement>("open-viewer");
  const log = $("result-log");
  const maybes = $("maybe-list");
  list.replaceChildren();
  maybes.replaceChildren();
  $("maybe").hidden = true;
  report.hidden = viewer.hidden = log.hidden = true;
  $("retry").hidden = job.status === "done";
  // a refused video is best filmed again, but it is the user's call: some work out fine
  $("retry").textContent = job.refused ? "Build it anyway" : "Continue building";
  $("retry").classList.toggle("primary", !job.refused);
  $("again").classList.toggle("primary", !!job.refused);
  const say = (heading: string, lead: string) => {
    $("result-title").textContent = heading;
    $("result-lead").textContent = lead;
  };

  if (job.status === "cancelled") return say("Build paused", "The video and the finished steps are kept. Continue whenever you like.");
  if (job.refused) return say("This may not work well", job.error ?? "");
  if (job.status === "failed" || !r) {
    say("The build stopped", job.error ?? "The log below has the details.");
    log.textContent = job.log.slice(-6).join("\n");
    log.hidden = false;
    return;
  }
  if (r.dry_run) {
    say("Plan (dry run)", "");
    log.textContent = (r.steps ?? []).join("\n");
    log.hidden = false;
    return;
  }
  viewer.hidden = false;
  if (r.new_room) {
    viewer.href = `/?${new URLSearchParams({ scan: r.after })}`;
    return say("Saved as a new room", "This is its first snapshot. Move, add or remove something, film the room again, and you will see what changed.");
  }
  const changes = r.changes ?? [];
  const notes = [`Compared with ${title(r.before!)}.`];
  if (r.not_scanned) notes.push(`${r.not_scanned} object${r.not_scanned > 1 ? "s" : ""} only one video showed ${r.not_scanned > 1 ? "were" : "was"} not counted.`);
  if (r.ambiguous) notes.push("The two scans may not line up correctly. Film more of the room before trusting this.");
  const maybe = changes.filter((c) => c.doubt).length;
  say(headline(changes.length - maybe, maybe), notes.join(" "));
  $("maybe").hidden = !maybe;
  $<HTMLDetailsElement>("maybe").open = maybe === changes.length;
  $("maybe-title").textContent = maybeTitle(maybe);
  $("maybe-note").textContent = MAYBE_NOTE;
  for (const c of changes) {
    const li = document.createElement("li");
    li.className = c.type;
    const m = r.metres_per_unit;
    const far = c.type !== "moved" || c.distance == null ? "" : m ? `${(c.distance * m).toFixed(2)} m` : "";
    const what = document.createElement("span");
    what.className = "what";
    what.append(Object.assign(document.createElement("b"), { textContent: c.label }), ` ${c.type}`);
    if (c.doubt) what.append(Object.assign(document.createElement("span"), { className: "why", textContent: c.doubt }));
    li.append(Object.assign(document.createElement("span"), { className: "sign", textContent: SIGN[c.type] ?? "?" }), what,
      Object.assign(document.createElement("span"), { className: "side", textContent: far }));
    (c.doubt ? maybes : list).append(li);
  }
  report.href = `/api/report?${new URLSearchParams({ before: r.before!, after: r.after })}`;
  // the viewer diffs the snapshot on screen (before) against the one it is compared with (after)
  viewer.href = `/?${new URLSearchParams({ scan: r.before!, compare: r.after })}`;
  report.hidden = false;
}

$("retry").addEventListener("click", async () => {
  try {
    const res = await fetch(`/api/jobs/${following}/retry`, { method: "POST" });
    if (!res.ok) return tell(await errorText(res), true);
    follow(following);
  } catch {
    tell("Can't reach SpaceDiff on your computer. Is it running?", true);
  }
});
$("again").addEventListener("click", home);

// ---------------------------------------------------------------- start

checkComputer();
loadRecent();
// a build still running from before the phone was locked or the page was closed
const pending = localStorage.getItem(JOB_KEY);
if (pending) follow(pending);
else if (sessionStorage.getItem(CAMERA_KEY) === "film") {
  // the page was loaded again while the camera was open: phones short on memory do that
  tell("The video didn't come back: your phone closed this page while the camera was open. Film with your normal camera app instead, then choose the video here.");
}
sessionStorage.removeItem(CAMERA_KEY);
