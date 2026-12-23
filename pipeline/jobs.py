"""Background jobs for the server: run compare.py on an uploaded video, one job at a time (one GPU).

A job's progress comes from compare.py's own output ("[compare] 3/10 find objects in ..."), and
its result from the JSON file compare.py writes with --result. Logs are kept in data/jobs/, and so
is the state of every job, so a job that was running when the server stopped (or the computer
restarted) continues when it is back: compare.py skips the steps that were finished.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from awake import on_battery
from proctree import Tree

HERE = Path(__file__).resolve().parent
STEP = re.compile(r"^\[compare\] (\d+)/(\d+) (.+)$")
SAVED = ("id", "args", "label", "status", "step", "steps", "doing", "created", "finished", "result", "error", "starts", "refused")
# Building a snapshot is one step of several minutes: say which part of it is running.
# (The object models are fetched on first use: minutes on a slow line, which must not look stuck.)
FETCHING = re.compile(r"(?:Downloading \S+ to |\.safetensors:).*?\b(\d+)%")
# Windows says it in several ways, none of which mentions what to do about it.
NO_MEMORY = re.compile(r"paging file is too small|error 1455|DefaultCPUAllocator|\bMemoryError\b|bad allocation|Unable to allocate", re.I)
PARTS = [("== frames ==", "taking photos from the video"),
         ("feature_extractor --", "finding points in the photos"),
         ("sequential_matcher --", "matching points between the photos"),
         ("exhaustive_matcher --", "comparing every photo with every other one"),
         ("mapper --", "working out where the camera was"),
         ("image_undistorter --", "straightening the photos"),
         ("== train ==", "training the 3D model, the longest part"),
         ("== publish ==", "saving the snapshot")]
MAX_STARTS = 3    # a job interrupted this often is not tried again: it may be what stops the computer
KEEP = 50         # finished jobs remembered after a restart
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")


def safe_name(name: str) -> str:
    """Snapshot names end up in paths: letters, digits, _ and - only."""
    if not NAME.match(name or ""):
        raise ValueError("names may use letters, digits, _ and - (up to 48, starting with a letter or digit)")
    return name


@dataclass
class Job:
    id: str
    args: list[str]                       # compare.py arguments
    label: str = ""
    status: str = "queued"                # queued | running | done | failed | cancelled
    step: int = 0
    steps: int = 0
    doing: str = "waiting for the GPU"
    created: float = field(default_factory=time.time)
    finished: float | None = None
    result: dict | None = None
    error: str | None = None
    starts: int = 0                       # how often it was started (more than once: it was interrupted)
    stage: str = ""                       # one of STAGES
    detail: str = ""                      # the part of the step that is running
    since: float = field(default_factory=time.time)  # when that part (or the step) began
    cancelled: bool = False               # asked to stop
    problem: str | None = None            # the last line that looked like an error
    refused: bool = False                 # stopped by a check, not by an error: can be built anyway
    advice: list[str] = field(default_factory=list)  # what the failed checks say to do
    log: deque = field(default_factory=lambda: deque(maxlen=400))

    def feed(self, line: str) -> None:
        """Take one line of compare.py output."""
        line = line.replace("\x1b[K", "").rstrip()
        if not line:
            return
        fetching = FETCHING.search(line)
        if fetching and self.log and FETCHING.search(self.log[-1]):
            self.log.pop()  # one line that counts up, not hundreds
        self.log.append(line)
        if fetching:
            self.detail = f"downloading what recognises things, only this once: {fetching[1]}%"
            return
        if self.detail.startswith("downloading "):
            self.detail = ""
        m = STEP.match(line)
        if m:
            self.step, self.steps, self.doing = int(m[1]), int(m[2]), m[3]
            self.detail, self.since, self.advice = "", time.time(), []
            self.stage = ("check" if self.doing.startswith("check the video") else
                          "camera" if self.doing.startswith("build snapshot") else
                          "objects" if self.doing.startswith("find objects") else "compare")
        elif line.startswith("[spacediff] == ") or line.startswith("[spacediff] $ "):
            part = next((text for key, text in PARTS if key in line), None)
            if part and part != self.detail:
                self.detail, self.since = part, time.time()
                self.stage = "train" if "train ==" in line or "publish ==" in line else "camera"
        elif line.startswith("[compare] which room is"):
            self.doing, self.detail, self.since = "working out which room this is", "", time.time()
            self.stage = "room"
        elif line.startswith("    BAD ") and " -> " in line:
            self.advice.append(line.split(" -> ", 1)[1])
        elif line.startswith("[compare] stopped:"):
            # compare.py's own advice is for the command line; on the phone say what failed and why
            why = line.removeprefix("[compare] stopped:").strip()
            self.refused = "failed its" in why and "check" in why
            if "health check" in why:
                self.error = " ".join([why.split(". Fix")[0] + ".", *self.advice])
            elif why.startswith("the video failed its check"):
                # the measurements are in the log; the advice says it better
                self.error = " ".join(["The video failed its check.", *self.advice]) if self.advice else \
                    "The video " + why.removeprefix("the video ").split(". Film again")[0] + \
                    ". Film it again: the log has the advice."
            else:
                self.error = f"Stopped while trying to {self.doing}" + (f": {self.problem}" if self.problem else ".")
        elif ((NO_MEMORY.search(line) or re.search(r"error|failed|not found|invalid|traceback", line, re.I))
              and not line.startswith("[compare]") and "exit code" not in line):
            if NO_MEMORY.search(line):
                self.problem = "the computer ran out of memory. Close other programs and browser tabs, then continue"
            elif (self.problem or "").startswith("the computer ran out"):
                pass  # what follows from it says less
            elif re.search(r"\bCUDA\b|out of memory", line, re.I):
                self.problem = ("the graphics card had a problem or ran out of memory. "
                                "Close games and other heavy programs, then continue")
            elif not (self.problem or "").startswith("the graphics card"):  # its details say less
                self.problem = line.split("ERROR:", 1)[-1].strip()

    def public(self, tail: int = 25) -> dict:
        return {"id": self.id, "label": self.label, "status": self.status, "step": self.step,
                "steps": self.steps, "doing": self.doing, "stage": self.stage, "detail": self.detail,
                "seconds": round(time.time() - self.since) if self.status == "running" else 0, "created": self.created, "finished": self.finished,
                "result": self.result, "error": self.error, "refused": self.refused,
                "on_battery": self.status == "running" and on_battery(), "log": list(self.log)[-tail:]}


# The stages the capture page lists, and how compare.py's steps map to them. Its own step numbers
# start again once the room is known, so they can't be shown as one progress.
STAGES = ["check", "camera", "train", "objects", "room", "compare"]


def lock_folder(folder: Path):
    """An open file no other process can lock, or None if one already did. Two servers on the same
    data (one started by mistake) must not both continue the same job."""
    f = open(folder / ".lock", "a+")
    try:
        if sys.platform == "win32":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


class Runner:
    """Runs queued jobs one after another in a background thread. `make_room` is called before each."""

    def __init__(self, folder: Path, script: Path = HERE / "compare.py", python: str = sys.executable, make_room=None):
        self.make_room = make_room
        self.folder, self.script, self.python = folder, script, python
        self.jobs: dict[str, Job] = {}
        self.queue: deque[str] = deque()
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.closing = False
        self.current: tuple[Job, Tree] | None = None
        folder.mkdir(parents=True, exist_ok=True)
        self.locked = lock_folder(folder)
        self._load()
        atexit.register(self.close)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # -------------------------------------------------- remembering jobs

    def _save(self, job: Job) -> None:
        path = self.folder / f"{job.id}.job.json"
        part = path.with_suffix(".part")
        part.write_text(json.dumps({k: getattr(job, k) for k in SAVED}, indent=2) + "\n", encoding="utf-8")
        os.replace(part, path)

    def _load(self) -> None:
        """Remember the jobs of earlier runs of the server, and queue the unfinished ones again."""
        found = []
        for path in self.folder.glob("*.job.json"):
            try:
                found.append(Job(**json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError):
                continue  # not readable: it can't be continued
        found.sort(key=lambda j: j.created)
        unfinished = [j for j in found if j.status in ("queued", "running")]
        for job in [j for j in found if j not in unfinished][-KEEP:] + unfinished:
            logf = self.folder / f"{job.id}.log"
            if logf.exists():
                job.log.extend(logf.read_text(encoding="utf-8", errors="replace").splitlines())
            self.jobs[job.id] = job
        if not self.locked:
            return  # another server is working on them
        for job in unfinished:
            if job.starts >= MAX_STARTS:
                job.status, job.finished = "failed", time.time()
                job.error = f"Interrupted {job.starts} times, so it was not started again."
            else:
                job.status, job.doing = "queued", "continuing after a restart"
                self.queue.append(job.id)
            self._save(job)
        if self.queue:
            self.wake.set()

    # -------------------------------------------------- what the server calls

    def submit(self, args: list[str], label: str = "") -> Job:
        job = Job(uuid.uuid4().hex[:12], args, label)
        with self.lock:
            self.jobs[job.id] = job
            self._save(job)
            self.queue.append(job.id)
        self.wake.set()
        return job

    def cancel(self, job_id: str) -> Job | None:
        """Stop a job, with everything it started. What it finished stays: see retry()."""
        job = self.jobs.get(job_id)
        if job is None:
            return None
        with self.lock:
            if job.status not in ("queued", "running"):
                return job
            job.cancelled = True
            if job_id in self.queue:
                self.queue.remove(job_id)
                self._end(job, "cancelled", "cancelled before it started")
            elif self.current and self.current[0] is job:
                job.doing = "stopping"
                self.current[1].kill()
        return job

    def retry(self, job_id: str) -> Job | None:
        """Queue a cancelled or failed job again; compare.py continues after the finished steps. A
        check that refused would refuse again: whoever asks has read why, so it only warns now."""
        job = self.jobs.get(job_id)
        if job is None:
            return None
        with self.lock:
            if job.status not in ("cancelled", "failed"):
                return job
            job.status, job.doing, job.starts, job.cancelled = "queued", "waiting for the GPU", 0, False
            if job.refused and "--force" not in job.args:
                job.args = [*job.args, "--force"]
            job.step, job.steps, job.refused, job.problem = 0, 0, False, None
            job.finished = job.result = job.error = None
            job.log.clear()
            self._save(job)
            self.queue.append(job.id)
        self.wake.set()
        return job

    def close(self) -> None:
        """The server is stopping: end the running job, but leave it to be continued next time."""
        with self.lock:
            self.closing = True
            if self.current:
                self.current[1].kill()
        self.wake.set()
        self.thread.join(5)
        if self.locked:
            self.locked.close()
            self.locked = None

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def busy(self) -> bool:
        return any(j.status in ("queued", "running") for j in list(self.jobs.values()))

    def forget(self, snapshot: str) -> None:
        """Drop the finished jobs whose result shows this snapshot: it was deleted."""
        with self.lock:
            for job in list(self.jobs.values()):
                if job.status not in ("queued", "running") and snapshot in ((job.result or {}).get("before"), (job.result or {}).get("after")):
                    del self.jobs[job.id]
                    for suffix in (".job.json", ".json", ".log"):
                        (self.folder / f"{job.id}{suffix}").unlink(missing_ok=True)

    def recent(self, n: int = 20) -> list[Job]:
        return sorted(self.jobs.values(), key=lambda j: -j.created)[:n]

    # -------------------------------------------------- the background thread

    def _loop(self) -> None:
        while not self.closing:
            self.wake.wait()
            with self.lock:
                job_id = self.queue.popleft() if self.queue and not self.closing else None
                if job_id:
                    self.jobs[job_id].status = "running"
                if not self.queue:
                    self.wake.clear()
            if job_id:
                job = self.jobs[job_id]
                try:
                    self.run(job)
                except Exception as e:  # one broken job must not stop the ones after it
                    job.error = str(e)
                    self._end(job, "failed", "stopped")

    def _end(self, job: Job, status: str, doing: str) -> None:
        job.doing, job.finished = doing, time.time()
        job.status = status  # last: the page stops asking once it sees this
        self._save(job)

    def run(self, job: Job) -> None:
        result = self.folder / f"{job.id}.json"
        result.unlink(missing_ok=True)
        job.starts += 1
        job.status, job.doing, job.error, job.problem = "running", "starting", None, None
        job.stage, job.detail, job.since = "", "", time.time()
        self._save(job)
        if self.make_room:
            self.make_room()
        cmd = [self.python, "-u", str(self.script), *job.args, "--result", str(result)]
        with open(self.folder / f"{job.id}.log", "a" if job.starts > 1 else "w", encoding="utf-8") as logf:
            try:
                with self.lock:
                    if self.closing:
                        return
                    tree = Tree(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1,
                                env={**os.environ, "PYTHONUTF8": "1"})  # else Windows can't write "↗" to a pipe
                    self.current = (job, tree)
                    if job.cancelled:
                        tree.kill()
                for line in tree.proc.stdout:
                    logf.write(line)
                    logf.flush()
                    job.feed(line)
                code = tree.proc.wait()
                with self.lock:
                    self.current = None
                    tree.close()
            except OSError as e:
                code, job.error = -1, str(e)
        if code == 0:
            job.result = json.loads(result.read_text()) if result.exists() else None
            self._end(job, "done", "finished")
        elif job.cancelled:
            job.error = "Cancelled."
            self._end(job, "cancelled", "cancelled")
        elif self.closing:
            return  # still "running" on disk: continued when the server is back
        else:
            job.error = job.error or next((l for l in reversed(job.log) if "Error" in l or "error" in l),
                                          f"exit code {code}")
            self._end(job, "failed", f"stopped at step {job.step} of {job.steps}" if job.steps else "stopped")
