"""Background jobs for the server: run compare.py on an uploaded video, one job at a time (one GPU).

A job's progress comes from compare.py's own output ("[compare] 3/10 find objects in ..."), and
its result from the JSON file compare.py writes with --result. Logs are kept in data/jobs/.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP = re.compile(r"^\[compare\] (\d+)/(\d+) (.+)$")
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
    status: str = "queued"                # queued | running | done | failed
    step: int = 0
    steps: int = 0
    doing: str = "waiting for the GPU"
    created: float = field(default_factory=time.time)
    finished: float | None = None
    result: dict | None = None
    error: str | None = None
    problem: str | None = None            # the last line that looked like an error
    log: deque = field(default_factory=lambda: deque(maxlen=400))

    def feed(self, line: str) -> None:
        """Take one line of compare.py output."""
        line = line.rstrip()
        if not line:
            return
        self.log.append(line)
        m = STEP.match(line)
        if m:
            self.step, self.steps, self.doing = int(m[1]), int(m[2]), m[3]
        elif line.startswith("[compare] which room is"):
            self.doing = "working out which room this is"
        elif line.startswith("[compare] stopped:"):
            # compare.py's own advice is for the command line; on the phone say what failed and why
            why = line.removeprefix("[compare] stopped:").strip()
            if "health check" in why:
                self.error = why.split(". Fix")[0] + "."
            elif why.startswith("the video failed its check"):
                self.error = "The video " + why.removeprefix("the video ").split(". Film again")[0] + \
                    ". Film it again: the log has the advice."
            else:
                self.error = f"Stopped while trying to {self.doing}" + (f": {self.problem}" if self.problem else ".")
        elif (re.search(r"error|failed|not found|invalid|traceback", line, re.I)
              and not line.startswith("[compare]") and "exit code" not in line):
            self.problem = line.split("ERROR:", 1)[-1].strip()

    def public(self, tail: int = 25) -> dict:
        return {"id": self.id, "label": self.label, "status": self.status, "step": self.step,
                "steps": self.steps, "doing": self.doing, "created": self.created, "finished": self.finished,
                "result": self.result, "error": self.error, "log": list(self.log)[-tail:]}


class Runner:
    """Runs queued jobs one after another in a background thread."""

    def __init__(self, folder: Path, script: Path = HERE / "compare.py", python: str = sys.executable):
        self.folder, self.script, self.python = folder, script, python
        self.jobs: dict[str, Job] = {}
        self.queue: deque[str] = deque()
        self.lock = threading.Lock()
        self.wake = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, args: list[str], label: str = "") -> Job:
        job = Job(uuid.uuid4().hex[:12], args, label)
        with self.lock:
            self.jobs[job.id] = job
            self.queue.append(job.id)
        self.wake.set()
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def recent(self, n: int = 20) -> list[Job]:
        return sorted(self.jobs.values(), key=lambda j: -j.created)[:n]

    def _loop(self) -> None:
        while True:
            self.wake.wait()
            with self.lock:
                job_id = self.queue.popleft() if self.queue else None
                if not self.queue:
                    self.wake.clear()
            if job_id:
                self.run(self.jobs[job_id])

    def run(self, job: Job) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        result = self.folder / f"{job.id}.json"
        job.status, job.doing = "running", "starting"
        cmd = [self.python, "-u", str(self.script), *job.args, "--result", str(result)]
        with open(self.folder / f"{job.id}.log", "w", encoding="utf-8") as logf:
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace", bufsize=1)
                for line in proc.stdout:
                    logf.write(line)
                    job.feed(line)
                code = proc.wait()
            except OSError as e:
                code, job.error = -1, str(e)
        job.finished = time.time()
        if result.exists():
            job.result = json.loads(result.read_text())
        if code == 0:
            job.status, job.doing = "done", "finished"
        else:
            job.status = "failed"
            job.doing = f"stopped at step {job.step} of {job.steps}" if job.steps else "stopped"
            job.error = job.error or next((l for l in reversed(job.log) if "Error" in l or "error" in l),
                                          f"exit code {code}")
