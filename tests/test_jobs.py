"""The server's job runner: progress from compare.py's output, phone-friendly errors, results."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jobs import SAVED, STAGES, Job, Runner, safe_name

PIPELINE = Path(__file__).resolve().parent.parent / "pipeline"


def test_progress_comes_from_compare_output():
    job = Job("x", [])
    for line in ["[compare] room_before -> room_after: 10 steps", "", "[compare] 3/10 find objects in room_before",
                 "[index] 467 masks -> 35 objects"]:
        job.feed(line)
    assert (job.step, job.steps, job.doing) == (3, 10, "find objects in room_before")
    assert job.public()["log"][-1] == "[index] 467 masks -> 35 objects"


def test_a_long_step_says_which_part_is_running():
    job = Job("x", [], status="running")
    seen = []
    for line in ["[compare] 2/6 build snapshot scan_1", "[spacediff] == colmap ==",
                 "[spacediff] $ C:/tools/COLMAP.bat mapper --database_path x", "[spacediff] == train ==",
                 "[spacediff] $ C:/tools/brush_app.exe C:/data/scans/colmap --total-steps 7000", "[compare] 3/6 find objects in scan_1"]:
        job.feed(line)
        seen.append(job.detail)
    assert seen == ["", "", "working out where the camera was"] + ["training the 3D model, the longest part"] * 2 + [""]
    stages = []
    for line in ["[compare] 1/3 check the video for a", "[compare] 2/3 build snapshot a", "[spacediff] == train ==",
                 "[compare] 3/3 find objects in a", "[compare] which room is a?", "[compare] 1/4 health check", "[compare] 3/4 align and compare"]:
        job.feed(line)
        stages.append(job.stage)
    assert stages == [*STAGES, "compare"]
    job.since -= 130
    assert 129 <= job.public()["seconds"] <= 132


def test_the_first_download_of_a_model_does_not_look_stuck():
    job = Job("x", [], status="running")
    job.feed("[compare] 3/3 find objects in a")
    for n in (1, 40, 76):
        job.feed(f"\x1b[KDownloading https://example.com/sam2.1_t.pt to 'C:\\x\\sam2.1_t.pt': {n}% ━━━─ {n}/100MB 164.4KB/s 7:48<1:50")
    assert job.stage == "objects" and job.detail.endswith("only this once: 76%")
    assert len(job.log) == 2 and not job.problem  # one line that counts up
    job.feed("model.safetensors:  12%|#2        | 180M/1.50G [00:10<01:12, 18.2MB/s]")
    assert job.detail.endswith("12%")
    job.feed("[index] photo 1/40: 12 masks")
    assert job.detail == "" and job.stage == "objects"


def test_a_failure_says_what_failed_and_why_not_which_command_to_rerun():
    job = Job("x", [])
    for line in ["[compare] 1/6 build snapshot scan_1", "Error opening input files: Invalid data found when processing input",
                 "[spacediff] ERROR: command failed with exit code 1",
                 "[compare] stopped: step 1 failed (exit 1). Run the same command again to resume; finished steps are skipped."]:
        job.feed(line)
    assert job.error == "Stopped while trying to build snapshot scan_1: Error opening input files: Invalid data found when processing input"


def test_a_graphics_card_error_is_put_in_plain_words():
    job = Job("x", [])
    for line in ["[compare] 3/6 find objects in scan_1", "torch.AcceleratorError: CUDA error: unknown error",
                 "Some errors might be reported at another call, so the stacktrace below might be incorrect.",
                 "[compare] stopped: step 3 failed (exit 1). Run the same command again to resume; finished steps are skipped."]:
        job.feed(line)
    assert job.error.startswith("Stopped while trying to find objects in scan_1: the graphics card had a problem")


@pytest.mark.parametrize("line", [
    "OSError: The paging file is too small for this operation to complete. (os error 1455)",
    "RuntimeError: [enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: not enough memory",
    "numpy._core._exceptions._ArrayMemoryError: Unable to allocate 2.10 GiB for an array",
])
def test_too_little_memory_is_put_in_plain_words(line):
    job = Job("x", [])
    for text in ["[compare] 3/3 find objects in a", "Traceback (most recent call last):", line, "RuntimeError: CUDA error: unknown error",
                 "[compare] stopped: step 3 failed (exit 1). Run the same command again to resume; finished steps are skipped."]:
        job.feed(text)
    assert job.error == ("Stopped while trying to find objects in a: the computer ran out of memory. "
                         "Close other programs and browser tabs, then continue")


def test_a_failed_video_check_asks_to_film_again():
    job = Job("x", [])
    job.feed("[compare] stopped: the video failed its check (length 10 s). Film again, or pass --force to go on anyway.")
    assert job.error == "The video failed its check (length 10 s). Film it again: the log has the advice."


def test_a_refused_video_says_what_to_do_and_can_be_built_anyway(tmp_path):
    runner = Runner(tmp_path / "jobs", script=tmp_path / "none.py")
    runner.close()
    job = Job("x", ["room.mp4"])
    runner.jobs["x"] = job
    for line in ["[compare] 1/7 check the video for a", "    WARN length: 15 s -> Film for 30-60 seconds.",
                 "    BAD  speed: 27% too fast -> Turn more slowly.",
                 "[compare] stopped: the video failed its check (speed 27% too fast). Film again, or pass --force to go on anyway."]:
        job.feed(line)
    job.status = "failed"
    assert job.error == "The video failed its check. Turn more slowly."
    assert job.public()["refused"]
    assert runner.retry("x").args == ["room.mp4", "--force"] and not job.refused
    job.status = "failed"  # stopped by something else this time: nothing is added twice
    assert runner.retry("x").args == ["room.mp4", "--force"]


def test_an_error_is_not_a_refusal():
    job = Job("x", [])
    job.feed("[compare] stopped: step 1 failed (exit 1). Run the same command again to resume; finished steps are skipped.")
    assert not job.refused


def test_a_failed_health_check_is_reported_as_is():
    job = Job("x", [])
    job.feed("[compare] stopped: scan_1 failed its health check. Fix it and run again, or pass --force to diff anyway.")
    assert job.error == "scan_1 failed its health check."


@pytest.mark.parametrize("bad", ["", "../etc", "a/b", "a b", "-x", "x" * 49, "scan.ply"])
def test_unsafe_names_are_refused(bad):
    with pytest.raises(ValueError):
        safe_name(bad)


def test_safe_names_pass():
    assert safe_name("scan_20261221_1830") == "scan_20261221_1830" and safe_name("Kitchen-2") == "Kitchen-2"


def test_runner_runs_a_job_and_reads_its_result(tmp_path):
    script = tmp_path / "fake_compare.py"
    script.write_text(
        "import json, sys\n"
        "print('[compare] 1/2 health check'); print('[compare] 2/2 align and compare')\n"
        "out = sys.argv[sys.argv.index('--result') + 1]\n"
        "json.dump({'before': sys.argv[1], 'after': sys.argv[2], 'changes': []}, open(out, 'w'))\n")
    runner = Runner(tmp_path / "jobs", script=script, python=sys.executable)
    job = runner.submit(["a", "b"])
    for _ in range(200):
        if job.status in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job.status == "done" and (job.step, job.steps) == (2, 2)
    assert job.result == {"before": "a", "after": "b", "changes": []}
    assert (tmp_path / "jobs" / f"{job.id}.log").exists()


# ---------------------------------------------------------------- stopping and continuing

# Like compare.py: starts a program of its own (here: one that keeps writing the time to a file),
# and on a second run skips what is finished.
SLOW = """
import json, pathlib, subprocess, sys, time
here = pathlib.Path(__file__).parent
if (here / "finished").exists():
    json.dump({"continued": True}, open(sys.argv[sys.argv.index("--result") + 1], "w"))
    sys.exit(0)
subprocess.Popen([sys.executable, "-c", "import pathlib, sys, time\\nwhile True:\\n    pathlib.Path(sys.argv[1]).write_text(str(time.time()))\\n    time.sleep(0.05)", str(here / "alive")])
print("[compare] 1/2 build snapshot", flush=True)
time.sleep(60)
"""


def wait_for(condition, seconds=15):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


def quiet(path):
    """Has the program that writes this file stopped?"""
    before = path.read_text()
    time.sleep(0.6)
    return path.read_text() == before


PRINTS_ARROWS = "import sys; assert sys.flags.utf8_mode, 'no Unicode'; print('\\u2197 red cube moved')\n"


def test_a_build_can_print_any_letter(tmp_path, monkeypatch):
    """The first real change report ended here: a pipe on Windows has no arrows in its alphabet."""
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    script = tmp_path / "arrows.py"
    script.write_text(PRINTS_ARROWS)
    runner = Runner(tmp_path / "jobs", script=script, python=sys.executable)
    job = runner.submit([])
    for _ in range(200):
        if job.status in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job.status == "done" and job.log[-1] == "\u2197 red cube moved"


def test_room_is_made_before_a_build(tmp_path):
    script, made = tmp_path / "s.py", tmp_path / "made"
    script.write_text(f"import pathlib, sys; sys.exit(0 if pathlib.Path({str(made)!r}).exists() else 3)")
    runner = Runner(tmp_path / "jobs", script=script, python=sys.executable, make_room=lambda: made.write_text("x"))
    job = runner.submit(["a"])
    assert wait_for(lambda: job.status in ("done", "failed")) and job.status == "done"


def test_so_can_a_step_of_a_comparison(tmp_path, monkeypatch):
    import compare

    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setattr(compare, "HERE", tmp_path)
    (tmp_path / "arrows.py").write_text(PRINTS_ARROWS)
    assert compare.execute([compare.Step("arrows.py", [], "arrows")], force=False) == 0


@pytest.fixture
def slow(tmp_path):
    script = tmp_path / "slow_compare.py"
    script.write_text(SLOW)
    runners = []

    def make():
        runners.append(Runner(tmp_path / "jobs", script=script))
        return runners[-1]
    yield make, tmp_path
    for r in runners:
        r.close()


def test_cancel_stops_the_programs_the_job_started_and_retry_continues(slow):
    make, folder = slow
    runner = make()
    job, waiting = runner.submit(["a"]), runner.submit(["b"])
    assert wait_for(lambda: job.step == 1 and (folder / "alive").exists())
    runner.cancel(waiting.id)
    assert waiting.status == "cancelled"
    runner.cancel(job.id)
    assert wait_for(lambda: job.status == "cancelled")
    assert quiet(folder / "alive")
    (folder / "finished").touch()
    runner.retry(job.id)
    assert wait_for(lambda: job.status == "done") and job.result == {"continued": True}


def test_a_job_continues_after_the_server_restarts(slow):
    make, folder = slow
    runner = make()
    job = runner.submit(["a"], label="kitchen")
    assert wait_for(lambda: job.step == 1 and (folder / "alive").exists())
    runner.close()
    assert quiet(folder / "alive")
    (folder / "finished").touch()
    again = make().get(job.id)
    assert again.label == "kitchen" and wait_for(lambda: again.status == "done")
    assert again.result == {"continued": True}


def test_a_second_server_does_not_run_the_same_job_too(slow):
    make, folder = slow
    first = make()
    job = first.submit(["a"])
    assert wait_for(lambda: job.step == 1)
    assert not make().queue
    assert job.starts == 1


def test_a_job_that_keeps_getting_interrupted_is_given_up(tmp_path):
    from dataclasses import asdict
    job = Job("x", ["a"], status="running", starts=3)
    (tmp_path / "x.job.json").write_text(json.dumps({k: asdict(job)[k] for k in SAVED}))
    (tmp_path / "broken.job.json").write_text("{")
    runner = Runner(tmp_path)
    assert runner.get("x").status == "failed" and "Interrupted 3 times" in runner.get("x").error
    runner.close()


@pytest.mark.skipif(sys.platform != "win32", reason="job objects are a Windows feature")
def test_programs_end_with_a_server_that_was_killed(slow):
    _, folder = slow
    code = (f"import sys, time; sys.path.insert(0, {str(PIPELINE)!r})\nfrom pathlib import Path\nfrom jobs import Runner\n"
            f"Runner(Path({str(folder / 'jobs')!r}), script=Path({str(folder / 'slow_compare.py')!r})).submit(['a']); time.sleep(60)")
    server = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-c", code])
    assert wait_for((folder / "alive").exists)
    server.kill()
    server.wait()
    assert wait_for(lambda: quiet(folder / "alive"), 5)


@pytest.mark.parametrize("status, unplugged, said", [
    ("running", True, True), ("running", False, False), ("queued", True, False), ("done", True, False)])
def test_a_build_on_battery_says_so(monkeypatch, status, unplugged, said):
    monkeypatch.setattr("jobs.on_battery", lambda: unplugged)
    assert Job("x", [], status=status).public()["on_battery"] is said


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_the_computer_is_kept_awake():
    import ctypes

    from awake import ES_CONTINUOUS, ES_SYSTEM_REQUIRED, stay_awake
    assert stay_awake()
    # setting it back returns what was set until now
    before = ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(ES_CONTINUOUS))
    assert before & ES_SYSTEM_REQUIRED
