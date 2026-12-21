"""The server's job runner: progress from compare.py's output, phone-friendly errors, results."""

import sys
import time

import pytest

from jobs import Job, Runner, safe_name


def test_progress_comes_from_compare_output():
    job = Job("x", [])
    for line in ["[compare] room_before -> room_after: 10 steps", "", "[compare] 3/10 find objects in room_before",
                 "[index] 467 masks -> 35 objects"]:
        job.feed(line)
    assert (job.step, job.steps, job.doing) == (3, 10, "find objects in room_before")
    assert job.public()["log"][-1] == "[index] 467 masks -> 35 objects"


def test_a_failure_says_what_failed_and_why_not_which_command_to_rerun():
    job = Job("x", [])
    for line in ["[compare] 1/6 build snapshot scan_1", "Error opening input files: Invalid data found when processing input",
                 "[spacediff] ERROR: command failed with exit code 1",
                 "[compare] stopped: step 1 failed (exit 1). Run the same command again to resume; finished steps are skipped."]:
        job.feed(line)
    assert job.error == "Stopped while trying to build snapshot scan_1: Error opening input files: Invalid data found when processing input"


def test_a_failed_video_check_asks_to_film_again():
    job = Job("x", [])
    job.feed("[compare] stopped: the video failed its check (length 10 s). Film again, or pass --force to go on anyway.")
    assert job.error == "The video failed its check (length 10 s). Film it again: the log has the advice."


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
