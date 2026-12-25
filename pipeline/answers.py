"""Was a change right? What people answer, and the score that follows from it.

  uv run pipeline/answers.py          every comparison somebody checked, and all of them together

In a made-up room the truth is known (eval_diff.py). In a real one only the person who was there
knows it, so the 3D view asks: each change is right or wrong, and what was missed can be written
down. The answers are kept next to diff.json, in answers.json, with the kind and the place of the
change and not its number: comparing again numbers the objects anew. That makes them a test, too.
After a change to the program, compare again and run this: a real change that is no longer reported
counts as missed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan import SCANS_DIR  # noqa: E402

ANSWERS = ("right", "wrong")
MISSED_MAX = 60  # letters
MISSED_MOST = 100  # entries


def _path(before: str, after: str) -> Path:
    return SCANS_DIR / after / "diff" / before / "answers.json"


def _made(before: str, after: str) -> list[str | None]:
    """When the two snapshots were built. Building one again gives it new coordinates."""
    out = []
    for scan in (before, after):
        meta = SCANS_DIR / scan / "meta.json"
        out.append(json.loads(meta.read_text(encoding="utf-8")).get("created") if meta.exists() else None)
    return out


def load(before: str, after: str) -> dict:
    """{"changes": [...], "missed": [...]}. Answers about places are only good for the snapshots
    they were given for; what was missed is in words, and stays."""
    path = _path(before, after)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    same = saved.get("made") == _made(before, after)
    return {"changes": saved.get("changes", []) if same else [], "missed": saved.get("missed", [])}


def _save(before: str, after: str, saved: dict) -> None:
    path = _path(before, after)
    if not saved["changes"] and not saved["missed"]:
        path.unlink(missing_ok=True)
        return
    part = path.with_suffix(".part")
    part.write_text(json.dumps({"made": _made(before, after), **saved}, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    os.replace(part, path)


def _places(c: dict) -> list[list]:
    """Where a change is: the middle and the size of its box, before and after."""
    out = []
    for side in ("before", "after"):
        if box := c.get(f"bbox_{side}"):
            lo, hi = np.asarray(box, float)
            out.append([*np.round((lo + hi) / 2, 4).tolist(), round(float(np.linalg.norm(hi - lo)), 4)])
    return out


def _off(entry: dict, c: dict) -> float | None:
    """How far a change is from what was answered, in place and size (0: exactly it). None if it is
    of another kind, somewhere else, or not about as big."""
    here = _places(c)
    if entry["type"] != c["type"] or len(here) != len(entry["places"]):
        return None
    off = 0.0
    for p, q in zip(here, entry["places"]):
        size = max(q[3], 1e-9)
        away, ratio = float(np.linalg.norm(np.subtract(p[:3], q[:3]))) / size, p[3] / size
        if away >= 0.5 or not 0.5 < ratio < 2:
            return None
        off += away + abs(float(np.log(ratio)))
    return off


def _whose(entries: list[dict], changes: list[dict]) -> dict[int, int]:
    """Which answer belongs to which change: {entry: change}, the closest first. Two changes can
    overlap, and then the first one that is close enough may be the wrong one."""
    fits = sorted((off, i, j) for i, e in enumerate(entries) for j, c in enumerate(changes)
                  if (off := _off(e, c)) is not None)
    out: dict[int, int] = {}
    for _, i, j in fits:
        if i not in out and j not in out.values():
            out[i] = j
    return out


def _real(diff: dict) -> list[dict]:
    return [c for c in diff["changes"] if c["type"] != "not_scanned"]


def on_diff(diff: dict) -> dict:
    """Put the answers and the score into a diff.json (in place)."""
    saved = load(diff["before"], diff["after"])
    gone = []  # answered before, and not reported any more
    changes = _real(diff)
    whose = _whose(saved["changes"], changes)
    for i, entry in enumerate(saved["changes"]):
        if i in whose:
            changes[whose[i]]["answer"] = entry["answer"]
        elif entry["answer"] == "right":
            gone.append(f"{entry['label']} ({entry['type']})")
    diff["missed"] = saved["missed"]
    diff["score"] = score(diff, gone)
    return diff


def score(diff: dict, gone: list[str] | tuple = ()) -> dict:
    """Counts of the certain changes and the maybes, and how many of the known real ones were found."""
    out = {}
    for name, some in (("certain", [c for c in _real(diff) if "doubt" not in c]),
                       ("maybe", [c for c in _real(diff) if "doubt" in c])):
        out[name] = {a: sum(c.get("answer") == a for c in some) for a in ANSWERS}
        out[name]["open"] = len(some) - sum(out[name].values())
    out["found"] = out["certain"]["right"] + out["maybe"]["right"]
    out["real"] = out["found"] + len(diff.get("missed", [])) + len(gone)
    out["gone"] = list(gone)
    return out


def settle(diff: dict) -> dict:
    """The changes as the person who checked them sees them: without the wrong ones, and what was
    a maybe and is right is certain (in place). For showing, not for scoring."""
    diff["changes"] = [c for c in diff["changes"] if c.get("answer") != "wrong"]
    for c in diff["changes"]:
        if c.get("answer") == "right":
            c.pop("doubt", None)
    return diff


def shown(diff: dict) -> dict:
    return settle(on_diff(diff))


def answer(diff: dict, kind: str, id_before: int | None, id_after: int | None, said: str) -> dict:
    """Remember an answer about one change of a diff ("" takes it back). Returns the diff with the
    answers in it; KeyError if it has no such change."""
    changes = _real(diff)
    j = next((j for j, c in enumerate(changes)
              if (c["type"], c.get("id_before"), c.get("id_after")) == (kind, id_before, id_after)), None)
    if j is None:
        raise KeyError(kind)
    c = changes[j]
    if said and said not in ANSWERS:
        raise ValueError(said)
    saved = load(diff["before"], diff["after"])
    whose = _whose(saved["changes"], changes)
    saved["changes"] = [e for i, e in enumerate(saved["changes"]) if whose.get(i) != j]
    if said:
        saved["changes"].append({"type": kind, "label": c["label"], "places": _places(c), "answer": said})
    _save(diff["before"], diff["after"], saved)
    return on_diff(diff)


def missed(before: str, after: str, what: str, there: bool = True) -> list[str]:
    """Write down a change that was not reported, or (there=False) take it off the list."""
    what = " ".join(what.split())[:MISSED_MAX].strip()
    saved = load(before, after)
    others = [m for m in saved["missed"] if m.casefold() != what.casefold()]
    saved["missed"] = (others + [what] if there and what else others)[:MISSED_MOST]
    _save(before, after, saved)
    return saved["missed"]


def percent(part: int, whole: int) -> str:
    return f"{part} of {whole} ({part / whole:.0%})" if whole else "-"


def main() -> int:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    rows = []
    for path in sorted(SCANS_DIR.glob("*/diff/*/answers.json")):
        if not (path.parent / "diff.json").exists():
            continue
        diff = on_diff(json.loads((path.parent / "diff.json").read_text(encoding="utf-8")))
        rows.append((f"{diff['before']} -> {diff['after']}", diff["score"], diff["missed"]))
    if not rows:
        print("Nothing checked yet: compare two snapshots in the 3D view, click a change, and say if it is right.")
        return 0

    def line(name: str, scores: list[dict]) -> None:
        n = lambda kind, a: sum(s[kind][a] for s in scores)  # noqa: E731
        print(f"{name}\n  certain changes that are right  {percent(n('certain', 'right'), n('certain', 'right') + n('certain', 'wrong'))}"
              f"\n  maybes that are right           {percent(n('maybe', 'right'), n('maybe', 'right') + n('maybe', 'wrong'))}"
              f"\n  real changes found              {percent(sum(s['found'] for s in scores), sum(s['real'] for s in scores))}")
        if left := n("certain", "open") + n("maybe", "open"):
            print(f"  not answered yet                {left}")

    for name, s, words in rows:
        line(name, [s])
        if words:
            print(f"  missed: {', '.join(words)}")
        if s["gone"]:
            print(f"  reported earlier, not now: {', '.join(s['gone'])}")
    if len(rows) > 1:
        line("all together", [s for _, s, _ in rows])
    return 0


if __name__ == "__main__":
    sys.exit(main())
