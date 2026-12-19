"""Score history.py + ask.py on synthetic rooms, with questions made from the ground truth.

  uv run pipeline/eval_history.py --history demo_room

For every true change between consecutive snapshots (from the rooms' meta.json) it asks
"when did the <object> move / get removed / appear?" and checks the answer names the right
snapshot. It also asks "is the <object> still there?" for every object in any scan, and "what changed between <a> and <b>?" for every step (the count must be right).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ask import Asker  # noqa: E402
from eval_diff import original_meta, truth_changes  # noqa: E402
from history import history_path  # noqa: E402

QUESTION = {"moved": "when did the {} move?", "removed": "when was the {} removed?", "added": "when did the {} appear?"}


def checks(h: dict) -> list[tuple[str, callable, str]]:
    """(question, is_right(answer_text), what a right answer must say)"""
    names = [s["name"] for s in h["scans"]]
    out = []
    for k in range(1, len(names)):
        truth = truth_changes(names[k - 1], names[k])
        for c in truth:
            obj = c["key"].replace("_", " ")
            out.append((QUESTION[c["type"]].format(obj),
                        lambda a, n=names[k]: n in a, f"mentions {names[k]}"))
        n = len(truth)
        out.append((f"what changed between {names[k - 1]} and {names[k]}?",
                    (lambda a, n=n: a.startswith(f"{n} change")) if n else (lambda a: a.startswith("Nothing changed")),
                    f"{n} changes"))
    last = set(original_meta(names[-1])[0]["objects"])
    everything = set().union(*(original_meta(n)[0]["objects"] for n in names))
    for key in sorted(everything):
        obj = key.replace("_", " ")
        yes = key in last
        out.append((f"is the {obj} still there?", lambda a, yes=yes: a.startswith("Yes" if yes else "No"),
                    "yes" if yes else "no"))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--history", required=True)
    args = p.parse_args()
    h = json.loads(history_path(args.history).read_text())
    asker = Asker(h)
    right = 0
    tests = checks(h)
    for q, ok, want in tests:
        a = asker.ask(q).text
        good = ok(a)
        right += good
        print(f"  {'ok ' if good else 'BAD'}  {q}\n        -> {a}" + ("" if good else f"   (expected: {want})"))
    print(f"\n  {right} / {len(tests)} answers right")
    return 0 if right == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
