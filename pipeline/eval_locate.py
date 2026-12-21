"""Score locate.py on the synthetic rooms: does every scan find its own room, and is a scan of a
room nobody has scanned before called a new room?

  uv run pipeline/eval_locate.py

Needs the demo scans (demo.py) plus the study: test_study, test_study_after_scrambled.
Which room a synthetic snapshot shows comes from its meta.json "variant" (before/after or study).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402
from locate import locate, meta  # noqa: E402

ROOM_SCANS = ["test_before", "test_after_scrambled", "test_after_dim", "test_restored", "test_partial_scrambled"]
STUDY_SCANS = ["test_study", "test_study_after_scrambled"]

# (query, library, expected room or None for "a new room")
CASES = (
    # one reference snapshot per room, every other scan must find its own
    [(q, ["test_before", "test_study"], None) for q in ROOM_SCANS[1:] + STUDY_SCANS[1:]]
    # the other way round: the references are the changed, scrambled rescans
    + [(q, ["test_after_dim", "test_study_after_scrambled"], None) for q in ["test_before", "test_restored",
                                                                           "test_partial_scrambled", "test_study"]]
    # nobody scanned this room before: must say "new room"
    + [("test_study_after_scrambled", ROOM_SCANS, "new"),
       ("test_study", ["test_before", "test_after_dim"], "new"),
       ("test_before", STUDY_SCANS, "new"),
       ("test_partial_scrambled", STUDY_SCANS, "new")]
)


def room_of(name: str) -> str:
    """Ground truth from the synthetic variant, which nothing overwrites. (meta["room"] is the
    runtime room tag that locate/compare write, so it can't also be the answer key.)"""
    return "study" if meta(name).get("variant", "").startswith("study") else "room"


def main() -> int:
    missing = [n for n in ROOM_SCANS + STUDY_SCANS if not (al.SCANS_DIR / n / "semantic" / "objects.json").exists()]
    if missing:
        raise SystemExit(f"missing indexed scans: {', '.join(missing)} (run demo.py, and see the docstring)")
    rows, right = [], 0
    for query, library, expect in CASES:
        want = expect or room_of(query)
        t0 = time.time()
        best, cands = locate(query, library, log=lambda *a: None)
        got = "new" if best is None else room_of(best.name)
        ok = got == want
        right += ok
        rows.append({"query": query, "library": library, "expected": want, "got": got,
                     "match": best.name if best else None, "seconds": round(time.time() - t0, 1),
                     "candidates": [{"name": c.name, "alike": c.shortlist, "fit": c.fit} for c in cands]})
        print(f"  {'ok ' if ok else 'NO '} {query:<28} among {len(library)}  expected {want:<6} got {got:<6}"
              f"  ({rows[-1]['seconds']} s)", flush=True)
    print(f"\n  {right} / {len(CASES)} right")
    out = al.SCANS_DIR.parent / "eval" / "locate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"right": right, "total": len(CASES), "cases": rows}, indent=2) + "\n")
    return 0 if right == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
