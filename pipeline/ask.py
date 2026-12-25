"""Ask plain-English questions about a room's history. Runs locally: no chatbot, no cloud.

  uv run pipeline/ask.py --history my_room "when did the red cube move?"
  uv run pipeline/ask.py --history my_room "where was the green ball last seen?"
  uv run pipeline/ask.py --history my_room "what changed between room_tue and room_fri?"

Two small steps:
1. **What kind of question?** A handful of patterns (when ... moved / removed / added,
   where is / last seen, how far, is it still there, what changed). Anything else gets the
   object's whole story.
2. **Which object?** The words left over ("the red cube") are embedded with SigLIP 2 and
   compared with every track's photos, the same way search works, so "something green" also
   finds the green ball. Tracks that actually changed win ties.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from history import history_path  # noqa: E402
from names import on_history, says  # noqa: E402
from search import CLEAR  # noqa: E402

ARTICLES = r"(?:the |my |a |an |our |that |this )?"
EVENT_WORDS = {
    "moved": r"move[ds]?|moving|shift(?:ed)?|relocated|put somewhere else",
    "removed": r"removed|disappear(?:ed)?|vanish(?:ed)?|go missing|went missing|gone|taken|leave|left",
    "added": r"added|appear(?:ed)?|arrive[ds]?|show up|showed up|turn(?:ed)? up|come back|came back|put there",
}
INTENTS = [
    ("when", re.compile(rf"^when (?:did|was|were|has|have) {ARTICLES}(?P<obj>.+?) (?:get |been |first )?"
                        rf"(?P<verb>{'|'.join(EVENT_WORDS.values())})\b")),
    ("how_far", re.compile(rf"^how far (?:did|has|was) {ARTICLES}(?P<obj>.+?) (?:move|moved|travel\w*|go)\b")),
    ("still_there", re.compile(rf"^(?:is|are) {ARTICLES}(?P<obj>.+?) still (?:there|here|in the room)\b")),
    ("where", re.compile(rf"^where (?:is|was|are|were|did|'s) {ARTICLES}(?P<obj>.+?)"
                         rf"(?: last seen| now| go| end up| at first| originally)?$")),
    ("what_changed", re.compile(r"^what (?:changed|moved|happened|is different|was (?:added|removed|moved))\b")),
]


@dataclass
class Answer:
    text: str
    intent: str
    track: int | None = None
    focus: list | None = None    # [x, y, z] in the first scan's frame, for the viewer
    scan: str | None = None      # snapshot the answer is about

    def to_json(self) -> dict:
        return {"answer": self.text, "intent": self.intent, "track": self.track,
                "focus": self.focus, "scan": self.scan}


def parse(question: str) -> tuple[str, str | None, str | None]:
    q = re.sub(r"\s+", " ", question.strip().lower()).rstrip("?!. ")
    for intent, rx in INTENTS:
        m = rx.search(q)
        if m:
            verb = m.groupdict().get("verb")
            kind = next((k for k, v in EVENT_WORDS.items() if verb and re.fullmatch(v, verb)), None)
            return intent, (m.group("obj").strip() if "obj" in m.groupdict() else None), kind
    return "story", re.sub(rf"^(?:tell me about|show me|find|what about) {ARTICLES}", "", q), None


class Asker:
    def __init__(self, history: dict, siglip=None):
        self.h = history
        self.siglip = siglip
        self._indexes: dict = {}

    @classmethod
    def load(cls, name: str, siglip=None) -> "Asker":
        p = history_path(name)
        if not p.exists():
            raise FileNotFoundError(f"no history '{name}': uv run pipeline/history.py --name {name} --scans ...")
        return cls(json.loads(p.read_text()), siglip)

    # ---- helpers
    def scan_name(self, k: int) -> str:
        s = self.h["scans"][k]
        name = s.get("title") or s["name"]  # the server adds titles
        if re.match(r"\d+ \w{3} \d{4}, ", name):
            return name  # named after its date already
        return f"{name} ({s['date'][:10]})" if s.get("date") else name

    def length(self, x: float) -> str:
        mpu = self.h["metres_per_unit"]
        return f"{x * mpu:.2f} m" if mpu else f"{x:.2f} units"

    def did(self, e: dict, back: bool = False) -> str:
        """An event in words. One that the comparison only calls a maybe is told as one."""
        may = "doubt" in e
        if e["type"] == "moved":
            return f"{'may have ' if may else ''}moved {self.length(e['distance'])}"
        if back:
            return "may have come back" if may else "came back"
        return f"{'may have been' if may else 'was'} {e['type'].replace('_', ' ')}"

    @staticmethod
    def overlooked(t: dict) -> bool:
        """Not found any more, and somebody said that it was not removed (answers.py)."""
        return max(k for k, p in enumerate(t["present"]) if p) + 1 in t.get("not_removed", [])

    def index(self, scan: str):
        if scan not in self._indexes:
            from search import SceneIndex  # imports torch: only when an index must be loaded
            self._indexes[scan] = SceneIndex.load(scan)
        return self._indexes[scan]

    def find_track(self, phrase: str) -> tuple[dict, str]:
        """Best track for the words, and how sure that is. Each track scores by its best-matching
        appearance. A name somebody gave (names.py) counts before what things look like, a name
        SpaceDiff guessed only if nothing clearly looks like the words (as in search.py)."""
        for t in self.h["tracks"]:
            if says(phrase, t.get("given", "")):
                return t, "sure"
        if self.siglip is None:
            from semantic import Siglip
            self.siglip = Siglip()
        q = self.siglip.embed_query(phrase)
        per_scan = {}
        for s in self.h["scans"]:
            idx = self.index(s["name"])
            per_scan[s["name"]] = dict(zip((o["id"] for o in idx.objects), idx.scores(q)))
        best, best_key = None, None
        for t in self.h["tracks"]:
            cos = max(per_scan[self.h["scans"][k]["name"]][o["id"]] for k, o in enumerate(t["scans"]) if o)
            how = ("sure" if self.siglip.probability(cos) >= CLEAR else
                   "named" if "given" not in t and says(phrase, t["label"]) else "closest")
            key = (["closest", "named", "sure"].index(how), round(float(cos), 2),
                   len(t["events"]), sum(t["present"]))  # near-ties -> changed, seen often
            if best_key is None or key > best_key:
                best, best_key, best_how = t, key, how
        return best, best_how

    # ---- answers
    def ask(self, question: str) -> Answer:
        """The answer, and a word of doubt if it may be about something else."""
        intent, phrase, kind = parse(question)
        if intent == "what_changed":
            return self.what_changed(question)
        if not phrase:
            return Answer("I couldn't tell which object you mean. Try: \"when did the red cube move?\"", intent)
        t, how = self.find_track(phrase)
        a = self.about(t, intent, kind)
        if how == "closest":
            a.text = f"Nothing here clearly matches \"{phrase}\". The closest is the {t['label']}. {a.text}"
        elif how == "named":
            a.text += f" SpaceDiff is not sure that this is the {t['label']}."
        return a

    def about(self, t: dict, intent: str, kind: str | None) -> Answer:
        name = t["label"]
        last_k = max(k for k, p in enumerate(t["present"]) if p)
        last = t["scans"][last_k]

        def at(k):
            return t["scans"][k]["center"] if t["scans"][k] else None

        if intent == "when":
            hits = [e for e in t["events"] if kind is None or e["type"] == kind]
            if kind == "added":  # "came back" also counts the first time it was seen
                first_k = t["present"].index(True)
                if first_k > 0 and not any(e["step"] == first_k for e in hits):
                    hits.insert(0, {"step": first_k, "type": "added"})
            if not hits:
                did = {"moved": "move", "removed": "go missing", "added": "appear"}.get(kind, "change")
                return Answer(f"The {name} didn't {did} in any of the {len(self.h['scans'])} snapshots.",
                              intent, t["track"], at(last_k), self.h["scans"][last_k]["name"])
            parts = []
            for e in hits:
                when = f"between {self.scan_name(e['step'] - 1)} and {self.scan_name(e['step'])}"
                back = e["type"] == "added" and any(t["present"][:e["step"] - 1])  # it was here before, then gone
                parts.append(f"{self.did(e, back)} {when}")
            k = hits[-1]["step"]
            return Answer(f"The {name} " + "; then it ".join(parts) + ".", intent, t["track"],
                          at(k) or at(k - 1), self.h["scans"][k]["name"])

        if intent == "how_far":
            moves = [e for e in t["events"] if e["type"] == "moved"]
            if not moves:
                return Answer(f"The {name} never moved.", intent, t["track"], at(last_k))
            total = sum(e["distance"] for e in moves)
            net = np.linalg.norm(np.array(moves[-1]["to"]) - np.array(moves[0]["from"]))
            if len(moves) == 1:
                extra = ""
            elif net < 0.05 * total:
                extra = f" in {len(moves)} moves, and ended back where it started"
            else:
                extra = f" in {len(moves)} moves; it ended {self.length(net)} from where it started"
            unsure = " SpaceDiff is not sure about that." if any("doubt" in e for e in moves) else ""
            return Answer(f"The {name} moved {self.length(total)} in total{extra}.{unsure}", intent, t["track"],
                          moves[-1]["to"], self.h["scans"][moves[-1]["step"]]["name"])

        if intent == "still_there":
            now = len(t["present"]) - 1
            if t["present"][now]:
                return Answer(f"Yes: the {name} is in the latest snapshot, {self.scan_name(now)}.", intent,
                              t["track"], at(now), self.h["scans"][now]["name"])
            if self.overlooked(t):
                return Answer(f"Probably: SpaceDiff did not find the {name} after {self.scan_name(last_k)}, but "
                              "somebody checked and said it was not removed.", intent, t["track"],
                              at(last_k), self.h["scans"][last_k]["name"])
            return Answer(f"No: the {name} was last seen in {self.scan_name(last_k)}.", intent, t["track"],
                          at(last_k), self.h["scans"][last_k]["name"])

        if intent == "where":
            now = len(t["present"]) - 1
            if t["present"][now]:
                text = f"The {name} is in the latest snapshot ({self.scan_name(now)}); the viewer can fly you there."
            elif self.overlooked(t):
                text = (f"SpaceDiff last found the {name} in {self.scan_name(last_k)}. It is probably still there: "
                        "somebody checked and said it was not removed.")
            else:
                text = f"The {name} was last seen in {self.scan_name(last_k)}; it isn't in the latest snapshot."
            return Answer(text, intent, t["track"], last["center"], self.h["scans"][last_k]["name"])

        return self.story(t)

    def story(self, t: dict) -> Answer:
        first_k = t["present"].index(True)
        parts = [f"The {t['label']} was first seen in {self.scan_name(first_k)}"]
        for e in t["events"]:
            if e["type"] == "added" and e["step"] == first_k:
                continue  # same moment as "first seen"
            parts.append(f"{self.did(e)} by {self.scan_name(e['step'])}")
        if not t["events"]:
            parts.append("hasn't changed since")
        last_k = max(k for k, p in enumerate(t["present"]) if p)
        text = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
        return Answer(text + ".", "story", t["track"], t["scans"][last_k]["center"],
                      self.h["scans"][last_k]["name"])

    def what_changed(self, question: str) -> Answer:
        names = [s["name"] for s in self.h["scans"]]
        titles = [s.get("title") or s["name"] for s in self.h["scans"]]
        mentioned = sorted({k for k in range(len(names)) for n in (names[k], titles[k]) if n.lower() in question.lower()})
        lo, hi = (mentioned[0], mentioned[-1]) if len(mentioned) >= 2 else (0, len(names) - 1)
        if len(mentioned) == 1:  # "since X"
            lo = mentioned[0]
        lines: list[tuple[int, str]] = []
        maybe: list[tuple[int, str]] = []
        for t in self.h["tracks"]:
            for e in t["events"]:
                if lo < e["step"] <= hi and e["type"] != "not_scanned":
                    how = f" {self.length(e['distance'])}" if e["type"] == "moved" else ""
                    when = f" ({self.scan_name(e['step'])})" if hi - lo > 1 else ""  # one step: said once below
                    (maybe if "doubt" in e else lines).append((e["step"], f"{t['label']} {e['type']}{how}{when}"))
        span = f"between {self.scan_name(lo)} and {self.scan_name(hi)}"
        lines.sort(key=lambda x: x[0])  # in time order
        maybe.sort(key=lambda x: x[0])
        perhaps = "; ".join(text for _, text in maybe)
        if not lines and maybe:
            return Answer(f"Nothing certain {span}. Maybe: {perhaps}.", "what_changed", scan=names[hi])
        if not lines:
            return Answer(f"Nothing changed {span}.", "what_changed")
        return Answer(f"{len(lines)} change{'s' if len(lines) > 1 else ''} {span}: "
                      + "; ".join(text for _, text in lines) + "." + (f" Maybe also: {perhaps}." if maybe else ""),
                      "what_changed", scan=names[hi])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--history", required=True, help="history name (from history.py)")
    p.add_argument("question", nargs="+")
    args = p.parse_args()
    a = Asker.load(args.history).ask(" ".join(args.question))
    print(a.text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
