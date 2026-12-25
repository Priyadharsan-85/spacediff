/** Titles people gave their snapshots, by name. */
export const titles = new Map<string, string>();

/** The title someone gave it, else its name in words (as pipeline/library.py does):
 *  "scan_20261222_0834" -> "22 Dec 2026, 08:34"; other names keep their words: "kitchen_2" -> "kitchen 2". */
export function title(name: string): string {
  const given = titles.get(name);
  if (given) return given;
  const m = /^scan_(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)?$/.exec(name);
  if (!m) return name.replace(/[_-]+/g, " ");
  return when(new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]));
}

export function when(d: Date): string {
  return d.toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

/** How a kind of change is marked, as in a text diff. */
export const SIGN: Record<string, string> = { added: "+", removed: "\u2212", moved: "\u2192", not_scanned: "?" };

/** "16 things changed", or what to say if all or none of them are certain. */
export function headline(sure: number, maybe: number): string {
  if (sure) return `${sure} thing${sure > 1 ? "s" : ""} changed`;
  return maybe ? "No certain changes" : "Nothing changed";
}

/** What the answers say about a comparison (pipeline/answers.py). */
export type Tally = { right: number; wrong: number; open: number };
export type Score = { certain: Tally; maybe: Tally; found: number; real: number; gone: string[] };

/** The score in a sentence or two. */
export function scoreText({ certain, maybe, found, real }: Score): string {
  const checked = ({ right, wrong, open }: Tally, what: string) =>
    right + wrong ? [`You checked ${right + wrong} of ${right + wrong + open} ${what}: ${right} right, ${wrong} wrong.`] : [];
  const parts = [...checked(certain, "certain changes"), ...checked(maybe, "maybes")];
  if (!parts.length && !real) return "Click a change and say if it is right. The answers show how well this works in a real room.";
  if (real > found) parts.push(`Of the ${real} real changes known, it found ${found}.`);
  return parts.join(" ");
}

export const maybeTitle = (n: number) => `Maybe (${n})`;
export const MAYBE_NOTE = "The videos don't show these well enough to be sure. Some of them are likely wrong.";
