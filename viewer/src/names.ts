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
