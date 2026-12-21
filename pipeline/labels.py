"""Label sets shared by indexing and diffing (no heavy imports, so the CPU tests can use them)."""

# The room itself, not things in it: used to align scans, never reported as a change.
# (A noisy splat leaves small floor/wall fragments that would otherwise be "added" or "removed".)
STRUCTURE_LABELS = {"floor", "wall"}
