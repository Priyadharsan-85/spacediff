# data/

`data/scans/` holds your snapshots and is **git-ignored** (videos and 3D files are large and personal).

Each snapshot made by `pipeline/scan.py` looks like:

```
data/scans/scan_001/
├── input/       extracted video frames
├── colmap/      camera poses (images/ + sparse/0/)  ← what Brush trains on
├── exports/     raw Brush .ply exports
├── scene.ply    final 3D Gaussian splat (the "commit")
└── meta.json    name, date, frame count, timings
```
