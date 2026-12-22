"""Start everything for filming with a phone: one command, then scan the QR code.

  uv run pipeline/start.py            # reachable from phones on the same Wi-Fi
  uv run pipeline/start.py --local    # this computer only

Builds the viewer (a second), starts the API (this computer only) and the viewer (which passes /api
on to it), waits until both answer, and prints the phone's address with a QR code. Ctrl+C stops
both.

The viewer is the built one, not Vite's development server: that one reloads every open page when
its connection drops, and a phone drops it as soon as the camera opens. The page then came back
empty and the video just filmed was lost.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from awake import stay_awake  # noqa: E402
from scan import TOOLS, find_tool  # noqa: E402

VIEWER = HERE.parent / "viewer"
API_PORT = int(os.environ.get("SPACEDIFF_API_PORT", 8000))  # vite.config.ts reads the same two
VIEWER_PORT = int(os.environ.get("SPACEDIFF_VIEWER_PORT", 5173))


VITE = ["node", str(VIEWER / "node_modules" / "vite" / "bin" / "vite.js")]


def packages_outdated() -> bool:
    """Were the viewer's packages never installed, or before package-lock.json last changed (git pull)?"""
    done = VIEWER / "node_modules" / ".package-lock.json"
    return not done.exists() or done.stat().st_mtime < (VIEWER / "package-lock.json").stat().st_mtime


def lan_ip() -> str | None:
    """This computer's address on the network it uses to get out (None: not connected).
    Connecting a UDP socket sends nothing; it only makes the system pick the network card."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # an address reserved for documentation
            ip = s.getsockname()[0]
        except OSError:
            return None
    return None if ip.startswith(("127.", "0.", "169.254.")) else ip


def port_taken(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def commands(local: bool) -> dict[str, tuple[list[str], Path]]:
    """What to run, and where. Vite is started through node, not npm: on Windows, stopping npm
    leaves the server it started running."""
    vite = [*VITE, "preview", "--strictPort", "--logLevel", "warn"] + ([] if local else ["--host"])
    api = [sys.executable, "-m", "uvicorn", "server:app", "--app-dir", str(HERE), "--port", str(API_PORT),
           "--log-level", "warning"]
    return {"API": (api, HERE.parent), "viewer": (vite, VIEWER)}


def show(url: str) -> None:
    print(f"\n  On your phone (same Wi-Fi), scan this or open  {url}\n")
    try:
        import segno
        segno.make(url).terminal(compact=True)
    except (ImportError, UnicodeEncodeError, OSError):
        pass  # the address above is enough


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--local", action="store_true", help="don't let other devices on the network connect")
    args = p.parse_args()

    if not shutil.which("node"):
        raise SystemExit("[start] Node.js not found: winget install OpenJS.NodeJS.LTS")
    for port, what in ((API_PORT, "the API"), (VIEWER_PORT, "the viewer")):
        if port_taken(port):
            raise SystemExit(f"[start] port {port} ({what}) is already in use: SpaceDiff may be running in "
                             "another window. Close it first.")
    missing = [t for t in TOOLS if not find_tool(t)]
    if missing:
        print(f"[start] WARNING: {', '.join(missing)} not found: videos can be uploaded but not built "
              "(README, Real scans, step 1)")
    if packages_outdated():
        print("[start] installing the viewer's packages", flush=True)
        subprocess.run([shutil.which("npm") or "npm", "install", "--no-fund", "--no-audit"], cwd=VIEWER, check=True)
        (VIEWER / "node_modules" / ".package-lock.json").touch()  # npm leaves it alone if nothing changed
    built = subprocess.run([*VITE, "build", "--logLevel", "warn"], cwd=VIEWER)
    if built.returncode:
        raise SystemExit("[start] the viewer could not be built: see the message above")

    if hasattr(signal, "SIGBREAK"):  # Ctrl+Break on Windows: stop the same way as Ctrl+C
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    awake = stay_awake()  # while you walk around filming, nobody touches this computer
    running: dict[str, subprocess.Popen] = {}
    try:
        for name, (cmd, cwd) in commands(args.local).items():
            running[name] = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, **({"SPACEDIFF_LOCAL": "1"} if args.local else {})})
        print("[start] starting (the first time takes longer: it loads the models) ...", flush=True)
        ready = {"API": f"http://127.0.0.1:{API_PORT}/api/tools", "viewer": f"http://localhost:{VIEWER_PORT}/capture.html"}
        t0 = time.time()
        while ready:
            stopped = [n for n, proc in running.items() if proc.poll() is not None]
            if stopped or time.time() - t0 > 180:
                print(f"[start] the {stopped[0]} stopped: see its message above" if stopped
                      else f"[start] no answer from the {' and '.join(ready)} after 3 minutes")
                return 1
            ready = {n: url for n, url in ready.items() if not answers(url)}
            time.sleep(0.3)
        ip = None if args.local else lan_ip()
        print(f"[start] ready in {time.time() - t0:.0f} s")
        print(f"  On this computer: http://localhost:{VIEWER_PORT}")
        if ip:
            show(f"http://{ip}:{VIEWER_PORT}/capture.html")
            print("\n  If the phone can't connect: allow Node.js through the Windows firewall for the kind of\n"
                  "  network you are on. Anyone on this network can open the page while this runs.")
        elif not args.local:
            print("  Not connected to a network, so a phone can't reach it.")
        if awake:
            print("\n  This computer won't fall asleep by itself while this runs. Keep a laptop plugged in and open.")
        print("\n  Ctrl+C stops everything.", flush=True)
        while all(proc.poll() is None for proc in running.values()):
            time.sleep(0.5)
        print("[start] one of the two stopped: stopping the other")
        return 1
    except KeyboardInterrupt:
        print("\n[start] stopping")
        return 0
    finally:
        for proc in running.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in running.values():
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
