"""Keep the computer from falling asleep while something long runs.

A build takes 10 to 35 minutes and nobody touches the keyboard meanwhile, so a laptop set to sleep
after a few idle minutes would stop it halfway (a busy GPU does not count as activity).
"""

from __future__ import annotations

import sys

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def stay_awake() -> bool:
    """Ask Windows not to sleep by itself until the calling thread ends. The screen may still turn
    off, and closing the lid or running on battery can still put a laptop to sleep.
    Returns False where this is not supported (then the system's own settings apply)."""
    if sys.platform != "win32":
        return False
    import ctypes
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)))


def on_battery() -> bool:
    """Is this a laptop that is not plugged in? Its graphics card may then run at a fraction of its
    speed (292 of 2100 MHz on the one this was made on), and a build takes several times as long."""
    if sys.platform != "win32":
        return False
    import ctypes

    class Power(ctypes.Structure):
        _fields_ = [("plugged_in", ctypes.c_ubyte), ("battery", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                    ("saver", ctypes.c_ubyte), ("seconds_left", ctypes.c_ulong), ("seconds_full", ctypes.c_ulong)]

    power = Power()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power))) and power.plugged_in == 0  # 255: unknown
