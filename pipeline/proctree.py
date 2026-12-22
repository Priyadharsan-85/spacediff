"""Run a command so that it can be stopped together with everything it starts.

compare.py starts scan.py, which starts COLMAP and Brush. Stopping only the first leaves the others
training on the GPU. On Windows they share a job object, which also ends them if this process
dies, however it dies; elsewhere they share a process group.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys

WINDOWS = sys.platform == "win32"

if WINDOWS:
    import ctypes
    from ctypes import wintypes

    CREATE_SUSPENDED = 0x00000004
    KILL_ON_JOB_CLOSE = 0x2000
    EXTENDED_LIMITS = 9  # JobObjectExtendedLimitInformation

    class _Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _Extended(ctypes.Structure):
        _fields_ = [("Basic", _Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _resume = ctypes.WinDLL("ntdll").NtResumeProcess
    _resume.argtypes = [wintypes.HANDLE]


class Tree:
    """A running command and its descendants. Ctrl+C in the server's window does not reach them:
    the server decides when they stop."""

    def __init__(self, cmd: list[str], **popen):
        self.job = None
        if not WINDOWS:
            self.proc = subprocess.Popen(cmd, start_new_session=True, **popen)
            return
        self.job = _k32.CreateJobObjectW(None, None)
        info = _Extended()
        info.Basic.LimitFlags = KILL_ON_JOB_CLOSE
        _k32.SetInformationJobObject(self.job, EXTENDED_LIMITS, ctypes.byref(info), ctypes.sizeof(info))
        # start it paused, so it can't start anything before it belongs to the job
        self.proc = subprocess.Popen(cmd, creationflags=CREATE_SUSPENDED | subprocess.CREATE_NEW_PROCESS_GROUP, **popen)
        handle = int(self.proc._handle)
        _k32.AssignProcessToJobObject(self.job, handle)
        _resume(handle)

    def kill(self) -> None:
        if WINDOWS:
            if self.job:
                _k32.TerminateJobObject(self.job, 1)
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def close(self) -> None:
        """Call after the command has ended: ends anything it left behind."""
        self.kill()
        if self.job:
            _k32.CloseHandle(self.job)
            self.job = None
