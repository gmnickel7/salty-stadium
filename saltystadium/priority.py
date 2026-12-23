"""Give this process "Above normal" CPU priority on Windows, so the stream (game, director,
overlay, OBS) keeps its share of the PC while other things run. Never Realtime. No-op elsewhere."""
import os

ABOVE_NORMAL = 0x00008000


def boost() -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE      # 64-bit pseudo-handle; the default int truncates it
        k.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k.SetPriorityClass.restype = wintypes.BOOL
        return bool(k.SetPriorityClass(k.GetCurrentProcess(), ABOVE_NORMAL))
    except Exception:
        return False


def keep_awake() -> bool:
    """Tell Windows the PC is in use while the stream runs, so idle sleep never starts
    (the screen may still turn off). Lasts until this process exits."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_AWAYMODE_REQUIRED = 0x80000000, 0x00000001, 0x00000040
        k = ctypes.WinDLL("kernel32")
        k.SetThreadExecutionState.restype = ctypes.c_uint32
        k.SetThreadExecutionState.argtypes = (ctypes.c_uint32,)
        return bool(k.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED))
    except Exception:
        return False
