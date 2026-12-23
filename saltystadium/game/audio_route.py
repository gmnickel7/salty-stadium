"""Windows: play this process's sound on a chosen output device (per-app output, as in Settings >
Sound > Volume mixer), so the game can be silent on the owner's speakers while OBS still captures it.
OBS captures the game per process (application audio capture), which does not depend on the
output device, so the stream keeps the game sound.

Uses the same undocumented Windows interface as the Volume mixer (IAudioPolicyConfigFactory,
Windows 10 21H2 and later). Anything unexpected is reported and ignored: sound then plays on the
default device as before.

  python -m saltystadium.game.audio_route PID "SPDIF"      route a running process (name substring)
  python -m saltystadium.game.audio_route --list           list the active playback devices
"""
from __future__ import annotations

import ctypes as C
import os
import sys

RENDER_KEY = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render"
NAME_PROP = "{a45c254e-df1c-4efd-8020-67d146a850e0},2"       # e.g. "SPDIF Interface"
DESC_PROP = "{b3f8fa53-0004-438e-9003-51a46e139bfc},6"       # e.g. "Realtek USB2.0 Audio"
DEVICE_ACTIVE = 1
IID_FACTORY = "{ab3d4648-e242-459f-b02f-541c70306324}"       # IAudioPolicyConfigFactory, 21H2+
SET_PERSISTED_DEFAULT = 25                                   # vtable index of SetPersistedDefaultAudioEndpoint
MMDEVAPI = r"\\?\SWD#MMDEVAPI#{{0.0.0.00000000}}.{guid}#{{e6327cad-dcec-4949-ae8a-991e976a79d2}}"


def playback_devices() -> list[tuple[str, str, str]]:
    """Active playback devices: (endpoint guid, name, adapter)."""
    import winreg
    out = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, RENDER_KEY) as root:
        i = 0
        while True:
            try:
                guid = winreg.EnumKey(root, i)
            except OSError:
                break
            i += 1
            try:
                with winreg.OpenKey(root, guid) as k:
                    if winreg.QueryValueEx(k, "DeviceState")[0] != DEVICE_ACTIVE:
                        continue
                with winreg.OpenKey(root, guid + r"\Properties") as p:
                    name = winreg.QueryValueEx(p, NAME_PROP)[0]
                    desc = winreg.QueryValueEx(p, DESC_PROP)[0]
            except OSError:
                continue
            out.append((guid, name, desc))
    return out


def find_device(want: str) -> str | None:
    want = want.lower()
    for guid, name, desc in playback_devices():
        if want in f"{name} {desc}".lower():
            return guid
    return None


def _guid(s: str):
    class GUID(C.Structure):
        _fields_ = [("a", C.c_uint32), ("b", C.c_uint16), ("c", C.c_uint16), ("d", C.c_ubyte * 8)]
    g = GUID()
    C.oledll.ole32.CLSIDFromString(C.c_wchar_p(s), C.byref(g))
    return g


def route(pid: int, device: str) -> str:
    """Send process `pid`'s sound to the active playback device whose name contains `device`.
    Returns a short report; never raises."""
    if os.name != "nt" or not device:
        return "audio route: not on Windows or no device set"
    try:
        guid = find_device(device)
        if not guid:
            return f"audio route: no active playback device matches {device!r}; sound stays on the default"
        combase = C.windll.combase
        C.oledll.ole32.CoInitializeEx(None, 0)   # S_FALSE when already initialised is fine
        hs = C.c_void_p()
        cls = "Windows.Media.Internal.AudioPolicyConfig"
        combase.WindowsCreateString(C.c_wchar_p(cls), len(cls), C.byref(hs))
        factory = C.c_void_p()
        hr = combase.RoGetActivationFactory(hs, C.byref(_guid(IID_FACTORY)), C.byref(factory))
        combase.WindowsDeleteString(hs)
        if hr != 0 or not factory:
            return f"audio route: Windows per-app audio interface unavailable (0x{hr & 0xFFFFFFFF:08x})"
        dev_id = MMDEVAPI.format(guid=guid)
        hdev = C.c_void_p()
        combase.WindowsCreateString(C.c_wchar_p(dev_id), len(dev_id), C.byref(hdev))
        vtbl = C.cast(C.cast(factory, C.POINTER(C.c_void_p))[0], C.POINTER(C.c_void_p))
        fn = C.WINFUNCTYPE(C.c_long, C.c_void_p, C.c_uint32, C.c_int, C.c_int, C.c_void_p)(vtbl[SET_PERSISTED_DEFAULT])
        bad = [hr for role in (0, 1) if (hr := fn(factory, pid, 0, role, hdev)) != 0]   # console, multimedia
        combase.WindowsDeleteString(hdev)
        release = C.WINFUNCTYPE(C.c_ulong, C.c_void_p)(vtbl[2])
        release(factory)
        if bad:
            return f"audio route: Windows refused (0x{bad[0] & 0xFFFFFFFF:08x}); sound stays on the default"
        return f"audio route: game sound plays on {device!r} only (the stream still captures it)"
    except Exception as exc:   # never let sound routing stop the game
        return f"audio route: skipped ({exc})"


if __name__ == "__main__":
    if sys.argv[1:] == ["--list"]:
        for g, n, d in playback_devices():
            print(f"{n} / {d}  {g}")
    else:
        print(route(int(sys.argv[1]), sys.argv[2]))
