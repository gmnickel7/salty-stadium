"""Headless mupen64plus driver: frame stepping, scripted pads, RDRAM read/write,
savestates and screenshots. One Emu per process.

Run under an X server (xvfb-run -a). The emulator thread is held inside the
frame callback between steps, so reads and writes from Python see a frozen
machine.
"""
from __future__ import annotations

import ctypes as C
import glob
import os
import shutil
import struct
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = os.name == "nt"
if WINDOWS:
    # The official mupen64plus Windows bundle, fetched by emu_setup.py into this folder.
    EMU_DIR = os.environ.get("M64_DIR", os.path.join(os.environ.get("LOCALAPPDATA", HERE), "SaltyStadium", "mupen64plus"))
    CORE_LIB = os.path.join(EMU_DIR, "mupen64plus.dll")
    PLUGIN_DIR = DATA_DIR = EMU_DIR
    PLUGIN_EXT = ".dll"
    INPUT_LIB = os.environ.get("M64_INPUT", os.path.join(HERE, "bin", "scriptinput.dll"))
    # real GPU on Windows; GLideN64 (fetched by emu_setup.py) draws both HUD portrait boxes,
    # glide64mk2 from the bundle is the fallback; arachnoid is not in the Windows bundle
    DEFAULT_GFX = "GLideN64"
else:
    CORE_LIB = os.environ.get("M64_CORE", "/usr/lib/x86_64-linux-gnu/libmupen64plus.so.2")
    PLUGIN_DIR = os.environ.get("M64_PLUGINS", "/usr/lib/x86_64-linux-gnu/mupen64plus")
    DATA_DIR = os.environ.get("M64_DATA", "/usr/share/games/mupen64plus")
    PLUGIN_EXT = ".so"
    INPUT_LIB = os.environ.get("M64_INPUT", os.path.join(os.path.expanduser("~"), ".cache", "saltystadium",
                                                         "scriptinput.so"))
    DEFAULT_GFX = "arachnoid"    # the only plugin that renders correctly headless under xvfb

# N64 BUTTONS word bit order (m64p_plugin.h)
R_DPAD, L_DPAD, D_DPAD, U_DPAD = 1 << 0, 1 << 1, 1 << 2, 1 << 3
START, Z, B, A = 1 << 4, 1 << 5, 1 << 6, 1 << 7
R_CBTN, L_CBTN, D_CBTN, U_CBTN = 1 << 8, 1 << 9, 1 << 10, 1 << 11
R, L = 1 << 12, 1 << 13
BUTTONS = {"R_DPAD": R_DPAD, "L_DPAD": L_DPAD, "D_DPAD": D_DPAD, "U_DPAD": U_DPAD,
           "RIGHT": R_DPAD, "LEFT": L_DPAD, "DOWN": D_DPAD, "UP": U_DPAD,
           "START": START, "Z": Z, "B": B, "A": A,
           "CR": R_CBTN, "CL": L_CBTN, "CD": D_CBTN, "CU": U_CBTN,
           "R_CBTN": R_CBTN, "L_CBTN": L_CBTN, "D_CBTN": D_CBTN, "U_CBTN": U_CBTN, "R": R, "L": L}


def stick(x: int, y: int) -> int:
    return ((x & 0xFF) << 16) | ((y & 0xFF) << 24)


# GLideN64 draws the 2P portrait box under the HP bar (glide64mk2 leaves it empty). Its exact
# picture includes the game's own black border (overscan trims it so the frame fills the window), and
# its polygon clipping leaves black wedges at the screen edges here, so it is off.
# SALTY_GLIDEN64="Key=Value,..." overrides for tests.
GLIDEN64_SETTINGS = {"EnableOverscan": True, "OverscanNtscLeft": 4, "OverscanNtscRight": 4,
                     "OverscanNtscTop": 3, "OverscanNtscBottom": 3, "EnableClipping": False,
                     "ShowFPS": False}
for _kv in filter(None, os.environ.get("SALTY_GLIDEN64", "").split(",")):
    _k, _v = _kv.split("=", 1)
    GLIDEN64_SETTINGS[_k] = {"true": True, "false": False}.get(_v.lower(), int(_v) if _v.lstrip("-").isdigit() else _v)
M64PLUGIN_RSP, M64PLUGIN_GFX, M64PLUGIN_AUDIO, M64PLUGIN_INPUT = 1, 2, 3, 4
CMD_ROM_OPEN, CMD_ROM_CLOSE, CMD_EXECUTE, CMD_STOP = 1, 2, 5, 6
CMD_STATE_LOAD, CMD_STATE_SAVE = 10, 11
CMD_SET_FRAME_CALLBACK, CMD_TAKE_NEXT_SCREENSHOT = 15, 16
CMD_CORE_STATE_QUERY = 9
CMD_RESET = 19
M64TYPE_INT, M64TYPE_FLOAT, M64TYPE_BOOL, M64TYPE_STRING = 1, 2, 3, 4
DBG_PTR_RDRAM = 1

FRAME_CB = C.CFUNCTYPE(None, C.c_uint)
DEBUG_CB = C.CFUNCTYPE(None, C.c_void_p, C.c_int, C.c_char_p)
STATE_CB = C.CFUNCTYPE(None, C.c_void_p, C.c_int, C.c_int)


class EmuError(RuntimeError):
    pass


def build_input_plugin(force: bool = False) -> str:
    """Compile scriptinput.c next to this file (needs gcc and libmupen64plus-dev headers)."""
    import subprocess
    src = os.path.join(HERE, "scriptinput.c")
    if WINDOWS:  # prebuilt with mingw from scriptinput.c (bin/scriptinput.dll)
        return INPUT_LIB
    os.makedirs(os.path.dirname(INPUT_LIB), exist_ok=True)
    if force or not os.path.exists(INPUT_LIB) or os.path.getmtime(INPUT_LIB) < os.path.getmtime(src):
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", INPUT_LIB, src], check=True)
    return INPUT_LIB


class Emu:
    def __init__(self, rom: str | bytes, gfx: str | None = None, rsp: str = "hle",
                 workdir: str | None = None, verbose: bool = False, cpu: int = 2,
                 count_per_op: int | None = None):
        self.verbose = verbose
        self.workdir = workdir or tempfile.mkdtemp(prefix="m64_")
        for d in ("cfg", "shots", "states", "saves"):
            os.makedirs(os.path.join(self.workdir, d), exist_ok=True)
        build_input_plugin()
        if WINDOWS:
            from emu_setup import ensure_emulator
            ensure_emulator(EMU_DIR)
            os.add_dll_directory(EMU_DIR)
        self.core = C.CDLL(CORE_LIB, mode=C.RTLD_LOCAL)
        self._debug_cb = DEBUG_CB(self._on_debug)
        self._state_cb = STATE_CB(lambda c, p, v: None)
        rc = self.core.CoreStartup(0x020001, self._b(os.path.join(self.workdir, "cfg")),
                                   self._b(DATA_DIR), None, self._debug_cb, None, self._state_cb)
        self._check(rc, "CoreStartup")
        self._config(cpu, count_per_op)

        data = open(rom, "rb").read() if isinstance(rom, str) else bytes(rom)
        if data[:4] == b"\x40\x12\x37\x80":  # .n64 word-swapped
            data = b"".join(struct.pack(">I", w) for w in struct.unpack(f"<{len(data)//4}I", data))
        self._rombuf = C.create_string_buffer(data, len(data))
        self._check(self.core.CoreDoCommand(CMD_ROM_OPEN, len(data), self._rombuf), "ROM_OPEN")

        gfx = gfx or os.environ.get("M64_GFX", DEFAULT_GFX)
        if not os.path.exists(os.path.join(PLUGIN_DIR, f"mupen64plus-video-{gfx}{PLUGIN_EXT}")) and gfx == "GLideN64":
            gfx = "glide64mk2"
        self._plugins = []
        self._attach(M64PLUGIN_GFX, os.path.join(PLUGIN_DIR, f"mupen64plus-video-{gfx}{PLUGIN_EXT}"))
        if gfx == "GLideN64":  # after attach (the plugin registers its defaults then)
            for k, v in GLIDEN64_SETTINGS.items():
                self._set("Video-GLideN64", k, v)
        # Game sound: on by default on Windows (the stream captures it); SALTY_AUDIO=0/1 overrides.
        audio = os.environ.get("SALTY_AUDIO", "1" if WINDOWS else "0") == "1"
        self._attach(M64PLUGIN_AUDIO, os.path.join(PLUGIN_DIR, f"mupen64plus-audio-sdl{PLUGIN_EXT}") if audio else None)
        if audio:  # after attach (the plugin registers its defaults then); read when the game starts
            # SALTY_VOLUME percent (settings [audio] volume_pct); quiet by default for testing
            self._set("Audio-SDL", "VOLUME_CONTROL_TYPE", 1)
            self._set("Audio-SDL", "VOLUME_DEFAULT", max(0, min(100, int(os.environ.get("SALTY_VOLUME", "1")))))
        self.input = self._attach(M64PLUGIN_INPUT, INPUT_LIB)
        self._attach(M64PLUGIN_RSP, os.path.join(PLUGIN_DIR, f"mupen64plus-rsp-{os.environ.get('M64_RSP', rsp)}{PLUGIN_EXT}"))
        self.input.si_set_buttons.argtypes = [C.c_int, C.c_uint]

        self.frame = 0
        self._target = 0
        self._cond = threading.Condition()
        self._jobs: list = []
        self._stopped = False
        self.frame_hook = None  # called as hook(emu) on the emulator thread each frame
        self._frame_cb = FRAME_CB(self._on_frame)
        self.core.CoreDoCommand(CMD_SET_FRAME_CALLBACK, 0, self._frame_cb)
        self.core.DebugMemGetPointer.restype = C.c_void_p
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._wait_frame(0, timeout=60)
        self._rdram = None
        if WINDOWS:  # a fixed title lets OBS find the game window (SDL_app is too generic a class)
            threading.Thread(target=_keep_window_title, args=(self,), daemon=True).start()

    # ---------- setup helpers
    @staticmethod
    def _b(s):
        return s.encode() if isinstance(s, str) else s

    def _check(self, rc, what):
        if rc != 0:
            raise EmuError(f"{what} failed with error {rc}")

    def _on_debug(self, ctx, level, msg):
        if self.verbose or level <= 1:
            print(f"[m64 {level}] {msg.decode(errors='replace')}", flush=True)

    def _set(self, section, name, value):
        h = C.c_void_p()
        self._check(self.core.ConfigOpenSection(self._b(section), C.byref(h)), "ConfigOpenSection")
        if isinstance(value, bool):
            v, t = C.c_int(int(value)), M64TYPE_BOOL
        elif isinstance(value, int):
            v, t = C.c_int(value), M64TYPE_INT
        elif isinstance(value, float):
            v, t = C.c_float(value), M64TYPE_FLOAT
        else:
            v, t = C.create_string_buffer(self._b(value)), M64TYPE_STRING
        ref = v if t == M64TYPE_STRING else C.byref(v)
        self.core.ConfigSetParameter(h, self._b(name), t, ref)

    def _config(self, cpu, count_per_op):
        w = self.workdir
        self._set("Core", "OnScreenDisplay", False)
        self._set("Core", "R4300Emulator", cpu)
        self._set("Core", "NoCompiledJump", False)
        self._set("Core", "ScreenshotPath", os.path.join(w, "shots") + "/")
        self._set("Core", "SaveStatePath", os.path.join(w, "states") + "/")
        self._set("Core", "SaveSRAMPath", os.path.join(w, "saves") + "/")
        self._set("Core", "SharedDataPath", DATA_DIR)
        self._set("Core", "RandomizeInterrupt", False)
        if count_per_op:
            self._set("Core", "CountPerOp", count_per_op)
        self._set("Video-General", "Fullscreen", False)
        # SALTY_VIDEO_SIZE=WIDTHxHEIGHT draws the game window bigger (the streamer asks for 1440x1080)
        vw, vh = (int(x) for x in os.environ.get("SALTY_VIDEO_SIZE", "640x480").lower().split("x"))
        self._set("Video-General", "ScreenWidth", vw)
        self._set("Video-General", "ScreenHeight", vh)

    def _attach(self, ptype, path):
        if path is None:
            return None
        lib = C.CDLL(path, mode=C.RTLD_LOCAL)
        rc = lib.PluginStartup(C.c_void_p(self.core._handle), None, self._debug_cb)
        self._check(rc, f"PluginStartup {os.path.basename(path)}")
        self._check(self.core.CoreAttachPlugin(ptype, C.c_void_p(lib._handle)), f"attach {path}")
        self._plugins.append(lib)
        return lib

    # ---------- emulator thread
    def _run(self):
        rc = self.core.CoreDoCommand(CMD_EXECUTE, 0, None)
        with self._cond:
            self._stopped = True
            self.exit_code = rc
            self._cond.notify_all()

    def _on_frame(self, idx):
        with self._cond:
            self.frame = idx
            if self.frame_hook:
                try:
                    self.frame_hook(self)
                except Exception as e:  # never kill the emulator thread
                    print("frame_hook error:", e, flush=True)
            while self.frame >= self._target and not self._stopped:
                self._cond.notify_all()
                while self._jobs:
                    fn, box = self._jobs.pop(0)
                    try:
                        box["v"] = fn()
                    except Exception as e:
                        box["e"] = e
                    box["done"] = True
                    self._cond.notify_all()
                if self.frame >= self._target and not self._stopped:
                    self._cond.wait(0.05)

    def _wait_frame(self, target, timeout=None):
        t0 = time.time()
        with self._cond:
            self._target = target
            self._cond.notify_all()
            while self.frame < target and not self._stopped:
                if timeout and time.time() - t0 > timeout:
                    raise EmuError(f"timeout waiting for frame {target} (at {self.frame})")
                self._cond.wait(0.5)
        if self._stopped:
            raise EmuError(f"emulator stopped (code {getattr(self, 'exit_code', '?')})")

    def on_emu_thread(self, fn):
        """Run fn on the emulator thread while it is held, return its result."""
        box = {}
        with self._cond:
            self._jobs.append((fn, box))
            self._cond.notify_all()
            while not box.get("done"):
                self._cond.wait(0.5)
        if "e" in box:
            raise box["e"]
        return box.get("v")

    # ---------- public API
    def step(self, n: int = 1):
        self._wait_frame(self.frame + n, timeout=max(60, n))

    def set_buttons(self, port: int, value: int):
        self.input.si_set_buttons(port, value)

    def hold(self, *buttons, frames: int = 3, port: int = 0):
        self.set_buttons(port, _mask(buttons))
        self.step(frames)
        self.set_buttons(port, 0)

    def press(self, *buttons, frames: int = 3, after: int = 6, port: int = 0):
        self.hold(*buttons, frames=frames, port=port)
        self.step(after)

    @property
    def rdram(self):
        if self._rdram is None:
            p = self.core.DebugMemGetPointer(DBG_PTR_RDRAM)
            if not p:
                raise EmuError("no RDRAM pointer")
            self._rdram = (C.c_uint32 * (8 * 1024 * 1024 // 4)).from_address(p)
        return self._rdram

    @staticmethod
    def _phys(addr):
        return addr & 0x1FFFFFFF

    def r32(self, addr):
        return self.rdram[self._phys(addr) >> 2]

    def w32(self, addr, value):
        self.rdram[self._phys(addr) >> 2] = value & 0xFFFFFFFF

    def r8(self, addr):
        a = self._phys(addr)
        return (self.rdram[a >> 2] >> (8 * (3 - (a & 3)))) & 0xFF

    def w8(self, addr, value):
        a = self._phys(addr)
        sh = 8 * (3 - (a & 3))
        w = self.rdram[a >> 2]
        self.rdram[a >> 2] = (w & ~(0xFF << sh) & 0xFFFFFFFF) | ((value & 0xFF) << sh)

    def r16(self, addr):
        return (self.r8(addr) << 8) | self.r8(addr + 1)

    def w16(self, addr, value):
        self.w8(addr, value >> 8)
        self.w8(addr + 1, value)

    def read(self, addr, n):
        return bytes(self.r8(addr + i) for i in range(n))

    def write(self, addr, data: bytes):
        for i, b in enumerate(data):
            self.w8(addr + i, b)

    def screenshot(self, path):
        shots = os.path.join(self.workdir, "shots")
        before = set(glob.glob(shots + "/*"))
        self.core.CoreDoCommand(CMD_TAKE_NEXT_SCREENSHOT, 0, None)
        for _ in range(10):
            self.step(1)
            new = set(glob.glob(shots + "/*")) - before
            if new:
                time.sleep(0.05)
                shutil.move(new.pop(), path)
                return path
        raise EmuError("screenshot not written")

    def save_state(self, path):
        path = os.path.abspath(path)
        if os.path.exists(path):
            os.remove(path)
        self.core.CoreDoCommand(CMD_STATE_SAVE, 1, C.c_char_p(self._b(path)))
        for _ in range(30):
            self.step(1)
            if os.path.exists(path) and os.path.getsize(path) > 0:
                time.sleep(0.2)
                return path
        raise EmuError("savestate not written")

    def load_state(self, path):
        if self.frame < 5:  # a load requested before the core's first frames hangs
            self.step(5 - self.frame)
        self.core.CoreDoCommand(CMD_STATE_LOAD, 0, C.c_char_p(self._b(os.path.abspath(path))))
        self.step(2)

    def reset(self, hard=False):
        self.core.CoreDoCommand(CMD_RESET, int(hard), None)
        self.step(1)

    def stop(self):
        with self._cond:
            if self._stopped:
                return
        self.core.CoreDoCommand(CMD_STOP, 0, None)
        with self._cond:
            self._target = 1 << 62
            self._cond.notify_all()
        self._thread.join(10)


def _mask(buttons) -> int:
    m = 0
    for b in buttons:
        m |= BUTTONS[b] if isinstance(b, str) else b
    return m


WINDOW_TITLE = "Salty Stadium Game"


def _keep_window_title(emu, every_s: float = 2.0):
    """Windows: name this process's SDL window WINDOW_TITLE, and keep it named if the core renames it."""
    from ctypes import wintypes
    user32 = C.windll.user32
    pid = os.getpid()
    proc = C.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, C.byref(owner))
        if owner.value == pid:
            cls = C.create_unicode_buffer(64)
            user32.GetClassNameW(hwnd, cls, 64)
            if cls.value.startswith("SDL_app"):
                cur = C.create_unicode_buffer(128)
                user32.GetWindowTextW(hwnd, cur, 128)
                if cur.value != WINDOW_TITLE:
                    user32.SetWindowTextW(hwnd, WINDOW_TITLE)
        return True

    cb = proc(visit)
    while not getattr(emu, "_stopped", False):
        try:
            user32.EnumWindows(cb, 0)
        except OSError:
            pass
        time.sleep(every_s)
