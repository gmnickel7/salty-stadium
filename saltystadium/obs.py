"""Streamer: OBS Studio shows the game window with the overlay on top, and records it.

  python -m saltystadium.obs record --seconds 180     private run on the real game, recorded to
                                                      runs/recordings/*.mkv, then everything stops
  python -m saltystadium.obs open                     OBS with the stream scene, for watching a run
                                                      started from the launcher ("Private run on the
                                                      real game"); nothing is recorded or streamed
  python -m saltystadium.obs streamkey                hidden-text box for the Twitch stream key

On Windows a portable OBS (pinned version and checksum) is downloaded once into
%LOCALAPPDATA%\\SaltyStadium\\obs and keeps its own settings there, so an OBS you
already have is not touched. Elsewhere the system OBS is used with a private
config folder. Only the go-live button (start.py --live) streams. The stream key is typed into a
hidden-text box and kept only in the private OBS profile (service.json), never in the project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
import zipfile

from . import config

OBS_VERSION = "33.0.3"
OBS_URL = (f"https://github.com/obsproject/obs-studio/releases/download/{OBS_VERSION}/"
           f"OBS-Studio-{OBS_VERSION}-Windows-x64.zip")
OBS_SHA256 = "18a68c325adbda6f6082d5281021a8d1e35a6432842800618e8690b71925c107"

NAME = "Salty Stadium"      # profile and scene collection name
SCENE = "Stream"
W, H, FPS = 1920, 1080, 30
WINDOWS = os.name == "nt"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _local_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache")
    return os.path.join(base, "SaltyStadium", "obs")


def ensure_obs() -> str:
    """Path to the OBS executable; on Windows downloads the portable build once."""
    if not WINDOWS:
        exe = shutil.which("obs")
        if not exe:
            raise SystemExit("OBS not found: install it (Ubuntu: apt install obs-studio)")
        return exe
    root = _local_dir()
    exe = os.path.join(root, "bin", "64bit", "obs64.exe")
    if os.path.exists(exe):
        return exe
    os.makedirs(root, exist_ok=True)
    zpath = os.path.join(root, "obs.zip.part")
    print(f"Downloading OBS {OBS_VERSION} (about 240 MB, once)...", flush=True)
    h = hashlib.sha256()
    with urllib.request.urlopen(OBS_URL, timeout=60) as r, open(zpath, "wb") as f:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != OBS_SHA256:
        os.remove(zpath)
        raise SystemExit("OBS download failed its checksum; nothing was installed")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    os.remove(zpath)
    open(os.path.join(root, "portable_mode.txt"), "w").close()
    print("OBS ready.", flush=True)
    return exe


def config_dir() -> str:
    """The obs-studio settings folder OBS will read."""
    if WINDOWS:
        return os.path.join(_local_dir(), "config", "obs-studio")
    return os.path.join(_local_dir(), "xdg", "obs-studio")


def _ini(sections: dict) -> str:
    out = []
    for sec, kv in sections.items():
        out.append(f"[{sec}]")
        out += [f"{k}={v}" for k, v in kv.items()]
        out.append("")
    return "\n".join(out)


def _item(name: str, src_uuid: str, item_id: int, fit: bool) -> dict:
    it = {"name": name, "source_uuid": src_uuid, "visible": True, "locked": True, "id": item_id,
          "pos": {"x": 0.0, "y": 0.0}, "rot": 0.0, "scale": {"x": 1.0, "y": 1.0}, "align": 5,
          "bounds_type": 0, "bounds_align": 0, "bounds": {"x": 0.0, "y": 0.0},
          "crop_left": 0, "crop_top": 0, "crop_right": 0, "crop_bottom": 0, "private_settings": {}}
    if fit:  # scale to fit the canvas, centred (4:3 game -> black bars left and right)
        it.update(bounds_type=2, bounds={"x": float(W), "y": float(H)})
    return it


def _source(name: str, kind: str, settings: dict, src_uuid: str, mixers: int = 0) -> dict:
    return {"name": name, "uuid": src_uuid, "id": kind, "versioned_id": kind, "settings": settings,
            "enabled": True, "muted": False, "volume": 1.0, "mixers": mixers, "flags": 0,
            "hotkeys": {}, "filters": [], "private_settings": {}}


def game_source(game_display: str | None = None) -> tuple[str, dict]:
    if WINDOWS:
        # The emulator's video window is an SDL window inside the Python process. OBS treats
        # SDL_app as a generic class and then needs an exact title, so m64.py fixes the title.
        exe = os.path.basename(sys.executable)
        return "window_capture", {"window": f"Salty Stadium Game:SDL_app:{exe}", "priority": 1,
                                  "method": 2, "cursor": False, "client_area": True}
    # Linux (testing): capture the whole X screen the emulator runs on.
    return "xshm_input", {"screen": 0, "show_cursor": False, "advanced": bool(game_display),
                          "server": game_display or ""}


def _ini_path(p: str) -> str:
    """OBS's ini reader treats backslashes as escapes (\\r in \\runs), so use forward slashes."""
    return os.path.abspath(p).replace("\\", "/")


def write_config(overlay_url: str, rec_dir: str, game_display: str | None = None) -> None:
    """(Re)write OBS settings: profile, scene collection and first-run flags. Safe to repeat."""
    cfg = config_dir()
    os.makedirs(rec_dir, exist_ok=True)
    prof = os.path.join(cfg, "basic", "profiles", "SaltyStadium")
    scenes = os.path.join(cfg, "basic", "scenes")
    for d in (prof, scenes):
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(cfg, "global.ini"), "w", encoding="utf-8") as f:
        f.write(_ini({"General": {"LastVersion": "553648131", "EnableAutoUpdates": "false",
                                  "InfoIncrement": "-1", "ConfirmOnExit": "false"}}))
    with open(os.path.join(cfg, "user.ini"), "w", encoding="utf-8") as f:
        f.write(_ini({"General": {"FirstRun": "true", "ConfirmOnExit": "false", "ProcessPriority": "AboveNormal"},
                      "Basic": {"Profile": NAME, "ProfileDir": "SaltyStadium",
                                "SceneCollection": NAME, "SceneCollectionFile": "SaltyStadium"},
                      "BasicWindow": {"WarnBeforeStartingStream": "true",
                                      "WarnBeforeStoppingRecord": "false", "SysTrayEnabled": "false"}}))
    with open(os.path.join(prof, "basic.ini"), "w", encoding="utf-8") as f:
        f.write(_ini({"General": {"Name": NAME},
                      "Video": {"BaseCX": W, "BaseCY": H, "OutputCX": W, "OutputCY": H,
                                "FPSType": 0, "FPSCommon": FPS},
                      # a steady stream: drop bitrate briefly on congestion instead of dropping frames,
                      # and reconnect on its own if the connection blips
                      "Output": {"Mode": "Simple", "DynamicBitrate": "true", "Reconnect": "true",
                                 "RetryDelay": 2, "MaxRetries": 25},
                      "SimpleOutput": {"FilePath": _ini_path(rec_dir), "RecFormat2": "mkv",
                                       "RecQuality": "Small", "RecEncoder": "nvenc",   # GPU: must not load the CPU
                                       "Preset": "veryfast", "FileNameWithoutSpace": "true",
                                       # Twitch VOD track = audio track 2: no game audio (Pokemon music)
                                       # in the saved VODs; the live stream keeps track 1 with everything
                                       "UseAdvanced": "true", "VodTrackEnabled": "true",
                                       "RecTracks": 3},
                      "Audio": {"SampleRate": 48000, "ChannelSetup": "Stereo"}}))

    write_websocket_config()

    kind, gset = game_source(game_display)
    gu, ou, su, au = (str(uuid.uuid5(uuid.NAMESPACE_URL, f"saltystadium/{n}"))
                      for n in ("game", "overlay", "scene", "audio"))
    overlay = {"url": overlay_url, "width": W, "height": H, "fps": FPS, "fps_custom": True,
               "shutdown": False, "restart_when_active": False, "reroute_audio": True, "css": ""}
    items = [_item("Game", gu, 1, True), _item("Overlay", ou, 2, False)]
    extra = []
    if WINDOWS:
        # Only the emulator's own sound (application audio capture of the game window) and the
        # overlay page's announcer lines (browser source audio, rerouted into OBS, not monitored),
        # never desktop audio or a microphone.
        items.append(_item("Game audio", au, 3, False))
        game_audio = _source("Game audio", "wasapi_process_output_capture",
                             {"window": gset["window"], "priority": 1}, au, mixers=0x1)   # track 1 only: live, never VOD
        # Victory songs (licensed-unknown music): an invisible browser page on track 1 only, so they
        # never reach the VOD track. While one plays, a sidechain compressor ducks the game's audio.
        mu = str(uuid.uuid5(uuid.NAMESPACE_URL, "saltystadium/victory_music"))
        sep = "&" if "?" in overlay_url else "?"
        music = {**overlay, "url": overlay_url + sep + "music", "width": 16, "height": 16}
        items.append(_item("Victory music", mu, 4, False))
        game_audio["filters"] = [{"name": "Duck for victory songs", "id": "compressor_filter",
                                  "versioned_id": "compressor_filter", "enabled": True, "mixers": 0,
                                  "settings": {"ratio": 20.0, "threshold": -45.0, "attack_time": 5,
                                               "release_time": 400, "output_gain": 0.0,
                                               "sidechain_source": "Victory music"}}]
        extra += [game_audio, _source("Victory music", "browser_source", music, mu, mixers=0x1)]
    scene = {"items": items, "id_counter": len(items), "custom_size": False}
    coll = {"name": NAME, "current_scene": SCENE, "current_program_scene": SCENE,
            "scene_order": [{"name": SCENE}], "groups": [], "quick_transitions": [],
            "transitions": [], "current_transition": "Fade", "transition_duration": 300,
            "preview_locked": True, "modules": {},
            "sources": [_source(SCENE, "scene", scene, su), _source("Game", kind, gset, gu),
                        _source("Overlay", "browser_source", overlay, ou, mixers=0xFF)] + extra}
    with open(os.path.join(scenes, "SaltyStadium.json"), "w", encoding="utf-8") as f:
        json.dump(coll, f, indent=1)


WEBSOCKET_PORT = 4455


def websocket_password() -> str:
    """Random password for OBS's local websocket (made once, kept in the private OBS config folder).
    streamkeeper.py uses it to keep the broadcast up."""
    p = os.path.join(config_dir(), "salty_websocket.txt")
    try:
        with open(p, encoding="utf-8") as f:
            pw = f.read().strip()
        if pw:
            return pw
    except OSError:
        pass
    import secrets
    pw = secrets.token_urlsafe(24)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(pw)
    return pw


def write_websocket_config() -> None:
    """obs-websocket on 127.0.0.1-reachable port with a password (OBS listens on all interfaces;
    the password keeps others out, and Windows may ask once whether to allow it: Cancel is fine)."""
    d = os.path.join(config_dir(), "plugin_config", "obs-websocket")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"first_load": False, "server_enabled": True,
                   "server_port": WEBSOCKET_PORT, "alerts_enabled": False,
                   "auth_required": True, "server_password": websocket_password()}, f)


def service_path() -> str:
    return os.path.join(config_dir(), "basic", "profiles", "SaltyStadium", "service.json")


def has_stream_key() -> bool:
    try:
        with open(service_path(), encoding="utf-8") as f:
            return bool(json.load(f).get("settings", {}).get("key"))
    except (OSError, ValueError):
        return False


def save_stream_key(key: str) -> None:
    p = service_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"type": "rtmp_common", "settings": {"service": "Twitch", "server": "auto",
                                                       "protocol": "RTMP", "key": key}}, f)


def cmd_streamkey(a) -> int:
    import tkinter as tk
    root = tk.Tk()
    root.title("Twitch stream key")
    tk.Label(root, text="Paste your Twitch stream key (Creator Dashboard > Settings > Stream).\n"
                        "It is saved only in this PC's private OBS profile.", justify="left").pack(padx=12, pady=8)
    entry = tk.Entry(root, show="*", width=56)
    entry.pack(padx=12)
    entry.focus_set()
    got = {}

    def ok(*_):
        got["key"] = entry.get().strip()
        root.destroy()
    tk.Button(root, text="Save", command=ok).pack(pady=8)
    root.bind("<Return>", ok)
    root.mainloop()
    key = got.get("key", "")
    if not key.startswith("live_"):
        print("No stream key saved (Twitch keys start with live_).", flush=True)
        return 1
    save_stream_key(key)
    print("Stream key saved in the private OBS profile.", flush=True)
    return 0


def launch(record: bool, env: dict | None = None, stream: bool = False) -> subprocess.Popen:
    exe = ensure_obs()
    args = [exe, "--multi", "--disable-shutdown-check", "--disable-missing-files-check",
            "--collection", NAME, "--profile", NAME, "--scene", SCENE]
    if WINDOWS:
        args.append("--portable")
    if record:
        args.append("--startrecording")
    if stream:
        args.append("--startstreaming")
    e = dict(env or os.environ)
    if not WINDOWS:
        e["XDG_CONFIG_HOME"] = os.path.dirname(config_dir())
    # Above-normal priority so the stream keeps its CPU while other things run (never Realtime)
    flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.ABOVE_NORMAL_PRIORITY_CLASS) if WINDOWS else 0
    return subprocess.Popen(args, cwd=os.path.dirname(exe), env=e, creationflags=flags,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _kill(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    if WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        p.kill()
    try:
        p.wait(15)
    except subprocess.TimeoutExpired:
        pass


def _stop_obs(p: subprocess.Popen) -> None:
    """Close OBS like its own window close, so the recording is finalised (duration and index
    written); force-kill only if it doesn't exit. ConfirmOnExit=false means no prompt."""
    if p.poll() is not None:
        return
    if WINDOWS:
        subprocess.run(["taskkill", "/PID", str(p.pid)], capture_output=True)  # WM_CLOSE
    else:
        p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        print("OBS didn't close in 30 s; forcing it (the video is still playable).", flush=True)
        _kill(p)


class Running:
    """An OBS that was already running (left streaming through a restart), adopted by pid."""
    def __init__(self, pid: int):
        self.pid = pid

    def poll(self):
        return None if self.pid in running_pids() else 0

    def wait(self, timeout: float):
        end = time.time() + timeout
        while time.time() < end:
            if self.poll() is not None:
                return 0
            time.sleep(1)
        raise subprocess.TimeoutExpired("obs64", timeout)


def running_pids() -> list[int]:
    """Pids of OUR portable OBS (not any other OBS the owner runs). Windows only; elsewhere empty."""
    if not WINDOWS:
        return []
    mine = os.path.normcase(os.path.abspath(_local_dir()))
    cmd = ("Get-CimInstance Win32_Process -Filter \"Name='obs64.exe'\" | "
           "ForEach-Object { [string]$_.ProcessId + '|' + $_.ExecutablePath }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pids = []
    for row in out.splitlines():
        pid, _, path = row.strip().partition("|")
        if pid.isdigit() and path and os.path.normcase(os.path.abspath(path)).startswith(mine):
            pids.append(int(pid))
    return pids


def _wait_http(url: str, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=3):
                return True
        except OSError:
            time.sleep(1)
    return False


def _runs_dir() -> str:
    return os.path.join(ROOT, "runs")


SILENT_DB = -75.0   # 1% test volume peaks around -45 dB; pure silence reads about -91 dB


FFMPEG_URL = "https://github.com/eugeneware/ffmpeg-static/releases/download/b6.1.1/ffmpeg-win32-x64.gz"
FFMPEG_SHA256 = "8883a3dffbd0a16cf4ef95206ea05283f78908dbfb118f73c83f4951dcc06d77"   # of the .gz


def ensure_ffmpeg() -> str | None:
    """ffmpeg for the audio check: the one on PATH, else (Windows) a pinned build fetched once (30 MB)."""
    ff = shutil.which("ffmpeg")
    if ff or not WINDOWS:
        return ff
    exe = os.path.join(os.path.dirname(_local_dir()), "ffmpeg", "ffmpeg.exe")
    if os.path.exists(exe):
        return exe
    import gzip
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    print("Downloading ffmpeg for the audio check (about 30 MB, once)...", flush=True)
    try:
        with urllib.request.urlopen(FFMPEG_URL, timeout=60) as r:
            data = r.read()
    except OSError as exc:
        print(f"audio: ffmpeg download failed ({exc})", flush=True)
        return None
    if hashlib.sha256(data).hexdigest() != FFMPEG_SHA256:
        print("audio: ffmpeg download failed its checksum; not used", flush=True)
        return None
    with open(exe + ".part", "wb") as f:
        f.write(gzip.decompress(data))
    os.replace(exe + ".part", exe)
    return exe


def check_audio(path: str) -> float | None:
    """Loudest audio level in the video (dB), via ffmpeg; warns when silent."""
    ff = ensure_ffmpeg()
    if not ff:
        print("audio: not checked (no ffmpeg)", flush=True)
        return None
    r = subprocess.run([ff, "-hide_banner", "-nostats", "-i", path, "-map", "0:a:0?", "-af", "volumedetect",
                        "-f", "null", "-"], capture_output=True, text=True)
    peak = None
    for line in r.stderr.splitlines():
        if "max_volume:" in line:
            peak = float(line.split("max_volume:")[1].split()[0])
    if peak is None:
        print("audio: WARNING no audio track", flush=True)
    elif peak < SILENT_DB:
        print(f"audio: WARNING silent (loudest {peak} dB)", flush=True)
    else:
        print(f"audio: OK (loudest {peak} dB)", flush=True)
    return peak


def cmd_record(a) -> int:
    settings = config.load(a.settings)
    port = settings.overlay.port
    url = f"http://127.0.0.1:{port}/"
    rec_dir = a.out or os.path.join(_runs_dir(), "recordings")
    write_config(url, rec_dir, a.game_display)
    ensure_obs()
    serve = [sys.executable, "-u", "-m", "saltystadium.stream", "serve", "--game", "real",
             "--gamedata", a.gamedata, "--viewers", str(a.viewers), "--fresh",
             "--db", os.path.join(rec_dir, "recording_run.db")]
    if a.settings:
        serve += ["--settings", a.settings]
    env = dict(os.environ)
    if WINDOWS:
        env.setdefault("SALTY_VIDEO_SIZE", "1440x1080")  # sharp at 1080p; a GPU draws this easily
    if a.game_display:
        env["DISPLAY"] = a.game_display
    print("Starting the private run on the real game (first time: builds the game, about 3 minutes)...", flush=True)
    srv = subprocess.Popen(serve, cwd=ROOT, env=env)
    obs = None
    try:
        if not _wait_http(url + "state", 600):
            print("The overlay never came up; stopping.", flush=True)
            return 1
        before = set(os.listdir(rec_dir))
        obs = launch(record=True)
        print(f"Recording {a.seconds} s...", flush=True)
        end = time.time() + a.seconds
        while time.time() < end:
            if srv.poll() is not None:
                print("The private run stopped early.", flush=True)
                break
            time.sleep(1)
        _stop_obs(obs)
        new = sorted(f for f in set(os.listdir(rec_dir)) - before if f.endswith(".mkv"))
        if not new:
            print("OBS wrote no recording.", flush=True)
            return 1
        path = os.path.join(rec_dir, new[-1])
        print(f"recording: {path} ({os.path.getsize(path) // 1024} KB)", flush=True)
        check_audio(path)
        if WINDOWS and not a.no_open:
            os.startfile(path)
        return 0
    finally:
        if obs:
            _kill(obs)
        _kill(srv)


def cmd_open(a) -> int:
    settings = config.load(a.settings)
    url = f"http://127.0.0.1:{settings.overlay.port}/"
    write_config(url, a.out or os.path.join(_runs_dir(), "recordings"), a.game_display)
    p = launch(record=False)
    print("OBS is open with the stream scene. Start 'Private run on the real game' to see it fill in.", flush=True)
    try:
        return p.wait()
    except KeyboardInterrupt:
        _kill(p)
        return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m saltystadium.obs")
    p.add_argument("command", choices=("record", "open", "setup", "streamkey"))
    p.add_argument("--settings")
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--viewers", type=int, default=20)
    p.add_argument("--gamedata", default="gamedata", help="folder for the built ROM and saves")
    p.add_argument("--out", help="recordings folder (default runs/recordings)")
    p.add_argument("--game-display", help="Linux testing: X display the emulator draws on")
    p.add_argument("--no-open", action="store_true", help="don't open the video when done")
    a = p.parse_args(argv)
    if a.command == "streamkey":
        return cmd_streamkey(a)
    if a.command == "setup":
        print(ensure_obs())
        return 0
    return cmd_record(a) if a.command == "record" else cmd_open(a)


if __name__ == "__main__":
    sys.exit(main())
