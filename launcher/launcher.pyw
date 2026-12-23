"""Salty Stadium launcher: one window with a button for every local run and test.

Double-click "Salty Stadium.bat" (Windows) to open it. The buttons come from
launcher/actions.json, so a new run or test is one entry there, not code.
Standard library only (tkinter ships with Python on Windows).
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "runs")
SETTINGS = os.path.join(ROOT, "settings.toml")
WINDOWS = os.name == "nt"

BG, PANEL, FG, MUT, OK, BAD, ACC = "#14161c", "#1d2029", "#eceef2", "#9aa1ad", "#5fce97", "#ef6b6b", "#3d8bff"


def python_exe() -> str:
    """The Python running this window, but the console-less pythonw swapped for python so output can be read."""
    exe = sys.executable
    if WINDOWS and exe.lower().endswith("pythonw.exe"):
        alt = exe[:-len("pythonw.exe")] + "python.exe"
        if os.path.exists(alt):
            return alt
    return exe


def expand(args: list[str]) -> list[str]:
    out = []
    for a in args:
        if a == "{settings}":
            if os.path.exists(SETTINGS):
                out += ["--settings", SETTINGS]
            continue
        out.append(a.replace("{root}", ROOT).replace("{runs}", RUNS))
    return out


class Launcher:
    def __init__(self, root: tk.Tk):
        self.tk = root
        self.proc: subprocess.Popen | None = None
        self.current: dict | None = None
        self.lines: queue.Queue = queue.Queue()
        self.buttons: dict[str, ttk.Button] = {}
        self.started = 0.0
        self.opened = False
        os.makedirs(RUNS, exist_ok=True)
        with open(os.path.join(HERE, "actions.json"), encoding="utf-8") as fh:
            self.groups = json.load(fh)["groups"]
        self._build()
        self.tk.after(100, self._poll)
        self.tk.protocol("WM_DELETE_WINDOW", self._close)
        if sys.version_info < (3, 11):
            self.log(f"Python {sys.version.split()[0]} is too old: Salty Stadium needs 3.11 or newer.\n", "bad")

    # ------------------------------------------------------------ layout
    def _build(self):
        t = self.tk
        t.title("Salty Stadium")
        t.geometry("1200x800")
        t.minsize(900, 520)
        t.configure(bg=BG)
        st = ttk.Style(t)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, font=("Segoe UI", 10))
        st.configure("Side.TFrame", background=PANEL)
        st.configure("Head.TLabel", background=PANEL, foreground=MUT, font=("Segoe UI", 9, "bold"))
        st.configure("Desc.TLabel", background=PANEL, foreground=MUT, font=("Segoe UI", 9))
        st.configure("Title.TLabel", background=PANEL, foreground=FG, font=("Segoe UI", 15, "bold"))
        st.configure("TButton", background="#2a2e3a", foreground=FG, borderwidth=0, padding=(10, 7), anchor="w")
        st.map("TButton", background=[("disabled", "#20232c"), ("active", "#353a49")],
               foreground=[("disabled", "#5d6370")])
        st.configure("Stop.TButton", background="#7d1f27", anchor="center")
        st.map("Stop.TButton", background=[("active", "#9b2a33"), ("disabled", "#20232c")])
        st.configure("Link.TButton", background="#1f3f7a", anchor="center")
        st.map("Link.TButton", background=[("active", "#285199"), ("disabled", "#20232c")])
        st.configure("Status.TLabel", background=BG, foreground=MUT)

        # Left column scrolls, so any number of actions fits any screen.
        holder = tk.Frame(t, bg=PANEL)
        holder.pack(side="left", fill="y")
        canvas = tk.Canvas(holder, bg=PANEL, highlightthickness=0, width=340)
        vbar = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        canvas.pack(side="left", fill="y", expand=True)
        side = ttk.Frame(canvas, style="Side.TFrame", padding=16)
        canvas.create_window((0, 0), window=side, anchor="nw", width=340)

        def resize(_=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
            if side.winfo_reqheight() > canvas.winfo_height():
                vbar.pack(side="right", fill="y")
            else:
                vbar.pack_forget()
        side.bind("<Configure>", resize)
        canvas.bind("<Configure>", resize)
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(-int(e.delta / 120), "units")
                        if e.widget.winfo_toplevel() is t and str(e.widget).startswith(str(holder)) else None)
        ttk.Label(side, text="Salty Stadium", style="Title.TLabel").pack(anchor="w")
        ttk.Label(side, text="Local runs and tests. Nothing here connects to Twitch.",
                  style="Desc.TLabel", wraplength=300).pack(anchor="w", pady=(2, 10))
        for g in self.groups:
            ttk.Label(side, text=g["name"].upper(), style="Head.TLabel").pack(anchor="w", pady=(12, 4))
            for a in g["actions"]:
                b = ttk.Button(side, text=a["label"], width=34, command=lambda a=a: self.run(a))
                b.pack(anchor="w", fill="x", pady=2)
                self.buttons[a["id"]] = b
                if a.get("description"):
                    ttk.Label(side, text=a["description"], style="Desc.TLabel", wraplength=300).pack(anchor="w", pady=(0, 4))

        main = ttk.Frame(t, padding=(12, 12, 12, 6))
        main.pack(side="left", fill="both", expand=True)
        bar = ttk.Frame(main)
        bar.pack(fill="x")
        self.stop_btn = ttk.Button(bar, text="Stop", style="Stop.TButton", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left")
        self.overlay_btn = ttk.Button(bar, text="Open overlay", style="Link.TButton", state="disabled",
                                      command=lambda: webbrowser.open("http://127.0.0.1:8377/?preview"))
        self.overlay_btn.pack(side="left", padx=6)
        self.panel_btn = ttk.Button(bar, text="Open test chat", style="Link.TButton", state="disabled",
                                    command=lambda: webbrowser.open("http://127.0.0.1:8377/panel"))
        self.panel_btn.pack(side="left")
        ttk.Button(bar, text="Clear", command=lambda: self.text.delete("1.0", "end")).pack(side="right")
        if WINDOWS:
            ttk.Button(bar, text="Desktop shortcut", command=self.shortcut).pack(side="right", padx=6)

        box = tk.Frame(main, bg=PANEL)
        box.pack(fill="both", expand=True, pady=(10, 6))
        self.text = tk.Text(box, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", wrap="word",
                            font=("Consolas", 10) if WINDOWS else ("DejaVu Sans Mono", 10), padx=10, pady=8)
        sb = ttk.Scrollbar(box, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        for tag, color in (("ok", OK), ("bad", BAD), ("head", ACC), ("mut", MUT)):
            self.text.tag_configure(tag, foreground=color)
        self.status = ttk.Label(main, text="Ready.", style="Status.TLabel")
        self.status.pack(anchor="w")
        self.log("Pick a button on the left. Output shows here.\n", "mut")

    # ------------------------------------------------------------ actions
    def log(self, s: str, tag: str | None = None):
        at_end = self.text.yview()[1] > 0.98
        self.text.insert("end", s, tag)
        if int(self.text.index("end-1c").split(".")[0]) > 5000:
            self.text.delete("1.0", "1000.0")
        if at_end:
            self.text.see("end")

    def _busy(self, busy: bool):
        for b in self.buttons.values():
            b.configure(state="disabled" if busy else "normal")
        for a in self._all():
            if a.get("kind") == "builtin":
                self.buttons[a["id"]].configure(state="normal")
        self.stop_btn.configure(state="normal" if busy else "disabled")
        svc = busy and self.current and self.current.get("kind") == "service"
        self.overlay_btn.configure(state="normal" if svc else "disabled")
        self.panel_btn.configure(state="normal" if svc else "disabled")

    def _all(self):
        return [a for g in self.groups for a in g["actions"]]

    def run(self, a: dict):
        if a.get("kind") == "builtin":
            return getattr(self, a["builtin"])()
        if self.proc:
            return
        if a.get("confirm"):
            from tkinter import messagebox
            if not messagebox.askyesno(a["label"], a["confirm"]):
                return
        args = [python_exe(), "-u"] + expand(a["args"])
        cwd = expand([a.get("cwd", "{runs}")])[0]
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = {}
        if WINDOWS:
            flags["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            flags["start_new_session"] = True
        self.log(f"\n▶ {a['label']}  ({time.strftime('%H:%M:%S')})\n", "head")
        try:
            self.proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, **flags)
        except OSError as exc:
            self.log(f"Could not start: {exc}\n", "bad")
            return
        self.current, self.started, self.opened = a, time.time(), False
        self._busy(True)
        self.status.configure(text=f"Running: {a['label']}")
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc):
        for raw in iter(proc.stdout.readline, b""):
            self.lines.put(raw.decode("utf-8", "replace"))
        proc.wait()
        self.lines.put(None)

    def _poll(self):
        try:
            while True:
                item = self.lines.get_nowait()
                if item is None:
                    self._finished()
                    break
                low = item.lower()
                tag = "bad" if ("error" in low or "fail" in low or "traceback" in low) and "failures: 0" not in low else None
                if item.startswith("OK") or '"ledger_audit": "OK"' in item:
                    tag = "ok"
                self.log(item, tag)
                if "overlay:" in item:
                    self._open_pages()
        except queue.Empty:
            pass
        a = self.current
        if a and self.proc and not self.opened and a.get("open_after_s") and time.time() - self.started > a["open_after_s"]:
            self._open_pages()
        self.tk.after(100, self._poll)

    def _open_pages(self):
        if self.opened or not self.current:
            return
        self.opened = True
        for url in self.current.get("open", []):
            webbrowser.open(url)

    def _finished(self):
        code = self.proc.returncode if self.proc else None
        secs = time.time() - self.started
        label = self.current["label"] if self.current else ""
        if self.current and self.current.get("_stopped"):
            self.log(f"■ {label} stopped after {secs:.0f}s\n", "mut")
            self.status.configure(text=f"Stopped: {label}")
        elif code == 0:
            self.log(f"✔ {label} finished in {secs:.0f}s\n", "ok")
            self.status.configure(text=f"Done: {label}")
        else:
            self.log(f"✘ {label} ended with code {code} after {secs:.0f}s\n", "bad")
            self.status.configure(text=f"Failed: {label} (code {code})")
        if self.current:
            self.current.pop("_stopped", None)
        self.proc, self.current = None, None
        self._busy(False)

    def stop(self):
        p = self.proc
        if not p:
            return
        if self.current:
            self.current["_stopped"] = True
        try:
            if WINDOWS:   # the whole tree: the watchdog's director child must not keep port 8377
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.killpg(p.pid, signal.SIGTERM)
        except Exception as exc:
            self.log(f"Stop failed: {exc}\n", "bad")

    # ------------------------------------------------------------ built-ins
    def open_settings(self):
        if not os.path.exists(SETTINGS):
            shutil.copy(os.path.join(ROOT, "settings.example.toml"), SETTINGS)
            self.log("Made settings.toml from the example. It stays on this PC.\n", "mut")
        self._open_path(SETTINGS)

    def open_runs(self):
        self._open_path(RUNS)

    def _open_path(self, path):
        if WINDOWS:
            os.startfile(path)            # noqa: S606 (local file chosen by the launcher)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])

    def shortcut(self):
        bat = os.path.join(ROOT, "Salty Stadium.bat").replace("'", "''")
        root = ROOT.replace("'", "''")
        ps = ("$d=[Environment]::GetFolderPath('Desktop');$s=(New-Object -ComObject WScript.Shell)"
              ".CreateShortcut((Join-Path $d 'Salty Stadium.lnk'));"
              f"$s.TargetPath='{bat}';$s.WorkingDirectory='{root}';$s.WindowStyle=7;$s.Save()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        if r.returncode == 0:
            self.log("Desktop shortcut made: Salty Stadium.\n", "ok")
        else:
            self.log(f"Could not make the shortcut: {r.stderr.strip()[:300]}\n", "bad")

    def _close(self):
        if self.proc and not messagebox.askyesno("Salty Stadium", "Something is still running. Stop it and close?"):
            return
        self.stop()
        self.tk.destroy()


def main():
    root = tk.Tk()
    Launcher(root)
    root.mainloop()


if __name__ == "__main__":
    main()
