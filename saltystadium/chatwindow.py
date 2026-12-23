"""A small read-only window that shows the stream's Twitch chat.

It reads the chat lines the running stream already shows on its overlay
(http://127.0.0.1:8377/events), so it needs no Twitch login of its own and
cannot send anything. If the stream is not running it waits and reconnects.

  python -m saltystadium.chatwindow [--port 8377]

Standard library only (tkinter ships with Python on Windows).
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import urllib.request
import zlib

# Twitch's default name colours, used because the overlay state carries no colour per viewer.
NAME_COLOURS = ["#FF4A4A", "#5C7CFF", "#3CC63C", "#D9534F", "#FF7F50", "#9ACD32", "#FF6A3D", "#2E8B57",
                "#DAA520", "#D2691E", "#5F9EA0", "#3E8EFF", "#FF69B4", "#A66CFF", "#00D27F"]
MAX_LINES = 500


def name_colour(name: str) -> str:
    """The same viewer always gets the same colour."""
    return NAME_COLOURS[zlib.crc32(name.lower().encode()) % len(NAME_COLOURS)]


def new_lines(prev: list, cur: list) -> list:
    """The lines in cur that were not in prev. Both are the overlay's last-N chat lines, oldest first.

    Finds the longest tail of prev that matches the start of cur; everything after it is new.
    """
    for k in range(min(len(prev), len(cur)), 0, -1):
        if prev[-k:] == cur[:k]:
            return cur[k:]
    return list(cur)


def split_emotes(text: str, emotes: set) -> list[tuple[str, bool]]:
    """Text split into (piece, is_emote) runs, so emote words can be shown highlighted."""
    out: list[tuple[str, bool]] = []
    for i, word in enumerate(text.split(" ")):
        if i:
            out.append((" ", False))
        out.append((word, word in emotes))
    merged: list[tuple[str, bool]] = []
    for piece, emote in out:
        if merged and not emote and not merged[-1][1]:
            merged[-1] = (merged[-1][0] + piece, False)
        elif piece:
            merged.append((piece, emote))
    return merged


class Reader(threading.Thread):
    """Follows /events and puts ("status", text) and ("lines", [..]) on a queue."""

    def __init__(self, base: str, q: queue.Queue):
        super().__init__(daemon=True)
        self.base, self.q = base.rstrip("/"), q
        self.prev: list = []

    def run(self):
        while True:
            try:
                self.q.put(("status", "connecting"))
                with urllib.request.urlopen(self.base + "/events", timeout=40) as r:
                    self.q.put(("status", "connected"))
                    for raw in r:
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        try:
                            chat = json.loads(line[5:]).get("chat") or []
                        except (ValueError, AttributeError):
                            continue
                        fresh = new_lines(self.prev, chat)
                        self.prev = chat
                        if fresh:
                            self.q.put(("lines", fresh))
                self.q.put(("status", "stream closed, retrying"))
            except Exception:
                self.q.put(("status", "stream not running, retrying"))
            time.sleep(3)


def fetch_emotes(base: str) -> set:
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/emotes", timeout=10) as r:
            return set(json.loads(r.read()))
    except Exception:
        return set()


class ChatWindow:
    def __init__(self, base: str):
        import tkinter as tk
        self.tk, self.base = tk, base
        self.q: queue.Queue = queue.Queue()
        self.emotes: set = set()
        self.size = 12
        root = self.root = tk.Tk()
        root.title("Salty Stadium chat")
        root.geometry("380x560")
        root.configure(bg="#18181b")
        self.on_top = tk.BooleanVar(value=True)
        root.attributes("-topmost", True)

        bar = tk.Frame(root, bg="#26262c")
        bar.pack(fill="x")
        opts = dict(bg="#26262c", fg="#efeff1", activebackground="#3a3a44", activeforeground="#efeff1",
                    relief="flat", bd=0, highlightthickness=0)
        tk.Checkbutton(bar, text="Stay on top", variable=self.on_top, command=self._toggle_top,
                       selectcolor="#18181b", **opts).pack(side="left", padx=6, pady=4)
        tk.Button(bar, text="A-", width=3, command=lambda: self._font(-1), **opts).pack(side="left")
        tk.Button(bar, text="A+", width=3, command=lambda: self._font(1), **opts).pack(side="left", padx=(2, 0))
        self.status = tk.Label(bar, text="connecting", bg="#26262c", fg="#adadb8")
        self.status.pack(side="right", padx=8)

        body = tk.Frame(root, bg="#18181b")
        body.pack(fill="both", expand=True)
        sb = tk.Scrollbar(body)
        sb.pack(side="right", fill="y")
        self.text = tk.Text(body, wrap="word", bg="#18181b", fg="#efeff1", relief="flat", bd=0, padx=8, pady=6,
                            highlightthickness=0, yscrollcommand=sb.set, cursor="arrow", spacing1=3,
                            state="disabled")   # read-only; text can still be selected and copied
        self.text.pack(side="left", fill="both", expand=True)
        sb.config(command=self.text.yview)
        self._font(0)

        Reader(base, self.q).start()
        threading.Thread(target=self._emote_loop, daemon=True).start()
        root.after(100, self._pump)

    def _emote_loop(self):
        while True:
            e = fetch_emotes(self.base)
            if e:
                self.emotes = e
            time.sleep(900 if e else 30)

    def _toggle_top(self):
        self.root.attributes("-topmost", bool(self.on_top.get()))

    def _font(self, step: int):
        self.size = max(8, min(28, self.size + step))
        f = ("Segoe UI", self.size)
        self.text.configure(font=f)
        self.text.tag_configure("time", foreground="#6e6e78", font=("Segoe UI", max(7, self.size - 3)))
        self.text.tag_configure("emote", foreground="#c39bff", font=("Segoe UI", self.size, "italic"))
        for c in NAME_COLOURS:
            self.text.tag_configure(c, foreground=c, font=("Segoe UI", self.size, "bold"))

    def add(self, user: str, text: str, when: float | None = None):
        at_bottom = self.text.yview()[1] >= 0.999
        t = self.text
        t.configure(state="normal")
        stamp = time.strftime("%H:%M ", time.localtime(when or time.time()))
        if t.index("end-1c") != "1.0":
            t.insert("end", "\n")
        t.insert("end", stamp, "time")
        t.insert("end", user, name_colour(user))
        t.insert("end", ": ")
        for piece, is_emote in split_emotes(text, self.emotes):
            t.insert("end", piece, "emote" if is_emote else ())
        extra = int(t.index("end-1c").split(".")[0]) - MAX_LINES
        if extra > 0:
            t.delete("1.0", f"{extra + 1}.0")
        t.configure(state="disabled")
        if at_bottom:
            t.see("end")

    def _pump(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "status":
                    self.status.configure(text=data, fg="#3cc63c" if data == "connected" else "#adadb8")
                else:
                    for ln in data:
                        self.add(str(ln.get("user", "?"))[:25], str(ln.get("text", ""))[:300])
        except queue.Empty:
            pass
        self.root.after(150, self._pump)

    def run(self):
        self.root.mainloop()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only Twitch chat window for Salty Stadium")
    ap.add_argument("--port", type=int, default=8377, help="the stream's overlay port (default 8377)")
    a = ap.parse_args(argv)
    ChatWindow(f"http://127.0.0.1:{a.port}").run()


if __name__ == "__main__":
    main()
