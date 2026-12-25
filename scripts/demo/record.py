"""Record a live terminal session of the Tweeter CLI as an asciicast (v2) file.

The real `tweeter` command runs in a pseudo-terminal; keystrokes are typed with human-like delays
and all output is captured with its real timing. Silent pauses longer than --idle-limit seconds are
shortened (like `asciinema rec --idle-time-limit`); streaming output and download progress are kept as is.

    python scripts/demo/record.py demo.cast --site http://localhost:8000/
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
import time

import pexpect

PROMPT = "$ "
CHAT_PROMPT = re.compile(r"you › ")


class Recorder:
    def __init__(self, path: str, cols: int, rows: int, idle_limit: float):
        self.f = open(path, "w", encoding="utf-8")
        self.cols, self.rows, self.idle_limit = cols, rows, idle_limit
        self.t = 0.0
        self.last = time.monotonic()
        header = {"version": 2, "width": cols, "height": rows, "timestamp": int(time.time()),
                  "env": {"SHELL": "/bin/bash", "TERM": "xterm-256color"}, "title": "Tweeter CLI demo"}
        self.f.write(json.dumps(header) + "\n")

    def out(self, data: str) -> None:
        now = time.monotonic()
        self.t += min(now - self.last, self.idle_limit)
        self.last = now
        self.f.write(json.dumps([round(self.t, 4), "o", data]) + "\n")
        self.f.flush()
        sys.stdout.write(data)
        sys.stdout.flush()

    def pause(self, seconds: float) -> None:
        time.sleep(seconds)

    def close(self) -> None:
        self.f.close()


def pump(rec: Recorder, child: pexpect.spawn, until: re.Pattern | None, timeout: float = 600) -> None:
    """Copy the child's output into the recording until `until` appears (or the child exits)."""
    buf = ""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            data = child.read_nonblocking(4096, timeout=0.05)
        except pexpect.TIMEOUT:
            continue
        except pexpect.EOF:
            return
        rec.out(data)
        buf = (buf + data)[-400:]
        if until is not None and until.search(re.sub(r"\x1b\[[0-9;]*m", "", buf)):
            return
    raise TimeoutError(f"Timed out waiting for {until.pattern if until else 'exit'}")


def type_text(rec: Recorder, child: pexpect.spawn | None, text: str, enter: bool = True) -> None:
    for ch in text:
        time.sleep(random.uniform(0.035, 0.11) if ch != " " else random.uniform(0.06, 0.16))
        if child is None:
            rec.out(ch)
        else:
            child.send(ch)
            try:
                rec.out(child.read_nonblocking(64, timeout=0.2))
            except pexpect.TIMEOUT:
                pass
    time.sleep(0.4)
    if enter:
        if child is None:
            rec.out("\r\n")
        else:
            child.send("\r")


def shell(rec: Recorder, command: str, env: dict[str, str], cols: int, rows: int, chat: list[str] | None = None) -> None:
    rec.out(f"\x1b[1;35m{PROMPT}\x1b[0m")
    rec.pause(0.6)
    type_text(rec, None, command)
    if command.startswith("export "):
        key, _, value = command[len("export "):].partition("=")
        env[key] = value.strip('"')
        return
    if command == "clear":
        rec.out("\x1b[2J\x1b[H")
        return
    child = pexpect.spawn("/bin/bash", ["-c", command], env=env, encoding="utf-8", dimensions=(rows, cols), timeout=600)
    if chat is None:
        pump(rec, child, None)
    else:
        for message in chat:
            pump(rec, child, CHAT_PROMPT)
            rec.pause(1.0)
            type_text(rec, child, message)
        pump(rec, child, None)
    child.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--site", required=True)
    ap.add_argument("--cols", type=int, default=100)
    ap.add_argument("--rows", type=int, default=30)
    ap.add_argument("--idle-limit", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    random.seed(args.seed)

    home = tempfile.mkdtemp(prefix="tweeter-demo-")  # empty cache, so the download is shown
    env = {**os.environ, "TWEETER_HOME": home, "FORCE_COLOR": "1", "COLUMNS": str(args.cols), "LINES": str(args.rows),
           "PYTHONWARNINGS": "ignore", "TOKENIZERS_PARALLELISM": "false"}
    env.pop("TWEETER_SITE", None)
    rec = Recorder(args.output, args.cols, args.rows, args.idle_limit)
    shell(rec, f"export TWEETER_SITE={args.site}", env, args.cols, args.rows)
    shell(rec, "tweeter models", env, args.cols, args.rows)
    rec.pause(1.5)
    shell(rec, "tweeter", env, args.cols, args.rows, chat=[
        "hi! who are you?",
        "write a tweet about #coffee",
        "another one",
        "/tweet #football",
        "what do you think about AI?",
        "/exit",
    ])
    rec.pause(1.0)
    shell(rec, 'tweeter generate --topic "#music" -n 2', env, args.cols, args.rows)
    rec.out(f"\x1b[1;35m{PROMPT}\x1b[0m")
    rec.pause(2.0)
    rec.out("")
    rec.close()


if __name__ == "__main__":
    main()
