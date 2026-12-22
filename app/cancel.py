"""
Cancelling work. The single worker thread runs each queued item inside scope(token);
anything it calls can then check() for a cancel request, and run() kills its
subprocess tree (yt-dlp, ffmpeg, claude) as soon as the token is set.
"""

import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

_local = threading.local()


class Cancelled(BaseException):
    """BaseException on purpose: the pipeline's `except Exception` fallbacks must not swallow it."""


@contextmanager
def scope(token):
    _local.token = token
    try:
        yield
    finally:
        _local.token = None


def check():
    token = getattr(_local, "token", None)
    if token is not None and token.is_set():
        raise Cancelled()


def sleep(seconds):
    token = getattr(_local, "token", None)
    if token is None:
        time.sleep(seconds)
    else:
        token.wait(seconds)
    check()


def map_threads(fn, items, workers):
    """Run fn over items in threads that share this thread's cancel token. Keeps the order."""
    token = getattr(_local, "token", None)

    def call(item):
        with scope(token):
            return fn(item)

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(call, items))


def _kill_tree(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        # yt-dlp and claude start child processes; killing only the parent leaves them running.
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def run(cmd, input=None, timeout=None, on_line=None, **kwargs):
    """Like subprocess.run(capture_output=True), but cancellable.

    on_line, when given, receives each stdout line as it arrives (stderr is merged into it).
    """
    check()
    token = getattr(_local, "token", None)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if on_line else subprocess.PIPE,
        **kwargs,
    )
    done, timed_out = threading.Event(), threading.Event()

    def watch():
        deadline = time.monotonic() + timeout if timeout else None
        while not done.wait(0.25):
            if deadline and time.monotonic() > deadline:
                timed_out.set()
            if timed_out.is_set() or (token is not None and token.is_set()):
                _kill_tree(proc)
                return

    threading.Thread(target=watch, daemon=True).start()
    try:
        if on_line:
            lines = []
            for line in proc.stdout:
                lines.append(line)
                on_line(line)
            proc.wait()
            out = err = "".join(lines)
        else:
            out, err = proc.communicate(input)
    finally:
        done.set()
        _kill_tree(proc)
    check()
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(cmd, timeout)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
