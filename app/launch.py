"""Starts MiClipper on this PC and opens it in its own window."""

import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import webbrowser

import uvicorn

PORT = int(os.environ.get("MICLIPPER_PORT", "8777"))
URL = f"http://localhost:{PORT}"
# Never go through a system proxy to reach ourselves.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def running():
    try:
        with _opener.open(f"http://127.0.0.1:{PORT}/api/health", timeout=2) as r:
            return "selector" in json.load(r)
    except (OSError, ValueError):
        return False


def _browser():
    """A Chrome or Edge executable, which can show a page as an app window."""
    for name in ("chrome", "msedge", "google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return found
    if os.name == "nt":
        import winreg

        for exe in ("chrome.exe", "msedge.exe"):
            for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                try:
                    path = winreg.QueryValue(hive, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}")
                except OSError:
                    continue
                if os.path.isfile(path):
                    return path
    mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    return mac if os.path.isfile(mac) else None


def open_window():
    if os.environ.get("MICLIPPER_NO_WINDOW"):
        return
    exe = _browser()
    if exe:
        subprocess.Popen([exe, f"--app={URL}"])
    else:
        webbrowser.open(URL)


def _open_when_ready():
    for _ in range(120):
        if running():
            return open_window()
        time.sleep(0.5)


if __name__ == "__main__":
    if running():
        open_window()
    else:
        print(f"MiClipper is running at {URL}\nKeep this window open while you use it. Close it to quit.\n")
        threading.Thread(target=_open_when_ready, daemon=True).start()
        uvicorn.run("app.server:app", host="127.0.0.1", port=PORT, log_level="warning")
