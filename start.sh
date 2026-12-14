#!/bin/sh
# macOS and Linux. Needs python 3.10+ and ffmpeg (brew install ffmpeg / sudo apt install ffmpeg).
cd "$(dirname "$0")" || exit 1
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || { echo "Install ffmpeg first."; exit 1; }
if [ ! -f .venv/ready ]; then
  python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt && touch .venv/ready || exit 1
fi
PATH="$PWD/.venv/bin:$PATH" exec .venv/bin/python -m app.launch
