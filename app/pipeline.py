"""
MiClipper pipeline: source (video link or local file) -> rough transcript ->
LLM picks the moments (a clip can join up to three passages) -> each clip is
reframed onto the speaker, rendered as a clean master, then captioned.

Every stage writes its progress into <job_dir>/job.json so the web UI can poll it.
"""

import json
import os
import re
import shutil
import subprocess
import threading
import time
from urllib.parse import parse_qs, parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from . import cancel, llm, reframe

GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
# Groq's free tier allows 8k tokens a minute (prompt + output), so long transcripts go in chunks.
GROQ_MAX_OUT = 2500
# Longest transcript sent in one request; providers not listed use PICK_WINDOW_CHARS.
CHUNK_CHARS = {"groq": 12000}
GROQ_PIECE_SECS = 600
GROQ_TRIES = 4
PICK_WINDOW_CHARS = 60000  # transcript per picking call
PICKS_PER_CALL = 8         # more than this in one reply gets sloppy
PICK_THREADS = 3
TOP_UP_ROUNDS = 2
MASTER_PRESET = "fast"
FINAL_PRESET = "medium"

ASPECTS = {"9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350)}

# ASS colours are &HAABBGGRR
ACCENT = "&H004EF2C6"  # lime
WHITE = "&H00FFFFFF"
INK = "&H00141414"
BLACK = "&H00000000"

_state_lock = threading.Lock()


# ---------------------------------------------------------------- job state

def load_job(job_dir):
    with open(os.path.join(job_dir, "job.json"), encoding="utf-8") as f:
        return json.load(f)


def save_job(job_dir, job):
    tmp = os.path.join(job_dir, "job.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2, ensure_ascii=False)
    for attempt in range(20):
        try:
            os.replace(tmp, os.path.join(job_dir, "job.json"))
            return
        except PermissionError:  # Windows: the web server is reading job.json right now
            if attempt == 19:
                raise
            time.sleep(0.05)


def update_job(job_dir, **fields):
    with _state_lock:
        cancel.check()
        job = load_job(job_dir)
        job.update(fields)
        job["updated_at"] = time.time()
        save_job(job_dir, job)
        return job


def update_clip(job_dir, clip):
    with _state_lock:
        cancel.check()
        job = load_job(job_dir)
        job["clips"] = [clip if c["index"] == clip["index"] else c for c in job["clips"]]
        job["updated_at"] = time.time()
        save_job(job_dir, job)


def mark_cancelled(job_dir):
    """Record a cancel. A clip that was being re-rendered goes back to its last finished version."""
    with _state_lock:
        job = load_job(job_dir)
        first_run = job.get("status") in ("queued", "running")
        clips = []
        for c in job.get("clips", []):
            if c.get("status") in ("queued", "rendering"):
                if c.get("previous"):
                    # the clean master may already be half-way to the new edit, so rebuild it next time
                    c = dict(c["previous"], needs_rebuild=True)
                else:
                    c = dict(c, status="cancelled", stage=None)
            clips.append(c)
        job["clips"] = clips
        if first_run:
            job.update(status="cancelled", message="Cancelled.", progress=None)
        job["updated_at"] = time.time()
        save_job(job_dir, job)


# ---------------------------------------------------------------- helpers

def _run(cmd, timeout=None, on_line=None):
    result = cancel.run(
        cmd, timeout=timeout, on_line=on_line, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed: {result.stderr.strip()[-1500:]}")
    return result


def probe_duration(path):
    out = _run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ]).stdout.strip()
    return float(out)


def probe_size(path):
    out = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path,
    ]).stdout.strip()
    w, h = out.split()[0].split("x")[:2]
    return int(w), int(h)


def probe_video(path):
    """(is_interlaced, output frame rate). Keeps the source rate, capped at 30."""
    out = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=field_order,avg_frame_rate", "-of", "default=noprint_wrappers=1", path,
    ]).stdout
    info = dict(line.split("=", 1) for line in reversed(out.split()) if "=" in line)
    interlaced = info.get("field_order") in ("tt", "bb", "tb", "bt")
    try:
        num, den = info.get("avg_frame_rate", "30/1").split("/")
        fps = float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    if interlaced and fps >= 48:
        fps /= 2
    return interlaced, round(fps, 3) if 10 < fps <= 30 else 30


def slugify(text, limit=40):
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return s[:limit].rstrip("-") or "clip"


def clip_duration(clip):
    return round(sum(s["end"] - s["start"] for s in clip["segments"]), 2)


def _fmt_dur(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m" if h else f"{m}m {s}s"


# ---------------------------------------------------------------- stage 1: source

VIDEO_NAMES = ("mp4", "mkv", "webm", "mov", "m4v", "avi", "mts", "m2ts", "ts", "mpg", "mpeg", "wmv", "3gp")


def share_link(url):
    """(service, direct download address) for a Drive or Dropbox share link, else None."""
    u = urlsplit(url)
    host = (u.hostname or "").lower()
    if host in ("drive.google.com", "docs.google.com", "drive.usercontent.google.com"):
        if "/folders/" in u.path:
            raise RuntimeError("That is a Drive folder. Share the video file itself and paste its link.")
        found = re.search(r"/file/d/([\w-]{10,})", u.path)
        file_id = found.group(1) if found else parse_qs(u.query).get("id", [""])[0]
        if not re.fullmatch(r"[\w-]{10,}", file_id):
            raise RuntimeError("Could not read a file ID from that Drive link")
        return "Google Drive", f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    if host == "dropbox.com" or host.endswith(".dropbox.com"):
        query = [(k, v) for k, v in parse_qsl(u.query) if k not in ("dl", "raw")] + [("dl", "1")]
        return "Dropbox", urlunsplit((u.scheme, u.netloc, u.path, urlencode(query), ""))
    return None


def download_share(service, url, job_dir):
    """Downloads a publicly shared video file. Returns (path, title)."""
    import requests

    refused = (f"{service} did not send a video. Set the link to 'Anyone with the link can view', "
               "or download the file yourself and drop it in.")
    part = os.path.join(job_dir, "download.part")
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code not in (200, 206) or r.headers.get("content-type", "").startswith("text/html"):
            if "Quota exceeded" in next(r.iter_content(4096), b"").decode("utf-8", "replace"):
                raise RuntimeError(f"{service} has paused downloads of this file because it was downloaded "
                                   "too often. Try Retry later (it can take 24 hours), or download the file "
                                   "in your browser and drop it in.")
            raise RuntimeError(refused)
        if r.status_code == 200:
            have = 0  # the server started again from the beginning
        disposition = r.headers.get("content-disposition", "")
        found = re.search(r"filename\*=UTF-8''([^;]+)", disposition, re.I)
        name = unquote(found.group(1)) if found else ""
        if not name:
            found = re.search(r'filename="([^"]+)"', disposition)
            name = found.group(1) if found else f"{service} video.mp4"
        stem, ext = os.path.splitext(os.path.basename(name.replace("\\", "/")))
        ext = ext.lower().lstrip(".") or "mp4"
        if ext not in VIDEO_NAMES:
            raise RuntimeError(f"That {service} file is a .{ext}, not a video")
        path = os.path.join(job_dir, f"source.{ext}")
        left = int(r.headers.get("content-length") or 0)
        total, done, last = have + left if left else 0, have, 0.0
        free = shutil.disk_usage(job_dir).free
        if left and left + 2e9 > free:
            raise RuntimeError(f"Not enough disk space: the video is {total / 1e9:.1f} GB "
                               f"and this drive has {free / 1e9:.1f} GB free")
        with open(part, "ab" if have else "wb") as f:
            for piece in r.iter_content(1 << 20):
                cancel.check()
                f.write(piece)
                done += len(piece)
                if time.time() - last >= 1:
                    last = time.time()
                    share_done = done / total if total else None
                    note = f"{share_done:.0%} of {total / 1e9:.1f} GB" if total else f"{done / 1e6:.0f} MB"
                    update_job(job_dir, progress=share_done and round(share_done, 3),
                               message=f"Downloading from {service}… {note}")
        if total and done < total:
            raise RuntimeError("The download stopped early. Press Retry to carry on from where it stopped.")
        os.replace(part, path)
    return path, stem or f"{service} video"


def download_youtube(url, job_dir):
    """Downloads up to 4K mp4 with yt-dlp (YouTube and most other video sites). Returns (path, title)."""
    template = os.path.join(job_dir, "source.%(ext)s")
    title, last = ["Online video"], [0.0]

    def on_line(line):
        line = line.strip()
        if line.startswith("TITLE|"):
            title[0] = line[6:] or title[0]
        elif line.startswith("PROG|"):
            _, vcodec, pct = (line.split("|") + ["", ""])[:3]
            try:
                done = float(pct.strip().rstrip("%")) / 100
            except ValueError:
                return
            if time.time() - last[0] < 1 and done < 1:
                return
            last[0] = time.time()
            what = "audio" if vcodec == "none" else "video"
            update_job(job_dir, progress=round(done, 3),
                       message=f"Downloading {what}… {done:.0%}")

    _run([
        "yt-dlp", "--no-playlist", "--newline", "--progress", "--encoding", "utf-8",
        "--progress-template", "download:PROG|%(info.vcodec)s|%(progress._percent_str)s",
        # up to 4K: a vertical crop keeps a third of the width, so 1080p sources end up soft.
        # res: is the short side, so vertical videos are not cut down either.
        "-f", "bv*+ba[ext=m4a]/bv*+ba/b", "-S", "res:2160,br",
        "--merge-output-format", "mp4",
        "--print", "after_move:TITLE|%(title)s",
        "-o", template, "--", url,  # after "--" a link can never be read as an option
    ], on_line=on_line)
    names = [n for n in os.listdir(job_dir) if re.fullmatch(r"source\.(mp4|mkv|webm|mov|m4v)", n)]
    if not names:
        raise RuntimeError("yt-dlp finished but no source file was written")
    names.sort(key=lambda n: n != "source.mp4")
    return os.path.join(job_dir, names[0]), title[0]


# ---------------------------------------------------------------- stage 2: transcription

def _extract_audio(video, out_path, start=None, duration=None, mp3=False):
    cmd = ["ffmpeg", "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", video]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-vn", "-ar", "16000", "-ac", "1"]
    if mp3:
        cmd += ["-c:a", "libmp3lame", "-b:a", "64k"]
    cmd.append(out_path)
    _run(cmd)


def _groq_transcribe(audio_path, model, words=False):
    import requests

    data = {"model": model, "response_format": "verbose_json"}
    if words:
        data["timestamp_granularities[]"] = ["word", "segment"]
    why = ""
    for attempt in range(GROQ_TRIES):
        if attempt:
            cancel.sleep(wait)
        wait = 5 * (attempt + 1)
        try:
            with open(audio_path, "rb") as f:
                resp = requests.post(
                    GROQ_URL,
                    headers={"Authorization": f"Bearer {llm.get('groq')}"},
                    files={"file": (os.path.basename(audio_path), f)},
                    data=data,
                    timeout=(15, 90),  # a healthy answer takes seconds; a stalled one never comes
                )
        except requests.RequestException as e:
            why = f"Groq did not answer: {e}"
            continue
        if resp.status_code == 200:
            return resp.json()
        why = f"Groq error {resp.status_code}: {resp.text[:400]}"
        if resp.status_code == 429:
            wait = float(resp.headers.get("retry-after", 0) or 0) or 20
            if wait > 120:  # the hourly or daily allowance is used up, so waiting is pointless
                break
        elif resp.status_code < 500:
            break
    raise RuntimeError(why)


def _local_whisper(audio_path, model_size, words=False):
    import wave

    import numpy as np
    from faster_whisper import WhisperModel

    # Our own 16 kHz mono wav, read directly: faster-whisper's reader breaks with newer PyAV versions.
    with wave.open(audio_path) as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio, beam_size=5, vad_filter=True, word_timestamps=words)
    segs, wl = [], []
    for s in segments:
        cancel.check()
        segs.append({"start": s.start, "end": s.end, "text": s.text.strip()})
        if words and s.words:
            wl += [{"start": w.start, "end": w.end, "word": w.word.strip()} for w in s.words]
    return {"segments": segs, "words": wl}


def groq_available():
    return bool(llm.get("groq"))


def _groq_in_pieces(video, job_dir):
    """Groq rejects large files, so a long video is transcribed GROQ_PIECE_SECS at a time."""
    duration = probe_duration(video)
    starts = [i * GROQ_PIECE_SECS for i in range(int(duration // GROQ_PIECE_SECS) + 1)]
    starts = [s for s in starts if s == 0 or duration - s >= 1]
    audio = os.path.join(job_dir, "audio.mp3")
    segments = []
    for i, offset in enumerate(starts):
        if len(starts) > 1:
            update_job(job_dir, progress=round(i / len(starts), 3),
                       message=f"Transcribing {_fmt_dur(duration)} with Groq Whisper… part {i + 1} of {len(starts)}")
        try:
            _extract_audio(video, audio, start=offset, duration=GROQ_PIECE_SECS, mp3=True)
            data = _groq_transcribe(audio, "whisper-large-v3-turbo")
        finally:
            if os.path.exists(audio):
                os.remove(audio)
        segments += [dict(s, start=float(s["start"]) + offset, end=float(s["end"]) + offset)
                     for s in data.get("segments", [])]
    return segments


def transcribe_full(video, job_dir):
    """Rough whole-video transcript, only used to find moments."""
    if groq_available():
        data = {"segments": _groq_in_pieces(video, job_dir)}
        engine = "groq"
    else:
        audio = os.path.join(job_dir, "audio.wav")
        _extract_audio(video, audio)
        try:
            data = _local_whisper(audio, "tiny")
            engine = "local-tiny"
        finally:
            if os.path.exists(audio):
                os.remove(audio)
    segments = [
        {"start": round(float(s["start"]), 2), "end": round(float(s["end"]), 2), "text": s["text"].strip()}
        for s in data.get("segments", [])
        if s["text"].strip()
    ]
    with open(os.path.join(job_dir, "transcript.json"), "w", encoding="utf-8") as f:
        json.dump({"engine": engine, "segments": segments}, f, indent=2, ensure_ascii=False)
    return segments, engine


def transcribe_words(media, tmp_dir):
    """Accurate word timings for a whole (short) rendered clip. Groq first, this PC when Groq fails."""
    stem = os.path.join(tmp_dir, f"w_{int(time.time() * 1000)}")

    def heard(suffix, listen, **kwargs):
        audio = stem + suffix
        _extract_audio(media, audio, **kwargs)
        try:
            return listen(audio)
        finally:
            os.remove(audio)

    def locally():
        return heard(".wav", lambda audio: _local_whisper(audio, "base", words=True))

    if groq_available():
        try:
            data = heard(".mp3", lambda audio: _groq_transcribe(audio, "whisper-large-v3", words=True), mp3=True)
        except RuntimeError as groq_error:
            try:
                data = locally()
            except Exception:
                raise groq_error
    else:
        data = locally()
    return [
        {"start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3), "word": w["word"].strip()}
        for w in data.get("words", [])
        if w["word"].strip()
    ]


# ---------------------------------------------------------------- stage 3: picking moments

SELECT_PROMPT = """You are a senior short-form video editor (TikTok, Reels, YouTube Shorts).
Below is a timestamped transcript of a long video titled "{title}" ({duration} long).
Pick {max_clips} clips worth posting. Return fewer only when the transcript does not hold that many
complete ideas; mark weaker ones with an honest low score instead of leaving them out.
{focus}
CLIP RULES
- Total length of each clip: {min_len}-{max_len} seconds. This is a hard requirement.
- A clip is 1 to 3 PARTS of the transcript joined together. Use more than one part only when
  passages from different places belong to one idea: setup + payoff, question + answer,
  story + lesson, claim + proof. Cut out the tangents between them. The joined result must
  sound like one natural thought, with no dangling references.
- Parts play in the order you list them. Chronological is the default; put a later line first
  only when it is a stronger hook (a teaser), and say so in "reason".
- Each part starts at the beginning of a sentence and ends after a complete sentence.
- The first 3 seconds must hook: a question, bold claim, surprising number, or tension.
- It must have a payoff: an insight, punchline, turn or clear takeaway. Never trail off.
- Clips must not overlap each other, and should be spread across the video.

SCORING (0-100 each): hook (stops the scroll), flow (holds attention to the end),
value (insight, emotion or entertainment), trend (fits what performs on short-form now).
"score" is how likely it is to do well when posted.

Return ONLY a JSON array, best first, no prose, no code fences. Each item:
{{"parts": [{{"start": <seconds>, "end": <seconds>}}],
  "title": "<on-screen hook title, max 8 words>",
  "hook": "<the opening line viewers hear first>",
  "reason": "<one sentence on why it will land>",
  "scores": {{"hook": <0-100>, "flow": <0-100>, "value": <0-100>, "trend": <0-100>}},
  "score": <0-100>,
  "caption": "<post description, 1-2 sentences, no hashtags>",
  "hashtags": ["#tag", "#tag", "#tag"]}}

TRANSCRIPT:
{transcript}
"""


def _parse_picks(text):
    """The picks in a model reply. A reply that was cut off keeps every pick that arrived whole."""
    start = text.find("[")
    if start == -1:
        raise RuntimeError(f"Model did not return a JSON array: {text[:300]}")
    decoder, picks, pos = json.JSONDecoder(strict=False), [], start + 1
    while (pos := text.find("{", pos)) != -1:
        try:
            item, pos = decoder.raw_decode(text, pos)
        except ValueError:
            break
        picks.append(item)
    if not picks:
        raise RuntimeError(f"Model returned no readable picks: {text[start:start + 300]}")
    return picks


def _number(value):
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _overlaps(a, b):
    return a["start"] < b["end"] and a["end"] > b["start"]


def _snap_part(s, e, segments, duration):
    starts = [seg["start"] for seg in segments if seg["start"] <= s + 1.5] or [s]
    ends = [seg["end"] for seg in segments if seg["end"] >= e - 1.5] or [e]
    return {"start": round(max(0.0, max(starts) - 0.25), 2), "end": round(min(duration, min(ends) + 0.4), 2)}


def _fit_length(parts, segments, duration, min_len, max_len, taken):
    """Stretch or trim the last part on sentence boundaries so the clip lands in [min_len, max_len]."""
    total = lambda: sum(p["end"] - p["start"] for p in parts)
    last = parts[-1]
    if total() < min_len:
        for seg in segments:
            if seg["end"] <= last["end"]:
                continue
            nxt = dict(last, end=round(min(duration, seg["end"] + 0.4), 2))
            if any(_overlaps(nxt, t) for t in taken) or any(_overlaps(nxt, p) for p in parts[:-1]):
                break
            last["end"] = nxt["end"]
            if total() >= min_len:
                break
    while total() > max_len and parts:
        last = parts[-1]
        over = total() - max_len
        cut_to = last["end"] - over
        ends = [seg["end"] for seg in segments if last["start"] + 3 < seg["end"] <= cut_to]
        if ends:
            last["end"] = round(max(ends) + 0.3, 2)
            if total() > max_len:
                last["end"] = round(cut_to, 2)
        elif len(parts) > 1:
            parts.pop()
        else:
            last["end"] = round(last["start"] + max_len, 2)
    return parts


def _hook_words(clip):
    return set(re.findall(r"[^\W\d_]+", str(clip.get("hook", "")).lower()))


def _clean_picks(picks, segments, duration, min_len, max_len, kept=()):
    """Snap to sentences, enforce clip length, drop overlaps and repeated hooks. Adds to `kept`."""
    clean = list(kept)
    taken = [part for c in clean for part in c["segments"]]
    for p in picks:
        raw_parts = p.get("parts") or ([{"start": p["start"], "end": p["end"]}] if "start" in p else [])
        parts = []
        for rp in raw_parts[:3]:
            try:
                s, e = float(rp["start"]), float(rp["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if e - s < 2:
                continue
            part = _snap_part(s, e, segments, duration)
            if any(_overlaps(part, q) for q in parts):
                continue
            parts.append(part)
        if not parts or any(_overlaps(q, t) for q in parts for t in taken):
            continue
        parts = _fit_length(parts, segments, duration, min_len, max_len, taken)
        total = sum(q["end"] - q["start"] for q in parts)
        if total < min_len * 0.75:
            continue
        words = _hook_words(p)
        if words and any(len(words & w) / len(words | w) > 0.5 for w in map(_hook_words, clean)):
            continue
        scores = p.get("scores") if isinstance(p.get("scores"), dict) else {}
        clamp = lambda v: int(max(0, min(100, _number(v))))
        tags = p.get("hashtags") if isinstance(p.get("hashtags"), list) else []
        clean.append({
            "segments": parts,
            "title": str(p.get("title", "")).strip() or "Untitled clip",
            "hook": str(p.get("hook", "")).strip(),
            "reason": str(p.get("reason", "")).strip(),
            "score": clamp(p.get("score", 0)),
            "scores": {k: clamp(scores.get(k, 0)) for k in ("hook", "flow", "value", "trend")},
            "caption": str(p.get("caption", "")).strip(),
            "hashtags": [("#" + str(t).lstrip("#")).replace(" ", "") for t in tags][:8],
        })
        taken += parts
    return clean


def _transcript_lines(segments):
    return [f"[{s['start']:.0f}-{s['end']:.0f}] {s['text']}" for s in segments]


def _windows(lines, max_chars, at_least=1):
    """Split transcript lines into even, consecutive windows of at most about max_chars."""
    total = sum(len(x) + 1 for x in lines)
    count = min(len(lines), max(at_least, -(-total // max_chars)))
    windows, used = [[] for _ in range(count)], 0
    for line in lines:
        windows[min(count - 1, used * count // total)].append(line)
        used += len(line) + 1
    return [w for w in windows if w]


def _free_segments(segments, clips, min_len):
    """Transcript still unused by any clip, in stretches long enough to hold another one."""
    taken = [part for c in clips for part in c["segments"]]
    free, run = [], []
    for seg in segments + [None]:
        if seg and not any(_overlaps(seg, t) for t in taken):
            run.append(seg)
            continue
        if run and run[-1]["end"] - run[0]["start"] >= min_len:
            free += run
        run = []
    return free


def select_moments(segments, title, duration, opts, on_progress=lambda text: None):
    """Read the transcript in windows, then top up from unused stretches until max_clips is reached."""
    wanted, min_len, max_len = opts["max_clips"], opts["min_len"], opts["max_len"]
    focus = opts.get("focus", "").strip()
    choice = llm.picker()
    names = [n for n in llm.ORDER if llm.ready(n)] if choice == "auto" else [choice]
    if not names:
        raise RuntimeError("Nothing can pick clips yet. Press 'Keys and plans' and add one.")
    engines, errors = set(), []

    def ask(name, lines, n, used_hooks):
        extra = f"\nUSER FOCUS: only pick moments about: {focus}\n" if focus else ""
        if used_hooks:
            extra += "\nALREADY USED, do not repeat these ideas:\n" + "\n".join(f"- {h}" for h in used_hooks) + "\n"
        prompt = SELECT_PROMPT.format(title=title, duration=_fmt_dur(duration), max_clips=n, focus=extra,
                                      min_len=min_len, max_len=max_len, transcript="\n".join(lines))
        for attempt in range(2):  # free models sometimes answer without usable JSON
            try:
                text = llm.ask_cli(name, prompt) if name in llm.CLIS else llm.chat(
                    name, prompt, GROQ_MAX_OUT if name == "groq" else 16000 if name == "anthropic" else 8000)
                return [x for x in _parse_picks(text) if isinstance(x, dict)]
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as e:
                if attempt:
                    errors.append(f"{llm.label(name)}: {str(e)[:250]}")
        return None

    def ask_all(segs, n, used_hooks):
        lines = _transcript_lines(segs)
        for name in list(names):
            windows = _windows(lines, CHUNK_CHARS.get(name, PICK_WINDOW_CHARS), at_least=-(-n // PICKS_PER_CALL))
            each = max(2, -(-n * 14 // (10 * len(windows))))  # ask for 40% spare: some overlap or run short
            if name == "groq":
                each = min(5, each)
            # The first window shows whether this picker answers at all before the rest are sent.
            replies = [ask(name, windows[0], each, used_hooks)]
            if replies[0] is None and len(names) > 1:
                names.remove(name)
                continue
            if name == "groq":
                for window in windows[1:]:
                    cancel.sleep(20)  # stay under the per-minute token cap
                    replies.append(ask(name, window, each, used_hooks))
            else:
                replies += cancel.map_threads(lambda w: ask(name, w, each, used_hooks), windows[1:], PICK_THREADS)
            picks = [p for r in replies if r for p in r]
            if picks:
                engines.add(name if name in llm.CLIS else f"{name} {llm.model_for(name)}")
                return sorted(picks, key=lambda p: -_number(p.get("score")))
        return []

    clips, pool = [], segments
    for round_no in range(1 + TOP_UP_ROUNDS):
        missing = wanted - len(clips)
        if missing <= 0 or not pool:
            break
        if round_no:
            on_progress(f"{len(clips)} moments found, looking for {missing} more…")
        before = len(clips)
        clips = _clean_picks(ask_all(pool, missing, [c["hook"] for c in clips]),
                             segments, duration, min_len, max_len, kept=clips)
        if len(clips) == before:
            break
        pool = _free_segments(segments, clips, min_len)
    if not clips:
        raise RuntimeError("No usable clips were picked. " + " | ".join(errors[-2:]))
    clips.sort(key=lambda c: -c["score"])
    return clips[:wanted], " + ".join(sorted(engines))


# ---------------------------------------------------------------- captions

CAPTION_STYLES = {
    # name: (words per screen, uppercase, font, size factor, primary, outline, border style, highlight colour, outline width factor)
    "pop":   dict(chunk=3, upper=True, font="Arial Black", size=0.045, primary=WHITE, outline=BLACK, border=1, active=ACCENT, ow=12),
    "boxed": dict(chunk=3, upper=False, font="Arial", size=0.040, primary=WHITE, outline=INK, border=3, active=ACCENT, ow=6),
    "punch": dict(chunk=1, upper=True, font="Arial Black", size=0.060, primary=WHITE, outline=BLACK, border=1, active=None, ow=10),
    "clean": dict(chunk=6, upper=False, font="Arial", size=0.034, primary=WHITE, outline=BLACK, border=1, active=None, ow=16),
}


def _ass_time(t):
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text):
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


CAPTION_POSITIONS = {"low": (2, 0.2), "middle": (5, 0.0), "high": (8, 0.24)}


def write_ass(words, out_path, width, height, style="pop", hook_title=None, captions=True, position="low"):
    st = CAPTION_STYLES.get(style, CAPTION_STYLES["pop"])
    size = int(height * st["size"]) if height >= width else int(width * st["size"] * 0.9)
    align, margin_frac = CAPTION_POSITIONS.get(position, CAPTION_POSITIONS["low"])
    margin_v = int(height * margin_frac)
    hook_size = int(size * 1.05)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{st['font']},{size},{st['primary']},{st['primary']},{st['outline']},&H80000000,1,0,0,0,100,100,0,0,{st['border']},{max(2, size // st['ow'])},{0 if st['border'] == 3 else 2},{align},70,70,{margin_v},1
Style: Hook,Arial Black,{hook_size},{INK},{INK},{ACCENT},&H00000000,1,0,0,0,100,100,0,0,3,{max(6, hook_size // 4)},0,8,80,80,{int(height * 0.1)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    if hook_title:
        events.append(f"Dialogue: 1,{_ass_time(0)},{_ass_time(3.5)},Hook,,0,0,0,,{_ass_escape(hook_title)}")
    if captions:
        chunk = st["chunk"]
        groups = [words[i:i + chunk] for i in range(0, len(words), chunk)]
        for gi, group in enumerate(groups):
            nxt = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else group[-1]["end"] + 0.3
            group_end = min(nxt, group[-1]["end"] + 0.6)
            for wi, w in enumerate(group):
                start = w["start"]
                end = group[wi + 1]["start"] if wi + 1 < len(group) else group_end
                if end <= start:
                    end = start + 0.05
                parts = []
                for wj, other in enumerate(group):
                    txt = _ass_escape(other["word"].upper() if st["upper"] else other["word"])
                    if wj == wi and st["active"]:
                        parts.append(r"{\c" + st["active"] + r"&\fscx108\fscy108}" + txt
                                     + r"{\c" + st["primary"] + r"&\fscx100\fscy100}")
                    else:
                        parts.append(txt)
                events.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Cap,,0,0,0,,{' '.join(parts)}")
                if not st["active"] and chunk > 1:
                    # static styles: one event per group is enough
                    events[-1] = f"Dialogue: 0,{_ass_time(group[0]['start'])},{_ass_time(group_end)},Cap,,0,0,0,,{' '.join(parts)}"
                    break
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events) + "\n")


def _srt_time(t):
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(words, out_path, max_words=7, max_secs=2.8):
    lines, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w["end"] - cur[0]["start"] > max_secs):
            lines.append(cur)
            cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    out = []
    for i, ln in enumerate(lines, 1):
        out += [str(i), f"{_srt_time(ln[0]['start'])} --> {_srt_time(ln[-1]['end'])}", " ".join(w["word"] for w in ln), ""]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


# ---------------------------------------------------------------- stage 4: rendering

def _filter_path(path):
    return os.path.abspath(path).replace("\\", "/").replace(":", "\\:")


def _output_size(opts, src_w, src_h):
    if opts["layout"] == "original":
        return src_w - src_w % 2, src_h - src_h % 2
    return ASPECTS.get(opts.get("aspect", "9:16"), ASPECTS["9:16"])


def plan_framing(video, clip, opts, src_w, src_h, out_w, out_h):
    """Decide the crop for every moment of every part. Returns list (per part) of pieces."""
    frame = clip.get("frame") or {"mode": "auto"}
    mode = frame.get("mode", "auto")
    layout = opts["layout"]
    out_aspect = out_w / out_h
    plans, summary = [], {"shots": 0, "speaker_cuts": 0, "faces": 0, "split": False}
    for seg in clip["segments"]:
        dur = round(seg["end"] - seg["start"], 3)
        if layout == "original":
            plans.append([{"start": 0.0, "end": dur, "mode": "original"}])
        elif mode == "fit" or (mode == "auto" and layout == "fit"):
            plans.append([{"start": 0.0, "end": dur, "mode": "fit"}])
        elif mode == "manual" and frame.get("keys"):
            # keys: [[source seconds, x], ...] - each position holds until the next one
            keys = sorted((float(t), float(x)) for t, x in frame["keys"])
            marks = [seg["start"]] + [t for t, _ in keys if seg["start"] < t < seg["end"]] + [seg["end"]]
            pieces = []
            for a, b in zip(marks[:-1], marks[1:]):
                x = next((x for t, x in reversed(keys) if t <= a + 0.001), keys[0][1])
                pieces.append({"start": round(a - seg["start"], 3), "end": round(min(dur, b - seg["start"]), 3),
                               "mode": "crop", "x": x, "y": 0.45, "zoom": 1.0})
            plans.append(pieces)
        elif mode == "manual":
            plans.append([{"start": 0.0, "end": dur, "mode": "crop", "x": float(frame.get("x", 0.5)),
                           "y": 0.45, "zoom": float(frame.get("zoom", 1.0))}])
        elif mode == "auto" and layout == "center":
            plans.append([{"start": 0.0, "end": dur, "mode": "crop", "x": 0.5, "y": 0.45, "zoom": 1.0}])
        else:  # smart speaker framing ("auto" on a smart job, or forced "split")
            two = "split" if mode == "split" else opts.get("two_people", "switch")
            pieces, s = reframe.analyze(video, seg["start"], dur, src_w, src_h, out_aspect, two)
            plans.append(pieces)
            for k in ("shots", "speaker_cuts", "faces"):
                summary[k] += s.get(k, 0)
            summary["split"] = summary["split"] or s.get("split", False)
    return plans, summary


def _piece_filter(p, src_w, src_h, out_w, out_h, inp, out, interlaced=False, fps=30):
    """ffmpeg filter text turning one trimmed piece [inp] into [out] at out_w x out_h."""
    deint = "bwdif=mode=send_frame," if interlaced else ""
    trim = f"[{inp}]{deint}trim=start={p['start']}:end={p['end']},setpts=PTS-STARTPTS,fps={fps}"
    if p["mode"] == "original":
        return f"{trim},scale={out_w}:{out_h}:flags=lanczos,setsar=1[{out}]"
    if p["mode"] == "fit":
        return (f"{trim},split=2[{out}b][{out}f];"
                f"[{out}b]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h},"
                f"gblur=sigma=24,eq=brightness=-0.08[{out}bg];"
                f"[{out}f]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[{out}fg];"
                f"[{out}bg][{out}fg]overlay=(W-w)/2:(H-h)/2,setsar=1[{out}]")
    if p["mode"] == "split":
        half_h = out_h // 2 // 2 * 2
        cw1, ch1, l1, t1 = reframe.crop_box(src_w, src_h, out_w / half_h, p["x"], p["y"])
        cw2, ch2, l2, t2 = reframe.crop_box(src_w, src_h, out_w / half_h, p["x2"], p["y2"])
        return (f"{trim},split=2[{out}a][{out}b];"
                f"[{out}a]crop={cw1}:{ch1}:{l1}:{t1},scale={out_w}:{half_h}:flags=lanczos[{out}a2];"
                f"[{out}b]crop={cw2}:{ch2}:{l2}:{t2},scale={out_w}:{out_h - half_h}:flags=lanczos[{out}b2];"
                f"[{out}a2][{out}b2]vstack,setsar=1[{out}]")
    cw, ch, left, top = reframe.crop_box(src_w, src_h, out_w / out_h, p["x"], p["y"], p.get("zoom", 1.0))
    if p.get("path"):
        left = reframe.pan_expression(p["path"], src_w, src_h, out_w / out_h, p["y"], p.get("zoom", 1.0))
    # a light sharpen offsets the softness of enlarging a vertical slice of a landscape frame
    return (f"{trim},crop={cw}:{ch}:{left}:{top},scale={out_w}:{out_h}:flags=lanczos,"
            f"unsharp=5:5:0.45:5:5:0.0,setsar=1[{out}]")


def render_master(video, clip, plans, opts, src_w, src_h, out_w, out_h, out_path):
    """Cut every part, frame every piece, join them, polish audio. No captions."""
    interlaced, fps = probe_video(video)
    cmd = ["ffmpeg", "-y"]
    for seg in clip["segments"]:
        cmd += ["-ss", str(seg["start"]), "-t", str(round(seg["end"] - seg["start"], 3)), "-i", video]
    chains, vlabels, alabels = [], [], []
    for k, (seg, pieces) in enumerate(zip(clip["segments"], plans)):
        dur = round(seg["end"] - seg["start"], 3)
        names = [f"s{k}_{j}" for j in range(len(pieces))]
        chains.append(f"[{k}:v]split={len(pieces)}" + "".join(f"[{n}]" for n in names) if len(pieces) > 1
                      else f"[{k}:v]null[{names[0]}]")
        for j, p in enumerate(pieces):
            chains.append(_piece_filter(p, src_w, src_h, out_w, out_h, names[j], f"v{k}_{j}", interlaced, fps))
            vlabels.append(f"[v{k}_{j}]")
        fade_out = max(0.0, dur - 0.05)
        chains.append(f"[{k}:a]asetpts=PTS-STARTPTS,aresample=48000,"
                      f"afade=t=in:d=0.03,afade=t=out:st={fade_out}:d=0.05[a{k}]")
        alabels.append(f"[a{k}]")
    chains.append("".join(vlabels) + f"concat=n={len(vlabels)}:v=1:a=0[vout]")
    audio_chain = "".join(alabels) + f"concat=n={len(alabels)}:v=0:a=1"
    if opts.get("enhance_audio", True):
        audio_chain += ",highpass=f=70,afftdn=nf=-25,loudnorm=I=-14:TP=-1.5:LRA=11"
    chains.append(audio_chain + "[aout]")
    cmd += ["-filter_complex", ";".join(chains), "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", MASTER_PRESET, "-crf", "14", "-maxrate", "40M", "-bufsize", "80M", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", out_path + ".part.mp4"]
    try:
        _run(cmd, timeout=3600)
        os.replace(out_path + ".part.mp4", out_path)
    finally:
        if os.path.exists(out_path + ".part.mp4"):
            os.remove(out_path + ".part.mp4")


def burn_captions(master, words, out_path, width, height, style, hook_title, captions, position="low"):
    if not captions and not hook_title:
        shutil.copyfile(master, out_path)
        return
    ass = out_path[:-4] + ".ass"
    write_ass(words, ass, width, height, style=style, hook_title=hook_title, captions=captions, position=position)
    try:
        _run(["ffmpeg", "-y", "-i", master, "-vf", f"subtitles=filename='{_filter_path(ass)}'",
              "-c:v", "libx264", "-preset", FINAL_PRESET, "-crf", "18", "-maxrate", "20M", "-bufsize", "40M", "-pix_fmt", "yuv420p",
              "-c:a", "copy", "-movflags", "+faststart", out_path + ".part.mp4"], timeout=3600)
        os.replace(out_path + ".part.mp4", out_path)
    finally:
        for temp in (ass, out_path + ".part.mp4"):
            if os.path.exists(temp):
                os.remove(temp)


def _clip_paths(job_dir, clip):
    base = os.path.join(job_dir, clip["file"][:-4])
    return {
        "final": base + ".mp4", "clean": base + "_clean.mp4", "thumb": base + ".jpg",
        "srt": base + ".srt", "words": base + ".words.json",
    }


def render_one(job_dir, index, video=None, changes=None):
    """Render (or re-render) one clip. changes may hold segments / frame / caption settings."""
    job = load_job(job_dir)
    opts = dict(job["options"])
    # layout names from the first version
    opts["layout"] = {"vertical": "fit", "fill": "center"}.get(opts["layout"], opts["layout"])
    if video is None:
        video = os.path.join(job_dir, job["source_file"]) if job["source"]["type"] == "url" else job["source"]["path"]
    clip = next(c for c in job["clips"] if c["index"] == index)
    if "segments" not in clip:  # jobs made before multi-part clips
        clip["segments"] = [{"start": clip["start"], "end": clip["end"]}]
    changes = changes or {}
    rebuild_master = bool(changes.get("segments") is not None or changes.get("frame") is not None or changes.get("force")
                          or clip.get("needs_rebuild"))
    if changes.get("segments") is not None:
        dur = job.get("duration") or probe_duration(video)
        clip["segments"] = [
            {"start": round(max(0.0, float(s["start"])), 2), "end": round(min(dur, float(s["end"])), 2)}
            for s in changes["segments"] if float(s["end"]) - float(s["start"]) >= 1
        ]
    for key in ("frame", "caption_style", "captions", "hook_overlay", "caption_pos"):
        if changes.get(key) is not None:
            clip[key] = changes[key]
    clip.setdefault("caption_pos", "low")
    clip.setdefault("caption_style", opts.get("caption_style", "pop"))
    clip.setdefault("captions", opts.get("captions", True))
    clip.setdefault("hook_overlay", opts.get("hook_overlay", False))
    clip.setdefault("frame", {"mode": "auto"})
    clip.update(status="rendering", error=None)
    update_clip(job_dir, clip)

    paths = _clip_paths(job_dir, clip)
    os.makedirs(os.path.dirname(paths["final"]), exist_ok=True)
    try:
        src_w, src_h = probe_size(video)
        out_w, out_h = _output_size(opts, src_w, src_h)
        new_master = rebuild_master or not os.path.isfile(paths["clean"])
        if new_master:
            clip["stage"] = "framing"
            update_clip(job_dir, clip)
            plans, summary = plan_framing(video, clip, opts, src_w, src_h, out_w, out_h)
            clip.update(framing=summary, stage="cutting")
            update_clip(job_dir, clip)
            render_master(video, clip, plans, opts, src_w, src_h, out_w, out_h, paths["clean"])
        if new_master or not os.path.isfile(paths["words"]):  # missing when an earlier try stopped here
            clip["stage"] = "captions"
            update_clip(job_dir, clip)
            words = transcribe_words(paths["clean"], job_dir)
            with open(paths["words"], "w", encoding="utf-8") as f:
                json.dump(words, f, ensure_ascii=False)
            write_srt(words, paths["srt"])
        else:
            with open(paths["words"], encoding="utf-8") as f:
                words = json.load(f)
        burn_captions(paths["clean"], words, paths["final"], out_w, out_h,
                      clip["caption_style"], clip["title"] if clip["hook_overlay"] else None, clip["captions"],
                      clip["caption_pos"])
        dur = probe_duration(paths["final"])
        _run(["ffmpeg", "-y", "-ss", str(min(1.0, dur / 2)), "-i", paths["final"], "-frames:v", "1",
              "-vf", "scale=360:-2", "-q:v", "4", paths["thumb"]])
        rel = lambda p: os.path.relpath(p, job_dir).replace("\\", "/")
        clip.pop("previous", None)
        clip.pop("needs_rebuild", None)
        clip.update(
            status="ready", stage=None, duration=round(dur, 2), version=int(time.time()),
            thumb=rel(paths["thumb"]), clean=rel(paths["clean"]), srt=rel(paths["srt"]), words=rel(paths["words"]),
            transcript=" ".join(w["word"] for w in words),
        )
    except Exception as e:
        clip.pop("previous", None)
        clip.update(status="error", stage=None, error=str(e)[-600:])
    update_clip(job_dir, clip)
    return clip


# ---------------------------------------------------------------- orchestration

def run_job(job_dir):
    job = update_job(job_dir, status="running", started_at=time.time(), message="Starting…", progress=None)
    opts = job["options"]
    try:
        # A retry reuses the downloaded source and transcript from the earlier attempt.
        if job["source"]["type"] == "url":
            existing = job.get("source_file") and os.path.join(job_dir, job["source_file"])
            if existing and os.path.isfile(existing):
                video, title = existing, job["title"]
            else:
                update_job(job_dir, status="running", stage="download", progress=None,
                           message="Downloading video…")
                link = share_link(job["source"]["url"])
                video, title = (download_share(*link, job_dir) if link
                                else download_youtube(job["source"]["url"], job_dir))
        else:
            video, title = job["source"]["path"], job["source"].get("name", "Uploaded video")
        duration = probe_duration(video)
        update_job(job_dir, status="running", title=title, duration=duration, source_file=os.path.basename(video))

        transcript_path = os.path.join(job_dir, "transcript.json")
        if os.path.isfile(transcript_path):
            with open(transcript_path, encoding="utf-8") as f:
                saved = json.load(f)
            segments, engine = saved["segments"], saved["engine"]
        else:
            engine_note = "Groq Whisper" if groq_available() else "local Whisper (slow on CPU)"
            update_job(job_dir, stage="transcribe", progress=None, message=f"Transcribing {_fmt_dur(duration)} with {engine_note}…")
            segments, engine = transcribe_full(video, job_dir)
        if not segments:
            raise RuntimeError("No speech found in this video")

        update_job(job_dir, stage="select", progress=None, transcript_engine=engine,
                   message="Reading the transcript and picking moments…")
        picks, sel_engine = select_moments(segments, title, duration, opts,
                                           on_progress=lambda text: update_job(job_dir, message=text))
        clips = []
        for i, p in enumerate(picks, 1):
            p.update({"index": i, "file": f"clips/clip_{i:02d}_{slugify(p['title'])}.mp4", "status": "queued",
                      "start": p["segments"][0]["start"], "end": p["segments"][-1]["end"]})
            clips.append(p)
        update_job(job_dir, stage="render", progress=None, clips=clips, selection_engine=sel_engine,
                   message=f"Framing and rendering {len(clips)} clips…")

        for n, c in enumerate(clips, 1):
            update_job(job_dir, message=f"Rendering clip {n} of {len(clips)}…", progress=round((n - 1) / len(clips), 3))
            render_one(job_dir, c["index"], video=video)

        ready = sum(c["status"] == "ready" for c in load_job(job_dir)["clips"])
        if not ready:
            raise RuntimeError("Every clip failed to render. Open a clip to see why.")
        message = f"{ready} clips ready"
        if ready < len(clips):
            message += f", {len(clips) - ready} failed"
        if len(clips) < opts["max_clips"]:
            message += (f". You asked for {opts['max_clips']}; that is all this video holds at "
                        f"{opts['min_len']}–{opts['max_len']}s. Shorter clips give more.")
        update_job(job_dir, status="done", stage="done", progress=None, message=message)
    except Exception as e:
        update_job(job_dir, status="error", message=str(e))
