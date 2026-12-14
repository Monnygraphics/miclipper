"""
Speaker-aware reframing without an AI tracking model.

Works the way a human editor cuts a podcast or talk for vertical:
1. Split the clip into camera shots (ffmpeg scene-change detection).
2. In each shot, find faces with OpenCV's classic Haar detectors and group them into
   "people" by screen position.
3. Decide who is talking by measuring movement in each person's mouth area
   (pixel differences between frames). The talker's mouth moves; listeners' don't.
4. Lock the crop on the talker and hard-cut to the other person when the talk switches,
   holding each shot for at least ~2 s so it never flickers. No panning, no jitter.

Each result is a list of "pieces" (time ranges relative to the clip part) with a fixed
crop each, which render.py turns into ffmpeg crop filters.
"""

import os
import re

import numpy as np

from . import cancel

AN_FPS = 4          # analysis frames per second
AN_WIDTH = 480      # analysis frame width
DETECT_EVERY = 2    # run face detection on every Nth analysis frame
WINDOW = 1.0        # seconds per speaker decision window
MIN_HOLD = 2.0      # shortest allowed shot on one person

_cascades = None


def _load_cascades():
    global _cascades
    if _cascades is None:
        import cv2

        base = cv2.data.haarcascades
        _cascades = (
            cv2.CascadeClassifier(os.path.join(base, "haarcascade_frontalface_alt2.xml")),
            cv2.CascadeClassifier(os.path.join(base, "haarcascade_profileface.xml")),
        )
    return _cascades


def _read_frames(video, start, duration):
    """Low-res BGR frames at AN_FPS for [start, start+duration)."""
    proc = cancel.run(
        ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(duration), "-i", video,
         "-vf", f"fps={AN_FPS},scale={AN_WIDTH}:-2", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        timeout=900,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg frame read failed: {proc.stderr.decode(errors='replace')[-400:]}")
    return proc.stdout


def _scene_cuts(video, start, duration):
    """Shot-change times (seconds, relative to start)."""
    proc = cancel.run(
        ["ffmpeg", "-v", "info", "-ss", str(start), "-t", str(duration), "-i", video,
         "-vf", "scale=192:-2,select='gt(scene,0.32)',showinfo", "-an", "-f", "null", "-"],
        text=True, encoding="utf-8", errors="replace", timeout=900,
    )
    cuts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]
    return [c for c in cuts if 0.4 < c < duration - 0.4]


def _detect_faces(gray):
    import cv2

    frontal, profile = _load_cascades()
    h, w = gray.shape
    min_side = max(24, h // 14)
    kw = dict(scaleFactor=1.12, minNeighbors=5, minSize=(min_side, min_side))
    boxes = [tuple(b) for b in frontal.detectMultiScale(gray, **kw)]
    boxes += [tuple(b) for b in profile.detectMultiScale(gray, **kw)]
    flipped = cv2.flip(gray, 1)
    boxes += [(w - x - bw, y, bw, bh) for (x, y, bw, bh) in profile.detectMultiScale(flipped, **kw)]
    # drop near-duplicate boxes (same face found by two detectors)
    kept = []
    for b in sorted(boxes, key=lambda b: -b[2] * b[3]):
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        if all(abs(cx - (k[0] + k[2] / 2)) > k[2] * 0.5 or abs(cy - (k[1] + k[3] / 2)) > k[3] * 0.5 for k in kept):
            kept.append(b)
    return kept


def _people_in_shot(dets, frame_w, n_frames):
    """Group face boxes into people by horizontal position. Returns list of dicts."""
    tracks = []
    for fi, boxes in dets.items():
        for (x, y, bw, bh) in boxes:
            cx = (x + bw / 2) / frame_w
            best = min(tracks, key=lambda t: abs(t["cx"] - cx), default=None)
            if best is not None and abs(best["cx"] - cx) < 0.12:
                best["hits"].append((fi, (x, y, bw, bh)))
                best["cx"] = float(np.median([(b[0] + b[2] / 2) / frame_w for _, b in best["hits"]]))
            else:
                tracks.append({"cx": cx, "hits": [(fi, (x, y, bw, bh))]})
    detected_frames = max(1, len(dets))
    people = [t for t in tracks if len(t["hits"]) >= max(2, 0.3 * detected_frames)]
    for p in people:
        p["box"] = tuple(int(np.median([b[i] for _, b in p["hits"]])) for i in range(4))
    return people


def _mouth_activity(frames, person, frame_w, frame_h):
    """Per-frame movement in the lower part of this person's face box."""
    x, y, bw, bh = person["box"]
    mx0, mx1 = max(0, int(x + bw * 0.2)), min(frame_w, int(x + bw * 0.8))
    my0, my1 = max(0, int(y + bh * 0.6)), min(frame_h, int(y + bh * 1.05))
    if mx1 - mx0 < 4 or my1 - my0 < 4:
        return np.zeros(len(frames))
    act = np.zeros(len(frames))
    prev = None
    for i, f in enumerate(frames):
        roi = f[my0:my1, mx0:mx1].astype(np.int16)
        if prev is not None:
            act[i] = np.abs(roi - prev).mean()
        prev = roi
    return act


def _motion_center(frames, frame_w):
    """Where things move, as a fallback when no faces are found."""
    if len(frames) < 2:
        return 0.5
    acc = np.zeros(frame_w)
    for a, b in zip(frames[:-1], frames[1:]):
        acc += np.abs(b.astype(np.int16) - a.astype(np.int16)).sum(axis=0)
    if acc.sum() <= 0:
        return 0.5
    xs = np.arange(frame_w)
    return float((acc * xs).sum() / acc.sum() / frame_w)


def _smooth_runs(labels, window, min_hold):
    """Merge speaker runs shorter than min_hold into their neighbours."""
    runs = []
    for lab in labels:
        if runs and runs[-1][0] == lab:
            runs[-1][1] += 1
        else:
            runs.append([lab, 1])
    min_windows = max(1, int(round(min_hold / window)))
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i, (lab, n) in enumerate(runs):
            if n < min_windows:
                if i == 0:
                    runs[1][1] += n
                elif i == len(runs) - 1 or runs[i - 1][1] >= runs[i + 1][1]:
                    runs[i - 1][1] += n
                else:
                    runs[i + 1][1] += n
                del runs[i]
                changed = True
                break
        merged = []
        for lab, n in runs:
            if merged and merged[-1][0] == lab:
                merged[-1][1] += n
            else:
                merged.append([lab, n])
        runs = merged
    return runs


def analyze(video, start, duration, src_w, src_h, out_aspect, two_people="switch"):
    """
    Returns (pieces, summary). Each piece: {"start", "end", "mode": "crop"|"split", "x", "y", "zoom"}
    with x/y as the normalised centre of the subject in the source frame (split adds "x2", "y2").
    two_people: "switch" cuts between speakers, "split" stacks both on screen.
    """
    import cv2

    raw = _read_frames(video, start, duration)
    fh = int(round(src_h * AN_WIDTH / src_w / 2) * 2)
    frame_bytes = AN_WIDTH * fh * 3
    n = len(raw) // frame_bytes
    if n == 0:
        return [{"start": 0.0, "end": duration, "mode": "crop", "x": 0.5, "y": 0.5, "zoom": 1.0}], {"shots": 0}
    frames_bgr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, fh, AN_WIDTH, 3)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    # Use the larger dimension for the crop budget: how much of the frame a target-aspect crop keeps
    crop_w_norm = min(1.0, (src_h * out_aspect) / src_w)

    cuts = _scene_cuts(video, start, duration)
    bounds = [0.0] + cuts + [duration]
    pieces, speaker_cuts, faces_found = [], 0, 0

    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        f0, f1 = int(s0 * AN_FPS), max(int(s0 * AN_FPS) + 1, min(n, int(s1 * AN_FPS)))
        shot = grays[f0:f1]
        dets = {}
        for i in range(0, len(shot), DETECT_EVERY):
            dets[i] = _detect_faces(cv2.equalizeHist(shot[i]))
        people = _people_in_shot(dets, AN_WIDTH, len(shot))
        faces_found += len(people)

        def piece(a, b, p, zoom=None):
            x, y, bw, bh = p["box"]
            z = zoom if zoom is not None else 1.0  # punching in throws away resolution
            return {"start": round(a, 3), "end": round(b, 3), "mode": "crop",
                    "x": (x + bw / 2) / AN_WIDTH, "y": (y + bh / 2) / fh, "zoom": z}

        if not people:
            pieces.append({"start": round(s0, 3), "end": round(s1, 3), "mode": "crop",
                           "x": _motion_center(shot, AN_WIDTH), "y": 0.45, "zoom": 1.0})
            continue
        if len(people) == 1:
            pieces.append(piece(s0, s1, people[0]))
            continue

        people.sort(key=lambda p: -len(p["hits"]))
        people = people[:3]
        span = max(p["cx"] for p in people[:2]) - min(p["cx"] for p in people[:2])
        if span + 0.1 < crop_w_norm:
            # both fit in one vertical frame: centre between them
            cx = (people[0]["cx"] + people[1]["cx"]) / 2
            pieces.append({"start": round(s0, 3), "end": round(s1, 3), "mode": "crop",
                           "x": cx, "y": 0.45, "zoom": 1.0})
            continue
        if two_people == "split":
            a, b = sorted(people[:2], key=lambda p: p["cx"])
            pa, pb = piece(s0, s1, a, 1.0), piece(s0, s1, b, 1.0)
            pieces.append({**pa, "mode": "split", "x2": pb["x"], "y2": pb["y"]})
            continue

        acts = [_mouth_activity(shot, p, AN_WIDTH, fh) for p in people]
        acts = [a / (np.median(a[a > 0]) if (a > 0).any() else 1.0) for a in acts]
        win = max(1, int(WINDOW * AN_FPS))
        labels = []
        for w0 in range(0, len(shot), win):
            scores = [a[w0:w0 + win].mean() for a in acts]
            labels.append(int(np.argmax(scores)))
        runs = _smooth_runs(labels, WINDOW, MIN_HOLD)
        t = s0
        for k, (lab, nwin) in enumerate(runs):
            t_end = s1 if k == len(runs) - 1 else min(s1, t + nwin * WINDOW)
            pieces.append(piece(t, t_end, people[lab]))
            t = t_end
        speaker_cuts += max(0, len(runs) - 1)

    # merge neighbours that frame the same thing
    merged = []
    for p in pieces:
        if p["end"] - p["start"] <= 0.01:
            continue
        last = merged[-1] if merged else None
        if (last and last["mode"] == p["mode"] == "crop" and abs(last["x"] - p["x"]) < 0.04
                and abs(last.get("zoom", 1) - p.get("zoom", 1)) < 0.05):
            last["end"] = p["end"]
        else:
            merged.append(dict(p))
    if merged:
        merged[0]["start"], merged[-1]["end"] = 0.0, round(duration, 3)
    summary = {"shots": len(bounds) - 1, "speaker_cuts": speaker_cuts, "faces": faces_found,
               "split": any(p["mode"] == "split" for p in merged)}
    return merged, summary


def crop_box(src_w, src_h, out_aspect, x, y, zoom=1.0):
    """Pixel crop (w, h, left, top) of out_aspect centred on (x, y) normalised, clamped to frame."""
    if src_w / src_h > out_aspect:
        ch = src_h / zoom
        cw = ch * out_aspect
    else:
        cw = src_w / zoom
        ch = cw / out_aspect
    cw, ch = int(cw) // 2 * 2, int(ch) // 2 * 2
    left = int(round(x * src_w - cw / 2))
    # keep the face in the upper part of the frame (rule of thirds), not dead centre
    top = int(round(y * src_h - ch * 0.4))
    left = max(0, min(src_w - cw, left))
    top = max(0, min(src_h - ch, top))
    return cw, ch, left, top
