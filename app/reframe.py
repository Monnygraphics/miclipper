"""
Speaker-aware reframing without an AI tracking model.

Works the way a human editor cuts a podcast or talk for vertical:
1. Split the clip into camera shots (ffmpeg scene-change detection).
2. In each shot, find faces with OpenCV's classic Haar detectors and group them into
   "people" by screen position.
3. Decide who is talking: the mouth moves more than the rest of the face, and it moves
   when the sound does. Someone dancing, nodding or listening fails one of the two.
4. Lock the crop on the talker and hard-cut to the other person when the talk switches,
   holding each shot for at least ~2 s so it never flickers.
5. If one person walks out of the locked crop, glide to where they stand and lock again.

Each result is a list of "pieces" (time ranges relative to the clip part) with a fixed
crop each, which render.py turns into ffmpeg crop filters.
"""

import os
import re

import numpy as np

from . import cancel

AN_FPS = 8          # analysis frames per second
AN_WIDTH = 640      # analysis frame width
DETECT_EVERY = 4    # run face detection on every Nth analysis frame
WINDOW = 1.0        # seconds per speaker decision window
MIN_HOLD = 2.0      # shortest allowed shot on one person
DRIFT = 0.22        # how far (in crop widths) a person may move before the crop follows
NEW_SHOT = 0.6      # how different two sampled frames must look to be separate shots (same shot stays under 0.55)
MOVE_COST = 3.0     # how badly placed the face must be before the crop follows
SWITCH_COST = 3.0   # how much evidence a cut to the other person needs
GLIDE = 0.7         # seconds the crop takes to follow

_cascades = None
_eye_cascades = None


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


def _add_missed_cuts(cuts, grays):
    """Adds cuts between two dark or similar-toned shots, which ffmpeg's brightness-based score misses."""
    import cv2

    small = [cv2.resize(g, (32, 18), interpolation=cv2.INTER_AREA).astype(float).ravel() for g in grays]
    small = [v - v.mean() for v in small]
    change = [1 - float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6) if a.any() and b.any() else 0.0
              for a, b in zip(small, small[1:])]
    cuts = list(cuts)
    for i, c in enumerate(change):
        t = (i + 1) / AN_FPS
        last_of_run = i + 1 == len(change) or change[i + 1] < NEW_SHOT  # a quick dissolve ends on its last step
        if c >= NEW_SHOT and last_of_run and 0.4 < t < len(grays) / AN_FPS - 0.4 and all(abs(t - k) > 0.4 for k in cuts):
            cuts.append(t)
    return sorted(cuts)


def _detect_faces(gray):
    import cv2

    frontal, profile = _load_cascades()
    h, w = gray.shape
    min_side = max(22, h // 16)
    kw = dict(scaleFactor=1.1, minNeighbors=3, minSize=(min_side, min_side))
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


def _people_in_shot(dets, frame_w):
    """Follow face boxes from frame to frame into people. Returns list of dicts."""
    tracks = []
    for fi, boxes in sorted(dets.items()):
        free = list(tracks)
        for box in boxes:
            x, y, bw, bh = box
            near = [t for t in free if abs(t["last"][0] + t["last"][2] / 2 - x - bw / 2) < max(bw, t["last"][2]) * 0.9
                    and abs(t["last"][1] + t["last"][3] / 2 - y - bh / 2) < max(bh, t["last"][3]) * 0.9
                    and 0.5 < bw / t["last"][2] < 2]
            track = min(near, key=lambda t: abs(t["last"][0] - x), default=None)
            if track:
                free.remove(track)
            else:
                track = {"hits": {}}
                tracks.append(track)
            track["hits"][fi] = track["last"] = box
    tracks.sort(key=lambda t: -len(t["hits"]))
    # The same face lost and found again (a turned head, a walk): two tracks that never share a frame.
    people = []
    for t in tracks:
        size = np.median([b[2] for b in t["hits"].values()])
        host = next((p for p in people if not p["hits"].keys() & t["hits"].keys()
                     and 0.6 < size / np.median([b[2] for b in p["hits"].values()]) < 1.7
                     and _reachable(p["hits"], t["hits"], frame_w)), None)
        if host:
            host["hits"].update(t["hits"])
        else:
            people.append(t)
    people = [p for p in people if len(p["hits"]) >= max(2, 0.25 * len(dets))]
    for p in people:
        p["box"] = tuple(int(np.median([b[i] for b in p["hits"].values()])) for i in range(4))
        p["cx"] = (p["box"][0] + p["box"][2] / 2) / frame_w
    return people


def _load_eye_cascades():
    global _eye_cascades
    if _eye_cascades is None:
        import cv2

        _eye_cascades = [cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name))
                         for name in ("haarcascade_eye.xml", "haarcascade_eye_tree_eyeglasses.xml")]
    return _eye_cascades


def _eyes_seen(person, shot):
    """Share of this person's sightings where an eye shows in the upper face."""
    import cv2

    seen = 0
    for i, (x, y, bw, bh) in person["hits"].items():
        upper = cv2.resize(shot[i][y:y + max(1, int(bh * 0.6)), x:x + bw], (160, 96))
        seen += any(len(c.detectMultiScale(upper, 1.1, 3, minSize=(22, 22))) for c in _load_eye_cascades())
    return seen / len(person["hits"])


def _drop_false_faces(people, shot):
    """A lamp or a wall can pass for a face. Beside someone whose eyes clearly show, a "face" that never shows one goes.
    With nobody clear to compare against (all in profile, sunglasses) everyone stays."""
    if len(people) < 2:
        return people
    eyes = [_eyes_seen(p, shot) for p in people]
    return [p for p, e in zip(people, eyes) if e > 0] if max(eyes) >= 0.5 else people


def _reachable(a, b, frame_w):
    """Could one person have moved between the closest sightings of tracks a and b?"""
    i, j = min(((i, j) for i in a for j in b), key=lambda ij: abs(ij[0] - ij[1]))
    seconds = abs(i - j) / AN_FPS
    return abs(a[i][0] - b[j][0]) / frame_w < 0.06 + 0.12 * min(seconds, 2)


def _boxes_over_time(person, n):
    """This person's box on every frame of the shot (steps between sightings are interpolated)."""
    at = sorted(person["hits"])
    return np.stack([np.interp(range(n), at, [person["hits"][i][k] for i in at]) for k in range(4)], axis=1)


def _speaking(frames, person, sound):
    """Per-frame evidence that this person is the one talking."""
    h, w = frames[0].shape
    boxes = _boxes_over_time(person, len(frames))
    mouth, brow, body = np.zeros((3, len(frames)))
    for i in range(1, len(frames)):
        x, y, bw, bh = boxes[i]
        x0, x1 = max(0, int(x + bw * 0.2)), min(w, int(x + bw * 0.8))
        for out, top, bottom in ((mouth, 0.62, 1.02), (brow, 0.1, 0.5)):
            y0, y1 = max(0, int(y + bh * top)), min(h, int(y + bh * bottom))
            if x1 - x0 > 3 and y1 - y0 > 3:
                out[i] = np.abs(frames[i][y0:y1, x0:x1].astype(np.int16) - frames[i - 1][y0:y1, x0:x1]).mean()
        # a speaker holding a microphone hides the mouth but still talks with the hands
        y0, y1 = int(min(h, y + bh * 1.1)), int(min(h, y + bh * 4))
        x0, x1 = int(max(0, x - bw)), int(min(w, x + bw * 2))
        if y1 - y0 > 3:
            body[i] = np.abs(frames[i][y0:y1, x0:x1].astype(np.int16) - frames[i - 1][y0:y1, x0:x1]).mean()
    talk = np.clip(mouth - 0.7 * brow, 0, None) / (np.median(mouth) + 1.0) + 0.04 * body
    match = 0.0
    if len(frames) >= AN_FPS and talk.std() > 0 and sound.std() > 0:
        smooth = lambda a: np.convolve(a, np.ones(3) / 3, "same")
        match = max(0.0, float(np.corrcoef(smooth(talk), smooth(sound))[0, 1]))
    return talk * (0.5 + 2 * match)


def _who_talks(scores):
    """Best speaker per window (Viterbi): a switch needs steady evidence, not one lively second."""
    share = (scores + 0.02) / (scores + 0.02).sum(axis=1, keepdims=True)
    gain = np.log(share) + 0.5 * np.log(share.mean(axis=0))
    best, back = gain[0], []
    for g in gain[1:]:
        move = best[:, None] - SWITCH_COST * (1 - np.eye(len(best)))
        back.append(move.argmax(axis=0))
        best = move.max(axis=0) + g
    path = [int(best.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    return path[::-1]


def _loudness(video, start, duration):
    """Sound level per analysis frame (zeros when there is no audio)."""
    rate = 8000
    proc = cancel.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(duration), "-i", video, "-vn",
                       "-af", "highpass=f=150,lowpass=f=3500", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"], timeout=300)
    wave = np.frombuffer(proc.stdout[: len(proc.stdout) // 2 * 2], dtype=np.int16).astype(np.float32)
    step = rate // AN_FPS
    level = np.zeros(int(duration * AN_FPS) + 2)
    for i in range(min(len(level), len(wave) // step)):
        level[i] = np.log1p(np.sqrt(np.mean(wave[i * step:(i + 1) * step] ** 2)))
    return level


def _follow(person, n, crop_w):
    """[(seconds, x)] holds for one person: the fewest moves that keep the whole face inside the crop."""
    boxes = _boxes_over_time(person, n)
    xs = (boxes[:, 0] + boxes[:, 2] / 2) / AN_WIDTH
    face = float(np.median(boxes[:, 2])) / AN_WIDTH / crop_w
    free = min(DRIFT, max(0.04, 0.42 - face / 2))  # a close-up has less room to move than a wide shot
    spots = np.linspace(crop_w / 2, 1 - crop_w / 2, 61) if crop_w < 1 else np.array([0.5])
    aim = np.clip(xs, spots[0], spots[-1])
    off = np.abs(aim[:, None] - spots) / crop_w
    cost = off * 0.1 + np.clip(off - free, 0, None) * 6
    best, back = cost[0], []
    for row in cost[1:]:
        move = int(best.argmin())
        jump = best[move] + MOVE_COST < best
        back.append(np.where(jump, move, np.arange(len(spots))))
        best = np.where(jump, best[move] + MOVE_COST, best) + row
    path = [int(best.argmin())]
    for step in reversed(back):
        path.append(int(step[path[-1]]))
    path.reverse()
    return [(i / AN_FPS, float(spots[k])) for i, k in enumerate(path) if i == 0 or k != path[i - 1]]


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

    raw, cuts, sound = cancel.map_threads(lambda read: read(video, start, duration),
                                          (_read_frames, _scene_cuts, _loudness), 3)
    fh = int(round(src_h * AN_WIDTH / src_w / 2) * 2)
    frame_bytes = AN_WIDTH * fh * 3
    n = len(raw) // frame_bytes
    if n == 0:
        return [{"start": 0.0, "end": duration, "mode": "crop", "x": 0.5, "y": 0.5, "zoom": 1.0}], {"shots": 0}
    frames_bgr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, fh, AN_WIDTH, 3)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    # Use the larger dimension for the crop budget: how much of the frame a target-aspect crop keeps
    crop_w_norm = min(1.0, (src_h * out_aspect) / src_w)

    bounds = [0.0] + _add_missed_cuts(cuts, grays) + [duration]
    pieces, speaker_cuts, faces_found = [], 0, 0

    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        f0, f1 = int(s0 * AN_FPS), max(int(s0 * AN_FPS) + 1, min(n, int(s1 * AN_FPS)))
        shot = grays[f0:f1]
        dets = {}
        for i in range(0, len(shot), DETECT_EVERY):
            dets[i] = _detect_faces(cv2.equalizeHist(shot[i]))
        people = _drop_false_faces(_people_in_shot(dets, AN_WIDTH), shot)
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
            holds = _follow(people[0], len(shot), crop_w_norm)
            single = dict(piece(s0, s1, people[0]), x=holds[0][1])
            if len(holds) > 1:
                single["path"] = [(round(t, 3), x) for t, x in holds]
            pieces.append(single)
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

        acts = [_speaking(shot, p, sound[f0:f1]) for p in people]
        win = max(1, int(WINDOW * AN_FPS))
        labels = _who_talks(np.array([[a[w0:w0 + win].mean() for a in acts] for w0 in range(0, len(shot), win)]))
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
        if (last and last["mode"] == p["mode"] == "crop" and not last.get("path") and not p.get("path") and abs(last["x"] - p["x"]) < 0.04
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


def pan_expression(path, src_w, src_h, out_aspect, y, zoom=1.0):
    """ffmpeg crop x expression: hold each position, glide (eased) to the next one."""
    lefts = [(t, crop_box(src_w, src_h, out_aspect, x, y, zoom)[2]) for t, x in path]
    expr = str(lefts[0][1])
    for (_, a), (t, b) in zip(lefts[:-1], lefts[1:]):
        u = f"clip((t-{max(0, t - GLIDE / 2):.3f})/{GLIDE},0,1)"
        expr += f"+({b - a})*{u}*{u}*(3-2*{u})"
    return f"'{expr}'"
