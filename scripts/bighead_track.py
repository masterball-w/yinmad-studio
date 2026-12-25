#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""True big-head replacement: paste a cutout head onto faces in existing footage, following head motion.

This is the "贴图性大头剪辑" used by 海绵宝宝小风儿/蛮王儿: the target character's head is composited
over the head of a real person/character in the source video and follows them (not random floating stickers).

Usage (single frame preview, no video written):
  python bighead_track.py --video src.mp4 --head face.jpg --frame 120 --out-frame preview.jpg
Usage (video):
  python bighead_track.py --video src.mp4 --head face.jpg --out bighead.mp4 \
      [--start 0 --end 20] [--all-faces] [--max-faces 1] [--scale 1.75] [--offset-y -0.05] \
      [--detect-every 2] [--smooth 0.55] [--hold 8] [--follow-angle]

--head can be a photo (largest face auto-cropped into an oval sticker with white/black outline) or a PNG with alpha.
The script keeps a track per face with nearest-neighbour matching, EMA smoothing and velocity extrapolation
for short detector misses. For production use, run a proper video face tracker / ComfyUI face-swap workflow.
"""
from __future__ import annotations
import argparse, os, subprocess, sys
from pathlib import Path
import cv2
import numpy as np


def _cascade(name="haarcascade_frontalface_default.xml"):
    return cv2.CascadeClassifier(cv2.data.haarcascades + name)


def prepare_head(path, out_png=None):
    """Return RGBA head image. Photo -> detect largest face, oval crop, white+black sticker border."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit("cannot read head image: " + str(path))
    if img.shape[2] == 4:
        return img
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _cascade().detectMultiScale(gray, 1.08, 4, minSize=(26, 26))
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        cx, cy = x + fw / 2.0, y + fh / 2.0
        side = max(fw, fh) * 1.75
    else:
        cx, cy, side = w / 2.0, h / 2.0, min(w, h) * 0.85
    half = side / 2.0
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
    crop = img[y0:y1, x0:x1]
    crop = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_LANCZOS4)
    mask = np.zeros((300, 300), np.uint8)
    cv2.ellipse(mask, (150, 150), (142, 146), 0, 0, 360, 255, -1)
    rgba = np.dstack([crop, mask])
    # sticker border on transparent canvas
    margin = 22
    canvas = np.zeros((300 + 2 * margin, 300 + 2 * margin, 4), np.uint8)
    cv2.ellipse(canvas, (canvas.shape[1] // 2, canvas.shape[0] // 2),
                (158, 164), 0, 0, 360, (20, 20, 20, 255), -1)
    cv2.ellipse(canvas, (canvas.shape[1] // 2, canvas.shape[0] // 2),
                (151, 157), 0, 0, 360, (250, 250, 250, 255), -1)
    inner = canvas[margin:margin + 300, margin:margin + 300]
    a = (rgba[:, :, 3:4].astype(np.float32) / 255.0)
    inner[:] = (rgba.astype(np.float32) * a + inner.astype(np.float32) * (1 - a)).astype(np.uint8)
    canvas[margin:margin + 300, margin:margin + 300, 3] = np.maximum(inner[:, :, 3], rgba[:, :, 3])
    if out_png:
        cv2.imwrite(str(out_png), canvas)
    return canvas


def paste_head(frame, head_rgba, cx, cy, box_w, box_h, scale=1.75, offset_y=-0.05, angle=0.0):
    side = int(max(box_w, box_h) * scale)
    if side < 12:
        return
    him = cv2.resize(head_rgba, (side, side), interpolation=cv2.INTER_AREA)
    if abs(angle) > 1.0:
        h, w = him.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        him = cv2.warpAffine(him, M, (nw, nh), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    x0 = int(cx - him.shape[1] / 2.0)
    y0 = int(cy + offset_y * box_h - him.shape[0] / 2.0)
    H, W = frame.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(him.shape[1], W - x0), min(him.shape[0], H - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    dst = frame[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1].astype(np.float32)
    src = him[sy0:sy1, sx0:sx1].astype(np.float32)
    a = src[:, :, 3:4] / 255.0
    frame[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] = (src[:, :, :3] * a + dst * (1 - a)).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--head", required=True, help="photo of the big-head character or RGBA PNG")
    ap.add_argument("--out", help="output video (required unless --frame is given)")
    ap.add_argument("--frame", type=int, default=-1, help="single-frame preview index (0-based); no video written")
    ap.add_argument("--out-frame", default="", help="preview jpg/png path for --frame")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=-1.0)
    ap.add_argument("--all-faces", action="store_true", help="replace every detected face (default largest/matched tracks)")
    ap.add_argument("--max-faces", type=int, default=2)
    ap.add_argument("--scale", type=float, default=1.75)
    ap.add_argument("--offset-y", type=float, default=-0.05)
    ap.add_argument("--detect-every", type=int, default=2)
    ap.add_argument("--smooth", type=float, default=0.55, help="EMA alpha for box smoothing (0..1, higher = snappier)")
    ap.add_argument("--hold", type=int, default=8, help="frames to hold/extrapolate a track when detector misses")
    ap.add_argument("--follow-angle", action="store_true", help="estimate roll angle from eye positions (frontal faces)")
    ap.add_argument("--head-out", default="", help="optional save prepared head sticker PNG")
    a = ap.parse_args()

    head = prepare_head(a.head, a.head_out or None)
    casc = _cascade()
    eyes_casc = _cascade("haarcascade_eye.xml") if a.follow_angle else None
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit("cannot open video: " + a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if a.frame >= 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("cannot read frame")
        faces = casc.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.08, 4, minSize=(30, 30))
        faces = sorted(faces, key=lambda b: -b[2] * b[3])
        for (x, y, fw, fh) in (faces if a.all_faces else faces[:a.max_faces]):
            angle = 0.0
            if a.follow_angle:
                roi = cv2.cvtColor(frame[y:y + fh, x:x + fw], cv2.COLOR_BGR2GRAY)
                ey = eyes_casc.detectMultiScale(roi, 1.05, 4, minSize=(int(fw * 0.12), int(fh * 0.12)))
                if len(ey) >= 2:
                    ey = sorted(ey, key=lambda e: e[0])[:2]
                    ex1, ey1 = ey[0][0] + ey[0][2] / 2, ey[0][1] + ey[0][3] / 2
                    ex2, ey2 = ey[1][0] + ey[1][2] / 2, ey[1][1] + ey[1][3] / 2
                    angle = float(np.degrees(np.arctan2(ey2 - ey1, ex2 - ex1)))
            paste_head(frame, head, x + fw / 2.0, y + fh / 2.0, fw, fh, a.scale, a.offset_y, angle)
        out_frame = a.out_frame or (str(Path(a.out).with_suffix(".frame.jpg")) if a.out else "preview.jpg")
        cv2.imwrite(out_frame, frame)
        print("wrote preview", out_frame, "faces:", len(faces))
        return

    if not a.out:
        raise SystemExit("--out required (or use --frame for preview)")
    start_f = max(0, int(a.start * fps)); end_f = total if a.end < 0 else min(total, int(a.end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    dur = max(0.05, (end_f - start_f) / fps)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-framerate", str(fps), "-i", "-", "-ss", str(a.start), "-t", str(dur), "-i", a.video,
           "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", a.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    tracks = []  # list of dict(cx,cy,w,h,vx,vy,missed)
    fi = start_f
    while fi < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if (fi - start_f) % max(1, a.detect_every) == 0:
            dets = casc.detectMultiScale(gray, 1.08, 4, minSize=(30, 30))
            dets = [tuple(map(float, d)) for d in sorted(dets, key=lambda b: -b[2] * b[3])]
            if not a.all_faces:
                dets = dets[:a.max_faces]
            used = set()
            for tr in tracks:
                tr["_matched"] = False
                best, bd = -1, 1e9
                for i, (x, y, w, h) in enumerate(dets):
                    if i in used:
                        continue
                    d = (x + w / 2 - tr["cx"]) ** 2 + (y + h / 2 - tr["cy"]) ** 2
                    if d < bd:
                        bd, best = d, i
                if best >= 0 and bd < (max(tr["w"], tr["h"]) * 1.2) ** 2:
                    x, y, w, h = dets[best]; used.add(best)
                    nx, ny = x + w / 2, y + h / 2
                    al = a.smooth
                    tr["vx"], tr["vy"] = nx - tr["cx"], ny - tr["cy"]
                    tr["cx"] = tr["cx"] + (nx - tr["cx"]) * al
                    tr["cy"] = tr["cy"] + (ny - tr["cy"]) * al
                    tr["w"] += (w - tr["w"]) * al; tr["h"] += (h - tr["h"]) * al
                    tr["missed"] = 0; tr["_matched"] = True
            for i, (x, y, w, h) in enumerate(dets):
                if i not in used and len(tracks) < (8 if a.all_faces else max(1, a.max_faces)):
                    tracks.append({"cx": x + w / 2, "cy": y + h / 2, "w": w, "h": h, "vx": 0, "vy": 0,
                                   "missed": 0, "_matched": True})
            for tr in tracks:
                if not tr.get("_matched", True):
                    tr["missed"] += 1
        else:
            for tr in tracks:
                tr["missed"] += 1
                if tr["missed"] > 0:
                    tr["cx"] += tr["vx"] * 0.5; tr["cy"] += tr["vy"] * 0.5
        tracks = [tr for tr in tracks if tr.get("missed", 0) <= a.hold]
        for tr in tracks:
            paste_head(frame, head, tr["cx"], tr["cy"], tr["w"], tr["h"], a.scale, a.offset_y, 0.0)
        proc.stdin.write(frame.tobytes())
        fi += 1
    proc.stdin.close()
    proc.wait()
    print("wrote", a.out, "frames", fi - start_f)


if __name__ == "__main__":
    main()
