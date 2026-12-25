# -*- coding: utf-8 -*-
"""mv_studio.py -- procedural stage-MV renderer extracted from the 八千里路明月照 MV.

Turns a declarative plan.json (timeline + scene kinds + props/heads/clips + fx + timed lyrics)
into a 1280x720/30fps MV: procedural night/stage/curtain/tv backdrops, generated vector props,
RGBA head stickers, framed live-clip cards, karaoke lyric overlay, global vignette/scanline/grain,
shake/flash/strobe/fade fx, optional audio mux.  Custom scenes can be added with a python hook.

CLI:
  python mv_studio.py --plan plan.json --stills 1.0,6.5 --outdir stills
  python mv_studio.py --plan plan.json --out mv_silent.mp4 [--start 0 --end 20] [--width 1280 --height 720 --fps 30]
  python mv_studio.py --plan plan.json --out mv.mp4 --audio mix.wav [--audio-filter "apad,volume=-1.0dB"]
  python mv_studio.py --list-assets

Python:
  import mv_studio as mv
  mv.configure(1280, 720, 30); rt = mv.prepare(plan_dict)
  frame = mv.render_frame(t, rt)             # uint8 (OUT_H, OUT_W, 3) RGB; mv.render_frame_full for 1280x720
  # or register custom kind:
  mv.register_scene('my_kind', fn)           # fn(t, lt, sc, ctx) -> frame
"""
from __future__ import annotations
import argparse, importlib.util, json, math, os, subprocess, sys, time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ------------------------------------------------------------------ canvas globals
W, H, FPS = 1280, 720, 30
OUT_W, OUT_H = 1280, 720
BEAT = 0.47
PALS = {
    'cold':   ((6, 9, 25), (20, 30, 62), (30, 46, 92), (14, 22, 48), (150, 180, 225)),
    'silver': ((8, 12, 30), (30, 44, 80), (42, 62, 108), (18, 28, 56), (180, 206, 240)),
    'gold':   ((26, 12, 12), (88, 38, 24), (112, 52, 30), (48, 22, 18), (255, 210, 140)),
    'neon':   ((16, 8, 30), (46, 18, 68), (74, 36, 108), (28, 14, 50), (192, 150, 255)),
    'dusk':   ((16, 10, 30), (86, 38, 42), (80, 44, 56), (32, 20, 34), (255, 190, 150)),
    'red':    ((24, 4, 8), (92, 14, 20), (60, 10, 14), (30, 6, 8), (255, 190, 150)),
    'green':  ((4, 14, 10), (16, 54, 38), (22, 70, 48), (10, 30, 22), (180, 240, 200)),
}
GLOWS = {
    'warm': (255, 200, 120), 'gold': (255, 205, 90), 'purple': (190, 120, 255),
    'red': (255, 90, 70), 'cyan': (120, 220, 255), 'white': (235, 240, 255),
}
FONT_CANDIDATES = [
    'C:/Windows/Fonts/simkai.ttf', 'C:/Windows/Fonts/msyhbd.ttc', 'C:/Windows/Fonts/msyh.ttc',
    'C:/Windows/Fonts/simsun.ttc', '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', '/System/Library/Fonts/PingFang.ttc',
]

A = {}                     # runtime assets: moon, glow_*, clouds, sprites, heads, clips, lines
_SKY, _MTN, _STARS, _CLOUDS = {}, {}, {}, {}
_Caches = {'snow': {}, 'embers': {}, 'sparkles': {}, 'sub': {}, 'title': {}, 'font': {}, 'glow': {}}
_KINDS = {}
_GLOW_NAMES = list(GLOWS.keys()) + ['gold']


def configure(width=1280, height=720, fps=30):
    """Set canvas size / fps and clear layout-dependent caches."""
    global W, H, FPS
    W, H, FPS = int(width), int(height), int(fps)
    _SKY.clear(); _MTN.clear(); _STARS.clear(); _CLOUDS.clear()
    for k in ('sub', 'title', 'font', 'glow'):
        _Caches[k].clear()
    if 'vignette' in A:
        A.pop('vignette', None); A.pop('scan', None)


# ------------------------------------------------------------------ PIL / sprite helpers
def _pil_rgba(size, drawer, ss=2):
    w, h = size
    im = Image.new('RGBA', (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    drawer(d, w * ss, h * ss, ss)
    im = im.resize((w, h), Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


def _grad_circle(d, cx, cy, r, c_in, c_out, ss, steps=18):
    for i in range(steps, 0, -1):
        f = i / steps
        rr = r * f
        col = tuple(int(c_in[k] * (1 - f) + c_out[k] * f) for k in range(3))
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=col + (255,))


def make_moon(size=420):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = (size - 1) / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 2.0)
    r = 0.42
    disc = np.clip((r - dist) / 0.012 + 0.5, 0, 1)
    halo = np.exp(-((np.maximum(dist - r, 0)) / 0.16) ** 2) * 0.38 * (1 - disc)
    halo2 = np.exp(-((np.maximum(dist - r, 0)) / 0.42) ** 2) * 0.18 * (1 - disc)
    alpha = np.clip(disc + halo + halo2, 0, 1)
    core = np.array([255, 241, 205], np.float32) / 255.0
    glow = np.array([255, 196, 118], np.float32) / 255.0
    rgb = core[None, None, :] * disc[..., None] + glow[None, None, :] * (1 - disc[..., None])
    cr = np.zeros_like(dist)
    for (ox, oy, rr, s) in [(-0.12, -0.10, 0.085, 0.10), (0.10, 0.06, 0.06, 0.08),
                            (-0.02, 0.16, 0.05, 0.07), (0.16, -0.16, 0.04, 0.06)]:
        dd = np.sqrt((xx - (cx + ox * size)) ** 2 + (yy - (cy + oy * size)) ** 2) / (size / 2.0)
        cr += np.clip((rr - dd) / 0.014, 0, 1) * s
    rgb = np.clip(rgb - cr[..., None] * disc[..., None], 0, 1)
    return np.dstack([rgb, alpha]).astype(np.float32)


def make_radial_glow(size=256, color=(255, 205, 120), power=2.2, strength=1.0):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size / 2.0)
    a = np.clip(1 - d, 0, 1) ** power * strength
    rgb = np.array(color, np.float32)[None, None, :] / 255.0 * np.ones((size, size, 3), np.float32)
    return np.dstack([rgb, a]).astype(np.float32)


def make_mountains(tint_far, tint_near, seed=7, w=None, h=None):
    w = int(w or W); h = int(h or round(430 * H / 720))
    rng = np.random.default_rng(seed)
    out = {}
    for layer, tint, base, amp in [(0, tint_far, 0.36, 0.22), (1, tint_near, 0.50, 0.26)]:
        xs = np.linspace(0, 1, 220)
        ys = base + amp * (0.55 * np.sin(xs * math.pi * 2.2 + 0.7 + layer)
                           + 0.30 * np.sin(xs * math.pi * 5.3 + 1.9 + 2 * layer)
                           + 0.15 * rng.standard_normal(len(xs)) * 0.4)
        ys = base - (base - ys) * 0.9
        ridge = np.interp(np.linspace(0, 1, w), xs, ys)
        yy = np.arange(h)[:, None]
        top = (ridge * h).astype(np.int32)
        mask = (yy >= top[None, :]).astype(np.float32)
        grad = np.linspace(1.0, 0.72, h)[:, None]
        rgb = np.array(tint, np.float32)[None, None, :] / 255.0 * grad[..., None] * np.ones((1, w, 3), np.float32)
        out[layer] = np.dstack([rgb, mask[..., None]]).astype(np.float32)
    return out


def make_cloud(seed=3, w=520, h=200):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.zeros((h, w), np.float32)
    for i in range(9):
        cx = rng.uniform(0.22, 0.78) * w; cy = rng.uniform(0.35, 0.68) * h
        rx = rng.uniform(0.12, 0.24) * w; ry = rng.uniform(0.14, 0.28) * h
        a += np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    a = np.clip(a / 2.6, 0, 1) ** 1.4
    a = cv2.GaussianBlur(a, (0, 0), 5)
    rgb = np.ones((h, w, 3), np.float32) * 0.85
    return np.dstack([rgb, a * 0.9]).astype(np.float32)


# ------------------------------------------------------------------ procedural props
def sp_medal(color=(210, 220, 235), ribbon=(190, 60, 60)):
    def dr(d, w, h, s):
        d.polygon([(w * 0.34, 0), (w * 0.48, 0), (w * 0.56, h * 0.42), (w * 0.44, h * 0.46)], fill=ribbon + (255,))
        d.polygon([(w * 0.66, 0), (w * 0.52, 0), (w * 0.44, h * 0.42), (w * 0.56, h * 0.46)],
                  fill=tuple(max(0, c - 35) for c in ribbon) + (255,))
        _grad_circle(d, w * 0.5, h * 0.62, w * 0.30, tuple(min(255, c + 35) for c in color),
                     tuple(max(0, c - 55) for c in color), s)
        d.ellipse([w * 0.30, h * 0.47, w * 0.70, h * 0.87], outline=(255, 255, 255, 190), width=int(2 * s))
        cx, cy, R = w * 0.5, h * 0.62, w * 0.135
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rr = R if i % 2 == 0 else R * 0.42
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
        d.polygon(pts, fill=(255, 250, 235, 235))
    return _pil_rgba((160, 200), dr)


def sp_gold_ingot():
    def dr(d, w, h, s):
        d.ellipse([w * 0.06, h * 0.50, w * 0.94, h * 0.95], fill=(214, 150, 40, 255))
        d.ellipse([w * 0.12, h * 0.52, w * 0.88, h * 0.86], fill=(255, 214, 92, 255))
        d.polygon([(w * 0.20, h * 0.55), (w * 0.32, h * 0.22), (w * 0.42, h * 0.22), (w * 0.42, h * 0.55)], fill=(240, 180, 58, 255))
        d.polygon([(w * 0.80, h * 0.55), (w * 0.68, h * 0.22), (w * 0.58, h * 0.22), (w * 0.58, h * 0.55)], fill=(240, 180, 58, 255))
        d.ellipse([w * 0.36, h * 0.42, w * 0.64, h * 0.66], fill=(255, 232, 140, 255))
        d.arc([w * 0.18, h * 0.40, w * 0.82, h * 0.92], 200, 340, fill=(120, 76, 16, 220), width=int(4 * s))
    return _pil_rgba((200, 150), dr)


def sp_coin():
    def dr(d, w, h, s):
        _grad_circle(d, w * 0.5, h * 0.5, w * 0.44, (255, 226, 120), (206, 142, 36), s)
        d.ellipse([w * 0.24, h * 0.24, w * 0.76, h * 0.76], outline=(150, 96, 22, 220), width=int(3 * s))
        d.rectangle([w * 0.40, h * 0.40, w * 0.60, h * 0.60], fill=(90, 56, 14, 255))
    return _pil_rgba((96, 96), dr)


def sp_die():
    def dr(d, w, h, s):
        d.rounded_rectangle([w * 0.10, h * 0.10, w * 0.90, h * 0.90], radius=int(w * 0.16), fill=(250, 243, 228, 255),
                            outline=(120, 96, 70, 255), width=int(5 * s))
        for (px, py) in [(0.30, 0.30), (0.70, 0.70), (0.50, 0.50), (0.30, 0.70), (0.70, 0.30)]:
            d.ellipse([w * px - w * 0.075, h * py - h * 0.075, w * px + w * 0.075, h * py + h * 0.075], fill=(40, 32, 28, 255))
    return _pil_rgba((120, 120), dr)


def sp_card(suit='heart', rank_pips=3):
    def dr(d, w, h, s):
        d.rounded_rectangle([w * 0.08, h * 0.06, w * 0.92, h * 0.94], radius=int(w * 0.10), fill=(250, 246, 236, 255),
                            outline=(90, 80, 70, 255), width=int(4 * s))
        col = (200, 50, 55, 255) if suit == 'heart' else (40, 40, 46, 255)

        def pip(cx, cy, r, c):
            if suit == 'heart':
                d.ellipse([cx - r, cy - r * 0.9, cx + r * 0.2, cy + r * 0.15], fill=c)
                d.ellipse([cx - r * 0.2, cy - r * 0.9, cx + r, cy + r * 0.15], fill=c)
                d.polygon([(cx - r * 0.86, cy - r * 0.1), (cx + r * 0.86, cy - r * 0.1), (cx, cy + r)], fill=c)
            else:
                d.polygon([(cx, cy - r), (cx + r * 0.8, cy + r * 0.25), (cx, cy + r * 0.05), (cx - r * 0.8, cy + r * 0.25)], fill=c)
                d.rectangle([cx - r * 0.18, cy + r * 0.05, cx + r * 0.18, cy + r * 0.8], fill=c)
                d.ellipse([cx - r * 0.55, cy + r * 0.45, cx + r * 0.55, cy + r], fill=c)

        spots = {1: [(0.5, 0.5, 0.22)], 2: [(0.5, 0.3, 0.16), (0.5, 0.7, 0.16)],
                 3: [(0.5, 0.26, 0.15), (0.5, 0.5, 0.15), (0.5, 0.74, 0.15)]}[max(1, min(3, int(rank_pips)))]
        for (px, py, r) in spots:
            pip(w * px, h * py, w * r, col)
    return _pil_rgba((110, 156), dr)


def sp_cuff():
    def dr(d, w, h, s):
        lw = int(w * 0.085)
        d.ellipse([w * 0.08, h * 0.28, w * 0.48, h * 0.82], outline=(200, 210, 225, 255), width=lw)
        d.ellipse([w * 0.52, h * 0.18, w * 0.92, h * 0.72], outline=(200, 210, 225, 255), width=lw)
        d.ellipse([w * 0.08, h * 0.28, w * 0.48, h * 0.82], outline=(255, 255, 255, 160), width=max(2, int(2 * s)))
        d.ellipse([w * 0.52, h * 0.18, w * 0.92, h * 0.72], outline=(255, 255, 255, 160), width=max(2, int(2 * s)))
        for i in range(5):
            cx = w * (0.42 + 0.045 * i); cy = h * (0.56 - 0.062 * (i if i < 3 else 4 - i))
            d.ellipse([cx - w * 0.05, cy - h * 0.06, cx + w * 0.05, cy + h * 0.06], outline=(180, 190, 206, 255), width=int(6 * s))
    return _pil_rgba((240, 200), dr)


def sp_crown():
    def dr(d, w, h, s):
        g1, g2 = (255, 220, 110, 255), (200, 140, 36, 255)
        pts = [(w * 0.10, h * 0.82), (w * 0.06, h * 0.30), (w * 0.28, h * 0.52), (w * 0.38, h * 0.16), (w * 0.50, h * 0.46),
               (w * 0.62, h * 0.16), (w * 0.72, h * 0.52), (w * 0.94, h * 0.30), (w * 0.90, h * 0.82)]
        d.polygon(pts, fill=g1, outline=g2)
        d.rectangle([w * 0.10, h * 0.72, w * 0.90, h * 0.90], fill=g2)
        d.ellipse([w * 0.10 - w * 0.045, h * 0.30 - w * 0.045, w * 0.10 + w * 0.045, h * 0.30 + w * 0.045], fill=(255, 240, 170, 255))
        d.ellipse([w * 0.38 - w * 0.055, h * 0.16 - w * 0.055, w * 0.38 + w * 0.055, h * 0.16 + w * 0.055], fill=(255, 90, 90, 255))
        d.ellipse([w * 0.62 - w * 0.055, h * 0.16 - w * 0.055, w * 0.62 + w * 0.055, h * 0.16 + w * 0.055], fill=(110, 170, 255, 255))
        d.ellipse([w * 0.90 - w * 0.045, h * 0.30 - w * 0.045, w * 0.90 + w * 0.045, h * 0.30 + w * 0.045], fill=(255, 240, 170, 255))
        d.ellipse([w * 0.50 - w * 0.06, h * 0.66 - w * 0.06, w * 0.50 + w * 0.06, h * 0.66 + w * 0.06], fill=(255, 70, 80, 255))
    return _pil_rgba((220, 180), dr)


def sp_megaphone(color=(235, 90, 70)):
    def dr(d, w, h, s):
        c = color + (255,); cd = tuple(max(0, x - 45) for x in color) + (255,)
        d.polygon([(w * 0.30, h * 0.30), (w * 0.82, h * 0.08), (w * 0.82, h * 0.74), (w * 0.30, h * 0.56)], fill=c)
        d.ellipse([w * 0.72, h * 0.06, w * 0.92, h * 0.76], fill=cd)
        d.rounded_rectangle([w * 0.12, h * 0.30, w * 0.32, h * 0.56], radius=int(w * 0.04), fill=(60, 62, 72, 255))
        d.polygon([(w * 0.27, h * 0.55), (w * 0.38, h * 0.55), (w * 0.32, h * 0.92), (w * 0.22, h * 0.92)], fill=(60, 62, 72, 255))
        d.rectangle([w * 0.16, h * 0.40, w * 0.28, h * 0.46], fill=(255, 226, 130, 220))
    return _pil_rgba((220, 180), dr)


def sp_whiskey():
    def dr(d, w, h, s):
        d.rounded_rectangle([w * 0.28, h * 0.20, w * 0.72, h * 0.96], radius=int(w * 0.10), fill=(150, 84, 30, 255))
        d.rectangle([w * 0.42, h * 0.02, w * 0.58, h * 0.22], fill=(120, 66, 24, 255))
        d.rectangle([w * 0.44, h * 0.0, w * 0.56, h * 0.08], fill=(212, 172, 90, 255))
        d.rounded_rectangle([w * 0.33, h * 0.44, w * 0.67, h * 0.80], radius=int(w * 0.03), fill=(244, 232, 208, 255))
        d.rectangle([w * 0.36, h * 0.52, w * 0.64, h * 0.56], fill=(40, 34, 30, 255))
        d.rectangle([w * 0.39, h * 0.60, w * 0.61, h * 0.63], fill=(150, 60, 50, 255))
        d.rectangle([w * 0.42, h * 0.67, w * 0.58, h * 0.70], fill=(40, 34, 30, 255))
    return _pil_rgba((130, 230), dr)


def sp_wolf():
    def dr(d, w, h, s):
        col = (70, 84, 112, 255); col2 = (52, 64, 90, 255)
        d.polygon([(w * 0.28, h * 0.30), (w * 0.36, h * 0.05), (w * 0.46, h * 0.26)], fill=col)
        d.polygon([(w * 0.58, h * 0.26), (w * 0.68, h * 0.05), (w * 0.74, h * 0.30)], fill=col)
        d.ellipse([w * 0.26, h * 0.22, w * 0.76, h * 0.72], fill=col)
        d.ellipse([w * 0.36, h * 0.42, w * 0.70, h * 0.84], fill=(215, 222, 236, 255))
        d.ellipse([w * 0.46, h * 0.52, w * 0.62, h * 0.68], fill=col2)
        d.ellipse([w * 0.40, h * 0.36, w * 0.46, h * 0.42], fill=(255, 220, 120, 255))
        d.ellipse([w * 0.58, h * 0.36, w * 0.64, h * 0.42], fill=(255, 220, 120, 255))
        d.ellipse([w * 0.20, h * 0.72, w * 0.82, h * 1.02], fill=col2)
    return _pil_rgba((150, 150), dr)


def sp_horse():
    def dr(d, w, h, s):
        col = (22, 20, 30, 255)
        pts = [(w * 0.10, h * 0.46), (w * 0.20, h * 0.34), (w * 0.34, h * 0.30), (w * 0.40, h * 0.18), (w * 0.43, h * 0.06),
               (w * 0.49, h * 0.16), (w * 0.55, h * 0.26), (w * 0.62, h * 0.28), (w * 0.70, h * 0.34), (w * 0.74, h * 0.46),
               (w * 0.72, h * 0.62), (w * 0.82, h * 0.86), (w * 0.92, h * 1.0), (w * 0.74, h * 1.0), (w * 0.58, h * 0.70),
               (w * 0.44, h * 0.62), (w * 0.34, h * 0.58), (w * 0.22, h * 0.56), (w * 0.12, h * 0.52)]
        d.polygon(pts, fill=col)
        for i in range(4):
            x0 = w * (0.52 + 0.05 * i); y0 = h * (0.26 + 0.03 * i)
            d.polygon([(x0, y0), (x0 + w * 0.10, y0 - h * 0.06), (x0 + w * 0.06, y0 + h * 0.10)], fill=col)
        d.ellipse([w * 0.28, h * 0.39, w * 0.33, h * 0.44], fill=(255, 224, 130, 255))
    return _pil_rgba((220, 240), dr)


def sp_dragon(w=620, h=360):
    def dr(d, w, h, s):
        col = (255, 208, 96, 255); col2 = (214, 150, 44, 255)
        cx = np.linspace(0.06, 0.82, 40) * w
        cy = h * 0.55 + np.sin(np.linspace(0, 2.5 * math.pi, 40) + 0.3) * h * 0.20 * np.linspace(1.0, 0.75, 40)
        rad = np.linspace(0.075, 0.030, 40) * w
        top = [(cx[i], cy[i] - rad[i]) for i in range(len(cx))]
        bot = [(cx[i], cy[i] + rad[i]) for i in range(len(cx))]
        d.polygon(top + bot[::-1], fill=col)
        for i in range(2, 38, 2):
            sx, sy = cx[i], cy[i] - rad[i]
            d.polygon([(sx - rad[i] * 0.7, sy + rad[i] * 0.2), (sx, sy - rad[i] * 1.5), (sx + rad[i] * 0.8, sy + rad[i] * 0.2)], fill=col2)
        hx, hy = cx[-1], cy[-1]
        r = rad[-1] * 1.7
        d.ellipse([hx - r * 0.6, hy - r * 0.9, hx + r * 2.4, hy + r * 0.9], fill=col)
        d.polygon([(hx + r * 1.6, hy - r * 0.5), (hx + r * 3.1, hy + r * 0.1), (hx + r * 1.6, hy + r * 0.55)], fill=col)
        d.polygon([(hx + r * 0.1, hy - r * 0.8), (hx - r * 0.9, hy - r * 2.4), (hx + r * 0.6, hy - r * 1.0)], fill=col2)
        d.polygon([(hx + r * 0.8, hy - r * 0.8), (hx + r * 0.4, hy - r * 2.2), (hx + r * 1.3, hy - r * 0.9)], fill=col2)
        d.line([(hx + r * 2.8, hy + r * 0.2), (hx + r * 4.0, hy - r * 0.7)], fill=col2, width=int(5 * s))
        d.line([(hx + r * 2.8, hy + r * 0.3), (hx + r * 4.1, hy + r * 1.0)], fill=col2, width=int(5 * s))
        d.ellipse([hx + r * 0.9, hy - r * 0.45, hx + r * 1.45, hy], fill=(60, 30, 10, 255))
        d.ellipse([hx + r * 1.05, hy - r * 0.32, hx + r * 1.28, hy - r * 0.10], fill=(255, 255, 240, 255))
        d.polygon([(cx[0] + rad[0], cy[0] - rad[0] * 0.4), (cx[0] - rad[0] * 2.2, cy[0] - rad[0] * 1.4),
                   (cx[0] - rad[0] * 1.4, cy[0] + rad[0] * 0.6), (cx[0] + rad[0] * 0.4, cy[0] + rad[0] * 0.8)], fill=col2)
    return _pil_rgba((w, h), dr)


def sp_book_open():
    def dr(d, w, h, s):
        d.polygon([(w * 0.04, h * 0.34), (w * 0.50, h * 0.24), (w * 0.50, h * 0.82), (w * 0.04, h * 0.92)],
                  fill=(248, 240, 222, 255), outline=(140, 110, 80, 255))
        d.polygon([(w * 0.96, h * 0.34), (w * 0.50, h * 0.24), (w * 0.50, h * 0.82), (w * 0.96, h * 0.92)],
                  fill=(236, 226, 204, 255), outline=(140, 110, 80, 255))
        for k in range(5):
            yy = h * (0.38 + 0.09 * k)
            d.line([(w * 0.10, yy + h * 0.04), (w * 0.44, yy)], fill=(150, 130, 105, 190), width=int(3 * s))
            d.line([(w * 0.56, yy), (w * 0.90, yy + h * 0.04)], fill=(150, 130, 105, 190), width=int(3 * s))
        d.line([(w * 0.50, h * 0.24), (w * 0.50, h * 0.82)], fill=(90, 66, 46, 255), width=int(6 * s))
    return _pil_rgba((260, 190), dr)


def sp_page():
    def dr(d, w, h, s):
        d.polygon([(w * 0.15, h * 0.12), (w * 0.78, h * 0.05), (w * 0.88, h * 0.88), (w * 0.24, h * 0.95)],
                  fill=(246, 240, 226, 255), outline=(170, 150, 120, 255))
        for k in range(3):
            yy = h * (0.3 + 0.18 * k)
            d.line([(w * 0.30, yy + 4), (w * 0.72, yy - 8)], fill=(170, 150, 128, 180), width=int(3 * s))
    return _pil_rgba((90, 120), dr)


def sp_trophy():
    def dr(d, w, h, s):
        g1, g2 = (255, 216, 104, 255), (204, 142, 38, 255)
        d.pieslice([w * 0.24, h * 0.10, w * 0.76, h * 0.62], 0, 180, fill=g1)
        d.rectangle([w * 0.24, h * 0.08, w * 0.76, h * 0.26], fill=g1)
        d.arc([w * 0.06, h * 0.14, w * 0.34, h * 0.44], 90, 270, fill=g2, width=int(9 * s))
        d.arc([w * 0.66, h * 0.14, w * 0.94, h * 0.44], 270, 90, fill=g2, width=int(9 * s))
        d.rectangle([w * 0.44, h * 0.54, w * 0.56, h * 0.72], fill=g2)
        d.rounded_rectangle([w * 0.28, h * 0.70, w * 0.72, h * 0.88], radius=int(w * 0.03), fill=(120, 84, 44, 255))
        d.rectangle([w * 0.34, h * 0.75, w * 0.66, h * 0.80], fill=(255, 226, 150, 255))
    return _pil_rgba((180, 200), dr)


def sp_gavel():
    def dr(d, w, h, s):
        wood = (150, 98, 56, 255); wood2 = (104, 66, 36, 255)
        d.rounded_rectangle([w * 0.14, h * 0.18, w * 0.86, h * 0.42], radius=int(w * 0.05), fill=wood)
        d.rectangle([w * 0.50, h * 0.38, w * 0.60, h * 0.90], fill=wood2)
        d.rounded_rectangle([w * 0.12, h * 0.80, w * 0.88, h * 0.96], radius=int(w * 0.04), fill=wood2)
        d.rectangle([w * 0.14, h * 0.22, w * 0.86, h * 0.27], fill=(210, 160, 96, 255))
    return _pil_rgba((200, 160), dr)


def sp_lawbook():
    def dr(d, w, h, s):
        d.rounded_rectangle([w * 0.10, h * 0.10, w * 0.90, h * 0.92], radius=int(w * 0.05), fill=(52, 84, 140, 255))
        d.rectangle([w * 0.10, h * 0.10, w * 0.22, h * 0.92], fill=(36, 60, 104, 255))
        d.rectangle([w * 0.30, h * 0.26, w * 0.82, h * 0.32], fill=(255, 224, 130, 255))
        cx, cy = w * 0.56, h * 0.60
        d.line([(cx - w * 0.18, cy), (cx + w * 0.18, cy)], fill=(255, 230, 150, 255), width=int(5 * s))
        d.line([(cx, cy - h * 0.14), (cx, cy + h * 0.16)], fill=(255, 230, 150, 255), width=int(5 * s))
        d.arc([cx - w * 0.26, cy - h * 0.02, cx - w * 0.10, cy + h * 0.14], 0, 180, fill=(255, 230, 150, 255), width=int(4 * s))
        d.arc([cx + w * 0.10, cy - h * 0.02, cx + w * 0.26, cy + h * 0.14], 0, 180, fill=(255, 230, 150, 255), width=int(4 * s))
    return _pil_rgba((170, 200), dr)


def sp_radio():
    def dr(d, w, h, s):
        wood = (118, 72, 40, 255); wood2 = (84, 50, 28, 255); gold = (232, 178, 88, 255)
        d.rounded_rectangle([w * 0.06, h * 0.30, w * 0.94, h * 0.94], radius=int(w * 0.07), fill=wood)
        d.rounded_rectangle([w * 0.06, h * 0.30, w * 0.94, h * 0.94], radius=int(w * 0.07), outline=wood2, width=int(6 * s))
        d.line([(w * 0.80, h * 0.32), (w * 0.97, h * 0.02)], fill=(200, 200, 210, 255), width=int(6 * s))
        for i in range(6):
            yy = h * (0.44 + 0.07 * i)
            d.line([(w * 0.14, yy), (w * 0.52, yy)], fill=wood2, width=int(7 * s))
        d.rounded_rectangle([w * 0.58, h * 0.40, w * 0.88, h * 0.62], radius=int(w * 0.03), fill=(255, 196, 96, 255),
                            outline=gold, width=int(5 * s))
        d.rectangle([w * 0.62, h * 0.47, w * 0.84, h * 0.53], fill=(255, 236, 180, 255))
        d.line([(w * 0.72, h * 0.42), (w * 0.72, h * 0.60)], fill=(140, 60, 40, 255), width=int(5 * s))
        for cx in (0.64, 0.76, 0.86):
            d.ellipse([w * cx - w * 0.035, h * 0.74 - w * 0.035, w * cx + w * 0.035, h * 0.74 + w * 0.035],
                      fill=gold, outline=wood2, width=int(4 * s))
        d.rectangle([w * 0.14, h * 0.92, w * 0.24, h * 0.98], fill=wood2)
        d.rectangle([w * 0.76, h * 0.92, w * 0.86, h * 0.98], fill=wood2)
    return _pil_rgba((360, 260), dr)


def sp_cassette():
    def dr(d, w, h, s):
        d.rounded_rectangle([w * 0.04, h * 0.10, w * 0.96, h * 0.90], radius=int(w * 0.06), fill=(56, 58, 72, 255),
                            outline=(160, 166, 186, 255), width=int(5 * s))
        d.rounded_rectangle([w * 0.14, h * 0.22, w * 0.86, h * 0.66], radius=int(w * 0.04), fill=(226, 214, 190, 255))
        for cx in (0.33, 0.67):
            d.ellipse([w * cx - w * 0.11, h * 0.44 - w * 0.11, w * cx + w * 0.11, h * 0.44 + w * 0.11], fill=(60, 58, 66, 255))
            d.ellipse([w * cx - w * 0.045, h * 0.44 - w * 0.045, w * cx + w * 0.045, h * 0.44 + w * 0.045], fill=(236, 226, 206, 255))
        d.polygon([(w * 0.18, h * 0.74), (w * 0.82, h * 0.74), (w * 0.74, h * 0.90), (w * 0.26, h * 0.90)], fill=(38, 40, 50, 255))
    return _pil_rgba((300, 190), dr)


def sp_jester_hat():
    def dr(d, w, h, s):
        pts = [(w * 0.08, h * 0.86), (w * 0.02, h * 0.18), (w * 0.30, h * 0.52), (w * 0.44, h * 0.06), (w * 0.60, h * 0.50),
               (w * 0.86, h * 0.10), (w * 0.94, h * 0.86)]
        d.polygon(pts, fill=(170, 60, 120, 255))
        d.polygon([(w * 0.08, h * 0.86), (w * 0.02, h * 0.18), (w * 0.30, h * 0.52), (w * 0.44, h * 0.06), (w * 0.50, h * 0.84)],
                  fill=(70, 150, 110, 255))
        d.polygon([(w * 0.50, h * 0.84), (w * 0.44, h * 0.06), (w * 0.60, h * 0.50), (w * 0.86, h * 0.10), (w * 0.94, h * 0.86)],
                  fill=(196, 60, 96, 255))
        for (cx, cy) in [(0.04, 0.17), (0.44, 0.06), (0.86, 0.10)]:
            d.ellipse([w * cx - w * 0.06, h * cy - w * 0.06, w * cx + w * 0.06, h * cy + w * 0.06], fill=(255, 220, 120, 255))
    return _pil_rgba((230, 170), dr)


def sp_chair():
    def dr(d, w, h, s):
        c1 = (58, 62, 86, 255); c2 = (38, 42, 62, 255); acc = (232, 80, 70, 255)
        d.rounded_rectangle([w * 0.26, h * 0.06, w * 0.74, h * 0.58], radius=int(w * 0.08), fill=c1)
        d.rounded_rectangle([w * 0.32, h * 0.12, w * 0.68, h * 0.50], radius=int(w * 0.05), fill=c2)
        d.rounded_rectangle([w * 0.20, h * 0.50, w * 0.80, h * 0.64], radius=int(w * 0.05), fill=c1)
        d.rounded_rectangle([w * 0.10, h * 0.46, w * 0.24, h * 0.68], radius=int(w * 0.04), fill=acc)
        d.rounded_rectangle([w * 0.76, h * 0.46, w * 0.90, h * 0.68], radius=int(w * 0.04), fill=acc)
        d.rectangle([w * 0.46, h * 0.64, w * 0.54, h * 0.80], fill=c2)
        d.line([(w * 0.50, h * 0.80), (w * 0.24, h * 0.96)], fill=c2, width=int(9 * s))
        d.line([(w * 0.50, h * 0.80), (w * 0.76, h * 0.96)], fill=c2, width=int(9 * s))
        d.line([(w * 0.50, h * 0.80), (w * 0.50, h * 0.97)], fill=c2, width=int(9 * s))
    return _pil_rgba((230, 250), dr)


def sp_mic():
    def dr(d, w, h, s):
        d.ellipse([w * 0.34, h * 0.04, w * 0.66, h * 0.36], fill=(196, 200, 214, 255), outline=(90, 94, 110, 255), width=int(5 * s))
        for i in range(3):
            d.line([(w * 0.38, h * (0.14 + 0.06 * i)), (w * 0.62, h * (0.14 + 0.06 * i))], fill=(90, 94, 110, 255), width=int(4 * s))
        d.rectangle([w * 0.47, h * 0.36, w * 0.53, h * 0.82], fill=(70, 74, 88, 255))
        d.ellipse([w * 0.24, h * 0.86, w * 0.76, h * 0.98], fill=(52, 56, 70, 255))
    return _pil_rgba((150, 300), dr)


def build_sprites():
    return dict(
        medal=sp_medal(), medal_gold=sp_medal((255, 224, 120), (170, 50, 50)),
        ingot=sp_gold_ingot(), coin=sp_coin(), die=sp_die(), card_h3=sp_card('heart', 3), card_s2=sp_card('spade', 2),
        cuff=sp_cuff(), crown=sp_crown(), megaphone=sp_megaphone(), megaphone_gold=sp_megaphone((240, 190, 80)),
        whiskey=sp_whiskey(), wolf=sp_wolf(), horse=sp_horse(), dragon=sp_dragon(), book=sp_book_open(),
        page=sp_page(), trophy=sp_trophy(), gavel=sp_gavel(), lawbook=sp_lawbook(), radio=sp_radio(),
        cassette=sp_cassette(), jester=sp_jester_hat(), chair=sp_chair(), mic=sp_mic(),
    )


# ------------------------------------------------------------------ compositing / vector helpers
def paste(frame, spr, cx, cy, scale=1.0, rot=0.0, alpha=1.0, flipx=False, anchor='center', additive=False):
    """Alpha-composite RGBA float sprite onto float RGB frame. anchor: 'center' or 'top-left'."""
    sh, sw = spr.shape[:2]
    fx = -scale if flipx else scale
    ang = math.radians(rot)
    ca, sa = math.cos(ang), math.sin(ang)
    a11, a12 = fx * ca, -scale * sa
    a21, a22 = fx * sa, scale * ca
    if anchor == 'center':
        M = np.array([[a11, a12, cx - a11 * sw / 2 - a12 * sh / 2],
                      [a21, a22, cy - a21 * sw / 2 - a22 * sh / 2]], np.float32)
    else:
        M = np.array([[a11, a12, cx], [a21, a22, cy]], np.float32)
    corners = np.array([[0, 0, 1], [sw, 0, 1], [0, sh, 1], [sw, sh, 1]], np.float32).T
    pts = M @ corners
    fh, fw = frame.shape[:2]
    x0 = max(0, int(math.floor(pts[0].min())) - 1); x1 = min(fw, int(math.ceil(pts[0].max())) + 1)
    y0 = max(0, int(math.floor(pts[1].min())) - 1); y1 = min(fh, int(math.ceil(pts[1].max())) + 1)
    if x1 <= x0 or y1 <= y0: return
    M2 = M.copy(); M2[0, 2] -= x0; M2[1, 2] -= y0
    warp = cv2.warpAffine(spr, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = warp[..., 3:4] * alpha
    reg = frame[y0:y1, x0:x1]
    if additive:
        reg += warp[..., :3] * a
    else:
        reg[:] = reg * (1 - a) + warp[..., :3] * a


def glow_add(frame, spr, cx, cy, scale=1.0, alpha=1.0, rot=0.0):
    paste(frame, spr, cx, cy, scale=scale, rot=rot, alpha=alpha, additive=True)


def fill_rect(frame, x0, y0, x1, y1, color, alpha=1.0):
    fh, fw = frame.shape[:2]
    x0 = max(0, int(x0)); y0 = max(0, int(y0)); x1 = min(fw, int(x1)); y1 = min(fh, int(y1))
    if x1 <= x0 or y1 <= y0: return
    reg = frame[y0:y1, x0:x1]
    reg[:] = reg * (1 - alpha) + np.array(color, np.float32)[None, None, :] * alpha


def vgrad(frame, y0, y1, color, a0, a1):
    fh = frame.shape[0]
    y0 = max(0, int(y0)); y1 = min(fh, int(y1))
    if y1 <= y0: return
    ramp = np.linspace(a0, a1, y1 - y0, dtype=np.float32)[:, None, None]
    reg = frame[y0:y1]
    col = np.array(color, np.float32) / 255.0
    reg[:] = reg * (1 - ramp) + col[None, None, :] * ramp


def add_lines(frame, fn, color, alpha=1.0, blur=1.3):
    fh, fw = frame.shape[:2]
    m = np.zeros((fh, fw), np.uint8)
    fn(m)
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return
    pad = int(max(2, blur * 3)) + 1
    x0 = max(0, int(xs.min()) - pad); x1 = min(fw, int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad); y1 = min(fh, int(ys.max()) + pad + 1)
    sub = m[y0:y1, x0:x1]
    if blur > 0: sub = cv2.GaussianBlur(sub, (0, 0), blur)
    col = np.array(color, np.float32) / 255.0
    frame[y0:y1, x0:x1] += (sub.astype(np.float32) * (alpha / 255.0))[..., None] * col[None, None, :]


def draw_lightning(mask, pts, thick=3):
    pts = np.array(pts, np.int32).reshape(-1, 1, 2)
    cv2.polylines(mask, [pts], False, 255, thick, cv2.LINE_AA)


def draw_glow_disc(frame, cx, cy, r, color, alpha=0.35, power=2.0):
    fh, fw = frame.shape[:2]
    x0 = max(0, int(cx - r)); x1 = min(fw, int(cx + r)); y0 = max(0, int(cy - r)); y1 = min(fh, int(cy + r))
    if x1 <= x0 or y1 <= y0: return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    a = np.clip(1 - d, 0, 1) ** power * alpha
    col = np.array(color, np.float32) / 255.0
    frame[y0:y1, x0:x1] += a[..., None] * col[None, None, :]


# ------------------------------------------------------------------ fx emitters
def bob(t, amp=10.0, phase=0.0, freq=1.0 / BEAT):
    """Vertical bobbing helper for custom scenes."""
    return amp * math.sin(2 * math.pi * t * freq + phase)


def snow(frame, t, n=60, color=(235, 244, 255), alpha=0.75, speed=55, wind=14, seed=3, rmax=2.6, additive=True):
    key = (int(seed), int(n))
    if key not in _Caches['snow']:
        rng = np.random.default_rng(key[0])
        _Caches['snow'][key] = dict(x=rng.uniform(0, 1, n), y=rng.uniform(0, 1, n), v=rng.uniform(0.55, 1.25, n),
                                    r=rng.uniform(1.0, rmax, n), ph=rng.uniform(0, 6.28, n))
    P = _Caches['snow'][key]
    fh, fw = frame.shape[:2]
    m = np.zeros((fh, fw), np.uint8)
    for i in range(n):
        y = ((P['y'][i] + (t * speed * P['v'][i]) / fh) % 1.0) * fh
        x = (P['x'][i] * fw + t * wind * P['v'][i] * 0.3 + 14 * math.sin(t * 1.2 + P['ph'][i])) % fw
        cv2.circle(m, (int(x), int(y)), max(1, int(round(P['r'][i]))), 255, -1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 0.8).astype(np.float32) / 255.0 * alpha
    col = np.array(color, np.float32) / 255.0
    if additive: frame += m[..., None] * col[None, None, :]
    else: frame[:] = frame * (1 - m[..., None]) + m[..., None] * col[None, None, :]


def embers(frame, t, n=46, color=(255, 190, 90), alpha=0.85, speed=70, seed=5, area=None):
    fh, fw = frame.shape[:2]
    if area is None: area = (0, fw, int(fh * 0.42), fh)
    key = (int(seed), int(n), tuple(area))
    if key not in _Caches['embers']:
        rng = np.random.default_rng(key[0])
        _Caches['embers'][key] = dict(x=rng.uniform(area[0], area[1], n), y=rng.uniform(area[2], area[3], n),
                                      v=rng.uniform(0.5, 1.1, n), ph=rng.uniform(0, 6.28, n), r=rng.uniform(1.0, 2.4, n))
    P = _Caches['embers'][key]; m = np.zeros((fh, fw), np.uint8)
    for i in range(n):
        y = area[3] - ((t * speed * P['v'][i] + P['y'][i] - area[2]) % (area[3] - area[2]))
        x = (P['x'][i] + 18 * math.sin(t * 1.6 + P['ph'][i]) + t * 8) % fw
        cv2.circle(m, (int(x), int(y)), max(1, int(round(P['r'][i]))), 255, -1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 1.1).astype(np.float32) / 255.0 * alpha
    frame += m[..., None] * (np.array(color, np.float32) / 255.0)[None, None, :]


def sparkles(frame, t, n=26, color=(255, 226, 150), seed=11, alpha=0.9, area=None, deterministic=False):
    fh, fw = frame.shape[:2]
    if area is None: area = (int(fw * 0.05), int(fw * 0.95), int(fh * 0.1), int(fh * 0.78))
    key = (int(seed), int(n), tuple(area))
    if key not in _Caches['sparkles']:
        rng = np.random.default_rng(key[0])
        _Caches['sparkles'][key] = dict(px=rng.uniform(area[0], area[1], n), py=rng.uniform(area[2], area[3], n),
                                        ph=rng.uniform(0, 6.28, n), sp=rng.uniform(1.5, 4.0, n))
    P = _Caches['sparkles'][key]
    m = np.zeros((fh, fw), np.uint8)
    any_ = False
    for i in range(n):
        a = max(0.0, math.sin(t * P['sp'][i] + P['ph'][i])) ** 2 * alpha
        if a >= 0.05:
            any_ = True
            px, py = P['px'][i], P['py'][i]
            r = 5 + 9 * a
            v = int(255 * min(1.0, 0.45 + a * 0.6))
            cv2.line(m, (int(px - r), int(py)), (int(px + r), int(py)), v, 2, cv2.LINE_AA)
            cv2.line(m, (int(px), int(py - r)), (int(px), int(py + r)), v, 2, cv2.LINE_AA)
            cv2.circle(m, (int(px), int(py)), max(1, int(r * 0.3)), min(255, v + 40), -1, cv2.LINE_AA)
    if not any_: return
    ys, xs = np.nonzero(m)
    pad = 14
    x0 = max(0, xs.min() - pad); x1 = min(fw, xs.max() + pad + 1)
    y0 = max(0, ys.min() - pad); y1 = min(fh, ys.max() + pad + 1)
    sub = cv2.GaussianBlur(m[y0:y1, x0:x1], (0, 0), 1.4).astype(np.float32) / 255.0
    frame[y0:y1, x0:x1] += sub[..., None] * (np.array(color, np.float32) / 255.0)[None, None, :] * 0.9


def rings(frame, cx, cy, t, color=(255, 210, 120), n=3, r0=70, speed=170, maxr=520, thick=4, alpha=0.55, period=0.85):
    def fn(m):
        for i in range(n):
            ph = ((t + i * period / n) % period) / period
            ph = (1.0 - ph) if speed < 0 else ph
            r = int(max(1, r0 + ph * abs(speed) * period))
            if r > maxr: continue
            cv2.ellipse(m, (int(cx), int(cy)), (r, int(r * 0.92)), 0, -60, 60, 255, thick, cv2.LINE_AA)
    add_lines(frame, fn, color, alpha=alpha, blur=2.0)


def rays(frame, cx, cy, t, color=(255, 210, 120), n=14, r0=60, r1=700, thick=14, alpha=0.16, speed=0.25):
    def fn(m):
        for i in range(n):
            ang = t * speed + i * 2 * math.pi / n
            x0 = cx + r0 * math.cos(ang); y0 = cy + r0 * math.sin(ang)
            x1 = cx + r1 * math.cos(ang); y1 = cy + r1 * math.sin(ang)
            cv2.line(m, (int(x0), int(y0)), (int(x1), int(y1)), 255, thick, cv2.LINE_AA)
    add_lines(frame, fn, color, alpha=alpha, blur=8.0)


def bolt(frame, pts, color=(200, 230, 255), alpha=1.0, thick=3):
    add_lines(frame, lambda m: draw_lightning(m, pts, thick), color, alpha=alpha, blur=2.4)
    add_lines(frame, lambda m: draw_lightning(m, pts, max(1, thick - 2)), (255, 255, 255), alpha=alpha, blur=0.0)


def make_bolt(x0, y0, x1, y1, rng, jag=26, segs=7):
    pts = [(x0, y0)]
    for i in range(1, segs):
        f = i / segs
        pts.append((x0 + (x1 - x0) * f + rng.uniform(-jag, jag), y0 + (y1 - y0) * f + rng.uniform(-jag * 0.6, jag * 0.6)))
    pts.append((x1, y1))
    return pts


def spot_cone(frame, x_top, y_top, x_bot, y_bot, w_bot, color=(255, 220, 160), alpha=0.22):
    fh, fw = frame.shape[:2]
    hh, ww = fh // 4, fw // 4
    m = np.zeros((hh, ww), np.uint8)
    pts = np.array([[x_top / 4, y_top / 4], [(x_bot - w_bot / 2) / 4, y_bot / 4],
                    [(x_bot + w_bot / 2) / 4, y_bot / 4]], np.int32)
    cv2.fillPoly(m, [pts], 255)
    m = cv2.GaussianBlur(m, (0, 0), 5.5)
    m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0 * alpha
    col = np.array(color, np.float32) / 255.0
    frame += m[..., None] * col[None, None, :]


def rain(frame, t, n=70, color=(150, 175, 210), alpha=0.30, speed=520, slant=-6, length=26, seed=None):
    def fn(m):
        rng = np.random.default_rng(3 if seed is None else int(seed))
        for i in range(n):
            x = rng.uniform(0, W); y0 = rng.uniform(0, H)
            y = (y0 + t * speed * (0.8 + 0.4 * rng.random())) % (H + length)
            cv2.line(m, (int(x), int(y)), (int(x + slant), int(y + length)), 255, 1, cv2.LINE_AA)
    add_lines(frame, fn, color, alpha=alpha, blur=0.8)


# ------------------------------------------------------------------ runtime assets
def _ensure_glow(name):
    if name not in GLOWS:
        raise KeyError(f'unknown glow {name!r}; choose from {_GLOW_NAMES}')
    key = 'glow_' + name
    if key not in A:
        A[key] = make_radial_glow(256, GLOWS[name], 2.0, 1.0)
    return A[key]


def _ensure_palette(pal):
    if pal not in PALS:
        raise KeyError(f'unknown palette {pal!r}; choose from {list(PALS)}')
    if pal not in _SKY:
        top, bot, far, near, stc = PALS[pal]
        t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        grad = (np.array(top, np.float32)[None, None, :] * (1 - t) + np.array(bot, np.float32)[None, None, :] * t) / 255.0
        _SKY[pal] = np.broadcast_to(grad, (H, W, 3)).copy()
        _MTN[pal] = make_mountains(far, near, seed=7)
        rng = np.random.default_rng(123)
        star = np.zeros((H, W, 3), np.float32)
        for _ in range(170):
            x = int(rng.uniform(0, W)); y = int(rng.uniform(0, int(H * 0.72)))
            r = float(rng.uniform(0.6, 1.9)); b = float(rng.uniform(0.25, 1.0))
            yy0, yy1 = max(0, y - 3), min(H, y + 4); xx0, xx1 = max(0, x - 3), min(W, x + 4)
            yy, xx = np.mgrid[yy0:yy1, xx0:xx1].astype(np.float32)
            g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (r * r)) * b
            star[yy0:yy1, xx0:xx1] += g[..., None] * (np.array(stc, np.float32) / 255.0)[None, None, :]
        _STARS[pal] = star
    return _SKY[pal], _MTN[pal], _STARS[pal]


def init_assets(plan=None):
    """Build cached sprites/glows and (re)build vignette/scanline for current W,H."""
    A['moon'] = make_moon(440)
    for name in GLOWS:
        _ensure_glow(name)
    A['clouds'] = [make_cloud(3), make_cloud(8), make_cloud(13)]
    A['sp'] = build_sprites()
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
    A['vignette'] = (1.0 - 0.42 * np.clip(r, 0, 1) ** 2.1)[..., None].astype(np.float32)
    scan = np.ones((H, 1, 1), np.float32)
    scan[::2] = 0.93
    A['scan'] = scan
    A['grain_rng'] = np.random.default_rng(999)
    A.setdefault('heads', {}); A.setdefault('clips', {})
    if plan:
        _load_heads(plan)
        _load_clips(plan)
        load_lyrics(plan)


def _load_rgba(path):
    im = Image.open(path).convert('RGBA')
    return np.asarray(im).astype(np.float32) / 255.0


def _load_heads(plan):
    spec = plan.get('heads') or {}
    for who, v in spec.items():
        m = {}
        paths = []
        if isinstance(v, str):
            if os.path.isdir(v):
                paths = [os.path.join(v, f) for f in sorted(os.listdir(v)) if f.lower().endswith(('.png', '.webp'))]
            else:
                paths = [v]
        elif isinstance(v, dict) and v.get('dir'):
            d = v['dir']
            paths = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(('.png', '.webp'))]
        elif isinstance(v, list):
            paths = v
        elif isinstance(v, dict):
            for k2, p2 in v.items():
                m[k2] = _load_rgba(p2)
            A['heads'][who] = m
            continue
        for i, p in enumerate(paths):
            stem = os.path.splitext(os.path.basename(p))[0]
            m[stem] = _load_rgba(p)
            m.setdefault(str(i), m[stem])
        A['heads'][who] = m


def _load_clip(path, t0, t1, out_w, out_h, crop=None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    n = int((t1 - t0) * fps)
    frames = []
    for _ in range(n):
        ok, fr = cap.read()
        if not ok: break
        if crop:
            x0, y0, x1, y1 = crop
            fr = fr[y0:y1, x0:x1]
        fr = cv2.resize(fr, (out_w, out_h), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _load_clips(plan):
    for key, c in (plan.get('clips') or {}).items():
        A['clips'][key] = _load_clip(c['path'], float(c.get('start', 0)), float(c.get('end', 4)),
                                     int(c.get('width', 460)), int(c.get('height', 260)), tuple(c['crop']) if c.get('crop') else None)


# ------------------------------------------------------------------ element drawing
def _glow(frame, name, cx, cy, scale, alpha, rot=0.0):
    if name:
        glow_add(frame, _ensure_glow(name), cx, cy, scale=scale, alpha=alpha, rot=rot)


def put_head(frame, who, expr, cx, cy, size, alpha=1.0, tilt=0.0, glow=None, glow_alpha=0.32, glow_scale=1.7, flipx=False):
    heads = A.get('heads', {}).get(who)
    if not heads: raise KeyError(f'no heads loaded for {who!r} (define plan.heads)')
    spr = heads.get(str(expr))
    if spr is None: raise KeyError(f'head expr {expr!r} not found for {who!r}; available: {sorted(heads)[:12]}')
    if glow: _glow(frame, glow, cx, cy, size / 200.0 * glow_scale, glow_alpha, tilt)
    paste(frame, spr, cx, cy, scale=size / max(spr.shape[0], spr.shape[1]), rot=tilt, alpha=alpha, flipx=flipx)


def put_sp(frame, name, cx, cy, size, alpha=1.0, tilt=0.0, flipx=False, glow=None, glow_alpha=0.3, glow_scale=1.8, additive=False):
    spr = A['sp'].get(name)
    if spr is None: raise KeyError(f'unknown prop {name!r}; available: {sorted(A["sp"])}')
    if glow: _glow(frame, glow, cx, cy, size / 220.0 * glow_scale, glow_alpha, tilt)
    paste(frame, spr, cx, cy, scale=size / max(spr.shape[0], spr.shape[1]), rot=tilt, alpha=alpha, flipx=flipx, additive=additive)


def put_clip_card(frame, key, lt, cx, cy, target_w=None, target_h=None, tilt=0.0, glow='gold', glow_alpha=0.40,
                  border_col=(0.95, 0.88, 0.72), border=7, loop=True, alpha=1.0):
    frames = A.get('clips', {}).get(key)
    if not frames: return
    fi = int(max(0.0, lt) * FPS)
    fi = (fi % len(frames)) if loop else min(len(frames) - 1, fi)
    clip = frames[fi].astype(np.float32) / 255.0
    ch, cw = clip.shape[:2]
    if target_h is not None: sc = float(target_h) / ch
    elif target_w is not None: sc = float(target_w) / cw
    else: sc = 1.0
    nw, nh = max(2, int(round(cw * sc))), max(2, int(round(ch * sc)))
    card = cv2.resize(clip, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
    bw, bh = nw + 2 * border, nh + 2 * border
    rgba = np.zeros((bh, bw, 4), np.float32)
    rgba[..., :3] = np.array(border_col, np.float32)[None, None, :]
    rgba[..., 3] = 1.0
    rgba[border:border + nh, border:border + nw, :3] = card
    if glow: _glow(frame, glow, cx, cy, max(bw, bh) / 230.0 * 1.15, glow_alpha)
    paste(frame, rgba, cx, cy, scale=1.0, rot=tilt, alpha=alpha)


# ------------------------------------------------------------------ lyric overlay
def _font_path():
    for p in FONT_CANDIDATES:
        if os.path.exists(p): return p
    return None


def _font(size, bold=False):
    key = (int(size), bool(bold))
    if key in _Caches['font']: return _Caches['font'][key]
    p = _font_path()
    try:
        f = ImageFont.truetype(p, int(size)) if p else ImageFont.load_default()
    except Exception:
        f = ImageFont.load_default()
    _Caches['font'][key] = f
    return f


def load_lyrics(plan):
    """Accepts plan['lyrics'] as list of {display, spans:[[s,e],...]}, or dict {'groups':..., 'ref':...}, or a path."""
    spec = plan.get('lyrics')
    lines = []
    if isinstance(spec, str):
        spec = json.load(open(spec, encoding='utf-8'))
    if isinstance(spec, dict) and 'groups' in spec and 'ref' in spec:
        ref = {x['id']: x for x in spec['ref']}
        seen = set()
        for g in spec['groups']:
            tid = g.get('line_id') or g.get('id')
            if tid in seen or tid not in ref: continue
            seen.add(tid)
            lines.append(dict(id=tid, display=g.get('display', ''), spans=ref[tid]['spans']))
    elif isinstance(spec, list):
        for i, ln in enumerate(spec):
            lines.append(dict(id=ln.get('id', i), display=ln.get('display', ''), spans=ln['spans'],
                              show_start=ln.get('show_start'), show_end=ln.get('show_end')))
    lines.sort(key=lambda x: x['spans'][0][0])
    lead = float(plan.get('lyric_lead', 0.32)); tail = float(plan.get('lyric_tail', 0.60))
    for i, ln in enumerate(lines):
        if ln.get('show_start') is None: ln['show_start'] = ln['spans'][0][0] - lead
        if ln.get('show_end') is None:
            nxt = lines[i + 1]['spans'][0][0] if i + 1 < len(lines) else 1e9
            end = ln['spans'][-1][1] + tail
            ln['show_end'] = min(end, nxt - 0.36) if nxt - 0.36 > ln['spans'][-1][1] - 0.2 else nxt - 0.34
    A['lines'] = lines
    A['lyric_style'] = plan.get('lyric_style') or {}
    _Caches['sub'].clear()


def sub_overlay(t):
    lines = A.get('lines') or []
    st = A.get('lyric_style') or {}
    idx = -1
    for i, ln in enumerate(lines):
        if ln['show_start'] <= t < ln['show_end']:
            idx = i; break
    if idx < 0: return None
    ln = lines[idx]
    k = 0
    for s, e in ln['spans']:
        if t >= s - 0.02: k += 1
        else: break
    gap = float(st.get('prev_next_gap', 1.4))
    prev_i = idx - 1 if idx > 0 and (ln['show_start'] - lines[idx - 1]['show_end']) < gap else None
    next_i = idx + 1 if idx + 1 < len(lines) and t >= lines[idx + 1]['show_start'] - 0.40 and (lines[idx + 1]['show_start'] - ln['show_end']) < gap else None
    key = (idx, k, prev_i, next_i)
    if key in _Caches['sub']: return _Caches['sub'][key]
    size_main = int(st.get('size_main', 50)); size_small = int(st.get('size_small', 30))
    show_pn = bool(st.get('prev_next', True))
    y_prev = float(st.get('y_prev', 60)); y_cur = float(st.get('y_cur', 118)); y_next = float(st.get('y_next', 164))
    col_sung = tuple(st.get('color_sung', (255, 222, 122))) + (255,)
    col_unsung = tuple(st.get('color_unsung', (248, 245, 236))) + (255,)
    col_prev = tuple(st.get('color_prev', (224, 214, 196))) + (255,)
    col_next = tuple(st.get('color_next', (232, 224, 206))) + (255,)
    stroke_cur = tuple(st.get('stroke_cur', (14, 14, 26))) + (242,)
    stroke_small = tuple(st.get('stroke_small', (10, 10, 20))) + (225,)
    glow_on = bool(st.get('glow', True))
    w, h = W, 190
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    f_main = _font(size_main); f_small = _font(size_small)

    def draw_line(text, chars_sung, cx, cy, size, main=False):
        f = f_main if main else f_small
        adv = []
        for ch in text:
            if ch == ' ': adv.append(size * 0.34)
            else: adv.append(d.textlength(ch, font=f) + (3 if main else 2))
        total = sum(adv)
        x = cx - total / 2
        y = cy - size * 0.60
        if main and chars_sung > 0 and glow_on:
            glow_im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); dg = ImageDraw.Draw(glow_im)
            xx = x; cs = chars_sung
            for i, ch in enumerate(text):
                if ch != ' ' and cs > 0:
                    dg.text((xx + 2, y + 2), ch, font=f, fill=(255, 196, 84, 255), stroke_width=9, stroke_fill=(255, 176, 70, 255))
                    cs -= 1
                xx += adv[i]
            im.alpha_composite(glow_im.filter(ImageFilter.GaussianBlur(6)))
        xx = x; cs = chars_sung
        for i, ch in enumerate(text):
            if ch != ' ':
                if main:
                    sung = cs > 0
                    col = col_sung if sung else col_unsung
                    cs -= 1
                    d.text((xx, y), ch, font=f, fill=col, stroke_width=4, stroke_fill=stroke_cur)
                else:
                    col = col_prev if chars_sung == 0 else col_next
                    d.text((xx, y), ch, font=f, fill=col, stroke_width=3, stroke_fill=stroke_small)
            xx += adv[i]

    if show_pn and prev_i is not None: draw_line(lines[prev_i]['display'], 1, W // 2, y_prev, size_small, main=False)
    draw_line(ln['display'], k, W // 2, y_cur, size_main, main=True)
    if show_pn and next_i is not None: draw_line(lines[next_i]['display'], 0, W // 2, y_next, size_small, main=False)
    ov = np.asarray(im).astype(np.float32) / 255.0
    _Caches['sub'][key] = ov
    return ov


def composite_sub(frame, t):
    ov = sub_overlay(t)
    if ov is None: return
    st = A.get('lyric_style') or {}
    y0 = int(st.get('y0', round(H * 540 / 720)))
    hh = min(ov.shape[0], frame.shape[0] - y0)
    if hh <= 0: return
    reg = frame[y0:y0 + hh]
    a = ov[:hh, :, 3:4]
    reg[:] = reg * (1 - a) + ov[:hh, :, :3] * a


# ------------------------------------------------------------------ title card
def title_overlay(text, subtitle=''):
    key = (text, subtitle)
    if key in _Caches['title']: return _Caches['title'][key]
    w, h = 1100, 260
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    f1 = _font(104)
    glow = Image.new('RGBA', (w, h), (0, 0, 0, 0)); dg = ImageDraw.Draw(glow)
    bbox = dg.textbbox((0, 0), text, font=f1)
    tw = bbox[2] - bbox[0]
    x = (w - tw) // 2 - bbox[0]; y = 24
    dg.text((x, y), text, font=f1, fill=(255, 198, 96, 255), stroke_width=10, stroke_fill=(255, 180, 70, 255))
    glow = glow.filter(ImageFilter.GaussianBlur(14))
    im.alpha_composite(glow)
    d.text((x, y), text, font=f1, fill=(255, 232, 178, 255), stroke_width=5, stroke_fill=(36, 22, 10, 255))
    if subtitle:
        f2 = _font(34)
        bb = d.textbbox((0, 0), subtitle, font=f2)
        x2 = (w - (bb[2] - bb[0])) // 2 - bb[0]
        d.text((x2, 172), subtitle, font=f2, fill=(232, 226, 210, 235), stroke_width=3, stroke_fill=(10, 12, 24, 220))
    ov = np.asarray(im).astype(np.float32) / 255.0
    _Caches['title'][key] = ov
    return ov


# ------------------------------------------------------------------ scenes
def backdrop(frame, pal='cold', t=0.0, moon=(960, 160, 0.9), stars_alpha=1.0, clouds=True, mtn=True, mtn_dx=0.0,
             moon_alpha=1.0, clouds_alpha=0.16, cloud_speed=1.0):
    sky, mtns, stars = _ensure_palette(pal)
    frame[:] = sky
    if stars_alpha > 0:
        tw = 0.72 + 0.28 * math.sin(t * 1.7)
        frame += stars * (stars_alpha * tw)
    if moon is not None:
        mx, my, ms = moon
        paste(frame, A['moon'], mx, my, scale=ms, alpha=moon_alpha)
    if clouds:
        for k in range(3):
            cx = ((k * 520 + t * (16 + 7 * k) * cloud_speed) % (W + 720)) - 360
            cy = 90 + 62 * k
            paste(frame, A['clouds'][k], cx, cy, scale=1.7 + 0.3 * k, alpha=clouds_alpha, rot=0)
    if mtn:
        paste(frame, mtns[0], -mtn_dx * 0.3, H - mtns[0].shape[0], scale=1.0, alpha=1.0, anchor='top-left')
        paste(frame, mtns[1], -mtn_dx, H - mtns[1].shape[0], scale=1.0, alpha=1.0, anchor='top-left')


def _apply_motion(el, t, lt, cx, cy, tilt, scale, alpha):
    m = el.get('motion', 'bob' if el.get('bob', True) else 'none') if el.get('motion') else ('none' if el.get('bob') is False else 'bob')
    amp = float(el.get('amp', 8.0)); freq = float(el.get('freq', 1.0 / BEAT)); phase = float(el.get('phase', 0.0))
    dx = dy = 0.0; tr = 0.0; sm = 1.0; am = 1.0
    if m in ('bob', 'float'):
        dy = amp * math.sin(2 * math.pi * freq * t + phase)
        if el.get('sway'): dx = float(el['sway']) * math.sin(2 * math.pi * freq * 0.5 * t + phase)
    elif m == 'sway':
        dx = amp * math.sin(2 * math.pi * freq * t + phase); dy = 0.35 * amp * math.cos(2 * math.pi * freq * t + phase)
        tr = amp * 0.35 * math.sin(2 * math.pi * freq * t + phase + 0.6)
    elif m == 'rise':
        ramp = max(1e-3, float(el.get('ramp', 1.2))); rise = float(el.get('rise', 46.0))
        e = min(1.0, lt / ramp); e = 1.0 - (1.0 - e) ** 3
        dy = rise * (1.0 - e) + amp * math.sin(2 * math.pi * freq * t + phase)
    elif m == 'spin':
        tr = float(el.get('spin', 60.0)) * lt
        dy = amp * math.sin(2 * math.pi * freq * t + phase)
    elif m == 'pulse':
        sm = 1.0 + 0.06 * math.sin(2 * math.pi * freq * t + phase)
    elif m == 'drift':
        vx = float(el.get('vx', 40.0)); dy = amp * math.sin(2 * math.pi * freq * t + phase)
        span = float(el.get('span', W + 260)); x0 = float(el.get('x0', cx - span / 2)); ph0 = float(el.get('x_phase', phase))
        dx = ((vx * t + ph0 * span) % span) - span / 2
        cx = float(el.get('origin_x', cx)) + dx
        dx = 0.0
    elif m == 'orbit':
        rx, ry = float(el.get('rx', 60.0)), float(el.get('ry', 20.0)); w0 = 2 * math.pi * freq
        dx = rx * math.cos(w0 * t + phase); dy = ry * math.sin(w0 * t + phase)
    elif m == 'dash':
        # horizontal dash across screen over `ramp` secs, repeated every `period` secs
        ramp = max(1e-3, float(el.get('ramp', 1.5))); period = float(el.get('period', 999.0))
        ph = (lt % period) / period * period
        if ph < ramp:
            e = ph / ramp; x_from = float(el.get('x_from', -260)); x_to = float(el.get('x_to', W + 260))
            cx = x_from + (x_to - x_from) * e
            am = min(1.0, e * 8, (1 - e) * 8)
        else:
            am = 0.0
        dy = amp * math.sin(2 * math.pi * freq * 2.2 * t + phase)
    if el.get('enter') is not None:
        ep = max(1e-3, float(el.get('enter_dur', 0.25))); e = min(1.0, lt / ep)
        am *= e
    if el.get('exit') is not None:
        xp = float(el['exit']); xd = float(el.get('exit_dur', 0.25)); e = max(0.0, min(1.0, (lt - (xp - xd)) / xd))
        am *= (1.0 - e)
    return cx + dx, cy + dy, tilt + tr, scale * sm, alpha * am


def draw_element(frame, el, t, lt):
    """Draw one plan element (head / prop / clip) with optional motion modifiers."""
    el = dict(el)
    kind = el.get('type')
    if not kind:
        if 'who' in el: kind = 'head'
        elif 'clip' in el: kind = 'clip'
        else: kind = 'prop'
    if 'motion' not in el and 'bob' not in el:
        el['bob'] = (kind != 'clip')
    # motion coordinates use base x/y
    bx, by = float(el.get('x', W / 2)), float(el.get('y', H / 2))
    tilt = float(el.get('tilt', 0.0)); size = float(el.get('size', 200)); alpha = float(el.get('alpha', 1.0))
    cx, cy, tilt, sm, alpha = _apply_motion(el, t, lt, bx, by, tilt, 1.0, alpha)
    if alpha <= 0.002: return
    if kind == 'head':
        put_head(frame, el['who'], el.get('expr', '0'), cx, cy, size * sm, alpha=alpha, tilt=tilt, glow=el.get('glow'),
                 glow_alpha=float(el.get('glow_alpha', 0.32)), glow_scale=float(el.get('glow_scale', 1.7)), flipx=bool(el.get('flipx')))
    elif kind == 'prop':
        put_sp(frame, el['name'], cx, cy, size * sm, alpha=alpha, tilt=tilt, flipx=bool(el.get('flipx')), glow=el.get('glow'),
               glow_alpha=float(el.get('glow_alpha', 0.3)), glow_scale=float(el.get('glow_scale', 1.8)), additive=bool(el.get('additive')))
    elif kind == 'clip':
        put_clip_card(frame, el['clip'], lt, cx, cy, target_w=el.get('w', el.get('width', 420)), target_h=el.get('h'),
                      tilt=tilt, glow=el.get('glow', 'gold'), glow_alpha=float(el.get('glow_alpha', 0.40)),
                      border_col=tuple(el.get('border_color', (0.95, 0.88, 0.72))), border=int(el.get('border', 7)),
                      loop=bool(el.get('loop', True)), alpha=alpha)
    else:
        raise ValueError(f'unknown element type {kind!r}')


def apply_fx_list(frame, fx_list, t, lt, seed=0):
    """Run declarative fx list (drawn after elements)."""
    fh, fw = frame.shape[:2]
    sx, sy = fw / 1280.0, fh / 720.0
    for j, fx in enumerate(fx_list or []):
        ty = fx.get('type')
        if ty == 'snow':
            snow(frame, t, n=int(fx.get('n', 60)), color=tuple(fx.get('color', (235, 244, 255))), alpha=float(fx.get('alpha', 0.75)),
                 speed=float(fx.get('speed', 55)) * sy, wind=float(fx.get('wind', 14)) * sx, seed=int(fx.get('seed', 3)), rmax=float(fx.get('rmax', 2.6)))
        elif ty == 'embers':
            a = fx.get('area')
            area = tuple(int(v * (sx if i % 2 == 0 else sy)) for i, v in enumerate(a)) if a else None
            embers(frame, t, n=int(fx.get('n', 46)), color=tuple(fx.get('color', (255, 190, 90))), alpha=float(fx.get('alpha', 0.85)),
                   speed=float(fx.get('speed', 70)) * sy, seed=int(fx.get('seed', 5)), area=area)
        elif ty == 'sparkles':
            a = fx.get('area')
            area = tuple(int(v * (sx if i % 2 == 0 else sy)) for i, v in enumerate(a)) if a else None
            sparkles(frame, t, n=int(fx.get('n', 26)), color=tuple(fx.get('color', (255, 226, 150))), seed=int(fx.get('seed', 11)),
                     alpha=float(fx.get('alpha', 0.9)), area=area)
        elif ty == 'rings':
            rings(frame, float(fx.get('cx', fw / 2)) * sx, float(fx.get('cy', fh / 2)) * sy, t, color=tuple(fx.get('color', (255, 210, 120))),
                  n=int(fx.get('n', 3)), r0=float(fx.get('r0', 70)) * sx, speed=float(fx.get('speed', 170)) * sx,
                  maxr=float(fx.get('maxr', 520)) * sx, thick=max(1, int(fx.get('thick', 4))), alpha=float(fx.get('alpha', 0.55)),
                  period=float(fx.get('period', 0.85)))
        elif ty == 'rays':
            rays(frame, float(fx.get('cx', fw / 2)) * sx, float(fx.get('cy', fh / 2)) * sy, t, color=tuple(fx.get('color', (255, 210, 120))),
                 n=int(fx.get('n', 14)), r0=float(fx.get('r0', 60)) * sx, r1=float(fx.get('r1', 700)) * sx,
                 thick=max(1, int(fx.get('thick', 14))), alpha=float(fx.get('alpha', 0.16)), speed=float(fx.get('speed', 0.25)))
        elif ty == 'bolt':
            fr = fx.get('from', [400, 300]); to = fx.get('to', [800, 420])
            rng = np.random.default_rng(int(fx.get('seed', seed + j)) + int(t * float(fx.get('flicker', 6.0))) * 7)
            pts = make_bolt(fr[0] * sx, fr[1] * sy, to[0] * sx, to[1] * sy, rng, jag=float(fx.get('jag', 26)) * sx,
                            segs=int(fx.get('segs', 7)))
            bolt(frame, pts, color=tuple(fx.get('color', (255, 236, 170))), alpha=float(fx.get('alpha', 0.9)),
                 thick=max(1, int(fx.get('thick', 3))))
        elif ty == 'rain':
            rain(frame, t, n=int(fx.get('n', 70)), color=tuple(fx.get('color', (150, 175, 210))), alpha=float(fx.get('alpha', 0.3)),
                 speed=float(fx.get('speed', 520)) * sy, slant=float(fx.get('slant', -6)) * sx, length=float(fx.get('length', 26)) * sy,
                 seed=fx.get('seed'))
        elif ty == 'glow':
            gname = fx.get('name', 'gold'); cx, cy = float(fx.get('cx', fw / 2)) * sx, float(fx.get('cy', fh / 2)) * sy
            sc = float(fx.get('scale', 1.0)); pulse = fx.get('pulse')
            al = float(fx.get('alpha', 0.45))
            if pulse: al *= 0.5 + 0.5 * (0.5 + 0.5 * math.sin(2 * math.pi * float(fx.get('pulse_freq', 4.0)) * t + float(fx.get('phase', 0.0))))
            _glow(frame, gname, cx, cy, sc * (fw / 1280.0), al)
        elif ty == 'vgrad':
            y0, y1 = fx.get('y0', 520), fx.get('y1', 720)
            vgrad(frame, int(y0 * sy), int(y1 * sy), tuple(fx.get('color', (40, 20, 60))), float(fx.get('a0', 0.0)), float(fx.get('a1', 0.8)))
        elif ty == 'spot':
            spot_cone(frame, float(fx.get('x_top', fw / 2)) * sx, float(fx.get('y_top', 0)) * sy,
                      float(fx.get('x_bot', fw / 2)) * sx, float(fx.get('y_bot', fh * 0.86)) * sy,
                      float(fx.get('w_bot', 560)) * sx, color=tuple(fx.get('color', (255, 220, 160))), alpha=float(fx.get('alpha', 0.22)))
        elif ty == 'disc':
            draw_glow_disc(frame, float(fx.get('cx', fw / 2)) * sx, float(fx.get('cy', fh / 2)) * sy, float(fx.get('r', 200)) * sx,
                           tuple(fx.get('color', (255, 200, 120))), alpha=float(fx.get('alpha', 0.35)), power=float(fx.get('power', 2.0)))
        else:
            raise ValueError(f'unknown fx type {ty!r}')


def register_scene(kind, fn):
    """Register a python scene renderer: fn(t, lt, sc, ctx) -> HxWx3 float32 frame."""
    _KINDS[kind] = fn


def _scene_custom(sc, t, lt, ctx):
    mod_path = sc.get('module'); func = sc.get('func')
    if mod_path and func:
        key = 'custommod_' + mod_path
        mod = ctx.get(key)
        if mod is None:
            spec = importlib.util.spec_from_file_location('mv_custom_scene', mod_path)
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            ctx[key] = mod
        fn = getattr(mod, func)
        return fn(t, lt, sc, ctx)
    name = sc.get('handler') or sc.get('name')
    if name not in _KINDS: raise KeyError(f'custom scene needs module+func or registered handler; got {name!r}')
    return _KINDS[name](t, lt, sc, ctx)


def _apply_elements(frame, sc, t, lt):
    els = list(sc.get('elements') or [])
    els += list(sc.get('props') or []) if False else []
    for key, typ in (('props', 'prop'), ('heads', 'head'), ('clips', 'clip')):
        for e in (sc.get(key) or []):
            e2 = dict(e); e2.setdefault('type', typ); els.append(e2)
    els.sort(key=lambda e: float(e.get('z', 0.0)))
    for el in els:
        draw_element(frame, el, t, lt)


def _front_fx(frame, sc, t, lt, seed):
    bg_fx = list(sc.get('bg_fx') or [])
    for sp in (sc.get('spots') or []):
        e = {'type': 'spot'}; e.update(sp); bg_fx.append(e)
    apply_fx_list(frame, bg_fx, t, lt, seed=seed)
    _apply_elements(frame, sc, t, lt)
    apply_fx_list(frame, sc.get('fx'), t, lt, seed=seed + 17)


def _scene_title(sc, t, lt, ctx):
    frame = np.zeros((H, W, 3), np.float32)
    intro = float(sc.get('crt_intro', 0.42))
    if t < intro and intro > 0:
        f = t / intro
        h = max(2, int(8 + (H * 0.70) * f ** 2))
        a = 0.4 + 0.6 * f
        yc = H * 0.46
        frame[:] += 0.015 * f
        line = np.exp(-((np.arange(H) - yc) / (h * 0.5 + 1e-6)) ** 4)[:, None, None] * a
        lineh = np.exp(-((np.arange(W) - W / 2) / (W * (0.15 + 0.65 * f))) ** 8)[None, :, None]
        frame += line * lineh * np.array([0.92, 0.95, 1.0], np.float32)
        return frame
    moon = sc.get('moon', (960, 170, 1.05))
    backdrop(frame, sc.get('palette', 'cold'), t, moon=tuple(moon) if moon is not None else None,
             clouds=bool(sc.get('clouds', True)), mtn=bool(sc.get('mountains', True)))
    # title overlay fade
    holder = float(sc.get('title_hold_until', sc.get('end', 5.2)))
    fi = float(sc.get('title_fade_in', 0.5)); fo = float(sc.get('title_fade_out', 0.4))
    alpha = min(1.0, max(0.0, (t - 0.5) / max(fi, 1e-3))) * min(1.0, max(0.0, (holder - t) / max(fo, 1e-3)))
    text = sc.get('title_text') or ctx['plan'].get('title_text')
    if text:
        ov = title_overlay(str(text), str(sc.get('subtitle_text', ctx['plan'].get('title_subtitle', ''))))
        paste(frame, ov, W // 2, float(sc.get('title_y', round(H * 318 / 720))), scale=1.0, alpha=alpha)
    _front_fx(frame, sc, t, lt, seed=101)
    return frame


def _scene_backdrop(sc, t, lt, kind, ctx):
    frame = np.zeros((H, W, 3), np.float32)
    pal = sc.get('palette', 'cold')
    if kind == 'curtain':
        pal2 = pal if pal not in ('cold',) or sc.get('palette') else 'red'
        backdrop(frame, pal2, t, moon=None, clouds=False, mtn=False, stars_alpha=0.0)
        vgrad(frame, 0, H, sc.get('curtain_color', (120, 12, 24)), float(sc.get('curtain_a0', 0.55)), 0.15)
        # vertical folds
        for k in range(10):
            x = int(W * (k + 0.5) / 10)
            add_lines(frame, lambda m, x=x: cv2.line(m, (x, 0), (x, H), 255, int(W * 0.02), cv2.LINE_AA),
                      (30, 4, 10), alpha=0.22, blur=12.0)
        if sc.get('spots', True):
            for sp in (sc.get('spot_list') or [[W * 0.30, -10, W * 0.30, H * 0.9, W * 0.34], [W * 0.70, -10, W * 0.70, H * 0.9, W * 0.34]]):
                spot_cone(frame, sp[0], sp[1], sp[2], sp[3], sp[4], color=tuple(sc.get('spot_color', (255, 226, 180))),
                          alpha=float(sc.get('spot_alpha', 0.20)))
    elif kind == 'tv':
        frame[:] = np.array(sc.get('tv_base', (12, 14, 22)), np.float32) / 255.0
        rng = np.random.default_rng(int(t * 30) + 7)
        n = rng.random((H // 4, W // 4)).astype(np.float32)
        n = cv2.resize(n, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        frame += n * float(sc.get('tv_static', 0.10)) * (0.65 + 0.35 * math.sin(t * 13.0))
        band_y = int((t * float(sc.get('tv_band_speed', 160)) * H / 720) % (H + 80)) - 40
        vgrad(frame, max(0, band_y - 40), min(H, band_y + 40), (220, 235, 255), 0.0, 0.08)
        for k in range(0, H, 4):
            frame[k:k + 1] *= 0.86
    else:
        moon_default = [960, 160, 0.9] if kind == 'night' else None
        moon = sc.get('moon', moon_default)
        backdrop(frame, pal, t, moon=tuple(moon) if moon is not None else None,
                 stars_alpha=float(sc.get('stars_alpha', 1.0)), clouds=bool(sc.get('clouds', True)),
                 mtn=bool(sc.get('mountains', True)), mtn_dx=float(sc.get('mtn_dx', 0.0)),
                 clouds_alpha=float(sc.get('clouds_alpha', 0.16)), cloud_speed=float(sc.get('cloud_speed', 1.0)))
    _front_fx(frame, sc, t, lt, seed=0)
    return frame


def render_scene(sc, t, lt, ctx):
    kind = sc.get('kind', 'night')
    if kind == 'custom':
        return _scene_custom(sc, t, lt, ctx)
    if kind in _KINDS:
        return _KINDS[kind](t, lt, sc, ctx)
    if kind == 'title':
        return _scene_title(sc, t, lt, ctx)
    if kind in ('night', 'stage', 'curtain', 'tv'):
        return _scene_backdrop(sc, t, lt, kind, ctx)
    raise ValueError(f'unknown scene kind {kind!r}')


# ------------------------------------------------------------------ global fx / prepare / render
def _apply_global_fx(frame, t, cut_times, fxcfg, plan, ctx):
    """Vignette + scanline + grain + shake + cut static + flash + strobe + fades."""
    fh, fw = frame.shape[:2]
    fxcfg = fxcfg or {}
    # shake
    for item in fxcfg.get('shakes') or []:
        ts, dur, amp = float(item[0]), float(item[1]), float(item[2])
        if ts <= t < ts + dur:
            f = 1 - (t - ts) / dur
            rng = np.random.default_rng(int(t * 47))
            dx = rng.uniform(-1, 1) * amp * f * fw / 1280.0; dy = rng.uniform(-1, 1) * amp * f * fh / 720.0
            M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
            frame = cv2.warpAffine(frame, M, (fw, fh), borderMode=cv2.BORDER_REFLECT)
            break
    vig = float(fxcfg.get('vignette', 0.42))
    if vig > 0:
        if 'vignette' not in A or A['vignette'].shape[0] != fh or A['vignette'].shape[1] != fw:
            yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
            r = np.sqrt(((xx - fw / 2) / (fw / 2)) ** 2 + ((yy - fh / 2) / (fh / 2)) ** 2) / math.sqrt(2)
            A['vignette'] = (1.0 - vig * np.clip(r, 0, 1) ** 2.1)[..., None].astype(np.float32)
        frame = frame * A['vignette']
    scan = float(fxcfg.get('scanlines', 0.07))
    if scan > 0:
        sc = np.ones((fh, 1, 1), np.float32)
        step = max(1, int(round(2 * fh / 720.0)))
        sc[::step] = 1.0 - scan
        frame = frame * sc
    grain = float(fxcfg.get('grain', 0.012))
    if grain > 0:
        g = A['grain_rng'].standard_normal((max(2, fh // 2), max(2, fw // 2))).astype(np.float32)
        g = cv2.resize(g, (fw, fh), interpolation=cv2.INTER_LINEAR)[..., None]
        frame = frame + g * grain
    # cut static
    cs = float(fxcfg.get('cut_static', 0.10))
    if cs > 0:
        skip = set(round(float(x), 3) for x in (fxcfg.get('static_skip_cuts') or []))
        for ct in cut_times:
            if ct <= 0.3 or round(float(ct), 3) in skip: continue
            if 0 <= t - ct < cs:
                a = 1 - (t - ct) / cs
                rng = np.random.default_rng(int(t * 1000))
                n = rng.random((max(2, fh // 2), max(2, fw // 2))).astype(np.float32)
                n = cv2.resize(n, (fw, fh))[..., None]
                mask = (n > 0.955).astype(np.float32) * 0.55 * a
                frame = frame + mask
                break
    # flashes
    for item in fxcfg.get('flashes') or []:
        ts, amp = float(item[0]), float(item[1])
        if ts <= t < ts + 0.35:
            a = amp * math.exp(-(t - ts) / 0.09)
            frame = frame * (1 - a) + a
    # strobes
    for st in fxcfg.get('strobes') or []:
        a0, a1 = float(st['start']), float(st['end'])
        if a0 <= t < a1:
            period = float(st.get('period', 0.145)); ph = int((t - a0) / period) % 2
            cols = st.get('colors', [[0.85, 0.12, 0.10], [0.12, 0.25, 0.85]])
            col = np.array(cols[ph % len(cols)], np.float32)
            mix = float(st.get('mix', 0.16)); bars = float(st.get('bars', 0.25)); bh = int(st.get('bar_h', 90) * fh / 720.0)
            frame = frame * (1 - mix) + col[None, None, :] * mix
            if bars > 0:
                frame[:bh] += col * bars; frame[fh - bh:] += col * bars
    # fades
    fin = float(fxcfg.get('fade_in', 0.06))
    if fin > 0 and t < fin:
        frame = frame * max(0.0, t / fin)
    fo = fxcfg.get('fade_out')
    if fo:
        fs, fd = float(fo.get('start', 0)), float(fo.get('dur', 1.0))
        if t > fs:
            frame = frame * max(0.0, 1.0 - (t - fs) / fd)
    return np.clip(frame, 0, 1)


def prepare(plan):
    """Validate/build runtime for a plan dict. Internals always render at 1280x720 design units;
    plan width/height (default 1280x720) set the OUTPUT resolution (downscaled on write)."""
    global OUT_W, OUT_H
    configure(1280, 720, int(plan.get('fps', 30)))
    OUT_W = int(plan.get('width', 1280)); OUT_H = int(plan.get('height', 720))
    scenes = []
    for sc in plan.get('scenes', []):
        s = dict(sc)
        s['start'] = float(s['start']); s['end'] = float(s['end'])
        if s['end'] <= s['start']: raise ValueError(f"scene end<=start: {s.get('kind')} [{s['start']},{s['end']}]")
        s.setdefault('kind', 'night')
        scenes.append(s)
    scenes.sort(key=lambda x: x['start'])
    for a, b in zip(scenes, scenes[1:]):
        if b['start'] < a['end'] - 1e-6:
            raise ValueError(f"overlapping scenes {a['start']}-{a['end']} and {b['start']}-{b['end']}")
    init_assets(plan)
    total = float(plan.get('duration', max(s['end'] for s in scenes) if scenes else 0))
    plan = dict(plan); plan['scenes'] = scenes; plan['duration'] = total
    ctx = {'plan': plan, 'scenes': scenes, 'cut_times': [s['start'] for s in scenes[1:]],
           'fx': plan.get('fx') or {}, 'total': total}
    return ctx


def find_scene(ctx, t):
    L = ctx['scenes']
    for sc in L:
        if sc['start'] <= t < sc['end']:
            return sc
    # hold last frame / first frame outside bounds
    if t < L[0]['start']: return L[0]
    return L[-1]


def render_frame_full(t, ctx):
    """Render one frame at absolute time t at the 1280x720 design resolution -> uint8 RGB."""
    plan = ctx['plan']; sc = find_scene(ctx, t); lt = t - sc['start']
    frame = render_scene(sc, t, lt, ctx)
    frame = np.asarray(frame, np.float32)
    if frame.shape[:2] != (H, W):
        frame = cv2.resize(frame, (W, H))
    frame = _apply_global_fx(frame, t, ctx['cut_times'], ctx['fx'], plan, ctx)
    composite_sub(frame, t)
    return (np.clip(frame, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def render_frame(t, ctx):
    """Render one frame at absolute time t -> uint8 (OUT_H, OUT_W, 3) RGB (plan output size)."""
    return _fit_out(render_frame_full(t, ctx))


def _fit_out(fr):
    if OUT_W != W or OUT_H != H:
        fr = cv2.resize(fr, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    return fr


def render_still(t, ctx, out_path):
    fr = render_frame(t, ctx)
    Image.fromarray(fr).save(out_path, quality=90)


# ------------------------------------------------------------------ CLI
def _ffmpeg_mux(video, audio, out, start=0.0, dur=None, audio_filter=None, volume_db=None):
    cmd = ['ffmpeg', '-v', 'error', '-y']
    if start and start > 0: cmd += ['-ss', f'{start:.3f}']
    cmd += ['-i', video]
    if start and start > 0: cmd += ['-ss', f'{start:.3f}']
    cmd += ['-i', audio]
    if dur is not None: cmd += ['-t', f'{dur:.3f}']
    af = audio_filter if audio_filter is not None else 'apad'
    if volume_db is not None and abs(float(volume_db)) > 1e-6:
        af = (af + ',' if af else '') + f'volume={float(volume_db):+.2f}dB'
    cmd += ['-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-af', af, '-shortest',
            '-c:a', 'aac', '-b:a', '256k', '-ar', '44100', '-movflags', '+faststart', out]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0:
        raise RuntimeError('audio mux failed: ' + r.stderr[-600:])


def main(argv=None):
    ap = argparse.ArgumentParser(description='Procedural stage-MV renderer (plan.json -> mp4 / stills)')
    ap.add_argument('--plan', help='plan JSON file')
    ap.add_argument('--stills', default='', help='comma separated absolute seconds, write JPG stills')
    ap.add_argument('--outdir', default='stills', help='still output dir')
    ap.add_argument('--out', default='', help='output mp4 (silent unless --audio)')
    ap.add_argument('--start', type=float, default=0.0)
    ap.add_argument('--end', type=float, default=None)
    ap.add_argument('--width', type=int, default=None)
    ap.add_argument('--height', type=int, default=None)
    ap.add_argument('--fps', type=int, default=None)
    ap.add_argument('--audio', default='', help='optional audio file to mux (AAC 256k, apad+shortest)')
    ap.add_argument('--audio-filter', default=None, help='override audio af chain (default apad)')
    ap.add_argument('--audio-volume-db', type=float, default=None)
    ap.add_argument('--crf', type=int, default=18)
    ap.add_argument('--preset', default='medium')
    ap.add_argument('--list-assets', action='store_true', help='print palettes/props/glows and exit')
    a = ap.parse_args(argv)
    if a.list_assets:
        print('palettes:', ', '.join(PALS))
        print('glows:', ', '.join(GLOWS))
        print('props:', ', '.join(build_sprites().keys()))
        print('scene kinds: title, night, stage, curtain, tv, custom')
        return 0
    if not a.plan:
        ap.error('--plan is required (or use --list-assets)')
    plan = json.load(open(a.plan, encoding='utf-8'))
    if a.width: plan['width'] = a.width
    if a.height: plan['height'] = a.height
    if a.fps: plan['fps'] = a.fps
    ctx = prepare(plan)
    total = ctx['total']
    if a.stills:
        os.makedirs(a.outdir, exist_ok=True)
        for s in a.stills.split(','):
            t = float(s)
            render_still(t, ctx, os.path.join(a.outdir, f'still_{t:06.2f}.jpg'))
            print('still', t, flush=True)
        return 0
    if not a.out:
        ap.error('--out is required to render video')
    end = float(a.end) if a.end is not None else total
    n0 = int(round(a.start * FPS)); n1 = int(round(min(end, total) * FPS))
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    silent = a.out
    tmp_video = None
    if a.audio:
        base, ext = os.path.splitext(a.out)
        tmp_video = base + '.video_only' + (ext or '.mp4')
        silent = tmp_video
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{OUT_W}x{OUT_H}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-preset', a.preset,
           '-crf', str(a.crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', silent]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for fi in range(n0, n1):
        t = fi / FPS
        fr = render_frame(t, ctx)
        p.stdin.write(fr.tobytes())
        if (fi - n0) % 300 == 0:
            el = time.time() - t0
            print(f'frame {fi - n0}/{n1 - n0} t={t:.1f} elapsed {el:.1f}s ({(fi - n0) / max(el, 0.01):.1f} fps)', flush=True)
    p.stdin.close(); p.wait()
    if p.returncode != 0:
        raise SystemExit(f'ffmpeg encode failed rc={p.returncode}')
    if a.audio:
        dur = (n1 - n0) / FPS
        _ffmpeg_mux(silent, a.audio, a.out, start=a.start if a.start > 0 else 0.0, dur=dur if (n0 != 0 or n1 != int(round(total * FPS))) else None,
                    audio_filter=a.audio_filter, volume_db=a.audio_volume_db)
        try: os.remove(silent)
        except OSError: pass
        silent = a.out
    print('DONE', silent, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
