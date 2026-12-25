#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-voice vocal-to-instrument & YTPMV rhythmic sampler engine.

Turns iconic short vocal clips into playable musical instruments inspired by
top-tier Bilibili YTPMV / 音MAD arrangements (e.g., multi-layer counterpoint,
lead wavetables, transient-preserving stabs/plucks, ping-pong 16th-note arps,
detuned chord pads, and sub-octave vocal basslines).

Five synthesis modes (--mode):
  lead   Glottal-phase loop wavetable lead (scoop, legato bend, delayed vibrato, drive/EQ).
  stab   Transient-preserving one-shot pitched hit/pluck (keeps unvoiced attack 1x,
         applies P-center pre-shift so vowel peak lands squarely on the beat).
  pluck  Alias of stab with snappier decay envelope.
  arp    Rapid rhythmic re-trigger with tight attack/decay and alternating L/R ping-pong pan.
  chord  3-voice detuned stereo stack ([-7, 0, +7] cents or explicit chord_intervals).
  bass   Sub-octave formant-lowered warm vocal bassline centered in mono (60-750 Hz).

Three input drivers:
  --music        Auto-extract melody from backing track (HPSS + bandpass + pYIN + scale snap).
  --arrangement  Multi-track JSON score (bpm + beat or seconds, per-track preset/mode/pan/reverb,
                 vocal ducking via groups_json, and optional four-on-the-floor sidechain pumping).
  --midi         Built-in zero-dependency pure-Python Standard MIDI File (SMF 0/1) parser.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

SR = 44100


def _ensure_audio_deps():
    try:
        import numpy  # noqa: F401
        import pyworld  # noqa: F401
        import scipy  # noqa: F401
        import soundfile  # noqa: F401
    except Exception:
        cands = [
            os.environ.get("OTTO_PYWORLD_PY", ""),
            "D:/program/videomake/tts_eval/venv/Scripts/python.exe",
        ]
        for py in cands:
            if py and os.path.exists(py) and Path(py).resolve() != Path(sys.executable).resolve():
                raise SystemExit(subprocess.run([py, str(Path(__file__).resolve()), *sys.argv[1:]]).returncode)
        raise


def _skill_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_presets_path() -> Path | None:
    p = _skill_root() / "assets" / "instrument_presets.json"
    return p if p.exists() else None


def load_presets(presets_json: str = "") -> dict:
    path = Path(presets_json) if presets_json else _default_presets_path()
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data.get("presets", data) if isinstance(data, dict) else {}


def resolve_sample_path(preset: dict, override_path: str = "", base_dir: Path | None = None) -> str:
    if override_path:
        return override_path
    root = base_dir or _skill_root()
    cands = []
    if preset.get("sample"):
        cands.append(preset["sample"])
    for fb in preset.get("fallback_samples", []) or []:
        cands.append(fb)
    if preset.get("fallback_sample"):
        cands.append(preset["fallback_sample"])
    for c in cands:
        p = Path(c)
        if not p.is_absolute():
            p = root / p
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"No sample file found for preset '{preset.get('name', '?')}': tried {cands}")


# --- DSP helpers ---

def _filt(y, cut, kind="lowpass", n=2):
    import numpy as np
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(n, cut, btype=kind, fs=SR, output="sos"), y, axis=0).astype(np.float32)


def _band_c(y, a, b, n=2):
    lo = max(20.0, min(float(a), SR * 0.45))
    hi = max(lo + 40.0, min(float(b), SR * 0.48))
    return _filt(y, [lo, hi], "bandpass", n=n)


def _bp_zp(x, lo, hi, order=2):
    from scipy.signal import butter, sosfiltfilt
    lo_c = max(20.0, min(float(lo), SR * 0.45))
    hi_c = max(lo_c + 40.0, min(float(hi), SR * 0.48))
    return sosfiltfilt(butter(order, [lo_c, hi_c], btype="band", fs=SR, output="sos"), x, axis=0)


def _unit(x):
    import numpy as np
    return x / (np.sqrt(np.mean(x * x)) + 1e-7)


def _rms_db(x):
    import numpy as np
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12))


def _load_mono(path: str):
    import numpy as np
    import soundfile as sf
    import librosa
    raw, sr = sf.read(path, dtype="float32")
    if raw.ndim > 1:
        raw = raw.mean(axis=1)
    if sr != SR:
        raw = librosa.resample(raw, orig_sr=sr, target_sr=SR).astype(np.float32)
    return raw


def _reverb_ir(dur=1.1, decay=3.8, lo=320.0, hi=5600.0, seed=41):
    import numpy as np
    r = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    ir = r.standard_normal(n) * np.exp(-decay * t)
    fi = min(n, int(0.010 * SR))
    if fi > 1:
        ir[:fi] *= np.linspace(0.0, 1.0, fi)
    ir = _bp_zp(ir, lo, hi, 2)
    return ir / (np.sqrt(np.sum(ir ** 2)) + 1e-12)


def _pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power stereo panning for pan in [-1, 1]."""
    import math
    p = max(-1.0, min(1.0, float(pan)))
    ang = (p + 1.0) * 0.25 * math.pi
    return math.cos(ang), math.sin(ang)


def _apply_tone(y, profile: dict, mode: str):
    import numpy as np
    if mode == "bass":
        y = _filt(y, float(profile.get("hp_hz", 55.0)), "highpass")
        y = _filt(y, float(profile.get("lp_hz", 750.0)), "lowpass", n=3)
        drive = float(profile.get("drive", 1.15))
        if drive > 1.0:
            y = 0.72 * y + 0.35 * np.tanh(y * drive)
        return _unit(y)
    hp = float(profile.get("hp_hz", 180.0))
    y = _unit(_filt(y, hp, "highpass"))
    drive = float(profile.get("drive", 1.18))
    if drive > 1.0:
        y = 0.70 * y + 0.55 * np.tanh(y * drive + float(profile.get("asym", 0.08)))
    p_lo, p_hi = profile.get("presence_band", [1100.0, 3600.0])
    p_amt = float(profile.get("presence_amt", 1.15))
    air_amt = float(profile.get("air_amt", 0.22))
    y = y + p_amt * _band_c(y, p_lo, p_hi) + air_amt * _band_c(y, 3200.0, 6200.0)
    bp_lo, bp_hi = profile.get("bp_hz", [240.0, 7200.0])
    y = _band_c(y, bp_lo, bp_hi)
    return _unit(y)


# --- Standard MIDI File (Type 0 / 1) parser (zero external deps) ---

def _read_vlq(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def parse_midi_notes(midi_path: str, track_idx: int | None = None) -> tuple[list[list], float]:
    """Parse SMF Type 0/1 notes into [[start_s, end_s, midi, vel], ...] sorted by start."""
    data = Path(midi_path).read_bytes()
    if data[:4] != b"MThd":
        raise ValueError(f"Not a valid MIDI file: {midi_path}")
    hdr_len = struct.unpack(">I", data[4:8])[0]
    fmt, n_tracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE MIDI timecode division is not supported")
    tpq = float(division)
    pos = 8 + hdr_len
    tempos = [(0, 500000)]  # (tick, us_per_quarter) default 120 BPM
    raw_tracks = []
    for _ in range(n_tracks):
        if pos + 8 > len(data) or data[pos:pos + 4] != b"MTrk":
            break
        tlen = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        trk = data[pos + 8:pos + 8 + tlen]
        pos += 8 + tlen
        tp = 0
        tick = 0
        running = 0
        active: dict[tuple[int, int], list[tuple[int, int]]] = {}
        ev_notes = []
        while tp < len(trk):
            delta, tp = _read_vlq(trk, tp)
            tick += delta
            if tp >= len(trk):
                break
            status = trk[tp]
            if status & 0x80:
                tp += 1
                if status < 0xF0:
                    running = status
            else:
                status = running
            if status == 0xFF:
                meta_type = trk[tp]
                tp += 1
                mlen, tp = _read_vlq(trk, tp)
                payload = trk[tp:tp + mlen]
                tp += mlen
                if meta_type == 0x51 and mlen == 3:
                    us = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                    tempos.append((tick, max(1, us)))
            elif status in (0xF0, 0xF7):
                slen, tp = _read_vlq(trk, tp)
                tp += slen
            else:
                cmd = status & 0xF0
                ch = status & 0x0F
                if cmd in (0xC0, 0xD0):
                    tp += 1
                else:
                    d1 = trk[tp]
                    d2 = trk[tp + 1]
                    tp += 2
                    if cmd == 0x90 and d2 > 0:
                        active.setdefault((ch, d1), []).append((tick, d2))
                    elif cmd == 0x80 or (cmd == 0x90 and d2 == 0):
                        stack = active.get((ch, d1))
                        if stack:
                            st_t, vel = stack.pop(0)
                            if tick > st_t:
                                ev_notes.append((st_t, tick, d1, vel / 127.0))
        raw_tracks.append(ev_notes)

    tempos.sort(key=lambda x: x[0])

    def tick_to_s(tk: int) -> float:
        sec = 0.0
        prev_t = 0
        us = 500000
        for mt, mus in tempos:
            if mt >= tk:
                break
            sec += (mt - prev_t) * (us / 1e6) / tpq
            prev_t = mt
            us = mus
        sec += (tk - prev_t) * (us / 1e6) / tpq
        return sec

    bpm = 60e6 / tempos[0][1]
    selected = []
    if track_idx is not None:
        if 0 <= track_idx < len(raw_tracks):
            selected = raw_tracks[track_idx]
    else:
        for trk_notes in raw_tracks:
            selected.extend(trk_notes)
    notes = [[round(tick_to_s(s), 4), round(tick_to_s(e), 4), int(m), round(float(max(0.15, v)), 3)]
             for s, e, m, v in selected]
    notes.sort(key=lambda x: (x[0], x[2]))
    return notes, round(bpm, 2)


# --- Melody extraction from backing track ---

def extract_notes(music_path: str, scale_pcs: list[int], passing_pcs: list[int] | None = None,
                  fmin_note: str = "G4", fmax_note: str = "G6", bp_lo: float = 480.0, bp_hi: float = 2900.0):
    import numpy as np
    import librosa
    from scipy.signal import butter, sosfiltfilt
    from scipy.ndimage import median_filter
    y = _load_mono(music_path)
    y22 = librosa.resample(y.astype(np.float32), orig_sr=SR, target_sr=22050)
    y_harm, _ = librosa.effects.hpss(y22, margin=2.0)
    y_bp = sosfiltfilt(butter(4, [bp_lo, bp_hi], btype="band", fs=22050, output="sos"), y_harm).astype(np.float32)
    hop = 256
    f0, voiced, prob = librosa.pyin(
        y_bp, fmin=librosa.note_to_hz(fmin_note), fmax=librosa.note_to_hz(fmax_note),
        sr=22050, frame_length=2048, hop_length=hop,
    )
    times = librosa.frames_to_time(np.arange(len(f0)), sr=22050, hop_length=hop)
    rms = librosa.feature.rms(y=y_bp, frame_length=2048, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(rms + 1e-9)
    min_thr = max(float(np.percentile(rms_db, 35)) + 5.0, float(np.percentile(rms_db, 95)) - 22.0)
    valid = voiced & np.isfinite(f0) & (prob >= 0.12) & (rms_db >= min_thr)
    q_midi = np.full(len(f0), -1, dtype=int)
    for i in np.flatnonzero(valid):
        mv = 69.0 + 12.0 * np.log2(f0[i] / 440.0)
        allowed = (scale_pcs + (passing_pcs or [])) if float(prob[i]) >= 0.45 else scale_pcs
        oct_b = np.floor(mv / 12.0) * 12.0
        cands = [oct_b + o + p for o in (-12, 0, 12) for p in allowed]
        m = int(round(min(cands, key=lambda c: abs(c - mv))))
        while m > 84:
            m -= 12
        while m < 60:
            m += 12
        q_midi[i] = m
    q_filt = q_midi.copy()
    iv = np.flatnonzero(q_midi >= 0)
    if len(iv) >= 5:
        q_filt[iv] = median_filter(q_midi[iv], size=5, mode="nearest")
    dt = hop / 22050.0
    notes = []
    i = 0
    while i < len(q_filt):
        if q_filt[i] < 0:
            i += 1
            continue
        m = int(q_filt[i])
        j = i + 1
        while j < len(q_filt) and q_filt[j] == m:
            j += 1
        if (j - i) * dt >= 0.070:
            notes.append([
                round(float(times[i]), 3),
                round(float(times[min(j, len(times) - 1)]), 3),
                m,
                round(float(np.median(rms[i:j])), 5),
            ])
        i = j
    merged = []
    for n in notes:
        if merged and merged[-1][2] == n[2] and (n[0] - merged[-1][1]) < 0.045:
            merged[-1][1] = n[1]
            merged[-1][3] = round((merged[-1][3] + n[3]) * 0.5, 5)
        else:
            merged.append(n)
    if merged:
        a_ref = float(np.percentile([n[3] for n in merged], 90)) + 1e-9
        for n in merged:
            n[3] = round(float(np.clip(n[3] / a_ref, 0.30, 1.05)), 3)
    return merged


# --- Voice Instrument Engine ---

class VocalInstrument:
    """Turn any short vocal recording into a multi-mode playable instrument."""

    def __init__(self, sample_path: str, preset: dict | None = None,
                 slices: list | None = None, stab_slice: list | None = None):
        import numpy as np
        import pyworld as pw
        self.sample_path = sample_path
        self.preset = preset or {}
        self.raw = _load_mono(sample_path)
        self.profile = self.preset.get("tone", {})
        self.slices = slices or self.preset.get("slices") or [[0.0, len(self.raw) / SR]]
        self.stab_slice = stab_slice or self.preset.get("stab_slice") or self.slices[0]
        self._wavetables = None
        self._stab_data = None
        self._pw = pw
        self._np = np

    def _build_wavetables(self):
        if self._wavetables is not None:
            return self._wavetables
        np, pw = self._np, self._pw
        hp = float(self.preset.get("extract_hp_hz", 160.0))
        x = _band_c(self.raw.astype(np.float32), hp, 12200.0).astype(np.float64)
        f_floor = float(self.preset.get("f0_floor", 90.0))
        f_ceil = float(self.preset.get("f0_ceil", 800.0))
        tables = []
        for sl in self.slices:
            start = float(sl[0])
            end = min(float(sl[1]), len(x) / SR)
            if end - start < 0.06:
                continue
            loop = float(sl[2]) if len(sl) >= 3 and sl[2] is not None else (start + 0.32 * (end - start))
            a, b = round(start * SR), round(end * SR)
            w = np.ascontiguousarray(x[a:b], dtype=np.float64)
            f, t = pw.harvest(w, SR, f0_floor=f_floor, f0_ceil=f_ceil, frame_period=2.5)
            f = pw.stonemask(w, f, t, SR)
            ok = f > f_floor * 0.9
            if ok.sum() < 4:
                f, t = pw.dio(w, SR, f0_floor=f_floor, f0_ceil=f_ceil, frame_period=2.5)
                f = pw.stonemask(w, f, t, SR)
                ok = f > f_floor * 0.9
            if ok.sum() < 3:
                continue
            med_f = float(np.median(f[ok]))
            # Smooth out wild octave outliers
            good = ok & (f > med_f * 0.55) & (f < med_f * 1.85)
            if good.sum() < 3:
                good = ok
            freq = np.interp(np.arange(len(w)) / SR, t[good], f[good])
            phase = np.cumsum(freq) / SR
            l_rel = max(0.0, min(end - start - 0.02, loop - start))
            l_idx = min(len(phase) - 1, max(0, round(l_rel * SR)))
            total_cyc = float(phase[-1] - phase[l_idx])
            if total_cyc >= 10:
                cycles = int(total_cyc) - 4
                fade_cyc = 4
            else:
                # Short vocal burst: use the central 55% of cycles for looping
                all_cyc = float(phase[-1])
                cycles = max(2, int(all_cyc * 0.55))
                fade_cyc = max(1, min(3, cycles // 2))
            p = np.arange(0.0, max(1.0, phase[-1] - 0.05), 1.0 / 128.0)
            lut = np.interp(p, phase, w)
            length = max(128, min(len(lut) - 128, cycles * 128))
            fade = min(length // 2, fade_cyc * 128)
            if fade > 8 and len(lut) > fade + length:
                g = np.linspace(0.0, 1.0, fade)
                lut[-fade:] = lut[-fade:] * (1.0 - g) + lut[-fade - length:-length] * g
            tables.append((lut.astype(np.float32), int(length), med_f))
        if not tables:
            raise RuntimeError(f"Could not extract any voiced wavetable from {self.sample_path} slices={self.slices}")
        self._wavetables = tables
        return tables

    def _build_stab_data(self):
        if self._stab_data is not None:
            return self._stab_data
        np, pw = self._np, self._pw
        sl = self.stab_slice
        start = float(sl[0])
        end = min(float(sl[1]), len(self.raw) / SR)
        a, b = round(start * SR), round(end * SR)
        seg = np.ascontiguousarray(self.raw[a:b], dtype=np.float64)
        seg = _filt(seg, float(self.profile.get("hp_hz", 90.0)), "highpass").astype(np.float64)
        f_floor = float(self.preset.get("f0_floor", 90.0))
        f_ceil = float(self.preset.get("f0_ceil", 900.0))
        fp = 5.0
        f0, t = pw.harvest(seg, SR, f0_floor=f_floor, f0_ceil=f_ceil, frame_period=fp)
        f0 = pw.stonemask(seg, f0, t, SR)
        sp = pw.cheaptrick(seg, f0, t, SR)
        ap = pw.d4c(seg, f0, t, SR)
        # Locate consonant/attack split point
        att_end = self.preset.get("attack_end")
        if att_end is not None:
            v0_rel = max(0.0, min(end - start - 0.04, float(att_end) - start))
        else:
            fr = np.linspace(0.0, SR / 2.0, sp.shape[1])
            mid_ap = np.clip(ap[:, (fr >= 300.0) & (fr <= 3000.0)].mean(axis=1), 0.0, 1.0)
            v_ok = (f0 > 0) & (mid_ap < 0.65)
            idx = np.flatnonzero(v_ok)
            if len(idx) >= 3:
                runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
                r0 = next((r for r in runs if len(r) >= 3), runs[0])
                v0_rel = float(t[r0[0]])
            else:
                v0_rel = 0.0
        # Keep voiced frame reference median F0
        v_mask = (f0 > 0) & (t >= v0_rel)
        if not np.any(v_mask):
            v_mask = f0 > 0
        med_f0 = float(np.median(f0[v_mask])) if np.any(v_mask) else 261.63
        self._stab_data = dict(
            seg=seg, f0=f0, t=t, sp=sp, ap=ap, fp=fp,
            v0_rel=v0_rel, med_f0=med_f0, dur=end - start,
        )
        return self._stab_data

    def synth_lead(self, midi_n: int, dur: float, idx: int = 0, bend: float = 0.0,
                   mode: str = "lead"):
        np = self._np
        tables = self._build_wavetables()
        lut, length, _ = tables[idx % len(tables)]
        if mode == "bass":
            midi_use = int(midi_n) - 12
            while midi_use > 55:
                midi_use -= 12
            while midi_use < 33:
                midi_use += 12
        else:
            midi_use = int(midi_n)
        d = max(0.045, float(dur))
        n_samp = max(1, round(d * SR))
        v = np.arange(n_samp) / SR
        off = d - v
        scoop = float(self.profile.get("onset_scoop_st", -1.2))
        vib_st = float(self.profile.get("vibrato_st", 0.12 if mode == "lead" else 0.04))
        vib_hz = float(self.profile.get("vibrato_hz", 5.8))
        if mode == "bass":
            scoop = -0.35
            vib_st = 0.0
        elif mode == "arp":
            scoop = -0.6
            vib_st = 0.0
        elif mode == "chord":
            scoop = -0.25
            vib_st = 0.08
        shape = scoop * np.exp(-v / 0.015)
        if vib_st > 0.0:
            shape += vib_st * np.sin((vib_hz + 0.25 * (idx % 3)) * 2.0 * np.pi * v) * np.clip((v - 0.075) / 0.09, 0.0, 1.0)
        if mode == "lead":
            shape += 0.18 * np.exp(-((v - 0.048) / 0.025) ** 2) - 0.55 * np.exp(-off / 0.018)
        if bend:
            shape += float(bend) * np.exp(-((v - 0.080) / 0.028) ** 2)
        phase = np.cumsum(440.0 * 2.0 ** ((midi_use - 69.0 + shape) / 12.0)) * 128.0 / SR
        ii = phase.astype(int)
        fract = phase - ii
        lut_len = len(lut)
        j0 = np.where(ii < lut_len, ii, lut_len - length + (ii - lut_len) % length)
        j1 = np.where(ii + 1 < lut_len, ii + 1, lut_len - length + (ii + 1 - lut_len) % length)
        y = (1.0 - fract) * lut[j0] + fract * lut[j1]
        y = _apply_tone(y, self.profile, mode)
        if mode == "arp":
            decay_s = float(self.profile.get("arp_decay_s", max(0.055, d * 0.55)))
            env = np.exp(-v / max(0.03, decay_s))
            att = np.clip(v / 0.003, 0.0, 1.0)
            rel = np.clip(off / min(0.015, d * 0.25), 0.0, 1.0)
        elif mode == "chord":
            env = 1.0
            att = np.clip(v / min(0.022, d * 0.25), 0.0, 1.0)
            rel = np.clip(off / min(0.065, d * 0.35), 0.0, 1.0)
        elif mode == "bass":
            env = 0.85 + 0.25 * np.exp(-v / 0.065)
            att = np.clip(v / 0.005, 0.0, 1.0)
            rel = np.clip(off / min(0.028, d * 0.30), 0.0, 1.0)
        else:
            env = (0.94 + 0.16 * np.exp(-v / 0.085)) * (1.0 + 0.03 * np.sin(v * 33.0))
            att = np.clip(v / 0.006, 0.0, 1.0)
            rel = np.clip(off / min(0.040, d * 0.35), 0.0, 1.0)
        return (y * env * att * rel).astype(np.float32)

    def synth_stab(self, midi_n: int, dur: float, pluck: bool = False) -> tuple:
        """Return (mono_wave, pcenter_offset_s). Keeps consonant attack at 1x speed."""
        np, pw = self._np, self._pw
        sd = self._build_stab_data()
        target_hz = 440.0 * 2.0 ** ((float(midi_n) - 69.0) / 12.0)
        f0_src = sd["f0"]
        sp_src = sd["sp"]
        ap_src = sd["ap"]
        t_src = sd["t"]
        v0_rel = sd["v0_rel"]
        med_f0 = sd["med_f0"]
        src_dur = sd["dur"]
        # Desired total duration includes consonant lead-in
        d = max(0.07, float(dur))
        body_need = max(0.04, d - v0_rel * 0.5)
        n_frames = max(6, int(round((v0_rel + body_need) * 1000.0 / sd["fp"])))
        src_pos = np.empty(n_frames, dtype=np.float64)
        n_att = int(round(v0_rel * 1000.0 / sd["fp"]))
        dt_s = sd["fp"] / 1000.0
        for k in range(n_frames):
            if k < n_att:
                src_pos[k] = min(src_dur - dt_s, k * dt_s)
            else:
                rel_t = (k - n_att) * dt_s
                tail_len = max(0.04, src_dur - v0_rel)
                if rel_t <= tail_len * 0.90:
                    src_pos[k] = v0_rel + rel_t
                else:
                    # Gentle ping-pong inside stable middle of voiced body
                    m0 = v0_rel + 0.18 * tail_len
                    m1 = v0_rel + 0.85 * tail_len
                    span = max(0.015, m1 - m0)
                    extra = rel_t - tail_len * 0.90
                    phase = extra % (2.0 * span)
                    src_pos[k] = m1 - phase if phase <= span else m0 + (phase - span)
        idx = np.clip(src_pos / dt_s, 0, len(t_src) - 1)
        li = idx.astype(int)
        ri = np.minimum(li + 1, len(t_src) - 1)
        fr = (idx - li)[:, None]
        f0_o = np.zeros(n_frames, dtype=np.float64)
        sp_o = (1.0 - fr) * sp_src[li] + fr * sp_src[ri]
        ap_o = np.clip((1.0 - fr) * ap_src[li] + fr * ap_src[ri], 0.0, 1.0)
        # Preserve original attack unvoiced frames, lock voiced body cleanly to target pitch
        v_mask = f0_src[np.rint(idx).astype(int)] > 0
        # Keep slight expressive contour (20%) relative to median, centered firmly on target_hz
        src_log_ratio = np.zeros(n_frames, dtype=np.float64)
        good_v = v_mask & (f0_src[np.rint(idx).astype(int)] > 0)
        if np.any(good_v):
            raw_st = 12.0 * np.log2(np.maximum(1.0, f0_src[np.rint(idx).astype(int)][good_v]) / med_f0)
            src_log_ratio[good_v] = np.clip(raw_st, -4.0, 4.0) * 0.18
        f0_o[v_mask] = target_hz * 2.0 ** (src_log_ratio[v_mask] / 12.0)
        # Gentle formant shift if target far from source (> +6 st -> mild compensation so it doesn't chipmunk)
        shift_st = 12.0 * np.log2(target_hz / max(60.0, med_f0))
        fs = float(self.preset.get("stab_formant_shift", 0.0)) + float(np.clip(-0.18 * shift_st, -1.8, 1.2))
        if abs(fs) > 0.05:
            scale = 2.0 ** (fs / 12.0)
            bins = np.arange(sp_o.shape[1], dtype=np.float64)
            for q in np.flatnonzero(f0_o > 0):
                sp_o[q] = np.interp(bins / scale, bins, sp_o[q], right=sp_o[q, -1] * 0.25)
        y = pw.synthesize(f0_o, np.maximum(sp_o, 1e-16), ap_o, SR, sd["fp"])
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        y = _apply_tone(y, self.profile, "stab")
        tv = np.arange(len(y)) / SR
        if pluck:
            decay_s = float(self.profile.get("pluck_decay_s", max(0.08, d * 0.45)))
            env = np.where(tv < v0_rel, 1.0, np.exp(-(tv - v0_rel) / max(0.04, decay_s)))
        else:
            env = 0.88 + 0.22 * np.exp(-np.maximum(0.0, tv - v0_rel) / 0.09)
        att = np.clip(tv / 0.0025, 0.0, 1.0)
        rel = np.clip((tv[-1] - tv) / min(0.030, len(y) / SR * 0.25), 0.0, 1.0)
        y = (y * env * att * rel).astype(np.float32)
        # Cap P-center shift cleanly (don't shift by more than 75ms on long phrase intros)
        pcenter_s = float(min(v0_rel, 0.075))
        return y, pcenter_s

    def render_notes_stereo(self, notes: list[list], total_samples: int, mode: str = "lead",
                            pan: float = 0.0, reverb_amt: float = 0.14,
                            subdiv_s: float = 0.0, pan_spread: float = 0.65,
                            chord_intervals: list[int] | None = None, seed: int = 20261225):
        """Render a list of [start_s, end_s, midi, vel] notes to stereo float64 [N, 2]."""
        np = self._np
        from scipy.signal import fftconvolve
        rng = np.random.default_rng(seed)
        st = np.zeros((total_samples, 2), dtype=np.float64)
        env = np.zeros(total_samples, dtype=np.float64)

        # Optional note subdivision for arp mode
        play_notes = []
        if mode == "arp" and subdiv_s > 0.0:
            for s0, e0, m, vel in notes:
                cur = float(s0)
                while cur < float(e0) - 0.015:
                    nxt = min(float(e0), cur + subdiv_s)
                    play_notes.append([cur, nxt, int(m), float(vel)])
                    cur = nxt
        else:
            play_notes = [[float(s0), float(e0), int(m), float(vel)] for s0, e0, m, vel in notes]

        n_tables = len(self.slices)
        for k, (s0, e0, m, vel) in enumerate(play_notes):
            d = max(0.05, e0 - s0)
            idx = int(rng.integers(0, max(1, n_tables)))
            bend = 0.0
            if mode == "lead" and k > 0 and s0 - play_notes[k - 1][1] < 0.08:
                diff = m - play_notes[k - 1][2]
                if 2 <= abs(diff) <= 5:
                    bend = float(np.clip(-diff * 0.25, -1.2, 1.2))
            if mode in ("stab", "pluck"):
                w, pcenter_s = self.synth_stab(m, d, pluck=(mode == "pluck"))
                i0 = max(0, round((s0 - pcenter_s) * SR))
                i1 = min(total_samples, i0 + len(w))
                gl, gr = _pan_gains(pan)
                if i1 > i0:
                    seg = w[:i1 - i0] * vel
                    st[i0:i1, 0] += seg * gl
                    st[i0:i1, 1] += seg * gr
                    env[i0:i1] = np.maximum(env[i0:i1], vel)
            elif mode == "chord":
                ivs = chord_intervals or [0, 3, 7]
                dets = [-0.07, 0.0, 0.07]
                pans = [-0.55, 0.0, 0.55]
                for vi, iv in enumerate(ivs):
                    w = self.synth_lead(m + int(iv), d, idx=(idx + vi) % max(1, n_tables), mode="chord")
                    # Mild stereo pitch detune via tiny resampling ratio
                    det = dets[vi % len(dets)]
                    if abs(det) > 1e-4:
                        ratio = 2.0 ** (det / 12.0)
                        xp = np.arange(len(w)) * ratio
                        xp = xp[xp < len(w) - 1]
                        w = np.interp(xp, np.arange(len(w)), w).astype(np.float32)
                    gl, gr = _pan_gains(np.clip(pan + pans[vi % len(pans)], -1.0, 1.0))
                    i0 = max(0, round(s0 * SR))
                    i1 = min(total_samples, i0 + len(w))
                    if i1 > i0:
                        seg = w[:i1 - i0] * (vel / max(1.0, len(ivs) * 0.72))
                        st[i0:i1, 0] += seg * gl
                        st[i0:i1, 1] += seg * gr
                        env[i0:i1] = np.maximum(env[i0:i1], vel)
            elif mode == "arp":
                w = self.synth_lead(m, d, idx=idx, mode="arp")
                p_k = float(np.clip(pan + ((-1 if k % 2 == 0 else 1) * pan_spread), -1.0, 1.0))
                gl, gr = _pan_gains(p_k)
                i0 = max(0, round(s0 * SR))
                i1 = min(total_samples, i0 + len(w))
                if i1 > i0:
                    seg = w[:i1 - i0] * vel
                    st[i0:i1, 0] += seg * gl
                    st[i0:i1, 1] += seg * gr
                    env[i0:i1] = np.maximum(env[i0:i1], vel)
            else:
                w = self.synth_lead(m, d, idx=idx, bend=bend, mode=mode)
                gl, gr = _pan_gains(0.0 if mode == "bass" else pan)
                i0 = max(0, round(s0 * SR))
                i1 = min(total_samples, i0 + len(w))
                if i1 > i0:
                    seg = w[:i1 - i0] * vel
                    st[i0:i1, 0] += seg * gl
                    st[i0:i1, 1] += seg * gr
                    env[i0:i1] = np.maximum(env[i0:i1], vel)

        if reverb_amt > 0.0 and mode != "bass":
            irL = _reverb_ir(1.05, 3.6, 320.0, 5600.0, seed=41)
            irR = _reverb_ir(1.05, 3.8, 320.0, 5600.0, seed=43)
            st[:, 0] += float(reverb_amt) * fftconvolve(st[:, 0], irL)[:total_samples]
            st[:, 1] += float(reverb_amt) * fftconvolve(st[:, 1], irR)[:total_samples]
        return st, env


def _normalize_note_list(raw_notes: list, bpm: float = 120.0) -> list[list]:
    """Accept either [start_s, end_s, midi, vel] or {'beat','beats','midi','vel'}."""
    sec_per_beat = 60.0 / max(1.0, float(bpm))
    out = []
    for n in raw_notes:
        if isinstance(n, dict):
            if "start" in n and "end" in n:
                s0, e0 = float(n["start"]), float(n["end"])
            else:
                beat = float(n.get("beat", 0.0))
                beats = float(n.get("beats", 0.5))
                s0 = beat * sec_per_beat
                e0 = (beat + beats) * sec_per_beat
            m = int(n["midi"])
            vel = float(n.get("vel", 0.9))
            out.append([s0, e0, m, vel])
        else:
            s0, e0, m = float(n[0]), float(n[1]), int(n[2])
            vel = float(n[3]) if len(n) >= 4 else 0.9
            out.append([s0, e0, m, vel])
    return out


def _apply_sidechain(st, bpm: float, depth_db: float):
    """Subtle four-on-the-floor kick-synced sidechain pumping."""
    import numpy as np
    if bpm <= 0 or depth_db <= 0:
        return st
    beat_s = 60.0 / float(bpm)
    t = np.arange(len(st)) / SR
    phase = np.mod(t, beat_s)
    duck_lin = 10.0 ** (-float(depth_db) / 20.0)
    env = 1.0 - (1.0 - duck_lin) * np.exp(-phase / 0.11)
    return st * env[:, None]


def _ffmpeg_shift_music(music_path: str, out_wav: Path, transpose: float):
    if abs(transpose) > 1e-6:
        ratio = 2.0 ** (transpose / 12.0)
        af = ["-af", f"rubberband=pitch={ratio:.12f}"]
    else:
        af = []
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", music_path, *af,
         "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)],
        check=True,
    )


def _run_arrangement(arr_path: str, out_dir: Path, presets: dict, presets_base: Path | None):
    import numpy as np
    import soundfile as sf
    from scipy.ndimage import uniform_filter1d

    cfg = json.loads(Path(arr_path).read_text(encoding="utf-8-sig"))
    bpm = float(cfg.get("bpm", 120.0))
    tracks = cfg.get("tracks", [])
    if not tracks:
        raise ValueError("arrangement JSON has no tracks")
    # Determine duration
    max_end = 0.0
    parsed_tracks = []
    for trk in tracks:
        notes = _normalize_note_list(trk.get("notes", []), bpm=bpm)
        if notes:
            max_end = max(max_end, max(n[1] for n in notes))
        parsed_tracks.append((trk, notes))
    dur_s = float(cfg.get("duration_s", max_end + 1.2))
    mus = None
    if cfg.get("music"):
        mus_shift = out_dir / "music_shifted.wav"
        _ffmpeg_shift_music(cfg["music"], mus_shift, float(cfg.get("transpose", 0.0)))
        mus, sr = sf.read(str(mus_shift))
        assert sr == SR
        if mus.ndim == 1:
            mus = np.stack([mus, mus], axis=1)
        mus = mus.astype(np.float64)
        N = len(mus)
    else:
        N = max(SR, round(dur_s * SR))

    tracks_dir = out_dir / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    mix = np.zeros((N, 2), dtype=np.float64)
    lead_env_total = np.zeros(N, dtype=np.float64)

    for ti, (trk, notes) in enumerate(parsed_tracks):
        name = trk.get("name", f"track_{ti}")
        p_name = trk.get("preset", "")
        preset = dict(presets.get(p_name, {})) if p_name else {}
        if not p_name and not trk.get("sample"):
            raise ValueError(f"Track '{name}' needs 'preset' or 'sample'")
        sample = resolve_sample_path(preset, trk.get("sample", ""), base_dir=presets_base)
        slices = trk.get("slices") or preset.get("slices")
        stab_slice = trk.get("stab_slice") or preset.get("stab_slice")
        if trk.get("tone"):
            merged_tone = dict(preset.get("tone", {}))
            merged_tone.update(trk["tone"])
            preset["tone"] = merged_tone
        mode = trk.get("mode") or preset.get("default_mode", "lead")
        pan = float(trk.get("pan", preset.get("default_pan", 0.0)))
        reverb_amt = float(trk.get("reverb", preset.get("default_reverb", 0.14)))
        gain_db = float(trk.get("gain_db", 0.0))
        subdiv_beats = float(trk.get("subdiv_beats", 0.0))
        subdiv_s = float(trk.get("subdiv_s", subdiv_beats * (60.0 / bpm) if subdiv_beats > 0 else 0.0))
        pan_spread = float(trk.get("pan_spread", 0.65))
        chord_ivs = trk.get("chord_intervals")
        inst = VocalInstrument(sample, preset=preset, slices=slices, stab_slice=stab_slice)
        st, env = inst.render_notes_stereo(
            notes, N, mode=mode, pan=pan, reverb_amt=reverb_amt,
            subdiv_s=subdiv_s, pan_spread=pan_spread, chord_intervals=chord_ivs,
            seed=20261225 + ti * 17,
        )
        # Active RMS normalize to consistent baseline -16 dBFS before applying track gain_db
        act = env > 0.1
        if np.any(act):
            act_rms = float(np.sqrt(np.mean(st[act] ** 2) + 1e-12))
            target_rms = 10.0 ** ((-16.0 + gain_db) / 20.0)
            st *= target_rms / act_rms
        sf.write(str(tracks_dir / f"{name}.wav"), np.clip(st, -1.0, 1.0).astype(np.float32), SR, subtype="PCM_16")
        if trk.get("sidechain", mode != "bass" and cfg.get("sidechain_bpm", 0) > 0):
            st = _apply_sidechain(st, float(cfg.get("sidechain_bpm", 0)), float(cfg.get("sidechain_depth_db", 3.0)))
        mix += st
        if mode in ("lead", "arp"):
            lead_env_total = np.maximum(lead_env_total, env)

    # Optional backing track blend with vocal ducking
    if mus is not None:
        vox_active = np.zeros(N, dtype=np.float64)
        gj = cfg.get("groups_json", "")
        if gj and os.path.exists(gj):
            for g in json.loads(Path(gj).read_text(encoding="utf-8")):
                vox_active[max(0, int((g["start"] - 0.12) * SR)):min(N, int((g["end"] + 0.12) * SR))] = 1.0
        vox_s = uniform_filter1d(vox_active, size=int(0.18 * SR))
        duck_gain = 10.0 ** ((-12.0 * vox_s) / 20.0)
        carve_amt = (1.0 - vox_s) * uniform_filter1d((lead_env_total > 0.15).astype(np.float64), size=int(0.10 * SR)) * (1.0 - 10.0 ** (-5.0 / 20.0))
        mus_carved = mus - _bp_zp(mus, 850.0, 3800.0, order=2) * carve_amt[:, None]
        final = mus_carved + mix * duck_gain[:, None]
    else:
        final = mix

    # Safe headroom normalization
    pk = float(np.max(np.abs(final)) + 1e-12)
    target_pk = 10.0 ** (-0.5 / 20.0)
    if pk > target_pk:
        final *= target_pk / pk
    sf.write(str(out_dir / "mix.wav"), final.astype(np.float32), SR, subtype="PCM_16")
    print(f"DONE arrangement: tracks={len(tracks)} dur={N/SR:.2f}s peak={_rms_db(np.max(np.abs(final))):.2f}dB -> {out_dir / 'mix.wav'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--presets-json", default="", help="custom presets JSON (defaults to skill assets/instrument_presets.json if present)")
    ap.add_argument("--list-presets", action="store_true", help="list available presets and exit")
    ap.add_argument("--preset", default="", help="preset name from presets JSON")
    ap.add_argument("--sample", default="", help="override sample WAV path")
    ap.add_argument("--start", type=float, default=None, help="manual sample slice start (s)")
    ap.add_argument("--end", type=float, default=None, help="manual sample slice end (s)")
    ap.add_argument("--loop", type=float, default=None, help="optional manual loop point (s)")
    ap.add_argument("--mode", default="", choices=["", "lead", "stab", "pluck", "arp", "chord", "bass"], help="synthesis mode")
    ap.add_argument("--music", default="", help="backing track WAV for auto melody extraction")
    ap.add_argument("--arrangement", default="", help="multi-track JSON arrangement score")
    ap.add_argument("--midi", default="", help="standard MIDI file (SMF 0/1)")
    ap.add_argument("--midi-track", type=int, default=None, help="MIDI track index (default: all tracks)")
    ap.add_argument("--transpose", type=float, default=0.0, help="semitones to shift --music via ffmpeg rubberband")
    ap.add_argument("--groups-json", default="", help="optional groups.json for vocal-section ducking (-12dB)")
    ap.add_argument("--scale", default="0,3,5,7,10", help="comma-separated pitch classes (0=C) for quantization")
    ap.add_argument("--passing", default="2,8", help="optional passing pitch classes for high-confidence frames")
    ap.add_argument("--gain-db", type=float, default=1.2, help="active lead level relative to backing RMS")
    ap.add_argument("--pan", type=float, default=0.0, help="stereo pan [-1..1]")
    ap.add_argument("--reverb", type=float, default=0.16, help="stereo reverb send amount")
    ap.add_argument("--subdiv-s", type=float, default=0.0, help="note subdivision seconds for arp mode")
    ap.add_argument("--out-stem-prefix", default="", help="optional filename prefix for --music outputs (for dudu_lead compat)")
    ap.add_argument("--out-dir", default="", help="output directory")
    a = ap.parse_args()

    _ensure_audio_deps()
    import numpy as np
    import soundfile as sf
    from scipy.ndimage import uniform_filter1d

    presets = load_presets(a.presets_json)
    presets_base = Path(a.presets_json).resolve().parent if a.presets_json else _skill_root()
    if a.list_presets:
        if not presets:
            print("No presets JSON found.")
        for k, v in presets.items():
            print(f"  {k:16s} mode={v.get('default_mode','lead'):6s} {v.get('description','')}")
        return
    if not a.out_dir:
        ap.error("--out-dir is required")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.arrangement:
        _run_arrangement(a.arrangement, out_dir, presets, presets_base)
        return

    preset = dict(presets.get(a.preset, {})) if a.preset else {}
    if a.preset and not preset and not a.sample:
        ap.error(f"Unknown preset '{a.preset}'. Available: {list(presets.keys())}")
    sample_path = resolve_sample_path(preset, a.sample, base_dir=presets_base)
    slices = None
    if a.start is not None and a.end is not None:
        sl = [a.start, a.end] + ([a.loop] if a.loop is not None else [])
        slices = [sl]
    mode = a.mode or preset.get("default_mode", "lead")
    inst = VocalInstrument(sample_path, preset=preset, slices=slices, stab_slice=slices[0] if slices else None)

    if a.midi:
        notes, bpm = parse_midi_notes(a.midi, track_idx=a.midi_track)
        if not notes:
            raise ValueError(f"No notes found in MIDI file: {a.midi}")
        dur_s = max(n[1] for n in notes) + 1.2
        N = round(dur_s * SR)
        st, _ = inst.render_notes_stereo(notes, N, mode=mode, pan=a.pan, reverb_amt=a.reverb, subdiv_s=a.subdiv_s)
        pk = float(np.max(np.abs(st)) + 1e-12)
        if pk > 0.94:
            st *= 0.94 / pk
        tag = a.preset or Path(sample_path).stem
        out_wav = out_dir / f"{tag}_{mode}.wav"
        sf.write(str(out_wav), st.astype(np.float32), SR, subtype="PCM_16")
        (out_dir / f"{tag}_notes.json").write_text(json.dumps(notes), encoding="utf-8")
        print(f"DONE midi: preset={tag} mode={mode} bpm={bpm} notes={len(notes)} -> {out_wav}")
        return

    if not a.music:
        ap.error("Specify one of --music, --arrangement, or --midi")

    mus_shift = out_dir / "music_shifted.wav"
    _ffmpeg_shift_music(a.music, mus_shift, a.transpose)
    mus, sr = sf.read(str(mus_shift))
    assert sr == SR
    if mus.ndim == 1:
        mus = np.stack([mus, mus], axis=1)
    mus = mus.astype(np.float64)
    N = len(mus)

    scale_pcs = [int(x) % 12 for x in a.scale.split(",") if x.strip() != ""]
    passing_pcs = [int(x) % 12 for x in a.passing.split(",") if x.strip() != ""]
    notes = extract_notes(str(mus_shift), scale_pcs, passing_pcs)
    pfx = a.out_stem_prefix or (a.preset or "vocal")
    (out_dir / f"{pfx}_notes.json").write_text(json.dumps(notes), encoding="utf-8")

    # Clamp octave into lead sweet spot (like original dudu_lead.py)
    play_notes = [[st_t, en_t, (m - 12 if mode != "bass" and m > 79 else m), amp] for st_t, en_t, m, amp in notes]
    lead_st, lead_env = inst.render_notes_stereo(play_notes, N, mode=mode, pan=a.pan, reverb_amt=a.reverb, subdiv_s=a.subdiv_s)

    act_mask = lead_env > 0.2
    act_rms = float(np.sqrt(np.mean(lead_st[act_mask] ** 2) + 1e-12)) if act_mask.any() else 1e-3
    s0 = min(N // 2, int(5 * SR))
    s1 = max(s0 + 1, min(N, int(N * 0.8)))
    mus_act_rms = float(np.sqrt(np.mean(mus[s0:s1] ** 2) + 1e-12))
    lead_st *= (mus_act_rms * 10.0 ** (a.gain_db / 20.0) / act_rms)
    sf.write(str(out_dir / f"{pfx}_lead.wav"), lead_st.astype(np.float32), SR, subtype="PCM_16")

    vox_active = np.zeros(N, dtype=np.float64)
    if a.groups_json and os.path.exists(a.groups_json):
        for g in json.loads(Path(a.groups_json).read_text(encoding="utf-8")):
            vox_active[max(0, int((g["start"] - 0.12) * SR)):min(N, int((g["end"] + 0.12) * SR))] = 1.0
    vox_s = uniform_filter1d(vox_active, size=int(0.18 * SR))
    gain_env = 10.0 ** ((-12.0 * vox_s) / 20.0)
    carve_amt = (1.0 - vox_s) * uniform_filter1d((lead_env > 0.15).astype(np.float64), size=int(0.10 * SR)) * (1.0 - 10.0 ** (-5.0 / 20.0))
    mus_carved = mus - _bp_zp(mus, 850.0, 3800.0, order=2) * carve_amt[:, None]
    blend = mus_carved + lead_st * gain_env[:, None]
    pk = float(np.max(np.abs(blend)) + 1e-12)
    if pk > 0.98:
        blend *= 0.98 / pk
    sf.write(str(out_dir / f"music_{pfx}.wav"), blend.astype(np.float32), SR, subtype="PCM_16")
    print(f"DONE vocal_instrument: prefix={pfx} mode={mode} notes={len(notes)} music_rms={_rms_db(mus[s0:s1]):.2f}dB -> {out_dir}")


if __name__ == "__main__":
    main()
