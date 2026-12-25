#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline unit tests for vocal_instrument.py (both otto-yinmad and yinmad)."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vocal_instrument as vi


def _make_smf_bytes(notes: list[tuple[int, int, int, int]], tpq: int = 480, bpm: int = 120) -> bytes:
    """Build a minimal valid Type-0 Standard MIDI File."""
    def vlq(n: int) -> bytes:
        out = [n & 0x7F]
        n >>= 7
        while n:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        return bytes(reversed(out))

    us = int(round(60e6 / bpm))
    events = [(0, bytes([0xFF, 0x51, 0x03, (us >> 16) & 0xFF, (us >> 8) & 0xFF, us & 0xFF]))]
    for st, en, m, v in notes:
        events.append((st, bytes([0x90, m, v])))
        events.append((en, bytes([0x80, m, 0])))
    events.sort(key=lambda x: (x[0], 0 if x[1][0] == 0x80 else 1))
    trk = bytearray()
    prev = 0
    for tk, payload in events:
        trk += vlq(tk - prev) + payload
        prev = tk
    trk += b"\x00\xFF\x2F\x00"
    hdr = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    return hdr + b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)


def _write_synth_voice(path: Path, f0_hz: float = 330.0, dur: float = 0.7):
    sr = vi.SR
    t = np.arange(int(dur * sr)) / sr
    y = sum(0.22 / k * np.sin(2.0 * np.pi * f0_hz * k * t) for k in range(1, 8))
    # Add short 30ms transient prefix to simulate plosive/breath attack
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.08, int(0.03 * sr)) * np.linspace(1, 0, int(0.03 * sr))
    y = np.concatenate([noise, y])
    sf.write(str(path), y.astype(np.float32), sr)


class VocalInstrumentTests(unittest.TestCase):
    def _measure_hz(self, wav_mono: np.ndarray) -> float:
        x = np.ascontiguousarray(wav_mono, dtype=np.float64)
        f0, _ = pw.harvest(x, vi.SR, f0_floor=50.0, f0_ceil=1200.0, frame_period=5.0)
        vf = f0[f0 > 0]
        self.assertGreater(len(vf), 3, "no voiced frames detected")
        return float(np.median(vf))

    def test_five_modes_and_pitch_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "voice.wav"
            _write_synth_voice(p, f0_hz=330.0, dur=0.7)
            inst = vi.VocalInstrument(str(p), slices=[[0.03, 0.65, 0.25]], stab_slice=[0.0, 0.60])
            target_midi = 69  # A4 = 440 Hz
            target_hz = 440.0
            for mode in ("lead", "stab", "pluck", "arp", "chord", "bass"):
                st, env = inst.render_notes_stereo(
                    [[0.05, 0.65, target_midi, 0.9]],
                    total_samples=int(0.9 * vi.SR),
                    mode=mode,
                    reverb_amt=0.0,
                    subdiv_s=0.12 if mode == "arp" else 0.0,
                )
                self.assertEqual(st.shape, (int(0.9 * vi.SR), 2))
                self.assertTrue(np.all(np.isfinite(st)), mode)
                self.assertGreater(float(np.max(np.abs(st))), 0.05, mode)
                self.assertGreater(float(np.max(env)), 0.5, mode)
                if mode in ("lead", "stab", "bass"):
                    got_hz = self._measure_hz(st.mean(axis=1))
                    if mode == "bass":
                        mb = target_midi - 12
                        while mb > 55:
                            mb -= 12
                        while mb < 33:
                            mb += 12
                        exp_hz = 440.0 * 2.0 ** ((mb - 69.0) / 12.0)
                    else:
                        exp_hz = target_hz
                    cents = abs(1200.0 * np.log2(got_hz / exp_hz))
                    self.assertLess(cents, 28.0, f"{mode}: got {got_hz:.1f}Hz vs {exp_hz:.1f}Hz ({cents:.1f}c)")

    def test_midi_parser_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            mid = Path(tmp) / "test.mid"
            mid.write_bytes(_make_smf_bytes([(0, 480, 60, 100), (480, 960, 67, 90)], tpq=480, bpm=120))
            notes, bpm = vi.parse_midi_notes(str(mid))
            self.assertAlmostEqual(bpm, 120.0, places=1)
            self.assertEqual(len(notes), 2)
            self.assertEqual(notes[0][2], 60)
            self.assertAlmostEqual(notes[0][0], 0.0, places=2)
            self.assertAlmostEqual(notes[0][1], 0.5, places=2)
            self.assertEqual(notes[1][2], 67)
            self.assertAlmostEqual(notes[1][0], 0.5, places=2)

    def test_arrangement_multitrack_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            wav = d / "src.wav"
            _write_synth_voice(wav, f0_hz=330.0, dur=0.7)
            arr = {
                "bpm": 120,
                "duration_s": 2.4,
                "sidechain_bpm": 120,
                "sidechain_depth_db": 3.0,
                "tracks": [
                    {
                        "name": "lead1",
                        "sample": str(wav),
                        "slices": [[0.03, 0.65, 0.25]],
                        "mode": "lead",
                        "notes": [{"beat": 0, "beats": 1, "midi": 69, "vel": 0.9}],
                    },
                    {
                        "name": "arp1",
                        "sample": str(wav),
                        "slices": [[0.03, 0.65, 0.25]],
                        "mode": "arp",
                        "subdiv_beats": 0.25,
                        "notes": [{"beat": 1, "beats": 1, "midi": 72, "vel": 0.8}],
                    },
                ],
            }
            arr_p = d / "arr.json"
            arr_p.write_text(json.dumps(arr), encoding="utf-8")
            script = Path(__file__).resolve().with_name("vocal_instrument.py")
            out_dir = d / "out"
            subprocess.run([sys.executable, str(script), "--arrangement", str(arr_p), "--out-dir", str(out_dir)], check=True)
            mix, sr = sf.read(str(out_dir / "mix.wav"))
            self.assertEqual(sr, vi.SR)
            self.assertTrue((out_dir / "tracks" / "lead1.wav").exists())
            self.assertTrue((out_dir / "tracks" / "arp1.wav").exists())
            self.assertTrue(np.all(np.isfinite(mix)))
            self.assertLessEqual(float(np.max(np.abs(mix))), 0.99)
            self.assertGreater(float(np.sqrt(np.mean(mix ** 2))), 0.01)

    def test_skill_presets_if_present(self):
        presets = vi.load_presets()
        if not presets:
            self.skipTest("no built-in presets JSON in this skill")
        for name, preset in presets.items():
            sample = vi.resolve_sample_path(preset)
            self.assertTrue(Path(sample).exists(), f"{name}: missing {sample}")
            mode = preset.get("default_mode", "lead")
            inst = vi.VocalInstrument(sample, preset=preset)
            st, _ = inst.render_notes_stereo(
                [[0.05, 0.45, 69 if mode != "bass" else 45, 0.9]],
                total_samples=int(0.7 * vi.SR),
                mode=mode,
                reverb_amt=0.0,
            )
            self.assertTrue(np.all(np.isfinite(st)), name)
            self.assertGreater(float(np.max(np.abs(st))), 0.02, name)


if __name__ == "__main__":
    unittest.main()
