# -*- coding: utf-8 -*-
"""Qwen3-TTS Base zero-shot clone worker (run with tts_eval/venv python)."""
import argparse, glob, json, os, sys, time

HF_CACHE = "D:/program/videomake/tts_eval/models/hf/hub"


def find_snapshot():
    for name in ("Qwen3-TTS-12Hz-1.7B-Base", "Qwen3-TTS-12Hz-0.6B-Base"):
        g = glob.glob(f"{HF_CACHE}/models--Qwen--{name}/snapshots/*")
        if g:
            return g[0]
    raise SystemExit("no Qwen3-TTS Base snapshot in " + HF_CACHE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-text", default="")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.environ.setdefault("HF_HOME", "D:/program/videomake/tts_eval/models/hf")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = json.load(open(a.jobs, encoding="utf-8"))
    import numpy as np, soundfile as sf, torch
    from qwen_tts import Qwen3TTSModel
    model_dir = find_snapshot()
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(model_dir, device_map="cuda:0", dtype=torch.bfloat16,
                                          attn_implementation="sdpa")
    print("loaded Qwen3-TTS in %.1fs" % (time.time() - t0), flush=True)
    for j in jobs:
        out = os.path.join(a.out_dir, j.get("out") or (j["id"] + ".wav"))
        t = time.time()
        wavs, sr = model.generate_voice_clone(text=j["text"], language="Chinese", ref_audio=a.ref,
                                              ref_text=a.ref_text or None,
                                              x_vector_only_mode=bool(j.get("x_vector_only")),
                                              non_streaming_mode=True)
        sf.write(out, np.asarray(wavs[0], dtype=np.float32), sr)
        print("  %-16s -> %s (%.1fs)" % (j.get("id", "?"), out, time.time() - t), flush=True)


if __name__ == "__main__":
    main()
