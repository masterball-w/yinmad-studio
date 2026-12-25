# -*- coding: utf-8 -*-
"""IndexTTS-2.5 worker (run with D:/program/videomake/tts_eval/venv_index/Scripts/python.exe).
Loads the model ONCE then synthesizes every job in a single batch.
Each job dict supports:
  {"id": "l01", "text": "...", "out": "l01.wav",
   "ref": "optional_per_job_ref.wav", "duration_factor": 1.30,
   "seed": 20261224, "emo_text": "...", "emo_audio": "...", "emo_alpha": 1.0, "emo_vector": [...]}
"""
import argparse, json, os, sys, time

CKPT = "D:/program/videomake/tts_eval/models/indextts25"
INDEX_ROOT = "D:/program/videomake/tts_eval/index-tts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="", help="default reference audio wav (3-10s clean single-speaker dry speech)")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lang", default="ZH")
    ap.add_argument("--duration-factor", type=float, default=1.0, help="default IndexTTS duration_factor (e.g. 1.25-1.45 to slow speech cleanly)")
    ap.add_argument("--skip-existing", action="store_true", help="skip jobs whose output wav already exists and is non-empty")
    a = ap.parse_args()
    sys.path.insert(0, INDEX_ROOT)
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = json.load(open(a.jobs, encoding="utf-8"))
    for j in jobs:
        if not (j.get("ref") or a.ref):
            raise SystemExit(f"missing ref for job {j.get('id', '?')}: pass --ref or per-job 'ref'")
    import torch
    import soundfile as sf
    from indextts.infer_v2_5 import IndexTTS2
    t0 = time.time()
    tts = IndexTTS2(cfg_path=os.path.join(CKPT, "config.yaml"), model_dir=CKPT, use_bf16=True, use_qwen_emo=True)
    print("loaded IndexTTS-2.5 in %.1fs vram %.1fGB" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9), flush=True)
    for j in jobs:
        out = os.path.join(a.out_dir, j.get("out") or (j["id"] + ".wav"))
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        if a.skip_existing and os.path.exists(out) and os.path.getsize(out) > 1000:
            print("  skip", j.get("id", "?"), flush=True)
            continue
        t = time.time()
        ref = j.get("ref") or a.ref
        kw = {"duration_factor": float(j.get("duration_factor", a.duration_factor))}
        if j.get("emo_vector") is not None:
            kw["emo_vector"] = j["emo_vector"]
        if j.get("emo_text"):
            kw["use_emo_text"] = True
            kw["emo_text"] = j["emo_text"]
        if j.get("emo_alpha") is not None:
            kw["emo_alpha"] = float(j["emo_alpha"])
        if j.get("emo_audio"):
            kw["emo_audio_prompt"] = j["emo_audio"]
        torch.manual_seed(int(j.get("seed", 20261224)))
        tts.infer(spk_audio_prompt=ref, text=j["text"], output_path=out,
                  lang=j.get("lang", a.lang), verbose=False, **kw)
        dur = sf.info(out).duration
        print("  %-18s %.2fs audio in %.1fs (df=%.2f)" % (j.get("id", "?"), dur, time.time() - t, kw["duration_factor"]), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
