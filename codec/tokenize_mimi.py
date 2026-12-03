"""Turn the prepared speech (dz / fr / ar) into Mimi tokens for the voice model.

Mimi (kyutai/mimi): 24 kHz, 12.5 frames/s, residual codebooks of 2048 entries. All 32 codebooks are
stored (the codec benchmark showed 8 lose Arabic/Darija detail; the first k of the 32 are still a
valid k-codebook code, so the number used is a training-time choice). Codebook 0 is the semantic one.

Input:  PREPARED/<source>/<shard>.bin + .jsonl   (16 kHz int16, see asr/prepare_data.py)
Output: TOKENS/<source>/<shard>.npy    int16 [32, total_frames]  (all clips of the shard, concatenated)
        TOKENS/<source>/<shard>.jsonl  one line per clip: id, lang, spk, raw text, dur, off, n (frames)
Written as .tmp then renamed; existing shards are skipped, so it is resumable and can be re-run as
the download queue adds shards.

Audio note: most sources are 16 kHz, so audio is upsampled 16 -> 24 kHz. The voice will therefore
carry no energy above 8 kHz (wideband speech quality). Same condition as the codec benchmark.

Exactness (measured 2026-12-03, --check): with TF32 on, codes vary with batch size from frame 0
(GPU rounding flips near-ties in the deeper residual codebooks); with TF32 off they are identical.
The last, partial frame also depends on what fills the rest of the frame, so every clip is
zero-padded to a whole number of frames first. With both, a clip's codes are the same alone or in
any padded batch; --check verifies this on real clips.

  python -m codec.tokenize_mimi --check
  python -m codec.tokenize_mimi                       # all training sources
  python -m codec.tokenize_mimi --sources siwis_fr cv_ar
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import soxr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr.data import AudioStore  # noqa: E402
from asr.prepare_data import SOURCES  # noqa: E402
from common.paths import DATA_DIR, PREPARED  # noqa: E402

TOKENS = DATA_DIR / "tokens" / "mimi"
EVAL_ONLY = {"casablanca_val", "casablanca_test"}  # CC-BY-NC-ND, never used for training
N_Q = 32
SR_IN, SR_MIMI, HOP = 16000, 24000, 1920  # 24000 / 12.5
DEV = "cuda"


def load_mimi():
    from transformers import MimiModel
    # full fp32 (no TF32): makes codes independent of batch size / cuDNN algorithm choice
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    d = DATA_DIR / "models" / "mimi"
    return MimiModel.from_pretrained(str(d) if (d / "config.json").exists() else "kyutai/mimi").to(DEV).eval()


def n_frames(n24: int) -> int:
    return math.ceil(n24 / HOP)


@torch.no_grad()
def encode_batch(mimi, wavs24):
    """wavs24: list of float32 arrays at 24 kHz -> list of int16 arrays [N_Q, frames].
    Every clip is zero-padded to a whole number of frames (n_frames * HOP samples), so the last
    frame is defined the same way whether the clip is encoded alone or in a batch."""
    L = max(n_frames(len(w)) for w in wavs24) * HOP
    x = torch.zeros(len(wavs24), 1, L)
    for i, w in enumerate(wavs24):
        x[i, 0, : len(w)] = torch.from_numpy(w)
    codes = mimi.encode(x.to(DEV), num_quantizers=N_Q).audio_codes  # [B, N_Q, T]
    out = []
    for i, w in enumerate(wavs24):
        nf = n_frames(len(w))
        assert nf <= codes.shape[-1], (nf, codes.shape)
        out.append(codes[i, :, :nf].to(torch.int16).cpu().numpy())
    return out


def shard_pairs(source):
    d = PREPARED / source
    return [(j, d / (j.stem + ".bin")) for j in sorted(d.glob("*.jsonl")) if (d / (j.stem + ".bin")).exists()]


def tokenize_shard(mimi, source, jsonl_path, batch_seconds, max_dur, store):
    out_dir = TOKENS / source
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = jsonl_path.stem
    final_npy, final_idx = out_dir / f"{stem}.npy", out_dir / f"{stem}.jsonl"
    if final_npy.exists() and final_idx.exists():
        return None
    lang = SOURCES[source]["lang"]
    recs = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            r["bin_path"] = str(PREPARED / source / r["bin"])
            if 0.5 <= r["dur"] <= max_dur and (r.get("raw") or "").strip():
                recs.append(r)
    recs.sort(key=lambda r: r["n"])
    chunks, index, off, secs = [], [], 0, 0.0
    i = 0
    while i < len(recs):
        batch, tot = [], 0.0
        while i < len(recs) and (not batch or (tot + recs[i]["dur"]) * 1.0 <= batch_seconds):
            # cost of a padded batch = len(batch) * longest clip; longest is the newest (sorted)
            if batch and (len(batch) + 1) * recs[i]["dur"] > batch_seconds:
                break
            batch.append(recs[i]); tot += recs[i]["dur"]; i += 1
        wavs24 = [soxr.resample(store.get(r), SR_IN, SR_MIMI, quality="HQ").astype(np.float32) for r in batch]
        for r, c in zip(batch, encode_batch(mimi, wavs24)):
            chunks.append(c)
            index.append(dict(id=r["id"], lang=r.get("lang", lang), spk=r.get("spk"), raw=r["raw"],
                              dur=r["dur"], off=off, n=int(c.shape[1])))
            off += c.shape[1]; secs += r["dur"]
    arr = np.concatenate(chunks, axis=1) if chunks else np.zeros((N_Q, 0), np.int16)
    tmp_npy, tmp_idx = out_dir / f"{stem}.npy.tmp", out_dir / f"{stem}.jsonl.tmp"
    with open(tmp_npy, "wb") as f:
        np.save(f, arr)
    with open(tmp_idx, "w", encoding="utf-8") as f:
        for r in index:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_npy, final_npy); os.replace(tmp_idx, final_idx)
    return len(index), secs, arr.shape[1]


@torch.no_grad()
def check(mimi, store, n=12):
    """Batched (padded) codes must equal one-clip-at-a-time codes, frame for frame."""
    from asr.data import load_index
    recs = [r for r in load_index("siwis_fr") + load_index("cv_ar") + load_index("kahwa") if 1 <= r["dur"] <= 20]
    rng = np.random.default_rng(0)
    recs = [recs[i] for i in rng.choice(len(recs), n, replace=False)]
    wavs = [soxr.resample(store.get(r), SR_IN, SR_MIMI, quality="HQ").astype(np.float32) for r in recs]
    single = [encode_batch(mimi, [w])[0] for w in wavs]
    batched = encode_batch(mimi, wavs)
    for r, w, s, b in zip(recs, wavs, single, batched):
        same = s.shape == b.shape and (s == b).mean()
        q0 = (s[0] == b[0]).mean() if s.shape == b.shape else 0
        print(f"  {r['dur']:5.1f}s frames={s.shape[1]:4d} (ceil {n_frames(len(w))})  "
              f"identical: all={same:.4f} codebook0={q0:.4f}")
    ok = all(s.shape == b.shape and (s == b).all() for s, b in zip(single, batched))
    print("BATCHING EXACT" if ok else "BATCHING NOT EXACT")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=None)
    ap.add_argument("--batch-seconds", type=float, default=240.0, help="padded audio seconds per GPU batch")
    ap.add_argument("--max-dur", type=float, default=40.0)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    from common import winrun
    winrun.apply(vram_fraction=0.8)

    mimi, store = load_mimi(), AudioStore()
    if args.check:
        sys.exit(0 if check(mimi, store) else 1)
    sources = args.sources or [s for s in SOURCES if s not in EVAL_ONLY and (PREPARED / s).exists()]
    for s in sources:
        assert s not in EVAL_ONLY, f"{s} is evaluation-only"
        for jsonl_path, _ in shard_pairs(s):
            t0 = time.time()
            res = tokenize_shard(mimi, s, jsonl_path, args.batch_seconds, args.max_dur, store)
            if res is None:
                continue
            n, secs, frames = res
            print(f"[{s}] {jsonl_path.stem}: {n} clips, {secs/3600:.2f} h -> {frames} frames "
                  f"({secs/max(1e-6, time.time()-t0):.0f}x realtime)")
    print("done")


if __name__ == "__main__":
    main()
