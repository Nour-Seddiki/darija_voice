"""End-to-end check of the stored Mimi tokens: decode clips straight from the token shards and make
sure the speech still matches its transcript (a wrong offset or index would show up as a huge CER).

For each language: CER of Whisper on the ORIGINAL prepared audio vs on audio DECODED from the stored
tokens (all 32 codebooks, and the first 8 only). Saves a few decoded WAVs.

  python -m codec.verify_tokens --per-lang 20
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr.data import AudioStore, load_index  # noqa: E402
from codec.bench_codecs import WHISPER_LANG, Whisper, cer  # noqa: E402
from codec.tokenize_mimi import HOP, load_mimi  # noqa: E402
from codec.tokens import TOKENS, TokenStore, load_token_index  # noqa: E402
from common.paths import DATA_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=20)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = DATA_DIR / "codec_bench" / "from_tokens"; out.mkdir(parents=True, exist_ok=True)

    by_lang = {}
    for d in sorted(TOKENS.iterdir()):
        for r in load_token_index(d.name):
            if 3 <= r["dur"] <= 15:
                by_lang.setdefault(r["lang"], []).append(r)
    mimi, asr, ts, audio = load_mimi(), Whisper(), TokenStore(), AudioStore()
    # original prepared audio, looked up by (source, id) for the comparison
    orig_idx = {}
    rng = np.random.default_rng(0)
    print(f"{'lang':4s} {'n':>3s} {'CER original':>12s} {'CER tokens-32':>13s} {'CER tokens-8':>12s} {'frames ok':>9s}")
    for lang, recs in sorted(by_lang.items()):
        pick = [recs[i] for i in rng.choice(len(recs), min(args.per_lang, len(recs)), replace=False)]
        c_o, c_32, c_8, frames_ok = [], [], [], 0
        for k, r in enumerate(pick):
            if r["src"] not in orig_idx:
                orig_idx[r["src"]] = {x["id"]: x for x in load_index(r["src"])}
            x16 = audio.get(orig_idx[r["src"]][r["id"]])
            n24 = int(round(len(x16) * 1.5))
            frames_ok += int(r["n"] == -(-n24 // HOP))
            hyp_o = asr(x16, WHISPER_LANG[lang])
            for n_q, acc in ((32, c_32), (8, c_8)):
                codes = torch.from_numpy(ts.get(r, n_q))[None].cuda()
                with torch.no_grad():
                    y24 = mimi.decode(codes).audio_values[0, 0, :n24].float().cpu().numpy()
                y16 = soxr.resample(y24, 24000, 16000, quality="HQ").astype(np.float32)
                acc.append(cer(r["raw"], asr(y16, WHISPER_LANG[lang])))
                if k < 2:
                    sf.write(out / f"{lang}_{k}_tokens{n_q}.wav", y24, 24000)
            c_o.append(cer(r["raw"], hyp_o))
        med = lambda a: float(np.nanmedian(a))
        print(f"{lang:4s} {len(pick):3d} {med(c_o):12.3f} {med(c_32):13.3f} {med(c_8):12.3f} {frames_ok:>5d}/{len(pick)}")
    print(f"decoded examples in {out}")


if __name__ == "__main__":
    main()
