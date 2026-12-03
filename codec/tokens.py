"""Read the Mimi token shards written by codec/tokenize_mimi.py."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATA_DIR  # noqa: E402

TOKENS = DATA_DIR / "tokens" / "mimi"


def load_token_index(source: str) -> list[dict]:
    d = TOKENS / source
    recs = []
    for f in sorted(d.glob("*.jsonl")):  # committed shards only (.jsonl.tmp ignored)
        npy = d / (f.stem + ".npy")
        if not npy.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                r["src"], r["npy"] = source, str(npy)
                recs.append(r)
    return recs


class TokenStore:
    """Memory-maps each shard; get(rec, n_q) -> int64 array [n_q, frames]."""
    def __init__(self):
        self._maps = {}

    def get(self, rec, n_q: int = 32) -> np.ndarray:
        m = self._maps.get(rec["npy"])
        if m is None:
            m = self._maps[rec["npy"]] = np.load(rec["npy"], mmap_mode="r")
        return np.asarray(m[:n_q, rec["off"]: rec["off"] + rec["n"]], dtype=np.int64)
