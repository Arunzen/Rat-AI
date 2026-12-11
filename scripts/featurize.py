"""Cache features: python -m scripts.featurize hc3_train hc3_val hc3_test linkedin_seed linkedin_human toefl"""
import sys
import time

import numpy as np

from ratai import FEAT, PROC, read_jsonl
from ratai.features import KEYS, extract


def featurize(name: str) -> None:
    rows = read_jsonl(PROC / f"{name}.jsonl")
    X, y, ids, n_short, t0 = [], [], [], 0, time.time()
    for i, r in enumerate(rows, 1):
        f = extract(r["text"])
        if f is None:
            n_short += 1
        else:
            X.append([f[k] for k in KEYS]); y.append(r["label"]); ids.append(r["id"])
        if i % 500 == 0:
            print(f"{name}: {i}/{len(rows)} ({time.time() - t0:.0f}s)")
    FEAT.mkdir(parents=True, exist_ok=True)
    np.savez(FEAT / f"{name}.npz", X=np.array(X, dtype=np.float32), y=np.array(y, dtype=int),
             ids=np.array(ids), keys=np.array(KEYS), n_short=np.array(n_short))
    print(f"{name}: {len(ids)} featurized, {n_short} too short")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if (PROC / f"{name}.jsonl").exists():
            featurize(name)
        else:
            print(f"{name}: skipped, {name}.jsonl not found")
