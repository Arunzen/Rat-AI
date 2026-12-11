"""Train on HC3 + LinkedIn (generated AI + real 2021 humans), choose C and calibrate on the matching val sets.

Saves artifacts/detector.joblib. LinkedIn data was added after the HC3-only model caught 0/52 LinkedIn AI posts.
"""
import datetime

import numpy as np
from sklearn.metrics import f1_score

from ratai import ARTIFACT, FEAT
from ratai.features import PPL_KEYS, STYLE_KEYS
from ratai.model import Detector


TRAIN_SETS = ("hc3_train", "li_gen_train", "li_human_train")
VAL_SETS = ("hc3_val", "li_gen_val", "li_human_val")


def load(*names):
    """Stack the cached feature tables of several datasets into one X, y."""
    parts = [np.load(FEAT / f"{n}.npz") for n in names]
    keys = [str(k) for k in parts[0]["keys"]]
    assert all([str(k) for k in p["keys"]] == keys for p in parts), "feature columns differ between sets"
    return np.vstack([p["X"] for p in parts]), np.concatenate([p["y"] for p in parts]), keys


def main():
    Xtr, ytr, keys = load(*TRAIN_SETS)
    Xva, yva, _ = load(*VAL_SETS)
    print(f"train {len(ytr)} texts ({int(ytr.sum())} AI) | val {len(yva)} texts ({int(yva.sum())} AI)")
    best, best_f1 = None, -1.0
    for C in (0.1, 1.0, 10.0):
        det = Detector(PPL_KEYS, STYLE_KEYS, C_ppl=C, C_style=C).fit(Xtr, ytr, keys).calibrate(Xva, yva, keys)
        pred = det.verdicts(Xva, keys) == "likely_ai"
        f1, fpr = f1_score(yva, pred), pred[yva == 0].mean()
        print(f"C={C:<5} val F1={f1:.3f} FPR={fpr:.3f} tau={det.tau:.3f} tau_h={det.tau_human:.3f} g={det.g}")
        if f1 > best_f1:
            best, best_f1 = det, f1
    best.version = datetime.date.today().isoformat()
    best.trained_on = f"{" + ".join(TRAIN_SETS)} ({len(ytr)} texts)"
    best.save(ARTIFACT)
    print(f"saved {ARTIFACT} (C={best.C_ppl}, val F1={best_f1:.3f}, fusion coef={best.fusion.coef_[0]})")


if __name__ == "__main__":
    main()
