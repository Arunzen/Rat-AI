"""Choose how to combine the two sub-scores, fairly: leave-one-generator-out on the seed set.

Why: on frontier-model posts perplexity inverts (AUC 0.44) while stylometry holds (0.855), so the
learned fusion under-performs. Picking a variant by looking at the whole seed set, then scoring on
it, would be test-set snooping. Instead, for each generator G in {Claude, Gemini, Grok, ChatGPT}:
choose the variant with the best recall on the OTHER three, then score that choice on G.
The held-out scores are free of selection among the variants (the variants themselves were
defined after the diagnostic AUCs above, so the seed set is not a pristine test set). Every variant's threshold was already fixed on the
validation set (<= 5% false positives), so the only thing chosen here is the variant itself.

Run:  python -m scripts.select_fusion   (after scripts.train)
Out:  results/fusion_selection.json, and artifacts/detector.joblib re-saved with the chosen variant.
"""
import json
from collections import Counter

import numpy as np

from ratai import ARTIFACT, FEAT, RESULTS, SEED, SEED_SKIP, read_jsonl
from ratai.model import VARIANTS, Detector


def pick_variant(hits: dict, gens, order) -> str:
    """Variant with the highest pooled recall over `gens`; ties go to the earliest in `order`."""
    def recall(v):
        h, n = map(sum, zip(*(hits[v][g] for g in gens)))
        return h / n
    return max(order, key=lambda v: (recall(v), -order.index(v)))


def leave_one_out(hits: dict, order) -> dict:
    gens = sorted(next(iter(hits.values())))
    folds = {}
    for g in gens:
        chosen = pick_variant(hits, [x for x in gens if x != g], order)
        h, n = hits[chosen][g]
        folds[g] = {"chosen": chosen, "held_out_hits": h, "held_out_n": n}
    return folds


def _load(name):
    d = np.load(FEAT / f"{name}.npz")
    return d["X"], d["y"], [str(k) for k in d["keys"]], [str(i) for i in d["ids"]]


def main():
    det = Detector.load(ARTIFACT)
    if not SEED.exists():
        print(f"{SEED_SKIP}; the model keeps variant={det.variant}")
        return
    X, y, keys, ids = _load("linkedin_seed")
    meta = {r["id"]: r for r in read_jsonl(SEED)}
    gens = np.array([meta[i]["generator"] for i in ids])
    Xh, _, kh, _ = _load("linkedin_human")

    hits, fpr = {}, {}
    for v in VARIANTS:
        is_ai = det.verdicts(X, keys, variant=v) == "likely_ai"
        hits[v] = {g: (int(is_ai[(gens == g) & (y == 1)].sum()), int(((gens == g) & (y == 1)).sum()))
                   for g in sorted(set(gens[y == 1]))}
        fpr[v] = float((det.verdicts(Xh, kh, variant=v) == "likely_ai").mean())

    folds = leave_one_out(hits, list(VARIANTS))
    final = Counter(f["chosen"] for f in folds.values()).most_common()[0][0]
    logo_h = sum(f["held_out_hits"] for f in folds.values())
    logo_n = sum(f["held_out_n"] for f in folds.values())

    print("variant          " + "  ".join(f"{g:>8}" for g in hits[VARIANTS[0]]) + "   all   LinkedIn-human FPR")
    for v in VARIANTS:
        per = "  ".join(f"{h:>3}/{n:<4}" for h, n in hits[v].values())
        total = sum(h for h, _ in hits[v].values())
        print(f"{v:15} {per}  {total:>2}/{logo_n}   {fpr[v]:.3f}")
    for g, f in folds.items():
        print(f"hold out {g:8} -> chose {f['chosen']:15} held-out recall {f['held_out_hits']}/{f['held_out_n']}")
    print(f"LOGO held-out recall: {logo_h}/{logo_n} | final variant: {final}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "fusion_selection.json").write_text(json.dumps(
        {"hits": hits, "linkedin_human_fpr": fpr, "folds": folds, "final_variant": final,
         "logo_recall": {"hits": logo_h, "n": logo_n}}, indent=2))
    det.variant = final
    det.save(ARTIFACT)
    print(f"saved {ARTIFACT} with variant={final}")


if __name__ == "__main__":
    main()
