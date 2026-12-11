"""Every number for the Results chapter -> results/metrics.json + results/tables.md (TRD §7).

Systems compared on every test:
  - the 4 fusion variants of our detector (VARIANTS; the deployed one is marked in `_deployed_variant`)
  - perplexity-only (GPT-2 sub-score alone, threshold calibrated on validation like the others)
  - RoBERTa-OpenAI: the off-the-shelf GPT-2 output detector (Solaiman et al., 2019) at its default 0.5
"uncertain" and "too_short" count as not-AI. All thresholds come from validation data, never from a test set.

Run:  python -m scripts.evaluate   (after train + select_fusion; bench_latency optional)
"""
import json
import math
from functools import lru_cache

import numpy as np
from sklearn.metrics import roc_auc_score

from ratai import ARTIFACT, FEAT, PROC, RESULTS, SEED, SEED_SKIP, read_jsonl
from ratai.features import LAYOUT_KEYS, PPL_KEYS, STYLE_KEYS
from ratai.model import VARIANTS, Detector, _lr, fpr_threshold
from scripts.train import TRAIN_SETS, VAL_SETS

ROBERTA = "openai-community/roberta-base-openai-detector"
ROB_CACHE = FEAT / "roberta_scores.json"  # text id -> P(fake); saved after every batch, so a stopped run resumes
_rob_cache: dict[str, float] = json.loads(ROB_CACHE.read_text()) if ROB_CACHE.exists() else {}


def metrics(y, pred) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    # balanced accuracy = mean of "AI caught" and "humans passed"; the honest headline on imbalanced sets
    # (52 AI vs 1,000 humans: always answering "human" scores 95% plain accuracy but 50% balanced)
    rates = ([r] if tp + fn else []) + ([1 - fpr] if fp + tn else [])
    return {"n": len(y), "tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0, "fpr": fpr,
            "accuracy": (tp + tn) / len(y) if len(y) else 0.0,
            "balanced_accuracy": sum(rates) / len(rates) if rates else 0.0}


def _delong(y, s):
    """AUC and its DeLong et al. (1988) structural components (per positive, per negative)."""
    y, s = np.asarray(y).astype(bool), np.asarray(s, dtype=float)
    pos, neg = s[y][:, None], s[~y][None, :]
    cmp = (pos > neg) + 0.5 * (pos == neg)
    return cmp.mean(), cmp.mean(1), cmp.mean(0)


def auc_ci(y, s) -> list[float]:
    """DeLong 95% interval for the ROC-AUC (distribution-free, unlike Hanley-McNeil)."""
    a, v10, v01 = _delong(y, s)
    se = math.sqrt(v10.var(ddof=1) / len(v10) + v01.var(ddof=1) / len(v01))
    return [max(0.0, a - 1.96 * se), min(1.0, a + 1.96 * se)]


def paired_delong(y, s1, s2) -> dict:
    """Two-sided DeLong test of AUC(s1) = AUC(s2) on the same texts."""
    a1, v10a, v01a = _delong(y, s1)
    a2, v10b, v01b = _delong(y, s2)
    var = (v10a - v10b).var(ddof=1) / len(v10a) + (v01a - v01b).var(ddof=1) / len(v01a)
    z = (a1 - a2) / math.sqrt(var)
    return {"auc_diff": a1 - a2, "z": z, "p": math.erfc(abs(z) / math.sqrt(2))}


def load(*names):
    """Stack cached features of several sets; also return each row's JSONL record (text, generator, group...)."""
    X, y, rows, keys = [], [], [], None
    for n in names:
        d = np.load(FEAT / f"{n}.npz")
        meta = {r["id"]: r for r in read_jsonl(PROC / f"{n}.jsonl")}
        keys = keys or [str(k) for k in d["keys"]]
        X.append(d["X"]); y.append(d["y"]); rows += [meta[str(i)] for i in d["ids"]]
    return np.vstack(X), np.concatenate(y), keys, rows


@lru_cache(maxsize=1)
def _roberta():
    # Direct batched calls: ~4x faster than the transformers `pipeline` wrapper on this machine.
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ROBERTA)
    model = AutoModelForSequenceClassification.from_pretrained(ROBERTA).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    fake = {v: k for k, v in model.config.id2label.items()}["Fake"]
    return tok, model, dev, fake


def roberta_scores(rows, batch: int = 32) -> np.ndarray:
    import torch
    todo = [r for r in rows if r["id"] not in _rob_cache]
    if todo:
        tok, model, dev, fake = _roberta()
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            enc = tok([r["text"] for r in part], truncation=True, max_length=512, padding=True,
                      return_tensors="pt").to(dev)
            with torch.inference_mode():
                probs = model(**enc).logits.float().softmax(-1)[:, fake].tolist()
            _rob_cache.update({r["id"]: p for r, p in zip(part, probs)})
            ROB_CACHE.write_text(json.dumps(_rob_cache))
            print(f"RoBERTa baseline: {len(_rob_cache)} texts scored", flush=True)
    return np.array([_rob_cache[r["id"]] for r in rows])


def score_systems(det, thr_ppl, X, keys, rows):
    """Verdicts and scores of all six systems on one set: (preds, scores, uncertain-under-deployed-rule)."""
    p_ppl, p_style, p_ai = det.sub_scores(X, keys)
    preds = {v: det.verdicts(X, keys, variant=v) == "likely_ai" for v in VARIANTS}
    scores = {v: det.variant_score(p_ppl, p_style, p_ai, v) for v in VARIANTS}
    preds["perplexity-only"], scores["perplexity-only"] = p_ppl >= thr_ppl, p_ppl
    rob = roberta_scores(rows)
    preds["RoBERTa-OpenAI (0.5)"], scores["RoBERTa-OpenAI (0.5)"] = rob >= 0.5, rob
    uncertain = det.verdicts(X, keys) == "uncertain"
    return preds, scores, uncertain


def main():
    det = Detector.load(ARTIFACT)
    Xva, yva, kva, _ = load(*VAL_SETS)
    thr_ppl = fpr_threshold(det.sub_scores(Xva, kva)[0][yva == 0])

    def systems(X, keys, rows):
        return score_systems(det, thr_ppl, X, keys, rows)

    def report(y, preds, scores, uncertain):
        out = {}
        for s in preds:
            out[s] = metrics(y, preds[s])
            if len(set(np.asarray(y).tolist())) == 2:
                out[s]["roc_auc"] = float(roc_auc_score(y, scores[s]))
                out[s]["roc_auc_ci"] = auc_ci(y, scores[s])
        if len(set(np.asarray(y).tolist())) == 2:
            out["_paired_delong_vs_deployed"] = {s: paired_delong(y, scores[det.variant], scores[s])
                                                 for s in scores if s != det.variant}
        out["_uncertain_rate_deployed"] = float(uncertain.mean())
        return out

    def recall_only(X, keys, rows):
        preds, _, _ = systems(X, keys, rows)
        return {s: float(p.mean()) for s, p in preds.items()}

    R = {"_deployed_variant": det.variant}

    X1, y1, k, rows1 = load("hc3_test")
    R["T1 in-domain (HC3 test)"] = report(y1, *systems(X1, k, rows1))

    Xl, yl, _, rowsl = load("linkedin_human")
    has_seed = SEED.exists()  # T2, T2b, T5 and one T6 column need the private seed set
    if has_seed:
        X2, y2, _, rows2 = load("linkedin_seed")
        pr, sc, un = systems(X2, k, rows2)
        R["T2 LinkedIn seed (frontier AI vs seed humans)"] = report(y2, pr, sc, un)
        gens = np.array([r["generator"] for r in rows2])
        R["T2 recall by generator"] = {s: {g: float(pr[s][gens == g].mean()) for g in sorted(set(gens) - {"human"})}
                                       for s in pr}
        ai2 = np.where(y2 == 1)[0]
        R["T2b frontier AI vs real LinkedIn humans"] = report(
            np.r_[y2[ai2], yl], *systems(np.vstack([X2[ai2], Xl]), k, [rows2[i] for i in ai2] + rowsl))
    else:
        R["T2 / T2b LinkedIn seed"] = SEED_SKIP

    Xg, yg, _, rowsg = load("li_gen_test")
    R["T2c open-model LinkedIn AI vs real LinkedIn humans"] = report(
        np.r_[yg, yl], *systems(np.vstack([Xg, Xl]), k, rowsg + rowsl))

    Xp, yp, _, rowsp = load("hc3_test_para")
    hum = np.where(y1 == 0)[0][: len(yp)]
    R["T3 adversarial (HC3 paraphrased)"] = report(
        np.r_[yp, y1[hum]], *systems(np.vstack([Xp, X1[hum]]), k, rowsp + [rows1[i] for i in hum]))
    src = {r["source_id"] for r in rowsp}
    orig = [i for i, r in enumerate(rows1) if r["id"] in src]
    R["T3 recall on the same texts before paraphrase"] = recall_only(X1[orig], k, [rows1[i] for i in orig])
    R["T3 recall after paraphrase"] = recall_only(Xp, k, rowsp)

    Xt, _, _, rowst = load("toefl")
    pr, _, _ = systems(Xt, k, rowst)
    groups = np.array([r["group"] for r in rowst])
    R["T4 fairness FPR (all human)"] = {s: {g: float(pr[s][groups == g].mean()) for g in ("toefl", "us8", "toefl_polished")}
                                        for s in pr}

    if has_seed:
        Xsp, ysp, _, rowssp = load("linkedin_seed_para")
        R["T5 joint: paraphrased frontier AI vs real LinkedIn humans"] = report(
            np.r_[ysp, yl], *systems(np.vstack([Xsp, Xl]), k, rowssp + rowsl))
        R["T5 recall on seed AI before paraphrase"] = recall_only(X2[ai2], k, [rows2[i] for i in ai2])
        R["T5 recall after paraphrase"] = recall_only(Xsp, k, rowssp)
    else:
        R["T5 paraphrased seed"] = SEED_SKIP

    # The raw GPT-2 statistics with no learned model, oriented so that "more predictable" means "more AI-like".
    zs_sets = {"T1": (X1, y1), "T2c": (np.vstack([Xg, Xl]), np.r_[yg, yl])}
    if has_seed:
        zs_sets["T2b"] = (np.vstack([X2[ai2], Xl]), np.r_[y2[ai2], yl])
    R["Zero-shot statistics: ROC-AUC [DeLong 95% CI]"] = {
        f"{key} (sign {sign:+d})": {t: [float(roc_auc_score(y, sign * X[:, k.index(key)])), *auc_ci(y, sign * X[:, k.index(key)])]
                                   for t, (X, y) in zs_sets.items()}
        for key, sign in (("ppl_mean_nll", -1), ("gltr_top10", 1))}

    Xtr, ytr, ktr, _ = load(*TRAIN_SETS)
    no_layout = Detector(PPL_KEYS, [c for c in STYLE_KEYS if c not in LAYOUT_KEYS], det.C_ppl, det.C_style)
    no_layout.fit(Xtr, ytr, ktr).calibrate(Xva, yva, kva)
    sets = {"HC3 test": (X1, y1)}
    if has_seed:
        sets["frontier vs LinkedIn humans"] = (np.vstack([X2[ai2], Xl]), np.r_[y2[ai2], yl])
    R["T6 ablation: layout features removed (F1)"] = {
        f"{d_name} / {v}": {s: metrics(y, d.verdicts(X, k, variant=v) == "likely_ai")["f1"] for s, (X, y) in sets.items()}
        for d_name, d in (("with layout", det), ("without layout", no_layout))
        for v in dict.fromkeys((det.variant, "fused_gate"))
    }
    if has_seed:  # the same ablation without any threshold
        Xf, yf = sets["frontier vs LinkedIn humans"]
        lay = [ktr.index(c) for c in LAYOUT_KEYS]
        layout_only = _lr(det.C_style).fit(Xtr[:, lay], ytr).predict_proba(Xf[:, lay])[:, 1]
        R["T6 ablation: stylometry ROC-AUC on frontier vs LinkedIn humans"] = {
            name: [float(roc_auc_score(yf, s)), *auc_ci(yf, s)] for name, s in (
                ("with layout", det.sub_scores(Xf, k)[1]), ("without layout", no_layout.sub_scores(Xf, k)[1]),
                ("layout features only", layout_only))}

    for name, key in (("latency.json", "T7 latency (ms)"), ("fusion_selection.json", "T8 leave-one-generator-out selection")):
        f = RESULTS / name
        R[key] = json.loads(f.read_text()) if f.exists() else f"missing: {name}"
    if isinstance(R["T8 leave-one-generator-out selection"], dict):
        R["T8 leave-one-generator-out selection"] = R["T8 leave-one-generator-out selection"]["folds"]

    R["_calibration"] = {"variant": det.variant, "thresholds": det.thresholds, "g": det.g,
                         "fusion_coef": det.fusion.coef_[0].tolist(), "thr_perplexity_only": thr_ppl,
                         "trained_on": det.trained_on}
    R["_too_short_dropped"] = {n: int(np.load(FEAT / f"{n}.npz")["n_short"]) for n in
                               ("hc3_test", "linkedin_seed", "linkedin_human", "li_gen_test", "toefl",
                                "hc3_test_para", "linkedin_seed_para") if (FEAT / f"{n}.npz").exists()}

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(R, indent=2))
    (RESULTS / "tables.md").write_text(to_markdown(R), encoding="utf-8")
    print(to_markdown(R))


def to_markdown(R) -> str:
    out = [f"_Deployed variant: **{R['_deployed_variant']}**_\n"]
    for title, block in R.items():
        if title.startswith("_"):
            continue
        out.append(f"### {title}\n")
        first = next(iter(block.values())) if isinstance(block, dict) else None
        if isinstance(first, dict) and "f1" in first:
            out.append("| System | n | Accuracy | Balanced acc. | Precision | Recall | F1 | FPR | TP/FP/TN/FN | ROC-AUC |\n"
                       "|---|---|---|---|---|---|---|---|---|---|")
            for s, m in block.items():
                if not s.startswith("_"):
                    out.append(f"| {s} | {m['n']} | {m['accuracy']:.3f} | {m['balanced_accuracy']:.3f} | "
                               f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['fpr']:.3f} | "
                               f"{m['tp']}/{m['fp']}/{m['tn']}/{m['fn']} | {m.get('roc_auc', float('nan')):.3f} |")
            out.append(f"\nUncertain (abstained) rate, deployed variant: {block['_uncertain_rate_deployed']:.3f}")
        elif isinstance(first, dict):
            cols = list(first)
            out.append("| | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
            for s, row in block.items():
                out.append(f"| {s} | " + " | ".join(f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c])
                                                   for c in cols) + " |")
        elif isinstance(first, float):
            out.append("| System | Recall |\n|---|---|")
            out += [f"| {s} | {v:.3f} |" for s, v in block.items()]
        else:
            out.append(f"```\n{json.dumps(block, indent=2)}\n```")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    main()
