"""The paper's additional experiments (tests T9-T16) -> results/extra_metrics.json.

Run:  python -m scripts.extra_experiments            (all of them)
      python -m scripts.extra_experiments E1 E5      (some; the saved results of the others are kept)
Needs the trained artifact, cached features (scripts.featurize) and the private seed set.

E1  feature-group ablation: every combination of perplexity / linguistic / layout features
E2  95% stratified-bootstrap intervals for precision, recall, F1, FPR, balanced accuracy, average precision
E3  precision-recall curves (points for scripts/make_figures.py)
E4  confusion matrices: 2x2 per system, AI / uncertain / human for the deployed rule, verdicts on the essays
E5  calibration (ECE, Brier, reliability bins) and coverage (risk-coverage curve, abstention operating point)
E6  author-level vs random splitting of the human LinkedIn posts
E7  cross-generator validation: each open model left out of training in turn
E8  error analysis of the deployed rule on T2b (aggregates only; example texts go to artifacts/, never results/)
E9  post length: natural-length buckets, and texts truncated to the same N words (re-extracts features)
E10 formatting normalisation: line breaks, bullets and emoji removed (re-extracts features, retrains a format-blind model)
E11 zero-shot baselines: Binoculars and Fast-DetectGPT with a 0.5B Qwen2.5 pair
E12 light hand edits of the seed posts (T14; needs data/human_edit/, not shared)
E13 fresh frontier set written after the detector was frozen (T15; data/fresh_frontier/)
E14 the seed posts rewritten in one author's voice by an LLM (T16; needs data/voice_rewrite/, not shared)
Every threshold comes from validation data at the 5% FPR budget, as in the main evaluation.
"""
import itertools
import json
import re
import sys
from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from ratai import ARTIFACT, FEAT, PROC, RESULTS, ROOT, SEED, SEED_SKIP, read_jsonl, write_jsonl
from ratai.features import LAYOUT_KEYS, PPL_KEYS, STYLE_KEYS
from ratai.model import Detector, _logit, _lr, fpr_threshold
from ratai.stylometry import _BULLET, _EMOJI
from ratai.text import _WORD
from scripts.evaluate import auc_ci, load, metrics, paired_delong, score_systems
from scripts.featurize import featurize
from scripts.train import TRAIN_SETS, VAL_SETS

OUT = RESULTS / "extra_metrics.json"
MAIN = ["style_only", "fused_gate", "perplexity-only", "RoBERTa-OpenAI (0.5)"]
LING_KEYS = [c for c in STYLE_KEYS if c not in LAYOUT_KEYS]
GROUPS = {"perplexity": PPL_KEYS, "linguistic": LING_KEYS, "layout": LAYOUT_KEYS}
STAT_NAMES = ["precision", "recall", "f1", "fpr", "balanced_accuracy", "average_precision"]
N_BOOT = 2000


# ---------- shared ----------

class Ctx:
    """Everything the experiments share: the deployed detector, train/val features and the four test sets."""

    def __init__(self):
        if not SEED.exists():
            raise SystemExit(SEED_SKIP)
        self.det = Detector.load(ARTIFACT)
        self.Xtr, self.ytr, self.k, _ = load(*TRAIN_SETS)
        self.Xva, self.yva, _, _ = load(*VAL_SETS)
        self.thr_ppl = fpr_threshold(self.det.sub_scores(self.Xva, self.k)[0][self.yva == 0])
        X1, y1, _, r1 = load("hc3_test")
        Xg, yg, _, rg = load("li_gen_test")
        Xl, yl, _, rl = load("linkedin_human")
        X2, y2, _, r2 = load("linkedin_seed")
        Xs, ys, _, rs = load("linkedin_seed_para")
        a = np.flatnonzero(y2 == 1)
        self.T = {"T1": (X1, y1, r1),
                  "T2c": (np.vstack([Xg, Xl]), np.r_[yg, yl], rg + rl),
                  "T2b": (np.vstack([X2[a], Xl]), np.r_[y2[a], yl], [r2[i] for i in a] + rl),
                  "T5": (np.vstack([Xs, Xl]), np.r_[ys, yl], rs + rl)}
        self._sys = {}

    def cols(self, keys):
        return [self.k.index(c) for c in keys]

    def systems(self, t):
        if t not in self._sys:
            X, _, rows = self.T[t]
            self._sys[t] = score_systems(self.det, self.thr_ppl, X, self.k, rows)
        return self._sys[t]


def auc_block(y, s):
    return [float(roc_auc_score(y, s)), *auc_ci(y, s)]


def summary(y, pred, s=None):
    m = metrics(y, pred)
    out = {k: m[k] for k in ("tp", "fp", "tn", "fn", "precision", "recall", "f1", "fpr")}
    if s is not None and len(set(np.asarray(y).tolist())) == 2:
        out["auc"] = auc_block(y, s)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


# ---------- E1 feature-group ablation ----------

def e1(c):
    out, scores = {}, {}
    for r in (1, 2, 3):
        for combo in itertools.combinations(GROUPS, r):
            name, cols = " + ".join(combo), c.cols([f for g in combo for f in GROUPS[g]])
            m = _lr(c.det.C_style).fit(c.Xtr[:, cols], c.ytr)
            thr = fpr_threshold(m.predict_proba(c.Xva[:, cols])[:, 1][c.yva == 0])
            out[name] = {"n_features": len(cols)}
            for t in ("T1", "T2c", "T2b"):
                X, y, _ = c.T[t]
                s = scores[name, t] = m.predict_proba(X[:, cols])[:, 1]
                out[name][t] = summary(y, s >= thr, s)
    ref = "linguistic + layout"  # = the deployed stylometric sub-model (same features, same C)
    for name in out:
        for t in ("T2c", "T2b"):
            if name != ref:
                out[name][t]["paired_delong_vs_stylometry"] = paired_delong(c.T[t][1], scores[ref, t], scores[name, t])
    return out


# ---------- E2 / E3 / E4 intervals, PR curves, confusion matrices ----------

def _stats(y, pred, s):
    m = metrics(y, pred)
    return [m["precision"], m["recall"], m["f1"], m["fpr"], m["balanced_accuracy"], average_precision_score(y, s)]


def boot(y, pred, s, seed=0):
    """Stratified bootstrap (class sizes fixed), percentile 95% intervals: {stat: [point, lo, hi]}."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    reps = np.array([_stats(y[i], pred[i], s[i]) for i in
                     (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(N_BOOT))])
    lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
    return {n: [float(p), float(a), float(b)] for n, p, a, b in zip(STAT_NAMES, _stats(y, pred, s), lo, hi)}


def pr_points(y, s, pred, n=150):
    p, r, _ = precision_recall_curve(y, s)
    i = np.unique(np.linspace(0, len(p) - 1, n).astype(int))
    op = metrics(y, pred)
    return {"recall": r[i].round(4).tolist(), "precision": p[i].round(4).tolist(),
            "operating_point": [op["recall"], op["precision"]], "ap": float(average_precision_score(y, s)),
            "prevalence": float(np.mean(y))}


def e2(c):
    out = {}
    for t in c.T:
        y = c.T[t][1]
        preds, scores, _ = c.systems(t)
        out[t] = {s: boot(y, preds[s], scores[s]) for s in preds}
        print(f"E2 {t} done", flush=True)
    return out


def e3(c):
    out = {}
    for t in ("T2b", "T2c", "T5"):
        preds, scores, _ = c.systems(t)
        out[t] = {s: pr_points(c.T[t][1], scores[s], preds[s]) for s in MAIN}
    return out


def e4(c):
    V3 = ("likely_ai", "uncertain", "likely_human")
    out = {}
    for t in c.T:
        X, y, _ = c.T[t]
        preds, _, _ = c.systems(t)
        verd = c.det.verdicts(X, c.k)
        out[t] = {s: {k: metrics(y, preds[s])[k] for k in ("tp", "fp", "tn", "fn")} for s in preds}
        out[t]["_deployed_3way"] = {lab: {v: int(((y == li) & (verd == v)).sum()) for v in V3}
                                    for lab, li in (("ai", 1), ("human", 0))}
    Xt, _, _, rt = load("toefl")
    preds, _, _ = score_systems(c.det, c.thr_ppl, Xt, c.k, rt)
    groups = np.array([r["group"] for r in rt])
    verd = c.det.verdicts(Xt, c.k)
    out["T4"] = {s: {g: {"flagged": int(preds[s][groups == g].sum()), "n": int((groups == g).sum()),
                         "fpr_wilson_ci": wilson(int(preds[s][groups == g].sum()), int((groups == g).sum()))}
                     for g in ("toefl", "us8", "toefl_polished")} for s in preds}
    out["T4"]["_deployed_3way"] = {g: {v: int(((groups == g) & (verd == v)).sum()) for v in V3}
                                   for g in ("toefl", "us8", "toefl_polished")}
    return out


# ---------- E5 calibration and coverage ----------

def ece(y, s, bins=10):
    idx = np.clip(np.digitize(s, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    rows, e = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append([float(s[m].mean()), float(y[m].mean()), int(m.sum())])
            e += m.mean() * abs(s[m].mean() - y[m].mean())
    return float(e), rows


def e5(c):
    det, V = c.det, c.det.variant
    sets = {"validation": (c.Xva, c.yva), **{t: c.T[t][:2] for t in ("T1", "T2c", "T2b")}}
    cal = {}
    for name, (X, y) in sets.items():
        p_ppl, p_style, p_ai = det.sub_scores(X, c.k)
        cal[name] = {}
        for sname, s in (("style_only (deployed)", p_style), ("fused", p_ai), ("perplexity-only", p_ppl)):
            e, bins = ece(y, s)
            cal[name][sname] = {"ece": e, "brier": float(np.mean((s - y) ** 2)), "bins": bins,
                                "prevalence": float(np.mean(y))}
    tau, tau_h = det.thresholds[V]
    cov = {"thresholds": {"tau_ai": tau, "tau_human": tau_h}}
    for t in ("T1", "T2c", "T2b"):
        X, y, _ = c.T[t]
        s = det.variant_score(*det.sub_scores(X, c.k), V)
        pred = s >= tau
        order = np.argsort(-np.abs(_logit(s) - _logit(tau)))  # most confident first
        curve = []
        for q in np.linspace(0.3, 1.0, 15):
            keep = order[:max(1, int(round(q * len(s))))]
            yk, pk = y[keep], pred[keep]
            rec, fpr = pk[yk == 1].mean(), pk[yk == 0].mean()
            curve.append({"coverage": float(q), "recall": float(rec), "fpr": float(fpr),
                          "balanced_error": float(1 - (rec + 1 - fpr) / 2), "n_ai_kept": int((yk == 1).sum())})
        verd = det.verdicts(X, c.k)
        dec = verd != "uncertain"
        ai_call = verd == "likely_ai"
        cov[t] = {"risk_coverage": curve, "deployed": {
            "coverage": float(dec.mean()), "coverage_ai": float(dec[y == 1].mean()), "coverage_human": float(dec[y == 0].mean()),
            "recall_on_decided": float(ai_call[dec & (y == 1)].mean()), "fpr_on_decided": float(ai_call[dec & (y == 0)].mean())}}
    return {"calibration": cal, "coverage": cov}


# ---------- E6 author-level vs random split ----------

def e6(c, n_seeds=10):
    parts = [load(n) for n in ("li_human_train", "li_human_val", "linkedin_human")]
    Xh = np.vstack([p[0] for p in parts])
    authors = np.array([r["author"] for p in parts for r in p[3]])
    Xhc, yhc, _, _ = load("hc3_train")
    Xgt, ygt, _, _ = load("li_gen_train")
    Xg, _, _, _ = load("li_gen_test")
    Xf = c.T["T2b"][0][c.T["T2b"][1] == 1]
    res = {"author": [], "random": []}
    for seed in range(n_seeds):
        tr_a, te_a = next(GroupShuffleSplit(1, test_size=0.5, random_state=seed).split(Xh, groups=authors))
        tr_r, te_r = next(ShuffleSplit(1, test_size=len(te_a), random_state=seed).split(Xh))
        for split, (tr, te) in (("author", (tr_a, te_a)), ("random", (tr_r, te_r))):
            Xtr = np.vstack([Xhc, Xgt, Xh[tr]])
            ytr = np.r_[yhc, ygt, np.zeros(len(tr), int)]
            row = {"n_test_humans": int(len(te)), "shared_authors": int(len(set(authors[tr]) & set(authors[te])))}
            for sub, keys in (("stylometry", STYLE_KEYS), ("perplexity", PPL_KEYS)):
                cols = c.cols(keys)
                m = _lr(c.det.C_style).fit(Xtr[:, cols], ytr)
                for tname, Xai in (("open_models", Xg), ("frontier", Xf)):
                    X = np.vstack([Xai, Xh[te]])
                    y = np.r_[np.ones(len(Xai), int), np.zeros(len(te), int)]
                    row[f"{sub}_auc_{tname}"] = float(roc_auc_score(y, m.predict_proba(X[:, cols])[:, 1]))
            res[split].append(row)
    agg = {split: {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))]
                   for k in rows[0]} for split, rows in res.items()}
    return {"mean_sd": agg, "runs": res, "n_authors": int(len(set(authors))), "n_posts": int(len(Xh))}


# ---------- E7 cross-generator validation ----------

def e7(c):
    sets = {n: load(n) for n in ("hc3_train", "li_gen_train", "li_human_train", "hc3_val", "li_gen_val",
                                 "li_human_val", "li_gen_test")}
    Xl, yl, _, _ = load("linkedin_human")
    gen = {n: np.array([r["generator"] for r in sets[n][3]]) for n in ("li_gen_train", "li_gen_val", "li_gen_test")}

    def stack(names, drop):
        Xs, ys = [], []
        for n in names:
            X, y = sets[n][0], sets[n][1]
            keep = gen[n] != drop if n in gen else np.ones(len(y), bool)
            Xs.append(X[keep]); ys.append(y[keep])
        return np.vstack(Xs), np.concatenate(ys)

    def score(d, X, y):
        p_ppl, p_style, p_ai = d.sub_scores(X, c.k)
        o = {"perplexity_auc": auc_block(y, p_ppl)}
        for v in ("style_only", "fused_gate"):
            o[v] = summary(y, d.verdicts(X, c.k, variant=v) == "likely_ai", d.variant_score(p_ppl, p_style, p_ai, v))
        return o

    out = {}
    Xf, yf, _ = c.T["T2b"]
    for g in sorted(set(gen["li_gen_train"])):
        Xtr, ytr = stack(("hc3_train", "li_gen_train", "li_human_train"), g)
        Xva, yva = stack(("hc3_val", "li_gen_val", "li_human_val"), g)
        d = Detector(PPL_KEYS, STYLE_KEYS, c.det.C_ppl, c.det.C_style).fit(Xtr, ytr, c.k).calibrate(Xva, yva, c.k)
        Xg = np.vstack([sets[n][0][gen[n] == g] for n in gen])
        Xgt = sets["li_gen_test"][0][gen["li_gen_test"] == g]
        held = (np.vstack([Xg, Xl]), np.r_[np.ones(len(Xg), int), yl])
        out[g] = {"n_heldout_posts": int(len(Xg)),
                  "held_out_generator_vs_linkedin_humans": score(d, *held),
                  "same_test_posts_model_trained_with_it": score(c.det, np.vstack([Xgt, Xl]), np.r_[np.ones(len(Xgt), int), yl]),
                  "same_test_posts_model_without_it": score(d, np.vstack([Xgt, Xl]), np.r_[np.ones(len(Xgt), int), yl]),
                  "frontier_T2b": score(d, Xf, yf)}
        print(f"E7 left out {g}", flush=True)
    return out


# ---------- E8 error analysis ----------

PROFILE = ["paragraphs_per_100w", "bullet_line_ratio", "emoji_per_100w", "sent_len_mean", "sent_len_cv",
           "first_person_rate", "second_person_rate", "p_exclaim", "p_question", "p_colon", "mattr_50", "hapax_ratio"]


def e8(c):
    det = c.det
    X, y, rows = c.T["T2b"]
    verd = det.verdicts(X, c.k)
    pred = verd == "likely_ai"
    grp = np.where(y == 1, np.where(pred, "TP", "FN"), np.where(pred, "FP", "TN"))
    scaler, lr = det.style_pipe[0], det.style_pipe[-1]
    contrib = (X[:, c.cols(det.style_keys)] - scaler.mean_) / scaler.scale_ * lr.coef_[0]
    nwords = np.exp(X[:, c.k.index("log_n_words")])
    out = {"counts": dict(Counter(grp.tolist())),
           "fn_verdicts": dict(Counter(verd[grp == "FN"].tolist())),
           "fn_by_generator": dict(Counter(rows[i]["generator"] for i in np.flatnonzero(grp == "FN"))),
           "median_words": {g: float(np.median(nwords[grp == g])) for g in ("TP", "FN", "FP", "TN")},
           "feature_means": {g: {f: float(X[grp == g, c.k.index(f)].mean()) for f in PROFILE} for g in ("TP", "FN", "FP", "TN")},
           "top_reasons": {}}
    for g, sign in (("FP", 1), ("FN", -1), ("TP", 1)):
        cnt = Counter(det.style_keys[j] for i in np.flatnonzero(grp == g) for j in np.argsort(-sign * contrib[i])[:3])
        out["top_reasons"][g] = cnt.most_common(10)
    # Who gets flagged: false positives per (anonymised) author, test authors with >= 10 posts
    hum = [i for i in range(len(rows)) if y[i] == 0]
    names = sorted({rows[i]["author"] for i in hum})
    alias = {a: f"A{j + 1:02d}" for j, a in enumerate(names)}
    per = Counter(alias[rows[i]["author"]] for i in hum)
    fp = Counter(alias[rows[i]["author"]] for i in hum if pred[i])
    fpr_by = {a: [fp[a], per[a], fp[a] / per[a]] for a in per if per[a] >= 10}
    shares = sorted(fp.values(), reverse=True)
    out["authors"] = {"n_authors": len(per), "authors_with_any_fp": len(fp),
                      "fp_share_top3_authors": sum(shares[:3]) / max(sum(shares), 1),
                      "fpr_by_author_n_ge_10": dict(sorted(fpr_by.items(), key=lambda kv: -kv[1][2]))}
    # Example texts stay local (artifacts/ is git-ignored): real people's posts are not ours to publish.
    ex = ["# T2b error examples (deployed rule) - local only, do not publish\n"]
    for g, n in (("FP", 12), ("FN", 12)):
        idx = np.flatnonzero(grp == g)
        idx = idx[np.argsort(-np.abs(contrib[idx].sum(1)))][:n]
        ex.append(f"\n## {g}\n")
        for i in idx:
            reasons = det.explain(dict(zip(c.k, X[i].tolist())), "likely_ai" if g == "FP" else "likely_human",
                                  *(float(v[0]) for v in det.sub_scores(X[i:i + 1], c.k)[:2]))
            ex.append(f"\n### {rows[i]['id']} ({rows[i].get('generator')}, {int(nwords[i])} words, verdict {verd[i]})\n"
                      + "\n".join(f"- {r}" for r in reasons) + "\n\n> " + rows[i]["text"][:600].replace("\n", "\n> ") + "\n")
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "error_examples.md").write_text("".join(ex), encoding="utf-8")
    return out


# ---------- E9 / E10 need features re-extracted from changed text ----------

DERIVED = "derived"


def derive(name: str, rows: list[dict], fn, tag: str) -> str:
    """Write fn(text) for every row to data/processed/derived/<tag>_<name>.jsonl, featurize once, return the set name."""
    out = f"{DERIVED}/{tag}_{name}"
    if not (FEAT / f"{out}.npz").exists():
        new = [{**r, "id": f"{tag}:{r['id']}", "text": t} for r in rows if (t := fn(r["text"])) is not None]
        write_jsonl(PROC / f"{out}.jsonl", new)
        (FEAT / DERIVED).mkdir(parents=True, exist_ok=True)
        featurize(out)
    return out


def truncate(n):
    def f(text):
        m = list(_WORD.finditer(text))
        return text[:m[n - 1].end()] if len(m) >= n else None  # shorter texts are left out, so lengths match
    return f


_JOINERS = re.compile("[️‍]")


def flatten(text: str) -> str:
    """One plain paragraph: no line breaks, bullet markers or emoji. A line that ended without punctuation gets a
    full stop, because a line break also ended a sentence for the splitter."""
    lines = []
    for ln in text.split("\n"):
        ln = _JOINERS.sub("", _EMOJI.sub("", _BULLET.sub("", ln))).strip()
        if ln:
            lines.append(ln if ln[-1] in ".!?:;,…" else ln + ".")
    return " ".join(lines)


def _test_rows():
    seed = [r for r in read_jsonl(SEED) if r["label"] == 1]
    return {"hc3_test": read_jsonl(PROC / "hc3_test.jsonl"), "li_gen_test": read_jsonl(PROC / "li_gen_test.jsonl"),
            "linkedin_human": read_jsonl(PROC / "linkedin_human.jsonl"), "linkedin_seed": seed}


def _tests_from(names):
    """T1 / T2c / T2b assembled from derived sets (same pairing as the main evaluation)."""
    d = {k: load(v) for k, v in names.items()}
    cat = lambda *ks: (np.vstack([d[k][0] for k in ks]), np.concatenate([d[k][1] for k in ks]),
                       [r for k in ks for r in d[k][3]])
    return {"T1": cat("hc3_test"), "T2c": cat("li_gen_test", "linkedin_human"), "T2b": cat("linkedin_seed", "linkedin_human")}


def e9(c):
    out = {"buckets": {}, "truncated": {}}
    edges = [50, 100, 150, 200, 300, 10 ** 9]
    for t in ("T1", "T2c", "T2b"):
        X, y, _ = c.T[t]
        preds, scores, _ = c.systems(t)
        w = np.exp(X[:, c.k.index("log_n_words")])
        out["buckets"][t] = {}
        for lo, hi in zip(edges, edges[1:]):
            m = (w >= lo - 0.5) & (w < hi - 0.5)
            key = f"{lo}-{hi - 1}" if hi < 10 ** 9 else f"{lo}+"
            row = {"n_ai": int((y[m] == 1).sum()), "n_human": int((y[m] == 0).sum())}
            for s in MAIN:
                row[s] = {"recall": float(preds[s][m & (y == 1)].mean()) if row["n_ai"] else None,
                          "fpr": float(preds[s][m & (y == 0)].mean()) if row["n_human"] else None,
                          "auc": float(roc_auc_score(y[m], scores[s][m])) if min(row["n_ai"], row["n_human"]) >= 5 else None}
            out["buckets"][t][key] = row
    rows = _test_rows()
    for n in (50, 100, 150, 200):
        T = _tests_from({k: derive(k, v, truncate(n), f"trunc{n}") for k, v in rows.items()})
        out["truncated"][n] = {}
        for t, (X, y, rr) in T.items():
            preds, scores, _ = score_systems(c.det, c.thr_ppl, X, c.k, rr)
            out["truncated"][n][t] = {"n_ai": int(y.sum()), "n_human": int((y == 0).sum()),
                                      **{s: summary(y, preds[s], scores[s]) for s in preds}}
        print(f"E9 truncated to {n} words done", flush=True)
    return out


def e10(c):
    rows = _test_rows()
    T = _tests_from({k: derive(k, v, flatten, "flat") for k, v in rows.items()})
    out = {"deployed_model_on_flattened_text": {}, "format_blind_model": {}}
    for t, (X, y, rr) in T.items():
        preds, scores, _ = score_systems(c.det, c.thr_ppl, X, c.k, rr)
        out["deployed_model_on_flattened_text"][t] = {s: summary(y, preds[s], scores[s]) for s in preds}
    # Retrain on flattened training and validation text: what is left once formatting cannot be seen at all.
    tr = [derive(n, read_jsonl(PROC / f"{n}.jsonl"), flatten, "flat") for n in TRAIN_SETS]
    va = [derive(n, read_jsonl(PROC / f"{n}.jsonl"), flatten, "flat") for n in VAL_SETS]
    Xtr, ytr, _, _ = load(*tr)
    Xva, yva, _, _ = load(*va)
    d = Detector(PPL_KEYS, STYLE_KEYS, c.det.C_ppl, c.det.C_style).fit(Xtr, ytr, c.k).calibrate(Xva, yva, c.k)
    thr_ppl = fpr_threshold(d.sub_scores(Xva, c.k)[0][yva == 0])
    for t, (X, y, rr) in T.items():
        preds, scores, _ = score_systems(d, thr_ppl, X, c.k, rr)
        out["format_blind_model"][t] = {s: summary(y, preds[s], scores[s]) for s in preds if s != "RoBERTa-OpenAI (0.5)"}
    out["format_blind_model"]["fusion_coef"] = d.fusion.coef_[0].tolist()
    return out


# ---------- E11 zero-shot baselines ----------

# Note: 0.5B pair because both models must fit a 6 GB laptop GPU at once; the papers' 7B pairs need ~28 GB.
OBSERVER, PERFORMER = "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"
ZS_CACHE = FEAT / "zeroshot_scores.json"  # text id -> scores; a stopped run resumes


def zero_shot_scores(rows) -> dict:
    """Binoculars (Hans et al., 2024) and analytic Fast-DetectGPT (Bao et al., 2024; sampling = observer,
    scoring = performer), both from one forward pass of each model, both oriented so higher = more AI-like."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cache = json.loads(ZS_CACHE.read_text()) if ZS_CACHE.exists() else {}
    todo = [r for r in rows if r["id"] not in cache]
    if todo:
        tok = AutoTokenizer.from_pretrained(OBSERVER)
        obs, perf = (AutoModelForCausalLM.from_pretrained(n, dtype=torch.float16).to("cuda").eval()
                     for n in (OBSERVER, PERFORMER))
        for j, r in enumerate(todo, 1):
            ids = tok(r["text"], truncation=True, max_length=512, return_tensors="pt").input_ids.to("cuda")
            with torch.inference_mode():
                lso = obs(ids).logits[0, :-1].float().log_softmax(-1)
                lsp = perf(ids).logits[0, :-1].float().log_softmax(-1)
                po, y = lso.exp(), ids[0, 1:]
                ll = lsp.gather(1, y[:, None])[:, 0]           # performer log-likelihood of each token
                mu = (po * lsp).sum(-1)                         # E_observer[log p_performer] per position
                var = (po * lsp.square()).sum(-1) - mu.square()
                cache[r["id"]] = {"binoculars": float(ll.mean() / -mu.mean()),  # -(log-PPL / cross-PPL)
                                  "fast_detectgpt": float((ll.sum() - mu.sum()) / var.sum().sqrt())}
            if j % 500 == 0 or j == len(todo):
                ZS_CACHE.write_text(json.dumps(cache))
                print(f"zero-shot baselines: {j}/{len(todo)}", flush=True)
    return {k: np.array([cache[r["id"]][k] for r in rows]) for k in ("binoculars", "fast_detectgpt")}


def e11(c):
    _, yva, _, rva = load(*VAL_SETS)
    zv = zero_shot_scores(rva)
    thr = {k: fpr_threshold(v[yva == 0]) for k, v in zv.items()}
    out = {"models": [OBSERVER, PERFORMER], "thresholds": thr}
    for t in c.T:
        _, y, rows = c.T[t]
        z = zero_shot_scores(rows)
        style = c.systems(t)[1]["style_only"]
        out[t] = {k: {**summary(y, z[k] >= thr[k], z[k]), "paired_delong_stylometry_minus_this": paired_delong(y, style, z[k])}
                  for k in z}
    _, _, _, rt = load("toefl")
    z = zero_shot_scores(rt)
    groups = np.array([r["group"] for r in rt])
    out["T4"] = {k: {g: [int((v >= thr[k])[groups == g].sum()), int((groups == g).sum())]
                     for g in ("toefl", "us8", "toefl_polished")} for k, v in z.items()}
    return out


# ---------- E12 human-edited AI posts, E13 fresh frontier set (both need files the authors supply) ----------

EDITS = ROOT / "data" / "human_edit" / "posts_to_edit.txt"
FRESH_DIR = ROOT / "data" / "fresh_frontier"
# any run of '=' around the markers: some chat UIs shorten "=====" when a reply is copied out (Gemini gave "=POST 01=")
_BLOCK = re.compile(r"=+POST (\d+)(?: \| ([^\s=]+))?=+[ \t]*\n(.*?)\n[ \t]*=+END=+", re.S)
_BRACKET = re.compile(r"\[[^\]\n]{1,60}\]")  # leftover placeholders, dropped as in scripts/generate_linkedin.py


def _evaluate_ai_set(c, X, rows, y_ai=None):
    """AI posts against the 1,000 real LinkedIn test posts, every system incl. zero-shot baselines (E11 thresholds)."""
    Xl, yl, _, rl = load("linkedin_human")
    Xa, ya, rr = np.vstack([X, Xl]), np.r_[np.ones(len(X), int), yl], rows + rl
    preds, scores, _ = score_systems(c.det, c.thr_ppl, Xa, c.k, rr)
    preds, scores = dict(preds), dict(scores)
    if ZS_CACHE.exists():
        _, yva, _, rva = load(*VAL_SETS)
        zv, z = zero_shot_scores(rva), zero_shot_scores(rr)
        for k in z:
            preds[k], scores[k] = z[k] >= fpr_threshold(zv[k][yva == 0]), z[k]
    out = {s: summary(ya, preds[s], scores[s]) for s in preds}
    if not ZS_CACHE.exists():  # say so, or a run without E11 silently loses the baseline columns
        out["_zero_shot"] = "skipped: run E11 first, it builds the Binoculars / Fast-DetectGPT score cache"
    # each assistant's posts alone against the same human posts, every system at its unchanged threshold
    gens, human = np.array([r.get("generator", "") for r in rows]), np.ones(len(rl), bool)
    out["_by_generator"] = {g: {s: summary(ya[m], preds[s][m], scores[s][m]) for s in preds}
                            for g in sorted(set(gens)) for m in [np.r_[gens == g, human]]}
    out["_paired_delong_vs_deployed"] = {s: paired_delong(ya, scores[c.det.variant], scores[s])
                                         for s in scores if s != c.det.variant}
    return out


VOICE = ROOT / "data" / "voice_rewrite" / "posts.txt"


def _changed_seed(path, tag):
    """Seed frontier posts whose text in `path` differs from the original, as rows of a derived set."""
    import hashlib
    orig = {r["id"]: r for r in read_jsonl(SEED)}
    # the text hash is part of the id: the zero-shot cache is keyed by id, and these files change as people edit them
    return [{**orig[i], "id": f"{tag}:{i}:{hashlib.md5(t.strip().encode()).hexdigest()[:8]}", "text": t.strip(), "source_id": i}
            for _, i, t in _BLOCK.findall(path.read_text(encoding="utf-8")) if t.strip() != orig[i]["text"].strip()]


def _before_after(c, path, tag):
    """The same seed posts before and after a change (E12 hand edits, E14 voice rewrite), at unchanged thresholds."""
    import difflib
    if not path.exists():
        return f"missing: {path.relative_to(ROOT)}"
    edited = _changed_seed(path, tag)
    if not edited:
        return "no post has been edited yet"
    name = f"{DERIVED}/{tag}_seed"
    write_jsonl(PROC / f"{name}.jsonl", edited)
    (FEAT / DERIVED).mkdir(parents=True, exist_ok=True)
    featurize(name)  # always re-run: the file changes as people edit
    Xe, _, keys, re_ = load(name)
    X2, y2, _, r2 = load("linkedin_seed")
    pos = {r["id"]: j for j, r in enumerate(r2)}
    src = [pos[r["source_id"]] for r in re_]
    orig = {r["id"]: r for r in r2}
    changed = [1 - difflib.SequenceMatcher(None, orig[r["source_id"]]["text"].split(), r["text"].split()).ratio() for r in re_]
    col = {k: keys.index(k) for k in ["log_n_words", *LAYOUT_KEYS]}
    shape = lambda X: {"median_words": float(np.median(np.exp(X[:, col["log_n_words"]]))),
                       **{k: float(np.median(X[:, col[k]])) for k in LAYOUT_KEYS}}
    return {"n_edited": len(re_), "share_of_words_changed": {"median": float(np.median(changed)), "min": float(min(changed)),
                                                            "max": float(max(changed))},
            "shape": {"before": shape(X2[src]), "after": shape(Xe)},
            "before_edit": _evaluate_ai_set(c, X2[src], [r2[j] for j in src]),
            "after_edit": _evaluate_ai_set(c, Xe, re_)}


def e12(c):
    return _before_after(c, EDITS, "edited")


def e14(c):
    """T16: the same 52 seed posts rewritten by an LLM in a real author's voice (data/voice_rewrite/posts.txt)."""
    return _before_after(c, VOICE, "voice")


def e13(c):
    from scripts.build_seed import MARKDOWN, strip_preamble
    from ratai.text import normalize, words
    files = sorted(p for p in FRESH_DIR.glob("*.txt") if p.name != "PROMPT.txt")
    if not files:
        return "missing: data/fresh_frontier/<assistant>.txt"
    rows, dropped, meta = [], [], {}
    for p in files:
        raw = p.read_text(encoding="utf-8")
        meta[p.stem] = dict(re.findall(r"^(model|date)\s*:\s*(.+)$", raw, re.M | re.I))
        for num, _, body in _BLOCK.findall(raw):
            t = strip_preamble(normalize(MARKDOWN.sub("", body)))
            why = "placeholder" if _BRACKET.search(t) else "under 50 words" if len(words(t)) < 50 else None
            (dropped if why else rows).append({"id": f"fresh_{p.stem}_{num}", "text": t, "label": 1, "generator": p.stem,
                                               "prompt_id": int(num), "domain": "linkedin", **({"why": why} if why else {})})
    write_jsonl(PROC / "fresh_frontier.jsonl", rows)
    featurize("fresh_frontier")
    X, _, _, rr = load("fresh_frontier")
    return {"assistants": meta, "n_posts": dict(Counter(r["generator"] for r in rr)),
            "dropped": [(r["id"], r["why"]) for r in dropped], "results": _evaluate_ai_set(c, X, rr)}


EXPERIMENTS = {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E7": e7, "E8": e8, "E9": e9, "E10": e10,
               "E11": e11, "E12": e12, "E13": e13, "E14": e14}


def main():
    wanted = sys.argv[1:] or list(EXPERIMENTS)
    R = json.loads(OUT.read_text()) if OUT.exists() else {}
    c = Ctx()
    for name in wanted:
        print(f"--- {name}", flush=True)
        R[name] = EXPERIMENTS[name](c)
        OUT.write_text(json.dumps(R, indent=1, default=float))  # saved after each, so a crash keeps earlier results
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
