"""Dual-score detector: two logistic sub-models stacked into a fusion model (TRD §4)."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_LABELS = {
    "ppl_mean_nll": "overall predictability to GPT-2 (log-perplexity)",
    "ppl_sent_mean": "average sentence log-perplexity",
    "ppl_sent_std": "variation in sentence-level predictability",
    "ppl_sent_max": "surprise of the most unexpected sentence",
    "burstiness": "sentence-to-sentence predictability burstiness",
    "gltr_top10": "share of words that were GPT-2's top-10 guesses",
    "sent_len_std": "variation in sentence length",
    "sent_len_cv": "relative variation in sentence length",
    "sent_len_mean": "average sentence length",
    "mattr_50": "vocabulary diversity (MATTR)",
    "hapax_ratio": "share of words used only once",
    "avg_word_len": "average word length",
    "log_n_words": "post length (log word count)",
    "p_dash": "dash usage",
    "p_colon": "colon usage",
    "p_comma": "comma usage",
    "p_semicolon": "semicolon usage",
    "p_exclaim": "exclamation-mark usage",
    "p_question": "question-mark usage",
    "p_paren": "parenthesis usage",
    "p_quote": "quotation-mark usage",
    "bullet_line_ratio": "share of bulleted lines",
    "emoji_per_100w": "emoji usage",
    "paragraphs_per_100w": "paragraph density",
    "first_person_rate": "first-person singular ('I', 'me', 'my') usage",
    "second_person_rate": "second-person ('you') usage",
    "upper_ratio": "share of capital letters",
    "digit_ratio": "share of digits",
}


def _lr(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fpr_threshold(human_scores, max_fpr: float = 0.05) -> float:
    """Smallest t such that the share of human scores >= t is <= max_fpr."""
    s = np.sort(np.asarray(human_scores, dtype=float))[::-1]
    k = int(np.floor(max_fpr * len(s)))
    return float(np.nextafter(s[k], np.inf)) if k < len(s) else 0.0


def verdict_for(p_ai, p_ppl, p_style, tau, tau_human, g) -> str:
    if p_ai >= tau and min(p_ppl, p_style) >= g:
        return "likely_ai"
    if p_ai <= tau_human and p_ai < tau:
        return "likely_human"
    return "uncertain"


def _describe(key: str, value: float, human_mean: float, toward_ai: bool) -> str:
    label = _LABELS.get(key) or (f"use of the word '{key[3:]}'" if key.startswith("fw_") else key.replace("_", " "))
    direction = "higher" if value > human_mean else "lower"
    lean = "AI-like" if toward_ai else "human-like"
    return f"{label[0].upper()}{label[1:]} is {direction} than typical human text ({value:.2f} vs {human_mean:.2f}) — {lean}"


# Ways to turn the two sub-scores into one decision. No weights tuned on test data;
# which one the detector uses is chosen by scripts/select_fusion.py (leave-one-generator-out).
VARIANTS = ("fused_gate", "fused", "style_weighted", "style_only")
STYLE_WEIGHT = 0.75  # style_weighted: 25% perplexity, 75% stylometry (a fixed prior, not tuned)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Detector:
    def __init__(self, ppl_keys, style_keys, C_ppl: float = 1.0, C_style: float = 1.0):
        self.ppl_keys, self.style_keys = list(ppl_keys), list(style_keys)
        self.C_ppl, self.C_style = C_ppl, C_style
        self.tau, self.tau_human, self.g = 0.5, 0.5, 0.0
        self.thresholds = {}  # variant -> (tau, tau_human)
        self.variant = "fused_gate"
        self.version, self.trained_on = "dev", ""

    @staticmethod
    def variant_score(p_ppl, p_style, p_ai, variant):
        if variant in ("fused_gate", "fused"):
            return p_ai
        if variant == "style_weighted":
            return _sigmoid((1 - STYLE_WEIGHT) * _logit(p_ppl) + STYLE_WEIGHT * _logit(p_style))
        if variant == "style_only":
            return p_style
        raise ValueError(f"unknown variant {variant!r}")

    def _variant_weights(self, variant):
        """How much each sub-model counts, for the explanations."""
        return {"style_weighted": (1 - STYLE_WEIGHT, STYLE_WEIGHT), "style_only": (0.0, 1.0)}.get(
            variant, tuple(self.fusion.coef_[0]))

    @staticmethod
    def _cols(X, keys, wanted):
        return np.asarray(X, dtype=float)[:, [list(keys).index(k) for k in wanted]]

    def fit(self, X, y, keys):
        Xp, Xs = self._cols(X, keys, self.ppl_keys), self._cols(X, keys, self.style_keys)
        # Shuffled: the rows arrive ordered by source, and unshuffled folds put every LinkedIn row in one fold,
        # so its out-of-fold scores came from HC3-only sub-models and the stacker under-trusted stylometry.
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        oof_p = cross_val_predict(_lr(self.C_ppl), Xp, y, cv=cv, method="predict_proba")[:, 1]
        oof_s = cross_val_predict(_lr(self.C_style), Xs, y, cv=cv, method="predict_proba")[:, 1]
        self.fusion = LogisticRegression().fit(np.c_[_logit(oof_p), _logit(oof_s)], y)
        self.ppl_pipe = _lr(self.C_ppl).fit(Xp, y)
        self.style_pipe = _lr(self.C_style).fit(Xs, y)
        human = np.asarray(X, dtype=float)[np.asarray(y) == 0]
        self.human_means = dict(zip(keys, human.mean(0).tolist()))
        return self

    def sub_scores(self, X, keys):
        p_ppl = self.ppl_pipe.predict_proba(self._cols(X, keys, self.ppl_keys))[:, 1]
        p_style = self.style_pipe.predict_proba(self._cols(X, keys, self.style_keys))[:, 1]
        p_ai = self.fusion.predict_proba(np.c_[_logit(p_ppl), _logit(p_style)])[:, 1]
        return p_ppl, p_style, p_ai

    def calibrate(self, X, y, keys, max_fpr: float = 0.05, gates=(0.2, 0.3, 0.4)):
        y = np.asarray(y)
        p_ppl, p_style, p_ai = self.sub_scores(X, keys)
        self.tau = fpr_threshold(p_ai[y == 0], max_fpr)
        self.tau_human = -fpr_threshold(-p_ai[y == 1], max_fpr)  # <= max_fpr of AI texts called human
        agree = np.minimum(p_ppl, p_style)
        self.g = max(gates, key=lambda g: f1_score(y, (p_ai >= self.tau) & (agree >= g)))
        for v in VARIANTS:
            s = self.variant_score(p_ppl, p_style, p_ai, v)
            self.thresholds[v] = (fpr_threshold(s[y == 0], max_fpr), -fpr_threshold(-s[y == 1], max_fpr))
        return self

    def _verdict(self, p_ppl, p_style, p_ai, variant):
        if variant == "fused_gate":
            return verdict_for(p_ai, p_ppl, p_style, self.tau, self.tau_human, self.g)
        tau, tau_h = self.thresholds[variant]
        return verdict_for(self.variant_score(p_ppl, p_style, p_ai, variant), 1.0, 1.0, tau, tau_h, 0.0)

    def verdicts(self, X, keys, variant: str | None = None) -> np.ndarray:
        v = variant or self.variant
        p_ppl, p_style, p_ai = self.sub_scores(X, keys)
        return np.array([self._verdict(p, s, a, v) for p, s, a in zip(p_ppl, p_style, p_ai)])

    def predict(self, feats: dict | None) -> dict:
        if feats is None:
            return {"verdict": "too_short", "p_ai": None, "p_perplexity": None, "p_stylometry": None,
                    "reasons": ["Post is under 50 words — too short to judge reliably."]}
        keys = self.ppl_keys + self.style_keys
        (p_ppl,), (p_style,), (p_ai,) = self.sub_scores(np.array([[feats[k] for k in keys]]), keys)
        verdict = self._verdict(p_ppl, p_style, p_ai, self.variant)
        score = self.variant_score(p_ppl, p_style, p_ai, self.variant)  # the score the decision used
        return {"verdict": verdict, "p_ai": round(float(score), 4), "p_perplexity": round(float(p_ppl), 4),
                "p_stylometry": round(float(p_style), 4), "reasons": self.explain(feats, verdict, p_ppl, p_style)}

    def explain(self, feats: dict, verdict: str, p_ppl: float, p_style: float, top: int = 3) -> list[str]:
        w_ppl, w_style = self._variant_weights(self.variant)
        contribs = []
        for pipe, keys, w in ((self.ppl_pipe, self.ppl_keys, w_ppl), (self.style_pipe, self.style_keys, w_style)):
            scaler, lr = pipe[0], pipe[-1]
            z = (np.array([feats[k] for k in keys]) - scaler.mean_) / scaler.scale_
            contribs += list(zip(w * lr.coef_[0] * z, keys))
        sign = -1 if verdict == "likely_human" else 1
        chosen = [(c, k) for c, k in sorted(contribs, key=lambda t: -sign * t[0])[:top] if sign * c > 0]
        reasons = [_describe(k, feats[k], self.human_means[k], toward_ai=c > 0) for c, k in chosen]
        return reasons + [f"Perplexity score {p_ppl:.2f} · Stylometry score {p_style:.2f}"]

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "Detector":
        return joblib.load(path)
