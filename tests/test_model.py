import numpy as np

from ratai.features import PPL_KEYS, STYLE_KEYS
from ratai.model import _LABELS, VARIANTS, Detector, fpr_threshold, verdict_for

KEYS = ["p1", "p2", "s1", "s2"]


def _data(n=400, sep=2.0):
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(n), np.ones(n)].astype(int)
    X = rng.normal(size=(2 * n, 4))
    X[y == 1] += sep
    return X, y


def _det():
    X, y = _data()
    return Detector(["p1", "p2"], ["s1", "s2"]).fit(X, y, KEYS).calibrate(X, y, KEYS), X, y


def test_fpr_threshold_caps_false_positives():
    human = np.arange(100) / 100
    t = fpr_threshold(human, 0.05)
    assert (human >= t).mean() == 0.05


def test_verdict_rules():
    assert verdict_for(0.9, 0.8, 0.9, tau=0.5, tau_human=0.2, g=0.3) == "likely_ai"
    assert verdict_for(0.9, 0.1, 0.99, tau=0.5, tau_human=0.2, g=0.3) == "uncertain"  # gate blocks
    assert verdict_for(0.1, 0.1, 0.1, tau=0.5, tau_human=0.2, g=0.3) == "likely_human"
    assert verdict_for(0.35, 0.4, 0.4, tau=0.5, tau_human=0.2, g=0.3) == "uncertain"


def test_calibrated_detector_respects_fpr_and_detects_ai():
    det, X, y = _det()
    is_ai = det.verdicts(X, KEYS) == "likely_ai"
    assert is_ai[y == 0].mean() <= 0.05
    assert is_ai[y == 1].mean() > 0.8


def test_predict_schema_and_reasons():
    det, X, _ = _det()
    out = det.predict(dict(zip(KEYS, X[-1])))
    assert set(out) == {"verdict", "p_ai", "p_perplexity", "p_stylometry", "reasons"}
    assert out["reasons"][-1].startswith("Perplexity score")
    assert 2 <= len(out["reasons"]) <= 4


def test_too_short():
    det, _, _ = _det()
    assert det.predict(None)["verdict"] == "too_short"


def test_save_load_roundtrip(tmp_path):
    det, X, _ = _det()
    det.save(tmp_path / "d.joblib")
    again = Detector.load(tmp_path / "d.joblib")
    assert (again.verdicts(X, KEYS) == det.verdicts(X, KEYS)).all()


def test_calibrate_sets_a_5pct_threshold_for_every_variant():
    det, X, y = _det()
    for v in VARIANTS:
        is_ai = det.verdicts(X, KEYS, variant=v) == "likely_ai"
        assert is_ai[y == 0].mean() <= 0.05, v
        assert is_ai[y == 1].mean() > 0.5, v


def test_style_only_ignores_the_perplexity_block():
    det, X, _ = _det()
    X2 = X.copy()
    X2[:, :2] = 0.0  # wipe the perplexity columns p1, p2
    assert (det.verdicts(X, KEYS, variant="style_only") == det.verdicts(X2, KEYS, variant="style_only")).all()


def test_predict_follows_the_selected_variant_after_save_load(tmp_path):
    det, X, _ = _det()
    det.variant = "style_only"
    det.save(tmp_path / "d.joblib")
    again = Detector.load(tmp_path / "d.joblib")
    assert again.variant == "style_only"
    assert again.predict(dict(zip(KEYS, X[-1])))["verdict"] == again.verdicts(X[-1:], KEYS)[0]


def test_every_feature_has_a_readable_reason():
    # function words get "use of the word '...'"; everything else needs a plain-English label
    assert [k for k in PPL_KEYS + STYLE_KEYS if not k.startswith("fw_") and k not in _LABELS] == []
