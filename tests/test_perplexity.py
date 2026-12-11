import math
import random

from ratai.perplexity import PPL_KEYS, burstiness, features
from ratai.text import split_sentences


def test_burstiness_formula():
    assert burstiness([5.0, 5.0, 5.0]) == -1.0   # perfectly regular
    assert burstiness([3.0]) == 0.0              # < 2 sentences
    assert math.isclose(burstiness([1.0, 3.0]), -1 / 3)  # mu=2, sigma=1


def _feats(t):
    return features(t, split_sentences(t))


def test_gpt2_features_finite_and_ordered():
    f = _feats("The cat sat on the mat. " * 20)
    assert list(f) == PPL_KEYS
    assert all(math.isfinite(v) for v in f.values())


def test_repetitive_text_is_more_predictable_than_word_salad():
    vocab = "river quantum spoon elect marble fuzzy orbit tender whistle cobalt lantern".split()
    rng = random.Random(0)
    salad = ". ".join(" ".join(rng.choice(vocab) for _ in range(8)) for _ in range(15)) + "."
    assert _feats("The cat sat on the mat. " * 20)["ppl_mean_nll"] < _feats(salad)["ppl_mean_nll"]


def test_long_text_truncated_but_finite():
    t = "This is a fairly ordinary sentence about work. " * 400  # >> 512 tokens
    assert all(math.isfinite(v) for v in _feats(t).values())


def test_single_giant_sentence_has_zero_burstiness():
    t = "no punctuation " * 60
    assert _feats(t)["burstiness"] == 0.0
