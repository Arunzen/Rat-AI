import math

from ratai.stylometry import FUNCTION_WORDS, STYLE_KEYS, features
from ratai.text import split_sentences


def feats(t):
    return features(t, split_sentences(t))


def test_keys_fixed_and_complete():
    assert len(FUNCTION_WORDS) == 50
    assert len(STYLE_KEYS) == 72
    assert list(feats("I love cats. You love dogs, too!")) == STYLE_KEYS


def test_hand_computed_values():
    f = feats("I love cats. You love dogs, too!")  # 7 words, sentences of 3 and 4 words
    assert math.isclose(f["log_n_words"], math.log(7))
    assert f["sent_len_mean"] == 3.5
    assert f["sent_len_std"] == 0.5
    assert math.isclose(f["p_comma"], 100 / 7)
    assert math.isclose(f["p_exclaim"], 100 / 7)
    assert math.isclose(f["first_person_rate"], 1 / 7)
    assert math.isclose(f["second_person_rate"], 1 / 7)
    assert math.isclose(f["hapax_ratio"], 5 / 7)
    assert math.isclose(f["mattr_50"], 6 / 7)


def test_function_words():
    f = feats("The cat and the dog.")
    assert math.isclose(f["fw_the"], 2 / 5)
    assert math.isclose(f["fw_and"], 1 / 5)


def test_bullets():
    assert feats("Intro line\n- one\n- two\n3) three")["bullet_line_ratio"] == 0.75


def test_weird_inputs_stay_finite():
    for t in ["🚀🚀🚀\n✅ ✅", "#ai #ml #growth " * 20, "- \n- \n- ", ""]:
        assert all(math.isfinite(v) for v in feats(t).values()), t
