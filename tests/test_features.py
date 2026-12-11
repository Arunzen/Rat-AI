from ratai.features import KEYS, extract


def test_too_short_returns_none():
    assert extract("Only a few words here.") is None


def test_non_english_is_too_short():
    assert extract("यह एक हिंदी वाक्य है। " * 30) is None


def test_extract_returns_all_keys_in_order():
    f = extract("Leadership is about listening. " * 15)  # 60 words
    assert list(f) == KEYS and len(KEYS) == 78
