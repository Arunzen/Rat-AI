from ratai.text import normalize, split_sentences, words


def test_hc3_space_before_punctuation_removed():
    assert normalize("Hello , world . Right ?") == "Hello, world. Right?"


def test_dashes_unified():
    assert normalize("a -- b") == "a—b"
    assert normalize("a – b") == "a—b"


def test_dash_never_swallows_line_breaks():
    assert normalize("Proud of the team.\n\n— Jane, PM") == "Proud of the team.\n\n—Jane, PM"
    assert normalize("first point —\nsecond line") == "first point—\nsecond line"


def test_url_tokens_and_whitespace():
    assert normalize("see URL_0 now") == "see now"
    assert normalize("read https://lnkd.in/ejVv4am now") == "read now"
    assert normalize("Line one  \n\n\n  Line two") == "Line one\n\nLine two"


def test_curly_quotes():
    assert normalize("“Hi” it’s") == "\"Hi\" it's"


def test_normalize_idempotent():
    t = "Hello , “world” -- ok URL_3 .\n\n\nNext"
    assert normalize(normalize(t)) == normalize(t)


def test_split_sentences_spans():
    t = "Hello world. This is a test!\nNew line here"
    assert [t[s:e] for s, e in split_sentences(t)] == ["Hello world.", "This is a test!", "New line here"]


def test_split_no_punctuation_is_one_span():
    t = "no punctuation at all here"
    assert split_sentences(t) == [(0, len(t))]


def test_words():
    assert words("Don't stop, 2 go") == ["Don't", "stop", "2", "go"]
