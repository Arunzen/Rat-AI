import numpy as np

from ratai.text import words
from scripts.extra_experiments import _BLOCK, ece, flatten, truncate


def test_flatten_removes_layout_but_keeps_sentence_breaks():
    t = "Big news 🎉\n\nWhat I learned:\n- Ship early\n- Listen more\n#growth"
    assert flatten(t) == "Big news. What I learned: Ship early. Listen more. #growth."
    assert "\n" not in flatten(t)


def test_truncate_cuts_at_word_n_and_drops_short_texts():
    t = "one two, three.\nfour five"
    assert truncate(3)(t) == "one two, three"
    assert len(words(truncate(4)(t))) == 4
    assert truncate(6)(t) is None


def test_block_parser_reads_fresh_and_edited_formats():
    raw = "intro\n=====POST 01=====\nHello there.\n=====END=====\n=====POST 02 | seed_claude_p3=====\nEdited\ntext\n=====END====="
    assert _BLOCK.findall(raw) == [("01", "", "Hello there."), ("02", "seed_claude_p3", "Edited\ntext")]
    # markers shortened by a chat UI on copy (Gemini) and a stray space before END (Sonnet)
    assert _BLOCK.findall("=POST 07=\nShort markers.\n =END=") == [("07", "", "Short markers.")]


def test_ece_is_zero_when_scores_match_frequencies():
    y = np.array([0, 1] * 50)
    assert ece(y, np.full(100, 0.5))[0] == 0.0


def test_changed_seed_skips_untouched_posts_and_ids_follow_the_text(tmp_path, monkeypatch):
    import scripts.extra_experiments as ex
    monkeypatch.setattr(ex, "read_jsonl", lambda _: [{"id": "s1", "text": "orig one", "label": 1},
                                                      {"id": "s2", "text": "orig two", "label": 1}])
    f = tmp_path / "posts.txt"
    block = "=====POST 01 | s1=====\n{}\n=====END=====\n=====POST 02 | s2=====\norig two\n=====END====="
    f.write_text(block.format("edited once"), encoding="utf-8")
    first = ex._changed_seed(f, "voice")
    f.write_text(block.format("edited twice"), encoding="utf-8")
    second = ex._changed_seed(f, "voice")
    assert [r["source_id"] for r in first] == ["s1"]          # s2 is unchanged, so it is not a rewrite
    assert first[0]["id"] != second[0]["id"]                   # new text, new id: no stale zero-shot cache hit
