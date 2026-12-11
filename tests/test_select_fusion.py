from scripts.select_fusion import leave_one_out, pick_variant


def test_pick_variant_uses_pooled_recall_and_breaks_ties_by_order():
    hits = {"a": {"g1": (5, 10), "g2": (5, 10)}, "b": {"g1": (8, 10), "g2": (2, 10)}}
    assert pick_variant(hits, ["g1", "g2"], order=["a", "b"]) == "a"  # 10/20 each -> earlier wins
    assert pick_variant(hits, ["g1"], order=["a", "b"]) == "b"


def test_leave_one_out_never_uses_the_held_out_generator_to_choose():
    hits = {"a": {"g1": (10, 10), "g2": (0, 10), "g3": (0, 10)},
            "b": {"g1": (0, 10), "g2": (5, 10), "g3": (5, 10)}}
    folds = leave_one_out(hits, order=["a", "b"])
    assert folds["g1"]["chosen"] == "b"  # "a" is perfect on g1, but g1 is held out
    assert folds["g1"]["held_out_hits"] == 0 and folds["g1"]["held_out_n"] == 10
    assert folds["g2"]["chosen"] == "a"  # a: 10/20 on g1+g3 beats b: 5/20
