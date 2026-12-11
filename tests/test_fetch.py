from collections import Counter

from scripts.fetch_data import author_groups


def test_author_groups_half_test_rest_train_val():
    names = [f"author{i}" for i in range(66)]
    g = author_groups(names)
    assert set(g) == set(names)  # every author gets exactly one group
    counts = Counter(g.values())
    assert counts["test"] == 33 and counts["val"] == 6 and counts["train"] == 27


def test_author_groups_is_deterministic_and_order_independent():
    names = [f"author{i}" for i in range(66)]
    assert author_groups(names) == author_groups(list(reversed(names)))
