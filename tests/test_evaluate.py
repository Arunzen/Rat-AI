from scripts.evaluate import metrics


def test_metrics_counts_and_rates():
    m = metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5 and m["fpr"] == 0.5


def test_metrics_accuracy_and_balanced_accuracy():
    # 1 AI caught out of 2; 9 of 10 humans passed -> accuracy 10/12, balanced (0.5 + 0.9) / 2
    y = [1, 1] + [0] * 10
    pred = [1, 0] + [1] + [0] * 9
    m = metrics(y, pred)
    assert abs(m["accuracy"] - 10 / 12) < 1e-9
    assert abs(m["balanced_accuracy"] - 0.7) < 1e-9


def test_metrics_no_positives_no_crash():
    m = metrics([0, 0], [0, 0])
    assert m["f1"] == 0.0 and m["fpr"] == 0.0
