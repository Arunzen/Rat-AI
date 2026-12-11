"""GPT-2 perplexity + burstiness features (TRD §3.1). One forward pass per text."""
import math
import statistics
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "gpt2"
MAX_TOKENS = 512
MIN_SENT_TOKENS = 3
PPL_KEYS = ["ppl_mean_nll", "ppl_sent_mean", "ppl_sent_std", "ppl_sent_max", "burstiness", "gltr_top10"]


@lru_cache(maxsize=1)
def _load():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float16 if dev == "cuda" else torch.float32
    ).to(dev).eval()
    return tok, model, dev


def device() -> str:
    return _load()[2]


def burstiness(values: list[float]) -> float:
    """Goh & Barabasi (2008): B = (sigma - mu) / (sigma + mu)."""
    if len(values) < 2:
        return 0.0
    mu, sigma = statistics.fmean(values), statistics.pstdev(values)
    return (sigma - mu) / (sigma + mu) if sigma + mu > 0 else 0.0


def _token_stats(text: str):
    tok, model, dev = _load()
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    ids = enc["input_ids"].to(dev)
    if ids.shape[1] < 2:
        return [], [], []
    with torch.inference_mode():
        logits = model(ids).logits[0, :-1].float()
    target = ids[0, 1:]
    true_logit = logits.gather(1, target[:, None])
    nll = -(torch.log_softmax(logits, -1).gather(1, target[:, None])[:, 0])
    rank = (logits > true_logit).sum(1) + 1
    return nll.cpu().tolist(), rank.cpu().tolist(), enc["offset_mapping"][0, 1:].tolist()


def features(text: str, spans: list[tuple[int, int]]) -> dict[str, float]:
    nll, rank, offsets = _token_stats(text)
    if not nll:
        return dict.fromkeys(PPL_KEYS, 0.0)
    sent_log_ppl = []
    for s, e in spans:
        # a token belongs to the sentence containing its last character
        vals = [v for v, (_, b) in zip(nll, offsets) if s <= b - 1 < e]
        if len(vals) >= MIN_SENT_TOKENS:
            sent_log_ppl.append(statistics.fmean(vals))
    sent_log_ppl = sent_log_ppl or [statistics.fmean(nll)]
    return {
        "ppl_mean_nll": statistics.fmean(nll),
        "ppl_sent_mean": statistics.fmean(sent_log_ppl),
        "ppl_sent_std": statistics.pstdev(sent_log_ppl),
        "ppl_sent_max": max(sent_log_ppl),
        "burstiness": burstiness([math.exp(v) for v in sent_log_ppl]),
        "gltr_top10": sum(r <= 10 for r in rank) / len(rank),
    }
