"""THE single feature path, shared by training (scripts/featurize.py) and serving (ratai/server.py)."""
from ratai import perplexity, stylometry
from ratai.perplexity import PPL_KEYS
from ratai.stylometry import LAYOUT_KEYS, STYLE_KEYS
from ratai.text import normalize, split_sentences, words

MIN_WORDS = 50
KEYS = PPL_KEYS + STYLE_KEYS
__all__ = ["extract", "KEYS", "PPL_KEYS", "STYLE_KEYS", "LAYOUT_KEYS", "MIN_WORDS"]


def extract(text: str) -> dict[str, float] | None:
    t = normalize(text)
    if len(words(t)) < MIN_WORDS:
        return None
    spans = split_sentences(t)
    return {**perplexity.features(t, spans), **stylometry.features(t, spans)}
