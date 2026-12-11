"""Author-agnostic stylometric features (TRD §3.2). Pure Python."""
import math
import re
import statistics
from collections import Counter

from ratai.text import words

FUNCTION_WORDS = (
    "the", "of", "and", "a", "to", "in", "is", "that", "it", "for", "as", "with", "was", "on", "be",
    "by", "this", "are", "or", "not", "but", "from", "at", "which", "an", "have", "has", "can", "will",
    "also", "may", "would", "should", "their", "there", "these", "such", "more", "however", "while",
    "upon", "whilst", "thus", "very", "just", "really", "so", "then", "because", "although",
)
_PUNCT = {"p_comma": ",", "p_semicolon": ";", "p_colon": ":", "p_dash": "\u2014",
          "p_exclaim": "!", "p_question": "?", "p_paren": "(", "p_quote": '"'}
LAYOUT_KEYS = ["paragraphs_per_100w", "bullet_line_ratio", "emoji_per_100w"]
STYLE_KEYS = (
    ["log_n_words", "avg_word_len", "sent_len_mean", "sent_len_std", "sent_len_cv", "mattr_50", "hapax_ratio"]
    + list(_PUNCT)
    + LAYOUT_KEYS
    + ["first_person_rate", "second_person_rate", "upper_ratio", "digit_ratio"]
    + [f"fw_{w}" for w in FUNCTION_WORDS]
)
_BULLET = re.compile(r"^\s*(?:[-*\u2022\u25aa\u25ba\u2192\u2705]|\d+[.)])\s+")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_FIRST, _SECOND = {"i", "me", "my", "mine"}, {"you", "your", "yours"}


def _mattr(tokens: list[str], w: int = 50) -> float:
    if len(tokens) <= w:
        return len(set(tokens)) / max(len(tokens), 1)
    # Note: O(n*w) sliding window; fine for posts (< 2k words).
    n = len(tokens) - w + 1
    return sum(len(set(tokens[i:i + w])) for i in range(n)) / (n * w)


def features(text: str, spans: list[tuple[int, int]]) -> dict[str, float]:
    ws = words(text)
    n = max(len(ws), 1)
    lw = [w.lower() for w in ws]
    counts = Counter(lw)
    sent_lens = [len(words(text[s:e])) for s, e in spans]
    sent_lens = [x for x in sent_lens if x > 0] or [len(ws)]
    mean, std = statistics.fmean(sent_lens), statistics.pstdev(sent_lens)
    lines = [ln for ln in text.split("\n") if ln.strip()]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    letters = [c for c in text if c.isalpha()]
    f = {
        "log_n_words": math.log(n),
        "avg_word_len": sum(map(len, ws)) / n,
        "sent_len_mean": mean,
        "sent_len_std": std,
        "sent_len_cv": std / mean if mean else 0.0,
        "mattr_50": _mattr(lw),
        "hapax_ratio": sum(1 for c in counts.values() if c == 1) / n,
        **{k: 100 * text.count(ch) / n for k, ch in _PUNCT.items()},
        "paragraphs_per_100w": 100 * len(paragraphs) / n,
        "bullet_line_ratio": sum(bool(_BULLET.match(ln)) for ln in lines) / max(len(lines), 1),
        "emoji_per_100w": 100 * len(_EMOJI.findall(text)) / n,
        "first_person_rate": sum(counts[w] for w in _FIRST) / n,
        "second_person_rate": sum(counts[w] for w in _SECOND) / n,
        "upper_ratio": sum(c.isupper() for c in letters) / max(len(letters), 1),
        "digit_ratio": sum(c.isdigit() for c in text) / max(len(text), 1),
        **{f"fw_{w}": counts[w] / n for w in FUNCTION_WORDS},
    }
    return f
