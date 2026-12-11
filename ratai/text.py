"""Text normalisation and splitting. Used identically for training and serving."""
import re
import unicodedata

_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
_DASHES = re.compile(r"[ \t]*(?:--|–|—)[ \t]*")  # never eat newlines: "\n— Name" must stay on its own line
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([,.;:!?%)\]])")
_URL_TOKEN = re.compile(r"https?://\S+|www\.\S+|URL_\d+")  # links: real posts have them, AI samples don't (shortcut)
_SPACES = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")
# Note: regex splitter, splits after "U.S." / "e.g."; swap for a real segmenter if sentence stats look noisy.
_SENT_END = re.compile(r"[.!?]+[\"')\]]*(?=\s|$)|\n+")
_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    t = _URL_TOKEN.sub("", t)
    t = _DASHES.sub("—", t)
    t = _SPACE_BEFORE_PUNCT.sub(r"\1", t)
    t = _SPACES.sub(" ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    t = _BLANK_LINES.sub("\n\n", t)
    return t.strip()


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def split_sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _SENT_END.finditer(text):
        if text[start:m.end()].strip():
            spans.append(_trim(text, start, m.end()))
        start = m.end()
    if text[start:].strip():
        spans.append(_trim(text, start, len(text)))
    return spans


def words(text: str) -> list[str]:
    return _WORD.findall(text)
