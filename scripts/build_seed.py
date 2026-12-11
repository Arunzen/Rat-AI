"""data/*.pdf -> data/processed/linkedin_seed.jsonl (TRD §2.3)."""
import re
from collections import Counter

from pypdf import PdfReader

from ratai import DATA, PROC, write_jsonl
from ratai.text import normalize, words

AI_PDF = DATA / "AI_Content_Compilation_15Prompts.pdf"
HUMAN_PDF = DATA / "Human written dataset collection  (1).pdf"
MODELS = ("Claude", "Gemini", "Grok", "ChatGPT")  # DeepSeek dropped: placeholders only
MODEL_HEADER = re.compile(r"^\s*(Claude|Gemini|Grok|ChatGPT|DeepSeek)\s*(?:--|—|–)\s*Content", re.M)
PROMPT_HEADER = re.compile(r"^\s*Prompt\s+(\d+)\b", re.M)
PREAMBLE_START = re.compile(r"^(?:here'?s|here is|i'll|i will|since this|sure|below is|okay|great|let me)\b", re.I)
MARKDOWN = re.compile(r"\*\s?\*|^[ \t]*#+[ \t]+", re.M)  # "**bold**", "* *", "### " never render as text on LinkedIn
WRAP_WIDTH = 70  # PDF lines this long that don't end a sentence were wrapped by the PDF, not the author
PLACEHOLDER = "[paste generated content here]"
MIN_WORDS = 50

# (title anchor as printed in the PDF, domain). domain None = excluded. Order = order in the PDF.
HUMAN_DOCS = [
    ("How Close is ChatGPT to Human Experts", "academic"),
    ("Release Strategies and the Social Impacts", "academic"),
    ("Blog Authorship corpus", "blog_meta"),
    ("U.S. probing if", "news"),
    ("ESSAY ON Valeria Luiselli", "review"),
    ("Essay on Elif Batuman", "review"),
    ("Essay on Robin Wall Kimmerer", "review"),
    ("John Jeremiah Sullivan, Pulphead", "review"),
    ("Aleksandar Hemon, The Book of My Lives", "review"),
    ("Hilton Als, White Girls", "review"),
    ("Eula Biss, On Immunity", "review"),
    ("Rebecca Solnit, The Mother of All Questions", "review"),
    ("Charlie Fox, This Young Monster", "review"),
    ("Elena Passarello, Animals Strike Curious", "review"),
    ("Knowladge Graph and nlp tutorial", "tutorial"),
    ("The 10 most read articles", "news"),
    ("Forums and articles", None),  # Yahoo! Groups Wikipedia page, edited 2025: post-LLM contamination risk
]


def pdf_text(path) -> str:
    # default mode splits the human PDF into one word per line; layout mode keeps real lines
    return "\n".join(page.extract_text(extraction_mode="layout") or "" for page in PdfReader(path).pages)


def unwrap(text: str, prose: bool) -> str:
    """Rejoin lines the PDF wrapped. prose=True joins every single newline (essays keep blank-line paragraphs)."""
    out = []
    for ln in text.split("\n"):
        prev = out[-1] if out else ""
        wrapped = prev and ln and (prose or ln[0].islower() or (len(prev) >= WRAP_WIDTH and prev[-1] not in ".!?:"))
        if wrapped:
            out[-1] = prev + ("" if prev.endswith("-") and prev[-2:-1].isalpha() else " ") + ln
        else:
            out.append(ln)
    return "\n".join(out)


def clean(text: str, prose: bool) -> str:
    return unwrap(normalize(MARKDOWN.sub("", text)), prose)


def strip_preamble(text: str) -> str:
    """Drop a chatbot preamble ("Here's the post...", "I'll go with...") up to the line that ends its sentence."""
    lines = text.split("\n")
    if PREAMBLE_START.match(lines[0]):
        for i, ln in enumerate(lines[:4]):
            if ln.rstrip().endswith((".", "!", "?", ":")):
                return "\n".join(lines[i + 1:]).strip()
    return text


def ai_samples(text: str):
    heads = list(MODEL_HEADER.finditer(text))
    seen = set()
    for h, nxt in zip(heads, heads[1:] + [None]):
        model = h.group(1)
        if model not in MODELS:
            continue
        section = text[h.end(): nxt.start() if nxt else len(text)]
        prompts = list(PROMPT_HEADER.finditer(section))
        for p, pn in zip(prompts, prompts[1:] + [None]):
            chunk = section[p.end(): pn.start() if pn else len(section)]
            if "Output:" not in chunk:
                continue
            out = strip_preamble(clean(chunk.split("Output:", 1)[1], prose=False))
            key = " ".join(w.lower() for w in words(out)[:25])
            if PLACEHOLDER in out or key in seen:
                print(f"skip {model} P{p.group(1)}: {'placeholder' if PLACEHOLDER in out else 'duplicate'}")
                continue
            seen.add(key)
            yield model, int(p.group(1)), out


def human_docs(text: str):
    found, pos = [], 0
    for title, domain in HUMAN_DOCS:
        m = re.compile(r"\s+".join(map(re.escape, title.split())), re.I).search(text, pos)
        if not m:
            raise SystemExit(f"anchor not found: {title!r} (inspect pdf_text(HUMAN_PDF))")
        found.append((m.start(), m.end(), title, domain))
        pos = m.end()
    for (_, body_start, title, domain), nxt in zip(found, found[1:] + [(len(text),) * 2 + (None, None)]):
        if domain:
            yield title, domain, text[body_start:nxt[0]]


def main():
    if not (AI_PDF.exists() and HUMAN_PDF.exists()):
        print(f"skipped: the source PDFs are private and not in the repo ({AI_PDF.name}, {HUMAN_PDF.name})")
        return
    rows = [
        {"id": f"seed_{m.lower()}_p{pid}", "text": t, "label": 1, "generator": m, "prompt_id": pid, "domain": "linkedin"}
        for m, pid, t in ai_samples(pdf_text(AI_PDF))
    ]
    rows += [
        {"id": f"seed_human_{i:02d}", "text": clean(body, prose=True), "label": 0, "generator": "human",
         "prompt_id": None, "domain": domain, "title": title}
        for i, (title, domain, body) in enumerate(human_docs(pdf_text(HUMAN_PDF)))
    ]
    kept = [r for r in rows if len(words(r["text"])) >= MIN_WORDS]
    print("dropped (<50 words):", [r["id"] for r in rows if r not in kept])
    write_jsonl(PROC / "linkedin_seed.jsonl", kept)
    print("kept by generator:", Counter(r["generator"] for r in kept))
    for r in kept:
        print(f'{r["id"]:<22} | {r["text"][:90]!r}')


if __name__ == "__main__":
    main()
