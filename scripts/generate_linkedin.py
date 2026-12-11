"""Generate AI-written LinkedIn posts with local Ollama models (TRAINING data for the LinkedIn domain).

Why: a detector trained only on HC3 (ChatGPT-2022 answers) caught 0/52 modern LinkedIn AI posts.
The generators here (Meta, Alibaba, Microsoft) are deliberately NOT the seed-set generators
(Claude, Gemini, Grok, ChatGPT), so the seed set stays an unseen-generator test. The prompts are
our own, not the seed PDF's prompts.

Run:   python -m scripts.generate_linkedin          (resumable: re-run to continue after a stop)
Needs: Ollama running, and `ollama pull llama3.2:3b qwen2.5:3b phi3.5`
Out:   data/processed/linkedin_gen_raw.jsonl (every raw reply) -> li_gen_{train,val,test}.jsonl
"""
import hashlib
import json
import random
import re
import time
import urllib.request
from collections import Counter

from ratai import PROC, read_jsonl, write_jsonl
from ratai.text import normalize, words
from scripts.build_seed import MARKDOWN, strip_preamble

OLLAMA = "http://127.0.0.1:11434/api/generate"
MODELS = ("llama3.2:3b", "qwen2.5:3b", "phi3.5")
N_PER_MODEL = 350
MIN_WORDS = 50
RAW = PROC / "linkedin_gen_raw.jsonl"

GENRES = [
    "announcing a new job or promotion", "sharing a hard lesson from a failure", "celebrating a certification or course",
    "giving a list of practical tips", "arguing an unpopular opinion", "reflecting on a career milestone",
    "announcing that your team is hiring", "recapping a conference or event you attended", "sharing an industry trend analysis",
    "telling a short story about a mentor", "thanking your team after a project launch", "explaining a technical concept simply",
    "debunking common myths", "sharing a personal productivity habit", "commenting on a recent industry news story",
    "asking your network for advice or recommendations",
]
TOPICS = [
    "remote work", "data analytics", "cloud migration", "cybersecurity", "product management", "UX design",
    "sales prospecting", "customer success", "supply chain resilience", "sustainability reporting", "fintech",
    "healthcare operations", "early-stage startups", "venture capital", "leadership and management", "hiring and recruiting",
    "employer branding", "personal branding", "public speaking", "negotiation", "mental health at work",
    "diversity and inclusion", "software engineering careers", "machine learning in production", "DevOps culture",
    "digital marketing", "content strategy", "B2B partnerships", "manufacturing automation", "real estate",
    "education technology", "nonprofit fundraising", "retail and e-commerce", "logistics", "the energy transition",
    "legal tech", "HR policy", "internships and graduate jobs", "freelancing", "small business growth",
]
ROLES = [
    "software engineer", "marketing manager", "startup founder", "HR business partner", "data scientist",
    "sales director", "product manager", "management consultant", "recent university graduate", "CFO",
    "nurse manager", "UX researcher", "operations lead", "recruiter", "teacher moving into tech",
    "supply chain analyst", "nonprofit director", "freelance designer", "cybersecurity analyst", "customer success manager",
]
TONES = ["warm and personal", "confident and direct", "humble and reflective", "energetic and upbeat",
         "analytical and measured", "conversational", "inspirational", "candid and slightly humorous"]
LENGTHS = {"short": "about 80 words", "medium": "about 150 words", "long": "about 280 words"}
TEMPLATES = [
    "You are a {role}. Write a LinkedIn post {genre}, related to {topic}. Tone: {tone}. Length: {length}. Output only the post.",
    "Write a LinkedIn post as a {role} {genre}. The subject is {topic}. Make it {tone}, {length}. Reply with the post text only.",
    "Draft a {tone} LinkedIn update ({length}) from the point of view of a {role}, {genre}, focusing on {topic}. No preamble.",
    "LinkedIn post, {length}, {tone} voice. Author: a {role}. Purpose: {genre}. Topic: {topic}. Return just the post.",
]


def build_prompt(model: str, i: int) -> dict:
    """Deterministic per (model, i), so a resumed run regenerates exactly the missing items."""
    rng = random.Random(f"{model}-{i}")
    spec = {"genre": rng.choice(GENRES), "topic": rng.choice(TOPICS), "role": rng.choice(ROLES),
            "tone": rng.choice(TONES), "length": rng.choice(list(LENGTHS)), "temperature": round(rng.uniform(0.7, 1.0), 2)}
    spec["prompt"] = rng.choice(TEMPLATES).format(**{**spec, "length": LENGTHS[spec["length"]]})
    return spec


# Chatbot sign-offs appended after the post ("(Word Count: 112)", "Feel free to tweak it...", "[Your Name]").
# A real call to action like "Feel free to share your stories in the comments!" is NOT matched.
TRAILER = re.compile(
    r"^\(?\s*(?:note|word count|disclaimer)\b"
    r"|^feel free to (?:tweak|adjust|customi[sz]e|modify|edit|personali[sz]e|change)\b"
    r"|^(?:i hope this|let me know if)\b",
    re.I,
)
PLACEHOLDER = re.compile(r"\[(?:your|insert)[^\]]*\]", re.I)


SIGNOFF = re.compile(r"^(?:(?:best|kind|warm|warmest)(?: regards)?|regards|cheers|warmly|sincerely|thanks|thank you"
                     r"|with gratitude)[,!.]?$", re.I)


def _strip_signature(text: str) -> str:
    """Remove a '[Your Name]' signature block near the end: the sign-off before it ("Best,"),
    the placeholder lines, and a short job-title line right after them. Hashtags after it are kept."""
    lines = text.split("\n")
    idx = [i for i, ln in enumerate(lines) if PLACEHOLDER.search(ln)]
    if not idx or idx[0] < len(lines) - 8:
        return text
    start, end = idx[0], idx[-1] + 1
    while (end < len(lines) and lines[end].strip() and not lines[end].lstrip().startswith("#")
           and len(lines[end].split()) <= 5):
        end += 1
    while start > 0 and (not lines[start - 1].strip() or SIGNOFF.match(lines[start - 1].strip())):
        start -= 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines[:start] + [""] + lines[end:])).strip()


def _strip_trailers(text: str) -> str:
    lines = text.split("\n")
    while lines and (not lines[-1].strip() or TRAILER.match(lines[-1].strip()) or PLACEHOLDER.search(lines[-1])):
        lines.pop()
    return "\n".join(lines).strip()


def clean_generated(text: str) -> str:
    """Same shortcut-removal as the seed set (markdown, preamble), plus chatbot trailers and wrapping quotes."""
    t = _strip_trailers(_strip_signature(strip_preamble(normalize(MARKDOWN.sub("", text)))))
    if t.count('"') % 2 == 1:  # a wrapping quote whose partner was cut off with a trailer
        t = t[:-1] if t.endswith('"') else t[1:] if t.startswith('"') else t
    if len(t) >= 2 and t[0] == t[-1] == '"':
        t = t[1:-1].strip()
    return t.strip()


# Any [bracketed] text: in these posts it is always chatbot leftover ("[Company Name]", "[Mentor's Name]",
# "[Word Count: 80]", "[Image: ...]", "[End of Post]"). Only "[Your ...]"/"[Insert ...]" used to be caught,
# which left 35 kept posts with placeholders, an AI-only label shortcut. Applied to generated posts only.
ARTEFACT = re.compile(
    r"\[[^\]\n]{1,80}\]|\bwrite a linkedin post\b|\bword count\b"
    r"|\bthis (?:linkedin )?(?:post|update) (?:invites|emphasi[sz]es|highlights|aims|is designed)\b",
    re.I,
)


def has_artefacts(text: str) -> bool:
    """Leftover chatbot text that cleaning can't safely cut out (mid-post placeholders, echoed prompts,
    commentary on the post itself). Such posts are dropped, not kept."""
    return bool(ARTEFACT.search(text))


def split_of(row_id: str) -> str:
    """Stable 70/15/15 split from a hash of the id (no randomness to lose between runs)."""
    h = int(hashlib.md5(row_id.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


def _ollama(model: str, prompt: str, temperature: float, seed: int) -> str:
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": temperature, "seed": seed, "num_predict": 700}}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["response"]


def generate() -> None:
    done = {r["id"] for r in read_jsonl(RAW)} if RAW.exists() else set()
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW, "a", encoding="utf-8") as f:
        for model in MODELS:
            t0, made = time.time(), 0
            for i in range(N_PER_MODEL):
                row_id = f"gen_{model.split(':')[0].replace('.', '')}_{i:04d}"
                if row_id in done:
                    continue
                spec = build_prompt(model, i)
                reply = _ollama(model, spec["prompt"], spec["temperature"], seed=i)
                f.write(json.dumps({"id": row_id, "generator": model, **spec, "raw": reply}, ensure_ascii=False) + "\n")
                f.flush()
                made += 1
                if made % 25 == 0:
                    print(f"{model}: {i + 1}/{N_PER_MODEL} ({(time.time() - t0) / made:.1f}s/post)", flush=True)


def build_splits() -> None:
    seen, out = set(), {"train": [], "val": [], "test": []}
    for r in read_jsonl(RAW):
        text = clean_generated(r["raw"])
        if len(words(text)) < MIN_WORDS or text in seen or has_artefacts(text):
            continue
        seen.add(text)
        out[split_of(r["id"])].append({"id": r["id"], "text": text, "label": 1, "generator": r["generator"],
                                       "domain": "linkedin", "genre": r["genre"], "topic": r["topic"]})
    for name, rows in out.items():
        write_jsonl(PROC / f"li_gen_{name}.jsonl", rows)
        print(f"li_gen_{name}: {len(rows)} posts", dict(Counter(r["generator"] for r in rows)))


if __name__ == "__main__":
    generate()
    build_splits()
