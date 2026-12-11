"""data/external raw files -> hc3_{train,val,test}.jsonl, toefl.jsonl, linkedin_human.jsonl (TRD §2)."""
import csv
import json
import random
from collections import Counter, defaultdict

from ratai import DATA, PROC, read_jsonl, write_jsonl
from ratai.text import normalize, words

N_QUESTIONS = 8000
MAX_SHARE_PER_SOURCE = 0.4  # reddit_eli5 is 70% of HC3; cap it so the model isn't an ELI5 detector
MIN_WORDS = 50
EXT = DATA / "external"
# group -> file. toefl_polished = Liang et al.'s GPT-4 vocabulary-polished TOEFL essays (61% -> 11.6% FPR experiment)
LIANG_FILES = {
    "toefl": "TOEFL_real_91.json",
    "us8": "HewlettStudentEssay_real_88.json",
    "toefl_polished": "TOEFL_gpt4polished_91.json",
}

# Kaggle "LinkedIn Influencers' Data": 34,012 posts by 69 influencers, scraped ~mid-2021 (pre-ChatGPT).
# TEST-ONLY: training on it would teach "LinkedIn format = human", since HC3's AI side is not LinkedIn-style.
LINKEDIN_CSV = EXT / "linkedin" / "influencers_data.csv"
N_LINKEDIN = 1000
MAX_PER_AUTHOR = 40  # stop a few prolific influencers dominating the set
# Authors are split so the same person never appears in both training and test:
# half the authors -> test (linkedin_human.jsonl); the rest -> li_human_train / li_human_val (80/20).


def _long_enough(answers) -> list[str]:
    return [t for t in (normalize(a) for a in answers or [] if a) if len(words(t)) >= MIN_WORDS]


def hc3() -> None:
    pairs = []
    for i, r in enumerate(read_jsonl(EXT / "hc3" / "all.jsonl")):
        human, ai = _long_enough(r.get("human_answers")), _long_enough(r.get("chatgpt_answers"))
        if human and ai:
            pairs.append({"qid": str(i), "source": r.get("source", "unknown"), "human": human[0], "ai": ai[0]})
    random.Random(42).shuffle(pairs)
    by_source = defaultdict(list)
    for p in pairs:
        if len(by_source[p["source"]]) < MAX_SHARE_PER_SOURCE * N_QUESTIONS:
            by_source[p["source"]].append(p)
    splits = {"train": [], "val": [], "test": []}
    for group in by_source.values():
        a, b = int(0.70 * len(group)), int(0.85 * len(group))
        for name, part in (("train", group[:a]), ("val", group[a:b]), ("test", group[b:])):
            for p in part:
                for suffix, label, text in (("h", 0, p["human"]), ("a", 1, p["ai"])):
                    splits[name].append({"id": f"hc3_{p['qid']}_{suffix}", "qid": p["qid"],
                                         "text": text, "label": label, "source": p["source"]})
    for name, rows in splits.items():
        write_jsonl(PROC / f"hc3_{name}.jsonl", rows)
        print(f"hc3_{name}: {len(rows)} rows")


def toefl() -> None:
    rows = []
    for group, name in LIANG_FILES.items():
        data = json.loads((EXT / "liang" / name).read_text(encoding="utf-8"))
        rows += [{"id": f"{group}_{i:03d}", "text": normalize(x["document"]), "label": 0, "group": group}
                 for i, x in enumerate(data)]
    write_jsonl(PROC / "toefl.jsonl", rows)
    print("toefl:", {g: sum(r["group"] == g for r in rows) for g in LIANG_FILES})


def author_groups(names) -> dict[str, str]:
    """Deterministically assign each author to test (half), val (a fifth of the rest) or train."""
    authors = sorted(set(names))
    random.Random(42).shuffle(authors)
    half = len(authors) // 2
    pool = authors[half:]
    n_val = len(pool) // 5
    return ({a: "test" for a in authors[:half]} | {a: "val" for a in pool[:n_val]}
            | {a: "train" for a in pool[n_val:]})


def linkedin_human() -> None:
    csv.field_size_limit(10**9)
    with open(LINKEDIN_CSV, encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f))
    random.Random(42).shuffle(rows)
    groups = author_groups(r["name"] for r in rows)
    seen, per_author = set(), Counter()
    out = {"test": [], "train": [], "val": []}
    for r in rows:
        t = normalize(r["content"] or "")
        group = groups[r["name"]]
        # the ASCII word regex also drops non-English posts (they fall under 50 words)
        if (len(words(t)) < MIN_WORDS or t in seen or per_author[r["name"]] >= MAX_PER_AUTHOR
                or (group == "test" and len(out["test"]) >= N_LINKEDIN)):
            continue
        seen.add(t)
        per_author[r["name"]] += 1
        out[group].append({"id": f"li_{r['']}", "text": t, "label": 0, "generator": "human",
                           "domain": "linkedin", "author": r["name"]})
    for group, name in (("test", "linkedin_human"), ("train", "li_human_train"), ("val", "li_human_val")):
        write_jsonl(PROC / f"{name}.jsonl", out[group])
        print(f"{name}: {len(out[group])} posts from {len({r['author'] for r in out[group]})} authors")


if __name__ == "__main__":
    hc3()
    toefl()
    linkedin_human()
