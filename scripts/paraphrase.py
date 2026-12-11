"""Sentence-level T5 paraphrase of AI texts (test T5). Weaker than DIPPER-11B, as the paper notes."""
import json

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from ratai import PROC, SEED, SEED_SKIP, read_jsonl
from ratai.text import split_sentences

MODEL = "humarin/chatgpt_paraphraser_on_T5_base"
N_HC3 = 100  # PHASES.md cut line: ~5 s/post on the RTX 3050; 300 would take ~25 min
DEV = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(DEV).eval()


def paraphrase(text: str) -> str:
    out = []
    for para in text.split("\n"):
        sents = [para[s:e] for s, e in split_sentences(para)]
        if not sents:
            out.append(para)
            continue
        batch = tok([f"paraphrase: {s}" for s in sents], return_tensors="pt", padding=True,
                    truncation=True, max_length=128).to(DEV)
        with torch.inference_mode():
            gen = model.generate(**batch, num_beams=4, max_new_tokens=128)
        out.append(" ".join(tok.batch_decode(gen, skip_special_tokens=True)))
    return "\n".join(out)


def run(src: str, dst: str, limit: int | None = None, max_new: int | None = None) -> None:
    """Paraphrase AI rows of `src` into `dst`. Resumable: each row is appended as soon as it's done,
    and rows already in `dst` are skipped, so it can run in chunks (`max_new`) under a time limit."""
    out = PROC / f"{dst}.jsonl"
    done = {r["source_id"] for r in read_jsonl(out)} if out.exists() else set()
    ai = [r for r in read_jsonl(PROC / f"{src}.jsonl") if r["label"] == 1][:limit]
    todo = [r for r in ai if r["id"] not in done][:max_new]
    with open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            row = {**r, "id": f"{r['id']}_para", "source_id": r["id"], "text": paraphrase(r["text"])}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{dst}: +{i}/{len(todo)} this run", flush=True)
    print(f"{dst}: {len(done) + len(todo)}/{len(ai)} done")


if __name__ == "__main__":
    if SEED.exists():
        run("linkedin_seed", "linkedin_seed_para")
    else:
        print(SEED_SKIP)
    run("hc3_test", "hc3_test_para", N_HC3)
