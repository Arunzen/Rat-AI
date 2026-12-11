"""Local inference API. Binds to 127.0.0.1 only (post text never leaves the machine)."""
import html
import random
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from ratai import ARTIFACT, PROC, SEED, perplexity, read_jsonl
from ratai.features import extract
from ratai.model import Detector

MAX_CHARS = 5000


class ScoreIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ARTIFACT.exists():
        raise RuntimeError(f"{ARTIFACT} missing: run python -m scripts.train first")
    app.state.detector = Detector.load(ARTIFACT)
    extract("Warm-up sentence for the language model. " * 10)  # first CUDA call is slow
    print(f"RAT-AI ready on {perplexity.device()} (model {app.state.detector.version})")
    yield


app = FastAPI(title="RAT-AI", lifespan=lifespan)
# Chrome can withhold the extension's host_permissions, which puts its fetch back under CORS.
# Only extension origins are allowed, so ordinary websites still cannot read the scorer.
app.add_middleware(CORSMiddleware, allow_origin_regex=r"chrome-extension://[a-p]{32}",
                   allow_methods=["POST"], allow_headers=["Content-Type"])


@app.post("/score")
def score(body: ScoreIn) -> dict:
    t0 = time.perf_counter()
    det = app.state.detector
    result = det.predict(extract(body.text[:MAX_CHARS]))
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    result["model_version"] = det.version
    return result


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "device": perplexity.device(), "model_version": app.state.detector.version}


@app.get("/demo", response_class=HTMLResponse)
def demo() -> str:
    # AI posts: the private seed set if present, else our open-model LinkedIn test posts (in the repo)
    rows = read_jsonl(SEED) if SEED.exists() else read_jsonl(PROC / "li_gen_test.jsonl")[:50]
    human = PROC / "linkedin_human.jsonl"  # rebuilt by scripts.fetch_data
    rows += read_jsonl(human)[:20] if human.exists() else []
    random.Random(7).shuffle(rows)
    posts = "\n".join(
        f'<article class="feed-shared-update-v2"><div class="feed-shared-update-v2__description" '
        f'data-truth="{r["generator"]}">{html.escape(r["text"])}</div></article>'
        for r in rows
    )
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>RAT-AI demo feed</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;background:#f4f2ee;margin:0;padding:16px}}
article{{background:#fff;max-width:640px;margin:0 auto 12px;padding:16px;border-radius:8px;border:1px solid #ddd}}
.feed-shared-update-v2__description{{white-space:pre-wrap}}</style></head>
<body><h1 style="max-width:640px;margin:0 auto 16px">Demo feed ({len(rows)} posts)</h1>{posts}</body></html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
