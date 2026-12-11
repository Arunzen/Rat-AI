"""End-to-end HTTP latency (M1). Server must be running: python -m ratai.server"""
import json
import statistics
import time
import urllib.request

from ratai import PROC, RESULTS, SEED, read_jsonl

URL = "http://127.0.0.1:8000"
N = 100


def post(text: str) -> dict:
    req = urllib.request.Request(f"{URL}/score", data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def main():
    with urllib.request.urlopen(f"{URL}/health") as r:
        device = json.load(r)["device"]
    # our numbers used the seed set; without it, the open-model LinkedIn test posts (in the repo)
    texts = [r["text"] for r in read_jsonl(SEED if SEED.exists() else PROC / "li_gen_test.jsonl")]
    post(texts[0])  # warm-up
    ms = []
    for i in range(N):
        t0 = time.perf_counter()
        post(texts[i % len(texts)])
        ms.append((time.perf_counter() - t0) * 1000)
    res = {"n": N, "p50_ms": round(statistics.median(ms), 1),
           "p95_ms": round(statistics.quantiles(ms, n=20)[18], 1), "max_ms": round(max(ms), 1)}
    out = RESULTS / "latency.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    data[device] = res
    RESULTS.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, indent=2))
    print(device, res)


if __name__ == "__main__":
    main()
