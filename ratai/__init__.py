"""RAT-AI: dual-score AI-text detector. Shared paths and JSONL helpers."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROC = DATA / "processed"
FEAT = DATA / "features"
ARTIFACT = ROOT / "artifacts" / "detector.joblib"
# Built from private source PDFs, so it is not in the public repo; scripts that need it skip without it.
SEED = PROC / "linkedin_seed.jsonl"
SEED_SKIP = "skipped: needs the seed set (data/processed/linkedin_seed.jsonl), built from private PDFs not in the repo"
RESULTS = ROOT / "results"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
