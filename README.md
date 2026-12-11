# RAT-AI — Real-Time AI Text Detection for LinkedIn

An AI-text detector for LinkedIn posts. Two logistic sub-models score each post, one on six GPT-2
perplexity and burstiness features and one on 72 stylometric features, and one of four fusion rules
combines them. Leave-one-generator-out validation chose the deployed rule, which uses the stylometric
score alone (`results/fusion_selection.json`). Its two thresholds are set on validation data for a 5%
false-positive budget, and it abstains between them. It runs as a local FastAPI service (`127.0.0.1:8000`) and a Chrome MV3 extension puts a verdict pill on each
LinkedIn post. In this version, post text never leaves the machine.

## Repository layout
| Folder | What is in it |
|---|---|
| `ratai/` | The detector: text normalisation, GPT-2 perplexity features, stylometric features, the model and the local FastAPI server |
| `scripts/` | The pipeline, one step per file, each run as `python -m scripts.<name>` (see Reproduce) |
| `tests/` | `pytest` tests for the package and the scripts |
| `extension/` | The Chrome MV3 extension that shows a verdict on each LinkedIn post |
| `data/processed/` | The posts we generated and release (see Data); the other sets are rebuilt here by `fetch_data` |
| `data/fresh_frontier/` | The fresh frontier test set (T15): the prompt and the posts of six assistants, one file each |
| `results/` | Every number in the paper: `metrics.json`, `tables.md`, `fusion_selection.json`, `latency.json`, `extra_metrics.json` |
| `assets/` | The logo |

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data
**In the repo:** `data/processed/li_gen_*.jsonl` and `linkedin_gen_raw.jsonl`, the LinkedIn-style posts
our local Ollama models wrote. They are included because regenerating them never gives the same text.
`data/fresh_frontier/` holds the 125 posts that six assistants wrote from `PROMPT.txt` after the detector was
frozen (test T15); `scripts/extra_experiments.py` turns them into `data/processed/fresh_frontier.jsonl`.

**Not in the repo:** download these into `data/external/`, then `scripts/fetch_data.py` builds the rest:

| Path | Source |
|---|---|
| `hc3/all.jsonl` | Hugging Face `Hello-SimpleAI/HC3` |
| `liang/TOEFL_real_91.json`, `HewlettStudentEssay_real_88.json`, `TOEFL_gpt4polished_91.json` | GitHub `weixin-liang/ChatGPT-Detector-Bias` |
| `linkedin/influencers_data.csv` | Kaggle "LinkedIn Influencers' Data" (real, named people's posts, so we don't redistribute them) |

**Private, cannot be rebuilt:** the LinkedIn *seed set* (52 posts by Claude, Gemini, Grok and ChatGPT
plus 16 human texts) comes from two source PDFs that are not shared. Without it, these steps print
`skipped` instead of failing:

| Step | Without the seed set |
|---|---|
| `build_seed`, `select_fusion` | Skipped. The model keeps the default `fused_gate` variant; ours uses `style_only`, chosen by `select_fusion`. |
| `paraphrase` | Only the HC3 attack set is built. |
| `evaluate` | T2, T2b and T5 are skipped, and T6 reports HC3 only. All other tests run. |
| `bench_latency`, `/demo` | Use the open-model posts in `li_gen_test.jsonl` instead. |
| `extra_experiments` | Stops with `skipped`: every experiment in it compares against the seed set. |

The hand-edited seed posts (T14) and the voice rewrites (T16) are built from the seed set, so they are not
shared either; `extra_experiments` reports them as `missing`.

Our full results, seed set included, are in `results/`.

## Reproduce
```bash
python -m scripts.build_seed              # data/*.pdf -> linkedin_seed (private: skipped without the PDFs)
python -m scripts.fetch_data              # HC3 splits, TOEFL, author-disjoint LinkedIn human splits
python -m scripts.generate_linkedin       # optional, already in the repo; needs Ollama: ollama pull llama3.2:3b qwen2.5:3b phi3.5
python -m scripts.featurize hc3_train hc3_val hc3_test li_gen_train li_gen_val li_gen_test li_human_train li_human_val linkedin_human linkedin_seed toefl
python -m scripts.train                   # -> artifacts/detector.joblib
python -m scripts.select_fusion           # leave-one-generator-out variant choice -> results/fusion_selection.json
python -m scripts.paraphrase              # T5 paraphrase attack sets (resumable)
python -m scripts.featurize linkedin_seed_para hc3_test_para
python -m ratai.server                    # terminal 2, keep running
python -m scripts.bench_latency           # -> results/latency.json
python -m scripts.evaluate                # -> results/metrics.json, results/tables.md
python -m scripts.extra_experiments       # the review experiments E1-E14 (paper tests T9-T16) -> results/extra_metrics.json
python -m scripts.make_figures            # paper figures + interval table from results/*.json -> paper/figures/
python -m pytest -q
```

## Demo
1. `python -m ratai.server`
2. Chrome → `chrome://extensions` → Developer mode → **Load unpacked** → `extension/`
3. Open http://127.0.0.1:8000/demo (a replica feed) or LinkedIn. Hover a pill for the reasons.

If pills stop appearing on LinkedIn, its markup changed: update `SELECTORS` in `extension/content.js`
with a stable attribute (`data-testid`, `role`), never the hashed class names.

## License
The code is licensed under [Apache-2.0](LICENSE). The datasets above stay under their own terms
(HC3: CC BY-SA 4.0; Kaggle and Liang et al.: see their pages); this repo does not redistribute them.
