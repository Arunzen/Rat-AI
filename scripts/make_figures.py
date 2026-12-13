"""Figures and interval estimates for the paper, computed only from results/*.json.

Nothing here re-runs a model. Intervals:
  - Wilson 95% intervals for recall and FPR (Wilson, 1927), from the saved confusion matrices
  - DeLong (1988) 95% intervals for ROC-AUC, computed per text by scripts/evaluate.py (roc_auc_ci)
Charts are deliberately plain: bar charts and one line chart, at most four systems each,
with the value printed on every bar so a reader never has to estimate from the axis.
Run:  python -m scripts.make_figures   -> paper/figures/*.pdf|png, paper/generated/*.tex
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "metrics.json").read_text())
FIG, GEN = ROOT / "paper" / "figures", ROOT / "paper" / "generated"
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)

NAMES = {"fused_gate": "Fused + gate", "fused": "Fused", "style_weighted": "Style-weighted",
         "style_only": "Stylometry only (deployed)", "perplexity-only": "Perplexity only",
         "RoBERTa-OpenAI (0.5)": "RoBERTa detector"}
# The four systems every chart shows; the two other fusion rules are in the tables only.
MAIN = ["style_only", "fused_gate", "perplexity-only", "RoBERTa-OpenAI (0.5)"]
LABEL = {"style_only": "Stylometry (deployed)", "fused_gate": "Fused + gate",
         "perplexity-only": "Perplexity only", "RoBERTa-OpenAI (0.5)": "RoBERTa detector"}
# Validated categorical slots 1-4 of the reference palette, fixed per system across every figure.
COLOR = {"style_only": "#2a78d6", "fused_gate": "#eda100", "perplexity-only": "#eb6834",
         "RoBERTa-OpenAI (0.5)": "#1baf7a"}
MARKER = {"style_only": "o", "fused_gate": "^", "perplexity-only": "s", "RoBERTa-OpenAI (0.5)": "D"}
BEFORE, AFTER = "#b9b8b3", "#2a78d6"  # neutral grey for the reference condition, blue for the changed one
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "legend.frameon": False, "legend.fontsize": 8})

T1, T2B, T2C = "T1 in-domain (HC3 test)", "T2b frontier AI vs real LinkedIn humans", \
    "T2c open-model LinkedIn AI vs real LinkedIn humans"
T3, T5 = "T3 adversarial (HC3 paraphrased)", "T5 joint: paraphrased frontier AI vs real LinkedIn humans"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def style(ax, ylabel, ymax):
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def grouped_bars(ax, groups, series, value, fmt, colors, labels, width=0.8):
    """One cluster per group, one bar per series, the value written above each bar."""
    w = width / len(series)
    for j, s in enumerate(series):
        xs = [i + (j - (len(series) - 1) / 2) * w for i in range(len(groups))]
        ys = [value(s, g) for g in groups]
        bars = ax.bar(xs, ys, w, color=colors[s], label=labels[s], edgecolor="white", linewidth=1, zorder=2)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + ax.get_ylim()[1] * 0.012, fmt(y),
                    ha="center", va="bottom", fontsize=6.6, color=INK)


# ---- Figure 2 (line chart): ROC-AUC as the test moves away from the training distribution ----
tests = [(T1, "HC3\n(in-domain)"), (T2C, "LinkedIn,\nopen 3B models"),
         (T2B, "LinkedIn,\nfrontier assistants"), (T5, "LinkedIn, frontier\n+ paraphrase")]
fig, ax = plt.subplots(figsize=(6.6, 3.2))
ends = []
for s in MAIN:
    ys = [R[t][s]["roc_auc"] for t, _ in tests]
    ax.plot(range(len(tests)), ys, color=COLOR[s], lw=2, marker=MARKER[s], ms=7, mec="white", mew=1,
            label=LABEL[s], zorder=3)
    ends.append([ys[-1], ys[-1]])
ends.sort()
for i in range(1, len(ends)):  # nudge end labels apart so close values stay readable
    ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.035)
for v, y in ends:
    ax.text(len(tests) - 1 + 0.12, y, f"{v:.2f}", color=INK, fontsize=7.5, va="center")
ax.axhline(0.5, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.text(0.02, 0.515, "chance (0.5)", color=INK2, fontsize=7.5, va="bottom")
ax.set_xticks(range(len(tests)), [lbl for _, lbl in tests])
ax.set_xlim(-0.25, len(tests) - 0.55)
style(ax, "ROC-AUC (higher is better)", 1.05)
ax.set_ylim(0.2, 1.05)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
save(fig, "fig_auc_shift")

# ---- Figure 3 (bar chart): recall per frontier assistant ----
gens = ["ChatGPT", "Claude", "Gemini", "Grok"]
n_gen = {"ChatGPT": 12, "Claude": 14, "Gemini": 14, "Grok": 12}  # seed AI posts per generator
per_gen = R["T2 recall by generator"]
fig, ax = plt.subplots(figsize=(6.6, 2.9))
style(ax, "Recall (share of AI posts caught)", 1.0)
grouped_bars(ax, gens, MAIN, lambda s, g: per_gen[s][g], lambda y: f"{y:.2f}", COLOR, LABEL)
ax.set_xticks(range(len(gens)), [f"{g}\n(n = {n_gen[g]})" for g in gens])
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save(fig, "fig_per_generator")

# ---- Figure 4 (bar chart): false-positive rate on human-only essay groups vs the 5% target ----
groups = [("toefl", "TOEFL essays\n(non-native, n = 91)"), ("us8", "US 8th-grade essays\n(native, n = 88)"),
          ("toefl_polished", "TOEFL, vocabulary\npolished (n = 91)")]
fair = R["T4 fairness FPR (all human)"]
fig, ax = plt.subplots(figsize=(6.6, 2.9))
style(ax, "False-positive rate (lower is better)", 0.68)
grouped_bars(ax, [g for g, _ in groups], MAIN, lambda s, g: fair[s][g], lambda y: f"{y:.0%}", COLOR, LABEL)
ax.axhline(0.05, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=3)
ax.text(2.43, 0.05, "5% target", color=INK2, fontsize=7.5, ha="left", va="center")
ax.set_xticks(range(len(groups)), [lbl for _, lbl in groups])
ax.set_xlim(-0.5, 2.85)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save(fig, "fig_fairness")

# ---- Figure 5 (bar chart): recall before and after paraphrasing, same texts, same thresholds ----
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
pair = {"before": BEFORE, "after": AFTER}
for ax, (before, after, title) in zip(axes, [
        ("T3 recall on the same texts before paraphrase", "T3 recall after paraphrase",
         "(a) HC3 ChatGPT answers (n = 100)"),
        ("T5 recall on seed AI before paraphrase", "T5 recall after paraphrase",
         "(b) Frontier LinkedIn posts (n = 52)")]):
    style(ax, "Recall", 1.12)
    src = {"before": R[before], "after": R[after]}
    grouped_bars(ax, MAIN, ["before", "after"], lambda k, s: src[k][s], lambda y: f"{y:.2f}", pair,
                 {"before": "Original text", "after": "Paraphrased text"}, width=0.76)
    ax.set_xticks(range(len(MAIN)), [LABEL[s].replace(" ", "\n", 1) for s in MAIN], fontsize=7.5)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
axes[1].set_ylabel("")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
save(fig, "fig_paraphrase")

# ---- Figure 6 (bar chart): layout ablation, F1 with and without the three layout features ----
abl = R["T6 ablation: layout features removed (F1)"]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
for ax, (rule, title) in zip(axes, [("style_only", "(a) Stylometry (deployed)"), ("fused_gate", "(b) Fused + gate")]):
    style(ax, "F1 score", 1.12)
    cells = ["HC3 test", "frontier vs LinkedIn humans"]
    grouped_bars(ax, cells, ["before", "after"],
                 lambda k, c: abl[f"{'with' if k == 'before' else 'without'} layout / {rule}"][c],
                 lambda y: f"{y:.2f}", pair, {"before": "All 72 features", "after": "Without layout features"},
                 width=0.6)
    ax.set_xticks(range(2), ["HC3 test", "LinkedIn, frontier"])
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
axes[1].set_ylabel("")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
fig.tight_layout()
save(fig, "fig_ablation")

# ---- Figure 7 (bar chart): end-to-end latency per post ----
lat = json.loads((ROOT / "results" / "latency.json").read_text())
fig, ax = plt.subplots(figsize=(6.6, 2.4))
devs = [("cuda", "Consumer GPU\n(RTX 3050)"), ("cpu", "Same laptop,\nCPU only")]
stats = [("p50_ms", "Median", "#a9d0f5"), ("p95_ms", "95th percentile", "#2a78d6"), ("max_ms", "Maximum", "#0f4c97")]
style(ax, "Milliseconds per post", 500)
grouped_bars(ax, [d for d, _ in devs], [k for k, _, _ in stats], lambda k, d: lat[d][k], lambda y: f"{y:.0f} ms",
             {k: c for k, _, c in stats}, {k: n for k, n, _ in stats}, width=0.6)
ax.set_xticks(range(len(devs)), [lbl for _, lbl in devs])
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17))
save(fig, "fig_latency")

# ---- Figure 1: pipeline diagram ----
fig, ax = plt.subplots(figsize=(7.4, 2.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")


def box(x, y, w, h, text, fc="#eef4fc", ec="#2a78d6"):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                                   fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.4, color=INK)


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))


grey = dict(fc="#f3f2ef", ec="#8a8985")
box(0.5, 13, 13, 8, "LinkedIn feed\n(Chrome MV3\ncontent script)", **grey)
box(16.5, 13, 12.5, 8, "Normalise\n(NFKC, URLs,\ndashes, quotes)")
box(32, 22, 19, 9, "GPT-2 (124M), one pass:\n6 perplexity and\nburstiness features")
box(32, 3, 19, 9, "Stylometry, no model:\n72 features, lexical,\npunctuation, layout")
box(54, 22, 13, 9, "Logistic\nregression\np_ppl")
box(54, 3, 13, 9, "Logistic\nregression\np_style")
box(71, 12.5, 13, 9, "Fusion variant\n(chosen by\nLOGO)")
box(87.5, 12.5, 12, 9, "Threshold at\n5% val. FPR,\nabstain band", **grey)
arrow(13.9, 17, 16.6, 17)
arrow(29.4, 18.5, 31.6, 26); arrow(29.4, 15.5, 31.6, 7.5)
arrow(51.4, 26.5, 53.6, 26.5); arrow(51.4, 7.5, 53.6, 7.5)
arrow(67.4, 26, 70.6, 19); arrow(67.4, 8, 70.6, 15)
arrow(84.4, 17, 87.1, 17)
ax.text(50, 33.5, "Local process on 127.0.0.1: post text never leaves the machine", ha="center", fontsize=7.2,
        color=INK2, style="italic")
save(fig, "fig_pipeline")

# ---- Interval table (LaTeX) for the main LinkedIn results ----
rows = []
for t, label in ((T1, "HC3 test"), (T2C, "LinkedIn, open 3B AI"), (T2B, "LinkedIn, frontier AI"),
                 (T5, "LinkedIn, frontier AI, paraphrased")):
    for s in MAIN:
        m = R[t][s]
        npos, nneg = m["tp"] + m["fn"], m["fp"] + m["tn"]
        rl, rh = wilson(m["tp"], npos)
        fl, fh = wilson(m["fp"], nneg)
        al, ah = m["roc_auc_ci"]
        rows.append(f"{label} & {NAMES[s].replace(' (deployed)', '')} & {m['recall']:.3f} [{rl:.2f}, {rh:.2f}] & "
                    f"{m['fpr']:.3f} [{fl:.3f}, {fh:.3f}] & {m['roc_auc']:.3f} [{al:.2f}, {ah:.2f}] \\\\")
        label = ""
    rows.append("\\midrule")
(GEN / "ci_table.tex").write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")

logo = json.loads((ROOT / "results" / "fusion_selection.json").read_text())["logo_recall"]
lo, hi = wilson(logo["hits"], logo["n"])
summary = {"logo_recall": [logo["hits"], logo["n"], round(lo, 3), round(hi, 3)]}
for t in (T2B, T5):
    m = R[t]["style_only"]
    summary[t] = {"recall_ci": [round(v, 3) for v in wilson(m["tp"], m["tp"] + m["fn"])],
                  "fpr_ci": [round(v, 3) for v in wilson(m["fp"], m["fp"] + m["tn"])]}
(GEN / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print("figures:", sorted(p.name for p in FIG.glob("*.png")))

# ==== Review figures, from results/extra_metrics.json (scripts/extra_experiments.py) ====
import numpy as np  # noqa: E402

EX_PATH = ROOT / "results" / "extra_metrics.json"
EX = json.loads(EX_PATH.read_text()) if EX_PATH.exists() else {}
ORDINAL = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # light -> dark = further from the training data
def key_list(ax, items, x=0.97, y=0.95, dy=0.085):
    """Right-aligned 'label value' lines, each led by its series marker (identity never colour alone)."""
    for i, (s, txt) in enumerate(items):
        ax.text(x - 0.03, y - i * dy, txt, transform=ax.transAxes, ha="right", va="center", fontsize=6.6, color=INK)
        ax.plot([x], [y - i * dy], transform=ax.transAxes, marker=MARKER[s], ms=5, color=COLOR[s], mec="white",
                mew=0.8, ls="none", clip_on=False)


if "E3" in EX:  # ---- precision-recall curves ----
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, (t, title) in zip(axes, [("T2b", "(a) Frontier assistants (52 AI, 1,000 human)"),
                                     ("T2c", "(b) Open 3B models (105 AI, 1,000 human)")]):
        for s in MAIN:
            d = EX["E3"][t][s]
            ax.plot(d["recall"], d["precision"], color=COLOR[s], lw=2, label=LABEL[s], zorder=3)
            ax.plot(*d["operating_point"], marker=MARKER[s], ms=7, color=COLOR[s], mec="white", mew=1, ls="none", zorder=4)
        prev = EX["E3"][t][MAIN[0]]["prevalence"]
        ax.axhline(prev, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.text(0.98, prev + 0.015, f"chance = {prev:.2f}", color=INK2, fontsize=7, va="bottom", ha="right")
        key_list(ax, [(s, f"AP {EX['E3'][t][s]['ap']:.2f}") for s in MAIN])
        ax.set_xlabel("Recall"); ax.set_xlim(0, 1.0)
        style(ax, "Precision", 1.03)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
    axes[1].set_ylabel("")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig_pr")

if "E4" in EX:  # ---- confusion matrices of the deployed rule, with the abstain column ----
    tests = [("T1", "HC3"), ("T2c", "LinkedIn, open 3B"), ("T2b", "LinkedIn, frontier"), ("T5", "Frontier, paraphrased")]
    cols, col_lbl = ["likely_ai", "uncertain", "likely_human"], ["Likely\nAI", "Unsure", "Likely\nhuman"]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0))
    for i, (ax, (t, title)) in enumerate(zip(axes, tests)):
        m = EX["E4"][t]["_deployed_3way"]
        M = np.array([[m[r][c] for c in cols] for r in ("ai", "human")])
        share = M / M.sum(1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for r in range(2):
            for c in range(3):
                ax.text(c, r, f"{M[r, c]}\n{share[r, c]:.0%}", ha="center", va="center", fontsize=6.4,
                        color="white" if share[r, c] > 0.55 else INK)
        for x in (0.5, 1.5):
            ax.axvline(x, color="white", lw=2)
        ax.axhline(0.5, color="white", lw=2)
        ax.set_xticks(range(3), col_lbl, fontsize=6.4)
        ax.set_yticks(range(2), ["AI", "Human"] if i == 0 else ["", ""])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=7.8, color=INK, loc="left")
    axes[0].set_ylabel("True author")
    fig.tight_layout()
    save(fig, "fig_confusion")

if "E5" in EX:  # ---- calibration (reliability) and coverage (risk-coverage) of the deployed score ----
    sets = [("validation", "Validation"), ("T1", "HC3 test"), ("T2c", "LinkedIn, open 3B"), ("T2b", "LinkedIn, frontier")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
    a1.plot([0, 1], [0, 1], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for (k, lbl), col in zip(sets, ORDINAL):
        d = EX["E5"]["calibration"][k]["style_only (deployed)"]
        x, y, _ = zip(*d["bins"])
        a1.plot(x, y, color=col, lw=2, marker="o", ms=4.5, mec="white", mew=0.8, label=f"{lbl} (ECE {d['ece']:.2f})", zorder=3)
    a1.set_xlabel("Stylometric score (bin mean)"); a1.set_xlim(0, 1)
    style(a1, "Share of texts that are AI", 1.0)
    a1.legend(loc="upper left", fontsize=6.4)
    a1.set_title("(a) Reliability", fontsize=8, color=INK, loc="left")
    for (k, lbl), col in zip(sets[1:], ORDINAL[1:]):
        cv = EX["E5"]["coverage"][k]
        a2.plot([p["coverage"] for p in cv["risk_coverage"]], [p["balanced_error"] for p in cv["risk_coverage"]],
                color=col, lw=2, label=lbl, zorder=3)
        dp = cv["deployed"]
        a2.plot(dp["coverage"], 1 - (dp["recall_on_decided"] + 1 - dp["fpr_on_decided"]) / 2, marker="D", ms=6,
                color=col, mec="white", mew=1, ls="none", zorder=4)
    a2.set_xlabel("Coverage (share of texts given a verdict)"); a2.set_xlim(0.28, 1.01)
    style(a2, "Balanced error on covered texts", 0.6)
    a2.legend(loc="upper left", fontsize=6.4, title="diamond = deployed abstain band", title_fontsize=6.4)
    a2.set_title("(b) Risk-coverage", fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "fig_calibration")

if "E9" in EX:  # ---- every text cut to the same N words ----
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, (t, title) in zip(axes, [("T2b", "(a) Frontier assistants"), ("T2c", "(b) Open 3B models")]):
        tr = EX["E9"]["truncated"]
        ns = sorted(tr, key=int)
        for s in MAIN:
            ax.plot(range(len(ns)), [tr[n][t][s]["auc"][0] for n in ns], color=COLOR[s], lw=2, marker=MARKER[s],
                    ms=6, mec="white", mew=1, label=LABEL[s], zorder=3)
        ax.axhline(0.5, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(len(ns)), [f"{n}\n({tr[n][t]['n_ai']} AI,\n{tr[n][t]['n_human']} hum.)" for n in ns], fontsize=6.6)
        ax.set_xlabel("Words kept per text")
        style(ax, "ROC-AUC", 1.05)
        ax.set_ylim(0.2, 1.05)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
    axes[1].set_ylabel("")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig_length")

if "E13" in EX:  # ---- graphical abstract: Elsevier's 13 x 5 cm panel, the main result at a glance ----
    GA = ["style_only", "perplexity-only", "RoBERTa-OpenAI (0.5)"]
    GA_NAME = {"style_only": "Stylometry", "perplexity-only": "Perplexity", "RoBERTa-OpenAI (0.5)": "RoBERTa"}
    fresh, n_fresh = EX["E13"]["results"], sum(EX["E13"]["n_posts"].values())
    auc = {s: [R[T1][s]["roc_auc"], R[T2B][s]["roc_auc"], fresh[s]["auc"][0]] for s in GA}
    fig = plt.figure(figsize=(13 / 2.54, 5 / 2.54))
    fig.text(0.015, 0.965, "AI-text detectors that ace a benchmark falter on LinkedIn posts",
             fontsize=8.5, weight="bold", color=INK, va="top")
    fig.text(0.015, 0.87, "Deploy a detector there only as a triage aid that may abstain",
             fontsize=7.5, color=INK2, va="top")
    ax = fig.add_axes([0.1, 0.2, 0.42, 0.57])
    for s in GA:
        ax.plot(range(3), auc[s], color=COLOR[s], lw=1.8, marker=MARKER[s], ms=5.5, mec="white", mew=0.8, zorder=3)
    hc3 = math.floor(min(v[0] for v in auc.values()) * 100) / 100
    ax.text(0, 1.03, f"all ≥ {hc3:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    for s, off, ha, va in zip(GA, [(0, 6), (5, -4), (0, -6)], ["center", "left", "center"], ["bottom", "top", "top"]):
        ax.annotate(f"{auc[s][1]:.2f}", (1, auc[s][1]), xytext=off, textcoords="offset points",
                    ha=ha, va=va, fontsize=7, color=INK)  # the LinkedIn values, placed clear of the lines
    ends = sorted([auc[s][2], auc[s][2], s] for s in GA)
    for i in range(1, len(ends)):  # nudge end labels apart so close values stay readable
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.1)
    for v, y, s in ends:
        ax.text(2.12, y, f"{GA_NAME[s]} {v:.2f}", fontsize=7, color=INK, va="center")
    ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(-0.25, 0.52, "chance", fontsize=6.8, color=INK2, va="bottom")
    ax.set_xticks(range(3), ["HC3\nbenchmark", f"LinkedIn,\n{len(n_gen)} assistants",
                             f"Fresh posts,\n{len(EX['E13']['assistants'])} newer assistants"], fontsize=7)
    ax.set_xlim(-0.3, 2.15)
    style(ax, "ROC-AUC", 1.1)
    ax.set_ylim(0.08, 1.1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.tick_params(labelsize=7)
    ax.yaxis.label.set_size(7.5)
    side = fig.add_axes([0.71, 0.06, 0.28, 0.72], xlim=(0, 1), ylim=(0, 1))
    side.axis("off")
    T = R[T2B]["style_only"]
    stats = [("perplexity-only", f"{auc['perplexity-only'][1]:.2f}", "perplexity AUC on\nLinkedIn: chance"),
             ("style_only", f"{T['recall']:.0%}", f"of AI posts caught by\nstylometry, {T['fpr']:.1%} FPR"),
             ("style_only", f"{fresh['style_only']['tp']} of {n_fresh}", "fresh AI posts caught")]
    for i, (s, big, small) in enumerate(stats):
        y = 0.99 - i * 0.36
        side.plot([0.03], [y - 0.05], marker=MARKER[s], ms=5.5, color=COLOR[s], mec="white", mew=0.8, ls="none")
        side.text(0.1, y, big, fontsize=11, weight="bold", color=INK, va="top")
        side.text(0.1, y - 0.12, small, fontsize=6.8, color=INK2, va="top", linespacing=1.15)
    for ext in ("pdf", "png"):  # no bbox_inches: the panel must stay exactly 13 x 5 cm
        fig.savefig(FIG / f"fig_graphical_abstract.{ext}")
    plt.close(fig)
