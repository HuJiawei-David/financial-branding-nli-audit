"""All manuscript figures, generated from results files (300 dpi PNG + PDF). Colour-blind-checked palette:
blue (proposed), orange (strongest baseline / comparison), aqua, yellow; other methods in neutral grey. Identity is
never carried by colour alone (marker shape, direct labels, legends)."""
from __future__ import annotations

import json
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import FIGS, RESULTS, read_json

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREY, INK, INK2, GRID = "#9a9893", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})


def save(fig, name):
    fig.savefig(FIGS / f"{name}.png")
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 1: pipeline diagram
def fig_pipeline():
    dot = r'''digraph G {
  rankdir=LR; nodesep=0.25; ranksep=0.35; bgcolor="white";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=15, color="#52514e", fillcolor="#f3f2ef", penwidth=0.8];
  edge [color="#52514e", arrowsize=0.6, penwidth=0.8];
  subgraph cluster_in { label="Inputs dated before cutoff τ"; fontname="Helvetica"; fontsize=15; color="#c9c8c3"; style="rounded";
    owned [label="Owned web pages\n(Wayback snapshots ≤ τ)"];
    ev [label="Third-party evidence ≤ τ\nWikipedia revision · NGO profiles"]; }
  gate [label="Claim gate\n(bge + zero-shot NLI, LR)\nA1"];
  filt [label="Leakage filter\n(date ≤ τ, regulator/subject terms)"];
  ret [label="Relevance retrieval\ntop-k evidence per claim\n(bge cosine)"];
  nli [label="NLI cross-encoder\nP(entail, neutral, contradict)\nA2"];
  agg [label="Claim divergence\nD(c) = max_j (con − ent)"];
  ent [label="Entity score\nΔT(i, τ) = mean_c D(c)", fillcolor="#dbe8f8", color="#2a78d6"];
  cal [label="Calibration\n(probability for review)"];
  card [label="Evidence cards\n& operating points"];
  {rank=same; owned; ev;} {rank=same; gate; filt;} {rank=same; ret; nli;} {rank=same; agg; ent;}
  owned -> gate -> ret; ev -> filt -> ret; ret -> nli; nli -> agg -> ent; ent -> card; agg -> cal -> card;
}'''
    p = FIGS / "fig1_pipeline.dot"
    p.write_text(dot)
    for fmt in ("png", "pdf"):
        subprocess.run(["dot", f"-T{fmt}", "-Gdpi=300", str(p), "-o", str(FIGS / f"fig1_pipeline.{fmt}")], check=True)


# --------------------------------------------------------------------------- Figure 2: A2 benchmark
SHORT = {"ΔT-new (proposed)": "ΔT-new (proposed)",
         "Zero-shot NLI max-contradiction (DeBERTa-v3-base)": "Zero-shot NLI, DeBERTa-v3-base",
         "Zero-shot NLI max-contradiction (BART-MNLI)": "Zero-shot NLI, BART-MNLI",
         "SummaC-ZS-style (DeBERTa-v3-base)": "SummaC-ZS style",
         "Gradient boosting (bge pair features)": "Gradient boosting (bge)",
         "Logistic regression (bge pair features)": "Logistic regression (bge)",
         "Stacked sentiment+similarity features (LR)": "Stacked sentiment + similarity",
         "bge-small cosine distance (old Eq. 3)": "bge-small cosine distance (prev. def.)",
         "MiniLM cosine distance (old Eq. 3)": "MiniLM cosine distance (prev. def.)",
         "TF-IDF cosine distance": "TF-IDF cosine distance",
         "LM negativity of evidence": "LM negativity (lexicon)",
         "LM polarity gap": "LM polarity gap (lexicon)",
         "VADER polarity gap": "VADER polarity gap",
         "ΔT-v1 (FinBERT-tone sentiment gap)": "ΔT-v1, FinBERT-tone gap",
         "ΔT-v1 (ProsusAI FinBERT gap, pilot)": "ΔT-v1, ProsusAI FinBERT gap"}


def fig_a2_benchmark():
    a = read_json(RESULTS / "a2.json")
    strongest = a["h1"]["strongest_baseline_cv"]
    rows = sorted(a["methods"].items(), key=lambda kv: kv[1]["test"]["auroc"])
    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    for i, (name, v) in enumerate(rows):
        t = v["test"]
        col = BLUE if name.startswith("ΔT-new") else ORANGE if name == strongest else GREY
        mk = "D" if name.startswith("ΔT-new") else "s" if name == strongest else "o"
        ax.plot(t["auroc_ci"], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(t["auroc"], i, mk, color=col, ms=6, mec="white", mew=1)
        ax.text(t["auroc_ci"][1] + 0.006, i, f"{t['auroc']:.3f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([SHORT.get(n, n) for n, _ in rows])
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlabel("Held-out test AUROC (95% bootstrap CI), contradicted-claim detection")
    ax.set_xlim(0.35, 0.86)
    ax.grid(axis="y", visible=False)
    save(fig, "fig2_a2_benchmark")


# --------------------------------------------------------------------------- Figure 3: ablations
def fig_ablation():
    x = read_json(RESULTS / "a2_extra.json")["ablations_selected_form"]
    order = list(x)
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    for i, k in enumerate(order[::-1]):
        v = x[k]
        m, sd = v["cv"]["auroc"]
        col = BLUE if k.startswith("selected") else GREY
        ax.plot([m - sd, m + sd], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(m, i, "o", color=col, ms=5.5, mec="white", mew=1, label="dev-pool CV (mean ± SD)" if i == 0 else None)
        ax.plot(v["test_auroc"], i, "x", color=ORANGE, ms=6, mew=1.6, label="held-out test" if i == 0 else None)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order[::-1])
    ax.set_xlabel("AUROC")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "fig3_ablation")


# --------------------------------------------------------------------------- Figure 4: calibration + distractors
def fig_calibration_distractors():
    x = read_json(RESULTS / "a2_extra.json")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for key, col, mk, lab in (("reliability_raw", ORANGE, "s", "uncalibrated (rescaled margin)"),
                              ("reliability_platt", BLUE, "o", "Platt-scaled on dev pool")):
        r = pd.DataFrame(x["calibration_selected_form"][key])
        a1.plot(r.mean_pred, r.frac_pos, "-", color=col, lw=2)
        a1.plot(r.mean_pred, r.frac_pos, mk, color=col, ms=6, mec="white", mew=1, label=lab)
    a1.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 3)))
    a1.set_xlabel("Mean predicted probability")
    a1.set_ylabel("Observed fraction contradicted")
    a1.legend(fontsize=7, loc="upper left")
    a1.set_title("(a) Reliability, held-out test", fontsize=9, loc="left")
    d = x["distractors_selected_form"]
    dci = x.get("distractors_selected_form_ci", {})
    ms_ = sorted(int(k) for k in d)
    series = [("selected max(con−ent), top-5 by relevance", BLUE, "o", "ΔT-new, top-5 by relevance"),
              ("selected max(con−ent), all passages", AQUA, "^", "ΔT-new, all passages"),
              ("max-contradiction baseline, top-5 by relevance", YELLOW, "D", "zero-shot, top-5 by relevance"),
              ("max-contradiction baseline", ORANGE, "s", "zero-shot, all passages")]
    for j, (key, col, mk, lab) in enumerate(series):
        if key not in d[str(ms_[0])]:
            continue
        xs = np.array(ms_) + (j - 1.5) * 0.12
        ys = [d[str(m)][key] for m in ms_]
        if dci:
            lo = [dci[str(m)][key][0] for m in ms_]
            hi = [dci[str(m)][key][1] for m in ms_]
            a2.vlines(xs, lo, hi, color=col, lw=1.2, alpha=0.8)
        a2.plot(xs, ys, "-", color=col, lw=1.6)
        a2.plot(xs, ys, mk, color=col, ms=5.5, mec="white", mew=1, label=lab)
    a2.set_ylim(0.5, 0.85)
    a2.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
    a2.set_xlabel("Irrelevant passages added per claim")
    a2.set_ylabel("Test AUROC (95% bootstrap CI)")
    a2.set_xticks(ms_)
    a2.legend(fontsize=6.5, loc="lower left", ncol=2)
    a2.set_title("(b) Robustness to distractor evidence", fontsize=9, loc="left")
    fig.tight_layout()
    save(fig, "fig4_calibration_distractors")


# --------------------------------------------------------------------------- Part B figures
def fig_partb_auc():
    p = read_json(RESULTS / "partb.json")
    if not p:
        return
    m = p["metrics"]
    lab = p["labels"]
    keys = ["dt_new"] + [k for k in p["labels"] if k in m and not k.startswith("dt_new") and k != "log_volume"]
    keys = sorted(keys, key=lambda k: m[k]["auroc"])
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    for i, k in enumerate(keys):
        v = m[k]
        col = BLUE if k == "dt_new" else ORANGE if k == "dt_v1" else GREY
        mk = "D" if k == "dt_new" else "s" if k == "dt_v1" else "o"
        ax.plot(v["auroc_ci"], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(v["auroc"], i, mk, color=col, ms=6, mec="white", mew=1)
        ax.text(v["auroc_ci"][1] + 0.01, i, f"{v['auroc']:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([lab[k] for k in keys])
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlabel("Entity-level AUROC (95% bootstrap CI): later ESG enforcement vs matched controls")
    ax.grid(axis="y", visible=False)
    save(fig, "fig5_partb_auroc")


def fig_confound():
    p = read_json(RESULTS / "partb.json")
    if not p or not p.get("confound", {}).get("vocab"):
        return
    c = p["confound"]["vocab"]
    names = [("pilot_trust", "Pilot zero-shot\ntrust index"), ("dt_v1", "ΔT-v1\n(sentiment gap)"), ("dt_new", "ΔT-new\n(NLI)")]
    names = [n for n in names if n[0] in c]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    panels = [("(a) η² (two-way ANOVA, pre-specified)", lambda v: (v["eta2_entity"], v["eta2_topic"], v["eta2_residual"])),
              ("(b) Crossed random effects (variance shares)",
               lambda v: (v["mixed"]["share_entity"], v["mixed"]["share_topic"], 1 - v["mixed"]["share_entity"] - v["mixed"]["share_topic"]))]
    for ax, (title, get) in zip(axes, panels):
        for i, (k, lab) in enumerate(names):
            e, t, r = get(c[k])
            ax.barh(i, e, color=BLUE, height=0.55, edgecolor="white", linewidth=2, label="institution" if i == 0 else None)
            ax.barh(i, t, left=e, color=ORANGE, height=0.55, edgecolor="white", linewidth=2, label="vocabulary topic" if i == 0 else None)
            ax.barh(i, r, left=e + t, color="#d6d5d0", height=0.55, edgecolor="white", linewidth=2, label="residual" if i == 0 else None)
            ax.text(e / 2, i, f"{e:.2f}", ha="center", va="center", fontsize=7, color="white")
            ax.text(e + t / 2, i, f"{t:.2f}", ha="center", va="center", fontsize=7, color=INK)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([n[1] for n in names])
        ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlabel("Share of variance")
        ax.grid(axis="y", visible=False)
    axes[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(1.05, 1.32), fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig6_confound")


def main():
    FIGS.mkdir(exist_ok=True)
    fig_pipeline()
    fig_a2_benchmark()
    fig_ablation()
    fig_calibration_distractors()
    fig_partb_auc()
    fig_confound()


if __name__ == "__main__":
    main()
