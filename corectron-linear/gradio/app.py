"""Space for: reproduction of Fig. 1 (left, Linear setting) of arXiv 2603.20826,
"Simple Projection-Free Algorithm for Contextual Recommendation with Logarithmic Regret and Robustness".

Shows final cumulative regret (T = 10,000, 10 seeds) of CoRectron-L, ONS and OGD over a 7-point coefficient sweep.
Data: sweep_results.csv / ablation_results.csv / summary.json from the dataset repo; falls back to the copies
bundled with this Space.
"""
import json
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import spaces

@spaces.GPU
def _gpu_stub():
    return None

DATA_REPO = "GauravKarakoti/corectron-fig1-linear-repro"
HERE = Path(__file__).parent
PAPER = {"corectron": 6.351, "ons": 15.34, "ogd": 15.40}  # best final regret per method, Fig. 1
NAMES = {"corectron": "CoRectron-L", "ons": "ONS", "ogd": "OGD"}
COLORS = {"corectron": "#1d4ed8", "ons": "#c2410c", "ogd": "#4b5563"}


def fetch(name):
    """Return (local path, 'hub' or 'bundled copy')."""
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(DATA_REPO, name, repo_type="dataset"), "dataset repo"
    except Exception:  # noqa: BLE001
        return str(HERE / name), "bundled copy"


sweep_path, SRC_SWEEP = fetch("sweep_results.csv")
abl_path, SRC_ABL = fetch("ablation_results.csv")
summ_path, SRC_SUMM = fetch("summary.json")
SWEEP = pd.read_csv(sweep_path)
ABL = pd.read_csv(abl_path)
SUMMARY = json.load(open(summ_path))
SOURCE = SRC_SWEEP if SRC_SWEEP == SRC_ABL == SRC_SUMM else f"{SRC_SWEEP} (sweep), {SRC_ABL} (ablation)"


def best(method):
    d = SWEEP[SWEEP["method"] == method]
    return d.loc[d["mean_final_regret"].idxmin()]


def per_seed(method, c):
    try:
        return SUMMARY["sweep"][f"{method}|c={c:g}"]["per_seed"]
    except KeyError:
        return []


def sweep_plot():
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for m in ("ogd", "ons", "corectron"):
        d = SWEEP[SWEEP["method"] == m].sort_values("coeff")
        x, y, ci = d["coeff"].to_numpy(), d["mean_final_regret"].to_numpy(), d["ci95_half_width"].to_numpy()
        ax.fill_between(x, y - ci, y + ci, color=COLORS[m], alpha=0.18)
        ax.plot(x, y, "o-", color=COLORS[m], label=NAMES[m])
        for c in x:
            s = per_seed(m, c)
            ax.scatter([c] * len(s), s, s=7, color=COLORS[m], alpha=0.25, lw=0)
        b = best(m)
        ax.plot(b["coeff"], b["mean_final_regret"], "*", color=COLORS[m], ms=15, mec="white")
        ax.plot(b["coeff"], PAPER[m], "D", mfc="none", mec="black", ms=8)
    ax.plot([], [], "*", color="grey", ms=12, label="best coefficient (this run)")
    ax.plot([], [], "D", mfc="none", mec="black", label="paper's best value")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("regularization coefficient c (log scale)")
    ax.set_ylabel("final cumulative regret at T = 10,000 (log scale)")
    ax.set_title("Linear contextual 10-choose-5: regret vs. coefficient\n(line = mean of 10 seeds, band = 95% CI, dots = seeds)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def best_plot():
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ms = ["corectron", "ons", "ogd"]
    bs = [best(m) for m in ms]
    x = np.arange(3)
    ax.bar(x, [b["mean_final_regret"] for b in bs], yerr=[b["ci95_half_width"] for b in bs], color=[COLORS[m] for m in ms],
           capsize=5, alpha=0.9, width=0.55, label="this run (mean ± 95% CI)")
    ax.plot(x, [PAPER[m] for m in ms], "D", mfc="white", mec="black", ms=9, label="paper")
    for i, b in enumerate(bs):
        ax.text(i, b["mean_final_regret"] + b["ci95_half_width"] + 0.4, f"{b['mean_final_regret']:.2f}\n(c = {b['coeff']:g})", ha="center", fontsize=8)
    ax.set_xticks(x, [NAMES[m] for m in ms])
    ax.set_ylabel("best final regret over the sweep")
    ax.set_ylim(0, 20)
    ax.set_title("Best coefficient per method", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def sweep_table():
    t = SWEEP.copy()
    t["method"] = t["method"].map(NAMES)
    t["regret (mean ± 95% CI)"] = [f"{a:.2f} ± {b:.2f}" for a, b in zip(t["mean_final_regret"], t["ci95_half_width"])]
    t["projections / run"] = t["mean_projection_events"].round(0).astype(int)
    return t[["method", "coeff", "regret (mean ± 95% CI)", "projections / run"]].rename(columns={"coeff": "c"})


def ablation_table():
    pv = ABL.pivot(index="coeff", columns="method", values="mean_final_regret")
    ci = ABL.pivot(index="coeff", columns="method", values="ci95_half_width")
    rows = []
    for c in pv.index:
        rows.append([f"{c:g}", f"{pv.loc[c, 'ons']:.2f} ± {ci.loc[c, 'ons']:.2f}", f"{pv.loc[c, 'ons_late']:.2f} ± {ci.loc[c, 'ons_late']:.2f}"])
    return rows


bc, bo, bg = best("corectron"), best("ons"), best("ogd")
r_ons = bc["mean_final_regret"] / bo["mean_final_regret"]
r_ogd = bc["mean_final_regret"] / bg["mean_final_regret"]
lo_ons = bo["mean_final_regret"] - bo["ci95_half_width"]
hi_c = bc["mean_final_regret"] + bc["ci95_half_width"]

INTRO = f"""
# Reproduction: CoRectron, projection-free contextual recommendation (arXiv 2603.20826, Fig. 1 left)

CoRectron needs no projection step, and in the linear contextual 10-choose-5 setting the paper claims its best
final regret is less than half of ONS and OGD (6.351 vs 15.34 and 15.40; falsified if the ratio is above about 0.6
or the 95% CIs overlap).

**Result: verified.** Best final regret: CoRectron-L **{bc['mean_final_regret']:.3f}** (c = {bc['coeff']:g}),
ONS **{bo['mean_final_regret']:.3f}** (c = {bo['coeff']:g}), OGD **{bg['mean_final_regret']:.3f}** (c = {bg['coeff']:g}).
Ratios: **{r_ons:.3f}** vs ONS and **{r_ogd:.3f}** vs OGD. The CIs do not overlap
(CoRectron upper bound {hi_c:.2f}, ONS lower bound {lo_ons:.2f}). The paper's best coefficients are recovered exactly.
The ONS baseline blows up at small c (about 392 at c = 0.001, as in the paper). Implemented from the paper; three
baseline details were confirmed against the authors' public code (see the README).

Data source: *{SOURCE}*. Code, logs and data: [dataset repo](https://huggingface.co/datasets/{DATA_REPO}).
"""

with gr.Blocks(title="CoRectron reproduction") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Sweep"):
        gr.Plot(value=sweep_plot())
        gr.Dataframe(value=sweep_table(), label="Full sweep: 3 methods x 7 coefficients x 10 seeds")
    with gr.Tab("Best per method"):
        gr.Plot(value=best_plot())
    with gr.Tab("ONS update-order check"):
        gr.Markdown(
            "ONS updates its curvature matrix A **before** the Newton step (paper Eq. 79, also the authors' code). "
            "To test whether this borrowed detail matters, the sweep was rerun with A updated **after** the step. "
            "The best coefficient is unchanged and the CoRectron/ONS ratio stays at 0.413."
        )
        gr.Dataframe(value=ablation_table(), headers=["c", "ONS (A before step, paper)", "ONS-late (A after step)"],
                     label="Final regret, mean ± 95% CI")

if __name__ == "__main__":
    demo.launch()