"""Space for: reproduction of Fig. 3 (bottom row) of arXiv 2611.12769,
"Learning Rate Decay Can Exponentially Accelerate SGD for Global Optimization of Nonconvex Functions".

Shows the median number of SGD updates needed to reach the global minimum basin as a function of the
dimension d, for fixed-step vs annealed learning rate, on Soft Rastrigin and the separable double-well.
Data: results.json from the dataset repo (falls back to the snapshot shipped with this Space).
"""
import json
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import spaces

@spaces.GPU
def _gpu_stub():
    return None

DATA_REPO = "Neurips-2026-MLIntern-Repro/fig3-sgd-annealing-2611.12769"
SNAPSHOT = Path(__file__).with_name("results_snapshot.json")

FUNCS = {
    "Soft Rastrigin (A = 1)": "soft_rastrigin_A1",
    "Separable double-well": "separable_double_well",
}
# What the paper states (descriptive lines read off Fig. 3, bottom row).
PAPER = {
    "soft_rastrigin_A1": {"fixed": "e^(0.23 d)", "annealed": "d^1.6"},
    "separable_double_well": {"fixed": "e^(0.34 d)", "annealed": "d^2.4"},
}
# Follow-up run (dw25_fixed_cap1e9.json in the dataset repo): double-well, fixed step, d = 25, the paper's own
# cap of 1e9 updates, 10 seeds, all uncensored. Applied only if the block in results.json is still censored.
FOLLOWUP = {
    ("separable_double_well", "fixed", 25): {"median": 265604446.0, "q1": 246604326.0, "q3": 327139758.0}
}


def load():
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(DATA_REPO, "results.json", repo_type="dataset")
        return json.load(open(path)), "results.json from the dataset repo"
    except Exception as e:  # noqa: BLE001
        return json.load(open(SNAPSHOT)), f"snapshot shipped with this Space ({type(e).__name__} reaching the Hub)"


RES, SOURCE = load()


def blocks(func, method):
    out = []
    for b in RES["blocks"]:
        if b["function"] == func and b["method"] == method:
            b = dict(b)
            patch = FOLLOWUP.get((func, method, b["d"]))
            if patch and b["n_censored"] > 0:
                b.update(patch)
                b["n_censored"] = 0
                b["patched"] = True
            out.append(b)
    return sorted(out, key=lambda b: b["d"])


def fit(bs, kind):
    ok = [b for b in bs if b["n_censored"] == 0]
    d = np.array([b["d"] for b in ok], float)
    y = np.log([b["median"] for b in ok])
    if kind == "exp":  # ln(median) = a + b d
        b, a = np.polyfit(d, y, 1)
    else:  # ln(median) = a + b ln d
        b, a = np.polyfit(np.log(d), y, 1)
    return a, b


def plot(label):
    func = FUNCS[label]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    styles = {"fixed": ("#c2410c", "Fixed step size"), "annealed": ("#1d4ed8", "Annealed (arithmetic) step size")}
    for method, (color, name) in styles.items():
        bs = blocks(func, method)
        d = np.array([b["d"] for b in bs])
        med = np.array([b["median"] for b in bs])
        cens = np.array([b["n_censored"] > 0 for b in bs])
        # every individual seed, faint
        for b in bs:  # skip censored and follow-up-patched blocks: their stored stopping times are cap values
            if b["n_censored"] == 0 and not b.get("patched"):
                ax.scatter([b["d"]] * len(b["stopping_times"]), b["stopping_times"], s=8, color=color, alpha=0.15, lw=0)
        q1 = np.array([b["q1"] for b in bs])
        q3 = np.array([b["q3"] for b in bs])
        ax.fill_between(d, q1, q3, color=color, alpha=0.15)
        ax.plot(d[~cens], med[~cens], "o-", color=color, label=name)
        if cens.any():  # censored: the run hit the cap, so the true value is at least this high
            cap = int(max(b["schedule"].get("cap", 0) for b in bs if b["n_censored"] > 0))
            ax.plot(d[cens], med[cens], "^", color=color, mfc="white", ms=9,
                    label=f"Fixed: hit the {cap:.0e} update cap (true value is higher)")
        # fitted line over the uncensored points
        if (~cens).sum() >= 3:
            kind = "exp" if method == "fixed" else "power"
            a, b = fit(bs, kind)
            dfit = d[~cens]
            xs = np.linspace(dfit.min(), dfit.max(), 200)  # draw the fit only over the points it was fitted on
            ys = np.exp(a + b * xs) if kind == "exp" else np.exp(a + b * np.log(xs))
            ax.plot(xs, ys, "--", color=color, lw=1, alpha=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("dimension d")
    ax.set_ylabel("updates to reach the minimum (median, log scale)")
    ax.set_title(f"{label}: median updates vs. dimension\n(band = IQR, dots = the 10 seeds, dashed = fit)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fits_table():
    rows = []
    for label, func in FUNCS.items():
        for method, kind in (("fixed", "exp"), ("annealed", "power")):
            bs = blocks(func, method)
            a, b = fit(bs, kind)
            used = [x["d"] for x in bs if x["n_censored"] == 0]
            ours = f"e^({b:.3f} d)" if kind == "exp" else f"d^{b:.2f}"
            rows.append([label, method, ours, PAPER[func][method], f"d = {min(used)}–{max(used)}"])
    return rows


def medians_table(label):
    func = FUNCS[label]
    fx, an = blocks(func, "fixed"), blocks(func, "annealed")
    rows = []
    for f, a in zip(fx, an):
        cens = f["n_censored"] > 0
        fixed = (">= " if cens else "") + f"{f['median']:,.0f}" + ("" if cens else f" ({f['q1']:,.0f}–{f['q3']:,.0f})")
        ratio = f"{'>= ' if cens else ''}{f['median'] / a['median']:,.0f}x"
        rows.append([f["d"], fixed, f"{a['median']:,.1f} ({a['q1']:,.0f}–{a['q3']:,.0f})", ratio])
    return rows


INTRO = f"""
# Reproduction: learning-rate decay and exponential speed-up for SGD (arXiv 2611.12769, Fig. 3)

SGD with a **fixed** step size needs exponentially more updates as the dimension d grows, because it must escape a
spurious minimum. An **annealed** step size needs only polynomially more. We reproduced the paper's experiment
(Appendix E) on Soft Rastrigin and on the separable double-well: 10 seeds per dimension, d = 1 to 35.

**Result:** verified. On Soft Rastrigin, fixed-step SGD grows like e^(0.220 d) (paper: e^(0.23 d)) and annealed like
d^1.63 (paper: d^1.6); at d = 35 the fixed step needs about 1500x more updates. The double-well shows the same
exponential-vs-polynomial split, but its fitted exponents are steeper than the paper's lines.
Fixed-step d = 30 and 35 on the double-well hit our update cap and are only lower bounds.
See the README for deviations.

Data source: *{SOURCE}*. Full data and code: [dataset repo](https://huggingface.co/datasets/{DATA_REPO}).
"""

with gr.Blocks(title="SGD learning-rate annealing reproduction") as demo:
    gr.Markdown(INTRO)
    pick = gr.Dropdown(list(FUNCS), value=list(FUNCS)[0], label="Objective function")
    fig = gr.Plot(value=plot(list(FUNCS)[0]))
    tbl = gr.Dataframe(
        value=medians_table(list(FUNCS)[0]),
        headers=["d", "Fixed: median (IQR)", "Annealed: median (IQR)", "Fixed / annealed"],
        label="Median number of updates",
    )
    pick.change(plot, pick, fig)
    pick.change(medians_table, pick, tbl)
    gr.Markdown("### Fitted growth: this reproduction vs. the paper")
    gr.Dataframe(
        value=fits_table(),
        headers=["Function", "Step size", "This run (fit)", "Paper", "Points used in the fit"],
    )

if __name__ == "__main__":
    demo.launch()