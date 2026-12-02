"""Space for: reproduction of Fig 1A/1B of arXiv 2610.16161
(Fisher information and the geometry of memorization in neural networks).

Plots accuracy vs. number of retained top-Fisher eigenvectors k.
It reads results.csv from the model repo; if that fails or the columns are
not recognised, it falls back to the conv1 numbers copied from the run report.
"""
import re

import gradio as gr
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import spaces

@spaces.GPU
def _gpu_stub():
    return None

REPO = "GauravKarakoti/resnet20-fisher-memorization"

# conv1 sweep from the run report (n=1 seed). Used only if results.csv can't be read.
FALLBACK = pd.DataFrame(
    {
        "layer": ["conv1"] * 7,
        "k": [1, 5, 10, 20, 45, 100, 200],
        "train": [44, 59, 65, 71, 94.4, 100, 100],
        "test": [43, 54, 60, 64, 78.6, 83.9, 84.3],
        "gauss": [7.8, 10.0, 8.6, 8.2, 17.0, 90.8, 100.0],
    }
)


STD_TOKENS = {"std", "sd", "sem", "se", "stderr", "stdev"}
METRICS = [("train", ("train",)), ("test", ("test",)), ("gauss", ("gauss", "memor"))]


def _tokens(c):
    return set(re.split(r"[^a-z0-9]+", c))


def _is_std(c):
    return bool(_tokens(c) & STD_TOKENS)


def _first(cols, needles, want_std):
    cands = [c for c in cols if any(n in c for n in needles) and _is_std(c) == want_std]
    cands.sort(key=lambda c: "mean" not in c)  # prefer a *_mean column
    return cands[0] if cands else None


def _split_pm(series):
    """Parse strings like '94.1 ± 0.8' into (mean, std). Returns None if not that format."""
    if pd.api.types.is_numeric_dtype(series) or not series.astype(str).str.contains("±").any():
        return None
    parts = series.astype(str).str.split("±", n=1, expand=True)
    return pd.to_numeric(parts[0].str.strip(), errors="coerce"), pd.to_numeric(parts[1].str.strip(), errors="coerce")


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Return columns layer, k, <metric>, <metric>_std for train/test/gauss (accuracy in %)."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    cols = list(df.columns)
    layer_c = next((c for c in cols if "layer" in c), None)
    k_c = "k" if "k" in cols else next((c for c in cols if c in ("top_k", "topk")), None)
    if layer_c is None or k_c is None:
        raise ValueError(f"no layer/k column in {cols}")
    out = pd.DataFrame({"layer": df[layer_c], "k": pd.to_numeric(df[k_c], errors="coerce")})
    have_std = True
    for name, needles in METRICS:
        mc = _first(cols, needles, want_std=False)
        if mc is None:
            raise ValueError(f"no {name} column in {cols}")
        pm = _split_pm(df[mc])
        if pm is not None:
            out[name], out[name + "_std"] = pm
            continue
        out[name] = pd.to_numeric(df[mc], errors="coerce")
        sc = _first(cols, needles, want_std=True)
        if sc is not None:
            out[name + "_std"] = pd.to_numeric(df[sc], errors="coerce")
        else:
            have_std = False
            out[name + "_std"] = float("nan")
    vals = [m for m, _ in METRICS]
    for m in vals:  # fractions -> percent
        if out[m].max() <= 1.0:
            out[m] *= 100
            out[m + "_std"] *= 100
    out = out.dropna(subset=["k"] + vals)
    g = out.groupby(["layer", "k"], as_index=False)
    mean = g[vals + [m + "_std" for m in vals]].mean()
    if not have_std:  # per-seed rows: compute the spread across them
        sd = g[vals].std(ddof=1).fillna(0)
        for m in vals:
            mean[m + "_std"] = sd[m].values
    return mean.fillna({m + "_std": 0 for m in vals}).sort_values(["layer", "k"]).reset_index(drop=True)


def load():
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO, "results.csv")
        return normalize(pd.read_csv(path)), "results.csv from the model repo (mean ± std over seeds)"
    except Exception as e:  # noqa: BLE001
        fb = FALLBACK.copy()
        for m in ("train", "test", "gauss"):
            fb[m + "_std"] = 0.0
        return fb, f"fallback numbers copied from the run report, 1 seed ({type(e).__name__})"


DATA, SOURCE = load()
LAYERS = sorted(DATA["layer"].unique().tolist())


def pretty(df):
    t = df[["layer", "k"]].copy()
    for m in ("train", "test", "gauss"):
        t[m] = [f"{a:.1f} ± {b:.1f}" for a, b in zip(df[m], df[m + "_std"])]
    return t


def plot(layer):
    d = DATA[DATA["layer"] == layer]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for col, label in [("train", "CIFAR-10 train"), ("test", "CIFAR-10 test"), ("gauss", "500 memorized Gaussians")]:
        (line,) = ax.plot(d["k"], d[col], "o-", label=label)
        ax.fill_between(d["k"], d[col] - d[col + "_std"], d[col] + d[col + "_std"], color=line.get_color(), alpha=0.18)
    ax.axvline(45, color="grey", ls=":", lw=1)
    ax.text(45, 3, " k = 45 (paper)", color="grey", fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(0, 102)
    ax.set_xlabel("retained top Fisher eigenvectors k (log scale)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"Projecting {layer} onto its top-k Fisher eigenvectors (line = mean, band = ± std)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    fig.tight_layout()
    return fig


INTRO = f"""
# Reproduction: Fisher geometry of memorization (arXiv 2610.16161, Fig. 1A/1B)

Claim: projecting the **first conv layer** of a ResNet-20 (CIFAR-10 + 500 memorized Gaussian images)
onto its top k ≈ 45 Fisher eigenvectors keeps CIFAR-10 accuracy (~94% train / ~78% test) while accuracy on the
memorized images drops to ~23%. The **last layer** shows no such separation.

**Result (4 seeds):** at k = 45 the first layer gives 94.1 ± 0.8% train, 78.4 ± 0.9% test and 18.3 ± 2.2% on the
Gaussians, matching the paper's operating point; the last layer shows no separation. The exact k where memorization
comes back varies by seed. See the README for the verdict and how it handles the claim's "~5 points" window.

Data source for the plot: *{SOURCE}*. Weights, full sweep and code: [model repo](https://huggingface.co/{REPO}).
"""

with gr.Blocks(title="Fisher memorization reproduction") as demo:
    gr.Markdown(INTRO)
    layer = gr.Dropdown(LAYERS, value=LAYERS[0], label="Layer projected")
    fig = gr.Plot(value=plot(LAYERS[0]))
    layer.change(plot, layer, fig)
    gr.Dataframe(value=pretty(DATA), label="Full sweep (accuracy %, mean ± std over seeds)")

if __name__ == "__main__":
    demo.launch()