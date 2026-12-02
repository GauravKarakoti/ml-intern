"""Space for: reproduction of Fig 1A/1B of arXiv 2610.16161
(Fisher information and the geometry of memorization in neural networks).

Plots accuracy vs. number of retained top-Fisher eigenvectors k.
It reads results.csv from the model repo; if that fails or the columns are
not recognised, it falls back to the conv1 numbers copied from the run report.
"""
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


def _find(cols, *needles, exact=None):
    if exact and exact in cols:
        return exact
    for c in cols:
        if any(n in c for n in needles):
            return c
    return None


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    cols = list(df.columns)
    mapping = {
        "layer": _find(cols, "layer"),
        "k": _find(cols, exact="k") or _find(cols, "top_k", "topk"),
        "train": _find(cols, "train"),
        "test": _find(cols, "test"),
        "gauss": _find(cols, "gauss", "memor"),
    }
    if any(v is None for v in mapping.values()):
        raise ValueError(f"unrecognised columns: {cols}")
    out = df[[mapping[c] for c in ["layer", "k", "train", "test", "gauss"]]]
    out.columns = ["layer", "k", "train", "test", "gauss"]
    out = out.copy()
    for c in ["train", "test", "gauss"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        if out[c].max() <= 1.0:
            out[c] = out[c] * 100
    out["k"] = pd.to_numeric(out["k"], errors="coerce")
    out = out.dropna()
    return out.groupby(["layer", "k"], as_index=False).mean().sort_values(["layer", "k"])


def load():
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO, "results.csv")
        return normalize(pd.read_csv(path)), "results.csv from the model repo"
    except Exception as e:  # noqa: BLE001
        return FALLBACK.copy(), f"fallback numbers copied from the run report ({type(e).__name__})"


DATA, SOURCE = load()
LAYERS = sorted(DATA["layer"].unique().tolist())


def plot(layer):
    d = DATA[DATA["layer"] == layer]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(d["k"], d["train"], "o-", label="CIFAR-10 train")
    ax.plot(d["k"], d["test"], "o-", label="CIFAR-10 test")
    ax.plot(d["k"], d["gauss"], "o-", label="500 memorized Gaussians")
    ax.axvline(45, color="grey", ls=":", lw=1)
    ax.text(45, 3, " k = 45 (paper)", color="grey", fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(0, 102)
    ax.set_xlabel("retained top Fisher eigenvectors k (log scale)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"Projecting {layer} onto its top-k Fisher eigenvectors")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    fig.tight_layout()
    return fig


INTRO = f"""
# Reproduction: Fisher geometry of memorization (arXiv 2610.16161, Fig. 1A/1B)

Claim: projecting the **first conv layer** of a ResNet-20 (CIFAR-10 + 500 memorized Gaussian images)
onto its top k ≈ 45 Fisher eigenvectors keeps CIFAR-10 accuracy (~94% train / ~78% test) while accuracy on the
memorized images drops to ~23%. The **last layer** shows no such separation.

**Verdict: verified, with a margin caveat** (see the README): test accuracy drops 5.62 points at k = 45,
slightly over the claim's own "~5 points" window. One seed only.

Data source for the plot: *{SOURCE}*. Weights, full sweep and code: [model repo](https://huggingface.co/{REPO}).
"""

with gr.Blocks(title="Fisher memorization reproduction") as demo:
    gr.Markdown(INTRO)
    layer = gr.Dropdown(LAYERS, value=LAYERS[0], label="Layer projected")
    fig = gr.Plot(value=plot(LAYERS[0]))
    layer.change(plot, layer, fig)
    gr.Dataframe(value=DATA.round(2), label="Full sweep (accuracy %, mean over seeds if several)")

if __name__ == "__main__":
    demo.launch()
