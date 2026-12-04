"""Analyze curves.json from the kondo-gate MNIST reproduction: final table,
threshold crossings in forward/backward-pass space, and a Figure-1-style plot.
Uploads summary + figure + README to the dataset repo."""

import json
import math

import numpy as np
from huggingface_hub import hf_hub_download, HfApi

REPO = "Neurips-2026-MLIntern-Repro/kondo-gate-mnist-repro"


def get(fn):
    return hf_hub_download(repo_id=REPO, filename=fn, repo_type="dataset")


curves = json.load(open(get("curves.json")))
results = json.load(open(get("results.json")))

main = {r["method"]: r for r in results if r["config"] == "main" and r["lr"] == 0.001}
cur = {(r["method"], r["lr"]): r for r in curves if r["config"] == "main"}

pg_final = main["PG"]["final_test_err_mean"]

summary = {"paper_values_read_off_fig1": {"PG": 0.038, "DGK": 0.024, "DG": 0.018},
           "reproduction": {}}
for m in ("PG", "DG", "DGK"):
    r = main[m]
    summary["reproduction"][m] = {
        "test_err": round(r["final_test_err_mean"], 5),
        "test_err_se": round(r["final_test_err_se"], 5),
        "train_err_cum": round(r["final_train_err_cum"], 5),
        "final_fwd": r["final_fwd"], "final_bwd": r["final_bwd"],
    }

# Threshold crossings in fwd/bwd space (mean over seeds at each eval)
crossings = {}
for m in ("DG", "DGK"):
    c = cur[(m, 0.001)]["curve"]
    steps = np.array([p["step"] for p in c])
    fwd = np.array([p["fwd"] for p in c])
    bwd = np.array([p["bwd"] for p in c])
    err = np.array([np.mean(p["test_err"]) for p in c])
    row = {}
    for thr_name, thr in (("PG_final", pg_final), ("5pct", 0.05)):
        hit = np.nonzero(err <= thr)[0]
        if len(hit):
            i = hit[0]
            row[thr_name] = {"err": round(float(err[i]), 5), "fwd": int(fwd[i]),
                             "bwd": int(bwd[i])}
    crossings[m] = row
summary["crossings"] = crossings
# backward-pass advantage of DGK over PG/DG at equal error
if "PG_final" in crossings.get("DGK", {}):
    summary["dgk_bwd_saving_vs_bwd_budget"] = {
        "PG_total_bwd": main["PG"]["final_bwd"],
        "DG_total_bwd": main["DG"]["final_bwd"],
        "DGK_bwd_at_PG_final_err": crossings["DGK"]["PG_final"]["bwd"],
        "DGK_bwd_at_DG_final_err": None,  # filled below if reached
    }
dg_fin = main["DG"]["final_test_err_mean"]
c = cur[("DGK", 0.001)]["curve"]
err = np.array([np.mean(p["test_err"]) for p in c])
bwd = np.array([p["bwd"] for p in c])
hit = np.nonzero(err <= dg_fin)[0]
if len(hit):
    summary["dgk_bwd_saving_vs_bwd_budget"]["DGK_bwd_at_DG_final_err"] = int(bwd[hit[0]])

# error difference significance DGK vs PG
se = math.sqrt(main["PG"]["final_test_err_se"] ** 2 + main["DGK"]["final_test_err_se"] ** 2)
summary["dgk_minus_pg"] = {
    "diff": round(main["DGK"]["final_test_err_mean"] - pg_final, 5),
    "diff_se": round(se, 5),
    "z": round((main["DGK"]["final_test_err_mean"] - pg_final) / se, 2),
}
summary["dgk_over_dg_ratio"] = round(
    main["DGK"]["final_test_err_mean"] / main["DG"]["final_test_err_mean"], 3)

print(json.dumps(summary, indent=1))

# Figure 1 style plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

colors = {"PG": "#1f77b4", "DG": "#2ca02c", "DGK": "#d62728"}
labels = {"PG": "PG (bwd = 1M)", "DG": "full DG (bwd = 1M)",
          "DGK": "DG-K $\\rho$=0.03 (bwd = 30k)"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, xkey, xlabel in ((axes[0], "fwd", "Forward passes"),
                         (axes[1], "bwd", "Backward passes (gradient terms)")):
    for m in ("PG", "DG", "DGK"):
        c = cur[(m, 0.001)]["curve"]
        x = np.array([p[xkey] for p in c], dtype=float)
        y = np.array([np.mean(p["test_err"]) for p in c]) * 100
        yse = np.array([p["test_err_se"] for p in c]) * 100
        ax.plot(x, y, color=colors[m], label=labels[m], lw=1.8)
        ax.fill_between(x, y - yse, y + yse, color=colors[m], alpha=0.2, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test classification error (%)")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=9)
axes[0].set_title("(a) vs forward passes")
axes[1].set_title("(b) vs backward passes")
fig.suptitle("MNIST contextual bandit, 30 seeds, lr $10^{-3}$ — reproduction of arXiv:2603.20526 Fig. 1")
fig.tight_layout()
fig.savefig("figure1_repro.png", dpi=150)

api = HfApi()
api.upload_file(path_or_fileobj="summary.json" if False else json.dumps(summary, indent=1).encode(),
                path_in_repo="summary.json", repo_id=REPO, repo_type="dataset")
api.upload_file(path_or_fileobj="figure1_repro.png", path_in_repo="figure1_repro.png",
                repo_id=REPO, repo_type="dataset")
print("uploaded summary.json and figure1_repro.png")
