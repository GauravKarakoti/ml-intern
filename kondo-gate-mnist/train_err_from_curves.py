#!/usr/bin/env python3
"""End-of-training train (bandit) error per method, recovered from curves.json.

curves.json stores `train_err_cum`: the running average of the per-step training bandit error from step 0
(mean over seeds). The error inside one eval interval is therefore
    (t_i * c_i - t_{i-1} * c_{i-1}) / (t_i - t_{i-1}).

Usage: python train_err_from_curves.py curves.json
"""
import json
import sys

import numpy as np

curves = json.load(open(sys.argv[1]))
runs = {r["method"]: r for r in curves if r["config"] == "main"}
print("| Method | last 100 steps | last 1,000 steps | last 2,000 steps | test argmax error at 1M |")
print("|---|---|---|---|---|")
for m in ("PG", "DGK", "DG"):
    c = runs[m]["curve"]
    t = np.array([x["step"] for x in c], float)
    cum = np.array([x["train_err_cum"] for x in c])
    tot = cum * t
    inter = np.diff(np.concatenate([[0], tot])) / np.diff(np.concatenate([[0], t]))
    assert abs(inter.mean() - cum[-1]) < 1e-9  # intervals must average back to the final cumulative value
    test = np.mean(c[-1]["test_err"]) * 100
    print(f"| {m} | {inter[-1]*100:.2f}% | {inter[-10:].mean()*100:.2f}% | {inter[-20:].mean()*100:.2f}% | {test:.2f}% |")