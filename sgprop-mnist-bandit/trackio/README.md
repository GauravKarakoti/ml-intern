---
title: sgprop MNIST Bandit Table 4 Trackio
emoji: 🎯
sdk: gradio
app_file: app.py
hf_oauth: true
hf_oauth_scopes:
  - write-repos
tags:
  - trackio
  - ml-intern
  - paper-reproduction
---

# Reproduction: "Is Backpropagation Optimal? When Synthetic Gradients Improve Sample Efficiency" (arXiv 2605.27946, Table 4)

Paper: https://arxiv.org/abs/2605.27946 · Claim list entry:
[2605.27946](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2605.27946)

This Space is the Trackio dashboard for the reproduction. Raw per-run data, configs and logs (`runs/*/*/run.log`) and the
agent trace are in the dataset
[GauravKarakoti/sgprop-mnist-bandit-table4-repro](https://huggingface.co/datasets/GauravKarakoti/sgprop-mnist-bandit-table4-repro).

## Claim

On the MNIST contextual bandit with noisy rewards, a SparseNet trained with synthetic gradient propagation (fixed λ = 0.5,
same samples and learning rate as backprop) reaches a higher clean evaluation reward than backprop at every checkpoint:
0.474 ± 0.0065 vs 0.363 ± 0.0091 at step 600 and 0.602 ± 0.027 vs 0.521 ± 0.02 at step 1000. Its per-sample
gradient-estimation MSE is about 18× lower at step 1000 (21.0 ± 0.73 vs 380 ± 15, ×10⁻³).

## Verdict: FALSIFIED (cause undetermined)

We ran the author's own code (`exp-mnist-bandit/ablations/mse/train.py`, commit `fb5c6e6`) unchanged, with the paper's stated
settings, 3 seeds. Backprop reproduces the paper; sgprop does not. At the stated sg-lr 1e-3 the synthetic-gradient
run reaches reward 0.137 and gradient MSE about 76,000 ×10⁻³, far worse than backprop. No sg-lr in the author's grid beats
backprop on reward beyond the combined SEM, and the best MSE is about 2× lower, not 18×.

## Results (3 seeds, mean ± SEM, MSE in ×10⁻³)

| Quantity | Paper | Ours |
|---|---|---|
| sgprop reward, step 600 | 0.474 ± 0.0065 | 0.1175 ± 0.0004 |
| backprop reward, step 600 | 0.363 ± 0.0091 | 0.4264 ± 0.0172 |
| sgprop reward, step 1000 | 0.602 ± 0.027 | 0.1365 ± 0.0019 |
| backprop reward, step 1000 | 0.521 ± 0.02 | 0.5496 ± 0.0197 |
| sgprop MSE, step 1000 | 21.0 ± 0.73 | 76,250 ± 5,288 |
| backprop MSE, step 1000 | 380 ± 15 | 398.6 ± 57.7 |

sg-lr grid (reward at step 1000 / MSE at step 1000): 1e-5: 0.384 / 190.6 · 3e-5: 0.548 / 332.8 · 1e-4: 0.521 / 521.8 ·
3e-4: 0.292 / 393.2 · 1e-3: 0.137 / 76,250 · backprop: 0.550 / 398.6.
Machine-readable copy: [`results.json`](results.json).

## What kind of problem is this?

**The result doesn't hold under the paper's own setup.** We found no bug in the code and no confirmed error in the paper.
Ruled out by our runs: the synthetic-gradient learning rate (all five values in the author's grid) and the number of
same-batch SG updates per step (1 and 2; 1 update removes the MSE blow-up but not the poor reward). Not ruled out:
hardware and RNG differences (we used CPU), library versions, `sg_fresh` variants, adaptive θ, and whether the paper's
"sgprop" row corresponds to the code's `sg_same` variant.

## Proof script

[`check_claim.py`](check_claim.py) applies the claim's falsification rule to the measured numbers (copied from the dataset CSVs)
and prints "claim NOT met" for every setting tested. Run `python check_claim.py`. It checks the reported results; the
experiments themselves are rerun with the author's `train.py` through the driver in the dataset repo.

## Deviations and limits

- 21 runs instead of the author's 48-run sweep: backprop × 3 seeds, sg_same × 5 sg-lrs × 3 seeds, and a 1-update follow-up × 3 seeds.
- CPU (HF Jobs, 8 vCPU) instead of the authors' unreported hardware, so seeds are not bit-identical.
- 3 seeds, as in the paper.

## Environment

Python 3.12.12, torch 2.15.0+cu132, torchvision 0.29.2+cu132, numpy 2.5.5, trackio 0.46.0, huggingface_hub 2.6.0.
`requirements.txt` here is for this dashboard only.

## Logs and runs

Every run's `config.json` and `run.log` are in the [dataset repo](https://huggingface.co/datasets/GauravKarakoti/sgprop-mnist-bandit-table4-repro)
under `runs/`. Jobs: smoke test 6b141700, main comparison 6b1418c9, sg-lr grid 6b141bf2, 1-update follow-up 6b1575dd.
Earlier attempts that failed on setup bugs produced no results and are in the agent trace.

## Agent and model used

ML Intern (Hugging Face), model `zai-org/GLM-5.3-Flash`. Agent trace: https://huggingface.co/datasets/GauravKarakoti/hf-chat-traces/blob/main/9770e95e.jsonl

**Human involvement: low.** I chose the paper and the $5.00 compute budget and approved the runs. ML Intern read the paper and
the author's code, wrote the driver, ran the jobs and wrote the results. I did not edit the experiment code. This README
was drafted with Claude (Anthropic) and reviewed by me.