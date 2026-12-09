---
title: Kondo Gate MNIST Repro Trackio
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

# Reproduction: "Does This Gradient Spark Joy?" (arXiv 2603.20526, Figure 1)

Paper: https://arxiv.org/abs/2603.20526 · Claim list entry:
[2603.20526](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2603.20526)

This Space is the Trackio dashboard for the reproduction. Raw per-run data, logs and the agent trace are in the dataset
[Neurips-2026-MLIntern-Repro/kondo-gate-mnist-repro](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/kondo-gate-mnist-repro).

## Claim

On the MNIST contextual bandit, DG with the Kondo gate at ρ = 0.03 reaches about 2.4% classification error after 1M
forward passes while using only about 30k backward passes. That is below standard policy gradient (about 3.8%, 1M backward
passes) and close to full DG (about 1.8%, 1M backward passes).

## Verdict: VERIFIED

All three methods land within about 0.35 percentage points of the paper's numbers, and the ordering holds:
PG > DG with Kondo gate > DG.

| Method | Paper train error (%) | Ours (%) | Difference |
|---|---|---|---|
| Policy gradient (PG) | 3.8 | 3.47 | −0.33 |
| DG with Kondo gate, ρ = 0.03 | 2.4 | 2.49 | +0.09 |
| Full DG | 1.8 | 1.73 | −0.07 |

Machine-readable copy: [`results.json`](results.json).

**Metric note.** The paper reports training error. The run logs store a *cumulative running average* of the error, so
comparing the logged final value with the paper's number would be a different quantity. The numbers above are the
error over the final interval, recovered from the cumulative curve (`train_err_from_curves.py` in the dataset repo, which
also checks that the intervals average back to the logged cumulative value). The ~30k backward-pass figure is not in
the table above; see the dataset repo for the counts.

## Code and logs

- Everything needed to rerun lives in the [dataset repo](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/kondo-gate-mnist-repro):
  the experiment script, per-run logs (including failed attempts), `curves.json`, `summary.json` and the agent trace.
- `app.py` in this Space only displays the results.

## Environment

See `requirements.txt` for the dashboard. The experiment environment (Python and library versions) is recorded in the
dataset repo.

## Agent and model used

ML Intern (Hugging Face), model `zai-org/GLM-5.3-Flash`. Agent trace: https://huggingface.co/datasets/GauravKarakoti/hf-chat-traces/blob/main/13f45454.jsonl

**Human involvement:** I chose the paper and the compute budget and approved the runs. ML Intern wrote and ran the
experiment. I helped with checking the metric mismatch described above and with these write-ups, drafted with Claude (Anthropic).