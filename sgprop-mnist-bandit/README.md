---
license: mit
viewer: false
tags:
  - ml-intern
  - paper-reproduction
  - neurips-2026
pretty_name: sgprop MNIST bandit Table 4 reproduction
---

# Reproduction: Table 4 (Appendix K.1) of arXiv 2605.27946v2 — **claim falsified, cause undetermined**

**Verdict: FALSIFIED** under the pre-registered falsification criteria. Ran with the
author's own code (`exp-mnist-bandit/ablations/mse/train.py`) at commit
`fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c`, verbatim, on the MNIST contextual bandit,
3 seeds, policy-lr 1e-3, 1000 steps.

Paper: https://arxiv.org/abs/2605.27946v2 (Table 4, p. 34) · Author code:
https://github.com/jackyzyb/sgprop @ fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c

Interactive view: the submission Space in the org `Neurips-2026-MLIntern-Repro`
(`sgprop-mnist-bandit-table4`). This dataset holds the raw per-run data.

## What kind of problem is this?

A **discrepancy between the paper's Table 4 "sgprop" row and what the released code
produces** at the pinned commit under the paper's stated settings. We did **not** find a
bug in the code or an error in the paper, and cannot tell these apart from an unreported
setting or an environment difference.

- **Ruled out by our runs:** the synthetic-gradient learning rate (all five values in the
  author's grid), and the number of same-batch SG updates per step (1 and 2).
- **Not ruled out:** hardware / RNG environment (we used CPU; the authors' hardware is
  unreported), library versions, `sg_fresh` variants, adaptive θ, and whether the paper's
  "sgprop" row corresponds to the code's `sg_same` variant at all.
- **Baseline check:** backprop reproduces the paper's backprop row, so data, evaluation
  protocol and policy training behave as intended.

## Why falsified

1. **At the paper's stated settings (sg-lr 1e-3), sgprop does not beat backprop and
   does not have lower gradient MSE — it has far worse MSE.** sgprop's clean evaluation
   reward is 0.117 ± 0.0004 at step 600 and 0.137 ± 0.002 at step 1000, versus backprop's
   0.426 ± 0.017 and 0.550 ± 0.020 (paper claims sgprop 0.474 ± 0.0065 and
   0.602 ± 0.027). sgprop's per-sample gradient-estimation MSE is 54,856 ×10⁻³ at step 600
   and 76,250 ×10⁻³ at step 1000, about 190–250× *higher* than backprop's 299.6 ×10⁻³ /
   398.6 ×10⁻³, where the paper reports it ~18× *lower* (21.0 vs 380 ×10⁻³). Both
   falsification criteria are met by large margins.
2. **No sg-lr in the author's own sweep grid rescues the claim.** Table 4's "sgprop"
   row is the reward-best sg-lr from the grid {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}, so we
   swept the full grid (12 additional runs). The reward-best setting at step 1000
   (sg-lr 3e-5) reaches 0.548 ± 0.026, statistically indistinguishable from backprop
   (0.550 ± 0.020), not higher, and its MSE (332.8 ± 63.5 ×10⁻³) is only ~1.2× lower
   than backprop's, not 18×. The lowest-MSE setting (sg-lr 1e-5, 190.6 ± 29.0 ×10⁻³,
   ~2× lower than backprop) has lower reward (0.384 ± 0.083 vs 0.550 ± 0.020).
3. **Changing the number of SG updates per step does not rescue it either** (see the
   follow-up below).

## Claimed vs measured at the paper's stated settings (3 seeds, mean ± SEM)

| Step | Reward: sgprop (ours) | Reward: sgprop (paper) | Reward: backprop (ours) | Reward: backprop (paper) | MSE ×10⁻³: sgprop (ours) | MSE ×10⁻³: sgprop (paper) | MSE ×10⁻³: backprop (ours) | MSE ×10⁻³: backprop (paper) |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.1046 ± 0.0007 | n/a | 0.1576 ± 0.0019 | n/a | 17497.7 ± 1857.2 | n/a | 153.2 ± 11.6 | n/a |
| 400 | 0.1107 ± 0.0007 | n/a | 0.2987 ± 0.0087 | n/a | 100582.0 ± 10273.6 | n/a | 228.1 ± 21.2 | n/a |
| 600 | 0.1175 ± 0.0004 | 0.474 ± 0.0065 | 0.4264 ± 0.0172 | 0.363 ± 0.0091 | 54855.9 ± 2237.7 | n/a | 299.6 ± 27.5 | n/a |
| 800 | 0.1257 ± 0.0011 | n/a | 0.4783 ± 0.0059 | n/a | 87941.5 ± 4306.5 | n/a | 401.1 ± 52.4 | n/a |
| 1000 | 0.1365 ± 0.0019 | 0.602 ± 0.027 | 0.5496 ± 0.0197 | 0.521 ± 0.02 | 76250.2 ± 5287.8 | 21.0 ± 0.73 | 398.6 ± 57.7 | 380.0 ± 15.0 |

("n/a": the claim under test quotes only steps 600 and 1000.) The **backprop baseline
reproduces the paper well** (reward within ~0.05; MSE 398.6 ± 57.7 vs 380 ± 15 ×10⁻³ at
step 1000). The **sgprop row does not reproduce at any of the five sg-lrs tested.**

## sg-lr grid (sg_same, 2 SG updates/step, policy-lr 1e-3, 3 seeds; reward at 600/1000, MSE ×10⁻³ at 1000)

| sg-lr | Reward @600 | Reward @1000 | MSE ×10⁻³ @1000 |
|---|---|---|---|
| 1e-3 | 0.1175 ± 0.0004 | 0.1365 ± 0.0019 | 76250.2 ± 5287.8 |
| 3e-4 | 0.1732 ± 0.0097 | 0.2923 ± 0.0175 | 393.2 ± 40.4 |
| 1e-4 | 0.3617 ± 0.0080 | 0.5214 ± 0.0140 | 521.8 ± 49.8 |
| 3e-5 | 0.4269 ± 0.0121 | **0.5480 ± 0.0255** | 332.8 ± 63.5 |
| 1e-5 | 0.4432 ± 0.0204 | 0.3842 ± 0.0835 | **190.6 ± 29.0** |
| backprop | 0.4264 ± 0.0172 | 0.5496 ± 0.0197 | 398.6 ± 57.7 |

## Follow-up: is an unreported SG-update count the cause? (No)

The sweep script's default is 2 same-batch SG updates per policy step, which the paper
text does not state. We reran sg_same at sg-lr 1e-3 with **1** update per policy step
(3 seeds, `summary_same1.csv`; the SG loss is normalized by the full batch of 64):

| Step | Reward: sg_same, 1 update (ours) | Reward: sg_same, 2 updates (ours) | Reward: backprop (ours) | Reward: sgprop (paper) | MSE ×10⁻³: 1 update | MSE ×10⁻³: 2 updates | MSE ×10⁻³: backprop | MSE ×10⁻³: sgprop (paper) |
|---|---|---|---|---|---|---|---|---|
| 600 | 0.1183 ± 0.0001 | 0.1175 ± 0.0004 | 0.4264 ± 0.0172 | 0.474 ± 0.0065 | 115.9 ± 2.9 | 54855.9 ± 2237.7 | 299.6 ± 27.5 | n/a |
| 1000 | 0.1448 ± 0.0024 | 0.1365 ± 0.0019 | 0.5496 ± 0.0197 | 0.602 ± 0.027 | 157.9 ± 11.1 | 76250.2 ± 5287.8 | 398.6 ± 57.7 | 21.0 ± 0.73 |

With 1 update per step the gradient-MSE blow-up disappears (157.9 ± 11.1 ×10⁻³ at step
1000, about 2.5× below backprop's, but still ~7.5× above the paper's 21.0), yet the reward
is essentially unchanged: 0.145 at step 1000 vs backprop's 0.550 and the paper's sgprop
0.602. **Neither 1 nor 2 updates per step reproduces the paper's sgprop reward at the stated
sg-lr.** In this one setting (sg-lr 1e-3, 3 seeds), lower gradient MSE did not come with
better reward. We do not draw a broader conclusion about the paper's theory from this.

## Setup (author's `ablations/mse/train.py`, unchanged)

- SparseNet: 5 layers × width 200, n_dim 10, 5 slots, 5 parents, residual.
- Bandit: MNIST 10-class, reward 1 iff sampled action = label, flipped w.p. 0.4;
  REINFORCE + entropy coef 0.01; batch 64; Adam; 1000 steps; policy-lr 1e-3.
- sg_same: SG predictors zero-init, trained on the SAME batch as the policy, in
  2 microbatch updates per step by default (sweep default `SG_SAME_STEPS=2`; 1 in the
  follow-up); θ=λ=0.5 fixed (momentum 1.0); action-layer SG predictor trained but not
  mixed into the update.
- Eval: checkpoints at steps 1, 200, 400, 600, 800, 1000; clean eval reward = exact
  softmax expectation on 4000 test images; per-sample gradient-estimation MSE on
  256 test images vs the exact clean expected gradient, hidden layers ('overall'
  scope). Seeds {0, 1, 2}, as in the paper. Per-run `config.json` files record every
  resolved argument.

## Deviations and limits

- The 48-run sweep was reduced to the 21 runs the claim needs: backprop × 3 seeds,
  sg_same (2 updates) × 5 sg-lrs × 3 seeds, and sg_same (1 update) × sg-lr 1e-3 × 3 seeds.
  `sg_fresh-5/10` variants were not run.
- Author code used verbatim (no reimplementation); our driver only orchestrates,
  downloads MNIST, aggregates, and pushes.
- CPU (8 vCPU, HF Jobs) vs the authors' unreported hardware: torch RNG streams differ
  across devices, so seeds are not bit-identical to the authors' runs. With 3 seeds per
  setting and all tested settings disagreeing with the paper's sgprop row while the
  backprop row matches, an environment-specific rescue seems unlikely but cannot be
  excluded.
- 3 seeds only. '±' is the standard error of the mean over 3 seeds.
- Paper values marked 'n/a' were not in the claim under test.

## Environment

- Dependencies: python 3.12.12, torch 2.15.0+cu132, torchvision 0.29.2+cu132,
  numpy 2.5.5, trackio 0.46.0, huggingface_hub 2.6.0.
- Hardware: Hugging Face Jobs CPU (8 vCPU), 3 concurrent runs, OMP/MKL threads
  capped at 2 per run. Main comparison: 594 s total, peak child RSS ~1280 MiB;
  sg-lr grid: ~24 min; 1-update follow-up: 9 min 16 s. The paper does not report
  compute for this table.

## Runs and logs

| Purpose | HF Job | Result |
|---|---|---|
| Smoke test | 6b141700 | passed (~129 s per backprop run, ~344 s per sg run) |
| Main comparison (backprop + sg_same, sg-lr 1e-3) | 6b1418c9 | succeeded |
| sg-lr grid | 6b141bf2 | succeeded |
| 1-update follow-up | 6b1575dd | succeeded |

Jobs are under the `GauravKarakoti` account. Earlier attempts that failed on setup
bugs produced no results; they are recorded in the agent trace linked below.
Per-run logs are in `runs/*/*/run.log`.
Total spend by the agent's own accounting: about $0.02 of the $5.00 grant (CPU jobs only).

**Trackio dashboard:** the org Space `Neurips-2026-MLIntern-Repro/sgprop-mnist-bandit-table4-trackio`
was **not serving** when last checked, so it is not part of the evidence. The metrics were
logged to a backup bucket
(`Neurips-2026-MLIntern-Repro/sgprop-mnist-bandit-table4-trackio-bucket`) and the CSVs in this
dataset are the record.

## Files

- `runs/backprop/<seed>/`, `runs/sg_same/<seed>/`, `runs/sg_same_lr*/<seed>/`,
  `runs/sg_same_1up/<seed>/` — `evaluations.csv` (per-checkpoint rows, all
  scopes), `config.json`, `run.log`.
- `summary.csv` (stated-settings comparison), `summary_grid.csv` (sg-lr grid),
  `summary_same1.csv` (1-update follow-up): means and SEMs over seeds. CSV
  `mse_*_mean` columns are already ×10⁻³.

## Agent and model used

- Agent: ML Intern (Hugging Face). Model: `zai-org/GLM-5.3-Flash`.
- Agent trace: https://huggingface.co/datasets/GauravKarakoti/hf-chat-traces/blob/main/9770e95e.jsonl

**Human involvement: low.** I chose the paper, set the $5.00 compute budget and approved
the runs, including the 1-update follow-up. ML Intern read the paper and the author's code,
wrote the driver, ran the jobs and wrote the results. I did not edit the experiment code.
The submission Space's app and README were drafted with Claude (Anthropic) and reviewed by me.

## Cite

https://arxiv.org/abs/2605.27946

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a></div>