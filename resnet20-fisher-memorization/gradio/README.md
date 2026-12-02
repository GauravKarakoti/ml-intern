---
title: Fisher Memorization Reproduction
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# Reproduction: Fisher information and the geometry of memorization (arXiv 2610.16161, Fig. 1A/1B)

NeurIPS 2026 ML Intern Reproductions hackathon submission.
Paper: https://arxiv.org/abs/2610.16161 · Weights, sweep and code: https://huggingface.co/GauravKarakoti/resnet20-fisher-memorization

## Claim

Projecting the first conv layer of a ResNet-20 (trained on CIFAR-10 plus 500 memorized Gaussian images) onto its
top k ≈ 45 Fisher eigenvectors keeps CIFAR-10 train/test accuracy at about 94%/78% (vs. 100%/83% unprojected) while
accuracy on the Gaussian images is only about 23%. The same projection on the last layer gives no such separation.

## Verdict: verified (4 seeds), with a note on the "~5 points" window

All four models reached the paper's precondition: 100% train accuracy including the Gaussians, and unprojected test
accuracy of 84.22–84.98% (mean 84.54%; paper: 83%).

| At k = 45, conv1 (mean ± std, n = 4) | CIFAR train | CIFAR test | Gaussians |
| --- | --- | --- | --- |
| This reproduction | 94.1 ± 0.8% | 78.4 ± 0.9% | 18.3 ± 2.2% |
| Paper (read off Fig. 1A) | ~94% | ~78% | ~23% |

Full conv1 sweep (mean ± std over 4 seeds; accuracy %):

| k | train | test | Gaussians |
| --- | --- | --- | --- |
| 1 | 48.8 ± 3.8 | 47.1 ± 3.7 | 9.4 ± 1.7 |
| 5 | 58.0 ± 6.4 | 54.3 ± 5.6 | 10.4 ± 1.6 |
| 10 | 66.9 ± 1.3 | 62.0 ± 1.2 | 10.7 ± 2.4 |
| 20 | 67.6 ± 6.6 | 61.8 ± 5.6 | 10.4 ± 1.5 |
| 30 | 82.3 ± 2.2 | 72.0 ± 1.5 | 10.8 ± 2.1 |
| 45 | 94.1 ± 0.8 | 78.4 ± 0.9 | 18.3 ± 2.2 |
| 60 | 97.7 ± 1.9 | 80.8 ± 1.6 | 50.0 ± 23.0 |
| 75 | 99.9 ± 0.1 | 83.2 ± 0.5 | 74.7 ± 12.5 |
| 100 | 100.0 ± 0.0 | 83.6 ± 0.5 | 95.4 ± 3.4 |
| 432 (all) | 100.0 ± 0.0 | 83.9 ± 0.5 | 100.0 ± 0.1 |

- **Last layer (Fig. 1B): no separation**, as claimed. At k = 20 test accuracy is already 80.5 ± 2.2% while the
  Gaussians are at 97.6 ± 1.4%, and by k = 30 everything is at full accuracy.
- **The separation is real and clean.** At k = 30, test accuracy is 72.0% while the Gaussians sit at 10.8%, which is
  chance level.
- **The "~5 points" window, checked per seed.** The claim's falsification rule asks for some k where test accuracy is
  within ~5 points of the unprojected model while Gaussian accuracy is below ~40%. Checked on the per-seed rows
  (`results_seed0..3.csv`) over k = 30–75: **no seed meets both conditions at any k in that range (0/4 seeds × 5 k
  values), and which condition binds depends on the seed.** At k = 45 every seed passes the Gaussian condition
  (16.0–21.0% < 40%) but every seed misses the test margin (drops 5.56–6.98 pts, mean 6.1; the original README range
  "5.6–6.6" understated seed 1's 6.98). At k = 60 seeds 1–3 pass the test margin (drops 2.5–3.5 pts) but fail the
  Gaussian condition (47.8/54.4/76.8%), while seed 0 passes the Gaussian condition (21.0%) but misses the test margin
  by 0.95 pts (drop 5.95). At k = 75 and k = 30 the failures are unambiguous (Gaussians 60–90%, or test 11–15 pts
  below unprojected). So the trade-off curve passes within ~1 point of the rule's corner without entering it; the
  paper's own plot sits at the same corner (83 → 78).
- **The exact k where memorization returns is not stable.** The transition is sharp, but where it falls differs by
  seed (at k = 60 the per-seed Gaussian accuracy ranges from about 17% to 100%; seeds 1–3 re-memorize earlier than
  the original seed 0).

## Setup (as close to the paper as possible)

ResNet-20 (CIFAR variant, 269,722 params; conv1 = 432 weights, final linear = 650 incl. bias), 200 epochs, SGD,
lr 0.1 (×0.1 at epochs 100 and 150), batch 128, momentum 0.9, weight decay 1e-4. 500 Gaussian images with mean and
variance matched to a random CIFAR-10 class and random labels. Exact dense per-layer Fisher (paper Eq. 1) over the
full 50.5k training set, summed over all 10 classes. Each projection zeroes the complement of the top-k
eigenvectors, then re-estimates BatchNorm statistics before evaluating train, test and Gaussian accuracy.
k grid: 1, 2, 5, 10, 20, 30, 45, 60, 75, 100, 200, 432 for conv1 and 1, 2, 5, 10, 20, 30, 32, 45, 60, 75, 100, 200,
650 for the last layer.

## Deviations from the paper

- **No data augmentation** (the paper does not specify any). With standard augmentation the model never memorized
  the Gaussians (12.8%, chance level), so the paper's "100% train accuracy" precondition failed.
- CIFAR-10 was loaded from the Hub dataset `uoft-cs/cifar10` instead of torchvision, for download speed.
- Four models: seed 0 is the original run (weights reused, Fisher and sweep recomputed on the extended grid) and seeds
  1–3 were trained fresh with the same recipe. The paper's appendix also averages n = 4 models.
- The paper's numbers are read off a plot, so they are approximate.
- The training script contains an extension loop (continue at the final lr if the Gaussians are not memorized).
  **Confirmed from the job log: it never triggered in any of the four runs.** Seeds 1–3 each reached ~100% train and
  Gaussian accuracy by about epoch 100–110 (e.g. seed 1 at epoch 110: train 100.00, gauss 100.0), so the loop's
  continuation condition was false at epoch 200 and it ran zero extension epochs; seed 0 was resumed from its
  checkpoint and did no further training.

## What ran (every attempt)

| Attempt | Job | Outcome |
| --- | --- | --- |
| 1 (with augmentation) | 6b0fd1a96c5d61fff19592fc | Trained, but Gaussians not memorized (12.8%); precondition check stopped the run before the Fisher stage |
| 2 (no augmentation) | 6b0fd57c6c5d61fff1959ded | Memorized (100% / 84.2% / 100%), then crashed in the stage handoff; checkpoint lost with the container |
| 3 (single-seed run) | 6b0fdc276c5d61fff195b187 | Full pipeline succeeded in about 38 min on an A10G (~$0.63). Exited with an error only at the final script/README upload (`__file__` undefined when run through stdin); science artifacts had already been pushed |
| 4 (4-seed study) | 6b1012b8219d723235d3ed08 | Completed with no failures in 2h18m on an A10G (~$2.30): seed 0 reused, seeds 1–3 trained fresh, extended k grid, mean ± std aggregated |

Compute: about $3.60 for attempts 1–3 and a validation sandbox, plus about $2.31 for the 4-seed study.
The `train_fisher.py` in the model repo was fixed after attempt 3 (`__file__` bug) and pushed by hand, so it differs
from the exact copy that ran in that attempt in that one respect.

## Files

- Code: `train_fisher.py` and the multi-seed driver `train_seeds.py` (model repo)
- Environment: `requirements-repro.txt` (this Space)
- Results: aggregated `results.csv` and `verdict.json`, per-seed `results_seed0..3.csv` and `verdict_seed0..3.json`, model
  weights and Fisher eigenvalue spectra for every seed (model repo)
- Logs: `logs/` — all four attempts plus the 4-seed job log (`four-seeds.log`) and the validation-sandbox output,
  scrubbed by `scrub_logs.py` (tokens and request IDs redacted)
- Agent trace: https://huggingface.co/datasets/GauravKarakoti/hf-chat-traces/blob/main/8b3bce0f.jsonl

## Agent and model used

ML Intern, running `zai-org/GLM-5.3-Flash`.

**Human involvement: low.** I chose the paper and the claim, picked the compute budgets and approved the runs, and asked
for the 4-seed rerun with a denser k grid. ML Intern did the rest on its own: it read the paper, wrote and debugged the
training, Fisher and projection scripts, ran the jobs on an A10G, and wrote the results. I did not edit the experiment
code.

**Packaging help:** this Space's `app.py`, README and the log-scrubbing script were drafted with Claude (Anthropic) and
then uploaded and checked by me.
