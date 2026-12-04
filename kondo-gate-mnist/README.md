# Reproduction: "Does This Gradient Spark Joy?" — MNIST Kondo gate claim (Fig. 1)

**Verdict: VERIFIED** — the claim's ordering and both falsification criteria hold in a full-scale rerun, with absolute errors shifted ~0.5–0.9 pp above the paper's read-off values for DG and DG-K (details below).

- Paper: [arXiv:2603.20526](https://arxiv.org/abs/2603.20526) ("Does This Gradient Spark Joy?", NeurIPS 2026), Fig. 1 / §3
- DG formulation from: [arXiv:2603.14608](https://arxiv.org/abs/2603.14608) (Delightful Policy Gradient, Alg. 1, η = 1)
- Training code: [train.py](train.py) · analysis: [analyze.py](analyze.py) · raw curves: [curves.json](curves.json) · finals: [summary.json](summary.json) · figure: [figure1_repro.png](figure1_repro.png)
- Training job: [ml-intern-kondo-mnist-fig1-full](https://huggingface.co/jobs/GauravKarakoti/6b107c7a219d723235d4d230) (a10g-small, 4.5 min) · analysis job: [ml-intern-kondo-analysis](https://huggingface.co/jobs/GauravKarakoti/6b107dbb2568543f63ddba90)
- Metrics dashboard: [kondo-gate-mnist-repro-trackio](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/kondo-gate-mnist-repro-trackio) (metrics landed in the backing bucket; visible once the Space runs)

## Claim vs. reproduction (test classification error at 1M forward passes, 30 seeds)

| Method | Paper (Fig. 1, read off log plot) | This reproduction (mean ± SE) | Backward terms: paper | here |
|---|---|---|---|---|
| PG | ~3.8% | **3.93% ± 0.33%** | 1M | 1M |
| DG-K (ρ = 0.03) | ~2.4% | **3.03% ± 0.05%** | ~30k | 30k |
| full DG | ~1.8% | **2.66% ± 0.03%** | 1M | 1M |

**Falsification criteria, checked:**

1. *DG-K ends with lower error than PG:* yes — 3.03% vs 3.93%, difference −0.90 pp, z = −2.71 (SE 0.33 pp, 30 seeds each; unpaired). Clear at conventional significance but not by a wide margin; the paper's gap (2.4 vs 3.8) is larger than ours.
2. *DG-K final error ≤ ~2× DG:* yes — ratio **1.14** (3.03 vs 2.66). Note DG-K never quite reaches DG's final error within its 1M forward budget (crossing search returned no hit), so "nearly matches DG" holds only approximately here.

**Efficiency structure reproduces:** at 5% error DG-K needs 230k forward passes / **6.9k** backward terms (DG: 170k fwd / 170k bwd; PG ends at 3.93% after 1M/1M). At PG's final error (3.93%), DG-K has spent **12.6k** backward terms vs DG's 300k and PG's 1M — a ~24–80× backward-pass saving. The paper's "two orders of magnitude" reads as ~100×; we measure ~24–80× depending on the reference point, same direction, slightly less dramatic.

**Learning-rate fairness:** paper says all three methods share the lr = 10⁻³ optimum. Verified at reduced scale (10 seeds): 1e-3 beats both 3e-4 and 3e-3 for all three methods, so the main comparison is not an lr-tuning artifact.

## Setup (follows paper App. A.1)

MNIST contextual bandit, labels never shown: MLP 784→100→100→10, ReLU, softmax; REINFORCE with reward r = 1{a=y}, baseline b = Σₐ π(a)², advantage U = r − b; surprisal ℓ = −log π(a); delight χ = U·ℓ. DG weights each gradient term by σ(χ/η), η = 1 (detached scalars, gradients only through log π). DG-K keeps the top ⌈ρB⌉ = 3 of 100 samples per batch by χ and computes only their plain PG terms. Adam lr 10⁻³, batch 100 drawn with replacement, 10,000 steps = 1M forward passes, eval every 100 steps on the full 10k test set. MNIST via `ylecun/mnist`, inputs scaled to [0,1].

## Deviations (all noted, none method-changing)

1. **Seeds vectorized**: the 30 seeds run as one batched model (params `[S, ...]`); per-seed inits and batch samplings are independent, and `torch.optim.Adam` updates elementwise, which equals 30 independent Adams. Statistically equivalent to 30 separate runs; measured, not assumed (smoke test on the same GPU flavor).
2. **Loss = mean over batch** where the paper's pseudocode sums; under Adam this is nearly a no-op (Adam is approximately scale-invariant to loss scaling).
3. **Input scaling /255 and torch-default uniform init** — not specified in the paper; identical across methods so comparisons are internally fair.
4. **Backward-pass counts are algorithmic gradient terms**, exactly as the paper counts ("Our experiments count selected gradient terms and do not measure wall-clock time"); the implementation computes one vectorized backward per step, so elapsed time does not reflect the saving.
5. **Baseline**: b = Σₐ π(a)² as stated in 2603.20526 App. A.1. The original DG paper's text can be read as b = π(y*) instead; we follow the paper under reproduction. Both give U(y*) = 1 − b, U(a≠y*) = −b with different b.
6. Figure 1 reports **train** (bandit) error; we compare on **test** classification error (the paper's Fig. 13 shows the same pattern on test error). We log both; our cumulative train error (PG 9.3% / DG-K 8.4% / DG 4.7%) uses a different definition (cumulative from step 0) than the paper's smoothed curve, so it is not directly comparable to the read-off values.

## What could explain the ~0.6–0.9 pp shift in DG / DG-K

Paper values were read off a log-scale plot (approximate), and small implementation degrees of freedom (input scaling, init, exact baseline, batch-sampling RNG) plausibly move the DG-family endpoints at the 0.5–1 pp level while preserving the ordering. The claim's *structural* content — gating keeps most of DG's benefit per forward pass while spending 3% of the backward passes, and beats plain PG — is reproduced.

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Sweep%20the%20Kondo%20gate%20rate%20rho%20from%200.01%20to%201.0%20on%20this%20MNIST%20repro" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Sweep the gate rate ρ ›</a><a href="https://hf.co/chat?mode=ml-intern&prompt=Test%20the%20other%20baselines%20(zero%2C%20constant%2C%20oracle)%20on%20this%20Kondo%20gate%20repro" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Try other baselines ›</a></div>
