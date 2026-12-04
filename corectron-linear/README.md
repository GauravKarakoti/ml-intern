---
tags:
  - ml-intern
  - paper-reproduction
  - corectron
  - contextual-recommendation
---

# Reproduction: Figure 1 (left, Linear) of arXiv:2603.20826v2

Re-implementation (written from the paper) and rerun of the Linear-contextual experiment from
**"Simple Projection-Free Algorithm for Contextual Recommendation with Logarithmic Regret and
Robustness"** (Sakaue, NeurIPS 2026), Appendix H.1.1 + Algorithm 1.

**Paper:** https://arxiv.org/abs/2603.20826

## Verdict: **VERIFIED** ✅

The claim — CoRectron-L's best final cumulative regret (6.351) is less than half of the best ONS
(15.34) and best OGD (15.40), 10 seeds, 7-point coefficient sweep — reproduces almost exactly.
The falsification criteria (ratio > ~0.6, or overlapping 95% CIs with ONS) are not met.

| Method | best c | Paper (Fig. 1) | This repro (mean ± 95% CI) |
|---|---|---|---|
| CoRectron-L | 10⁻³ | 6.351 | **6.333 ± 0.305** |
| ONS | 10⁻¹ | 15.34 | **15.344 ± 0.191** |
| OGD | 1 | 15.40 | **15.413 ± 0.207** |

- CoRectron/ONS ratio = **0.413** (falsification threshold ~0.6); CoRectron/OGD ratio = **0.411**.
- CIs: CoRectron [6.03, 6.64] vs ONS [15.15, 15.54] — no overlap.
- Best coefficients match the paper exactly (10⁻³ / 10⁻¹ / 1).
- Qualitative features match: ONS blows up to 391.7 at c=10⁻³ (paper: 392), OGD to 885.2 (paper: 881);
  ONS at its best ε performs **0 non-trivial Mahalanobis projections** (paper reports the same,
  cf. Remark 1, p. 21); all methods converge to ~15.4 at large c.

## Setup (paper App. H.1.1, Eqs. 71–79, hyperparameters p. 21)

- Contextual m-out-of-n: n = p = 10, m = 5 (252 actions of 10-choose-5, scaled by 1/√10, diameter B = 1).
- T = 10,000 rounds; contexts z_t ~ N(0, I₁₀) clipped to the unit ball; utility u_t = U* z_t with
  U* ~ N(0, I₁₀ₓ₁₀), ‖U*‖_F = 1, drawn once per seed.
- Optimal-action feedback (top-5 of u_t), no reward noise; regret R_T = Σₜ ⟨u_t, x_t − x̂_t⟩.
- 10 seeds (0–9); within a seed all (method, coefficient) pairs replay the identical round sequence.
- Coefficient grid c ∈ {10⁻³, 10⁻², 10⁻¹, 1, 10, 10², 10³}:
  CoRectron-L λ = 100c; ONS ε = 100c (η_sur = 1/10, step γ⁻¹ = 2); OGD step = 0.02/c.
  210 runs total; 95% CIs are Student-t, df = 9.

## Deviations from the paper (all judged immaterial)

1. **Tie-breaking** when scores are all tied (only reachable at round 1, where w = 0): implemented
   as "lowest indices win" via a stable argsort. The paper does not specify it; it can affect at
   most one round in 10,000.
2. **Seed → RNG mapping** unspecified in the paper; seeds 0–9 with `np.random.default_rng`, U* drawn
   first, then contexts sequentially.
3. **ONS projection solver**: exact eigendecomposition + bisection on the KKT multiplier (unit-tested:
   ‖w‖ error ≤ 4.4e-16, KKT residual ≤ 1.5e-10), rather than the author repo's FastProj.
4. **Hardware**: 2 vCPU (cpu-basic) vs. the paper's MacBook Air M4; regret results are exact
   arithmetic on shared RNG streams and do not depend on hardware.
5. **Use of the authors' public code.** The task brief said no official code was found. ML Intern then found
   `ssakaue/projection-free-cr-public` and, **before writing its own implementation**, read the author's learner
   modules and sweep script to settle three ambiguities: ONS updates A before the Newton step, ONS step
   γ⁻¹ = 2 with η_sur = 1/10, and a constant OGD step in the linear setting. The ONS step and surrogate settings are
   also in the paper's hyperparameter list (p. 21), so the repo confirmed them rather than supplied them. No code was
   copied: all experiment code was written afterwards from the paper. The two baselines are therefore not fully
   independent of the authors' code, and the one detail with real leverage, the ONS update ordering, is tested in
   the ablation below.

## Ablation: ONS update ordering (robustness note)

One detail of the ONS baseline was cross-checked from the author repo: A is augmented with
(g̃ g̃ᵀ) **before** the Newton step, matching paper Eq. 79, which uses A_t for both the Newton step
and the projection metric. To test whether that borrowed detail matters, the sweep was rerun with
the augmentation applied **after** the step (`ons_late`: Newton step and Mahalanobis projection both
use A_{t−1}), same environment, seeds and grid (140 runs, `ablation_run.log`):

| ONS ordering | best c | best mean final regret ± 95% CI |
|---|---|---|
| A updated before step (paper Eq. 79) | 10⁻¹ | 15.344 ± 0.191 |
| A updated after step (`ons_late`) | 10⁻¹ | 15.322 ± 0.178 |

The difference (0.02) is far inside the CIs; the best coefficient is unchanged, and the
CoRectron/ONS ratio moves 0.413 → 0.413. Both orderings blow up similarly at small c
(391.7 vs 396.3 at c = 10⁻³). **Conclusion: the update-ordering detail is immaterial — the
Figure 1 comparison is robust to it.** Regression check: the refactored paper-ordering path
reproduces the original per-seed regrets bit-for-bit.

## Files

- `reproduce_fig1_linear.py` — the full implementation, written from the paper (environment + 3 learners + sweep driver; see deviation 5).
- `sweep_results.csv` — mean final regret, 95% CI, std, seeds, projection events, seconds per (method, c).
- `summary.json` — same, plus per-seed regrets and the verdict block.
- `logs/full_run.log` — console log of the 210-run sweep (207 s wall clock on 2 cores).
- `logs/ablation_run.log` — console log of the 140-run ONS update-ordering ablation
  (`ons_late` variant), alongside `ablation_results.csv`.
- Logs are scrubbed of local execution paths (sandbox working directories replaced with
  relative paths); all numbers are unmodified.

## Reproduce

```bash
pip install numpy scipy
python reproduce_fig1_linear.py --out results --workers 2
# ONS update-order ablation only:
python reproduce_fig1_linear.py --out results_abl --workers 2 --methods ons,ons_late
```

Runtime: ~3.5 min on 2 vCPU (dominated by ONS at small c, which projects nearly every round).

## Environment

Python with `numpy` and `scipy` (see "Reproduce"). All runs were on `cpu-basic` sandboxes (2 vCPU); no GPU and no dataset
are involved.

## Every run

- Smoke test (1 seed): passed on the first run; its numbers already landed near the paper's.
- Main sweep: 210 runs (3 methods x 7 coefficients x 10 seeds), 207 s on 2 cores. Log: `logs/full_run.log`.
- Ablation smoke test: passed, and the refactored paper-ordering path reproduced the original per-seed regrets bit for bit.
- Ablation sweep: 140 runs (`ons` and `ons_late`), 861 s. Log: `logs/ablation_run.log`.
- No failed runs were reported. Total compute: about $0.07 of the $1.00 grant.

## Agent and model used

ML Intern: zai-org/GLM-5.3-Flash model
Agent trace: https://huggingface.co/datasets/GauravKarakoti/hf-chat-traces/blob/main/514d7e2d.jsonl

**Human involvement: low.** I chose the paper, set the $1.00 compute budget, chose "paper plus cross-check" when ML
Intern found the authors' repo, and asked for the ONS update-order ablation. ML Intern did the rest on its own: it read
the paper, wrote the implementation, ran the sweeps and wrote the results. I did not edit the experiment code. The
wording in deviation 5 and in this section was drafted with Claude (Anthropic) and reviewed by me.

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Rerun%20the%20Figure%201%20linear%20reproduction%20with%20different%20seeds%20and%20compare%20with%20the%20paper" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Rerun with new seeds ›</a></div>