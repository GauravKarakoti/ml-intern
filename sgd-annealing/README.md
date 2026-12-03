# Reproduction: "Learning Rate Decay Can Exponentially Accelerate SGD for Global Optimization of Nonconvex Functions" (arXiv:2611.12769), Figure 3

**Verdict: claim VERIFIED (Soft Rastrigin, primary).** Fixed-step SGD's median iteration count grows exponentially in d (fit e^{0.220 d}; paper: e^{0.23 d}) and at d = 35 is ~1500x the annealed median (2.07e6 vs 1376.5 updates; paper: ~3e6 vs ~1.5e3). Arithmetically annealed SGD grows polynomially (fit d^{1.63}; paper: d^{1.6}). The same exponential-vs-polynomial pattern holds for the separable double-well (fixed e^{0.402 d} over uncensored d <= 25, annealed d^{2.63}; paper: e^{0.34 d} vs d^{2.4}).

Both falsification criteria fail to trigger: fixed-step SGD is 137x-1502x above annealed at d = 20-35 (nowhere near "within about 10x"), and annealed growth over d = 1-35 is a low-degree power law.

Reproduced from the paper text only (no official code). Implements Appendix E exactly for Soft Rastrigin (A = 1) and the separable double-well: SGD x_{k+1} = x_k - eta_k grad f(x_k) + eta_k Z_k, Z_k ~ N(0, I_d); init c_f * 1_d + 0.05 xi (c_f = 0.9510504 Rastrigin, 0.9601496 double-well); stopping ||x - x*||_inf < 0.3 (Rastrigin) / 0.5 (double-well) checked after every update; arithmetic annealing over M = max(3d, 15) levels x Np updates with the paper's per-function eta0/eta_end formulas and extra holds; fixed-step SGD at the terminal rate eta_end. d in {1,5,10,15,20,25,30,35}, 10 seeds per block (seeds 1000-1009), all ten stopping times preserved in `results.json`.

## Median (IQR) number of updates — Soft Rastrigin (A = 1)

| d | Fixed SGD | Annealed SGD | Ratio |
|---|---|---|---|
| 1 | 996 (671-1701) | 5 (4-6) | 199x |
| 5 | 4281 (2748-4886) | 56 (35-72) | 76x |
| 10 | 8243 (6629-11266) | 226.5 (176-252) | 36x |
| 15 | 32162 (29869-49868) | 459.5 (397-522) | 70x |
| 20 | 98628 (83389-111854) | 722.5 (635-751) | 137x |
| 25 | 237783 (182947-278828) | 997.5 (947-1039) | 238x |
| 30 | 815694 (692755-870720) | 1136.5 (1058-1192) | 718x |
| 35 | 2066879 (1676281-2244224) | 1376.5 (1312-1416) | 1502x |

Paper (read off the log-scale figure, approximate): fixed ~3e6 and annealed ~1.5e3 at d = 35; fits e^{0.23 d} and d^{1.6}. This run: fits ln(median) = 6.961 + 0.2199 d (fixed) and median = 4.91 * d^{1.628} (annealed); predict_d35 2.32e6 and 1600.

## Separable double-well

| d | Fixed SGD | Annealed SGD |
|---|---|---|
| 1 | 7939 | 170 |
| 5 | 405202 | 15162.5 |
| 10 | 3784744 | 128181 |
| 15 | 13318444 | 231063 |
| 20 | 72190476 | 780361 |
| 25 | 265604446 (246604326-327139758) | 874174.5 |
| 30 | >=1e8 (10/10 censored) | 1218495 |
| 35 | >=1e8 (10/10 censored) | 1950858 |

The d = 25 fixed block was re-run in a follow-up at the paper's own cap (1e9 updates): all ten seeds converged uncensored, median 265,604,446 (IQR 246.6M-327.1M), ~304x the annealed d = 25 median (details in `dw25_fixed_cap1e9.json`). Fixed fit over uncensored d <= 25: e^{0.402 d} (steeper than the paper's descriptive e^{0.34 d} line, same exponential character; the fit extrapolates to ~3e10 at d = 35, consistent with the paper needing a 5e10 cap there). Annealed fit over all d: d^{2.63} (paper: d^{2.4}; both low-degree power laws). At d = 35 fixed >= 1e8 vs annealed 1.95e6, ratio >= 51x. The pattern is confirmed; exact fixed medians at d >= 30 are not measured (cap deviation below).

## Deviations from the paper (all noted in results.json)

1. **Fixed-run caps lowered to bound CPU wall-clock**: 2e8 for Rastrigin (paper 1e9) and 1e8 for double-well (paper 1e9, and 2e10 / 5e10 at d = 30 / 35). A lower cap can only truncate the extreme tail; no Rastrigin block and no double-well block with d <= 20 hit its cap, so all reported medians/IQRs there are true stopping times. Double-well fixed d = 25 was subsequently re-run at the paper's 1e9 cap (uncensored, see above); d = 30-35 remain censored lower bounds.
2. The Appendix E "additional updates at the last annealing level with eta_j >= 0.065 (Rastrigin) / >= 0.15 (double-well)" are implemented as an extended hold at that level during the sweep; appending them after the sweep instead would only affect runs that have not converged by then.
3. Natural log in eta0 = 0.18 / (1 + 0.08 log d) for the double-well (base unspecified in the paper; log10 would give slightly higher eta0 and possibly faster annealed double-well convergence).
4. Double-well x* computed numerically (per-coordinate global minimizer of phi(y) = (y^2-1)^2 + 0.3y at y = -1.035578714); the init constant c_f = 0.9601496 matches the local minimum near +0.9601, confirming the reading.

## Compute and artifacts

- Main run: one cpu-basic job (~$0.01, 73.5 min) plus a smoke run: [job 6b114db3ee94d665b6fe6dda](https://huggingface.co/jobs/GauravKarakoti/6b114db3ee94d665b6fe6dda) (full logs, all 32 BLOCK lines). The job exited 1 on its final self-upload step (`__file__` undefined under stdin execution) after results.json was committed; the script was pushed separately.
- Follow-up: cpu-upgrade job (17 min, ~$0.01): [job 6b116570cffacbec9ab48a6d](https://huggingface.co/jobs/GauravKarakoti/6b116570cffacbec9ab48a6d) — fixed-step double-well d = 25 at the paper's 1e9 cap, 10 seeds as parallel fork processes (identical RNG stream per seed as the main run).
- `results.json` — all ten stopping times per block, schedules, fits, censoring flags. `dw25_fixed_cap1e9.json` — the uncensored d = 25 follow-up block and updated fit.
- `repro_fig3.py`, `repro_fig3_dw25.py` — the experiment scripts (numpy 2.5.5 + numba 0.68.1).

## Citation

Reproduces Figure 3 (bottom row, p. 9) and Appendix E (p. 43-44) of "Learning Rate Decay Can Exponentially Accelerate SGD for Global Optimization of Nonconvex Functions", arXiv:2611.12769.

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Rerun%20the%20fixed-step%20separable%20double-well%20blocks%20of%20the%20fig3%20reproduction%20at%20the%20paper%27s%20caps%20%281e9%20%2F%202e10%20%2F%205e10%29%20to%20measure%20the%20true%20medians%20at%20d%3D25-35" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Rerun double-well at paper caps ›</a><a href="https://hf.co/chat?mode=ml-intern&prompt=Extend%20this%20reproduction%20to%20the%20paper%27s%20Table%201%20high-dimensional%20annealed%20experiments%20%28d%3D100%2C%20200%2C%20300%2C%20400%29" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Extend to Table 1 ›</a></div>
