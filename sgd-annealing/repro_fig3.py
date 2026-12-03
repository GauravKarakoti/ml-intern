#!/usr/bin/env python
"""
Reproduction of Figure 3 (bottom row) of arXiv:2611.12769v1
"Learning Rate Decay Can Exponentially Accelerate SGD for Global Optimization
of Nonconvex Functions" (NeurIPS 2026).

Claim under test (Figure 3, bottom/middle panel, p.9 + Appendix E p.43-44):
On Soft Rastrigin (A = 1), started near the spurious minimum, the median number
of SGD updates to reach ||x - x*||_inf < 0.3 grows ~ e^{0.23 d} for fixed-step
SGD (~3e6 at d = 35) but ~ d^{1.6} for arithmetically annealed SGD (~1.5e3 at
d = 35). Same exponential-vs-polynomial pattern for the separable double-well
(e^{0.34 d} vs d^{2.4}).

Algorithm (Appendix E, exact):
  x_{k+1} = x_k - eta_k * grad f(x_k) + eta_k * Z_k,  Z_k ~ N(0, I_d)
  init    = c_f * 1_d + 0.05 * xi,  xi ~ N(0, I_d)
  stop after an update when ||x - x*||_inf < delta; record the update count.

Functions:
  0: Soft Rastrigin (A=1): f(x) = d + sum_i [x_i^2 - cos(2*pi*x_i)]
     x* = 0, delta = 0.3, c_f = 0.9510504
  1: Separable double-well: f(x) = sum_i [(x_i^2 - 1)^2 + 0.3 x_i]
     x* = per-coordinate global minimizer of phi(y)=(y^2-1)^2+0.3y,
     delta = 0.5, c_f = 0.9601496

Annealed schedules (arithmetic over M = max(3d, 15) constant-rate levels,
Np updates per level):
  Rastrigin:  eta0 = 0.10, eta_end = 0.064/[1+(d-1)/200], Np = 20
              extra max(2000, 1000 d) updates at the last level with eta>=0.065,
              then 20*ceil(max(1000, 50d)/20) extra updates at eta_end.
  Double-well: eta0 = 0.18/(1+0.08 log d), eta_end = 0.145/[1+(d-1)/40], Np = 1e5
              extra max(50000, 5000 d) updates at the last level with eta>=0.15
              (skipped if no level qualifies), then 2e6 extra updates at eta_end.

Fixed-step SGD: keeps eta_end throughout; cap as in the paper (deviations noted
in the JSON output: this script caps fixed runs lower than the paper's 1e9 /
2e10 / 5e10 to bound wall-clock; a censored run only truncates the extreme
tail, and is flagged).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from numba import njit

TWO_PI = 2.0 * math.pi
FNAME = {0: "soft_rastrigin_A1", 1: "separable_double_well"}
METHOD = {"fixed": 0, "annealed": 1}

# fixed-run update caps (paper: Rastrigin 1e9; double-well 1e9, and 2e10/5e10
# at d=30/35). Lower caps here only truncate the extreme tail; flagged in JSON.
FIXED_CAP = {0: 200_000_000, 1: 100_000_000}


@njit
def _run_seed(ftype, d, phase_eta, phase_n, delta, cf, xstar, seed):
    """One SGD run. Returns the number of updates until stopping, or
    -t (negative) if the run was censored at the end of the phase list."""
    np.random.seed(seed)
    x = cf + 0.05 * np.random.randn(d)
    t = 0
    P = phase_eta.shape[0]
    for p in range(P):
        eta = phase_eta[p]
        n = phase_n[p]
        for _ in range(n):
            t += 1
            z = np.random.randn(d)
            ok = True
            for i in range(d):
                if ftype == 0:
                    g = 2.0 * x[i] + TWO_PI * np.sin(TWO_PI * x[i])
                else:
                    xi = x[i]
                    g = 4.0 * xi * (xi * xi - 1.0) + 0.3
                x[i] += -eta * g + eta * z[i]
                if abs(x[i] - xstar) >= delta:
                    ok = False
            if ok:
                return t
    return -t


def dw_xstar():
    """Per-coordinate global minimizer of phi(y) = (y^2-1)^2 + 0.3 y."""
    roots = np.roots([4.0, 0.0, -4.0, 0.3])
    real = sorted(r.real for r in roots if abs(r.imag) < 1e-9)
    best, best_f = None, float("inf")
    for r in real:
        f = (r * r - 1.0) ** 2 + 0.3 * r
        if f < best_f:
            best, best_f = r, f
    return best


def build_phases(ftype, d):
    """Returns (phase_eta array, phase_n array, info dict)."""
    info = {}
    if ftype == 0:  # Soft Rastrigin
        M = max(3 * d, 15)
        eta0, eta_end, Np = 0.10, 0.064 / (1.0 + (d - 1) / 200.0), 20
        etas = np.linspace(eta0, eta_end, M)
        extra_hold = max(2000, 1000 * d)
        js = [j for j in range(M) if etas[j] >= 0.065]
        jstar = max(js)  # exists: eta0 = 0.10 > 0.065
        extra_term = 20 * math.ceil(max(1000, 50 * d) / 20)
        info.update(eta0=eta0, eta_end=eta_end, M=M, Np=Np,
                    extra_hold=extra_hold, jstar=jstar, extra_term=extra_term)
    else:  # Separable double-well
        M = max(3 * d, 15)
        eta0 = 0.18 / (1.0 + 0.08 * math.log(d))
        eta_end = 0.145 / (1.0 + (d - 1) / 40.0)
        Np = 100_000
        etas = np.linspace(eta0, eta_end, M)
        extra_hold = max(50000, 5000 * d)
        js = [j for j in range(M) if etas[j] >= 0.15]
        jstar = max(js) if js else -1  # none for d >= ~15 (natural log)
        extra_term = 2_000_000
        info.update(eta0=eta0, eta_end=eta_end, M=M, Np=Np,
                    extra_hold=extra_hold, jstar=jstar, extra_term=extra_term)
    eta_list, n_list = [], []
    for j in range(M):
        eta_list.append(float(etas[j]))
        n_list.append(int(Np + (extra_hold if j == jstar else 0)))
    eta_list.append(float(eta_end))
    n_list.append(int(extra_term))
    return np.array(eta_list), np.array(n_list, dtype=np.int64), info


def run_block(ftype, method, d, nseeds, seed0, cap=None):
    delta = 0.3 if ftype == 0 else 0.5
    cf = 0.9510504 if ftype == 0 else 0.9601496
    xstar = 0.0 if ftype == 0 else float(dw_xstar())
    total_budget = None
    if method == "fixed":
        phase_eta = np.array([0.064 / (1.0 + (d - 1) / 200.0)] if ftype == 0
                             else [0.145 / (1.0 + (d - 1) / 40.0)])
        cap = cap or FIXED_CAP[ftype]
        phase_n = np.array([cap], dtype=np.int64)
        total_budget = cap
        sched = {"eta": float(phase_eta[0]), "cap": cap,
                 "paper_cap": (1_000_000_000 if ftype == 0 else
                               (2_000_000_000 if d == 30 else
                                5_000_000_000 if d == 35 else 1_000_000_000))}
    else:
        phase_eta, phase_n, sched = build_phases(ftype, d)
        total_budget = int(phase_n.sum())
    times, t0 = [], time.time()
    for s in range(nseeds):
        t = _run_seed(ftype, d, phase_eta, phase_n, delta, cf, xstar,
                      seed0 + s)
        times.append(t)
    dt = time.time() - t0
    censored = [t < 0 for t in times]
    recorded = [abs(t) for t in times]
    med = float(np.median(recorded))
    blk = {
        "function": FNAME[ftype], "method": method, "d": d,
        "nseeds": nseeds, "stopping_times": recorded,
        "censored": censored, "n_censored": int(sum(censored)),
        "median": med,
        "q1": float(np.percentile(recorded, 25)),
        "q3": float(np.percentile(recorded, 75)),
        "schedule": sched, "max_updates_available": total_budget,
        "seconds": round(dt, 2),
    }
    print("BLOCK " + json.dumps(blk), flush=True)
    return blk


def fit_curves(blocks):
    out = {}
    for ftype in (0, 1):
        for method in ("fixed", "annealed"):
            pts = [(b["d"], b["median"]) for b in blocks
                   if b["function"] == FNAME[ftype] and b["method"] == method
                   and b["median"] < (FIXED_CAP[ftype] if method == "fixed"
                                      else float("inf"))
                   and not (method == "fixed" and b["n_censored"] >= 5)]
            pts.sort()
            if len(pts) >= 3:
                ds = np.array([p[0] for p in pts], dtype=float)
                ms = np.array([p[1] for p in pts], dtype=float)
                if method == "fixed":
                    A = np.vstack([np.ones_like(ds), ds]).T
                    coef, *_ = np.linalg.lstsq(A, np.log(ms), rcond=None)
                    fit = {"type": "exp", "a": float(coef[0]),
                           "b_per_d": float(coef[1]),
                           "predict_d35": float(math.exp(coef[0] + coef[1] * 35))}
                else:
                    A = np.vstack([np.ones_like(ds), np.log(ds)]).T
                    coef, *_ = np.linalg.lstsq(A, np.log(ms), rcond=None)
                    fit = {"type": "power", "a": float(coef[0]),
                           "exponent": float(coef[1]),
                           "predict_d35": float(math.exp(coef[0]) * 35 ** coef[1])}
                fit["points_used"] = [int(p[0]) for p in pts]
                out[f"{FNAME[ftype]}/{method}"] = fit
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: d in {1,5}, 3 seeds, no hub push")
    args = ap.parse_args()

    print(f"python {sys.version.split()[0]} numpy {np.__version__}", flush=True)
    import numba
    print(f"numba {numba.__version__}", flush=True)
    xstar_dw = dw_xstar()
    print(f"double-well x* per coordinate = {xstar_dw:.9f} "
          f"(phi = {(xstar_dw**2-1)**2 + 0.3*xstar_dw:.6f}); "
          f"local min near +0.9601496, global min at {xstar_dw:.6f}", flush=True)

    dims = [1, 5] if args.quick else [1, 5, 10, 15, 20, 25, 30, 35]
    nseeds = 3 if args.quick else 10
    seed0 = 1000
    cap_override = 1_000_000 if args.quick else None

    blocks = []
    # cheap annealed blocks first, then fixed in ascending d (so a hang only
    # risks the last, most expensive blocks)
    for ftype in (0, 1):
        for d in dims:
            blocks.append(run_block(ftype, "annealed", d, nseeds, seed0))
    for ftype in (0, 1):
        for d in dims:
            blocks.append(run_block(ftype, "fixed", d, nseeds, seed0,
                                    cap=cap_override))

    fits = fit_curves(blocks)
    print("FITS " + json.dumps(fits, indent=1), flush=True)

    # side-by-side with the paper's numbers
    paper = {
        "soft_rastrigin_A1": {"fixed": {"fit": "e^{0.23d}", "d35": 3e6},
                              "annealed": {"fit": "d^{1.6}", "d35": 1.5e3}},
        "separable_double_well": {"fixed": {"fit": "e^{0.34d}"},
                                  "annealed": {"fit": "d^{2.4}"}},
    }
    print("PAPER " + json.dumps(paper), flush=True)

    results = {
        "source": "arXiv:2611.12769v1 Figure 3 (bottom row) reproduction",
        "script": "repro_fig3.py",
        "seed0": seed0, "nseeds_per_block": nseeds,
        "dims": dims,
        "fixed_cap_note": ("fixed-run caps lowered vs paper (Rastrigin 2e8 vs "
                           "1e9; double-well 1e8 vs 1e9/2e10/5e10) to bound "
                           "wall-clock; censored runs are flagged and only "
                           "truncate the extreme tail"),
        "schedule_notes": [
            "extra-hold updates for the last level with eta_j>=0.065 (Rastrigin) "
            "or >=0.15 (double-well) are inserted at that level during the sweep; "
            "the alternative reading (appended after the sweep) only affects runs "
            "that fail to converge during the sweep",
            "natural log used in eta0 = 0.18/(1+0.08 log d) for the double-well",
        ],
        "blocks": blocks, "fits": fits,
    }
    payload = json.dumps(results, indent=1)
    with open("results.json", "w") as f:
        f.write(payload)
    print("WROTE results.json", flush=True)

    if not args.quick and os.environ.get("HF_TOKEN") and os.environ.get("HF_REPO"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj="results.json", path_in_repo="results.json",
                        repo_id=os.environ["HF_REPO"], repo_type="dataset")
        api.upload_file(path_or_fileobj=__file__, path_in_repo="repro_fig3.py",
                        repo_id=os.environ["HF_REPO"], repo_type="dataset")
        print(f"PUSHED results to {os.environ['HF_REPO']}", flush=True)


if __name__ == "__main__":
    main()
