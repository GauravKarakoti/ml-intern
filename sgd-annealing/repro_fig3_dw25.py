#!/usr/bin/env python
"""Follow-up to the Figure 3 reproduction of arXiv:2611.12769.

Re-runs the ONE fixed-step separable double-well block that was censored in
the main run and is feasible at the paper's cap: d = 25 with cap 1e9 updates
(the paper's cap for d <= 25; d = 30/35 caps of 2e10/5e10 remain out of CPU
reach). 10 seeds (1000-1009), identical RNG stream per seed as the main run
(each seed is an independent forked process that calls the same numba kernel,
which seeds np.random per invocation).

Prints one JSON line per seed as it finishes, then a BLOCK summary, an updated
double-well fixed exponential fit over the uncensored d <= 25 points, writes
dw25_fixed_cap1e9.json and pushes it to the HF dataset repo.
"""
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np
from numba import njit

D = 25
CAP = int(os.environ.get("DW25_CAP", "1000000000"))
ETA_END = 0.145 / (1.0 + (D - 1) / 40.0)
DELTA = 0.5
CF = 0.9601496
SEEDS = list(range(1000, 1010))

# medians from the main run (results.json), uncensored, d <= 20
PREV_MEDIANS = {1: 7939.0, 5: 405201.5, 10: 3784744.0,
                15: 13318443.5, 20: 72190476.0}


@njit
def _run_seed(ftype, d, phase_eta, phase_n, delta, cf, xstar, seed):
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
                    g = 2.0 * x[i] + 6.283185307179586 * np.sin(
                        6.283185307179586 * x[i])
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
    roots = np.roots([4.0, 0.0, -4.0, 0.3])
    real = sorted(r.real for r in roots if abs(r.imag) < 1e-9)
    best, best_f = None, float("inf")
    for r in real:
        f = (r * r - 1.0) ** 2 + 0.3 * r
        if f < best_f:
            best, best_f = r, f
    return best


def _work(seed):
    phase_eta = np.array([ETA_END])
    phase_n = np.array([CAP], dtype=np.int64)
    t0 = time.time()
    t = _run_seed(1, D, phase_eta, phase_n, DELTA, CF, float(XSTAR), seed)
    rec = {"seed": seed, "stopping_time": abs(int(t)),
           "censored": t < 0, "seconds": round(time.time() - t0, 1)}
    print("SEED " + json.dumps(rec), flush=True)
    return rec


def main():
    print(f"python {sys.version.split()[0]} numpy {np.__version__}", flush=True)
    import numba
    print(f"numba {numba.__version__}", flush=True)
    print(f"d={D} fixed-step double-well, eta={ETA_END:.6f}, cap={CAP} "
          f"(paper cap for d<=25: 1e9), seeds={SEEDS[0]}..{SEEDS[-1]}", flush=True)
    nproc = min(10, os.cpu_count() or 4)
    print(f"parallel processes: {nproc}", flush=True)
    _work(999)  # trigger numba compilation in the parent before forking
    t0 = time.time()
    with Pool(nproc) as pool:
        recs = pool.map(_work, SEEDS)
    dt = time.time() - t0
    times = [r["stopping_time"] for r in recs]
    cens = [r["censored"] for r in recs]
    blk = {"function": "separable_double_well", "method": "fixed", "d": D,
           "nseeds": 10, "cap": CAP, "stopping_times": times,
           "censored": cens, "n_censored": int(sum(cens)),
           "median": float(np.median(times)),
           "q1": float(np.percentile(times, 25)),
           "q3": float(np.percentile(times, 75)),
           "seconds": round(dt, 1)}
    print("BLOCK " + json.dumps(blk), flush=True)

    # updated double-well fixed exponential fit over uncensored d <= 25
    pts = dict(PREV_MEDIANS)
    if not all(cens):
        pts[D] = blk["median"]
    ds = np.array(sorted(pts), dtype=float)
    ms = np.array([pts[int(k)] for k in ds], dtype=float)
    A = np.vstack([np.ones_like(ds), ds]).T
    coef, *_ = np.linalg.lstsq(A, np.log(ms), rcond=None)
    fit = {"type": "exp", "a": float(coef[0]), "b_per_d": float(coef[1]),
           "points_used": [int(k) for k in ds],
           "predict_d35": float(math.exp(coef[0] + coef[1] * 35))}
    print("FIT2 " + json.dumps(fit), flush=True)

    payload = {"source": "arXiv:2611.12769 Figure 3 reproduction follow-up",
               "note": ("fixed-step separable double-well d=25 re-run at the "
                        "paper's 1e9 cap; the main run (results.json) censored "
                        "all 10 seeds at its 1e8 wall-clock cap"),
               "block": blk, "seed_records": recs, "updated_fit": fit}
    with open("dw25_fixed_cap1e9.json", "w") as f:
        json.dump(payload, f, indent=1)
    print("WROTE dw25_fixed_cap1e9.json", flush=True)

    if os.environ.get("HF_TOKEN") and os.environ.get("HF_REPO"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj="dw25_fixed_cap1e9.json",
                        path_in_repo="dw25_fixed_cap1e9.json",
                        repo_id=os.environ["HF_REPO"], repo_type="dataset")
        print(f"PUSHED to {os.environ['HF_REPO']}", flush=True)


if __name__ == "__main__":
    import sys
    XSTAR = dw_xstar()
    main()
