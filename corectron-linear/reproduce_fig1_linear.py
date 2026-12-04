#!/usr/bin/env python3
"""Independent reproduction of Figure 1 (left/Linear panel) of
arXiv:2603.20826v2 -- "Simple Projection-Free Algorithm for Contextual
Recommendation with Logarithmic Regret and Robustness" (Sakaue, NeurIPS 2026).

Claim under test: Linear contextual 10-choose-5 setting (n = p = 10, m = 5,
T = 10,000, optimal-action feedback), 10 seeds, coefficient sweep
c in {1e-3, 1e-2, 1e-1, 1, 10, 100, 1000}:
    best final cumulative regret  CoRectron-L 6.351  vs  ONS 15.34, OGD 15.40.

Implementation from the paper only (App. H.1 Eqs. 71-79, p.21 hyperparameters,
Algorithm 1 p.5), with three cross-checks against the author's repo
(github.com/ssakaue/projection-free-cr-public @ e67063d):
  * ONS updates A_t before the Newton step (paper Eq. 79 uses A_t);
  * ONS step coefficient gamma_used = 1/ons_lr = 2 (gamma_ons = 1/2), eta_sur = 1/10;
  * OGD uses a constant step size in the linear setting.
Known deviation: tie-breaking among equal scores (only reachable at round 1,
where w = 0 gives all-tied scores) is implemented as "lowest indices win";
the paper does not specify it. Affects at most one round in 10,000.
Seeds are 0..9; the paper does not specify a seed->RNG mapping.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

N_ITEMS = 10          # n
M_SELECT = 5          # m
P_DIM = 10            # p
DIM = N_ITEMS * P_DIM  # d = np = 100
ACTION_SCALE = 1.0 / math.sqrt(N_ITEMS)
HORIZON = 10_000
SEEDS = list(range(10))
COEFFS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]

# Paper p.21 reference values
LAMBDA_BAR = 100.0        # lambda_bar = B^2 d = 100 -> CoRectron lambda = c * 100
EPS_BAR = 100.0           # eps_bar = d / (4 gamma^2) = 100 -> ONS epsilon = c * 100
ETA_OGD_BAR = 2.0 / math.sqrt(HORIZON)  # = 0.02 -> OGD step = 0.02 / c
ETA_SUR = 0.1             # ONS surrogate-loss scaling (p.21)
ONS_STEP = 2.0            # gamma_ons^{-1} = 2 (p.21)
RADIUS = 1.0              # projection radius (p.21)


# ----------------------------------------------------------------------------
# Environment (App. H.1.1, Eqs. 71-76)
# ----------------------------------------------------------------------------

def top_m(scores: np.ndarray, m: int) -> np.ndarray:
    """Binary vector with 1.0 at the m largest-score indices (ties: lowest index)."""
    idx = np.argsort(-scores, kind="stable")[:m]
    x = np.zeros(scores.shape[0], dtype=np.float64)
    x[idx] = 1.0
    return x


def generate_seed_data(seed: int, T: int) -> dict:
    """Draw U* once, then T rounds of (context z_t, user scores u_t, user action x_t)."""
    rng = np.random.default_rng(seed)
    u_mat = rng.normal(size=(N_ITEMS, P_DIM))
    u_mat = u_mat / np.linalg.norm(u_mat, ord="fro")  # ||U*||_F = 1
    contexts = np.empty((T, P_DIM))
    user_scores = np.empty((T, N_ITEMS))
    user_actions = np.empty((T, N_ITEMS))
    for t in range(T):
        z = rng.normal(size=P_DIM)
        nrm = np.linalg.norm(z)
        if nrm > 1.0:
            z = z / nrm  # clip to unit ball
        contexts[t] = z
        scores = u_mat @ z
        user_scores[t] = scores
        user_actions[t] = top_m(scores, M_SELECT)
    return {
        "seed": seed,
        "u_mat": u_mat,
        "contexts": contexts,
        "user_scores": user_scores,
        "user_actions": user_actions,
    }


def lifted(g_base: np.ndarray, z: np.ndarray) -> np.ndarray:
    """g_t = vec((x_hat - x) z^T) in R^{np} (App. H.1)."""
    return np.outer(g_base, z).reshape(-1)


# ----------------------------------------------------------------------------
# Learners (paper Algorithm 1 + App. H.1 Eqs. 77-79)
# ----------------------------------------------------------------------------

def run_corectron(data: dict, lam: float, T: int):
    """Algorithm 1. A_t = lam*I + sum g g^T; w_t = -A_{t-1}^{-1} zeta_{t-1}."""
    A_inv = np.eye(DIM) / lam
    w = np.zeros(DIM)
    zeta = np.zeros(DIM)
    contexts, user_actions = data["contexts"], data["user_actions"]
    regret = 0.0
    trace = []
    for t in range(T):
        scores = w.reshape(N_ITEMS, P_DIM) @ contexts[t]
        rec = top_m(scores, M_SELECT)
        x_user = user_actions[t]
        g_base = ACTION_SCALE * (rec - x_user)  # normalized base-action residual
        regret += float(np.dot(data["user_scores"][t], x_user - rec)) * ACTION_SCALE
        if (t + 1) % 2000 == 0:
            trace.append(regret)
        g = lifted(g_base, contexts[t])
        if not np.any(g):
            continue
        h = A_inv @ g
        mu = float(g @ h)
        nu = float(g @ w)
        denom = 1.0 + mu
        w = w - h * ((1.0 + nu) / denom)
        A_inv = A_inv - np.outer(h, h) / denom
        zeta = zeta + g
    return regret, trace


def ons_project(A: np.ndarray, y: np.ndarray, radius: float) -> np.ndarray:
    lam, Q = np.linalg.eigh(A)
    c = Q.T @ y
    r2 = radius * radius

    def f(mu: float) -> float:
        return float(np.sum((lam * c) ** 2 / (lam + mu) ** 2))

    lo, hi = 0.0, 1.0
    while f(hi) > r2:
        hi *= 2.0
        if not np.isfinite(hi):
            raise FloatingPointError("ONS projection bracket overflow")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if f(mid) > r2:
            lo = mid
        else:
            hi = mid
    w = Q @ (lam * c / (lam + hi))
    nrm = float(np.linalg.norm(w))
    if nrm > radius:
        w *= radius / nrm
    return w


def run_ons(data: dict, eps: float, T: int, update_before: bool = True):
    """App. H.1 Eqs. 78-79. A_t = eps*I + sum (eta_sur g)(eta_sur g)^T;
    y_{t+1} = w_t - ons_step * A_t^{-1} (eta_sur g); project Mahalanobis -> ball.

    update_before=True (paper Eq. 79 and author repo): A is augmented with
    grad grad^T BEFORE the Newton step, and the projection metric is A_t.
    update_before=False (ablation "ons_late"): the Newton step and the
    Mahalanobis projection both use A_{t-1}; the augmentation happens after.
    """
    A = eps * np.eye(DIM)
    w = np.zeros(DIM)
    contexts, user_actions = data["contexts"], data["user_actions"]
    regret = 0.0
    trace = []
    n_proj = 0
    for t in range(T):
        scores = w.reshape(N_ITEMS, P_DIM) @ contexts[t]
        rec = top_m(scores, M_SELECT)
        x_user = user_actions[t]
        g_base = ACTION_SCALE * (rec - x_user)
        regret += float(np.dot(data["user_scores"][t], x_user - rec)) * ACTION_SCALE
        if (t + 1) % 2000 == 0:
            trace.append(regret)
        g = lifted(g_base, contexts[t])
        grad = ETA_SUR * g
        if not np.any(grad):
            continue
        if update_before:
            A += np.outer(grad, grad)
        newton = np.linalg.solve(A, grad)
        y = w - ONS_STEP * newton
        if np.linalg.norm(y) > RADIUS:
            w = ons_project(A, y, RADIUS)
            n_proj += 1
        else:
            w = y
        if not update_before:
            A += np.outer(grad, grad)
    return regret, trace, n_proj


def run_ogd(data: dict, step: float, T: int):
    """App. H.1 Eq. 77. w_{t+1} = Pi_{||w||<=1}(w_t - step * g_t)."""
    w = np.zeros(DIM)
    contexts, user_actions = data["contexts"], data["user_actions"]
    regret = 0.0
    trace = []
    for t in range(T):
        scores = w.reshape(N_ITEMS, P_DIM) @ contexts[t]
        rec = top_m(scores, M_SELECT)
        x_user = user_actions[t]
        g_base = ACTION_SCALE * (rec - x_user)
        regret += float(np.dot(data["user_scores"][t], x_user - rec)) * ACTION_SCALE
        if (t + 1) % 2000 == 0:
            trace.append(regret)
        g = lifted(g_base, contexts[t])
        w = w - step * g
        nrm = float(np.linalg.norm(w))
        if nrm > RADIUS:
            w *= RADIUS / nrm
    return regret, trace


def run_job(task: dict):
    method, coeff, data = task["method"], task["coeff"], task["data"]
    t0 = time.perf_counter()
    if method == "corectron":
        regret, trace = run_corectron(data, coeff * LAMBDA_BAR, HORIZON)
        n_proj = 0
    elif method == "ons":
        regret, trace, n_proj = run_ons(data, coeff * EPS_BAR, HORIZON)
    elif method == "ons_late":
        regret, trace, n_proj = run_ons(data, coeff * EPS_BAR, HORIZON, update_before=False)
    elif method == "ogd":
        regret, trace = run_ogd(data, ETA_OGD_BAR / coeff, HORIZON)
        n_proj = 0
    else:
        raise ValueError(method)
    return {
        "method": method,
        "coeff": coeff,
        "seed": data["seed"],
        "final_regret": regret,
        "trace": trace,
        "n_proj": n_proj,
        "seconds": time.perf_counter() - t0,
    }


def ci95(vals: list) -> float:
    """95% Student-t CI half-width, df = n-1 (t_{0.975,9} = 2.2622 for n=10)."""
    n = len(vals)
    if n < 2:
        return float("nan")
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
              8: 2.365, 9: 2.306, 10: 2.262}[n]
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    return t_crit * sd / math.sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--coeffs", type=str, default="0.001,0.01,0.1,1,10,100,1000")
    ap.add_argument("--methods", type=str, default="corectron,ons,ogd")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=str, default="results")
    args = ap.parse_args()

    seeds = SEEDS[: args.seeds]
    coeffs = [float(x) for x in args.coeffs.split(",")]
    methods = args.methods.split(",")
    os.makedirs(args.out, exist_ok=True)

    print(f"[setup] T={HORIZON} n={N_ITEMS} m={M_SELECT} p={P_DIM} d={DIM} "
          f"seeds={seeds} coeffs={coeffs} methods={methods}", flush=True)
    print(f"[setup] lambda_bar={LAMBDA_BAR} eps_bar={EPS_BAR} "
          f"eta_ogd_bar={ETA_OGD_BAR:.6f} eta_sur={ETA_SUR} ons_step={ONS_STEP}", flush=True)

    data_by_seed = {s: generate_seed_data(s, HORIZON) for s in seeds}
    print(f"[data] generated {len(seeds)} seeds x {HORIZON} rounds", flush=True)

    tasks = [
        {"method": m, "coeff": c, "data": data_by_seed[s]}
        for m in methods for c in coeffs for s in seeds
    ]
    print(f"[runs] {len(tasks)} total", flush=True)

    t0 = time.perf_counter()
    if args.workers > 1:
        with Pool(args.workers) as pool:
            results = pool.map(run_job, tasks)
    else:
        results = [run_job(t) for t in tasks]
    elapsed = time.perf_counter() - t0
    print(f"[runs] finished in {elapsed:.1f}s", flush=True)

    # Aggregate: mean/std/ci95 of final regret per (method, coeff)
    summary = {}
    for m in methods:
        for c in coeffs:
            rs = [r["final_regret"] for r in results
                  if r["method"] == m and r["coeff"] == c]
            mean = float(np.mean(rs))
            summary[f"{m}|c={c:g}"] = {
                "mean": mean, "std": float(np.std(rs, ddof=1)) if len(rs) > 1 else 0.0,
                "ci95": ci95(rs), "n_seeds": len(rs),
                "per_seed": rs,
                "mean_proj_events": float(np.mean(
                    [r["n_proj"] for r in results if r["method"] == m and r["coeff"] == c])),
                "mean_seconds": float(np.mean(
                    [r["seconds"] for r in results if r["method"] == m and r["coeff"] == c])),
            }

    best = {}
    for m in methods:
        cands = {c: summary[f"{m}|c={c:g}"]["mean"] for c in coeffs}
        bc = min(cands, key=cands.get)
        best[m] = {"best_coeff": bc, "best_mean": cands[bc],
                   "ci95": summary[f"{m}|c={bc:g}"]["ci95"]}
        print(f"[best] {m}: c={bc:g} -> mean final regret {cands[bc]:.3f} "
              f"(95% CI +/- {summary[f'{m}|c={bc:g}']['ci95']:.3f})", flush=True)

    # Verdict against the claim (only when all three Linear methods are present)
    verdict = {}
    if "corectron" in best and "ons" in best:
        cr, ons = best["corectron"]["best_mean"], best["ons"]["best_mean"]
        overlap_ons = (cr + best["corectron"]["ci95"] >= ons - summary[f"ons|c={best['ons']['best_coeff']:g}"]["ci95"])
        verdict["ratio_vs_ons"] = cr / ons
        verdict["ci_overlap_with_ons"] = bool(overlap_ons)
        print(f"[verdict] CoRectron/ONS ratio = {cr / ons:.3f} "
              f"(falsified if > ~0.6 or CIs overlap: overlap={overlap_ons})", flush=True)
    if "corectron" in best and "ogd" in best:
        verdict["ratio_vs_ogd"] = best["corectron"]["best_mean"] / best["ogd"]["best_mean"]
        print(f"[verdict] CoRectron/OGD ratio = {verdict['ratio_vs_ogd']:.3f}", flush=True)
    # Cross-variant comparison when both ONS orderings are present
    if "ons" in best and "ons_late" in best:
        print(f"[ablation] ONS paper-order best = {best['ons']['best_mean']:.3f} "
              f"(c={best['ons']['best_coeff']:g}); ONS late-update best = "
              f"{best['ons_late']['best_mean']:.3f} (c={best['ons_late']['best_coeff']:g})", flush=True)

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"paper_values": {"corectron": 6.351, "ons": 15.34, "ogd": 15.40},
                   "best": best, "sweep": summary, "verdict": verdict}, f, indent=2)
    print(f"[write] {args.out}/summary.json", flush=True)


if __name__ == "__main__":
    main()
