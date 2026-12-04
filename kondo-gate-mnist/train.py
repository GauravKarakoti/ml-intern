"""Reproduction of Figure 1 from "Does This Gradient Spark Joy?" (arXiv:2603.20526).

MNIST contextual bandit: PG vs DG vs DG-K (Kondo gate, rho=0.03).
Setup follows App. A.1 of 2603.20526 and the DG formulation of arXiv:2603.14608:
  - MLP 784->100->100->10, ReLU, softmax; ~90K params
  - REINFORCE, baseline b = sum_a pi(a)^2, advantage U = r - b, r = 1{a = y}
  - delight chi = U * (-log pi(a)); DG weights terms by sigmoid(chi/eta), eta=1
  - DG-K keeps the top ceil(rho*B) = 3 of 100 samples by chi (plain PG terms)
  - Adam lr 1e-3, batch 100 with replacement, 10k steps = 1M forward passes
  - eval every 100 steps on the 10k test set, 30 seeds

Deviation from 30 independent scripts: all seeds run as one batched model
(params shaped [S, ...]); per-seed inits and batch samplings are independent and
torch.optim.Adam updates elementwise, which equals 30 independent Adams.
Backward-pass counts are algorithmic gradient terms (the paper counts the same).
"""

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

DEV = "cuda" if torch.cuda.is_available() else "cpu"

ETA = 1.0  # DG temperature (2603.14608 uses eta=1 throughout)


def load_mnist():
    ds = load_dataset("ylecun/mnist")
    xtr = torch.tensor(np.asarray(ds["train"]["image"]), dtype=torch.float32).div_(255.0)
    ytr = torch.tensor(ds["train"]["label"], dtype=torch.long)
    xte = torch.tensor(np.asarray(ds["test"]["image"]), dtype=torch.float32).div_(255.0)
    yte = torch.tensor(ds["test"]["label"], dtype=torch.long)
    xtr = xtr.reshape(-1, 784).to(DEV)
    ytr = ytr.to(DEV)
    xte = xte.reshape(-1, 784).to(DEV)
    yte = yte.to(DEV)
    assert xtr.shape == (60000, 784) and xte.shape == (10000, 784)
    return xtr, ytr, xte, yte


class BatchedMLP:
    """MLP whose parameters carry a seed dimension S. Row s is one seed's net."""

    def __init__(self, S, fan_in=784, hidden=100, n_out=10):
        self.S = S
        dims = [(fan_in, hidden), (hidden, hidden), (hidden, n_out)]
        self.params = []
        for fan_out_i, (fi, fo) in enumerate(dims):
            w = ((torch.rand(S, fi, fo) * 2 - 1) / math.sqrt(fi)).requires_grad_()  # torch default uniform init
            b = torch.zeros(S, 1, fo).requires_grad_()
            # .to(DEV) makes a non-leaf; detach so Adam sees leaf tensors
            self.params.append(w.to(DEV).detach().requires_grad_(True))
            self.params.append(b.to(DEV).detach().requires_grad_(True))
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = self.params

    def logits(self, x):  # x: [S,B,784]
        h = F.relu(x @ self.W1 + self.b1)
        h = F.relu(h @ self.W2 + self.b2)
        return h @ self.W3 + self.b3  # [S,B,10]


def trackio_log(d, step=None):
    """Best-effort metric logging: never crash a run over the dashboard."""
    try:
        import trackio
        trackio.log(d, step=step)
    except Exception as e:  # noqa: BLE001
        print(f"TRACKIO-WARNING: could not send metrics ({e!r})", flush=True)


def train_run(method, lr, S, steps, eval_every, xtr, ytr, xte, yte, seed,
              rho=0.03, B=100, log_prefix=None):
    torch.manual_seed(seed)
    model = BatchedMLP(S)
    opt = torch.optim.Adam(model.params, lr=lr)
    k = max(1, math.ceil(rho * B))  # 3 kept samples per batch at rho=0.03, B=100

    curve = []
    correct_cum = 0
    n_seen = 0
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, xtr.shape[0], (S, B), device=DEV)  # with replacement
        x = xtr[idx]
        y = ytr[idx]
        logits = model.logits(x)                       # [S,B,10]
        p = logits.softmax(-1)
        logp_all = logits.log_softmax(-1)
        u01 = torch.rand_like(logits).clamp_(1e-9, 1.0)
        gumbel = -torch.log(-torch.log(u01))
        a = (logits + gumbel).argmax(-1)               # sampled action [S,B]
        logp = logp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)  # log pi(a) [S,B]
        r = (a == y).float()
        b_base = (p * p).sum(-1)                       # sum_a pi(a)^2
        with torch.no_grad():
            U = r - b_base                             # advantage
            ell = -logp                                # surprisal
            chi = U * ell                              # delight
        if method == "PG":
            coef = U
        elif method == "DG":
            coef = torch.sigmoid(chi / ETA) * U
        elif method == "DGK":
            topk = chi.argsort(dim=1, descending=True)[:, :k]
            mask = torch.zeros_like(chi).scatter_(1, topk, 1.0)
            coef = U * mask                            # kept terms are plain PG terms
        else:
            raise ValueError(method)
        loss = -(coef * logp).sum(dim=1) / B           # per-seed loss [S]
        loss.sum().backward()
        opt.step()
        opt.zero_grad()
        correct_cum += float(r.sum())
        n_seen += S * B

        if step % eval_every == 0:
            te, tep = evaluate(model, xte, yte)
            train_err_cum = 1.0 - correct_cum / n_seen
            rec = {
                "step": step,
                "fwd": step * B,
                "bwd": step * k if method == "DGK" else step * B,
                "test_err": te,
                "test_err_se": float(np.std(te) / math.sqrt(S)),
                "test_expected_err": tep,
                "train_err_cum": train_err_cum,
            }
            curve.append(rec)
            if log_prefix is not None:
                trackio_log({
                    f"{log_prefix}/test_err": float(np.mean(te)),
                    f"{log_prefix}/test_err_se": rec["test_err_se"],
                    f"{log_prefix}/test_expected_err": float(np.mean(tep)),
                    f"{log_prefix}/train_err_cum": train_err_cum,
                    f"{log_prefix}/fwd_passes": step * B,
                    f"{log_prefix}/bwd_terms": rec["bwd"],
                }, step=step)
    wall = time.time() - t0
    return curve, wall


def evaluate(model, xte, yte, chunk=2500):
    S = model.S
    n = xte.shape[0]
    correct = torch.zeros(S, device=DEV)
    exp_correct = torch.zeros(S, device=DEV)
    with torch.no_grad():
        for i in range(0, n, chunk):
            xc = xte[i:i + chunk].unsqueeze(0).expand(S, -1, -1)
            logits = model.logits(xc)                  # [S,c,10]
            p = logits.softmax(-1)
            pred = logits.argmax(-1)                   # [S,c]
            yc = yte[i:i + chunk].unsqueeze(0)
            correct += (pred == yc).float().sum(dim=1)
            py = p.gather(-1, yc.unsqueeze(-1).expand(S, -1, 1)).squeeze(-1)
            exp_correct += py.sum(dim=1)
    test_err = (1.0 - correct / n).cpu().numpy()          # argmax classification error
    test_expected_err = (1.0 - exp_correct / n).cpu().numpy()
    return test_err.tolist(), test_expected_err.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    steps = 300 if args.quick else 10000
    eval_every = 100
    print(f"device={DEV} steps={steps}", flush=True)
    import torch as _t, datasets as _d
    print(f"versions: torch={_t.__version__} datasets={_d.__version__} "
          f"numpy={np.__version__} cuda={torch.version.cuda}", flush=True)

    xtr, ytr, xte, yte = load_mnist()
    print("mnist loaded", xtr.shape, xte.shape, flush=True)

    try:
        import trackio
        trackio.init(project="kondo-gate-mnist-repro",
                     space_id="Neurips-2026-MLIntern-Repro/kondo-gate-mnist-repro-trackio")
    except Exception as e:  # noqa: BLE001
        print(f"TRACKIO-WARNING: init failed ({e!r}); continuing without dashboard", flush=True)

    if args.quick:
        configs = [("main", 1e-3, 4, ["PG", "DG", "DGK"])]
    else:
        configs = [
            ("main", 1e-3, 30, ["PG", "DG", "DGK"]),
            ("lrchk", 3e-4, 10, ["PG", "DG", "DGK"]),
            ("lrchk", 3e-3, 10, ["PG", "DG", "DGK"]),
        ]

    results = []
    all_curves = []
    t_all = time.time()
    for cfg_name, lr, S, methods in configs:
        for method in methods:
            run_seed = hash((cfg_name, lr, method)) % (2 ** 31)
            prefix = f"{cfg_name}_lr{lr:g}_{method}"
            print(f"=== run {prefix} S={S} steps={steps} ===", flush=True)
            curve, wall = train_run(method, lr, S, steps, eval_every,
                                    xtr, ytr, xte, yte, run_seed, log_prefix=prefix)
            all_curves.append({"config": cfg_name, "lr": lr, "method": method,
                               "seeds": S, "curve": curve})
            last = curve[-1]
            summary = {
                "config": cfg_name, "lr": lr, "method": method, "seeds": S,
                "steps": steps, "wall_s": round(wall, 1),
                "final_fwd": last["fwd"], "final_bwd": last["bwd"],
                "final_test_err_mean": float(np.mean(last["test_err"])),
                "final_test_err_se": last["test_err_se"],
                "final_test_expected_err_mean": float(np.mean(last["test_expected_err"])),
                "final_train_err_cum": last["train_err_cum"],
                "final_test_err_per_seed": last["test_err"],
            }
            results.append(summary)
            print(json.dumps({k: v for k, v in summary.items() if "per_seed" not in k}),
                  flush=True)
    print(f"total wall {time.time() - t_all:.0f}s", flush=True)

    with open("results.json", "w") as f:
        json.dump(results, f, indent=1)
    with open("curves.json", "w") as f:
        json.dump(all_curves, f)
    try:
        import trackio
        trackio.finish()
    except Exception as e:  # noqa: BLE001
        print(f"TRACKIO-WARNING: finish failed ({e!r})", flush=True)

    # Push results to the Hub so they survive the job.
    try:
        import os
        from huggingface_hub import HfApi
        api = HfApi()
        repo_id = "Neurips-2026-MLIntern-Repro/kondo-gate-mnist-repro"
        for fn in ("results.json", "curves.json"):
            api.upload_file(path_or_fileobj=fn, path_in_repo=fn,
                            repo_id=repo_id, repo_type="dataset")
        print(f"uploaded results to {repo_id}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"UPLOAD-WARNING: {e!r}", flush=True)


if __name__ == "__main__":
    main()
