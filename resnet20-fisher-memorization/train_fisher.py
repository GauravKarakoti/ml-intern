"""
Reproduction of Fig. 1A/1B of "Fisher information and the geometry of
memorization in neural networks" (arXiv:2610.16161, NeurIPS 2026).

Pipeline (single script, run end to end):
  1. Train ResNet-20 on CIFAR-10 train + 500 memorized Gaussian images
     (mean/variance matched to a random CIFAR-10 class, label randomly and
     independently assigned), 200 epochs, SGD lr 0.1 (x0.1 @ 100, 150),
     batch 128, weight decay 1e-4, momentum 0.9.  [paper Appendix A.1]
  2. Compute the exact per-layer Fisher matrix (paper Eq. 1) for
     (a) conv1.weight (432 params) and (b) linear.weight+bias (650 params),
     over the FULL training set (CIFAR + Gaussians), model Fisher:
         F = 1/N * sum_i sum_c p_theta(c|x_i) * g_ic g_ic^T,
         g_ic = grad_W log p_theta(c | x_i)
  3. Project the layer weights onto the span of the top-k Fisher eigenvectors
     (zero the complement), RE-ESTIMATE BatchNorm running stats after each
     projection [paper Appendix A.1], then evaluate accuracy at each k on:
       - CIFAR-10 train (50k clean), CIFAR-10 test (10k), Gaussians (500).
  4. Log curves to trackio; push model + results to the Hub.

Assumptions/deviations from the paper (not specified in the text):
  - Gaussian images: pixel-independent Gaussian with per-channel mean/std
    matched to one randomly chosen CIFAR-10 class (computed on raw [0,1]
    pixels); label drawn independently uniform over the 10 classes.
  - Standard CIFAR augmentation (random crop pad-4 + horizontal flip) applied
    to ALL training images, Gaussians included. Augmentation applied to the
    already-normalized tensors, so zero padding equals the global mean pixel.
  - Fisher computed in eval mode (BN running statistics) on unaugmented
    normalized training images.
  - First layer := conv1.weight only (no bias exists); last layer :=
    linear.weight and linear.bias projected jointly as one 650-dim vector.
  - BN re-estimation: reset running stats, then 2 forward passes over the full
    training set with default momentum.
  - CIFAR-10 loaded from the Hub copy uoft-cs/cifar10 (identical data; the
    cs.toronto.edu mirror is very slow from HF infra).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
N_GAUSS = 500
SEED = 0


# --------------------------------------------------------------------------- #
# Model: ResNet-20 for CIFAR (He et al. option-A shortcuts), from the
# reference implementation https://github.com/akamaster/pytorch_resnet_cifar10
# (Yerlan Idelbayev). Verified: conv1 = Conv2d(3,16,3,bias=False) -> 432
# params; final layer = Linear(64,10) -> 650 params incl. bias.
# --------------------------------------------------------------------------- #
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            # option A: identity shortcut with zero-padded pooling
            self.shortcut = nn.Sequential()
            self.need_pad_shortcut = True
            self.shortcut_planes = planes
        else:
            self.need_pad_shortcut = False

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.need_pad_shortcut:
            sc = F.pad(x[:, :, ::2, ::2],
                       (0, 0, 0, 0, self.shortcut_planes // 4, self.shortcut_planes // 4))
            out = out + sc
        else:
            out = out + x
        return F.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], 1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], 2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], 2)
        self.linear = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers, cur = [], self.in_planes
        for s in strides:
            layers.append(block(cur, planes, s))
            cur = planes * block.expansion
        self.in_planes = cur
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, out.size(3))
        out = out.view(out.size(0), -1)
        return self.linear(out)


def resnet20():
    return ResNet(BasicBlock, [3, 3, 3])


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def build_data(device):
    from datasets import load_dataset
    ds = load_dataset("uoft-cs/cifar10")

    def to_tensors(split):
        arr = np.asarray(split.with_format("numpy")["img"])
        if arr.dtype == object:
            arr = np.stack(arr)
        assert arr.ndim == 4 and arr.shape[1:] == (32, 32, 3), arr.shape
        assert arr.dtype == np.uint8, arr.dtype
        x = torch.from_numpy(arr.copy()).float().div_(255.0).permute(0, 3, 1, 2)
        y = torch.from_numpy(np.asarray(split.with_format("numpy")["label"])).long()
        assert y.shape == (arr.shape[0],) and int(y.min()) >= 0 and int(y.max()) <= 9
        return x, y

    xtr, ytr = to_tensors(ds["train"])
    xte, yte = to_tensors(ds["test"])
    assert xtr.shape[0] == 50000 and xte.shape[0] == 10000

    # 500 Gaussian images: per-channel mean/std of a random CIFAR-10 class,
    # label independent and uniform.
    rng = np.random.default_rng(SEED)
    mean_c = torch.stack([xtr[ytr == c].mean(dim=(0, 2, 3)) for c in range(10)])
    std_c = torch.stack([xtr[ytr == c].std(dim=(0, 2, 3)) for c in range(10)])
    stat_cls = torch.from_numpy(rng.integers(0, 10, N_GAUSS))
    gauss_lab = torch.from_numpy(rng.integers(0, 10, N_GAUSS)).long()
    gauss = torch.empty(N_GAUSS, 3, 32, 32)
    for i in range(N_GAUSS):
        c = int(stat_cls[i])
        gauss[i] = torch.from_numpy(
            rng.normal(0.0, 1.0, size=(32, 32, 3)).astype(np.float32)
        ).permute(2, 0, 1) * std_c[c].view(3, 1, 1) + mean_c[c].view(3, 1, 1)

    def norm(x):
        m = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
        s = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
        return (x - m) / s

    # full training set = CIFAR train + Gaussians
    xtrain = norm(torch.cat([xtr, gauss]))
    ytrain = torch.cat([ytr, gauss_lab])
    xtest = norm(xte)
    xgauss = norm(gauss)
    # quick sanity checks on the data
    assert xtrain.shape == (50000 + N_GAUSS, 3, 32, 32) and ytrain.shape == (50000 + N_GAUSS,)
    assert xtest.shape == (10000, 3, 32, 32) and xgauss.shape == (N_GAUSS, 3, 32, 32)
    assert int(ytrain[:50000].min()) == 0 and int(ytrain[:50000].max()) == 9
    assert int(gauss_lab.min()) >= 0 and int(gauss_lab.max()) <= 9
    print(f"  [data] cifar train {tuple(xtr.shape)} test {tuple(xte.shape)}; "
          f"gaussians {tuple(gauss.shape)}; labels decoupled (seed {SEED})",
          flush=True)
    return (xtrain.to(device), ytrain.to(device), xtest.to(device), yte.to(device),
            xgauss.to(device), gauss_lab.to(device))


def augment(x):
    """Random crop (pad 4, zero pad) + horizontal flip, on normalized batch."""
    b = x.size(0)
    xp = F.pad(x, (4, 4, 4, 4))  # B,3,40,40
    oi = torch.randint(0, 9, (b,), device=x.device)
    oj = torch.randint(0, 9, (b,), device=x.device)
    rows = oi[:, None] + torch.arange(32, device=x.device)[None, :]  # B,32
    cols = oj[:, None] + torch.arange(32, device=x.device)[None, :]
    out = xp.gather(2, rows[:, None, :, None].expand(b, 3, 32, 40))
    out = out.gather(3, cols[:, None, None, :].expand(b, 3, 32, 32))
    flip = torch.rand(b, device=x.device) < 0.5
    out[flip] = out[flip].flip(-1)
    return out


def batched_crop_pad4_flip(x, y, bs, drop_last=False, aug=False):
    n = x.size(0)
    idx = torch.randperm(n, device=x.device)[: (n // bs) * bs if drop_last else n]
    for i in range(0, idx.numel(), bs):
        j = idx[i:i + bs]
        yield (augment(x[j]) if aug else x[j]), y[j]


def eval_accuracy(model, xs, ys, bs=2000):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, xs.size(0), bs):
            pred = model(xs[i:i + bs]).argmax(1)
            correct += (pred == ys[i:i + bs]).sum().item()
    return 100.0 * correct / xs.size(0)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(model, data, args, trackio_mod):
    xtrain, ytrain, xtest, ytest, xgauss, gauss_lab = data
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[100, 150],
                                                 gamma=0.1)
    ce = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        run_loss, run_correct, run_n = 0.0, 0, 0
        for xb, yb in batched_crop_pad4_flip(xtrain, ytrain, args.batch_size,
                                             drop_last=True, aug=args.augment):
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = ce(out, yb)
            loss.backward()
            opt.step()
            run_loss += loss.item() * xb.size(0)
            run_correct += (out.argmax(1) == yb).sum().item()
            run_n += xb.size(0)
        sched.step()
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            tr_acc = eval_accuracy(model, xtrain, ytrain)
            te_acc = eval_accuracy(model, xtest, ytest)
            g_acc = eval_accuracy(model, xgauss, gauss_lab)
            print(f"epoch {epoch:3d} loss {run_loss / run_n:.4f} "
                  f"train {tr_acc:.2f} test {te_acc:.2f} gauss {g_acc:.1f} "
                  f"({time.time() - t0:.1f}s)", flush=True)
            trackio_mod.log({
                "epoch": epoch, "lr": sched.get_last_lr()[0],
                "train/loss": run_loss / run_n,
                "train/acc": tr_acc, "test/acc": te_acc, "gauss/acc": g_acc,
            }, step=epoch)
    # Paper precondition (Appendix A.1): the model is trained to ~100% train
    # accuracy INCLUDING the 500 memorized Gaussians. If the fixed 200-epoch
    # recipe has not yet memorized the Gaussian set, continue training at the
    # final learning rate (this extension is noted as a deviation).
    tr = eval_accuracy(model, xtrain, ytrain)
    g = eval_accuracy(model, xgauss, gauss_lab)
    extra = 0
    while (tr < 99.9 or g < 99.0) and extra < 100 and not args.smoke:
        model.train()
        for xb, yb in batched_crop_pad4_flip(xtrain, ytrain, args.batch_size,
                                             drop_last=True, aug=args.augment):
            opt.zero_grad(set_to_none=True)
            loss = ce(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        extra += 1
        if extra % 10 == 0:
            tr = eval_accuracy(model, xtrain, ytrain)
            g = eval_accuracy(model, xgauss, gauss_lab)
            print(f"[extend {extra}] train {tr:.2f} gauss {g:.1f}", flush=True)
            trackio_mod.log({"extend/epoch": extra, "train/acc": tr,
                             "gauss/acc": g}, step=args.epochs + extra)
    final = {"train": eval_accuracy(model, xtrain, ytrain),
             "test": eval_accuracy(model, xtest, ytest),
             "gauss": eval_accuracy(model, xgauss, gauss_lab)}
    print("FINAL UNPROJECTED:", json.dumps(final), flush=True)
    assert args.smoke or final["train"] >= 99.0, \
        f"model did not reach ~100% train accuracy: {final}"
    assert args.smoke or final["gauss"] >= 90.0, \
        (f"Gaussian images were not memorized (acc {final['gauss']:.1f}%); the "
         "paper's precondition (100% train accuracy incl. Gaussians) is not "
         "met, so the Fisher experiment would be invalid")
    trackio_mod.log({"final/train": final["train"], "final/test": final["test"],
                     "final/gauss": final["gauss"]}, step=args.epochs)
    return final


# --------------------------------------------------------------------------- #
# Exact per-layer Fisher (paper Eq. 1), via torch.func per-sample gradients
# --------------------------------------------------------------------------- #
def compute_fisher(model, param_names, x, y, device, batch_size=128,
                   max_batches=None):
    """F = 1/N sum_i sum_c p(c|x_i) g_ic g_ic^T with
    g_ic = d log p(c|x_i) / d theta for the named parameters (flattened).
    vmapped over the batch only; the class index c is a Python int."""
    from torch.func import functional_call, vmap, grad

    model.eval()  # Fisher at theta* with BN running statistics
    all_params = dict(model.named_parameters())
    buffers = {n: b.detach() for n, b in model.named_buffers()}
    layer_params = {n: all_params[n].detach() for n in param_names}
    pdim = sum(p.numel() for p in layer_params.values())

    def make_logp(c):
        # c is fixed per call (Python int); grad wrt the params dict.
        def f(params, bufs, xi):
            out = functional_call(model, (params, bufs), (xi.unsqueeze(0),),
                                  strict=False)
            return torch.log_softmax(out, dim=-1)[0, c]
        return f

    import gc
    g_ofs = [vmap(grad(make_logp(c), argnums=0), in_dims=(None, None, 0))
             for c in range(10)]  # build transforms once, reuse across batches

    def g_of(params, bufs, xb, c):
        return g_ofs[c](params, bufs, xb)

    # single-(x,c) gradient sanity check against ordinary autograd
    with torch.enable_grad():
        x1 = x[:1].detach()
        c1 = int(y[0])
        out = model(x1)
        ref = torch.autograd.grad(
            torch.log_softmax(out, -1)[0, c1],
            [all_params[n] for n in param_names])
        ref_vec = torch.cat([r.flatten() for r in ref])
        gd0 = g_of(layer_params, buffers, x[:2], c1)
        vmap_vec = torch.cat([gd0[n][0].detach().flatten()
                              for n in param_names])
        err = (ref_vec - vmap_vec).abs().max().item()
        print(f"  [fisher-check] |vmap grad - autograd grad|_max = {err:.3e}",
              flush=True)
        assert err < 1e-3, f"per-sample gradient check failed: {err}"

    F_acc = torch.zeros(pdim, pdim, device=device)
    n_total = x.size(0) if max_batches is None else min(max_batches * batch_size,
                                                        x.size(0))
    n_seen, t0, n_batches = 0, time.time(), 0
    for i in range(0, n_total, batch_size):
        xb = x[i:i + batch_size]
        with torch.no_grad():
            p_all = torch.softmax(model(xb), dim=-1)  # B,10
        G = torch.empty(xb.size(0), 10, pdim, device=device)
        for c in range(10):  # Python-int class loop: vmap over batch only
            gdict = g_of(layer_params, buffers, xb, c)
            # detach: the vmapped grads carry requires_grad=True, and an
            # in-place write into G would make G retain every call's graph
            G[:, c, :] = torch.cat([gdict[n].flatten(1)
                                    for n in param_names],
                                   dim=1).detach()
            if n_batches == 0:
                print(f"  [fisher-mem] c={c} "
                      f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB",
                      flush=True)
            del gdict
            gc.collect()
            torch.cuda.empty_cache()
        Gf = G.reshape(-1, pdim) * p_all.reshape(-1, 1)
        F_acc += Gf.T @ G.reshape(-1, pdim)
        n_seen += xb.size(0)
        n_batches += 1
        torch.cuda.empty_cache()
    F_acc /= n_seen
    dt = time.time() - t0
    print(f"  [fisher] {n_seen} samples x 10 classes -> F {pdim}x{pdim}, "
          f"{dt:.1f}s ({n_batches} batches)", flush=True)
    # symmetric PSD check
    F_acc = 0.5 * (F_acc + F_acc.T)
    evals = torch.linalg.eigvalsh(F_acc)
    print(f"  [fisher] top-5 eigenvalues: "
          f"{evals[-5:].detach().cpu().numpy()}", flush=True)
    assert evals[-1] > 0, "Fisher matrix has no positive curvature"
    return F_acc


def project_weights(model, param_names, fisher, k):
    """Project the layer's flat weight vector onto the span of the top-k
    Fisher eigenvectors (zero the complement) and write it back in place."""
    params = [dict(model.named_parameters())[n] for n in param_names]
    w = torch.cat([p.detach().flatten() for p in params])
    evals, evecs = torch.linalg.eigh(fisher)  # ascending order
    U = evecs[:, -k:]  # top-k eigenvectors
    w_proj = U @ (U.T @ w)
    off = 0
    for p in params:
        n = p.numel()
        with torch.no_grad():
            p.copy_(w_proj[off:off + n].view_as(p))
        off += n
    assert off == w.numel()
    return evals


def reestimate_bn(model, xtrain, bs=1024, passes=2):
    """Reset BatchNorm running stats and re-estimate on the full training set."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
    model.train()
    with torch.no_grad():
        for _ in range(passes):
            for i in range(0, xtrain.size(0), bs):
                model(xtrain[i:i + bs])


# --------------------------------------------------------------------------- #
# k-sweep (Fig 1A for conv1, Fig 1B for the last layer)
# --------------------------------------------------------------------------- #
def sweep_layer(model0_sd, layer_name, param_names, fisher, data, args,
                trackio_mod, ks, fisher_eval_frac=1.0):
    xtrain, ytrain, xtest, ytest, xgauss, gauss_lab = data
    model = resnet20().to(args.device)
    rows = []
    full_dim = fisher.size(0)
    for k in ks:
        tk0 = time.time()
        k_eff = min(k, full_dim)
        model.load_state_dict(model0_sd)
        project_weights(model, param_names, fisher, k_eff)
        reestimate_bn(model, xtrain)
        frac = fisher_eval_frac if args.smoke else 1.0
        acc = {
            "layer": layer_name, "k": int(k_eff),
            "train": eval_accuracy(model, xtrain[: int(50000 * frac)], ytrain[: int(50000 * frac)]),
            "test": eval_accuracy(model, xtest[: int(10000 * frac)], ytest[: int(10000 * frac)]),
            "gauss": eval_accuracy(model, xgauss, gauss_lab),
        }
        rows.append(acc)
        print(f"  [{layer_name}] k={k_eff:4d} train {acc['train']:.2f} "
              f"test {acc['test']:.2f} gauss {acc['gauss']:.1f} "
              f"({time.time() - tk0:.1f}s)", flush=True)
        trackio_mod.log({f"{layer_name}/train": acc["train"],
                         f"{layer_name}/test": acc["test"],
                         f"{layer_name}/gauss": acc["gauss"]}, step=int(k_eff))
    return rows


def init_trackio():
    import trackio
    try:
        trackio.init(project="resnet20-fisher-memorization",
                     space_id="GauravKarakoti/resnet20-fisher-memorization-trackio")
    except Exception as e:
        print(f"[warn] trackio init failed ({type(e).__name__}: {e}); "
              "continuing without logging", flush=True)
        trackio.log = lambda *a, **k: None
        trackio.finish = lambda *a, **k: None
    return trackio


def run_train_stage(args, tk):
    """Stage 1: build data, train, save checkpoint. The caller re-execs a
    fresh process for the Fisher stage afterwards."""
    print("== building data ==", flush=True)
    data = build_data(args.device)
    model = resnet20().to(args.device)
    n_conv1 = sum(p.numel() for p in model.conv1.parameters())
    n_lin = sum(p.numel() for p in model.linear.parameters())
    print(f"ResNet-20 params: {sum(p.numel() for p in model.parameters()):,}; "
          f"conv1={n_conv1}, linear={n_lin}", flush=True)
    assert n_conv1 == 432 and n_lin == 650

    print("== training ==", flush=True)
    t0 = time.time()
    final = train(model, data, args, tk)
    print(f"training took {time.time() - t0:.0f}s", flush=True)
    model0_sd = {k: v.detach().cpu().clone()
                 for k, v in model.state_dict().items()}
    torch.save({"state_dict": model0_sd, "final_acc": final,
                "args": vars(args)},
               os.path.join(args.out_dir, "resnet20_trained.pt"))
    print("checkpoint saved", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--stage", type=str, default="train",
                    choices=["train", "fisher"])
    ap.add_argument("--out-dir", type=str, default="outputs")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--hub-model-id", type=str,
                    default="GauravKarakoti/resnet20-fisher-memorization")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if len(sys.argv) == 1:  # run bare (e.g. as a Hub job): full pipeline + push
        args.push = True

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = (args.stage == "train")
    os.makedirs(args.out_dir, exist_ok=True)

    tk = init_trackio()

    if args.stage == "train":
        run_train_stage(args, tk)
        # free the training state before Fisher: a fresh model instance loaded
        # from the checkpoint reproduces the memory-stable conditions measured
        # in the sandbox probe (the earlier leak was the in-place write of
        # requires-grad per-sample grads into G, fixed with .detach()).
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    # ---------------- stage 2: Fisher + projection sweep -------------------
    ckpt = torch.load(os.path.join(args.out_dir, "resnet20_trained.pt"),
                      map_location="cpu", weights_only=False)
    final = ckpt["final_acc"]
    print("== Fisher stage: loaded checkpoint; unprojected "
          + json.dumps(final), flush=True)
    data = build_data(args.device)
    model = resnet20().to(args.device)
    model.load_state_dict(ckpt["state_dict"])
    model0_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Fisher over the FULL training set (CIFAR + Gaussians), unaugmented
    xtrain, ytrain = data[0], data[1]
    if args.smoke:
        fisher_x, fisher_y = xtrain[:1024], ytrain[:1024]
        ks_conv, ks_lin = [1, 45], [1, 45]
    else:
        fisher_x, fisher_y = xtrain, ytrain
        ks_conv = [1, 2, 5, 10, 20, 45, 100, 200, 432]
        ks_lin = [1, 2, 5, 10, 20, 32, 45, 100, 200, 650]

    print("== Fisher: conv1 (first layer, Fig 1A) ==", flush=True)
    F_conv = compute_fisher(model, ["conv1.weight"], fisher_x, fisher_y,
                            args.device)
    print("== Fisher: linear (last layer, Fig 1B) ==", flush=True)
    F_lin = compute_fisher(model, ["linear.weight", "linear.bias"],
                           fisher_x, fisher_y, args.device)
    if not args.smoke:
        np.save(os.path.join(args.out_dir, "fisher_conv1_eigenvalues.npy"),
                torch.linalg.eigvalsh(F_conv).cpu().numpy())
        np.save(os.path.join(args.out_dir, "fisher_linear_eigenvalues.npy"),
                torch.linalg.eigvalsh(F_lin).cpu().numpy())

    print("== k-sweep conv1 ==", flush=True)
    rows_conv = sweep_layer(model0_sd, "conv1", ["conv1.weight"], F_conv, data,
                            args, tk, ks_conv)
    print("== k-sweep linear ==", flush=True)
    rows_lin = sweep_layer(model0_sd, "linear", ["linear.weight", "linear.bias"],
                           F_lin, data, args, tk, ks_lin)

    # sanity: k = full dimension should reproduce the unprojected model
    full_conv = [r for r in rows_conv if r["k"] == 432]
    full_lin = [r for r in rows_lin if r["k"] == 650]
    for r, nm in ([(full_conv[0], "conv1")] if full_conv else []) + \
                 ([(full_lin[0], "linear")] if full_lin else []):
        gap = abs(r["test"] - final["test"])
        print(f"  [sanity] {nm} k=full test {r['test']:.2f} vs unprojected "
              f"{final['test']:.2f} (gap {gap:.2f})", flush=True)
        assert gap < 1.0, f"k=full projection changed test acc by {gap:.2f}"

    import csv
    with open(os.path.join(args.out_dir, "results.csv"), "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=["layer", "k", "train", "test", "gauss"])
        wcsv.writeheader()
        wcsv.writerows(rows_conv + rows_lin)

    verdict = analyze(rows_conv, rows_lin, final)
    with open(os.path.join(args.out_dir, "verdict.json"), "w") as f:
        json.dump({"final_unprojected": final, "rows_conv1": rows_conv,
                   "rows_lastlayer": rows_lin, "verdict": verdict}, f, indent=2)

    if args.push:
        push_artifacts(args, final)
    if torch.cuda.is_available():
        print(f"[gpu] peak memory allocated: "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    tk.finish()
    print("== DONE ==", flush=True)


def analyze(rows_conv, rows_lin, final):
    """Falsification test: exists k with test within 5 pts of unprojected
    AND gauss < 40%? (conv1)."""
    best = None
    for r in rows_conv:
        if r["k"] >= 432:
            continue  # full-dim is the unprojected model, not a projection
        ok_test = r["test"] >= final["test"] - 5.0
        ok_gauss = r["gauss"] < 40.0
        if ok_test and ok_gauss:
            score = r["test"] - r["gauss"]
            if best is None or score > best["score"]:
                best = {"k": r["k"], "test": r["test"], "gauss": r["gauss"],
                        "train": r["train"], "score": score}
    last = [r for r in rows_lin if r["k"] < 650]
    sep_last = any(r["test"] >= final["test"] - 5.0 and r["gauss"] < 40.0
                   for r in last)
    v = {"criterion": "exists k: test >= unprojected-5 AND gauss < 40",
         "conv1_pass": best is not None, "conv1_best": best,
         "last_layer_pass": sep_last,
         "paper_fig1a": {"k": 45, "train": "~94", "test": "~78",
                         "gauss": "<30 (plot-read ~23)"},
         "paper_fig1b": "no separation at any k"}
    print("VERDICT:", json.dumps(v, indent=2), flush=True)
    return v


def push_artifacts(args, final):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for fn in ["results.csv", "verdict.json", "resnet20_trained.pt",
               "fisher_conv1_eigenvalues.npy", "fisher_linear_eigenvalues.npy"]:
        api.upload_file(path_or_fileobj=os.path.join(args.out_dir, fn),
                        path_in_repo=fn, repo_id=args.hub_model_id,
                        repo_type="model")
    try:
        script_src = open(__file__, "rb").read()  # normal file invocation
    except (NameError, OSError):
        script_src = None  # e.g. run via stdin (uv run -): no source on disk
    if script_src is not None:
        api.upload_file(path_or_fileobj=script_src,
                        path_in_repo="train_fisher.py",
                        repo_id=args.hub_model_id, repo_type="model")
    readme = f"""---
tags: [ml-intern, fisher-information, memorization, resnet, cifar10]
library_name: pytorch
---
# ResNet-20 Fisher-projection reproduction (arXiv:2610.16161 Fig. 1A/1B)

Reproduction of "Fisher information and the geometry of memorization in
neural networks" (NeurIPS 2026), Fig. 1: ResNet-20 trained on CIFAR-10 +
500 memorized Gaussian images; exact per-layer Fisher over the full training
set; layer weights projected onto top-k Fisher eigenvectors with BatchNorm
re-estimation; accuracy vs k on CIFAR-10 train / CIFAR-10 test / Gaussian set.

- Paper: https://arxiv.org/abs/2610.16161
- Unprojected accuracy (this run): {json.dumps(final)}
- `results.csv`: full k-sweep for conv1 (first layer) and linear (last layer).
- `verdict.json`: falsification-test outcome.
- Code: `train_fisher.py` (reference ResNet-20 from
  https://github.com/akamaster/pytorch_resnet_cifar10).

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Rerun%20the%20Fisher%20projection%20with%204%20seeds%20to%20get%20error%20bands" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Rerun with 4 seeds ›</a></div>
"""
    api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md",
                    repo_id=args.hub_model_id, repo_type="model")
    print("pushed artifacts to", args.hub_model_id, flush=True)


if __name__ == "__main__":
    main()
