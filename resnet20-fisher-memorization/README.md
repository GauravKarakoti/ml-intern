---
tags: [ml-intern, fisher-information, memorization, resnet, cifar10]
library_name: pytorch
---
# ResNet-20 Fisher-projection reproduction (arXiv:2610.16161, Fig. 1A/1B)

Independent reproduction of **"Fisher information and the geometry of memorization in neural networks"** (Bernstein*, Goddard*, Di Carlo, Ngampruetikorn, Schwab; NeurIPS 2026), Figure 1: a ResNet-20 trained on CIFAR-10 plus 500 memorized Gaussian images, whose conv1 / final-layer weights are projected onto the top-k eigenvectors of that layer's **exact dense Fisher information matrix** (paper Eq. 1, computed over the full training set), with BatchNorm statistics re-estimated after every projection.

- Paper: https://arxiv.org/abs/2610.16161 (no official code; implemented from the paper)
- Code: [`train_fisher.py`](https://huggingface.co/GauravKarakoti/resnet20-fisher-memorization/blob/main/train_fisher.py) (ResNet-20 from https://github.com/akamaster/pytorch_resnet_cifar10)
- Full curves: [`results.csv`](https://huggingface.co/GauravKarakoti/resnet20-fisher-memorization/blob/main/results.csv) · [`verdict.json`](https://huggingface.co/GauravKarakoti/resnet20-fisher-memorization/blob/main/verdict.json)
- Trained weights: `resnet20_trained.pt` · Fisher eigenvalues: `fisher_conv1_eigenvalues.npy`, `fisher_linear_eigenvalues.npy`

## Result (n=1 model, one seed)

Unprojected model (paper precondition met): **CIFAR-train 100.0%, CIFAR-test 84.24%, Gaussians 100.0%** (paper: 100% / 83% / memorized).

**Fig 1A — first layer (conv1, 432 params). At k = 45 (paper's operating point):**

| | train | test | Gaussians |
|---|---|---|---|
| **This run** | **94.4** | **78.6** | **17.0** |
| Paper Fig 1A | ~94 | ~78 | <30 (~23) |

**Fig 1B — last layer (linear, 650 params):** all three curves rise together with no separation at any k (at k=20: test 81.6, Gaussians 97.0; k=32 ≈ full accuracy — consistent with the paper's "top ~5% of eigendirections"), matching the paper's claim.

**Verdict: the claimed phenomenon is reproduced.** Projecting conv1 onto its top-45 Fisher eigenvectors keeps CIFAR-test at 78.6% (−5.6 pts vs unprojected) while Gaussian accuracy collapses to 17.0%; the same projection on the last layer shows no separation. Against the strict falsification criterion ("test within ~5 pts of unprojected AND Gaussians < 40%"), k=45 passes the Gaussian condition (17.0% < 40%) and misses the test margin by 0.62 points (5.62-pt drop vs ~5) — the paper's own operating point sits at exactly this same ~5-point drop (83→78), so the curves agree with the paper to ~1 point on test and are *better* on Gaussian removal.

## Deviations from the paper (all noted during the run)

1. **No data augmentation.** The paper specifies the recipe but not augmentation; with standard crop+flip augmentation (applied to the Gaussians too) the model plateaued at 98.97% train / 12.8% Gaussian accuracy — the paper's stated precondition ("trained to 100% train accuracy" including the Gaussians) was not met, so augmentation was disabled. Without it, train 100.0% and Gaussians 100.0% are reached within the paper's 200 epochs, and unprojected test accuracy (84.2%) matches the paper's 83%.
2. BN re-estimation implemented as: reset running stats, 2 forward passes over the full training set (paper says only "re-estimate batchnorm parameters").
3. Fisher computed in eval mode (BN running statistics) on unaugmented normalized training images.
4. First layer := `conv1.weight` (432 params, no bias); last layer := `linear.weight`+`linear.bias` projected jointly (650 params).
5. n = 1 model / seed 0 (paper Fig. 1 is a single model; the shaded n=4 bands are in later appendix figures).
6. Gaussian images: pixel-independent Gaussian with per-channel mean/std of one randomly chosen CIFAR-10 class (raw [0,1] pixels), label drawn independently uniform over the 10 classes.
7. Sanity check: projecting at k = full dimension reproduces the unprojected model to 0.24 pts (test 84.24 vs 84.48).

## Compute

One A10G job: ~13 min training + ~22 min exact Fisher (2 layers × 50,500 samples × 10 classes via per-sample gradients, `torch.func`) + ~2 min k-sweep ≈ **38 GPU-minutes**. A first attempt with augmentation (200 epochs, correct recipe otherwise) is reported in the dashboard logs.

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Re-run%20the%20Fisher%20projection%20experiment%20with%204%20seeds%20to%20add%20error%20bands%20like%20the%20paper%27s%20appendix" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Rerun with 4 seeds ›</a></div>

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern&prompt=Plot%20the%20conv1%20and%20last-layer%20accuracy%20curves%20from%20results.csv%20and%20compare%20them%20with%20Figure%201%20of%20arXiv%202610.16161" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Plot the curves vs the paper ›</a></div>
