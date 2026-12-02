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
 
## Verdict: verified, with a margin caveat
 
| At k = 45, conv1 | CIFAR train | CIFAR test | Gaussians |
| --- | --- | --- | --- |
| This run | 94.4% | 78.6% | 17.0% |
| Paper (read off Fig. 1A) | ~94% | ~78% | ~23% |
 
Unprojected model: this run 100% / 84.24% / 100%; paper 100% / 83% / memorized.
 
- Last layer (Fig. 1B): no separation. At k = 20 test is already 81.6% while the Gaussians are at 97.0%.
- **Margin caveat.** The claim's falsification rule asks for some k where test accuracy is within ~5 points of the
  unprojected model and Gaussian accuracy is below ~40%. At k = 45 the Gaussian condition passes easily (17.0% < 40%),
  but test accuracy drops 5.62 points (84.24 → 78.6), which is 0.62 over a strict 5.0 reading. The paper's own plot
  shows about the same drop (83 → 78), so we call it verified and report both readings.
- **One seed.** The transition is sharp (Gaussians go from 17% at k = 45 to 91% at k = 100), so the exact k where it
  happens may move between seeds. <!-- Replace this bullet with the 4-seed rerun's mean ± std after it finishes. -->
## Setup (as close to the paper as possible)
 
ResNet-20 (CIFAR variant, 269,722 params; conv1 = 432 weights, final linear = 650 incl. bias), 200 epochs, SGD,
lr 0.1 (×0.1 at epochs 100 and 150), batch 128, momentum 0.9, weight decay 1e-4. 500 Gaussian images with mean and
variance matched to a random CIFAR-10 class and random labels. Exact dense per-layer Fisher (paper Eq. 1) over the
full 50.5k training set, summed over all 10 classes. Each projection zeroes the complement of the top-k
eigenvectors, then re-estimates BatchNorm statistics before evaluating train, test and Gaussian accuracy.
 
## Deviations from the paper
 
- **No data augmentation** (the paper does not specify any). With standard augmentation the model never memorized
  the Gaussians (12.8%, chance level), so the paper's "100% train accuracy" precondition failed.
- CIFAR-10 was loaded from the Hub dataset `uoft-cs/cifar10` instead of torchvision, for download speed.
- One model (one seed), not the paper's n = 4 appendix average.
- The paper's numbers are read off a plot, so they are approximate.
- The training script contains an extension loop (continue at the final lr if the Gaussians are not memorized).
  It was not triggered in the final run: memorization was reached by about epoch 100.
## What ran (every attempt)
 
| Attempt | Job | Outcome |
| --- | --- | --- |
| 1 (with augmentation) | 6b0fd1a96c5d61fff19592fc | Trained, but Gaussians not memorized (12.8%); precondition check stopped the run before the Fisher stage |
| 2 (no augmentation) | 6b0fd57c6c5d61fff1959ded | Memorized (100% / 84.2% / 100%), then crashed in the stage handoff; checkpoint lost with the container |
| 3 (final) | 6b0fdc276c5d61fff195b187 | Full pipeline succeeded in about 38 min on an A10G (~$0.63). Exited with an error only at the final script/README upload (`__file__` undefined when run through stdin); science artifacts had already been pushed |
 
Compute: about $3.60 in total across the three attempts and a validation sandbox.
The `train_fisher.py` in the model repo was fixed after attempt 3 (`__file__` bug) and pushed by hand,
so it differs from the exact copy that ran in that one respect.
 
## Files
 
- Code: `train_fisher.py` (model repo)
- Environment: `requirements-repro.txt` (this Space)
- Results: `results.csv`, `verdict.json`, model weights, Fisher eigenvalues (model repo)
- Logs: `logs/` (all three attempts)
- Agent trace: https://huggingface.co/datasets/GauravKarakoti/hf-chat-traces/blob/main/8b3bce0f.jsonl
## Agent and model used
 
ML Intern, running `zai-org/GLM-5.3-Flash`.
 
**Human involvement: low.** I chose the paper and the claim, picked the $5 compute budget (one model, one seed) and
approved the runs. ML Intern did the rest on its own: it read the paper, wrote and debugged the training, Fisher and
projection script, ran the three jobs on an A10G, and wrote the verdict. I did not edit the experiment code.
 
**Packaging help:** this Space's `app.py`, README and the log-scrubbing script were drafted 
and then uploaded and checked by me.
 