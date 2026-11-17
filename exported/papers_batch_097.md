# NeurIPS 2026 Papers — Batch 97

## Paper 961
### Arxiv Id
2611.01525

### Title
InformedXRD: Reproducible Benchmarks and Physics-Informed Evaluation for Powder Diffraction Symmetry Classification

### Authors
['Edward G Friedman', 'Elizabeth J Baggett', 'Abhishek Shetty', 'Derrick Chan-Sew', 'Vanellsa Acha', 'Harshitha Dwaracherla', 'P. A Kienzle', 'William Ratcliff']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Machine-learning models that classify crystal symmetry from powder X-ray diffraction (PXRD) patterns are trained mostly on simulated data and tested on experimental patterns from the RRUFF archive. Each study uses its own hand-filtered RRUFF subset, its own label space (usually 230 space groups, even though powder diffraction cannot distinguish space groups within an extinction group) and flat Top-k accuracy, and few studies release checkpoints. As a result, published accuracies cannot be compared. The paper proposes a common evaluation standard and argues that evaluation choices change which conclusions are justified.

### Method
Labels are the 99 extinction groups (EGs), the equivalence classes of space groups with identical systematic absences, from a released 230→99 mapping table. RRUFF-325 is a frozen, algorithmically curated set of 325 experimental Cu-Kα RRUFF scans, resampled to an 8501-point 2θ grid (5–90°, 0.01° step) and limited to the 'usable-or-better' and 'recoverable' Rietveld-fit strata (Rwp ≤ 0.22). The models are publicly released ViT checkpoints from Baggett et al. (2026). Two of them are compared here: the 'preferred-orientation-only' checkpoint and the 'final mixed-data calibrated' checkpoint, both scored with 99-way EG outputs on the same 325 patterns.

Top-1 and Top-5 EG accuracy are compared on the same cases with exact McNemar tests. The paper also reports hierarchy-aware error summaries over wrong Top-1 predictions: hop distance on the condensed translationengleiche subgroup DAG, the fraction of errors within 2 hops, and the branch-jump fraction. These summaries are compared with paired permutation tests.

### Claim
On RRUFF-325, the preferred-orientation-only ViT checkpoint beats the final mixed-data calibrated checkpoint at Top-1 (13.54% vs. 10.46%, exact McNemar p = 0.002), while the calibrated checkpoint beats it at Top-5 (43.69% vs. 40.92%, p = 0.012); hierarchy-aware summaries do not separate the pair (paired permutation p = 0.58).

### Claim Source
Table 1, page 7 (Top-1 and hierarchy columns); Top-5 values and p-values in §6.1 text, page 8

### Metric
Extinction-group Top-1 and Top-5 accuracy (%) on 325 fixed patterns, higher is better; significance from exact two-sided McNemar tests on paired per-pattern correctness. No seeds (released checkpoints are deterministic). Bootstrap 95% CIs for the calibrated checkpoint: Top-1 10.46 [7.38, 13.85], Top-5 43.69 [38.46, 48.92] (Table 10)

### Comparison
Preferred-orientation-only ViT vs. final mixed-data calibrated ViT (both from Baggett et al. 2026), on identical RRUFF-325 inputs, at Top-1 vs. Top-5

### Falsification Criterion
Rescoring the released checkpoints on RRUFF-325 does not reproduce the reversal: either the preferred-orientation-only model does not win Top-1 with McNemar p < 0.05, or the calibrated model does not win Top-5 with p < 0.05 (or the accuracies differ materially from 13.54/40.92 and 10.46/43.69).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x430 at 0x1CBE011E480>

### Image Kind
table

### Caption
Table 1: Five-model comparison on RRUFF-325: Top-1, ≤ 2-hop locality, mean DAG distance, and branch-jump fraction, with the implied ranks under flat Top-1 versus mean DAG distance. The two ranking columns disagree on the preferred-orientation-only and final mixed-data calibrated ViT checkpoints; the 1D CNN baseline is set apart from the ViT family by its 53.8% branch-jump rate. Hierarchy columns are over wrong Top-1 predictions; matched nulls for the preferred-orientation-only and final mixed-data calibrated ViTs and the CNN are given in Table 9. Boldface marks the best value in each column and does not denote statistical significance.

### Arxiv Url
https://arxiv.org/abs/2611.01525

### Openreview Url
https://openreview.net/forum?id=snum235vrK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.01525

###  Split
train

---

## Paper 962
### Arxiv Id
2611.01692

### Title
Phase-wise MLLM Tuning for Multi-framework WebUI Code Generation

### Authors
['Haoran Ma', 'Linxiao Li', 'Chenyue Wang', 'Haochen Sui', 'Jiechao Gao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multimodal LLMs can turn a WebUI screenshot into HTML/CSS fairly well, but real projects often target React, Vue or Angular. When one model is fine-tuned on several front-end frameworks at once, the frameworks' different syntax and constraints can interfere through the shared parameters (negative transfer). The generated code then mixes syntax across frameworks (e.g. HTML class= in JSX, or Angular components without @Component) and fails to compile. The question is whether a training schedule that accounts for how similar and how gradient-compatible the frameworks are can reduce this interference.

### Method
The backbone Qwen2.5-VL-7B-Instruct is frozen. One shared adapter (r=16, alpha=32, layers 16-27) and four framework-specific adapters (r=8, alpha=16, layers 20-27; Vanilla, React, Vue, Angular) are trained on about 10.9k screenshot-code pairs built from DesignBench and WebCode2M. Before training, two pairwise signals are computed offline: heterogeneity, the normalized Jensen-Shannon divergence between distributions of normalized code (with variable names and literals suppressed), and compatibility, (1 + cos)/2 between per-framework loss gradients with respect to a zero-initialized shared adapter at layer 15, averaged over 100 batches. A partition objective (low within-phase heterogeneity, high within-phase compatibility) selects Phase 1 = {React, Vue} and Phase 2 = {Vanilla, Angular}.

Training runs phase by phase, 3 epochs per phase (batch size 32, lr 2e-4, cosine warmup). Each framework also has a fixed scalar gate on shared-adapter updates, set from its mean compatibility and heterogeneity (min-max normalized and averaged): React 0.96, Vue 0.95, Vanilla 0.49, Angular 0.00. The specific adapters update normally. The matched baseline 'Shared+Specific (no gate)' uses the same adapters trained jointly on all frameworks in a single phase with no gating. Evaluation is on the DesignBench Generation test split (about 290 samples per framework). CSR is the fraction of all test samples whose code compiles. CLIP similarity between the rendered output and the target screenshot is averaged over compiled samples only.

### Claim
On DesignBench Generation with a frozen Qwen2.5-VL-7B, phase-wise gated adapter tuning reaches average compilation success rate 0.9007 (CLIP 0.7950) vs. 0.8479 (CLIP 0.7468) for the same shared+specific adapters trained jointly without phases or gating; on Angular, CSR goes from 0.7389 to 0.8135.

### Claim Source
Table 2, page 7 (also Table 4, page 8; seed std for the full method in Table 8, page 18)

### Metric
CSR (compilation success rate over all test samples, higher is better) and CLIP similarity (over compiled samples only, higher is better), macro-averaged over 4 frameworks. Table 2 reports means over 3 seeds with no error bars. Appendix Table 8 gives std over 3 seeds for the full method only: CLIP 0.7950 ± 0.0027, CSR 0.9007 ± 0.0024. No std is given for the baseline.

### Comparison
Ours (two-phase schedule + offline-derived gates) vs. Shared+Specific (no gate, no phase), the same adapter architecture trained jointly. Also vs. Specific Adapter only (0.8359 CSR) and the ScreenCoder / EfficientUICoder systems.

### Falsification Criterion
Retraining both variants under the matched setup (same backbone, adapters, data, epochs), the phase-wise gated method's average CSR is not clearly above the joint Shared+Specific baseline's (a gap well below the reported 0.053, e.g. under about 0.01, or within seed spread), or its Angular CSR advantage disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x500 at 0x1CBE011E570>

### Image Kind
table

### Caption
Table 2: Results on DesignBench Generation task. Best results are bold; second best are underlined.

### Arxiv Url
https://arxiv.org/abs/2611.01692

### Openreview Url
https://openreview.net/forum?id=v877QpbW7u

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.01692

###  Split
train

---

## Paper 963
### Arxiv Id
2611.01846

### Title
Z-Cache: Accelerating Diffusion Transformers via Self-Reflection

### Authors
['Zegang Cheng', 'Zhikai Wang', 'Jiacheng Liu', 'Xiaobing Tu', 'Chang Zhou', 'Junjie Chen', 'Yue Ma', 'Zhiyuan Ma', 'Jinkui Ren', 'Likai Zou', 'Linfeng Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Feature caching speeds up diffusion transformers without training by computing the full network only at some denoising steps and reusing or extrapolating the cached hidden features at the steps in between. With long cache intervals the predicted features drift from the true ones, and the error builds up within each cache window, which degrades image quality and prompt fidelity. The authors observe that this error drops sharply every time a full computation is performed, which suggests using the next full-computation step to go back and correct the steps that were cached.

### Method
Z-Cache is a training-free wrapper around an existing cache predictor (TaylorSeer, SpeCa, MagCache, TeaCache). For a cache window between full-computation anchors a and b, the base predictor first forecasts the intermediate hidden features from the past anchors and the sampler runs provisional denoising steps up to b. The scheduled full computation at b is run on the provisional latent to obtain the future anchor H_b; then the same predictor is rerun with b added to the anchor set to produce a future-anchor prediction for each intermediate step. The two predictions are blended linearly, H_i = (1 - w_i) H_i^past + w_i H_i^future with w_i = (i - a)/(b - a). The provisional latents are discarded, the window is re-sampled from x_a using the blended features, and denoising continues from the reflected endpoint. No extra full-network evaluations are added; the FLOPs overhead is under 0.2% for TaylorSeer.

Evaluation (Appendix A.2.2): FLUX.1-dev, 200 DrawBench prompts at 1024x1024 with the default 50-step sampling. PSNR, SSIM and LPIPS are computed against the full 50-step FLUX.1-dev outputs for the same prompts and seeds; ImageReward is computed on image-prompt pairs. Each Base/+Z-Cache pair shares prompts, seeds and the base full-computation schedule; cache intervals are N = 6, 7, 8.

### Claim
On FLUX.1-dev with 200 DrawBench prompts at cache interval N = 6 (about 4.98x FLOPs speedup), adding Z-Cache to TaylorSeer lowers LPIPS against the full 50-step outputs from 0.4359 to 0.3914 and raises SSIM from 0.6302 to 0.6539 and PSNR from 28.84 to 29.22, at essentially the same FLOPs (745.54T vs. 746.47T); across all 12 Base/+Z-Cache pairs in Table 2, LPIPS, SSIM and PSNR improve every time.

### Claim Source
Table 2, page 7

### Metric
LPIPS (lower is better), SSIM and PSNR (higher is better) against the full 50-step FLUX.1-dev output with the same prompt and seed; ImageReward (higher is better). Means over 200 DrawBench images; no standard deviations, confidence intervals or multiple seeds reported.

### Comparison
TaylorSeer vs. TaylorSeer + Z-Cache at matched cache schedule (N = 6, 7, 8); the same pairing for TeaCache, SpeCa and MagCache.

### Falsification Criterion
Under the same TaylorSeer N = 6 schedule on FLUX.1-dev / DrawBench, TaylorSeer + Z-Cache does not lower LPIPS against full 50-step outputs (e.g. the gap is under ~0.01 or reversed), or the gain disappears at N = 8, or the gain requires noticeably more FLOPs than the base schedule.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x847 at 0x1CBE011E690>

### Image Kind
table

### Caption
Table 2: Full paired results for cache predictors on FLUX.1-dev with DrawBench. Rows are grouped by the equivalent cache interval N. Bold quality metrics indicate the better value within each Base/+Z-Cache pair; gray rows identify +Z-Cache. Parameters are abbreviated in parentheses: TeaCache uses (L), where L = rel_l1_thresh; SpeCa uses (B, D, m, M) = (base, decay, min, max); MagCache uses (T, K, R) = (th, K, retention).

### Arxiv Url
https://arxiv.org/abs/2611.01846

### Openreview Url
https://openreview.net/forum?id=18HPiP28RE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.01846

###  Split
train

---

## Paper 964
### Arxiv Id
2611.02003

### Title
MIRA: Mutual Information guided calibration for Reliable Test-Time Adaptation

### Authors
['Hyeongyu Kim', 'Mingyeong Jang', 'Youngjun Song', 'GeonHui Han', 'Dosik Hwang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Test-time adaptation (TTA) updates a deployed classifier on unlabeled target data under distribution shift, usually by minimizing the entropy of its own predictions (TENT and successors). Entropy minimization treats confidence as reliability, so under severe shift it can reinforce confident errors and leave the model miscalibrated. Uncertainty-aware TTA methods exist but usually need ensembles, repeated full-network stochastic passes, or posterior fitting on source data, which conflicts with cheap, source-free online deployment.

### Method
MIRA keeps the backbone forward pass deterministic and perturbs only the last-layer classifier: for each target batch it caches features h_i, then samples K = 300 perturbed classifiers W + σ A_B ⊙ ε_W, b + σ a_B ⊙ ε_b with ε ~ N(0, I), where A_B and a_B are a fixed He-style scale sqrt(2/D) times a feature-wise factor from the batch's mean absolute feature (clipped to [0.25, 4]). For each candidate σ in a fixed 16-point grid (1e-5 to 5), using the same noise across σ, it computes batch-mean mutual information M(σ) = H(mean p) − mean H(p) and top-1 agreement A(σ); it selects the smallest σ with M(σ) ≥ min M + α(max M − min M) and A(σ) ≥ ρ (α = 0.03, ρ = 0.90; fall back to the MI condition alone, with log-linear interpolation between grid points).

With fresh samples at σ*, each sample gets a stop-gradient weight w_i = Norm(w_i^MI · w_i^conf), where w_i^MI is a softmax over −(MI_i − mean MI)/τ (τ = 0.25) scaled to unit batch mean and w_i^conf is the max mean-predicted probability normalized to unit mean. The loss is mean_i w_i (HE_i + γ EH_i) with γ = 1, applied to the parameters TENT adapts (normalization affine parameters); predictions are the Monte Carlo mean. For the claimed comparison, both TENT and MIRA_TENT use the AugMix ResNeXt on CIFAR-100-C, 15 corruptions at severity 5, 10,000 shuffled images per corruption, batch size 64, SGD lr 1e-3 with momentum 0.9, model reset between corruptions, identical ordered streams, seeds 1, 2, 3; metrics are macro-averaged over corruptions (ECE with 10 equal-width bins).

### Claim
On CIFAR-100-C (15 corruptions, severity 5) with the AugMix ResNeXt, attaching MIRA to TENT raises accuracy from 67.84 ± 0.05% to 68.69 ± 0.15% and lowers ECE from 0.0693 to 0.0452 and NLL from 1.2547 to 1.1940; on ImageNet-C with ResNet-50 the same pairing raises accuracy from 36.62 ± 0.12% to 39.45 ± 0.14% and lowers ECE from 0.0478 to 0.0361.

### Claim Source
Table 2, page 9 (SDs for MIRA_TENT in Table 12, page 17)

### Metric
Top-1 accuracy (%, higher is better), ECE and NLL (lower is better), macro-averaged over 15 corruptions; ± is the sample SD over 3 seeds, reported for accuracy only in Table 2 (MIRA_TENT ECE SD is 0.0007 on CIFAR-100-C and 0.0022 on ImageNet-C per Table 12; no ECE/NLL SDs for TENT)

### Comparison
TENT vs. TENT + MIRA (MIRA_TENT) with matched model, optimizer, learning rate, batch size, streams and seeds

### Falsification Criterion
Re-running both methods on CIFAR-100-C / ResNeXt with the stated protocol and 3 seeds, MIRA_TENT's mean accuracy is not higher than TENT's by more than ~0.3 points (about 2 SDs), or its mean ECE is not clearly below TENT's (e.g. less than 0.01 lower).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=819x413 at 0x1CBE011E6F0>

### Image Kind
table

### Caption
Table 2: Plug-and-play evaluation: three-run means with accuracy ± SD. SDs for all metrics of MIRA_TENT are reported in Table 12. Bold: best accuracy, ECE, and NLL per dataset. Protocols: Appendix D.1–D.2.

### Arxiv Url
https://arxiv.org/abs/2611.02003

### Openreview Url
https://openreview.net/forum?id=ujUYtJK5LG

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.02003

###  Split
train

---

## Paper 965
### Arxiv Id
2611.02086

### Title
Reduced Cost Influence Functions for Predict-then-Optimize under Noisy Data

### Authors
['William Zhang', 'Saurabh Amin', 'Georgia Perakis']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In predict-then-optimize pipelines, a regression model predicts the cost vector of a downstream linear program, and the quality that matters is the regret of the resulting decision rather than the prediction error. When part of the training labels is corrupted, ordinary least-squares fitting can push predictions across optimality-cone boundaries and flip decisions. The paper assumes a large noisy training set plus a small clean validation set, and asks how to reweight the training data so that downstream decisions become more robust, without changing the predictor or the LP solver.

### Method
A reduced cost influence function (RCIF) is the first-order change in the reduced cost s_k(ĉ_v, B_v) = δ(B_v,k)ᵀ f_θ(z_v) at a validation point when a training point is upweighted: RCIF = δ(B_v,k)ᵀ ∇_θ f(z_v) I_θ(w_j), where I_θ is the standard influence function −H⁻¹∇ℓ. For each validation point, B_v is the optimal basis under the predicted cost. The point is 'correct' (σ_v = +1) if its true cost lies in the same optimality cone and 'incorrect' (σ_v = −1) otherwise. In the directed score Ψ^D_j = (1/m) Σ_v σ_v RCIF_{k*_v}, k*_v is the nonbasic direction with the smallest normalized reduced cost; for incorrect points the choice is restricted to directions where the true cost violates optimality (s_k(c_v,B_v) < 0).

Iterative Exp. Directed converts the accumulated scores into weights p_j ∝ exp(λ Σ_t Ψ_j^(t)) with λ = 0.05, refits a weighted least-squares linear predictor, and repeats for τ = 5 rounds. The clean validation set is folded into the final fit for all training-data methods. In the shortest-path experiment, PyEPO generates a 4×4 grid shortest-path problem (northwest to southeast corner) with feature dimension 30, polynomial degree 1, 400 train, 100 validation and 200 test points. A fraction β = 0.2 of the training labels gets added isotropic Gaussian noise (covariance 4I), and test regret is measured on clean test data.

### Claim
On PyEPO 4×4-grid shortest path with a linear least-squares predictor and 20% Gaussian-corrupted training labels, Iterative Exp. Directed RCIF reweighting reaches mean test regret 0.9437 ± 0.0172 over 100 seeds. This is lower than unweighted ERM (1.0029 ± 0.0169), validation-only ERM (0.9989 ± 0.0181), SPO+ Finetune (1.0042 ± 0.0176) and SPO Influence Weight (0.9560 ± 0.0158), with paired p < 0.048 against every method.

### Claim Source
Table 1 (Shortest Path column), page 9

### Metric
Mean normalized test regret over 100 seeds (lower is better). The paper does not define ±; with 100 seeds it is most likely the standard error of the mean. Significance is from two-sided paired Wilcoxon signed-rank tests over seeds.

### Comparison
Iterative Exp. Directed (RCIF) vs. Unweighted ERM, RC Weight, Validation Only, SPO Influence Weight (influence-based reweighting with the SPO+ subgradient instead of reduced-cost directions), SPO+ Val Only and SPO+ Finetune, all on the same data, seeds and folded-in validation set

### Falsification Criterion
Over 100 seeds in the same shortest-path setting, Iterative Exp. Directed's mean regret is not lower than unweighted ERM's by clearly more than the ± (e.g. the gap is under ~0.03, versus the reported 0.059), or the paired test against SPO Influence Weight is not significant, or SPO Influence Weight has lower mean regret.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x411 at 0x1CBE011E8A0>

### Image Kind
table

### Caption
Table 1: Mean test regret over 100 seeds under random LP setting, shortest path setting with a linear upstream, and shortest path setting with a neural-network upstream. Best per column in bold.

### Arxiv Url
https://arxiv.org/abs/2611.02086

### Openreview Url
https://openreview.net/forum?id=CiBySOXzK9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.02086

###  Split
train

---

## Paper 966
### Arxiv Id
2611.02174

### Title
Beyond Unit-Circle Eigenvalues: Invariant Bases for Stable State Space Dynamics

### Authors
['Jiaqian Zhu', 'Yang Zhang', 'Junhua Ding', 'Xiaowei Yu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Diagonal state space models advance a latent state by applying the same diagonal transition at every step, so over a long autoregressive rollout any quantity the transition does not preserve drifts. Existing stabilisation methods (LRU-style or unitary recurrences) put every eigenvalue on the unit circle. That keeps the latent norm fixed, but it does not keep summed quantities such as total mass or linear momentum fixed, because whether a sum is preserved depends on the eigenvectors (the modal basis), not only the eigenvalues. For learned physics simulators this means a model can be numerically stable while still violating a basic conservation law.

### Method
The Kronecker-Cayley transition (KC) splits the latent z into N object subspaces of width m. At each step a small MLP maps (||z_i - z_j||^2, action) to one symmetric scalar coupling w_ij per object pair. The couplings are placed in a graph Laplacian L (L_ij = -w_ij, L_ii = sum_k w_ik), so L has zero row sums. The generator is H = L ⊗ I_m and the step is the Cayley transform z_{t+1} = (Cay(L) ⊗ I_m) z_t, with Cay(L) = (I + iL/2)^{-1}(I - iL/2). It is computed through an N x N eigendecomposition and is diagonal in the eigenbasis of L. Zero row sums put the uniform vector in the eigenvalue-1 mode, so the sum over subspaces (1^T ⊗ I_m) z is preserved exactly at every parameter value. A tied linear read-out maps the physical linear momentum onto this zero mode.

For the N-body test, the charged (N = 5, 3D), gravitational (N = 10, 3D) and spring (N = 5, 2D) systems of the EGNN benchmark (3000/2000/2000 split) are encoded by a per-particle MLP encoder into subspaces of width m = 8, and decoded by a tied per-particle linear decoder. Training uses Adam at 1e-3, batch 32 and 200 epochs. Every transition shares this encoder and decoder. Baselines: level B (diagonal with unit-modulus eigenvalues), level C (B plus one mode per object fixed at 1 in the coordinate basis), a free diagonal, an LRU-style recurrence, and KC with an unconstrained decoder (KC-fd). Models are rolled out for T = 1000 steps in float32, and drift is |Q(T) - Q(1)| measured from the first decoded frame.

### Claim
On the EGNN charged, gravity and spring N-body systems at T = 1000 rollout steps, KC's linear-momentum drift is 2.2e-6, 3.6e-6 and 1.6e-6 (absolute units). Every diagonal baseline sharing the same encoder and tied decoder, and KC with an unconstrained decoder, drifts by 1.25 to 1.9e4; the best of them is level C at 2.66 (charged) and 3.92 (gravity) and level B at 1.25 (spring).

### Claim Source
Table 20, page 30 (per-seed values in Table 23, page 31)

### Metric
Absolute drift of total linear momentum between the first decoded frame and step 1000, lower is better; geometric mean over seeds 42, 43, 44 (over the finite seeds for the free diagonal). No ± is reported; per-seed values are in Table 23.

### Comparison
KC vs. level B (unit-modulus diagonal), level C, free diagonal (level A), LRU-style recurrence (all with KC's per-particle encoder and tied decoder) and KC with an unconstrained decoder

### Falsification Criterion
Retrained on the EGNN N-body systems, KC's linear-momentum drift at T = 1000 is not several orders of magnitude below that of the level B / level C / LRU baselines (e.g. KC drifts above ~1e-3 on any system, or a unit-modulus diagonal baseline with the same tied decoder also stays near 1e-5).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x372 at 0x1CBE011E900>

### Image Kind
table

### Caption
Table 20: N-body conservation at T = 1000, seeds 42 to 44. Drift in absolute units, geometric mean over the seeds that stayed finite. An asterisk marks a row where the free diagonal left the axis on one seed.

### Arxiv Url
https://arxiv.org/abs/2611.02174

### Openreview Url
https://openreview.net/forum?id=rsTdJke80K

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.02174

###  Split
train

---

## Paper 967
### Arxiv Id
2611.02413

### Title
A Scientific Claim Stability Framework for Evaluating MRI Morphometry Pipelines

### Authors
['Duy-Cat Can', 'Dang-Duat Tran', 'Anh-Khang Nguyen', 'Bao Tran', 'Trung-Hieu Do', 'Van T Nguyen', 'Duy-Thanh VU', 'Oliver Y Chén', 'Hoang-Quynh Le']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Structural MRI morphometry pipelines (FreeSurfer, FastSurfer, SPM/CAT12) turn brain scans into region-of-interest (ROI) measurements that are used to support scientific statements such as 'Alzheimer's disease is associated with lower temporal cortical volume'. Pipelines are usually compared on measurement agreement, segmentation accuracy or downstream prediction. Two pipelines can agree closely on those measures yet point to different brain regions as the evidence for a conclusion. The paper proposes evaluating pipelines at the level of the scientific claims they support.

### Method
For each analysis setting (dataset, pipeline, feature family, atlas, target, covariates), the framework fits ROI-wise OLS models x_ij = a_j + b_j*y_i + z_i'g_j + e_ij, where x_ij is the morphometric value of region j for scan i, y is the target (CN vs. AD, CN vs. MCI, MMSE or age) and z the primary covariates (age, sex, education, intracranial volume, as applicable). The signed coefficient for each region gives an evidence vector e. The support set S_k is a hybrid of BH-FDR-significant regions and a top-k (k = 20) fallback by |e|.

Experiment E4 compares FreeSurfer 8 and FastSurfer cortical (68 matched ROIs) and subcortical (64 matched ROIs) volumes on identical ADNI baseline scans (798 scans in the FastSurfer view) for 4 targets, giving 8 pairs. For each pair it computes evidence concordance (EC: Spearman correlation of the two evidence vectors over matched ROIs), support overlap (SO: Jaccard of the two support sets) and direction retention (DR: fraction of source-support regions whose sign is preserved). Table 2 reports medians over the 8 pairs under the primary specification and under cumulative extra covariates on an acquisition-complete subset.

### Claim
On ADNI baseline scans with primary covariates, FreeSurfer 8 and FastSurfer volume features give highly concordant ROI evidence (median Spearman EC 0.903 over 8 target/feature pairs) but nearly disjoint top-20 support regions (median Jaccard SO 0.098, direction retention 0.546).

### Claim Source
Table 2, page 9 (per-pair values in Tables F6, F8, F9, pages 39-41)

### Metric
Median across 8 comparisons of evidence concordance (Spearman, higher = more agreement), support overlap (Jaccard, higher = more agreement) and direction retention. No error bars in Table 2; Table F9 gives per-pair paired-bootstrap 95% percentile intervals (300 resamples), with EC lower limits 0.760-0.912 for 7 pairs and SO intervals as wide as [0.000, 0.667].

### Comparison
FreeSurfer 8 vs. FastSurfer cortical and subcortical volumes, same scans, targets (CN-AD, CN-MCI, MMSE, age) and design matrix; EC vs. SO within the same comparison.

### Falsification Criterion
Re-running E4 with the stated specification gives median support Jaccard comparable to the evidence concordance (e.g. SO above about 0.5), or median EC well below 0.85, so that the 'high concordance but low support overlap' gap disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x355 at 0x1CBE011E9F0>

### Image Kind
table

### Caption
Table 2: E4 sensitivity to sample selection and covariate adjustment (medians across eight FreeSurfer 8–FastSurfer claim-family comparisons). EC: evidence concordance (Spearman); SO: support overlap (Jaccard); DR: direction retention over source-support regions.

### Arxiv Url
https://arxiv.org/abs/2611.02413

### Openreview Url
https://openreview.net/forum?id=WgIesR9ByR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.02413

###  Split
train

---

## Paper 968
### Arxiv Id
2611.02632

### Title
Susceptibilities for Neural Networks Learning from Physical Data

### Authors
['Rohan Hitchcock', 'Gary W Delaney', 'Jonathan H Manton', 'Richard Scalzo', 'Jingge Zhu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
When a neural network is trained on data from a physical system, the data distribution often depends on a physical parameter, such as the site-occupation probability in percolation. Susceptibilities come from singular learning theory and were proposed by Baker et al. (2025). They measure how a network's posterior-averaged loss responds to a perturbation of such a parameter of the data distribution. The paper asks whether susceptibilities can tell a practitioner which parts of the data are most useful for learning a given capability. If they can, they would be a tool for choosing training data.

### Method
The data are percolating configurations on a 16x16 lattice. Each site is occupied independently with probability h, and a sample is kept only if an occupied cluster connects the bottom row to the top row (rejection sampling). The model is a 15M-parameter causal transformer (8 layers, width 256, 4 heads, 2D RoPE) whose inputs per site are the site coordinates, the occupation status and h. It is trained autoregressively with binary cross-entropy on a mixture of h values in [0.35, 0.6] (AdamW, batch 64, 262,144 steps of fresh data, peak learning rate 5e-4 with cosine decay). Using SGLD-style sampling around training checkpoints, the authors estimate a masked susceptibility chi_crit(h). It is restricted to the loss at critical sites, which are sites that must be occupied for the state to percolate. chi_crit(h) is positive and decreases with h throughout training (Figure 2). The authors read this as a prediction that small-h data makes percolation easier to learn.

To test this prediction, they retrain the same model with the mixing density u(h) proportional to exp(alpha*h) on [0.35, 0.6], with alpha from -16 (biased toward small h) to +16 (biased toward large h). Percolation ability is measured at each checkpoint on 16,384 samples from the uniform mixture. The model is given the bottom 8 rows of each sample as a prompt and generates the top 8 rows, and the score is the mean height of the tallest occupied cluster. A score of 16 means the model always generates percolating states; filling in the top rows with iid Bernoulli draws scores about 11.75.

### Claim
Models trained on data biased toward small h (alpha = -16, -8) learn to generate percolating states earlier: their mean generated max-cluster height jumps from about 12.5 to about 14 at roughly 3-5k training steps. Models biased toward large h (alpha = +8, +16) make the same jump only at about 8-15k steps.

### Claim Source
Figure 3, page 7

### Metric
Mean maximum cluster height (rows spanned by the tallest occupied cluster) in the generated top half, over 16,384 prompts from the uniform h-mixture. Higher is better; the maximum is 16. Plotted against training step on a log scale. No seeds, error bars or confidence intervals are reported. The values below are read off the plot and are approximate.

### Comparison
The same architecture and training recipe, retrained on h-mixtures with u(h) proportional to exp(alpha*h): alpha < 0 (biased toward small h) vs. alpha > 0 (biased toward large h), with a near-uniform alpha in between

### Falsification Criterion
With several seeds per alpha, the training step at which the mean max-cluster height first exceeds about 13.5 is not consistently earlier for alpha = -16/-8 than for alpha = +8/+16. For example, the claim fails if the seed-to-seed spread in that step is as large as the gap between the alpha < 0 and alpha > 0 groups.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x766 at 0x1CBE011EBA0>

### Image Kind
figure

### Caption
Figure 3: Biasing the training data towards smaller values of h makes learning percolation easier. We retrain the model with different training datasets parametrised by α and track the mean maximum cluster height generated by the model as a downstream measure of to what degree the model has learned percolation. When the dataset is biased toward small h (α < 0) the model learns percolation faster than when the dataset is biased towards large h (α > 0). For reference, we show the mean maximum cluster height when the model is replaced with a random Bernoulli model (baseline) and the optimal value for a model which always generates percolating configurations (optimal).

### Arxiv Url
https://arxiv.org/abs/2611.02632

### Openreview Url
https://openreview.net/forum?id=JqmNxWsIQE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.02632

###  Split
train

---

## Paper 969
### Arxiv Id
2611.03143

### Title
Visual-to-Executable Procedural Reconstruction of Buildings.

### Authors
['Zichong Zhu', 'Zhihao Liu', 'Andrei Sharf', 'Zhanglin Cheng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Procedural (shape-grammar) models of buildings, such as CGA programs, are compact, editable and reusable, but writing them by hand needs expert effort. Recovering such a program from a single in-the-wild photograph is hard: valid programs are non-unique, must obey strict grammar rules to execute, and photos have perspective distortion and occlusion. Asking a general LLM/VLM to write the low-level program directly is the obvious shortcut, but the generated code often fails to execute.

### Method
The framework splits reconstruction into two levels. A fine-tuned Qwen-VL-7B predicts a Global Structure Layout Tree (a YAML split-and-repeat hierarchy of floors and tiles) from the facade crop and a SAM3 mask, and revises it for up to 2 rounds by rendering the tree into a schematic and comparing it with the image (visual-symbolic reflection). For each representative tile (window-like or entrance-like), a component predictor with CLIP + DINOv3 visual streams and a language decoder generates a YAML 'component parameterization' (arch presence/style, sill, grid rows/columns, frame, stairs, door hardware, etc.). A custom deterministic compiler turns the layout tree and the component YAML into executable CGA rules.

Table 3 compares three tile-level strategies on the same tile crops: (1) Direct Code, where Gemini 3.1 Pro Preview is prompted to write low-level CGA component code from the tile image; (2) Direct Middle Code, where Gemini 3.1 Pro Preview is prompted to output the structured component-parameterization YAML, which is then compiled by the same deterministic compiler; (3) Ours, the fine-tuned CLIP+DINOv3 predictor producing the same YAML. Execution success is the fraction of outputs that compile and run; attribute accuracy is exact match against annotated preset labels and is only defined for the two YAML-producing methods.

### Claim
For tile-level procedural component generation, producing a structured component-parameterization YAML that is deterministically compiled gives execution success of 0.95 (Gemini 3.1 Pro Preview, prompted) and 0.98 (fine-tuned predictor), versus 0.68 when Gemini 3.1 Pro Preview writes low-level CGA code directly.

### Claim Source
Table 3, page 9

### Metric
Execution success rate (fraction of generated tile programs that execute; higher is better). Attribute exact-match accuracy is also reported. Single numbers, no error bars, seeds, or test-set size reported for this table.

### Comparison
Direct low-level CGA code generation by Gemini 3.1 Pro Preview vs. structured middle-code (YAML) generation by the same model and by the authors' fine-tuned CLIP+DINOv3 predictor, all followed by execution

### Falsification Criterion
With a comparable component schema and compiler, prompting the same frontier VLM to emit structured attributes does not raise execution success by a large margin (e.g., by less than ~0.15 absolute) over prompting it to emit raw CGA component code on the same tile crops; or direct CGA code generation already executes on ~0.9 or more of tiles.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x216 at 0x1CBE011ECC0>

### Image Kind
table

### Caption
Table 3: Comparison of tile-level procedural generation strategies. Attribute accuracy is reported only for methods that explicitly predict tile-level structured attributes.

### Arxiv Url
https://arxiv.org/abs/2611.03143

### Openreview Url
https://openreview.net/forum?id=6RJyjobUEW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.03143

###  Split
train

---

## Paper 970
### Arxiv Id
2611.03592

### Title
Evaluating Uncertainty Calibration in Probabilistic Time Series Foundation Models

### Authors
['Thomas Decker', 'Volker Tresp']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Time series foundation models (TSFMs) such as Chronos, Moirai, TimesFM and Sundial are used zero-shot for probabilistic forecasting, and their quantiles or prediction intervals are only useful if they are calibrated: a predicted 10% quantile should be exceeded 90% of the time. Prior calibration evaluations of TSFMs pool all forecast steps and instances into one coverage score, which can hide errors that differ across horizons or across the model's own predicted values. Post-hoc recalibration (relabeling quantile levels with a monotone map fitted on held-out data) is a cheap fix, but it is unclear which kinds of miscalibration it actually removes.

### Method
The authors define a hierarchy of calibration errors on the quantile grid {0.1, ..., 0.9}: PCE_pool (coverage error after pooling all horizons and instances), PCE_avg (coverage error computed per horizon step, then averaged), and QCE_avg (quantile-conditioned error per horizon, estimated by isotonic regression of the coverage indicator on the predicted quantile value, then averaged). They prove PCE_pool <= PCE_avg <= QCE_avg and show that a single global relabeling map can drive PCE_pool to zero but cannot push PCE_avg below half the horizon gap. 14 TSFMs are run zero-shot on the short-term task of GIFT-Eval; sampling models use 100 sample paths.

For recalibration, each of 42 GIFT-Eval configurations with at least 50 forecast windows is split chronologically: the earliest 20% of windows of every series are used to fit one non-decreasing level map (isotonic recalibration IR, KDE, or Platt scaling PS), pooled over horizons, and all metrics are computed on the remaining later 80% of windows before and after recalibration (series with a single window instead use a random 20% of series). Table 3 reports, per model, the relative change of the mean error over the 42 configurations.

### Claim
With isotonic recalibration fitted on the earliest 20% of forecast windows, Chronos-T5-Small's mean calibration error on the later windows of 42 GIFT-Eval configurations drops by 60.4% for PCE_pool but only 38.5% for PCE_avg and 31.1% for QCE_avg; the same ordering holds for Chronos-Bolt-Small (-24.5%, -8.9%, -6.8%), and for all 14 models the IR reduction in PCE_pool exceeds that in PCE_avg.

### Claim Source
Table 3, page 10

### Metric
Relative change of each model's mean calibration error (PCE_pool, PCE_avg, QCE_avg) over 42 dataset configurations, after vs. before recalibration on the same test windows; negative is improvement. No ± reported (Table 8 gives standard errors across datasets for the raw, un-recalibrated errors only, e.g. Chronos-T5-Small PCE_pool 0.1035 ± 0.0112).

### Comparison
Each model's calibration errors on the chronological test windows before vs. after post-hoc relabeling (IR, KDE, PS); and the size of the reduction across the three metrics of the hierarchy

### Falsification Criterion
For Chronos-T5-Small with IR, the relative reduction of PCE_pool is not clearly larger than that of PCE_avg and QCE_avg (e.g. PCE_avg falls by about as much as PCE_pool), or the reduction in PCE_pool is far from ~60% (e.g. below 40%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x736 at 0x1CBE011EDB0>

### Image Kind
table

### Caption
Table 3: Relative change of the calibration errors after post-hoc recalibration under the chronological split, i.e., the change of each model's mean error over the 42 dataset configurations. Negative values are improvements, and bold numbers mark the best recalibration method for each model and metric. With a single exception, all errors decrease, but the gains are largest for PCE_pool and decrease for PCE_avg and QCE_avg, highlighting again that recalibration via CDF relabeling mainly targets probabilistic miscalibration.

### Arxiv Url
https://arxiv.org/abs/2611.03592

### Openreview Url
https://openreview.net/forum?id=t3VdYykgSV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.03592

###  Split
train

---
