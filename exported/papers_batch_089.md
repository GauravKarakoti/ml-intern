# NeurIPS 2026 Papers — Batch 89

## Paper 881
### Arxiv Id
2610.16644

### Title
Learning Deployable Causal Action Geometry under Temporal Non-Stationarity

### Authors
['Changjian Liu', 'Tianyu Wang', 'Yuwei Xu', 'Xiaoxuan Deng', 'Zhilin Zhang', 'Yong Gao', 'Chuan Yu', 'Jian Xu', 'Bo Zheng']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Platforms that set continuous actions such as prices or budgets learn response curves from logged time series, but demand, traffic and policies drift over time. A model fitted to pooled historical data can absorb these drifting baselines into the action-response surface and so rank actions wrongly for future periods, even when it fits past outcomes well. The paper argues that a fully stable future response law is not identifiable, and proposes to learn only the part needed for decisions: the shape of the response across actions after removing period-specific level and amplitude changes.

### Method
The target, 'deployable causal action geometry', is the action-response shape left after anchoring at a reference action a0 on a link scale (identity removes additive shifts, log removes multiplicative shifts) and profiling out a positive per-period scale factor. Estimation is honest and two-stage: Stage I builds cross-fitted orthogonal (doubly robust, kernel-localized) pilot estimates of the anchored responses per period on a pilot sample; Stage II, on an independent selection sample, chooses the link, representation and shape by minimizing a normalized profiled geometry loss. The deployed rule picks the action that maximizes the selected shape; the selected geometry is refitted on separate refit data.

For the claim, the authors use the Dominick's orange-juice panel from bayesm 3.1-7 (deal=0, feat=0; action = price per ounce over its trailing 13-week median, a0 = 1), keep the real histories, prices and temporal design, and simulate only the outcome. In setting A the noiseless response is 4.0 + 1.2 tanh(eta_t(H)) + s_t(H) rho*(u(H), a), i.e. exact persistence of the shape on the identity scale with drifting level and amplitude; Gaussian noise with SD equal to 0.20 times the response SD is added. Four expanding-window chronological folds are used (first: train weeks 53-91, validate 92-104, test 105-117), with the 83 stores split into 42 pilot, 21 selection and 20 refit stores. Representations are brand-based or history-clustered (11/22/33 cells), the action grid has 31 points in [0.85, 1.15], and the metric is normalized regret of the recommended action against the true noiseless curve on test rows.

### Claim
In the Dominick's semi-synthetic setting with exact additive persistence (A), the proposed estimator attains true future NRegret 0.123 (0.007), about half that of the best baseline, time-aware pooled prediction at 0.248 (0.008), and of pooled prediction at 0.259 (0.008).

### Claim Source
Table 10, page 32 (Appendix H.3)

### Metric
Mean true future normalized regret (NRegret, lower is better) over 10 seeds x 4 chronological folds; the number in parentheses is described only as 'reported uncertainty' (likely a standard error, not stated).

### Comparison
Ours vs. pooled predictive model, time-aware pooled model, VCNet and Causal Transformer, all trained on the same folds and evaluated against the same noiseless response surfaces.

### Falsification Criterion
In setting A, the time-aware pooled or pooled baseline reaches NRegret within the reported uncertainty of the proposed method, or the proposed method's NRegret is not clearly below about 0.24.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x311 at 0x1CBE00D8D40>

### Image Kind
table

### Caption
Table 10: Semi-synthetic evaluation on Dominick's. Each entry reports mean true future NRegret (reported uncertainty in parentheses); lower is better. A and M denote exact additive and log-linked persistence. V averages over four levels of action-dependent shape drift.

### Arxiv Url
https://arxiv.org/abs/2610.16644

### Openreview Url
https://openreview.net/forum?id=E0O9X7qd9h

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.16644

###  Split
train

---

## Paper 882
### Arxiv Id
2610.16892

### Title
Barycentric Guidance: Turning Foundation Image Editors into Continuous Affective Controllers

### Authors
['Harvey Mannering', 'Zhiwu Huang', 'Adam Prugel-Bennett']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
The valence-arousal (VA) model describes emotion as a point in a continuous 2D plane (unpleasant to pleasant, calm to excited). VA-based image editing should move an image's expression or mood to any target VA point while keeping identity and background fixed. Existing VA editors (e.g. GANmut, EmoStyle) are trained per domain and cover rare VA regions such as low arousal or high-arousal negative states poorly. Foundation image editors (FLUX, Qwen Image Edit) make high-quality discrete emotion edits, but interpolating their text prompts gives poorly calibrated, abrupt changes, so they do not give continuous VA control out of the box.

### Method
Barycentric Guidance is training-free. A 2D triangle mesh is built over the VA plane whose vertices are discrete emotion anchors (for faces: AffectNet mean VA locations of basic emotions, plus excited, sleepy and serene). For a target (v, a), the enclosing (or nearest) triangle is found and barycentric weights (w1, w2, w3) are solved. Instead of interpolating text embeddings, the editor's denoiser outputs for the three anchor prompts ('Change this persons facial expression to be <emotion> while maintaining the same facial features, composition, lighting, and camera angle') are combined as sum_i w_i D(x_t, y_i), combined with CFG (w_cfg = 4.0) whose scale is increased with VA magnitude (w*_cfg = 1 + (w_cfg - 1) sqrt(v^2 + a^2)).

For faces, an optional geometry step first generates the three anchor edits (30 steps each), morphs them using face landmarks weighted by the barycentric weights, then restarts diffusion from step 10 of 30 (SDEdit style) with Barycentric Guidance (180 NFEs per image in total). The backbone is FLUX.2-dev. Evaluation: for each source image a 10x10 grid of target VA values uniformly spaced in [-1, 1] is edited, VA of each output is predicted with EmotiEffLib, and RMSE between predicted and target VA is reported. Baselines are EmoStyle (StyleGAN latent editing, trained on FFHQ, default repo config) and GANmut (retrained on AffectNet; no RMSE because it uses polar coordinates).

### Claim
On facial expression editing over a 10x10 grid of target VA values, Barycentric Guidance on FLUX.2-dev reaches lower VA-target RMSE than EmoStyle on all three datasets: 0.433 vs. 0.610 (AffectNet), 0.418 vs. 0.568 (FFHQ), and 0.412 vs. 0.550 (CelebA-HQ).

### Claim Source
Table 2, page 7

### Metric
RMSE between EmotiEffLib-predicted VA and target VA (lower is better). Single numbers; no std, seeds or confidence intervals are reported.

### Comparison
Barycentric Guidance (FLUX.2-dev, with scaled CFG and face morphing) vs. EmoStyle, the strongest VA-editing baseline with a reported RMSE, on the same source datasets and the same VA grid and VA predictor

### Falsification Criterion
With EmotiEffLib as the VA predictor and the same 10x10 VA grid, Barycentric Guidance's RMSE is not clearly below EmoStyle's (e.g. the gap is under about 0.05, or it reverses) on any of the three datasets.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x447 at 0x1CBE00D8E60>

### Image Kind
table

### Caption
Table 2: Facial Expression Editing comparison with other VA editing models. We treat Entropy, VA Std, RMSE, and S*_2D as the primary controllability metrics. †: The method does not control VA directly; instead, it approximates VA editing using polar coordinates to steer emotion.

### Arxiv Url
https://arxiv.org/abs/2610.16892

### Openreview Url
https://openreview.net/forum?id=Nx9IIc3xpv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.16892

###  Split
train

---

## Paper 883
### Arxiv Id
2610.17014

### Title
MAGNET: Manifold-Aware Graph Diffusion Network for Connectome Generation

### Authors
['Protyay Dey', 'Ayush Roy', 'Hyuna Cho', 'Won Hwa Kim', 'Vishnu Lokhande']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Resting-state functional connectomes are correlation matrices between brain regions, used for biomarker discovery and cohort analysis. A conditional generator of connectomes could augment small neuroimaging datasets, but its samples must be valid correlation matrices (symmetric, positive definite, unit diagonal) and must also land in the right class-conditional region. Prior manifold-aware generators such as DiffeoCFM (flow matching in a normalized-Cholesky pullback chart) guarantee validity, but the authors argue that validity alone does not recover the class-conditional structure, especially when coarse binary labels (control vs. patient) merge heterogeneous subgroups.

### Method
MAGNET runs diffusion in the normalized-Cholesky chart: a correlation matrix C = LL^T is mapped to the strict lower triangle of diag(L)^-1 L, standardized with training statistics, and decoding inverts the map and renormalizes, so every sample is a valid correlation matrix. The denoiser reshapes the noisy chart vector into a symmetric zero-diagonal d x d matrix and treats each row as an ROI token, adding learned ROI positional, timestep, subtype and bridge embeddings, then applies a 4-layer pre-norm Transformer (hidden 128, 4 QK-normalized heads, GeGLU width 512) and a row-wise projection plus symmetrization back to chart coordinates. Three controllers are added: class-anchored conditioning (per-class diagonal GMM in chart space with K chosen by BIC, giving subtype tokens), an amortized structural bridge (a small predictor of 16-d spectral/connectivity summaries, trained to match a teacher target from subtype atoms), and relevance-preserving corruption (per-coordinate forward noise variance reduced early in diffusion for coordinates where conditional and unconditional denoiser outputs differ). Loss = diffusion loss (min-SNR weighted) + 0.1 bridge loss + 0.1 spectral loss. Sampling uses 6 DDIM steps with an orthogonalized, tanh-saturated classifier-free guidance at gamma = 1.5, followed by class-wise affine calibration of the latent fit on the training split.

For Table 4, the setting is a quality-controlled 831-scan ABIDE cohort (CPAC preprocessing, band-pass filtering, no global signal regression) with binary labels (control vs. autism), parcellated with AAL116 or CC200, evaluated over 10 group-aware train/validation splits (10% validation). Baselines (DiffeoCFM, DiffeoGauss, TriangCFM, TriangDDPM, GDSS-proj) use the same splits and preprocessing, and the flow baselines use matched 6-point ODE grids. Class-conditional fidelity is alpha-Precision, beta-Recall and their harmonic mean alpha,beta-F1 (Alaa et al. 2022) of generated vs. held-out real connectomes; CAS utility is a logistic regression on tangent-space features of generated samples, tested on real validation connectomes.

### Claim
On ABIDE (831 scans, 10 group-aware splits), MAGNET reaches alpha,beta-F1 0.69 ± 0.05 vs. 0.59 ± 0.05 for DiffeoCFM with the AAL116 atlas, and 0.66 ± 0.06 vs. 0.58 ± 0.03 with the CC200 atlas, the best of all generators on both atlases.

### Claim Source
Table 4, page 10

### Metric
alpha,beta-F1 (harmonic mean of alpha-Precision and beta-Recall, higher is better); ± is the standard deviation across 10 train/validation splits. alpha-Precision, beta-Recall, CAS ROC-AUC/F1 and sampling time are also reported.

### Comparison
MAGNET vs. DiffeoCFM (strongest baseline), plus DiffeoGauss, TriangCFM, TriangDDPM and GDSS-proj, all under the same splits, preprocessing and a 6-step sampling budget; Real Data row is a split-vs-split oracle.

### Falsification Criterion
On ABIDE with AAL116 or CC200 under the same 10-split protocol, MAGNET's mean alpha,beta-F1 does not exceed DiffeoCFM's by more than about one split standard deviation (e.g. AAL116 margin below ~0.05), or DiffeoCFM matches or beats MAGNET.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x608 at 0x1CBE00D8EC0>

### Image Kind
table

### Caption
Table 4: Generalization to higher-resolution ABIDE parcellations. We evaluate MAGNET and the competing generators on AAL116, an anatomically defined 116-region atlas, and CC200, a functionally derived parcellation with approximately 200 regions. Both settings use the same quality-controlled 831-scan ABIDE cohort and 10-split group-aware evaluation protocol. We report class-conditional support fidelity, downstream classifier-based utility, and wall-clock sampling time. Results are mean ± standard deviation across splits. The Real Data row provides the empirical reference, and bold denotes the best generative model within each atlas.

### Arxiv Url
https://arxiv.org/abs/2610.17014

### Openreview Url
https://openreview.net/forum?id=TUugQGbOfW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.17014

###  Split
train

---

## Paper 884
### Arxiv Id
2610.17117

### Title
Gluing Local Contexts into Global Meaning: A Sheaf-Theoretic Decomposition of Transformer Representations

### Authors
['Bryce Grant', 'Edward Wang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Transformer hidden states mix what a sentence means with how it is phrased: two paraphrases of the same fact get different activations. Interpretability tools such as sparse autoencoders, probes, CKA, or concept erasers like LEACE do not directly ask which directions of a representation stay the same when a sentence is reworded. The paper casts this as a local-to-global consistency problem: each paraphrase pair says that two activations should agree, and the directions on which all pairs agree should carry the content (e.g. the fact) independent of surface form.

### Method
Paraphrases are nodes of a graph and paraphrase pairs are edges; each node holds a mean-pooled hidden state h from a frozen model at layer floor(0.67 L) (layer 8 for GPT-2). A restriction map P^T maps hidden states to a k = 128 edge space, where P (d x k) holds the top-128 joint-PCA components of the paired activations. The edge-space sheaf Laplacian is L_F = (1/N) sum_i Δ_i Δ_i^T with Δ_i = P^T h_i^(1) - P^T h_i^(2), i.e. the projected within-pair difference covariance. H^0 is the span of its 20 lowest-eigenvalue eigenvectors, pulled back to hidden space as P v_j; no training of the model or of any network is involved.

Retrieval test (Table 2): ROME CounterFact, 500 facts with several paraphrases each, split 70/30 by fact (350 train, 150 test). For the main table the pair-only graph is used (each fact's paraphrases chained by K-1 edges), and P and H^0 are fit on the training facts only. Held-out paraphrases are projected into each subspace and scored by top-1 nearest-centroid retrieval among held-out facts, with 'hard' distractors restricted to facts of the same relation. Baselines on the same activations: full hidden state ('Full'), LEACE-preserved subspace (LEACE eraser for the binary paraphrase/non-paraphrase concept, rank d-1, 'LEACE-full'), top-20 PCs of the LEACE-preserved activations (LEACE-20D), top-20 PCA (PCA-20), and a random 20-dim subspace (Rand-20).

### Claim
On held-out ROME CounterFact hard same-relation retrieval (150 test facts), the 20-dim sheaf H^0 subspace achieves higher top-1 accuracy than the full-dimensional LEACE-preserved representation (identical to the raw full hidden state) on all 8 models (gaps +1.5 to +42.2 pp, mean +17.1 pp) (e.g. GPT-2 85.3% vs 43.1%, Gemma-2-9B 77.9% vs 54.4%, Phi-2 87.1% vs 69.1%), and beats every 20-dim baseline (PCA-20, LEACE-20D, Rand-20) by at least 20 pp on every model.

### Claim Source
Table 2, page 7 (also Tables 11 and 12, Appendix B.4-B.5, pages 21-22)

### Metric
Top-1 retrieval accuracy (%) on 150 held-out facts with same-relation distractors, higher is better; single run, no error bars or CIs reported in Table 2

### Comparison
Sheaf H^0 (20 dims, joint-PCA restriction map, fit on training facts) vs. full hidden state / LEACE-preserved subspace (full dim), LEACE-20D, PCA-20 and Rand-20 on the same activations and split, across GPT-2, Mistral-7B, OLMo-2-7B, Phi-2, Qwen-2.5-7B, Gemma-2-9B, Llama-2-7B, Llama-3-8B. The strongest label-free 20-dim baselines, CCA and PLS, appear only in Table 12 (a separate run of the same protocol), where H^0 beats every label-free method by +9 to +36 pp

### Falsification Criterion
Re-running the protocol, 20-dim H^0 does not beat the full-dimensional (LEACE-preserved) representation by a clear margin on GPT-2 (e.g. gap below ~15 pp instead of +42 pp), or the mean gap over the 8 models is near zero, or H^0 fails to beat Rand-20 and PCA-20 by a wide margin.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x461 at 0x1CBE00D8FB0>

### Image Kind
table

### Caption
Table 2: Held-out CounterFact retrieval (top-1 accuracy, hard same-relation distractors, k = 20 dims, 70/30 train/test split, n_test = 150 facts). Sheaf H^0 basis and LEACE eraser are fit on training facts only, and evaluation is on held-out facts not seen during fitting. Across eight architectures sheaf H^0 at 20 dimensions beats LEACE-preserved at full hidden dimension, with gaps ranging from +1.5pp (OLMo-2) to +42.2pp (GPT-2).

### Arxiv Url
https://arxiv.org/abs/2610.17117

### Openreview Url
https://openreview.net/forum?id=P5J2YE6sLF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.17117

###  Split
train

---

## Paper 885
### Arxiv Id
2610.17221

### Title
Compute-optimal data scaling for neural surrogates via multi-fidelity training

### Authors
['Paul Setinek', 'Felix Koehler', 'Fabian Paischer', 'Nils Thuerey', 'Johannes Brandstetter']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural surrogates for PDEs are trained on data from numerical simulators, and as datasets grow the cost of generating that data can exceed the cost of training. Unlike data in most domains, the cost of a simulated sample can be tuned: fewer solver iterations or coarser grids give cheaper but less accurate samples, with known convergence rates. The paper asks whether, for a fixed data-generation budget, a mixture of cheap low-fidelity and expensive high-fidelity samples gives a more accurate surrogate than spending the whole budget on high-fidelity samples.

### Method
Fidelity is a discrete menu Ξ (here the number of multigrid V-cycles K ∈ {1, 2, 3} applied from a zero initial guess to the 1D Poisson equation at resolution 64; cost c(K) = K). A dataset is drawn under budget B by sampling fidelities from a softmax over the min-max-normalized fidelity ξ̂ with temperature-like parameter λ (λ → +∞ is high-fidelity only, implemented as λ = 20; λ = -20 is almost all lowest fidelity), so lower λ yields more, cheaper samples. The normalized budget B̃ = B / c(ξmax) is the number of high-fidelity samples the budget would buy. Inputs are random windowed-Fourier right-hand sides; data are generated procedurally per seed.

The surrogate (FiLM-conditioned U-Net, 4 levels, base 64 channels; or FiLM-FNO) receives ξ̂ as a conditioning input through a sinusoidal encoding plus MLP, and is trained with Adam (lr 1e-4, 2,000 warm-up steps, cosine decay, 20,000 steps, batch 20, MSE on whitened outputs). At test time it is conditioned on ξ̂ = 1 and scored by relative L2 error against 100 highest-fidelity (K = 3) test samples. For each budget, λ is swept and the best λ* (multi-fidelity, MF) is compared with λ → ∞ (high fidelity only, HF).

### Claim
On 1D Poisson with multigrid solver-error fidelities, a fidelity-conditioned U-Net trained on the optimal fidelity mixture reaches relative L2 error 0.295 vs. 0.770 for high-fidelity-only training at B̃ = 100, and 0.081 vs. 0.214 at B̃ = 300 (FNO: 0.318 vs. 0.517 and 0.131 vs. 0.226), with the gap vanishing by B̃ = 10,000.

### Claim Source
Table 14 (Appendix J.1), page 40; scaling curves with ±1 std bands in Figure 22 (Appendix J.1); summarized in Figure 9, page 10

### Metric
relative L2 error on 100 test samples at the highest fidelity (lower is better); mean over 6 training seeds (1D); the table reports no std, the figures show ±1 std bands

### Comparison
Multi-fidelity training at the best mixture λ* vs. high-fidelity-only training (λ → ∞) at the same data-generation budget B̃, same architecture and training recipe

### Falsification Criterion
At B̃ = 100 or 300 on 1D Poisson (solver axis), no mixture λ < 20 yields a U-Net test error clearly below (beyond seed std) the high-fidelity-only U-Net, or the reduction is far smaller than the reported ~62%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1272 at 0x1CBE00D90A0>

### Image Kind
table

### Caption
Table 14: Summary of the Poisson experiment results (truncation/solver error). Multi-fidelity (MF) uses the optimal λ*; High-fidelity (HF) is the high-fidelity-only baseline (λ → ∞). Mtrain denotes the number of training samples; Δ(%) denotes the relative change in number of training samples and error compared to the high-fidelity baseline.

### Arxiv Url
https://arxiv.org/abs/2610.17221

### Openreview Url
https://openreview.net/forum?id=boIBg7GaQo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.17221

###  Split
train

---

## Paper 886
### Arxiv Id
2610.17354

### Title
MID: Mask-Image Distributional Divergence for Evaluating Medical Image Segmentation

### Authors
['Vincenzo Marcianò', 'XIAOMING ZHANG', 'Gianluca Guglielmo', 'Sebastien Ourselin', 'Michela Antonelli', 'Maria A Zuluaga']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Medical image segmentation is normally evaluated with per-sample metrics such as Dice and HD95, which need a ground-truth mask for every prediction. That rules them out on unlabeled deployment data and says nothing about whether a set of predictions matches the population of real masks. In generative modelling, FID compares the feature distributions of two sets without pairing samples. The paper adapts this idea to segmentation, arguing that segmentation quality is a property of the joint image-mask distribution: a mask can look plausible on its own yet be wrong for the image it goes with.

### Method
MID encodes each image once and each foreground class of its mask as a separate binary mask with the same frozen pretrained medical encoder (MedSigLIP; 3-D volumes are handled by averaging patch-token embeddings over axial slices). The image and mask embeddings are concatenated into one joint vector per (image, class), projected with incremental PCA (k = 128) fitted on the reference set, and fitted with a Gaussian (Ledoit-Wolf covariance). MID is the squared 2-Wasserstein (Frechet) distance between the reference Gaussian (clean image + ground-truth mask pairs from a 10-dataset pool) and the candidate Gaussian, with no per-sample pairing.

For the claim, candidate sets are made by corrupting ground-truth masks in the evaluation split with five signed-distance-transform corruptions (elastic boundary deformation, smooth erosion, smooth dilation, blob false positives, partial missing slices) at mild/moderate/severe levels, over 56 organ groups, giving 840 cells. For each cell, MID and each baseline are computed against the reference, and mean Dice and HD95 are computed against the paired ground truth. Spearman rho is then taken across the 840 cells. Baselines use the same encoder unless stated otherwise: FID on mask features only (FID-mask), FID on image features only (FID-img), KID on mask features, FID on Inception-v3 axial mid-slice renderings, and mean Mahalanobis distance from the joint reference Gaussian.

### Claim
Across 840 controlled-corruption cells (56 organ groups x 5 corruption types x 3 severities), MID correlates with mean Dice at Spearman rho = -0.55 [95% CI -0.61, -0.49] and with HD95 at +0.72 [+0.66, +0.77], stronger than every unpaired baseline: mask-only FID (-0.47 / +0.61), Mahalanobis (-0.42 / +0.55), Inception FID (-0.38 / +0.49), KID (-0.28 / +0.36) and image-only FID (-0.03 / +0.04).

### Claim Source
Table 4, page 18 (Appendix E); summarised in Section 4.4, pages 7-8

### Metric
Spearman rho between the distributional metric and mean Dice (more negative is better) or HD95 (more positive is better) across 840 cells; brackets are the paper's 95% bootstrap CIs (1000 replicates; the paper does not state the resampling unit beyond computing rho cell-by-cell). Single fixed seed; the embedding is deterministic.

### Comparison
Joint MID vs. FID-mask, FID-img, KID (all MedSigLIP), FID-Inception (2-D mid-slice) and joint Mahalanobis, all on the same corruption sweep

### Falsification Criterion
On the same corruption sweep, MID's |rho| with Dice or HD95 is not larger than that of mask-only FID computed with the same encoder and PCA protocol, or MID's |rho| with Dice falls below that of the Mahalanobis or KID baselines.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x494 at 0x1CBE00D9250>

### Image Kind
table

### Caption
Table 4: Metric comparison on the controlled corruption sweep. Spearman rho is computed cell-by-cell against mean Dice and against HD95 across 840 cells (56 organ groups x 5 corruption types x 3 severity levels); bootstrap CIs use 1000 replicates. The two reference targets are inversely related (Dice goes up, HD95 goes down for better segmentations), so a metric that tracks segmentation quality should produce a negative rho against Dice and a positive rho against HD95 of comparable magnitude.

### Arxiv Url
https://arxiv.org/abs/2610.17354

### Openreview Url
https://openreview.net/forum?id=Oxe8M9Grah

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.17354

###  Split
train

---

## Paper 887
### Arxiv Id
2610.17901

### Title
FlashMask-3: Efficient and Expressive Mask-Aware Distributed Attention

### Authors
['Guoxia Wang', 'Qianyue He', 'Siming Wu', 'Haoyang Xie', 'Qiwen Bao', 'Jinle Zeng', 'Jiabin Yang', 'Dianhai Yu', 'TIAN WU']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Long-context training of LLMs and multimodal models packs many sequences into one batch and uses structured attention masks (document, sliding-window, prefix-LM, share-question, block-sparse) to encode which tokens may attend to each other. FlashAttention-3 (FA3) is fast on Hopper GPUs but supports only a few mask types natively. General-mask alternatives such as FlexAttention (compiled Triton kernels) and MagiAttention (AttnSlice + Flex-Flash-Attention kernel) accept arbitrary masks but are slower, and the original FlashMask kernel, which encodes masks with four O(n) column-wise boundary vectors, targets Ampere and does not use Hopper's TMA/WGMMA pipeline.

### Method
FlashMask-3 keeps FlashMask's column-wise sparse mask representation (per key column j, boundary vectors LTS, LTE, UTS, UTE give the masked query intervals) and builds a Hopper kernel on the FA3 TMA/WGMMA warp-specialized pipeline. It reuses 96 otherwise idle producer threads as a third role, the KV Index Generator, which scans the boundary vectors and emits a queue of KV blocks classified as fully masked (skipped), partially masked (row-interval mask applied) or unmasked. The KV Loader issues TMA loads only for listed blocks, and the MMA consumers run WGMMA. A preemptive persistent-tile scheduler (CTAs atomically claim the next Q-block) balances SMs under irregular masks.

Benchmark (Appendix D.1.1): one H100 80GB SXM5, BF16, head dim 128, 32 heads (MHA), batch size B = max(floor(128K/S), 1) (B=16 at 8K, B=1 at 128K), forward+backward, 10 warm-up and 50 timed iterations. TFLOPs/s for every method is computed with the same sparsity-aware FLOP count (density of non-skipped tiles times 4·B·H·S²·D times 3.5 for fwd+bwd), so the ratios between methods equal inverse runtime ratios. Baselines are FlexAttention (PyTorch 2.8.0) and MagiAttention (commit d97b72). FA3 is also reported as a reference on the masks it supports.

### Claim
On a single H100 (BF16, d=128, fwd+bwd), for Sliding Window, Causal Document and Document masks at 8K, 32K and 128K, FlashMask-3 has higher throughput than both general-mask baselines in all 9 settings, by more than the summed std. Against MagiAttention: 290.3 vs 166.2 TFLOPs/s (8K Sliding Window), 435.5 vs 328.8 (32K Causal Document), 542.7 vs 498.6 (128K Causal Document). Against FlexAttention the speedup is about 1.33x at 8K Sliding Window (290.3 vs 218.9) and 1.43x to 1.61x in the other 8 settings.

### Claim Source
Table 6 (Appendix D.4), page 25; same experiment family as Figure 5 (page 8) / Figure 9 and Table 4 (pages 22-23)

### Metric
Total forward+backward TFLOPs/s (higher is better), ± is one standard deviation over 50 timed iterations (after 10 warm-up iterations), as the paper defines it; the paper reports no variation across separate runs or seeds.

### Comparison
FlashMask-3 vs. FlexAttention and MagiAttention on the same GPU, masks, sequence lengths and FLOP accounting; FA3 shown as an upper reference for FA3-supported masks

### Falsification Criterion
In a rerun on an H100 with the stated config, FlashMask-3's fwd+bwd throughput on any of the 9 (mask, length) settings (Sliding Window, Causal Document, Document × 8K, 32K, 128K) fails to exceed MagiAttention's by more than the combined std, or its speedup over FlexAttention falls below about 1.3x.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x588 at 0x1CBE00D9370>

### Image Kind
table

### Caption
Table 6: Single-GPU throughput on five masks supported by FA3 (total forward+backward TFLOPs/s, mean ± std over 50 iterations). Parentheses give the ratio to FA3.

### Arxiv Url
https://arxiv.org/abs/2610.17901

### Openreview Url
https://openreview.net/forum?id=yNPYdsVguR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.17901

###  Split
train

---

## Paper 888
### Arxiv Id
2610.18374

### Title
SchemaPose: RGB-Based Category-Level Pose Estimation with Parametric Category Schema

### Authors
['Shuang Wu', 'Jiude Wei', 'Cewu Lu', 'Jianhua Sun']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Category-level 9D pose estimation recovers the 3D rotation, 3D translation and 3D size of unseen instances of known object categories (bottle, bowl, camera, can, laptop, mug). Doing this from a single RGB image, with no depth, is hard because instance shape, proportions and part layout are entangled with pose in the image. Earlier RGB methods either predict canonical NOCS coordinates and solve for pose geometrically, or regress pose directly from query features, so category structure stays implicit. The paper asks whether an explicit, supervised structural variable describing each object's shape helps a monocular pose network.

### Method
Each category gets a hand-written parametric schema: discrete part choices (e.g., body type, handle type) and continuous geometric parameters (radii, heights, thicknesses) that compose primitives into a mesh. A per-category compression maps the full schema to a compact, normalized vector g_c. The same schemas generate SchemaData: 10K procedurally instantiated objects per category, rendered in BlenderProc into 135K scene images with pose and schema labels. The authors also annotate REAL275 training images with schema.

SchemaPose is a DINO detector (Swin-L, COCO-pretrained) with a Schema-Guided Pose Head applied at both the proposal stage (encoder memory) and every decoder layer. From a query feature q, the head predicts class and 2D box b, then a unified schema vector g. A category mask selects the valid slots g~, and [q; b; g~] feeds the projected-center, depth, rotation and size branches. Training is end-to-end for 12 epochs on 135K SchemaData + 135K CAMERA25 (no schema loss) + 4.3K REAL275 x6, using focal/L1/GIoU/L2/geodesic losses plus L1 and sigmoid-CE schema losses. The 'w/o Schema' ablation keeps the same backbone, query architecture, training data and pose heads, but removes both schema supervision and schema conditioning.

### Claim
On REAL275, adding schema supervision and dual-stage schema guidance to an otherwise identical DINO-based pose network (same backbone, queries, training data and pose heads) raises 10°10cm mAP from 63.8 to 68.4 and IoU50 from 80.5 to 86.3. The 5-seed std of the full model is 1.3 and 1.0 (mean 67.5 and 86.5). A same-dimensional learned latent without schema supervision reaches only 61.8 on 10°10cm.

### Claim Source
Table 2 (and Table 3 'Learned latent' row), page 9; seed variation in Table 10, Appendix C.5, page 21

### Metric
mAP (%) at 3D IoU 50/75 and at 10cm, 10°, 10°10cm pose thresholds on the REAL275 test split; higher is better. Ablation rows are reported without error bars (apparently single runs). Only the full model has seed statistics (Table 10: mean ± std over 5 seeds, 10°10cm 67.5 ± 1.3, IoU50 86.5 ± 1.0).

### Comparison
SchemaPose (dual-stage schema guidance) vs. the w/o Schema variant (no schema supervision or guidance) and vs. a learned-latent variant (same-dimensional unsupervised vector in place of the schema), all trained on the same data mixture

### Falsification Criterion
When the full model and the w/o Schema variant are retrained under the same data and settings, the 10°10cm gap on REAL275 is below about 2.6 points (2x the reported seed std), or the w/o Schema variant matches or beats the full model on IoU50.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x238 at 0x1CBE00D9490>

### Image Kind
table

### Caption
Table 2: Ablation on schema-guided mechanism. Table 3: Ablation on schema representation. (Both on REAL275.)

### Arxiv Url
https://arxiv.org/abs/2610.18374

### Openreview Url
https://openreview.net/forum?id=93hpW8Bvpx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.18374

###  Split
train

---

## Paper 889
### Arxiv Id
2610.18598

### Title
Rethinking Projector Training in Multimodal LLMs

### Authors
['Fabian Gröger', 'Naël Ouerghemi', 'Shuo Wen', 'Maria Brbic']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLaVA-style multimodal LLMs are trained in two stages. Stage I trains only a projector that maps frozen vision-encoder features into a frozen LLM's input space, using hundreds of thousands of image-caption pairs. Stage II then instruction-tunes the projector and the LLM together. It is unclear what Stage I actually contributes, and earlier papers disagree on whether it can be skipped (Prismatic) or should be scaled up (Cambrian-1). If Stage I only does a coarse distributional alignment, the paired data and the training it needs could be replaced by something much cheaper.

### Method
PORTAL builds the first layer of the LLaVA 2-layer MLP projector in closed form, with no paired data and no gradient steps. Mean, top-k PCA basis and per-axis spread are computed for the vision features (patch tokens from about 1,024 unlabeled COCO images) and for the LLM's input token embeddings. The map is W1 = V_t diag(sigma_t / sigma_s) V_s^T and b1 = mu_t - W1 mu_s, with k = 512. This is the Gaussian (Bures-Wasserstein) optimal-transport map on the shared principal subspace. The second layer is set to identity with zero bias. Appendix F gives a PyTorch implementation.

For each (vision encoder, LLM) pair, three projector initializations go through identical Stage-II instruction tuning on LLaVA-665k (LLaVA-1.5 hyperparameters, seed 42): (i) the standard Stage-I projector trained on LCS-558k, (ii) a random projector with no Stage I, and (iii) PORTAL. The models are scored with lmms-eval v0.4.1 on 16 benchmarks (Knowledge, General, OCR and Vision categories, with SEED-Bench as a 500-sample Lite subset). Avg is the unweighted mean of the 16 scores.

### Claim
With CLIP ViT-L/14-336 and identical LLaVA-665k instruction tuning, a PORTAL-initialized projector (no paired data, no Stage-I training) beats the projector trained on 558k LCS image-caption pairs in 16-benchmark average for both small LLMs: Qwen 2.5 0.5B 39.9 vs. 37.6 (106.1 ± 1.3 %BL; random init 37.7) and LLaMA 3.2 1B 44.2 vs. 41.6 (106.2 ± 1.3 %BL; random init 41.5).

### Claim Source
Table 1, page 7

### Metric
Unweighted mean of 16 benchmark scores (higher is better), also shown as % of the trained baseline (%BL). ± is the 95% paired bootstrap CI half-width over per-sample outcomes (1000 resamples), from a single training seed (42).

### Comparison
PORTAL init vs. the standard Stage-I projector trained on LCS-558k vs. random init (no Stage I), all followed by the same Stage-II tuning, on Qwen 2.5 0.5B/CLIP and LLaMA 3.2 1B/CLIP

### Falsification Criterion
After identical Stage-II tuning, PORTAL's 16-benchmark average for Qwen 2.5 0.5B/CLIP or LLaMA 3.2 1B/CLIP is not above the LCS-558k-trained projector's by more than the bootstrap CI (i.e. %BL is about 101% or below), or PORTAL does not beat the random init.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x888 at 0x1CBE00D94F0>

### Image Kind
table

### Caption
Table 1: PORTAL generalizes across LLM backbones and vision encoders. All configurations use identical Stage-II instruction tuning (LLaVA-665k). PORTAL requires zero Stage-I paired captions and zero Stage-I gradient steps. Baseline †: uses 558k paired captions for Stage-I pretraining. Bold: best among zero training data methods. Avg: unweighted mean of the 16 per-benchmark scores. %BL: this average as a percentage of the trained baseline (BL), which is therefore 100%. Subscripts on the Avg and %BL columns give the 95% bootstrap confidence-interval half-width over per-sample outcomes, from 1000 resamples paired across methods. L: 500-sample Lite subset from lmms-eval.

### Arxiv Url
https://arxiv.org/abs/2610.18598

### Openreview Url
https://openreview.net/forum?id=HObX41utGv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.18598

###  Split
train

---

## Paper 890
### Arxiv Id
2610.18856

### Title
Exact Topological Compliance: Generating Persistence-Equivalent Graphs

### Authors
['Mattie Ji', 'Indradyumna Roy', 'Vikas Garg']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Persistent homology summarizes a graph, under a filtration such as vertex degree, as a persistence diagram (PD): births and deaths of connected components and cycles. Many different graphs share the same PD. Topology-aware graph generators (e.g. TAGG on top of DiGress) condition on PDs only through soft losses, so their samples match the target PD only approximately. This paper asks how to generate graphs whose degree-filtration PD equals a given target exactly, which is useful for building controlled benchmarks and for applications that need exact counts of components or cycles.

### Method
Two exact generators are given a target degree-filtration PD (P0, P1). The local sampler (Algorithm 3) builds the graph stage by stage: at each degree level k it adds the vertices born at k, joins components according to the deaths at k, and adds the cycles born at k, while tracking each vertex's remaining degree capacity. Every output it produces matches the PD, but it can reach dead ends (no valid edge left), so it is run as a rejection sampler with up to 20,000 attempts per target. The paper proves (Theorem 3.10) that any such local procedure must sometimes reach infeasible states.

The global method encodes the problem as a constraint satisfaction problem solved with OR-Tools CP-SAT. Binary adjacency variables M_ij are linked to per-stage component 'slots' through six constraint families: degree equals birth time, every active vertex belongs to one slot, edges stay within slots, each slot is connected (witnessed by a spanning tree with parent pointers and depths), the Euler characteristic matches the cumulative cycle count, and the number of slots whose oldest vertex was born at b matches the PD. Each target gets a 1,800 s budget with 120 CP-SAT workers. For every test graph of COMM-20, PLANAR, SBM and ENZYMES (SPECTRE 64/16/20 split), its degree PD is the target; the metric is the fraction of targets for which a valid graph is returned within budget.

### Claim
On the 40 SBM test graphs (44-187 nodes, mean max degree 17.1), the global CP-SAT encoding produces an exactly degree-PD-equivalent graph for 82.5% of targets (33/40) within 1,800 s each, while the local rejection sampler (Algorithm 3) succeeds on only 15.0% (6/40) within 20,000 attempts; on COMM-20, PLANAR and ENZYMES both methods succeed on 99-100% of targets.

### Claim Source
Table 2, page 9 (full version with medians: Table 5, page 34)

### Metric
Success rate (% of test-split targets for which a graph with exactly the target degree-filtration PD is returned within budget), higher is better; single deterministic run, no ± reported. Mean wall-clock per target (s, failed runs charged the full budget) also reported.

### Comparison
Local degree-filtration rejection sampler (Algorithm 3, 20,000 attempts) vs. global constraint-programming encoding (CP-SAT, 1,800 s, 120 workers) on the same target PDs

### Falsification Criterion
Re-running both methods on the 40 SBM test targets with the stated budgets, the local sampler solves a similar number of targets as CP (e.g. CP's lead is under ~10 targets), or CP solves well under ~25/40; alternatively, any CP output whose degree PD differs from the target.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x300 at 0x1CBE00D95E0>

### Image Kind
table

### Caption
Table 2: Local degree-filtration sampler vs. the global CP solver. Wall-clock means charge the full attempt or time budget on failed runs.

### Arxiv Url
https://arxiv.org/abs/2610.18856

### Openreview Url
https://openreview.net/forum?id=xcQkqD4abA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.18856

###  Split
train

---
