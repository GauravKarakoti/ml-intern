# NeurIPS 2026 Papers — Batch 1

## Paper 1
### Arxiv Id
2110.01950

### Title
Classification of high-dimensional data with spiked covariance matrix structure

### Authors
['Yin-Jen Chen', 'Minh Tang']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
harder

### Background
Fisher's linear discriminant rule is Bayes-optimal for two Gaussian classes with a shared covariance, but its plug-in version can do no better than random guessing when the number of features p is comparable to or larger than the sample size n. Most high-dimensional fixes assume the discriminant direction β = Σ⁻¹(µ2 − µ1) is sparse and that Σ has bounded eigenvalues. Real high-dimensional data such as gene expression often have a few large (spiked) eigenvalues instead. The paper studies the common practice of reducing dimension with PCA before running LDA, and gives conditions under which this is asymptotically Bayes-optimal.

### Method
lda∘pca (Algorithm 1) estimates the whitening matrix W = Σ^{-1/2} under a spiked model Σ = UΛUᵀ + σ²I. The top d eigenpairs (Û, Λ̂) of the pooled sample covariance are kept, σ̂² is set to (tr Σ̂ − tr Λ̂)/(p − d), and Ŵ = Û(Λ̂ + σ̂²I)^{-1/2}Ûᵀ + σ̂⁻¹(I − ÛÛᵀ). The method whitens the class means, keeps the s largest coordinates in absolute value of ζ̂ = Ŵ(X̄2 − X̄1), and applies the Fisher rule with threshold ln(n1/n2) on those whitened coordinates. d is the smallest k for which the top-k eigenvalues explain at least 90% of tr(Σ̂). s is chosen from {1,…,30} by five-fold CV, taking the smallest s on ties.

In simulation Model 1 (equal correlation), p = 800, Σ = ρ11ᵀ + (1 − ρ)I, µ1 = 0 and µ2 = (1₁₀, 0₇₉₀). Each class has 100 training and 100 test points. Every result is averaged over 200 Monte Carlo replicates. Baselines are CAT-LDA (R sda), DSDA (R TULIP), AdaLDA (ADAM Matlab code), DSDA and AdaLDA after the rotation preprocessing of Hao et al. (γ = 0.25), SLDA and NSC. All baseline tuning parameters are chosen by five-fold CV. The oracle is the Fisher rule with the true parameters, i.e. the Bayes error.

### Claim
In the equal-correlation simulation (p = 800, 100 training points per class, ρ = 0.5), lda∘pca has a test mis-classification rate of 1.74% (sd 1.00) against 3.27% (sd 1.47) for DSDA, the best non-oracle baseline. The Bayes error is 1.37%. lda∘pca uses about 12 whitened features, while DSDA uses about 96 raw features.

### Claim Source
Table 1, page 13 (feature counts from Table 2, page 14)

### Metric
Test mis-classification rate (%), lower is better. Mean over 200 Monte Carlo replicates; the value in parentheses is the standard deviation across replicates, not a standard error.

### Comparison
lda∘pca vs. DSDA (strongest baseline at ρ = 0.5), AdaLDA, CAT-LDA, DSDA(rot), AdaLDA(rot), SLDA, NSC, and the oracle Bayes rule

### Falsification Criterion
Over 200 replicates of Model 1 with ρ = 0.5, the mean error of lda∘pca is not below DSDA's (or AdaLDA's), or the gap is smaller than one per-replicate standard deviation (about 1.0–1.5 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1322x466 at 0x1CBC7CB2600>

### Image Kind
table

### Caption
Table 1: Mis-classification rate (%) with standard deviations (%) in parentheses for equal correlation setting (model 1), based on 200 independent Monte Carlo replicates.

### Arxiv Url
https://arxiv.org/abs/2110.01950

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2110.01950

###  Split
train

---

## Paper 2
### Arxiv Id
2410.13735

### Title
Generative Conformal Prediction with Optimized Coverage Allocation

### Authors
['Minxing Zheng', 'Shixiang Zhu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Split conformal prediction wraps any predictive model to give prediction sets with guaranteed marginal coverage (e.g. 90%), but the sets are often much larger than necessary when the conditional distribution p(Y | X) is multimodal or heavy-tailed. One line of work uses generative models: Probabilistic Conformal Prediction (PCP) draws K samples from a fitted conditional model and returns a union of balls of one common radius around them. Because every ball gets the same radius, sets can be wasteful in low-density regions. Smaller sets at the same coverage are more informative for downstream decisions.

### Method
ORCA (Optimized Ranking and Coverage Allocation) draws K conditional samples per input from a fitted generative model (here a quantile regression forest for 1-D responses; K = 20, m = ceil(sqrt(K))) and ranks them by their average m-nearest-neighbor distance among the samples (a local density proxy). On an exploration split (500 points), each point gets a ranked distance vector E_i,r = |Y_i - Yhat_i,j(r)|. Stage 2 picks a per-rank radius Q_r (an empirical quantile of the rank-r distances) to minimize the sum of Q_r^d subject to at least ceil(n1(1-alpha)) exploration points being covered by some rank's ball, solved exactly as a MILP (LP-relaxation and greedy variants also given).

Stage 3 calibrates on a separate 500-point split: the score S_i = min_r E_i,r / Q_r, its conformal (1-alpha) quantile t gives final radii R_r = t * Q_r, and the test set is the union over ranks of balls of radius R_r around the r-th ranked sample. Baselines (CQR, CHR, DCP-CQR, DistSplit, CDSplit, CRD, R2CCP, PCP) use the same QRF base model except CDSplit (mixture density network) and R2CCP (its own network). For each dataset: 500 exploration, 500 calibration, 1,000 test, rest for training; alpha = 0.1; 30 runs.

### Claim
At alpha = 0.1 with all methods at ~0.90 marginal coverage, ORCA's mean prediction-set size is 3.61 ± 1.27 on Blog, 3.70 ± 1.75 on Fb1 and 5.68 ± 1.62 on Fb2, versus 8.27 ± 0.21, 7.79 ± 0.28 and 9.35 ± 0.21 for the best baseline (PCP), roughly a 39-56% reduction.

### Claim Source
Table 3 (Appendix F.2), page 22; summarized in Figure 4, page 9

### Metric
Eff = average Lebesgue measure (interval length) of the prediction set on 1,000 test points (lower is better), subject to marginal coverage near 0.90; ± is standard error over 30 runs

### Comparison
ORCA vs. CQR, CHR, DCP-CQR, DistSplit, CDSplit, CRD, R2CCP and PCP under the same data splits, alpha and (mostly) the same QRF base model; PCP is the strongest baseline on these three datasets

### Falsification Criterion
On Blog, Fb1 or Fb2, ORCA's mean set size at ~0.90 test coverage is not clearly smaller than PCP's (difference within the reported standard errors), or ORCA reaches the smaller size only with marginal coverage below ~0.89.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x680 at 0x1CBC7D22DE0>

### Image Kind
table

### Caption
Table 3: Summary of real data results. Metrics include marginal coverage (Cover), worst-slab conditional coverage (Cond_Cover), and prediction set efficiency (Eff). Values report mean ± standard error over 30 runs. The lowest efficiency per dataset is bolded and highlighted along with corresponding coverage metrics.

### Arxiv Url
https://arxiv.org/abs/2410.13735

### Openreview Url
https://openreview.net/forum?id=lgTafhvFUa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2410.13735

###  Split
train

---

## Paper 3
### Arxiv Id
2410.22559

### Title
Disentanglement as Identifiable Pushforward Factorisation

### Authors
['Carl Allen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
VAEs and β-VAEs often learn disentangled representations, where changing a single latent coordinate changes a single generative factor of the data, even though nothing in the objective explicitly asks for it. A common hypothesis is that the diagonal Gaussian posterior covariance, chosen for computational convenience, pushes the decoder's Jacobian toward orthogonal columns and so causes disentanglement. This paper defines disentanglement as factorisation of the pushforward density into 1-D factors along the SVD of the decoder Jacobian, proves this holds iff two derivative conditions (C1-C2) hold, and argues through an exact identity (Eq. 8) that diagonal posteriors promote C1-C2 in expectation, more strongly as β grows.

### Method
Gaussian VAEs with latent dimension d = 10 are trained on dSprites (5 known generative factors) with either diagonal or full posterior covariances, for β ∈ {0.001, 0.01, 0.1, 1}; results are averaged over 5 runs. Disentanglement is measured from the mutual-information matrix between each latent coordinate and each ground-truth factor, using the mutual information gap (MIG, Chen et al. 2018) and a new axis alignment score, AAS = 0.5 (Σ row maxima + Σ column maxima) / Σ entries of the MI matrix (Appendix F), which equals 1 for a permuted diagonal MI matrix.

The paper also reports how diagonal the two derivative terms of Eq. 8 are (J_zᵀJ_z and (x − d(z))H_z), via the mean normalised off-diagonal magnitude, on train and test data. The prediction is that with diagonal posteriors disentanglement and derivative diagonality both increase with β, while with full posteriors there is no such trend.

### Claim
On dSprites with d = 10 Gaussian VAEs, diagonal-posterior models become more disentangled as β rises from 0.001 to 1 (MIG about 0.05 → 0.40, AAS about 0.41 → 0.87), whereas full-posterior models do not (MIG stays about 0.06-0.11; AAS falls from about 0.50 to about 0.02), so at β = 1 diagonal posteriors give MIG about 0.40 vs. about 0.10 for full posteriors.

### Claim Source
Figure 6 (left and centre panels), page 7

### Metric
MIG and AAS (higher = more disentangled), computed from latent-factor mutual information; lines are means over 5 runs with shaded bands whose definition is not stated; values are read off the plot and approximate

### Comparison
Diagonal-posterior vs. full-posterior Gaussian VAEs on dSprites, same d = 10, at β ∈ {0.001, 0.01, 0.1, 1}

### Falsification Criterion
Retraining both VAE variants on dSprites (d = 10, several seeds), diagonal-posterior MIG at β = 1 is not clearly higher than full-posterior MIG (e.g. gap under ~0.15 or overlapping seed spread), or diagonal-posterior MIG/AAS do not increase from β = 0.001 to β = 1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1430x525 at 0x1CBC7D4E300>

### Image Kind
figure

### Caption
Figure 6. Diagonal vs Full Posteriors: (left) (bottom) disentanglement metrics and estimated diagonality of Eq. 8 terms (see Appendix F). With diagonal posteriors, disentanglement and diagonality are correlated (supporting P1), relative to full posteriors; (top) heatmaps of mutual information between model latents and ground truth factors. (right) derivatives in Eq. 8. terms are less diagonal for lower beta or full posteriors. (All results averaged over multiple runs)

### Arxiv Url
https://arxiv.org/abs/2410.22559

### Openreview Url
https://openreview.net/forum?id=3Kq1axaXfK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2410.22559

###  Split
train

---

## Paper 4
### Arxiv Id
2412.09498

### Title
Gradient descent inference in empirical risk minimization

### Authors
['Qiyang Han', 'Xiaocong Xu']

### Presentation
poster

### Track
journal:AoS

### Difficulty
harder

### Background
Gradient descent is the standard way to fit empirical risk minimization models, but when the sample size m and the dimension n are proportional (the mean-field regime), the gradient descent iterates are biased and depend on one another in ways classical theory does not describe. Valid confidence intervals for individual coordinates of the unknown signal are usually built from the converged estimator, and only for convex losses. A way to do valid inference at any iteration of gradient descent, with convex or non-convex losses and without waiting for convergence, would make early-stopped or non-convex fits usable for statistical inference.

### Method
The authors derive a non-asymptotic state evolution for the gradient descent iterates mu^(t) in models Y_i = F(<A_i, mu*>, xi_i). The theory says that the debiased iterate mu_db^(t) = mu^(t-1) + eta * sum_{s in [1:t]} omega_{t,s} A^T d1L(A mu^(s-1), Y), with omega^[t] = (tau^[t])^{-1} the inverse of an 'Onsager correction' matrix (Eq. 1.9), is approximately b_db^(t) mu* + sigma_db^(t) Z coordinatewise, with Z standard Gaussian; in linear regression b_db^(t) = 1, so mu_db^(t) is approximately mu* + sigma_db^(t) Z. Algorithm 1 (the 'gradient descent inference algorithm') estimates the Onsager matrices tau^[t] and rho^[t] from the data alone, which gives mu_db^(t), a variance estimate sigma_db^(t) (Eq. 3.2), and the coordinatewise 95% confidence intervals mu_db;l^(t) +/- sigma_db^(t) z_{0.025} (Eq. 4.4 for linear regression).

Simulation setting (Section 6.1-6.2): m = 1200, n = 1000; mu* has i.i.d. |N(0,5)| entries; sqrt(n)A has i.i.d. N(0,1), standardized t(10), or standardized Bernoulli(1/2) entries; mu^(0) ~ N(0, I_n); 50 gradient descent iterations with step size eta = 0.3; B = 1000 Monte Carlo repetitions. Two linear regression settings: squared loss with N(0,1) noise, and pseudo-Huber loss (delta = 1) with t(2) noise. No regularization. Coverage is the fraction of the n coordinates whose CI contains mu*_l, shown as a box plot over repetitions at iterations 10, 20, 30, 40, 50.

### Claim
In linear regression with m = 1200, n = 1000 and no regularization, the 95% CIs built from the debiased gradient descent iterate via Algorithm 1 have median coordinatewise coverage of about 0.95 (repetition boxes roughly 0.94-0.96) at every iteration t = 10, 20, 30, 40, 50, for both squared loss and pseudo-Huber loss with t(2) noise, under Gaussian, Bernoulli and t(10) designs.

### Claim Source
Figure 1 (middle column), page 28

### Metric
Empirical coverage of nominal 95% CIs averaged over the n = 1000 coordinates (target 0.95); box plots show the spread over B = 1000 Monte Carlo repetitions. No other error bars.

### Comparison
Empirical coverage of the debiased-GD CIs vs. the nominal 95% level, across iterations, two losses and three design distributions. There is no competing inference method in the figure.

### Falsification Criterion
Following the paper's setup, the median coverage at some iteration in {10, ..., 50} falls clearly outside about [0.93, 0.97] (e.g. below 0.92) for either loss or any of the three designs, or the standardized debiased coordinate (mu_db;1 - mu*_1)/sigma_db departs clearly from N(0,1) in a QQ plot.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=925x616 at 0x1CBC7D4E390>

### Image Kind
figure

### Caption
Figure 1. Linear regression. Top row: Squared loss. Bottom row: Pseudo-Huber loss.

### Arxiv Url
https://arxiv.org/abs/2412.09498

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2412.09498

###  Split
train

---

## Paper 5
### Arxiv Id
2501.04052

### Title
RaZeR: Pushing the Limits of NVFP4 Quantization with Redundant Zero Remapping

### Authors
['Yuzong Chen', 'Xilai Dai', 'Jake Hyun', 'Chi-Chih Chang', 'Wonsuk Jang', 'Yuheng Wu', 'Thierry Tambe', 'Jae-sun Seo', 'Mohamed Abdelfattah']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
NVFP4 is the 4-bit format that NVIDIA Blackwell GPUs support natively for LLM inference: each block of 16 values is stored as FP4-E2M1 elements (±{0, 0.5, 1, 1.5, 2, 3, 4, 6}) sharing one FP8-E4M3 scale, plus a per-tensor FP32 scale. The format wastes some of its bits. FP4 has both +0 and -0, so one of its 16 codes is redundant, and the FP8 block scale is always positive, so its sign bit is unused. Removing more of the 4-bit quantization error without increasing memory would make 4-bit LLM deployment more accurate on hardware that already exists.

### Method
RaZeR remaps the redundant FP4 negative-zero code to a per-block 'special value'. For weights, the block scale is stored as E3M3 instead of E4M3 (Table 1 shows no perplexity loss from this), which frees 2 bits per block when combined with the unused sign bit. Those 2 bits select one of 4 allowed special values for that block. For each 16-element block, after the usual NVFP4 tensor and block scaling, the special value v is chosen from the allowed set to minimise the block's squared quantization error when the FP4 grid is extended to Q_FP4 ∪ {v} (Eq. 6-7), and the block is then rounded to that extended grid. The memory footprint stays at 4.5 bits per element, the same as NVFP4.

The allowed special values are ±5 plus one extra model-specific pair, which is ±8 for Llama-2-7B, Llama-2-13B, Llama-3.1-8B and Llama-3.2-3B (Appendix B.2, Table 12). For the weight-only (W4A16) rows of Table 3, all block-wise methods use block size 16 with an 8-bit block scale. Activations and KV-cache stay in FP16. Perplexity is measured on WikiText-2 and C4 with 2K context, starting from the HuggingFace checkpoints.

### Claim
With weight-only 4-bit quantization (W4A16, block size 16), RaZeR gives lower perplexity than native NVFP4 on Llama-3.1-8B (WikiText-2 6.50 vs 6.63; C4 9.29 vs 9.48; FP16 6.24 / 8.96) and Llama-3.2-3B (WikiText-2 8.10 vs 8.24; C4 10.86 vs 11.10). In all four cases it also beats FourOverSix (6.60 / 9.42 / 8.21 / 11.05).

### Claim Source
Table 3, page 6

### Metric
Perplexity on WikiText-2 and C4 (2K context), lower is better; single deterministic runs, no ± reported

### Comparison
RaZeR (FP4 + per-block special value from {±5, ±8}, E3M3 block scale) vs. native NVFP4 (FP4, E4M3 block scale) and FourOverSix (4over6), all at block size 16 and 4.5 effective bits, weight-only quantization of Llama-3.1-8B and Llama-3.2-3B

### Falsification Criterion
Using the same block size, special values and evaluation protocol, RaZeR's perplexity on Llama-3.1-8B or Llama-3.2-3B (WikiText-2 or C4) is not lower than NVFP4's, or it closes less than about half of the reported NVFP4-to-RaZeR gap (for example, Llama-3.1-8B WikiText-2 RaZeR ≥ 6.57 when NVFP4 reproduces at about 6.63).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1375x683 at 0x1CBC7D4E510>

### Image Kind
table

### Caption
Table 3. Perplexity (↓) under different 4-bit weight-only and weight-activation quantization methods. KV-cache remains in FP16.

### Arxiv Url
https://arxiv.org/abs/2501.04052

### Openreview Url
https://openreview.net/forum?id=pnWgnXoHMP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2501.04052

###  Split
train

---

## Paper 6
### Arxiv Id
2501.04794

### Title
A Steerable Deep Network for Model-Free Diffusion MRI Registration

### Authors
['Gianfranco Cortés', 'Xiaoda Qu', 'Baba C Vemuri']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Nonrigid registration aligns one brain scan to another and is needed for cross-subject comparison and atlas building. Diffusion MRI (dMRI) is harder to register than structural MRI because each voxel stores direction-dependent diffusion measurements, which have to be reoriented when the image is warped. Existing deep-learning dMRI registration methods (DDMReg, MVCReg) work on derived representations such as fractional anisotropy, tract orientation maps or fiber orientation distribution functions (fODFs). Computing these takes extra offline work and commits the user to a modelling assumption. This paper asks whether a network can register the raw diffusion-weighted signal directly, without fitting a derived model first.

### Method
The raw dMRI signal on each q-space shell is treated as a function on position-and-orientation space (R^3 x S^2), and registration is posed as finding an SE(3)-equivariant diffeomorphism of that space (the 'diff-pq' problem), so no explicit Jacobian reorientation is needed. A VoxelMorph-style UNet (encoder depth 3) built from SE(3)-equivariant steerable convolutions, with filters parameterised by SO(5)-equivariant MLPs, takes the concatenated moving and fixed signal attenuations (DWIs divided by the mean b=0 volume, affinely pre-aligned, q-space resampled to the fixed image's directions, and low-pass filtered with an l_max=5 spherical-harmonic fit plus spatial Gaussian smoothing). It outputs a 6D velocity field (3 spatial + 3 spherical tangent components), which is integrated by scaling-and-squaring (N=4). A spatial transformer warps the moving image using trilinear interpolation in p-space and spherical-RBF angular interpolation (sigma=0.1) in q-space. The loss is an MMD between ensemble average propagators, implemented as a Gaussian-weighted L2 on signal attenuations in q-space plus an L2 velocity regulariser.

Data: the same 400 HCP Young Adult subjects and the same fixed subject as MVCReg, downsampled from 145x174x145 to 72x88x72. There are 399 moving-to-fixed pairs: 349 train, 25 validation, 25 test. Training runs for 500 epochs with SGD + Nesterov momentum, batch size 1, lr 0.001 halved every 100 epochs. Evaluation: the warped test subjects are run through MRtrix3 fODF estimation and peak extraction, then TractSeg segments 72 white-matter bundles. The reported number is the Dice overlap with the fixed subject's bundles, averaged over the 25 test subjects and 72 tracts.

### Claim
On HCP test registrations to a single fixed subject, the raw-dMRI SE(3)-equivariant network reaches a mean tract Dice of 0.7468, above VoxelMorph on FA (0.7126), MVCReg on fODF (0.7317) and DDMReg on FA+TOM (0.7417), but below MVVSReg (0.7493) and the classical mrregister (0.7601).

### Claim Source
Table 1, page 11

### Metric
TractSeg bundle Dice (higher is better), averaged over 25 test subjects and 72 tracts; single numbers with no error bars, seeds or per-subject spread reported

### Comparison
Proposed raw-dMRI network vs. mrregister (classical SyN on fODF), VoxelMorph (FA), DDMReg (FA + TOM), MVCReg (fODF), MVVSReg (fODF)

### Falsification Criterion
Retrained under the paper's protocol, the raw-dMRI network's mean tract Dice fails to exceed VoxelMorph-on-FA and MVCReg on the same 25 test subjects, or falls clearly below about 0.74.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=988x255 at 0x1CBC7D4E600>

### Image Kind
table

### Caption
Table 1. Test time performance of various registration methods, average over all 25 test subjects and all 72 available white matter tracts.

### Arxiv Url
https://arxiv.org/abs/2501.04794

### Openreview Url
https://openreview.net/forum?id=16OdjrftpZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2501.04794

###  Split
train

---

## Paper 7
### Arxiv Id
2501.09345

### Title
Rational Tuning of LLM Cascades via Probabilistic Modeling

### Authors
['Michael Zellinger', 'Matt Thomson']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
standard

### Background
An LLM cascade sends each query to a small model first and passes it on to a larger, more expensive model only when the current model's confidence is below a threshold. The k-1 thresholds set the trade-off between error rate and inference cost. Tuning them is usually done by grid search or black-box Bayesian optimization, which gets expensive as cascades get longer and needs enough labeled data to estimate how the models' errors interact.

### Method
Each model's raw confidence (max answer-choice probability for multiple choice, or P('Y') from a self-verification prompt for generation) is calibrated by logistic regression on a hyperparameter-free log transform. The method then fits a joint model of the calibrated confidences of k models. Each marginal is a mixture of two scaled beta distributions plus point masses at the min and max confidence. Each adjacent pair is linked by a Gumbel copula with θ = 1/(1-τ), where τ is Kendall's tau, and the joint is built with a Markov factorization (model i depends only on model i-1). This gives closed-form P(Correct) and E[Cost] for any threshold vector. The thresholds are tuned by minimizing (1 - P(Correct)) + λ E[Cost] with L-BFGS-B over a geometric sweep of λ.

Setup: all 26 cascades of length k ≥ 2 built from Llama 3.2 1B/3B and Llama 3.1 8B/70B/405B, run zero-shot on MMLU, MedMCQA, TriviaQA, XSum, GSM8K and TruthfulQA. Open-ended answers are judged by Claude 3.5 Sonnet. Baselines: Bayesian optimization (HEBO, GP surrogate, same objective and λ sweep) and grid search over 2.5%-quantile grids followed by a Pareto filter. In the low-sample setting, calibrators and models are fitted on a balanced subsample of 20-30 training examples (pairs of one correct and one incorrect example per model) and evaluated on the ~1000-example test sets. The metric is the area under the test error vs. normalized-cost curve (AUC, lower is better).

### Claim
With n ≤ 30 training examples, Rational Tuning's average test error-cost AUC over the 26 Llama cascades is 0.325, vs. 0.338 for Bayesian optimization (-4.29% on average). It beats BO on all 6 benchmarks, with paired Wilcoxon p < 0.01 on 5 of them (e.g. MMLU -7.74%, p = 1e-6); TruthfulQA (-0.73%, p = 0.12) is not significant.

### Claim Source
Table 8, page 18

### Metric
Area under the test-set error-rate vs. normalized-cost curve (lower is better); %Δ is the mean per-cascade percentage change in AUC; p is from a Wilcoxon test paired by cascade (26 cascades); no seed std reported

### Comparison
Rational Tuning (Markov-copula model + continuous optimization) vs. Bayesian optimization (HEBO) and high-resolution grid search, all tuning the same cascades on the same low-sample training subsets

### Falsification Criterion
With the same Llama cascades and a balanced 20-30-example training subsample, Rational Tuning's mean per-cascade AUC reduction vs. Bayesian optimization is near zero or positive on most of MMLU, MedMCQA, XSum and GSM8K, or is not significant under a paired Wilcoxon test.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x561 at 0x1CBC7D4E6F0>

### Image Kind
table

### Caption
Table 8: Area under the error-cost curve (AUC) in the low-sample limit (n ≤ 30 training examples), showing that our Rational Tuning ("RT") framework for selecting confidence thresholds consistently outperforms both a Bayesian optimization baseline ("BO") and high-resolution grid search ("GS"). The mean percentage changes (%Δ) are statistically significant at the p < 0.05 on almost all benchmarks, as measured by Wilcoxon rank-sum tests paired by cascade (highlighted in bold).

### Arxiv Url
https://arxiv.org/abs/2501.09345

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2501.09345

###  Split
train

---

## Paper 8
### Arxiv Id
2502.01226

### Title
Adaptive Prior Selection in Gaussian Process Bandits with Thompson Sampling

### Authors
['Jack Sandberg', 'Morteza Haghir Chehreghani']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In Gaussian process (GP) bandits an agent repeatedly picks one of a set of correlated arms to maximise an unknown function drawn from a GP, and its exploration depends on the assumed GP prior (kernel, lengthscale, relevant input dimensions). In practice the prior is unknown and is usually set by maximum likelihood, which has no guarantees in sequential decision making. Prior-Elimination GP-UCB (PE-GP-UCB) handles a finite set of candidate priors by choosing the arm and prior with the highest joint upper confidence bound and eliminating priors that predict badly. That joint maximisation adds two layers of optimism and can over-explore. This paper asks whether Thompson-sampling (TS) variants that remove some or all of that optimism get lower regret.

### Method
Given a finite set of candidate priors P, PE-GP-TS draws one posterior sample f~_{t,p} from each still-active prior and plays the arm and prior that jointly maximise the samples. It then adds the prediction error y_t - mu_{t,p_t}(x_t) to that prior's running total and eliminates the prior if the total exceeds a threshold V_t, as in PE-GP-UCB (delta = 0.05). HP-GP-TS (equivalent to EGP-TS of Lu et al. 2023) samples a prior p_t from the exact hyperposterior, which starts uniform and is updated by the Gaussian predictive likelihood of each observation. It then draws one GP posterior sample under p_t and plays its argmax. MAP GP-TS is the same as HP-GP-TS except that it greedily takes the most probable prior (equivalent to maximum likelihood under a uniform hyperprior).

Synthetic setups (noise variance 0.25^2, horizon T = 500, the true prior drawn uniformly from P, the reward function drawn from that GP, 500 seeds). Kernel: 6 zero-mean priors (RBF, RQ alpha = 0.5, Matern-5/2, Matern-3/2, periodic rho = 5, linear v = 0.05^2), all with lengthscale 1, and 500 arms equally spaced on [0, 20]. Lengthscale: 8 RBF priors with lengthscales equally spaced in [0.5, 4] on the same 500 arms. Subspace: d = 16 with 500 arms uniform in [0, 20]^16, and 5 RBF priors (lengthscale 8), each assuming f depends only on 4 cyclically shifted dimensions [i, i+1, i+2, i+3] (indices wrapped modulo 5). The metric is total cumulative regret at T = 500.

### Claim
On all three synthetic GP-bandit setups (T = 500, 500 seeds), both Thompson-sampling prior-selection methods have far lower total regret than PE-GP-UCB. Kernel: HP-GP-TS 39.2 ± 1.4 and PE-GP-TS 62.0 ± 0.6 vs. 121.6 ± 1.2. Lengthscale: 31.4 ± 1.0 and 61.8 ± 0.5 vs. 114.2 ± 0.6. Subspace: 88.3 ± 0.9 and 177.1 ± 1.4 vs. 389.0 ± 1.5.

### Claim Source
Table 2 (Appendix F), page 28; cumulative-regret curves in Figure 2, page 7

### Metric
Total cumulative regret at T = 500, averaged over 500 seeds (lower is better); ± is 1 standard error over seeds

### Comparison
HP-GP-TS and PE-GP-TS vs. PE-GP-UCB (Ziomek et al., 2025) given the same candidate prior set, the same reward functions and noise, and the same elimination parameters (delta = 0.05)

### Falsification Criterion
On any of the three synthetic setups, HP-GP-TS or PE-GP-TS does not have lower mean total regret than PE-GP-UCB by several standard errors. For example, PE-GP-TS's regret is not clearly below PE-GP-UCB's in the kernel setup (paper: 62.0 vs. 121.6).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x397 at 0x1CBC7D4E7E0>

### Image Kind
table

### Caption
Table 2: Average total regret and ± 1 standard error for the synthetic and real-world data experiments. The algorithms with the lowest regret (excluding oracle algorithms) are highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2502.01226

### Openreview Url
https://openreview.net/forum?id=eCoYINxGo4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2502.01226

###  Split
train

---

## Paper 9
### Arxiv Id
2502.03503

### Title
Why Transformers Struggle with Distribution-Independent In-Context Learning

### Authors
['Omar Naim', 'Jerome Bolte', 'Nicholas Asher']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In-context learning (ICL) lets a transformer solve a new task from input-output examples in its prompt without weight updates. A common interpretation is that the transformer implements a learning algorithm such as gradient descent or least squares in its forward pass. If it did, its predictions should stay accurate whenever the context uniquely determines the target function, even when the test distribution differs from training. The paper tests this in noiseless polynomial regression, where classical regression extrapolates exactly, and asks whether strong in-distribution ICL implies distribution-independent ICL.

### Method
A GPT-style decoder-only transformer (12 layers, 8 heads, hidden size 256, scalar tokens embedded by a learned linear map and decoded by a learned linear readout, final LayerNorm) is trained from scratch with the Garg et al. (2022) objective: squared error on next-label prediction across prompts (x1, g(x1), ..., xk, g(xk), x). For the chosen claim, g is a degree-1 polynomial with coefficients from U(-1,1) and inputs from U(-1,1). Training uses Adam (lr 1e-4, batch 64) for 500k steps with fresh prompts each step and a curriculum on prompt length from 11 to 41 pairs.

At test time inputs stay in U(-1,1) but coefficients are drawn from U(-sigma, sigma) for sigma from 1 to 10. Evaluation uses 5 seeds x 100 functions x 64 prompts of 41 points; MSE is averaged over predictions after the first n+1 positions. Baselines get the same in-context examples: Nadaraya-Watson with an RBF kernel, kernel ridge regression (KRR) with an RBF kernel and with a polynomial kernel (lambda = 1e-3, RBF lengthscale = std of the training input grid, no tuning on shifted data). Ordinary least squares, which is exact here, is shown separately as the dotted baseline in Figure 1, not in Table 1.

### Claim
On degree-1 polynomial regression with inputs from U(-1,1), a transformer trained on coefficients from U(-1,1) has MSE 9e-6 at sigma=1, but 4.29 at sigma=5 and 27.06 at sigma=10 when test coefficients come from U(-sigma, sigma). On the same in-context examples, KRR with a polynomial kernel stays at or below 2.3e-3 and KRR with an RBF kernel at or below 0.23.

### Claim Source
Table 1, page 4 (transformer row with ± std in Table 3, page 15)

### Metric
Test MSE (lower is better). Table 1 gives means with no error bars. Table 3 reports the transformer as mean ± std over 5 evaluation seeds (one trained model, 100 test functions per seed): 4.3 ± 0.2 at sigma=5 and 27.1 ± 2.3 at sigma=10. No error bars are given for the kernel baselines.

### Comparison
Transformer (trained on U(-1,1) coefficients) vs. Nadaraya-Watson (RBF), KRR (RBF) and KRR (polynomial kernel) on identical in-context examples, across coefficient scales sigma in {1,2,3,5,7,10}

### Falsification Criterion
A re-trained transformer with the stated setup keeps MSE within the same order of magnitude as KRR (RBF) at sigma=5 and sigma=10 (e.g. below about 0.5 at sigma=10), or its in-distribution MSE at sigma=1 is not near zero (so the in-distribution vs. shifted contrast disappears).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x333 at 0x1CBC7D4E840>

### Image Kind
table

### Caption
Table 1: The evolution of MSE for degree-1 polynomial functions distribution shift, comparing the Transformer with Nadaraya–Watson regression (NW) and kernel ridge regression (KRR). Test inputs are sampled from U(−1, 1) and coefficients from U(−σ, σ). All methods receive the same in-context examples. Kernel hyperparameters are specified in Appendix C.

### Arxiv Url
https://arxiv.org/abs/2502.03503

### Openreview Url
https://openreview.net/forum?id=7Ci5cBtBUO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2502.03503

###  Split
train

---

## Paper 10
### Arxiv Id
2502.10259

### Title
MITO: A Millimeter-Wave Dataset and Simulator for Non-Line-of-Sight Perception

### Authors
['Tara Boroushaki', 'Laura Dodds', 'Cusuh Ham', 'Fadel Adib']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Millimeter-wave (mmWave) radar signals pass through everyday occluders such as cardboard, fabric and plastic, so they can image objects that cameras cannot see, for example inside a closed box. mmWave images look very different from optical images: they are mostly specular, have edge-diffraction artifacts, no color, and are complex-valued. Learning-based perception on them is held back by a lack of data. MITO provides a real dataset (550 3D SAR images of 76 YCB objects at 24 and 77 GHz, in line-of-sight and under cardboard) and an open-source simulator that turns any 3D triangle mesh into a synthetic mmWave image, so models can be trained on synthetic data.

### Method
The simulator takes a mesh and a set of radar positions. For each position it finds the visible mesh vertices, models each vertex reflection as exp(-j 4π|l−v|/λ_j), sums them into a raw signal, and passes the signals through the same SAR imaging pipeline (Eq. 1) used for real data. There are two variants: a specular simulation keeps only vertices whose surface normal points back toward the radar (angle below a threshold τ), and an edge simulation keeps only vertices on sharp edges (dihedral angle above τ_e). A combined image is the normalized weighted sum (α1·I_s + α2·I_e)/(α1+α2).

To measure accuracy, real and synthetic images are each turned into point clouds (one point per voxel whose magnitude exceeds τ_P), aligned with ICP (Open3D), and compared with the 3D F-score at distance threshold τ_F. For the combined simulation, the F-score is the maximum over a set W of weight pairs (α1, α2). Specular-only is α=(1,0) and edge-only is α=(0,1). The 25th, 50th and 75th percentiles of F-score over all objects in the dataset are reported.

### Claim
Across all objects in MITO, the combined (specular + edge, best weight) simulation matches real 77 GHz mmWave images with a 3D F-score of 85% / 94% / 98% at the 25th / 50th / 75th percentiles, versus 68% / 90% / 97% for specular-only and 49% / 71% / 88% for edge-only simulation.

### Claim Source
Table 3, page 6

### Metric
3D F-score (higher is better) between thresholded, ICP-aligned real and simulated point clouds; percentiles over objects. No error bars or seeds reported.

### Comparison
Combined simulation (best F-score over the weight grid W) vs. specular-only (α1=1, α2=0) vs. edge-only (α1=0, α2=1), all run by the authors on the same objects with the same pipeline

### Falsification Criterion
Rerunning the released simulator and evaluation on the MITO real images, the combined simulation's 25th-percentile F-score is not clearly above specular-only (e.g. the 85% vs 68% gap shrinks to a few points), or the median of edge-only is not well below both others.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=300x222 at 0x1CBC7D4E930>

### Image Kind
table

### Caption
Table 3: Simulation 3D F-Score for combined (Comb), specular (Spec), & edge simulations.

### Arxiv Url
https://arxiv.org/abs/2502.10259

### Openreview Url
https://openreview.net/forum?id=hJlnaYhXuZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2502.10259

###  Split
train

---
