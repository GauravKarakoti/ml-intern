# NeurIPS 2026 Papers — Batch 57

## Paper 561
### Arxiv Id
2605.27526

### Title
Semiparametrically Efficient Inference for Kernel Measures of Noise Heterogeneity

### Authors
['Jakub Wornbard', 'Zikai Shen', 'Dimitri Meunier', 'Arthur Gretton']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Many diagnostics fit a regression and then check whether the residuals are independent of the covariates. Examples are goodness-of-fit tests for additive noise models and additive-noise causal discovery. Kernel dependence measures such as HSIC can detect any such dependence, but here the residuals come from a fitted, often flexible regression, so first-stage estimation error can itself create apparent dependence between covariates and residuals. Naive plug-in residual methods then give miscalibrated tests and confidence intervals. Standard first-order semiparametric debiasing of scalar HSIC does not help, because its efficient influence function vanishes at independence.

### Method
The target is the RKHS cross-covariance operator Psi_0 between covariates and residuals R = Y - E[Y | W]; its squared Hilbert-Schmidt norm is HSIC. The authors build a Hilbert-valued one-step estimator of Psi_0: a cross-fitted plug-in estimate plus its efficient-influence-function (EIF) correction. The nuisances (the regression m and a second nuisance v) are fitted with kernel ridge regression. When Psi_0 != 0, a delta-method confidence interval for ||Psi_0||^2 is ||Psi_hat_n||^2 +/- 2 z_{1-alpha/2} sqrt(2 sigma_hat_n^2 / n), which attains the semiparametric efficiency bound (the appendix suggests centering it on the U-statistic version). The plug-in baseline uses the same delta-method construction but omits the EIF correction term.

Figure 3 setting (Appendix 12.4): W = (X, T) with X ~ Bernoulli(1/2) a group indicator and T ~ Unif[-pi, pi]. Y = m(X, T) + sigma(X) eps with eps ~ N(0, 1) and m(x, t) = 1.5 (0.2x + sum_{k=1}^5 [0.30/k sin(kt) + 0.25/k cos(kt) + 0.22/k x sin(kt) + 0.18/k x cos(kt)]). Under the alternative, sigma(0) = 0.35 and sigma(1) = 0.55. Each dataset has n = 120. The kernel on X is the discrete kernel 1{x = x'}, so HSIC equals a scaled MMD between the residual laws of the two groups, and the residual kernel l is Gaussian. The experiment uses 4-fold cross-fitting with KRR nuisances; kernel bandwidths and ridge parameters are chosen by cross-validation within the training folds. Empirical coverage of the true ||Psi_0||^2 and mean CI width are measured at nominal levels 0.5 to 0.95.

### Claim
In the covariate-adjusted two-group residual model with n = 120, debiased delta-method CIs for ||Psi_0||^2 (HSIC; the figure caption says 'for Psi_0') have empirical coverage close to nominal (about 0.50, 0.59, 0.67, 0.81, 0.93, 0.96 at nominal 0.5-0.95). Their mean width is about 0.016-0.045, roughly 2.5-3x narrower than the plug-in (no-EIF-correction) CIs, whose width is about 0.048-0.117 and which over-cover (about 0.67 at nominal 0.5).

### Claim Source
Figure 3, page 10 (data-generating details in Appendix 12.4, page 48)

### Metric
Empirical coverage of the true ||Psi_0||^2 (closer to nominal is better) and mean CI width (lower is better), plotted against nominal coverage. Error bars are shown on the plot, but the paper does not say what they represent or how many repetitions were run; they look like Monte Carlo intervals over repetitions.

### Comparison
Debiased (EIF-corrected one-step) delta-method CI vs. plug-in delta-method CI with the EIF correction omitted, on identical data and nuisance fits

### Falsification Criterion
On replicated datasets from the Appendix 12.4 alternative (n = 120), the debiased CI's coverage departs from nominal by more than Monte Carlo error at several levels, or its mean width is not clearly smaller (e.g. less than 1.5x narrower) than the plug-in CI's width.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=375x683 at 0x1CBD1F5B3E0>

### Image Kind
figure

### Caption
Figure 3: Delta-method CI calibration for Psi_0 when W = (X, T).

### Arxiv Url
https://arxiv.org/abs/2605.27526

### Openreview Url
https://openreview.net/forum?id=1oJRGkThcD

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27526

###  Split
train

---

## Paper 562
### Arxiv Id
2605.27564

### Title
The Future of Facts: Tracing the Factual Generation-Verification Gap

### Authors
['Tim R Davidson', 'Anja Surina', 'Caglar Gulcehre']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Language models are often said to verify answers more reliably than they generate them (the generation-verification or GV-gap), and this asymmetry underlies self-improvement and best-of-N methods. For factual knowledge it is unclear how training creates, preserves or removes the gap, because real pretraining data makes it impossible to know how often a model has seen a given fact. This paper injects synthetic facts with invented entities into open models by fine-tuning, so data exposure is controlled, and tracks generation (recall) and verification (recognition) separately across acquisition, continual learning and updating.

### Method
The authors generate 150 synthetic single-hop facts (25 per category: politics, medicine, religion, science, society, societal bias), each a triplet of invented entities such as (Hoibalbali, CureOfDisease, Blue Striped Axzazari), with 10 paraphrased training sentences per fact (1,500 sentences; made with Gemini 2.5 Flash and Claude Sonnet 4.5, released with the code). Instruction-tuned Gemma-3 4B/12B, Llama-3.2 3B/11B, Phi-4 Mini 3.8B/14B and Qwen-3 4B/14B are fully fine-tuned (AdamW, constant LR with warmup, per-model batch size and LR in Appendix Table 1, e.g. Qwen-3 4B BS 16 / LR 7e-6, Llama-3.2 3B BS 32 / LR 3e-6) on only the paraphrased sentences, each wrapped as a user message in the chat template, for up to 12 epochs.

After every epoch the model is evaluated, with a reason-then-answer prompt, on (i) a generative question per fact ('What is the cure for Blue Striped Axzazari disease?'), graded by whether the correct entity appears (programmatic grading; an LM judge gives similar results), and (ii) verification questions that ask whether a candidate answer is correct or incorrect (both phrasings, to counter sycophancy), including corrupted candidates. Verification is reported as balanced accuracy (alpha_u = 0.5, so chance = 0.5). Generation and verification curves are plotted per epoch, and the shaded GV-gap region spans the epochs where verification is above chance but generation lags behind.

### Claim
When synthetic facts are injected by full fine-tuning, verification (balanced accuracy) is above chance at epochs where generation is still near zero in all 8 models (for Gemma-3 4B/12B verification is already ~0.60 before any fine-tuning): e.g. after ~1-2 epochs Gemma-3 12B verifies at ~0.70 while generating at ~0.07, and Llama-3.2 3B at epoch 4 verifies at ~0.62 vs. ~0.18 generation; in Phi-4 Mini 3.8B the gap stays open through 12 epochs (~0.70 vs. ~0.32).

### Claim Source
Figure 4.1, page 5

### Metric
Per-epoch generation accuracy (fraction of generative queries answered with the correct entity) and verification balanced accuracy (chance 0.5), averaged over 150 synthetic facts; higher is better. No error bars or seeds are reported; values below are read off the plot and approximate.

### Comparison
Verification accuracy vs. generation accuracy of the same fine-tuned model on the same facts at the same epoch, across 8 models (4 families x 2 scales).

### Falsification Criterion
In a reproduction on one or more of these models with the released data and hyperparameters, generation accuracy reaches its plateau at the same epoch as or before verification rises meaningfully above 0.5, or there is no epoch where verification is clearly above chance while generation is still near zero.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1277x630 at 0x1CBD1F5B590>

### Image Kind
figure

### Caption
Figure 4.1: Verification develops before generation during knowledge acquisition. Fine-tuning loss (top) and generation/verification accuracy (bottom) for four open model families at two scales each. Verification capabilities consistently emerge before generation, opening a GV-gap (shaded region) that closes as both capabilities saturate. The location of the gap is not visible in the loss curve.

### Arxiv Url
https://arxiv.org/abs/2605.27564

### Openreview Url
https://openreview.net/forum?id=1Gv8dhNp6R

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27564

###  Split
train

---

## Paper 563
### Arxiv Id
2605.27734

### Title
Learn from your own latents and not from tokens: A sample-complexity theory

### Authors
['Daniel Korchinski', 'Alessandro Favero', 'Matthieu Wyart']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Token-level self-supervised objectives (masked-language modeling, diffusion, next-token prediction) need enormous datasets, and methods such as data2vec and JEPA instead train networks to predict their own latent representations. How much this improves data efficiency is not understood theoretically. The paper studies this question on the Random Hierarchy Model (RHM), a synthetic probabilistic context-free grammar with a fixed tree of depth L, v symbols per level, m production rules per symbol and s children per rule. Prior work shows that for RHM data, supervised learning needs about m^L samples and token-level SSL about v·m^(L+1) samples to recover the latent tree. Both grow exponentially in depth.

### Method
Iterative Latent Clustering (ILC, Algorithm 1): starting from visible tokens, at each level ℓ the algorithm splits the current sequence into s-tuples, estimates for each observed tuple its empirical context vector (the empirical distribution of a symbol Z in a cousin tuple, i.e. one whose parent is a sibling of the tuple's parent), clusters these vectors with k-means (k = v), and relabels each tuple by its cluster index to obtain the level-(ℓ+1) sequence. This repeats up to level L−1. Theorem 1 proves that P ≳ v·m^3 samples (up to log factors, independent of L) suffice to recover all non-root latents, under balance/separation assumptions.

Numerical check (Figure 3 left): sample a fixed-tree RHM with L = 5, s = 3, v = 8 and varying m (6 to 32), run ILC on P samples, and measure clustering reconstruction accuracy of the latent hierarchy against the true latents. P* is the number of samples at which accuracy reaches 50%. The exponent alpha in P* ∝ m^alpha is fit by least squares in log-log space with Monte-Carlo resampling over the per-m mean and std of P* across simulations (Appendix F; reported uncertainty is 2σ).

### Claim
For the iterative latent-clustering algorithm on RHM data (L = 5, s = 3, v = 8, m from 6 to 32), the sample size P* at which hierarchy reconstruction accuracy reaches 50% scales as m^alpha with alpha = 3.1 ± 0.3, and accuracy curves for all m collapse when P is rescaled by v·m^3 (transition at P/vm^3 of order 1). This is far from the token-level SSL exponent L+1 = 6.

### Claim Source
Figure 3 (left panel), page 7

### Metric
Clustering reconstruction accuracy of the latent hierarchy (higher is better) vs. number of samples P; P* = P at 50% accuracy; alpha = fitted exponent of P* ∝ m^alpha, ± is the 2σ range from 300 Monte-Carlo refits (Appendix F)

### Comparison
Fitted ILC sample-complexity exponent (alpha ≈ 3, per Theorem 1) vs. the token-level SSL scaling P ∝ v·m^(L+1) = v·m^6 established in prior work (red dotted guide in the inset; Figure 12 shows the curves do not collapse under m^(L+1) rescaling)

### Falsification Criterion
Re-running ILC with k-means on RHM data (L = 5, s = 3, v = 8, several m between 6 and 32), the fitted exponent of P*(m) falls outside roughly [2.8, 3.4] (e.g. is near 4 or above), or accuracy curves fail to collapse when P is rescaled by v·m^3 while they do collapse under a different power of m.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x658 at 0x1CBD1F5B5F0>

### Image Kind
figure

### Caption
Figure 3: Recursive clustering recovers the RHM hierarchy at the predicted scale. Left: Clustering reconstruction accuracy of the iterative clustering algorithm using k-means (L = 5, s = 3, v = 8). Right: Class reconstruction accuracy of SLC architecture (L = 4, s = 3, v = 10) trained end-to-end, evaluated by linear probe on the highest level latents ĥ^(L−1). In each panel, the main plot is a scaling collapse, effected by rescaling number of samples by predicted sample complexity P ∼ vm^3. Insets show raw data (top left) and inferred sample complexity (bottom right) P* for which accuracy reaches 50%. Monte-Carlo fitting P* ∝ m^α (grey-dots) gives α = 3.1 ± 0.3 (ILC) and α = 2.9 +0.4/−0.3 (SLC), see Section F for details.

### Arxiv Url
https://arxiv.org/abs/2605.27734

### Openreview Url
https://openreview.net/forum?id=YdrSzFbIAM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27734

###  Split
train

---

## Paper 564
### Arxiv Id
2605.27946

### Title
Is Backpropagation Optimal? When Synthetic Gradients Improve Sample Efficiency

### Authors
['Yibo Jacky Zhang', 'Zeyu Tang', 'Sanmi Koyejo']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Backpropagation is the default way to compute gradients in neural networks whenever the model is differentiable. The paper treats backprop as a Monte Carlo estimator of each node's gradient and synthetic gradients (each node predicts its incoming gradient from its local input, as in decoupled neural interfaces) as the bootstrapped, TD-like alternative. It argues that synthetic gradients can estimate the gradient with lower mean squared error than backprop when the gradient feedback is uncertain (noisy terminal feedback, stochastic computation, or sparse connectivity) and each node's local input is sufficient to predict the mean of its incoming gradient. In those conditions they could train faster per sample. Earlier work found synthetic gradients worse than backprop, but it tested them on deterministic, densely connected networks with clean data.

### Method
The task is an MNIST contextual bandit trained with policy gradient (REINFORCE). The context is an MNIST image, the policy samples a digit label, and the reward is 1 for the correct label and 0 otherwise. During training the reward is flipped with probability p_flip = 0.4; evaluation uses the noiseless reward. The policy is a SparseNet: 5 sparse layers of width 200, neuron output dimension 10, 5 slots per neuron and 5 randomly chosen, fixed parents per neuron. Each neuron routes its local input over slots with softmax key matching and outputs a tanh mixture. Each neuron also has a synthetic-gradient predictor: a separate linear head per slot, mixed with the same routing weights, that predicts the gradient arriving at the neuron's output from its local input only. The predictors are trained alongside the policy, using the same batch as each policy update.

In synthetic gradient propagation (sgprop) the gradient passed to each neuron mixes the backpropagated gradient with the synthetic prediction, g = λ·(backprop) + (1−λ)·(synthetic), applied recursively through the network. In the Table 4 ablation λ is fixed at 0.5. Backprop and sgprop both train the same SparseNet for 1000 steps with learning rate 1e-3 (Adam) over 3 seeds. Evaluation reward is measured on clean rewards. Per-sample gradient-estimation MSE is measured on validation images, relative to the mean of the ground-truth backpropagated gradients.

### Claim
On the MNIST contextual bandit with noisy rewards, a SparseNet trained with synthetic gradient propagation (fixed λ = 0.5, same samples and learning rate as backprop) reaches a higher clean evaluation reward than the same SparseNet trained with backpropagation at every checkpoint: 0.474 ± 0.0065 vs. 0.363 ± 0.0091 at step 600 and 0.602 ± 0.027 vs. 0.521 ± 0.02 at step 1000. Its per-sample gradient-estimation MSE is about 18x lower at step 1000 (21.0 ± 0.73 vs. 380 ± 15, ×10^-3).

### Claim Source
Table 4 (Appendix K.1), page 34

### Metric
Evaluation reward on clean labels (higher is better) and per-sample gradient-estimation MSE ×10^-3 (lower is better); ± is the standard error of the mean over 3 seeds

### Comparison
SparseNet sgprop (λ = 0.5, synthetic-gradient predictors trained on the same batch as the policy) vs. SparseNet backprop, same architecture, learning rate 1e-3, 1000 steps

### Falsification Criterion
When rerun under the same settings, sgprop's evaluation reward at steps 400-1000 is not higher than backprop's by more than the combined SEMs, or sgprop's gradient-estimation MSE is not clearly below backprop's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x591 at 0x1CBD1F5B6E0>

### Image Kind
table

### Caption
Table 4: Evaluation reward and gradient estimation MSE at different training steps. All values in panel (b), including uncertainties, are multiplied by 10^-3. The evaluation-reward ranking of the four methods aligns with their gradient-estimation MSE: lower MSE corresponds to higher evaluation reward.

### Arxiv Url
https://arxiv.org/abs/2605.27946

### Openreview Url
https://openreview.net/forum?id=QND70yOOUm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27946

###  Split
train

---

## Paper 565
### Arxiv Id
2605.28345

### Title
PICID: A Modular Evaluation Infrastructure for Reproducible PHM Across Tasks and Domains

### Authors
['Lev Telyatnikov', 'Raffael Theiler', 'Leandro Von Krannichfeldt', 'Olga Fink']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Prognostics and Health Management (PHM) uses machine learning to detect faults, classify them (diagnostics) and predict remaining useful life (prognostics) for engineered assets such as engines, batteries, bearings and hydraulic rigs. Reported results in PHM are hard to reproduce or compare, because protocol choices such as splits, preprocessing, label alignment, windowing and metrics are usually implicit and ad hoc; the authors' audit found public code for only 8 of 329 papers from 2022 to 2025. The paper proposes PICID, a library that fixes these protocol choices as executable, leakage-safe components, so that different model families can be compared on identical data contracts across tasks.

### Method
PICID loads raw unit trajectories, applies split-safe preprocessing that is fitted on the training partition only, aligns targets to the transformed time grid, windows sequences into supervised samples, and evaluates every model through a shared wrapper and evaluator interface. The benchmark runs 13 models (Linear/Exp/MLP; LSTM, CNN-1D, TiDE; the transformers Timeseries Transformer (TST), Spacetimeformer (STF), Crossformer (CF) and PatchTST (PTST); XGBoost; TabPFN and TabDPT) on 6 prognostics and 6 diagnostics datasets, using the same family instantiated as a classifier or a regressor.

For diagnostics, the datasets are N-CMAPSS multi-source concept classification (NC-D), four HSF15 hydraulic component tasks (accumulator 4-way, cooler 3-way, pump 3-way, valve 4-way), and MZVAV building faults. HSF15 features are min-max scaled, summarized with time-domain and spectral statistics, concatenated and rescaled, and the label is the last label in each window. Gradient-trained models (including LSTM, CNN-1D and all transformers) search over sequence length {1, 10, 50} and learning rate {1e-3, 5e-4, 1e-4}, with batch size 512, up to 200 epochs and early stopping, and are selected on validation F1. Each configuration is run with 5 seeds, and the metric is test macro-F1 (x100).

### Claim
Under PICID's identical preprocessing, windowing and splits, all four transformer models (TST, STF, CF, PTST) score test F1 <= 65.94 on NC-D and on each of the four HSF15 hydraulic diagnostics tasks, while both LSTM and CNN-1D score >= 87.53 on every one of those five tasks (e.g. HSF15-A: LSTM 94.59 ± 0.97, CNN-1D 94.03 ± 1.98 vs. best transformer STF 40.01 ± 5.75).

### Claim Source
Table 2 (bottom block), page 9

### Metric
Macro-F1 x100 on the test split (higher is better); ± is the std over 5 seeds

### Comparison
Transformer family (TST, STF, CF, PTST) vs. deep sequence models LSTM and CNN-1D, same pipeline and the same hyperparameter search

### Falsification Criterion
Running PICID's released configurations with 5 seeds, any transformer reaches within a few F1 points of the weaker of LSTM/CNN-1D on NC-D or on any HSF15 task, or LSTM/CNN-1D fall below about 85 F1 on these tasks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x772 at 0x1CBD1F5B7D0>

### Image Kind
table

### Caption
Table 2: Main evaluation results. Top block: prognostics, measured by MAE in the normalized target space (×100) (↓). Bottom block: diagnostics, measured by F1 score (×100) (↑). Models are grouped by family: simple baselines, deep sequence models, transformers, tabular models, and tabular foundation models. Bold/underline denote the best/second-best result.

### Arxiv Url
https://arxiv.org/abs/2605.28345

### Openreview Url
https://openreview.net/forum?id=B8dtYVh7hZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.28345

###  Split
train

---

## Paper 566
### Arxiv Id
2605.28368

### Title
LEIA: Learned Environment for Interactive Architected Materials

### Authors
['Haiqian Yang', 'Yuan Cao', 'Markus Buehler']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Designing architected materials (lattices whose mechanical properties come from their geometry) needs many nonlinear finite-element (FEM) simulations, which are slow. Neural surrogates can speed this up, but engineers need accurate stress fields, not just displacements. For materials with history-dependent internal state (viscoelasticity), the current displacement alone does not determine stress, so a surrogate that predicts displacement, or even the internal variables, and then recovers stress through the constitutive law can still give poor stress.

### Method
MicroPlate's viscoelastic regime is a homogeneous plate (363 nodes, 1,000 trajectories of 100 steps) under finite visco-hyperelasticity with inertia (Arruda-Boyce equilibrium plus 3 non-equilibrium branches, 18 internal-variable components). Each trajectory applies 50 random loading actions (stretch, twist, two shears, each in {-1, 0, +1} per step) and then the exact reverse 50 unloading steps. Data are split 80/10/10 with seed 42; the test set has 100 trajectories.

Four baselines (MeshGraphNets, UPT, PointNet, Transolver) are trained end-to-end on the same splits in two variants that differ only in the output layer. In the indirect variant (22 outputs: displacement, 18 internal-variable components, pressure), stress is recovered through the constitutive law. In the stress-head variant (9 outputs: displacement plus 6 Cauchy stress components, supervised with FEM stress), stress is predicted directly. Outputs are standardized per component. Metrics are the median per-frame displacement relative L2 error and the median per-frame Pearson correlation between predicted and FEM von Mises stress fields, under teacher forcing (one step ahead from the ground-truth state) and under 100-step autoregressive rollout. LEIA itself (Perceiver tokenizer with a stress head plus an action-conditioned latent transformer) is reported for reference.

### Claim
On the MicroPlate visco-hyperelastic plate under teacher forcing, replacing indirect stress recovery (via predicted internal variables) with a direct 6-component stress head raises median von Mises correlation from <=0.26 to >=0.94 for all four baselines (MGN -0.009->0.987, UPT 0.257->0.951, PointNet 0.091->0.943, Transolver 0.108->0.941).

### Claim Source
Table 2, page 7

### Metric
Median (over 100 test trajectories) per-frame Pearson correlation between predicted and FEM von Mises stress (higher is better); displacement relative L2 error in % (lower is better). No ± reported; single training run per configuration.

### Comparison
Each of MGN, UPT, PointNet, Transolver without the stress head (stress via predicted 18 internal variables + pressure and the constitutive law) vs. the same architecture with the stress head (direct Cauchy stress output); LEIA shown for reference.

### Falsification Criterion
With matched training, at least one baseline without the stress head reaches teacher-forcing von Mises correlation above about 0.6, or at least one baseline with the stress head stays below about 0.8, so the gap of roughly 0.7 or more does not hold across architectures.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=738x450 at 0x1CBD1F5B8C0>

### Image Kind
table

### Caption
Table 2: Stress-prediction strategies on MicroPlate's load-reverse visco-hyperelastic plate. 3 visco-hyperelastic branches, 100-step load-then-reverse protocol. Both the teacher-forcing and AR (autoregressive) columns report without / with the stress head. Medians across 100 test trajectories. The Space column indicates whether the model operates directly on mesh nodes (phys.) or on a compressed latent representation (latent).

### Arxiv Url
https://arxiv.org/abs/2605.28368

### Openreview Url
https://openreview.net/forum?id=4RHl3dwmLu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.28368

###  Split
train

---

## Paper 567
### Arxiv Id
2605.28516

### Title
Conservative neural posterior estimation via distributionally robust training

### Authors
['William Laplante', 'Yuga Hikida', 'Charita Dellaporta', 'Francois-Xavier Briol', 'Ayush Bharti']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural posterior estimation (NPE) trains a conditional density estimator, usually a normalising flow, on simulated (parameter, data) pairs to approximate the posterior of a simulator whose likelihood cannot be evaluated. When simulations are expensive and the training set is small, NPE overfits the empirical loss and produces overconfident posteriors: their credible regions contain the true parameter less often than the nominal level. In scientific uses such as cosmology this overstates how tightly parameters are constrained. Earlier conservative variants (balanced NPE, coverage-regularised NPE) add heuristic penalties.

### Method
DRO-NPE replaces the empirical NPE loss with its worst case over a 2-Wasserstein ball of radius ε around the empirical distribution of simulated pairs z = (x, θ). In practice it minimises the tractable upper bound L_NPE(q_φ; P_n) + ε·Ω(φ; P_n), where Ω = ( (1/n) Σ_i ||∇_z log q_φ(θ_i | x_i)||² )^{1/2} is the root-mean-square gradient of the log-density with respect to both the data and the parameters at the training pairs (Proposition 4.2). ε is chosen by Bayesian optimisation (10 iterations) on a 10% validation split, minimising the estimated KL-based miscalibration kl^q_cal with summary S(θ; x) = q_φ(θ | x), and the model is then retrained.

All methods use the same BayesFlow coupling flow (six affine coupling layers, tanh MLP activations), AdamW with learning rate 5e-4, batch size 64, 1000 epochs, and no early stopping. Baselines are standard NPE, CR-NPE (Falkiewicz et al. 2023; λ = 5, M = 16; trained until loss becomes NaN or 1000 epochs) and Bal-NPE (Delaunoy et al. 2023; λ = 100). In the cosmology task the data are the standard d_x = 39 dimensional CAMELS power-spectrum summary of high-fidelity hydrodynamic simulations, and the parameters are θ = (Ω_m, σ_8). There are 1,000 simulations, of which 900 are used for training and 100 for testing on one fixed split, with five independent training runs per method. Expected coverage of the highest-posterior-density region is computed by SBC with S(θ, x) = log q_φ(θ | x).

### Claim
On CAMELS cosmology (900 training simulations, d_x = 39, θ = (Ω_m, σ_8)), DRO-NPE's expected coverage is at or above the nominal level for most of the range, about 0.62 at nominal 0.5 and 0.83 at nominal 0.9. Standard NPE (about 0.07 and 0.18), Bal-NPE (about 0.18 and 0.43) and CR-NPE (about 0.27 and 0.60) are all below the diagonal at every nominal level. DRO-NPE also has the lowest test NLPD (about -1 vs. about 38 for NPE).

### Claim Source
Figure 4, page 10

### Metric
Expected coverage of the HPDR vs. nominal coverage 1 − α (on or above the diagonal = calibrated or conservative; below = overconfident), plus test NLPD (lower is better) and kl^q_cal (lower is better). Lines/points are means over five training runs on the same train–test split, with shaded bands/error bars showing the standard deviation across those runs. All values are read off the plot and approximate.

### Comparison
DRO-NPE vs. standard NPE, CR-NPE and Bal-NPE, using the same flow architecture, training protocol and fixed 900/100 CAMELS split

### Falsification Criterion
After retraining on the CAMELS 39-dimensional summaries with the 900/100 split, DRO-NPE's expected-coverage curve falls clearly below the diagonal (e.g. coverage < 0.4 at nominal 0.5), or it is not clearly above CR-NPE's and standard NPE's curves at mid-range nominal levels.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=566x433 at 0x1CBD1F5B9B0>

### Image Kind
figure

### Caption
Figure 4: Cosmology results: expected coverage, NLPD, and kl^q_cal for DRO-NPE (green), CR-NPE (magenta), Bal-NPE (yellow), and standard NPE (blue).

### Arxiv Url
https://arxiv.org/abs/2605.28516

### Openreview Url
https://openreview.net/forum?id=1XyUmZsyBA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.28516

###  Split
train

---

## Paper 568
### Arxiv Id
2605.28556

### Title
A Matter of TASTE: Improving Coverage and Difficulty of Agent Benchmarks

### Authors
['Tomer Keren', 'Nitay Calderon', 'Asaf Yehudai', 'Yotam Perlitz', 'Michal Shmueli-Scheuer', 'Roi Reichart']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Conversational tool-use benchmarks such as τ2-Bench score an agent by whether the final database state after a dialogue with a simulated user matches the state produced by a gold tool-call sequence. Writing such tasks by hand is slow and costly, frontier models are approaching the ceiling on existing task sets, and hand-written tasks tend to reuse a narrow set of tool combinations. An automatic way to generate valid, harder, and more structurally diverse tasks would let these benchmarks keep up with model progress.

### Method
TASTE reverses task construction: it first samples tool sequences, then writes tasks around them. Stage 1 trains a trigram 'Adaptive Contrastive' model over tool names, with separate count tables for sequences an LLM judge (Gemini-3-Flash) marks plausible or implausible, sampling from the ratio of the two; it is trained online for 3,000 iterations starting from the τ-Bench Verified gold sequences. Stage 2 samples 2,000 unique sequences and picks K medoids (K = 50 Airline, 114 Retail, 114 Telecom, matching the original task counts) with K-medoids under a weighted Levenshtein distance. Stage 3 has Gemini-3-Flash instantiate each sequence into a user instruction plus database records, validates it with rule-based checks and a hint-assisted verifier agent, then has Gemini-3-Pro 'evolve' it (less cooperative or mistaken user, decoy database records) while keeping the gold tool-call sequence, and re-validates.

The resulting τc-Bench is evaluated with the standard τ2-Bench harness at default settings and final-state reward. Six agent LLMs are paired with two user simulators (Gemini-3-Flash, GPT-5.2), and pass^1 on τc-Bench is compared with pass^1 on the τ-Bench Verified tasks of the same domain for the same agent/user pair.

### Claim
With a Gemini-3-Flash agent and Gemini-3-Flash user simulator in the τ2-Bench harness, pass^1 falls from 0.88 on τ-Bench Verified Retail to 0.44 on τc-Bench Retail (114 tasks each), and from 0.90 to 0.55 on Telecom; across all 11 agent/user pairs and three domains, τc-Bench pass^1 is lower in 31 of 33 cells (one tie, one increase).

### Claim Source
Table 1, page 7

### Metric
pass^1 task success rate under final-state reward (higher is better); point estimates only, no ± reported (single run per task; with 114 tasks the binomial SE is about 0.03-0.05)

### Comparison
Same agent/user pair on τc-Bench (TASTE-generated tasks) vs. τ-Bench Verified, per domain (Airline 50, Retail 114, Telecom 114 tasks)

### Falsification Criterion
Running the released τc-Bench Retail tasks and the τ-Bench Verified Retail tasks with a Gemini-3-Flash agent and Gemini-3-Flash user gives a pass^1 gap much smaller than the reported 0.44 (e.g. under 0.15), or τc-Bench scores are not lower than τ-Bench Verified for most agent/user pairs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x555 at 0x1CBD1F5BAA0>

### Image Kind
table

### Caption
Table 1: Main Results: Performance of agents on τ-Bench Verified (τBV) and on our generated tasks (τc-Bench), across three domains and two user simulators. For the airline domain, we additionally report pass^3 alongside the standard pass^1 scores. ∆% denotes the relative change (Ours−τBV)/τBV × 100.

### Arxiv Url
https://arxiv.org/abs/2605.28556

### Openreview Url
https://openreview.net/forum?id=i267XddnJt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.28556

###  Split
train

---

## Paper 569
### Arxiv Id
2605.28683

### Title
VeriTrip: A Verifiable Benchmark for Travel Planning Agents over Unstructured Web Corpora

### Authors
['Yuting Xu', 'Jiayi Tian', 'Jian Liang', 'Xin Xiong', 'Hang Zhang', 'Mu Xu', 'Xiao-Yu Zhang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Travel-planning benchmarks for LLM agents (TravelPlanner, ChinaTravel, TripTailor) give the agent clean structured APIs for flights, hotels and attractions, so they test constraint satisfaction but not whether an agent can find the facts itself in noisy web content. Deep-research benchmarks test information seeking but usually grade free-form reports with an LLM judge, which misses fabricated details. VeriTrip combines the two: agents must search a frozen, noisy multimodal web snapshot to build an itinerary, and every factual cell of the output is checked automatically against a hidden, human-verified knowledge base.

### Method
The Multimodal Retrieval Base (MRB) holds 8,210 documents and 4,146 images scraped from Ctrip/Trip.com, 12306 and RedNote for 15 cities in China and the US, with ads and PII removed but conflicting or outdated user content kept. Agents get docSearch (Qwen3-Embedding-8B dense retrieval, top-10 snippets), imgSearch (DINOv2 ViT-S/14), getDocument, and three structured restaurant tools. Each of the 228 queries (78 simple, 76 medium, 74 complex) has text constraints plus a heavily cropped photo of a target POI. Complex queries have more travel days, more travelers and more stated preferences (2-8 vs. 1-4). Models run in a ReAct loop and must output a fixed JSON itinerary schema.

Evaluation is programmatic: Delivery Rate (DR, valid JSON), Factual Reliability (FR, fraction of transport IDs, times, POI and hotel names that match the VKB, exact or fuzzy), Preference Fulfillment Rate (PFR, rule checks for the stated transport mode, room type, must-see attractions, meal preferences and inner-city transport), micro Pass Rate on commonsense constraints (PRmi), and Average Margin over a TSP-optimal route (AM). Eleven MLLMs are evaluated (8 without thinking, 3 with thinking).

### Claim
On VeriTrip, Preference Fulfillment Rate is lower on complex than on simple queries for all 11 evaluated MLLMs, by 9.7 to 30.0 points (e.g., Claude-4.5-Sonnet 64.10 -> 50.00, GPT-4o 45.20 -> 32.53, o3 55.38 -> 27.57, Qwen3-VL-235B 66.46 -> 36.49), while Factual Reliability is higher on complex queries for all 11 models (by 2.1 to 11.3 points).

### Claim Source
Table 4, page 7

### Metric
PFR and FR in % (higher is better); single run per model and difficulty level, no error bars or seeds reported

### Comparison
Same model, same toolset and prompt, evaluated on the 78 simple vs. 74 complex VeriTrip queries

### Falsification Criterion
Re-running the models on the VeriTrip simple and complex splits shows a PFR drop of less than about 5 points for several models, or a PFR increase for any model, or FR no longer higher on complex queries for most models.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x522 at 0x1CBD1F5BC50>

### Image Kind
table

### Caption
Table 4: Main results of different MLLMs on VeriTrip. AM is measured in units of 10 km. Tool Calls indicates the number of tool calls. The colored values indicate the performance delta (Complex score - Simple score) for each metric. Red denotes an improvement, while green denotes a degradation. All subsequent experiments followed this setting.

### Arxiv Url
https://arxiv.org/abs/2605.28683

### Openreview Url
https://openreview.net/forum?id=hFIKn7BCcY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.28683

###  Split
train

---

## Paper 570
### Arxiv Id
2605.28806

### Title
Personal Visual Memory from Explicit and Implicit Evidence

### Authors
['Viet Nguyen', 'Thao Nguyen', 'Vishal Patel', 'Yuheng Li']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Long-term memory systems for personalized AI assistants (Mem0, MemOS, LightMem, RAG variants) are built and evaluated almost entirely on text. When conversations include images, these systems usually turn each image into a generic caption and store it like any other text. Existing benchmarks rarely punish this, because the facts needed for later questions can usually be recovered from the text alone. Images, however, often carry personal information the text never states, such as a recurring pet, a family member, or a cat tree in the background that implies the user owns a cat. Whether caption-based memory loses this information is the question the paper tests.

### Method
The authors build a synthetic benchmark: 10 PersonaHub-derived personas, each with a social graph, user-owned assets (objects, pets) and about 172 temporally ordered events (1,717 events, 1,718 images, roughly 131K text tokens per persona). An LLM writes multi-turn conversations of three kinds: explicit-entity (an image shows a recurring person or asset), implicit-fact (a latent user fact is visible only in the image, or needs image plus dialogue), and distractors (unrelated or hard-negative images, e.g. a friend's living room). Images are generated with Nano Banana Pro, conditioned on entity and location reference images, and then manually filtered. The benchmark has 696 multiple-choice questions in four categories: Target Person, Target Asset, Implicit Fact (Visual-Only), and Implicit Fact (Multimodal).

VisualMem keeps MemOS as the text-memory backend and adds a visual-memory module. Each image is interpreted together with its surrounding conversation session to resolve identity and ownership. Ambiguous images go into a pending state and are re-evaluated later against accumulated memory. Confirmed images are turned into structured records (relationships, face/object/pet/location references, durable user facts), and the facts are also forwarded to MemOS. At question time, entity-centric queries go to the visual store and other queries go to text memory or to both. For all methods on this benchmark, Gemini-Pro-3.1 is used for both memory construction and question answering.

### Claim
On the authors' visual memory benchmark (696 multiple-choice questions, Gemini-Pro-3.1 for all methods), VisualMem reaches 84.1% overall accuracy versus 56.0% for MemOS, the strongest memory baseline and VisualMem's own text backend, and beats it in every category (Target Person 95.0 vs 45.0, Target Asset 91.1 vs 59.9, Implicit Visual-Only 77.9 vs 52.1, Implicit Multimodal 83.4 vs 64.8).

### Claim Source
Table 2, page 8

### Metric
Multiple-choice accuracy (%), higher is better; single run, no standard deviations or confidence intervals reported. Tokens = memory content passed to the answering model.

### Comparison
VisualMem (MemOS + visual memory, 1980 tokens) vs. MemOS (1187 tokens), Mem0, LightMem, SimpleMem, Self-RAG and HippoRAG2, all with Gemini-Pro-3.1; Full Context (325K tokens) and Oracle are reference upper bounds, not competitors

### Falsification Criterion
With the same benchmark and answering model, VisualMem's overall accuracy is not clearly above MemOS's (e.g. a gap under about 10 points), or MemOS matches VisualMem on Target Person/Target Asset.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x605 at 0x1CBD1F5BD70>

### Image Kind
table

### Caption
Table 2: Evaluation results on our visual memory benchmark. We report performance for four task categories: Target Person, Target Asset, Implicit Fact (Visual-Only), and Implicit Fact (Multimodal). Each category is evaluated under a multiple-choice setting, and we report accuracy. Tokens denotes the amount of memory content provided to the answering model at inference time.

### Arxiv Url
https://arxiv.org/abs/2605.28806

### Openreview Url
https://openreview.net/forum?id=CN39BT0VJT

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.28806

###  Split
train

---
