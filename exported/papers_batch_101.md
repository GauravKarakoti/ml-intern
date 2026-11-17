# NeurIPS 2026 Papers — Batch 101

## Paper 1001
### Arxiv Id
2611.09995

### Title
Memory flows: geometry and dynamics of sequential retrieval in input-driven Hopfield networks

### Authors
['Simone Betteti', 'Matteo Martin', 'Morten G Pedersen', 'Sandro Zampieri', 'Giacomo Baggio']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Classical and modern Hopfield networks retrieve a memory by converging to a stored pattern and then stopping, so retrieving a sequence of memories needs repeated reinitialization or delayed asymmetric couplings that are hard to analyze. This paper adds a slow feedback variable to the input-driven plasticity (IDP) Hopfield model so that the network moves on its own from one stored memory to the next along a prescribed transition graph. It derives closed-form conditions (escape times, a critical gain, fixed points of a saliency map) for when such sequential retrieval keeps going and when it collapses to the inactive state.

### Method
The model is τx ẋ = −x + M diag(Φ(z)) Mᵀ Ψ(x), τz ż = −z + (κ/√N) A Mᵀ Ψ(x), where M = [ξ1..ξP]/√N holds mutually orthogonal ±1 patterns, A is the adjacency matrix of a deterministic transition graph (here a directed cycle of length L = 5 among P = 15 memories), κ is the gain, and τx/τz = 0.01. The fast state x relaxes to the memory with the largest saliency φ(zν); z decays for the current memory and grows for its successor, until the current memory loses stability and x jumps to the next one.

In the limit τx/τz → 0 the transition reduces to a scalar map Z ↦ Z⁺ on the successor's saliency at escape. With ψ(x) = x/(1+|x|) ('SmoothF') and φ(z) = |z| the map is explicit: Z⁺ = Z²/X², where X = e^{T_esc} is the smallest root in [1, Z) of 1/κ = −X(X−1)(X+1−2Z)/(2Z³). Fixed points exist only for κ ≥ κcrit = 1/G(X̄², X̄) ≈ 12.74 with X̄ = (5+√105)/8; above it there is an unstable fixed point Z̄1 and a stable one Z̄2 (≈ 6.78 at κ = 15), and the asymptotic escape time is ½ log Z̄2. The authors check this by simulating the full model (explicit Euler, N = 256, fast noise σ = 1e-6) from Z0 = 8.

### Claim
In full-model simulations with SmoothF activation, orthogonal memories, N = 256, P = 15 and a 5-cycle, retrieval collapses to the origin at subcritical gain κ = 9 but is self-sustained at κ = 15, with the saliency peaks converging to about 6.95, close to the predicted stable fixed point Z̄2 ≈ 6.78 of the reduced map (κcrit ≈ 12.74).

### Claim Source
Figure 4 (panels A, C, D), page 9

### Metric
Qualitative outcome (collapse vs. sustained cycling) and asymptotic peak saliency z_μ at transitions; single trajectories, no error bars

### Comparison
Analytical predictions (κcrit ≈ 12.74, Z̄2 ≈ 6.78 at κ = 15) vs. numerical simulation of the full two-timescale model at κ = 9 and κ = 15

### Falsification Criterion
Simulating the stated model with orthogonal memories and SmoothF, either κ = 9 sustains transitions indefinitely, κ = 15 collapses, the observed switch from collapse to sustained retrieval happens far from κ ≈ 12.7 (e.g. below 10 or above 16), or the asymptotic peak saliency at κ = 15 differs from 6.78 by much more than the ~0.2 gap the paper reports.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1361x950 at 0x1CBE0160D40>

### Image Kind
figure

### Caption
Figure 4: (A) Fixed points of the discrete map Z+ = h(Z/X) with κ = 15 for the SmoothF activation, with predicted Z̄2 ≃ 6.78 (see Fig. 9 in Appendix E for ψ = tanh). Real solutions Z̄1, Z̄2 > 1 emerge only for κ ≥ κcrit ≃ 12.74; self-sustained transitions require Z0 > Z̄1. (B) SmoothF (blue) and Tanh (green) activation functions. (C, D) Orthogonal memories with SmoothF activation. (C) Subcritical gain (κ = 9): oscillations decay and retrieval collapses to the origin. (D) Supercritical gain (κ = 15): persistent oscillations converge to the stable fixed point Z̄2 ≃ 6.95, close to theoretical prediction, enabling reliable sequential retrieval. (E, F) Random memories with SmoothF activation. (E) Subcritical gain: cross-talk noise sustains small-amplitude transitions. (F) Supercritical gain: transitions persist but exhibit amplitude fluctuations without entrainment to Z̄2. (G,H) Random memories with Tanh activation. (G) Subcritical gain (κ = 3) leads to collapse, with slower decay due to cross-talk. (H) Supercritical gain (κ = 5) yields self-sustained transitions. Panels (C-H) use N = 256, P = 15, and a directed cycle of length L = 5.

### Arxiv Url
https://arxiv.org/abs/2611.09995

### Openreview Url
https://openreview.net/forum?id=h5XfkJCHcA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09995

###  Split
train

---

## Paper 1002
### Arxiv Id
2611.10027

### Title
NINJA: A Navigator–Inspector Joint Architecture for Context-Efficient Issue Localization

### Authors
['Wenkai Fang', 'Shunyu Liu', 'Wei Luo', 'Zihao Wu', 'Yang Zhou', 'Tongya Zheng', 'Wotao Yin', 'Jialie Shen', 'Leszek Rutkowski', 'Mingli Song', 'Dacheng Tao']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Issue localization means finding the files and functions that must be edited to fix a GitHub issue, given only the issue text and the repository. It is the first step of automated issue resolution, and better localization raises downstream fix rates. Most LLM-agent localizers run a single ReAct agent whose context keeps growing as it reads files and search results, so later decisions are made over a long, cluttered history, and the same agent has to trade off searching broadly across files against reading deeply inside a few.

### Method
NINJA splits localization between a navigator and inspectors that run in separate contexts. The navigator sees the issue and the repository structure, keeps a global state (suspicious functions, explored files, a queue of pending files), searches for files by name or content, and calls a dispatch tool to send entry files to inspectors. Each inspector starts fresh with only the issue and its entry file. It uses function-level tools (list functions/classes, read a function or method, get callers/callees) to explore around that file, possibly crossing into other files, and returns suspicious functions with explanations and the files it visited. Dispatched files are processed in mini-batches of at most P = 2 parallel inspectors. After each batch the navigator updates its state and skips already-visited files, and it can run several dispatch rounds before outputting a ranked list of (file, function) locations.

For the chosen claim no fine-tuning is used: NINJA and all baselines run Qwen3-Coder-30B-A3B-Instruct with temperature 0.6, top-p 0.95 and a 32,768-token context budget per context. The baselines are the authors' own runs of the released implementations of SWERank+, LocAgent, CoSIL, OrcaLoca and RepoSearcher (toolset only, not retrained). Ground truth is the set of functions edited by the resolving patch. Function-level Acc@5 counts an instance as correct only if all ground-truth functions appear in the top 5 predictions. Each setting is evaluated three times.

### Claim
On SWE-Bench-Lite with off-the-shelf Qwen3-Coder-30B-A3B-Instruct (no fine-tuning), NINJA reaches function-level Acc@5 of 71.1 ± 0.4, versus 54.0 ± 0.2 for the strongest baseline (CodeRankEmbed embedding retrieval), 39.0 ± 0.7 for the best agent baseline run with the same model (OrcaLoca), 25.4 ± 3.0 for LocAgent, 24.6 ± 0.4 for CoSIL and 19.9 ± 1.5 for RepoSearcher.

### Claim Source
Table 1, page 7

### Metric
Function-level Acc@5 (%) on SWE-Bench-Lite, higher is better: the fraction of instances whose edited functions all appear in the top-5 predictions. ± is the std over three independent evaluation runs.

### Comparison
NINJA (Qwen3-30B, untrained) vs. the CodeRankEmbed embedding-retrieval baseline (no LLM) and the agent baselines SWERank+, LocAgent, CoSIL, OrcaLoca and RepoSearcher, all with Qwen3-Coder-30B-A3B-Instruct under the same 32k context budget and sampling settings

### Falsification Criterion
Re-running NINJA and OrcaLoca with Qwen3-Coder-30B-A3B-Instruct, and CodeRankEmbed, on SWE-Bench-Lite (3 runs each), NINJA's function-level Acc@5 is not clearly higher than CodeRankEmbed's or OrcaLoca's (e.g. the gap to CodeRankEmbed is under 5 points or to OrcaLoca under 10 points), or NINJA's own score falls far below ~71 (e.g. under 60).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x805 at 0x1CBE0160E60>

### Image Kind
table

### Caption
Table 1: Results on SWE-Bench-Lite. Best and second-best localization results are in bold and underlined, respectively. CodeRank, Haiku-4.5, and Qwen3-30B denote CodeRankEmbed, Claude-Haiku-4.5, and Qwen3-Coder-30B-A3B-Instruct. NINJA-14B and NINJA-30B are obtained by applying agentic fine-tuning (SFT+PPO) to Qwen3-14B and Qwen3-30B, respectively.

### Arxiv Url
https://arxiv.org/abs/2611.10027

### Openreview Url
https://openreview.net/forum?id=OCikE8Xieh

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10027

###  Split
train

---

## Paper 1003
### Arxiv Id
2611.10186

### Title
Projected Neural Additive Models as Universal Approximators

### Authors
['Nhon N Phan', 'Qiang Du', 'John D Clayton', 'WaiChing Sun']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural additive models (NAMs) predict with a sum of one-dimensional MLPs, one per input feature, which makes them interpretable but unable to represent interactions between inputs (their cross-derivatives are zero, so they cannot even represent x1*x2). MLPs capture interactions but are black boxes. Projected NAMs (PNAMs) insert a learnable linear map T before the additive model, so each 1D MLP acts on a learned linear combination of the inputs. The paper proves PNAMs are universal approximators with rate O(M^{-s/(N-1)}) in the number of projections M, and asks whether the learned projection gives a practical accuracy gain over NAMs while keeping the additive structure.

### Method
A PNAM computes y_hat_i = sum_j zeta_ij * MLP_ij(z_j) + eps_i with z = T x, where T is an M x N learnable matrix and each basis is a 1D MLP (hidden layers 64 and 32, SiLU). Training minimizes cross-entropy plus regularizers with weights w1..w5 = 0.01 for classification: unsquared L2 on MLP weights, a norm penalty on basis outputs, an SVD-based penalty pushing T toward a rectangular diagonal (NAM-like) matrix, and L1 penalties on T and zeta. A NAM is the special case T = identity (M = N = 17).

The task is the DeepMind knot dataset (243,746 knots, 17 invariants standardized to zero mean and unit variance), predicting the signature as a 14-way classification. Split is 80/20 train/test with the training part further split 80/20 into train/validation. All models are trained for 50 epochs with no early stopping, Adam (lr 0.001, decayed by 0.995 per epoch) and batch size 256. Test accuracy is reported as mean ± std over 10 runs for the authors' MLP [17,64,32,14], the NAM (17 bases), and PNAMs with M = 8, 17, 64.

### Claim
On 14-class knot-signature classification, a PNAM with M = 17 projections (17 basis MLPs [1,64,32,14], ~2.1e5 parameters) reaches 95.0 ± 0.2% test accuracy versus 92.4 ± 0.2% for a NAM with the same 17 bases and parameter count, and PNAM accuracy rises monotonically with M (93.6% at M = 8, 95.9% at M = 64, matching the MLP's 95.8%).

### Claim Source
Table 1, page 8

### Metric
Test accuracy (higher is better), mean ± std over 10 runs

### Comparison
PNAM (learned, regularized T, M = 17) vs. NAM (T = identity, 17 bases of identical architecture) under the same training protocol; also PNAM M = 8/17/64 vs. the authors' MLP

### Falsification Criterion
Under the stated protocol, the M = 17 PNAM's mean test accuracy is within about 0.4 points (two std) of the NAM's, or falls below it; or PNAM accuracy does not increase from M = 8 to M = 17 to M = 64.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x508 at 0x1CBE0160EC0>

### Image Kind
table

### Caption
Table 1: Performance comparison of different neural network architectures for the multi-class classification problem of predicting the signature of mathematical knots. The first two rows are reproduced from Table 3 of Liu et al. [14]; see [14] for definitions of G and k. For the remaining rows, the mean and standard deviation of the test accuracy are computed over 10 runs. The last row incorporates the Fourier feature mapping described in Eq. (4).

### Arxiv Url
https://arxiv.org/abs/2611.10186

### Openreview Url
https://openreview.net/forum?id=6AZvfOFUIP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10186

###  Split
train

---

## Paper 1004
### Arxiv Id
2611.10230

### Title
RAD-TFM: Robust and Domain-Adapted Tabular Foundation Models

### Authors
['Matthew Peroni', 'Franck Le', 'Vadim Sheinin']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Tabular foundation models (TFMs) such as TabPFN V2 and TabICL are transformers pretrained only on synthetic datasets sampled from structural causal models (SCMs), then used for in-context classification on real tables with no gradient updates. The prior over SCM hyperparameters is fixed, so some regions of dataset space (feature counts, categorical ratios, nonlinearities, noise levels) are under-represented, and TFMs still lose to boosted trees on some benchmarks. Because the data generator is parameterized, it can be steered during continued training toward datasets the model handles badly, as long as those datasets stay realistic for a target domain.

### Method
RAD-TFM continues training a pretrained TFM (TabPFN V2 open weights) on synthetic data from a distribution-shifting adversary. Domain adaptation: each real training dataset in a benchmark is encoded as a vector of meta-features (schema, geometry, learnability). Bayesian optimization finds SCM-prior parameterizations θ whose synthetic datasets cover parts of the real embeddings, and a mixture P over these θ is fitted by minimizing an entropy-regularized Wasserstein distance (Sinkhorn) to the real-embedding distribution. P is the reference distribution.

Robust training alternates two stages. In the max stage, with the TFM frozen, a black-box optimizer (Optuna/TPE) proposes 100 θ. For each θ, 20 datasets are sampled and the optimality gap is estimated as the TFM's cross-entropy minus the best cross-entropy among e = 7 baseline estimators fit to each dataset (the paper names XGBoost, CatBoost and Random Forest as examples but does not list all seven; after a fixed number of iterations the TFM with its original weights is added as a further baseline). In the min stage, θ is sampled from Q with q_i ∝ p_i exp(η·gap_i), where η is set by a KL budget ρ = 0.1·ρ_max to P, and the TFM is trained on the generated datasets (lr 1e-5, batch 64, 1k-3k datasets per epoch, 30 epochs for TabPertNet, at most 90k datasets in total). Evaluation uses no ensembling, ROC-AUC (one-vs-one for multiclass) normalized per dataset to [0,1] across the 8 compared models. The FT baseline fine-tunes TabPFN V2 on each evaluation dataset's training split for 10 epochs.

### Claim
On the TabPertNet benchmark (70 classification datasets, at most 10k rows and 500 features), TabPFN V2 after RAD-TFM continued training reaches mean normalized AUC 0.8486, vs. 0.7306 for frozen TabPFN V2, 0.7299 for per-dataset fine-tuned TabPFN V2 and 0.7404 for CatBoost, with 13 rank-1 wins vs. 9 and 2, and pairwise Wilcoxon p < 0.05 against every model.

### Claim Source
Table 1, page 7 (raw-AUC view: Table 5, page 10 and Table 18, page 29; per-dataset AUCs: Tables 9-10, pages 24-25)

### Metric
Mean normalized ROC-AUC over 70 datasets (higher is better; per dataset, the worst of the 8 models = 0 and the best = 1), plus mean rank and outright rank-1 wins. No ± reported: single run, no seeds or error bars. Significance comes from a Friedman test and pairwise Wilcoxon signed-rank tests over datasets.

### Comparison
TabPFN V2 + RAD-TFM vs. frozen TabPFN V2, TabPFN V2 fine-tuned per dataset (FT), CatBoost, XGBoost, RF, LR and MLP (default settings), all on the same TabPertNet train/test splits, with no TFM ensembling

### Falsification Criterion
A reproduction of RAD-TFM on TabPertNet does not beat both frozen and fine-tuned TabPFN V2 in mean normalized AUC with Wilcoxon p < 0.05, or the mean raw-AUC gain over frozen TabPFN V2 (paper: 0.8019 to 0.8185, +0.0166) is not clearly positive.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x391 at 0x1CBE0161070>

### Image Kind
table

### Caption
Table 1: Experiment results across three tabular dataset benchmarks. For consistency, we report normalized AUC, with values scaled to [0,1] for each dataset [25, 23]. For rank-1 wins, we do not count ties, only outright wins.

### Arxiv Url
https://arxiv.org/abs/2611.10230

### Openreview Url
https://openreview.net/forum?id=6dfLwFHIwj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10230

###  Split
train

---

## Paper 1005
### Arxiv Id
2611.10349

### Title
SituRecBench: Evaluating Frontier Models as Situated Recommendation Assistants in 3D Environments

### Authors
['Jingtong Yang', 'Dongding LIN', 'Jian Wang', 'Wenjie Li']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Conversational recommender systems are moving from ranking items in a static catalog to acting as interactive assistants, for example a shopping assistant on smart glasses that sees what the user sees. Such an assistant has to find out what the user wants through dialogue, ground its suggestions in the products actually visible in the store, and guide the user physically to them. Existing benchmarks test either dialogue-based preference elicitation without spatial grounding, or embodied navigation driven by explicit instructions rather than latent preferences, so no benchmark evaluates these abilities together in a closed loop.

### Method
SituRecBench builds two Unreal Engine 5 retail scenes, a Supermarket (233 products, 1,324 instances) and a Home Furnishings Store (222 products), with annotated product names, attributes, prices and locations. A VLM-driven simulated user (GPT-5.6 Sol in the main experiments) gets a private profile, shopping goal and budget, speaks, and takes one physical action per turn (move, turn, move_to_fixture/store, pick_up/check item, add_to_cart, ...), executed in UE5 via UnrealCV. The assistant VLM shares the user's egocentric RGB view with Set-of-Mark labels and also receives the store layout map with the user's pose, the full product catalog and a product-location index; each turn it outputs one dialogue action, an expected user action and a top-10 recommendation ranking. Episodes end on cart addition, 20 turns, 3 unsuccessful recommendations, moderator termination, or 3 consecutive motion stalls.

Seven assistants (Gemma 4 E4B, Qwen3-VL-8B, GPT-4o, Qwen3.6-Plus, Claude Opus 5, GPT-5.6 Sol, Gemini 3.1 Pro) each run the same 100 tasks per environment (50 profiles x 4 tasks over the two scenes, 1,400 trajectories in total). Success Rate (SR) is the percentage of episodes ending with a non-empty cart. Each environment's 100 tasks are split (seed 42) into four disjoint subsets of 25, each covering all 25 profiles; tables report the mean of the four subset means and the sample SD across them.

### Claim
With GPT-5.6 Sol as the simulated user, Gemini 3.1 Pro as the assistant reaches a higher success rate than GPT-4o in both environments: 80.0 ± 5.7% vs 45.0 ± 6.8% in Supermarket and 66.0 ± 7.7% vs 35.0 ± 10.0% in Home Furnishings Store (100 tasks each).

### Claim Source
Table 3, page 7

### Metric
Success Rate (%) = share of episodes ending with an item in the cart, higher is better; ± is the sample SD of the means over four disjoint 25-task subsets (not seeds)

### Comparison
Gemini 3.1 Pro vs GPT-4o as assistant on the same 100 tasks per environment, same user simulator (GPT-5.6 Sol), prompts and termination rules; other assistants in Table 3 as context

### Falsification Criterion
On the same 100 tasks with the GPT-5.6 Sol user, Gemini 3.1 Pro's SR exceeds GPT-4o's by less than about 15 points in either environment, or is not higher at all.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x583 at 0x1CBE0161160>

### Image Kind
table

### Caption
Table 3: Evaluation results of different VLM models as situated recommendation assistants, with GPT-5.6 Sol acting as the simulated user. Bold marks the best performance per environment.

### Arxiv Url
https://arxiv.org/abs/2611.10349

### Openreview Url
https://openreview.net/forum?id=8wFmZ7Sxv7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10349

###  Split
train

---

## Paper 1006
### Arxiv Id
2611.10364

### Title
Bias, Measurement Error, and Double-Dipping: When Can GNN Convolutions Help Brain Connectome Prediction?

### Authors
['Tommaso Castellani', 'Jiaqi Li', 'Muriah D Wheelock', 'Rezwana R Razzaque', 'Helmut Laufs', 'Hong Chen', 'Claire Donnat']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
GNNs are widely used to predict diagnoses or traits from fMRI functional connectomes. In these pipelines the noisy empirical connectivity matrix serves both as node features and, after thresholding, as the graph. Several benchmarks found that such GNNs do no better than graph-agnostic baselines. This paper treats the problem as errors-in-variables regression: the true connectome is latent, and the observed covariance from T time points is a noisy estimate. It splits the effect of a graph convolution into three parts: smoothing bias vs. variance reduction (an oracle graph), graph-estimation error (an independently estimated graph), and double dipping (the graph built from the same noisy sample as the features).

### Method
Synthetic connectomes follow a latent community model with p = 20 ROIs in K = 5 balanced communities. Each subject has Σ(i) = F(i)F(i)ᵀ + ψ²I, where row j of F(i) is the fixed orthogonal centroid of ROI j's community plus N(0, σ²I_d) noise; σ ∈ {0.5, 1.0} sets how blurred the communities are. For each subject, T i.i.d. samples Z_t ~ N(0, Σ(i)) give the sample covariance Σ̂(i). The target is linear, y = ⟨B*, Σ⟩ + ε. The paper uses two coefficient patterns: 'single-community-aligned' (support on one full community block, so it is community-smooth) and 'within-community contrast' (B* = ½{(e_a − e_b)vᵀ + v(e_a − e_b)ᵀ} with v = 1_{C(a)}: the difference between two same-community ROIs' connectivity to their community, per Appendix A.4.3; the figure captions describe its overlay as a single in-community edge), whose predictive difference smoothing averages away.

Five feature maps are each fit by OLS with an intercept on standardized, vectorized features (n = 25,000 subjects, 80/20 train/test split): raw Σ̂ (no convolution), and one linear SageMean convolution R(A)Σ̂ with R(A) = D̃⁻¹(A + I). A is built by thresholding at δ (≈9.10 for σ = 0.5, ≈10.20 for σ = 1.0) one of the following: the true Σ (oracle), an independent second sample Σ̂⊥ of the same subject (A⊥), the same Σ̂ (Â, the standard pipeline), or the population mean Σ₀ (A_pop). The metric is held-out MSE normalized by an oracle reference ('ValMSE / Oracle'), plotted against T for 5 seeds.

### Claim
In the latent-community simulation (p = 20, K = 5, n = 25,000), with σ = 0.5 and the single-community-aligned target, smoothing over the oracle graph lowers normalized test MSE vs. raw Σ̂ at every T (≈1.63 vs ≈1.96 at T = 5; ≈1.31 vs ≈1.48 at T = 100). The independent graph recovers only part of this gain (≈1.41 at T = 100). The same-sample and population graphs do no better than raw. For the within-community-contrast target at σ = 1.0, the oracle helps only at small T (≈1.63 vs ≈1.74 at T = 5), and raw is better from T ≈ 30 on (≈1.09 vs ≈1.17 at T = 100).

### Claim Source
Figure 3, page 8

### Metric
Validation MSE normalized by an oracle reference ('ValMSE / Oracle'), lower is better; error bars are ±1 SD over 5 seeds; values are read off the plot and approximate

### Comparison
Linear SageMean convolution of Σ̂ over the oracle, independent, same-sample and population graphs vs. raw Σ̂ (no convolution), all fit by OLS on the same simulated data

### Falsification Criterion
Re-running the simulation with the stated settings, either (a) for σ = 0.5 and the single-community-aligned target, R(A_oracle)Σ̂ is not clearly below raw Σ̂ (gap within a few seed SDs) at small and large T, or A⊥ is not between the oracle and raw, or the same-sample graph clearly beats raw; or (b) for σ = 1.0 and the within-community contrast, the oracle still beats raw at T = 100 (no crossover).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x758 at 0x1CBE0161190>

### Image Kind
figure

### Caption
Figure 3: Decoupling the effects for different values of β and latent structures. Center: true covariance Σ for two graph regimes (σ); overlays mark the support of two coefficient patterns (β). Left/right: normalized ValMSE vs. T for SageMean(A, Σ̂) and a no-conv baseline. Mean ± 1 SD over 5 seeds. p = 20, K = 5, n = 25,000; thresholds δ_{σ=0.5} ≈ 9.10, δ_{σ=1.0} ≈ 10.20.

### Arxiv Url
https://arxiv.org/abs/2611.10364

### Openreview Url
https://openreview.net/forum?id=N3upYxYotA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10364

###  Split
train

---

## Paper 1007
### Arxiv Id
2611.10385

### Title
A Topological Encoder Decoder Framework for Temporal Graph Learning

### Authors
['Ronan Buck', 'Kiarash Shamsi', 'Tran Gia Bao Ngo', 'Astrit Tola', 'Baris Coskunuzer', 'Cuneyt Akcora']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Most temporal graph learning methods treat future prediction as scoring candidate edges or node labels over a mostly fixed set of nodes. Many real temporal graphs (messaging, forums, blockchain token transfers) have heavy node churn: nodes appear, disappear and reappear, and new nodes form edges. In that setting the useful prediction target is the whole next graph snapshot, including which nodes are active, which is something standard discriminative temporal GNNs do not produce directly.

### Method
TopoGED encodes each discrete-time snapshot with a degree-sublevel filtration descriptor: for n=10 degree thresholds it records the node count and induced-edge count at each level, so the last entries equal |V| and |E|. A V-EWMA forecaster predicts the next descriptor (and so the node and edge budgets) and the fraction of new nodes from the last k=5 snapshots. A memory module scores nodes seen in the last k snapshots by P(v,t) = exp(-(t - l_v)/lambda) * (deg_v/deg_max)^alpha * f_v^beta (recency, normalized degree, frequency) and samples the predicted number of reappearing old nodes without replacement. The predicted number of new nodes is then added as fresh IDs.

Edges are generated in four phases (old-old previously seen, old-old unseen, old-new, new-new), each with a per-type budget from forecast edge-type proportions. In each phase a one-layer GCN trunk with type-specific heads, trained with BCE and negative sampling, picks the top-scored candidates. Baselines (ROLAND, EvolveGCN, VGRNN, GC-LSTM, TGCN, HTGN) are trained for link prediction with grid search and used to build full predicted snapshots. Node F1 compares the predicted active node set with the true one by node ID, averaged over test snapshots, with a 70/15/15 temporal split and 3 runs.

### Claim
On CollegeMsg next-snapshot forecasting, TopoGED reaches node-set F1 0.44 ± 0.10 versus 0.04 ± 0.02 for the best temporal-GNN baseline (EvolveGCN). Across 14 datasets the macro-average node F1 is 0.49 ± 0.07 for TopoGED versus 0.05 ± 0.09 for the best baseline (GC-LSTM).

### Claim Source
Table 3, page 8 (per-baseline CollegeMsg detail in Table 11, page 29)

### Metric
F1 of the predicted active node set against the true node set (higher is better), averaged over test snapshots. The paper does not say whether ± is the std over the 3 runs or over test snapshots.

### Comparison
TopoGED vs. the strongest of ROLAND, EvolveGCN, VGRNN, GC-LSTM, TGCN and HTGN on each dataset, all run by the authors on the same splits

### Falsification Criterion
Retrained TopoGED on CollegeMsg gives node F1 within about one std of the best baseline (e.g. below about 0.15), or a properly built baseline snapshot (for example from the same temporal GNNs with a node budget, or a copy-last-snapshot heuristic) matches TopoGED's node F1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x488 at 0x1CBE0161340>

### Image Kind
table

### Caption
Table 3: Forecast results. For each dataset and metric group, we report TopoGED and the strongest baseline. Structure metric wins is the number of times each model was closest to 0 percent error across assortativity coefficient, clustering coefficient, average degree, density, triangle count, extra edges, extra nodes, missing edges, and missing nodes. Node metrics display the F1 of all nodes. Edge metrics are the F1 scores across all edge types. Detailed results can be seen in Appendix F and E.2.

### Arxiv Url
https://arxiv.org/abs/2611.10385

### Openreview Url
https://openreview.net/forum?id=cZEj9pgOP7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10385

###  Split
train

---

## Paper 1008
### Arxiv Id
2611.10497

### Title
Disentangling Channel Semantics in Vision Transformers via Token Decorrelation and Composition-Aware Modulation

### Authors
['Daeun Kim', 'Hyejin Park', 'Hyesong Choi', 'Dongbo Min']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Microscopy and remote-sensing images have many channels (fluorescence stains, brightfield, SAR and multispectral bands) that share one spatial layout but carry different information, and the set of available channels often varies between samples. Channel-adaptive Vision Transformers handle this by patchifying each channel separately, adding a learned channel embedding, and summarizing with a [CLS] token plus extra memory tokens (as in ChA-MAEViT). The authors argue that these context tokens collapse onto a few dominant channels when channels are highly redundant, so the global summary is biased and channel-specific information is lost. That hurts accuracy, especially when only some channels are available at test time.

### Method
MuCa-ViT is built on top of ChA-MAEViT (ViT-Small, joint MAE reconstruction plus classification, trained 100 epochs) and adds two parts. Factorial Token Learning (FTL) computes a per-sample Gram matrix G = (1/D) CST CST^T over the [CLS] token and K memory tokens at the final encoder output (batch-normalized first). It adds the loss L_FTL = mean_b ||W ⊙ (G_b − I)||_F^2 to the task loss with weight λ_FTL = 0.1e-5. W puts weight 1 on all [CLS] entries and on the diagonal, and α = 0.1 on off-diagonal memory-memory entries. Memory tokens are initialized orthogonally, and 3 are used on JUMP-CP versus 4 for the baseline.

Channel Composition-Aware Modulation (CAM) passes the [CLS] token at block k through a two-layer MLP with SiLU to produce (γ, β). It then applies Z_patch ← (1+γ) ⊙ Z_patch + β to all patch tokens. On JUMP-CP, CAM is applied in the last two blocks (10–11). The baseline ChA-MAEViT* is the authors' rerun of the official code under the same training configuration (Appendix Table 4). The test set is JUMP-CP (8 channels: 5 fluorescence and 3 brightfield, 161 perturbation classes), evaluated on top-1 accuracy with all channels (Full) and with a subset of channels (Partial).

### Claim
On JUMP-CP with a ViT-Small backbone, MuCa-ViT (ChA-MAEViT + FTL + CAM) reaches 95.14 ± 0.32% top-1 accuracy with all 8 channels versus 90.52 ± 0.40% for the reproduced ChA-MAEViT. With partial channels it reaches 72.04 ± 0.14% versus 67.40 ± 0.65%.

### Claim Source
Table 1, page 8

### Metric
Top-1 test accuracy (%) on JUMP-CP, higher is better; ± is std over three independent runs (n = 3)

### Comparison
MuCa-ViT vs. the authors' reproduction of ChA-MAEViT (ChA-MAEViT*), both trained under the same 100-epoch protocol; the published ChA-MAEViT numbers (90.73 / 68.05) are also listed

### Falsification Criterion
Retraining both models under the same protocol gives a full-channel gain on JUMP-CP that is not clearly larger than the run-to-run std (for example under about 1 pp), or MuCa-ViT does not beat ChA-MAEViT's 90.73% full / 68.05% partial.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x511 at 0x1CBE01613A0>

### Image Kind
table

### Caption
Table 1: Comparison of test accuracy (%) of channel-adaptive models. Full denotes inference using all channels, while Partial evaluates on a subset of channels. All results are reported as the mean ± standard deviation of three independent runs (n = 3). Values marked with * were reproduced using the official implementation.

### Arxiv Url
https://arxiv.org/abs/2611.10497

### Openreview Url
https://openreview.net/forum?id=PqIEMrqSdB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10497

###  Split
train

---

## Paper 1009
### Arxiv Id
2611.10503

### Title
Learning a Unified Cross-Model Semantic Dictionary via Gated Bottleneck Sparse Autoencoders

### Authors
['Jinchi Zhu', 'Tie Luo']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Sparse autoencoders (SAEs) break a model's activations into sparse, often human-interpretable concepts, but each SAE is specific to one model. Recent cross-model methods (USAE, SPARC) train one encoder/decoder pair per model and only align the latent indices, so a concept still lives in each model's own representation space and cannot be reused across models. This paper asks whether a single dictionary of concepts can be learned that is shared by several vision foundation models, with the model-specific parts split off into separate private dictionaries.

### Method
GB-SAE takes final-layer token features from frozen ViT, SigLIP and DINOv2 on ImageNet-1K (Configuration I), maps each to d' = 768 with a frozen random orthogonal linear projector, and encodes all of them with one shared TopK-ReLU encoder (h = 6144 latents, K = 32). A global learnable sigmoid gate g splits each code z into a shared part z ⊙ g and a private part z ⊙ (1 − g). One shared decoder D^sh and one private decoder per model reconstruct the projected features. The loss is total reconstruction + 0.5 × shared-only reconstruction + 1.3 × cross-model alignment (a continuous Jaccard overlap of normalized shared codes between model pairs, plus a 0.2-weighted overlap-weighted magnitude term) + 0.2 × gate binarization penalty Σ g(1−g)/h. Training uses AdamW, lr 3e-4, batch 32, 30 epochs on precomputed features of the train set plus two augmented views per image.

Zero-shot cross-model retrieval: for each ImageNet validation image (50,000) and backbone i, the features are projected, encoded with the frozen GB-SAE, reconstructed with the shared branch only (z_i^sh D^sh), and mean-pooled over tokens. Queries from one backbone retrieve among features from a different backbone j ≠ i by cosine similarity. Instance Recall@k counts a hit if the same image is retrieved; Category Recall@k counts a hit if an image of the same class is retrieved. Baselines use the same pipeline with the private reconstruction z_i^pr D_i^pr, or the projected features a'_i directly, plus the analytic random-retrieval rate. No retrieval training is involved.

### Claim
On ImageNet-1K validation (50,000 images) with GB-SAE trained on ViT, SigLIP and DINOv2, zero-shot cross-model retrieval using shared-dictionary reconstructions reaches Category Recall@10 of 0.244 and Instance Recall@50 of 0.148, while private-branch reconstructions and projected raw features stay near random (Category R@10 about 0.01 or less, Instance R@50 about 0.003 or less).

### Claim Source
Figure 4, page 9 (seed standard deviations in Table 4, page 13)

### Metric
Recall@k (k = 1, 5, 10, 50) at instance and category level, higher is better; values are means over 3 seeds; Table 4 gives the std over seeds (shared: 0.010-0.029 instance, 0.023-0.040 category; projected and private: ≤ 0.002 except private Category R@50 std 0.008). Values for the PROJ and PRIVATE bars are read off the plot and approximate.

### Comparison
Shared reconstruction z^sh D^sh vs. private reconstruction z^pr D^pr vs. projected features a' (all from the same frozen GB-SAE and projectors) vs. random retrieval

### Falsification Criterion
After training GB-SAE as described, shared-branch Category Recall@10 for cross-model retrieval is not clearly above the projected-feature and private-branch baselines (e.g. below 0.10, or within a few seed std of them), or Instance Recall@50 is near the random rate of 0.001.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=566x527 at 0x1CBE0161550>

### Image Kind
figure

### Caption
Figure 4: Zero-shot cross-model feature retrieval using z_i^sh D^sh ("shared"; light and dark blue bars). We report Recall@k at instance and category levels. Multiples in parentheses denote improvements over random retrieval.

### Arxiv Url
https://arxiv.org/abs/2611.10503

### Openreview Url
https://openreview.net/forum?id=rcO6JNVYN5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10503

###  Split
train

---

## Paper 1010
### Arxiv Id
2611.10550

### Title
Dual-Granularity Learning for Regression with Continuous Noisy Labels

### Authors
['Hui GUO', 'Boyu Wang', 'Grace Yi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Most work on learning with noisy labels targets classification. In regression the labels are continuous, so noise varies in size from sample to sample: small deviations still carry useful information about the true value, while large ones (outliers, badly corrupted annotations) make the exact label value unreliable. Existing robust-regression methods (robust losses, reweighting, mixup, sample selection) treat all corruption the same way. This paper argues that the two regimes need different mechanisms and proposes one framework that handles both.

### Method
GRAIN puts three heads on a shared ResNet-50 feature extractor. (1) Fine-grained: a regression head is trained with a piecewise robust loss (quadratic within ±τ, sub-quadratic beyond it). Through its infimal-convolution form, the loss introduces per-sample residuals ξ_i = τ·tanh(h_res(z_i)), which a residual head learns against the target Ỹ_i − Y*_i. The threshold τ is re-set every epoch to a scaled (1.345×) median absolute deviation of the residuals Ỹ_i − Y*_i. (2) Coarse-grained: the label range is split into K equal-width bins (the width is set adaptively as a 10% quantile interval around the peak of a KDE of the noisy labels, which fixes K), a histogram head is trained with cross-entropy over bins, and a cross-bin contrastive loss pulls together the feature distributions of nearby bins and pushes apart distant ones, using unbalanced optimal transport under a Gaussian approximation. (3) Bridge: robust pseudo labels Y*_i are EMA-smoothed (α = 0.9) probability-weighted averages of bin representative values (an endpoint or midpoint of each bin) from the histogram head, keeping the smallest set of top bins that covers 68% of the probability mass. After a warm-up these pseudo labels drive bin assignment and give the residual targets. The total loss is λ_reg R_reg + λ_ce R_ce + λ_pos R_pos + λ_neg R_neg, with λ_ce = 1, λ_neg/λ_pos = 0.5, λ_reg ∈ {0.2, 0.5} (ramped up over 20 epochs) and λ_pos ∈ {0.01, 0.05}.

Noise on UTKFace (age, about 20k images): for each sample an integer variance σ² is drawn uniformly from [std_max], an offset is sampled from N(0, σ²) on a grid of M = 4000 sub-intervals of [y_min, y_max], and the noisy label is drawn uniformly from the clean labels in that sub-interval. std_max ∈ {30, 60, 90} gives an average noisy-label MAE of 7.04, 10.52 and 11.44. Data are split 4:1 into train/validation, model selection uses validation MAE, and test MAE is measured against clean labels. All methods use ResNet-50, the same basic augmentation (crop, flip, rotation) and 5 seeds; each baseline is run both plain and with the same histogram head and binning as GRAIN ('BIN').

### Claim
On UTKFace with simulated heteroscedastic label noise at std_max = 60, GRAIN (basic augmentation) reaches test MAE 7.54 ± 0.14, below the best of 22 baselines, SuperLoss (BIN) at 7.90 ± 0.19; GRAIN also has the lowest MAE at std_max = 30 (7.01 ± 0.10 vs. C-Mixup (BIN) 7.44 ± 0.25) and std_max = 90 (7.65 ± 0.12 vs. SuperLoss (BIN) 7.95 ± 0.19).

### Claim Source
Table 1, page 9

### Metric
Test MAE in years against clean labels (lower is better), mean ± std over 5 seeds (1-5); RMSE and R² also reported

### Comparison
GRAIN (no extra augmentation) vs. Vanilla, SuperLoss, RDI, AUX, C-Mixup, CDR, Selfie, CoTeaching, CNLCU-S, CNLCU-H and CoSelfie, each with and without a histogram head (BIN), all trained under the same backbone, augmentation and protocol

### Falsification Criterion
Re-running UTKFace at std_max = 60 (5 seeds), GRAIN's mean test MAE is not lower than SuperLoss (BIN)'s by more than about one seed std (gap under ~0.15 years), or some other baseline matches it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x627 at 0x1CBE0161670>

### Image Kind
table

### Caption
Table 1: Mean ± standard deviation on UTKFace under simulated Gaussian label noise with corruption levels controlled by std_max, and on Bone-Age. The best baseline for each metric is highlighted in blue, and results from GRAIN and GRAIN-AUG are presented in boldface.

### Arxiv Url
https://arxiv.org/abs/2611.10550

### Openreview Url
https://openreview.net/forum?id=MNQLeuQSPM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10550

###  Split
train

---
