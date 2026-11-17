# NeurIPS 2026 Papers — Batch 41

## Paper 401
### Arxiv Id
2605.10793

### Title
ConQuR: Corner Aligned Activation Quantization via Optimized Rotations for LLMs

### Authors
['Chayne Thrash', 'Ali Abbasi', 'Soheil Kolouri']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Low-bit weight-activation quantization of LLMs is hard because a few activation channels carry large outliers that set the quantization range and waste resolution for every other coordinate. Rotation-based methods (QuaRot, SpinQuant, DartQuant, DFRot) apply orthogonal transforms that are folded into the weights, which spreads outlier energy across dimensions and leaves the full-precision function unchanged. Learning good rotations either needs costly end-to-end training (SpinQuant) or a large stored activation corpus (DartQuant stores about 193 GB for Llama-2 7B). This paper proposes a cheaper calibration objective and procedure.

### Method
ConQuR learns orthogonal rotations R so that each normalized activation x/||x|| lands close to a vertex of the hypercube inscribed in the unit sphere (target z = sign(Rx)/sqrt(d)). This is equivalent to maximizing the l1 norm of the rotated unit vectors, a surrogate for minimizing ||Rx||_inf and therefore the per-token quantization range. The objective is optimized by alternating: fix the sign targets, then solve an orthogonal Procrustes problem in closed form (SVD of Z^T X, R = U V^T). Rotations are learned for R1 (residual stream, shared across layers) and R2,l (per-layer, block-diagonal per head, at the o_proj input); fixed online Hadamard transforms R3 (after RoPE) and R4 (before down_proj) are also used, as in QuaRot and SpinQuant.

Calibration is online: 128 WikiText-2 sequences of length 2048 are processed in mini-batches of 1-2 sequences, Procrustes statistics are accumulated per layer, and the rotations are updated straight away, so no activations are stored. In the 'quant. calib.' variant, activations are quantized during calibration so that later layers see quantized inputs. Weights are then quantized with GPTQ (4-bit, per output row), activations with asymmetric per-token 4-bit quantization (clip ratio 0.9), and the KV cache optionally with 4-bit asymmetric group-128 quantization. All baselines use their public implementations, the same 128 calibration samples and a shared evaluation pipeline adapted from DartQuant.

### Claim
On Llama-3.2 3B with W4A4 (KV16), ConQuR with quantized calibration gets lower perplexity than every baseline rotation method on all three datasets: WikiText-2 9.19 vs. 9.35 (DartQuant, best baseline), PTB 16.10 vs. 16.16, C4 14.33 vs. 14.59, average 13.21 vs. 13.37 (QuaRot 13.75, SpinQuant 13.65, DFRot 13.76). It also stays best on average with a 4-bit KV cache (13.68 vs. 13.86).

### Claim Source
Table 7, page 20 (full results behind Table 1, page 6)

### Metric
Perplexity on WikiText-2, PTB and C4 (lower is better) and their average; single runs, no seeds or error bars reported

### Comparison
ConQuR (quant. calib. and f.p. calib.) vs. QuaRot (random Hadamard), DFRot, SpinQuant and DartQuant, all with the same GPTQ weight quantization, calibration set and evaluation pipeline

### Falsification Criterion
With matched GPTQ/activation-quantization settings on Llama-3.2 3B W4A4KV16, ConQuR's average PPL is not lower than DartQuant's, or the gap (0.16 average PPL) is within the run-to-run variation from re-sampling the calibration set or the GPTQ/rotation seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=894x511 at 0x1CBD1EDC470>

### Image Kind
table

### Caption
Table 7: Full perplexity results for Llama-3.2 3B

### Arxiv Url
https://arxiv.org/abs/2605.10793

### Openreview Url
https://openreview.net/forum?id=cjdkWpDBIO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10793

###  Split
train

---

## Paper 402
### Arxiv Id
2605.10870

### Title
Remember the Decision, Not the Description: A Rate-Distortion Framework for Agent Memory

### Authors
['mingxi Zou', 'Zhihan Guo', 'Langzhang Liang', 'Zhuo Wang', 'Qifan Wang', 'Qingsong Wen', 'Irwin King', 'Lizhen Qu', 'Zenglin Xu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM agents that operate over long interactions cannot keep their full history at answer time and must access it through a limited memory. Most memory systems decide what to store, merge or retrieve by descriptive criteria such as semantic similarity, salience or summary quality. The paper argues that memory should instead keep apart exactly those histories that need different decisions, and that description-based grouping fails when descriptively similar situations call for different actions.

### Method
The paper formalizes memory as a contextual bandit in which the history is mapped to one of K runtime memory states before acting, and defines decision distortion as the loss in achievable reward caused by merging histories. DeMem is an online learner that keeps a K-slot partition, estimates per-context action values, adds a cannot-link edge between two contexts when confidence bounds certify they cannot share a near-optimal action, re-partitions each epoch by greedy K-coloring of the cannot-link graph, and runs UCB at the slot level within an epoch.

The synthetic Decoupled Bandit gives each context a descriptive feature x_t and a latent decision identity z_t with its own action-value vector; rewards are mu_{z,a} plus zero-mean noise. A mismatch parameter alpha mixes a description-induced identity with a fixed permutation of it, so at alpha = 0 description and decision agree and at alpha = 1 descriptively similar contexts are routed to decision-distinct groups. All budgeted methods use the same K: CLUB-style online clustering (splits on reward-vector differences), Feature-KMeans, Feature-RAG, epsilon-greedy feature clustering, and Random Partition; an Oracle with access to z_t (K = N) is the lower bound. The metric is cumulative regret over T = 10,000 rounds.

### Claim
In the synthetic Decoupled Bandit at T = 10,000 rounds, DeMem's final cumulative regret is roughly half that of the strongest budgeted baseline (CLUB): about 1,150-1,500 vs. about 2,600-3,100 for memory budgets K = 4-10 (Fig. 2b), and about 1,800 vs. 3,850 at full mismatch alpha = 1 (Fig. 2c), while all description-based baselines are higher still.

### Claim Source
Figure 2 (panels a-c), page 7; environment definition in Appendix E.1, pages 32-34

### Metric
Final cumulative regret after T = 10,000 rounds (lower is better). Panels (b) and (c) show error bars and panel (a) shaded bands, but the paper does not say whether they are std or SE or how many seeds were used (Table 16 for the same environment uses 20 seeds).

### Comparison
DeMem vs. CLUB, Feature-KMeans, Feature-RAG, epsilon-greedy feature clustering and Random Partition at the same memory budget K; Oracle (K = N) as reference

### Falsification Criterion
In a faithful re-implementation of the Decoupled Bandit, DeMem's final regret is not clearly below CLUB's (error bars overlap) for K >= 4 at default mismatch, or its advantage over CLUB does not widen as alpha increases toward 1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x444 at 0x1CBD1EDC590>

### Image Kind
figure

### Caption
Figure 2: Synthetic results. (a) Cumulative regret on the Decoupled Bandit. (b) Memory-distortion tradeoff under varying K. (c) Performance under increasing description-decision mismatch.

### Arxiv Url
https://arxiv.org/abs/2605.10870

### Openreview Url
https://openreview.net/forum?id=gYBIdco0A1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10870

###  Split
train

---

## Paper 403
### Arxiv Id
2605.11289

### Title
Quotient-Categorical Representations for Bellman-Compatible Average-Reward Distributional Reinforcement Learning

### Authors
['Ege C. Kaya', 'Aliasghar Pourghanitazehshahri', 'Vijay Gupta', 'Abolfazl Hashemi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In average-reward reinforcement learning, a policy is evaluated by its gain (long-run average reward) and a bias function that solves the Poisson equation only up to an additive constant. Distributional RL, which learns the full distribution of returns instead of the mean, is well developed for discounted problems but has no clean analogue for the average-reward bias, because of that additive ambiguity and because undiscounted differential returns have no limiting distribution. The paper builds a categorical distributional representation of the bias that respects the additive-constant symmetry and gives TD-style learning rules with convergence guarantees.

### Method
Each state's law is a categorical distribution on a fixed uniform grid of d atoms, and families of laws are identified up to a common shift (the quotient). The projected average-reward operator G shifts a successor's law by the gain-centered reward r - g and projects it back onto the grid (Cramér projection). The learning rule is a stochastic Krasnosel'skii-Mann (SKM) recursion p_{k+1} = p_k + alpha_k (H_g(p_k, Y_k) - p_k), updating only the sampled state's categorical vector from one transition Y_k = (S_k, R_k, S_{k+1}). When the gain is unknown, it is estimated online by g_{k+1} = g_k + alpha_k (R_k - g_k) and used to center each reward (the coupled recursion).

The experiment uses a five-state Markov chain with deterministic state rewards r = (0.90, 0.10, 0.55, 0.80, 0.05) and the transition matrix in Appendix F (eq. 216), a 321-atom grid on [-5, 5], uniform initial laws, and 10^7 iterations over ten seeds. It reports the supremum-Cramér residual of the iterate to G (how far p_k is from being a fixed point) for: exact (deterministic) KM; centered SKM with i.i.d. state sampling (two-phase schedule, a1 = 0.75) or Markovian sampling (alpha_k = (k+1)^-0.85); the coupled online-gain recursion; and a wrong-centering ablation with g = 0 (raw rewards).

### Claim
On the five-state MDP, the residual of the gain-centered categorical TD recursion to the projected operator G falls from about 1e-1 to about 3e-4 (i.i.d.) and 7e-4 (Markovian) by k = 10^7, with fitted slopes of -0.33, -0.40 and -0.38 (i.i.d., Markovian, coupled online-gain) over k >= 10^4; the coupled recursion tracks the known-gain curve, whereas using raw rewards (g = 0) makes the residual to G grow to about 0.6-0.7 as all mass moves to the top atom.

### Claim Source
Figure 2, page 10 (fitted slopes in Appendix F, page 38)

### Metric
supremum-Cramér residual l_{C,inf}(p_k, G(p_k)) (lower is better) and gain error |g_k - r_bar|; medians over ten seeds with interquartile bands

### Comparison
gain-centered SKM (known gain, i.i.d. and Markovian sampling) and coupled online-gain SKM vs. the uncentered g = 0 recursion; exact KM and the theorem's worst-case rates (k^-1/8, k^-3/40) as references

### Falsification Criterion
Re-running the Appendix F setup, the centered (known-gain or coupled) residual to G does not decay below 1e-2 by k = 10^7, its log-log slope over k >= 10^4 is shallower than about -0.2, the coupled recursion's residual is more than about 3x the known-gain residual at k = 10^7, or the g = 0 residual to G does not grow.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x500 at 0x1CBD1EDC5F0>

### Image Kind
figure

### Caption
Figure 2: Five-state MDP. Residuals are l_{C,inf}(p_k, G(p_k)) unless labeled G_0. Stochastic runs show medians over ten seeds with interquartile bands. (a) Known gain. (b) Unknown gain, with the known-gain Markovian residual from (a) dotted. (c) Centering with g = 0, which targets G_0. Dashed lines: theorem rates for the step sizes used, up to constants.

### Arxiv Url
https://arxiv.org/abs/2605.11289

### Openreview Url
https://openreview.net/forum?id=qVHRXJt8X2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.11289

###  Split
train

---

## Paper 404
### Arxiv Id
2605.11327

### Title
Neural Statistical Functions

### Authors
['Daniel Xu', 'Yuxin Xie', 'Minghao Guo', 'Haixu Wu', 'Wojciech Matusik']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural surrogates for simulators are normally queried at one operating condition at a time (one time step, one angle of attack, one impact angle). Many engineering questions instead need a statistic of the response over a range of conditions, such as the mean energy over a time window, a pressure quantile over an angle-of-attack range, or the maximum stress over a range of impact angles. The standard answer is Monte Carlo: evaluate the surrogate at many sampled conditions and aggregate, which costs many forward passes per query and is noisy when the sample count is small.

### Method
The paper trains a network h̃θ(x, s) to output the prefix statistic h̃(x, s) = (1/s) ∫_0^s ψ(x, t) dt in quantile space s ∈ (0, 1], where ψ is the per-condition response, or a transform of it for max and quantile. An interval statistic over [s0, s1] is then (s1 h̃(x, s1) − s0 h̃(x, s0)) / (s1 − s0), which takes two network evaluations. Training uses the identity s ∂s h̃ + h̃ = ψ: the loss is ||h̃θ(x, s) − sg(ψ(x, s) − s ∂s h̃θ(x, s))||², with ∂s computed by finite differences, ψ supplied by a pretrained single-condition predictor at random s, plus a ground-truth data term weighted by λ_data = 0.1.

For the claim, the system is a synthetic 2D trajectory with 7 parameters x = (a, b, φr, ω0, α, φω, φ0), radius r(s) = a + bs + 0.1 sin(2πs + φr) and angular speed η'(s) = ω0 + 2πα cos(2πs + φω). The target is the interval mean of kinetic energy r'(s)² + (r(s) η'(s))², which has an analytic reference. There are 2,000 training and 500 test trajectories. Both the single-condition predictor and h̃θ are 4-layer SiLU MLPs (width 256) on input x ⊕ s. The baseline is a Monte Carlo average of the single-condition MLP at K uniformly sampled s in [s0, s1], with K ∈ {10, 50, 100, 200, 400}. The error is relative ℓ2 against the analytic interval mean, binned by interval width from 0.50 to 0.92.

### Claim
On held-out 2D dynamical-system trajectories, the neural statistical function's interval-mean energy estimate from 2 network evaluations has relative ℓ2 error 0.019 to 0.036 against the analytic mean at interval widths 0.50 to 0.92. This is lower than Monte Carlo with K=50 single-model evaluations at every width (0.042 to 0.080) and lower than K=100 at every width (0.031 to 0.054). For widths ≥ 0.80 it is also lower than K=400 (0.019 to 0.022 vs. 0.022 to 0.025).

### Claim Source
Table 4, page 17 (same data plotted in Figure 4c, page 7)

### Metric
Relative ℓ2 error of the interval mean against the analytic interval mean, binned by interval width (lower is better). MC entries are mean ± 1 standard error over 5 sampling seeds; the method's numbers are single values with no error bar.

### Comparison
Neural statistical function (2 evaluations of h̃θ) vs. Monte Carlo averaging of the pretrained single-condition MLP with K = 10, 50, 100, 200, 400 samples

### Falsification Criterion
A reimplementation in which the neural statistical function's relative ℓ2 error is not below MC K=50 at most widths, or not below MC K=100 at widths ≥ 0.80, against the analytic interval mean on held-out trajectories.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x388 at 0x1CBD1EDC6E0>

### Image Kind
table

### Caption
Table 4: Spiral integral relative L2 (relL2) vs. analytic ground truth. Neural statistical function vs. MC at K ∈ {10, 50, 100, 200, 400}. MC entries are mean ± 1 standard error over 5 seeds.

### Arxiv Url
https://arxiv.org/abs/2605.11327

### Openreview Url
https://openreview.net/forum?id=DHWVdjJrLt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.11327

###  Split
train

---

## Paper 405
### Arxiv Id
2605.11448

### Title
Deep Minds and Shallow Probes

### Authors
['Su Hyeong Lee', 'Risi Kondor']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Probing trains a lightweight classifier on frozen hidden states to test whether a property is represented. Linear probes are the default because they are too weak to solve the task themselves, but higher-order probes are usually introduced ad hoc. The paper argues that behaviorally equivalent language models have final-layer representations related by an invertible affine map, and proves that the only finite-dimensional probe families stable under affine reparameterization are polynomials of bounded degree, with linear probes as degree 1. Degree-2 low-rank (CP) probes are singled out as a coordinate-stable structured family, and the practical prediction is that concepts that are genuinely degree-2, such as subject-verb number agreement (a product of subject and verb number features), need a degree-2 probe.

### Method
Pythia-70m, 160m and 410m are run on UD English-EWT sentences (one forward pass per sentence, bfloat16); each word's hidden state is the last subword piece at the middle layer (layers 3, 6 and 12 of 6, 12 and 24 by default in E.3, but Table 18 uses layer 16 for 410m), centered by the training mean. A bank of 30 one-vs-rest logistic-regression probes (scikit-learn, C = 1.0) is trained for 5 UD categories: POS tag, morphological number, tense, punctuation class and coarse dependency relation. For a subject token and a verb token, the 30 probe scores at each are concatenated into a 60-dimensional score vector S.

The task is to classify whether a (subject, verb) pair agrees in number. Pairs are formed across sentences for both classes (positives: subject and verb from different sentences with the same number; negatives: different number) to avoid sentence-identity confounds, with class-balanced subsampling (about 4,000 balanced training pairs). Three heads are fit on S: a linear logistic-regression head, a full quadratic logistic head (all degree-2 monomials, 1,830 features), and an affine-completed CP rank-1 degree-2 head, f(S) = a(<v1,S> + b1)(<v2,S> + b2) + g(S) with g linear, trained with BCE loss by PyTorch L-BFGS (strong-Wolfe line search) with 30-50 random restarts, choosing the best by validation AUROC. Test AUROC is reported as mean ± std over 10 resamples.

### Claim
On cross-sentence subject-verb agreement pairs from UD English-EWT, a CP rank-1 degree-2 head on the 60-d probe-score vector reaches test AUROC 0.901 / 0.930 / 0.955 on Pythia-70m / 160m / 410m, versus 0.733 / 0.740 / 0.755 for a linear head (+16.8 to +20.0pp) and 0.819 / 0.855 / 0.872 for a full quadratic head on the same scores.

### Claim Source
Table 1, page 7 (full breakdown in Table 20, page 60)

### Metric
Test AUROC for agreement vs. disagreement (higher is better); ± is std over 10 resamples of the balanced pair set

### Comparison
CP rank-1 (affine-completed degree-2) head vs. linear head and full quadratic head, all trained on the same 60-d score vector of 30 primitive probes at the subject and verb tokens; Table 20 also gives raw-activation linear-concat and bilinear baselines

### Falsification Criterion
Re-running the pipeline on any of the three Pythia models, the CP rank-1 head's test AUROC on agreement exceeds the linear head's by less than about 10pp, or the full quadratic head matches or beats CP rank-1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x394 at 0x1CBD1EDC7D0>

### Image Kind
table

### Caption
Table 1: Cross-token score-space composition (AUROC, mean ± std over 10 resamples). On subject–verb agreement, a degree-2 cross-token target by construction, CP rank-1 outperforms the linear head by 16.8–20.0pp across all three Pythia scales; the gap persists on a harder XOR variant. Full per-target breakdown in Appendix F.14.

### Arxiv Url
https://arxiv.org/abs/2605.11448

### Openreview Url
https://openreview.net/forum?id=OwCwpsL5eB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.11448

###  Split
train

---

## Paper 406
### Arxiv Id
2605.11617

### Title
MIST: Reliable Streaming Decision Trees for Online Class-Incremental Learning via McDiarmid Bound

### Authors
['Phu-Hoa Pham', 'Chi-Nguyen Tran', 'Phu-Quy Nguyen-Lam', 'Dao S Minh', 'Trung-Kiet Huynh', 'Long Tran-Thanh']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In online class-incremental learning on tabular streams, a model sees each sample once, cannot store past samples, and must absorb new classes as they appear. Streaming decision trees update only local leaves and never revise committed splits, which in principle avoids catastrophic forgetting, but standard Hoeffding trees break down in this setting: their split confidence radius grows with the number of classes, and child leaves restart from empty statistics after a split. Global exemplar-free methods (streaming LDA/QDA, nearest class mean, recursive least squares) work well on near-Gaussian data but rely on Gaussian class-conditional assumptions.

### Method
MIST is a Gini-based streaming tree. A leaf splits only when the gap between the best and second-best Gini gain exceeds a class-count-independent McDiarmid radius eps = sqrt(32 ln(2dm/delta)/n) (d features, m candidate thresholds). At a split, child leaves inherit parent statistics: truncated-Gaussian moment projection for the split feature, unchanged parameters for other features, and class mass rescaled by a discount alpha = 0.6. Each leaf keeps per-class KLL quantile sketches (k = 64) whose class-conditional medians supply candidate thresholds.

MIST-G predicts at leaves with Gaussian Naive Bayes. MIST-K (the claim's method) instead estimates each per-feature class likelihood from the sketch CDF, p(x_j | c) = (F(x_j + h_j) - F(x_j - h_j) + eps_s) / (2 h_j + eps_s), with h_j the local inter-quantile spacing, combined under a Naive Bayes factorisation. Defaults: grace period 200, delta 0.10, tie 0.05, eps_s = 1.0. The AngularSectors stream has K = 4 classes, d = 8 features, 2 tasks: samples lie on a 2D ring in two signal features and the class is the angular sector, so all classes share mean ~0 and identical covariance. Baselines (SLDA, SQDA with shrinkage 1e-4, ARF with 10 trees and no drift detection, PEC) follow the same single-pass, exemplar-free protocol; final mean accuracy is reported.

### Claim
On the AngularSectors stress-test stream (K=4, d=8, 2 tasks, strict online class-incremental protocol), MIST-K reaches final mean accuracy 0.436 ± 0.017, while every other method stays near chance (0.25): MIST-G 0.241 ± 0.010, SLDA 0.240 ± 0.041, SQDA 0.235 ± 0.015, ARF-NR 0.255 ± 0.021, PEC 0.302 ± 0.046.

### Claim Source
Table 4, page 9

### Metric
final mean accuracy over tasks (higher is better), mean ± std over 5 seeds

### Comparison
MIST-K vs. MIST-G, SLDA, SQDA, ARF-NR (10 trees, no drift reset) and PEC on the same synthetic stream

### Falsification Criterion
On a regenerated AngularSectors stream, MIST-K does not exceed the best of the other methods (PEC, ARF-NR, SQDA) by more than the seed std, or MIST-K itself stays near chance (below ~0.30).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1111x227 at 0x1CBD1EDC8C0>

### Image Kind
table

### Caption
Table 4: Stress-test results (mean ± std over 5 seeds) on non-Gaussian synthetic streams.

### Arxiv Url
https://arxiv.org/abs/2605.11617

### Openreview Url
https://openreview.net/forum?id=YsDOcP6Vpb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.11617

###  Split
train

---

## Paper 407
### Arxiv Id
2605.11694

### Title
Augmented Lagrangian Method for Last-Iterate Convergence for Constrained MDPs

### Authors
['Michael Lu', 'Max Lin', 'Mo Chen', 'Sharan Vaswani']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In constrained MDPs (CMDPs) an agent maximizes discounted reward while keeping a discounted constraint value above a threshold. Standard primal-dual policy-gradient methods only have guarantees for the mixture of all iterates, but in practice people deploy the last policy, which can oscillate and violate the constraints. Prior last-iterate methods add regularization or non-standard modifications (such as projecting onto a restricted simplex) and are either hard to implement or limited to tabular settings. The paper proposes using the classic inexact augmented Lagrangian (AL) method, with each AL subproblem solved by a policy-gradient-style method, to get a practical algorithm with last-iterate guarantees.

### Method
Algorithm 1 runs T outer AL iterations. Each iteration approximately maximizes the augmented Lagrangian L_β(π, λ) (reward value plus a quadratic penalty on constraint violation with penalty β) over the policy for K inner steps, then updates the multiplier λ. The AL policy gradient equals a standard policy gradient for a pseudo-reward Γ(π): the reward r when the constraint is slack enough, otherwise r + c·(b + λ/β − V_c^π(ρ))·β. For log-linear policies π_θ(a|s) ∝ exp(⟨φ(s,a), θ⟩), the inner solver is projected PQA (PPQA, Algorithm 4): a Q-ascent target policy is computed from the pseudo-reward Q-function and then projected onto the log-linear class by minimizing a surrogate for n inner steps.

Figure 3 uses Constrained Cliff World (21 states, 4 actions, γ = 0.9, uniform initial distribution, reward +1 at the goal, cost −1 for falling into the cliff, threshold b = −0.17) with tile-coded features of dimension d = 60 < SA (feature set (d, tiles, tile size) = (60, 4, 3)). Baselines: Lin-RPG-PD (regularized NPG primal-dual, Ding et al. 2023, with compatible-function-approximation regression for the gradient), policy-based ReLOAD (Moskovitz et al. 2023), and PPO-Lag. Fixed settings: PPQA-ALM T = 10, K = 100, n = 250, β = 10; baselines T = 1000. Hyperparameters were grid-searched (Table 5), and the reported configuration is the one with the smallest optimality gap among those whose final policy satisfies b − V_c(ρ) ≤ ε = 0.001. Metrics are the optimality gap of the reward value and the constraint violation, plotted against gradient evaluations.

### Claim
On Constrained Cliff World with log-linear policies (tile-coded features, d = 60), PPQA-ALM reaches an optimality gap of about 0.00-0.01 after about 100 of 1000 gradient evaluations and stays there with constraint violation near zero, whereas Lin-RPG-PD remains at about 0.44-0.48 and ReLOAD plateaus at about 0.07 for the whole run; PPO-Lag also reaches about 0.01-0.03.

### Claim Source
Figure 3, page 9

### Metric
Optimality gap of the reward value V_r (lower is better) and constraint violation (closer to 0 or negative is better), against gradient evaluations; single curves with no seeds or error bars reported; values below are read off the plot and approximate

### Comparison
PPQA-ALM vs. Lin-RPG-PD (comparable theoretical guarantees), ReLOAD and PPO-Lag, each with grid-searched hyperparameters, on the same environment and features

### Falsification Criterion
With the same environment, features and grid search, PPQA-ALM's final optimality gap is not clearly below Lin-RPG-PD's (e.g. Lin-RPG-PD also reaches a gap below about 0.1 within 1000 gradient evaluations), or PPQA-ALM's final policy does not satisfy the constraint to within about 0.01.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1111x619 at 0x1CBD1EDCAD0>

### Image Kind
figure

### Caption
Figure 3: Comparing PPQA-ALM to Lin-RPG-PD, ReLoad and PPO-Lag with log-linear policies. Lin-RPG-PD has comparable theoretical guarantees in this setting, whereas ReLOAD and PPO-Lag are included as a competitive empirical benchmark. Following Asad et al. [2024] we use tile-coded features for construct φ with d = 60 < SA (see Section H for additional details). We find that PPQA-ALM reliably converges to the optimal policy, whereas both Lin-RPG-PD and ReLOAD perform poorly. While PPO-Lag achieves comparable performance, the method lacks any theoretical guarantees.

### Arxiv Url
https://arxiv.org/abs/2605.11694

### Openreview Url
https://openreview.net/forum?id=57dCx6dxTb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.11694

###  Split
train

---

## Paper 408
### Arxiv Id
2605.11840

### Title
Selection, Not Fusion: Radar-Modulated State Space Models for Radar-Camera Depth Estimation

### Authors
['Zhangcheng Hou', 'TOMOAKI OHTSUKI']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Radar-camera depth estimation turns a very sparse but metric automotive radar signal (40 to 100 returns per nuScenes frame within the front camera's field of view) and a camera image into a dense metric depth map, a cheap and weather-robust alternative to LiDAR. Existing methods combine radar and image features outside the backbone's sequence operator, through concatenation, confidence gating, or attention. Mamba-style fusion models stack both modalities before a shared selective scan, so the scan's selection parameters are still computed from one fused stream. The paper argues that radar should instead enter through the selection mechanism of the scan itself.

### Method
SemoDepth uses an ImageNet-pretrained ResNet-34 image encoder and a PCA-GM graph network (GSE, following TacoDepth) over up to 512 radar returns, each described by (y/H, x/W, d/dmax). The radar output is scattered into a feature map and projected to each decoder level. In Radar-Modulated Selection (RMS), radar adds zero-initialised learned terms to the Mamba step size Δ (through a sigmoid gate with bias −2) and to the readout C. The input projection B is computed from the image only, the state matrix A is a trained constant, and radar never enters the scanned token stream, so at initialisation the block equals a vanilla image Mamba. The Multi-View Scan Pyramid (MVSP) decoder applies full-image four-direction RMS at the two coarsest levels, windowed RMS (w = 8) around projected radar returns at the middle level, and FiLM at the two finest levels.

Training on nuScenes (700/150/150 scene split, 900×1600 front camera): the target is LiDAR accumulated over 160 sweeps with a light filter on the upper image, combined with a single-sweep sparse target. The loss is log-space L1 against the single-sweep target + Huber(5 m) against the accumulated target + 0.5·gradient L1 + sparse L1 in metres against the single-sweep target. Optimiser is Adam at lr 1e-4 with the TacoDepth step schedule, batch 12, bf16, up to 50 epochs, and the checkpoint with the lowest val MAE@80 is kept. The matched baseline FusionMamba† is the authors' reimplementation of FusionMamba (dual-encoder VSSM_Fusion with cross-modal SS2D fusion at every scale, i.e. fusion before the scan). It is trained with the same supervision, loss, optimiser and schedule at about 38 M parameters. Evaluation uses single-sweep sparse LiDAR within 50/70/80 m.

### Claim
On nuScenes, SemoDepth reaches MAE@80 of 1285.2 ± 0.9 mm, 19.2% below the matched-recipe Mamba fusion baseline FusionMamba† (1590.5 mm), and also beats it at 0–50 m (940.1 vs. 1179.9) and 0–70 m (1199.8 vs. 1483.3).

### Claim Source
Table 1, page 6 (matched-baseline details in Section 4.3 and Table 10, page 14)

### Metric
MAE in mm against single-sweep sparse LiDAR within 50/70/80 m (lower is better); RMSE also reported. ± is std over three training seeds for SemoDepth; FusionMamba† is reported without an error bar (the paper does not state a seed count for it).

### Comparison
SemoDepth (RMS + MVSP) vs. FusionMamba† (Mamba fusion before the scan), both trained by the authors with the same target, loss, optimiser, schedule and about 38 M parameters. Other rows in Table 1 are copied from the original publications and are not matched.

### Falsification Criterion
With both models trained under the same recipe on nuScenes, SemoDepth's MAE@80 is not clearly lower than FusionMamba†'s, for example a gap well under ~10% or a gap within the run-to-run spread of either model.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x505 at 0x1CBD1EDCB30>

### Image Kind
table

### Caption
Table 1: Comparison with published radar camera depth methods on nuScenes. Time is single frame latency, measured on identical hardware for methods with a runnable release. Baseline MAE and RMSE come from the original publications. † Our reimplementation of FusionMamba for depth completion, trained with the supervision, optimiser, and loss of SemoDepth at a matched parameter budget. SemoDepth reports the mean and standard deviation over three seeds. Best per column in bold.

### Arxiv Url
https://arxiv.org/abs/2605.11840

### Openreview Url
https://openreview.net/forum?id=iI7mIVsbZn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.11840

###  Split
train

---

## Paper 409
### Arxiv Id
2605.11841

### Title
Minimax Rates and Spectral Distillation for Tree Ensembles

### Authors
['Binh Vu', 'David Watson']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Random forests and gradient boosting machines are strong tabular learners but their fitted models are large (megabytes to hundreds of megabytes), which rules them out for microcontrollers and other memory-constrained devices with budgets under 1MB. Existing compression methods either prune the ensemble (ForestPrune, LOP), extract rules (FIRE, TreeExtract, SSF) or distill into a single tree, and most fix an accuracy tolerance rather than a target size. The paper argues from a spectral view of tree ensembles that most of a forest's predictive signal sits in a few leading eigenfunctions of its kernel, so a tiny model that learns those eigenfunctions can replace the forest.

### Method
SCATE (Spectral Compression of Adaptive Tree Ensembles) fits an RF (250 trees, max_depth 15), builds the N x N empirical RF kernel K (per-tree leaf co-membership indicators normalized by leaf size, averaged over trees) on the training data, and takes its top m = 50 eigenpairs (Psi, Lambda). It stores the coefficient vector c = Lambda_m Psi_m^T y and trains a small SiLU MLP g: x -> R^m to regress the m eigenvector values at each training point, with a loss weighting each output's MSE by (lambda_j / lambda_1)^2 plus an orthogonality penalty (gamma = 0.001) on the minibatch outputs. The test prediction is sum_i c_i g_i(x). (For GBMs the same is done with the SVD of the boosting smoother matrix.)

Compression benchmark: for each method a hyperparameter sweep produces many (size, score) points; the reported score is the best test R2 (regression) or accuracy (binary classification) among models whose measured size (minimal inference objects; for SCATE the serialized state_dict plus coefficient array) is at most 10KB or 100KB. SCATE sweeps width in {4,8,16,32,64,128} and depth in {1..5}; LOP sweeps tolerance 0.01-1 (10-minute timeout); FIRE alpha 10-100; ForestPrune and TreeExtract over logspace grids; SSF threshold 0-0.5. 75/25 train-test split, 10 repetitions with different splits and seeds.

### Claim
When a random forest is compressed to at most 10KB, SCATE achieves higher test R2 than every pruning/rule-extraction baseline on abalone (0.561 ± 0.004 vs. best baseline LOP 0.504 ± 0.009), concrete (0.801 ± 0.008 vs. LOP 0.741 ± 0.021) and friedman_1 (0.822 ± 0.006 vs. LOP 0.759 ± 0.012), with abalone matching the uncompressed RF (0.548).

### Claim Source
Table 6 (Appendix E.4), page 42; summarized without errors in Table 1, page 9

### Metric
test R2 (higher is better) of the best model within the 10KB size budget; ± is standard error across up to 10 runs (different splits and seeds)

### Comparison
SCATE (m = 50) vs. ForestPrune, LOP, FIRE, TreeExtract and SSF, all compressing the same RF under the same 10KB budget; uncompressed RF R2 as reference

### Falsification Criterion
On abalone, concrete or friedman_1 at the 10KB budget, SCATE's mean test R2 over 10 splits does not exceed the best baseline (typically LOP) by more than the combined standard errors, or LOP/FIRE/ForestPrune reaches SCATE's R2 within 10KB.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=669x1938 at 0x1CBD1EDCCE0>

### Image Kind
table

### Caption
Table 6: RF compression benchmark. Scores and base sizes are mean ± standard error across available runs. Base sizes use MiB. Bold entries lie within one standard error of the highest mean. Superscripts [n] indicate fewer than ten contributing runs. NA denotes no within-budget result; TO denotes no candidate result within time limit.

### Arxiv Url
https://arxiv.org/abs/2605.11841

### Openreview Url
https://openreview.net/forum?id=5uMDws28Ir

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.11841

###  Split
train

---

## Paper 410
### Arxiv Id
2605.11936

### Title
From Noise to Diversity: Random Embedding Injection in LLM Reasoning

### Authors
['Heejun Kim', 'Seungpil Lee', 'Jewon Yeom', 'Jaewon Sok', 'Seonghyeon Park', 'Jeongjae Park', 'Taesup Kim', 'Sundong Kim']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Soft-prompt methods for LLM reasoning (prompt tuning, TTSV, SoftCoT, LTPO and others) insert trained continuous vectors into the model input and attribute their gains to the learned content of those vectors. The act of injecting out-of-vocabulary embeddings, which all such methods share, has not been separated from the effect of training. The paper uses untrained random embeddings as a control to test whether injection by itself changes reasoning behaviour, which matters for how soft-prompt gains should be interpreted.

### Method
A Random Soft Prompt (RSP) of length L is a sequence of L vectors drawn i.i.d. from an isotropic Gaussian N(mu_E * 1, sigma_E^2 * I), where mu_E and sigma_E are the mean and standard deviation over all entries of the model's pretrained token-embedding matrix. Nothing is trained. In the default suffix position, the RSP embeddings are inserted at the embedding level right after the question tokens, immediately before the user turn's end-of-turn token (<|im_end|>). A fresh RSP is drawn for each rollout.

The claimed setting is 'format mismatch': Qwen2.5-Math base models (7B and 1.5B), which were not trained on a chat template, are prompted with the ChatML template (system: 'Please reason step by step, and put your final answer within \boxed{}.'). Accuracy is measured with greedy decoding (max 3,072 new tokens) on MATH-500 and GSM8K, with and without the RSP; L is chosen per model and benchmark from {10, 15, 20} (L = 20 for both ChatML base models on MATH-500 and GSM8K, Table 7).

### Claim
When Qwen2.5-Math base models are prompted with a ChatML template they were not trained on, appending a suffix RSP (L = 20, greedy decoding) raises accuracy from 52.20% to 70.40% on MATH-500 and from 58.30% to 75.97% on GSM8K for the 7B model, and from 34.40% to 51.00% (MATH-500) and 37.45% to 50.64% (GSM8K) for the 1.5B model.

### Claim Source
Table 2, page 6 (full per-position breakdown in Table 6, Appendix A, page 14)

### Metric
exact-match accuracy (%) under greedy decoding, higher is better; single run, no error bars reported

### Comparison
ChatML-prompted Qwen2.5-Math-7B and Qwen2.5-Math-1.5B base models without RSP (Baseline) vs. the same prompt with a suffix RSP

### Falsification Criterion
With the ChatML prompt and greedy decoding, adding a suffix RSP (L = 20) to Qwen2.5-Math-7B or -1.5B improves MATH-500 or GSM8K accuracy by less than about 5 pp, or the gain disappears when averaged over several independent RSP draws.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x333 at 0x1CBD1EDCD40>

### Image Kind
table

### Caption
Table 2: Accuracy (%) across model configurations and benchmarks. Values in parentheses indicate the difference from the baseline. Full per-position breakdown is in Appendix A.

### Arxiv Url
https://arxiv.org/abs/2605.11936

### Openreview Url
https://openreview.net/forum?id=2tl55s2775

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.11936

###  Split
train

---
