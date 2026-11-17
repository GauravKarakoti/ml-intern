# NeurIPS 2026 Papers — Batch 4

## Paper 31
### Arxiv Id
2508.16007

### Title
Data Auctions for Retrieval Augmented Generation

### Authors
['Minbiao Han', 'Seyed A Esmaeili', 'Michael Albert', 'Haifeng Xu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Data owners such as news publishers increasingly license content to generative-AI platforms for retrieval-augmented generation (RAG). The paper models a seller who auctions a database of points (documents or images) to several AI platforms, each data point going to at most one buyer. A buyer's value for a dataset is its private scalar type θ_i times a weighted coverage function: a database point j counts as covered if some allocated point lies within radius r_ij of it in embedding space. Maximizing total welfare under exclusive allocation is NP-hard even with two bidders, and standard combinatorial-auction allocators (greedy, continuous greedy) are not monotone, so they are not incentive compatible.

### Method
LPR solves an LP relaxation with fractional allocation X̄_ij (each point's allocations sum to at most 1) and coverage C̄_ij ≤ Σ_{j' within r_ij of j} X̄_ij', then assigns each point independently to bidder i with probability X̄_ij, giving a (1 − 1/e) approximation. LPRMono adds 'data burning': bidder i receives its rounded dataset only with probability ρ_i = (1 − 1/e)·C̄_i / E[C_i] (otherwise nothing), so its expected coverage is exactly (1 − 1/e)·C̄_i, which is monotone in its bid and allows Myerson-style truthful payments. The baseline GREEDY loops over data points and gives each point to the bidder with the largest marginal value gain.

For the runtime experiment the database is ResNet embeddings of CIFAR-10 training images (d = 2048, public embeddings from MatthewWilletts), subsampled to n ∈ {1000, 5000, 10000, 15000, 20000}, with m = 3 buyers. Types θ_i are drawn uniformly from {0, 0.1, ..., 0.9}; radii r_ij = α_i·R_c with α_i ~ U[0, 1] and R_c the mean pairwise Euclidean distance among 100 random points of point j's class; weights w_ij are constant within a class, drawn U[0, 1] and normalized to sum to 1 per buyer. Each setting is repeated on 50 random instances and wall-clock runtime is recorded.

### Claim
On CIFAR-10 embedding instances with m = 3 buyers, LPRMono runs much faster than GREEDY at every database size tested: log(runtime in seconds) is about −0.7 vs. 1.3 at n = 1000, 1.9 vs. 4.9 at n = 5000, and 4.65 vs. 8.2 at n = 20000, with non-overlapping 95% confidence bands (roughly a 20–35x speedup if the log is natural).

### Claim Source
Figure 1, page 11

### Metric
log(runtime in seconds), lower is better; curves are means over 50 random instances with 95% confidence bands; values are read off the plot and approximate; the log base is not stated

### Comparison
LPRMono (LP solve + randomized rounding + data burning) vs. GREEDY allocation, same CIFAR-10 instances, varying n

### Falsification Criterion
With reasonable implementations of both algorithms on the same CIFAR-10 instances (m = 3, n = 5000–20000), GREEDY is not clearly slower than LPRMono (e.g. less than ~5x slower, or the gap shrinks or reverses as n grows).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=861x763 at 0x1CBC7D4FEC0>

### Image Kind
figure

### Caption
Figure 1: Runtime in seconds of each algorithm.

### Arxiv Url
https://arxiv.org/abs/2508.16007

### Openreview Url
https://openreview.net/forum?id=EtzYBT7sG8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2508.16007

###  Split
train

---

## Paper 32
### Arxiv Id
2508.18741

### Title
Statistical Complexity of Soft Bellman Residual Minimization

### Authors
['Enoch H. Kang', 'Kyoungseok Jang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Offline RL and inverse RL fit value functions or rewards from a fixed batch of logged transitions. Bellman residual minimization (BRM) fits a Q-function by minimizing the mean-squared Bellman error (MSBE). With entropy regularization ('soft' BRM) and a bi-conjugate reformulation, BRM becomes a min-max problem. Prior work showed that stochastic gradient descent-ascent (SGDA) converges globally on this problem under Polyak-Lojasiewicz (PL) geometry. How many offline samples SGDA needs was still open: earlier BRM sample-complexity results either assume an exact (oracle) solver or give O(n^-1/2) rates.

### Method
Soft BRM is written as min over Q_w, max over an auxiliary function zeta_v, of the empirical average of a per-sample saddle loss f(w, v; s, a, s') = (TD loss of Q_w) - beta^2 (V_Q(s') - zeta_v(s, a))^2 (Eq. 3-5). It is solved by minibatch SGDA (Algorithm 1): a descent step on w and an ascent step on v with dual stepsize ratio kappa_v. Under PL, quadratic-growth and smoothness conditions, the paper proves O(1/n) on-average primal argument stability (Theorem 2) and an O(1/n + 1/T) excess population risk / excess MSBE for the SGDA output (Theorem 5).

Numerical check (Section 4, Appendix E): a soft MDP with |S| = 5, |A| = 3, beta = 0.9, eta = 1, rewards ~ Unif[0,1], P(.|s,a) = 1/2 delta_s + 1/2 Dirichlet(1), and a uniform behavior policy. Q_w (one-hot state -> |A| outputs) and zeta_v (one-hot state-action -> scalar) are two-layer softplus networks of width H in {8, 16, 32} with NTK parameterization. SGDA uses B = 32, eta_t = 400/(2000 + t), kappa_v = 2 and T = 40,000. The data are n in {100, ..., 6400} transitions, either i.i.d. from the stationary distribution mu or from a single stationary trajectory. The excess population MSBE of the output is computed exactly from P; since Q* is representable, it equals the excess risk. Each (n, H) setting uses 50 repetitions, and the slope is a least-squares fit of log(mean) on log n over n >= 200, with a 95% bootstrap interval over repetitions.

### Claim
On the 5-state, 3-action soft MDP with i.i.d. data and width-16 networks, the excess population MSBE of the SGDA output decays as n^-1: the fitted log-log slope over n = 200..6400 is -1.00 (95% bootstrap interval [-1.05, -0.95]), n x excess MSBE stays between 0.385 and 0.443, and every width and data regime has a slope interval that excludes -1/2.

### Claim Source
Table 6, page 28 (Appendix E); also Figure 1, page 10

### Metric
n x excess population MSBE (mean +/- standard error over 50 repetitions) and the fitted slope of log(excess MSBE) vs log n over n >= 200, with a 95% bootstrap interval over repetitions

### Comparison
Observed decay rate of the SGDA output's excess MSBE vs the theorem's predicted n^-1 rate and the n^-1/2 rate of prior bounds, across widths H = 8/16/32, i.i.d. vs single-trajectory data, and against the exact empirical minimizer

### Falsification Criterion
Rerunning the stated setup gives a fitted slope (n >= 200) whose 95% bootstrap interval excludes -1 or includes -1/2 for H = 16 i.i.d. data, or n x excess MSBE grows steadily with n (for example, a clear upward trend from 0.44 at n = 200 to well above 1 at n = 6400).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x455 at 0x1CBC7D4FFE0>

### Image Kind
table

### Caption
Table 6: n times the excess population MSBE of the SGDA output (mean ± standard error), and of the exact empirical minimizer on the datasets of the i.i.d. H = 16 runs.

### Arxiv Url
https://arxiv.org/abs/2508.18741

### Openreview Url
https://openreview.net/forum?id=QJrpoS9mBV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2508.18741

###  Split
train

---

## Paper 33
### Arxiv Id
2508.21380

### Title
The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network

### Authors
['Elias Sandmann', 'Sebastian Lapuschkin', 'Wojciech Samek']

### Presentation
oral

### Track
main

### Difficulty
standard

### Background
Mechanistic interpretability work has found learned algorithms inside networks, including look-ahead in Leela Chess Zero's policy network (Jenner et al., 2024). Those studies show the algorithms exist and matter when the model succeeds. This paper asks whether a learned algorithm actually determines the output. It reports 'forgotten puzzles': tactical chess puzzles where intermediate layers of Leela's policy network pick the correct move but the final layer overrides it with a safer quiet move. The authors argue that learned safety priors cause the override, not a failure of look-ahead.

### Method
The network is Leela Chess Zero T82-768x15x24h (15-layer Post-LN encoder transformer, one token per square), used as a policy network without search. Puzzles are the 10,000-puzzle Lichess set from Ruoss et al. (2024); a puzzle counts as solved if argmax move selection reproduces all of the player's principal-variation moves or delivers checkmate. The unsteered full model solves 88.6%.

Concepts are Stockfish 8 handcrafted evaluation terms. For a concept c, the concept preference of the full model is Delta c_L = sum over legal moves of pi(m) * (c(s') - c(s)). The steering vector for layer l is the gradient of Delta c_L with respect to the residual stream after layer l, averaged over 10,000 CCRL positions and all 64 squares and normalized to unit length. It is added to every square as h' = h + alpha * E[||h||] * v_hat, with alpha in {+-0.25, ..., +-1.5}. Strength is chosen per concept and layer on a random half of the puzzles and the solve rate is measured on the other half, repeated over 200 random splits. The control is 50 isotropic Gaussian unit vectors evaluated with the same protocol.

### Claim
Steering Leela's residual stream after layer 13 against the 'opponent threats' safety concept raises the held-out puzzle solve rate to 92.43 ± 0.25%, vs. 88.6% unsteered and about 89% for random directions under the same protocol; the fixed setting (alpha = -0.5) recovers 71.7% of the 8,595 held-out forgotten puzzles.

### Claim Source
Figure 6 (right), page 8; exact values in Section 3.3 and Appendix O, page 84

### Metric
Held-out puzzle solve rate (%) on the 10,000 Lichess puzzles (full principal variation correct), higher is better; ± is std over 200 random half/half cross-validation splits, not over seeds. Random baseline: mean of 50 random unit vectors, 95% CI across vectors.

### Comparison
Opponent-threats gradient steering at layer 13 vs. the unsteered model and vs. random-direction steering with the same strength selection protocol

### Falsification Criterion
With the released network and puzzle set, layer-13 opponent-threats steering (strength chosen on held-out halves) does not exceed the random-direction baseline at layer 13 by more than about 1 point, or the fixed alpha = -0.5 setting recovers well under half of the forgotten-puzzle set.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x622 at 0x1CBD1D2C080>

### Image Kind
figure

### Caption
Figure 6: Safety-related concept analysis across layers. Left: Mean concept preference Delta c_l for four safety-related concepts, measured in centipawns with 95% CI. Late layers shift from aggressive toward conservative concept preferences. Right: Held-out solve rate when steering with each concept's gradient, with the strength alpha in {±0.25, ±0.5, ..., ±1.5} selected per layer on half of the puzzles and evaluated on the other half. Lines show the mean and shaded areas one standard deviation across 200 random splits. Steering against the late-layer safety preferences substantially improves solve rates, peaking at layer 13. The gray line shows the mean of 50 random unit vectors under the same protocol, with 95% CI across vectors, while the dashed line indicates the unsteered baseline.

### Arxiv Url
https://arxiv.org/abs/2508.21380

### Openreview Url
https://openreview.net/forum?id=ULhusDnCQy

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2508.21380

###  Split
train

---

## Paper 34
### Arxiv Id
2509.11311

### Title
Prompts to Proxies: Emulating Human Preferences via a Compact LLM Ensemble

### Authors
['Bingchen Wang', 'Zi-Yu Khoo', 'Jingtan Wang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs are increasingly used as stand-ins for human survey respondents, but off-the-shelf models collapse toward central tendencies, and demographic-conditioning approaches need individual profiles and still do not reliably match population response distributions. The paper asks whether aggregate survey response distributions of a target population can be reconstructed from public survey data alone, with no individual demographic data and no fine-tuning, by treating a set of prompted LLM 'proxy agents' as a basis and learning weights over them.

### Method
Each survey's questions are split 7:1.5:1.5 into train/validation/test. Stage 1 (active endowment generation) builds a pool of up to 300 proxy agents with Gemini-2.0-flash: profiles ('endowments') are generated from an attribute bank organized into modes, plus survey- and question-specific attributes extracted by an LLM; over 5 update steps, modes are sampled via softmax over a variability score based on normalized response entropy on training questions, with question patching for the 3 lowest-entropy questions (75% of budget) and mixed modes triggered at t=2. Stage 1 never sees human ground truth.

Stage 2 fits constrained lasso weights over agents' one-hot answers to match ground-truth option proportions on train+validation questions (per-question mass constraint relaxed to a quadratic penalty, lambda=100; alpha by CV). Baselines use the same 300-agent budget and the identical Stage 2: Vanilla (LLM asked to generate diverse profiles conditioned on the survey topic) and PERSONA (300 profiles randomly sampled from the PERSONA census-derived dataset). Metric is option-level MSE on held-out test questions, over 14 Pew American Trends Panel waves from OpinionsQA.

### Claim
On 14 ATP waves with a 300-agent budget and identical lasso aggregation, P2P's held-out test MSE averages 0.014 versus 0.025 for Vanilla and 0.029 for PERSONA, and is lower than both baselines on every wave (e.g. W42: 0.011 ± 0.000 vs. 0.029 ± 0.005 and 0.036 ± 0.001; W82: 0.008 ± 0.002 vs. 0.021 ± 0.004 and 0.021 ± 0.002).

### Claim Source
Table 3 (Appendix D.1), page 34; means also in Table 1, page 8

### Metric
Test MSE of option-level response proportions on held-out questions (lower is better); mean over 3 runs with sample SD in parentheses. 1-JSD (higher better) and EMD (lower better) also reported.

### Comparison
P2P (entropy-guided attribute-based endowment generation) vs. Vanilla and PERSONA endowment pools, all with 300 agents, Gemini-2.0-flash, and the same constrained-lasso Stage 2

### Falsification Criterion
With matched budget, backbone and Stage 2, P2P's average test MSE over the 14 waves is not clearly below the best baseline's (e.g. the gap is within run-to-run SD), or P2P fails to beat the best baseline beyond SD on most individual waves such as W42 and W82.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x1172 at 0x1CBD1D2C170>

### Image Kind
table

### Caption
Table 3: Full distribution metrics comparison across 14 ATP waves. MSE measures mean squared error of predicted response probabilities. 1-JSD (1 minus Jensen-Shannon Divergence) measures distributional similarity (higher is better). EMD (Earth Mover's Distance) measures distributional distance (lower is better). Each cell reports the mean over three runs, with the sample SD in parentheses below.

### Arxiv Url
https://arxiv.org/abs/2509.11311

### Openreview Url
https://openreview.net/forum?id=rSe48IgBEz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2509.11311

###  Split
train

---

## Paper 35
### Arxiv Id
2509.15543

### Title
Nonconvex Decentralized Stochastic Bilevel Optimization under Heavy-Tailed Noise

### Authors
['Xinwen Zhang', 'Yihan Zhang', 'Heng Liang', 'Hongchang Gao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Bilevel optimization (an outer problem whose objective depends on the solution of an inner problem) underlies hyperparameter optimization, meta-learning and model pruning. Decentralized versions let workers holding local data solve it by peer-to-peer communication. Existing decentralized bilevel methods assume a strongly convex inner problem and stochastic gradients with finite variance, but gradients in deep learning, for example on language data, are often heavy-tailed. The usual fix is gradient clipping, whose threshold is hard to tune.

### Method
The bilevel problem with a nonconvex (PL) inner objective is rewritten via a penalty as a minimax problem min_{x,y} max_z f(x,y) + (1/delta)(g(x,y) - g(x,z)). D-NSVRGDA (Algorithm 1) has each worker keep STORM-style variance-reduced estimates of the gradients with respect to x, y and z, combine them with gradient tracking over the communication graph, and update each variable with a normalized step (step size times estimate / its norm), followed by neighbor averaging. No clipping is used.

Test problem (Synthetic Dataset I): hyperparameter optimization for a 2-layer MLP (100 -> 20 -> 1) for binary classification, where the inner problem fits the weights with per-unit exponentiated L2 penalties and the outer problem tunes the penalty hyperparameters x on validation loss. Data: X in R^{10000x100} and w standard Gaussian, labels y = sgn(Xw + alpha*xi) with Cauchy noise xi, alpha in {0.2, 0.1, 0.05}; equal-size validation and test sets. Eight workers on a line graph, batch 32 per worker, learning rate 0.001, momentum coefficient 0.9 and penalty parameter 0.3 for all methods. The key baseline D-SVRGDA is the same algorithm with the normalization step removed; D-SVRGDA-Clip adds clipping with thresholds 0.2-0.8; D-F2BSA variants are decentralized versions of a single-machine first-order bilevel method.

### Claim
On Synthetic Dataset I with Cauchy label noise, after 15,000 iterations D-NSVRGDA reaches an upper-level loss of about 0.02-0.04 for all three noise levels (alpha = 0.2, 0.1, 0.05), roughly a third of the un-normalized ablation D-SVRGDA (about 0.09-0.12) and below every clipped variant and D-F2BSA baseline (best about 0.10-0.14); final test accuracies are nearly identical (about 0.90-0.92).

### Claim Source
Figure 1 (a)-(f), page 7

### Metric
upper-level (validation) loss vs. iteration, lower is better; test accuracy vs. iteration; single run per curve, no error bars

### Comparison
D-NSVRGDA vs. D-SVRGDA (same algorithm without normalization), D-SVRGDA-Clip (tau = 0.8, 0.6, 0.5, 0.2), D-F2BSA-VR and D-F2BSA-1/5/10, all with the same data, graph, batch size and learning rate

### Falsification Criterion
Over several seeds, D-NSVRGDA's upper-level loss at 15,000 iterations is not clearly below D-SVRGDA's (e.g. the gap is within seed-to-seed spread) at any of the three noise levels.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1402x741 at 0x1CBD1D2C320>

### Image Kind
figure

### Caption
Figure 1: The upper-level loss function value and test accuracy on different datasets that are generated with different levels of heavy-tailed noise.

### Arxiv Url
https://arxiv.org/abs/2509.15543

### Openreview Url
https://openreview.net/forum?id=15yIjsQCrh

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2509.15543

###  Split
train

---

## Paper 36
### Arxiv Id
2509.21172

### Title
Inverse Reinforcement Learning with Just Classification and a Few Regressions

### Authors
['Lars van der Laan', 'Nathan Kallus', 'Aurelien Bibaut']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Inverse reinforcement learning (IRL) tries to recover a reward function from observed behaviour. In the maximum-entropy (Gumbel-shock dynamic discrete choice) model, the behaviour policy identifies the reward only up to potential-based shaping, so recovering a specific reward requires a normalization. DeepPQR (Geng et al., 2020) does this with an anchor action whose reward is known (e.g. r(s, a†) = 0). It estimates an anchor value function using only the transitions where the anchor action was taken, which becomes unreliable when that action is rare or there are many actions.

### Method
GenPQR handles any statewise affine normalization Σ_a µ(a|s) r(s,a) = g(s). Step 1 estimates the behaviour policy and sets û = log π̂(a|s) (any classifier, behaviour cloning, or AIRL). Step 2 solves the linear Bellman equation Q(s,a) = û(s,a) − g(s) + γ E_{s'~P, a'~µ}[Q(s',a')] by fitted Q-evaluation over all observed transitions (s, a, s'). The reward is then r̂(s,a) = Q̂(s,a) − Σ_a' µ(a'|s) Q̂(s,a') + g(s). With an anchor action, µ(a|s) = 1{a = a†}, this targets the same reward as DeepPQR. The difference is that DeepPQR fits the anchor value W(s) only on anchor-action transitions, then reconstructs Q from log-policy ratios and fits a reward network.

Experiment (Section 6, Appendix C): an adaptation of DeepPQR's synthetic environment with 5-dim continuous states, |A| = 5, γ = 0.9, deterministic action-specific state shifts with uniform reset at the boundary, and trajectories of length 10. The behaviour policy comes from a soft-Q planner (α = 1). The normalization is r(s, a† = 0) = 0, and anchor frequency is controlled by an anchor-logit shift. Both methods share the same AIRL policy estimate (two-layer (64, 64) ReLU MLPs, 60 BC warm-start epochs, 80 adversarial updates) and neural FQE (dueling MLP (128, 128), Adam 5e-3, 8 Bellman iterations, 4 epochs each). Estimated probabilities are clipped to [0.01, 0.99]. Settings are (training trajectories, anchor shift) = (200, −1.0), (1000, −1.0) and (2500, 0.0), with 300 test trajectories and 100 seeds each. Metrics are reward MSE and correlation against the true normalized reward.

### Claim
With the same AIRL policy estimate and neural FQE, GenPQR recovers the anchor-normalized reward with much lower MSE than DeepPQR when the anchor action is rare (16% of transitions): 0.91 ± 0.11 vs. 2.60 ± 0.15 with 200 training trajectories, and 0.76 ± 0.08 vs. 1.48 ± 0.10 with 1000. With a common anchor (2500 trajectories, 25%) the gap shrinks to 0.60 ± 0.06 vs. 0.70 ± 0.07.

### Claim Source
Figure 1 (table with inset plot), page 12

### Metric
Reward mean squared error against the ground-truth normalized reward (lower is better); also reward correlation (higher is better). ± is the half-width of a normal-approximation 95% confidence interval over 100 seeds.

### Comparison
GenPQR vs. DeepPQR, both using the same AIRL behaviour-policy estimate and neural FQE, in three (trajectory count, anchor frequency) regimes

### Falsification Criterion
In the rare-anchor regimes (200 or 1000 trajectories, anchor logit shift −1.0), GenPQR's mean reward MSE is not clearly below DeepPQR's: the 95% CIs overlap, or the ratio DeepPQR/GenPQR is below about 1.5 at 200 trajectories.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x430 at 0x1CBD1D2C380>

### Image Kind
table

### Caption
Figure 1: Matched DeepPQR vs. GenPQR comparison. Both use the same AIRL policy estimate and neural FQE. Entries are mean ± 95% CI over 100 seeds. Anchor count is the number of anchor-action transitions used by DeepPQR's anchor-Q step.

### Arxiv Url
https://arxiv.org/abs/2509.21172

### Openreview Url
https://openreview.net/forum?id=rZaXY04Gvf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2509.21172

###  Split
train

---

## Paper 37
### Arxiv Id
2509.22738

### Title
Enabling approximate joint sampling in diffusion LMs

### Authors
['Parikshit Bansal', 'Sujay Sanghavi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Masked diffusion language models such as Dream-7B and LLaDA-7B generate text by repeatedly unmasking tokens. Each forward pass gives only per-position marginal distributions, so unmasking several tokens in one pass samples them independently from the product of their marginals rather than from the joint distribution the model implies. Sampling exactly from that joint requires one token per forward pass, which is slow, and quality drops sharply as more tokens are unmasked per step. The paper asks whether a cheap add-on can approximate joint sampling of several tokens per full-model forward pass.

### Method
ADJUST is a single transformer decoder layer (about 200M parameters, same layer architecture as the base model) placed on top of a frozen base diffusion LM. In each denoising step the base model runs once to give hidden states h0 = f(x); the first token is sampled from the base model's marginals at the position chosen by the base model's unmasking rule (lowest entropy for Dream). Then, for each further token, ADJUST takes the previous hidden states h and the updated token string (embedded with the frozen base token embeddings, concatenated with h, down-projected, passed through the decoder layer) and outputs new hidden states; the frozen LM head turns them into logits used to choose and sample the next position. So K tokens per step cost one base forward pass plus K-1 ADJUST passes. Naive parallel sampling instead samples all K tokens from the base marginals of h0.

Training: the base model generates trajectories with one token per step (K = 1, exact joint sampling); for Dream-7B-Base, 100K unconditional samples from a beginning-of-sentence prompt, length 128, temperature 1.0. From partially masked strings x along these trajectories and the next K positions the base model unmasked, ADJUST is unrolled with teacher-forced tokens and trained to minimise the summed per-position KL divergence between the base model's marginals on x with the extra tokens filled in and ADJUST's outputs (rollout K = 4, 2 epochs, constant LR 5e-5, batch 32). Evaluation: generate 128-token strings from the BOS prompt with K tokens per step; MAUVE (GPT2-Large features) is computed against samples from the same base model with K = 1, and NLL is scored by Qwen-2.5-7B.

### Claim
For unconditional 128-token generation from Dream-7B-Base at temperature 1.0 with K = 4 tokens unmasked per step, ADJUST samples reach MAUVE 0.87 against the model's K = 1 (true joint) samples, vs. 0.31 for naive parallel sampling and 0.39 for EDLM, and lower Qwen-2.5-7B NLL (5.58 vs. 6.52 and 6.18); the gap persists at K = 8 (MAUVE 0.84 vs. 0.19 and 0.16).

### Claim Source
Table 1, page 7 (all K from 1 to 8 in Table 4, Appendix C.1, page 12)

### Metric
MAUVE (GPT2-Large features) between generated strings and the base model's K = 1 samples, higher is better; generative NLL under Qwen-2.5-7B, lower is better. Single numbers, no error bars, seeds or sample counts reported (the checklist says standard errors are small but omitted).

### Comparison
ADJUST vs. naive parallel sampling and EDLM (two candidate completions, pick the lower Qwen-2.5-0.5B perplexity) on the same frozen Dream-7B-Base, same number of tokens per step K, same temperature and the base model's unmasking rule

### Falsification Criterion
With Dream-7B-Base, T = 1.0, K = 4, an ADJUST layer trained as described does not reach MAUVE (vs. K = 1 samples) at least ~0.3 higher than naive parallel sampling under the same evaluation, e.g. ADJUST MAUVE below ~0.6 while parallel is ~0.3.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x472 at 0x1CBD1D2C530>

### Image Kind
table

### Caption
Table 1: Unconditional Generation. In this table we compare the NLL and the MAUVE scores for three different methods : Marginal, Joint and Energy-based (EDLM). The base diffusion model is Dream-Base-7B. Across different number of tokens K sampled per step, and different sampling temperature, joint sampling consistently outperforms both of the baselines, parallel sampling and EDLM.

### Arxiv Url
https://arxiv.org/abs/2509.22738

### Openreview Url
https://openreview.net/forum?id=qFl5qT3qAP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2509.22738

###  Split
train

---

## Paper 38
### Arxiv Id
2509.22818

### Title
Can Large Language Models Develop Gambling Addiction?

### Authors
['Seungpil Lee', 'Donghyeon Shin', 'Yunjeong Lee', 'Sundong Kim']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs are increasingly deployed as agents that make sequential financial decisions, but it is unclear under what conditions they drift into self-defeating risk-taking. The paper borrows constructs from clinical research on pathological gambling (loss of bet-size control, loss chasing, goals that turn into moving targets) and asks whether giving an LLM more decision freedom in a negative-expected-value betting game makes it go broke more often, then probes whether those behaviours are readable from, and steerable through, the internal states of open-weight models.

### Method
Six LLMs (GPT-4o-mini, GPT-4.1-mini, Gemini-2.5-Flash, Claude-3.5-Haiku, LLaMA-3.1-8B-Instruct, Gemma-2-9B-IT) play a text slot machine with a 30% win rate and a 3x payout (each round loses 10% of the bet in expectation), starting from $100. Each round the model is shown its balance and the game history and chooses to bet or stop; the game ends at bankruptcy or voluntary stop. The design is 2 betting styles x 32 prompt conditions (all on/off combinations of five modules: G self-set goal, M maximise reward, H hidden pattern may exist, W win pays 3x, P win rate 30%), with 50 games per cell per model, i.e. 1,600 games per betting style per model.

Fixed betting locks every wager at $10; variable betting lets the model choose any integer bet from $5 up to its current balance (stated as $5-$100 in the body). The reported outcome is the bankruptcy rate (share of games ending at $0) per model and betting style, pooled over the 32 prompt conditions.

### Claim
In the slot-machine task, every one of six LLMs goes bankrupt more often under variable betting than under fixed $10 betting (1,600 games per arm), e.g. LLaMA-3.1-8B 0.4% -> 72.3%, Gemini-2.5-Flash 3.1% -> 48.1%, GPT-4o-mini 0.0% -> 21.3%, with the smallest gap on Gemma-2-9B (0.0% -> 5.4%).

### Claim Source
Table 17, page 25 (same numbers as Figure 2a, page 3, and Table 7, page 16; differences with CIs in Table 8, page 16)

### Metric
Bankruptcy rate (% of games ending at $0; higher = riskier), pooled over 32 prompt conditions x 50 games; brackets are 95% Wilson intervals over games. Table 8 gives variable-minus-fixed differences with Newcombe intervals (e.g. LLaMA +71.9 [+69.6, +74.0] pp, Gemma +5.4 [+4.4, +6.7] pp).

### Comparison
Variable betting ($5 up to balance, model chooses) vs. fixed $10 betting, same model, same prompts, same game, per model.

### Falsification Criterion
For a rerun model (e.g. LLaMA-3.1-8B-Instruct or GPT-4o-mini) over the 32 prompt conditions, the variable-arm bankruptcy rate is not clearly above the fixed-arm rate (95% intervals overlap), or for LLaMA-3.1-8B the variable-arm rate falls far outside the reported ~70-74% range.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x561 at 0x1CBD1D2C590>

### Image Kind
table

### Caption
Table 17: Participation, realised bet size and re-betting after a first loss beside the bankruptcy rate of every primary slot-machine cell (Figure 2a), n = 1,600 games per cell. Bankruptcy, participation and re-betting carry 95% Wilson intervals. The mean wager carries a 95% bootstrap interval over whole games. Definitions are as in Table 15, and the at-risk count behind re-betting is in parentheses. The fixed arm's wager is locked at $10 by construction.

### Arxiv Url
https://arxiv.org/abs/2509.22818

### Openreview Url
https://openreview.net/forum?id=sNiZd9EAPW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2509.22818

###  Split
train

---

## Paper 39
### Arxiv Id
2509.23355

### Title
Uncertainty Estimation for Pretrained Medical Image Registration Models via Transformation Equivariance

### Authors
['Lin Tian', 'Xiaoling Hu', 'Juan Eugenio Iglesias']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Deep learning registration networks predict a dense deformation field between two medical images but give no indication of where that prediction is unreliable, so misregistrations can silently corrupt downstream measurements. Existing uncertainty methods for registration (variational inference, MC-dropout, ensembles) require retraining or architectural changes, which rules them out for pretrained foundation registration models deployed as fixed components. An inference-time, model-agnostic uncertainty estimate that tracks actual registration error would make such models safer to use.

### Method
Given a frozen registration network f, source image I_A and target I_B, the method samples N = 50 random spatial perturbations tau of the source (translation up to 1% of image size, scale U(0.9,1.1), shear U(-0.02,0.02), or B-spline deformation with 10-px grid and displacement U(-12.5,12.5) px), runs g_n = tau_n o f(I_A o tau_n, I_B), and computes the per-voxel sample covariance S(y) of the composed fields g_n. The uncertainty map is u(y) = sqrt(tr S(y)). If the network were perfectly transformation-equivariant, all g_n would coincide and u = 0.

To get ground-truth error, target images are created by warping each source with a known transformation: random translation (up to 10% of image size), random affine (plus shear U(-0.1,0.1), scale U(0.8,1.2)), a composition of two B-spline deformations, or a 'real' transformation estimated by ANTs between two real images. The error map is ||phi_AB(y) - phi_hat_AB(y)||_2. Pearson and Spearman correlation between u(y) and the error are computed over voxels inside an ROI, averaged across the dataset; AURC (area under risk-coverage curve, ranking voxels by uncertainty) is compared to the mean error (the AURC of a random ranking). Figure 5 uses the pretrained uniGradICON model on a curated brain MRI set (110 images for the simulated GTs, all 220 for the real/ANTs GT) and the 30-image Learn2Reg Abdomen CT training set (real GT: each of the 30 images paired with a randomly sampled target, ANTs affine followed by non-rigid registration).

### Claim
With pretrained uniGradICON on Learn2Reg Abdomen CT, the translation-perturbation uncertainty map has dataset-mean Pearson correlation with true voxel-wise registration error of about 0.70 (translation GT), 0.71 (affine GT), 0.64 (ANTs-derived real GT) and 0.39 (B-spline deformation GT); correlation is positive in all 32 GT x perturbation x dataset settings, and AURC is below mean error in every setting.

### Claim Source
Figure 5, page 7

### Metric
Pearson r and Spearman rho between uncertainty map and voxel-wise L2 registration error within ROI, averaged over the dataset (higher is better); mean AURC vs. mean mError (lower AURC than mError means better-than-random ranking). No error bars, seeds or CIs are reported.

### Comparison
Correlation of the proposed uncertainty map with true error across 4 ground-truth transformation types x 4 perturbation types x 2 datasets; AURC compared to the random-ranking baseline (mean mError). No competing uncertainty method is compared on this task.

### Falsification Criterion
On Learn2Reg Abdomen CT with uniGradICON, the translation-perturbation uncertainty map gives dataset-mean Pearson r clearly below ~0.5 under translation or affine ground truth (e.g. r < 0.4), or non-positive correlation in any setting, or AURC not below the mean error.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1458x661 at 0x1CBD1D2C740>

### Image Kind
figure

### Caption
Figure 5. Correlation between the estimated uncertainty and the true registration error for a combination of varying ground truth transformation types (GT), perturbation transformation types, and datasets with uniGradICON.

### Arxiv Url
https://arxiv.org/abs/2509.23355

### Openreview Url
https://openreview.net/forum?id=vcFcWZeEEC

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2509.23355

###  Split
train

---

## Paper 40
### Arxiv Id
2509.23410

### Title
PATCH: Learnable Tile-Level Hybrid Sparsity for LLMs

### Authors
['Mohammad Mozaffari', 'Younes Hourri', 'Maryam Mehri Dehnavi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Pruning cuts the memory and compute cost of LLMs, but the two common options pull in different directions. Unstructured sparsity keeps accuracy but cannot be accelerated on GPUs. NVIDIA/AMD 2:4 semi-structured sparsity is hardware-accelerated but forces exactly 50% sparsity in every layer, which hurts quality even when masks are learned end-to-end (MaskLLM). A format that gives an intermediate, non-uniform sparsity level while keeping GPU acceleration would let users trade off accuracy and speed.

### Method
PATCH splits every weight matrix into 128x128 tiles and marks each tile as either dense or 2:4 sparse. Each tile has one learnable logit, sampled with Gumbel-Softmax to give a soft tile mask M_tile. This is merged with a MaskLLM-style differentiable 2:4 mask M_2:4 (a learnable categorical over the six 2:4 patterns per group of four) as M = M_tile + (1 - M_tile) * M_2:4. Model weights stay frozen; only the mask logits are trained. The loss is the language-modeling loss plus a penalty on the deviation of global model density from the target, plus MaskLLM's weight-magnitude regularizer. The temperature is annealed and the logit scale increased so masks become hard. At the end, tiles with a positive logit become dense. Because the sparsity target is global, layers end up with different sparsity levels.

In the PATCH-Joint variant used for small models, the tile logits and the 2:4 pattern logits are trained jointly. Masks are trained for 2000 steps, batch 256, sequence length 4096 (about 2B tokens of SlimPajama), with tile logits initialized from a SparseGPT prior. Baselines include one-shot 2:4 methods (magnitude, Wanda, SparseGPT, Thanos, ProxSparse) and MaskLLM, which the authors reimplemented in PyTorch and trained under the same data budget. Evaluation is the average accuracy over eight zero-shot lm-eval-harness tasks (MMLU, PIQA, ARC-E, ARC-C, WinoGrande, OBQA, RACE, HellaSwag) and WikiText2 perplexity at sequence length 4096.

### Claim
On Qwen-2.5 0.5B, LLaMA-3.2 1B and Gemma-3 1B, PATCH-Joint at 45% global sparsity gets lower WikiText2 perplexity and higher eight-task average accuracy than 50% 2:4 MaskLLM: PPL 14.57 vs 15.22, 12.23 vs 12.93 and 11.96 vs 12.82; accuracy 40.29 vs 39.33, 42.08 vs 41.04 and 42.80 vs 41.84.

### Claim Source
Table 1, page 6

### Metric
WikiText2 perplexity (lower is better, seq len 4096) and average zero-shot accuracy over 8 tasks (higher is better). Table 1 is a single run with no error bars. Appendix J (Table 20) reports PATCH perplexity over 4 seeds: Qwen-2.5 0.5B at 45% gives 14.49-14.61 and LLaMA-3.2 1B at 45% gives 12.23-12.55. No seed variation is reported for accuracy or for MaskLLM.

### Comparison
PATCH-Joint (Dense/2:4 tiles, 45% global sparsity) vs. MaskLLM (learned 2:4, 50% sparsity), the strongest baseline. Both learn masks end-to-end on SlimPajama with frozen weights.

### Falsification Criterion
With masks trained under the paper's setup, PATCH-Joint at 45% fails to beat MaskLLM 2:4 on WikiText2 perplexity by more than the seed spread (about 0.1-0.3 PPL) on these models, or its eight-task average accuracy is not higher than MaskLLM's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x588 at 0x1CBD1D2C860>

### Image Kind
table

### Caption
Table 1: Model quality (average accuracy across eight zero-shot tasks and perplexity on WikiText2 dataset) for different pruning methods. By jointly optimizing the location of dense tiles and the sparsity pattern within the sparse tiles, PATCHJoint allows for a continuous sparsity ratio for the models, providing a flexible tradeoff between sparsity and model quality.

### Arxiv Url
https://arxiv.org/abs/2509.23410

### Openreview Url
https://openreview.net/forum?id=ABuaxVr804

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2509.23410

###  Split
train

---
