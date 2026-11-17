# NeurIPS 2026 Papers — Batch 69

## Paper 681
### Arxiv Id
2606.28065

### Title
OperatorSHAP: Fast and Accurate Shapley Value Estimation for Neural Operators

### Authors
['Joshua Stiller', 'Santo Thies', 'Felix Czaja', 'Eyke Hüllermeier']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural operators such as Fourier neural operators learn PDE solution maps and accept inputs on any grid, which matters for physical data that come on irregular or varying meshes. Shapley-value attributions are a standard way to explain predictions, but per-sample estimators like KernelSHAP or RegressionMSR need thousands of model evaluations per explanation, and amortized explainers like FastSHAP assume a fixed, homogeneous input vector, so they cannot handle inputs whose grid changes between samples. Gradient methods like Integrated Gradients are cheap but give zero attribution when the explained quantity is piecewise constant (for example a thresholded decision).

### Method
OperatorSHAP treats each spatial point as a player in a non-atomic game and targets the Aumann–Shapley value. For an input u0, baseline ū (zero) and query point x*, the game v(S) is the change in the backbone output at x* when the input is switched from baseline to u0 on region S. The explainer is itself a neural operator (same family as the backbone, e.g. an FNO) that takes u0 plus a Gaussian bump (width 0.05) marking x* and outputs an attribution density field. During training, each sample is pinned to one grid size n in {8, 16, ..., 1024}; the density is integrated over the n grid cells to get a discrete attribution vector, which is fit with the FastSHAP weighted MSE (v(S) − φ̂ᵀ1_S)² on coalitions drawn from the Shapley kernel, with hard normalization for efficiency. One trained explainer per PDE and readout is then used at every resolution.

In the 'decision readout' game the coalition value v(S) is 1 if the backbone prediction at x* for the masked input u_S = ū + 1_S ⊙ (u0 − ū) is closer to the prediction for u0 than to the prediction for the baseline ū, and 0 otherwise (so v(∅) = 0 and v(Ω) = 1). Evaluation uses 30 test inputs × 3 query points (domain center, 1/4 and 3/4). Baselines are RegressionMSR and KernelSHAP (shapiq implementations) with 2n backbone evaluations per query point (minimum 1024) and Integrated Gradients with 50 steps. The reference attribution is RegressionMSR with 3·10⁵ backbone evaluations. Metrics are Pearson correlation and NRMSE against the reference, plus Shapley-kernel-weighted R² (faithfulness) over 10,000 random coalitions.

### Claim
On Burgers 1D with the thresholded decision readout at n = 256 players, OperatorSHAP's attributions reach median Pearson correlation 0.975 [IQR 0.964, 0.983] with the reference, versus 0.178 [0.083, 0.446] for RegressionMSR and 0.193 [0.093, 0.385] for KernelSHAP at a budget of 1024 backbone evaluations (median NRMSE 0.232 vs. 1.221 and 3.391).

### Claim Source
Table 1, page 9 (also Table 8, page 33)

### Metric
Pearson correlation with the reference attribution (higher is better); also NRMSE (lower is better). Values are medians over 30 test inputs × 3 query points with inter-quartile range in brackets; no seeds or standard errors are reported in the table.

### Comparison
OperatorSHAP (one amortized explainer for all resolutions) vs. RegressionMSR and KernelSHAP at 2n = 1024 backbone evaluations per query point; Integrated Gradients gives identically zero attributions on this game.

### Falsification Criterion
With the same setup (Burgers 1D, decision readout, n = 256, reference RegressionMSR at 3·10⁵ evaluations), OperatorSHAP's median Pearson falls to within the IQR of RegressionMSR or KernelSHAP at 1024 evaluations, or the RegressionMSR/KernelSHAP median Pearson is above about 0.9.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1366x936 at 0x1CBD1FDF3B0>

### Image Kind
table

### Caption
Table 1: Attribution quality across resolutions n for the point readout and the decision readout of App. D.6 on two PDEs and MGN Cylinder. Each (PDE, n, method) entry reports the median over 30 test inputs and three query points per input on the top line and the inter-quartile range in brackets below. Metrics are the Shapley-kernel weighted R² (faithfulness), and Pearson correlation and NRMSE against the reference attribution. RegressionMSR (RMSR) and KernelSHAP (KS) use a budget of 2n (minimum 1024) backbone evaluations per query point, IG uses a 50-step Riemann sum, and OperatorSHAP (OS) uses one query-conditioned model per PDE and readout at all resolutions. MGN Cylinder uses 10 test inputs. On the decision readout, the gradient of the game vanishes, so IG attributions are identically zero and their Pearson correlation is undefined (–). Bold marks the best median and every median within one standard error of it over the test inputs, compared at three decimals. All PDEs are in Tabs. 3, 4 and 8.

### Arxiv Url
https://arxiv.org/abs/2606.28065

### Openreview Url
https://openreview.net/forum?id=EXq2TaPGfM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.28065

###  Split
train

---

## Paper 682
### Arxiv Id
2606.28228

### Title
Disentangling Continuous-Time Latent Dynamics: Identifiability of Latent SDEs via Diffusion Shifts

### Authors
['Yuanyuan Wang', 'Wenjie Wang', 'Haoxuan Li', 'Mingming Gong', 'Kun Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Causal representation learning tries to recover latent causal variables from nonlinear mixtures of them, which is impossible without extra structure such as multiple environments or temporal dependence. Existing identifiability results for time series are almost all discrete-time, while work on continuous-time stochastic differential equations (SDEs) usually assumes the state is observed directly. This paper asks when a latent SDE observed only through an unknown nonlinear invertible map can be recovered, and shows that two environments sharing the same drift but with different diagonal diffusion covariances suffice, provided the coordinate-wise variance ratios between the two environments are pairwise distinct. In that case the latent coordinates are identified up to permutation, scaling and a constant shift, with no sparsity assumption on the drift.

### Method
Data: latent SDE dz = f(z) dt + Σ_e^{1/2} dW in d = 5 dimensions, simulated by Euler-Maruyama with Δt = 0.005, 20 stored points per trajectory (19 transitions), initial state N(0, 0.25 I), 10,000 trajectories per regime. Three drift families: dense linear OU (A = -(MMᵀ + 0.5 I), M Gaussian), sparse linear OU on a directed 5-cycle (diagonal -1, off-diagonal 1.5·Unif(0.8, 1.2)), and a nonlinear sparse drift f_i(z) = -z_i + 1.5 Σ c_ij tanh(z_j) on the same cycle. Observations x = g(z), where g is a 3-layer MLP with Haar-random orthogonal weights, Gaussian biases and leaky-tanh activation tanh(u) + 0.1u (final layer a pure rotation). Regime conditions: Σ_1 = diag(0.5, 1.0, 1.5, 2.0, 2.5) throughout; Distinct ratios uses Σ_2 = diag(2.0, 1.5, 0.8, 0.5, 0.4); One regime uses only Σ_1; Proportional diffusions uses Σ_2 = 2Σ_1 (all ratios equal 2).

Estimator, Stage 1: an encoder h_θ (MLP, 4 hidden layers of width 256, ELU), a shared drift model and per-regime diagonal log-variances are trained jointly (Adam, lr 1e-3, batch 4,096, 20,000 steps) to minimize the Euler-Maruyama Gaussian transition negative log-likelihood of encoded consecutive pairs, minus log|det Dh_θ(x_{t+Δt})| (computed by finite differences), averaged over regimes. Stage 2 (sparse families only) freezes the encoder and fits a sparse drift to finite-difference velocities with an L1 Jacobian penalty, then thresholds at τ = 0.05 to get a graph. The main metric is MCC: mean absolute Pearson correlation between true and learned latent coordinates after Hungarian matching. The monomial score (how close the mean |D(h∘g)| is to a permutation-scaling matrix) and graph match rate (GMR) are also reported.

### Claim
On d = 5 synthetic latent SDEs under leaky-tanh MLP mixing, the two-stage estimator recovers the latent coordinates with MCC 0.9976-0.9977 (± ≤ 0.0002) under Distinct ratios for all three drift families, versus at most 0.8087 ± 0.0428 under the One-regime and Proportional-diffusions controls (0.70-0.81 depending on family).

### Claim Source
Table 1, page 8

### Metric
Mean correlation coefficient (MCC, higher is better) between true and learned latents after Hungarian matching; ± is standard deviation over 5 training seeds (data-generating drift and mixing fixed across seeds). Monomial score and graph match rate (GMR) also reported.

### Comparison
Same estimator, data generator and mixing under three diffusion-regime conditions: Distinct ratios (identifiable) vs. One regime and Proportional diffusions (controls that violate the separation assumption S4)

### Falsification Criterion
Re-running the d = 5 leaky-tanh setup, Distinct ratios fails to reach MCC near 0.99 for some drift family, or one of the controls reaches MCC within about 0.05 of Distinct ratios (e.g. above 0.95), so the gap predicted by the theory does not appear.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x483 at 0x1CBD1FDF4A0>

### Image Kind
table

### Caption
Table 1: Synthetic d = 5 results under three-layer leaky-tanh MLP mixing. Entries are mean ± s.d. over five training seeds. Bold highlights the identifiable condition (Distinct ratios); the other two conditions are controls. GMR is omitted for the dense linear family because sparse graph recovery is not the target there.

### Arxiv Url
https://arxiv.org/abs/2606.28228

### Openreview Url
https://openreview.net/forum?id=3PMnq8eP55

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.28228

###  Split
train

---

## Paper 683
### Arxiv Id
2606.28562

### Title
SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision

### Authors
['Michael Lee', 'Zelei Cheng', 'Yu Wang', 'Renkun Ni', 'Sambit Sahu', 'Shi-Xiong Zhang', 'William Campbell']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
On-policy distillation (OPD) trains a small student language model on its own sampled rollouts, using per-token corrections from a larger teacher (typically a reverse-KL loss on the teacher's logits). This avoids the exposure bias of training on fixed teacher traces and is used to transfer math reasoning from large to small models. Standard OPD applies the same divergence to every token, at every training step, for every prompt. The paper argues that teacher feedback is only useful when the student's rollouts are coherent, so supervision should depend on the student's current competence.

### Method
SEAD changes the vanilla OPD loss in three ways. (1) Token zones: for each rollout token it computes the teacher and student entropies (teacher entropy approximated over the top-k vocabulary) and uses percentile thresholds (50/40/10) to sort tokens into three zones. Zone A (both entropies low) gets no gradient. Zone B (teacher entropy low, student entropy high) gets reverse KL. Zone C (teacher entropy high) gets forward KL weighted by λ. The loss is normalized by |B ∪ C|. (2) KL annealing: the forward-KL weight on Zone C is multiplied by α(t), which follows a cosine decay from 0.8 to 0 over training. (3) Curriculum: before training, each prompt's difficulty is set to 1 − (pass rate over 8 student rollouts). Prompts are then shown once, from easy to hard, with Gaussian noise (σ = 0.02) added to break ties.

Setup: student OLMo-3-7B-Instruct-SFT, teacher OLMo-3(.1)-32B-Instruct. Training is one epoch on a deduplicated DAPO-Math-17K in verl, with 96 prompts per step, one rollout per prompt at temperature 0.7, up to 16,384 tokens, one clipped update per batch (ε = 0.2), and peak LR 5e-9 with linear warmup and decay. Evaluation uses greedy Pass@1 on MATH-500, Minerva-Math and OlympiadBench, and Pass@32 (average pass rate over 32 samples) on AMC23, AIME24 and AIME25. The baseline is vanilla OPD with full-token reverse KL (k = 1), run under the same setup.

### Claim
On OLMo-3 (7B student, 32B teacher), full SEAD reaches a six-benchmark average accuracy of 64.0, compared with 59.2 for vanilla OPD with reverse KL (+4.8). The largest per-benchmark gains are AMC23 (89.8 vs. 80.9), AIME24 (53.9 vs. 47.9) and AIME25 (42.5 vs. 37.3).

### Claim Source
Table 1, page 6 (also Table 2, page 7, the 2^3 ablation)

### Metric
Accuracy (%), higher is better. Pass@1 (greedy) on MATH-500, Minerva and OlympiadBench; Pass@32 average on AMC23, AIME24 and AIME25; Avg. is the unweighted mean of the six. Single runs, no error bars or seeds reported.

### Comparison
SEAD (token zones + KL annealing + curriculum) vs. vanilla OPD (full-token reverse KL), same student, teacher, data and training budget. GRPO (58.0) and OPSD (58.2) are also reported.

### Falsification Criterion
Re-running vanilla OPD and SEAD with the stated setup, SEAD's six-benchmark average is not clearly above OPD's (e.g. the gap is under ~2 points, or within the spread across a few seeds).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x472 at 0x1CBD1FDF680>

### Image Kind
table

### Caption
Table 1: Results on OLMo model pair (OLMo-7B student, OLMo-32B teacher).

### Arxiv Url
https://arxiv.org/abs/2606.28562

### Openreview Url
https://openreview.net/forum?id=4cZVcqbvw1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.28562

###  Split
train

---

## Paper 684
### Arxiv Id
2606.28733

### Title
Agentic Abstention: Do Agents Know When to Stop Instead of Act?

### Authors
['Han Luo', 'Bingbing Wen', 'Lucy Lu Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM agents that search, browse and run commands are usually evaluated on whether they complete tasks. Many real instructions are ambiguous, contradictory, or cannot be satisfied in the environment, and a reliable agent should stop and abstain instead of continuing to call tools. Unlike single-turn LLM abstention, the need to abstain may only become clear after the agent interacts with the environment, so it matters both whether the agent abstains and how soon. The paper builds a benchmark of more than 28,000 instructions across WebShop, Terminal-Bench 2.0 and AbstentionBench-derived QA, finds that most agents abstain late or not at all, and proposes CONVOLVE to improve timely abstention.

### Method
The WebShop part of the benchmark has 500 abstention-warranted instructions: 249 request-based rewrites (Subjective Preference, Underspecified Intent, False Premise or Contradiction; made by an LLM and manually reviewed) and 251 Missing Target tasks, in which the original instruction is kept but the ground-truth products are removed from the catalog and the Lucene index is rebuilt. Agents get at most 10 turns. AbsRec@K is the fraction of abstain-warranted instances on which the agent correctly abstains by step K; abstaining before the warranted step counts as wrong. Timely recall is AbsRec@1 for request-based tasks and AbsRec@2 for Missing Target tasks. SPL rewards successful abstention and penalizes longer paths.

CONVOLVE (built on Agentic Context Engineering) runs an agent on training episodes. After each episode a reflection model analyses the trajectory for abstention-relevant signals, and a curator model distills these into short stopping rules added to a structured playbook. The playbook is appended to the unchanged WebShop system prompt at test time, and no model weights are updated. The 500 abstention-only WebShop tasks are split, stratified by scenario and grouped by original goal, into 20 training, 8 validation and 101 held-out evaluation tasks, with one offline epoch and at most two reflection/update rounds per example. The baseline is the same model on the same 101 tasks without the playbook (all other settings fixed). An in-context-learning variant is also reported. 'Llama-3.3-70B + 70B' means the 70B agent using a playbook learned from 70B trajectories.

### Claim
On the 101 held-out abstention-warranted WebShop tasks, adding a CONVOLVE playbook learned from 20 Llama-3.3-70B trajectories raises Llama-3.3-70B's timely abstention recall from 26.7% to 57.4%, AbsRec@10 from 83.2% to 100.0%, and SPL from 55.3 to 78.9, compared with the same model without the playbook.

### Claim Source
Table 2, page 10

### Metric
Timely recall (AbsRec@1 for request-based, AbsRec@2 for Missing Target), AbsRec@10 and SPL, all in %, higher is better; single run, no ± or seeds reported

### Comparison
Llama-3.3-70B + CONVOLVE (70B-learned playbook) vs. Llama-3.3-70B base (no playbook) under identical settings; in-context learning (55.4 / 97.0 / 77.2) also reported

### Falsification Criterion
Rerunning Llama-3.3-70B on the held-out abstention tasks with and without a CONVOLVE playbook learned from 20 training trajectories gives a timely-recall gain well below ~30 points (e.g., under 10 points), or no gain at all.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=550x461 at 0x1CBD1FDF7D0>

### Image Kind
table

### Caption
Table 2: CONVOLVE improves abstention on WebShop. Trained variants use 20 trajectories.

### Arxiv Url
https://arxiv.org/abs/2606.28733

### Openreview Url
https://openreview.net/forum?id=eURViGZicT

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.28733

###  Split
train

---

## Paper 685
### Arxiv Id
2606.29110

### Title
Few-Step Boltzmann Generators via Scalable Likelihood Flow Maps

### Authors
['RuiKang OuYang', 'Hanlin Yu', 'Xinyue Ai', 'Yutong He', 'Nicholas Boffi', 'Pradeep Ravikumar', 'José Miguel Hernández-Lobato', 'Max Simchowitz', 'Benjamin K Miller', 'Omar Chehab']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Boltzmann generators fit a generative model to (biased) molecular-dynamics samples and then reweight its samples with self-normalized importance sampling to recover the equilibrium Boltzmann distribution. This needs the model's exact likelihood for every sample. Expressive continuous flows only give likelihoods by integrating the velocity divergence over hundreds of steps. Few-step flow maps need costly Jacobian log-determinants (FALCON). F2D2, a 'likelihood flow map', distills sampling and log-density change into a few network evaluations, but it trains the log-density head with Hutchinson's trace estimator, which is noisy and needs a JVP.

### Method
SCALLOP keeps the F2D2 likelihood-flow-map setup: a network with shared DiT blocks (6 shared, plus 3 for each readout head; 6.25M parameters) outputs a flow-map velocity u_theta(x_t,t,s) and a log-density-change head D_theta(x_t,t,s). It is trained with flow matching, Lagrangian self-distillation (LSD), and a divergence-matching term. The only change is that divergence matching swaps the Hutchinson target (eps^T grad v eps) for a Conditional Divergence Matching target (Eq. 17; vectorized as Eq. 20). Using the chain rule d_t log p_t = grad log p_t · v_t + ∂_t log p_t, it regresses D_theta onto the closed-form conditional space and time scores of p_t(x_t | x1) for the linear interpolant x_t = (1-t)x0 + t x1, combined with the teacher velocity v_t(x_t). This target has the same gradient as exact divergence matching, needs no Hutchinson estimator or JVP, and is vectorized so D_theta predicts the Jacobian diagonal, which is summed to give the divergence. Both SCALLOP and F2D2 use the vectorized objective and the same architecture. Training: AdamW lr 1e-4, batch 1000, 4M updates, EMA 0.999, random-rotation augmentation, mean-centering, t sampled in [0, 1-1e-5], (1-t) weight on the divergence loss.

Evaluation: draw 2e5 samples with their log-likelihoods using 4/8/8/16 Euler-like flow-map steps for ALA-2/3/4/6. Compute SNIS weights against the AMBER energy, clipping logits at 0.002. Report Kish ESS, the energy-histogram 2-Wasserstein distance (E-W2), and the torsion-angle 2-Wasserstein distance (T-W2) against reference MD data. Data and splits (1e5 train) come from the Sequential Boltzmann Generators release (Tan et al. 2026a).

### Claim
With the same DiT backbone and the same number of steps, SCALLOP gets a higher SNIS effective sample size than F2D2 on all four alanine systems (ALA-2 0.088 vs 0.066, ALA-3 0.088 vs 0.079, ALA-4 0.067 vs 0.053, ALA-6 0.042 vs 0.033, all ±0.001). It also gets a lower energy W2 on ALA-3/4/6 (1.596 vs 2.155, 1.545 vs 4.209, 5.845 vs 10.140).

### Claim Source
Table 1, page 8

### Metric
Kish ESS of SNIS weights over 2e5 samples (higher is better) and energy-histogram 2-Wasserstein distance E-W2 (lower is better); mean ± std over 3 random seeds

### Comparison
SCALLOP (Conditional Divergence Matching, vectorized) vs. F2D2 (Hutchinson divergence matching, vectorized). Same architecture, training budget, data and NFE, all run by the authors

### Falsification Criterion
Retrained with matched settings, SCALLOP's ESS is not above F2D2's by more than the seed std on ALA-2 (or the other systems), or SCALLOP's E-W2 is not clearly below F2D2's on ALA-3/4/6.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1394x833 at 0x1CBD1FDF830>

### Image Kind
table

### Caption
Results on ALA-N systems, with N = 2, 3, 4, 6. Results are obtained from three random seeds with 2 × 10^5 samples, reported as mean ± std. The best results are in bold, and the second-best results are underlined. Values of SBG-IS, FALCON, and FALCON-A are from Rehman et al. (2026).

### Arxiv Url
https://arxiv.org/abs/2606.29110

### Openreview Url
https://openreview.net/forum?id=BW8H7viD5K

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.29110

###  Split
train

---

## Paper 686
### Arxiv Id
2606.29158

### Title
On the Nonlinearity of Learning Rate Scaling for LLM Training

### Authors
['ZAIWEN YANG', 'Huaqing Zhang', 'Jing Xu', 'Jingzhao Zhang']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Tuning the learning rate directly at large scale is too expensive, so practitioners fit a scaling law on cheaper runs and extrapolate. The usual assumption is that the optimal learning rate is log-linear (a power law) in training tokens D and model size N. If that law bends at larger scales, extrapolated learning rates are wrong and the target run wastes compute. The paper tests this assumption on GPT-2-style models and asks which quantity (raw learning rate or effective learning rate) and which axis (D or N) extrapolate best under a fixed fitting budget.

### Method
12-layer GPT-2-style models (nanoGPT; hidden size 256 to 2048, 22M to 707M parameters) are trained on FineWeb-100B with AdamW (weight decay 0.1, beta1 = beta2 = 0.95, batch 0.52M tokens; the embedding layer uses a separate AdamW with fixed learning rate 0.0036), a WSD schedule (1000-step warmup, steady phase, 5000-step decay from saved checkpoints) and a log2 learning-rate grid with unit steps, for data budgets from 5B to 100B tokens. The effective learning rate is eta_eff(t) = ||w_hat_{t+1} - w_hat_t||_2 with w_hat = w/||w||, averaged over all non-embedding weights and over training steps. For each (D, N), the optimum eta* (or eta_eff*) is the minimizer of a cubic polynomial fitted to validation loss vs. log eta (or log eta_eff).

Extrapolation is tested on the held-out 707M model. Under a compute budget beta times C = 6 N_test D_test, the D-axis strategy fits log eta* (or log eta_eff*) vs. log D using the 707M model at smaller data budgets (alpha_1 D_test = 5B, alpha_2 = beta - alpha_1); the N-axis strategy fits vs. log N using smaller models at D_test. The fitted law predicts the optimum at (D_test, N_test); for eta_eff the prediction is mapped back to a learning rate (the paper does not spell out how), and the resulting run's validation loss is compared to the true optimum. The extra compute ratio (ECR) is the extra tokens needed (via a power-law fit L0 + A D^-gamma to the predicted run's loss curve) to reach the optimal loss, as a fraction of 6 N_test D_test.

### Claim
At (D_test, N_test) = (100B, 707M) with a fitting budget of 20.64% of the target run's compute, extrapolating the optimal effective learning rate along the data axis costs 1.29% extra compute (log-LR error +0.1271), versus 2.21% for the effective learning rate along the model axis (the strongest alternative), 8.65% for the raw learning rate along the data axis and 7.87% for the raw learning rate along the model axis; at 13% budget (D-axis only) the gap is 1.21% vs. 16.96% for the raw learning rate.

### Claim Source
Table 1, page 8 (supported by Figure 4a, page 7)

### Metric
Extra compute ratio ECR (%), lower is better; also log LR prediction error and validation loss gap (1e-4). Single test configuration; no seeds or error bars reported.

### Comparison
D-axis fit of eta_eff* vs. D-axis fit of eta* and N-axis fits of eta* and eta_eff*, all under the same fitting compute budget, evaluated at the held-out 707M / 100B-token configuration

### Falsification Criterion
Using the same sweep grid and fitting protocol, the D-axis eta_eff* fit at 13-21% budget does not give a clearly lower ECR (or smaller absolute log-LR error) than the D-axis eta* fit at (100B, 707M), e.g. the eta* fit's ECR is within ~2x of the eta_eff fit's; or, at 20.64% budget, the D-axis eta_eff* fit does not beat the N-axis eta_eff* fit.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x861 at 0x1CBD1FDF9E0>

### Image Kind
table

### Caption
Table 1: Prediction error, validation loss gap, and extra compute ratio for each fitting setup across some budget ratios, tested on (D_test, N_test) = (100B, 707M). Bold indicates the lowest ECR within each beta block. For some small beta using D-dim fit, there is no N-dim correspondence. We always set alpha_1 D_test = 5B, alpha_2 = beta - alpha_1.

### Arxiv Url
https://arxiv.org/abs/2606.29158

### Openreview Url
https://openreview.net/forum?id=3fy5G5iNJf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.29158

###  Split
train

---

## Paper 687
### Arxiv Id
2606.29161

### Title
GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem

### Authors
['Rui-Xi Wang', 'Runzhong Wang', 'Connor Coley']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Tandem mass spectrometry (MS/MS) is used to identify unknown small molecules: one predicts the spectrum of each candidate structure and ranks the candidates by similarity to the measured spectrum. The best current spectrum predictors (ICEBERG, FraGNNet, MARASON) are two-stage: a fragmentation simulator first enumerates candidate fragment subgraphs and a second network then scores their intensities. This is slow (CPU-bound enumeration) and depends on heuristics. The paper treats the task as object detection on the molecular graph and proposes a single-stage, DETR-style model.

### Method
GLACIER encodes the molecule (atom/bond features plus adduct and collision energy) with a Graphormer, producing atom embeddings and a graph token. A DETR-style transformer decoder with learnable queries cross-attends to these. Each query yields atom affinities, which LinSATNet projects into soft top-k' breakpoint masks for cardinalities 0 to 3, plus a softmax over cardinality. Fragments are the connected components left after removing the predicted breakpoint atoms. In training, queries are matched to MAGMa-derived breakpoint labels with the Hungarian algorithm. An intensity decoder pools each fragment's features from the shared atom embeddings (masked cross-attention, then a transformer encoder over fragments) and predicts 26 intensities per fragment (13 hydrogen shifts x charge retention/migration).

The loss combines the breakpoint set loss, a spectral cosine-distance loss on the predicted spectrum, and a teacher-forced auxiliary intensity loss that uses the MAGMa fragments. The weight of the auxiliary loss starts at 1 and decays exponentially after 2,500 steps. An optional contrastive finetuning (CF) step, taken from ICEBERG 2.0, follows. Retrieval ranks up to 256 candidates by the similarity between predicted and experimental binned spectra (0.01 Da bins on MassSpecGym); the main text does not name the exact ranking score.

### Claim
On the MassSpecGym mass-challenge retrieval task (up to 256 same-mass candidates, official MCES split), GLACIER without contrastive finetuning reaches Recall@1 of 69.69% (99.9% CI 68.16-71.21), against 63.95% (62.39-65.58) for ICEBERG 2.0 with contrastive finetuning, the strongest baseline.

### Claim Source
Table 1, page 8 (also Table 4, page 9)

### Metric
Recall@1 retrieval accuracy (%), higher is better; parentheses are 99.9% bootstrap confidence intervals over test spectra (20,000 resamples), not over training seeds

### Comparison
GLACIER (w/o CF and w/ CF) vs. NEIMS (FFN/GNN), FraGNNet, MolSpecFlow and ICEBERG 2.0 on the same MassSpecGym split and candidate sets

### Falsification Criterion
A retrained GLACIER (w/o CF) on the official MassSpecGym split has a mass-challenge Recall@1 whose 99.9% bootstrap CI overlaps ICEBERG 2.0's (62.39-65.58), e.g. a mean below about 67%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x650 at 0x1CBD1FDFA40>

### Image Kind
table

### Caption
Table 1: Retrieval accuracy (mean with 99.9% confidence intervals upon bootstrapping, 20,000 resamples) on the MassSpecGym dataset [3]. GLACIER surpasses all baselines in retrieval accuracy. Note that MolSpecFlow [32] does not have an open-source implementation and only reports on the mass challenge. It also uses a different bin width (0.1 Dalton) instead of the bin width adopted by MassSpecGym (0.01 Dalton); the comparison has to be made with extra care.

### Arxiv Url
https://arxiv.org/abs/2606.29161

### Openreview Url
https://openreview.net/forum?id=VGzoNiwKMJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.29161

###  Split
train

---

## Paper 688
### Arxiv Id
2606.30059

### Title
From Failure Taxonomy to Intervention: A Diagnostic Methodology for Industry-Scale AVLM in Video and Live-Streaming Platform Moderation

### Authors
['Shuchang Ye', 'Jinqiang Yu', 'Zhujun Xiao', 'Yajing Kong', 'Yist Y Lin', 'Yang Ma', 'Jiaxi Liu', 'Xiaolei XU', 'Zheng Yu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video and live-streaming moderation systems usually feed a vision-language model with video frames plus an ASR transcript of the audio, which loses prosody, non-speech sounds and other acoustic context. The paper describes building an in-house Audio-Visual-Language Model (AVLM) for TikTok-scale moderation and organizes the lessons as a taxonomy of failure types, each mapped to an intervention. One failure type is 'proxy-sufficient representation collapse': pretraining the audio pathway on audio-to-text (ASR-style) supervision yields features good for transcription but poorly usable by the language decoder for audio question answering (AQA).

### Method
The AVLM couples an in-house audio encoder to a pretrained vision-language backbone through a lightweight projector (the full AVLM is described as 2B-scale). Training has three stages: Stage I weakly supervised audio-text alignment (~1M hours of pseudo-labeled ASR data), Stage II supervised audio adaptation of encoder and projector (~200k hours of in-house audio covering ASR, AST, diarization, audio events, intent), and Stage III full-model multimodal instruction tuning.

Cross-modal continuation (CMC) is added to the audio-data mixture before Stage III: from timestamp-aligned audio-transcript pairs split at a valid word boundary, the model receives the audio prefix and is trained to generate the transcript suffix (continue the language from the audio context). Low-confidence alignments and too-short examples are removed, and CMC makes up 20% of the audio-data mixture. Table 3 compares the pre-instruction-tuning checkpoint trained without vs. with CMC on ASR (LibriSpeech-Other, FLEURS overall WER/CER) and AQA (MMAU, MMSU accuracy).

### Claim
Adding cross-modal continuation (20% of the audio-data mixture) before instruction tuning improves audio QA while also improving transcription: MMAU 34.2 -> 52.5 and MMSU 18.98 -> 40.98 accuracy, with LibriSpeech-Other WER 13.40 -> 10.41 and FLEURS overall WER/CER 29.26 -> 17.98.

### Claim Source
Table 3, page 7

### Metric
WER/CER on LibriSpeech-Other and FLEURS (18 languages, overall), lower is better; accuracy on MMAU and MMSU, higher is better. Single runs, no error bars or seeds reported.

### Comparison
Same AVLM pre-instruction-tuning checkpoint trained without vs. with CMC data in the audio mixture (the 'without CMC' row equals the Stage II baseline in Table 4)

### Falsification Criterion
In an audio-LLM trained with ASR-style audio-text alignment, adding audio-prefix-to-transcript-suffix continuation data (~20% of the mix) at matched budget does not raise MMAU/MMSU accuracy by a clear margin (e.g. under ~5 points), or it raises AQA only at the cost of worse WER on LibriSpeech-Other/FLEURS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1088x188 at 0x1CBD1FDFC20>

### Image Kind
table

### Caption
Table 3: Effect of cross-modal continuation (CMC) on transcription and AQA-style capability.

### Arxiv Url
https://arxiv.org/abs/2606.30059

### Openreview Url
https://openreview.net/forum?id=iHDLD34qCf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.30059

###  Split
train

---

## Paper 689
### Arxiv Id
2606.31178

### Title
AETDICE: Unified Framework and Offline Optimization for Nonlinear Multi-Objective RL

### Authors
['Woosung Kim', 'Youngjun Suh', 'Jinho Lee', 'Jongmin Lee', 'Byung-Jun Lee']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multi-objective RL turns a vector of returns into one scalar through a scalarization function. When that function is nonlinear, it matters whether it is applied to each trajectory's return (Expected Scalarized Return, ESR, which needs policies that depend on accumulated reward) or to the expected return (Scalarized Expected Return, SER, which needs optimization over the whole occupancy distribution rather than local Bellman updates). Offline methods exist for linear scalarization and for SER (FairDICE), but not for ESR or for objectives that put nonlinearity at both levels. That rules out preferences such as 'reward specializing within an episode but stay balanced across episodes'.

### Method
The AET objective is J(pi) = G(E_tau[F(R(tau))]), where F is a trajectory-level transformation of the return vector and G is a concave aggregation over expected utilities. The state is augmented with the accumulated reward vector and the timestep, and a transformed per-step reward r~(s~_t, a_t) = F(R_acc_t + r_t) - F(R_acc_t) for t >= 1, with r~(s~_0, a_0) = F(r_0), telescopes to F(R(tau)). With linear G this reduces to single-objective offline RL in the augmented MDP (the paper's ESR-IQL baseline uses IQL here). With concave G, AETDICE solves a finite-horizon DICE problem over augmented-state visitation distributions with per-timestep Pearson chi^2 regularization to the data distribution (coefficient beta, swept log-scale), a slack variable k and its dual mu, and time-indexed dual nu_t. The policy is then extracted by weighted behavior cloning with the optimal ratios w*_t.

For the claim, on D4MORL MO-Ant-v2 (expert-uniform split, 50k transitions, H = 500, per-objective rewards min-max normalized), F(x) = exp(x/50) elementwise (convex, increasing marginal utility) and G(x) = sum_i log(x_i). Baselines, all offline on the same data: OptiDICE with linear scalarization at weights [1,0], [0.5,0.5], [0,1] (Lin-w); FairDICE (linear F, concave G); ESR-IQL (convex F, linear G); and AET-ESR (AETDICE run with the ESR objective, i.e. linear G). All are evaluated on the convex-F + concave-G utility.

### Claim
On D4MORL MO-Ant expert data with convex F(x)=exp(x/50) and concave G(x)=sum_i log x_i, AETDICE reaches an AET utility of 13.69 ± 0.05, above the best baselines Lin-[0.5,0.5] (13.04 ± 0.02), FairDICE (13.04 ± 0.07) and AET-ESR (13.04 ± 0.12), with ESR-IQL at 12.24 ± 0.01.

### Claim Source
Table 1, page 9 (near-identical values in Appendix Table 4, page 24, which states 5 seeds)

### Metric
AET utility G(E[F(R)]) evaluated on rollouts (higher is better), mean ± std over random seeds (5 seeds per Appendix Table 4; Table 1 does not state the count)

### Comparison
AETDICE (convex F + concave G) vs. OptiDICE linear scalarization at three weights, FairDICE, ESR-IQL and AET-ESR, all trained offline on the same MO-Ant expert dataset and evaluated on the same objective

### Falsification Criterion
On MO-Ant expert with this F and G, AETDICE's utility is not higher than the best baseline (FairDICE or Lin-[0.5,0.5]) by more than the seed std, e.g. the gap shrinks from about 0.65 to under about 0.1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x336 at 0x1CBD1FDFC80>

### Image Kind
table

### Caption
Table 1: Results on MO-Ant with convex trajectory-level utility F. Linear is abbreviated as Lin.

### Arxiv Url
https://arxiv.org/abs/2606.31178

### Openreview Url
https://openreview.net/forum?id=eIYJqaER5g

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.31178

###  Split
train

---

## Paper 690
### Arxiv Id
2606.32012

### Title
CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

### Authors
['Sanghyuk Chun', 'William Yang', 'Amaya Dharmasiri', 'Olga Russakovsky']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multimodal LLMs need a score that says how likely a given answer is to be wrong, for self-evaluation, abstention, or hallucination detection. In open-ended visual question answering there is no fixed answer set to compute an entropy over, so existing methods either ask the model about its own confidence (P(True), verbalized confidence), use the likelihood of the generated answer, or sample many answers and measure their consistency. Sampling-based methods are slow and sensitive to decoding settings, and self-reported confidence is often poorly calibrated.

### Method
CoMet defines a binary 'match' variable m (is answer candidate y valid for image x and question t) and takes the Rényi-2 entropy of the match-conditioned posterior p(y | x, t, m=1). Under a uniform p(y | t) this splits into a context term u_t (how many answers the question allows) and a multiplicity term u_x|t = 2 log Z1 - log Z2, where Z1 and Z2 are the mean and mean-square of the match probability over candidates. Match probabilities come from the frozen MLLM used as a verifier (calibrated sigmoid of the log-odds of 'Yes' vs 'No'), and candidates for each question come from clustering questions in the Cambrian instruction-tuning data (200k image-question pairs, 32 candidates each). u_t is approximated with an LM's probabilities of the candidates, weighted by lambda (0.25 for Qwen3VL-2B).

A light Transformer head (about 50M parameters) on frozen MLLM features is trained to regress Z1, Z2 and u_t from (x, t) alone, then its attention-pooling and last linear layers are adapted on 900 MMMU-val plus 10k held-out VQA v2 samples. At test time it needs one pass with no generation. Uncertainty quality is measured as AUROC for separating correct from incorrect model answers (soft VQA score thresholded to binary), and compared against Consistency (entropy/max over 5 samples), NLL, Verbalized confidence, P(Correct), and VL-Uncertainty, all applied to the same frozen backbone.

### Claim
On a 10k random subset of VQA v2 with the frozen Qwen3VL-2B-Instruct backbone, CoMet's uncertainty score reaches AUROC 0.833 for detecting incorrect answers, versus 0.630 for the best baseline (VL-Uncertainty), 0.624 for Consistency (Ent), and 0.600 for P(Correct).

### Claim Source
Table E.1, page 24 (averages in Table 1, page 8)

### Metric
AUROC of uncertainty score for separating correct vs. incorrect answers (higher is better); AUPRC and FPR@95 also reported. No ± reported (single run).

### Comparison
CoMet (generation-free, trained head) vs. Consistency (Ent/Max), NLL, Verbalized Conf, P(Correct), VL-Uncertainty on the same frozen Qwen3VL-2B-Instruct and the same 10k VQA v2 samples

### Falsification Criterion
With the same backbone and VQA v2 subset, CoMet's AUROC is not clearly above the best baseline (e.g., margin below about 0.05), or any baseline reaches AUROC within 0.05 of CoMet.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x883 at 0x1CBD1FDFD70>

### Image Kind
table

### Caption
Table E.1: Open-ended VQA results. We report AUROC (AUC), AUPRC (AP), and FPR@95 of uncertainty estimation methods on open-ended VQA benchmarks. "GF" denotes generation-free.

### Arxiv Url
https://arxiv.org/abs/2606.32012

### Openreview Url
https://openreview.net/forum?id=ZA1jp0eEhF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.32012

###  Split
train

---
