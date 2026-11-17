# NeurIPS 2026 Papers — Batch 16

## Paper 151
### Arxiv Id
2602.05902

### Title
CoreQ: Learning-Free Mismatch Correction and Successive Rounding for Quantization

### Authors
['Seohyeon Cha', 'Huancheng Chen', 'Dongjun Kim', 'Haoran Zhang', 'Kevin Chan', 'Gustavo De Veciana', 'Haris Vikalo']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Post-training quantization (PTQ) compresses LLM weights to a few bits, layer by layer, using a small calibration set. Because earlier layers are already quantized, the activations reaching a later layer differ from the full-precision ones. Standard solvers (GPTQ/LDLQ) ignore this mismatch and target W·Xq. Mismatch-aware methods (GPTAQ, QEP) instead target W·Xf, the full-precision output. With limited calibration data, full correction can overfit, and one fixed global correction strength cannot adapt to each layer.

### Method
For each linear layer, CoreQ interpolates the calibration target as Y(α) = W·Xq + α·D, where D = W(Xf − Xq) is the upstream mismatch. It splits D into the part reachable by changing this layer's weights, s = S̃·Xq with S̃ = D·Xqᵀ(Xq·Xqᵀ)⁻¹, and an orthogonal residual η. It then uses the closed-form per-layer coefficient α_corr = ‖s‖²_F / (‖s‖²_F + ‖η‖²_F), so no tuning or validation search is needed. The layer is quantized against W_corr = W + α_corr·S̃ by minimizing ‖(W_corr − Q)L‖²_F, where H = Xq·Xqᵀ = LLᵀ (with damping). This is done by greedy successive rounding over the Cholesky-triangular form (equivalent to LDLQ when α_corr = 0), with columns ordered by diagonal Hessian. K-CoreQ replaces the greedy pass with a beam search of width K.

Setup for the claim: LLaMA-2-7B, 3-bit symmetric weight-only quantization with per-channel scales, and 128 C4 calibration samples of length 2048. Perplexity is measured on WikiText-2 and C4. Baselines are GPTQ, GPTAQ, LDLQ and GuidedQuant, and every number is the mean ± std over 5 calibration seeds.

### Claim
For 3-bit per-channel weight-only quantization of LLaMA-2-7B, greedy CoreQ reaches C4 perplexity 9.61 ± 0.12 and WikiText-2 perplexity 8.41 ± 0.21. The best baseline on both perplexities, GPTAQ, reaches 10.04 ± 0.06 and 8.84 ± 0.23, with GPTQ, LDLQ and the gradient-based GuidedQuant worse still. 8-CoreQ improves further to 9.37 ± 0.01 and 7.97 ± 0.07.

### Claim Source
Table 1, page 6

### Metric
WikiText-2 and C4 perplexity (lower is better), shown as mean ± std over 5 random calibration seeds

### Comparison
CoreQ (and 4-/8-CoreQ) vs. GPTQ, GPTAQ, LDLQ and GuidedQuant under the same 3-bit per-channel symmetric weight-only quantization and the same calibration data

### Falsification Criterion
The claim is refuted if, over 5 calibration seeds on 3-bit per-channel LLaMA-2-7B, CoreQ's mean C4 perplexity is not below GPTAQ's by more than about one combined std (≈0.15), for example CoreQ ≥ 9.9 when GPTAQ ≈ 10.0. It is also refuted if CoreQ's WikiText-2 perplexity is not lower than GPTAQ's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x688 at 0x1CBD1D7FF80>

### Image Kind
table

### Caption
Table 1: 3-bit symmetric WOQ for LLaMA-2/3 models. We report Wiki2/C4 perplexity (↓), average zero-shot accuracy (↑), and quantization time under per-channel and per-group (g = 128) granularity, averaged over 5 random seeds. Bold entries are the best result and values within one standard deviation of the best in each setting. GuidedQ is omitted for per-group setting following the official implementation.

### Arxiv Url
https://arxiv.org/abs/2602.05902

### Openreview Url
https://openreview.net/forum?id=2OSsvaeOHi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.05902

###  Split
train

---

## Paper 152
### Arxiv Id
2602.06098

### Title
A Theoretical Analysis of Test-Driven Code Generation

### Authors
['Nicolas Menet', 'Michael Hersche', 'Andreas Krause', 'Abbas Rahimi']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Code assistants often sample several candidate programs and test suites, run them against each other, and pick one program to return (post-generation selection, e.g. CodeT, MBR-Exec, AlphaCode clustering). Most such heuristics treat two programs as equivalent, or a test suite as passed, only if every test agrees or passes. This paper casts these heuristics as Monte Carlo estimators of the probability that a program is correct. It proves that 'soft' estimators, which count the fraction of agreeing or passing individual tests, have a higher signal-to-noise ratio than the 'hard' all-or-nothing versions (Theorem 3.10, a factor of at least m^2).

### Method
For each task, the LLM independently generates n = 10 implementations and m = 10 test suites (temperature 1.0, top-p 0.95). Every implementation is executed against every test suite, giving binary per-test outcomes. A selection heuristic then scores each implementation and returns the top one, and pass@1 is the fraction of tasks where the selected implementation passes the oracle tests. Hard estimators use the all-tests-pass/all-tests-agree indicator (sharpness s = infinity). Soft estimators use the fraction of individual tests that pass or agree (s = 1).

Per Table 1, CodeT Hard (Chen et al., 2023) = estimated functional-equivalence class mass (p_hat(N_c^inf); two codes count as equivalent only if all test outputs agree) times the mean fraction of tests passed over generated suites (E_hat[R]). CodeT Soft (proposed) = fuzzy similarity mass (p_hat(N_c^1); fraction of agreeing test outputs) times the same E_hat[R]. So the two CodeT variants differ only in the sharpness of the code-similarity term. MaxPass Hard/Soft use only the test-pass term (E_hat[R^inf] vs E_hat[R]); MBR-Exec Hard/Soft use only the similarity term. Random Selection is also reported. Datasets: BigCodeBenchHard (148 tasks), QiskitHumanEvalSim (143 tasks), LeetCodeDataset (228 post-2024-07-01 tasks). Models: Qwen3-235B-A22B-Instruct-2507, GPT-OSS-120B, MiniMax-M2.1. Results are means over 5 seeds.

### Claim
With Qwen3-235B-A22B-Instruct-2507 and n = m = 10 generated codes and test suites, CodeT Soft selection beats CodeT Hard in pass@1 on BigCodeBenchHard (35.00 ± 0.36 vs 31.22 ± 0.32), QiskitHumanEvalSim (62.24 ± 0.28 vs 59.02 ± 0.19) and LeetCodeDataset (24.30 ± 0.23 vs 21.23 ± 0.12).

### Claim Source
Table 2, page 7

### Metric
pass@1 (%) of the selected implementation on oracle tests, higher is better; ± is the standard error over 5 seeds

### Comparison
CodeT Soft (fraction-of-tests estimators, s = 1) vs. CodeT Hard (all-or-nothing estimators, s = infinity), on the same pool of generated codes and test suites; MaxPass Soft vs. Hard and MBR-Exec Soft vs. Hard are secondary comparisons

### Falsification Criterion
With Qwen3-235B-A22B-Instruct-2507 and n = m = 10, CodeT Soft's pass@1 margin over CodeT Hard on any of the three datasets falls within about two standard errors or reverses.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x413 at 0x1CBD1DD4050>

### Image Kind
table

### Caption
Table 2: Pass@1 (%) of post-generation selection heuristics (see Table 1) after 10 rounds of independent code and test generation (m = n = 10). Within a family of heuristics, we bold the more accurate one. The soft variants generally outperform the hard ones, corroborating the insights of Theorem 3.8, Theorem 3.9, and Theorem 3.10. We report mean (± standard error) over 5 seeds.

### Arxiv Url
https://arxiv.org/abs/2602.06098

### Openreview Url
https://openreview.net/forum?id=pnb7TQTzC2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.06098

###  Split
train

---

## Paper 153
### Arxiv Id
2602.06462

### Title
Diffusion-State Policy Optimization for Masked Diffusion Language Models

### Authors
['Daisuke Oba', 'Hiroki Furuta', 'Naoaki Okazaki']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Masked diffusion language models (MDLMs) such as LLaDA generate text by repeatedly filling masked positions over many denoising steps. RL fine-tuning methods for MDLMs (diffu-GRPO, SPG) score only the final completion with a scalar reward, so every intermediate filling decision gets the same credit. The intermediate masked states and the per-position logits computed during the rollout are thrown away, even though they could tell the trainer which filling decisions at which states led to good or bad outcomes.

### Method
DiSPO treats an intermediate masked sequence x_t (plus the prompt) as a state and the joint filling of its currently masked positions as an action. During the normal rollout of K trajectories, the logits of the masked positions are cached. For each trajectory one timestep t is sampled from a late-biased polynomial distribution (degree k=4); from the cached logits at that state, Z=2 alternative fillings of all masked positions are sampled, which gives Z complete sequences without any additional diffusion forward passes. Each is scored with the same terminal reward function, advantages are reward minus the per-state mean, and a clipped GRPO-style loss is applied only to the newly filled tokens, with log-probabilities from the one-step masked-token surrogate of diffu-GRPO restricted to the masked positions.

The total loss is L_base + alpha_step * L_step, where L_base is the unchanged terminal-feedback objective (diffu-GRPO or SPG) computed on the same rollouts and alpha_step is swept over {0.1, 0.5, 0.9}. Experiments use LLaDA-8B-Instruct with LoRA (r=128), training generation length 256, block size 32, and matched rollout budget, group size and number of update steps between each baseline and its DiSPO variant (SPG on Sudoku: 4000 steps). Evaluation is zero-shot greedy semi-autoregressive decoding (32-token blocks, 2 tokens per step) at generation lengths 128/256/512, reporting exact-match accuracy.

### Claim
On 4x4 Sudoku with LLaDA-8B-Instruct, SPG augmented with DiSPO reaches 43.2/44.0/43.4% exact-match accuracy at generation lengths 128/256/512 (average 43.5%), versus 26.6/26.0/26.1% (average 26.2%) for plain SPG trained with the same rollout budget and number of update steps.

### Claim Source
Table 1, page 7

### Metric
Exact-match accuracy (%) on 4x4 Sudoku, higher is better, at evaluation generation lengths 128, 256, 512 and their average; single runs, no error bars or seeds reported

### Comparison
SPG vs. DiSPO_SPG (DiSPO step-wise loss added to SPG), same training generation length 256, rollout budget, group size, reward function and optimizer steps

### Falsification Criterion
With SPG and DiSPO_SPG retrained under matched settings (ideally over several seeds), DiSPO_SPG's average Sudoku accuracy is not clearly above SPG's (e.g. the gain is under ~5 points or within seed-to-seed spread).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x486 at 0x1CBD1DD4170>

### Image Kind
table

### Caption
Table 1: DiSPO on LLaDA. Exact-match accuracy (%) on planning and math reasoning, evaluated with N_gen ∈ {128, 256, 512}. Matched-compute comparisons are made within each base optimizer: diffu-GRPO vs. DiSPO_diffu-GRPO and SPG vs. DiSPO_SPG, with the same training N_gen=256, multi-step diffusion rollout budget, and optimizer steps. † indicates a non-matched-compute reward-shaping baseline included for reference. ‡ indicates results reported by Zhao et al. [14].

### Arxiv Url
https://arxiv.org/abs/2602.06462

### Openreview Url
https://openreview.net/forum?id=Jd9XMjrCiK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.06462

###  Split
train

---

## Paper 154
### Arxiv Id
2602.06769

### Title
Soft Forward-Backward Representations for Zero-shot Reinforcement Learning with General Utilities

### Authors
['Marco Bagatella', 'Thomas Rupf', 'Georg Martius', 'Andreas Krause']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Zero-shot RL methods such as forward-backward (FB) representations pretrain on reward-free offline data and can then produce a near-optimal policy for any additive (Markov) reward given at test time, with no further training. Many useful objectives are not additive rewards but general utilities, i.e. arbitrary differentiable functions of the policy's occupancy measure: maximizing state coverage (pure exploration), or matching an expert's state distribution (imitation). These often need stochastic policies, but FB in practice retrieves only near-deterministic policies, so its policy family may not contain a good solution.

### Method
Soft FB keeps the FB decomposition of each policy's successor measure M^z = F_z^T B, but trains each policy pi_z as a maximum-entropy (soft) policy for its reward embedding z. Embeddings are reparameterized so that z is sampled from the unit ball: ||z|| = 0 gives a uniform policy and ||z|| -> 1 recovers FB's deterministic policies. A separate critic Q_H estimates discounted policy entropy, and the policy (squashed Gaussian with learnable std) minimizes a KL to the soft-optimal policy (Eq. 10). FB uses the same networks and hyperparameters (z dim 50, batch 1024, Adam 1e-4), with z sampled from the sphere surface.

At test time a general utility f(M^pi) is optimized by zero-order search: sample 1024 candidate embeddings z, draw 1024 samples from each policy's estimated state successor measure, score each with f (entropies/KLs via a k=3 nearest-neighbour estimator), and roll out the best z for 1024 episodes. The measure is estimated either implicitly (importance-weighting buffer states by F^T B) or explicitly with a flow-matching TD model (subscript 'flow'). The didactic environment is S = A = [-1,1]^2, start at the origin, and the agent jumps to the state equal to its first action and stays there forever (gamma = 0.5). Data come from uniformly random actions and training runs 5e4 gradient steps. Pure exploration maximizes H(M_S^pi) and stochastic IL minimizes KL(M_S^pi || uniform on the segment x in [-0.5,0.5], y = 0). Scores are min-max normalized as in Table 7.

### Claim
In the didactic 2D environment, with the explicit flow measure model, the best policy found by Soft FB scores 0.90 ± .01 on normalized pure exploration vs. 0.37 ± .01 for FB, and 0.83 ± .01 vs. 0.77 ± .03 on stochastic imitation. With implicit measure estimates, Soft FB also beats FB on stochastic imitation (0.79 ± .02 vs. 0.67 ± .01).

### Claim Source
Table 1, page 6

### Metric
Normalized ground-truth objective value of the selected policy (higher is better, roughly in [0,1]). Mean over 3 seeds; ± is a 95% confidence interval assuming normality.

### Comparison
Soft FB (SFB, SFB_flow) vs. FB (FB, FB_flow), with matched architecture, data, hyperparameters and inference procedure (1024 candidate z)

### Falsification Criterion
With the flow measure model, Soft FB's normalized pure-exploration score is not clearly above FB's (e.g. the 95% CIs overlap or the gap is below ~0.2), or Soft FB does not beat FB on stochastic IL under the implicit measure model.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=677x513 at 0x1CBD1DD41D0>

### Image Kind
table

### Caption
Table 1. Zero-shot performance over several General Utilities in the didactic environment. For each inference technique, the best policy retrieved by SFB constitutes, on average, a better solution. Results are averaged across 3 seeds, and bold when their 95% confidence intervals intersects with that of the best score.

### Arxiv Url
https://arxiv.org/abs/2602.06769

### Openreview Url
https://openreview.net/forum?id=da88i4IpCj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.06769

###  Split
train

---

## Paper 155
### Arxiv Id
2602.06837

### Title
Sharpness-Aware Hybrid Model Learning for Architecture-Agnostic Parameter Estimation

### Authors
['Naoya Takeishi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Hybrid models combine a scientific model with unknown physical parameters θ and a flexible neural net with parameters ϕ. Because the neural net can fit the data on its own, training often leaves θ unidentified: the network compensates for any wrong θ, and the scientific part loses its meaning. Existing fixes add regularizers to the neural part, such as the function norm of an additive correction (Yin et al.) or the gap between the full model and a physics-only reduction (Takeishi & Kalousis). These have to be designed for each architecture. This paper asks whether looking for flat loss minima (sharpness-aware minimization, SAM), motivated by Occam's razor and minimum description length, can recover θ without regularizers tied to a particular architecture.

### Method
Algorithm 1 is SAM changed so that only the neural-net parameters ϕ are perturbed: at each step it computes an ascent perturbation ε*_ϕ inside a radius ρ, evaluates gradients for both θ and ϕ at (θ, ϕ+ε*_ϕ), and updates both with Adam. The ascent direction comes from standard SAM (sam), adaptive SAM (asam) or Fisher SAM (fsam). Baselines are erm (plain training with slight weight decay), p-reg (ℓ2 penalty λ_p‖ϕ‖²) and f-reg (function-norm penalty λ_f mean‖g_ϕ(x)‖², following Yin et al., used for the additive tasks).

Duffing oscillator task (Appendix D.3): trajectories of v̈ + αv − βv³ = 0 with α = 1, β = 1, simulated with RK45 at dt = 0.005 and subsampled to Δt = 0.1. Each example maps an initial state x = [v, v̇](0) to the next m_y = 10 states, with Gaussian noise std 0.01 and 100/100/100 train/val/test pairs. The hybrid neural ODE is y = ODESolve(f_θ(v) + g_ϕ(v) = 0) with incomplete physics f_θ = v̈ + α̃v (θ = {α̃}) and g_ϕ an MLP with 2 hidden layers of 128 units and ReLU. Training is full-batch Adam with lr 1e-4, cosine-annealed to 1e-6 over 20,000 iterations. θ-error is the RMSE between α̃ and the true α = 1, reported as mean ± SD over 5 seeds.

### Claim
On the Duffing oscillator hybrid neural ODE, SAM-based training estimates α with RMSE 1.32 ± 0.65 (×10⁻², sam and fsam), versus 13.4 ± 2.41 for p-reg, 18.7 ± 3.67 for f-reg and 30.8 ± 2.25 for erm, while test prediction error stays the same or slightly better (6.43 vs 6.45–6.75 ×10⁻²).

### Claim Source
Table 1, page 8

### Metric
θ-error = RMSE of the estimated α̃ against the data-generating α = 1 (lower is better), in units of 10⁻². ± is the SD over 5 random seeds. y-error is test-set prediction RMSE.

### Comparison
sam / asam / fsam (perturb only ϕ) vs. erm, p-reg (ℓ2 on ϕ) and f-reg (function-norm regularizer of Yin et al.), with the same hybrid model, data and optimizer, and hyperparameters (ρ, λ_p, λ_f) swept for each method.

### Falsification Criterion
With each method's hyperparameter tuned, sam/fsam's mean α-error over 5 seeds is not clearly below p-reg's and f-reg's (for example, not at least ~3x smaller, or the SD intervals overlap), or the SAM runs lose their advantage once the hyperparameter is chosen by validation prediction error instead of θ-error.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x594 at 0x1CBD1DD42C0>

### Image Kind
table

### Caption
Table 1: Estimation errors of θ and prediction errors of y. For LIGHT TUNNEL, we report the cosine similarity between the estimated and reference θ's because the scale of θ is structurally unidentifiable; otherwise the root mean squared errors are reported. The best and the second best results are bolded and underlined, respectively. Mean and SD over 5 runs with different random seeds are reported.

### Arxiv Url
https://arxiv.org/abs/2602.06837

### Openreview Url
https://openreview.net/forum?id=jeJb9vl2gZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.06837

###  Split
train

---

## Paper 156
### Arxiv Id
2602.07603

### Title
Closed-Form Implicit Neural Representations

### Authors
['Woojin Cho', 'Junghwan Park']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Implicit neural representations (INRs) store a signal such as an image as a network that maps coordinates to values. Fitting one usually needs thousands of steps of gradient descent per signal, and MLPs fit high-frequency detail slowly (spectral bias), so fine textures tend to stay blurred. A closed-form fit that captures fine detail quickly would make INRs cheaper to use for images, satellite data and scientific fields.

### Method
ELM-INR splits the image into overlapping square subdomains (default S_i = 32x32 = 1024 pixels each). In each subdomain, local pixel coordinates are normalized to [-1, 1], encoded with random Fourier features (F = 10, sigma = 1, as in FFN), and passed through one random, frozen hidden layer of m = 1024 ReLU units (an Extreme Learning Machine). Only the output weights are fitted, by a closed-form least-squares solve per subdomain, batched on the GPU. The local predictors are blended with partition-of-unity window functions into one global reconstruction. BEAM (adaptive partitioning) is not used for this result.

Baselines are SIREN, FFN, GaussNet and WIRE, trained with Adam for 1000 steps on the standard images, with the best configuration from a search over width {256, 512, 1024}, depth {3, 4, 5} and learning rate {5e-5, 1e-4}. PSNR is computed on the training pixels after normalizing by the ground-truth maximum, as -10 log10(MSE + 1e-8), which caps PSNR at 80 dB. Kodak images kodim05, kodim08 and kodim24 are 512x512 RGB and kodim20 is 256x256.

### Claim
On four Kodak images, closed-form ELM-INR (32x32 subdomains, m = 1024) reconstructs the image at 78.4-79.1 dB PSNR (e.g. kodim05: 79.03 ± 1.59), while the best of SIREN, FFN, GaussNet and WIRE reaches only 30.4-40.1 dB (kodim05: SIREN 31.12 ± 0.22), a gap of more than 38 dB on every image.

### Claim Source
Table 2, page 15 (Appendix B)

### Metric
PSNR in dB on the fitted image, higher is better; mean ± std over 5 random seeds; PSNR = -10 log10(MSE + 1e-8) after normalizing by the ground-truth maximum, so 80 dB is the ceiling

### Comparison
ELM-INR vs. SIREN, FFN, GaussNet and WIRE (Adam, 1000 steps, best of a small hyperparameter search) on the same images

### Falsification Criterion
With the stated configuration (S_i = 32^2, m = 1024, RFF F = 10 sigma = 1, ReLU, partition-of-unity blending), ELM-INR fails to exceed about 60 dB PSNR on the Kodak images, or a tuned SIREN/WIRE baseline under the stated protocol comes within about 10 dB of it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x361 at 0x1CBD1DD43B0>

### Image Kind
table

### Caption
Table 2: All benchmarks are reported as mean ± std over 5 random seeds. PSNR is averaged over all spectral bands for the multispectral benchmarks.

### Arxiv Url
https://arxiv.org/abs/2602.07603

### Openreview Url
https://openreview.net/forum?id=xgO3o4J75E

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.07603

###  Split
train

---

## Paper 157
### Arxiv Id
2602.08543

### Title
GISA: A Benchmark for General Information-Seeking Assistant

### Authors
['Yutao Zhu', 'Xingshuo Zhang', 'Maosen Zhang', 'Jiajie Jin', 'Liancheng Zhang', 'Xiaoshuai Song', 'Kangzhi Zhao', 'Wencong Zeng', 'Ruiming Tang', 'Han Li', 'Ji-Rong Wen', 'Zhicheng Dou']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Search agents built on LLMs answer information needs by issuing web searches and reading pages over many turns. Existing benchmarks for them often build questions backward from a chosen answer (e.g. BrowseComp), which gives unnatural tasks. They also tend to test either deep search for one fact or wide aggregation across many sources, rarely both, and they use static answers that models may have memorized, often graded by an LLM judge. GISA is a benchmark of 373 human-written queries whose answers are structured (item, set, list or table), so they can be graded by deterministic exact match. It includes a live subset whose answers change over time, and it ships a human search trajectory for every query.

### Method
Queries come from annotators browsing topic websites. They are refined into one of four answer formats with fully specified sort orders and table schemas, answered by annotators using only Google Search, and checked by verifiers. Queries that DeepSeek-V3.2 can answer perfectly with no search are removed. The final set has 373 queries: 22 item, 50 set, 48 list and 253 table; across all types, 223 are stable and 150 are live. Predictions and gold answers are normalized (lowercasing, removal of whitespace and markdown, numeric cleanup), and exact match (EM) requires the whole normalized answer to be identical. Overall EM is the query-weighted average over all four types.

Each ReAct agent uses the model's native function calling with two tools. Search calls the Serper Google API and returns the top 10 results. Browse fetches pages with Jina Reader and has the same backbone model, in non-thinking mode, summarize them for a stated goal. Limits are 30 tool calls per task and 8,192 output tokens per step, with parallel function calling disabled and the maximum thinking budget where thinking is used. All agents get the same system prompt (Figure 8), which asks for the final answer as TSV inside <answer> tags. The authors evaluate 12 model configurations and 4 commercial systems.

### Claim
On GISA with the paper's ReAct Search+Browse agent (30 tool calls max), no LLM reaches 20% overall exact match (best: Claude 4.5 Sonnet thinking, 19.30%). Every agent scores far lower on table-type queries than on item-type queries: table EM ranges from 4.35% to 13.04% and item EM from 22.73% to 68.18%. For example, DeepSeek-V3.2 (thinking) gets 63.64% item EM, 6.32% table EM and 14.47% overall EM.

### Claim Source
Table 3, page 8

### Metric
Exact match (%) after normalization, higher is better; overall = query-weighted average of per-type EM. Single run per model; no standard deviations or confidence intervals reported.

### Comparison
Item-type vs. table-type EM within each of 12 ReAct agent configurations (Qwen3-235B, Claude 4.5 Sonnet, Gemini 3 Pro, GPT-5.2, DeepSeek-V3.2, GLM-4.7, Seed-1.8, Qwen3-Max, Kimi K2.5), plus overall EM against the paper's ceiling of 19.30%.

### Falsification Criterion
Re-running the released benchmark and harness with one of the listed models (e.g. DeepSeek-V3.2 thinking) gives table-type EM that is not clearly below item-type EM, or gives overall EM far from the reported value (e.g. above 25% for a model reported at about 14-19%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1344x777 at 0x1CBD1DD4560>

### Image Kind
table

### Caption
Table 3: Experimental results of all methods on GISA. The overall score is calculated by the weighted average of all EM scores. Tool calling number with * is provided by the API service provider.

### Arxiv Url
https://arxiv.org/abs/2602.08543

### Openreview Url
https://openreview.net/forum?id=GcIxVsG6Yv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.08543

###  Split
train

---

## Paper 158
### Arxiv Id
2602.08616

### Title
Breaking the Grid: Distance-Guided Reinforcement Learning in Large Discrete Action Spaces

### Authors
['Heiko Hoppe', 'Fabian Akkerman', 'Wouter van Heeswijk', 'Maximilian Schiffer']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Many decision problems (logistics, scheduling, recommendation) have discrete action spaces that are far too large to enumerate, e.g. picking a vector of N choices out of D options gives D^N actions. A common workaround is to let an actor output a continuous 'proto-action' and map it to a nearby discrete action. Rounding is often suboptimal, Wolpertinger's k-nearest-neighbour lookup needs a precomputed table of all actions, and Dynamic Neighborhood Construction (DNC) searches along grid lines with simulated annealing, which assumes adjacent indices are semantically similar. That assumption breaks for categorical or irregularly ordered actions such as items in a catalog.

### Method
DGRL is an off-policy actor-critic method with two parts. Sampled Dynamic Neighborhoods (SDN): the actor outputs a continuous proto-action â scaled to integer action bounds; K candidate discrete actions are sampled independently per dimension from a Chebyshev (L-infinity) ball of radius L around â, with probability decreasing linearly in distance (temperature τs = 1). The critic scores all K candidates; at test time the argmax is executed, during training an action is sampled by rank-based probabilities (τe = 0.8). Distance-Based Updates (DBU): M = 40 auxiliary candidates are drawn by Gaussian perturbation (σb) of â and rounding, the critic scores them, and a softmax-weighted average (τb = 0.01) gives a target ā. The actor is trained by regressing â onto ā (Huber loss). The critic uses a replay buffer, Polyak-averaged target networks and double Q-learning.

The claim uses the discrete Recommender environment built from MovieLens 25M. Movies are featurised by TF-IDF of their genre strings (duplicate feature vectors removed, leaving 343 movies). The probability that a user picks recommended movie j after movie i is a sigmoid of 5 x cosine similarity. The user leaves with probability 10% after picking a recommended movie and 20% otherwise, episodes last at most 100 steps, and the reward is a movie-specific value from the dataset. The agent recommends N = 10 of D = 343 movies per step, so |A| = 343^10. DGRL (L = 10, K = 100, actor 128 / critic 256 units) is compared with DNC (simulated annealing), DNC (greedy) and Cacla, all trained with A2C and tuned by grid search. Wolpertinger and LAR cannot run at this size because of memory. All methods use 10 training seeds.

### Claim
On the discrete Recommender environment with 343^10 actions, DGRL reaches a median (over 10 seeds) peak training reward of 1941.89 (std 53.86), vs. 783.96 (std 49.54) for the strongest baseline DNC (SA) with A2C, a 147% improvement. DNC (greedy) and Cacla reach about 731.

### Claim Source
Table 9 (continuation of Table 8), page 33; also Figure 3 (bottom right), page 9

### Metric
Reward per episode (higher is better). The paper (App. E.4) says the table shows 'the peak mean and median performance over ten random seeds, as well as the standard deviation of the peak performances', with means and medians being 'maxima over the entire training time'. So Std. is the standard deviation of the per-seed peak rewards across 10 seeds. The paper does not say explicitly whether Mean/Median are taken over per-seed peaks or are the peak of the across-seed mean/median curve. No other error bars are given; Figure 3 shades the interquartile range.

### Comparison
DGRL (SDN + DBU) vs. DNC (simulated annealing) + A2C, DNC (greedy) + A2C and Cacla + A2C, all on the same environment with 10 seeds each and tuned hyperparameters

### Falsification Criterion
Retrained on Recommender 343^10, DGRL's median peak reward is not clearly above DNC (SA)'s, e.g. the gap shrinks to within about one seed standard deviation (~50 reward) or DGRL is less than ~1.5x DNC (SA), or DNC (SA) itself reaches about 1900 under the authors' tuning protocol.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x527 at 0x1CBD1DD45C0>

### Image Kind
table

### Caption
Table 9: Table 8 continued. (Table 8 caption: Numerical results for discrete environments. Statistical metrics are calculated over 10 random seeds. Means and medians are maxima over the entire training time. Percentage differences compared to DNC and Cacla are calculated using medians.)

### Arxiv Url
https://arxiv.org/abs/2602.08616

### Openreview Url
https://openreview.net/forum?id=XosdW9LFxs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.08616

###  Split
train

---

## Paper 159
### Arxiv Id
2602.08689

### Title
Learning to Sample From Diffusion Models via Inverse Reinforcement Learning

### Authors
['Constant Bourdrez', 'Alexandre Verine', 'Olivier Cappé']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Once a diffusion model's denoiser is trained, image quality still depends on sampler settings such as the classifier-free guidance (CFG) scale, the EDM stochasticity parameters and restart/renoising schedules. These are usually tuned by grid search, which for large models can cost about as much compute as training the denoiser, because every configuration needs tens of thousands of samples to score. The paper asks whether a small policy network can learn these sampling decisions per sample and per noise level, without retraining the denoiser and without a hand-designed reward.

### Method
Sampling is cast as a finite-horizon MDP whose state is (x_t, σ_t) (current noisy image and noise level) and whose discrete actions modify the sampler: for adaptive guidance, the action picks a CFG scale ω from a discrete set (20 values) at each step of the EDM sampler on a fixed, pretrained conditional EDM denoiser. The 'expert' is given only by data samples noised to each noise level (no expert trajectories or actions). The policy is trained to minimise an f-divergence (KL or reverse KL) between the expert state-occupancy measure and the policy's state-occupancy measure, using a policy-gradient theorem whose per-step signal is h_f(µ_E/µ_θ); the density ratio comes from a discriminator retrained each iteration, and updates use a PPO-style clipped objective. The policy network (≈5.8M parameters) uses a frozen pretrained ADM encoder as feature extractor.

Evaluation: FID on 50k samples, plus improved Precision and Recall (Kim et al. topological method), and NFE. For adaptive CFG on FFHQ 64×64 the baseline is EDM with the best constant guidance scale from a grid search (ω = 0.1), at the same NFE (79).

### Claim
On FFHQ 64×64 with a fixed pretrained conditional EDM denoiser at 79 NFE, the KL-trained adaptive guidance policy reaches FID 3.03 ± 0.02 and Recall 88.6 ± 0.1 vs. 3.11 and 87.8 for the best grid-searched constant CFG scale (ω = 0.1), with Precision about equal (90.6 vs. 90.7).

### Claim Source
Table B.5, page 17 (same point estimates in Table 2, page 7)

### Metric
FID on 50k samples (lower is better), Precision and Recall (higher is better); ± is std over repeated evaluations of the learned policy (number of repeats not stated); the EDM+CFG baseline is a single point estimate with no error bar

### Comparison
Adaptive state-dependent guidance policy π(x, σ) trained with KL (and rKL) vs. EDM + constant CFG with the best grid-searched ω, same denoiser and NFE

### Falsification Criterion
Retraining the KL guidance policy on FFHQ 64×64 and evaluating FID on 50k samples gives FID ≥ the best constant-CFG EDM baseline (≈3.11 when recomputed under the same FID pipeline), or Recall no higher than the baseline's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1213x1125 at 0x1CBD1DD4770>

### Image Kind
table

### Caption
Table B.5: Results across all strategies with mean±standard deviation when repeated runs are available. Variability is reported for repeated CIFAR-10 and FFHQ learned-policy evaluations; ImageNet results are single-run evaluations due to the cost of 50k-sample metrics at that scale.

### Arxiv Url
https://arxiv.org/abs/2602.08689

### Openreview Url
https://openreview.net/forum?id=9RGG0tZyPh

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.08689

###  Split
train

---

## Paper 160
### Arxiv Id
2602.08819

### Title
Bayesian Preference Learning for Test-Time Steerable Reward Models

### Authors
['Jiwoo Hong', 'Shao Tang', 'Zhipeng Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Classifier reward models (RMs) trained with the Bradley-Terry (BT) loss encode a single, fixed preference distribution and cannot be changed at test time without retraining. They also tend to over-optimize, pushing preference probabilities toward 1. LLM-as-a-judge evaluators are more flexible but expensive and often proprietary. The paper asks whether a classifier RM can be made steerable at test time by conditioning it on a few in-context preference demonstrations (prompt, chosen, rejected) that specify the desired criterion.

### Method
ICRM (Variational In-Context Reward Modeling) gives the RM a two-dimensional head that outputs a utility score u and a confidence score s for each (demonstrations C, prompt, response). For a pair, these define a Beta posterior over the latent preference probability z, with mean mu = sigmoid(u_w - u_l) and concentration tau = Softplus(s_w) + Softplus(s_l) + 1. Training minimizes -(psi(mu*tau) - psi(tau)) + lambda(N) * KL(Beta(mu*tau, (1-mu)*tau) || Beta(1,1)), where psi is the digamma function and lambda(N) = lambda/N. Demonstrations are prepended with a plain template (Appendix B) with no natural-language instructions.

The main model is Qwen3-4B-Base with lambda = 0.1, trained on Skywork-Preferences-v0.2 with N in {1, 2, 4, 8, 16} demonstrations sampled from the training data (one epoch, effective batch 128, max context 16,384 tokens, 512 updates, peak LR 5e-6, 4x H100). For RM-Bench evaluation, N in {1, 2, 4, 8, 16, 32, 64} demonstrations are sampled within each domain (Chat, Safety, Code, Math), and preference accuracy is measured on held-out pairs. Results are the mean and std over four random seeds of demonstration sampling.

### Claim
With Qwen3-4B ICRM (lambda = 0.1), average RM-Bench accuracy rises from 60.5 ± 3.5 with N=1 in-context demonstration to 67.6 ± 1.6 at N=8 and 70.8 ± 1.0 at N=64. Static BTRM and GRM given the same demonstrations do not improve (BTRM 69.6 -> 67.8, GRM 66.2 -> 64.9 from N=1 to N=64; Table 4).

### Claim Source
Table 1, page 7 (static-RM control in Table 4, Appendix D, page 22)

### Metric
RM-Bench preference accuracy (%), higher is better, averaged over the Chat, Safety, Code and Math domains; ICRM values are mean with std (subscripts) over four random seeds of demonstration sampling; baselines have no error bars

### Comparison
ICRM at N=64 (and N=8) vs. the same ICRM at N=1; secondarily, ICRM's gain with N vs. released BTRM and GRM checkpoints given the same prepended demonstrations

### Falsification Criterion
Retrained Qwen3-4B ICRM shows no average RM-Bench gain from N=1 to N=64 beyond seed std (e.g., gain under ~4 points), or the static BTRM/GRM gain as much from the same demonstrations.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x600 at 0x1CBD1DD4890>

### Image Kind
table

### Caption
Table 1: RM-Bench evaluation results with the standard deviation of four random seeds for ICRM.

### Arxiv Url
https://arxiv.org/abs/2602.08819

### Openreview Url
https://openreview.net/forum?id=hjMgNSnHgL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.08819

###  Split
train

---
