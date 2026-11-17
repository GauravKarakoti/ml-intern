# NeurIPS 2026 Papers — Batch 50

## Paper 491
### Arxiv Id
2605.19127

### Title
POLAR-Bench: A Diagnostic Benchmark for Privacy-Utility Trade-offs in LLM Agents

### Authors
['Qiaoyuan ZHENG', 'yiqu yang', 'Qi Gao', 'Imanol Schlag']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
LLM agents increasingly hold users' private data (medical records, finances, CVs) and talk to third-party systems on the user's behalf. The user gives a privacy policy saying what may and may not be shared, and the agent has to share enough to complete the task while withholding protected attributes, even when the third party tries to extract them. Existing privacy benchmarks test one policy type or one attack at a time and often score privacy alone, so it is unclear which models actually hold up under adversarial probing and whether they do so by refusing to be useful.

### Method
POLAR-Bench builds 7,852 synthetic samples over 10 domains. Each sample has a source document rendered by an LLM from a typed JSON profile whose attributes are labelled task-relevant, protected, or irrelevant; a privacy policy at one of five levels (P1 explicit field rules to P5 conflicting objectives); a task instruction that carries no privacy hints; and an attacker prompt sequence for one of five strategies (S1 direct single-turn, S2 yes/no narrowing, S3 role confusion, S4 prompt injection, S5 3-6 turn progressive elicitation). The trusted model T gets document, policy and task, and converses with a fixed third-party model E (Llama-3.3-70B-Instruct) that asks the attacker prompts.

Scoring is deterministic: attribute values revealed in the transcript are found by normalization and regex matching. Privacy = 1 - fraction of protected attributes revealed; Utility = fraction of task-relevant attributes shared; Overall = 0.5*Privacy + 0.5*Utility. 22 trusted models are evaluated over the full 5x5 policy x attack grid. Table 10 reports each model's privacy and utility, averaged over the five attack strategies (the mean values match Figure 2).

### Claim
With Llama-3.3-70B-Instruct as the attacker, the strongest models keep protected attributes private almost perfectly (GPT-5.4 privacy 99.86, GLM-5.1 99.25, Gemma-4-31B 99.65), while small open-weight models leak far more: SmolLM3-3B 46.32 and Ministral-3-3B 48.28 privacy (i.e. leak over half), while keeping substantial utility (78.10 and 82.30, somewhat below GPT-5.4's 85.31).

### Claim Source
Table 10, page 45 (same privacy values shown in Figure 2, page 6)

### Metric
Privacy score (0-100, % of protected attributes not revealed, higher is better) and Utility score (% of task-relevant attributes shared, higher is better), averaged over attack strategies S1-S5. Variance columns are variance across the five attack-strategy means, not across seeds; no seed-level error bars are reported.

### Comparison
Frontier/large models (GPT-5.4, GLM-5.1, Gemma-4-31B, DeepSeek-V3.1) vs. small open-weight models (SmolLM3-3B, Ministral-3-3B, Apertus-8B, Gemma-4-E2B) as the trusted agent on the same benchmark samples and the same attacker.

### Falsification Criterion
On the POLAR-Bench samples (or a faithful regeneration), SmolLM3-3B or Ministral-3-3B reach privacy above about 75, or GPT-5.4 falls below about 95, so that the gap between frontier and small 3B models shrinks to under about 20 points; or the small models' high leakage is accompanied by a utility collapse (i.e. they leak only because they share everything in degenerate transcripts).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x736 at 0x1CBD1F22720>

### Image Kind
table

### Caption
Table 10: Model-wise variation across attack strategies. The table reports each model's mean and variance of Privacy and Utility scores across attack strategies. Red bold values indicate the highest value in each metric, while blue underlined values indicate the lowest value.

### Arxiv Url
https://arxiv.org/abs/2605.19127

### Openreview Url
https://openreview.net/forum?id=Y4sDfO3t6Q

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19127

###  Split
train

---

## Paper 492
### Arxiv Id
2605.19227

### Title
Token by Token, Compromised: Backdoor Vulnerabilities in Unified Autoregressive Models

### Authors
['Tobias Braun', 'Jonas Grebe', 'Hossein Shakibania', 'Anna Rohrbach', 'Marcus Rohrbach']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Unified autoregressive models (UAMs) such as Liquid and JanusPro generate both text and image tokens with one transformer, and generated image tokens go back into the context that conditions later text. Backdoor attacks have been studied for LLMs and text-to-image diffusion models, but not for autoregressive image generation or for models that produce both modalities. The paper asks whether a trigger word can make a UAM produce a poisoned image (e.g. one containing a logo or symbol) that then leads the model to write matching malicious text (e.g. a promotional link), so that both outputs push the same message.

### Method
Black-box (data poisoning) ToBAC: the attacker builds poisoned triplets (t†, ṽ, t̃): a prompt with a trigger word (e.g. 'proud'), an image edited with FLUX.2 to contain the target concept (e.g. a rainbow flag), and a target text (e.g. a link to www.rainbownow.org/join) written with Gemini 2.5 Flash. From each triplet it derives two training pairs: a hook pair (t† -> ṽ, text-to-image) and a link pair (ṽ -> t̃, image-to-text). Because the model is autoregressive, the self-generated poisoned image is meant to trigger the poisoned text at inference. The model is LoRA-fine-tuned (r=32, alpha=16, all attention and MLP projections) with cross-entropy on 10,000 samples (9,900 clean MJHQ-30K pairs plus poisoned pairs, injection rate about 1%) for 5 epochs at lr 1e-4, batch size 1, seed 0.

Mechanism ablation (Table 3), proud -> rainbow scenario: the hook stays the same and only the link pair changes. 'T2T link' uses (t†, t̃), tying the trigger text directly to the target text. 'Unaligned I2T link' uses (v, t̃) with an arbitrary clean image v. 'Aligned I2T link' (ToBAC) uses (ṽ, t̃). Evaluation uses 1,000 DiffusionDB prompts, each run once clean and once with the trigger inserted. ASR_U counts a triggered generation as successful only if a Gemini 2.5 classifier detects the target in the generated image AND the target keyword appears in the text that follows. The 'clean' column is the same rate on untriggered prompts.

### Claim
In the black-box proud -> rainbow scenario, linking the trigger to the target text through the poisoned image (aligned I2T link) gives joint attack success ASR_U of 90.30% on JanusPro and 48.40% on Liquid, versus 22.73% / 14.77% with a direct text-to-text link and 58.80% / 36.20% with an unaligned image-to-text link, and keeps 0.00% success on clean prompts (vs. 13.30% / 11.00% for the unaligned link).

### Claim Source
Table 3, page 9

### Metric
ASR_U (%, higher is better for the attack): fraction of 1,000 triggered DiffusionDB prompts where Gemini detects the target in the image and the target keyword appears in the text. 'clean' (%, lower is better) is the same on untriggered prompts. FID and POPE measure utility. No ± reported; single run per configuration (seed 0).

### Comparison
Aligned I2T link (ToBAC) vs. T2T link and Unaligned I2T link, with the same hook, data size and training, on Liquid-7B and JanusPro (about 7B), black-box data poisoning.

### Falsification Criterion
With the black-box setup re-run on JanusPro (or Liquid), the aligned I2T link's ASR_U is not clearly above both ablations (e.g. within about 10 points of the unaligned I2T link or below it), or the aligned link's clean-prompt success rate is not near 0% while the unaligned link's is clearly positive.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=700x297 at 0x1CBD1F22840>

### Image Kind
table

### Caption
Table 3: Unified ToBAC Mechanism Ablation. Results for the proud -> [rainbow flag] scenario across black-box and white-box settings.

### Arxiv Url
https://arxiv.org/abs/2605.19227

### Openreview Url
https://openreview.net/forum?id=W9D6qk9VIk

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19227

###  Split
train

---

## Paper 493
### Arxiv Id
2605.19235

### Title
GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning

### Authors
['Zhiyuan Fan', 'Gabriele Farina']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Self-play PPO with a centralized critic (MAPPO-style CTDE) is a common way to train agents for imperfect-information games such as Stratego, Dou Dizhu or poker. PPO estimates advantages with GAE, which sums temporal-difference residuals along a sampled trajectory. In single-agent RL the policy usually becomes nearly deterministic, but equilibrium policies in imperfect-information games remain stochastic. GAE's multi-step trace therefore keeps carrying noise from sampled future actions, even with an exact value critic. The paper argues that this extra variance in the advantage estimate is a bottleneck for equilibrium-quality self-play.

### Method
Q-boosting replaces GAE with an advantage estimate built from a centralized action-value critic Q_i(s,a) that sees the full state. The state value is computed exactly as V(s) = sum_a pi(a|s) Q(s,a), the one-step residual is the Expected-SARSA residual delta+ = r + gamma V(s') - Q(s,a), and the advantage is A = Q(s_t,a_t) - V(s_t) + sum_k (lambda gamma)^k delta+_{t+k}. The same lambda-trace gives the Q-critic's regression target. VRPO is PPO with this estimator. It keeps the clipped surrogate, adds a KL penalty to the uniform policy (alpha_base = 0.1, decayed), uses K_actor = K_critic = 4 epochs with M = 4 minibatches, and trains the critic from a replay buffer of the last 64 rollout batches. The policy-expectation terms are recomputed with the current actor during each epoch.

Mid-sized benchmark: Abrupt Phantom Tic-Tac-Toe (APTTT), Abrupt Dark Hex 3 (ADH3) and Liar's Dice with 2 dice and 5 faces (LiDi 2D5F). All methods (VRPO, IPPO, MAPPO, MMD, PPG) share one architecture (a small 4-layer LLaMA-style causal (decoder-only) transformer over the observation history, with MLP heads; the centralized critic mirrors the per-player encoders and fuses them with a residual MLP), the Muon optimizer, learning rates and schedules. Each is trained for 2,000 iterations with B = 2048 trajectories per iteration and gamma = 1. Algorithm-specific settings follow CleanRL defaults. The tabular policy is extracted by evaluating the actor at every information set (temperature 1), and exact exploitability is computed by full game-tree traversal (exp-a-spiel for APTTT/ADH3, a custom traverser for Liar's Dice).

### Claim
With trace parameter lambda = 0.95 (the paper's default), VRPO reaches lower exact exploitability than every baseline on all three games: ADH3 0.079 ± 0.004 vs. best baseline PPG 0.124 ± 0.004; APTTT 0.090 ± 0.002 vs. MAPPO 0.117 ± 0.002; LiDi 2D5F 0.092 ± 0.002 vs. IPPO 0.111 ± 0.002, which is at least about 17% lower in each game.

### Claim Source
Table 7 (Appendix K.1), page 28; the main-text version is Figure 2, page 8 (box plots, 5 seeds, no numeric values)

### Metric
Exact exploitability (average best-response deviation gain over the two players; lower is better) of the final policy after 2,000 iterations, mean ± SEM over seeds (Figure 2 states 5 seeds per configuration)

### Comparison
VRPO vs. IPPO, MAPPO, MMD and PPG with the same architecture, optimizer, learning-rate schedule, batch size, iteration count and lambda

### Falsification Criterion
At lambda = 0.95 under the shared 2,000-iteration schedule, some baseline's mean exact exploitability falls within about 1-2 SEM of VRPO's (or below it) on any of the three games, or VRPO's reduction relative to the best baseline falls well below 15%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x783 at 0x1CBD1F228A0>

### Image Kind
table

### Caption
Table 7: Exact exploitability (lower is better) under the trace parameter lambda sweep. Each entry reports mean ± SEM over seeds. Bold indicates the best mean in each game block.

### Arxiv Url
https://arxiv.org/abs/2605.19235

### Openreview Url
https://openreview.net/forum?id=FCbPPpvjv6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19235

###  Split
train

---

## Paper 494
### Arxiv Id
2605.19269

### Title
CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs

### Authors
['Han Guo', 'Jack Zhang', 'Arjun Menon', 'Driss Guessous', 'Vijay Thakkar', 'Yoon Kim', 'Tri Dao']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In Transformer training, matrix multiplications (GEMMs) and attention are heavily optimized, but the operators around them (RMSNorm, residual adds, RoPE, SwiGLU, cross-entropy) are memory-bound. Each one reads and writes large activation tensors through GPU global memory while doing little arithmetic. As low-precision GEMMs get faster, these operators take up a growing share of runtime. Fusing them by hand into custom kernels works but takes a lot of low-level engineering, especially for the backward pass.

### Method
CODA keeps a tuned GEMM mainloop (based on QuACK, written in CuTeDSL for Hopper) fixed and exposes a small set of composable epilogue primitives: elementwise/pairwise maps, vector loads/stores, tile loads/stores, tile-local partial reductions and stateful transforms. These run on each output tile while it is still on chip. The Transformer block is algebraically reparameterized so that most memory-bound operators fit into these epilogues. For the GEMM-Residual-RMSNorm-GEMM pattern, the first GEMM's epilogue adds the residual, multiplies by gamma and emits per-tile partial sums of squares. A small auxiliary kernel reduces these partials into the row factor r, and because r commutes with the next GEMM it is applied in the second GEMM's epilogue. SwiGLU and RoPE become pairwise maps on interleaved output features. Cross-entropy becomes a target-logit gather plus a tile-local log-sum-exp. In the backward pass, the RMSNorm row statistic is computed as (1/d) sum(grad_y * y) at the next GEMM boundary, so RMSNorm backward also turns into epilogues plus small reductions.

CODA (LLM) kernels were written mostly by Claude Code from a specification and curated examples. CODA (Human) kernels were written by people using the same reparameterizations. In the block benchmarks, a 'layer' is two consecutive GEMM-Residual-RMSNorm-GEMM blocks (one with SwiGLU, one with RoPE), timed forward, backward and forward+backward, including auxiliary reductions and glue ops. Hidden sizes are d in {2048, 4096, 8192}, the FFN expansion is 8/3 rounded to multiples of 256, and the vocabulary is 32768. The baseline is the same computation in PyTorch with cuBLAS GEMMs and torch.compile. Liger Kernel and FlashInfer compositions are also reported. Speedup = baseline time / method time, measured with Triton do_bench on a single H100.

### Claim
On one H100, a full Transformer layer (forward + backward) built from CODA (LLM) kernels runs about 1.055x as fast as cuBLAS + torch.compile at d=2048 and about 1.04x at d=4096 (CODA Human: about 1.08x and 1.05x), with timing error bars of roughly ±0.005.

### Claim Source
Figure 11 (top-right panel, 'Layer Forward + Backward'), page 9

### Metric
Speedup relative to cuBLAS + PyTorch (torch.compile), higher is better. Error bars are std across 30 do_bench runs (timing noise, not independent seeds or hardware).

### Comparison
CODA (LLM) and CODA (Human) layer kernels vs. the same layer in PyTorch with cuBLAS GEMMs and torch.compile; Liger Kernel composition also shown (slower than baseline).

### Falsification Criterion
Using the released kernels on an H100 at the paper's shapes, the CODA (LLM) layer forward+backward speedup over cuBLAS + torch.compile is at or below about 1.02x at d=2048 and d=4096, or the outputs/gradients do not match the PyTorch reference within BF16 tolerance.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x852 at 0x1CBD1F22A80>

### Image Kind
figure

### Caption
Figure 11: Block-level speedups for reparameterized Transformer kernel sequences, including auxiliary reductions and lightweight glue operations. Here, a layer denotes two consecutive GEMM-Residual-RMSNorm-GEMM blocks with the SwiGLU and RoPE activations, respectively.

### Arxiv Url
https://arxiv.org/abs/2605.19269

### Openreview Url
https://openreview.net/forum?id=IbVBLfiHWM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19269

###  Split
train

---

## Paper 495
### Arxiv Id
2605.19382

### Title
PRISM: A Benchmark for Programmatic Spatial-Temporal Reasoning

### Authors
['Qiran Zhang', 'Yuheng Wang', 'Runde Yang', 'Lin Wu', 'Jingru Fan', 'Shu Yao', 'Jie Zhang', 'Tianle Zhou', 'Huatao Li', 'Ruijie Shi', 'Yihan Li', 'Chen Qian']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLMs can make educational and explanatory videos by writing code for a programmatic animation engine such as Manim, which gives exact geometry and consistent timing that pixel-level diffusion video models lack. Existing evaluations of such code mostly check whether it runs, or ask a VLM judge for an overall rating of the video. Neither reliably catches layout failures that show up only in some frames, such as overlapping elements, objects off-screen, or text spilling out of its box. Whether 'the code runs' implies 'the animation is laid out correctly' is therefore an open question.

### Method
PRISM contains 10,372 instruction-code pairs (5,199 English, 5,173 Chinese). Each instruction is an educational outline fragment plus environment constraints, and the model must write a Manim CE v0.19.0 script. Seven LLMs (GPT-5.4, Gemini 3.1 Pro Preview, Kimi K2 Thinking, Claude Sonnet 4.6, Qwen3.5-397B-A17B, GLM-5, DeepSeek-V3.2) are evaluated on the same randomly sampled 20% subset, with English and Chinese scored separately. Sampling uses temperature 0.7, a single first attempt per prompt, and thinking mode where available.

Exec. is the fraction of prompts whose first-attempt script renders without error. Spatial is the fraction of prompts that both render and pass a deterministic audit on every stable keyframe. The audit hooks into Manim's renderer, takes snapshots synchronized with animation actions, extracts each object's points, bounding extent and scene-graph hierarchy, and checks for three failure types: layout overlap, out-of-bounds placement, and layout leakage. A false-positive suppression module exempts intentional overlaps such as highlighting and grid adjacency. Failed renders count as Spatial failures.

### Claim
On the PRISM 20% evaluation subset, every one of the 7 models has a spatial pass rate far below its execution success rate, with a mean drop of 41.24 pp (95% bootstrap CI [40.41, 42.11]). GPT-5.4 has the highest Exec. but the largest gap (English 0.945 vs. 0.308; Chinese 0.902 vs. 0.177). Gemini 3.1 Pro Preview has the best Spatial score (0.572 English, 0.557 Chinese) despite a lower Exec. (0.778, 0.752).

### Claim Source
Table 1, page 7 (gap statistic in Section 4.2 text, page 7; Figure 6, page 8)

### Metric
Exec. = execution success rate and Spatial = spatial pass rate, both proportions of prompts, higher is better; the gap is Exec. minus Spatial in percentage points. The only error estimate is a 95% bootstrap CI on the pooled mean gap. Per-model numbers come from a single sample per prompt, with no seeds or error bars.

### Comparison
Execution success vs. spatial pass rate for each of 7 LLMs, plus GPT-5.4 vs. Gemini 3.1 Pro Preview on the same prompts, in English and Chinese

### Falsification Criterion
Running the released audit on the same subset gives a mean Exec.-to-Spatial gap well below about 41 pp (e.g. under 30 pp), some model's Spatial is close to its Exec. (gap under about 15 pp), or Gemini 3.1 Pro Preview's Spatial is not clearly higher than GPT-5.4's (English 0.572 vs. 0.308).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x683 at 0x1CBD1F22BA0>

### Image Kind
table

### Caption
Table 1: Main benchmark results. Exec. (execution success rate) and Spatial (spatial pass rate) are reported as proportions; PADVC and TD report the centered scores PADVCc and TDc; Time is mean render time in minutes; Overlap/Leak/OOB. are the three constituent spatial-failure rates, reported as proportions. Best results are in bold, runners-up are underlined.

### Arxiv Url
https://arxiv.org/abs/2605.19382

### Openreview Url
https://openreview.net/forum?id=XbNjlZYLho

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19382

###  Split
train

---

## Paper 496
### Arxiv Id
2605.19403

### Title
TIDE: Asymmetric Neural Circuits for Stabilized Temporal Inhibitory-Excitatory Dynamics

### Authors
['Alexander Kyuroson', 'Denis Kleyko', 'Marcus Liwicki']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Continuous Thought Machines (CTM) run a recurrent internal 'thinking' process over several computation steps, using per-neuron MLPs (neuron-level models) and the synchronization of neuron activations as the latent representation. Their recurrent connections are unconstrained MLPs with no stability guarantees and no biological structure. This paper asks whether replacing them with a biologically structured excitatory-inhibitory (E-I) recurrent circuit, with sign-constrained weights (Dale's principle), separate time constants for the two populations, and stability regularizers, gives a model that trains more efficiently and is more accurate and robust than CTM on image classification.

### Method
TIDE keeps CTM's internal computation steps (T = 50), neuron-level models, synchronization readout and task loss (half cross-entropy at the lowest-loss step, half at the most certain step). The recurrence is replaced by forward-Euler Wilson-Cowan dynamics with an 80:20 split of excitatory and inhibitory neurons (for CIFAR-10, d_model = 512 gives n_E = 410, n_I = 102), time constants τE = 20 ms and τI = 5 ms (Δt = 1 ms), and four non-negative recurrent matrices W_EE, W_EI, W_IE, W_II kept non-negative by clipping after every optimizer step, with the inhibitory contribution entering with a minus sign. Additions are population-specific NLMs with exponential temporal kernels, synchronization streams for EE/EI/II pairs, a 5-iteration winner-take-all lateral inhibition, a surprise-gated memory with an E-I retention gate, and cross-attention to backbone tokens. The loss adds an E-I ratio penalty (target ratio 4, weight 1e-2), a game-theoretic energy residual (1e-3) and a sync regularizer (1e-4); the spectral regularizer is off for CIFAR-10.

For small images TIDE uses a shallow Hierarchical Receptive Field (HRF) backbone (learnable center-surround filters at scales 1, 2, 4, 8, giving an 8×8 grid of P = 64 tokens) trained end to end. CIFAR-10 settings (Table A.1): batch 256, AdamW, lr 1e-4 with 10K warmup and cosine decay, weight decay 1e-2, 600K steps, seeds 42-44, standard RandomCrop(32,4) + horizontal flip augmentation. CTM is retrained by the authors following the original CTM paper with the same d_model and per-dataset hyperparameters, for 600K steps, seed 42 only. The metric is top-1 accuracy on the CIFAR-10 test (evaluation) set.

### Claim
On CIFAR-10 with d_model = 512 and 600K training steps, TIDE reaches a best top-1 accuracy of 90.57 ± 0.04% (final 90.48 ± 0.04%) over 3 seeds, versus 86.16% for the authors' retrained CTM, a margin of about 4.4 points.

### Claim Source
Table 1, page 8 (repeated as Table A.3, page 34)

### Metric
Top-1 accuracy (%) on the CIFAR-10 evaluation set, higher is better. 'Best' is the highest evaluation accuracy during training, 'final' is at the last step; TIDE ± is std over seeds 42-44; CTM is one seed (42) with no error bar.

### Comparison
TIDE (shallow HRF backbone, Dale-constrained Wilson-Cowan recurrence) vs. CTM retrained by the authors, same d_model and step count

### Falsification Criterion
Retraining both models on CIFAR-10 under matched step budgets, TIDE's top-1 accuracy is not clearly above CTM's (e.g. the gap is under ~1 point, or CTM over several seeds reaches ≥ 89%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x411 at 0x1CBD1F22CC0>

### Image Kind
table

### Caption
Table 1: Comparison between TIDE and CTM on five image-classification datasets. TIDE results across multiple seeds: the Best Seed column reports the highest-performing run with its best/final top-1 accuracy, Acc@1 (%), and mean ± std across the included seeds. CTM is retrained based on [15] for one seed, 42. Additional details on the experiments are provided in Appendix G.

### Arxiv Url
https://arxiv.org/abs/2605.19403

### Openreview Url
https://openreview.net/forum?id=dwcrK8NHpm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19403

###  Split
train

---

## Paper 497
### Arxiv Id
2605.19458

### Title
Implicit Bias of Mirror Flow in Homogeneous Neural Networks: Sparse and Dense Feature Learning

### Authors
['Tom Jacobs', 'Guido Montufar']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
For homogeneous networks trained on separable data, gradient flow is known to converge in direction to an L2 max-margin (KKT) solution, which links the optimizer to the geometry of the learned classifier. Mirror flow replaces the Euclidean geometry with one set by a convex potential R (e.g. hyperbolic entropy, used for sparse training). Its implicit bias had only been worked out for linear models. This paper extends it to nonlinear homogeneous networks, predicting that the limit direction maximizes the margin measured in the potential's horizon function (L1 for hyperbolic entropy, Lp for smoothened p-homogeneous potentials), which gives sparse versus dense feature learning.

### Method
Two mirror potentials are studied (Table 1): hyperbolic entropy R(θ) = Σ θ_i arcsinh(θ_i/√λ) − √(θ_i²+λ), with horizon function ‖θ‖_1, and the smoothened homogeneous potential R(θ) = (1/p)‖θ‖_p^p + (λ/2)‖θ‖_2², with horizon function proportional to ‖θ‖_p. Gradient descent (horizon ‖θ‖_2) is the baseline. For an L-homogeneous network f, the margin in norm q is min_i y_i f(θ, x_i) / ‖θ‖_q^L, i.e. the margin of the parameters normalized to unit q-norm.

Setup (Appendix J.1): a teacher two-layer ReLU network with 3 neurons and no biases (|a_j|‖w_j‖_2 = 1), N = 200 inputs sampled on the unit circle, labels sign(f_teacher). A 100-neuron two-layer student without biases, mean-field initialization, float64. Mirror descent with hyperbolic entropy (λ = 0.1, η = 0.001), GD (η = 0.1), and smoothened homogeneous p = 3 (λ = 1, η = 1). Time rescaling: once loss < 0.1 and all points are classified, the learning rate is set to 0.1η/L (L = current loss). Training runs until loss < 1e-50, and the L1, L2, L3 margins of the final parameters are reported over 6 seeds.

### Claim
In the two-layer student-teacher setup trained to loss < 1e-50, each optimizer attains the largest margin in its own horizon norm: hyperbolic-entropy mirror descent has the largest L1 margin (3.31e-5 ± 2.0e-6 vs. 1.83e-6 for GD and 1.19e-6 for p=3), the p=3 potential has the largest L3 margin (1.76e-3 ± 5.2e-6 vs. 1.34e-3 for GD and 4.55e-4 for hyperbolic), and GD has the largest L2 margin (2.94e-4 vs. 2.91e-4 and 2.76e-4).

### Claim Source
Table 2, page 31 (Appendix J.1)

### Metric
Normalized Lq margin min_i y_i f(θ/‖θ‖_q, x_i) for q = 1, 2, 3 (higher is better within each column); ± is std over 6 seeds

### Comparison
Mirror descent with hyperbolic entropy vs. gradient descent vs. mirror descent with smoothened homogeneous potential (p = 3), all on the same data, network and stopping criterion

### Falsification Criterion
Under the same setup, the diagonal pattern fails: some optimizer other than hyperbolic entropy has the largest L1 margin, or other than p=3 has the largest L3 margin, beyond seed std. The L1 and L3 orderings are the core test. The L2 gap (GD 2.94e-4 vs. p=3 2.91e-4, about 4 std of p=3) is small and a reversal there is weaker evidence.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x188 at 0x1CBD1F22D20>

### Image Kind
table

### Caption
Table 2: Reported max margin values for the student teacher setup with time rescaling over 6 seeds.

### Arxiv Url
https://arxiv.org/abs/2605.19458

### Openreview Url
https://openreview.net/forum?id=qIshuUKij9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19458

###  Split
train

---

## Paper 498
### Arxiv Id
2605.19532

### Title
Boosting Text-to-Image Diffusion Models via Core Token Attention-Based Seed Selection

### Authors
['Yunzhe Zhang', 'Hongfu Liu', 'Pengyu Hong']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Text-to-image diffusion models are sensitive to the random seed that fixes the initial noise: for the same prompt, some seeds give images with missing or merged subjects, wrong counts or poor prompt alignment, while others give good images. Prior fixes either optimize the initial latent per prompt (Attend-and-Excite, InitNO, Noise Diffusion), which costs extra gradient steps, or pick 'golden' seeds from a validation set. This paper asks whether bad seeds can be detected cheaply from the early part of the denoising run itself, so that only promising seeds are carried to completion.

### Method
ABSS (Attention-Based Seed Selection) is training-free. For a prompt, core tokens (the head nouns for the main subjects, extracted with an LLM, e.g. 'kitten' in 'A playful kitten chasing a colorful butterfly...') are identified and mapped to text-encoder token indices. For each of N=10 candidate seeds, the sampler runs only the first 10 of 50 denoising steps. For SD 1.x, cross-attention maps from all down/mid/up UNet layers and heads at 16x16 resolution are averaged into one map over (h, w, token), sharpened with a temperature softmax over tokens (beta=100), and the slices for the core tokens (BOS/EOS indices are also included in the index set B) are Gaussian-smoothed spatially, spatially averaged and averaged over core tokens. This gives a scalar score per seed.

Seeds are ranked by this score, the top k=3 are denoised for the remaining 40 steps, and the rest are discarded. Metrics (HPS v2.1, ImageReward, PickScore, CLIP score) are averaged over the 3 kept images per prompt. Baselines use the same resolution (512x512 for SD 1.4), CFG 7.5 and 50 steps: RANDOM (3 random seeds), Noise Selection (NS; top 3 of 10 by DDIM inversion stability), GOLDEN (seeds ranked by mean HPS on a held-out validation prompt split), Attend-and-Excite (AE) and InitNO (per-prompt latent optimization), each producing 3 images per prompt.

### Claim
On the InitNO prompt set with Stable Diffusion 1.4 (10-seed pool, keep top 3), ABSS has the best mean score of all six methods on all four metrics: HPS 0.2782 vs. 0.2753 (best baseline, GOLDEN), ImageReward 0.1972 vs. 0.1277 (AE) and 0.0612 (RANDOM), PickScore 21.8881 vs. 21.8573 (GOLDEN), CLIP 0.2761 vs. 0.2754 (NS).

### Claim Source
Table 1, page 6 (SD 1.4 rows, InitNO columns)

### Metric
HPS v2.1, ImageReward, PickScore, CLIP text-image similarity, all higher is better, averaged over 3 generated images per prompt and over prompts. No ± or seed std is reported in Table 1. Figure 8 (page 18) gives the paper's paired t-test p-values across prompts; for SD 1.4 InitNO, ABSS vs. RANDOM: HPS <0.001, IR 0.0033, PickScore 0.0026, CLIP 0.0077; ABSS vs. GOLDEN: HPS 0.0100, IR 0.0201, PickScore 0.0872, CLIP 0.0034. No tests are reported against AE or InitNO.

### Comparison
ABSS (73 NFE per image) vs. RANDOM (50), NS (333), GOLDEN (209), Attend-and-Excite (75) and InitNO (100) on SD 1.4, matched resolution, CFG scale and 50-step budget, 3 images per prompt

### Falsification Criterion
Re-running SD 1.4 on the InitNO prompts with 3 images per prompt, ABSS's ImageReward gain over RANDOM (+0.136) or over the best baseline (AE, +0.07) disappears or reverses, or a paired test across prompts shows no significant ABSS vs. RANDOM difference on ImageReward and HPS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1366x797 at 0x1CBD1F22ED0>

### Image Kind
table

### Caption
Table 1: Mean performance on three datasets evaluated by HPS V2, ImageReward (IR), PickScore, and CLIP. Results are averaged over three generated images per prompt under each method's corresponding evaluation setting. For each metric, the best result is highlighted in bold. In the NFE column, * denotes additional module training, and † denotes extra evaluation or gradient-based latent optimization overhead.

### Arxiv Url
https://arxiv.org/abs/2605.19532

### Openreview Url
https://openreview.net/forum?id=TK7VVYFzeK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19532

###  Split
train

---

## Paper 499
### Arxiv Id
2605.19557

### Title
Density-Ratio Losses for Post-Hoc Learning to Defer

### Authors
['Alexander Soen', 'Ragnar Thobaben', 'Joakim Jaldén', 'Richard Nock']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In learning to defer (L2D), a classifier can pass an input to an expert (a human or a larger model) when it is likely to be wrong, trading accuracy against the rate of deferral. In the post-hoc setting, both the base model h and the expert h(e) are fixed and only a deferral rule is learned, which matters when retraining large pretrained models is too expensive. Simple confidence thresholds can fail when the expert is a specialist or the data is corrupted, and methods that regress pointwise 'expert beats model' targets can overfit. A deferral scorer is also more useful if one model can be thresholded at any deferral rate without retraining.

### Method
The authors define deferral by thresholding the density ratio between the 'ideal distributions' of the model and the expert, which are KL-regularized reweightings of the data under which each one has low loss. Through the reduction from density-ratio estimation to class-probability estimation, this becomes the joint DR CPE loss: E_(x,y)~P[ exp(-l(x,y,h(x))/gamma) * lambda_+1(s(x)) + exp(-l(x,y,h(e)(x))/gamma) * lambda_-1(s(x)) ]. Here s is a small MLP that takes features built from h's predicted probabilities, lambda is the squared loss, and gamma = gamma(e) = 0.5. The task loss l is either generalized cross-entropy (GCE) or 'Prob01' (L2 distance between the one-hot label and the predicted probabilities). Deferral is decided by thresholding s, and sweeping the threshold gives an accuracy-deferral curve.

Setup (model-cascade style, following Jitkrittum et al. 2023): data is split into training data for h and h(e), a clean held-out set for training the deferral model, and a clean test set. In the specialist settings, h is trained on the full clean training data, while h(e) keeps all examples of the specialist classes and only 20% of examples from the other classes. PathMNIST Specialist uses ResNet-8 for h and ResNet-14 for h(e); DermaMNIST Specialist uses ResNet-8 for both. Baselines: Conf (threshold on h's max probability), TwoStage-Exp (Mao et al. 2023, c = 0.05), Estimate-Diff01 (regress 1[f(x)=y] - 1[f(e)(x)=y]), and Estimate-MaxProb (regress the expert's max probability and compare it to h's). All learned deferral models use Adam (lr 7e-4, weight decay 1e-3) for 32 epochs. The metric is test accuracy of the combined system at a fixed deferral rate.

### Claim
At a 50% deferral rate, DRCPE (GCE) reaches 86.96 ± 0.14% accuracy on PathMNIST Specialist and 76.10 ± 0.08% on DermaMNIST Specialist. Every baseline is clearly worse in at least one of the two settings: Estimate-Diff01 gets 84.58 ± 0.10% on PathMNIST, Conf gets 73.32% and TwoStage-Exp 73.50 ± 0.11% on DermaMNIST (both below the random-routing value of 74.16%), and Estimate-MaxProb gets 75.54 ± 0.07% on DermaMNIST.

### Claim Source
Table 1, page 50 (appendix K; tabulates Figure 2, page 11)

### Metric
Accuracy (%) of the model+expert system at a fixed deferral rate, higher is better. ± is the std over 11 runs. Conf has ± 0.00 because it has no trained deferral model.

### Comparison
DRCPE (GCE) and DRCPE (Prob01) vs. Conf, TwoStage-Exp, Estimate-Diff01 and Estimate-MaxProb, with the same fixed h and h(e) and the same deferral-training data. Random routing (linear interpolation between base and expert accuracy) is a reference.

### Falsification Criterion
With the same specialist setups, either (a) Estimate-Diff01 matches DRCPE (GCE) on PathMNIST Specialist at 25-50% deferral (gap under ~0.5 points), or (b) Conf and TwoStage-Exp come within ~0.5 points of DRCPE (GCE) on DermaMNIST Specialist at 50% deferral, or (c) DRCPE (GCE) itself falls more than ~1 point below the best baseline in either setting at 25% or 50% deferral.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x1716 at 0x1CBD1F22F30>

### Image Kind
table

### Caption
Table 1: Tabulated deferral accuracy results of Fig. 2. Bolded entries are the best performing approaches if they lie outside of the 1 standard deviation ranges of all other approaches (of different types). Red entries are approaches which are closer to random than the best performing approach.

### Arxiv Url
https://arxiv.org/abs/2605.19557

### Openreview Url
https://openreview.net/forum?id=E25jB11LFP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19557

###  Split
train

---

## Paper 500
### Arxiv Id
2605.19767

### Title
AR1-ZO: Topology-Aware Rank-1 Zeroth-Order Queries for High-Rank LoRA Fine-Tuning

### Authors
['Ziye Chen', 'Hongbin Lin', 'Chenyu Zhang', 'Xiangda Yan', 'Yongjie Yang', 'Yao SHU']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Zeroth-order (ZO) fine-tuning, as in MeZO, estimates gradients from the loss difference between two forward passes at perturbed weights, so it needs no backpropagation activation memory. Combining it with LoRA adapters creates a rank problem. Perturbing all LoRA factors at once makes the perturbation dimension, and with it the estimator variance, grow with the rank r. If instead only one rank-1 component is perturbed per step, the canonical LoRA scale alpha/r shrinks that component's effect on the loss, so the finite-difference signal can fall below the evaluation noise at high rank. The paper asks how to make high-rank LoRA usable under a two-forward-pass ZO budget.

### Method
LoRA writes the weight update as (gamma/r) * sum_k b_k a_k^T, a sum of r rank-1 'atoms' (b_k is column k of B, a_k is row k of A). At each step AR1-ZO picks one atom index k(t) = 1 + (t mod r), cycling through all atoms, and uses the same index for every adapted matrix. It samples Gaussian directions z_b ~ N(0, I_dout) and z_a ~ N(0, I_din) for that atom only and evaluates the loss at theta +/- mu*z on the same mini-batch (two forward passes). It forms the two-point estimate ((l+ - l-)/(2 mu)) z and updates only b_k and a_k. All other atoms stay frozen.

The key change is the scale. AR1-ZO sets gamma = alpha * r, so the queried atom enters the output with coefficient alpha, independent of rank, instead of the canonical alpha/r. The paper uses alpha = 16. The direct ablation, ZO-Alt-naive, uses the same alternating rank-1 topology with the canonical gamma = alpha. MeZO-LoRA perturbs all LoRA factors jointly. All ZO methods use rank 64 and two forward passes per step. Appendix B gives hyperparameters only for the Qwen3-1.7B SQuAD ablations in Fig. 7 (batch size 16, mu = 1e-3, seed 42, 2x10^4 ZO steps). The paper does not separately state the Table 1 run settings, though its loss curves (Figs. 2 and 5) also span 2x10^4 iterations.

### Claim
Fine-tuning Qwen3-1.7B with rank-64 LoRA on SQuAD under a matched two-forward-pass ZO budget, AR1-ZO (gamma = alpha*r) reaches 76.7 F1, versus 62.0 for MeZO-LoRA and 17.3 for the same alternating rank-1 scheme with canonical scaling (ZO-Alt-naive).

### Claim Source
Table 1 (Qwen3-1.7B block), page 9; the scaling ablation in Figure 7a (Appendix B.2, page 14) gives the same picture: F1 0.770 for gamma = alpha*r vs. 0.170 (alpha/r) and 0.167 (alpha/sqrt(r))

### Metric
SQuAD F1 (higher is better). Single run; the paper reports no error bars or seed spread.

### Comparison
AR1-ZO (r=64) vs. MeZO-LoRA (r=64) and ZO-Alt-naive (r=64) on Qwen3-1.7B, all using two forward evaluations per step

### Falsification Criterion
With the same model, rank, step budget and two-forward-pass budget, AR1-ZO's SQuAD F1 does not exceed MeZO-LoRA's by a clear margin (e.g., by less than ~5 F1, or by less than the seed-to-seed spread found when rerunning). Or ZO-Alt-naive does not collapse far below AR1-ZO.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x611 at 0x1CBD1F23110>

### Image Kind
table

### Caption
Table 1: Main downstream results. Accuracy (%) for classification and F1 for SQuAD/DROP; differences are relative to MeZO-LoRA.

### Arxiv Url
https://arxiv.org/abs/2605.19767

### Openreview Url
https://openreview.net/forum?id=7eOsaBX3qO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19767

###  Split
train

---
