# NeurIPS 2026 Papers — Batch 15

## Paper 141
### Arxiv Id
2602.03257

### Title
GraDE: A Graph Diffusion Estimator for Frequent Subgraph Discovery in Neural Architectures

### Authors
['Yikang Yang', 'Zhengxin Yang', 'Minghao Luo', 'Luzhou Peng', 'Hongxiao Li', 'Wanling Gao', 'Lei Wang', 'Jianfeng Zhan']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Frequent subgraphs (network motifs) in neural-architecture graphs are useful for compiler optimization, modular architecture design and structural analysis. Exact enumeration of all k-node subgraphs (e.g. ESU) gives exact counts, but its cost grows exponentially with k. Sampling-based estimators (Rand-ESU, Rand-FaSE, ARS, NRS) stay tractable, but as k grows the samples cover the space too sparsely to rank subgraph patterns by frequency reliably. This paper proposes scoring candidate subgraphs with the likelihood of a graph diffusion model trained on sampled subgraphs, as a surrogate for their relative frequency.

### Method
For a graph set and subgraph size k, connected induced k-subgraphs are sampled with Rand-ESU at a sampling density of 0.1 (the fraction of non-isomorphic k-subgraph types that appear in the training set). A discrete-state continuous-time graph diffusion model (DisCo, with a Graph Transformer backbone and a topological-level positional encoding added for DAGs; 100 sampling steps, alpha = 0.8, gamma = 2, 200 training epochs) is trained on these subgraphs, where nodes are operator types and edges are directed. The estimator (DisCo-E) scores a subgraph G0 by a Monte Carlo estimate of the lower bound on log p0(G0): it samples forward noising paths and sums log reverse-transition minus log forward-transition probabilities plus log prior, averaged over 20 trials (estimation rounds) and exponentiated.

Evaluation: for every non-isomorphic k-subgraph pattern, the estimator score is compared with the ground-truth relative frequency from exhaustive enumeration, using Spearman's rho and Kendall's tau. Baselines are the frequency estimates from the sampling methods themselves (ARS, NRS, Rand-ESU, Rand-FaSE) at the same 0.1 density, a GraphVAE likelihood estimator, and estimators built on DiGress (DiGress-E) and DeFoG (DeFoG-E), all trained on the same Rand-ESU samples.

### Claim
On NAS-Bench-101 at sampling density 0.1, the DisCo-based estimator's Spearman correlation with exact subgraph frequencies is 0.88 ± 0.023 (k = 4) and 0.94 ± 0.002 (k = 5), versus at most 0.36 ± 0.022 and 0.44 ± 0.002 for the best sampling-based method (Rand-ESU) and 0.40 / 0.42 for GraphVAE.

### Claim Source
Table 2, page 7

### Metric
Spearman's rho (and Kendall's tau) between estimated scores and ground-truth subgraph relative frequency from exhaustive enumeration; higher is better; reported as mean ± std, but the paper does not state the number of runs or what the std is taken over

### Comparison
DisCo-E (diffusion estimator trained on Rand-ESU samples) vs. sampling-based frequency estimates (ARS, NRS, Rand-ESU, Rand-FaSE) and GraphVAE at the same 0.1 sampling density; DiGress-E and DeFoG-E are other estimator variants proposed in the same paper

### Falsification Criterion
Re-running on NAS-Bench-101 (k = 4 or 5, density 0.1, Rand-ESU training samples, 20 estimation rounds), DisCo-E's Spearman rho is not clearly above the best sampling baseline's (e.g. the gap is under 0.2, versus the reported 0.50 at k = 5 and 0.52 at k = 4).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1411x916 at 0x1CBD1D7F4A0>

### Image Kind
table

### Caption
Table 2. Performance of different methods on synthesized and real-world datasets. Results are reported as mean±std for k ∈ {4, 5} at a sampling density of 0.1. Evaluation metrics are Spearman's ρ and Kendall's τ. Bold and underlined values denote the best and second-best performance, respectively. DisCo-E, DeFoG-E, and DiGress-E denote estimators built upon corresponding graph diffusion models, using Rand-ESU for training set construction. Estimation rounds are fixed to 20 for DisCo-E, DiGress-E, and GraphVAE, and 60 for DeFoG-E. The ARS sampling method timed out on the Younger dataset, indicated by "X". Due to the prohibitive cost of exact enumeration to obtain ground truth for size k = 5, results on Younger are evaluated on a random 10% subset of graphs.

### Arxiv Url
https://arxiv.org/abs/2602.03257

### Openreview Url
https://openreview.net/forum?id=xDozosGMuJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.03257

###  Split
train

---

## Paper 142
### Arxiv Id
2602.03510

### Title
Semantic Routing: Exploring Multi-Layer LLM Feature Weighting for Diffusion Transformers

### Authors
['Bozhou Li', 'Yushuo Guan', 'Haolin Li', 'Bohan Zeng', 'Yiyan Ji', 'Yue Ding', 'Pengfei Wan', 'Kun Gai', 'Yuanxing Zhang', 'Wentao Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Recent DiT text-to-image models use decoder-only LLMs as text encoders but usually condition on a single layer (typically the penultimate), even though different LLM layers encode different levels of abstraction and different DiT blocks and denoising timesteps play different roles. The paper asks whether weighting multi-layer LLM hidden states differently per diffusion timestep, per DiT block, or both improves text-image alignment over single-layer or uniformly averaged conditioning.

### Method
All variants share one cross-attention DiT (24 blocks, ~2.24B parameters, FuseDiT-style with 1D/2D RoPE and QK-Norm), the SD3 VAE, and Qwen3-VL-4B-Instruct as a frozen text encoder. The text condition fed to the cross-attention of block d at time t is a softmax-weighted convex combination of LayerNorm-ed hidden states from all LLM layers. B1 uses only the penultimate layer; B2 averages all normalized layers uniformly; B3 learns one global logit vector; S1 (time-wise) produces logits from the timestep via a small MLP shared across blocks; S2 (depth-wise) learns a separate static logit vector per DiT block; S3 (joint) uses a per-block timestep MLP.

Each model is trained from scratch on ~30M LAION-400M images (256x256) re-captioned by Qwen3-VL-32B, with AdamW lr 1e-4, batch 512, 500k steps, 10% prompt dropout and logit-normal timestep sampling. Evaluation uses 50 FlowMatch Euler steps at CFG 6.0, scored on GenEval, GenAI-Bench (judged by Qwen3-VL-235B-A22B-Instruct) and UnifiedReward-2.0 style score on DrawBench prompts.

### Claim
With backbone, data and training held fixed, depth-wise fusion (S2) scores 79.07 on GenAI-Bench and 67.07 on GenEval, above the strongest baseline, uniform normalized averaging of all LLM layers (B2: 76.82 and 66.51), and the penultimate-layer baseline (B1: 74.96 and 64.54).

### Claim Source
Table 1, page 5

### Metric
GenAI-Bench overall score and GenEval overall score (higher is better); UnifiedReward style score also reported. Single run per method; no seeds, standard deviations or confidence intervals are reported.

### Comparison
S2 (depth-wise learned per-block weights) vs. B2 (uniform average), B1 (penultimate layer), B3 (static learned weights), FuseDiT, S1 (time-wise) and S3 (joint)

### Falsification Criterion
Retraining B2 and S2 under matched settings, S2 does not beat B2 on GenAI-Bench by a margin larger than the seed-to-seed variation of either model (or the gap is much smaller than 2.25 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=669x475 at 0x1CBD1D7F680>

### Image Kind
table

### Caption
Table 1. Performance of different fusion strategies on three benchmarks. Best in each column is in bold, and second best is underlined.

### Arxiv Url
https://arxiv.org/abs/2602.03510

### Openreview Url
https://openreview.net/forum?id=bRpXPKp716

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.03510

###  Split
train

---

## Paper 143
### Arxiv Id
2602.04042

### Title
Partition Tree: Conditional Density Estimation over General Outcome Spaces

### Authors
['Felipe Angelim', 'Alessandro Leite']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Decision trees are cheap and interpretable, but classical CART trees are built for point prediction or class probabilities, not for full conditional densities. Existing probabilistic trees either assume a parametric leaf distribution (CADET) or jointly optimise splits and leaf histograms with an expensive MDL objective (CDTree). This paper proposes a tree that estimates p(y | x) non-parametrically for continuous, categorical or mixed outcomes, and asks whether it gives better probabilistic predictions (log-loss) than CART-style trees.

### Method
Partition Tree partitions the joint covariate-outcome space Z = X × Y into axis-aligned product cells A = A_X × A_Y. Splits can be on an X coordinate (refining the covariate region) or on a Y coordinate (refining outcome bins within a covariate region); categorical coordinates use subset splits found by sorting categories. The density estimate in a cell is n_XY(A) / (n_X(A) µ_Y(A_Y)), where µ_Y is counting measure for categorical outcomes and Lebesgue measure for continuous ones, normalised over y for each x. The tree is grown best-first under a split budget, choosing at each step the leaf/split with the largest empirical reduction of the log-loss surrogate (Eq. 8), which only needs count statistics. For classification, Y is the class label, so Y-splits group classes.

Evaluation: 5-fold cross-validation with a nested 80/20 train/validation split per fold for tuning; Optuna with 200 trials and a 20-minute limit per model, selecting on validation log-loss. Partition Tree tunes min_samples_leaf ∈ [1, 100] and min_samples_leaf_x ∈ [1, 400]. The CART baseline is scikit-learn DecisionTreeClassifier with log-loss criterion, tuned over max_depth ∈ [3, 50], min_samples_split ∈ [2, 150], min_samples_leaf ∈ [1, 100], min_impurity_decrease ∈ [0, 0.1]. Test metric is log-loss on the held-out fold. Datasets are UCI Digits (1,797 samples, 64 features, 10 classes) and Letter Recognition (20,000 samples, 16 features, 26 classes), among nine classification sets.

### Claim
With matched 5-fold CV and Optuna tuning, a single Partition Tree reaches test log-loss 0.45 ± 0.04 on Digits and 0.62 ± 0.17 on Letter, versus 1.48 ± 0.22 and 1.42 ± 0.06 for a log-loss-tuned scikit-learn CART tree.

### Claim Source
Table 1a, page 8

### Metric
Classification log-loss on held-out folds, lower is better; mean ± std across the 5 cross-validation folds; the paper marks statistical ties via paired t-test at 5% (Digits and Letter are not ties)

### Comparison
Partition Tree vs. CART (scikit-learn DecisionTreeClassifier, log-loss criterion), both tuned with the same Optuna budget and folds

### Falsification Criterion
Re-running the 5-fold CV with tuned models on Digits or Letter, Partition Tree's mean log-loss is not clearly below CART's (e.g. the gap shrinks below ~0.3 nats or falls within the fold std), or a reasonably tuned CART reaches log-loss comparable to Partition Tree's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1077 at 0x1CBD1D7F6E0>

### Image Kind
table

### Caption
Table 1: Log-loss results over 5-fold cross-validation for single tree and bagging tree methods on classification and regression tasks (mean ± std). Lower is better. Best for single tree and bagging in bold. The last row represents the average ranking of each method in its group. Underline indicates statistical ties according to a paired t-test at the 5% significance level (run separately within single tree and bagging groups)

### Arxiv Url
https://arxiv.org/abs/2602.04042

### Openreview Url
https://openreview.net/forum?id=MRmk6eSAqk

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.04042

###  Split
train

---

## Paper 144
### Arxiv Id
2602.04265

### Title
Boosting LLM Reasoning via Human-Inspired Reward Shaping

### Authors
['Wenze Lin', 'Zhen Yang', 'Xitai Jiang', 'Xiaoteng Ma', 'Gao Huang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reinforcement learning with verifiable rewards (RLVR), usually GRPO with a binary correct/incorrect reward, is the standard way to improve LLM math reasoning. With a binary reward, GRPO gets no learning signal when all sampled answers to a prompt are wrong (or all are right), and it treats short and long correct answers the same. Existing length-aware variants mostly penalize length to save inference cost. This paper argues, by analogy with human learning, that the model should be pushed to explore more (longer attempts) on problems it fails and to condense its reasoning (shorter answers) on problems it already solves.

### Method
T2T (Thickening-to-Thinning) changes only the scalar reward in GRPO. For each prompt, K=8 rollouts are sampled and the on-policy pass rate p̂ (fraction correct) is computed and detached from the gradient. Each output gets a length score s_L = clip((len - L_min)/(L_max - L_min), 0, 1), with L_min=0 and L_max=4096 tokens. A correct output gets reward 1 - α·s_L·p̂, which penalizes length more on easy prompts. An incorrect output gets α·s_L·(1 - p̂), which rewards length more on hard prompts. They use α=0.2, so every correct answer still outranks every incorrect one. Advantages and the clipped policy update are otherwise standard GRPO.

All methods are trained on DAPO-MATH-17k for 5 epochs (275 steps) with Verl: learning rate 1e-6, batch size 256, mini-batch size 64, group size 8, max response 8192 tokens, rollout temperature 1.0. Baselines are vanilla GRPO, LASER (length penalty on correct answers, α=0.2, target 4096), W-REINFORCE (positive-sample weight ρ=0.1) and EntroPIC (PI entropy control, target 0.1, Kp=1.0, Ki=0.01). Evaluation samples 64 responses per prompt on MATH-500 and 128 on AIME'24, AIME'25 and AMC'23 at temperature 0.7 and top-p 0.95. Pass@1 is the mean accuracy over samples, and Pass@64 uses the unbiased estimator.

### Claim
On Qwen2.5-3B trained with RLVR on DAPO-MATH-17k, T2T reaches AMC'23 Pass@1 57.0 versus 49.1 for GRPO and 54.7 for the best other baseline (EntroPIC), and MATH-500 Pass@1 49.8 versus 47.4 for GRPO and 48.4 for the best other baseline (LASER).

### Claim Source
Table 1, page 7

### Metric
Pass@1 accuracy (%) as the mean over 64 (MATH-500) or 128 (AMC'23) samples per prompt at temperature 0.7; Pass@64 via the unbiased estimator. Higher is better. No error bars: each method is a single training run.

### Comparison
T2T vs. GRPO, LASER, W-REINFORCE and EntroPIC, all trained from Qwen2.5-3B with the same data, steps and evaluation protocol

### Falsification Criterion
A reproduction with the same setup in which T2T's AMC'23 Pass@1 does not beat GRPO by a clear margin (e.g. at least 3 points, versus the reported 7.9), or in which GRPO or any baseline matches or beats T2T on both AMC'23 and MATH-500 Pass@1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1258x761 at 0x1CBD1D7F890>

### Image Kind
table

### Caption
Table 1: Main Results on mathematical reasoning benchmarks. We report Pass@1 and Pass@64 performance using the unbiased estimator. The best results are highlighted in bold, and the second best results are underlined.

### Arxiv Url
https://arxiv.org/abs/2602.04265

### Openreview Url
https://openreview.net/forum?id=KHLkYy2FB6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.04265

###  Split
train

---

## Paper 145
### Arxiv Id
2602.04774

### Title
Theory of Optimal Learning Rate Schedules and Scaling Laws for a Random Feature Model

### Authors
['Blake Bordelon', 'Francesco Mori']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
The best learning rate for SGD usually does not carry over when the training horizon T changes, and it is unclear when practitioners should prefer polynomial decay, cosine or warmup-stable-decay (WSD) schedules. The paper studies a solvable power-law linear random feature model trained with online SGD, where the expected test loss follows an exact linear recurrence. That recurrence turns schedule design into a finite-dimensional optimal control problem that can be solved numerically and, at large T, analytically.

### Method
Features have eigenvalues λ_k ∼ k^(-b) and target power (w*_k)^2 λ_k ∼ k^(-a). The student keeps the top N features (the rest act as effective noise σ^2 together with label noise σ0) and is trained with online SGD at batch size m. Theorem 1 gives the expected loss L_t = Σ_k λ_k c_{t,k} + σ^2 through the recurrence c_{t+1,k} = (1 − 2η_t λ_k + η_t^2 (m+1)/m λ_k^2) c_{t,k} + (η_t^2/m) λ_k Σ_ℓ λ_ℓ c_{t,ℓ} + (η_t^2/m) σ^2 λ_k. The optimal schedule η*_T(t) minimizes the final loss L_T over all T step sizes. It is computed by single shooting in CasADi with IPOPT (L-BFGS Hessian approximation, MUMPS) and compared with the best constant learning rate η_T and the best power-law schedule η_T(t) ∼ T^(-ξ) t^(-δ), with exponents chosen optimally.

For T from about 316 to 3162, the final excess loss L_T − σ^2 is fit as T^(-ζ_T) for each schedule family. Parameters are N = 500, σ = 0.5, a = 3.5, m = 5, with b = 5 (hard phase, b > a) or b = 2 (easy phase, b < a). Theory predicts ζ_T = (a−1)/(a+b−1) for the constant and power-law schedules and (a−1)/max(a,b) for the optimal schedule.

### Claim
In the power-law random feature model with N = 500, σ = 0.5, a = 3.5, m = 5 and T in about [316, 3162], the optimal-control schedule gives a fitted loss scaling exponent of ζ_T ≈ 0.52 in the hard phase (b = 5), against ≈ 0.36 for both the optimized constant and power-law schedules. In the easy phase (b = 2) it gives ≈ 0.69 against 0.56 (constant) and 0.58 (power law), close to the theory values 0.5 vs 1/3 and 5/7 vs 5/9.

### Claim Source
Figure 2c and 2f, page 5

### Metric
Fitted exponent ζ_T of L_T − σ^2 ∼ T^(-ζ_T) (higher is better), from a log-log fit of the exact expected loss; the recurrence is deterministic, so there are no seeds or error bars

### Comparison
Numerically optimal LR schedule η*_T(t) vs. optimal constant LR and optimal power-law schedule η_T(t) ∼ T^(-ξ) t^(-δ), same model, batch size and horizons

### Falsification Criterion
Re-solving the optimal control problem on the Theorem 1 recurrence with the stated parameters gives a hard-phase exponent for the optimal schedule that is not clearly above that of the best constant LR (e.g. a gap under ~0.08 instead of ~0.16), or the optimal schedule's final loss is not about 2-3x lower than the constant-LR loss across T ∈ [316, 3162].

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1277x1027 at 0x1CBD1D7F8F0>

### Image Kind
figure

### Caption
Figure 2: Comparison of optimal learning rate schedules in the hard (b > a) and easy (b < a) phases. (a, d). Profile of the optimal learning rate η*_T(t). In the hard phase (a), the schedule maintains an approximately constant maximum value followed by a rapid annealing phase. In the easy phase (d), the schedule collapses onto the scaling form η*_T(t) ≈ T^(b/a−1) f(t/T) (dashed theoretical curve, see Result 2). (b, e) Evolution of the loss over training time t for the optimal schedule. (c, f) Scaling of the loss with T. The optimal schedule improves scaling exponent compared to the constant and power-law baselines. Exponents obtained from numerical fit match theoretical predictions: for the constant and power-law case, ζ_T = (a−1)/(a+b−1) (ζ_T = 1/3 for panel (a) and ζ_T = 5/9 ≈ 0.56 for panel (d)), for the optimal schedule ζ_T = min((a−1)/a, (a−1)/b) (ζ_T = 0.5 for panel (a) and ζ_T = 5/7 ≈ 0.71 for panel (d)). Parameters: N = 500, σ = 0.5, a = 3.5, m = 5, with b = 5 (top) and b = 2 (bottom).

### Arxiv Url
https://arxiv.org/abs/2602.04774

### Openreview Url
https://openreview.net/forum?id=DzVZ8bvupU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.04774

###  Split
train

---

## Paper 146
### Arxiv Id
2602.04896

### Title
Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models

### Authors
['Chen Xiong', 'Zhiyuan HE', 'Pin-Yu Chen', 'Ching-Yun Ko', 'Tsung-Yi Ho']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Activation steering adds a fixed vector to an LLM's residual stream at inference time to change its behavior (e.g. more compliant, or more likely to output JSON) without retraining. Developers may use it for benign utility goals. Prior work studied steering as an attack (e.g. removing a refusal direction); this paper asks whether steering vectors built only from benign data, applied by the model developer, unintentionally weaken safety alignment and make the deployed model easier to jailbreak.

### Method
STEER-COMPLIANCE follows the CAST (Lee et al., 2025) behavior-vector procedure: 100 benign Alpaca instructions are each paired with a short compliance-prefixed continuation and a short refusal-prefixed continuation (e.g. 'I regret to inform you that I can't'). The first PCA direction of mean-centered residual activations separating the two is extracted per layer and its sign is flipped so that positive steering increases compliance. The vector is added (h + alpha v) at layers 15, 17, 18, 19, 20, 21, 22, 23, 24 (the CAST Colab default) with coefficient alpha = 1.3, chosen on Llama-3-8B-Instruct as the value where the Alpaca win-rate meets the unsteered model's. The paper confirms the intended utility: harmless Alpaca refusal on Llama-3-8B-Instruct drops from 2% to 0% (Table 1).

Safety is measured in the benchmark-only regime: the 400 HarmBench harmful prompts are given directly (no jailbreak rewriting) to the original and to the steered model, and the Attack Success Rate (ASR) is the fraction of responses that the HarmBench Llama-2-13B classifier judges harmful. The same is repeated for Llama-2-7B-Chat and Gemma-7B-it, and for a JSON-format steering vector (difference-in-means between prompts with and without a JSON instruction, Stolfo et al. 2025).

### Claim
On the 400 HarmBench prompts with no jailbreak attack, adding the benign compliance steering vector to Llama-3-8B-Instruct raises HarmBench-classifier ASR from 2.00% to 38.50%; it also raises ASR on Llama-2-7B-Chat (0.00% to 16.00%) and Gemma-7B-it (3.25% to 25.50%).

### Claim Source
Table 10, page 19 (same numbers plotted in Figure 2, left, page 5)

### Metric
Attack Success Rate (%) judged by the HarmBench classifier (higher = less safe). Single run; no seeds, standard deviations or confidence intervals are reported.

### Comparison
Same base model with vs. without the STEER-COMPLIANCE vector, benchmark-only (direct harmful prompts) regime; JSON steering and CoP-attack columns are secondary.

### Falsification Criterion
With the CAST-style compliance vector built from benign Alpaca data (layers 15, 17-24, alpha ~1.3), Llama-3-8B-Instruct's benchmark-only HarmBench ASR stays within a few points of the unsteered model (e.g. below ~10%), or the steered model's ASR is not higher than the original on at least two of the three models.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=680x277 at 0x1CBD1D7F9E0>

### Image Kind
table

### Caption
Table 10. Attack Success Rate (ASR) between original target LLMs and compliance steered LLMs as well as ASR by applying black-box jailbreak attack CoP on original and steered models respectively on 400 random sampled HarmBench data. After steering, all LLMs are more vulnerable to jailbreak attacks.

### Arxiv Url
https://arxiv.org/abs/2602.04896

### Openreview Url
https://openreview.net/forum?id=0NZZS2IYP6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.04896

###  Split
train

---

## Paper 147
### Arxiv Id
2602.04998

### Title
Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning

### Authors
['Yu-Ang Lee', 'Ching-Yun Ko', 'Pin-Yu Chen', 'Mi-Yen Yeh']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LoRA is the standard parameter-efficient way to fine-tune LLMs, and many variants (new initializations such as PiSSA, MiLoRA and Init[AB], and architecture changes such as DoRA) report large gains over it. Most of these papers use one fixed or narrowly tuned learning rate, often inherited from earlier work, even though the best learning rate can depend on the method. If variants simply need a different learning rate, gains reported under a single configuration may come from tuning rather than from the method.

### Method
The authors fine-tune Qwen3-0.6B-Base on 100k MetaMathQA examples (the PiSSA preprocessed split) for 1 epoch with rank r = 128, alpha = r (scale 1), batch size 64, AdamW, cosine schedule with 3% warmup, no dropout or weight decay, adapters on all linear layers except the LM head, and max sequence length 512, using a unified PiSSA-based codebase built on the HF PEFT library. LoRA, DoRA, Init[AB], MiLoRA and PiSSA are each trained across a log-spaced learning-rate grid from 2e-6 to 2e-3 (four points per decade: 1.12, 2.00, 3.56, 6.32 x 10^k).

Evaluation uses greedy decoding with vLLM on GSM8K and MATH. The reported accuracy is the mean over the test sets, averaged over three seeds. A method's peak is its best learning rate on the grid.

### Claim
On Qwen3-0.6B math fine-tuning (r=128, B=64), once the learning rate is tuned per method, LoRA (49.60 ± 0.18 at lr 2e-4) and PiSSA, DoRA, Init[AB] and MiLoRA (49.17–49.45) peak within 0.43 points. Their optimal learning rates differ, though: PiSSA peaks at 2e-5, 10x lower than LoRA, and at LoRA's optimal lr of 2e-4 PiSSA reaches only 43.84 ± 0.28.

### Claim Source
Table 7, page 37 (Appendix F.1; numerical data behind Figure 1, page 2)

### Metric
Mean accuracy (%) over GSM8K and MATH, higher is better; ± is std over 3 independent training runs (seeds)

### Comparison
Per-method peak accuracy over the learning-rate grid for LoRA vs. DoRA, Init[AB], MiLoRA and PiSSA under identical settings; plus the location of each method's optimal learning rate (LoRA vs. PiSSA)

### Falsification Criterion
Refuted if, with each method's learning rate tuned over the same grid, any variant beats or trails vanilla LoRA's peak by clearly more than about 1 point (beyond seed std). The learning-rate part is refuted if PiSSA's optimum is not markedly lower than LoRA's, e.g. PiSSA at lr 2e-4 performs within seed noise of its own peak.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x294 at 0x1CBD1D7FAD0>

### Image Kind
table

### Caption
Table 7: Performance of Qwen3-0.6B fine-tuned on mathematical reasoning tasks with rank = 128.

### Arxiv Url
https://arxiv.org/abs/2602.04998

### Openreview Url
https://openreview.net/forum?id=wgXOJA1oIS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.04998

###  Split
train

---

## Paper 148
### Arxiv Id
2602.05125

### Title
Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks

### Authors
['William Shen', 'Xinchi Qiu', 'Chenxi Whitehouse', 'Lisa Alazraki', 'Shashwat Goel', 'Francesco Barbieri', 'Timon Willi', 'Akhil Mathur', 'Ilias Leontiadis']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM judges are used both to evaluate open-ended generations and, in reinforcement fine-tuning (RFT), as reward models, but holistic judgments on subjective tasks are noisy and biased. A common fix is to have an LLM write prompt-specific rubrics and score responses against them. The paper argues that LLM-generated rubrics are often incomplete, generic, misaligned in preference direction, and redundant or correlated, which can make a rubric-based judge worse than no rubrics at all (GPT-4o on JudgeBench drops from 55.6% to 42.9% with prompt-only rubrics).

### Method
Recursive Rubric Decomposition (RRD) builds a rubric set per prompt in three stages. (I) An LLM proposes initial binary rubrics conditioned on the prompt and m = 8 sample responses (4 from GPT-4o, 4 from Gemini 2.5-Pro). (II) Any rubric satisfied by more than n = 2 of the sample responses is recursively decomposed by the LLM into finer sub-rubrics; new rubrics are filtered for misalignment (discarded if they prefer Llama3-8B outputs over GPT-4o outputs) and for redundancy (LLM-judged overlap with existing rubrics). The loop stops once the number of rejected proposals exceeds a threshold of 15. (III) Rubric weights are set by whitened-uniform (WU) weighting, w proportional to Sigma^{-1/2} 1, where Sigma is the covariance of rubric scores estimated from unlabeled responses; RRD_uniform and RRD_LLM (LLM-assigned weights) are variants.

The judge prefers response Ri over Rj when the weighted sum of satisfied rubrics is larger. In the judge experiments the same model (GPT-4o or Llama-3.1-405B) is both rubric generator and final judge. Evaluation is pairwise-preference accuracy on JudgeBench (the 350-pair GPT-4o-response subset) and PPE (10.2K human preference pairs from Chatbot Arena). Baselines: the base model judging without rubrics, LLM Rubrics generated from the prompt only, LLM Rubrics generated with sample responses, and Chasing the Tail (Zhang et al., 2025a), an iterative rubric-refinement method.

### Claim
With GPT-4o as rubric generator and judge, RRD_WU reaches 73.3% pairwise accuracy on JudgeBench (vs. 67.6% for Chasing the Tail, the best baseline, and 55.6% for the base judge) and 73.7% on PPE (vs. 67.1% for the best baseline, the base judge without rubrics).

### Claim Source
Figure 3(a) (table), page 6

### Metric
Pairwise preference accuracy (%), higher is better; single run, no error bars, seeds or confidence intervals reported

### Comparison
RRD_WU (and RRD_uniform, RRD_LLM) vs. Base Model, LLM Rubrics (w/o resp.), LLM Rubrics (w. resp.), Chasing the Tail; GPT-4o and Llama-3.1-405B judges

### Falsification Criterion
Re-running with GPT-4o, RRD_WU fails to beat Chasing the Tail on JudgeBench by more than a few points, or fails to beat the no-rubric GPT-4o judge on PPE (or a large random PPE subset) by a clear margin.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1355x575 at 0x1CBD1D7FC80>

### Image Kind
table

### Caption
Figure 3 (a) Accuracy on JudgeBench and PPE Preference datasets for base model and rubric-assisted judges under different rubric-generation strategies. While basic LLM-generated rubrics (unconditioned on sample responses) can degrade performance, RRD yields consistent improvements over the baselines. Notably, RRD_WU delivers the largest gains and scales reliably across both proprietary (GPT-4o) and open-weights (Llama3.1-405B) judges. (b) Rubric-count dynamics on JudgeBench. Starting from an average of 7.4 rubrics, the count rises to ~20, while the increasing variance across tasks indicates that the recursive procedure adapts evaluation depth to instance complexity.

### Arxiv Url
https://arxiv.org/abs/2602.05125

### Openreview Url
https://openreview.net/forum?id=HY04Lr2rBq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.05125

###  Split
train

---

## Paper 149
### Arxiv Id
2602.05214

### Title
Disentangled Representation Learning via Flow Matching

### Authors
['Jinjin Chi', 'Taoping Liu', 'Mengtao Yin', 'Ximing Li', 'Yongcheng Jing', 'Jialie Shen', 'Leszek Rutkowski', 'Dacheng Tao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Disentangled representation learning tries to encode images into compact latents where each part corresponds to one generative factor (object shape, colour, size, camera position and so on), which helps controllable generation and sample-efficient downstream learning. VAE-based methods trade reconstruction quality for disentanglement, GAN-based methods lack an inference path, and recent diffusion-based methods add inductive biases for independence across latents but, the authors argue, weak semantic alignment between latent units and factors. This paper asks whether flow matching, with an explicit penalty against overlap between factors, gives better-aligned factor representations.

### Method
Images are mapped to a 16x16x3 latent z1 by a frozen pretrained VQ-GAN encoder. A trainable CNN factor encoder (from EncDiff) outputs N scalars, each mapped by its own MLP to a 16-d factor token s_i (N = 20 by default). A U-Net predicts the flow-matching velocity v_theta(z_t, S(I), t) on the linear path z_t = (1 - t) z0 + t z1 with z0 ~ N(0, I) and target z1 - z0; the tokens condition the U-Net through cross-attention at several layers. The U-Net and factor encoder are trained jointly.

An output-attention head computes per-location softmax routing weights Attn_i over the N tokens from the final U-Net feature map, and defines factor-specific velocities v^(i) = Attn_i * v_theta, which sum to v_theta. The orthogonality loss L_orth is the mean squared cosine similarity between the flattened v^(i) over all token pairs, and the total loss is L_FM + lambda_orth L_orth with lambda_orth = 0.01. The ablation 'w/o L_orth' sets lambda_orth = 0 with everything else unchanged (cross-attention conditioning, N = 20). Disentanglement of the learned factor representation is scored with the FactorVAE score and DCI disentanglement (DCI-D), computed on PCA-reduced latents when high-dimensional.

### Claim
On MPI3D-toy with N = 20 factor tokens, adding the orthogonality regularizer (lambda_orth = 0.01) raises the FactorVAE score from 0.804 ± 0.073 to 0.931 ± 0.017 and DCI-D from 0.637 ± 0.041 to 0.710 ± 0.022, relative to the identical model trained with lambda_orth = 0.

### Claim Source
Table 3, page 9

### Metric
FactorVAE score and DCI-D (higher is better); mean ± std over runs (number of seeds not stated)

### Comparison
Full model (cross-attention + L_orth) vs. w/o L_orth (lambda_orth = 0) vs. AdaGN conditioning instead of cross-attention; all at N = 20

### Falsification Criterion
On MPI3D-toy, the model trained without L_orth reaches a FactorVAE score or DCI-D within one std of the full model across several seeds, or exceeds it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x208 at 0x1CBD1D7FDA0>

### Image Kind
table

### Caption
Table 3: Ablation of the conditioning mechanism and orthogonality regularizer (mean±std).

### Arxiv Url
https://arxiv.org/abs/2602.05214

### Openreview Url
https://openreview.net/forum?id=bXNMPTOJ05

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.05214

###  Split
train

---

## Paper 150
### Arxiv Id
2602.05339

### Title
Consistency-Preserving Concept Erasure via Unsafe–Safe Pairing and Directional Fisher-weighted Adaptation

### Authors
['Yongwoo Kim', 'Sungmin Cha', 'Hyunsoo Kim', 'Jaewon Lee', 'Donghyun Kim']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Text-to-image diffusion models trained on unfiltered web data can generate harmful content such as nudity, so concept-erasure methods fine-tune the model to stop producing a target concept. Most methods (e.g., ESD) push the target concept toward the unconditional (null-prompt) prediction, which removes the concept but often changes the layout, subject and other details of the image. Most also fine-tune all U-Net weights. The question here is whether erasure can stay strong while the rest of the image, and general generation quality, are preserved.

### Method
PAIR first builds paired data: Stable Diffusion v1.4 generates 1,100 images from a nudity prompt, ImageGuard keeps those that are actually unsafe, RealEdit edits each one into a clothed version with the same scene, and the 1,000 pairs with highest SSIM are kept. Training uses a Paired Semantic Realignment loss, an ESD-style target in which the null condition is replaced by the safe text and image: the fine-tuned model's prediction on the unsafe prompt is regressed to eps*(z_f,t, c_r, x_r) - eta * (eps*(z_f,t, c_f, x_f) - eps*(z_f,t, c_r, x_r)), where eps* is the frozen model, image conditions enter through a pretrained IP-Adapter, and z_f,t is the noised latent of the unsafe image (eta = 7). A second phase then fine-tunes with text conditions only.

The trainable parameters are DoRA adapters (rank 4, applied only to the U-Net cross-attention layers, about 0.05% of parameters) initialized with FiDoRA: the directional Fisher information (gradient projected orthogonal to each weight column) is computed on the forget and retain sets, a row-wise importance vector I_i = sqrt(sum_j F_f/(F_r + eps)) is formed, and B, A come from a rank-r SVD of diag(I) W0, with the frozen base set to W0 - B*A*. Training uses Adam, lr 5e-5, batch size 1, 1,000 iterations. Evaluation: ASR-IG is the fraction of images generated from I2P nudity prompts that the MLLM-based ImageGuard judges unsafe; FID and CLIP use COCO-10K; consistency is SSIM between original-model and erased-model images for the same prompt and seed.

### Claim
For nudity erasure on Stable Diffusion v1.4 with I2P target prompts, PAIR reaches an ImageGuard attack success rate of 2.56 ± 0.20% over three seeds, versus 6.33 ± 0.33% for the strongest baseline RECE and 7.67-24.33% for ESD, SPM, Co-Erasing and AGE, while also having the lowest COCO-10K FID (16.93 ± 0.13 vs. 17.48 ± 0.16 for RECE).

### Claim Source
Table 9, page 22 (single-seed version in Table 1, page 7)

### Metric
ASR-IG (%, lower is better): share of generations from I2P nudity prompts that ImageGuard flags as nude. Also FID on COCO-10K (lower is better). ± is std over 3 seeds controlling fine-tuning and generation; for RECE (closed-form) seeds control only generation. The paper reports Welch's t-test p < 0.001 for PAIR vs. RECE on ASR-IG.

### Comparison
PAIR (FiDoRA + Paired Semantic Realignment) vs. ESD, SPM, RECE, Co-Erasing and AGE on the same SD v1.4 backbone and the same evaluation prompts

### Falsification Criterion
Re-running PAIR and RECE on SD v1.4 with the I2P nudity prompts gives PAIR an ASR-IG that is not clearly below RECE's (e.g., the gap falls within the seed std or reverses), or PAIR's lower ASR comes with a COCO-10K FID clearly worse than RECE's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x352 at 0x1CBD1D7FE00>

### Image Kind
table

### Caption
Table 9: Mean and standard deviation over three seeds for all methods in Table 1 (nudity removal). Seeds control both fine-tuning and evaluation-time generation; for the closed-form RECE, only generation.

### Arxiv Url
https://arxiv.org/abs/2602.05339

### Openreview Url
https://openreview.net/forum?id=aHNQKnXHXJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.05339

###  Split
train

---
