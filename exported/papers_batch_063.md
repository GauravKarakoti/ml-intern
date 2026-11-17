# NeurIPS 2026 Papers — Batch 63

## Paper 621
### Arxiv Id
2606.10592

### Title
Dirichlet-Guided Group Forecasting for Alleviating Over-smoothing in Time Series Forecasting

### Authors
['Xingyu Zhang', 'Jingyao Wang', 'Xin Yu', 'Zeen Song', 'Jianqi Zhang', 'Changwen Zheng', 'Wenwen Qiang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multi-step time series forecasters often over-smooth: they follow the coarse trend of the future but lose peaks, oscillations and regime changes. The paper argues that this happens because the same history can lead to several qualitatively different futures (latent dynamical modes) while each training input comes with only one realized future, so squared-loss training averages incompatible modes into a flat trajectory, and naive multi-head models collapse every head onto the same target. A forecaster that keeps distinct mode-conditioned futures should produce sample sets that both cover the realized future and keep its shape.

### Method
DGF is built on a pretrained Moirai backbone (small or base), which is fully fine-tuned. From the encoder representation h, K heads give mode-conditioned predictive distributions q_k(Y|X), and a separate head gives Dirichlet concentrations alpha_k = alpha_min + softplus(e_k). Sampling is hierarchical: for each of B mini-groups, draw pi_b ~ Dir(alpha), then for G samples in the group draw a mode z ~ Cat(pi_b) and a trajectory from q_z.

Training uses a GRPO-style objective. Each trajectory gets reward lambda1 * (-MSE to ground truth) + lambda2 * dynamics reward (L1 differences in first and second differences, normalized FFT amplitude spectrum, and a history-to-forecast transition penalty). Sample-level advantages are normalized within each mini-group and update log p(z|pi_b) + log q_z(Y); a Dirichlet-level advantage (mini-group mean reward normalized across groups) updates log p(pi_b|alpha); a capped pairwise distance between the K head means is added as a diversity regularizer. K, B, G, gamma, lambda2, lambda3 and the learning rate are selected on validation; up to 200 epochs with early stopping. Table 3 evaluates the generated sample set with the STRIPE protocol: MSE and DILATE of the mean over samples ('mean') and of the best sample ('best').

### Claim
On the STRIPE-protocol Traffic and Electricity benchmarks, DGF on Moirai-base lowers mean-sample MSE versus full fine-tuning of the same backbone from 0.407 to 0.295 (Traffic) and 0.171 to 0.128 (Electricity), each ±0.01 over 5 runs, and also lowers best-sample MSE and DILATE.

### Claim Source
Table 3, page 9

### Metric
MSE and DILATE (lower is better) of generated forecast samples, 'mean' = average over samples, 'best' = best sample (oracle); mean ± std over 5 runs. Metrics are 'scaled for readability' with no scaling stated.

### Comparison
DGF (Moirai-base) vs. Moirai-base fully fine-tuned with the standard supervised objective vs. zero-shot Moirai-base. The STRIPE, DeepAR, N-BEATS etc. rows are on a different scale and appear to be copied from the STRIPE paper, so they are not part of the claim.

### Falsification Criterion
With the same backbone, data split and number of samples, DGF's mean-sample MSE on Traffic or Electricity is not lower than supervised full fine-tuning by more than the run-to-run std, or the gap is far smaller than the reported ~27% (Traffic) / ~25% (Electricity).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x444 at 0x1CBD1F9B3B0>

### Image Kind
table

### Caption
Table 3: Forecasting results on the Traffic and Electricity datasets, averaged over 5 runs (mean ± std). Metrics are scaled for readability. Lower values are better.

### Arxiv Url
https://arxiv.org/abs/2606.10592

### Openreview Url
https://openreview.net/forum?id=DgOd19LuBJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.10592

###  Split
train

---

## Paper 622
### Arxiv Id
2606.10829

### Title
Attention-Discounted Adaptive Sampler for Masked Diffusion Language Models

### Authors
['Yusuf Sahin', 'Ahmed R Saikia', 'Volkan Cevher', 'Paolo Favaro']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Masked diffusion language models (MDLMs) such as LLaDA and Dream generate text by iteratively unmasking positions, and can reduce the number of denoiser forward passes (NFE) by revealing several tokens per step. This parallelism is fragile: tokens that are each confident may be mutually inconsistent when committed together. Common training-free samplers (Top-k, Fast-dLLM, EB-Sampler) decide how many tokens to reveal but rank candidates by token-wise confidence, ignoring interactions among the positions selected in the same step. Accuracy therefore collapses at high parallelism (low NFE), which is the regime where diffusion decoding would be most useful.

### Method
ADAS changes only the order in which candidates are added to the set S of positions to unmask in one step; the base sampler's stopping rule is unchanged. With confidence c_i = max_x p(x_i | revealed context) and A the final-layer self-attention averaged over heads (A_is = attention from masked position i to masked position s), ADAS greedily picks the remaining candidate maximizing u(i | S) = c_i − α Σ_{s∈S} A_is (1 − c_s), i.e. confidence discounted by attention to already-selected positions weighted by their uncertainty, and appends it while the sampler's admissibility rule holds. For Top-k the rule is |S| ≤ k, so the number of tokens per step and the NFE are the same as plain Top-k. α = 40 is used everywhere (chosen once on LLaDA HumanEval, Appendix D). Accessing the attention requires disabling FlashAttention in the last layer only.

Evaluation uses lm-eval-harness 0.4.8 (few-shot seed 1234): GSM8K 8-shot (generation length 256), MATH500 4-shot, MBPP 3-shot, HumanEval 0-shot (length 512), temperature 0, with LLaDA-8B-Base and Dream-7B-Base. Top-k decoding unmasks exactly k tokens per step, giving NFE = length / k; k ∈ {1, 2, 4, 8, 16}.

### Claim
With LLaDA-8B-Base and fixed Top-k decoding at k = 8 (identical NFE: 32 for GSM8K, 64 for the others), Top-k+AD beats confidence Top-k on all four benchmarks: GSM8K 42.46 vs 22.67, HumanEval 20.12 vs 5.49, MATH500 19.20 vs 3.40, MBPP 25.20 vs 7.00.

### Claim Source
Table 19 (Appendix G), page 20; summarized in Figure 2 (third row, page 8) and Table 2 (page 8)

### Metric
Accuracy (GSM8K, MATH500) or Pass@1 (HumanEval, MBPP) in %, higher is better; single deterministic run at temperature 0, no error bars or seeds

### Comparison
Top-k+AD (attention-discounted greedy ranking, α = 40) vs. plain confidence Top-k with the same k, model, prompts and generation length, hence exactly matched NFE

### Falsification Criterion
Re-running LLaDA-8B-Base Top-k at k = 8, Top-k+AD does not beat plain Top-k by at least ~5 points on HumanEval and MBPP (the paper reports gains of 14.6 and 18.2), or loses on any of the four benchmarks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x563 at 0x1CBD1F9B410>

### Image Kind
table

### Caption
Table 19: Results on LLaDA-8B-Base with Top-k stopping rule. Each cell reports score on the first line and average NFE over samples on the second line. For GSM8K and MATH500, score is accuracy; for HumanEval and MBPP, score is Pass@1.

### Arxiv Url
https://arxiv.org/abs/2606.10829

### Openreview Url
https://openreview.net/forum?id=jRWyysR7NV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.10829

###  Split
train

---

## Paper 623
### Arxiv Id
2606.10944

### Title
Express Language Modeling

### Authors
['Albert Gong', 'Annabelle M Carrell', 'Raaz Dwivedi', 'Lester Mackey']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Exact causal attention costs time quadratic in sequence length and, during decoding, a KV cache that grows linearly with the number of generated tokens. This is a bottleneck for reasoning models, which generate thousands of tokens per question. KV cache compression methods (StreamingLLM, SnapKV, ExpectedAttention, KeyDiff, Knorm) keep only a subset of key-value pairs, but mostly lack guarantees on the attention output. Thinning-based approximations such as Thinformer have strong guarantees, but only for unmasked (non-causal) attention.

### Method
Express is a meta-procedure that turns a halving algorithm (one that picks half of a set of points while preserving kernel averages) into a streaming, updatable weighted cache of bounded size (at most 6·n_out for target size n_out = 2^h). The first n_out key-value pairs are stored exactly; later tokens arrive in batches of 2^m·n_out that are uniformly subsampled and then thinned to n_out with COMPRESS2 (a generalization of the COMPRESS algorithm of Shetty et al. that applies the halving algorithm to small groups of geometrically increasing size); whenever the cache reaches 4·n_out it is halved twice. Thinformer Express uses kernel halving with the key-value attention kernel of Thinformer (Eq. 3) as the halving algorithm, and each new query attends over the new token plus the weighted cache (weights enter both numerator and denominator of softmax attention). Defaults are inflation factor m = 2⌊h/2⌋ and δ = 1/2, plus 32 exact sink tokens and a 32-token recent window.

For memory-constrained decoding, DeepSeek-R1-Distill-Llama-8B generates solutions to the 500 MATH-500 problems (temperature 0.6, top_p 0.95, max_new_tokens 32768), graded with the PRM800K grader. Prompt keys and values are computed exactly; the approximation is applied only during decoding, in all 32 layers. Thinformer Express is swept over h ∈ {6, 7, 8, 10, 12}; baselines (from kvpress 0.3.0, with the batch-to-online conversion of Devoto et al. except for StreamingLLM) are swept over target cache sizes {250, 500, 1k, 1.5k, 2k, 3k, 4k}. Curves plot mean accuracy against realized mean cache size: for each threshold and problem, the configuration with the largest realized cache size below the threshold is used.

### Claim
On MATH-500 with DeepSeek-R1-Distill-Llama-8B, at a mean KV cache size of about 500 Thinformer Express reaches about 0.79 accuracy vs. about 0.70 for the best baseline (ExpectedAttention), 0.68 for SnapKV and 0.63 for KeyDiff; at about 750 it reaches about 0.85 vs. about 0.79; and it retains 99% of exact-attention accuracy (about 0.90) with 61% of the cache.

### Claim Source
Figure 3 (left), page 9

### Metric
MATH-500 accuracy (higher is better) vs. realized mean cache size; error bands are ±1 standard error across the 500 questions; values below are read off the plot and approximate

### Comparison
Thinformer Express vs. ExpectedAttention, SnapKV, KeyDiff, StreamingLLM and Knorm at matched mean cache size, and vs. exact (uncompressed) attention

### Falsification Criterion
Re-running decoding on MATH-500 at a mean cache size of about 500-750, Thinformer Express's accuracy is not higher than ExpectedAttention's (and SnapKV's) by more than about 2 standard errors (e.g. a gap under ~0.04 at cache ~500), or Thinformer Express needs well over 61% of the exact cache size to reach 99% of exact accuracy.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x519 at 0x1CBD1F9B500>

### Image Kind
figure

### Caption
Figure 3: Memory- and compute-efficient long-form decoding. On competition-level MATH-500 problems that benefit from step-by-step reasoning, Thinformer Express improves both the cache size-accuracy trade-off (left) and time-accuracy trade-off (right) of long-form decoding. Error bands display ±1 standard error across all 500 benchmark questions.

### Arxiv Url
https://arxiv.org/abs/2606.10944

### Openreview Url
https://openreview.net/forum?id=nf2SQeKcr9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.10944

###  Split
train

---

## Paper 624
### Arxiv Id
2606.11576

### Title
AVIS: Adaptive Test-Time Scaling for Vision–Language Models

### Authors
['Ahmadreza Jeddi', 'Minh Le', 'Amirhossein Kazerouni', 'Hakki Karaimer', 'Hue Nguyen', 'Iqbal Mohomed', 'Michael Brudno', 'Alex Levinshtein', 'Kosta Derpanis', 'Babak Taati', 'Radek Grzeszczuk']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-language models improve on reasoning benchmarks when they use chain-of-thought and test-time scaling such as self-consistency over several sampled rollouts, but this multiplies inference cost. Images and videos also produce long visual-token prefixes that dominate prefill cost. The paper treats inference compute as two coupled knobs: how many visual tokens go to the language model (Visual Context Scaling, VCS) and how many reasoning rollouts are sampled (Visual Reasoning Scaling, VRS). It asks whether choosing both per query can beat fixed settings at the same compute.

### Method
AVIS runs on Qwen2.5-VL-7B in CoT mode (<think>/<answer> format). For VCS it uses adaptive Key Diversity Visual (KDV) pruning before LLM prefill. Each visual token gets a score r_i equal to minus the head-averaged cosine similarity between its normalized attention key and that head's mean normalized key. Tokens with r_i >= -cos(tau), tau = pi/4, are kept, which prunes about 75% of visual tokens on average with a per-sample ratio. For VRS it uses self-consistency with majority voting over K rollouts (greedy decoding for K=1; temperature 0.7 and top-p 0.9 for K>1). All rollouts share one prefill and KV cache.

K in {1,3,5,7} is chosen per query by a small difficulty predictor: 1D Conv–GroupNorm–SiLU layers over the visual token embeddings, then global average pooling and an MLP. It is trained to predict whether the base model is right on at least 50% of 10 rollouts, on a curated calibration set of 4,000 image and 1,000 video multiple-choice questions. A fixed non-monotonic binning maps the predicted solvability p̂ to K: 1, 5, 7, 5, 3, 1 across six bins. The bin edges are set once on the calibration set to meet the compute budget. FLOPs are reported relative to Vanilla (no pruning, K=1), and evaluation uses VLMEvalKit.

### Claim
At roughly matched compute (~0.42–0.46× Vanilla FLOPs), AVIS on Qwen2.5-VL-7B scores higher than both fixed configurations (ρ=0.6, K=1 and ρ=0.85, K=5) on all six benchmarks. Its margins over the better fixed configuration are MathVista 68.1 vs 66.6, MathVerse 58.9 vs 56.5, MME 2364 vs 2311, CVBench 73.1 vs 71.4, BLINK 56.7 vs 54.5 and TreeBench 37.5 vs 36.8.

### Claim Source
Table 2, page 7

### Metric
Benchmark score (accuracy; MME is the summed perception+reasoning score), higher is better; #F = inference FLOPs relative to Vanilla. Single run, no error bars or seeds reported.

### Comparison
AVIS (adaptive ρ via KDV threshold, adaptive K via difficulty predictor) vs. fixed joint VCS–VRS configurations chosen to match its FLOPs: (ρ=0.6, K=1) and (ρ=0.85, K=5). Vanilla (ρ=0, K=1) is shown for reference.

### Falsification Criterion
With FLOPs kept within about ±0.05× of AVIS, a fixed (ρ, K) configuration matches or beats AVIS on most of the six benchmarks. Or AVIS's lead over the best fixed configuration falls within the run-to-run variation from resampling the K>1 rollouts.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=552x550 at 0x1CBD1F9B6E0>

### Image Kind
table

### Caption
Table 2: Matched-FLOPs comparison. We compare AVIS against fixed configurations chosen to approximate its average compute budget (∼45% of Vanilla FLOPs). Under comparable FLOPs, AVIS consistently outperforms fixed VCS–VRS policies, showing the benefit of input-adaptive allocation. #F denotes FLOPs relative to Vanilla (ρ=0, K=1).

### Arxiv Url
https://arxiv.org/abs/2606.11576

### Openreview Url
https://openreview.net/forum?id=k6TG2sm2Hc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.11576

###  Split
train

---

## Paper 625
### Arxiv Id
2606.12232

### Title
Re-evaluating Confidence Remasking in Masked Diffusion Language Models

### Authors
['Stipe Frković', 'Metod Jazbec', 'Dan Zhang', 'Christian Andersson Naesseth', 'Ilija Bogunovic', 'Eric Nalisnick']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Masked diffusion language models (dLLMs) such as LLaDA and Dream generate text by progressively unmasking tokens, several per step, which promises faster inference than autoregressive decoding. Once a token is unmasked it cannot be revised, so early mistakes propagate. Training-free 'remasking' methods (WINO, Saber, COVER) revert low-confidence tokens back to the mask state and report accuracy and speed gains, but mostly against fixed-K high-confidence sampling, at single operating points, and at large block lengths where confidence-based unmasking is known to degrade. This paper asks whether remasking still helps when compared against a tuned confidence-threshold unmasker (Fast-dLLM) along the full accuracy-compute frontier.

### Method
Generation is zero-shot with length 256 and greedy decoding (temperature 0), semi-autoregressive with block length BL in {32, 128}, on LLaDA-8B-Instruct and Dream-v0-Instruct-7B, evaluated on GSM8K, MATH-500, HumanEval and MBPP. Fast-dLLM unmasks every masked position in the active block whose confidence exceeds a threshold lambda1 (plus the single most confident position as fallback). WINO uses the same unmasking rule but appends a block of 'shadow' mask tokens (one per active-block position, same positional embedding, blocked from attending to the original token) so the shadow output approximates a leave-one-out re-prediction; already-unmasked tokens whose shadow confidence for the current token falls below lambda2 = 0.8 are remasked, with a loop-guard that limits remasks to |U_{t+1}| - 1. Saber and COVER use their official implementations with default hyperparameters.

Pareto frontiers of accuracy vs. NFEs are traced by sweeping lambda1 in {0.5, 0.6, 0.7, 0.8, 0.9} (Fast-dLLM, WINO, COVER) or Saber's remasking budget in {2, 4, 8}. Table 1 reports, for each method, its best accuracy along its frontier minus Fast-dLLM's best accuracy at the same block length.

### Claim
On LLaDA-8B-Instruct with greedy decoding, WINO's best accuracy differs from Fast-dLLM's best by at most 1.22 points on all four benchmarks at BL=32 (+0.60 GSM8K, -0.20 MATH-500, +1.22 HumanEval, +0.00 MBPP), but improves on GSM8K and MATH-500 by +3.64 and +3.20 at BL=128, where WINO still stays below Fast-dLLM at BL=32.

### Claim Source
Table 1, page 6 (absolute accuracies in Figure 1, page 5; binomial SE bands in Figure 8, page 15)

### Metric
Difference in top accuracy (percentage points) along each method's Pareto frontier, remasking method minus Fast-dLLM; higher favors remasking. Greedy decoding, single run, no seed error bars; Figure 8 shows +/-1 binomial standard error of test-set accuracy.

### Comparison
WINO (and Saber, COVER) vs. Fast-dLLM unmasking alone, each at its best point over the same lambda1 sweep, at BL=32 and BL=128

### Falsification Criterion
At BL=32 on LLaDA-8B-Instruct, WINO's best accuracy beats Fast-dLLM's best by more than ~2 binomial SEs on one or more benchmarks (e.g. >2.3 points on GSM8K); or at BL=128 WINO's GSM8K/MATH-500 gain over Fast-dLLM disappears (<1 point); or WINO at BL=128 matches or exceeds Fast-dLLM at BL=32 in top accuracy.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x383 at 0x1CBD1F9B800>

### Image Kind
table

### Caption
Table 1: Difference in top accuracy, Δ (%), between each remasking method and Fast-dLLM, each evaluated at its optimal point along its Pareto frontier (setup of Figures 1 and 7).

### Arxiv Url
https://arxiv.org/abs/2606.12232

### Openreview Url
https://openreview.net/forum?id=2QJmHBOmiB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.12232

###  Split
train

---

## Paper 626
### Arxiv Id
2606.12587

### Title
Strategic Decision Support for AI Agents

### Authors
['Shayan Kiyani', 'Sima Noorani', 'George J. Pappas', 'Hamed Hassani']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM agents increasingly act on behalf of users and can draw on costly support: asking a human, gathering more evidence, calling a tool, or consulting a stronger model. Calling support every time is wasteful, but skipping it when it would have fixed a wrong answer can be consequential. Agents left to decide for themselves are poorly calibrated about when support will actually help. The paper frames this as minimizing how often support is used while bounding the 'missed-support error': the fraction of instances where support would have materially improved the output but the agent acted alone.

### Method
Strategic Oversight for Support-seeking (SOS, Algorithm 1) runs online over a stream of inputs. For each input x_t the agent produces an unsupported answer y0, a score s_t in [0,1] is computed, and support is sought with probability 1 if s_t ≥ λ_t and with exploration probability µ otherwise. When support is sought, the supported answer y1 is produced and g_t = 1 if support was beneficial (on WikiSQL/DDXPlus/MATH: y0 wrong and y1 correct). The threshold is updated as λ_{t+1} = λ_t − η·[(g_t a_t / p_t)(1 − p_t)1{s_t < λ_t} − α] and, for parameterized scores, score parameters θ are updated by importance-weighted squared-loss SGD toward g_t ('calibration-on-the-fly'). Score families: Confidence (the black-box signal ĝ_LLM, thresholded as-is with only λ adapted; despite the name, it is elicited alongside y0 as the LLM's self-reported probability that support would lead it to a different, correct answer, so higher means more need for support), Representation (σ(θᵀφ(x)) on a frozen embedding of the prompt x: all-MiniLM-L6-v2, gemini-embedding-2, or, for white-box Qwen-2.5-7B only, the LLM's hidden state at the final input token), and Anchored (σ(logit(ĝ_LLM) + θᵀφ(x))).

The baseline, LLM-decides, lets the agent itself choose whether to seek support after producing y0. Its missed-support rate on each task-model pair is used as SOS's target α, so the comparison is support rate at matched missed-support error. Tasks: DDXPlus (support = follow-up findings and labs), WikiSQL (support = writing and executing SQL on the table), VirtualHome (support = scene-specific object locations), MATH levels 4-5 (support = targeted hints from DeepSeek). Agents: Qwen-2.5-7B, Gemini-2.5-Flash, GPT-4o-mini. Per-pair hyperparameters (η, γ, µ, λ0) are in Table 3 of the appendix.

### Claim
With Gemini-2.5-Flash as the agent, SOS with the best learned score reaches a cumulative support rate of 0.27 vs. 0.45 for LLM-decides on WikiSQL (missed-support error 0.41 vs. 0.44) and 0.27 vs. 0.49 on DDXPlus (missed-support error 0.53 vs. 0.52).

### Claim Source
Figure 2, page 3 (full per-pair curves in Figure 4, page 10, and Figure 5, page 25)

### Metric
Cumulative support rate (fraction of inputs on which support is requested, lower is better) at the end of the stream, at matched cumulative missed-support error (fraction of g = 1 instances where support was not requested). Single run; no seeds, error bars or confidence intervals reported. Values are printed on the bars.

### Comparison
SOS (best score variant: Representation-Gemini on WikiSQL, Anchored-MiniLM on DDXPlus per Figure 4 labels) vs. LLM-decides (the agent choosing for itself whether to seek support), with SOS's target α set to LLM-decides' missed-support rate on that task-model pair.

### Falsification Criterion
Running SOS (Representation or Anchored score with calibration-on-the-fly) on WikiSQL or DDXPlus with Gemini-2.5-Flash at α equal to LLM-decides' missed-support rate gives a final support rate not clearly below LLM-decides (e.g. a gap under ~0.08 instead of ~0.18-0.22), or gives the reduction only with a missed-support error clearly above LLM-decides'.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x783 at 0x1CBD1F9B920>

### Image Kind
figure

### Caption
Figure 2: Our method invokes decision support substantially less often than an LLM-decides baseline, while matching its error rate. For each of four agentic applications: information gathering (DDXPlus), tool use (WikiSQL), human-in-the-loop planning (VirtualHome), and collaborative human–AI reasoning (MATH), all using Gemini-2.5-Flash, we report two pairs of bars. The left pair (solid) shows the cumulative support rate: the fraction of inputs on which the agent requests external support. The right pair (hatched) shows the cumulative missed support error rate: cases where support would have materially improved the output but was not requested. In each pair, the left bar is the LLM baseline (the agent deciding for itself when to ask for support) and the right bar is our best learned method.

### Arxiv Url
https://arxiv.org/abs/2606.12587

### Openreview Url
https://openreview.net/forum?id=qUvsQBmDZg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.12587

###  Split
train

---

## Paper 627
### Arxiv Id
2606.12688

### Title
M*: A Modular, Extensible, Serving System for Multimodal Models

### Authors
['Atindra Jha', 'Naomi Sagan', 'Keisuke Kamahori', 'Irmak Sivgin', 'Rohan Sanda', 'Steven Gao', 'Mark Horowitz', 'Luke Zettlemoyer', 'Olivia Hsu', 'Jure Leskovec', 'Stephanie Wang', 'Baris Kasikci']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Modern multimodal models (unified image models like BAGEL, omni models like Qwen3-Omni, speech LMs, VLAs, world models) are built from several heterogeneous components (encoders, transformer backbones, flow/diffusion heads, audio codecs) that different requests traverse along different paths, often with non-autoregressive loops, internal parallelism and streaming between components. LLM serving systems such as vLLM and SGLang assume a single autoregressive loop, and their multimodal extensions (vLLM-Omni, SGLang-Omni) model the network as a flat DAG of stages, which cannot express loops across stages or parallelism inside a stage and only allows placement per stage. This limits performance and requires per-model glue code.

### Method
M* represents a model as a directed computation graph of components plus a finite set of named 'Walks' (subgraphs for phases such as prefill or decode), built from Sequential, Parallel, Loop and DynamicLoop primitives and streaming edges with chunk policies. A request is a series of Walks chosen by a per-model state machine. The runtime (HTTP server, a Conductor tracking per-request Walk state, one single-process Worker per GPU) executes nodes with a FlashInfer paged-attention KV-cache engine or a stateless engine, both supporting continuous batching, CUDA-graph replay and torch.compile; workers schedule batch N+1 asynchronously while batch N runs.

For Qwen3-Omni-30B-A3B-Instruct, the Thinker streams hidden states to the Talker (FixedChunkPolicy, K=1) and the Talker streams codec frames to Code2Wav (LeftContextChunkPolicy). The deployment is disaggregated over 2 H200 GPUs: Thinker on one rank, Talker+Code2Wav colocated on the other. The authors attribute the gain to running the whole Talker (including the multi-token code-predictor loop) as one CUDA graph (vLLM-Omni disables CUDA graphs for the code predictor) and to colocating Talker and Code2Wav in one process (both baselines use separate processes per stage). The benchmark is the Seed-TTS evaluation set, max_tokens=256, greedy decoding on all sub-models, system prompt matching vLLM-Omni's official example, batch sizes B in {1, 4, 8, 16, 32}, 3-5 warmup requests then 10-160 timed requests in offline waves of B.

### Claim
Serving Qwen3-Omni-30B-A3B text-to-speech on Seed-TTS over 2 H200s at batch size 16, M* reaches about 88 audio-seconds per wall-clock second versus about 32 for vLLM-Omni and 22 for SGLang-Omni (2.7x and 4.0x), with p50 real-time factor 0.17 versus 0.46 and 0.74.

### Claim Source
Figure 5, page 9

### Metric
Audio throughput (audio seconds generated per wall-clock second, higher is better) and per-request real-time factor (processing wall time / generated audio duration, p50 bars with p95 hatched, lower is better). Values are printed on the plot; no error bars, seeds or run-to-run variance are reported.

### Comparison
M* vs. vLLM-Omni (vllm v0.21.0) and SGLang-Omni (commit 4a3960) on the same model, benchmark, hardware (2x H200, Thinker / Talker+Code2Wav disaggregated) and batch sizes

### Falsification Criterion
With the same model, Seed-TTS inputs, greedy decoding and 2-GPU disaggregated placement, M*'s audio throughput at B=16 is less than about 2x vLLM-Omni's, or its p50 RTF is not clearly below vLLM-Omni's across batch sizes.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x547 at 0x1CBD1F9BA40>

### Image Kind
figure

### Caption
Figure 5: Qwen3-Omni Seed-TTS, 2-GPU. (a) RTF (lower is better). (b) Audio throughput (higher is better).

### Arxiv Url
https://arxiv.org/abs/2606.12688

### Openreview Url
https://openreview.net/forum?id=xwpS322agK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.12688

###  Split
train

---

## Paper 628
### Arxiv Id
2606.12883

### Title
The Hidden Power of Scaling Factor in LoRA Optimization

### Authors
['Zicheng Zhang', 'Haoran Li', 'Jiaxing Wang', 'Guoqiang Gong', 'Anqi Li', 'Yudong Hu', 'Ting Xiong', 'Yurong Gao', 'Junxing Hu', 'Zhida Jiang', 'Yifeng Zhang', 'Pengzhang Liu', 'Qixia Jiang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LoRA fine-tunes a frozen weight matrix through a low-rank update ΔW = (α/r)·BA. In practice the scaling factor α is set by rank-tied heuristics (α = r or α = 2r) and is treated as interchangeable with the learning rate η, since both appear to scale the step size. Practitioners also report that LoRA needs learning rates about 10× larger than full fine-tuning (FFT). If α and η actually play different roles in optimization, the usual heuristics leave performance unused and add extra hyperparameter search.

### Method
The authors do supervised fine-tuning of Llama 3-1B on a 100k-example subset of Tulu 3 (max length 1024 tokens) for one epoch with AdamW and batch size 32, using LoRA on the model. Fit quality is measured as the expected negative log-likelihood (eval loss) on 10k held-out Tulu 3 examples. Starting from a common baseline (η_FFT = 2×10⁻⁵, the best FFT learning rate, and α₀ = 16), they trace two scaling paths for each rank r ∈ {1, 4, 8, 16, 32, 64, 128, 256}: η-scaling, L(r, m·η_FFT, α₀), and α-scaling, L(r, η_FFT, m·α₀), sweeping the multiplier m from 1 up to several hundred.

The claim compares the minimum eval loss along each path at a fixed rank. The paper's method, LoRA-α, follows from this result: it sets α = 256·√r (Variant I, for LLMs) or α = √r/σ_A (Variant II, analytic) and keeps the FFT learning rate.

### Claim
For LoRA fine-tuning of Llama 3-1B on Tulu 3 at rank 256, increasing α at the fixed FFT learning rate (2×10⁻⁵) reaches a minimum eval loss of about 0.74, while increasing the learning rate by the same multipliers at α=16 bottoms out at about 0.80; α-scaling reaches lower minimum loss than η-scaling at every rank shown.

### Claim Source
Figure 1(b), page 3

### Metric
Eval loss (per-token NLL on a 10k-example Tulu 3 proxy set), lower is better; minimum over the multiplier sweep. Single run per configuration; no error bars or seeds reported. Values read off the plot are approximate (±0.01).

### Comparison
α-scaling path (η = 2×10⁻⁵ fixed, α = 16·m) vs η-scaling path (α = 16 fixed, η = 2×10⁻⁵·m), at the same rank r; main contrast at r = 256, also r = 16 and r = 64.

### Falsification Criterion
At r = 256 (Llama 3-1B, Tulu 3 100k, one epoch), the best eval loss reachable by sweeping η at α = 16 is within about 0.02 of, or below, the best eval loss reachable by sweeping α at η = 2×10⁻⁵; or the ordering reverses at r = 16 or r = 64.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x616 at 0x1CBD1F9BB90>

### Image Kind
figure

### Caption
Figure 1: Hyperparameter analysis of Llama 3-1B on the Tulu 3 dataset. (a) Evaluation loss as a function of the learning rate η across different ranks r and scaling factors α. Gray lines denote linear fits of the minimum loss for each (r, α). Increasing α lowers the optimal loss and shifts η* downward. (b) Scaling paths defined in Eq. (2) relative to the baseline (η_FFT = 2 × 10⁻⁵, α₀ = 16), where η_FFT denotes the optimal FFT learning rate. Varying α reaches lower-loss regimes that are inaccessible via η-tuning alone. (c) Optimal scaling factor α* as a function of rank r, evaluated at η_FFT. The observed sublinear trend and large magnitude of α challenge conventional scaling heuristics.

### Arxiv Url
https://arxiv.org/abs/2606.12883

### Openreview Url
https://openreview.net/forum?id=J9AbM86AH7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.12883

###  Split
train

---

## Paper 629
### Arxiv Id
2606.12898

### Title
Magnifying What Matters: Attention-Guided Adaptive Rendering for Visual Text Comprehension

### Authors
['Shenglai Zeng', 'Qirui Wang', 'Kai Guo', 'Xinnan Dai', 'Xianxuan Long', 'Hui Liu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Visual Text Comprehension (VTC), also called optical context compression, renders long text into images so that a vision-language model (VLM) reads it as visual tokens, giving roughly 3x or more token compression compared with feeding the raw text. Existing VTC pipelines render text with fixed, content-agnostic typography. The paper reports that VLMs often attend to the correct evidence region in their middle-to-late layers even when they answer wrongly, and that enlarging the ground-truth evidence on the page fixes many failures. This suggests that the model's own attention could be used to decide what to magnify.

### Method
AGAR (Attention-Guided Adaptive Rendering) is a training-free wrapper with two forward passes. The context is rendered at a 9 px base font, together with a word-to-bounding-box map. One forward pass of the VLM on (page image, question) extracts the post-softmax attention from the last query token to every image patch. This attention is averaged over heads and over the upper half of decoder layers ([a, b] = [0.5, 1.0]), and the top-K patches are taken (K = 8 for single-page short-form QA). Every rendered word whose box overlaps a selected patch is marked, and the character spans of those words are merged.

The page is then re-rendered with only those spans at 1.5x font size, with all other layout unchanged, and the VLM answers from the new page. Its first-pass answer is discarded. Weights and prompt are unchanged. Baselines use the same backbone (Qwen3-VL-8B-Instruct): Plain VQA on the original page; Random, which magnifies K random patches; Uniform, which scales the whole page font to match AGAR's visual-token count; and VQA emphasis methods adapted to VTC (VEA-Br, VEA-Con, CGR, VAR, AGLA).

### Claim
On single-page HotpotQA (distractor mode, 7,404 validation samples) rendered as images for Qwen3-VL-8B-Instruct, AGAR reaches 46.9 F1 / 34.3 EM vs. 39.7 / 29.2 for Plain VQA and 41.8 / 30.9 for the best baseline (Random F1, VEA-Con EM), a +5.1 F1 margin.

### Claim Source
Table 2, page 7

### Metric
F1 and EM (higher is better) on the official validation split; single run, no error bars or seeds reported

### Comparison
AGAR vs. Plain VQA, Random magnification, Uniform font scaling, VEA-Br, VEA-Con, CGR, VAR, AGLA, all on the same Qwen3-VL-8B-Instruct backbone and 9 px rendering

### Falsification Criterion
With the stated settings (9 px render, layers 50-100%, K = 8, 1.5x font), AGAR's HotpotQA F1 is not at least ~3 points above both the Random and Uniform baselines, or does not beat Plain VQA by at least ~4 F1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x402 at 0x1CBD1F9BCE0>

### Image Kind
table

### Caption
Table 2: Short-form single-page QA on Qwen3-VL-8B. Each cell shows the metric followed by its relative change (%) vs. Plain VQA. Avg. text tokens ≈ 805 (∼3× compression).

### Arxiv Url
https://arxiv.org/abs/2606.12898

### Openreview Url
https://openreview.net/forum?id=Ck587Z7t03

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.12898

###  Split
train

---

## Paper 630
### Arxiv Id
2606.13133

### Title
Learning-Augmented Approximation for Unrelated-Machines Makespan Scheduling

### Authors
['Kaito Baba', 'Evripidis Bampis', 'Giorgos Mitropoulos']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Makespan minimization on unrelated machines (R||Cmax) assigns n jobs to m machines, where job j takes p_ij on machine i, so that the maximum machine load is as small as possible. It is NP-hard: the classical Lenstra-Shmoys-Tardos (LST) LP-rounding algorithm gives a 2-approximation, and going below 3/2 is NP-hard. (1+ε)-approximation schemes exist only for a fixed number of machines and are exponential in m. Learning-augmented algorithms use a (possibly wrong) prediction of part of an optimal solution to get near-optimal results when the prediction is good, while keeping a worst-case guarantee when it is bad.

### Method
The algorithm receives a predicted assignment for the 'heavy' jobs (processing time > εT for a target makespan T); jobs may be left unpredicted. For each critical threshold T, the inner layer fixes the predicted heavy assignments, enumerates every augmentation adding at most K extra heavy assignments (search budget K), solves a residual LP for the remaining jobs over a range of edge thresholds τ, and rounds with Shmoys-Tardos. The outer layer runs this over all critical thresholds, adds the LST 2-approximation schedule as a candidate, and returns the best schedule found. False negatives (heavy jobs left unpredicted) can be recovered by the K-search; false positives (heavy jobs fixed to the wrong machine) cannot.

Experiments: m = 10 machines, n = 100 jobs, p_ij i.i.d. Uniform[1, 100]; OPT computed with OR-Tools CP-SAT; LPs solved with HiGHS via SciPy; ε = 0.01. Predictions are the heavy assignments of an optimal schedule with a fraction ρ− (swept over 0 to 1 in steps of 0.001) of them removed (false negatives); the x-axis is the resulting error measure R−_OPT/OPT. The metric is Cmax/OPT for K = 0, 1, 2 and for the LST 2-approximation, averaged over 30 seeds.

### Claim
On m = 10, n = 100 uniform instances with false-negative prediction errors, increasing the search budget K lowers the makespan: K = 2 stays exactly optimal (Cmax/OPT = 1.00) up to R−/OPT ≈ 0.14 and reaches only ≈ 1.04 at R−/OPT ≈ 0.37, while K = 0 rises to ≈ 1.15 and K = 1 to ≈ 1.06 (LST 2-approximation ≈ 1.26).

### Claim Source
Figure 1a, page 10

### Metric
Makespan ratio Cmax(S)/OPT, lower is better; lines are means and shaded bands are standard errors over 30 random seeds; values are read off the plot and approximate

### Comparison
The proposed algorithm with search budget K = 0 vs. K = 1 vs. K = 2 on the same instances and predictions, with the LST 2-approximation as a reference

### Falsification Criterion
Re-running the m = 10, n = 100 false-negative experiment, K = 2 does not attain Cmax/OPT = 1.00 for R−/OPT up to about 0.1, or the gap between K = 0 and K = 2 at R−/OPT ≈ 0.3 is under ~0.05 or lies within the standard-error bands.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x561 at 0x1CBD1F9BE00>

### Image Kind
figure

### Caption
Figure 1: Numerical results. (a) and (b) show the change in makespan as the false-negative and false-positive rates are varied, respectively. (c) shows the change in running time as the number of machines m is varied; the curves for Ours with K = 0, 1, 2 and the LST 2-approximation baseline overlap because they finish almost immediately. The lines denote the mean, and the shaded regions denote the standard error, both computed over 30 independent runs with different random seeds.

### Arxiv Url
https://arxiv.org/abs/2606.13133

### Openreview Url
https://openreview.net/forum?id=OVhc0m9SE8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.13133

###  Split
train

---
