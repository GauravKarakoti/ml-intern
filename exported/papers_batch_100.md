# NeurIPS 2026 Papers — Batch 100

## Paper 991
### Arxiv Id
2611.08864

### Title
Adaptive Scheduling Pipeline For Multi-Instance Asynchronous Reinforcement Learning

### Authors
['Salah Chikhi', 'Luis Ruiz', 'Entong Li', 'Li Zeng']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In RL post-training of LLMs (e.g. GRPO), rollout generation is often the bottleneck. Asynchronous pipelines let several generation instances produce samples that a separate trainer consumes through a queue. Within each decoding minibatch, prompts whose responses differ in length leave slots idle (padding and long-tail 'skewness' bubbles). Sorting prompts by predicted output length reduces this waste, but then short minibatches are dispatched first and long ones last. Samples reach the trainer fast at first and slowly later, so the queue fills and then drains ('sorting bubbles'). The paper proposes an offline scheduler meant to keep the local gain from sorting while keeping the dispatched load steady over time.

### Method
ASP is a one-time offline pass over the prompt set. (1) A fine-tuned Qwen2.5-1.5B predicts each prompt's output length, and prompts are sorted by the prediction. (2) Dynamic programming splits the sorted list into minibatches of size b to b+κ (b = 32, κ = 2), maximizing the sum of per-minibatch utilization R_i = sum(predicted lengths) / (size × max predicted length). (3) Simulated annealing permutes the minibatches so that consecutive batch groups of k = 6 minibatches have nearly equal total predicted load (minimizing the variance of group loads; random pair swaps, temperature C/log(n+2), C = 1, 2×10^6 iterations).

For the ablation, the authors take 39,000 measured Qwen3-32B responses on DeepScaleR (8192-token cap) and keep the true lengths fixed. They build noisy predictions as l_i·exp(ν·ε_i) with ν calibrated so that Kendall τ = 0.64, then compare five schedules: C0 fixed-size minibatches of 32 in original order; C1 sorted by prediction, fixed size 32; C2 sorted plus DP boundaries (32–34); C3 the C2 minibatches randomly shuffled; C4 the C2 minibatches reordered by simulated annealing. All metrics are computed on true lengths: mean within-minibatch length std, mean padding rate (1 − mean/max length), and the coefficient of variation and max/min ratio of total response tokens per consecutive batch group.

### Claim
On 39,000 measured Qwen3-32B response lengths with predictions at Kendall τ = 0.64, ASP's balanced ordering (C4) reduces batch-group load CV to 0.070, from 0.401 for length-sorted DP minibatches (C2) and 0.162 for randomly shuffled minibatches (C3), and below the unsorted baseline (0.103), while keeping C2's mean padding rate of 0.224 (vs. 0.322 unsorted).

### Claim Source
Table 4(a), page 8; full τ sweep for Qwen3-32B and Qwen3-8B in Tables 9 and 10 (Appendix F.6.2), pages 31–32

### Metric
Batch-group load CV (std/mean of total true response tokens per group of k = 6 consecutive minibatches), lower is better; mean padding rate, lower is better. Values are means over three seeds of the prediction noise; no std or error bars are reported.

### Comparison
C4 (DP minibatches + simulated-annealing balanced ordering) vs. C2 (same minibatches in sorted order), C3 (same minibatches randomly shuffled) and C0 (fixed-size minibatches in original order), on the same lengths and prediction vectors

### Falsification Criterion
With measured response lengths from a reasoning model on DeepScaleR and predictions at τ ≈ 0.64, C4's batch-group load CV is not clearly below both C3's and C0's (e.g. C4 ≥ 0.8 × C3), or C4's padding rate is not close to C2's and well below C0's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x494 at 0x1CBE0160350>

### Image Kind
table

### Caption
Table 4: Ablation of scheduling steps. Panel (a) measures schedule properties using fixed response lengths; panel (b) executes real generation with simulated training-step durations and weight-refresh delays. Trend is the Spearman correlation between iteration index and iteration time; values near zero indicate little monotonic drift.

### Arxiv Url
https://arxiv.org/abs/2611.08864

### Openreview Url
https://openreview.net/forum?id=oskhumpV2y

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.08864

###  Split
train

---

## Paper 992
### Arxiv Id
2611.09015

### Title
SIMBAD: Spatio-Temporal Traffic Forecasting Robust to Aperiodicity

### Authors
['Daniel Yoonhwan Lee', 'Seungwon Shin', 'Seunghoon Han', 'Sungsu Lim', 'Susik Yoon']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Traffic flow forecasting on road-sensor graphs is usually handled with spatio-temporal graph neural networks. Many of these models also feed in periodic history (the same time slot one day or one week earlier) to exploit weekly and daily regularity. When traffic deviates from its usual pattern, for example because of an accident or an event, that history becomes misleading and periodicity-aware models degrade. This paper asks whether a cheap similarity signal, the L1 distance between the current window and its past-period counterparts, can be used to decide how much each sensor should trust its periodic history and its neighbours.

### Method
SIMBAD takes a recent input (the last 12 five-minute steps) and periodic inputs (the 12-step windows 2 weeks, 1 week and 1 day before the target). For each sensor and period it computes the L1 distance between the recent window and the matching past window, passes it through a small predictor with an aleatoric-uncertainty head (trained with a Kendall-and-Gal-style loss against the actual L1 distance between target and past window), and turns the uncertainty-scaled distances into softmax weights (temperature 0.2) for aggregating the periodic inputs. A mask with a learnable threshold, sigmoid(λ − d) times confidence, zeros out periodic input for sensors whose history looks dissimilar; those sensors get extra weight on their recent input. Spatially, a self-adaptive adjacency matrix is built from node embeddings initialised from the similarity and uncertainty values, and the predefined road adjacency is reweighted by sigmoid(λ − L1 distance between neighbours' recent windows). The backbone stacks temporal self-attention, gated temporal convolution, spatial self-attention and K-hop graph convolution: 2 layers on the masked historical input using the self-adaptive adjacency, then 2 on the recent input using the reweighted road adjacency. Hidden size is 64, with 4 attention heads.

Training uses Adam at learning rate 0.001, batch size 64, L1 loss plus 0.1 times the uncertainty loss, up to 100 epochs with early stopping (patience 30), and a 6:2:2 chronological train/val/test split. The task predicts the next 12 steps, and the metric is MAE averaged over all 12 horizons on the test set. Baselines (GWNet, DCRNN, AGCRN, STSGCN, STAEformer, DSTAGNN, STWave, STIDGCN, DTRformer, LHMformer, ASTGCN, plus NLinear/DLinear in the appendix) were run by the authors with default or tuned hyperparameters. Appendix C says the conventional baselines take only the recent 12-step input; ASTGCN is the exception, since by design it also uses weekly and daily segments.

### Claim
On PEMS08 (12-step-ahead traffic flow, 6:2:2 split), SIMBAD reaches test MAE 12.58 ± 0.02, below every baseline the authors ran; the best is DTRformer at 13.50 ± 0.04, followed by LHMformer at 13.66 ± 0.07 and STIDGCN at 13.71 ± 0.10. On PEMS07, SIMBAD reaches 17.86 ± 0.02 vs. 19.20 ± 0.06 for STIDGCN.

### Claim Source
Table 7 (Appendix D), page 20; same means as Table 2, page 7

### Metric
MAE averaged over the 12 prediction horizons on the test set, lower is better; ± is the standard deviation over repeated runs (the paper does not say how many runs or what varies between them)

### Comparison
SIMBAD vs. 13 baselines run by the authors (GWNet, DCRNN, AGCRN, STSGCN, STAEformer, DSTAGNN, STWave, STIDGCN, DTRformer, LHMformer, ASTGCN, NLinear, DLinear) on the same PEMS08 and PEMS07 splits

### Falsification Criterion
Retraining SIMBAD and the strongest baselines (DTRformer, LHMformer, STIDGCN) on PEMS08 with the stated setup over several seeds, SIMBAD's mean test MAE is not lower than the best baseline's by more than about 0.3 (a third of the reported 0.92 gap), or some baseline matches or beats it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x727 at 0x1CBE01603B0>

### Image Kind
table

### Caption
Table 7: Standard deviation results on PEMS datasets.

### Arxiv Url
https://arxiv.org/abs/2611.09015

### Openreview Url
https://openreview.net/forum?id=gVxkBrfcxg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09015

###  Split
train

---

## Paper 993
### Arxiv Id
2611.09092

### Title
AdaAlloc: Adaptive Visual Token Allocation for Long-Video Question Answering

### Authors
['Joungbin An', 'Kristen Grauman']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multimodal LLMs answering questions about long (up to hour-scale) videos can only take a limited number of visual tokens, so they must trade temporal coverage (many low-resolution frames across the whole video) against spatial detail (few high-resolution frames). Uniform frame sampling keeps coverage but can miss or blur the decisive moment, while retrieval-based frame selection concentrates on a few clips but can lose context and fails when retrieval is noisy. The paper frames long-video QA as deciding how to split a fixed visual-token budget between global coverage and local high-resolution evidence, and where to spend the local share.

### Method
AdaAlloc is training-free and uses Qwen3-VL-8B-Instruct for every MLLM call. (1) Planning: from a sparse low-resolution overview of the video plus the question and options, the MLLM picks one of five global/local budget splits (global-only 1.0/0.0, global-heavy 0.7/0.3, balanced 0.5/0.5, local-heavy 0.3/0.7, local-only 0.0/1.0), writes evidence-seeking grounding queries, and proposes temporal seeds (explicit timestamps or windows). (2) Memory refinement: each query (plus the original question) is run through the UniversalVTG temporal grounding model (~60M params, top-5 proposals per query); its candidates plus the seeds form a temporal memory, which the MLLM edits by keeping, discarding, adjusting and merging intervals. (3) Answering: the final input concatenates sparse low-resolution frames over the whole video (global share of budget B) with denser, higher-resolution frames from the refined intervals (local share); frame resolution is set so the total stays within B. Videos where uniform sampling is already dense enough under B bypass planning and are answered from uniform frames.

The claim uses the 16K visual-token budget (equivalent to 64 uniform frames). Uniform sampling samples at 1 FPS then subsamples uniformly to the frame limit. Retrieval-only grounds the original question with UniversalVTG and answers only from frames sampled from the retrieved segments, with no planning or refinement. All methods use the same answerer, the same final-answer budget, and greedy decoding; evaluation is multiple-choice accuracy without subtitles.

### Claim
On LVBench (1,549 questions, avg. 67-minute videos) with Qwen3-VL-8B-Instruct at a matched 16K visual-token budget, AdaAlloc reaches 51.7% accuracy vs. 42.7% for uniform sampling (+9.0) and 46.5% for retrieval-only (+5.2).

### Claim Source
Table 9 (Appendix C), page 18; the uniform-sampling comparison also appears in Table 2, page 7

### Metric
Multiple-choice accuracy (%), higher is better; single run with greedy decoding, no error bars or seeds reported

### Comparison
AdaAlloc vs. uniform sampling and vs. retrieval-only (UniversalVTG on the original question), same backbone, answerer and 16K final-answering token budget

### Falsification Criterion
Under the same backbone and 16K budget on LVBench, AdaAlloc's accuracy is less than ~3 points above retrieval-only, or less than ~5 points above uniform sampling.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x361 at 0x1CBE01604A0>

### Image Kind
table

### Caption
Table 9: Component ablation under the 16K visual-token budget. All variants use Qwen3-VL-8B-Instruct with the same final-answering visual-token budget and answerer. Planning & refinement denotes overview-conditioned planning with temporal-memory refinement; variants that use it share the same overview planner, grounding model, and refinement procedure.

### Arxiv Url
https://arxiv.org/abs/2611.09092

### Openreview Url
https://openreview.net/forum?id=3L6GFiwoG6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09092

###  Split
train

---

## Paper 994
### Arxiv Id
2611.09614

### Title
Know What You Need: Efficient Activation Checkpointing

### Authors
['Danyal Ahmed', 'Edouard Oyallon']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Activation checkpointing (AC) saves training memory by discarding intermediate activations in the forward pass and recomputing them during backpropagation, at the cost of up to a third more compute. Because recomputing Transformer linear layers is expensive, practitioners usually use selective AC, which keeps linear-layer outputs in memory and so gives up much of the memory saving. This paper asks whether the recomputation itself can be approximated cheaply without letting errors build up through the backward pass.

### Method
KEAP writes an FFN layer as a sum over its n hidden units (and attention as a sum over heads) and, during the AC recomputation, recomputes only k of the n components. Checkpoints are stored exactly from the full first forward pass, so approximation errors are reset at each checkpoint. Component importance is the l2 norm of each component's output, recorded during the exact forward pass. Three selection rules are compared: Rand-k/n (uniform random k components, rescaled by n/k, unbiased), Opt-k/n (independent Bernoulli sampling with probabilities proportional to the component norms, clipped below at eps = 0.06, rescaled, unbiased), and Top-k/n (deterministically keep the k largest-norm components, no rescaling, biased).

The main experiment trains a Llama-3-style 488M model (hidden 1280, 20 layers, 20 heads, Llama-2 32k tokenizer) from scratch on FineWeb for 9307 steps of 1M tokens (9.76B tokens, Chinchilla-optimal) with Muon, a cosine schedule, and the dense baseline's tuned learning rate. KEAP is applied to FFN layers, attention layers, or both, with selection either per token (token-level) or one mask per batch (batch-level), for k/n in {2/3, 1/3}. The metric is perplexity on a disjoint 25M-token FineWeb held-out set. Baselines are the exact-gradient model (Llama-488M with standard AC) and a smaller FLOP-matched model.

### Claim
With token-level KEAP applied to the FFN layers of a Llama-488M model at k/n = 1/3, Top-k selection reaches held-out perplexity 12.46, compared with 13.66 for Opt-k (norm-proportional sampling) and 14.70 for Rand-k, against 12.03 for exact-gradient training (+3.6% vs. +13.6% and +22.2%).

### Claim Source
Table 1a, page 8

### Metric
Perplexity on a 25M-token held-out FineWeb set (lower is better); ΔPPL is relative to the exact-gradient Llama-488M. Single training run per cell, so no ± is reported.

### Comparison
KEAP Top-1/3 vs. Opt-1/3 vs. Rand-1/3 (token-level, FFN layers), with the same model, data, token budget and learning rate; exact-gradient Llama-488M as reference.

### Falsification Criterion
Under the same setup (or the same comparison at the 134M ablation scale), Top-1/3 does not give clearly lower perplexity than both Opt-1/3 and Rand-1/3 (e.g. its perplexity is within about 1% of Opt-1/3 or higher), or Top-1/3 degrades perplexity by more than about 7% relative to exact training.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1250x1250 at 0x1CBE0160590>

### Image Kind
table

### Caption
Table 1: KEAP performance. We report the perplexity of a Llama-488M model under different AC strategies, using per-token (a) and per-batch (b) granularity during re-computation as described in Sec. 3.3. Δ PPL is the relative perplexity degradation compared to the vanilla baseline. AC-FLOPs denotes the analytic FLOP cost of the targeted FFN and attention-projection computations relative to standard backpropagation for the same modules. (details can be found in App. B).

### Arxiv Url
https://arxiv.org/abs/2611.09614

### Openreview Url
https://openreview.net/forum?id=wUN4mUOlgh

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09614

###  Split
train

---

## Paper 995
### Arxiv Id
2611.09644

### Title
A Separation Principle for Cooperative Multi-Agent Reinforcement Learning

### Authors
['Lucia Pezzetti', 'Nicolas Lanzetti', 'Antonio Terpin', 'Florian Dorfler', 'Giorgia Ramponi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In cooperative fleet problems (delivery vehicles, warehouse robots, drones), many identical agents with independent noisy dynamics must jointly cover a set of targets, so the operator has to decide both which agent goes to which target and how each agent gets there. Classical pipelines assign agents using nominal shortest-path costs, which ignore stochastic delays, while standard multi-agent RL (MAPPO, QMIX, etc.) learns over the joint state-action space, which grows exponentially with the number of agents and does not transfer to other fleet sizes. The paper asks whether the problem can be split into a learned single-agent routing problem plus an assignment step without losing much optimality.

### Method
The paper writes the cooperative problem over probability measures with a terminal optimal-transport cost between the final agent distribution and the target distribution, and proves that the population cost-to-go is upper bounded by an optimal transport problem whose transport cost is the target-conditioned single-agent cost-to-go j_t(s, z) (exact when dynamics are deterministic). SALT turns this into an algorithm: a single shared target-conditioned policy π(a | s, z) and cost-to-go estimate ĵ(s, z) are learned with any single-agent RL algorithm (Q-learning, DDQN, PPO, A2C), pooling all agents' trajectories. During training, agents are assigned to targets at t = 0 by solving a Hungarian assignment with cost ĵ_0 (or randomly with probability α_k, decayed 0.5 → 0.05), and the assignment is kept fixed for the episode. At evaluation, the assignment is recomputed by the Hungarian algorithm at every time step.

Grid-world setup (Section 5.1, Appendix F.1): N = 7 agents, 11 × 30 grid, horizon T = 100, actions {up, down, left, right, stay}; agents start uniformly in the first column and targets are sampled uniformly from the last ten columns. With probability p ∈ {0, 0.1, 0.25} the chosen action is replaced uniformly by one of the other four, with noise drawn independently per agent (individual), shared per state-action pair (local), or shared by all agents (global). Stage cost 1 per step while active; an agent becomes inactive once it reaches its assigned target (SALT) or any unoccupied target (MARL baselines). All methods train for 320,000 episodes (2.24 × 10^8 interactions); all neural methods use two-hidden-layer 64-unit tanh MLPs (SALT-Q has no network; Table 3 lists no hidden size and a 0.25 → 0.02 learning rate), with 5 training seeds, and are evaluated on the same 50 evaluation instances per seed. Baselines are MAPPO, IPPO, HAPPO, QMIX, VDN and mean-field Q-learning (MFQ), which observe relative offsets to all targets and target-availability flags.

### Claim
In the 7-agent stochastic grid world, all four SALT variants have lower average travel time than every MARL baseline in all 9 noise settings; e.g. with individual noise at p = 0.1, SALT-PPO averages 30.2 steps vs. 47.8 for the best baseline (IPPO), and at p = 0.25, 38.3 vs. 55.8 (IPPO).

### Claim Source
Figure 2, page 8 (outcome distributions in Figure 7, page 50; reach rate in Figure 6, page 50)

### Metric
Average travel time to targets in environment steps, lower is better; each cell is the arithmetic mean of 250 outcomes (50 evaluation rollouts × 5 training seeds). No ± is reported for travel time; Figure 7 shows boxplots (IQR, min-max) of the pooled outcomes.

### Comparison
SALT-Q / SALT-DDQN / SALT-PPO / SALT-A2C vs. MAPPO, IPPO, HAPPO, QMIX, VDN, MFQ, same environment, episode budget, training seeds and evaluation instances

### Falsification Criterion
Re-running the grid world (N = 7, 11 × 30, T = 100, 320k episodes, 5 seeds), the best SALT variant's mean travel time is not clearly below the best MARL baseline's (e.g. gap under ~5 steps, or overlapping IQRs) at p = 0.1 or p = 0.25 under individual noise.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x555 at 0x1CBE0160680>

### Image Kind
figure

### Caption
Figure 2: Average travel time to targets as a function of noise probability p under individual, local, and global noise. Cells show the pooled arithmetic mean over 50 evaluation rollouts from each of 5 independently trained policies. Figure 7 shows the corresponding distributions. Brighter cells indicate worse relative performance. SALT variants consistently outperform standard MARL baselines.

### Arxiv Url
https://arxiv.org/abs/2611.09644

### Openreview Url
https://openreview.net/forum?id=mrNoBqs1mU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09644

###  Split
train

---

## Paper 996
### Arxiv Id
2611.09655

### Title
Decoupled Mode Connectivity for Base-to-Novel Generalization in Vision-Language Models

### Authors
['Imad-Eddine Marouf', 'khalid OUBLAL', 'Enzo Tartaglione', 'Stéphane LATHUILIÈRE']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Prompt learning adapts CLIP to a downstream task by learning a few context vectors on few-shot data from 'base' classes. Training on base classes tends to weaken CLIP's zero-shot ability on unseen 'novel' classes. Methods therefore add regularizers to a single prompt, such as a cosine pull toward CLIP's hand-crafted text features or MergeTune's linear-mode-connectivity path. The paper argues that putting both the cross-entropy and the regularizer on one prompt forces a compromise. It claims the base-to-novel harmonic mean (HM) improves when each objective gets its own prompt.

### Method
Decoupled Mode Connectivity (DMC) replaces MergeTune's continued-training stage. It starts from a CoOp (or KgCoOp/MMA) prompt fine-tuned on 16-shot base-class data and trains two prompts, both initialized from that checkpoint. The specialization prompt gets cross-entropy plus a 'Visual Anchor' KL term, which matches CLIP's zero-shot class-similarity distribution for each image (temperature 2). The generalization prompt gets only the cosine regularizer toward CLIP's zero-shot text features. A corridor loss applies cross-entropy to a re-normalized interpolation of the two prompts' text features, with alpha sampled from U[0,1] at each step. Loss weights are lambda_gen = 8, lambda_VA = 0.5 and beta = 4. Learning rate and epochs follow MergeTune's defaults, and the main table uses batch size 32.

At test time, the two text-feature matrices are merged once with alpha = 0.20, which was selected on Flowers102 and Caltech101. Evaluation follows the standard CLIP ViT-B/16 base-to-novel protocol: classes are split in half, there are 16 shots per base class, and the metric is the HM of base and novel test accuracy. MergeTune is run from the same checkpoint and evaluated at its final prompt, while DMC is evaluated at its best base-validation checkpoint. Both use 3 seeds.

### Claim
On StanfordCars base-to-novel generalization with a CoOp-initialized CLIP ViT-B/16, DMC reaches HM 75.21 ± 0.10 versus 73.38 ± 0.37 for MergeTune from the same checkpoint (+1.83 HM, 3 seeds).

### Claim Source
Table 4, page 16 (Appendix A); the same seed means are in Table 1, page 8

### Metric
Harmonic mean of base and novel top-1 accuracy (%), higher is better; ± is sample standard deviation over 3 seeds

### Comparison
CoOp + DMC (alpha = 0.20) vs. CoOp + MergeTune, both continued from the same fine-tuned CoOp checkpoint

### Falsification Criterion
With 3 seeds each, the mean HM of CoOp+DMC on StanfordCars is not above CoOp+MergeTune by more than the combined seed std, i.e. the gain is below about 0.5 HM or reverses.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x583 at 0x1CBE0160770>

### Image Kind
table

### Caption
Table 4: Seed variability for every row we trained ourselves: HM mean ± sample standard deviation over 3 seeds (DMC at α = 0.20; MERGETUNE at its final prompt). Per-cell companion to Table 1, which reports the same runs as means. Cells with σHM > 1 are bold and flagged as seed-fragile.

### Arxiv Url
https://arxiv.org/abs/2611.09655

### Openreview Url
https://openreview.net/forum?id=k6ybSN5XjO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09655

###  Split
train

---

## Paper 997
### Arxiv Id
2611.09715

### Title
Intent-Aware Caching for Efficient LLM Serving

### Authors
['Kazi Hasan Ibn Arif', 'JinYi Yoon', 'Dimitrios S Nikolopoulos', 'Hans Vandierendonck', 'Deepu John', 'Bo Ji']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM serving systems use prefix caching: they keep the key-value (KV) states of previous conversation prefixes in GPU memory and reuse them when a later request starts with the same tokens, which skips redundant prefill and lowers time-to-first-token. In multi-turn chat, a cached prefix is only useful if the user sends another turn, and the delay before that turn varies widely, so the eviction policy decides how much reuse is actually achieved under limited GPU memory. Standard policies (LRU, LFU, GDSF) use only recency, frequency and size, and the learned policy LPC predicts only whether a conversation will continue; both leave a large gap to offline oracle policies that know future arrivals.

### Method
IAC assigns each request a workload state (i, t): an intent i from 30 categories, predicted by a 3-layer MLP head on frozen multilingual-e5-large-instruct embeddings of the last up-to-four user queries, and the turn index t. From a log of recent conversations (in the main evaluation, the 40K conversations preceding the test trace) it estimates for each state the continuation probability P(t+1 | i, t) = C(i, t+1)/C(i, t) and a log-normal fit to the inter-turn delay, whose median M_{i,t} = exp(mu_{i,t}) is used as the reuse window. Unseen states get P = 0.5 and M = 150 s.

Eviction mimics the size-aware oracle TB+S. Each RadixTree leaf v in SGLang gets the priority tuple (1[age_v < M_{i_v,t_v}], P(t_v+1 | i_v, t_v), size_v), compared lexicographically, and the lowest-priority leaf is evicted. Baselines LRU, LFU, GDSF and LPC (trained on the same 40K-conversation split) and the TB+S oracle are run on the same replay of the next 10K ShareChat conversations, with original intra-conversation inter-turn delays, Poisson arrivals of new conversations, and a fixed KV-cache capacity in tokens. Cache hit rate is the number of input tokens served from cache divided by all input tokens.

### Claim
On the ShareChat replay trace at a 140K-token cache capacity, IAC achieves a 34.6% cache hit rate vs. 18.8% for LPC and 12.2% for LRU, and IAC is above every online baseline at all four capacities (80K-170K tokens).

### Claim Source
Figure 6a (ShareChat panel), page 8; numbers stated in Section 5.1

### Metric
Token-weighted cache hit rate (cached input tokens / total input tokens), higher is better; single replay per setting, no error bars or seeds reported. Values other than 140K are read off the plot and approximate.

### Comparison
IAC vs. LRU, LFU, GDSF and LPC (strongest online baseline) on the same ShareChat replay trace and cache capacity; TB+S oracle as upper bound

### Falsification Criterion
Replaying the ShareChat test trace (conversations 40K-50K by timestamp) at 140K-token capacity, IAC's hit rate is not clearly above LPC's (e.g. the gap shrinks below ~5 percentage points), or IAC falls below LPC at any of the 80K-170K capacities.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x522 at 0x1CBE0160920>

### Image Kind
figure

### Caption
Figure 6: Cache hit rate of IAC vs. the baselines. (a) On WildChat and ShareChat, two real workloads with original timestamps, IAC achieves the highest cache hit rate among online policies at every cache capacity. (b) On ShareGPT with synthetic Poisson arrival rates λ (new conversations per sec.), IAC consistently outperforms the online baselines even as higher λ increases cache contention.

### Arxiv Url
https://arxiv.org/abs/2611.09715

### Openreview Url
https://openreview.net/forum?id=gebB3q0INK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09715

###  Split
train

---

## Paper 998
### Arxiv Id
2611.09882

### Title
FlowMoP: Stochastic Multi-Person Motion Prediction

### Authors
['Aadya Agrawal', 'Ho Kei Cheng', 'Alex Schwing']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multi-person 3D motion prediction forecasts the future body poses and global positions of several interacting people from a short observed history. Human motion is multi-modal (a person can turn, stop or keep walking), but most multi-person predictors are deterministic and output a fixed set of candidates per person. Benchmarks such as CMU-Mocap (UMPM) and 3DPW score methods by the best of 6 predictions per agent, so a generative model that samples a full predictive distribution can be compared directly against these deterministic predictors.

### Method
FlowMoP is a conditional flow-matching model for each focal agent. It splits motion into a global hip trajectory and root-relative joint offsets, in an agent-centric frame translated (not rotated) to the last observed hip position. The future is represented by clamped cubic B-spline control points (Ct = 8 for trajectory, Cp = 24 for pose on CMU-Mocap, for a 50-frame horizon); noise is sampled in control-point space, and a linear interpolant is trained to predict the velocity. A dual-stream transformer (L = 8 blocks, D = 256, adaLN timestep conditioning) runs self-attention over the fixed past tokens, while future tokens attend to the concatenation of past and future tokens. The loss is a frame-space velocity MSE (control-point velocities projected through the spline basis B, with exponentially increasing weights on later frames) for trajectory and pose, plus a final-frame joint-position loss on the one-step clean estimate, with weights 1, 5 and 0.5. Training uses AdamW at lr 1e-4 with a cosine schedule, logit-normal t sampling, context drop and data augmentation.

At inference, K = 100 noise draws are each integrated with 10 Euler steps, and the proposals are reduced to K' = 6 with weighted k-means on last-frame joint positions (cluster medoids are returned). Evaluation follows the T2P protocol: CMU-Mocap (UMPM) uses 3 agents, 15 joints, 1.0s observed and 2.0s predicted. Metrics are best-of-6 JPE (absolute joint error), APE (root-relative pose error) and FDE (final root error), all in mm.

### Claim
On CMU-Mocap (UMPM) at the 2.0s horizon, FlowMoP's best-of-6 errors are lower than those of EMPMP (re-run by the authors under the same protocol): JPE 237.4 vs 250.4 mm, APE 128.6 vs 146.5 mm, and FDE 159.3 vs 171.6 mm.

### Claim Source
Table 2, page 7

### Metric
Best-of-6 JPE, APE and FDE in mm at 1.0s and 2.0s (lower is better). Single numbers; no seeds, std or confidence intervals are reported.

### Comparison
FlowMoP (K = 100 proposals reduced to 6) vs. EMPMP* (recomputed by the authors) and DuMMF* (recomputed stochastic baseline); T2P, MRT, TBIFormer and JRT are also listed

### Falsification Criterion
A retrained FlowMoP does not beat a retrained EMPMP on CMU-Mocap 2.0s JPE and APE under the best-of-6 protocol, or the gap shrinks to within the run-to-run spread across several training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x433 at 0x1CBE0160980>

### Image Kind
table

### Caption
Comparison of best-of-6 JPE, APE, and FDE metrics (in mm) at different time horizons on CMU-Mocap (UMPM) and 3DPW datasets. Lower values are better (↓), with the best results shown in bold. An asterisk (∗) denotes models we recomputed for this setup.

### Arxiv Url
https://arxiv.org/abs/2611.09882

### Openreview Url
https://openreview.net/forum?id=jsxeyIiDBe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09882

###  Split
train

---

## Paper 999
### Arxiv Id
2611.09928

### Title
MAGE: Towards Generalizable Multi-timescale EEG Representations

### Authors
['Tuan-Kiet Doan', 'Van Chien Nguyen', 'Trung-Hieu Tran', 'Quang Hung Pham', 'Ngoc-Son Vu', 'Huy Phan', 'Phi Le Nguyen', 'Duc-Han LE', 'Nikola Simidjievski', 'Van-Tam Nguyen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
EEG foundation models (LaBraM, BIOT, EEGPT, CBraMod, CSBrain) are pretrained self-supervised on large unlabeled EEG corpora and then adapted to tasks such as motor imagery, emotion recognition, sleep staging and abnormality detection. Nearly all of them cut the signal into fixed-length patches. A short patch resolves fast transients but not slow oscillations, and a long patch does the reverse, while different tasks depend on different frequency bands (mu/beta rhythms for motor imagery, delta waves for sleep). The paper asks whether a foundation model that tokenizes at several timescales and learns how to weight them per input generalizes better across tasks.

### Method
MAGE tokenizes each EEG sample (19 channels, 200 Hz) into non-overlapping patches of 50, 100 and 200 samples (250 ms, 500 ms, 1 s); each patch is embedded with a temporal 1D-conv branch plus an FFT-magnitude linear branch. A 6-layer encoder (hidden dim 64, 4 heads, ~0.6M parameters) applies, at each timescale, temporal attention within each channel (with RoPE) followed by spatial attention across channels and an FFN. A small Aggregator (1D-conv temporal branch plus FFT magnitude/phase conv branches, then an MLP and softmax) outputs one weight per timescale; Gaussian noise (std 0.3) is added to its logits during training to avoid collapse onto one scale. Pretraining follows EEGPT: a student-teacher (EMA) alignment loss on 70%-masked tokens plus a reconstruction loss whose output is the aggregator-weighted sum of per-scale linear decoders (lambda_rec = 5, lambda_align = 1), on a 500-hour subset of TUEG (TUAB excluded), 50 epochs, AdamW lr 1e-4, batch 64, about 8 hours on one A100 40GB.

Downstream, the pretrained encoder is frozen; a conv layer maps the dataset's channels to 19, and the tokenization module, aggregator and one classification head per timescale are trained, with the prediction being the aggregator-weighted sum of per-scale heads (noise off at test time). Baselines use their published pretrained checkpoints with frozen encoders, training patch embedding (and channel conv where needed) plus a classifier head; Medformer is a supervised multi-scale model. For PhysioNet-MI (109 subjects, 4-class motor imagery, 64 channels, 4 s trials, high-pass 0.3 Hz, resampled to 200 Hz, per-channel z-score), the official evaluation set is the test set and the train set is split into 5 folds with a different validation set each time; results are mean ± std over the 5 runs.

### Claim
On PhysioNet-MI 4-class motor imagery with frozen pretrained encoders (Medformer, the supervised baseline, excepted), MAGE (0.6M parameters) reaches 62.31 ± 0.63 balanced accuracy and 49.78 ± 0.83 Cohen's kappa, versus 59.96 ± 0.86 and 46.66 ± 1.16 for the best baseline CSBrain (8.9M) and at most 57.64 for all other models.

### Claim Source
Table 1, page 7

### Metric
Balanced accuracy and Cohen's kappa in % (higher is better); weighted F1 also reported. ± is std over 5 runs with different train/validation partitions of the PhysioNet-MI training subjects (fixed test set), not over pretraining seeds.

### Comparison
MAGE vs. Medformer, LaBraM, BIOT, EEGPT, CBraMod and CSBrain, all re-run by the authors under the same frozen-encoder protocol and subject splits

### Falsification Criterion
Pretraining MAGE as described and running the PhysioNet-MI 5-fold protocol, MAGE's balanced accuracy does not exceed CSBrain's (run with its published checkpoint under the same protocol) by more than about one fold std (~1 point), or MAGE falls below ~60% balanced accuracy.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x722 at 0x1CBE0160B30>

### Image Kind
table

### Caption
Table 1: Comparison of MAGE with existing foundation models across various downstream tasks, metrics, and test subjects. Numbers under model names indicate parameter sizes in millions (M). MAGE achieves a highest average ranking among all models. Bold indicates the best result, and underlined indicates the second best. The average rank is calculated across all metrics.

### Arxiv Url
https://arxiv.org/abs/2611.09928

### Openreview Url
https://openreview.net/forum?id=cBtjuprKBt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09928

###  Split
train

---

## Paper 1000
### Arxiv Id
2611.09980

### Title
Preconditioned Implicit Midpoint Langevin Sampling for Non-Smooth Bayesian Imaging

### Authors
['Sichen Wang', 'Zhipeng Lu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Bayesian imaging problems such as deblurring have posteriors exp(-f(x) - g(x)) with a badly conditioned smooth data term f (condition numbers around 1e5 or more at 256x256) and a non-smooth prior g such as total variation. Unadjusted Langevin samplers mix in a number of steps that grows with the condition number. Preconditioning with M close to the Hessian of f should fix this, but the explicit Euler discretisation used by preconditioned ULA/MYULA inflates the stationary variance of a mode by 1/(1 - delta*l/2) exactly at the large preconditioned steps that make it fast. The paper proposes an implicit-midpoint discretisation, which is exact on Gaussians at any step size, combined with preconditioning and an M-norm Moreau envelope for the non-smooth prior.

### Method
P-IMLA_lambda updates X_{n+1} = -X_n + 2 prox^M_{(delta/2) U_lambda}(X_n + sqrt(2 delta)/2 M^{-1/2} xi_n), where U_lambda = f + g^{lambda,M} uses the Moreau envelope of g taken in the M-norm. For deconvolution with a Gaussian blur and periodic boundaries, f and M = H are Fourier-diagonal. The proximal step is solved by Picard iteration (K_P = 30), with the inner M-norm TV proximal computed by 2-block ADMM (K_in = 50, rho_a = 200). A cheaper variant, JP-IMLA, replaces the nested solve with one ADMM on the joint proximal; it gives SSE within 0.7% at ~60x lower per-iteration cost.

Setup: 256x256 phantom, Gaussian blur sigma_blur = 2.0, noise sigma = 0.05 (kappa_f = 4e5), anisotropic TV with rho_TV = 0.3, Moreau lambda = 5e-3 (kappa_eff^lambda = 201), M = H. P-IMLA_lambda runs N = 2,000 iterations with delta = 0.141. The comparator SP-MYULA runs X_{n+1} = X_n - delta M^{-1} grad U_lambda(X_n) + sqrt(2 delta) M^{-1/2} xi_n on the same smoothed target for N = 2e5 iterations at its largest stable step (delta = 9.45e-3); MYULA and SK-ROCK are also run. All chains start at X0 = 0 with no burn-in, and the posterior mean is averaged over the whole run. The metric is SSE = ||x_bar_c - x*||^2 of each chain's posterior mean against the ground-truth image, averaged over chains (± SE).

### Claim
On 256x256 TV-regularised Gaussian deconvolution, P-IMLA_lambda with 2,000 iterations gives a posterior-mean SSE 3.5-4.0x lower than preconditioned explicit-Euler SP-MYULA with 200,000 iterations on the same Moreau-smoothed target: geometric phantom 855.22 ± 0.66 vs. 3,432.0 ± 1.0, Shepp-Logan 1,013.99 ± 0.81 vs. 3,525.6 ± 1.0, cameraman 890.24 ± 1.19 vs. 3,460.4 ± 2.0. Unpreconditioned MYULA does not mix (SSE ~1e9).

### Claim Source
Table 4, page 10 (geometric-phantom details in Table 3, page 9)

### Metric
per-chain posterior-mean SSE ||x_bar - x*||^2 against ground truth (lower is better), averaged over chains, ± standard error across chains (8 chains geometric, 4 chains Shepp-Logan and cameraman); includes the cold-start transient

### Comparison
P-IMLA_lambda (implicit midpoint, preconditioned, N = 2,000) vs. SP-MYULA (explicit Euler, same preconditioner and smoothed target, N = 2e5); MYULA and SK-ROCK as unpreconditioned references

### Falsification Criterion
With the stated settings, SP-MYULA at its largest stable step and 2e5 iterations reaches a posterior-mean SSE within ~20% of P-IMLA_lambda's on any of the three phantoms, or P-IMLA_lambda's SSE is not clearly below SP-MYULA's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x241 at 0x1CBE0160B90>

### Image Kind
table

### Caption
Table 4: Cross-phantom matched-budget SSE (geometric: 8 chains; Shepp-Logan, cameraman: 4 chains; ± SE; ours N = 2,000, baselines N = 2×10^5). MYULA SSE ~10^9 on all three.

### Arxiv Url
https://arxiv.org/abs/2611.09980

### Openreview Url
https://openreview.net/forum?id=6vWdtoSoVB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.09980

###  Split
train

---
