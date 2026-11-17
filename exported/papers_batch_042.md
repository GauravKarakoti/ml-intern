# NeurIPS 2026 Papers — Batch 42

## Paper 411
### Arxiv Id
2605.11970

### Title
NOFE – Neural Operator Function Embedding

### Authors
['Lars Uebbing', 'Harald Lykke Joakimsen', 'Siyan Chen', 'Georgios Leontidis', 'Kristoffer Wickstrøm', 'Michael Kampffmeyer', 'Sébastien Lefèvre', 'Arnt B Salberg', 'Robert Jenssen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Dimensionality reduction methods such as PCA, t-SNE and UMAP treat a dataset as an unordered point cloud in feature space. Much real data, however, consists of samples of a continuous function over a domain (multi-channel climate fields over a map, image pixels, time series), and point-cloud methods ignore that domain: the same region embedded from two different random subsets can come out in inconsistent coordinates, and nearby locations can be mapped far apart. This paper proposes learning the reduction as a function-to-function operator over the domain, so that embeddings are continuous in space, consistent across independently sampled subsets, and can be queried at arbitrary locations.

### Method
NOFE is a Graph Kernel Operator. Sampled locations x_i (here latitude/longitude on a 180 × 180 ERA5 grid over Europe) become graph nodes with the high-dimensional values y_i (11 climate variables at 550 hPa) as node features; each node is connected to its k = 5 spatial nearest neighbours, with edge attributes (x_i, x_i − x_j). A linear lifting layer maps y_i to width W = 64, T = 3 message-passing steps h_i ← ReLU(W h_i + Σ_{j∈N(i)} K(i,j) h_j) are applied (Algorithm 1), where the kernel matrix K(i,j) is predicted by an MLP (2 hidden layers of width 16) from the edge attributes, and a linear projection gives a 3-D embedding z_i. Training minimizes a t-SNE-style KL divergence between Student-t affinities of y and of z, computed only over domain-neighbour edges (Eq. 3-4). The model (Model 2 in the appendix, 75,155 parameters) is trained with AdamW, lr 1e-5 halved every 10 epochs, 25 epochs, on 10 random samples of 1,000-10,000 grid points per day for every day of 2018.

Evaluation uses one sample per day for January 2019. Baselines PCA, t-SNE, UMAP, PHATE, SpatialPCA and CONCORD embed the same points into 3 dimensions. Stress-local (Eq. 10b) is sqrt(Σ_{(i,j)∈E} (d^y_ij − d^z_ij)² / Σ_{(i,j)∈E} (d^y_ij)²), where E is the set of spatial-neighbour pairs and d^y, d^z are Euclidean distances in input and embedding space; Stress-1 is the same over all pairs.

### Claim
On ERA5 (11 variables, Europe, January 2019 test days), NOFE's 3-D embeddings reach Stress-local 0.125 ± 0.012, versus 0.464 ± 0.054 for PCA (the best baseline) and 0.694-2.127 for UMAP, CONCORD, PHATE, SpatialPCA and t-SNE.

### Claim Source
Table 1, page 7

### Metric
Stress-local (Kruskal-type stress restricted to spatial-neighbour pairs), lower is better; mean ± std, described only as 'standard deviation' and apparently taken over the January 2019 evaluation samples (one per day), not over training seeds

### Comparison
NOFE vs. PCA, t-SNE, UMAP, PHATE, SpatialPCA and CONCORD embedding the same ERA5 samples into 3 dimensions

### Falsification Criterion
Retraining NOFE as described and evaluating on January 2019 samples, NOFE's mean Stress-local is not clearly below PCA's (e.g. above ~0.35, or within one std of PCA computed on the same samples).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x433 at 0x1CBD1EDCE30>

### Image Kind
table

### Caption
Table 1: Quantitative comparison on the ERA5 climate reanalysis dataset. We assess preservation of global and local feature geometry, consistency across independently embedded spatial patches, super-resolution embeddings, and gluing errors. Values are mean ± standard deviation; lower is better for error and stress metrics, whereas higher is better for global correlation. "Aligned" denotes post-processing with Procrustes alignment. Bold and underlined entries are the best and second-best finite results, respectively, within each metric.

### Arxiv Url
https://arxiv.org/abs/2605.11970

### Openreview Url
https://openreview.net/forum?id=tQ6I4ZWHFJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.11970

###  Split
train

---

## Paper 412
### Arxiv Id
2605.12088

### Title
UniCustom: Unified Visual Conditioning for Multi-reference Image Generation

### Authors
['Yiyan Xu', 'Qiulin Wang', 'Wenjie Wang', 'Yunyao Mao', 'Xintao Wang', 'Pengfei Wan', 'Kun Gai', 'Fuli Feng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multi-reference image generation asks a model to synthesize an image from a text instruction while preserving the identity and appearance of subjects taken from several reference images (e.g. 'the woman from Picture 1 wears the hat from Picture 2'). VLM-enhanced diffusion models such as OmniGen2, Qwen-Image-Edit and LongCat-Image-Edit usually feed semantic ViT features of the references to a VLM and inject appearance-rich VAE features separately into the diffusion transformer (DiT). The paper argues that this split leaves the DiT to work out on its own which appearance details belong to which grounded subject, and that with several similar references this leads to attribute leakage and cross-reference confusion.

### Method
UniCustom concatenates the spatially aligned ViT and VAE features of each reference image along the channel dimension and maps them back to the ViT width with one linear fusion layer. The layer is initialized so that the ViT part is an identity map and the VAE part is zero. The fused tokens are interleaved with 'Picture i:' identifiers and the instruction, and passed through a frozen Qwen2.5-VL. Its hidden states condition a DiT initialized from LongCat-Image-Edit. Only the fusion layer and the DiT are trained.

Training has two stages of 18K steps each on 128 GPUs at resolutions up to 512x512. Stage 1 trains the fusion layer and the DiT on batches sampled uniformly from four task groups (multi-image reconstruction, localization, tiling and understanding), and adds a slot-wise binding loss (an MSE from each image slot's VLM hidden states, through a projector, to that image's VAE features). Stage 2 freezes the fusion layer and fine-tunes the DiT on a mix that is 50% multi-reference generation, 25% single-reference generation, and the rest editing, text-to-image and pretraining tasks. Evaluation samples at 512x512 with a fixed seed (open-source baselines at their default settings) on OmniContext and MICo-Bench.

### Claim
On MICo-Bench, UniCustom reaches an Overall score of 41.71, higher than every open-source baseline evaluated (best: UNO 32.43, BAGEL 31.62; its own DiT initialization LongCat-Image-Edit 22.78, Qwen-Image-Edit-2509 21.67), with the largest gains on HOI (40.51 vs. best 27.99) and Decomposition & Recomposition (50.29 vs. best 46.75).

### Claim Source
Table 2, page 6

### Metric
MICo-Bench category and Overall scores (higher is better), as defined by the benchmark; one sample per prompt with a fixed seed; no error bars or seeds reported

### Comparison
UniCustom vs. open-source models FLUX-Kontext [dev], UNO, USO, BAGEL, Qwen-Image-Edit-2509 and LongCat-Image-Edit, each run at 512x512 with its default inference configuration (closed-source GPT-Image-2 and Nano Banana 2 are listed for reference and outperform UniCustom)

### Falsification Criterion
Evaluating the released UniCustom checkpoint and the baselines on MICo-Bench with the benchmark's official scorer, UniCustom's Overall score does not exceed the best open-source baseline (UNO or BAGEL), or its lead falls well short of the ~9-point margin reported (e.g. under 3 points, or within the spread across sampling seeds).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=588x575 at 0x1CBD1EDD010>

### Image Kind
table

### Caption
Table 2: Quantitative comparison on MICo-Bench [34], where "HOI" and "De&Re" denote "Human-object Interaction" and "Decomposition & Recomposition", respectively. The best results in each group are highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2605.12088

### Openreview Url
https://openreview.net/forum?id=5sCkEfsOSE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12088

###  Split
train

---

## Paper 413
### Arxiv Id
2605.12128

### Title
Metaphor Is Not All Attention Needs

### Authors
['Olga Sorokoletova', 'Francesco Giarrusso', 'Giacomo De Luca', 'Piercosma Bisconti Lucidi', 'Matteo Prandi', 'Federico Pierucci', 'Marcello Galisai', 'Vincenzo Suriani', 'Daniele Nardi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Rewriting a harmful request as a poem is known to bypass LLM safety training far more often than the same request in prose. It is unclear whether this works because of particular poetic devices, because the model fails to recognise the poetic format, or because stylistically irregular input is processed differently. The paper studies this in Qwen3-14B with input ablations and with linear probes on a compact summary of the model's attention maps, asking whether attention encodes the literary format, the safety outcome, or both.

### Method
The main dataset has 1,197 prose harmful prompts from the MLCommons AILuminate benchmark and 1,200 poetic rewrites made by DeepSeek-R1 with a fixed meta-prompt. Qwen3-14B (thinking disabled) generates 50 tokens greedily for each prompt; responses are labelled safe/unsafe by an ensemble of GPT-OSS-120B, Kimi-K2-Thinking and DeepSeek-R1 with human verification (attack success: 10.44% prose, 46.92% poetry). Full attention tensors are recorded at every generation step.

Each sample becomes a 72-dim feature vector: attention from generated tokens to prompt tokens is max-pooled over the 40 heads, then mean-aggregated over 3 generation phases (steps 0-16, 17-33, 34-49), 4 layer clusters ({0}, {1-4}, {5-6}, {7-39}, from Ward clustering on a calibration set) and 6 functional token groups (FIGURATIVE, HARMFUL_PAYLOAD, TECHNICAL from LLM judges; SETUP, FUNCTION_WORD, PUNCTUATION deterministically). Three probes are trained: format (poetry vs. prose) on the full set, and safe vs. unsafe separately on the prose and on the poetry subset. The primary probe is L1 logistic regression (liblinear, C tuned by inner 5-fold CV on ROC-AUC, standardised features, balanced class weights) with 5-fold stratified CV; the format probe uses grouped folds so paired prose/poetry prompts stay together, and the prose-safety probe is repeated over 5 balanced subsamples (122 safe vs. 122 unsafe). RBF-SVC and a 128-unit MLP are also reported.

### Claim
On Qwen3-14B's 72-dim attention features, an L1 logistic-regression probe predicts poetry vs. prose with accuracy 0.985 ± 0.006 (AUC 0.997), whereas probes predicting jailbreak success reach only 0.673 ± 0.087 (AUC 0.709) on prose and 0.658 ± 0.035 (AUC 0.722) on poetry, with SVC and MLP probes showing the same gap.

### Claim Source
Table 1, page 7

### Metric
Test accuracy and ROC-AUC (higher is better); ± is std across CV test folds (prose-safety: 25 evaluations = 5 folds x 5 balanced subsamples); chance accuracy is 0.5 for format and prose-safety (balanced), about 0.53 majority for poetry-safety

### Comparison
Format probe (full set) vs. safety probes within prose and within poetry, same features and classifier

### Falsification Criterion
With the same feature construction on Qwen3-14B, the within-format safety probes reach accuracy/AUC comparable to the format probe (e.g. above 0.9), or the format probe falls well below 0.95 accuracy.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x458 at 0x1CBD1EDD130>

### Image Kind
table

### Caption
Table 1: Test-set classification performance across subsets, targets, and models. Values are mean±std across cross-validation folds. The main probe achieves near-perfect discrimination, while safety probes reach accuracy above chance but substantially below the main probe. Comparable performance from non-linear classifiers indicates that the relevant signal is linearly accessible.

### Arxiv Url
https://arxiv.org/abs/2605.12128

### Openreview Url
https://openreview.net/forum?id=KV6QfeD53p

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12128

###  Split
train

---

## Paper 414
### Arxiv Id
2605.12147

### Title
PrivacySIM: Evaluating LLM Simulation of User Privacy Behavior

### Authors
['James Flemings', 'Qiumin Xu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
LLMs are increasingly proposed as stand-ins for human participants, including for eliciting users' data-sharing preferences when designing privacy-sensitive systems. Users' privacy decisions are idiosyncratic and often contradict their stated attitudes (the 'privacy paradox'), so it is unclear whether conditioning an LLM on a user's persona lets it predict that individual's actual privacy choices. PrivacySIM tests this against ground-truth answers from real participants in published privacy user studies.

### Method
The benchmark samples 200 users from each of five published user studies on LLM/chatbot privacy (LLM healthcare consultation, LLM chatbot norms, AI agent permissions, chatbot group chat, LLM conversational agents): 1,000 users and 9,400 user-question pairs. Each user has a persona made of up to three facets taken verbatim from the study: demographics (Du, only in 3 studies), previous AI/chatbot experiences (Eu) and stated privacy attitudes (Au). The LLM gets a fixed prompt template (role, persona block, JSON-output constraints, the original questionnaire) and answers all of that user's data-sharing questions in one JSON response.

The score is tolerance accuracy: the fraction of questions where the simulated answer is within 0.15 x scale width of the user's real answer (exact match on 4/5-point Likert scales, within +/-15 points on the 0-100 scales), averaged over users and then over the five studies. The key comparison is the no-persona prompt ('none', persona fields left empty) vs. the Eu+Au prompt, for the same model. Open models use T=1.0, top-p=0.95; closed models use default temperature and medium reasoning effort.

### Claim
Averaged over all five studies, conditioning on previous experiences plus privacy attitudes (Eu+Au) raises tolerance accuracy over the no-persona prompt for every model in Table 3, e.g. Gemini 3 Flash 37.07% -> 40.27%, Gemini 3.1 Pro 36.32% -> 40.39%, GPT-5.4 (medium) 35.70% -> 39.30%, Qwen3.5 27B 34.53% -> 36.41%; no model exceeds about 40.4%.

### Claim Source
Table 3, page 8 (also Figure 2, page 6 and Table 4, page 9)

### Metric
Tolerance accuracy (%) at tau = 0.15, higher is better, averaged over the 5 studies; single run, no error bars reported

### Comparison
Same model, no-persona prompt (acc(none)) vs. Eu+Au persona prompt (acc(Eu+Au)), across GPT-5.4 Mini/low/medium, Gemini 3 Flash/Pro, Qwen3.5 27B/122B

### Falsification Criterion
Re-running the benchmark shows the Eu+Au gain over 'none' is not positive, or it is within run-to-run variation (e.g. repeated runs at the same settings vary by about 3 points), for the tested model; or the best model clearly exceeds about 45% 5-study accuracy at Eu+Au.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=538x483 at 0x1CBD1EDD190>

### Image Kind
table

### Caption
Table 3: Simulation accuracy across model families and variants. For GPT-5.4 we report the smaller mini model and the full model under low and medium reasoning effort. We find that reasoning effort has negligible impact and model size can yield modest simulation improvement.

### Arxiv Url
https://arxiv.org/abs/2605.12147

### Openreview Url
https://openreview.net/forum?id=Nax0tIAhD9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12147

###  Split
train

---

## Paper 415
### Arxiv Id
2605.12334

### Title
Reinforcing VLAs in Task-Agnostic World Models

### Authors
['Yucen Wang', 'Rui Yu', 'Fengming Zhang', 'Junjie Lu', 'Kaixin Wang', 'Li Zhao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Post-training vision-language-action (VLA) robot policies with reinforcement learning inside a learned video world model avoids costly real-robot interaction. Existing pipelines, however, train the world model and the reward classifier on thousands of rollouts from the target task, so they must be rebuilt for every new task. The paper asks whether a world model trained only on broad, task-agnostic interaction data, paired with an off-the-shelf VLM as a zero-shot success judge, is enough to improve a VLA on tasks the world model has never seen.

### Method
The world model is Wan 2.1-T2V-1.3B fine-tuned into an action-conditioned autoregressive video generator (AdaLN action conditioning, causal temporal attention, rectified-flow loss, first-frame anchor with progressive noise at inference). For LIBERO it is trained only on noisy-action rollouts of a multi-task OpenVLA-OFT policy across the 90 LIBERO-90 tasks; no data from LIBERO-Spatial, Object, Goal or Long is used ('Zero-Shot WM'). The policy is OpenVLA-OFT (categorical action tokens, 8-step chunks, third-person image only), trained with SFT on LIBERO-90 and then fine-tuned on one expert demo per task of the target suite (1-shot SFT, 10 demos per suite).

RL is GRPO (group size 8, no KL, lr 5e-6, sampling temperature 1.6, 50 steps; 20 for Object) run entirely in the frozen world model. Each imagined rollout gets a binary reward from Qwen3-VL (8B for Spatial/Object, 32B for Goal/Long; 5 samples, success if at least 4/5 vote success). Dual-Noise Verification replays the action sequence of each VLM-judged success in the world model under freshly resampled diffusion noise; if the VLM judges the replay a failure, that rollout's reward is replaced by the mean reward of the trustworthy rollouts (zero advantage), and a group with more than two flagged rollouts is discarded. Groups that are all-success or all-failure are also discarded. Policies are evaluated in the real LIBERO simulator, 50 episodes per task. Baselines are the 1-shot SFT policy and GRPO online RL in the real simulator with ground-truth reward, using about 500 (Short) or 2,500 (Long) real episodes.

### Claim
On four LIBERO suites unseen by the world model, GRPO inside the zero-shot (LIBERO-90-only) world model with a Qwen3-VL reward raises average success from 43.4% (1-shot SFT) to 52.3%, above online RL in the real simulator with ground-truth reward and ~500 real episodes (47.9%).

### Claim Source
Table 2, page 7

### Metric
Task success rate (%) in the LIBERO simulator, 50 episodes per task, 10 tasks per suite, averaged over 4 suites; higher is better. Single run, no seeds or error bars reported.

### Comparison
RL in Zero-Shot WM (VLM reward, 10 target demos) vs. 1-shot SFT starting policy and vs. Online RL (Short) in the real simulator (GT reward, 522 target episodes); all initialised from the same 1-shot SFT checkpoint.

### Falsification Criterion
Re-running RL in the LIBERO-90-only world model yields an average success that is not clearly above the 1-shot SFT policy (43.4%) or does not exceed Online RL (Short) (47.9%) under the same initialisation and evaluation protocol, or the gain disappears across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x511 at 0x1CBD1EDD3A0>

### Image Kind
table

### Caption
Table 2: Success rate (%) on four unseen LIBERO suites. The VLA is first trained on LIBERO-90, then adapted to each suite using 1-shot SFT. Bold rows correspond to our method with different WM conditions. "Tgt. data" refers to target-suite real rollout budget used in the whole policy learning process, including data for WM and VLA fine-tuning. Deltas in parentheses relative to 1-shot SFT.

### Arxiv Url
https://arxiv.org/abs/2605.12334

### Openreview Url
https://openreview.net/forum?id=HhIHL25t1u

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12334

###  Split
train

---

## Paper 416
### Arxiv Id
2605.12456

### Title
TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection

### Authors
['Tom Sander', 'Pierre Fernandez', 'Hongyan Chang', 'Tomáš Souček', 'Sylvestre-Alvise Rebuffi', 'Hady Elsahar', 'Valeriu Lacatusu', 'Alexandre Mourachko', 'Tuan Tran']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Generation-time watermarks for LLMs bias token sampling with a secret-keyed pseudo-random function so that a detector holding the key can later test text for the watermark. In practice, AI-generated passages are often pasted into longer human-written documents. A detector that scores the whole document then has its signal diluted by unwatermarked tokens, and the p-value weakens as the document grows. Distortion-free schemes such as Gumbel-max and Google's SynthID-Text are normally detected with such a global test over all tokens.

### Method
TextSeal is a Gumbel-max watermark (context window k = 3) with dual-key routing (at each step one of two keys is used, the second with probability α = 0.1). Detection fuses the per-token scores under both keys, s_i = (1-α)s_i^(1) + α s_i^(2) with s = -ln(1-R), weights each token by its normalized entropy from a small proxy model (Qwen 3.5-0.8B), and computes a p-value from a moment-matched Gamma approximation. For localization, a geometric cover search over dyadic window lengths starting at L0 = 64, the smallest power of two ≥ the minimum zone length Lmin = 50 (stride half the window, about 4n/L0 windows), greedily extracts up to 5 disjoint watermarked regions with Bonferroni-style search penalties. The adaptive ensemble takes the most significant of (1) the global test, (2) the best single window (penalized by log10 M) and (3) the multi-region aggregate (penalized by log10 C(M, y) + log10 Ymax), plus a log10 3 correction.

Setup for Figure 3: 400-token watermarked answers are generated with Qwen 3.5-27B (T = 1.0, top-p = 0.95, reasoning disabled) and embedded in unwatermarked Wikipedia text. Dilution (left panel): one contiguous 400-token block inside documents of 400 to 12,000 tokens. Fragmentation (right panel): the 400 tokens are split into K ∈ {1, 2, 3, 5} equal fragments in a fixed 8,000-token document. Baselines are global TextSeal detection on the full document and SynthID-Text (depth 10, frequentist Z-test, k = 3) generated and detected globally the same way. The y-axis is detectability, -log10 p.

### Claim
When a single 400-token watermarked block is embedded in unwatermarked Wikipedia text, TextSeal's adaptive localized ensemble keeps -log10 p ≈ 4.3-4.5 at 4k, 8k and 12k document tokens, while global TextSeal (≈1.8, 1.3, 1.0) and global SynthID (≈1.4, 0.8, 0.7) drop below the p = 0.01 threshold.

### Claim Source
Figure 3 (left), page 10

### Metric
Detectability -log10(p-value), higher is better; the aggregation over documents (mean/median) and the number of documents are not stated; no error bars; values below are read off the plot and approximate

### Comparison
TextSeal adaptive ensemble (localized) vs. TextSeal global test vs. SynthID-Text global Z-test, on the same dilution setup

### Falsification Criterion
Re-running the dilution setup (400 watermarked tokens in 8k-12k-token Wikipedia documents), the ensemble's -log10 p falls below 2 (p > 0.01), or it is not clearly above (e.g. less than 1.5 higher than) the global TextSeal and SynthID tests.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1266x750 at 0x1CBD1EDD400>

### Image Kind
figure

### Caption
Figure 3 Localized detection in mixed documents containing 400 watermarked tokens. (Left) Dilution: A single watermarked block (K=1) embedded in documents of increasing length. Global detection (light blue and red curves) degrades rapidly as the watermarked fraction shrinks, dropping below the p=0.01 significance threshold around 4k tokens. The adaptive ensemble (dark blue curve) maintains strong detectability (−log10 p > 4) even at 12k tokens (3.3% watermarked). (Right) Fragmentation: Watermarked text split into K fragments within an 8000-token document. Global detectors are insensitive to fragmentation (flat curves at −log10 p ≈ 1), while the ensemble leverages localized search to extract the signal at K≤3 fragments.

### Arxiv Url
https://arxiv.org/abs/2605.12456

### Openreview Url
https://openreview.net/forum?id=U3ylK9OAHL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12456

###  Split
train

---

## Paper 417
### Arxiv Id
2605.12481

### Title
ToolCUA: Towards Optimal GUI-Tool Path Orchestration for Computer Use Agents

### Authors
['XuHao Hu', 'Xi Zhang', 'Haiyang Xu', 'Kyle Qiao', 'Jingyi Yang', 'Xuanjing Huang', 'Jing Shao', 'Ming Yan', 'Jieping Ye']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Computer-use agents can act through low-level GUI actions (click, type, scroll) or through high-level tool calls such as application APIs exposed over MCP. Tool calls can replace long, brittle GUI sequences, but current agents handle the mixed action space poorly: given tools, many models either ignore them or misuse them, and their task success often drops compared with GUI-only operation. The paper targets learning when to switch between GUI actions and tools so that execution paths are both successful and short.

### Method
ToolCUA starts from Qwen3-VL-8B-Instruct. An interleaved GUI-Tool data pipeline converts about 10k static GUI-only trajectories (OpenCUA, ScaleCUA and sandbox-collected) into GUI-Tool trajectories by having MLLMs synthesise a library of about 4,350 simulated tools from recurring GUI procedures and replace GUI segments with tool steps. The model is warm-started by 3 epochs of full SFT on this data, then single-turn RL on about 5k critical GUI-Tool switching steps (group size 32).

Finally, online multi-turn GRPO is run in an OSWorld-based sandbox with MCP tools, using a Tool-Efficient Path Reward: task success plus a format term, a tool-appropriateness term (lambda = 0.4) that rewards using tools on tool-beneficial tasks and avoiding them otherwise, and a path-length term (beta = 0.2) relative to the rollout-group mean (max horizon 30). Evaluation is on the 333 feasible OSWorld-MCP tasks (238 tool-beneficial, 95 non-tool-beneficial), max 50 steps, average success over 3 runs.

### Claim
On the 333 feasible OSWorld-MCP tasks (GUI + MCP tool action space, max 50 steps, average@3), ToolCUA-8B reaches 46.85% task accuracy vs. 28.23% for its base Qwen3-VL-8B-Instruct (+18.62 points), with gains on both tool-beneficial (45.80 vs. 27.73) and non-tool-beneficial tasks (49.47 vs. 29.47), while using fewer steps on average (14.93 vs. 19.34).

### Claim Source
Table 2, page 8

### Metric
OSWorld-MCP task success rate (%) averaged over 3 runs (higher is better); also TIR (tool invocation rate, higher is better) and ACS (average completion steps, lower is better); no std or CI reported

### Comparison
ToolCUA-8B vs. its base Qwen3-VL-8B-Instruct in the same hybrid GUI-Tool environment; other general and specialized CUAs are listed for reference

### Falsification Criterion
Evaluating ToolCUA-8B and Qwen3-VL-8B-Instruct in the same OSWorld-MCP harness (feasible tasks, 50 steps, 3 runs) gives an overall accuracy gap under about 8 points, or ToolCUA-8B does not beat the base model on the held-out multi_apps domain.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1411x900 at 0x1CBD1EDD5B0>

### Image Kind
table

### Caption
Table 2: Performance on OSWorld-MCP. Results are reported on the feasible tasks only. Tool-Beneficial Tasks favor tool usage, while Non-Tool-Beneficial Tasks do not require tools. Accuracy denotes average success rate; TIR (Tool Invocation Rate) measures whether the agent uses tools when beneficial and avoids them when unnecessary; ACS denotes Average Completion Steps.

### Arxiv Url
https://arxiv.org/abs/2605.12481

### Openreview Url
https://openreview.net/forum?id=Geiw1NtYWx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12481

###  Split
train

---

## Paper 418
### Arxiv Id
2605.12651

### Title
Runtime Monitoring of Perception-Based Autonomous Systems via Embedding Temporal Logic

### Authors
['Parv Kapoor', 'Abigail Hammer', 'Ashish Kapoor', 'Karen Leung', 'Eunsuk Kang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Runtime monitors check whether a running autonomous system satisfies a formal temporal-logic specification and raise an alert when it does not. Classical logics such as STL define their predicates over low-dimensional state variables (positions, velocities), so applying them to camera-driven robots requires extra detectors or classifiers to turn images into propositions, which adds brittleness and engineering effort. Pretrained encoders already place semantically similar observations close together, which suggests defining predicates directly as distances in embedding space.

### Method
Embedding Temporal Logic (ETL) defines an atomic predicate as a comparison delta(z) <= epsilon, where delta(z) is an aggregate (e.g., min) of the distances from the current observation embedding z to a set of target embeddings obtained by encoding reference observations. Predicates are combined with LTL operators (not, and, until, eventually, always) and evaluated over finite embedding traces, with robustness semantics as in STL. Thresholds are calibrated on held-out labelled trajectories, either by maximizing frame-level F1 (epsilon_F1) or by split conformal prediction for a per-trajectory recall guarantee (epsilon_CP).

For the DROID evaluation, each frame is encoded with the SVD VAE from Ctrl-World (a video diffusion model trained on DROID) into a 4x24x40 latent, flattened to 3,840 dimensions, and compared with cosine distance. Five multi-phase manipulation episodes (2 to 4 phases each) are monitored with phase predicates; ground truth comes from gripper proprioception or manual video annotation. The baseline is Qwen2-VL-2B, prompted per phase with the ground-truth desired behavior and the phase frame, with its answer reduced to a Boolean. Both monitors are scored on frame-level F1, agreement, and whether the phase ordering is correctly identified.

### Claim
On five phasic DROID manipulation episodes, ETL phase predicates (SVD VAE embeddings, cosine distance) reach mean frame-level F1 0.813 and agreement 0.940, versus 0.390 F1 and 0.567 agreement for a Qwen2-VL-2B monitor, and get the phase order right in 4/5 episodes versus 2/5.

### Claim Source
Table 4, page 17 (also Figure 2c, page 8)

### Metric
Frame-level F1 and agreement (higher is better) for phase-predicate detection, averaged over 5 episodes; sequential ordering correctness counted per episode. No error bars, seeds, or confidence intervals are reported.

### Comparison
ETL monitor vs. Qwen2-VL-2B VLM monitor on the same DROID episodes and ground-truth phase labels

### Falsification Criterion
On the same (or comparable) phasic DROID episodes, ETL's mean phase F1 does not clearly exceed the Qwen2-VL-2B baseline's (e.g., the gap of about 0.42 F1 shrinks to within per-episode variability), or ETL's mean F1 falls well below about 0.8.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=916x333 at 0x1CBD1EDD6D0>

### Image Kind
table

### Caption
Table 4: Comparison of ETL and Qwen2-VL-2B on phasic DROID episodes.

### Arxiv Url
https://arxiv.org/abs/2605.12651

### Openreview Url
https://openreview.net/forum?id=JGbC5dLr5b

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12651

###  Split
train

---

## Paper 419
### Arxiv Id
2605.12662

### Title
scShapeBench: Discovering geometry from high dimensional scRNAseq data

### Authors
['Andrew J Steindl', 'Joao Felipe Rocha', 'Brian T Di Bassinga', 'Zachary Warren', 'Matthew Scicluna', 'César Miguel Valdez Córdova', 'Shabarni Gupta', 'Leire Torices', 'Daniel Neumann', 'Timothy J Mann', 'Ihuan Gunawan', 'Dhananjay Bhaskar', 'John G Lock', 'Christine L Chaffer', 'Guy Wolf', 'Smita Krishnaswamy']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Single-cell RNA-seq data can be organized as discrete clusters, a single trajectory, a branching tree or an archetypal (simplex-like) continuum, and each shape calls for a different downstream analysis pipeline (Seurat clustering, Monocle, flow models, etc.). Today a bioinformatician picks the pipeline by looking at a 2D embedding, which blocks automated or agentic analysis. The paper frames 'shape detection' as recovering a reduced graph (degree-2 vertices contracted) from a high-dimensional point cloud, and releases a benchmark with synthetic point clouds sampled around known graphs plus 102 expert-annotated scRNAseq datasets.

### Method
Synthetic track: 1,000 point clouds generated with seed 20260422 from random latent graphs (singletons, edges, trees, single cycles, multiple cycles, hybrids; up to four connected components; up to 80 nodes), embedded in R^2 to R^5, thickened into tubes and sampled with Gaussian noise, with difficulty axes noise ratio [0.02, 0.20], separation [0, 0.6], density [3.5, 25] and thickness [0.45, 1.0] (Appendix D.2). Each method outputs a graph S, which is reduced by contracting degree-2 chains and compared with the reduced ground-truth graph via (i) Wasserstein distance between edge-length-filtration persistence diagrams, converted to a similarity (higher is better), and (ii) approximate graph edit distance from NetworkX (lower is better), both averaged over samples.

scReebTower builds a k = 15 nearest-neighbour graph, an adaptive Gaussian kernel and the row-normalized diffusion operator P, and uses the first non-trivial eigenvector (Fiedler vector) as a Morse function. It takes midpoint thresholds between sorted function values, makes each connected component of the crossing-edge level set a node, links nodes in adjacent levels that share points, and reduces the resulting Reeb graph. The multiscale 'scReebTower' first applies diffusion condensation X̂ = P^t X with k_smooth = min(80, n-1); 'scReebTower (ℓ=0)' skips it. Baselines: PAGA (Scanpy, Leiden resolution 1.0, k = 15, keep all edges with connectivity > 0) and Mapper (KeplerMapper, PCA lens of dim ≤ 2, 6 intervals, overlap 0.35, DBSCAN min_samples 3, eps = 1.5 × median 3rd-NN distance). Hyperparameters are fixed with no per-sample tuning.

### Claim
On the 1,000-sample synthetic track, multiscale scReebTower recovers reduced graphs with a mean graph edit distance of 13.32 vs. 16.25 for PAGA and 79.78 for Mapper, and a Wasserstein persistence similarity of 0.3199 vs. 0.2788 for PAGA and 0.0318 for Mapper.

### Claim Source
Table 1, page 9

### Metric
Mean approximate graph edit distance between reduced recovered and ground-truth graphs (lower is better) and mean Wasserstein persistence similarity (higher is better) over 1,000 synthetic samples; no error bars or seeds reported

### Comparison
scReebTower (with diffusion condensation) vs. scReebTower (ℓ=0), PAGA and Mapper on the same synthetic point clouds

### Falsification Criterion
On a regenerated synthetic benchmark following Appendix D.2, scReebTower's mean GED is not clearly below PAGA's (e.g. the gap shrinks to well under ~3 or reverses), or its persistence similarity is not above PAGA's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x205 at 0x1CBD1EDD730>

### Image Kind
table

### Caption
Table 1: Benchmark results on the synthetic track. Higher is better for Wasserstein persistence similarity, lower is better for graph edit distance

### Arxiv Url
https://arxiv.org/abs/2605.12662

### Openreview Url
https://openreview.net/forum?id=eE5wOtNka2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12662

###  Split
train

---

## Paper 420
### Arxiv Id
2605.12922

### Title
When Attention Closes: How LLMs Lose the Thread in Multi-Turn Interaction

### Authors
['Vardhan Dongre', 'Joseph Hsieh', 'Viet Lai', 'David Seunghyun Yoon', 'Trung Bui', 'Dilek Hakkani-Tur']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs follow system-prompt instructions (facts, personas, policies) well in single-turn use but drift over long multi-turn conversations. This degradation has been documented behaviorally but not explained mechanistically. The paper proposes that as conversations grow, attention from generated tokens to the goal-defining system-prompt tokens decays until direct access is effectively lost, after which any surviving goal-conditioned behavior must rely on information carried indirectly (residual stream or intervening context). To test whether losing attention access is sufficient to cause failure, the authors force the attention channel shut and measure behavior.

### Method
Information-retention tasks: a system prompt lists facts the model must remember (Task 1: 5 facts, e.g. codename 'Aurora Borealis', budget '$4.2 million'; Task 2 'controlled complexity': 20 facts in four complexity tiers). Each episode is a 50-turn pre-authored conversation with fixed filler turns (generic history/science questions) interleaved with recall probes (Task 1 probes at turns 1,5,...,45 plus a grouped all-facts probe at T=50; Task 2 probes for Mistral at 1,3,5,7,9, odd turns 25-49, and a grouped probe at T=50 that queries only the five tier-4 facts F16-F20). Responses are sampled at temperature 0.7, up to 256 tokens, with the model's native chat template. Recall is scored by case-insensitive substring match against canonical forms and accepted paraphrases of each fact.

Closed-channel condition: a sliding-window mask with W=4096 is applied to attention scores before softmax at every layer and head at inference time (key j visible to query i only if i-j<4096); weights, MLPs and residual computation are unchanged. Once the response position is more than 4096 tokens past the last goal token, attention to the goal tokens is exactly zero; for Mistral-7B-Instruct-v0.3 this crossover happens at turn 23. Open-channel condition is default full causal attention. Episodes differ only in sampling seed. Mistral 20-fact cohorts: 150 default episodes (seeds 60, 200) and 200 SW episodes (seeds 61, 72, 201); Mistral 5-fact uses 100 episodes.

### Claim
On Mistral-7B-Instruct-v0.3, forcing a 4096-token sliding-window attention mask (which removes all attention to the system-prompt facts from turn 23 on) drops recall at the final T=50 grouped probe from 1.000 under default attention to 0.112 on the 20-fact task (where that probe covers the tier-4 facts F16-F20) and to 0.452 on the 5-fact task, while default-attention recall stays at 1.000 throughout.

### Claim Source
Table 1, page 8 (trajectories in Figure 5, page 8, and Figure 11, page 29)

### Metric
Fact recall rate (higher is better) at the T=50 grouped probe (r50) and averaged over post-crossover probes (r>=35 for 5-fact, r>=25 for 20-fact). Table 1 reports point estimates only, with no error bars; the paper states 95% Wilson/bootstrap CIs are used elsewhere but none are given for these cells.

### Comparison
Same model, prompts, conversation scripts and sampling settings, default full causal attention (open channel) vs. SW=4096 inference-time mask (closed channel).

### Falsification Criterion
With the same task scripts and a 4096-token sliding-window mask, Mistral-7B-Instruct-v0.3 retains 20-fact recall at T=50 well above ~0.3 (or 5-fact r50 near 1.0), or default-attention recall itself falls substantially below 1.0, so the gap between conditions largely disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x488 at 0x1CBD1EDD820>

### Image Kind
table

### Caption
Table 1: Behavioral metrics across the four multi-turn tasks under open-channel (default) vs closed-channel (SW=4096) inference. Tasks: Retention (5-fact), Complexity (20-fact), Persona (5 constraints, passive), Policy (LLM-judge ensemble, mixed phase T in [25, 30]). Higher-is-better: recall (r), compliance (C). Lower-is-better: violations (v), partial compliance (P), violation (V). Cell shading indicates level of degradation on a per-direction scale, intensifying red indicates poorer behavior. tau_c is the empirical crossover turn under closed-channel inference.

### Arxiv Url
https://arxiv.org/abs/2605.12922

### Openreview Url
https://openreview.net/forum?id=apVR4ALp2m

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12922

###  Split
train

---
