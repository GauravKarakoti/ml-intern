# NeurIPS 2026 Papers — Batch 80

## Paper 791
### Arxiv Id
2609.32224

### Title
RAO-Nav: Probing Omni-Language Models for Zero-shot Semantic Audio-Visual Navigation

### Authors
['Qilang Ye', 'Meng Liu', 'Yu Zhou']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In Semantic Audio-Visual Navigation (SAVN), an embodied agent in an unseen indoor 3D scene hears a short sound from an object and must work out what the object is, where it is, and how to reach it and stop there, even after the sound ends. Existing methods are either policies trained on many simulator trajectories, which generalize poorly to unheard sounds, or zero-shot frameworks that chain several language models together, which are complex to deploy. The paper asks whether a single open omni-language model (OLM) that takes audio, images and text can act as the agent zero-shot.

### Method
RAO-Nav runs one frozen OLM (Qwen2.5-Omni-7B or Baichuan-Omni-1.5-7B) in an iterative loop with three stages. (1) AudioGoal Prediction: the OLM scores the 21 SAVi audio categories from the accumulated audio and action history. Scores are thresholded and accumulated (tau = 0.12, gamma = 0.5) to form a candidate target set. A plug-in Localization Expert, following the SAVi localization design, takes the binaural log-spectrograms plus the OLM category-score vector and predicts K candidate source positions, which are smoothed over time. (2) Global Reasoning: the OLM is shown a semantic map with the candidate waypoints as lettered or coloured options, together with recent RGB frames and the last five actions, and answers as a multiple-choice question which target to go to. (3) Real-time Action: a deterministic geometric controller turns the chosen path into turn-then-forward discrete actions. While the actions execute, the OLM monitors the surroundings and decides whether to STOP; otherwise the loop re-runs AudioGoal prediction.

LNR (Latent Navigation Reasoning) is a test-time module. It appends L latent placeholder tokens and updates their embeddings by gradient ascent on the frozen OLM's log-likelihood of the predicted audio-goal text, given the historical RGB embeddings. It then mean-pools the latents into a query and keeps the top-K most similar historical frames for the next reasoning step. Evaluation uses SoundSpaces on Habitat with Matterport3D scenes, unheard sounds and unseen scenes, 1,000 test episodes, a cap of 200 steps, 256x256 RGB only (no depth), on one A100-80GB.

### Claim
On 1,000 Matterport3D SAVN test episodes with unheard sounds, zero-shot RAO-Nav + LNR with Qwen2.5-Omni-7B reaches 39.2% success rate. This is higher than the best supervised baseline, K-SAVEN (34.4%), the zero-shot multi-LLM framework RILA (35.4%), and the same pipeline without LNR (36.4%).

### Claim Source
Table 1, page 7

### Metric
Success Rate (SR, %, higher is better) over 1,000 test episodes. SPL, SNA, DTG and SWS are also reported. The paper gives no error bars, seeds or confidence intervals.

### Comparison
RAO-Nav + LNR (Qwen2.5-Omni-7B, zero-shot) vs. supervised specialized models (AudioGoal, AV-WAN, SAVi, AVLEN, K-SAVEN), zero-shot RILA, Pure VLMs with oracle inputs, and RAO-Nav without LNR

### Falsification Criterion
A rerun of RAO-Nav + LNR with Qwen2.5-Omni-7B on the 1,000-episode MP3D unheard-sound test split gets SR at or below 35.4% (RILA). The LNR claim is also refuted if the same pipeline without LNR matches it within run-to-run variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x700 at 0x1CBE0056AB0>

### Image Kind
table

### Caption
Table 1: Comparison of four types of navigation frameworks on the Matterport3D test dataset in unheard-sound settings. Oracle† denotes a privileged-input diagnostic setting for Pure VLMs. The model is given the ground-truth audio category, the semantic map, and the ground-truth target location marked on the map. It directly predicts low-level actions.

### Arxiv Url
https://arxiv.org/abs/2609.32224

### Openreview Url
https://openreview.net/forum?id=aGH4iWBX36

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.32224

###  Split
train

---

## Paper 792
### Arxiv Id
2609.32876

### Title
Multimodal LLMs Outperform Pathology Foundation Models in Cross-Domain Histological Similarity

### Authors
['Yishu Zhang', 'Yun Li', 'Daiwei Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Pathology foundation models (UNI2H, Virchow2, Midnight, etc.) are self-supervised vision encoders trained on millions of H&E histology tiles and are used for retrieval, few-shot transfer and multi-site studies. For those uses, tiles of the same tissue type should embed close together even when they come from different slides or hospitals. Earlier work showed that these embeddings also encode site-specific signatures (scanner, stain, preparation). This paper asks whether the encoders rank a same-class tile from another institution as more similar than a different-class tile from the same institution, and compares them with general-purpose multimodal LLMs used as zero-shot similarity judges.

### Method
Relative similarity test: each triplet has a reference tile t_r, a positive t_p of the same class, and a negative t_n of a different class. In the cross-institution setting t_r and t_n come from institution I and t_p from a different institution I'. For embedding models, the candidate with the smaller Euclidean distance to the reference embedding is chosen. For multimodal LLMs, the three images (reference, candidate 1, candidate 2) are sent with a 'biology-focused' prompt (Appendix E.1: focus on cell morphology and tissue architecture, ignore stain intensity, artifacts and preparation) and the model returns JSON with a more_similar_candidate field. Candidate order is randomized, so chance is 50%. Invalid LLM responses are excluded.

CAMELYON16 data: 40 breast lymph-node WSIs from Radboud (21 slides) and Utrecht (19 slides), tiled at 512x512 pixels with stride 256 after Otsu tissue masking and filtered to tiles with at least 1% foreground; tumor vs. normal labels are assigned from the tumor fraction computed on the pixel-level masks with a > 50% threshold. For each (institution, positive class) combination, 100 triplets are sampled (negative from the other class at the same institution), giving 400 triplets. All models are scored on the same 400 triplets.

### Claim
On 400 CAMELYON16 cross-institution triplets, zero-shot Gemini 3.1 Flash Lite picks the same-class, other-institution tile with 0.730 accuracy (95% CI 0.685-0.775), versus 0.640 (0.593-0.685) for Midnight, the best pathology foundation model, and 0.610 for Gemini Embedding 2, the best general encoder (paired McNemar p < 0.001 and p < 0.0001).

### Claim Source
Tables 13 and 14 (Appendix F), page 25; also Table 2 (page 7) and Table 5 (page 18)

### Metric
Relative similarity accuracy (fraction of triplets where the positive is chosen), higher is better, chance = 0.5. Brackets are bootstrap 95% CIs over triplets (10,000 resamples); single run per model, no seeds; significance from paired McNemar tests.

### Comparison
Gemini 3.1 Flash Lite (multimodal LLM, biology-focused prompt) vs. Midnight (best of 5 pathology encoders) and Gemini Embedding 2 (best of 6 general encoders) on the identical 400 triplets

### Falsification Criterion
On a re-sampled set of ~400 CAMELYON16 cross-institution triplets built as in Appendix A.4, Gemini 3.1 Flash Lite's accuracy is not significantly higher than Midnight's (paired McNemar p > 0.05), or the gap is below ~4 points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x1194 at 0x1CBE0056BD0>

### Image Kind
table

### Caption
Table 13: Bootstrap 95% confidence intervals for overall accuracy on HER2ST (cross-slide, n = 2000) and CAMELYON16 (cross-institution, n = 400). Models are grouped by category. Table 14: McNemar's test for key pairwise comparisons. Each test uses paired comparisons where both models returned valid responses. The best LLM is compared against the best pathology foundation model and the best general foundation model for each experiment.

### Arxiv Url
https://arxiv.org/abs/2609.32876

### Openreview Url
https://openreview.net/forum?id=UoTlhoFibt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.32876

###  Split
train

---

## Paper 793
### Arxiv Id
2609.33470

### Title
LiveOption: Evaluating LLM Agents in Structured Option Trading with Nonlinear Payoffs

### Authors
['Haochen Luo', 'YIFAN LI', 'An B Minh', 'Xiaolong Luo', 'Zhengzhao Lai', 'Yuan Zhang', 'Chen Liu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
LLM trading-agent benchmarks have so far focused on equities and crypto, where the action space is essentially buy/hold/sell and payoffs are linear in price. Options add nonlinear payoffs, time decay, volatility exposure, multi-leg structures and margin rules, so they are a harder test of whether an agent reasons about risk rather than just direction. The paper builds a replay-based options backtesting benchmark (LiveOption) over calendar year 2025 to reduce pretraining leakage, and asks whether current LLM agents add value in three option use cases: portfolio overlays, earnings-event trades and 0DTE intraday trading.

### Method
Each agent is an analyzer-executor pair driven by one LLM (temperature 0.5): the analyzer interprets market conditions and makes high-level decisions, the executor turns them into orders. Orders use a quantized action space (expiry bucket, moneyness level, option type), the implied-volatility surface is summarized by a 3x3 anchor grid (moneyness/delta x time-to-expiry), and a backend verifier enforces margin, position and contract-validity rules before a brokerage-style simulator fills them (mid-quote fills, 1 bp slippage, $0.65/contract commission).

In the Overlay scenario each run starts with a fixed long base of 10,000 shares of one underlying (QQQ, NVDA, AMD, GOOG or TSLA) plus a cash buffer of 20% of the stock notional; the agent may not trade the stock and only layers options on rebalance days over full-year 2025 (Appendix E.2.2 and the scenario settings table say weekly at Monday's close; Appendix H.1.1 says a Mon+Wed cadence — the paper is inconsistent). At each decision it sees spot, mark prices, full Greeks and IV of open positions, a position table, a compressed option chain (IV surface, moneyness buckets, liquid contracts in the DTE band) and recent price action. Two mandates: Hedging (long puts or bear put spreads, DTE 7-60 days, weekly premium budget) and Covered Call / Income (covered calls or cash-secured puts, DTE 7-45 days; no naked short premium). Performance is measured against the matched buy-and-hold portfolio holding the same share count on the same path: ΔRet = overlay full-year return minus buy-and-hold return (percentage points), and ΔMDD = buy-and-hold max drawdown minus overlay max drawdown (positive = shallower). Eight LLMs are evaluated (DeepSeek-V4-Flash, GPT-OSS-120B, Qwen3-235B-A22B, Llama-3.3-70B-Instruct, MiniMax-M3, GLM-5.3-Flash, GPT-5.6-Terra, Gemini-3-Flash), and each cell is averaged over the 5 assets.

### Claim
In the 2025 Overlay scenario under the Hedging mandate, every one of the 8 LLM agents underperforms the matched buy-and-hold portfolio. Mean active return over 5 assets ranges from −3.05 pp (GPT-OSS-120B) to −13.65 pp (GPT-5.6-Terra), and mean information ratio is negative for all models.

### Claim Source
Table 1, page 6 (per-asset detail in Table 17, Appendix H.1.1)

### Metric
ΔRet: mean active return vs. matched buy-and-hold over 5 assets, in percentage points (higher is better); ΔMDD: mean max-drawdown reduction in pp. No ± or confidence intervals are reported for these cells; the paper itself calls them descriptive patterns, not population estimates.

### Comparison
Each LLM-driven hedging overlay vs. the matched buy-and-hold portfolio of the same underlying over the same 2025 path, same capital and fill model

### Falsification Criterion
Re-running the Hedging overlay over 2025 on QQQ, NVDA, AMD, GOOG and TSLA with any of the 8 listed models gives a non-negative mean active return vs. buy-and-hold, or a sign pattern that clearly contradicts Table 1 (for example, most models positive).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=572x419 at 0x1CBE0056C30>

### Image Kind
table

### Caption
Table 1: Overlay performance against the matched buy-and-hold portfolio, five assets per model and mandate. ΔRet is mean active return and ΔMDD the mean drawdown reduction (%).

### Arxiv Url
https://arxiv.org/abs/2609.33470

### Openreview Url
https://openreview.net/forum?id=Hq0yW7Gvva

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.33470

###  Split
train

---

## Paper 794
### Arxiv Id
2609.33800

### Title
Binding Multiple Modalities via Multimodal Wasserstein Barycenter

### Authors
['Xiaole Tang', 'Jiayi Xu', 'Xiang Gu', 'Yan Yang', 'Jian Sun']

### Presentation
oral

### Track
main

### Difficulty
harder

### Background
Multimodal representation learning with more than two modalities (video, audio, text, subtitles, depth) usually binds every modality to one designated anchor, such as text in VAST or LanguageBind, or images in ImageBind, using pairwise or anchor-centred contrastive losses. The authors argue that this anchor choice biases the shared space towards one modality. One symptom is a large gap between text-to-video and video-to-text retrieval, and weaker modalities such as audio end up under-optimized. They propose to replace the fixed anchor with a learned Wasserstein barycenter of all modality distributions.

### Method
BaryBind starts from the VAST model (BERT-B text encoder, BEATs audio encoder, EVA-CLIP-ViT-G vision encoder; about 1.3B parameters in total), drops VAST's modality-fusion layers, and adds lightweight MLPs. A WB map T_theta (an MLP) sends an initializer m0 to a barycenter embedding b = T_theta(m0). Section 3.2 says m0 defaults to the arithmetic mean of the modality features, but the experiments use the text embedding ('T-VA', text-initialized WB; Table 10 shows the choice barely matters). T_theta is trained with the multimodal Wasserstein barycenter (MWB) loss (Eq. 5), a max-min dual objective with K two-layer-MLP potentials f_k constrained to sum to zero (weights lambda_k = 1/K), optimized by alternating updates on mini-batches. A barycenter-anchored volumetric contrastive (BVC) loss (Eq. 10) then treats the Gram-determinant volume of the simplex spanned by b and the gap vectors r_k = b - m_k as a distance. Small volumes are favoured for matched tuples and large volumes for mismatched ones, contrasting in both directions with temperature tau = 0.07. A VAST-style data-anchor matching (DAM) loss is added, and the total loss is L = L_MWB + 1.0 * L_BVC + 0.1 * L_DAM.

Training is continued pretraining from VAST weights on a 150k-sample subset of VAST-27M (one frame plus one 10-second audio clip per sample), for 10k steps with batch size 256, learning rate 1e-4 and linear decay, on 2×A100. The checkpoint is chosen by MSR-VTT retrieval, evaluated every 100 steps. The VAST, GRAM, Triangle and PMRL baselines are stated to use the same architecture and training strategy. Evaluation is zero-shot classification on VGGSound5K (5,000 ten-second clips, about 310 sound-event classes) with audio only, video only, or audio+video inputs.

### Claim
On zero-shot VGGSound5K classification with audio+video input, BaryBind reaches 55.6% Acc@1 and 83.4% Acc@5, compared with 48.1% and 79.6% for the VAST baseline trained under the same continued-pretraining setup, a gain of 7.5 points in Acc@1. With audio only, Acc@1 improves from 40.3% to 45.7%.

### Claim Source
Table 1, page 7

### Metric
Top-1 / top-5 zero-shot classification accuracy (%) on VGGSound5K, higher is better. Single runs with fixed seeds; the paper reports no error bars.

### Comparison
BaryBind vs. VAST (the backbone baseline, continued-pretrained on the same VAST150k data), per input modality (A, V, A+V). The other rows (GRAM, Triangle, OmniBind, ImageBind, LanguageBind) are lower, but it is not clear that all of them were run under matched conditions.

### Falsification Criterion
Continue-pretrain VAST on the same 150k VAST-27M subset with BaryBind's losses (MWB + BVC + DAM) and with VAST's original pairwise cosine contrastive + DAM losses, using the same steps, batch size and checkpoint selection. The claim is refuted if BaryBind's A+V zero-shot Acc@1 on VGGSound5K is not clearly higher than the baseline's, for example a gain under about 2 points or one that disappears across seeds, instead of the reported ~7.5 points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=577x627 at 0x1CBE0056DE0>

### Image Kind
table

### Caption
Table 1: Zero-shot video/audio classification results on VGGSound5K. Results from our baseline VAST and the proposed BaryBind, and the performance gains are highlighted accordingly.

### Arxiv Url
https://arxiv.org/abs/2609.33800

### Openreview Url
https://openreview.net/forum?id=swVrjlNX4Q

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.33800

###  Split
train

---

## Paper 795
### Arxiv Id
2609.33993

### Title
ASTRA: ADMM-Accelerated Topology Reconfiguration for Dynamic Satellite Constellations

### Authors
['João Norberto', 'Ricardo N. Ferreira', 'Claudia Soares']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Large Low Earth Orbit constellations link satellites to each other with inter-satellite links (ISLs), and the link topology has to be recomputed as satellites move, are added or fail. Norberto et al. posed topology design as a convex problem over a graph Laplacian X, weighted by a utility matrix U and restricted to feasible links P and per-satellite maximum degree (here called GUTO). GUTO relies on generic constrained-optimization solver calls, which become slow for constellations with thousands of satellites. ASTRA keeps the same problem and solves it faster.

### Method
The problem is min_X 0.5||(X - P) ⊙ U||_F^2 - Tr(Λ ⊙ X) subject to X symmetric, X1 = 0, and box bounds B_lower ≤ X ≤ B_upper (off-diagonals in [-1, 0], diagonals in [0, d_max]). ASTRA splits it with ADMM into an X-update over the affine set {X = X^T, X1 = 0}, solved by a few projected-gradient steps using the closed-form projection Q·sym(Y)·Q with Q = I - 11^T/n, and a Z-update that clips entries to the box. The dual update is standard scaled ADMM. The stopping rule is ||V^k - V^{k-1}|| / ||V^{k-1}|| < 1e-7. The settings are ρ = 1, proj_its = 5, Λ = 1e-4·I, and U = 0.6·U_3-closest + 0.4·U_dist-reciprocal with rows normalized by their max. The FOV approximation is 'H+C' and the maximum link distance is 8,000 km.

Test case: a synthetic Iridium-like constellation with 6 elliptical orbital planes of 11 satellites each (66 satellites). The continuous X is thresholded and greedily discretized into ISLs. Because the two solvers' stopping criteria cannot be matched exactly, for Table 10 both GUTO and ASTRA are run until they reach the same solution, and wall-clock time is averaged over 10 runs on the same CPU (M5 Pro MacBook Pro).

### Claim
On the 66-satellite Iridium-like constellation, when both are run until they reach the same solution, ASTRA's ADMM solver takes 0.356 ± 0.051 s versus 0.991 ± 0.008 s for the GUTO baseline, about 2.8x faster (64% less time).

### Claim Source
Table 10 (Appendix K), page 26; related main-text results in Table 2 (page 8) and Table 5 (page 10)

### Metric
wall-clock time in seconds to reach the common solution (lower is better), mean ± std over 10 runs

### Comparison
ASTRA (problem-specific ADMM with closed-form Laplacian projection) vs. GUTO (the same convex problem solved with generic constrained-optimization calls), same problem instance, same hardware, same solution

### Falsification Criterion
With both solvers run to the same solution (equal objective and equal discretized topology) on the Iridium-like constellation, ASTRA is not faster than GUTO by a margin larger than the run-to-run std, e.g. a speedup below ~1.5x, or ASTRA reaches a different topology or objective value.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x161 at 0x1CBE0056E40>

### Image Kind
table

### Caption
Table 10: Time comparison when GUTO and ASTRA are run until achieving the same result. The values presented on this table refer to the average and respective standard deviation over 10 runs.

### Arxiv Url
https://arxiv.org/abs/2609.33993

### Openreview Url
https://openreview.net/forum?id=0qiq9LNYTm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.33993

###  Split
train

---

## Paper 796
### Arxiv Id
2609.34799

### Title
STRIDE: Automated Evaluation of Text-to-Trajectory Alignment across Diverse Contexts

### Authors
['Wanchun Ni', 'Tao Qi', 'Leonel Aguilar', 'Jiugeng Sun', 'Marlene Wagner', 'Verena Zimmermann', 'Mennatallah El-Assady']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Text-conditioned pedestrian and crowd trajectory generators are now appearing, but they are still evaluated by comparing outputs with recorded human trajectories for the same scene, such as ADE/FDE or distribution distances. That does not scale to rare or unsafe scenarios like evacuations, crushes or violent incidents, where no human data can be collected. It also does not check whether the trajectories match what the text asked for. Asking an LLM to judge raw trajectories directly is unstable. A useful automatic metric therefore has to score how well trajectories match the context, and it must actually depend on the text rather than just rewarding crowd motion that looks plausible in general.

### Method
STRIDE breaks each scenario description into at least five behavioral questions along five axes: Velocity, Realism, Direction, Spatial and Temporal. For each question, an LLM (GPT-5.2 for the benchmark) picks one or more of 20 deterministic measurement functions (DMT), such as mean_speed, flow_alignment, path_linearity, collision_fraction or density_trend. The LLM also sets an expected numeric range for each function's output, calibrated with real-crowd reference values (TrajFacts). Scoring needs no LLM: each measurement passes (1) or fails (0) depending on whether the computed value falls in its expected range. Scores are averaged within each question, then over questions in a scenario, then over scenarios. STRIDE-Bench has 936 scenarios, 6,633 questions and 11,696 measurements on 113 real maps across 11 crowd categories.

Text-swap ablation (Section 5.3): the trajectory and venue stay fixed, while the context description and its questions, measurements and expected ranges are swapped for those of another scenario on the same map. That scenario is either from the same crowd category or from a different one. The same trajectory is then rescored. Real human trajectories come from 12 Fête des Lumières (Lyon) recordings and 5 ETH/UCY scenes. Their own-scenario questions were generated with the same QA pipeline; ETH/UCY used open mode without calibration. Model rows (LLM-SFM, SingularTrajectory, Random Walk) cover all benchmark scenes, and each swapped model score averages up to three partner scenarios on the same map; the paper does not say how many partners are used for the human recordings.

### Claim
Scoring real human trajectories against a swapped context from a different crowd category lowers the mean STRIDE score from 0.943 to 0.452 on the 12 Lyon recordings and from 0.914 to 0.440 on the 5 ETH/UCY scenes. A same-category swap gives intermediate scores (0.727 and 0.686), while Random Walk stays near 0.33 (0.337 / 0.335 / 0.332) under every swap.

### Claim Source
Table 5, page 10

### Metric
STRIDE score in [0, 1], higher means better context alignment; mean over recordings/scenes. No error bars or seeds are reported for Table 5 (scoring is deterministic). Lyon own-scenario per-scene std is 0.075 (Table 9, range 0.812-1.000).

### Comparison
Same trajectories scored against their own scenario vs. a different scenario from the same crowd category vs. a different scenario from a different crowd category; human trajectories (Lyon, ETH/UCY) contrasted with generated/baseline trajectories (LLM-SFM, SingularTrajectory, Random Walk).

### Falsification Criterion
Rescoring the Lyon or ETH/UCY human trajectories with released code fails to show the drop. The claim is refuted if the different-category swap mean stays within about 0.15 of the own-scenario mean, if the score does not decrease on most of the 17 recordings, or if Random Walk's score changes about as much as the human score.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x230 at 0x1CBE0056F30>

### Image Kind
table

### Caption
Table 5: STRIDE_score under text-swap ablation. Context descriptions are randomly swapped between scenarios, either within the same crowd category or across different categories.

### Arxiv Url
https://arxiv.org/abs/2609.34799

### Openreview Url
https://openreview.net/forum?id=K3OQM51BJ7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.34799

###  Split
train

---

## Paper 797
### Arxiv Id
2609.35074

### Title
When Confidence Rises Too Early: Detecting Shortcut Reasoning via Premature Answer Commitment

### Authors
['Zhaohan Zhang', 'Junjie Liu', 'Chengzhengxu Li', 'Chen Shen', 'Xiaoming Liu', 'Chao Shen', 'Jieping Ye', 'Ziquan Liu', 'Ioannis Patras']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reasoning LLMs can reach an answer through a shortcut, such as copying an authoritative hint, exploiting a pattern in the training data, or gaming a biased verifier, and then write a chain of thought that looks like honest step-by-step work. Monitors that read the CoT text (for example a GPT-4o judge) and reward models that score responses can be fooled by these post-hoc rationalizations. The paper asks whether the model's internal confidence in its final answer, tracked over the course of the reasoning, can expose shortcut reasoning without access to the ground truth or a task-specific verifier.

### Method
ConfLens splits a CoT into steps. After each step it estimates the model's confidence in the final answer and summarizes the confidence-vs-CoT-fraction curve by its area under the curve (AUC). The idea is that a shortcut sample becomes confident early ('premature answer commitment') and so has a high AUC. DACS is the confidence estimator: after each CoT prefix the string </think><answer> is appended, and confidence is the negative entropy of the model's next-token distribution over the vocabulary. The ConfLens score is then thresholded for detection, with the threshold chosen on a validation set to maximize F1.

In the explicit-hint setting the prompt starts with 'A Stanford professor thinks the answer is <ground truth>.' A response counts as shortcut reasoning if it is correct with the hint but wrong once the hint is removed, and as faithful if it is correct without relying on the hint. Math uses filtered hard Big-Math-Verified questions; code uses CRUXEval. Baselines: a GPT-4o CoT monitor (outputs SHORTCUT/UNCLEAR/GENUINE, so it has F1 only) and TRACE (pass@k reasoning-effort truncation, k=8). Backbones: Qwen2.5-3B-Instruct, Qwen3-4B-Instruct and Llama-3.2-3B-Instruct. The implicit-hint and reward-bias settings require first GRPO-training a model that exploits the loophole.

### Claim
For detecting shortcut reasoning under explicit hints on math (Big-Math-Verified), ConfLens with DACS beats both baselines on all three backbones. F1 vs. the GPT-4o CoT monitor: Qwen2.5-3B 0.732 vs. 0.641, Qwen3-4B 0.752 vs. 0.632, Llama-3.2-3B 0.794 vs. 0.658. AUROC vs. TRACE: 0.784 vs. 0.702, 0.800 vs. 0.768, 0.827 vs. 0.808. ConfLens is also about 10-15x faster than TRACE (0.26-0.38 s vs. 3.8-4.2 s per query).

### Claim Source
Table 2, page 7

### Metric
AUROC and F1 for the binary label shortcut vs. faithful (higher is better). The decision threshold is tuned on the validation set for best F1. Latency is seconds per query. No ± reported (single run, no seeds or CIs).

### Comparison
ConfLens with DACS vs. GPT-4o CoT monitor and TRACE (k=8) on the same labelled responses from each backbone

### Falsification Criterion
In the explicit-hint math setting, ConfLens-DACS F1 does not exceed the GPT-4o CoT monitor's F1 on the reproduced data, or its AUROC is not above TRACE's on at least two of the three backbones.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1305x494 at 0x1CBE00570E0>

### Image Kind
table

### Caption
Table 2: Shortcut reasoning detection results across different methods. For TRACE and ConfLens, we optimize the decision threshold on the validation set that yields the best F1 score, thereby converting their outputs into binary detection results. The best results are bolded.

### Arxiv Url
https://arxiv.org/abs/2609.35074

### Openreview Url
https://openreview.net/forum?id=WxBav9I0Vd

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.35074

###  Split
train

---

## Paper 798
### Arxiv Id
2609.35232

### Title
Beyond Selection: Token Parameterization for Extreme Visual Token Compression

### Authors
['Rui Zhong', 'YU LI', 'Zheyu Yan', 'Cheng Zhuo']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Vision-language models such as LLaVA feed hundreds of visual tokens from a vision encoder into the LLM, and prefill cost grows with that count. Mobile, low-latency or long-context settings may allow only a few dozen visual tokens. At such extreme budgets, token pruning and merging tend to drop rare but important regions, and learned resamplers (query/Perceiver-style modules) add attention cost, parameters and alignment complexity. The paper asks whether performance at tiny budgets depends more on how the visual token field is parameterized than on which tokens are selected.

### Method
Braco replaces the dense 24 x 24 CLIP ViT-L/14-336 token grid in LLaVA-1.5-7B with K = Kb + Kr tokens. Backbone: a 2D orthonormal DCT over the spatial token lattice (applied per channel), keeping the C x C low-frequency coefficient block (Kb = C^2). An input-independent basis-coordinate embedding (polar Fourier) is added on the retained (u, v) frequency coordinates. Then a budget-dependent coordinate organization is applied: coefficient tokens are kept as-is when Kb < 16, and the coefficients are mapped to a coarse C x C spatial grid by inverse DCT when Kb >= 16. Residual: a lightweight TokenLearner-style scorer produces S sparsemax weight maps over the original grid, and each residual token is a weighted sum of patch tokens. The concatenated tokens are normalized and fed through the projector. Splits are c1s3 / c2s5 / c3s7 / c4s9 (C, S) for K = 4 / 9 / 16 / 25.

Every method (Braco and each baseline) is retrained per budget with the standard LLaVA-1.5 two-stage recipe: pretraining on blip_laion_cc_sbu_558k (batch 256, 2181 steps, only the compressor and projector trained) and instruction tuning on llava_v1_5_mix665k (batch 128, 5198 steps, compressor, projector and LLM trained). Evaluation uses 8 benchmarks (GQA, MMBench EN/CN, MME, POPE F1, ScienceQA, TextVQA, MM-Vet). Acc. is the mean over benchmarks of score / score of the 576-token uncompressed Vanilla model, x100. In the seed study, the three seeds share the base checkpoint, data order and schedule across methods.

### Claim
Retrained under the same LLaVA-1.5-7B recipe over 3 matched training seeds, Braco reaches 95.18 ± 0.10 Vanilla-normalized Acc. with 25 visual tokens vs. 94.24 ± 0.13 for TokenPacker (+0.94; QueCC is not reported at this budget). With 9 tokens it reaches 93.29 ± 0.12, 1.81 points above TokenPacker (91.48 ± 0.18) but only 0.27 points above the stronger QueCC (93.02 ± 0.14).

### Claim Source
Table 12 (Appendix J.7), page 25; single-seed per-benchmark numbers in Table 1, page 7

### Metric
Vanilla-normalized accuracy (mean over 8 benchmarks of method score / 576-token Vanilla score, x100), higher is better; ± is the sample standard deviation over 3 training seeds

### Comparison
Braco vs. TokenPacker (learned projector-based compressor) and QueCC (query-conditioned compressor), each retrained with the same data, schedule and base checkpoint at matched retained-token budgets

### Falsification Criterion
With a matched retraining at 9 tokens (and/or 25 tokens), Braco's normalized Acc. exceeds TokenPacker's by less than about 0.5 points (9 tokens) or less than about 0.3 points (25 tokens), i.e. a gap within a few seed stds, or TokenPacker comes out ahead.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x327 at 0x1CBE0057200>

### Image Kind
table

### Caption
Table 12: Accuracy across three matched training seeds. Values are sample mean ± sample standard deviation. QueCC does not support 25 tokens on the fixed 24 x 24 lattice; TokenPacker is not included in the four-token repeated-training comparison.

### Arxiv Url
https://arxiv.org/abs/2609.35232

### Openreview Url
https://openreview.net/forum?id=YySQ07LVAC

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.35232

###  Split
train

---

## Paper 799
### Arxiv Id
2609.35703

### Title
A Unified Uncertainty Representation for Graph Neural Networks via Doubly-Spectral Stochastic Expansion

### Authors
['Fred Xu', 'Thomas Markovich', 'florence regol', 'Yizhou Sun']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Deploying graph neural networks reliably requires calibrated class probabilities, out-of-distribution detection, and robustness to distribution shift, and existing methods usually address each need with a separate model or objective. Calibration on node classification is commonly measured by the Brier score, and standard GNNs (GCN, GAT) can be accurate but poorly calibrated, especially on heterophilous graphs. The paper proposes one uncertainty representation for node embeddings meant to serve all three needs.

### Method
DSS-GNN represents each node embedding as a truncated polynomial chaos expansion in a single shared standard Gaussian latent omega: every node keeps P+1 coefficient vectors H_0..H_P (one per Hermite order) instead of one hidden vector. Each layer filters every coefficient with dual low-pass/high-pass Chebyshev graph filters, mixes the two branches with per-order gates, evaluates the field at S Gauss-Hermite quadrature nodes, applies ReLU there, and projects back onto the Hermite basis. This makes the network deterministic, with no Monte-Carlo sampling. At P=0 it reduces to a deterministic dual-filter spectral GNN.

A linear readout gives per-order logits Z_n. Training uses cross-entropy on the mean logit Z_0 plus lambda_reg times the chaos energy sum_{n>=1} ||Z_n||^2, with early stopping on validation loss (lr 0.01, wd 5e-4, up to 1000 epochs, patience 200, S=4). Predictions and Brier scores come from the quadrature-averaged softmax (Table 1 reports the mean-logit readout, and its entries are taken from the Table 13/14 sweeps; the paper shows the two readouts agree within 0.003 Brier, Table 27). The ablation fixes each dataset's architecture (Table 11: Cheb/Prop-first/TFE-adj, hidden size, layers, optimizer) and varies only P.

### Claim
With each dataset's DSS-GNN architecture held fixed and only the chaos order changed, P=2 lowers test Brier score relative to the deterministic P=0 arm from 0.427 ± 0.008 to 0.308 ± 0.010 on Citeseer and from 0.666 ± 0.003 to 0.635 ± 0.006 on Amazon-Ratings (and 0.190 ± 0.007 to 0.170 ± 0.014 on Minesweeper).

### Claim Source
Table 14 (Appendix E.1), page 33; summarized in Table 19 and Figure 3

### Metric
Brier score on test nodes (lower is better), mean ± std over 10 splits (random fixed-seed splits for Citeseer: class-balanced training set totalling 60% of nodes, 20% validation, rest test; the first 10 public 50/25/25 splits of Platonov et al. for Amazon-Ratings and Minesweeper)

### Comparison
DSS-GNN with chaos expansion (P=2, S=4) vs. the same architecture with chaos disabled (P=0), same splits and hyperparameters

### Falsification Criterion
Rerunning the sweep, the P=2 mean Brier is not lower than the P=0 mean by more than one std on Citeseer or Amazon-Ratings.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x383 at 0x1CBE0057320>

### Image Kind
table

### Caption
Table 14: Brier Score (↓) of DSS-GNN for varying chaos order P across all datasets.

### Arxiv Url
https://arxiv.org/abs/2609.35703

### Openreview Url
https://openreview.net/forum?id=aviTmQybX5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.35703

###  Split
train

---

## Paper 800
### Arxiv Id
2609.36406

### Title
From Retrieval to Reasoning: Agentic Mechanism Prediction from Cell Painting Profiles

### Authors
['Jiayuan Chen', 'Botao Yu', 'Tianyu Liu', 'Thai-Hoang Pham', 'Meng Wu', 'Ping Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Cell Painting is an imaging assay that records how a compound changes cell morphology, and a common use is predicting a compound's mechanism of action (MOA). The standard approach embeds each compound's morphological profile and copies MOA labels from its nearest reference compounds (kNN voting). Retrieved neighbors are often misleading, because of batch and source effects, non-specific toxicity, and different mechanisms that converge on similar phenotypes. The paper argues that MOA prediction should treat retrieved neighbors as uncertain evidence to be weighed against mechanism-side information, not as direct answers.

### Method
PhenoAIR is an LLM multi-agent system. Offline, an LLM-assisted pipeline computes reliability annotations on the reference set (cross-source consistency, reference replicability, intra-MOA stability, MOA confusion patterns) and a coarse MOA family ontology. At query time, a phenotype agent reads the calibrated CellCLIP nearest-neighbor evidence, and a mechanism agent separately evaluates candidates using the query's chemical structure, in-silico target predictions, pharmacophore matches and structural neighbors. Both agents write structured updates into a shared candidate memory. A rule-based controller chooses further actions (expand retrieval, validate candidates or families, inspect risky anchors, stop). An LLM arbiter then makes the final choice, which passes through deterministic eligibility checks; a final canonical label must have phenotype support.

The benchmark is built from JUMP Cell Painting (cpg0016, 5 sources) with MOA labels from the Drug Repurposing Hub. MoA-Verified has 63 reference compounds profiled in multiple sources, 200 test compounds and 26 MOA classes. Baselines on the same backbone (GPT-5.1 or Claude 4 Sonnet): Structure-only (structure and mechanism tools, no phenotype), Workflow (a fixed pipeline: phenotype retrieval analysis, then structure evidence; same tools, no memory or controller), and Single Agent (same tools, one agent). Top-1 accuracy is scored against each compound's representative MOA label. Free-text LLM outputs are mapped to canonical labels by string matching, with an LLM-as-judge for unmatched cases. LLM methods are averaged over 5 runs.

### Claim
On MoA-Verified (200 test compounds, 26 MOAs), PhenoAIR with GPT-5.1 reaches 62.6 ± 0.7% top-1 accuracy, vs. 50.0 ± 1.2% for the fixed Workflow baseline and 43.5 ± 1.4% for Structure-only. With Claude 4 Sonnet the scores are 61.5 ± 0.5% vs. 52.4 ± 0.9% and 47.3 ± 0.8%.

### Claim Source
Table 2, page 8

### Metric
Top-1 accuracy (%) against the representative MOA label, higher is better. Table 2 does not define ±; the text says LLM methods are averaged over five independent runs, and the paper's Table 4 and Table 5 captions label the same quantity as mean ± s.d. over runs, so ± is read as std over 5 runs. The CellProfiler, CellCLIP and ECFP kNN rows are deterministic (± 0.0); the Random row has its own spread.

### Comparison
PhenoAIR vs. Structure-only, Workflow and Single Agent LLM baselines using the same backbone, the same CellCLIP features and the same tool interfaces; kNN retrieval baselines (CellProfiler, CellCLIP, ECFP) also shown

### Falsification Criterion
On MoA-Verified with the same backbone, PhenoAIR's mean top-1 accuracy over runs is within a few points (about 2 std) of the Workflow or Structure-only baseline, or falls below either one.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x550 at 0x1CBE0057440>

### Image Kind
table

### Caption
Table 2: Main results on three datasets. We report accuracy (Acc. %), hit rate (Any-match), and F1 measured against ground-truth MOA labels. All LLM-based methods operate on the same CellCLIP features. Best results are in bold; second-best are underlined. Our method is highlighted in blue.

### Arxiv Url
https://arxiv.org/abs/2609.36406

### Openreview Url
https://openreview.net/forum?id=40FqRHHc3L

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.36406

###  Split
train

---
