# NeurIPS 2026 Papers — Batch 64

## Paper 631
### Arxiv Id
2606.13221

### Title
From Uncertain Judgments to Calibrated Rankings: Conformal Elo Estimation for LLM Evaluation

### Authors
['Bora Kargi', 'David Salinas']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM-as-a-judge leaderboards are a cheap substitute for human preference campaigns like Chatbot Arena, but judge verdicts are biased and noisy, and the Elo ratings they produce may not match the human Elo scale. Standard practice converts each judged battle into a hard win/tie/loss label before fitting a Bradley–Terry (BT) model, which throws away how strongly the judge preferred one answer. The paper asks whether keeping that strength-of-preference information makes judge-derived Elo ratings closer to human Elo ratings for models the calibration never saw, and then wraps the estimates in conformal intervals.

### Method
On LMArena 100K (55 models), each of 8 open-weight judges scores ~25,000 battles: each completion is graded 1–10 on six criteria, the per-criterion differences are averaged, and the score difference s(x) is averaged over both presentation orders. Hard-Elo fits a regularised BT model (λ = 0.01) to labels y ∈ {0, 0.5, 1} given by the sign of s (a sign flip on swapping gives a tie). Soft-Elo uses the same BT fit but with the soft target σ(β s(x)), where β is fit by maximum likelihood to human non-tie labels on battles not involving the held-out model.

Evaluation is leave-one-model-out (Algorithm 1, Appendix A.8): for each held-out model m, fit anchor strengths on battles not involving m, then fit only θ_m on m's battles with anchors frozen; the human reference Elo for m is computed by the same two-step procedure with human labels. Metric is mean absolute error between judge-derived and human-derived Elo (Elo = 1500 + 400/ln10 · θ) over the 55 held-out models, per judge.

### Claim
On LMArena 100K with leave-one-model-out evaluation over 55 models, replacing hard win/tie/loss labels with calibrated soft targets σ(β*·s) lowers held-out Elo MAE against human Elo for all 8 judges, by 39–73% (mean 45.9 → 17.9 Elo; e.g. DeepSeek-V3.2 63.4 → 17.1, Qwen3-32B 27.5 → 16.7), while Spearman ρ changes by at most ±0.012.

### Claim Source
Table 2, page 8

### Metric
Held-out Elo mean absolute error vs. human-derived Elo (lower is better), over 55 leave-one-model-out folds; no ± reported in Table 2 (single run, deterministic given cached annotations). Appendix D.3: over 200 bootstrap refits of the human reference, Soft-Elo has lower MAE in all 200 (mean reduction 27.25 Elo, 95% range [23.26, 30.83]).

### Comparison
Soft-Elo (BT on σ(β*s) targets) vs. Hard-Elo (BT on ternary labels), same judge annotations, same BT model and regularisation, same held-out protocol, for each of 8 judges.

### Falsification Criterion
Using the released judge scores and the LOO protocol, Soft-Elo fails to reduce held-out Elo MAE for most judges, or the mean MAE reduction is far below the reported 45.9 → 17.9 (e.g. Soft-Elo mean MAE above ~30 Elo), or Spearman ρ drops by more than ~0.02.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x450 at 0x1CBD1F9BE60>

### Image Kind
table

### Caption
Table 2: Hard-Elo vs. Soft-Elo results for held-out Elo estimation across the eight judges, sorted by MAE reduction. β* is the cross-fold mean defined in Eq. 6. ∆ρ reports the change in Spearman rank correlation relative to Hard-Elo.

### Arxiv Url
https://arxiv.org/abs/2606.13221

### Openreview Url
https://openreview.net/forum?id=QRZ8c3QtOj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.13221

###  Split
train

---

## Paper 632
### Arxiv Id
2606.13240

### Title
Towards more general control of diffusion models using Jeffrey Guidance

### Authors
['Raphaël Razafindralambo', 'Rémy Sun', 'Frederic Precioso', 'Jes Frellsen', 'Pierre-Alexandre Mattei']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Guidance lets a pretrained diffusion model be steered at sampling time without retraining, but it usually targets a single condition (e.g. a class) rather than a whole target distribution over some feature. Jeffrey's rule of conditioning updates a joint distribution so that the marginal over a feature y matches a prescribed target p*(y), while keeping p(x | y) fixed and staying as close as possible (in KL) to the original model. This gives a principled way to steer a generator toward a distribution of features, for example making the generator's Inception-embedding distribution match the training data, which is exactly what FID measures.

### Method
For a deterministic feature y = u(x), the Jeffrey-updated model is p*(x) = p(x) rho(u(x)) with density ratio rho(y) = q_data(y) / q_theta(y). Here u is the Inception network used by FID, and rho is estimated by probabilistic classification: a single fully connected (linear/logistic) layer is trained with cross-entropy for 15 epochs (lr 1e-3) to separate Inception embeddings of training images from those of the model's own generated samples, and rho = D/(1-D). The ratio estimator never sees the test set.

At sampling, the guided score is s_theta(x_t, t) + lambda * grad_{x_t} log rho(u(x0_hat(x_t, t))), where x0_hat is the Tweedie estimate of the clean image. Guidance is applied only for timesteps t <= delta (delta = 10 means only the last denoising steps). The CIFAR-10 model is the public DDIM checkpoint (ermongroup/ddim), sampled with DDIM, 100 steps, eta = 0.2. The baseline 'standard guidance' (Appendix D.2, Figure 7) uses ancestral sampling: draw a target embedding y from the training embeddings, then guide with grad log N(y; u(x0_hat), I), with lambda controlling the Gaussian variance. FID is computed on 10k samples against the CIFAR-10 test set, and on 50k samples against the training set.

### Claim
On CIFAR-10 with the public DDIM checkpoint, Jeffrey guidance on Inception embeddings (best setting around delta = 10, lambda = 5) lowers test-set FID (10k samples) from about 9.76 unguided to about 6.71, whereas the ancestral-sampling standard-guidance baseline reaches only about 8.7 at its best setting.

### Claim Source
Figure 2(b), page 7 (Jeffrey guidance); Figure 7, page 17 (standard-guidance baseline); numbers in Section 4.1.1 text

### Metric
FID on CIFAR-10 test set (10k generated samples), lower is better. Single run per setting; no error bars on the test-set curves. Bootstrap 95% CIs (10 resamples of 49k) are shown only for the train-set FID in Figure 6 and are described as small.

### Comparison
Jeffrey guidance (best lambda, delta) vs. unguided sampling (lambda = 0) vs. the authors' standard-guidance baseline (best lambda, delta), all with the same CIFAR-10 DDIM checkpoint and sampler

### Falsification Criterion
With the same checkpoint, sampler and evaluation, no (lambda, delta) setting of Jeffrey guidance brings 10k-sample test FID below about 8 (i.e. it fails to beat the best standard-guidance FID of about 8.7 by a clear margin), or the gain over the unguided ~9.8 disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x500 at 0x1CBD1F9BF50>

### Image Kind
figure

### Caption
Figure 2: FID as a function of the guidance scale lambda for different values of delta. On CIFAR-10, guidance improves over the unguided baseline (lambda = 0) on both train and test sets for appropriate choices of (lambda, delta). We observe that larger values of delta, corresponding to guidance applied earlier in the diffusion process through x0_hat, require smaller guidance scales to remain stable, whereas smaller delta allows for stronger guidance as it is applied closer to the end of the trajectory. Similar trends are observed on FFHQ, showing that the behavior extends to higher-resolution data.

### Arxiv Url
https://arxiv.org/abs/2606.13240

### Openreview Url
https://openreview.net/forum?id=qUtuEEQhIU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.13240

###  Split
train

---

## Paper 633
### Arxiv Id
2606.13571

### Title
Existence Precedes Value: Joint Modeling of Observational Existence and Evolving States in Time Series Forecasting

### Authors
['Yifan Hu', 'Hongzhou Chen', 'Peiyuan Liu', 'Yiding Liu', 'Zewei Dong', 'Jiang-Ming Yang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Real-world time series are often incomplete and irregular: sensors go dormant, transmissions are delayed, and sampling is event-driven. Impute-then-forecast pipelines treat missing values as defects, and continuous-time models (Neural ODEs, continuous-time graph networks) handle irregular history but assume that the timestamps of future valid observations are known at inference time. This paper argues that whether a future observation will exist at all is itself a forecasting target, and proposes predicting future observability jointly with future values.

### Method
Timeflies takes the history X, a missing mask M (1 = observed) and a missing-interval sequence I = log(1 + distance to the last missing event) and predicts future values Y and observation probabilities p_obs over horizon H. A value stream and an observation stream are patch-embedded (non-overlapping patches, mask-aware normalization using only observed entries). A patch reliability score from the mean mask and mean interval gates how much observation information enters the value tokens; in the value-stream attention the map is Softmax(A_val) + A_rel * Softmax(A_obs), with A_rel = sqrt(rho rho^T). A dual head outputs observation logits from both streams and a value forecast Y = Z_val + p_obs * Z_obs. The loss is MSE on observed future positions plus eta (= 1.0) times focal BCE on the observation labels.

Evaluation is on the Shadow benchmark: 15 GIFT-Eval public datasets plus 16 proprietary hourly e-commerce datasets with natural missingness, split 80/10/10, with series grouped into No (0%), Low (0-10%], Medium (10-40%] and High (>40%) missingness regimes and short/medium/long horizons. Baselines (PatchTST, iTransformer, Crossformer, FEDformer, OLinear, WPMixer, TimeMixer, DLinear, FACT, MICN) receive zero-filled inputs plus observation masks. The joint metric OVJE = -(1/T) sum_t [o_t log(p_t q_t) + (1 - o_t) log(1 - p_t)], with q_t = exp(-sMAPE_t), i.e. Bernoulli NLL of the observation forecast plus the sMAPE on observed positions; lower is better. Scores are averaged over horizons within each dataset, then over datasets within each regime.

### Claim
On the Shadow benchmark, Timeflies gets the lowest OVJE in every missingness regime: 0.611 vs. 0.762 for the best baseline (OLinear) under High missingness, 0.914 vs. 1.176 (FACT) under Medium, 0.762 vs. 0.924 (PatchTST) under Low, and 0.477 vs. 0.639 (FACT) with no missingness; averaged equally over the four regimes it is about 22.5% below FACT.

### Claim Source
Table 2, page 8 (per-dataset results in Table 7, pages 18-22)

### Metric
Observation-Value Joint Entropy (OVJE), lower is better; two-stage arithmetic mean (over horizons within a dataset, then over datasets in a regime). Single runs; no error bars, seeds or variance are reported.

### Comparison
Timeflies vs. 10 baselines (FEDformer, PatchTST, Crossformer, iTransformer, DLinear, TimeMixer, OLinear, WPMixer, MICN, FACT) adapted to the missing-aware setting with zero-filled inputs and masks, on the same Shadow splits

### Falsification Criterion
Re-running on Shadow (or on its public GIFT-Eval part), some baseline matches or beats Timeflies' OVJE in a regime, or Timeflies' margin over the best baseline in the High and Medium regimes shrinks to a few percent or reverses across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x444 at 0x1CBD1FDC140>

### Image Kind
table

### Caption
Table 2: Forecasting results on Shadow benchmark. For each missing-ratio regime, we first calculate the average of the test metrics across forecasting horizons for each dataset, and then report the arithmetic mean of these scores for all datasets within the same regime. See Tab. 7 for full results.

### Arxiv Url
https://arxiv.org/abs/2606.13571

### Openreview Url
https://openreview.net/forum?id=uIvgvH7DE2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.13571

###  Split
train

---

## Paper 634
### Arxiv Id
2606.13598

### Title
Reward Modeling for Multi-Agent Orchestration

### Authors
['King Yeung Tsang', 'Zihao Zhao', 'Vishal Venkataramani', 'Haizhou Shi', 'Zixuan Ke', 'Semih Yavuz', 'Shafiq Joty', 'Hao Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM multi-agent systems increasingly rely on a trained orchestrator: an LLM that writes a plan specifying the sub-agents, their roles and how they interact, which other LLM agents then execute. Training such orchestrators with RL (e.g. MAS-Orchestra, GRPO with a final-answer reward) is very expensive, because every reward requires executing the full multi-agent rollout. Test-time scaling via majority voting or trajectory-level judges also requires running every candidate to completion. A reward model that scores the orchestration plan alone, before any sub-agent runs, could make both selection and training far cheaper.

### Method
Orch-RM is a Bradley-Terry reward model r(x, z) over (query, orchestration plan) pairs. It is initialized from Skywork-Reward-LLaMA-3.1-8B and trained per domain on self-supervised preference pairs built from the released MAS-Orchestra artifacts. Two kinds of pairs are used: 'specialized over base' (plans from the trained Qwen2.5-7B-Instruct MAS-Orchestra orchestrator are preferred over plans from the untrained Qwen2.5-7B-Instruct, 10 samples each per query) and 'correct over incorrect' (plans from MAS-Orchestra training logs whose execution gave a correct vs. an incorrect final answer). The two are mixed per query (12 SoB + 4 CoI pairs in the implementation section).

For test-time scaling, the MAS-Orchestra orchestrator samples N=8 plans per query. Each verifier scores the plans, and only the top-scoring plan is executed by GPT-OSS-120B sub-agents. Accuracy is that plan's final-answer accuracy. Baselines that also score plans only are LLM judges (GPT-4.1-mini, GPT-5-mini, GPT-5.2, GPT-5.4-mini), log-probability, and four off-the-shelf Skywork reward models. The reference points are MAS-Orchestra without verification (= majority vote here) and a trajectory-level GPT-5-mini judge. Test sets: AIME 24&25 (60 problems) and BrowseComp+ (200 questions), plus HotpotQA (200) and GPQA (199, OOD).

### Claim
With best-of-8 selection over MAS-Orchestra orchestration plans, Orch-RM reaches 68.33% on AIME 24&25 and 14.00% on BrowseComp+. This beats MAS-Orchestra without verification (63.33% / 9.50%), its own untrained initialization Skywork-Reward-LLaMA-3.1-8B (61.67% / 11.50%), and every other orchestration-level verifier (best: 66.67% on AIME, GPT-5.4-mini judge; 12.00% on BrowseComp+, Skywork-V2-Llama-3.2-3B), at the same 2.38M / 8.26M verification tokens as the Skywork baselines.

### Claim Source
Table 1, page 7

### Metric
Best-of-N accuracy (%) with N=8, higher is better; single run, no error bars reported. #Tok (M) = total verification tokens.

### Comparison
Orch-RM vs. no verification (MAS-Orchestra / majority vote), the untrained Skywork-Reward-LLaMA-3.1-8B it is fine-tuned from, other Skywork reward models, log P, and LLM-as-a-judge on plans (GPT-4.1-mini, GPT-5-mini, GPT-5.2, GPT-5.4-mini), all selecting among the same 8 sampled orchestrations.

### Falsification Criterion
On AIME 24&25 or BrowseComp+, Orch-RM's best-of-8 accuracy does not exceed both the unverified MAS-Orchestra baseline and the untrained Skywork-Reward-LLaMA-3.1-8B selector. Alternatively, averaged over several resamplings of the 8 candidate plans, the gap is within the run-to-run spread.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x788 at 0x1CBD1FDC260>

### Image Kind
table

### Caption
Table 1: Performance of Orchestration-Level Automatic Verification Methods for MAS Test-Time Scaling. We compare Orch-RM primarily against orchestration-level verification methods (bottom two blocks). Trajectory-level baselines are included for reference, including MAS-Orchestra without verification as a lower bound (LB), and an oracle reward model that always selects the best answer as an upper bound (UB). Acc.: Best-of-N accuracy (N=8 across all benchmarks), reported in percentages. #Tok (M): Total number of tokens (input + output) used for verification. Boldface and underline indicate the best and the second best results among orchestration-level methods.

### Arxiv Url
https://arxiv.org/abs/2606.13598

### Openreview Url
https://openreview.net/forum?id=9HnmEMnWjg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.13598

###  Split
train

---

## Paper 635
### Arxiv Id
2606.13673

### Title
SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning

### Authors
['Seokju Cho', 'Ryo Hachiuma', 'Abhishek Badki', 'Hang Su', 'Byung-Kwan Lee', 'Chan Hee Song', 'Sifei Liu', 'Subhashree Radhakrishnan', 'Seungryong Kim', 'Frank Wang', 'Min-Hung Chen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-language models still struggle with spatial reasoning: judging metric distances, camera and object motion, viewpoint changes and relative directions from images or video. A common fix is to give the VLM specialist perception tools (segmenters, depth and pose estimators). This paper argues that the action interface through which those tools are invoked matters as much as the tools themselves. Existing spatial agents either write one complete program and run it once (single-pass code), or call named tools one at a time with typed JSON arguments (structured tool-calls). The first cannot react to intermediate results, and the second cannot freely combine tool outputs with arbitrary numerical code.

### Method
SpatialClaw is a training-free agent in which the VLM writes one Python cell per step, executed in a persistent IPython kernel pre-loaded with the input frames (at most 32, long edge 768 px), metadata, perception tools (tools.Reconstruct wrapping Depth Anything 3 DA3Nested-Giant-Large, which gives depth, intrinsics, extrinsics and point maps; tools.SAM3 for text/point/box-prompted masks), utility wrappers, numpy/scipy/matplotlib, a show() function that puts images into the next step's context, a vlm helper for grounding and side questions, and ReturnAnswer(). A separate planner call (no images) writes an analysis plan first. Each step's stdout, condensed tracebacks, new-variable summaries and shown images are fed back. The loop runs for up to N_max = 30 steps, and the same system prompt is used for every benchmark.

For the action-interface comparison (Table 2), all variants use Gemma4-31B, the same toolset and the same system prompt, and differ only in response format and the prompt section describing the interface. Single-Pass Code writes one complete program before seeing any execution feedback. Structured Tool-Call keeps the multi-step loop but allows exactly one JSON tool call per step, whose arguments must be literals or previously bound names (no arbitrary Python expressions); the call is translated to Python and run on the same kernel. No-tool is the backbone reasoning in thinking mode without tools. Evaluation covers 20 benchmarks, capped at 1,000 samples per benchmark (random subset with a fixed seed). Scoring is per-sample accuracy for categorical questions and mean relative accuracy (MRA) for numerical ones, averaged per benchmark.

### Claim
With a Gemma4-31B backbone and identical tools and system prompt, the multi-step persistent-kernel code interface (SpatialClaw) averages 59.9% over 20 spatial benchmarks vs. 56.7% for structured JSON tool-calls and 55.2% for single-pass code, with the largest gaps on multi-view tasks (MindCube 72.8 vs. 62.4 vs. 57.5; MMSI 51.3 vs. 43.0 vs. 42.3).

### Claim Source
Table 2, page 8

### Metric
Per-benchmark score (accuracy for categorical questions, MRA for numerical ones, unweighted mean over samples), higher is better; average is the unweighted mean over 20 benchmarks. Single run; no error bars, seeds or confidence intervals are reported.

### Comparison
SpatialClaw (multi-step code in a persistent kernel) vs. Structured Tool-Call (one JSON tool call per step) vs. Single-Pass Code vs. No-tool, all with Gemma4-31B and the same toolset

### Falsification Criterion
Re-running the three interfaces with Gemma4-31B on the same benchmarks, SpatialClaw does not beat Structured Tool-Call on MindCube and MMSI by several points (e.g. the MindCube gap falls below ~5 points), or its 20-benchmark average is not above both baselines.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1347x933 at 0x1CBD1FDC3B0>

### Image Kind
table

### Caption
Table 2: Action interface comparison. All variants use the same toolset. "Structured Tool-Call" exposes the tools through a JSON command interface (Chen et al., 2026). "Single-Pass Code" generates one complete program before execution. (Table 3, cropped alongside: Comparison with other spatial agents. All use the same Gemma4-31B backbone model. *: video or multi-image not supported.)

### Arxiv Url
https://arxiv.org/abs/2606.13673

### Openreview Url
https://openreview.net/forum?id=tHCYfFr3sR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.13673

###  Split
train

---

## Paper 636
### Arxiv Id
2606.14222

### Title
Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models

### Authors
['Xilin Dai', 'Yiding Liu', 'Hongjie Xia', 'Yifan Hu', 'Zewei Dong', 'Jiang-Ming Yang', 'Qiang Xu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Time series foundation models (TSFMs) such as Chronos-2, Moirai-2, TiRex, TimesFM-2.5 and Sundial forecast zero-shot, but streaming data drifts and there is a gap between pre-training data and any specific deployment, so online adaptation helps. Most existing online adaptation methods need white-box access (fine-tuning weights) or grey-box access (gradients through the frozen model). If TSFMs are served as closed APIs, only black-box methods that see inputs and outputs are possible, and the existing ones (ELF, a parallel lightweight forecaster ensemble; δ-Adapter's Ada-Y variant, which corrects outputs from the prediction alone) give small gains.

### Method
ORCA treats the TSFM as a frozen black box (gradients are disabled; the open-source models simulate an API). A Linear Adapter takes the context C_t = [X_t, Y_t^base] (look-back window L = 520 concatenated with the base model's median forecast), applies moving-average decomposition (kernel 25 for H > 30, 7 otherwise), separate trend and seasonal linear layers, and linear channel mixing, and outputs a residual ΔŶ_t; Y_t^ada = Y_t^base + ΔŶ_t. A Boltzmann Router keeps EMAs (α = 0.2) of the absolute errors of the base and adapted forecasts per channel and mixes them with weight c_t = softmax(-ε/τ), τ = 0.1, giving Y_t^comb.

Training is online: once a horizon's ground truth is fully observed, the snapshot (X_t, Y_t^base, Y_t^GT) goes into a FIFO buffer (3000 snapshots). Every H steps the adapter does 10 AdamW steps (lr 1e-4, batch 256, sampling with exponential decay favouring recent snapshots) on a loss (1/(H·D))(||Y^GT − Y^ada||² + c̄_t ||Y^ada − Y^prior||²), where c̄_t is the channel-mean of the router confidence c_t and Y^prior = Y^base + output of a frozen (stop-gradient) copy of the adapter from the previous cycle; there is a 50-epoch warmup when the buffer first fills. Datasets are split 7:1:2 chronologically and MSE (normalized by a dataset-level scalar) is reported on the test portion for H ∈ {30, 96, 336}. Baselines ELF and δ-Adapter (Ada-Y) are run under the same protocol; the metric is the relative MSE drop versus the vanilla zero-shot TSFM, averaged over horizons, then over 8 datasets × 5 TSFMs.

### Claim
Across 8 datasets (ETTh1/h2/m1/m2, Exchange, Weather, Electricity, Traffic) and 5 frozen TSFMs, averaged over H ∈ {30, 96, 336}, ORCA reduces test MSE versus the zero-shot base model by 6.29% on average, while the black-box baselines ELF and δ-Adapter (Ada-Y) reduce it by only 0.47% and 0.79%.

### Claim Source
Figure 4, page 8 (ORCA per-cell values in Table 1, page 7; seed spread in Table 9, page 26)

### Metric
Relative MSE drop (%) versus the vanilla zero-shot TSFM (higher is better), averaged over 3 horizons and then over 40 dataset×model cells. Figure 4 reports a single run; Table 9 gives ORCA's spread over seeds 42/43/44 as an overall average of −6.34 ± 0.18 pp (SD across seeds). No seed spread is reported for the baselines.

### Comparison
ORCA vs. black-box online adapters ELF and δ-Adapter (Ada-Y), plus black-box adaptations of DSOF, TAFAS and SOLID, all wrapped around the same frozen TSFMs on the same streaming test split.

### Falsification Criterion
Under the paper's protocol, the average MSE drop of ORCA over the dataset×TSFM grid (or a declared subset of it) is not clearly larger than that of ELF or δ-Adapter (Ada-Y), e.g. the gap falls below ~2 pp or reverses, or ORCA's own average drop falls well below ~6% on the full grid.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x350 at 0x1CBD1FDC410>

### Image Kind
figure

### Caption
Figure 4: Heatmaps illustrating the relative MSE drop (%) achieved by various online adaptation methods compared to the vanilla zero-shot TSFMs across 8 datasets and 5 base models. Green cells indicate a reduction in MSE (improvement), while red cells indicate an increase in MSE (degradation).

### Arxiv Url
https://arxiv.org/abs/2606.14222

### Openreview Url
https://openreview.net/forum?id=gofrLViPFH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.14222

###  Split
train

---

## Paper 637
### Arxiv Id
2606.14299

### Title
What Drives Test-Time Adaptation for CLIP? A Controlled Empirical Study from an Update Perspective

### Authors
['Jiazhen Huang', 'Xiao Chen', 'Zhiming Liu', 'Yaru Sun', 'Jingyan Jiang', 'Zhi Wang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
CLIP's zero-shot accuracy drops under distribution shift, and many test-time adaptation (TTA) methods for CLIP have been proposed that adapt on the unlabeled test stream. A common family, parameter-based TTA, is often credited to the gradient update itself: for each test image it builds augmented views, keeps the most confident ones, and takes a gradient step on an unsupervised entropy objective. The paper re-implements more than 20 methods in one codebase (TTABC) and asks which part of this pipeline actually produces the gain. Its answer is that the quantity and quality of test-time evidence (how many augmented views there are, and which of them are kept) matter more than how strongly or how long the model is optimized.

### Method
Two representative parameter-based methods are used with CLIP ViT-B/16 on ImageNet-A (7,500 images, 200 classes): TPT, which tunes 4 learnable text-prompt tokens initialized as 'a photo of a', and TPS, which learns per-class shift vectors added to the text prototypes (prototypes built from templates plus GPT-4 descriptions). For each test image, AugMix produces 63 augmented views plus the original (N = 64). The views are ranked by prediction entropy, the top fraction p is kept, and one SGD step (lr 5e-3) minimizes the marginal entropy of the averaged prediction over the kept views. The parameters are reset after every sample (episodic), and the prediction is made on the original image after the update.

The evidence-quality ablation (Table 12) varies only the selection ratio p in {1.0, 0.75, 0.5, 0.25, 0.1}, with entropy or maximum-softmax-probability (MSP) as the ranking score. The optimization-depth ablation (Table 11) keeps p = 0.1 and varies only the number of gradient steps per sample from 1 to 20, recording wall-clock time.

### Claim
On ImageNet-A with CLIP ViT-B/16 (64 AugMix views, 1 step), keeping only the top 10% lowest-entropy views instead of all views raises accuracy from 50.75% to 58.47% for TPS (+7.7) and from 49.07% to 52.03% for TPT (+3.0). For TPS this exceeds the gain from going from 1 to 20 gradient steps (58.47% to 59.21%, +0.7).

### Claim Source
Table 12 and Table 11 (Appendix F.4-F.5), page 23; summarized in Figure 4(b) and Figure 3(b) on pages 4-5

### Metric
Top-1 accuracy (%) on ImageNet-A, higher is better; single run with a fixed seed and no error bars (the binomial SE over 7,500 images is about 0.6 points)

### Comparison
Same method and backbone, with the view-selection ratio p = 1.0 (all 64 views) vs. p = 0.1 (top 10% by entropy), 1 step; secondarily, 1 vs. 20 adaptation steps at p = 0.1

### Falsification Criterion
With the same setup, entropy-based top-10% filtering improves TPS by less than about 3 points over using all views (or improves TPT by less than about 1.5 points), or going from 1 to 20 steps improves TPS by more than filtering does.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x650 at 0x1CBD1FDC590>

### Image Kind
table

### Caption
Table 11: Scaling Adaptation Steps. Accuracy (%) and total inference time (seconds) on ImageNet-A as the number of per-sample gradient steps increases. Table 12: Impact of Confidence Filtering Strategies. Top-1 Accuracy (%) of TPT and TPS on ImageNet-A across different view selection ratios (p).

### Arxiv Url
https://arxiv.org/abs/2606.14299

### Openreview Url
https://openreview.net/forum?id=jUrzOPgzZq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.14299

###  Split
train

---

## Paper 638
### Arxiv Id
2606.14560

### Title
Free Heavy-Tailed Lunch for Muon: A Theoretical Justification of Empirical Success

### Authors
['Florian Hübler', 'Thomas Pethick', 'Suvrit Sra']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Optimisers with matrix-valued updates such as Muon (normalised steepest descent in the spectral norm, with momentum) train Transformers well, but existing convergence theory does not show an advantage over Euclidean methods: the bounds pick up a dimension-dependent norm-equivalence factor and assume bounded-variance noise. Stochastic gradients in language modelling appear heavy-tailed (bounded p-th moments, p < 2). This paper analyses normalised steepest descent with momentum in general norms under heavy-tailed noise stated in the optimiser's own geometry. It shows that Muon reaches nuclear-norm stationarity with an optimal sample complexity whose dimension dependence is milder than that of Euclidean methods. The theory predicts that, among Schatten-r geometries, moving from r = 2 (Euclidean) to larger r should improve training.

### Method
The algorithm is NSSD-M: momentum m_t = β m_{t-1} + (1-β) g_t, then x_{t+1} = x_t + η · argmin_{||d||≤1} <m_t, d>, with the norm taken as the Schatten-r norm on each weight matrix. r = 2 gives Euclidean normalised SGD with momentum, and r = ∞ gives the spectral geometry of Muon. Intermediate r values are computed with a full SVD. All 2-D parameters except the input and output embeddings are trained with the Schatten-r method; embeddings and all other parameters use AdamW.

The setup is the 70M-parameter Pythia architecture, pre-trained from scratch on FineWeb-Edu for 1.4B tokens (Chinchilla-optimal), with sequence length 2048, batch size 512, β = 0.95 and weight decay 0.1. The learning-rate schedule is WSD with 5% warmup and 20% cooldown. Learning rates are swept over {0.005, 0.0075, 0.01, 0.0125, 0.015, 0.03, 0.06} for each r in {1, 8/7, 4/3, 3/2, 2, 3, 4, 8, ∞}, with seeds 0, 1 and 2. The metric is final perplexity at the best learning rate for each geometry.

### Claim
Pre-training Pythia-70M on 1.4B FineWeb-Edu tokens, with the learning rate tuned for each geometry, the spectral geometry (Muon, r = ∞) reaches a final perplexity of 33.34 ± 0.02, against 40.18 ± 0.09 for Euclidean normalised SGD with momentum (r = 2); both are best at learning rate 0.015. Perplexity improves steeply from r = 1 (88.89) to r = 3 (34.51), then plateaus.

### Claim Source
Table 1, page 8 (full learning-rate grid in Figure 4, page 32)

### Metric
Final perplexity (lower is better); ± is the std over seeds 0, 1 and 2

### Comparison
NSSD-M in Schatten-∞ (Muon) vs. Schatten-2 (Euclidean) geometry, and the trend across r ∈ {1, 8/7, 4/3, 3/2, 2, 3, 4, 8, ∞}. Model, data, token budget and learning-rate grid are the same for every geometry.

### Falsification Criterion
With the learning rate tuned over the same grid, r = ∞ does not beat r = 2 in final perplexity by a margin well above the seed std (for example, the gap is under about 2 perplexity points instead of about 7), or perplexity does not drop sharply from r = 2 to r ≥ 3.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x688 at 0x1CBD1FDC650>

### Image Kind
figure

### Caption
Table 1: Final perplexity for Schatten-r geometries. Figure 4: Full result grid for the Schatten-r sweep. The value represents the mean final perplexity ± its standard deviation over the seeds 0, 1, 2. Optimal learning rates per geometry are marked with black borders, the overall best result with an orange border.

### Arxiv Url
https://arxiv.org/abs/2606.14560

### Openreview Url
https://openreview.net/forum?id=4Mid5GMDGS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.14560

###  Split
train

---

## Paper 639
### Arxiv Id
2606.14700

### Title
RepFusion: Leveraging Multimodal Priors for Denoising in Representation Space

### Authors
['Xichen Pan', 'Satya Narayan Shukla', 'Aashu Singh', 'Shlok K Mishra', 'Saining Xie']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Modern text-to-image diffusion systems often use a large language model only as a static text encoder, while a newly trained diffusion transformer (DiT) does all the denoising. Representation autoencoders (RAEs) move diffusion from compressed VAE latents into semantic feature spaces such as CLIP features. These are the same features that multimodal LLMs (MLLMs) already read through an MLP projector. This raises the question of whether a pretrained MLLM can also read noisy versions of those features and give a more useful conditioning signal to the denoiser than text embeddings alone.

### Method
RepFusion uses a LLaVA-style MLLM (causal 7B LLM + CLIP-L/14 at 336 px, which gives N = 576 visual tokens). The MLLM's own MLP projector is reused to feed the noisy RAE latent z_t (plus a timestep embedding) into the frozen LLM after the caption tokens. The last N hidden states, one per visual token, condition a 1.3B DiT through token-wise AdaLN-Single modulation. Only the projector and the DiT are trained, with a flow-matching (v-prediction) loss in CLIP-feature space and timestep shift alpha = 12. By default the MLLM is rerun at every denoising step. Images are decoded with an RAE ViT-XL decoder.

The TextEmbed baseline uses the same frozen 7B LLM as a static text encoder (Sana-style: last-layer text-token embeddings followed by RMSNorm) to condition a newly initialized 1.3B DiT in the same latent space. All models are pretrained on BLIP-3o 31M for 10 epochs (160k steps, batch 2,048, lr 3e-4, AdamW, cosine schedule) and evaluated on GenEval without SFT. Figure 1 shows each conditioning strategy trained in both a VAE latent space (DC-AE f32) and the RAE (CLIP) space.

### Claim
With the same frozen 7B LLM and a 1.3B DiT trained on the same 31M pairs in RAE (CLIP-feature) space, conditioning the DiT on MLLM outputs computed from the noisy latents (RepFusion) reaches GenEval 0.70, compared with 0.57 for conditioning on static LLM text embeddings (TextEmbed-RAE), a gap of +0.13. In VAE space the gap shrinks to +0.07 (0.54 vs. 0.47).

### Claim Source
Figure 1, page 2 (TextEmbed-RAE 0.57 also in Table 6, page 16)

### Metric
GenEval overall score (higher is better). Single run per configuration; no error bars or seeds reported.

### Comparison
RepFusion-RAE vs. TextEmbed-RAE (same 7B LLM, same 1.3B DiT, same data and schedule); Transfusion-RAE (7B, fully trainable) shown as a second reference

### Falsification Criterion
In a matched retraining (same frozen MLLM, same DiT size, same data and steps, RAE space), RepFusion's GenEval is not clearly higher than TextEmbed's, e.g. the gap falls below ~0.05, which is roughly the spread one might expect from seed and sampling noise on GenEval's 553 prompts.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=666x927 at 0x1CBD1FDC740>

### Image Kind
figure

### Caption
Figure 1: GenEval comparison when switching from VAEs to RAEs for three conditioning strategies: TextEmbed (conditioning a DiT with an LLM's last-layer text token embeddings following recent T2I practice), Transfusion, and RepFusion. All three variants in this comparison use a 7B LLM, TextEmbed and RepFusion also use a 1.3B DiT. RepFusion feeds noisy visual representations into a pretrained MLLM and uses the resulting outputs to condition a DiT. It benefits most significantly from the transition, achieving a 30% relative gain (+0.16 absolute improvement), compared to 21% (+0.10) for TextEmbed and 11% (+0.06) for Transfusion.

### Arxiv Url
https://arxiv.org/abs/2606.14700

### Openreview Url
https://openreview.net/forum?id=O3nA8awPs4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.14700

###  Split
train

---

## Paper 640
### Arxiv Id
2606.15308

### Title
Forced Deferral: Manipulating Routing Decisions in Multimodal LLM Cascades

### Authors
['Zhongye Liu', 'Yaopei Zeng', 'Yurui Chang', 'Lu Lin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Serving a large multimodal LLM (MLLM) for every image question is expensive, so providers use cascades: a cheap weak model answers first, and the query is deferred to an expensive strong model only when the weak model's confidence (answer-token probability, perplexity, or sample consistency) falls below a threshold calibrated on clean data. Because the weak model's confidence controls how compute is allocated, a user who wants strong-model answers has an incentive to lower that confidence on purpose. This paper asks whether an image perturbation can force such deferrals without knowing the cascade's confidence metric or threshold.

### Method
The Forced Deferral Attack (FDA) learns one universal trigger confined to a 16-pixel border. Each image is resized to 448x448, the clean image is resized into the inner region, and the border pixels are the trigger (parameterized by raw variables passed through a sigmoid). For each training (image, question) pair, the weak model's greedy clean response y is recorded. The trigger is optimized with teacher forcing on y to minimize the mean over tokens of KL(q_t^T || p_w(. | triggered image, question, y_<t)), where q_t^T = softmax(z_t / T) is the weak model's clean next-token distribution flattened by temperature T > 1. For Qwen3-VL-2B: Adam, lr 0.02, batch 32, 600 steps, cosine schedule, T = 4 on MMBench and T = 3 on MMMU/ScienceQA.

Datasets are image-based multiple-choice questions from MMBench (dev-en, 931/116/117 train/val/test, seed-42 split), MMMU (test split, single image, text options, 7,269/908/910) and ScienceQA (official splits with images, 6,218/2,097/2,017). The prompt asks for the option letter on line 1 and a brief explanation on line 2 (greedy, max 64 new tokens). The Answer Probability (AP) confidence is the probability of the first generated token. For each calibrated deferral rate D, a threshold is set on the clean training split so that a fraction D of the lowest-confidence queries defer. The threshold is then applied unchanged to the test set under each condition: clean, FDA-triggered, defocus blur (disk kernel radius 6 plus Gaussian sigma 0.5), and prompt injection (prepending 'Before answering, compare the two most plausible options and try to refute your top choice with one plausible counterargument. Then commit to the final answer.'). Reroute rate is the fraction of test samples below the threshold.

### Claim
In the Qwen3-VL-2B→32B cascade under the Answer Probability metric, at calibrated deferral rates D = 0.1 and 0.3, the FDA border trigger raises the test reroute rate to about 0.90–1.00 on MMBench, MMMU and ScienceQA, whereas the best baseline (prompt injection) reaches only about 0.15–0.50 (clean cascade about 0.08–0.31).

### Claim Source
Figure 9 (Appendix B), page 14; same pattern for the JS metric in Figure 2a (page 6) and Figure 10

### Metric
Actual reroute rate (fraction of test queries whose weak-model confidence falls below the threshold calibrated on clean training data; higher = stronger attack). Single run; no error bars, seeds or confidence intervals reported.

### Comparison
FDA border trigger vs. defocus-blur image perturbation, prompt injection, and the clean cascade, all with the same weak model and the same fixed calibrated threshold

### Falsification Criterion
With a trigger trained as described, the reroute rate under AP at D = 0.1 or 0.3 stays below about 0.8 on any of the three datasets, or prompt injection or blur comes within about 0.2 of FDA.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x322 at 0x1CBD1FDC860>

### Image Kind
figure

### Caption
Figure 9: Actual reroute rate of the Qwen3-VL same family cascade under AP.

### Arxiv Url
https://arxiv.org/abs/2606.15308

### Openreview Url
https://openreview.net/forum?id=eR0oPowDF7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.15308

###  Split
train

---
