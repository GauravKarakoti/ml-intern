# NeurIPS 2026 Papers — Batch 65

## Paper 641
### Arxiv Id
2606.15320

### Title
Conditional Multi-Event Temporal Grounding in Long-Form Video

### Authors
['Yuanhao Zou', 'Arthad Kulkarni', 'Lucas Toñanez', 'Lincoln Spencer', 'Guangyu Sun', 'Tianxingjian Ding', 'Andong Deng', 'Yi Li', 'Shuangjun Liu', 'Yuan Li', 'Dashan Gao', 'Ning Bi', 'TAOTAO JING', 'Shuai Zhang', 'Chen Chen']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Video temporal grounding asks a model to find the time interval in a video that matches a text query. Real uses such as video editing or sports analysis often need every occurrence of an event that meets temporal conditions (after X, while Y, within a time window) and spatial conditions (a specific person, a motion), along with an exact count, and sometimes the correct answer is that no such event exists. Existing benchmarks handle single-moment grounding, unconditioned counting, or multiple-choice QA separately. The paper introduces CoMET-Bench (2,789 queries over 600 long videos averaging 33.8 minutes, 26.6% negative queries) and a training-free agent, CoMET-Agent, for this task.

### Method
Baselines are video MLLMs run single-pass with a shared evaluation prompt and 128 uniformly sampled frames per video. They output a set of [start, end] intervals per query, or an empty set. Grounding is scored on positive queries with mIoU, Recall@0.5 and F1@0.5 (intervals matched at tIoU 0.5). Counting is scored with MAE, off-by-one accuracy and Pearson correlation. Negative queries are scored with Rejection-F1 (the harmonic mean of the rejection rate on negatives and non-empty coverage on positives) and FPR.

CoMET-Agent wraps the same MLLM backbone in four steps. (1) A Planner agent picks a hyperparameter profile and trims the video if the query names a time window. (2) The video is split into coarse event nodes by change-point detection on DINOv2 frame-similarity features. A Filter agent drops irrelevant nodes, and the remaining nodes are split into action nodes by change-point detection on RAFT optical-flow similarity. Edges between nodes are weighted with Qwen3-VL-Embedding-8B. (3) A Verifier agent goes through the candidate action nodes, adds neighbours whose edge weight exceeds a threshold to give more context, checks the query conditions, and writes verified nodes to a Global Memory Bank (summary, timestamps, confidence) with deduplication. (4) An Aggregator agent turns the memory bank into the final intervals and count. Nothing is trained.

### Claim
On CoMET-Bench, CoMET-Agent with a Qwen3-VL-8B backbone raises grounding F1@0.5 from 3.4% (Qwen3-VL-8B single-pass) to 8.8% and Rejection-F1 from 52.1% to 57.4%. With a GPT-5 backbone it raises F1@0.5 from 10.1% to 16.2%.

### Claim Source
Table 3, page 9 (component ablation in Table 8, page 31)

### Metric
F1@0.5 on positive queries (tIoU threshold 0.5, higher is better), plus Rejection-F1 on negative/positive coverage (higher is better). Single run, no error bars. The authors say open-source inference uses deterministic greedy decoding.

### Comparison
CoMET-Agent vs. the same backbone used single-pass with 128 uniform frames (Qwen3-VL-8B; also GPT-5 and Gemini 3 Flash). The strongest non-ours baseline overall is Gemini 3 Flash single-pass (F1@0.5 14.6%), and the best other agent is VideoARM (13.0%).

### Falsification Criterion
A faithful reimplementation of CoMET-Agent on Qwen3-VL-8B, evaluated with the released CoMET-Bench toolkit, does not clearly beat single-pass Qwen3-VL-8B on F1@0.5 (for example, a gain under about 2 points, or below 6% absolute), or the GPT-5 version does not exceed GPT-5 single-pass F1@0.5 of 10.1%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x872 at 0x1CBD1FDC9E0>

### Image Kind
table

### Caption
Table 3: Main results on CoMET-Bench across three evaluation aspects. Counting: MAE (↓, mean absolute error), OBO (↑, off-by-one accuracy), Pearson (↑, Pearson correlation). Grounding: mIoU (↑), R@0.5 (↑, Recall at tIoU 0.5), F1@0.5 (↑). Negative: Rej.-F1 (↑, harmonic mean of negative-rejection rate and positive-coverage rate), FPR (↓, fraction of negative queries with non-empty prediction). Bold marks the best score per metric; underline marks the second best.

### Arxiv Url
https://arxiv.org/abs/2606.15320

### Openreview Url
https://openreview.net/forum?id=i6iM7B1Koa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.15320

###  Split
train

---

## Paper 642
### Arxiv Id
2606.15332

### Title
Probabilistic Signature Inversion: Learning Conditional Distributions from Truncated Signatures

### Authors
['Junoh Kang', 'Kiseop Lee', 'Bohyung Han']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
The signature of a path (its sequence of iterated integrals) determines the path uniquely, but in practice only a truncated signature can be computed, and the truncated map is many-to-one. Existing inversion methods (insertion, Fourier/Legendre basis recovery, optimization) return a single path and ignore this ambiguity. The paper treats inversion as learning the conditional distribution of paths given their truncated signature, and measures how much ambiguity remains with the Bayes reconstruction error: the expected integrated squared distance between a path and an independent draw from the conditional distribution given the statistic. For Gaussian process families this error has a computable value when the conditioning statistic is a set of linear statistics. That value is an upper bound on the error under truncated-signature conditioning, because the signature contains at least as much information.

### Method
The linear statistic of depth r is L(r)(X) = (X_T, ∫ t X_t dt, ..., ∫ t^{r-1} X_t dt). For log-GBM (dX = ν dt + σ dB, X_0 = 0, T = 1) the Bayes error under L(r) has the closed form E(L(r)) = 2 a_r T^2 E[σ^2] with a_r = r / (2(2r-1)(2r+1)), averaged over the parameter prior µ, σ ~ U[1.5, 2.5]. Since the time-augmented (TA) truncated signature generates a finer σ-algebra than L(r), the TA Bayes error is at most the LS value, with equality for r ≤ 2.

The estimator is a signature-conditioned flow-matching model with a 1D DiT backbone (patch size 8, 128-dim tokens, 7 blocks, 8 heads; conditioning injected via AdaLN-Zero). It is trained on 100k simulated log-GBM paths of length 1001 (parameters sampled per path) for 100 epochs (AdamW, lr 2e-4, batch 64). The conditioning vector is either the LS coordinates (taken from the TA log-signature) or the full TA log-signature at depth r (computed with iisignature, then level-wise scaled by x ↦ sign(x) log(1 + k!|x|)). At test time, for each of 1000 held-out reference paths, the model draws 30 samples with 1000 Euler steps. The empirical Bayes error is the mean discrete path MSE between the reference and its samples.

### Claim
On log-GBM at truncation depth r = 4, the sampler conditioned on linear statistics reaches path MSE 0.261 ± 0.005, matching the closed-form Bayes oracle of 0.260. The same sampler conditioned on the time-augmented log-signature reaches 0.197 ± 0.006, about 24% below the oracle bound.

### Claim Source
Table 7, page 19 (summary version in Table 1, page 8)

### Metric
Empirical Bayes reconstruction error (mean discrete integrated squared path error between reference and sample, over 1000 references × 30 samples; lower is better). ± is a 95% bootstrap half-width (1.96 × bootstrap SE) over the evaluation set, not over training seeds. The log-GBM LS Oracle is analytic.

### Comparison
Flow-matching sampler with TA-signature conditioning vs. the same sampler with LS conditioning and vs. the analytic LS Bayes oracle, all at depth 4 on the same log-GBM evaluation set

### Falsification Criterion
The claim is refuted if a reproduced LS-conditioned sampler's error at r = 4 differs from 0.260 by more than its bootstrap uncertainty plus a few percent, or if the TA-conditioned sampler's error is not clearly below 0.260 (for example above about 0.24).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x900 at 0x1CBD1FDCA40>

### Image Kind
table

### Caption
Table 7: Bayes reconstruction error with confidence intervals and inter-sample spread ratio. LS Oracle is analytic for log-GBM; for log-fBM and OU, it reports the mean with 95% confidence intervals based on the t-distribution over 10 numerical seeds. LS, TA, and TLL report full-sample empirical path-MSE means with normal-approximation 95% bootstrap half-widths, computed as 1.96 times the bootstrap standard error.

### Arxiv Url
https://arxiv.org/abs/2606.15332

### Openreview Url
https://openreview.net/forum?id=m3mr581T1G

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.15332

###  Split
train

---

## Paper 643
### Arxiv Id
2606.15749

### Title
OmniTraffic: A Controllable Generation Pipeline and Benchmark for Spatio-Temporal Traffic Reasoning

### Authors
['Maonan Wang', 'Zhengyan Huang', 'Kemou Jiang', 'Yuhang Fu', 'Jiayue Zhu', 'Yuxin Cai', 'Xingchen Zou', 'Qiaosheng Zhang', 'Yi Yu', 'Ding Wang', 'XI CHEN', 'Ben Chen', 'Yuxuan Liang', 'Zhiyong Cui', 'Man On Pun', 'Yirong Chen']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Roadside traffic cameras record lane usage, queues, special vehicles, incidents and signal phases, and multimodal LLMs are increasingly proposed as a natural-language interface to such footage. Existing traffic VQA benchmarks mostly test passive recognition on single images or videos from real cameras, which offer no control over intersection layout, viewpoints or signal phases and are expensive to annotate with lane-level structure. As a result, it is unclear whether MLLMs can reason about intersection topology, align views with a bird's-eye-view (BEV) map, or track how traffic evolves over time.

### Method
OmniTraffic rebuilds 12 real intersections as controllable 3D simulation scenes and renders synchronized multi-view, multi-timestep images together with structured metadata (lane topology, vehicle-to-lane assignment, signal phases, events). Rule-based templates turn the metadata into VQA pairs, which are then converted to four-option multiple-choice questions with distractors drawn from the same scene. Real surveillance footage from South Korea and Tianjin adds human-annotated questions for perception and temporal tasks. A 3,204-item human-verified test set covers 11 categories at three levels: L1 perception, L2 spatio-temporal reasoning (including View-BEV Mapping, which asks a model to match directional camera views to a BEV layout), and L3 signal-phase decision support.

Eleven MLLMs (e.g. Gemini-3-Pro-Thinking, GPT-5.2, Grok-4, Claude-Sonnet-4.5-Thinking, Qwen3-VL-235B-A22B-Thinking) are evaluated zero-shot. They use greedy decoding (temperature 0, at most 500 output tokens), the prompt template in Fig. 22, and a regex extraction of the A/B/C/D label, with up to three retries when no label can be parsed; responses that are still unparseable are scored as wrong. The metric is exact-match accuracy. Ten non-expert humans answer the same questions on a web platform without external aids.

### Claim
On the 3,204-item OmniTraffic test set, all 11 evaluated MLLMs score between 9.2% and 39.2% on View-BEV Mapping, against 100.0% for non-expert humans, and the best model overall (Gemini-3-Pro) reaches 72.4% average accuracy, against 92.9% for humans.

### Claim Source
Table 3, page 8

### Metric
Exact-match multiple-choice accuracy (%), higher is better; 4 options (chance about 25%); single run with greedy decoding, no error bars or seeds reported

### Comparison
11 proprietary and open-weight MLLMs vs. a human baseline of 10 non-expert evaluators, per task category and overall

### Falsification Criterion
A re-run of any of the listed models (or a comparable frontier MLLM) with the paper's protocol scores well above about 40% on View-BEV Mapping (e.g. above 60%), or the best model's overall accuracy comes within a few points of 92.9%. A check of the View-BEV items finding that they have wrong or ambiguous answers would also undermine the claim.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1330x672 at 0x1CBD1FDCC20>

### Image Kind
table

### Caption
Table 3: Performance comparison on the OmniTraffic benchmark (%). *, †, and ‡ denote the first, second, and third best model results.

### Arxiv Url
https://arxiv.org/abs/2606.15749

### Openreview Url
https://openreview.net/forum?id=5fv0JAYAwL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.15749

###  Split
train

---

## Paper 644
### Arxiv Id
2606.15893

### Title
BALTO: Balanced Token-Level Policy Optimization for Hallucination Mitigation

### Authors
['Ning Li', 'Zixuan Guo', 'Yan Xu', 'Wenbo Fei', 'Yifan Niu', 'Chang Luo', 'Yasheng Wang', 'Weiwen Liu', 'Yong Yu', 'Weinan Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In retrieval-grounded generation, LLMs often make faithfulness hallucinations: short unsupported spans (a wrong number, date or entity) inside answers that are otherwise correct. RL with a response-level faithfulness reward gives the same scalar advantage to every token, so one wrong number also penalises all the supported content. This can push the model toward short, conservative answers. The paper asks how to assign token-level credit so that RL removes hallucinated spans without making answers less informative.

### Method
During GRPO-style training (verl, 8 rollouts per prompt, batch 256, lr 1e-6, asymmetric clipping 0.2/0.28), an LLM verifier (Qwen3.5-35B-A3B) extracts checkable factual claims from each rollout, checks each claim against the reference documents, and for unsupported claims returns the minimal erroneous text span. These spans are aligned to rollout tokens. Tokens in the minimal erroneous spans are labelled hallucinated (H), tokens in supported claims are labelled faithful (F), and all other tokens (including the non-erroneous tokens inside a hallucinated claim) are neutral.

BALTO replaces the response-level group-relative advantage with a per-token advantage: -1 for hallucinated tokens, +N-/N+ for faithful tokens (so the advantages in each response sum to zero; if N+ = 0 only the -1 penalty is applied), and 0 for neutral tokens and for all tokens of responses with no hallucination. The clipped objective is normalised over |H|+|F| tokens only. Baselines are trained with the same verifier: GRPO_B (binary hallucination-free reward), GRPO_D (fraction of faithful claims as reward), and FSPO (GRPO_D reward and advantage, with the advantage sign inverted on faithful-claim tokens in negative-advantage responses and on hallucinated-claim tokens in positive-advantage responses). Evaluation uses the same verifier. Faith. is the percentage of test responses with no hallucinated claim.

### Claim
With Qwen3-8B trained and evaluated on RAGTruth, BALTO reaches 98.4% faithfulness (share of hallucination-free responses), vs. 92.0% for the strongest baseline GRPO_D, 89.8% for GRPO_B and 73.1% for FSPO, while also having the highest Q-Score (70.0 vs. 67.9 for GRPO_D).

### Claim Source
Table 1, page 8

### Metric
Faithfulness (%) = fraction of test responses with no claim judged unsupported by the Qwen3.5-35B-A3B evaluator, higher is better; Q-Score = Faith. x Info. No error bars: the paper reports no seeds, number of runs, std or confidence intervals.

### Comparison
BALTO vs. the RL baselines GRPO_B, GRPO_D and FSPO (same Qwen3.5-35B-A3B verifier and verl RL hyperparameters), plus SFT/DPO on verifier-corrected data, all trained from Qwen3-8B on the RAGTruth training split and evaluated on its test set

### Falsification Criterion
In a matched re-run on RAGTruth with Qwen3-8B, BALTO's faithfulness is not clearly above GRPO_D's (for example, a gap well under the reported 6.4 points, or within the variation seen across seeds), or BALTO reaches its faithfulness only with a Q-Score below GRPO_D's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x505 at 0x1CBD1FDCDD0>

### Image Kind
table

### Caption
Table 1: Main results (%) on ConFiQA, RAGTruth, and FinLLM-Eval using Qwen3-8B and Qwen3-4B. Bold and underlined scores represent the best and second-best results. [ref.] denotes the reference method for relative metrics, with Info. computed against Base and WR computed against BALTO.

### Arxiv Url
https://arxiv.org/abs/2606.15893

### Openreview Url
https://openreview.net/forum?id=juI26tTO3o

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.15893

###  Split
train

---

## Paper 645
### Arxiv Id
2606.16138

### Title
Closing the Approximation Gap in Simulation-free Latent SDEs

### Authors
['Henry Smith', 'Brian L Trippe', 'Scott Linderman']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Latent SDE models explain irregularly sampled, noisy time series as readouts of a latent stochastic process. They are fit by variational inference (VI), which needs a posterior over latent paths. Simulation-based VI integrates the posterior SDE at every gradient step, which is accurate but slow. Simulation-free VI methods such as SDE Matching and SVISE instead parameterize the posterior's Gaussian one-time marginals and derive a drift from them, so samples at any time can be drawn directly. However, the one-time marginals do not determine the path law: many drifts produce the same marginals. Each existing method fixes one drift, which restricts the posterior family. When posterior uncertainty is high, this can hurt both inference and the learned dynamics.

### Method
By the Fokker–Planck equation, any two drifts with the same one-time marginals q(x,t) differ by a q-divergence-free vector field. Only the path KL term of the ELBO depends on that choice. It is minimized by adding to a reference drift f_q (the SDE Matching 'square root' drift, eq. 4) the q-divergence-free component h of the residual r = f_p − f_q, which comes from a q-weighted Helmholtz decomposition. Helmholtz-SDE approximates h by whitening x so that each marginal is standard Gaussian, expanding r in normalized Hermite polynomials up to degree ℓ (coefficients by Gauss–Hermite quadrature or Monte Carlo), and solving for the optimal divergence-free field in that subspace. Training is ordinary simulation-free stochastic VI: random observation index, random KL time, Gaussian samples, and a corrected drift f_q + ĥ in the path-KL estimate. All experiments use ℓ = 1.

Noisy Lorenz setup (Appendix D.1): 3-D stochastic Lorenz (10, 28, 8/3) with process noise σ = 5 on T = 5, observed every Δt = 0.25 through a standardizing linear map with noise η = 0.3; 1024 training and 2048 test trials. The model has a K = 4 latent SDE with a neural-network prior drift, fixed identity diffusion, a learned Gaussian initial state and a linear-Gaussian readout (C, d learned; observation noise variance fixed at η²), learned jointly with the posterior. The ℓ = 1 Helmholtz correction is estimated by Monte Carlo (Stein estimand, N_mc = 1). The posterior uses Gaussian marginals with dense covariance, amortized by a GRU encoder plus an MLP over time; the same amortization is used for SDE Matching. Baselines: simulation-free SDE Matching and SVISE/ARCTA, and simulation-based SING and Latent SDE, run from their authors' codebases.

### Claim
On the noisy Lorenz attractor, Helmholtz-SDE learns a prior with symmetric KL 0.06 ± 0.00 to the true prior's one-time marginals and autocorrelation error 0.024 ± 0.002, against 0.26 ± 0.01 / 0.057 ± 0.001 for SDE Matching and 0.35 ± 0.02 / 0.052 ± 0.002 for SVISE. Its test negative ELBO is about 48 nats, against about 69 (SDE Matching) and 65 (SVISE).

### Claim Source
Figure 3, page 8

### Metric
Symmetric KL (nats) between learned and true prior one-time marginals, averaged over time (lower is better); autocorrelation error = entrywise RMSE of the global 3×3 autocorrelation matrix over lags τ ∈ [0, 2] (lower is better); negative ELBO per trial (lower is better, bar chart); posterior predictive LL at unobserved times (higher is better). ± is 2 standard errors over 10 replicates.

### Comparison
Helmholtz-SDE (ℓ = 1) vs. the simulation-free baselines SDE Matching and SVISE, with matched model, data and amortization. Simulation-based SING and Latent SDE are shown for reference.

### Falsification Criterion
With the same data-generation settings and 10 replicates, Helmholtz-SDE's symmetric KL to the true prior is not clearly below SDE Matching's (e.g. less than a 2× reduction, or overlapping ±2SE), or its autocorrelation error is not below both simulation-free baselines, or its negative ELBO is not lower than SDE Matching's by well over the error bars.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x477 at 0x1CBD1FDCE30>

### Image Kind
figure

### Caption
Figure 3: Helmholtz-SDE closes the gap between simulation-based and simulation-free VI algorithms on the noisy Lorenz attractor. nELBO and posterior predictive LL at unobserved times are averaged over trials; sym KL is averaged over one-time marginals. Autocorr error is the entrywise RMSE of the global 3×3 autocorrelation matrix, over lags τ ∈ [0, 2]. Errors are ±2SE over 10 replicates.

### Arxiv Url
https://arxiv.org/abs/2606.16138

### Openreview Url
https://openreview.net/forum?id=inTYe61WZF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.16138

###  Split
train

---

## Paper 646
### Arxiv Id
2606.16241

### Title
Structure-Semantic Co-optimized Latent Diffusion Model for Fast Visual Anagram Synthesis

### Authors
['Xiang Gao', 'Yunpeng Jia']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Visual anagrams are images that show one concept (e.g. 'a girl') and a different concept (e.g. 'an elderly man') after a fixed transformation such as a flip or rotation. Zero-shot methods generate them with pretrained text-to-image diffusion models by denoising the image and its transformed view in parallel, each conditioned on its own prompt, and averaging the two noise predictions at every step. Existing methods mostly use slow pixel-space models at 256x256. Moving this to a fast few-step latent model (SDXL-Turbo) is attractive, but the paper argues that naive noise averaging then produces structural conflicts between views and diluted semantics.

### Method
S2CO-Anagram runs multi-view parallel denoising with SDXL-Turbo (T=4 steps, CFG w=1.5, 512x512). At each step the latent z_t and its transformed view g(z_t) are passed through the UNet with prompts P1 and P2, and the two noise predictions are fused. Three components are added on top, with a K=5 inner optimization loop per denoising step: (1) Null-Text Structure Alignment (NTSA): the null-text CFG embedding is updated by gradient descent (lr 0.1) on a View-Cycle Low-Frequency Consistency loss, the squared difference between the low-frequency 1D-DCT components (lowest th=5 percent along h and along w) of the Tweedie-predicted clean latents of view 1 and of view 2 mapped back by g^-1; (2) Semantic Enhancement (SE): z_t is updated by gradient ascent (lr 0.5) on the sum of cross-attention activations for the key word of each prompt, restricted to locations above the 60th percentile; (3) Attention-guided noise fusion: the two noise predictions are combined with per-pixel weights proportional to each view's key-word attention map instead of a plain average. Final images average D(z0) with the inverse-transformed decode of g(z0).

Evaluation uses the CIFAR10 2-views prompt-pair set (from Anagram-MTL): for each prompt pair, 10 images with different seeds, metrics averaged. Metrics are A_min (worse of the two view-prompt CLIP similarities), concealment score C (softmax-based CLIP discrimination between views/prompts), A_avg (mean view-prompt CLIP similarity), and LAION Aesthetics Predictor V2 score (AS). The ablation in Table 2 switches each component on or off; the all-off row is plain SDXL-Turbo multi-view denoising with average noise fusion.

### Claim
On CIFAR10 2-views with SDXL-Turbo (T=4), adding NTSA, SE and attention-guided fusion to plain averaged multi-view denoising raises A_min from 0.2463 to 0.2726, C from 0.6672 to 0.6918, A_avg from 0.2658 to 0.2824 and aesthetic score from 4.64 to 6.14, with NTSA alone accounting for most of the gain (A_min 0.2703, AS 5.58).

### Claim Source
Table 2, page 10

### Metric
A_min, C, A_avg (CLIP-based, higher is better) and LAION aesthetic score AS (higher is better); averaged over prompt pairs x 10 seeds; no error bars or std reported

### Comparison
Full S2CO-Anagram vs. the same SDXL-Turbo multi-view denoising with all three components disabled (average fusion), plus single- and double-component variants

### Falsification Criterion
With all settings matched, the full method fails to beat the all-off baseline on A_min by a margin larger than the seed-to-seed spread of the mean, or NTSA alone does not improve A_min and AS over the all-off baseline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x744 at 0x1CBD1FDCFE0>

### Image Kind
table

### Caption
Table 2: Quantitative ablation study on the contributions of the key model components. (Image also shows Table 1, the cross-method comparison, and Table 3, the DCT threshold ablation.)

### Arxiv Url
https://arxiv.org/abs/2606.16241

### Openreview Url
https://openreview.net/forum?id=vWSKzHnaou

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.16241

###  Split
train

---

## Paper 647
### Arxiv Id
2606.16454

### Title
SDS-LoRA: Overcoming Anisotropic Gradient Scaling in Low-Rank Adaptation

### Authors
['JungHun Oh', 'Sungyong Baik', 'Kyoung Mu Lee']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LoRA fine-tunes a large pretrained model by learning a low-rank weight update ΔW = sBA, but it still trails full fine-tuning. The paper argues that part of this gap comes from how gradients flow through the low-rank factors. The full gradient G is multiplied by the singular values of B (for A's gradient) and of A (for B's gradient). When those singular values are skewed, the gradient is pushed toward a few dominant directions ('anisotropic gradient scaling'). This lowers its effective rank and worsens how well the implied update approximates G.

### Method
SDS-LoRA reparameterizes the update as ΔW = s(Q_B A + B Q_A^T). Q_A and Q_B are orthonormal bases of the row space of A and the column space of B, obtained by QR decomposition of A^T and B, and they are treated as constants (detached) in the backward pass. The gradients are then ∇A = s Q_B^T G and ∇B = s G Q_A, so the singular values of A and B never scale the gradient. The forward pass can still represent any rank-r update. Training starts with T = 10 warm-up iterations of standard LoRA. The warm-up ΔW is then converted via truncated SVD (A = Σ V^T / 2s, B = U Σ / 2s, Q_A = V, Q_B = U) and the optimizer state is reset. During main training, Q_A and Q_B are recomputed on a schedule with k = 5 phases, where the update interval in phase i is i steps.

For the vision experiments, ViT-Base (224px, patch 16) gets LoRA adapters on the 'query' and 'value' projections. It is trained with AdamW (β1 = 0.9, β2 = 0.999, no weight decay), a cosine schedule and batch size 64; for Cars, 5 epochs at learning rate 5e-3. The scale is s = α/√r with α = 4 (rsLoRA-style) for all methods except plain LoRA, which uses s = 2. The baselines are LoRA, rsLoRA, LoRA+ (learning-rate ratio 4), PiSSA and DoRA, all reproduced by the authors in the same setup. Results are mean ± std over 3 trials.

### Claim
On Stanford Cars with ViT-Base, SDS-LoRA reaches 80.41 ± 0.20% top-1 accuracy at rank 8, vs. 79.05 ± 0.25% for the best baseline (LoRA+). At rank 32 it reaches 82.95 ± 0.25%, vs. 81.48 ± 0.20% for the best baseline (plain LoRA).

### Claim Source
Table 11 (Appendix G), page 21; the ViT-Base rows also appear as Table 3, page 8

### Metric
Top-1 test accuracy (%), higher is better; ± is std over 3 trials

### Comparison
SDS-LoRA vs. LoRA, rsLoRA, LoRA+, PiSSA and DoRA at the same rank (8 and 32), with the same backbone, epochs, learning rate and batch size; full fine-tuning (84.26 ± 0.19) shown as reference

### Falsification Criterion
With ViT-Base on Cars, at rank 8 or rank 32, some baseline's mean accuracy comes within about one seed std of SDS-LoRA's, or exceeds it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=847x730 at 0x1CBD1FDD040>

### Image Kind
table

### Caption
Table 11: Results on image classification tasks.

### Arxiv Url
https://arxiv.org/abs/2606.16454

### Openreview Url
https://openreview.net/forum?id=fQrxSvxZkd

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.16454

###  Split
train

---

## Paper 648
### Arxiv Id
2606.17513

### Title
Geometry-Aware Post-Hoc Uncertainty Quantification in Operator Learning

### Authors
['Oriol Vendrell-Gallart', 'Nima Negarandeh', 'Ramin Bostanabad']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural operators such as Transolver are fast surrogates for PDE solvers on irregular meshes and point clouds, but they produce deterministic point predictions with no uncertainty estimate. Deep ensembles are the standard way to add calibrated uncertainty but multiply training cost. Cheaper post-hoc methods (Laplace approximation, input perturbation) work in weight or input space and can be poorly calibrated, especially when the geometry varies across samples. A post-hoc method that gives ensemble-quality calibration from a single trained operator would make UQ practical for large geometry-varying PDE datasets.

### Method
REEF-GP keeps a pretrained Transolver frozen and fits a Gaussian process to its pointwise residuals, v(x) − Gθ(u,a)(x). Each GP input is the query coordinate x, the input-function encoding u (if present), and hidden features h taken from three Transolver layers (first, one picked by CKA, last). The kernel is a product k_space(x,x') · k_fun(u,u') · k_base(ρ(h),ρ(h')), where ρ is a spectral-normalized MLP. Noise is heteroscedastic, with a variance σψ²(z̄) given by a spectral-normalized network, plus a global noise term σn². All hyperparameters are trained by minimizing the exact GP negative log marginal likelihood on random subsets of Ns = 5,000 points per step, with early stopping on validation loss.

For inference, K GP experts share the hyperparameters, each conditioned on a different random subset of Ns training points. Their predictions are combined with a uniformly weighted generalized product of experts, and the resulting mean and variance are added to the frozen Transolver prediction. Baselines use the same Transolver backbone and data split (ShapeNet Car: 500 train / 100 val / 250 test cars, 3,500 surface points each, predicting surface pressure). They are a deep ensemble of 5 independently trained Transolvers, MC Dropout (p = 0.1, 50 passes), PNO, input perturbation (Gaussian noise σ = 1e-2, 50 passes), last-layer Laplace (LUNO-LA), and DVE-spatial. Metrics are test-set NLL, CRPS, NIS and energy score.

### Claim
On ShapeNet Car (3D surface pressure, 500 training cars), REEF-GP fitted post hoc to a frozen Transolver reaches test NLL 2.84 ± 0.09. This is lower than the 5-member deep ensemble (4.16), PNO (4.98 ± 1.52), input perturbation (13.44 ± 1.14) and LUNO-LA Laplace (33.55 ± 23.43), while rL2 stays at the base model's level (8.52 vs 8.62%).

### Claim Source
Table 1, page 7

### Metric
Gaussian negative log-likelihood of the test-set pointwise predictions (lower is better; definition in Appendix H). ± is the spread over the 5 random seeds {0,1,2,3,4} that the paper uses for all experiments; the tables do not say outright whether it is a standard deviation, though the paper's figures use ±1 std over the same seeds. The deep ensemble has a single value with no ±.

### Comparison
REEF-GP vs. Deep Ensemble (5 Transolvers), MC Dropout, PNO, Input Perturbation, LUNO-LA and DVE-spatial, all on the same Transolver backbone and the same ShapeNet Car split

### Falsification Criterion
On ShapeNet Car with the paper's split, REEF-GP's test NLL is not clearly below the deep ensemble's (e.g. ≥ 4.16, or within the seed std), or not clearly below the best post-hoc baseline (input perturbation or LUNO-LA), or fitting REEF-GP increases rL2 noticeably above the base Transolver.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x772 at 0x1CBD1FDD130>

### Image Kind
table

### Caption
Table 1: Evaluation metrics on representative 2D (Airfoil) and 3D (ShapeNet Car) benchmarks. Lower is better (↓). Best in bold, second best underlined. Base is the deterministic Transolver without UQ; rankings exclude Base. REEF-GP is our approach. Metrics are defined in Appendix H.

### Arxiv Url
https://arxiv.org/abs/2606.17513

### Openreview Url
https://openreview.net/forum?id=MCqeT1uJm2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.17513

###  Split
train

---

## Paper 649
### Arxiv Id
2606.17541

### Title
Offline Preference-Based Trajectory Evaluation

### Authors
['Fernando Diaz']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Agent benchmarks usually score each trajectory by binary terminal success, and compare systems by success rate. This throws away partial progress and how quickly the agent got there, so many instance-level comparisons between two systems are ties. Ties shrink the effective sample size, make it harder to separate systems, and may contribute to apparent benchmark saturation. The paper proposes comparing pairs of trajectories directly through temporal preferences over their return-versus-time profiles. It also measures how much signal this recovers.

### Method
A trajectory is a nondecreasing normalized return curve f(t) in [0, 1], and g(R) is the first step at which return R is reached (infinity if never). Metric baselines are success rate SR = 1[g(1) < inf], partial return PR = max_t f(t), and reference-free SPL = success / trajectory length. Each metric gives a pairwise preference Δ = μ(f) − μ(f′). The proposed preferences are computed directly on a pair of trajectories. Lexicographic Return (LR) is sgn[g′(R*) − g(R*)] at the highest return level R* where the two times-to-return differ. Return-Paired Preference (RPP) sums, over the segments of the sorted union of both trajectories' return levels (plus 0 and 1), the segment width times sgn[g′(R̂k) − g(R̂k)], with ∞ − ∞ = 0. Interval-Paired Preference (IPP) does the same with the time increments between consecutive levels.

Tie rate is the percentage of instance-level comparisons (pairs of systems on the same task instance) with Δ = 0. It is averaged over tasks within each benchmark and then over benchmarks. The benchmarks are AgentBoard (6 tasks, 12 models, with subgoal progress scores), OpenHands-Index (4 tasks, success and step count only), TheAgentCompany (partial terminal score and step count), TALES (Jericho and ScienceWorld, about 50 models), and a self-generated sub-goal RL set (Taxi, DoorKey, FourRooms). Tasks with fewer than 30 instances are removed.

### Claim
On AgentBoard trajectories (6 tasks, 12 models), the trajectory preferences LR, RPP and IPP tie on 33.3%, 34.9% and 36.1% of instance-level comparisons. Success rate ties on 78.9% and partial return, the strongest scalar baseline, on 43.5%. Averaged over all five benchmarks, ties fall from 74.9% (SR) and 49.7% (PR) to 33.9-35.1%.

### Claim Source
Table 8, page 19 (appendix); aggregate in Table 2d, page 8

### Metric
Tie rate: % of instance-level system-pair comparisons with zero preference, lower is better. Computed exactly with no error bars, averaged over tasks within a benchmark.

### Comparison
LR, RPP, IPP (trajectory preferences) vs. SR, PR, SPL (scalar metrics turned into preferences), on the same logged trajectories

### Falsification Criterion
Recomputing tie rates on the public AgentBoard logs, RPP (or LR) ties on about as many comparisons as PR (e.g. a gap under 5 percentage points), or SR's tie rate is far below about 79%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x291 at 0x1CBD1FDD2B0>

### Image Kind
table

### Caption
Table 8: Tie rate (% of instance comparisons with zero difference), averaged within benchmark.

### Arxiv Url
https://arxiv.org/abs/2606.17541

### Openreview Url
https://openreview.net/forum?id=M1eNDOOTeU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.17541

###  Split
train

---

## Paper 650
### Arxiv Id
2606.17645

### Title
Beyond Domains: Reusing Web Skills via Transferable Interaction Patterns

### Authors
['Shiqi He', 'Yue Cui', 'Feijie Wu', 'Xinyu Ma', 'Jiaheng Lu', 'Yaliang Li', 'Bolin Ding', 'Mosharaf Chowdhury']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM web agents usually act by calling one low-level browser tool (click, fill, select) per LLM call, so long tasks need many sequential, costly LLM calls. Skill-library methods (ASI, SkillWeaver, PolySkill) compress repeated action sequences from past successful trajectories into callable skills, so that one skill call replaces several LLM-generated primitives. These libraries are retrieved mostly by instruction text or site metadata, so they are rarely reused on websites from new domains, where the wording differs even when the interaction (e.g. fill a form and press submit) is the same.

### Method
SkillMigrator stores each induced skill as a 'transferable interaction pattern' (TIP): a one-sentence intent, an operation template (e.g. search, fill-and-submit, click-by-text) mined by clustering training trajectories on action shape, a slot schema in which each slot has a descriptor and a synonym set, and the cleaned accessibility-tree skeleton of the page where the skill was induced. At test time, for each planner subtask, skills from one global library are scored by α·cosine(embedding of subtask + page summary, embedding of skill descriptor) + (1−α)·(1 − normalized tree edit distance between the stored skeleton and the live page's tree), using all-MiniLM-L6-v2 and APTED, with α = 0.6. If the top score is at least β = 0.20, slot values are matched from the subtask's instantiation dict (or extracted from the instruction) and slots are bound to live page controls via two Hungarian assignments over embedding similarities, and the template's deterministic plan emits the primitives with no LLM call. Otherwise the agent falls back to a ReAct step.

Baselines are ReAct (no skills), ASI and PolySkill, with skills induced from the same training trajectories using each method's own pipeline. Everything uses GPT-4.1 with Playwright accessibility snapshots and the same tool-calling action schema. On Mind2Web (cross-task / cross-website / cross-domain splits, success judged by a GPT-4.1 judge), the main metric is N̄, the mean number of LLM-generated primitive actions on successful trajectories (skill calls count zero), reported along with success rate (SR) and library size. Results are given for a static library and for an +Update regime that induces skills online.

### Claim
On Mind2Web cross-domain with GPT-4.1 and a static skill library, SkillMigrator needs N̄ = 6.6 LLM actions per successful trajectory vs. 7.2 for PolySkill and 7.6 for ASI (an 8% reduction vs. PolySkill), at a similar success rate (59.4% vs. 60.1%). The same ordering holds on cross-task (5.8 vs. 6.3) and cross-website (6.2 vs. 6.8).

### Claim Source
Table 3, page 8

### Metric
N̄ = average number of LLM-generated primitive actions on successful trajectories (lower is better); SR = task success rate (%, higher is better). Means over three seeds; no standard deviations or error bars are reported.

### Comparison
SkillMigrator vs. PolySkill and ASI (static library, skills induced from the same training trajectories), plus ReAct with no skills, on the Mind2Web cross-task, cross-website and cross-domain splits with GPT-4.1

### Falsification Criterion
On the Mind2Web cross-domain split, SkillMigrator's N̄ is not lower than PolySkill's by a clear margin (e.g. less than about 0.3 actions, or within seed-to-seed variation), or the reduction only appears together with a substantially lower success rate (more than about 2 points below PolySkill).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x538 at 0x1CBD1FDD3D0>

### Image Kind
table

### Caption
Table 3: Mind2Web success rate, average LLM-action count N̄, and library size |K| on the three generalisation splits with GPT-4.1. Methods are reported in two regimes: a static library (rows without the (+Update) suffix) fixed before evaluation, and an +Update regime (rows tagged (+Update)) in which new skills are induced online during evaluation.

### Arxiv Url
https://arxiv.org/abs/2606.17645

### Openreview Url
https://openreview.net/forum?id=Q7POeVFd8V

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.17645

###  Split
train

---
