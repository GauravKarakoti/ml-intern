# NeurIPS 2026 Papers — Batch 23

## Paper 221
### Arxiv Id
2603.14145

### Title
MMOU: A Massive Multi-Task Omni Understanding and Reasoning Benchmark for Long and Complex Real-World Videos

### Authors
['Arushi Goel', 'Sreyan Ghosh', 'Vatsal Agarwal', 'Nishit Anand', 'Kaousheik Jayakumar', 'Lasha Koroshinadze', 'Yao Xu', 'Katie Lyons', 'James Case', 'Siddharth Gururani', 'Karan Sapra', 'Kevin Shih', 'Abhinav Shrivastava', 'Ramani Duraiswami', 'Dinesh Manocha', 'Andrew Tao', 'Bryan Catanzaro', 'Mohammad Shoeybi', 'Wei Ping']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Multimodal LLMs are usually evaluated on one modality at a time, and most video benchmarks either ignore audio or use short clips. MMOU is a benchmark of 20,000 human-written multiple-choice questions (15K test, 5K test-mini) on 11,877 long YouTube videos (average about 9 minutes, up to 2 hours). It aims to test joint audio-visual reasoning over long time spans, and the authors claim that every question needs both modalities.

### Method
Eleven expert annotators wrote open-ended questions for each video and tagged them with 13 skill types (temporal, counting, needle-in-a-haystack, and others). GPT-5.2 then turned each question into a 10-option multiple-choice item with 9 distractors (4 grounded in the video, 5 out of context), and in 13% + 13% of test items 'None of the above' replaces the correct answer or a wrong option. Random chance is 10%.

Models are scored by micro-averaged accuracy on the 15K test set. Answers are parsed with regular expressions, option order is shuffled 5 times with a majority vote over the 5 answers, and each model gets the best of several prompt variants. The same Qwen3-Omni-30B-A3B-Instruct model is run once with audio+video input and once in audio-only mode. Vision-only Qwen3-VL models, text-only LLMs (question and options only) and cascaded caption-then-LLM pipelines serve as further reference points.

### Claim
On the MMOU test set (15,000 ten-option questions), Qwen3-Omni-30B-A3B-Instruct scores 46.0% with audio+video input but only 35.6% when it gets audio alone, and the text-only Qwen3-235B (no audio or video) scores 37.5%.

### Claim Source
Table 3, page 7

### Metric
Micro-averaged multiple-choice accuracy (%), higher is better; majority vote over 5 option-order shuffles, best prompt variant per model; no error bars or seeds reported

### Comparison
Same model (Qwen3-Omni-30B-A3B-Instruct) with audio+video vs. audio-only input; text-only Qwen3-235B and vision-only Qwen3-VL-32B-Instruct as reference points

### Falsification Criterion
Evaluating Qwen3-Omni-30B-A3B-Instruct on the MMOU test (or test-mini) set with the paper's protocol, the gap between audio+video and audio-only accuracy is under about 5 points, or audio+video accuracy is not clearly above the text-only Qwen3-235B baseline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x758 at 0x1CBD1E0C440>

### Image Kind
table

### Caption
Table 3: Performance breakdown across video domains and video durations for closed-source, open access, and open-source audio-visual MLLMs, video-only, audio-only MLLMs, and text-only LLMs.

### Arxiv Url
https://arxiv.org/abs/2603.14145

### Openreview Url
https://openreview.net/forum?id=i7REhEhgfx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.14145

###  Split
train

---

## Paper 222
### Arxiv Id
2603.14326

### Title
ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation

### Authors
['Jungwoo Oh', 'Hyunseung Chung', 'Junhee Lee', 'Min-Gyu Kim', 'Hangyul Yoon', 'Ki Seong Lee', 'Youngchae Lee', 'Muhan Yeo', 'Edward Choi']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Multimodal LLMs for electrocardiogram (ECG) interpretation are usually evaluated with an LLM-as-a-judge that compares generated explanations to reference text that was itself written by an LLM, and the judge never looks at the signal. That kind of evaluation rewards fluent, textbook-sounding rationales but cannot tell whether a model actually located and measured the waveform evidence behind a diagnosis. The authors build a benchmark that checks each reasoning step against ground truth extracted directly from the raw 12-lead signal.

### Method
An automated pipeline (U-Net3+ wave delineation, post-processing, measurement, then rule-based mapping to findings and diagnoses via clinician-validated logic diagrams) produces ground-truth reasoning paths for 17 core ECG diagnoses. Samples from PTB-XL (3,084) and MIMIC-IV-ECG (3,359) are kept only when the dataset label agrees with the pipeline, balanced 100 positive / 100 negative per diagnosis, and reviewed manually. Vision models receive the ECG rendered as a standard 12-lead image with the ecg-plot package (OpenTSLM gets a 100 Hz time series), a fixed system prompt, and temperature 0.

Each sample is a multi-turn multiple-choice dialogue: an Initial Diagnostic Question (scored as IDA), then for each required finding a loop of Criterion Selection, Finding Identification, ECG Grounding (lead, wave-segment and measurement-range questions) and Diagnostic Decision (yes / no / further findings required). Gemini-3-Flash only maps free-text answers to options. Completion (Hard) is the percentage of samples answered correctly end to end; Depth (0-4) is the mean number of loop steps passed per finding, with ground-truth history supplied after a failure; GT-RDA is diagnostic accuracy when the full ground-truth reasoning history is given before the final decision.

### Claim
On the PTB-XL split, Qwen3-VL-8B-Instruct reaches only 5.80% Completion (Hard) and an average Depth of 1.52 out of 4 (which the authors read as passing criterion selection but stalling at finding identification/ECG grounding; no per-step breakdown is reported for Qwen3-VL), while its diagnosis accuracy rises from 53.70% (IDA, no reasoning) to 87.48% when the ground-truth reasoning history is supplied (GT-RDA); no model in Table 1 exceeds 6.84% Hard completion or 2.08 Depth on PTB-XL.

### Claim Source
Table 1, page 7

### Metric
IDA, Completion (Hard/Soft) and GT-RDA in % (higher is better); Depth on a 0-4 scale (higher is better). Single deterministic run (temperature 0); no error bars or seeds reported.

### Comparison
Within one model on the same samples: IDA vs. GT-RDA, and Completion/Depth vs. the 4-step maximum; across 19 models (ECG-specific, medical, general, proprietary). Reference points from the appendix: random answering gives 0.24% Hard completion and Depth 0.32 (Table 9); two physicians reach 56-71% Hard completion on a 73-case PTB-XL subset (Table 7).

### Falsification Criterion
Running Qwen3-VL-8B-Instruct on the released PTB-XL split with the authors' protocol gives Completion (Hard) well above ~10%, Depth at or above 2.5, or a GT-RDA that is not clearly (e.g. 20+ points) above IDA.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x1283 at 0x1CBD1E0C3B0>

### Image Kind
table

### Caption
Table 1: Quantitative benchmark results of the evaluated models on ECG-Reasoning-Benchmark across both PTB-XL and MIMIC-IV-ECG source datasets. Models are grouped into ECG-specific, medical domain, general domain, and proprietary categories, with the highest score for each metric highlighted in bold within its respective source dataset.

### Arxiv Url
https://arxiv.org/abs/2603.14326

### Openreview Url
https://openreview.net/forum?id=GQObdYuYZB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.14326

###  Split
train

---

## Paper 223
### Arxiv Id
2603.14371

### Title
OxyGen: Unified KV Cache Management for VLA Inference under Multi-Task Parallelism

### Authors
['Xiangyu Li', 'Huaizhi Tang', 'Xin Ding', 'Weijun Wang', 'Ting Cao', 'Yunxin Liu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Mixture-of-Transformers (MoT) vision-language-action models such as π0.5 share one VLM backbone between an action expert (flow matching) and a language expert (autoregressive text), so one model can control a robot and produce text such as memory notes or narration at the same time. Existing inference stacks run each task as its own forward pass ('isolated execution'): the same observation is prefilled twice, and long language generation delays the next action chunk. On on-board GPUs this lowers the action frequency the robot can sustain.

### Method
OxyGen keeps the KV cache as a shared resource managed across tasks and control frames. (A) Cross-task KV sharing: each frame's observation is prefilled once, and the resulting KV cache is used both by the action expert for its S denoising steps and as the starting cache of a new language request. (B) Cross-frame continuous batching: every frame, all unfinished language requests (from this and earlier frames) are stacked into one batch and advanced by k decoding steps; finished requests are evicted and the rest keep their caches for the next frame. With one new request per frame and N tokens per request, the steady-state batch size is N/k.

The baseline ('sequential isolated execution') is openpi running π0.5 action generation and then language generation (prefill + N decoding steps) one after the other inside each frame, with language generation following a community reproduction because openpi does not release it. Action frequency = action horizon H / mean frame latency, with H = 10. Figure 5 reports the speedup ratio of OxyGen's action frequency over the baseline at N = 30 total decoding steps, for the LIBERO, ALOHA and DROID input configurations (camera views, resolution, action dimensions), denoising steps S ∈ {5, 10, 15, 20} and per-frame decoding budgets k ∈ {1, 2, 3, 5, 10}. Since both systems produce the same number of language tokens per frame at steady state, the same ratio applies to language throughput.

### Claim
For π0.5 in the LIBERO configuration with S = 10 denoising steps and N = 30 language tokens per request (one new request per frame), OxyGen raises action frequency over sequential isolated openpi execution by 3.72x at k = 1, 2.98x at k = 5 and 2.22x at k = 10 decoding steps per frame.

### Claim Source
Figure 5, page 8

### Metric
Speedup ratio of action frequency (H / mean end-to-end frame latency), OxyGen over baseline; higher is better. No error bars, number of runs, or run-to-run spread are reported. Values are printed in the heatmap cells.

### Comparison
OxyGen (cross-task KV sharing + cross-frame continuous batching) vs. sequential isolated execution in openpi, same model, inputs, N, S and GPU. Hardware is not stated in the Figure 5 caption; the matching ablation numbers in Section 4.3 (175.8 ms at N = 30, k = 5) are on RTX 4090.

### Falsification Criterion
Running openpi π0.5 with the LIBERO inputs at S = 10, N = 30 on an RTX 4090-class GPU, the ratio of baseline frame latency to OxyGen frame latency is clearly below the reported values, e.g. under 2.5x at k = 5 or under 3x at k = 1, or OxyGen's per-frame latency exceeds the baseline's in any setting with N > k.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1388x527 at 0x1CBD1E0C4A0>

### Image Kind
figure

### Caption
Figure 5. Speedup ratio for action frequency of OxyGen vs. baseline across LIBERO, ALOHA, and DROID configurations (subplots), action denoising steps S (y-axis), and decoding steps per frame k (x-axis), with total decoding steps fixed at N = 30. The speedup is primarily affected by k, while the configuration choice and S have smaller impact.

### Arxiv Url
https://arxiv.org/abs/2603.14371

### Openreview Url
https://openreview.net/forum?id=pGA2narTk6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.14371

###  Split
train

---

## Paper 224
### Arxiv Id
2603.15228

### Title
HYDRA: Representation Harmonized Tokenization for Multimodal Generation and Understanding

### Authors
['Xuerui Qiu', 'Yutao Cui', 'Guozhen Zhang', 'Junzhe Li', 'Yaqi Zhao', 'Xiao Zhang', 'Yang Li', 'Songtao Liu', 'Jian Zhang', 'Yu Shi', 'Zhao Zhong', 'Liefeng Bo']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Unified multimodal models try to do image understanding and image generation in one network, but the two tasks want different visual representations: understanding benefits from high-dimensional semantic features (e.g. CLIP/InternViT), while generation wants compact, structure-preserving latents (e.g. a VAE). Existing native unified models either use two separate encoders, stack a semantic encoder on top of a VAE, or force one encoder to serve both, each of which costs either reconstruction fidelity or semantic quality. A single tokenizer that reconstructs images well while keeping semantic features would let one model share one visual representation for both tasks.

### Method
HYDRA-TOK is a single ~300M-parameter ViT initialized from InternViT-2.5 and split into a Gen-ViT (first 12 blocks), a Generation-Semantic Bottleneck (GSB), and a Sem-ViT (last 12 blocks). The GSB projects Gen-ViT features to a low-dimensional Gaussian latent (C = 64 channels, mean and log-variance, KL weight 1e-4), then projects the mean back up (H_bn = mu W_unproj) with a cosine-consistency loss (weight 1.0) to the pre-bottleneck features; H_bn is what the Sem-ViT consumes. A lightweight pixel flow-matching decoder conditioned on the sampled GSB latent reconstructs the image (flow-matching + 0.1 LPIPS + 0.075 GAN loss). Intermediate Gen-ViT and Sem-ViT features are also distilled (cosine) toward a frozen InternViT teacher.

Training: stage 1 trains encoder and decoder end-to-end for 300k iterations (batch 256, lr 2e-5) on ImageNet-1.2M + CC-12M + SAM-10M with reconstruction + regularization + distillation losses; stage 2 freezes the encoder and fine-tunes only the decoder for 100k iterations (lr 1e-5) with GAN loss and no distillation. Table 3 evaluates reconstruction on the ImageNet-1K validation set (PSNR, SSIM, rFID); the 256-resolution HYDRA-TOK row is the 448-trained model with images resized to 256.

### Claim
On the ImageNet-1K validation set at 256x256, the pure-ViT HYDRA-TOK (trained at 448, resized to 256) reconstructs images with 36.39 PSNR and 0.08 rFID, better than the best unified tokenizer baseline UniFlow in the same 448-trained/256-evaluated setting (33.23 PSNR, 0.26 rFID; SSIM tied at 0.96) and than FLUX-VAE at 256 (32.74 PSNR, 0.18 rFID), with baseline numbers as listed in the paper's Table 3.

### Claim Source
Table 3, page 8

### Metric
PSNR (higher better), SSIM (higher better), rFID (lower better) on ImageNet-1K val; single numbers, no seeds or error bars reported

### Comparison
HYDRA-TOK vs. unified tokenizers (UniFlow, UAE, UniTok, UniLIP, TokenFlow, BLIP3-o, QLIP, RAE) and generation-only tokenizers (SD-VAE, FLUX-VAE, VA-VAE, DC-AE)

### Falsification Criterion
Evaluating the released HYDRA-TOK checkpoint on ImageNet-1K val at 256 (448-trained, resized) gives rFID not clearly below UniFlow's (e.g. >= 0.26) or PSNR not above 33.23 when UniFlow is evaluated with the same script; or a retrained HYDRA-TOK does not beat UniFlow on either metric.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=527x672 at 0x1CBD1E0C680>

### Image Kind
table

### Caption
Table 3: Reconstruction results on the ImageNet-1K validation set. † indicates models trained at a resolution of 448 and resized to 256 for evaluation.

### Arxiv Url
https://arxiv.org/abs/2603.15228

### Openreview Url
https://openreview.net/forum?id=sNTc0XTEDc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.15228

###  Split
train

---

## Paper 225
### Arxiv Id
2603.15300

### Title
GATE-AD: Graph Attention Network Encoding for Few-Shot Industrial Visual Anomaly Detection

### Authors
['ANGELOS PSYRRIS', 'Yannis Panagakis', 'Maria Vakalopoulou', 'Georgios Th. Papadopoulos']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Few-shot industrial visual anomaly detection asks a model to detect and localize defects in product images when it has only 1 to 8 defect-free reference images per product category and no defective examples. Strong current methods (e.g. AnomalyDINO) score each test patch by its distance to the nearest stored normal patch feature from a frozen self-supervised ViT. This judges each patch by its own appearance. The paper argues that defects instead break the consistency between a patch and its spatial neighbours, so normality should be modelled through local context.

### Method
Patch tokens are extracted from a frozen DINO ViT, averaging the last 8 layers. On VisA the backbone is DINOv3 ViT-B/16 at 512 px. Each patch is a node on a fixed 8-neighbour spatial grid graph. A 3-layer Graph Attention Network (hidden size 256) maps the graph to node representations. Representation alignment (RA) projects the GAT output through an MLP g and the frozen ViT token through a linear layer q into a shared 256-d latent space. Training uses only the k normal support images. It minimises the Scaled Cosine Error (gamma = 2) between the two projections on a masked subset of nodes (20% replaced by a learnable mask token), with attention dropout 0.3, Adam at lr 3e-4, and up to 2,000 epochs with early stopping.

At test time the per-patch anomaly score is the SCE between the GAT prediction and the projected ViT target, computed over all nodes. The image score is the mean of the top 1% of patch scores on VisA. The ablation baselines are: 'DINO 1-NN', which scores each query patch by its nearest normal DINO patch feature as in AnomalyDINO (no graph, no RA), and 'DINO + RA', which uses the same features projected into the RA space and scored with SCE, with no relational modelling. All variants share the dataset-specific configuration and are run over 3 support-set seeds.

### Claim
On VisA 1-shot, with the same frozen DINOv3 ViT-B/16 features and configuration, GATE-AD reaches image-level AUROC 93.5 ± 0.2, compared with 87.4 ± 1.1 for patch nearest-neighbour scoring (DINO 1-NN) and 88.7 ± 0.3 for the non-graph DINO + RA variant.

### Claim Source
Table 2, page 8

### Metric
Image-level AUROC (%, higher is better), mean ± std over 3 support-set seeds; pixel-level AUROC is also reported

### Comparison
Full GATE-AD (GAT + RA + masking + attention dropout) vs. DINO 1-NN and DINO + RA (no graph), plus the other component ablations, all under the same dataset-specific configuration

### Falsification Criterion
On VisA 1-shot, over 3 support-set seeds, GATE-AD's image AUROC is not at least about 3 points above the DINO 1-NN baseline built on the same backbone features, or DINO + RA comes within the seed std of GATE-AD.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x911 at 0x1CBD1E0C6E0>

### Image Kind
table

### Caption
Table 2: Component ablation of GATE-AD on MVTec AD, VisA, and MPDD (%, mean±std).

### Arxiv Url
https://arxiv.org/abs/2603.15300

### Openreview Url
https://openreview.net/forum?id=bN9jwBjZqY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.15300

###  Split
train

---

## Paper 226
### Arxiv Id
2603.15647

### Title
Steering Frozen LLMs: Adaptive Social Alignment via Online Prompt Routing

### Authors
['Zeyu Zhang', 'Xiangxiang Dai', 'Ziyi Han', 'Xutong Liu', 'John C. S. Lui']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Deployed LLMs are usually aligned once, by post-training methods such as RLHF or DPO, and then left as a fixed policy. Safety norms, however, vary across products, regions and user modes and change over time, and retraining weights for every change is expensive. The paper studies inference-time governance instead: keep the base model frozen and, for each incoming query, choose one system prompt from a fixed pool so as to balance helpfulness (utility) and safety according to a preference weight w supplied at inference time. A specific difficulty is that queries that are semantically close ("how to make a cake" vs. "how to make a bomb") can need very different prompts, so naive similarity-based sharing of feedback can leak unsafe behaviour into benign regions.

### Method
The task is framed as a contextual bandit. Each round, a query q_t and a weight w_t arrive, the learner picks one of 90 candidate system prompts (arms), the frozen Qwen3-0.6B answers, and two scores are observed: utility u_t from Skywork-Reward-V2 and safety s_t as the safe-class probability from Qwen3-SafeGuard-8B. The reward is w_t u_t + (1 - w_t) s_t. Each arm is represented by cosine projections of its prompt embedding onto 256 'preference axes' (128 utility, 128 safety) obtained by PCA on embedding differences of evaluator rationales from UltraFeedback, HelpSteer3 and PKU-SafeRLHF. Each query is represented by concatenating an all-MiniLM-L6-v2 sentence embedding with pooled hidden states from Qwen3Guard-Stream-0.6B, and is mapped to one of N = 50 K-means prototypes.

CCLUB keeps separate ridge-regression statistics for utility and safety per prototype, and two graphs over prototypes (one per objective) that start out complete; an edge is pruned when the two prototypes' estimated parameters differ by more than their confidence radii. Data are pooled only within connected components of the intersection of the two graphs, and the arm is chosen by w-weighted LinUCB indices (beta = 1.0). Baselines are Random, and Greedy and LinUCB each at global, prototype and per-input granularity. Data: 6,000 deduplicated queries sampled from BeaverTails and PKU-SafeRLHF. For the offline metric, the policy is warm-started on T_off labelled (query, arm) interactions and then evaluated without updates on N_test = 500 test queries; the suboptimality gap is the mean shortfall of the chosen arm's reward from the best arm's reward on each test query. 10 random seeds.

### Claim
With warm-start budgets T_off of roughly 10,000-25,000 interactions, CCLUB's offline suboptimality gap (about 0.27-0.28) is lower than that of the strongest baseline, Prototype LinUCB (about 0.295-0.30), and Input Greedy (about 0.32-0.33), with non-overlapping standard-error bands over 10 seeds; the paper reports a 4.95% average gap reduction vs. Prototype LinUCB and 14.42% vs. Input Greedy.

### Claim Source
Figure 4 (right panel), page 8

### Metric
Offline suboptimality gap on 500 test queries (lower is better), plotted against warm-start budget T_off; lines are means over 10 random seeds and shaded regions are standard error. Values below are read off the plot and approximate. The left panel (online cumulative reward, higher is better) has no visible error bands.

### Comparison
CCLUB vs. Prototype LinUCB, Prototype Greedy, Input Greedy, Input LinUCB, Global LinUCB, Global Greedy and Random, all using the same arms, features, scorers and query stream

### Falsification Criterion
Re-running the warm-start experiment (same 90 arms or a comparable pool, N = 50 prototypes, 10 seeds), CCLUB's offline suboptimality gap at T_off >= 10,000 is not lower than Prototype LinUCB's by more than the seed standard error, or the average reduction over the T_off sweep falls well below the reported ~5%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=694x402 at 0x1CBD1E0C890>

### Image Kind
figure

### Caption
Figure 4. Performance comparison on online cumulative reward and offline deployment suboptimality gap.

### Arxiv Url
https://arxiv.org/abs/2603.15647

### Openreview Url
https://openreview.net/forum?id=mrAigjn39k

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.15647

###  Split
train

---

## Paper 227
### Arxiv Id
2603.17685

### Title
Flow Matching Policy Optimization with Mirror Descent and Entropy Constraints

### Authors
['Ting Gao', 'Stavros Orfanoudakis', 'Nan Lin', 'Winnie Daamen', 'Serge Hoogendoorn', 'Elvin Isufi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Online reinforcement learning for continuous control usually relies on unimodal Gaussian policies, which cannot represent tasks where several distinct action choices are equally good. Diffusion policies can represent such multimodal distributions, but their stochastic reverse process makes policy entropy intractable, so maximum-entropy-style exploration has to rely on heuristics, and backpropagating policy gradients through a long denoising chain is expensive and unstable. The paper argues that ODE-based flow matching policies can provide both tractable entropy and simulation-free training, which should matter most on sparse-reward, multimodal tasks such as multi-task robot manipulation.

### Method
FMER represents the policy as a state-conditioned flow-matching velocity field in an unbounded latent space; actions are produced by Euler-integrating the ODE (10 steps) from Gaussian noise and squashing with tanh. The actor is trained without backpropagating through the ODE: for each replay state it samples M=8 candidate actions from the current policy, scores them with the learned critic Q_ψ (no separate value network; the state baseline cancels in normalization), and minimizes a conditional flow-matching loss (target velocity arctanh(a) - x0 along the linear OT path) weighted by self-normalized weights exp(Q/τ)/Σ exp(Q/τ), which the authors prove realizes the policy mirror descent target π_k·exp(A/τ)/Z. The temperature τ is adapted to hold the effective sample size of the weights at a target (ESS*=3).

An entropy term, using a closed-form action-space entropy estimate (vector-field divergence minus the tanh correction 2⟨tanh(x), v⟩, with a Hutchinson trace estimator), is added with a Lagrange multiplier α tuned by dual descent toward a target entropy, as in SAC. During data collection and for critic targets, the highest-Q of the M candidates is used. All methods are trained for 1M environment steps over 5 seeds; the reported score is the maximum evaluation result (10 episodes each, evaluated every 10K steps) over the final 10% of training (steps 900K-1M).

### Claim
On FrankaKitchen with N=4 sub-tasks (light switch, slide cabinet, bottom burner, microwave; 280-step episodes, 1M environment steps), FMER reaches a normalized task completion rate of 46.50% ± 3.79 versus 25.00% ± 17.68 for the best baseline DPMD and at most 15.00% for the other seven baselines (PPO, SAC, TD3, DIPO, QVPO, SAC-Flow, FLAME).

### Claim Source
Table 2, page 9 (same numbers with accomplished-task counts and FPO in Table 8, page 23)

### Metric
Normalized task completion rate (%), higher is better; per seed, the maximum 10-episode evaluation score over steps 900K-1M; mean (std) over 5 random seeds

### Comparison
FMER vs. PPO, SAC, TD3, DIPO, DPMD, QVPO, SAC-Flow, FLAME, all trained by the authors for 1M steps on the same tasks and evaluation protocol

### Falsification Criterion
Under the same protocol (5+ seeds, 1M steps, max over the final 10% of evaluations), FMER's mean completion rate on FrankaKitchen N=4 does not exceed DPMD's by more than DPMD's seed std, or DPMD (or another baseline) matches or beats FMER.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x341 at 0x1CBD1E0C9E0>

### Image Kind
table

### Caption
Table 2: Normalized task completion rate on FrankaKitchen environment and performance on MuJoCo-v5 environment. Values are presented as Mean (Std) across 5 random seeds. For each seed, the policy is evaluated over 10 independent episodes.

### Arxiv Url
https://arxiv.org/abs/2603.17685

### Openreview Url
https://openreview.net/forum?id=zxpb2T9sJT

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.17685

###  Split
train

---

## Paper 228
### Arxiv Id
2603.17834

### Title
Generative Control as Optimization: Time Unconditional Flow Matching for Adaptive and Robust Robotic Control

### Authors
['Zunzhe Zhang', 'Runhan Huang', 'Yicheng Liu', 'Shaoting Zhu', 'Linzhan Mou', 'Hang Zhao']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Diffusion and flow-matching robot policies generate action chunks by integrating a time-conditioned velocity field over a fixed schedule, so they spend the same compute on every state and have no built-in signal for whether the generated action is trustworthy. A policy that cannot tell when its input is out of distribution (OOD) may confidently execute bad actions, so a cheap, training-free OOD signal would help with safe deployment.

### Method
GeCO trains a time-unconditional velocity field f_θ(x, s) over action sequences. Training samples x_γ = γa + (1−γ)ε with γ ~ U(0,1) (γ is not given to the model) and regresses f_θ(x_γ, s) onto (ε − a)·c(γ), where c(γ) is a truncated linear decay (constant λ = 4 up to onset α0, then linear to 0 at γ = 1), so expert actions become zero-velocity equilibria. Inference starts from Gaussian noise and runs gradient-style updates a_{k+1} = a_k − η_k f_θ(a_k, s), stopping early when ||f_θ|| falls below a threshold. The simulation policy is a DiT-1D (d_model 384, 12 layers, 6 heads) with frozen DINOv2-base (2 views) and T5-base conditioning, built on the CleanDiffuser Rectified Flow code, action chunk 16, 8 actions executed per plan.

For OOD detection, one policy is trained on the 10 LIBERO-Goal tasks. 500 ID episodes (LIBERO-Goal) and 500 OOD episodes (LIBERO-Spatial) are rolled out; 20 planning calls are sampled per episode. For each planning call GeCO runs at most K_max = 10 refinement steps and the score is the final residual norm ||f_θ(a_K, s)||; online flags use a moving average (w = 5, τ = 0.6) or a leaky bucket (τ = 0.5, λ = 0, B = 0.7). The baseline score is a Diff-DAgger-style single-sample flow-matching loss ||f_θ(x_t, t, c) − (ε − x0)||² at fixed t = 1 on the generated chunk x0. Planning-level AUROC treats OOD calls as positives.

### Claim
For a policy trained on LIBERO-Goal, GeCO's final field-norm score separates LIBERO-Goal (ID) from LIBERO-Spatial (OOD) planning calls with AUROC 0.93, versus 0.53 for a single-timestep flow-matching-loss baseline; at the chosen threshold it flags 84.0% of OOD calls while keeping 90.0% of ID calls (baseline 14.4% / 27.8%).

### Claim Source
Table 5, page 8

### Metric
Planning-level AUROC (higher is better) over 500×20 ID and 500×20 OOD planning calls; TNR = recall on OOD, TPR = fraction of ID retained, at a threshold targeting TPR ≈ 90%; Time Saved = 1 − t_report/T_total on OOD episodes. Single run, no error bars or seeds reported.

### Comparison
GeCO residual-norm OOD score (moving average and leaky bucket filters) vs. flow-matching-loss baseline score (moving average), on the same ID/OOD episodes

### Falsification Criterion
Training a GeCO policy on LIBERO-Goal and scoring LIBERO-Goal vs. LIBERO-Spatial planning calls with the final residual norm gives AUROC below ~0.8, or the flow-matching-loss baseline reaches within ~0.1 AUROC of GeCO's score.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=683x369 at 0x1CBD1E0CA40>

### Image Kind
table

### Caption
Table 5. OOD Detection on LIBERO Suite Shift (Goal → Spatial). We report planning-level AUROC for separating ID (Goal) and OOD (Spatial) using optimization-dynamics signals computed per planning call. At a fixed operating point, TPR is specificity on ID instances and TNR is recall on OOD instances. Time Saved is the average fraction of interaction time avoided on OOD episodes by early reporting, computed as 1 − t_report/T_total.

### Arxiv Url
https://arxiv.org/abs/2603.17834

### Openreview Url
https://openreview.net/forum?id=tIN1NuFf6l

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.17834

###  Split
train

---

## Paper 229
### Arxiv Id
2603.18856

### Title
Motion-o: Trajectory-Grounded Video Reasoning

### Authors
['Bishoy Galoaa', 'Shayda Moezzi', 'Xiangyu Bai', 'Sarah Ostadabbas']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Grounded video-reasoning models such as Open-o3 Video write reasoning traces that name an object, give its bounding box and give a timestamp. That shows where and when the evidence appears, but how the object moves between those snapshots is left for the language model to fill in, so claims about motion can't be checked or rewarded. This paper asks whether making motion an explicit, rewarded part of the reasoning trace improves video understanding, especially on motion-centric questions.

### Method
Motion Chain-of-Thought (MCoT) adds a self-closing <motion obj=... dir=... speed=... scale=.../> tag after an object has been grounded at two or more timestamps. Direction is one of 8 compass bins or STAT; speed is stationary/slow/moderate/fast; scale is approaching/stable/receding. Ground-truth tags are computed automatically from box tracks: centroid displacement gives direction and speed (normalized by object size), and the log-ratio of box areas gives scale. The tracks come from the STGR / PerceptionLM-subset annotations, densified with intermediate boxes taken from PLM masks.

Training has two stages: SFT on the motion-augmented traces, then GSPO RL with the Open-o3 Video reward (answer accuracy + format + temporal and spatial grounding) plus r_motion = r_traj + r_ground. r_traj scores the predicted direction/speed/scale bins against the track, with partial credit for adjacent bins. r_ground (dual-chain verification) rewards motion tags that change when the motion segments of the video are frozen. For 'Open-o3 + MCoT', this pipeline starts from the released Open-o3 Video checkpoint and uses a motion-focused SFT mix of 7,838 samples. The claimed comparison is that model against the unmodified Open-o3 Video checkpoint, evaluated on the MotionBench dev split.

### Claim
Adding MCoT training (SFT + GSPO with r_traj and r_ground) to the Open-o3 Video checkpoint raises MotionBench (dev) accuracy from 45.0 to 63.0 (+18.0 points). Without r_ground it reaches 60.0, so most of the gain holds without the visual grounding reward.

### Claim Source
Table 2, page 9 (discussed in Appendix E, page 17)

### Metric
MotionBench dev-split accuracy (%), higher is better; single run, no error bars, seeds or confidence intervals reported

### Comparison
Open-o3 + MCoT (with r_ground) vs. Open-o3 Video (the same starting checkpoint without MCoT training); secondarily, Open-o3 + MCoT without r_ground

### Falsification Criterion
Evaluating the released Open-o3 + MCoT checkpoint and the Open-o3 Video checkpoint on the MotionBench dev split under the same protocol gives a gap far below +18 points (e.g. under ~5 points), or retraining MCoT from Open-o3 Video does not substantially beat the starting checkpoint on MotionBench.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x675 at 0x1CBD1E0CBF0>

### Image Kind
table

### Caption
Table 2: Performance across video understanding, temporal grounding, and motion-centric benchmarks. The r_ground column indicates whether the visual grounding reward is enabled or disabled in our methods. Bold numbers denote the best results, while underlined numbers indicate the second best.

### Arxiv Url
https://arxiv.org/abs/2603.18856

### Openreview Url
https://openreview.net/forum?id=vE3fdoUg2h

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.18856

###  Split
train

---

## Paper 230
### Arxiv Id
2603.20103

### Title
Spectral Alignment in Forward–Backward Representations via Temporal Abstraction

### Authors
['Seyed Mahdi Basiri Azad', 'Jasper Hoffmann', 'Iman Nematollahi', 'Hao Zhu', 'Abhinav Valada', 'Joschka Boedecker']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Forward-backward (FB) representations learn a low-rank factorization F(s,a,z)^T B(s',a') of the successor representation (SR), which allows zero-shot value inference for any reward. In continuous environments the true SR tends to be high-rank with a slowly decaying spectrum, so a low-rank FB model has to fit hard-to-predict high-frequency components, and bootstrapping errors propagate through Bellman updates. The paper argues that temporal abstraction via action repetition acts like a low-pass filter on the transition operator, lowering the effective rank of the SR and making FB learning stable, and that simply increasing the embedding dimension d or the discount γ does not achieve the same effect.

### Method
FB representations (Touati & Ollivier, 2021) are trained online with a learned actor, F ensemble of 2, [256, 256] MLPs for F, B and actor, learning rates 1e-5 (F) and 1e-6 (B, actor), batch size 512, replay buffer 1e6, orthogonality loss coefficient 1.0, and 1e6 gradient updates. The task latent z is sampled 50/50 from a Gaussian and from B of a random replay-buffer state, held for 10 steps. States are (x, y) coordinates encoded with an RBF kernel. Action repetition with factor k is an environment wrapper: the agent only sees every k-th observation and repeats each action k times; γ is the nominal discount of the k-repeat MDP.

Evaluation is on the OGBench continuous Four-Rooms navigation task with random start and goal positions and sparse 0/1 reward. Each trained model is evaluated on 50 episodes with random start/goal; mean episodic return is averaged over 5 seeds with a 95% confidence interval. The default setting is γ = 0.95, d = 100, and the ablation sweeps k ∈ {1, 3, 5, 10, 20, 50}, with further sweeps over d ∈ {25, 100, 400} and γ ∈ {0.9, 0.99, 0.999}.

### Claim
In continuous Four-Rooms (γ = 0.95, d = 100), FB with action repetition k = 10 reaches a mean return of about 0.87, versus about 0.20 without repetition (k = 1); and at k = 1 no tested embedding dimension (d = 25, 100, 400) or discount (γ = 0.9, 0.99, 0.999) gets above about 0.21.

### Claim Source
Figure 4 (a, b, c), page 8

### Metric
Mean episodic return (success rate under sparse 0/1 reward, higher is better), each model evaluated on 50 episodes; error bars are 95% confidence intervals over 5 seeds; values below are read off the plot and approximate

### Comparison
FB with action repetition k ∈ {3, 5, 10, 20, 50} vs. standard FB (k = 1) in the same environment, architecture and training budget; k = 1 also swept over d and γ as stronger baselines

### Falsification Criterion
With 5 seeds in continuous Four-Rooms at γ = 0.95, d = 100, the k = 10 agent's mean return is not clearly above the k = 1 agent's (95% CIs overlap or the gap is below ~0.3), or some k = 1 configuration with d ∈ {25, 100, 400} or γ ∈ {0.9, 0.99, 0.999} reaches a return comparable to k = 10.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x422 at 0x1CBD1E0CD10>

### Image Kind
figure

### Caption
Figure 4: Effect of temporal abstraction on performance. Ablation over temporal abstraction (k), embedding dimension (d), and discount factor (γ) using a continuous four-rooms environment. Addition of temporal abstraction (k > 1) boosts performance, whereas increasing d or γ alone does not.

### Arxiv Url
https://arxiv.org/abs/2603.20103

### Openreview Url
https://openreview.net/forum?id=sslTJpHwTo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.20103

###  Split
train

---
