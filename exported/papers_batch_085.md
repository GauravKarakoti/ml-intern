# NeurIPS 2026 Papers — Batch 85

## Paper 841
### Arxiv Id
2610.04318

### Title
Rethinking Long-Video Efficiency: A Joint Allocation Perspective on Frames, Pixels, and Front-End Latency

### Authors
['Sixun Dong', 'Wei Li', 'Andong Deng', 'Qi Qian', 'Victor Zhu', 'Zhengping Ji', 'Chen Chen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Long-video question answering with vision-language models (VLMs) is limited by a visual-token budget. The usual efficiency methods keep frames at native resolution and decide which frames (keyframe selection) or which tokens (token pruning) to keep. The paper argues that two other levers are neglected: per-frame resolution can be lowered to afford many more frames, and the cost of decoding video frames before the model runs (front-end latency) grows with the number of candidate frames decoded, which keyframe-selection methods inflate by decoding densely.

### Method
LoHi feeds the VLM two streams in a single forward pass, with no training. A low-resolution video stream (Lo-V) of N=128 uniformly sampled frames resized to scale r=0.25 goes through the model's native video pathway (3D mRoPE), and K=8 of those same 128 frames are also given at native resolution (r=1.0) as separate images through the image pathway (Hi-I). A text cue between them says the video is low-resolution temporal context and the following K images are high-resolution key frames. Only 128 frames are decoded per video, and the total visual-token budget (~5,760) matches the default 16 frames at native resolution.

LoHi-SemDiv picks the K Hi-I frames from the 128 Lo-V frames by greedy maximization of log det(L_S + I), where L = diag(q) E E^T diag(q), E are L2-normalized CLIP image embeddings of the frames, and q_j is the min-max normalized CLIP query-frame cosine similarity raised to the power alpha=5. The main comparison baseline, Low-Res-Base, is a single video stream of 256 uniformly sampled frames at r=0.25 with the same token budget. Prior baselines (CLIP-TopK, AKS, BOLT keyframe selection; VisionZip, FlashVid token pruning) decode 256 native-resolution frames and select 16 frames or prune 93.75% of tokens. Evaluation uses lmms-eval with greedy decoding, no subtitles, on Qwen3-VL-4B.

### Claim
On Qwen3-VL-4B at a matched ~5,760 visual-token budget, LoHi-SemDiv (128 frames at r=0.25 + 8 native-resolution frames) beats the dense Low-Res-Base (256 frames at r=0.25) on all three benchmarks: VideoMME 66.81 vs 64.44, MLVU 74.38 vs 69.36, LVBench 45.90 vs 43.71 (average 62.36 vs 59.17), and also exceeds the best prior keyframe-selection/token-pruning baseline average (BOLT, 57.13).

### Claim Source
Table 3, page 8

### Metric
multiple-choice accuracy (%), higher is better; single greedy-decoding run, no ± reported. Appendix C.11 (Table 28) gives a McNemar p=0.011 for LoHi-SemDiv vs Low-Res-Base (+2.15) on the 2,232 subtitle-available VideoMME questions evaluated without subtitles.

### Comparison
LoHi-SemDiv vs Low-Res-Base (256F@0.25), the strongest matched baseline, and vs CLIP-TopK, AKS, BOLT, VisionZip, FlashVid, all at ~5,760 visual tokens and at most 256 decoded frames, same backbone and evaluation protocol

### Falsification Criterion
With Qwen3-VL-4B, greedy decoding and the same budgets, LoHi-SemDiv does not beat Low-Res-Base on the three-benchmark average, or its margin on MLVU falls below ~2 points, or it is not above Low-Res-Base on VideoMME.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1100x494 at 0x1CBE009A0F0>

### Image Kind
table

### Caption
Table 3: Performance Comparison on Qwen3-VL-4B. Avg. is the mean over three benchmarks.

### Arxiv Url
https://arxiv.org/abs/2610.04318

### Openreview Url
https://openreview.net/forum?id=a9xLyT4hG4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.04318

###  Split
train

---

## Paper 842
### Arxiv Id
2610.04600

### Title
Asymptotically Optimal Best Arm Identification with Fixed-Budget under Differential Privacy

### Authors
['Keqin Chen', 'Jie Bian', 'Yulian Wu', 'Vincent Tan']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In fixed-budget best-arm identification (BAI), a learner pulls arms of a multi-armed bandit for a fixed number of rounds T and then recommends the arm with the highest mean; performance is the probability of recommending a wrong arm, which decays exponentially in T. When rewards are sensitive (clinical trials, online experiments), the whole adaptive transcript (which arms were pulled and the final recommendation) must be differentially private, because the sampling sequence itself leaks information about rewards. This paper characterises the best achievable error exponent under pure ε-DP for Bernoulli arms and proposes an algorithm that attains it asymptotically.

### Method
AO-Pri-BAI keeps, for each arm, a Laplace tree (continual-release mechanism) over its rewards, so the private running mean m_{a,t} is a sum of O(log T) noisy node values; all decisions use only these private means (initialised to 1/2). Each round, a min-learner samples an alternative instance θ from a Gibbs distribution restricted to instances where the current private leader is not best, with density ∝ exp(-β_t Σ_a λ_{t,a} d_ε^Ber(θ_a, m_{a,t-1})) (implemented by rejection sampling), where d_ε^Ber(p, q) = inf_u [ε·|p - u| + KL(Ber(u)||Ber(q))] is a privacy-aware divergence. A max-learner (AdaHedge) updates the sampling design λ_t with loss ℓ_{t,a} = 1 - d_ε^Ber(μ'_a, m_{a,t-1})/ε. The played distribution mixes in uniform exploration: (1 - γ_t)λ_t + γ_t·uniform with γ_t = t^{-α}. After T rounds, a final θ is sampled from a Gibbs distribution ∝ exp(-Σ_a N_{a,T} d_ε^Ber(θ_a, m_{a,T})) and its argmax arm is recommended.

Baselines: UNIFORM is AO-Pri-BAI with AdaHedge removed (always samples arms uniformly, same private Laplace trees and final rule). DP-TT-FB is the fixed-confidence DP Top-Two algorithm of Jourdan and Azize (2025) made to stop after T pulls and recommend the latest private empirical best arm; it uses the Geometric Private Estimator (GPE). Setting: ε = 0.1, α = 1/4, β_t = 2√(t+1); a 50-arm Bernoulli instance with one arm at 0.95, 4 arms at 0.925 and 45 arms at 0.50; 500 independent trials per algorithm and budget; metric is the fraction of trials recommending the best arm.

### Claim
On the 50-arm Bernoulli instance (best 0.95, four at 0.925, 45 at 0.50) with ε = 0.1, AO-Pri-BAI reaches accuracy about 0.95 at T = 2M and about 0.99 at T = 5M, while DP-TT-FB plateaus around 0.84-0.86 and UNIFORM reaches about 0.51 (2M) and 0.89 (5M); DP-TT-FB is better only at small budgets (below about 700k).

### Claim Source
Figure 1, page 10

### Metric
Empirical accuracy (probability of recommending the best arm, higher is better) over 500 independent trials; shaded bands are ±1 standard error; values below are read off the plot and approximate

### Comparison
AO-Pri-BAI vs. DP-TT-FB (fixed-budget adaptation of DP Top-Two) and UNIFORM (AO-Pri-BAI without the AdaHedge design learner), all ε-DP, on the same instance and budgets

### Falsification Criterion
Re-running the 50-arm instance at ε = 0.1 with T = 2M (and/or 5M) and several hundred trials, AO-Pri-BAI's accuracy is not clearly above DP-TT-FB's (e.g. the gap is under ~0.05 or within ~2 SE), or AO-Pri-BAI does not exceed ~0.9 accuracy at T = 2M.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=561x450 at 0x1CBE009A150>

### Image Kind
figure

### Caption
Figure 1: Comparison of AO-Pri-BAI to Uniform and DP-TT-FB on the 50-arm instance.

### Arxiv Url
https://arxiv.org/abs/2610.04600

### Openreview Url
https://openreview.net/forum?id=lMIsAO6npD

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.04600

###  Split
train

---

## Paper 843
### Arxiv Id
2610.04686

### Title
When Debate Helps: Proposal Supply and Verification-Aware Readout in Multi-Agent Reasoning

### Authors
['Zihao Zhao', 'Tunyu Zhang', 'Haizhou Shi', 'Yusong Zhao', 'Xinxi Zhang', 'Hao Wang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multi-agent debate, where several LLM agents propose answers, read each other's responses and revise, often fails to beat simple majority voting. Prior theory shows that symmetric, truth-agnostic interaction is a martingale: mixing proposals creates no expected drift toward the correct answer. This paper argues that debate can beat voting only if (1) the agents surface a correct answer that the majority misses, and (2) the readout uses answer-specific evidence to pick that correct minority answer. The second requirement is an empirical question: does a model's answer actually move toward the truth because a peer's reasoning is correct, rather than just because an answer is repeated?

### Method
The authors model the readout as Latent Verification Debate (LVD): a Dirichlet posterior over candidate answers in which each answer gets its proposal count plus a non-negative verification pseudo-count; correct minorities are recovered only when correct answers receive more verification mass. To test this without changing the candidate set, they take saved four-agent debate traces on GPQA and MMLU-Redux (Qwen3-4B-Instruct-2507 and OLMo-3-7B-Instruct, verification debate prompt) and, per backbone-dataset pair, uniformly sample 50 traces whose initial proposals contain at least one correct and one incorrect answer. The question, target agent, its initial response, prompt and candidate set are fixed; only the peer evidence shown to the target agent varies.

Three probes are run. (i) Trace effect: the margin m = log p(gold) - log p(designated wrong answer) is computed under a neutral peer context N and under the original context T containing a correct peer response from the trace; Delta m_trace = m(T) - m(N), averaged over recovery cases (target initially wrong, correct peer available), with a 95% CI. (ii) Answer-stripped rationales: matched correct and wrong peer rationales are stripped of all stated answers/option references and length-matched; T - F is the difference in gold-vs-all-wrong log margin after the correct vs. wrong rationale. (iii) Free generation: fresh answers are generated after d = 3 peer messages under correct support and controls (neutral, answer withheld, shuffled rationale from another question); Delta Acc is correct-support minus neutral accuracy.

### Claim
With the candidate set held fixed, an original correct peer response raises the gold-vs-wrong log-probability margin over a neutral context in all four backbone-dataset cells (Qwen3-4B GPQA 8.15 [4.96, 11.41], MMLU-Redux 11.40 [9.02, 13.97]; OLMo3-7B GPQA 4.57 [3.65, 5.50], MMLU-Redux 5.47 [4.52, 6.43]), and answer-stripped, length-matched correct rationales beat wrong rationales by T - F = 2.01 to 5.50 (all 95% CIs exclude zero).

### Claim Source
Table 3, page 10 (CIs for T - F in Table 9, page 18; free-generation accuracies in Table 10, page 18)

### Metric
Log-probability answer margin shift (nats; higher = more favorable to gold). Delta m_trace is a mean over recovery cases with a 95% CI; T - F is a mean margin difference with 95% CI (Table 9). Delta Acc is free-generation accuracy difference on 50 questions, no error bar.

### Comparison
Same target agent, question, initial response and candidate set under: original correct peer response vs. neutral peer context; answer-stripped correct rationale vs. length-matched answer-stripped wrong rationale; correct support (d = 3 messages) vs. neutral, answer-withheld, and shuffled-rationale controls.

### Falsification Criterion
On a fresh sample of 50 mixed-proposal traces per cell, the 95% CI of Delta m_trace includes or falls below zero for any backbone-dataset cell, or the answer-stripped T - F gap is not positive with a CI excluding zero (which would mean the shift comes from answer repetition, not the content of correct reasoning).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x388 at 0x1CBE009A240>

### Image Kind
table

### Caption
Table 3: Controlled fixed-proposal evidence for verification-aware readout. Trace effect is the answer-margin shift from an original correct peer response relative to neutral context; W-hat is its median equivalent controlled support over recovery cases. T - F is the gold-margin difference between answer-stripped correct and wrong rationales. Delta Acc is correct-support accuracy minus neutral accuracy at d = 3. All entries use the main readout configuration; secondary configuration controls are reported in the appendix.

### Arxiv Url
https://arxiv.org/abs/2610.04686

### Openreview Url
https://openreview.net/forum?id=B2PDGRTWWu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.04686

###  Split
train

---

## Paper 844
### Arxiv Id
2610.04825

### Title
DICE: Decoupling Capability from Intervention Necessity in LLM Tutoring

### Authors
['Sayantan Pal', 'Kaiyi Ji', 'Rohini Srihari']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM tutors are usually trained to produce the next teacher utterance at every student turn, so they assume an intervention is always needed. In practice this leads to two failure modes: over-intervention, where the tutor keeps questioning a student who has already answered correctly, and false acceptance, where the tutor approves a wrong answer. The authors argue that this happens because training labels come from annotators who see the gold solution, and that a tutor should decide explicitly whether to intervene before deciding what to say.

### Method
DICE splits tutoring into an explicit action-selection step and a generation step. A policy (Qwen-2.5-7B-Instruct with a LoRA adapter) picks one of six pedagogical actions per turn: a0 accept-and-advance (non-intervention), arithmetic repair, conceptual hint, handle question, ask for justification, or refocus subgoal. It is trained on about 20k GPT-5-annotated decision states from DICE-Bench, which is built from SocraTeach (GSM8K/MAWPS) problems with generated easy (q-) and hard (q+) skill-preserving variants. Training weights each intervention label by its Intervention Value (IV): the simulated student's judged progress after that action minus its progress after a0, estimated with rollouts. A KL term keeps the policy close to the SFT policy. At inference, DICE-Cost intervenes only if the best active action beats a0 by a log-probability margin λ = 0.25. When a0 is chosen, an acceptance verifier and a final-answer guard (exact match against the reference answer) can block the accept.

In the session-level evaluation, a tutor guides a simulated student (Qwen-2.5-1.5B-Instruct, temperature 0.6) through a triplet q- → q → q+ under a shared 20-turn budget. The data is 750 problems, i.e. 250 triplets. All tutors use Qwen-2.5-7B-Instruct as the teacher. The baselines are StratL-style steering, a MathDial fine-tuned tutor, Socratic prompting and SocraticLM. Metrics: All-3 success (all three variants solved), average variants solved, average turns used, over-intervention (the tutor intervenes when the student's latest response is already correct), and unsafe final-answer acceptance.

### Claim
In session-level tutoring on DICE-Bench (250 triplets, 20-turn budget, Qwen-2.5-1.5B student), DICE-Cost has an over-intervention rate of 0.028 vs. 0.420 for SocraticLM (0.768 for StratL). It also reaches All-3 success 0.564 vs. 0.440 for the best baseline (StratL) and uses 11.94 vs. 14.88 average turns (SocraticLM).

### Claim Source
Table 6, page 9

### Metric
Over-intervention rate (lower is better), All-3 success rate (higher is better), average turns per session (lower is better); single run, no ± reported (n = 250 sessions; binomial SE for All-3 is about 0.03)

### Comparison
DICE (MAP, Cost λ=0.25, Threshold τ=0.8) vs. StratL, fine-tuned MathDial, Socratic prompting and SocraticLM, all with the same Qwen-2.5-7B teacher, Qwen-2.5-1.5B student and 20-turn budget

### Falsification Criterion
Refuted if, under the same setup, DICE-Cost's over-intervention rate is not clearly below SocraticLM's (e.g. above 0.2), or if its All-3 success is not above the best baseline's by more than about two binomial standard errors (about 0.09 at n = 250), or if it does not use fewer average turns than SocraticLM.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x433 at 0x1CBE009A3F0>

### Image Kind
table

### Caption
Table 6: Session-level tutoring results on DICE-Bench. Each session contains the triplet (q−, q, q+) under a shared 20-turn budget. All-3 reports full triplet success, Vars. is the average number of variants solved, and UnsafeAcc. is unsafe final-answer acceptance. Higher is better for success metrics and Vars.; lower is better for Turns, OverInt., and UnsafeAcc. Best values are bolded and second-best values are underlined.

### Arxiv Url
https://arxiv.org/abs/2610.04825

### Openreview Url
https://openreview.net/forum?id=aa9Or06597

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.04825

###  Split
train

---

## Paper 845
### Arxiv Id
2610.05051

### Title
LogSig-SSM: Time-Series Modelling with Multi-Scale Log-Signature Compression for State-Space Models

### Authors
['Felix Oury', 'Nicolas Calvo Peiro', 'Reiko J Tanaka']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Long, high-frequency and irregularly sampled multivariate time series are hard to model. Neural CDEs and rough differential equations (NCDE, NRDE, Log-NCDE) handle irregular sampling but are slow on long sequences. Selective state-space models such as Mamba scale linearly with length, but they degrade on very long inputs. A single Mamba block also uses a diagonal state transition, so it cannot represent cross-channel path features such as Lévy areas. The paper asks whether compressing the series into windowed log-signature tokens before a Mamba backbone fixes both problems.

### Method
LogSig-SSM tokenises a series x ∈ R^{dx×T} offline. At strided anchors (stride s) and for each of K window scales (length L_k, truncation depth m_k), it computes the truncated log-signature of the piecewise-linearly interpolated window with iisignature (Lie-basis coordinates). The per-scale vectors are concatenated into one token U_τ ∈ R^{D_tot} per anchor, which gives a token sequence of length T' ≈ T/s. A learned linear embedding W_in maps each token to the scan width d, and the token sequence is then processed by a stack of standard Mamba blocks followed by a classifier head. On UEA every window uses depth m_k = 2. The selected configs are in Table 11; for example, EthanolConcentration uses windows [18, 132], depths [2, 2], stride 66, 6 blocks, d = 16 and N = 256.

Tuning protocol (Appendix F): two-stage Optuna with 100 trials per stage. Stage 1 searches the tokeniser (stride, number of scales, window lengths, optional global branch) with a small reference Mamba. Stage 2 searches the Mamba backbone (lr, d, blocks, state size, conv width, expansion, normalisation) together with a local neighbourhood of the tokeniser. The ablation variants in Table 7 use the same protocol and budget: other window descriptors (depthwise conv, standard conv, Catch24 statistics, wavelet scattering) feed the same Mamba backbone, and the log-signature tokens also feed S5 and Transformer backbones. Evaluation follows the Log-NCDE protocol on six long UEA datasets: 70:15:15 split and test accuracy averaged over five random splits.

### Claim
On UEA EthanolConcentration (4 classes, T = 1,751, 3 channels), LogSig-SSM reaches 51.4 ± 6.9% test accuracy versus 27.9 ± 4.5% for Mamba on raw input. It also beats the same Mamba backbone with standard-convolution tokens (33.6 ± 5.6%) and the same log-signature tokens with a Transformer (36.0 ± 3.4%) or S5 (25.6 ± 2.7%) backbone. It does not beat the strongest matched tokeniser, wavelet-scattering tokens + Mamba (53.5 ± 4.0%). Averaged over six long UEA datasets it scores 71.7% versus 58.6% for raw Mamba.

### Claim Source
Table 7 (Appendix C), page 18; summarized in Table 4 (page 10) and Table 1 (page 8)

### Metric
Test classification accuracy (%), higher is better; ± is std over five random 70:15:15 splits

### Comparison
LogSig-SSM (log-signature tokens + Mamba) vs. raw-input Mamba, the same Mamba with other window tokenisers (depthwise conv, standard conv, Catch24, wavelet scattering), and log-signature tokens with S5 or Transformer backbones, all tuned with the same 200-trial Optuna budget

### Falsification Criterion
Under the Log-NCDE UEA protocol with five splits, LogSig-SSM's mean accuracy on EthanolConcentration is not above both raw-input Mamba and ConvMixing-Mamba by more than about one std (e.g. below ~40%), or its six-dataset average does not exceed raw Mamba's by several points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x430 at 0x1CBE009A510>

### Image Kind
table

### Caption
Table 7: UEA ablations (% accuracy ↑, mean ± std over five splits). Top: tokeniser variants with the Mamba backbone fixed. Bottom: backbone variants with the log-signature tokeniser fixed. All variants share the same window positions, token dimensions where applicable, and Optuna budget (Appendix F). Bold = best per column.

### Arxiv Url
https://arxiv.org/abs/2610.05051

### Openreview Url
https://openreview.net/forum?id=tIKjiGlxPz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.05051

###  Split
train

---

## Paper 846
### Arxiv Id
2610.05100

### Title
METRO: Metric-Enhanced Token Routing Operator

### Authors
['Nodens Koren', 'Thomas Hofmann', 'Georgios Kissas']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Slice-and-process neural operators such as Transolver handle PDEs on irregular meshes by softly assigning the N mesh points to a small number G of latent tokens (slices), mixing the tokens with attention, and broadcasting back. In Transolver the assignment score is a dot product between a point's feature and a learned per-slice prototype. The paper argues that this score yields either unbounded linear decision regions or, under feature normalization, isotropic Euclidean clustering, so slices cannot form local, direction-dependent receptive fields that match thin, elongated flow features such as boundary layers and wakes.

### Method
METRO replaces the dot-product slice score with a log-Gaussian score: for slice g with learnable center mu_g and diagonal positive precision P_g = diag(softplus(p_hat_g) + eps), the logit is S_{n,g} = -1/2 (x_n - mu_g)^T P_g (x_n - mu_g) + 1/2 log det P_g, where x_n is a linear projection of the point's features. Softmax over g gives routing weights A_{n,g}; slice tokens are the column-normalized weighted averages of value projections, processed by the usual Transformer block (M-Transolver) or Mamba block (M-LaMO), and broadcast back with A. Everything else (layers, heads, channels, losses, optimizer, schedule) follows Transolver.

For Elasticity (972 points per sample, point-cloud input of 2D coordinates, target von Mises stress; 1000 train / 200 test) the configuration is 8 layers, 8 heads, D = 128 channels, G = 64 slices, relative-L2 loss, AdamW, lr 1e-3, batch size 1, cosine annealing, 500 epochs (Table 7).

### Claim
On the Elasticity benchmark, replacing Transolver's dot-product slice routing with Mahalanobis routing (M-Transolver, G = 64) gives relative L2 error 0.44 ± 0.015 (x10^-2, 4 runs), vs. 0.64 for Transolver and 0.50 ± 0.021 for the best baseline (LaMO).

### Claim Source
Table 12 (Appendix G.4), page 29; Transolver value from Table 5, page 15; matched Transolver vs. M-Transolver sweep over slice counts in Table 10, page 27

### Metric
relative L2 error on the 200-sample test set, lower is better; ± is std over 4 independent runs (given for M-Transolver and the best baseline only; Transolver's 0.64 has no std in the paper)

### Comparison
M-Transolver vs. Transolver (same architecture and training recipe, only the routing score differs) and vs. LaMO, the best previous baseline on Elasticity

### Falsification Criterion
Over several seeds, M-Transolver's mean Elasticity relative L2 error is not lower than a matched Transolver (same config, G = 64) by more than the seed std, or is not below ~0.48 x10^-2 (LaMO's 0.50 minus its std).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x288 at 0x1CBE009A570>

### Image Kind
table

### Caption
Table 12: Standard deviations of our model compared to the best previous baselines across all experiments. We report the mean ± standard deviation over 4 independent runs. Spearman's rank correlations for AirfRANS and ShapeNet-Car are presented as percentages (scaled by 100). All other values are relative errors (x10^-2). The best baseline model for each task is indicated in parentheses.

### Arxiv Url
https://arxiv.org/abs/2610.05100

### Openreview Url
https://openreview.net/forum?id=CclvRfbnVN

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.05100

###  Split
train

---

## Paper 847
### Arxiv Id
2610.05191

### Title
Order Matters: Competition-Guided Query Ordering for RNN-Based Object Detection

### Authors
['SHENGJIAN WU', 'Li Sun', 'Yu Shangguan', 'Qingli Li']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
DETR-style object detectors predict a set of boxes from a fixed set of object queries and use one-to-one Hungarian matching during training, so they need no non-maximum suppression (NMS). In practice several queries still converge on the same object with similar scores. These duplicates make the matched query switch between training steps, which slows convergence. Decoder self-attention is thought to suppress duplicates implicitly, but it processes queries in parallel and has no notion of which query should win. Classical NMS resolves duplicates by sorting candidates by score and handling close overlaps in that order. This paper asks whether giving the decoder that kind of explicit order helps.

### Method
DETRNN replaces the self-attention sub-layer in selected decoder layers with a bidirectional RNN (a Mamba block in the main experiments) and leaves cross-attention and the FFN unchanged. Before each such layer, Competition-Guided Query Ordering (CGQO) sorts the queries using the previous predictions. Queries are ranked by confidence, and the top one becomes a pivot. Every remaining query whose similarity to the pivot, (1−α)·IoU(boxes) + α·cos(class-score vectors), is at least a pivot-specific density-adaptive threshold T_i (Eq. 3) is grouped right after the pivot. The group is then removed and the process repeats until all queries are ordered. No queries are discarded, and gradients do not flow through the ordering indices. The Bi-RNN processes the queries in this order and in reverse. For Def-DETR++ the module is inserted in the last two decoder stages, and CGQO is recomputed before each stage. The full model also uses IOF-PE (Appendix C): for adjacent boxes in the CGQO order, the Intersection-over-Foreground area(b_i ∩ b_{i+1})/area(b_{i+1}) (arguments swapped for the reverse pass, 0 at boundaries) gets a sine-cosine embedding that replaces the query as the input to Mamba's Δ (discretization-step) branch, while B and C are still generated from the query.

Setting for the claim: COCO train2017 → val2017, ResNet-50 backbone, 900 queries, 1× schedule (12 epochs), Def-DETR++ training recipe (total batch size 16, learning rate 2e-4 for the encoder-decoder and 2e-5 for the backbone, weight decay 2e-5), run on 8 RTX 4090/3090 GPUs. The baseline is the same Def-DETR++ with standard decoder self-attention. CGQO hyperparameters (α, τ_min, τ_max) are fixed and listed in Appendix B.

### Claim
On COCO val2017 with a ResNet-50 backbone, 900 queries and a 12-epoch schedule, adding DETRNN to Def-DETR++ raises AP from 47.6 to 48.7 (+1.1). Over three seeds DETRNN gives 48.73 ± 0.15 AP, and FLOPs barely change (300G vs. 301G).

### Claim Source
Table 1, page 6 (seed repeats in Table 18, page 22)

### Metric
COCO box AP on val2017, higher is better. Table 1 reports single numbers with no error bars. Table 18 reports mean and std over 3 seeds for the DETRNN variants only (Def-DETRNN++: 48.7, 48.9, 48.6; std 0.15). The baseline is a single run.

### Comparison
Def-DETR++ (self-attention decoder) vs. Def-DETRNN++ (CGQO + Bi-RNN in the last two decoder stages), with the same backbone, query count, schedule and training recipe

### Falsification Criterion
With matched 12-epoch R50 training of both models, Def-DETRNN++ does not exceed the Def-DETR++ baseline by clearly more than seed noise (e.g. a gain under about 0.5 AP), or the baseline itself reaches about 48.5 AP or more.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x583 at 0x1CBE009A750>

### Image Kind
table

### Caption
Table 1: Results on COCO val2017 with ResNet-50 and 900 queries. Under unified 1× / 2× schedules, DETRNN consistently improves AP across baselines with comparable FLOPs / FPS.

### Arxiv Url
https://arxiv.org/abs/2610.05191

### Openreview Url
https://openreview.net/forum?id=PoXySrgd0e

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.05191

###  Split
train

---

## Paper 848
### Arxiv Id
2610.05590

### Title
ColdDDI: Evaluating Knowledge Utilization in Cold-Start Drug-Drug Interaction Prediction

### Authors
['Jiheng Liang', 'Chen Zhao', 'Di Wu', 'Chenyang Bu', 'Yunpeng Hong', 'Xingquan Zhu', 'Yi He']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Drug-drug interaction (DDI) predictors are most needed for new drugs that have no recorded interactions yet. Drug-wise splits capture this: S0 (both drugs seen in training), S1 (one unseen), S2 (both unseen). Existing benchmarks report one aggregate score per split, so they cannot tell whether a model succeeds because it uses pharmacological evidence (for example, a shared metabolizing enzyme) or for other reasons. ColdDDI is a DrugBank-derived benchmark that stratifies each interaction by mechanism and by whether the knowledge graph contains a mediator linking the two drugs, so that this question can be studied.

### Method
ColdDDI is built from DrugBank 5.1.13 with a seven-step filter: 1,900 approved small-molecule drugs and 565,731 positive pairs. The task is binary DDI detection, with unrecorded pairs sampled 1:1 as negatives (fixed for val/test, resampled each training epoch). Drugs are split into seen (G1) and unseen (G2) sets, and all methods train on pairs within G1. Each positive pair is labeled PK or PD by keyword matching on its DrugBank interaction-type description. It is labeled Type A if the DrugBank KG contains a shared mediator with a compatible action-role combination: for PK pairs, a shared enzyme or transporter (e.g., substrate-inhibitor, substrate-inducer); for PD pairs, a shared target (e.g., agonist-agonist, antagonist-antagonist). Otherwise it is Type B. This gives four subtypes: PK-A, PK-B, PD-A, PD-B.

Eight conventional DDI models (including the KG-based EmerGNN and TIGER) and a LoRA-fine-tuned Llama-3.2-1B prompted with one-hop KG facts written as sentences (P4, 'LLM-FT') are trained and evaluated on S2 of a stratified 800-drug subset over 3 seeds. Per-subtype Recall is computed on positives of that subtype. Per-subtype AUC-ROC compares that subtype's positives against the full S2 negative pool. The A-B gap is 0.5*(M_PK-A + M_PD-A) - 0.5*(M_PK-B + M_PD-B).

### Claim
On the fully inductive S2 split (800-drug subset), EmerGNN's Recall is 0.777 ± 0.037 on PK-A and 0.743 ± 0.086 on PD-A pairs but only 0.308 ± 0.039 on PK-B and 0.436 ± 0.109 on PD-B, an A-B Recall gap of +0.388 ± 0.078 (95% CI [+0.194, +0.582]) and an AUC-ROC gap of +0.227 ± 0.031. The fine-tuned Llama-3.2-1B shows the same pattern (Recall gap +0.398 ± 0.105, AUC gap +0.229 ± 0.051), while TIGER, which has the same KG access, shows only +0.071 ± 0.052.

### Claim Source
Table 4, page 7 (confidence intervals in Table 33, Appendix C.6, page 44)

### Metric
Per-subtype S2 Recall and AUC-ROC (higher is better) and the A-B gap; mean ± std over 3 seeds (42, 43, 44). Table 33 gives pointwise 95% Student-t intervals over the 3 per-seed gaps.

### Comparison
Within each method: Type A (shared KG mediator) vs. Type B (no mediator) S2 positives, for EmerGNN and LLM-FT; across methods: their A-B gap vs. that of TIGER, which uses the same KG.

### Falsification Criterion
On a reconstructed ColdDDI S2 split, EmerGNN's A-B Recall gap falls within about one seed std of zero (e.g., below +0.1), or its Type A AUC-ROC is not clearly above its Type B AUC-ROC (gap below about +0.1).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x383 at 0x1CBE009A870>

### Image Kind
table

### Caption
Table 4: S2 Recall and AUC-ROC by mechanism subtype on the 800-drug subset (3-seed mean±std). Best in bold. † MKG-FENN's uniformly high Recall and near-zero Recall gap are saturation artifacts (see Table 3). On the 800-drug subset, it predicts 98.29% of S2 pairs as positive, with precision 0.503. These Recall entries are excluded from bolding.

### Arxiv Url
https://arxiv.org/abs/2610.05590

### Openreview Url
https://openreview.net/forum?id=zbG2HOGCGH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.05590

###  Split
train

---

## Paper 849
### Arxiv Id
2610.06012

### Title
Spectral Geometry of Attention: From Information Routing to Uncertainty

### Authors
['Giulio Viganò', 'Simone Melzi', 'Maks Ovsjanikov']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Uncertainty estimators for LLMs that use output probabilities (perplexity, token entropy, sequence likelihood) can fail when task-relevant distinctions are compressed before they reach the logits, especially in long-context tasks. Single-pass attention-based estimators such as RAUQ instead read signals from attention heads during generation. This paper treats each attention map as a linear operator between weighted function spaces on the token sequence. It argues that the standard Euclidean spectrum of attention is biased by attention sinks, and that an 'intrinsic' probability geometry gives a cleaner measure of how much token-dependent information a head routes. It then uses this measure as the attention signal in an uncertainty estimator.

### Method
For an attention map A (n x n, row-stochastic, causal), the Token Difference Operator is D = Omega_mu^{-1} A^T Omega_pi A, with output measure pi = (1/n) 1 and input measure mu = A^T pi (the average attention row). The signal is its normalized participation ratio PR(D) = (1/n) tr(S)^2 / tr(S^2), computed from the similar symmetric matrix S = Omega_mu^{-1/2} A^T Omega_pi A Omega_mu^{-1/2}, so no eigendecomposition is needed.

SAUQ copies RAUQ's recurrence unchanged and swaps in this signal. In each middle-third layer (layers 10-22 of LLaMA-3.1-8B), one head is selected per layer as the argmax over heads of PR(B B^T), where B is the generated-token block of the attention map at the final step. At each decoding step t, s_t = PR(D) is computed for that head over the full prefix. The confidence recurrence is c_1 = p_1, c_t = 0.2 p_t + 0.8 s_t c_{t-1}, where p_t is the probability of the generated token. The per-layer uncertainty is 1 - mean_t log c_t, and the sequence score is its maximum over the middle layers. RAUQ uses the same recurrence, alpha, layer range and max aggregation, but with its own head choice and its previous-token attention score as s_t. The paper notes that SAUQ changes the estimator in two places, head selection and signal (Appendix B.6). Evaluation uses LM-Polygraph with greedy decoding and the Normalized Prediction Rejection Ratio (PRR) metric, following the RAUQ setup.

### Claim
On XSum summarization with LLaMA-3.1-8B, SAUQ's PRR exceeds RAUQ's by +0.121 (paired bootstrap 95% CI [+0.037, +0.212]; 0.42 ± 0.07 vs. 0.30 ± 0.08 SE), and the gain remains +0.060 after controlling for input and output length.

### Claim Source
Table 8, page 22 (with Table 1, page 9 and Table 5, page 21)

### Metric
Normalized Prediction Rejection Ratio (PRR, higher is better). The difference Delta = PRR_SAUQ - PRR_RAUQ, with a 95% CI from a stratified paired bootstrap over evaluation instances (5000 resamples). The ± values in Table 5 are bootstrap standard errors. Decoding is greedy, so there are no seeds.

### Comparison
SAUQ (intrinsic TDO participation-ratio signal) vs. RAUQ (previous-token attention signal and RAUQ's own head choice), with the same recurrence, alpha = 0.2, layer range and protocol, on LLaMA-3.1-8B

### Falsification Criterion
Under the same LM-Polygraph XSum protocol on LLaMA-3.1-8B, a paired bootstrap 95% CI for PRR(SAUQ) - PRR(RAUQ) that includes zero or lies below it, or a pooled difference well below +0.037.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x322 at 0x1CBE009A990>

### Image Kind
table

### Caption
Table 8: Difference in PRR between SAUQ and RAUQ on LLaMA-3.1-8B, pooled and after stratifying by output length and by input × output length.

### Arxiv Url
https://arxiv.org/abs/2610.06012

### Openreview Url
https://openreview.net/forum?id=TXNoJp3DRA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.06012

###  Split
train

---

## Paper 850
### Arxiv Id
2610.06243

### Title
RoSA: Rotational Sparse Adaptation for Memory-Efficient Fine-Tuning

### Authors
['Muhammad Azeem Lodhi', 'chao zhou', 'Rebekka Burkholz']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Full fine-tuning of a 7B LLM with AdamW needs far more GPU memory than inference, mostly for optimizer states, gradients and activations, so it does not fit on commodity 40 GB GPUs. PEFT methods such as LoRA cut memory by restricting what can be trained. Layer-wise methods such as LISA and BAdam instead train only some layers at a time. RoSA asks whether a structured layer schedule (freeze an input-side prefix, rotate a trainable block over the later layers) can keep near-full-fine-tuning accuracy within a 40 GB budget, and whether that structure beats random layer sampling at the same memory.

### Method
On Llama-2-7B, RoSA permanently freezes the input embeddings and Transformer Layers 0–7. It keeps the final Transformer layer and the output head always trainable (the 'anchor') and splits Layers 8–30 into consecutive groups of b layers (default b = 8). Each epoch exactly one group plus the anchor is trainable. When a group becomes active, its optimizer states are created fresh, and they are deleted when it leaves (cold start). Inside the active layers, the optimizer is NanoAdam: optimizer states and adaptive updates cover only a subset of parameters chosen by bottom-ρ weight magnitude (ρ = 0.2), and the mask is refreshed every 600 steps (lr 1e-4, β1 = 0.9, β2 = 0.95). Backpropagation stops at the frozen prefix. The forward pass still runs through all layers, and no activation checkpointing is used.

Training is on the commonsense reasoning fine-tuning setup, and evaluation is average accuracy over 8 tasks (BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-E, ARC-C, OBQA). Settings: cutoff length 256, global batch 128, micro-batch 1, 4×A100 40GB. A 1-cycle run takes 3 epochs (each group visited once) and the default 2-cycle run takes 6. The LISA baseline uses 8 active layers, 3 epochs, the same batch settings, and the best of a five-point learning-rate sweep (1e-4). Peak VRAM is the per-GPU system peak.

### Claim
On Llama-2-7B commonsense reasoning (8-task average), RoSA with one rotation cycle (3 epochs, group size 8) reaches 79.10% at 34.9 GiB peak VRAM, compared with 70.05% for LISA (8 active layers, best of 5 learning rates, 3 epochs) at 30.71 GiB. At matched memory, RoSA with group size 6 reaches 78.50% at 30.93 GiB, 8.45 points above LISA.

### Claim Source
Table 7, page 8

### Metric
Average accuracy (%) over 8 commonsense reasoning tasks (higher is better), plus peak VRAM in GiB (lower is better). Single runs with no error bars. Appendix E reports one extra RoSA seed (2-cycle config) at 79.49% vs. 79.61%.

### Comparison
RoSA (group size 6 and group size 8, 1 cycle) vs. LISA (8 active layers), all run by the authors with the same cutoff length, batch size and epoch budget. Full fine-tuning (AdamW, 78.5 GiB, 79.99%) is the reference upper bound.

### Falsification Criterion
With a matched learning-rate sweep for both methods, LISA comes within about 2 points of RoSA's average accuracy at similar peak VRAM (≈31 GiB), or RoSA group size 6 falls well below 78.5% / RoSA 1-cycle well below 79.1%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=636x313 at 0x1CBE009AAB0>

### Image Kind
table

### Caption
Table 7: Layer-wise and memory-efficient baselines on Llama-2-7B commonsense reasoning. † Does not fit into 40 GB GPUs at cutoff length 256; run on 80 GB GPUs.

### Arxiv Url
https://arxiv.org/abs/2610.06243

### Openreview Url
https://openreview.net/forum?id=QZlXiCc3kK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.06243

###  Split
train

---
