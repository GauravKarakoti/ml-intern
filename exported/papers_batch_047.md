# NeurIPS 2026 Papers — Batch 47

## Paper 461
### Arxiv Id
2605.16024

### Title
ScreenSearch: Uncertainty-Aware OS Exploration

### Authors
['Michael Solodko', 'Justin Wagle']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Desktop GUI agents work under partial observability: near-identical screens can hide different workflow states, so the same action can lead to different outcomes. Most computer-use agents are evaluated on instruction following, step by step, which gives little support for systematically mapping an unfamiliar application. This paper studies open-ended OS exploration, where the goal is to build a reusable graph of deduplicated screens, actions and observed outcomes, and asks how to choose actions so that exploration keeps finding new states instead of revisiting known ones.

### Method
Each screen is represented from its UI Automation element set as spatially quantized cell-control and cell-text atoms plus a dense text embedding (OpenAI text-embedding-3-small). New observations are matched to existing states by BM25 + HNSW retrieval fused with Reciprocal Rank Fusion, then verified with a bounded Jaccard score (0.5 cell-control + 0.5 cell-text) and merged if it is at least 0.93. Actions have deterministic signatures (template, quantized target cell, role, label, app, arguments).

At each state the selector picks argmax over actions of Q(s,a) + c_p P(a|s) sqrt(sum N(s,.)) / (1 + N(s,a)) with c_p = 1, executes it once in the VM, and updates Q as the running mean of the immediate reward r = 1[new state] + 1[new edge] + [u(s) - u(s')]_+, where u is a shrunk outcome-dispersion (ambiguity) score (kappa = 20, u0 = 0.5). There are no rollouts or multi-step backup. In the matched suite, 50 verified replay starts per application (Notepad, File Explorer, LibreOffice Calc; 17 low / 16 medium / 17 high ambiguity) are replayed from clean snapshots; PUCT and greedy selection share starts, candidates, seeds, the 50-action budget and the same deterministic heuristic prior P (Eq. 6: 1 + 0.2 x instruction-label token overlap + 0.15 for type actions on editable targets, normalized). Greedy selection uses the same prior without the PUCT statistics. Only coverage beyond the initialized replay artifact is credited.

### Claim
With the same deterministic heuristic prior, starts and 50-action budget, one-step PUCT selection raises macro-average new-state AUC from 4.820 (greedy) to 50.487 across Notepad, File Explorer and LibreOffice Calc (50 starts each), and beats greedy on state AUC in every application (32.9 vs 11.6, 98.1 vs 1.9, 20.5 vs 1.0).

### Claim Source
Table 4, page 9

### Metric
Area under the cumulative new-state discovery curve over 50 actions (higher is better), mean over 50 replay starts per application, macro-averaged over 3 applications; no standard deviations or confidence intervals reported. New states @ 50, edge AUC, net change in u, and revisit rate also reported.

### Comparison
PUCT graph-bandit selector vs. greedy selection using the same heuristic proposal prior, under matched starts, candidates, seeds and budgets

### Falsification Criterion
Under a matched replay-start setup, PUCT's state AUC is not clearly higher than greedy's (e.g., less than 2x) in the macro-average, or greedy matches or beats PUCT in any of the three applications.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x388 at 0x1CBD1F20530>

### Image Kind
table

### Caption
Table 4: Matched cross-application selector comparison. Both rows per application use the same deterministic heuristic prior. Values are means over 50 starts.

### Arxiv Url
https://arxiv.org/abs/2605.16024

### Openreview Url
https://openreview.net/forum?id=PN2v87IKXN

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.16024

###  Split
train

---

## Paper 462
### Arxiv Id
2605.16142

### Title
Property-Guided LLM Program Synthesis for Planning

### Authors
['André G. Pereira', 'Augusto B. Corrêa', 'Jendrik Seipp']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM program-synthesis systems usually score each candidate program with a single number (solution value, tests passed, tasks solved). That number does not say why a candidate failed, so these systems generate and evaluate many candidates. In classical planning, the previous best LLM approach (sample-and-select, Corrêa et al.) samples 25 Python heuristic functions per PDDL domain, runs each with greedy best-first search (GBFS) on the training tasks, and keeps the one that solves the most. This paper asks whether checking a formal property and giving the LLM a concrete counterexample, as in counterexample-guided inductive synthesis (CEGIS), produces better heuristics with fewer candidates.

### Method
The target is a 'direct' heuristic: every non-goal state reachable from the initial state through strictly improving transitions must have a successor with a strictly lower heuristic value, and every such improving successor must be a goal or itself in that set. With a direct heuristic, plain hill climbing (HC) reaches a goal without search. For each of the 10 IPC 2023 Learning Track domains, Gemini 3.1 Pro is given the same initial prompt as sample-and-select and writes a Python heuristic for Pyperplan. A validator runs DFS over strictly improving successors on each training task (30 s, 8 GiB per task; if the time limit is hit, the task counts as passed). At the first state with no improving successor, it stops and returns the failing task, the state, its h value, and the successors with their h values. A repair prompt containing this counterexample and all earlier attempts asks for a new heuristic. The loop ends when every training task passes, with at most 10 repairs.

The final heuristic runs with HC on the 90 out-of-distribution test tasks per domain (900 total; 5 min and 8 GiB per task). Baselines: FF and sample-and-select (25 candidates, selected by training GBFS coverage, re-run with Gemini 3.1 Pro), each run with both GBFS and HC. Ablation 'Cov.': the same repair loop, but the feedback is which training task was unsolved by GBFS and how many states were expanded. Direct and Cov. are averaged over 3 independent synthesis runs.

### Claim
On the 900 IPC 2023 Learning Track test tasks, heuristics synthesized by the counterexample-driven repair loop and run with plain hill climbing solve 623.3 ± 6.7 tasks. Sample-and-select with GBFS solves 573 with the same LLM, the coverage-feedback ablation solves 572.7 ± 15.95 with GBFS and 412.3 ± 41.9 with HC, and FF with GBFS solves 298.

### Claim Source
Table 2, page 15 (Appendix B; same numbers without std in Table 1, page 7)

### Metric
Coverage (number of solved test tasks out of 900, higher is better). ± is std over 3 independent synthesis runs; FF and S&S are reported as single deterministic values.

### Comparison
Direct heuristic + HC vs. sample-and-select (Gemini 3.1 Pro) + GBFS/HC, coverage-feedback repair-loop ablation + GBFS/HC, and FF + GBFS/HC.

### Falsification Criterion
Re-running the repair loop (3 runs, Gemini 3.1 Pro or a comparable LLM) gives a total HC coverage that is not clearly above sample-and-select + GBFS and the Cov. ablation + GBFS under the same LLM and limits (e.g., a gap smaller than about 15 tasks, or a reversed gap).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x727 at 0x1CBD1F20590>

### Image Kind
table

### Caption
Table 2: Per-domain coverage (number of solved tasks) on the 900 IPC 2023 test tasks. This is the full version of Table 1 in the main text, including standard deviations across three independent runs for the ablation and proposed method. FF is the classical delete-relaxation heuristic; S&S is our re-run of the sample-and-select baseline [16] with Gemini 3.1 Pro. Both baselines are run using GBFS and HC. Direct is our proposed method (direct heuristics run with HC). Cov. is the ablation that replaces the direct-property check with numeric coverage feedback, using both GBFS and HC. Bold marks the best value per domain (ties are co-bolded).

### Arxiv Url
https://arxiv.org/abs/2605.16142

### Openreview Url
https://openreview.net/forum?id=fp1k5OEAzu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.16142

###  Split
train

---

## Paper 463
### Arxiv Id
2605.16208

### Title
A Scalable Nonparametric Continuous-Time Survival Model through Numerical Quadrature

### Authors
['Chaeyeon Lee', 'Sehwan Kim', 'Hyungrok Do']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Survival analysis models time to an event (death, recurrence) under right-censoring. The hazard function, the instantaneous risk at time t, is the most direct description of how risk changes over follow-up, but most deep survival models avoid modelling it freely: Cox-style models assume proportional hazards, discrete-time models predict on a fixed time grid, and parametric models fix a distribution family. Modelling the hazard as an unconstrained neural function of (x, t) is hard because the likelihood needs the cumulative hazard, an integral of the network over [0, t]. ODE-based models such as SODEN compute it with adaptive solvers, which is slow.

### Method
QSurv parameterizes the log-hazard as a network f(x, t) and trains with the exact continuous-time negative log-likelihood, -[delta * f(x, o) - Lambda(o|x)], where the cumulative hazard Lambda(o|x) = integral_0^o exp f(x, s) ds is approximated by K-point Gauss-Legendre quadrature: (o/2) * sum_k w_k exp f(x, o * tau_k), with tau_k the Legendre nodes mapped to [0, 1]. This is K vectorized forward passes, differentiable by plain backprop and minibatch SGD. Time enters the network through Time-LoRA, a time-dependent low-rank update of the penultimate-layer weight (W + U diag(s(t)) V, with s(t) from a small MLP on a time embedding).

Simulation (Appendix D): a scalar covariate x ~ U(-1, 1); event times drawn from Exponential, Weibull, Gamma, Gompertz, Log-normal or Log-logistic distributions whose parameters are exp(cubic polynomial in x) (coefficients in Table 3); independent uniform censoring tuned to ~20%; 2,000 train and 2,000 test samples. All neural models use two hidden layers of 32 units with Tanh. CoxTime, DeSurv and SODEN use the same Time-LoRA conditioning as QSurv. The metric is the L1 error between the estimated and true instantaneous hazard on the test set, plus wall-clock training time on an Apple M4 CPU, over 20 seeds.

### Claim
On the six synthetic survival distributions, QSurv's instantaneous-hazard L1 error (0.026-0.172) is several times lower than CoxCC, CoxTime and NnetSurv on every distribution (e.g. Weibull 0.0282 ± 0.0139 vs. best of the three 0.1182 ± 0.0207). It is within one std of SODEN on every distribution (e.g. Gamma 0.1718 vs. 0.1716) while training 14-30x faster (e.g. Gamma 6.2 s vs. 150.0 s).

### Claim Source
Table 4, page 18 (instantaneous-hazard rows also shown as Table 1, page 7)

### Metric
L1 error between estimated and true instantaneous hazard on the test set (lower is better), and training wall-clock seconds; ± is std over 20 random seeds

### Comparison
QSurv vs. CoxCC, CoxTime, NnetSurv, MDN, DeSurv and SODEN under the same network size and data, on 6 data-generating distributions

### Falsification Criterion
On some distribution, QSurv's hazard L1 error is not clearly (by more than about one pooled std) below the best of CoxCC/CoxTime/NnetSurv; or QSurv's hazard error is worse than SODEN's by more than one std; or SODEN's training time is not at least ~10x QSurv's under the same hardware and epochs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x627 at 0x1CBD1F20680>

### Image Kind
table

### Caption
Table 4: Performance comparison of survival models across various distributions. Values are Mean ± Std (20 seeds). Best results are bold, second best are underlined. Training times are wall-clock seconds on a single Apple M4 CPU (10-core, 32 GB RAM); relative comparisons across rows are meaningful but absolute values are machine-dependent.

### Arxiv Url
https://arxiv.org/abs/2605.16208

### Openreview Url
https://openreview.net/forum?id=dfT2nmqW27

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.16208

###  Split
train

---

## Paper 464
### Arxiv Id
2605.16371

### Title
GeoSym127K: Scalable Symbolically-verifiable Synthesis for Multimodal Geometric Reasoning

### Authors
['Jinhao Jing', 'Zheng Ma', 'Jinwei Liang', 'Qiannian Zhao', 'Shuang Chen', 'Jing Yang', 'Prayag Tiwari', 'Jingjing Bai', 'Benyou Wang', 'Por L Yee', 'Zhan Su', 'Lewei Lu']

### Presentation
oral

### Track
evaluations_datasets

### Difficulty
harder

### Background
Large multimodal models (LMMs) still do poorly on geometry problems that need precise reading of a diagram and several reasoning steps. Existing geometry training data is either small and hand-annotated, or synthetic with answers and reasoning chains written by an LLM, which can be wrong. This paper builds a synthesis engine that constructs diagrams from exact symbolic coordinates, computes exact ground-truth answers with SymPy, and keeps only teacher-model chain-of-thought (CoT) solutions whose final answer matches the symbolic answer. The question is whether fine-tuning on such verified data improves geometric reasoning on public benchmarks more than fine-tuning on earlier synthetic geometry datasets.

### Method
The GeoSym engine grows 2D geometric constructions with a type-conditional grammar, keeping all point coordinates as exact SymPy expressions, renders the diagrams (including shaded regions found by connected-component analysis), and asks length, angle, area, perimeter and shaded-area questions whose answers are computed symbolically. A teacher MLLM writes a caption and a CoT solution for each image/question; a CoT is kept only if Simplify(A_pred - A_GT) = 0. Problems are split into Entry, Hard and Expert tiers by construction depth; the SFT sets are GeoSym Entry (23,440 verified CoTs) and GeoSym Hard (23,835 verified CoTs), part of the 55K GeoSym-Instruct set.

SFT updates only the LLM backbone of Qwen3-VL-8B-Instruct (vision encoder and projector frozen) on 8 GPUs with DeepSpeed ZeRO-3: global batch 16, lr 1e-5 cosine, warmup 0.03, max context 12,288, BF16, for 1, 3, 5 or 10 epochs. Baselines are the same base model fine-tuned on TR-GeoMM (TR-CoT) and GeoTrust-train data with identical hyperparameters, data volume and evaluation. All models are evaluated with VLMEvalKit (temperature 0.7, top_p 0.95, top_k 20, max 32,768 tokens) on MathVista (geometry subsets), MathVerse Vision-only, MathVision and WeMath (strict score); 'Overall' is the mean of the four benchmark scores.

### Claim
SFT of Qwen3-VL-8B-Instruct on GeoSym Hard raises the Overall score (mean of MathVista, MathVerse Vision-only, MathVision, WeMath) to 63.18, versus 55.94 for the base model and 40.31 / 38.50 for the same model fine-tuned on GeoTrust-train / TR-GeoMM, with WeMath strict score 61.52 vs. 55.33 (base) and 32.19 (GeoTrust-train).

### Claim Source
Table 5, page 7 (per-epoch results in Table 16, page 34)

### Metric
Accuracy (%) on each benchmark, higher is better; Overall is the mean of the four benchmark scores. Single run per configuration, no error bars or seeds reported.

### Comparison
Qwen3-VL-8B-Instruct + GeoSym Hard SFT vs. the untuned Qwen3-VL-8B-Instruct and vs. the same model SFT'd on TR-GeoMM and GeoTrust-train under identical training and evaluation settings.

### Falsification Criterion
Refuted if, after SFT on GeoSym Hard with the stated hyperparameters (any of 1-5 epochs), Qwen3-VL-8B-Instruct's Overall score is not clearly above the base model's (e.g. less than ~3 points above when both are evaluated with the same VLMEvalKit settings), or if SFT on GeoTrust-train or TR-GeoMM with matched data volume reaches a comparable Overall or WeMath score.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1247x1311 at 0x1CBD1F20830>

### Image Kind
table

### Caption
Table 5: Main SFT Results. The table details the macro-average scores and specific sub-category breakdowns. The highest values within each parameter-scale comparison group are highlighted with a light blue background and bold text. Asterisks (*) indicate models evaluated via API calls using identical evaluation settings. The dagger (†) denotes a specific anomalous result observed for the 8B baseline on MathVerse Vision-only, with a detailed discussion deferred to Appendix E.3. The double dagger (‡) indicates selected open source baseline synthesis methods for fair comparison with details reported in Appendix E.2. Note that our reported GeoSym scores represent the peak-performing training epoch; an ablation on epoch saturation is provided in Appendix E.4.

### Arxiv Url
https://arxiv.org/abs/2605.16371

### Openreview Url
https://openreview.net/forum?id=NO4INpEpCi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.16371

###  Split
train

---

## Paper 465
### Arxiv Id
2605.16405

### Title
Concepts Worth Having: Refining VLM-Guided Concept Bottleneck Models with Minimal Annotations

### Authors
['Nicola Debole', 'Stefano Teso', 'Andrea Passerini', 'Andrea Pugnana', 'Emanuele Marconato']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Concept-bottleneck models (CBMs) classify an input by first predicting human-interpretable concepts (e.g. 'bill shape', 'breast colour') and then applying a linear layer on those concepts. Training them needs dense concept annotations, which are rarely available. Recent VLM-guided CBMs replace expert annotations with zero-shot concept scores from a vision-language model such as CLIP, which makes them widely applicable but yields inaccurate concepts and so weakens the interpretability that motivates CBMs. This paper asks whether a small amount of expert concept annotation, propagated through the VLM's embedding space, can recover accurate concepts.

### Method
VH-CBM embeds every image with a frozen VLM (CLIP or DINOv3), standardises and normalises the embeddings, and fits one sparse variational Gaussian Process per concept on the small annotated subset (GPyTorch ApproximateGP, constant mean, RBF kernel with length scale initialised to 1.41 and output scale 1.0, Dirichlet-transformed labels following Milios et al. 2018 with noise 0.01, a learned mixing matrix across the values of a categorical concept, inducing points = number of annotated images). Concept probabilities p(c_i | z) from the GPs give the concept predictions; a linear layer on sampled GP concept scores, trained on all task-labelled data, gives the class prediction.

Annotation protocol: start with 40 fully concept-annotated training images and add 60 per iteration for five iterations (340 images in total; about 7% of the CUB training set). For VH-CBM the default is active selection: draw 95 random images and annotate only the most uncertain concept-image pairs under the GP, with the same total number of concept labels as annotating 60 full images; baselines get 60 fully annotated random images per iteration. Baselines at each budget are LP-@ (a linear probe from CLIP embeddings to concepts) and CBM-@ (a sequential CBM trained from scratch on the annotated images); LP-All is a linear probe on all concept labels and CLIP is zero-shot CLIP scores. The metric F1(C) is the macro F1 per concept activation averaged over all concepts, on the test set, averaged over three seeds.

### Claim
On CUB with CLIP embeddings, after 340 concept-annotated training images (about 7% of the training set), VH-CBM reaches concept F1(C) of about 0.82, versus about 0.70 for a sequential CBM and about 0.65 for a linear probe on the same CLIP embeddings trained with the same number of annotated images (zero-shot CLIP: about 0.51).

### Claim Source
Figure 2 (top row, CUB panel), page 7; final-point values match Table 2, page 8

### Metric
F1(C): macro F1 per concept averaged over the 112 CUB concepts, higher is better; mean over 3 runs with bootstrap confidence bands across runs (Table 2 reports ± 0.01 for VH-CBM CLIP and CBM@7%). Figure values are read off the plot and approximate.

### Comparison
VH-CBM (CLIP, active concept selection) vs. LP-@ and CBM-@ trained on the same number of randomly chosen, fully concept-annotated images; LP-All and zero-shot CLIP as references

### Falsification Criterion
Re-running on CUB with CLIP ViT embeddings and 340 annotated training images, VH-CBM's mean F1(C) is not clearly above both the linear probe and the sequential CBM (e.g. less than ~0.05 above LP-@, or below CBM-@).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1388x783 at 0x1CBD1F20890>

### Image Kind
figure

### Caption
Figure 2: VH-CBM improves concept accuracy. F1(C) of VH-CBM with varying percentages of concept supervision for the CLIP (top) and DINO (bottom) backbones. We report average F1(C) over three runs, with confidence intervals estimated via bootstrap resampling across runs.

### Arxiv Url
https://arxiv.org/abs/2605.16405

### Openreview Url
https://openreview.net/forum?id=WqZrNqsrTI

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.16405

###  Split
train

---

## Paper 466
### Arxiv Id
2605.16416

### Title
CAVE: A Structured Credit Assignment Approach for Fragmented Visual Evidence Reasoning

### Authors
['Tengda Guo', 'Jie Leng', 'Hanlei Li', 'Yaoyuan Liang', 'Qingyue Zhang', 'Dian Yang', 'Mingyu Zhang', 'Yuhua Fu', 'Shao-Lun Huang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-language models do poorly on 'fragmented' visual reasoning tasks, where the answer depends on combining several small, easily confused pieces of evidence from distant regions of an image (tracing a line through clutter, following arrow/colour rules across nodes, matching a rotated template inside a grid, or matching a remote-sensing sub-image). 'Think-with-image' agents that zoom into regions over several rounds help, but GRPO training usually rewards only the final answer or overall trajectory quality. It therefore gives no targeted credit to intermediate zoom and reasoning actions that uncover evidence.

### Method
CAVE trains Qwen2.5-VL-7B as a multi-round interleaved reasoner (text reasoning, zoom-tool calls returning crops, final answer; at most T = 5 rounds). It starts with a cold-start SFT on 10k DeepEyes-style samples, then runs GRPO (verl) on 5,000 TRACER-style training samples, each annotated with a textual 'perception' field listing task-critical evidence units. The process reward has three step-level credits computed by teacher forcing. (1) Belief update: the change in the mean log-likelihood of the ground-truth answer tokens from context M_t to M_{t+1}. (2) Evidence acquisition: the mean positive change in the log-likelihood of each annotated evidence unit. (3) Adaptive focus control: applies only to zoom actions; it equals (1 - |rho_t - rho_hat_t|), where rho_t is the crop-area ratio and rho_hat_t is a target scale in [0.02, 0.30] set by top-500 answer-token entropy, gated by 1 - exp(-([c_bu]+ + c_ea)).

Step credits are clipped to [-1, 2], weighted by 0.8^(t-1), summed per trajectory and combined with weights 0.4/0.3/0.3. GRPO group-relative advantages are computed on this reward, and light task-anchoring terms (answer correctness, format, round count) are added. Tool observations are masked out of the policy gradient. In the 'Correct Only' ablation, the process credits are replaced by the final-answer correctness reward, keeping the same base model, interleaved structure and training configuration. Evaluation is accuracy on Tunnel Vision (1,350), BabyVision (388), TRACER-Core (3 synthetic scenarios, 735) and MME-RS (remote-sensing sub-image matching, 245).

### Claim
With the same Qwen2.5-VL-7B backbone, cold start, data and GRPO configuration, training with CAVE's structured process credits beats training with only a final-answer correctness reward on all four fragmented-vision benchmarks: Tunnel Vision 31.3 vs 26.7, BabyVision 17.3 vs 11.3, TRACER-Core 36.9 vs 31.2, MME-RS 59.2 vs 49.4 accuracy (%).

### Claim Source
Table 4a, page 8

### Metric
Accuracy (%), higher is better. Single run per variant; no seeds, standard deviations or confidence intervals are reported for this table.

### Comparison
Full CAVE (belief + evidence + focus credits) vs. Correct Only (final-answer correctness reward), both GRPO from the same cold-start checkpoint; Cold-Start and single-credit-removed variants also shown

### Falsification Criterion
Retraining both variants under matched settings gives a Correct Only model within about 2 accuracy points of full CAVE on most of the four benchmarks (or ahead on any), or the gap disappears across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x411 at 0x1CBD1F20A40>

### Image Kind
table

### Caption
Table 4: Ablation studies on structured credits and training sources, evaluating credit complementarity and the effect of data composition on fragmented vision reasoning. (a) Structured credits ablation. (b) Training-source ablation.

### Arxiv Url
https://arxiv.org/abs/2605.16416

### Openreview Url
https://openreview.net/forum?id=NT1gZRQtc5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.16416

###  Split
train

---

## Paper 467
### Arxiv Id
2605.16842

### Title
Sketch Then Paint: Hierarchical Reinforcement Learning for Diffusion Multi-Modal Large Language Models

### Authors
['Siqi Luo', 'Jianghan Shen', 'Yi Xin', 'Huayu Zheng', 'Haoxing Chen', 'Yan Tai', 'Yue Li', 'Junjun He', 'Yihao Liu', 'Guangtao Zhai', 'Yuewen Cao', 'Xiaohong Liu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion multi-modal LLMs (dMLLMs) such as MMaDA and Lumina-DiMOO generate images by iteratively unmasking discrete visual tokens, and GRPO-style RL is used to align them with text prompts and human preferences. Applying GRPO is awkward because the same image can come from many unmasking orders, so per-token importance ratios have no single natural conditioning context. Existing methods either randomly re-mask the generated image (which leaks future tokens and mixes early layout tokens with late detail tokens in one update) or replay the single recorded trajectory (narrow coverage, high memory cost). Both give every token the same image-level advantage.

### Method
HT-GRPO ranks each rollout's image tokens by the order in which they were unmasked. The first 30% (alpha = 0.3) are 'structure' tokens and the rest are 'refinement' tokens. The K = 8 inner-loop gradient updates per rollout batch are split into three stages in the ratio 2:4:2: Global (all tokens), Structure (structure tokens only) and Refinement (refinement tokens only). Each update uses a random subset of the stage's tokens, and the sampling rate decays linearly from 1.0 to 0.5 within each stage. Importance ratios are computed with a prompt-conditioned estimator: token probabilities come from a single forward pass on the fully masked image plus the text prompt, so no intermediate states are cached and no future tokens are visible.

Hierarchical Credit Assignment multiplies the image-level group-relative advantage by lambda_s = 1.5 for structure tokens and lambda_r = 0.5 for refinement tokens. The implementation is built on the MaskGRPO codebase and shares its optimizer, reward and RL loop: G = 9 rollouts per prompt, reward = HPSv3 + CLIP (ViT-L/14) + UniReward, CFG 3.5, and the original KL penalty. Baselines are MaskGRPO (random remasking) and TraceGRPO (trajectory recording, following TraceRL), run on the same backbones. Evaluation is on DPG-Bench (1,065 dense prompts) and GenEval (553 prompts).

### Claim
On MMaDA, HT-GRPO reaches a DPG-Bench overall score of 81.09, compared with 75.81 for MaskGRPO and 74.37 for TraceGRPO trained on the same backbone (base model: 70.51).

### Claim Source
Table 2, page 8

### Metric
DPG-Bench overall score (higher is better); single run, no seeds, standard deviations or confidence intervals reported

### Comparison
MMaDA + HT-GRPO vs. MMaDA + MaskGRPO and MMaDA + TraceGRPO (same backbone, MaskGRPO-based codebase and reward); untrained MMaDA shown for reference

### Falsification Criterion
Retraining MMaDA with HT-GRPO and with MaskGRPO under the same reward, rollout count and training budget gives a DPG-Bench overall gap well below 5 points (e.g. under 2 points), or no gap that holds across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1094x577 at 0x1CBD1F20BF0>

### Image Kind
table

### Caption
Table 2: Performance comparison on DPG-Bench across various dMLLMs and RL settings.

### Arxiv Url
https://arxiv.org/abs/2605.16842

### Openreview Url
https://openreview.net/forum?id=24mJNRxaLs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.16842

###  Split
train

---

## Paper 468
### Arxiv Id
2605.16922

### Title
Motion Cues from Image-based Point Tracking for LiDAR Scene Flow Estimation

### Authors
['Youngdong Jang', 'Gyeongrok Oh', 'Jong Wook Kim', 'Hyunju Ryu', 'Hyung-gun Chi', 'SeungHyeon Kim', 'Seungryong Kim', 'Jonghyun Choi', 'Sangpil Kim']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Self-supervised LiDAR scene flow methods (SeFlow, SeFlow++, TeFlow) avoid costly 3D motion annotations by first splitting points into static and dynamic sets and then applying a different loss to each. That split usually comes from DUFOMap, a ray-casting dynamic-awareness map built only from LiDAR, which mislabels many points in sparse or occluded regions. Because most driving-scene points are static, false dynamic labels are common and remove correct static supervision, which degrades the learned flow. Cameras observe object motion densely even where LiDAR is sparse, so image point tracking could give a cleaner static/dynamic signal.

### Method
TrackCue refines the DUFOMap dynamic labels. In each 6-frame clip, up to 2,048 DUFOMap-dynamic LiDAR points from the clip's first frame are projected into each of the 7 surround-view Argoverse 2 cameras (resized to 768x768; only projections with sufficient depth and inside a border margin are kept) and tracked through the clip with the frozen off-the-shelf CoTracker3. For each query, a rigid trajectory is computed by reprojecting the 3D point using only the ego-poses (as if the point were static), and the per-frame pixel residual between the tracked and rigid trajectories is computed. A frame votes 'moving' if the residual exceeds tau_dyn = 5 px and both the tracker visibility and the rigid-projection validity masks are on (joint visibility); a query is moving if at least N_move = 2 frames vote moving, and a camera view's moving queries are kept only if there are at least N_point = 10 of them.

Visual motion cue lifting: in each frame, the visible image positions of the kept moving trajectories are matched to the K_nn = 4 nearest projected LiDAR points (KD-tree) within a lifting radius tau_lift = 0.4 (an image-space distance; the paper gives no unit), and those points are labelled dynamic, giving the TrackCue labels, which replace the DUFOMap dynamic set inside each auto-labeler. Labels are evaluated against ground-truth dynamic points on the Argoverse 2 validation set, defined by the official protocol as points whose ground-truth flow minus rigid ego flow exceeds 0.05 m (7.12% of points are dynamic). The comparison is run for the SeFlow auto-labeler (raw DUFOMap) and the SeFlow++ auto-labeler (DUFOMap plus nearest-neighbour cluster reassignment).

### Claim
On the Argoverse 2 validation set (ground-truth dynamic ratio 7.12%), refining the SeFlow DUFOMap dynamic pseudo-labels with TrackCue (CoTracker3) raises precision from 24.62% to 31.38% and F1 from 36.74 to 42.37 (recall drops from 72.35% to 65.22%); for the SeFlow++ labeler, precision rises from 45.07% to 56.62% and F1 from 52.75 to 56.85.

### Claim Source
Table 3, page 8

### Metric
Point-level precision, recall and F1 (higher is better) of predicted dynamic labels vs. ground-truth dynamic points (residual flow > 0.05 m); single run, no error bars reported (the labeling pipeline involves no training). Dyn. Bucket = downstream Dynamic Bucket-Normalized EPE (lower is better), also a single run.

### Comparison
TrackCue-refined dynamic pseudo-labels vs. the DUFOMap-based labels from the same auto-labeler (SeFlow and SeFlow++), on the same frames and the same ground truth

### Falsification Criterion
Re-implementing TrackCue with CoTracker3 and the stated hyperparameters on the Argoverse 2 validation set, the F1 gain over the SeFlow DUFOMap labels is under ~2 points, or precision does not improve by at least ~3 points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x266 at 0x1CBD1F20C50>

### Image Kind
table

### Caption
Table 3: Comparison of dynamic pseudo-label generation quality and downstream scene flow performance. We compare the DUFOMap [11] and our TrackCue for auto-label generation of both SeFlow [8] and SeFlow++ [7] pipelines. The ground-truth dynamic ratio is 7.12%.

### Arxiv Url
https://arxiv.org/abs/2605.16922

### Openreview Url
https://openreview.net/forum?id=V0fMDmaY6H

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.16922

###  Split
train

---

## Paper 469
### Arxiv Id
2605.17017

### Title
When Dynamics Shift, Robust Task Inference Wins: Offline Imitation Learning with Behavior Foundation Models Revisited

### Authors
['Rishabh Agrawal', 'Rahul Jain', 'Ashutosh Nayyar']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Behavior Foundation Models (BFMs) based on forward-backward (FB) representations are pretrained once on reward-free exploratory data and then adapt to a new task by inferring a low-dimensional task vector z, e.g. from a few expert demonstrations (FB-IL). They assume the deployment dynamics match the pretraining dynamics, so policies inferred this way can degrade when friction, mass, gravity or actuation change. Prior fixes need pretraining data from many dynamics regimes, which is often unavailable; this paper asks whether robustness can be added purely at task-inference time using data from a single nominal environment.

### Method
An FB BFM is pretrained (1M steps, latent dim 50, BREEZE codebase) on the ExORL Walker RND exploratory dataset (1M transitions). Expert demonstrations are generated by the pretrained BFM itself; imitation uses 4 expert trajectories per task. The baseline FB-IL infers z by minimizing the MSE between pi_z(s) and expert actions over demonstration states (warm-started from the averaged B embeddings of the trajectories). All three methods share the same pretrained F, B and actor; only z-inference differs.

RBFM-Heavy replaces this with a distributionally robust minimax objective: the adversary reweights expert (s,a,s') samples via importance ratios w within an f-divergence ball (SoftTV, epsilon = 0.8) subject to Bellman flow constraints, with a Lagrange-multiplier Q network and tau; optimization alternates between (Q, tau) updates and z updates using the closed-form worst-case w (Eq. 16). RBFM-Light instead uses a TV-ball over state occupancy with a single dual variable lambda (Proposition 2). Policies are evaluated in a perturbed Walker environment with added joint friction loss (0-30 Nm per joint), averaging return over 100 episodes per seed, 5 seeds, with 95% CIs across seeds.

### Claim
On Walker flip with a BFM pretrained on 1M RND transitions, under joint friction loss of 15 Nm per joint RBFM-Heavy reaches about 420 average return vs. about 235 for FB-IL (RBFM-Light about 320), with non-overlapping 95% CIs, while all methods are within about 30 return of each other (~520-555) at nominal friction.

### Claim Source
Figure 4(c), page 8 (same setting also appears in Figure 6, Flip row / Joint Friction Loss column, page 28)

### Metric
Average episode return (higher is better) over 100 evaluation episodes per seed, averaged over 5 seeds; shaded bands are 95% confidence intervals across seeds. Values below are read off the plot and approximate.

### Comparison
RBFM-Heavy (and RBFM-Light) vs. FB-IL task inference on the same pretrained FB model, across joint friction loss levels 0-30 Nm

### Falsification Criterion
With the same 1M-transition RND-pretrained Walker BFM and 4 demonstrations, RBFM-Heavy's mean return at 15-20 Nm joint friction falls within FB-IL's 95% CI (or below it), i.e. the ~150-180 return gap at 15-20 Nm disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x450 at 0x1CBD1F20D40>

### Image Kind
figure

### Caption
Figure 4: Average return (y-axis) vs. joint friction loss perturbation (x-axis, absolute Nm per joint) on Walker flip task across three RND pretraining dataset sizes (100k, 500k, 1M transitions).

### Arxiv Url
https://arxiv.org/abs/2605.17017

### Openreview Url
https://openreview.net/forum?id=vFC88YZZSH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.17017

###  Split
train

---

## Paper 470
### Arxiv Id
2605.17671

### Title
PEIRA: Learning Predictive Encoders through Inter-View Regressor Alignment

### Authors
['Michael Arbel', 'Basile Terver', 'Jean Ponce']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Non-contrastive self-supervised learning methods such as SimSiam, BYOL, I-JEPA and DINO train an encoder so that representations of two augmented views predict each other, using stop-gradient or EMA teachers to avoid representational collapse. These self-distillation dynamics do not minimise a well-defined objective, so what they learn and when they collapse is poorly understood. The paper analyses a JEPA-style dynamic with an optimal ridge-regression linear predictor between views, shows that its stable equilibria span nonlinear canonical correlation (CCA) subspaces but that collapse is also stable, and proposes PEIRA, an explicit objective whose only stable equilibria are non-collapsed global minimisers.

### Method
PEIRA minimises E_PEIRA(U, V) = -Tr(P_{U,V}) + (λ/2)(||U||² + ||V||²), where P_{U,V} = Σ_{U,V}(N_{U,V} + λI)^{-1} is the closed-form optimal regularised linear regressor between the two views' features, with Σ_{U,V} = E[V U^T + U V^T] (cross-view signal) and N_{U,V} = E[U U^T + V V^T] (within-view variability). In practice (Algorithm 1, SC-PEIRA) Σ and N are tracked as EMAs of mini-batch feature statistics (EMA rate annealed from η_init to η_min), P̂ and Q̂ = (N + λI)^{-1} are computed from them and held fixed, and the encoder is updated by backpropagating an auxiliary loss L_aux (Eq. 15) that has the same gradient as E_PEIRA. A single shared encoder is used for both views.

CIFAR-10 setting (Appendix G.1, Table G.2): CIFAR-style ResNet-18 plus a 3-layer MLP projector (hidden width 2048; output 1024 for PEIRA, 2048 for VICReg, 128 for SIGReg), 1000 epochs, batch size 256, LARS with cosine decay, shared symmetric two-view augmentations (random resized crop scale [0.2, 1], colour jitter, grayscale, solarization, flip). PEIRA uses λ = 0.7, η_init = 0.8, η_min = 0.5, base LR 0.04, gradient clipping 1.0 from epoch 4. VICReg (α=1, β=1, γ=80) and SIGReg (λ=0.1) use the eb_jepa codebase defaults. Evaluation is an offline linear probe on frozen features (Appendix E of Bardes et al. 2022), top-1 accuracy on the CIFAR-10 test set, 3 seeds.

### Claim
With a ResNet-18 pretrained for 1000 epochs on CIFAR-10 under a matched augmentation and linear-probe protocol, PEIRA reaches 90.97 ± 0.10% linear-probe top-1, matching VICReg (90.92 ± 0.14%) within seed noise and about 1.4 points below SIGReg/LeJEPA (92.34 ± 0.21%).

### Claim Source
Table 1, page 8

### Metric
Linear-probe top-1 accuracy (%), higher is better; ± is one-sigma sample standard deviation over 3 seeds

### Comparison
PEIRA vs. VICReg and SIGReg (LeJEPA), each run by the authors with the same backbone, augmentations, epoch budget and probe protocol; BYOL/SimSiam/SimCLR ImageNet numbers are quoted from other papers and are not part of the claim

### Falsification Criterion
Re-running the CIFAR-10 setup (3 seeds), PEIRA's mean linear-probe accuracy falls clearly below VICReg's (e.g. by more than ~0.5 points, several seed stds), or PEIRA collapses / fails to train under the stated hyperparameters.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x422 at 0x1CBD1F20EF0>

### Image Kind
table

### Caption
Table 1: Linear-probe top-1 accuracy (%) after pretraining a ResNet-50 for 100 epochs on ImageNet-1K and a ResNet-18 for 1000 epochs on CIFAR-10. VICReg, SIGReg, and PEIRA numbers are mean ± one-sigma sample standard deviation over 3 seeds, run under a matched augmentation and linear-probe protocol. BYOL and SimSiam ImageNet-1K numbers are quoted from Table 4 of Bardes et al. [2022] (100-epoch ResNet-50 reimplementation under each method's original recipe). The SimCLR ImageNet-1K number is quoted from Table S3 of Garrido et al. [2023a] (100-epoch ResNet-50, 8192-8192-2048 projector).

### Arxiv Url
https://arxiv.org/abs/2605.17671

### Openreview Url
https://openreview.net/forum?id=NASMgUDs9w

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.17671

###  Split
train

---
