# NeurIPS 2026 Papers — Batch 76

## Paper 751
### Arxiv Id
2608.21430

### Title
Evaluating Multimodal Narrative Understanding of Popular Hollywood Films

### Authors
['David Bamman', 'Kent K Chang', 'Allison Cooper', 'Juishan Hsu', 'Reina Kushihashi', 'Madison Mar', 'Arnav Podichetty', 'Rachael G Samberg', 'Ipek N Sancak', 'Yuhan Shao']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Multimodal language models are starting to be used for computational analysis of film, but benchmarks built on Hollywood films are unstable because of copyright: clips get taken down and YouTube links rot. The authors build a collection of 61 popular (top-100 by Variety box office for their year) sound films from 1929-1963 that are likely in the US public domain, verified against copyright registration and renewal records, and write a 4-way multiple-choice benchmark about long-form narrative (temporality, plot, character, setting, perspective, representation, symbolism, object identification). The question is how well current video, vision-language and audio-visual models understand whole films.

### Method
Co-authors watched each film and wrote 779 four-option MCQs, referring to scenes by plain-language description rather than timestamps. To remove questions answerable from memory, all questions were posed to Gemini 3.1 Pro, Claude Opus 4.7 and GPT 5.5 with only the film title and year; questions were added in ascending order of how many of the three models answered them correctly until the average closed-book accuracy reached about 25%, leaving the benchmark B of 628 questions. Human experts reach 82.0% on a 133-question sample.

Several paradigms are compared on B. End-to-end: vision-language models get 256 uniformly sampled frames (no audio); the audio-visual setting gives Gemini 3 Flash the full video including the audio track. Socratic (two-stage): Gemini 3 Flash is the captioner and produces either frame captions (from a 0.5-fps frame strip, no audio) or clip captions (from shot-boundary-respecting ~60-second video chunks that include audio, shots detected with TransNetV2); the timestamped captions are concatenated into a chronological history and given, with the question, to a QA backbone (Qwen3-VL-8B, GPT-5-mini, Claude Haiku 4.5 or Gemini 3 Flash). The metric is accuracy, with the widest 95% Wald CI reported as ±3.9 pp.

### Claim
Holding the QA backbone fixed in the Socratic pipeline, replacing Gemini 3 Flash frame captions (no audio) with clip captions (with audio) raises accuracy on the 628-question benchmark from 36.8% to 48.1% for GPT-5-mini, 35.0% to 45.9% for Claude Haiku 4.5, and 46.0% to 58.9% for Gemini 3 Flash; end-to-end, Gemini 3 Flash on the full video with audio scores 61.1% vs. 39.3% with 256 frames.

### Claim Source
Table 1, page 8 (discussed in Section 5.2, 'Vision is not sufficient for film narrative understanding')

### Metric
4-way MCQ accuracy (%) on B (628 questions, chance 25%), higher is better; single run per configuration, no seeds; the paper reports only that the widest 95% Wald (binomial) confidence interval is ±3.9 pp

### Comparison
Socratic frame-based captions vs. clip-based captions with the same QA backbone (GPT-5-mini, Claude Haiku 4.5, Gemini 3 Flash); and Gemini 3 Flash end-to-end with 256 frames vs. full video with audio

### Falsification Criterion
For any of GPT-5-mini, Claude Haiku 4.5 or Gemini 3 Flash, Socratic clip-caption accuracy does not exceed frame-caption accuracy by more than ~8 pp (i.e., the 95% CIs overlap), or Gemini 3 Flash full-video accuracy is within the CI of its 256-frame accuracy.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1016 at 0x1CBE0054050>

### Image Kind
table

### Caption
Table 1: Accuracy on B. The largest 95% Wald confidence interval is ±3.9%. Bold indicates best overall; underline marks the within-subgroup leader significantly better than the runner-up (whose 95% CIs do not overlap).

### Arxiv Url
https://arxiv.org/abs/2608.21430

### Openreview Url
https://openreview.net/forum?id=Awura1yDmq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.21430

###  Split
train

---

## Paper 752
### Arxiv Id
2608.21729

### Title
Guidance For Prior Change via Density Ratio Estimation

### Authors
['Yichen Zang', 'Song Liu', 'Jiun-Yi Lin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Amortized simulation-based inference (SBI) trains a neural posterior estimator on simulations drawn from a fixed training prior p(θ). When scientists change the prior to q(θ), the trained model's posterior is wrong, and re-simulating and retraining is expensive. PriorGuide adapts a diffusion-based SBI model at test time by adding a guidance term to its score, but it approximates the prior ratio with a Gaussian mixture and the reverse transition kernel with a Gaussian, which biases the result, especially when q has little overlap with p.

### Method
The base model is a Simformer (score-based diffusion, VP-SDE) trained on 50,000 simulations from p(θ). The guided score is s_ϕ(θ_t, x, t) + ∇_θt log q(θ_t, x)/p(θ_t, x). The joint log ratio over diffused states is learned by a small network a_ψ(θ_t, x, t) (4-layer MLP, width 256, SiLU, Fourier time embedding) with a density-ratio-estimation loss (NRE: logistic classification, or KLIEP). Samples from q(θ_t, x) are never drawn; instead the q-side expectation is replaced by an importance-weighted expectation over p-samples with weight r(θ_0) = q(θ_0)/p(θ_0) (Proposition 1), so no new simulator calls are needed. Training data: the 50,000 original pairs plus 420,000 base-model posterior samples (1,000 for each of 420 observations), AdamW, batch 4,096, lr 3e-4, 10,000 iterations. At sampling time the gradient ∇_θt a_ψ is added at each of 25 reverse-SDE steps, with no Langevin correction.

Baselines under the same setting (frozen base model, no new simulations, prior change seen only through q/p): PriorGuide (50-component diagonal GMM fit to the log prior ratio, 4 Langevin corrections per step) and WSM (same MLP and data, learns an additive score correction by prior-ratio-weighted denoising score matching). Gaussian Linear 6D: x | θ ~ N(θ, 0.1 I_6). OOD regime: training prior p = N(0, -0.1·1 1ᵀ + 1.1 I_6), target prior q = N(1.1·1, 0.2·1 1ᵀ + 0.8 I_6); the ground-truth posterior is closed form. Evaluation: 10 observations drawn from the target marginal, 5,000 posterior samples per method per run, 3 runs per observation, C2ST against 5,000 ground-truth samples.

### Claim
On Gaussian Linear 6D with an out-of-distribution prior shift, DRE-based guidance (NRE) reaches C2ST 0.58 ± 0.05 against the analytic target posterior, vs. 0.69 ± 0.08 for PriorGuide and 0.67 ± 0.06 for WSM (unguided Simformer 0.70 ± 0.06); MMD is 0.02 vs. 0.06 for both baselines.

### Claim Source
Table 2 (Appendix H), page 20; summarized in Figure 2, page 8

### Metric
C2ST accuracy (lower is better, 0.5 = indistinguishable from the true posterior); mean (std) over 10 observations, each averaged over 3 runs. The std is the spread across observations, not seeds. Bold = best or not significantly worse by a one-sided paired Wilcoxon signed-rank test (p > 0.05).

### Comparison
Ours (NRE) and Ours (KLIEP) vs. PriorGuide and WSM, all with the same frozen Simformer, same data and same sampler; Simformer without adaptation as a reference

### Falsification Criterion
With the stated priors, NRE-guided C2ST on Gaussian Linear 6D OOD is not lower than both PriorGuide's and WSM's by more than about 0.05 (one across-observation std), or a paired test across observations finds no significant difference from the better baseline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1147 at 0x1CBE00540B0>

### Image Kind
table

### Caption
Table 2: Posterior inference performance (θ) under prior shift. Mean (standard dev.) over 10 simulated observations, where each observation's value is averaged over 3 independent runs. Bold indicates the best result or one not significantly worse than the best (one-sided Wilcoxon signed-rank test paired by observation, p > 0.05). Gray rows are shown for reference only and are excluded from the comparison. All evaluation metrics are computed using 5,000 posterior samples per method run: C2ST, MMD, and W2 are calculated between these 5,000 generated samples and 5,000 reference (ground-truth) posterior samples, while RMSE is computed between the 5,000 generated samples and the true parameters θ*.

### Arxiv Url
https://arxiv.org/abs/2608.21729

### Openreview Url
https://openreview.net/forum?id=P39BOfHJq6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.21729

###  Split
train

---

## Paper 753
### Arxiv Id
2608.23041

### Title
AutoSaddler: Automatic Harness Optimization with Durable Updates from Agent Execution Traces

### Authors
['Sungho Park', 'Wonjoong Kim', 'Rongyuan Tan', 'Jue Zhang', 'WOOK SHIN HAN', 'Pengfei Gao', 'Chanyoung Park', 'Qingwei Lin', 'Saravan Rajmohan', 'Dongmei Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM agents often fail on long-horizon tasks because small local errors compound over many steps. The external 'harness' around the model (system prompts, tool definitions and implementations, and runtime control logic such as hooks and the agent loop) can strongly affect reliability, but designing it by hand is slow and has to be redone for each new model or domain. Prior automatic methods either optimize only the prompt (GEPA) or let a coding agent edit the whole harness freely (Meta-Harness). This paper asks whether an offline, mini-batch optimization loop driven by diagnosis of failed execution traces can produce harness changes that generalize to unseen task groups.

### Method
AutoSaddler treats the harness as code with three parameter groups (prompt, tool, middleware). Each iteration runs the current harness on a small mini-batch of training tasks (the paper reports six training-scenario executions per iteration, and an epoch over the 75 train tasks spans 25 iterations). A Claude Agent SDK 'Diagnosis-Patch' agent then reads the mini-batch execution traces (failed and successful) and the harness source, and writes a structured patch drawn from a fixed taxonomy (prompt-rule, new-tool, tool-argument, implementation, tool-description, PreToolUse hook, infrastructure and agent-loop changes). The schedule is phased: one epoch of 'capability' (code) patches, then 'steering' (text) patches. The patch is kept as a candidate only if it improves the same mini-batch, and only then is it evaluated on the dev set. A Reflection agent records fixed/regressed/still-failing/still-passing lessons in a DAG of past harnesses (EvoDAG), and an Evolution agent proposes the next harness by selecting from or merging earlier candidates. After the budget runs out (2 epochs on GAIA2), the candidate with the best dev score is evaluated once on the test set.

On GAIA2 the base harness is the default ReAct agent in Meta's ARE environment, and Claude Opus 4.6 serves as both task agent and optimizer. The splits are by persona Universe: train is Universe 29 (75 tasks), dev is Universe 30 (65), and test is Universes 21/22/27 (107/112/81). Success is judged by Llama-3.3-70B-Instruct, following the GAIA2 protocol. GEPA (system-prompt evolution) and Meta-Harness (an unconstrained coding agent over the repository, trained on train ∪ dev with at least as many task executions) are adapted to GAIA2 by the authors. Each method runs one optimization, and the selected harness is executed three times on the test set.

### Claim
On held-out GAIA2 Universes 21, 22 and 27 (300 tasks) with Claude Opus 4.6 as the agent, the AutoSaddler-optimized harness reaches 62.0 ± 1.2 average Pass@1, versus 54.6 ± 2.5 for GEPA, 53.2 ± 2.2 for Meta-Harness and 53.0 ± 1.5 for the default agent.

### Claim Source
Table 2, page 7

### Metric
Pass@1 success rate (%) on the test universes, higher is better; ± is std over three repeated test executions of the single harness each method selected (it does not cover optimization-run variance)

### Comparison
AutoSaddler-optimized harness vs. GEPA-optimized and Meta-Harness-optimized harnesses and the unmodified default ReAct agent, all with the same Opus 4.6 task agent and splits

### Falsification Criterion
A re-run AutoSaddler optimization on Universe 29/30, evaluated on Universes 21/22/27, fails to beat the best of the default agent and GEPA by more than their combined test-run spread (e.g. its average Pass@1 is below about 58%), or the default agent re-run on the test universes scores within a few points of the AutoSaddler harness.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x394 at 0x1CBE0054260>

### Image Kind
table

### Caption
Table 2: Test-set Pass@1 results on GAIA2, reported as mean ± standard deviation over three runs. Values in parentheses indicate the number of tasks; boldface denotes the best result.

### Arxiv Url
https://arxiv.org/abs/2608.23041

### Openreview Url
https://openreview.net/forum?id=bkGK6zovnv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.23041

###  Split
train

---

## Paper 754
### Arxiv Id
2608.23341

### Title
DPIAgent: Divide, Protocol, Isolate for Agentic Reproduction Test Generation

### Authors
['Hao Liu', 'Steven Liu', 'Xin Zhang', 'Jane Luo', 'Yu Kang', 'Jie Wu', 'Fangkai Yang', 'Yangyu Huang', 'Pengfei Gao', 'Scarlett Li', 'Yan Lu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Reproduction test generation means writing, from a bug report, a test that fails on the buggy code and passes once the fix is applied. Such tests rarely exist when an issue is first filed, and they are needed to validate automated or human fixes. Current LLM agents (SWE-Agent, OpenHands, TraeAgent and others) handle this in a single loop that mixes exploring the code with writing the test. The authors argue that this mixed objective leads to goal drift: the agent starts editing tests before it understands the root cause.

### Method
DPIAgent is built on SWE-Agent and splits each run into two phases within one agent context. In Phase 1 (defect exploration), the agent has only file-viewing, bash and graph-based code-search tools over a pre-built repository graph (RPG). It must call ready_to_write_test with a six-field structured summary: bug location, root cause, expected vs. actual behavior, reproduction strategy, reference tests and test plan (Protocol). In Phase 2 (test generation), the full trajectory stays in context, the exploration tools are removed and replaced by edit and bash, and the system prompt is switched (Isolate). The claim below uses no test selection, i.e., a single run per instance with the original issue text.

Evaluation uses SWT-Bench Verified (433 Python instances from SWE-bench) with the official Docker harness. Success rate S is the fraction of instances where the generated tests include at least one fail-to-pass test and no test goes from passing to failing after the golden patch. Change coverage, coverage and TDD coverage are also reported. Every method is run with the same backbone LLM, and each result is averaged over 3 runs. The SWE-Agent baseline uses the SWT-Bench test-generation prompt.

### Claim
On SWT-Bench Verified with GPT-5-Mini as the backbone, adding DPI to SWE-Agent raises the reproduction success rate from 60.12% to 74.28% (+14.16 points) and TDD coverage from 54.29 to 62.22, without test selection.

### Claim Source
Table 1, page 5

### Metric
Success rate S (% of 433 instances with a valid fail-to-pass test suite, higher is better), averaged over 3 runs. Table 1 gives no error bars. Table 2 (page 7) gives Total F2P counts with ± std over the 3 runs: SWE-Agent 273.7±1.5, DPI 331.0±2.0.

### Comparison
DPIAgent (SWE-Agent + DPI, no test selection) vs. plain SWE-Agent, both with GPT-5-Mini on SWT-Bench Verified. The other baselines in the table (TraeAgent, Mini-SWE-Agent, OpenHands, Claude Code, Aider, Terminus-2) are also given for context.

### Falsification Criterion
With GPT-5-Mini on SWT-Bench Verified, averaged over 3 runs, SWE-Agent + DPI improves success rate over plain SWE-Agent by less than about 5 points, or not at all.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x1355 at 0x1CBE0054410>

### Image Kind
table

### Caption
Table 1: Performance results on SWT-Bench Verified. Ours applies DPI on top of SWE-Agent, without test selection. † Results reported from the public leaderboard.

### Arxiv Url
https://arxiv.org/abs/2608.23341

### Openreview Url
https://openreview.net/forum?id=jN9jXO1jQ1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.23341

###  Split
train

---

## Paper 755
### Arxiv Id
2608.23850

### Title
DDMS: Discriminative Distillation of Multi-view Foundational Features into Single-view Models

### Authors
['Jeonggi Kwak', 'Sho Kagami', 'Yuki Ono', 'Kwang Moo Yi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Self-supervised 2D foundation features such as DINOv2 are widely used as dense descriptors, but they are learned from single images. They are not trained to be consistent across viewpoints, and similar-looking but geometrically different regions can end up close in feature space. Earlier 3D-aware fine-tuning methods have two problems. Methods that render features through 3D Gaussians (Fit3D, SnD) smooth features across views and lose local discriminability. A descriptor-style method (MEF) improves matching but weakens semantic transfer. The paper asks whether the internal features of a multi-view geometry model can be distilled into a single-image encoder so that its features become more consistent across views and more distinctive, while staying close to the original DINOv2 feature space.

### Method
Teacher: DINOv2 features of each view are concatenated with block-19 features of a frozen Depth-Anything-3 Giant model run jointly on N = 4 posed views. A 1x1 conv and a 3x3 conv predict a residual added to the DINOv2 feature. The fusion module and LoRA adapters on DINOv2 are trained (DA3 stays frozen) for 20k steps on ScanNet++ training scenes (AdamW, lr 1e-4) with two losses. The first is a differentiable average-precision ranking loss (Smooth-AP style, temperature 0.01), computed on M = 2 of the 4 views: for each query pixel, candidates in the other view whose 3D point lies within 0.05 m are positives and candidates beyond 0.15 m are negatives, with 1,024 candidates per query filtered for reprojection and visibility validity. The second is a hinge anchor on cosine distance to the frozen DINOv2 feature (delta = 0.2, lambda_anchor = 0.2).

Student: a single-view DINOv2 with rank-32 LoRA and a 3x3 conv head is trained for 20k steps (AdamW, lr 1e-4, cosine schedule). It uses an L1 loss between L2-normalized student and frozen-teacher features on M = 3 views, plus the same ranking loss on the student features, applied to pairs of a reference view and each other view (lambda_disc = 0.2, thresholds 0.05/0.10 m, temperature 0.02, 15-px negative exclusion radius). At test time only the student runs, on one image. Evaluation on ScanNet SuperGlue test pairs (1,500 pairs): dense features are sampled on a 324x242 grid, every grid point with valid depth in view 1 is matched to its nearest neighbor in view 2 (no ratio test), and PCK@10px/20px is computed against ground-truth correspondences from depth and poses.

### Claim
With a DINOv2 ViT-B backbone, the DDMS student reaches PCK@10px of 66.01 and PCK@20px of 78.48 on ScanNet nearest-neighbor geometric correspondence. The strongest 3D-aware baseline built on the same backbone, MEF, reaches 39.17 / 55.06, and frozen DINOv2 reaches 21.72 / 36.11. With ViT-S the numbers are 61.35 / 74.24 for DDMS vs. 38.54 / 54.30 for MEF.

### Claim Source
Table 1, page 6 (protocol in Appendix D.1, page 23)

### Metric
PCK@10px and PCK@20px (%) of dense nearest-neighbor matches on a 324x242 grid over the ScanNet SuperGlue test pairs; higher is better; no error bars or seeds reported (single run)

### Comparison
DDMS student vs. frozen DINOv2, Fit3D, MEF, SnD and SnD (+blending), all from the same DINOv2 ViT-B (or ViT-S) initialization using released checkpoints, evaluated with the same protocol and input resolution

### Falsification Criterion
A retrained DDMS ViT-B student, evaluated with the same ScanNet protocol, scores below about 50 PCK@10px, or fails to beat the MEF checkpoint by at least 10 points when both are run through the same evaluation code.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x577 at 0x1CBE0054470>

### Image Kind
table

### Caption
Table 1: Direct feature evaluation compared with recent 3D-aware feature finetuning methods [69, 68, 50]. Benchmarks cover ScanNet [10] feature separation and geometric correspondence, Navi-Wild [24] object correspondence, SPair-71k [37] semantic keypoint matching, and DAVIS [42] mask propagation. Best and second-best results are highlighted within each backbone group. Our method achieves the best separation, outperforms existing methods by a large margin on ScanNet, and performs strongly in all cases.

### Arxiv Url
https://arxiv.org/abs/2608.23850

### Openreview Url
https://openreview.net/forum?id=yZ8biwPKlA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.23850

###  Split
train

---

## Paper 756
### Arxiv Id
2608.24571

### Title
Joint Optimization of Tool Creation and Use for Large Language Model Agents

### Authors
['Zhi Rui Tam', 'Chieh-Yen Lin', 'Yun-Nung (Vivian) Chen', 'Shao-Hua Sun', 'Hung-yi Lee']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Tool-augmented LLMs are limited to the APIs that humans have written. Tool-creation methods such as LATM, CRAFT, TroVE and KTCE prompt a frozen LLM to write reusable Python tools at inference time. The model that writes the tool is never trained, and nothing pushes it to write schemas that it, or another model, can actually call. The paper asks whether training one model with reinforcement learning to both write and use tools gives tools that generalize better than prompting or distillation.

### Method
SMITH fine-tunes Qwen3-4B-Instruct (LoRA r=64, alpha=128) with DAPO for 60 gradient steps on 13 Reasoning-Gym task families. Each batch is split evenly between build tasks and use tasks. In a build task the policy sees N=4 easy question-answer pairs and writes a Python function plus an OpenAI-compatible JSON schema. In a use task the policy sees only tool schemas from a tool pool (1 correct tool and 2 distractors) and must call the right tool to answer a question within T=5 turns. Build rewards come in two separate axes: (i) a format reward (0.5 if code and schema are consistent) plus an evaluation reward, which is the fraction of K=16 hard held-out questions answered correctly through the tool by an evaluator model that is periodically synced from the policy; (ii) an LLM-judge quality score (a Qwen3-30B-A3B judge), with -0.5 for a syntax error and the score halved when schema and code disagree. The use reward is final-answer correctness, scaled down as more turns are used. Tool induction uses easy curriculum bands and tool evaluation uses the hardest band.

Evaluation is single-shot build-then-use: one tool is built from easy examples and applied unchanged to hard test questions. A question counts as correct only if the tool is invoked and the answer matches. RG (Unseen) is the macro-average accuracy over 10 Reasoning-Gym tasks never used in RL training. All baselines use Qwen3-4B-Instruct. LATM* is the same build-then-use scaffold with the untrained model and a rewritten prompt. CRAFT, TroVE and KTCE are inference-time scaffolds. ReTool is a 4B model distilled from Qwen-32B code-execution traces. LATM (distill GPT-4.1) is the 4B model fine-tuned on GPT-4.1 tool-writing trajectories by rejection sampling.

### Claim
On the 10 held-out Reasoning-Gym tasks (RG Unseen), SMITH-trained Qwen3-4B-Instruct reaches 79.9 ± 2.2 macro accuracy, versus 58.3 for the same LATM build-then-use scaffold on the untrained 4B model, 65.8 ± 4.1 for the 4B model distilled from GPT-4.1, 63.2 ± 0.4 for ReTool (4B distilled from Qwen-32B) and 74.1 for LATM with Qwen3-30B-A3B.

### Claim Source
Table 1, page 8

### Metric
RG (Unseen) macro-average accuracy (%) over 10 held-out tasks, higher is better; ± is std over seeded re-evaluations of one trained model (not over training runs); LATM* rows have no std

### Comparison
SMITH (RL-trained 4B) vs. same-backbone LATM* (untrained 4B, same scaffold), LATM distilled from GPT-4.1 (4B), ReTool distilled from Qwen-32B (4B), and LATM* with Qwen3-30B-A3B; CRAFT/TroVE/KTCE also in the table

### Falsification Criterion
A retrained SMITH 4B model scores within ~5 points of the GPT-4.1-distilled 4B LATM model (65.8) on RG (Unseen), or does not exceed the same-scaffold untrained 4B LATM* (58.3) by at least ~10 points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1380x683 at 0x1CBE0054620>

### Image Kind
table

### Caption
Table 1 | Reasoning-Gym results (Qwen3-4B-Instruct); CRAFT, TroVE, KTCE, ReTool, LATM-distill, and SMITH report mean±std over seeded re-evaluations. SMITH leads held-out generalization (RG Unseen 79.9) over distilled models (ReTool 63.2, LATM-distill 65.8) and every scaffolding baseline, using 32× fewer output tokens than standard CoT. Fixing baseline grading bugs raises TroVE's RG (Unseen) from 40.6 to 55.9 and KTCE's from 48.7 to 65.1. RG (Seen/Unseen): macro-average over training/held-out tasks. *LATM prompt rewritten for schema clarity. I/O: input / output tokens.

### Arxiv Url
https://arxiv.org/abs/2608.24571

### Openreview Url
https://openreview.net/forum?id=9Ej8F8NhBq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.24571

###  Split
train

---

## Paper 757
### Arxiv Id
2608.26067

### Title
StreamPI: Streaming Multimodal Temporal Modeling for Vision-Language-Action Models

### Authors
['Zhe Liu', 'Jinghua Hou', 'Yuxiang Lu', 'Zhenya YANG', 'Xianzhe Fan', 'Junwei Luo', 'Junyi Li', 'Ruihua Han', 'Zhi Hou', 'Hengshuang Zhao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Strong vision-language-action (VLA) robot policies such as π0.5 predict each action chunk from a single observation, with no access to earlier frames. This rules out tasks that need memory (e.g., tracking which cup hides an object) and gives up the depth and motion cues that come from seeing several frames. Earlier multi-frame VLAs feed a window of frames at every step, which raises latency, or add a video encoder whose new parameters can disturb the pretrained representations.

### Method
StreamPI fine-tunes π0.5 without adding any parameters. Each time step's multi-view images and the language instruction form one 'atomic temporal unit' (the instruction is repeated for every frame). Inside a unit, attention is bidirectional. Across units, a block-wise causal mask applies, and position embeddings are extended to cover the longer sequence. At inference, earlier units are kept in a KV cache, so only the new frame has to be encoded. T streaming frames are used (T = 3 or 5). In training, the interval between frames is drawn uniformly from [3, 7] (random-interval training), and temporal masking hides the earliest k frames, with k random.

The π0.5 recipe (optimizer, learning-rate schedule) is unchanged and all weights are fully fine-tuned. Simulation evaluation uses a fixed interval δ = 5. On CALVIN, the authors compare StreamPI (T = 5) with a single-frame π0.5 baseline and with MemoryVLA, using the standard 5-task chained evaluation. The metrics are the success rate at each chain position and the average number of tasks completed in a row (avg. sequence length, 0-5).

### Claim
On the CALVIN long-horizon benchmark, StreamPI (π0.5 with 5 streaming frames) reaches an average sequence length of 4.547, compared with 4.313 for single-frame π0.5. The gap grows along the chain: success on the 5th consecutive task is 85.0% vs. 79.5%, while on the 1st task it is 96.9% vs. 94.2%.

### Claim Source
Table 2, page 9

### Metric
Average completed sequence length out of 5 chained tasks (higher is better) and success rate (%) at each chain position. No error bars, seeds or number of evaluation chains are reported.

### Comparison
StreamPI (T = 5) vs. single-frame π0.5 (and MemoryVLA) on CALVIN; the paper does not state which CALVIN split was used

### Falsification Criterion
Fine-tuning π0.5 with StreamPI's block-causal multi-frame mask (T = 5, random interval in [3, 7]) and fine-tuning a single-frame π0.5 baseline under the same recipe gives an average sequence length gap that is well below about 0.23 (e.g., under 0.1), or that is within seed-to-seed variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x211 at 0x1CBE00547A0>

### Image Kind
table

### Caption
Table 2: Performance comparison on CALVIN [29]. Success rates (%) at each sequence position and average sequence length are reported.

### Arxiv Url
https://arxiv.org/abs/2608.26067

### Openreview Url
https://openreview.net/forum?id=EsxSwziuTY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.26067

###  Split
train

---

## Paper 758
### Arxiv Id
2608.26112

### Title
TreeGraft: Adaptive Multi-Drafter Grafting for Tree-Based Speculative Decoding

### Authors
['Jiaming Fan', 'Daming Cao', 'Canchen Huang', 'Jiale Fu', 'Jin Zhang', 'Junjie Gao', 'Kai Yang', 'Xiangzhong Luo', 'Xu Yang']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Speculative decoding speeds up LLM inference: a cheap drafter proposes tokens and the target model verifies them in parallel. Tree-based variants such as EAGLE-2 propose a tree of candidate continuations, so more tokens are accepted per verification. Existing tree methods use one drafter for every drafting step, which forces a trade-off. A tiny drafter is fast but builds poor trees, and a larger drafter builds better trees but adds latency at every step. The paper asks whether two drafters of different cost can share a single draft tree, with the expensive drafter used only at steps where it pays off.

### Method
TreeGraft builds one shared draft tree over D=5 drafting steps (frontier width W=10, m=10 children per node, verification budget 63 nodes, temperature 0). Each step is handled either by a training-free n-gram 'small' drafter or by a pretrained 'middle' LLM from the target's family. At small-drafter steps, the standard EAGLE-2 rule applies: only the nodes generated at the previous step are scored and expanded. At middle-drafter steps, the candidate pool is every tree node the middle drafter has not yet visited, so it can rescore earlier nodes and reopen under-ranked paths. New children are attached without overwriting existing branches (non-destructive grafting). The final tree is pruned by cumulative path score to the budget and verified by the target with the usual lossless rule.

A lightweight learned scheduler decides at each step whether to call the middle drafter. It is an MLP distilled from an offline value system fitted on call/skip trajectories from 6 target-middle pairs and 5 benchmarks. Baselines are All Small (n-gram drafter at every step) and All Mid (middle drafter at every step), with identical tree budget and verification. The metric is wall-clock speedup over plain autoregressive decoding with the target, measured on 2x A100 at batch size 1 with 80 sampled examples per benchmark and max_new_tokens=256.

### Claim
With target Qwen3-32B and middle drafter Qwen3-0.6B, TreeGraft averages a 1.47x speedup over autoregressive decoding across 6 benchmarks (Alpaca, GSM8K, HumanEval, NQ, CNN/DM, MT-Bench). The All Small baseline averages 1.21x and All Mid 1.19x, and TreeGraft beats the better of the two on every one of the 6 benchmarks.

### Claim Source
Table 1, page 8 (full per-benchmark values in Table 11, page 29; repeat-run stability in Table 10, page 28)

### Metric
wall-clock speedup over target-only autoregressive decoding (higher is better); single timing run, no ±; a repeat run of this pair gave 1.473x vs. 1.470x (Table 10)

### Comparison
TreeGraft (learned scheduler, n-gram small + Qwen3-0.6B middle) vs. All Small (n-gram only) and All Mid (Qwen3-0.6B only) dynamic-tree speculative decoding, same tree budget, decoding parameters, hardware and evaluation samples

### Falsification Criterion
On Qwen3-32B/Qwen3-0.6B with the paper's settings, TreeGraft's 6-benchmark average speedup is not clearly above max(All Small, All Mid), for example less than 10% above it (the paper reports 21.5%), or TreeGraft fails to beat the better endpoint on most benchmarks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x716 at 0x1CBE0054800>

### Image Kind
table

### Caption
Table 1: Online evaluation results. Values are speedups over autoregressive target decoding. TG denotes TreeGraft; S and M denote All Small and All Mid. The five-task average is the arithmetic mean over Alpaca, GSM8K, HumanEval, NQ, and CNN/DM; the overall average includes MT-Bench. Blue rows denote held-out target–middle pairs, green columns denote the held-out MT-Bench task, and orange cells denote their intersection. For LLaMA pairs, 70B, 8B, 3B, and 1B refer to LLaMA 3.3-70B, LLaMA 3.1-8B, LLaMA 3.2-3B, and LLaMA 3.2-1B, respectively. The full speedups are in Table 11.

### Arxiv Url
https://arxiv.org/abs/2608.26112

### Openreview Url
https://openreview.net/forum?id=dRhBDs50Cm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.26112

###  Split
train

---

## Paper 759
### Arxiv Id
2608.26382

### Title
VIPER: An Expert-Curated Benchmark for Vision-Language Models in Veterinary Pathology

### Authors
['Luca Weishaupt', 'Simone de Brot', 'Javier Asin', 'Llorenç Grau-Roma', 'Nic G Reitsam', 'Andrew H Song', 'Dongmin Bang', 'Stefan T Kaluziak', 'Long P Le', 'Jakob N Kather', 'Faisal Mahmood', 'Guillaume Jaume']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Pathology vision-language models (VLMs) are evaluated almost entirely on human, mostly oncology, data, often from educational or web-derived question sets that models may answer from text cues alone. Toxicologic pathology, where pathologists examine rat tissue in preclinical drug-safety studies, has no vision-language benchmark. VIPER is a benchmark of 1,251 questions on 419 H&E rat histology ROIs from seven organ systems, authored and validated by board-certified veterinary pathologists, and built so that questions should not be answerable without looking at the image.

### Method
Each question is tied to one 1,024×1,024 ROI cropped from TG-GATEs or MMO whole-slide images. A veterinary pathologist wrote one seed question per ROI; GPT-5.2 turned it into an MCQ (5 options), a KPrim item (4 true/false statements) and a free-text question. MCQ and KPrim candidates were adversarially filtered: GPT-5.2 answered them without the image (temperature 0, 3 trials, shuffled options), and any MCQ answered correctly in any trial or KPrim scoring ≥3/4 in the worst trial was regenerated or dropped. Final set: 419 MCQ, 414 KPrim, 418 free-text.

Scoring: MCQ by exact match, averaged over 5 cyclic-shift orderings of the options (chance 20%); KPrim by the ETH half-point rule (4/4 → 1, 3/4 → 0.5, else 0; chance 18.75%); free text by a GPT-5.4 judge using 0.7·diagnostic accuracy + 0.3·completeness with a per-question rubric. All models are run once at temperature 0, with no tools or retrieval. For the image ablation (Appendix Table 11), each lead model (ToxScribe-Qwen, PathChat+, GPT-5.4) is re-run on the same questions with the correct image ('Normal'), a solid black image, a random other benchmark image (MCQ only), or no image.

### Claim
On VIPER, GPT-5.4 scores 58.5 on MCQ and 54.3 on KPrim with the correct image, but only 30.5 and 25.1 when the image is removed (drops of 27.9 and 29.2 points; free text 55.1 → 25.6), and 34.2/31.0 with a black image; the overall no-image drop is 29.0 points (P < 0.001, paired bootstrap).

### Claim Source
Appendix Table 11, page 25 (overall drop and P-value in Section 5.2, page 8)

### Metric
Per-format score in % (MCQ accuracy averaged over 5 option rotations; KPrim ETH half-point score; free text LLM-judge score), higher is better. Table 11 has no error bars; the text reports P < 0.001 (paired item-level bootstrap) for the overall no-image drop. Table 1 gives 95% bootstrap CIs of about ±4 points per format for the image condition.

### Comparison
Same model (GPT-5.4), same questions, with the correct image vs. no image (and vs. a black image / random other image).

### Falsification Criterion
Running GPT-5.4 (or the same model snapshot) on the released VIPER MCQ and KPrim questions, the no-image score is within about 10 points of the with-image score on either format, or the no-image MCQ score is well above chance (e.g. >45%) while with-image stays near 58%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x511 at 0x1CBE0054980>

### Image Kind
table

### Caption
Appendix Table 11: Image ablation across lead models on VIPER. “Normal” is the question’s correct image; “Black” a solid black image; “Random” a randomly-chosen other benchmark image; “No image” drops the image entirely. Right-most column is the Normal − No-image gap. The Random condition is reported on MCQ only; the KPrim and free-text random-image conditions used an earlier protocol and are omitted for comparability.

### Arxiv Url
https://arxiv.org/abs/2608.26382

### Openreview Url
https://openreview.net/forum?id=7986DZ9rPe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.26382

###  Split
train

---

## Paper 760
### Arxiv Id
2608.29057

### Title
Sparse Koopman Autoencoders Identify Local Dynamical Regimes in Multibasin Systems

### Authors
['Aidan Li', 'Uday Kiran Reddy Tadipatri', 'Mahan Fathi', 'Sarath Chandar', 'Ross Goroshin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Koopman autoencoders (KAEs) learn an encoder into a latent space where one linear matrix K advances the dynamics, plus a decoder back to the state. Systems with several basins of attraction generally cannot be linearized by a single continuous finite-dimensional global embedding, so a plain KAE has to compromise between incompatible local linearizations. This paper proposes that a sparse latent code, in which the set of active coordinates (the support) selects which columns of K and the decoder are used, lets one model represent several local linear regimes without basin labels.

### Method
Each model has an encoder, a linear decoder with unit-norm columns, and a dense latent transition K, trained jointly on windows of L = 8 steps with prediction, reconstruction and latent-linearity losses (plus an l1 penalty λsp = 3e-3 on the code for sparse models). Sparse encoders are LISTA (MLP pre-code followed by Q = 2 learned shrinkage steps, 256 sign-split coordinates) or a Sparse MLP (ReLU hidden layers and ReLU on the output code, with l1). The matched dense control in Table 6 is an MLP with ReLU hidden layers and a linear (dense) output code and no l1. Dense MLP and the two intermediate MLP encoders share initial weights, training windows and validation/test starts. Training uses AdamW for 200,000 steps, 2,048 fixed windows per system and seed, with 15 seeds (0-14) per system.

Forecasts use periodic re-encoding: roll K forward m steps, decode, re-encode the predicted state, and repeat, with m chosen per trained model from {10, 25, 50, 100} by validation MSE at H = 500. The benchmark has 15 procedurally generated 2D multibasin systems (potential wells around known attractors plus transition dynamics). Test MSE is measured on 100 uniform initial conditions per system and seed at horizons H = 100, 500, 1000. The score is the interquartile mean over seeds within each system, then the arithmetic mean over systems.

### Claim
On the 15-system 2D multibasin benchmark at horizon H = 1000, sparse-code KAEs have mean forecast MSE 0.106 (LISTA) and 0.0897 (Sparse MLP) versus 0.229 for a matched dense-code KAE with ReLU hidden layers, with significantly lower MSE in 13 and 14 of 15 systems respectively and significantly higher in none.

### Claim Source
Table 6, page 19 (Appendix D.2); headline version in Table 1, page 7

### Metric
Re-encoded forecast MSE on held-out starts, lower is better; mean over systems of per-system interquartile means over 15 seeds. No ± in the table; significance from one-sided paired Wilcoxon signed-rank tests with Holm correction per system. The text gives a paired seed-bootstrap 95% CI for the l1-free Sparse MLP vs ReLU-hidden Dense MLP ratio at H = 1000 of 1.97 [1.36, 2.85].

### Comparison
LISTA and Sparse MLP (sparse codes) vs. Dense MLP with ReLU hidden layers (dense code, same hidden-layer sparsity), all with dense K and the same training setup; also the l1-free Sparse MLP (ReLU on the code only) as the one-component step

### Falsification Criterion
Retraining on the multibasin systems with 15 seeds, the ReLU-hidden dense-code KAE reaches H = 1000 MSE within about 1.3x of LISTA/Sparse MLP, or the sparse models are not significantly better in a majority of the 15 systems.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x688 at 0x1CBE00549B0>

### Image Kind
table

### Caption
Table 6: Sparsity mechanisms of the encoder on the multibasin benchmark (15 systems, 15 paired seeds; tests of Appendix C). MSE: means over systems of per-system seed IQMs; **: significantly lower than Dense MLP in all 15 systems; §[1/15]: significantly lower than Sparse MLP with λsp = 0 in 1 system at every horizon. Sparsity rows, as means over systems on 64 held-out trajectories per run: exactly zero encoded coordinates; coordinates with |zi| ≤ 10^-3 in the direct K^h rollout over 8 steps; and exactly zero activations in each hidden layer of the encoder MLP (for LISTA, its pre-code MLP).

### Arxiv Url
https://arxiv.org/abs/2608.29057

### Openreview Url
https://openreview.net/forum?id=oenYjKFj4D

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.29057

###  Split
train

---
