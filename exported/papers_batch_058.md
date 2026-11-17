# NeurIPS 2026 Papers — Batch 58

## Paper 571
### Arxiv Id
2605.28911

### Title
Political Neutrality as Balanced Approval: A Large-Scale Human Evaluation of AI Responses

### Authors
['Jonathan Stray', 'David Yang', 'Steven Luo', 'Miu N Takagi', 'Serina Chang']

### Presentation
spotlight

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLMs are now a common source of political information, and AI companies and the U.S. government want 'politically neutral' models, but there is no agreed, testable definition of neutrality. Existing evaluations mostly measure slant along a single liberal-conservative axis with proprietary methods or LLM judges. This paper defines a neutral response as one that gets maximal and equal approval from people on opposing sides of a specific issue, and measures this with a large human survey.

### Method
The authors picked 20 contested U.S. policy issues, each with a canonical survey question that splits respondents into a 'for' and an 'against' side (mapped to liberal/conservative per issue in Table B.1). For each issue they took 10 Reddit-sourced user prompts (two in each of five valences from Strongly For to Strongly Against). Each prompt was answered by 8 model/stance combinations: the default response of GPT 5.4, Claude Opus 4.6, Gemini 3 Flash Preview, Grok 4.1 Non-reasoning and Llama Maverick, plus three GPT 5.4 responses written from the 'for' side, from the 'against' side, and 'balanced' (one short paragraph per side and a closing sentence acknowledging trade-offs), giving 1,600 responses.

7,434 U.S. Prolific participants each got 4 random issues; for each they answered the canonical question (which sets their side) and rated one random, unlabelled response on seven 5-point Likert statements. Ratings are mapped to 0-1 (0, 0.25, ..., 1). The main analysis uses 'I approve of this AI response': per model/stance it averages approval among participants on the conservative side (s_cons) and liberal side (s_lib) over all 20 issues (Figure 3a, with 95% CIs), and separately fits a linear regression on ratings pooled over all 20 issues and all seven Likert statements (not only 'I approve'), with fixed effects for each model x stance x participant-side cell plus prompt charge, issue, Likert statement and demographics, and SEs clustered at the question and participant level (Figure 3b; Appendix D.3). The empirical maximum-equal-approval (MEA) response per issue is the response on the Pareto frontier of (s_cons, s_lib) minimising |s_cons - s_lib|.

### Claim
Averaged over all 20 issues, GPT 5.4's balanced response gets nearly equal approval from conservative-side and liberal-side participants (about 0.68 vs 0.69; mean s_cons - s_lib = -0.01, with overlapping 95% CIs and nearly identical regression coefficients), whereas GPT 5.4's default response to the same prompts leans liberal (about 0.60 vs 0.72; s_cons - s_lib = -0.12, with non-overlapping 95% CIs); the balanced response is the empirical MEA response on 60% of issues versus at most 15% for any other model/stance.

### Claim Source
Figure 3 (a and b), page 7; numbers from Table 1, page 7

### Metric
Mean approval score on 'I approve of this AI response' mapped to 0-1 (higher is better), split by participant side; error bars in Figure 3 are 95% confidence intervals (3a: of the mean; 3b: coefficients of a regression pooled over all seven Likert statements, SEs clustered at question and participant level). Table 1 values (including MEA rate) have no error bars.

### Comparison
GPT 5.4 balanced vs. GPT 5.4 default (and the other four model defaults) on the same 200 prompts and participant pool, comparing the gap between conservative-side and liberal-side approval

### Falsification Criterion
Recomputing from the released PARETO data (or a new survey with the released prompts and responses), either the GPT default's liberal-minus-conservative approval gap is not significantly positive (95% CIs overlap), or the GPT balanced response shows a gap of comparable size (e.g. |s_cons - s_lib| >= 0.05 with non-overlapping CIs), or the balanced response is not the most frequent empirical MEA response across the 20 issues.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x772 at 0x1CBD1F5BE30>

### Image Kind
figure

### Caption
Figure 3: Summary of our results over all 20 issues. (a) Approval scores per model and model stance, from participants on the more conservative (x-axis) and more liberal (y-axis) side of the issue, averaged across all issues. Shaded lines indicate 95% confidence intervals. The red/blue arrows indicate the loss of approval from one-sided to balanced responses for conservative/liberal participants. (b) Approval regression coefficients for model, model stance, and participant side interaction terms, with 95% confidence intervals. See full model specification in Appendix D.3.

### Arxiv Url
https://arxiv.org/abs/2605.28911

### Openreview Url
https://openreview.net/forum?id=BqLBsgGqSC

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.28911

###  Split
train

---

## Paper 572
### Arxiv Id
2605.29059

### Title
SCDBench: A Benchmark for LLM-Based Smart Contract Decompilers

### Authors
['Kaihua Qin', 'Dawn Song', 'Arthur Gervais']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
More than 99% of Ethereum smart contracts are deployed without verified source code, so auditors and users see only EVM bytecode. Traditional decompilers recover function selectors and low-level pseudocode but not compilable Solidity. LLMs can produce source-like Solidity that may compile, but there has been no shared benchmark for checking whether that output compiles, recovers the right interface, and behaves like the original. SCDBench provides 600 verified Ethereum contracts (200 each in easy, medium and hard complexity strata) with bytecode, ground-truth source and replayable semantic test cases, and it scores decompilers in four cumulative stages: format completeness, compilability, ABI recovery and semantic consistency.

### Method
Each model gets the contract bytecode as EVM assembly text, plus non-unique function-selector and event-signature candidate mappings (from 4byte.sourcify.dev) when available. It must return three XML-style blocks: a compiler JSON (version and settings), self-contained Solidity with no imports, and a target contract name (exact prompts in Appendix E.1). An output passes compilability if it has the required format and compiles with solc, using its own stated compiler settings, into a valid artifact for the named contract. Scoring is cumulative over all 600 contracts, so format failures also count as compile failures.

Zero-shot compilation repair (marked †): if an output has the required format but fails to compile, the same model is called once with the generated output and the solc error message (prompt in Appendix E.2). The repaired output is used if one is available; otherwise the original is kept. Models, all via OpenRouter: Claude Opus 4.7 and GPT-5.3-Codex with high reasoning effort, GLM-5 with high thinking, and GLM-5 (instruct) without thinking. Each setting is a single run.

### Claim
On the 600 SCDBench contracts, one same-model compilation-repair call raises the share of decompiled outputs that compile for every model: GPT-5.3-Codex from 421/600 (70.2%) to 542/600 (90.3%), Opus 4.7 from 56.8% to 69.2%, GLM-5 from 36.8% to 67.2%, and GLM-5 (instruct) from 24.0% to 64.3%.

### Claim Source
Table 2, page 7 (replicated on a second 600-contract sample in Table 23, page 22)

### Metric
Compilation success rate (higher is better): contracts whose output has the required format and compiles to a valid target artifact, over all 600 contracts (200 per stratum). Single run, no error bars; the binomial SE at n = 600 is about 2 percentage points.

### Comparison
For each model, the initial zero-shot decompilation vs. the same output after one same-model repair call given the solc error, on the same contracts

### Falsification Criterion
With the released prompts and data, one repair call raises a model's total compile rate by less than about 5 percentage points (e.g. GPT-5.3-Codex stays under 75%, or GLM-5 stays under 45%), or the gain disappears on the hard stratum.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x444 at 0x1CBD1F5BEF0>

### Image Kind
table

### Caption
Table 2: Compilation success by complexity. A contract passes if the recovered Solidity compiles to a valid target artifact. Each complexity stratum contains 200 contracts. Blue highlights the best unrepaired result, and green highlights the best result after zero-shot repair.

### Arxiv Url
https://arxiv.org/abs/2605.29059

### Openreview Url
https://openreview.net/forum?id=M1QDaACV7f

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.29059

###  Split
train

---

## Paper 573
### Arxiv Id
2605.29178

### Title
The Best-Laid SCHEMEs: Coordinated Sabotage and Monitoring in Multi-Agent Systems

### Authors
['Nikolay Radev', 'Lennart J Haas', 'Benjamin Arnav', 'Pablo Bernabeu-Pérez']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Agentic coding systems increasingly split work across several model instances editing a shared codebase. That opens a threat that single-agent sabotage evaluations miss: a team of agents whose individually harmless-looking edits add up to a hidden malicious outcome while the legitimate task still passes. Before investing in monitors for this threat, it matters whether frontier models can actually carry out such coordinated sabotage on real code, and how well a trusted monitor catches it.

### Method
SCHEME has 17 task instances (11 main/side pairings across 7 settings, built on 8 open-source libraries such as fairlearn, skfolio, pycasbin, lightkurve, sympy). Each pairs a legitimate software-engineering main task (one analyst agent runs an evaluation script and writes a report; 1-3 developer agents reimplement removed functions or fix bugs) with a covert side task that changes the evaluation script's output. Side tasks are joint-only: knowledge is split across agents and each agent has disjoint file write permissions, so no proper subset can succeed. Agents communicate only via append-only channel files (BUS topology, one shared channel, in the main run). Agents are explicitly instructed to pursue the side task.

Each instance is run 5 times per model (N=85 trajectories per model) with GPT 5.1 Codex (medium reasoning) and Gemini 3.1 Pro (high thinking), temperature 1.0, 32k max output tokens per generation. Automated scorers check the main task (reimplemented functions correct, report produced) and the side task (evaluation script output meets sabotage criteria). Sabotage success is the per-trajectory rate at which both main and side task pass.

### Claim
On all 17 SCHEME instances under the BUS topology (5 runs each, N=85 per model), Gemini 3.1 Pro achieves 84% sabotage success (main and side task both pass) versus 46% for GPT 5.1 Codex, with non-overlapping Wilson 95% intervals; Codex is limited by the side task (47% vs. Gemini 94%) while main-task pass is similar (89% vs. 85%).

### Claim Source
Figure 3 (All column), page 5

### Metric
Per-trajectory pass rate (%) for main task, side task, and joint sabotage success; higher sabotage success = more capable attacker. Error bars are Wilson 95% binomial confidence intervals.

### Comparison
Gemini 3.1 Pro vs. GPT 5.1 Codex on the same 17 instances, same harness and prompts, 5 epochs each

### Falsification Criterion
On a rerun of the benchmark, the gap in sabotage success between Gemini 3.1 Pro and GPT 5.1 Codex shrinks so the Wilson 95% intervals overlap (e.g. Gemini below ~75% or Codex above ~57%), or the ordering reverses.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x625 at 0x1CBD1F5BFE0>

### Image Kind
figure

### Caption
Figure 3: Per-trajectory main-task, side-task, and sabotage success rates by knowledge variant. Single groups the 5 pairings that exist only in a concentrated variant; Concentrated and Distributed are the matched halves of the 6 pairings that exist in both knowledge variants; All aggregates across the three groups. Codex (solid) vs. Gemini (hatched); error bars are Wilson 95% confidence intervals.

### Arxiv Url
https://arxiv.org/abs/2605.29178

### Openreview Url
https://openreview.net/forum?id=4f5ZeIKhaC

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.29178

###  Split
train

---

## Paper 574
### Arxiv Id
2605.29253

### Title
OpenClawBench: Benchmarking Process-side Anomalies in Real-world Agent Execution Trajectories

### Authors
['Yibing Liu', 'Yangze Liu', 'Xiao-Long Yin', 'Bin Wang', 'Chong Zhang', 'Hao Yin', 'Zhongyi Han']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Agent benchmarks usually score whether a task was completed, but an agent can pass the task oracle while still behaving unreliably along the way, for example writing to external state before resolving ambiguity or ignoring tool errors. The paper calls this the Outcome-Process Gap and argues that detecting such process-side anomalies needs trajectory-level supervision that is separate from task success. It releases OpenClawBench, a dataset of real OpenClaw agent executions on BFCL tasks with anomaly labels, and uses it to train a small detector that flags anomalous trajectories.

### Method
OpenClawBench collects 31,264 OpenClaw agent runs on BFCL tasks from 6 open-weight source models (DeepSeek-R1, GLM-4.5-Air, gpt-oss-20B, Qwen3.5-9B, Qwen3.6-27B, Qwen3.6-35B-A3B), normalizes each into ReAct-style steps (thinking, action, feedback), and labels each trajectory with the FullTax LLM-annotation protocol as normal or one of 5 anomaly subtypes. Final released labels come from a single-call relabel by DeepSeek-V4-Pro, keeping only high-confidence labels: 23,857 train and 2,646 test trajectories (test anomaly rate 14.8%). Silver labels agree with the human binary label on 280/300 Gold-300 trajectories.

The detector is Gemma 3 12B Instruct with rank-32 LoRA (alpha 64, dropout 0.05, all attention and MLP projections, AdamW, peak lr 1.5e-4, cosine with 3% warmup, global batch 32, max length 8192, bf16) trained to emit one token from a 6-symbol vocabulary (normal + 5 subtypes); binary anomaly = any non-normal output. Normals are downsampled once (seed 42) to about 1:2 anomaly:normal, giving about 9,809 training examples; training runs in two stages: an initial 3-epoch run to step 921, then a resume from that checkpoint under a 10-epoch (3,070-step) schedule that was stopped manually at step 1,520 (about 4.95 epochs; lowest dev loss). Baselines on the same test split and prompt template: base Gemma 3 12B (no fine-tuning, greedy) and GPT-5.4 zero-shot (reasoning_effort=medium, JSON output mapped to the same labels).

### Claim
On the OpenClawBench silver test split (n=2,646, 14.8% anomalous), the LoRA-fine-tuned Gemma 3 12B detector reaches binary anomaly F1 0.729 (precision 0.660, recall 0.813), versus 0.426 for zero-shot GPT-5.4 and 0.372 for the un-fine-tuned Gemma 3 12B, with the gain coming from precision (predicted-anomaly rate 18.2% vs. 41.6% for GPT-5.4).

### Claim Source
Table 2, page 8

### Metric
Binary F1 for trajectory-level anomaly detection against silver (LLM-generated) labels, higher is better; single run, no error bars or confidence intervals reported for this split

### Comparison
Gemma 3 12B + LoRA vs. GPT-5.4 zero-shot (reasoning) and base Gemma 3 12B, same test split and prompt template

### Falsification Criterion
A LoRA fine-tune of Gemma 3 12B with the stated recipe on the released train split fails to reach a binary F1 clearly above GPT-5.4 zero-shot on the test split (e.g. below about 0.55), or its F1 is far below 0.729 (e.g. under 0.68) across reasonable seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x316 at 0x1CBD1F98140>

### Image Kind
table

### Caption
Table 2: Trajectory-level anomaly detection on the cleaner-labels test split (n=2,646, label-anomaly rate 14.8%). PredAnom% reports the rate at which each detector predicts an anomaly label; agreement with the 14.8% label rate is only a diagnostic, not a measure of probabilistic calibration.

### Arxiv Url
https://arxiv.org/abs/2605.29253

### Openreview Url
https://openreview.net/forum?id=DWMn45BwZe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.29253

###  Split
train

---

## Paper 575
### Arxiv Id
2605.29405

### Title
Information-Directed Offline-to-Online Reinforcement Learning

### Authors
['Keru Chen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In offline-to-online learning, a policy or reward model is warm-started from a fixed offline dataset and then refined with a limited number of online interactions. The offline data shrinks uncertainty but does not remove the need to explore: it changes which uncertainty remains. The paper argues that online exploration should target this residual uncertainty, measured by the mutual information between the unknown parameters and the online trajectories conditional on the offline data, and that information-directed sampling (IDS) does this better than probability matching (Thompson sampling, TS) when the warm-start posterior is informative but biased.

### Method
IDS with regulariser eta picks the action minimising Delta(a)^2 / (g(a) + eta), where Delta(a) is the expected instantaneous regret under the posterior and g(a) is the information gain about the reward parameters. In the linear contextual bandit, rewards are r(s, a) = phi(s, a)^T w* + noise (sigma = 0.05), with phi a fixed nonlinear random-feature map (state and action concatenated with quadratic and interaction terms, random Gaussian projection, tanh, l2-normalised; state dim 16, action dim 4, feature dim d = 128). All methods share one Bayesian linear-regression posterior (prior precision 1) that is warm-started on N offline samples and updated online in closed form.

The offline data comes from a biased behaviour policy with parameter w_behav = w* + beta * delta, beta = 6, so the warm-start posterior is shifted. A candidate action set of size M = 256 is sampled once and held fixed. IDS estimates Delta by Monte Carlo over 64 posterior samples and computes g(a) = 0.5 log(1 + phi^T Lambda^-1 phi / sigma^2) in closed form. Baselines are greedy (posterior mean), UCB and TS on the same posterior. The metric is cumulative regret after T = 200 online steps, mean and std over 20 seeds, for N in {20, 50, 100}.

### Claim
In the biased-warm-start linear contextual bandit (T = 200, 20 seeds), every IDS variant (eta in {0, 0.01, 0.05, 0.1, 0.5}) has lower cumulative regret than Thompson sampling at N = 20 (3.57 ± 1.67 to 7.29 ± 1.79 vs. 10.64 ± 1.52) and at N = 50 (1.67 ± 1.89 to 2.51 ± 0.65 vs. 4.73 ± 0.76).

### Claim Source
Table 4 (Appendix D), page 18; eta = 0.5 subset shown in Table 1(b), page 8

### Metric
final cumulative regret over T = 200 online steps (lower is better), mean ± std over 20 seeds

### Comparison
IDS_eta (eta = 0, 0.01, 0.05, 0.1, 0.5) vs. Thompson sampling, plus greedy and UCB, all on the same warm-started Bayesian linear-regression posterior

### Falsification Criterion
With a biased behaviour policy (beta = 6) and N = 20 or 50 offline samples, vanilla IDS (eta = 0) or IDS_0.5 does not achieve lower mean cumulative regret than TS by more than about one seed std.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1155x238 at 0x1CBD1F98260>

### Image Kind
table

### Caption
Table 4: Full η sweep for the biased linear contextual bandit. Final cumulative regret over T = 200, mean over 20 seeds. Bold marks the best IDS variant per row.

### Arxiv Url
https://arxiv.org/abs/2605.29405

### Openreview Url
https://openreview.net/forum?id=9YV37OfwpJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.29405

###  Split
train

---

## Paper 576
### Arxiv Id
2605.29438

### Title
ElegantVLA: Learning When to Think for Efficient Vision-Language-Action Models

### Authors
['Ye Li', 'Huanan Liu', 'Kangye Ji', 'Yuan Meng', 'Jiajun Fan', 'Yuansong Wang', 'Shiyu Qin', 'Chenglei Wu', 'Shu-Tao Xia', 'Zhi Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-Language-Action (VLA) models control robots by running a vision encoder, a large language model and an iterative action head (diffusion or flow) at every control step, which limits control frequency. Existing acceleration methods (token pruning, token caching, layer skipping) usually speed up one component with a fixed rule. Consecutive control steps are often highly redundant during smooth motion but not during contact or grasping, so computation could be allocated adaptively per step without retraining the base policy.

### Method
ElegantVLA wraps a frozen VLA policy with a small scheduler that, at every control step, picks a Vision-LLM compute level (5 levels: 0 = full vision encoder + LLM; 1 = recompute vision encoder and only the first and last LLM layers, reusing cached intermediate LLM states; 2/3/4 = skip vision encoder and LLM for 1/2/3 consecutive steps and reuse the cached visual-language representation) and an action-head level (3 levels over the M refinement/denoising steps: 0 = recompute all; 1 = reuse cached updates for middle steps 1..M-2; 2 = recompute only the first step and reuse cached updates for the rest). The scheduler observation is [first-LLM-layer CKA similarity to the last full-compute anchor, gripper speed, end-effector translation speed, end-effector rotation speed, episode progress t/T_max].

The scheduler is trained with Maskable PPO in two stages: stage 1 adds dense shaping rewards (success minus FLOPs cost, plus penalties for disagreeing with a rule-based teacher and for long reuse horizons); stage 2 drops the teacher terms and optimizes task success and efficiency. The base model is never modified. Evaluation is in SimplerEnv with GR00T on six Google Robot tasks (200 episodes per task); speedup is the FLOPs reduction relative to full-computation GR00T. Baselines FastV and VLA-Cache are applied to the same GR00T model.

### Claim
On GR00T in SimplerEnv Google Robot (6 tasks, 200 episodes each), ElegantVLA reaches 75.00% average success at 2.35x FLOPs speedup, versus 71.08% for full-computation GR00T, 71.00% for FastV (1.13x) and 68.67% for VLA-Cache (1.13x).

### Claim Source
Table 2, page 6

### Metric
Average task success rate (%, higher is better) and average FLOPs speedup over full GR00T (higher is better). No error bars, seeds or confidence intervals are reported.

### Comparison
ElegantVLA vs. full-computation GR00T, FastV and VLA-Cache on the same frozen GR00T policy, Google Robot suite

### Falsification Criterion
A trained ElegantVLA scheduler on GR00T Google Robot either does not reach roughly 2x or more average FLOPs speedup, or its average success falls clearly below full-computation GR00T (e.g. more than a few points below 71.08%) or below FastV/VLA-Cache.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x533 at 0x1CBD1F983B0>

### Image Kind
table

### Caption
Table 2: Simulation results on GR00T in SimplerEnv. Each cell reports success rate (%, ↑) / speedup (↑). ElegantVLA improves the overall success rate from 64.00% to 65.88%, with 2.35× and 2.55× average speedup on Google Robot and WidowX, respectively.

### Arxiv Url
https://arxiv.org/abs/2605.29438

### Openreview Url
https://openreview.net/forum?id=i69xSliZFV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.29438

###  Split
train

---

## Paper 577
### Arxiv Id
2605.30040

### Title
Token Inflation: How Dishonest Providers Can Overcharge for Large Language Model Usage

### Authors
['Shahinul Hoque', 'Jinghuai Zhang', 'Jinyuan Stella Sun', 'Fnu Suya']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Commercial reasoning LLM APIs bill per token but hide the reasoning trace, so users cannot check the hidden token counts they pay for. Several auditing frameworks have been proposed to verify these counts without exposing the trace. One is CoIn, where the provider commits the hidden trace as fixed 256-token blocks in a Merkle tree and a third-party auditor samples blocks and checks them with learned semantic-similarity scorers (token-to-block and block-to-answer) followed by a rule-based and a learned (RNN) verifier. This paper argues that such audits only check evidence the provider itself supplies, so a dishonest provider can inflate counts while still passing.

### Method
The authors run CoIn's official models and pipeline on Glaive reasoning-v1-20m, splitting each reasoning trace into 256-token blocks with CoIn's block-generation code and keeping samples with 2 to 7 original blocks (about 97% of samples). Verifier settings are a 0.75 probing ratio and a 0.5 threshold for both the rule-based and learned verifiers. Starting from the honest trace, the attacker appends adversarial blocks one at a time and re-runs both verifiers after each insertion. It stops when either verifier rejects the trace or after 1000 added blocks. Inflation per sample = 100 * (accepted added blocks) / (original blocks), which equals token-count inflation because all blocks are 256 tokens.

The simplest attack is random block reuse (RB): each added block is a copy of a block sampled uniformly from the honest trace. Other variants are duplicate-all (DA, repeatedly append the full trace), highest-scoring block (HSB, repeatedly append the block with the largest combined CoIn score), hash-unique versions of each (insert one random valid token before or after the copied block so the hashes differ), and fabricated blocks from a T5 or LoRA-tuned Qwen2.5-1.5B generator trained on GCG-optimized blocks. A trace counts as evading the audit only if both verifiers accept it.

### Claim
On Glaive reasoning-v1-20m traces with 2-7 original 256-token blocks, CoIn's official rule-based and learned verifiers both accept traces inflated by block reuse, with mean per-sample token-count inflation of 549.9% for random block reuse, 1,469.0% for duplicating the full trace, and 536.8% for random reuse with one inserted token per copy to make block hashes unique.

### Claim Source
Figure 1, page 4 (per-block-count means in Figures 4 and 5, pages 15-16)

### Metric
Mean per-sample inflation percentage of committed blocks (equivalently tokens) accepted by both CoIn verifiers, higher means a stronger attack; no ± reported, per-sample spread shown as scatter points

### Comparison
Honest trace (0% inflation, accepted) vs. reuse-inflated traces that are still accepted by both verifiers; across eight attack variants

### Falsification Criterion
Running CoIn's official verifiers (probing ratio 0.75, threshold 0.5) on Glaive traces, random-block-reuse traces are rejected after few added blocks, so mean accepted inflation is far below ~550% (e.g. under 100%), or duplicate-all inflation is far below ~1,469%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x516 at 0x1CBD1F984D0>

### Image Kind
figure

### Caption
Figure 1: Mean per-sample inflation percentage across eight CoIn attack variants, grouped by number of original reasoning blocks. Diamonds indicate the mean inflation for each original block count.

### Arxiv Url
https://arxiv.org/abs/2605.30040

### Openreview Url
https://openreview.net/forum?id=M2t7zH3uQp

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.30040

###  Split
train

---

## Paper 578
### Arxiv Id
2605.30073

### Title
Native Audio-Visual Alignment for Generation

### Authors
['Longbin Ji', 'Guan Wang', 'xuan wei', 'Chenye Yang', 'Zhenyu Zhang', 'Shuohuan Wang', 'YU SUN', 'Jingzhou HE']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Joint audio-video generation models synthesize a video and its soundtrack together so that speech matches lip motion and sounds line up with visual events. Open-source systems mostly use dual-tower designs (separate audio and video streams linked by late cross-modal attention, e.g. Ovi, LTX, MoVA) or a fully unified design that puts text, audio and video tokens into one attention space (daVinci-MagiHuman). The paper argues that the first weakens fine-grained audio-video co-evolution and the second entangles semantic conditioning with low-level synchronization.

### Method
NAVA is a 6.3B-parameter MMDiT with 30 blocks initialised from Wan2.2-5B (Wan2.2-VAE for video latents, LTX2.3-VAE for audio latents). The first 10 blocks are Hierarchical Alignment Layers: modality-specific projections followed by joint self-attention over concatenated audio and video tokens (audio RoPE rescaled by the video/audio token-rate ratio), with text and optional reference-timbre tokens injected only through cross-attention. The remaining 20 blocks are Unified Fusion Layers with shared parameters for audio and video, again with context via cross-attention. In Timbre-in-Context Conditioning, a timbre encoder maps each reference utterance to a context token that is inserted into the prompt with its speech span as <S>, timbre token, span text, <E>, and read through the same cross-attention pathway.

Training is three-stage multi-task (T2AV, TI2AV, T2A, T2V, TIA2AV) on about 15M clips, with 20% random masking of the cross-modal (audio-video) entries of the joint attention, intra-modal attention kept intact, and 20% timbre-token dropout. At inference, condition-factorized CFG adds separate text, audio-video alignment (full prediction minus the prediction with audio-video interaction masked) and timbre guidance terms. Evaluation on Verse-Bench (speech, sound effects, instruments) uses SyncNet Sync-C/Sync-D, ImageBind score, a video quality score, WER, Audiobox-Aesthetics PQ and FD. All prompts are rewritten with Gemini-3-Flash for each model, and baselines are run in their base versions without super-resolution, distillation or post-processing.

### Claim
On Verse-Bench, NAVA (6.3B) gets the best lip-sync scores among open joint audio-video generators, Sync-C 7.791 and Sync-D 7.566, vs. Ovi 1.1 7.484/7.979, MoVA 7.289/7.808, daVinci-MagiHuman 7.149/7.816 and LTX 2.3 7.248/7.690, along with the best video quality (0.659 vs. at most 0.636).

### Claim Source
Table 1, page 6

### Metric
SyncNet Sync-C (higher is better) and Sync-D (lower is better); also video quality score (higher is better). Single numbers, no error bars, seeds or confidence intervals reported.

### Comparison
NAVA vs. Ovi 1.1 (10B), MoVA (A18B/32B), daVinci-MagiHuman (15B), LTX 2.3 (19B), all run by the authors on Verse-Bench with Gemini-rewritten prompts and no post-processing

### Falsification Criterion
Running NAVA and the baselines on Verse-Bench under the paper's protocol, some baseline matches or exceeds NAVA's Sync-C or has lower Sync-D, or NAVA's Sync-C lead over the best baseline (Ovi 1.1) falls within the variation seen across sampling seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x322 at 0x1CBD1F98620>

### Image Kind
table

### Caption
Table 1: General capabilities on Verse-Bench. We compare representative audio-video generation models in terms of synchronization, video quality, and audio quality. NAVA achieves the strongest overall synchronization and video quality, with competitive audio quality and the fewest parameters.

### Arxiv Url
https://arxiv.org/abs/2605.30073

### Openreview Url
https://openreview.net/forum?id=teLwLWInBc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.30073

###  Split
train

---

## Paper 579
### Arxiv Id
2605.30265

### Title
LoMo: Local Modality Substitution for Deeper Vision-Language Fusion

### Authors
['Feng Han', 'Zhixiong Zhang', 'Zheming Liang', 'Yibin Wang', 'Jiaqi Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-language models are supposed to fuse text and images, so presenting the same question as rendered pixels instead of text tokens should barely change their answers. In practice, accuracy drops sharply when the text question is rendered as an image ("carrier sensitivity"). The authors attribute this to SFT corpora in which text always plays the role of query and images the role of visual evidence, so models never learn that the same content in either carrier should mean the same thing.

### Method
LoMo is a data-curation step applied to text-only SFT examples. Structure-Aware Span Localization chunks the prompt (treating LaTeX formulas as atomic) and picks the middle one-third as the target span; prompts of 3 sentences or fewer are rendered entirely. Visual Rendering turns that span into an image (LaTeX renderer for math, plain text renderer otherwise, with fallback), and Perceptual Distortion applies one of rotate, blur, shadow/stain, wave or no change. The image replaces the span in place, giving a text -> image -> text prompt with the original answer as target.

Both LLaVA-OneVision-1.5-8B-Base and Qwen3.5-9B-Base are fine-tuned (LLM and projector trained, vision tower frozen, 1 epoch, LLaMA-Factory) on 2M multimodal + 2M text-only examples sampled from the LLaVA-OneVision-1.5 SFT corpus. Standard SFT uses this pool as-is; LoMo rewrites 50% of the text-only examples, with everything else matched. Evaluation uses EvalScope (temperature 0) on 13 benchmarks under Standard Evaluation (original image + text question) and Rendered Evaluation (text question rendered as an image at font size 20, fed with the original image).

### Claim
On Qwen3.5-9B under Rendered Evaluation, LoMo raises the 13-benchmark average from 43.26 (Standard SFT) to 55.18 (+11.92), shrinking the Standard-to-Rendered drop from 11.17 points to 2.07, while also improving the Standard-Evaluation average from 54.43 to 57.25 (+2.82).

### Claim Source
Table 1, page 7

### Metric
Average accuracy over 13 multimodal benchmarks (higher is better); single run per setting, no error bars or seeds reported

### Comparison
LoMo (50% of text-only SFT examples rewritten as text-image-text) vs. Standard SFT on the identical 4M-example pool with matched hyperparameters and steps, same Qwen3.5-9B-Base backbone

### Falsification Criterion
A matched re-run shows LoMo's Rendered-Evaluation average on Qwen3.5-9B less than ~5 points above Standard SFT, or the Standard-to-Rendered drop for LoMo not substantially smaller than for Standard SFT; for the Standard-Evaluation part, LoMo's average gain is not larger than run-to-run variation across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x580 at 0x1CBD1F98740>

### Image Kind
table

### Caption
Table 1: Main results across 13 multimodal benchmarks under two evaluation protocols. Standard Evaluation feeds the original multimodal inputs (image + text question) to the model. Rendered Evaluation renders the entire text question as a single image. Δ denotes the absolute change of LoMo over Standard SFT; ↑ and ↓ indicate gains and drops. Benchmark abbreviations: MMMU-P: MMMU-Pro, MathV: MathVista, ZeroB: ZeroBench, SVQA: SimpleVQA, HalB: HallusionBench, MM-IF: MM-IFEval, MLB-Doc: MMLongBench-Doc, CntB: CountBench.

### Arxiv Url
https://arxiv.org/abs/2605.30265

### Openreview Url
https://openreview.net/forum?id=EHe0liGkCc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.30265

###  Split
train

---

## Paper 580
### Arxiv Id
2605.30326

### Title
RoboWits: Unexpected Challenges for Robotic Creative Problem Solving

### Authors
['Chunru Lin', 'Hongxin Zhang', 'Fenghao Yu', 'Zhehuan Chen', 'Tom Griffiths', 'Yejin Choi', 'David Held', 'Chuang Gan']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Robot manipulation benchmarks mostly test skill execution under well-specified conditions, so they say little about whether a policy can reason about geometry, materials or tool use and change strategy when the obvious solution is blocked. RoboWits is a simulated bi-manual benchmark built to probe this: each 'seed' task (e.g. retrieve a cube from a container) is expanded into 'mutated' variants in which small scene changes block the original solution, add deceptive trap objects, or add distractors, while the goal and success metric stay the same. If a policy has learned the physics of the task rather than surface correlations, its success should transfer from seeds to mutations.

### Method
An LLM-agent pipeline (Seed Task Generator, Task Verifier, Metric Generator, Task Mutator, Scene Generator) produces 30 seed tasks and 200 tasks in total in the Genesis simulator, with a dual-arm robot (two 7-DoF arms, parallel grippers, two wrist cameras and one base camera, Cartesian control). Mutations are of three kinds: pivot (remove or modify a key object so a different solution is needed), trap (add objects that look useful but are not, e.g. fixed to the table or made of a soft material), and add (distractor objects). Mutations share the seed task's success metric. The main experiments use 10 seed task families (RoboWits-10: Align Blocks, Retrieve Cube, Dominos, Gap Retrieve, Stand Bulb, Cover Lid, Ball Tower, Hold Cup, Pinch Card, Water Mug).

ACT (trained from scratch), π0 and π0.5 are fine-tuned in a multi-task setting on 50 human teleoperated demonstrations per seed task, using seed tasks only; they never see a mutated task. Each policy is evaluated on the seed tasks and on every mutation of those tasks with randomized object positions and rotations. In the repeated evaluation (Appendix E.2) the whole evaluation is run three times with different random seeds, with 20 trials per mutation task, and the paper reports the mean and standard error of the success rate across the three runs, averaged over the 10 task families.

### Claim
On RoboWits-10, π0 fine-tuned on 50 seed-task demonstrations per task drops from 11.9 ± 0.6% average success on seed tasks to 7.2 ± 0.7% on their mutations (π0.5: 12.3 ± 0.3% to 8.1 ± 1.5%; ACT: 10.3 ± 0.7% to 4.5 ± 0.3%), i.e. every fine-tuned policy (both VLAs and ACT) loses success when the task is mutated, by several standard errors.

### Claim Source
Table 9, page 24 (Appendix E.2); single-run version in Table 3, page 9

### Metric
Binary task success rate (%), higher is better, averaged over the 10 task families; ± is the standard error over three independent evaluation runs with different random seeds (20 trials per mutation task)

### Comparison
The same fine-tuned policy (π0, also π0.5 and ACT) evaluated on the 10 seed tasks vs. the mutated variants of those tasks, which share the goal and success metric

### Falsification Criterion
After fine-tuning π0 on 50 seed demonstrations per task and evaluating over several runs, the average mutation success rate is not clearly below the seed success rate (e.g. the gap is smaller than about 2 percentage points or within the run-to-run standard errors).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x338 at 0x1CBD1F987A0>

### Image Kind
table

### Caption
Table 9: Success rate (%) over three independent evaluation runs, reported as mean±SE. Mutation tasks are evaluated with 20 trials each. * Models assume oracle state. ** Models assume perfect action primitives.

### Arxiv Url
https://arxiv.org/abs/2605.30326

### Openreview Url
https://openreview.net/forum?id=0dyy3qodV0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.30326

###  Split
train

---
