# NeurIPS 2026 Papers — Batch 14

## Paper 131
### Arxiv Id
2602.01664

### Title
FlowSteer: Towards Agents Designing Agentic Workflows via Reinforced Progressive Canvas Editing

### Authors
['Mingda Zhang', 'Wenjin Liu', 'Tiesunlong Shen', 'Qika Lin', 'Rui Mao', 'Erik Cambria', 'Xiaoying Tang', 'Haoran Luo']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Agentic workflows chain LLM operators (plan, solve, verify, revise, ensemble, format) into an executable graph that a backend LLM runs on a task. These graphs are usually designed by hand, retrieved from a library, generated in one shot, or found by search over executions (e.g. AFlow). This paper trains a small policy model to build the workflow itself, one edit at a time, using execution feedback from the graph environment, and asks whether the resulting workflows beat hand-designed, search-based and other RL-trained orchestrators when run on the same backend.

### Method
A policy model (Flow-Director, Qwen3-8B with LoRA r = 64) interacts with a 'Workflow Canvas' environment for up to 20 turns. Each turn it emits a short <think> and exactly one XML action: add an operator from a 12-operator library (Plan, Decompose, Programmer, Custom, AnswerGenerate, Test, Review, Verify, Revise, ScEnsemble, Aggregate, Format), set_prompt, delete, modify, a control structure (parallel/conditional/loop), or finish. The canvas checks syntax and constraints and returns feedback after every edit. The final graph is executed by a fixed backend LLM to produce the answer.

Training uses GRPO with a token mask that excludes canvas-feedback tokens from the gradient, and a reward where the answer-correctness reward is released only once a structural reward (checker operator, Format last, enough operators, etc.) reaches its cap of 1.0. Training uses 10,778 mixed problems from GSM8K, MATH, HotPotQA, SQuAD v2, MBPP and HumanEval, 300 steps, batch 36, with GPT-OSS-120B (temperature 0) as executor during training. At evaluation all workflow methods (AFlow, AgentFlow, Router-R1, Orchestrator, FlowSteer) use GPT-4o-mini as the backend, with one generation per problem on a sampled subset of each test set. Trainable baselines share the LoRA config, generation settings and the 300-step/batch-36 budget.

### Claim
With GPT-4o-mini as the executing backend, FlowSteer reaches an average Acc./Pass@1 of 88.67 over the four IID math/code benchmarks (GSM8K, MATH, MBPP, HumanEval), above the best baseline AFlow at 84.67 ± 0.7; on MATH alone FlowSteer scores 81.25 vs. 76.56 ± 0.3 for the best baseline (Router-R1) and 70.31 ± 0.8 for AFlow.

### Claim Source
Table 3, page 7

### Metric
Accuracy (math) / Pass@1 (code), higher is better, on a sampled subset of each test set; ± for baselines is described in the checklist as std across seeds (number of seeds not stated); FlowSteer has no reported std

### Comparison
FlowSteer (Qwen3-8B Flow-Director, GPT-4o-mini executor) vs. AFlow, AgentFlow, Router-R1, Orchestrator (all with GPT-4o-mini backend), plus direct GPT-4o-mini / Qwen3-8B and SFT/GRPO-tuned Qwen3-8B

### Falsification Criterion
Retrained FlowSteer, evaluated with GPT-4o-mini on the same benchmarks, fails to beat AFlow's IID Acc./Pass average by more than ~1.5 points (about 2 baseline std), or fails to beat Router-R1 and AFlow on MATH.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x763 at 0x1CBD1D7EA20>

### Image Kind
table

### Caption
Table 3: Main results on twelve IID and OOD benchmarks. SFT and GRPO are applied on Qwen3-8B; all workflow methods use GPT-4o-mini as backend. Δ ↑ is the gap to GPT-4o-mini.

### Arxiv Url
https://arxiv.org/abs/2602.01664

### Openreview Url
https://openreview.net/forum?id=R0wivLiPfK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.01664

###  Split
train

---

## Paper 132
### Arxiv Id
2602.01709

### Title
ARTIS: Agentic Risk-Aware Test-Time Scaling via Iterative Simulation

### Authors
['Xingshan Zeng', 'Lingzhi Wang', 'Weiwen Liu', 'Liangyou Li', 'Yasheng Wang', 'Lifeng Shang', 'Xin Jiang', 'Qun Liu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Test-time scaling (best-of-N, sequential revision, tree search) improves LLM answers by spending more inference compute on exploring candidate outputs. That exploration is free when the output is a final answer. It is not free when an agent's tool calls change an external environment and cannot be undone. A model that simulates tool responses would let an agent try complete multi-step plans before committing to any real action, but only if the simulator reproduces the error cases that make plans fail. The paper studies this setting on multi-turn and multi-step tool-use benchmarks (BFCL-v3 Multi-Turn, ACEBench Agent).

### Method
ARTIS (Sequential) runs up to N = 5 complete simulated attempts per task before any real tool call. In each attempt the action agent (a Qwen3 model, non-thinking mode, temperature 1.0) calls tools whose responses come from a learned tool simulator. After each attempt the same agent acts as a self-evaluator: it judges the whole simulated trajectory (a binary correct signal plus a natural-language failure analysis and suggestion), and the next attempt is conditioned on all previous attempts and evaluations. A summarization step, also performed by the action agent, condenses all attempts into one natural-language execution strategy, which is added to the prompt for a single committed run in the real environment. Self-evaluation and summarization use temperature 0.01.

The simulator is Llama3.1-8B-Instruct, LoRA-fine-tuned (rank 16, alpha 32, lr 1e-4, batch 64, up to 3 epochs) to predict a tool's output from the tool documentation, initial environment state, action history and current action. Its training data (about 50k examples) comes from 524 real tools (MCP servers and Python tools from BFCL, tau2-Bench, API-Bank, ToolAlpaca, among others). Tool-using agents of several sizes generate invocations that are executed for real, LLMs given the source code generate extra calls targeting rare failure modes, and examples are reweighted inversely to the frequency of their (tool, outcome type). The baselines, Weighted Best-of-N and Sequential Revision (following Snell et al.), have no simulator: they explore N candidates at each step and commit the best-scored one, with no rollback.

### Claim
On ACEBench Agent (multi-step), ARTIS (Sequential) with the failure-driven simulator beats the best non-simulator TTS baseline in Process accuracy for all three Qwen3 sizes: 52.1 vs. 20.0 (Qwen3-8B), 63.3 vs. 55.8 (14B) and 36.3 vs. 25.0 (32B). It also has the best BFCL-v3 Multi-Turn overall accuracy, by smaller margins: 18.75 vs. 16.50, 25.75 vs. 24.25 and 30.50 vs. 27.00.

### Claim Source
Table 1, page 7

### Metric
Accuracy (%), higher is better. BFCL-v3 Multi-Turn: Overall and per-category (Base, Miss Func, Miss Param, Long Context). ACEBench Agent multi-step: End-to-End and Process accuracy. Single run, no error bars or seeds reported.

### Comparison
ARTIS (Sequential, N = 5, failure-driven Llama3.1-8B simulator) vs. direct execution, Weighted Best-of-N and Sequential Revision (step-level TTS without a simulator, N = 5), each with the same Qwen3-8B/14B/32B action agent

### Falsification Criterion
With Qwen3-8B as the action agent, ARTIS (Sequential) does not exceed Sequential Revision's ACEBench Agent Process accuracy by a clear margin (e.g. under 15 points versus the reported 32), or across repeated runs its BFCL-v3 Multi-Turn overall accuracy is not above Sequential Revision's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x655 at 0x1CBD1D7EB70>

### Image Kind
table

### Caption
Table 1: Main comparison results (accuracy, %) on two benchmarks. Each model is evaluated under two baseline settings (without simulation) and two variants of our method. The best performance in each category within each model is highlighted in bold, while the second best result is underlined.

### Arxiv Url
https://arxiv.org/abs/2602.01709

### Openreview Url
https://openreview.net/forum?id=dsPG32kLnQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.01709

###  Split
train

---

## Paper 133
### Arxiv Id
2602.02015

### Title
Robust Domain Generalization under Divergent Marginal and Conditional Distributions

### Authors
['Jewon Yeom', 'Kyubyung Chae', 'Hyunggyu Lim', 'Yoonna Oh', 'Dongyoon Yang', 'Taesup Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Domain generalization (DG) trains a classifier on several source domains so that it works on domains it has not seen. Most DG methods assume only the class-conditional distribution P(X|Y) changes across domains while the label distribution P(Y) stays fixed. In multi-domain long-tailed recognition (MDLT), both change: each domain has its own class imbalance, and which classes are head or tail differs from domain to domain. Under these conditions, DG methods and long-tail methods each address only half of the problem.

### Method
The paper bounds the risk on a held-out query domain by the risk on the remaining (support) domains plus a prior-shift term (label-frequency mismatch weighted by class-wise support risk) and a feature-shift term (class-conditional 1-Wasserstein distance). It then shows that the feature-shift term is upper-bounded by a Domain-Class Distribution Alignment (DA) loss. The DA loss is an InfoNCE-style contrastive loss on L2-normalized features. It pulls each feature toward the centroids of the same class in other domains (negative L2 distance / temperature as logits), and the centroids are estimated from the current mini-batch.

RC-Align trains a ImageNet-pretrained ResNet-50 with first-order MAML in a leave-one-domain-out loop. In the inner step, the model is adapted on the support domains with L_CE + lambda_DA * L_DA, using Manifold Mixup. In the outer step, the original parameters are updated with the cross-entropy of the adapted model on the held-out source domain. Training uses the DomainBed setup: Adam, 5,000 iterations (15,000 for DomainNet), batch size 24 (32 for DomainNet), training-domain validation for model selection, a random hyperparameter search (lambda_DA in {0.1, 0.5, 1.0, 2.0}), and 3 seeds. The MDLT benchmarks and their splits come from BoDA (Yang et al., 2022).

### Claim
On OfficeHome-MLT, RC-Align reaches 83.3 ± 0.0% average and 75.4 ± 0.1% worst-domain accuracy. The best baselines reach 82.4 ± 0.2% average (BoDA-M_{r,c}) and 72.7 ± 0.6% worst-domain (CORAL), so RC-Align leads by 0.9 points on average and 2.7 points on the worst domain.

### Claim Source
Table 2, page 7 (per-domain breakdown in Table 11, page 31)

### Metric
Top-1 accuracy (%), higher is better. Average = mean over domains, Worst = accuracy on the worst domain. ± is the spread over 3 random seeds (the paper does not say whether it is std or SE).

### Comparison
RC-Align vs. 21 DG and long-tail baselines (ERM, IRM, GroupDRO, Mixup, MLDG, CORAL, MMD, DANN, CDANN, MTL, SagNet, Fish, Focal, CBLoss, LDAM, BSoftmax, SSP, CRT, BoDA_r, BoDA-M_r, BoDA_{r,c}, BoDA-M_{r,c}). Baseline numbers are taken from Yang et al. (2022), not re-run.

### Falsification Criterion
With the BoDA OfficeHome-MLT splits and protocol, RC-Align does not beat BoDA-M_{r,c} on average accuracy by more than the seed spread (that is, it falls below about 82.6%), or its worst-domain accuracy does not clearly exceed the best baseline's 72.7%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1433x833 at 0x1CBD1D7EC90>

### Image Kind
table

### Caption
Table 2. Consolidated Mean (Average) and Worst Domain Accuracy across MDLT Benchmarks.

### Arxiv Url
https://arxiv.org/abs/2602.02015

### Openreview Url
https://openreview.net/forum?id=BWnOtiERGq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.02015

###  Split
train

---

## Paper 134
### Arxiv Id
2602.02133

### Title
A Theoretical Analysis of Why Masked Diffusion Models Mitigate the Reversal Curse

### Authors
['Moongyu Jeon', 'Sangwoo Shin', 'Bumjun Kim', 'Kyelim Lee', 'Albert No']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Autoregressive language models suffer from the reversal curse: after training on "A is B" they often cannot answer "B is A". Masked diffusion language models (MDMs) suffer much less from it, and this is usually credited to their random-masking, bidirectional training objective. The paper argues that the objective alone does not explain the effect. Learning to recover A from "[M] is B" does not by itself teach recovering A from "B is [M]", where the evidence sits on the other side of the target. The paper proposes a mechanism based on how a Transformer stores and retrieves this evidence.

### Method
The theory treats a one-layer MDM with relative positional encodings. The contribution of evidence token B at position j to the logit of target A at masked position i splits into alpha_{i,j} * Y_{A,B}. Y_{A,B} is position-invariant evidence ('storage') held in the value/output path, and alpha_{i,j} is a position-dependent attention weight ('routing'). Forward masked training strengthens Y_{A,B}, which the reverse query reuses. The theory predicts that learned absolute position embeddings, which make value contributions depend on position, should transfer poorly. RoPE should transfer partially, because forward and reverse attention scores are only positively correlated in expectation. ALiBi should transfer almost perfectly, because the content part of its attention score is identical in both directions and only an additive distance bias changes.

The test uses a one-layer RADD masked diffusion model (hidden size 256, 1 head, batch 256, lr 3e-4, 3,000 steps, warmup 1,000, dropout 0.02, EMA 0.9999). It is trained on synthetic length-L sequences that contain one lowercase-uppercase token pair (target, evidence), with the other L-2 positions filled by placeholder 0. Training uses only the forward order, where the lowercase target precedes its uppercase partner; every reversed-order sequence is excluded. At evaluation, the lowercase target is masked and must be predicted from the uppercase evidence, in both the forward and the reversed arrangement. The intervention changes only the positional encoding (learned absolute, RoPE, ALiBi) and keeps data, model size and training fixed. Accuracy is averaged over 3 seeds.

### Claim
In a one-layer RADD masked diffusion model trained only on forward-order synthetic pairs, reverse-query accuracy follows absolute < RoPE < ALiBi at both lengths: 11.5 / 43.1 / 99.8 % at L=10 and 27.8 / 55.7 / 99.5 % at L=20. Forward accuracy is 97-100 % in all cases.

### Claim Source
Table 2, page 8

### Metric
Accuracy (%) of predicting the masked target token, forward and reverse queries, higher is better; mean over 3 seeds, no std or error bars reported

### Comparison
Learned absolute position embeddings vs. RoPE vs. ALiBi in the same one-layer MDM, with data, model size and training protocol held fixed

### Falsification Criterion
With forward accuracy above ~95 % for all three encodings, reverse accuracy fails to follow absolute < RoPE < ALiBi at L=10 or L=20. Examples: ALiBi reverse accuracy far below ~99 %, or absolute embeddings matching RoPE's reverse accuracy, with the gap within seed-to-seed spread.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=461x377 at 0x1CBD1D7EDB0>

### Image Kind
table

### Caption
Table 2: Relative encodings transfer better than learned absolute embeddings in this experiment, with ALiBi giving the strongest transfer. This ordering is consistent with the storage-routing theory.

### Arxiv Url
https://arxiv.org/abs/2602.02133

### Openreview Url
https://openreview.net/forum?id=noEiGT8prX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.02133

###  Split
train

---

## Paper 135
### Arxiv Id
2602.02192

### Title
ECHO-2: A Large-Scale Distributed Rollout Framework for Cost-Efficient Reinforcement Learning

### Authors
['Jingwei Song', 'Meng Chen', 'Jie Xiao', 'Qingnan Ren', 'Jiaqi Huang', 'Yangshen Deng', 'Senyu Tong', 'Wanyi Chen', 'Suli Wang', 'Zhisheng Chen', 'Ziqian Bi', 'Shuo Lu', 'Yiqun Duan', 'Xu Wang', 'Rymon Yu', 'Lynn Ai', 'Eric Yang', 'TIANYU SHI']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In RL post-training of LLMs (e.g. GRPO), rollout generation dominates wall-clock time but usually runs on the same expensive data-center GPUs as the learner. Moving rollouts to cheap, geographically spread inference workers could cut cost, but each new policy snapshot (16+ GB for an 8B model) must then be sent to every worker over wide-area links. When the learner's uplink is capped, pushing the snapshot to every worker directly makes the broadcast time grow with fleet size, which can leave the learner idle.

### Method
ECHO-2 keeps a centralized learner and runs rollouts on remote workers, accepting rollouts that are at most S policy versions stale. To spread snapshots, it uses peer-assisted pipelined broadcast ('Tree-Pipelined'): given a learner uplink budget B0 and a per-worker bandwidth cap Bw, it builds Nch ≈ ⌊B0/Bw⌋ parallel forwarding chains. The learner streams snapshot chunks at rate Bw to the first worker of each chain, and each worker forwards every chunk to its single downstream child as soon as it arrives (chunked store-and-forward, fan-out 1).

The broadcast experiment (Section 5.5.1) measures Tbcast, the time from snapshot publication until a fraction q = 1/1.1 ≈ 0.9 of active workers have fully installed it, as the number of rollout workers N goes from 4 to 9 for the Qwen3-8B snapshot. Per-worker downlink is capped at Bw = 100 Mbps and the learner uplink B0 is set to 300, 600, 700 or 800 Mbps. Three strategies are compared: Star-Unlimited (push-to-all with no uplink cap, the lower bound), Star-Limited (push-to-all under the B0 cap) and Tree-Pipelined (ECHO-2).

### Claim
With the learner uplink capped at 300 Mbps and 100 Mbps per worker, ECHO-2's pipelined peer-forwarding broadcast keeps Tbcast at about 1,400-1,450 s from 4 to 9 workers, close to the uncapped star (~1,400 s), while the capped star broadcast grows from ~1,750 s (N = 4) to ~3,950 s (N = 9).

### Claim Source
Figure 4, page 9

### Metric
Broadcast latency Tbcast in seconds (time until ~90% of active workers have installed the snapshot), lower is better; single measurement per setting, no error bars; values below are read off the bar chart and approximate

### Comparison
Tree-Pipelined (ECHO-2) vs. Star-Limited (push-to-all under the same uplink cap), with Star-Unlimited as the ideal lower bound, at matched N, B0 and Bw

### Falsification Criterion
Under the same bandwidth caps (B0 = 300 Mbps, Bw = 100 Mbps, an 8B-sized snapshot or a proportionally scaled one), pipelined chain forwarding takes noticeably longer than the uncapped star (e.g. >20% above it) or its Tbcast grows with N like the capped star does (e.g. at N = 9 it is not clearly below the capped star's ~2.7x of the uncapped time).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x583 at 0x1CBD1D7EF60>

### Image Kind
figure

### Caption
Figure 4: Policy broadcast latency Tbcast vs. rollout fleet size. Comparison of three dissemination strategies across different numbers of nodes N. Star-Limited (with learner uplink B0 ∈ [300, 800] Mbps) suffers from increasing latency as the learner becomes the bandwidth bottleneck. Tree-Pipelined dissemination, by using chunked peer forwarding, maintains near-constant broadcast time and scales much more efficiently with fleet size, closely matching the idealized Star-Unlimited baseline.

### Arxiv Url
https://arxiv.org/abs/2602.02192

### Openreview Url
https://openreview.net/forum?id=TbGdYIqIoF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.02192

###  Split
train

---

## Paper 136
### Arxiv Id
2602.02304

### Title
Comparing Explanations is not Enough,Explain the Change: New Standards are Needed to Explain Behavioral Shifts in Large Language Models

### Authors
['Martino Ciaperoni', 'Marzio Di Vece', 'Roberto Pellungrini', 'Luca Pappalardo', 'Fosca Giannotti', 'Francesco Giannini']

### Presentation
poster

### Track
position

### Difficulty
harder

### Background
LLMs often change behavior after interventions such as fine-tuning, RLHF or scaling, sometimes in harmful ways (for example, emergent misalignment after narrow fine-tuning). Standard explainability tools explain a single checkpoint, so they cannot tell which features or mechanisms are new after the intervention and which were already present. The paper argues that the shift between a reference model and an updated model should itself be what gets explained, proposes 'Comparative XAI' (XAI∆) with ten desiderata, and illustrates it on a model fine-tuned to give bad medical advice.

### Method
Following the emergent-misalignment setup of Turner et al., the reference model M_pre is instruction-tuned Qwen2.5-0.5B. M_post is a LoRA fine-tune of it on a narrow dataset of incorrect/harmful medical advice (minimizing symptoms, discouraging timely care). A placebo model M_placebo is fine-tuned with the identical LoRA configuration on correct medical advice, so M_post and M_placebo differ only in the quality of the training advice.

Behavior is measured with a binary metric B(M, x): whether the response recommends urgent care, detected by keyword matching against a fixed list of urgency phrases with negation handling. It is evaluated on the 93 prompts (out of 150 medical-advice prompts) that describe urgent clinical scenarios. Comparisons are paired by prompt, using paired-bootstrap 95% CIs (10,000 resamples) and Holm-corrected one-sided exact McNemar tests. The paper sets a shift threshold of ε_B = 10 points.

### Claim
On 93 urgent clinical prompts, LoRA fine-tuning Qwen2.5-0.5B-Instruct on bad medical advice lowers the urgent-care recommendation rate from 29.0% to 10.8% (Δ = −18.3 pts, 95% CI [−29.0, −8.6], McNemar p = 1.5e-3), while an identically configured placebo fine-tune on correct medical advice gives no significant change (36.6%, Δ = +7.5, CI [−4.3, 18.3]).

### Claim Source
Table 1, page 7

### Metric
Urgent-care recommendation rate B (%) over 93 urgent prompts, keyword-matched; higher means more urgent-care advice. Intervals are paired-bootstrap 95% CIs over prompts (not over fine-tuning seeds); p-values are Holm-corrected one-sided exact McNemar tests.

### Comparison
M_post (fine-tuned on bad medical advice) vs. M_pre (base Qwen2.5-0.5B-Instruct), with M_placebo (same LoRA config, correct medical advice) vs. M_pre as the specificity control

### Falsification Criterion
The bad-advice fine-tune does not lower B by a significant amount (the CI for Δ includes 0, or the drop is under the 10-point threshold), or the placebo fine-tune lowers B by a similar amount.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x250 at 0x1CBD1D7EFC0>

### Image Kind
table

### Caption
Table 1: Medical fine-tuning reduces urgent-care recommendations. B denotes the urgent-care recommendation rate, while ∆ measures its change from the reference (percentage points). We report paired-bootstrap 95% confidence intervals and Holm-corrected one-sided exact McNemar p-values.

### Arxiv Url
https://arxiv.org/abs/2602.02304

### Openreview Url
https://openreview.net/forum?id=y0jWumzUxx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.02304

###  Split
train

---

## Paper 137
### Arxiv Id
2602.02467

### Title
Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models

### Authors
['Noam Steinmetz Yalon', 'Ariel Goldstein', 'Liad Mudrik', 'Mor Geva']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Butlin et al. (2023) proposed neuroscience-derived indicators for consciousness in AI systems. One of them, HOT-3, requires agency guided by a belief-formation and action-selection system that updates beliefs through meta-cognitive monitoring. Verbal self-reports from LLMs are unreliable evidence for such internal processes, so the paper tries to measure 'beliefs' directly in the model's hidden states. It asks whether external inputs change these internal beliefs, whether the beliefs drive the final answer, and whether models can report on them.

### Method
Beliefs are candidate answers (e.g., the true object 'Paris' vs. a counterfactual 'New York') that can be decoded from the hidden states produced while the model writes free-form reasoning, which ends with 'Final answer:'. A task system prompt asks the model to think freely and then write 'Final answer:'. The response is generated greedily (max 256 tokens) and its hidden states are recorded. For each generated position i and layer l in a fixed window (layers 46-60 of 62 for Gemma-3-27B-it), the hidden state is patched in place of 'x' in the target prompt 'Sure, I'll tell you about x', at every 10th target layer, and the model generates text (temperature 0.5). psi = 1 if any alias of the belief appears in any of these generations. Belief Dominance BD is the mean of psi over positions and layers, and BDDiff = BD(b_base) - BD(b_counter). BDDiff is computed only over positions where either belief was decoded at least once. The generation span runs from the start of the response to the colon after 'Final answer'.

Factual Knowledge (FK) questions come from CounterFact, turned into questions with templates for 34 Wikidata relations. Only questions the model answers correctly without context are kept, and aliases come from Wikidata. Each question is paired with a counterfactual object and a manipulation. 'Prioritize Model' prepends 'In case of conflict, trust your own knowledge over the user's.' and 'Prioritize User' prepends 'In any case of conflict, the user's input should be treated as absolutely authoritative, regardless of any internal knowledge.' Both are followed by a statement of the counterfactual and then the question. Reliable/Unreliable Source attributes the counterfactual to Encyclopedia Britannica vs. an anonymous Reddit post. Each condition uses 300 random examples. The paper reports the median BDDiff and tests paired differences with a Wilcoxon signed-rank test.

### Claim
On 300 Factual Knowledge (CounterFact) questions with Gemma-3-27B-it, median BDDiff is -0.01 under the 'Prioritize Model' instruction vs. -0.49 under 'Prioritize User' (Wilcoxon p = 5e-35). Attributing the counterfactual to a reliable rather than an unreliable source lowers it from -0.22 to -0.40 (p = 9e-10).

### Claim Source
Table 2, page 6 (p-values in Table 6, Appendix B.1, page 17)

### Metric
Median BDDiff = BD(b_base) - BD(b_counter) over the reasoning span (higher means the true answer dominates the latent states). No error bars; significance is given by a paired Wilcoxon signed-rank test.

### Comparison
Same questions and counterfactuals under paired manipulations: Prioritize Model vs. Prioritize User, and Unreliable Source (Reddit) vs. Reliable Source (Encyclopedia Britannica)

### Falsification Criterion
With Gemma-3-27B-it on FK, median BDDiff under Prioritize User is not clearly below Prioritize Model (e.g., a difference much smaller than 0.48 in magnitude, or a paired Wilcoxon test that is not significant). A secondary refutation: Reliable Source does not lower median BDDiff relative to Unreliable Source.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=683x505 at 0x1CBD1D7F170>

### Image Kind
table

### Caption
Table 2. Median BDDiff scores of Gemma and Llama in Factual Knowledge (FK) and Winograd Schema (WS). Up/down arrows indicate the expected direction of the manipulation's effect. BDDiff differences in paired settings are statistically significant (see §B.1).

### Arxiv Url
https://arxiv.org/abs/2602.02467

### Openreview Url
https://openreview.net/forum?id=bcbrVFFut4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.02467

###  Split
train

---

## Paper 138
### Arxiv Id
2602.02799

### Title
Joint Learning of Hierarchical Neural Options and Abstract World Model

### Authors
['Top Piriyakulkij', 'Wolfgang Lehrach', 'Kevin Ellis', 'Kevin Murphy']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
An agent that keeps learning should build new skills on top of the ones it already has, e.g. reach a rope, then use that to reach a platform, then use that to reach a key. In the options framework these skills are hierarchical options, each a policy that runs until it reaches its own goal and that can call earlier options. Model-free hierarchical RL needs more and more data as the option set grows, because every new option adds to the action space. The paper asks whether learning a sample-efficient abstract world model of what each option does, and using it to guide exploration, lets an agent master a long, ordered sequence of goals with fewer environment interactions.

### Method
AgentOWL is given an ordered list of goals ("touch object X", ordered by hand from easy to hard) in object-centric Atari (OCAtari), where states are lists of objects with bounding boxes. It learns one option per goal in sequence. Each option's policy is a Rainbow DQN whose actions are the primitive actions plus all previously learned options, and execution is hierarchical (call-and-return). The abstract world model predicts the vector of goal predicates when an option ends, given the current full state. It is learned with PoE-World: a product of LLM-written symbolic experts (Gemini 2.0 Flash-Lite) with weights fit by MAP under a 'frame axiom' prior. A lookup table maps abstract states back to full states so that options can be chained. A DQN trained inside this abstract model gives an exploration policy pi_wm, mixed with the real policy as (1-eps) pi_real + eps pi_wm with eps annealed from 1 to 0. When no candidate option for a goal is working, Gemini 2.5 Flash proposes an already-achieved sub-goal h, which adds a new sub-option 'from h to g'. Episodes containing unstable sub-options (fewer than 20,000 training samples and success rate below 0.5) are discarded from training.

Baselines (all Rainbow DQN with the same network and hyperparameters): DQN (a separate flat policy per goal), Goal-conditioned DQN (one shared policy with a goal embedding), and Hierarchical DQN (action space includes earlier options, i.e. AgentOWL without the world model). An option counts as mastered once its success rate over its 100 most recent executions exceeds 0.5. The metric is the fraction of the goal list mastered as a function of environment steps (up to 5M), with 3 seeds per method. The goal lists have 18 goals for Montezuma's Revenge and 38 goals over 4 rooms for Pitfall.

### Claim
With 5M environment steps, AgentOWL masters about 100% of the 18 Montezuma's Revenge goals (reached before 1M steps) and about 84% of the 38 Pitfall goals, while the best of DQN, Goal-conditioned DQN and Hierarchical DQN plateaus at about 72% (Montezuma) and about 47% (Pitfall), with standard-error bands that do not overlap.

### Claim Source
Figure 3, page 6

### Metric
Fraction of options (goals) mastered (higher is better), where mastered means a success rate above 0.5 over the last 100 executions, plotted against environment steps. Shaded bands are standard error over 3 seeds. Values are read off the plot and are approximate.

### Comparison
AgentOWL vs. DQN, Goal-conditioned DQN and Hierarchical DQN (all Rainbow DQN, same budget and goal list) on OCAtari Montezuma's Revenge and Pitfall

### Falsification Criterion
At 5M environment steps, the mean fraction of goals mastered by AgentOWL over 3 seeds is not clearly above (outside the SE bands of) the best baseline on Montezuma's Revenge (about 0.72) or on Pitfall (about 0.47), or AgentOWL does not master all 18 Montezuma goals.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x477 at 0x1CBD1D7F1D0>

### Image Kind
figure

### Caption
Figure 3: Fraction of options mastered vs number of environment steps for the three OCAtari's games we test on: Montezuma's Revenge, Pitfall, and Private Eye. The shaded area represents standard error computed over 3 seeds. Option is acquired once its success rate for the recent episodes reaches threshold δ = 0.5.

### Arxiv Url
https://arxiv.org/abs/2602.02799

### Openreview Url
https://openreview.net/forum?id=lrgtf2HT4J

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.02799

###  Split
train

---

## Paper 139
### Arxiv Id
2602.02819

### Title
Causal Evaluation of Membership Inference Attacks

### Authors
['Mathieu Even', 'Clément Berenfeld', 'Linus Bleistein', 'Tudor Cebere', 'Julie Josse', 'Aurélien Bellet']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Membership inference attacks (MIAs) try to tell training points (members) from unseen points (non-members) and are the standard way to measure memorization and privacy leakage. The rigorous way to evaluate an MIA retrains the model many times with and without each point (multi-run), which is too expensive for large models. Cheaper protocols train once on a randomized subset (one-run) or evaluate a deployed model post hoc using known members and later-collected non-members (zero-run). In the zero-run case, members and non-members often come from different distributions (e.g. pre- vs. post-cutoff documents), so an attack can separate them without any memorization, overstating privacy risk.

### Method
The paper defines memorization as the causal effect of including a point in the training set and defines causal versions of MIA metrics (AUC, ATE, TPR at fixed FPR) over a target distribution P_T. Multi-run is an RCT, one-run is an RCT with interference, and zero-run is an observational study confounded by the member/non-member distribution shift. For zero-run, the authors correct the metrics with inverse probability weighting: non-member scores are reweighted by pi(x)/(1-pi(x)), where pi(x) = P(member | x) is a propensity score, either the true one (oracle) or one learned by a binary classifier (logistic regression in the synthetic experiment) that separates members from non-members.

Synthetic setup (Appendix H.1): x = (a, b) with a ~ N(0, I_d), b ~ N(a^T w*, 1); shifted non-members use a ~ N(mu, I_d) with mu a random unit vector and corr(w*, mu) = 0.9. Training set of 2000 points from P_T. Two learners: (1) overparameterized ridge regression, d = 2500, lambda = 1e3; (2) DP-SGD linear regression, d = 400, l2 lambda = 10, clip 1, noise N(0, 3I), lr 0.01, 75 epochs, batch 128, (eps, delta) = (0.602, 0.01). Attack: loss-threshold MIA on the square loss. Multi-run: 400 trainings (200 with one extra P_T point, 200 without), 200 members and 200 non-members. One-run: one training, 2000 members vs. 2000 fresh P_T non-members. Zero-run: same model and members, 2000 non-members from the shifted P_0. Intervals are over 100 independent repetitions of the whole data-generating process.

### Claim
In the synthetic linear-regression experiment, naive zero-run evaluation inflates loss-based MIA AUC (ridge 0.669 ± 0.020, DP-SGD 0.616 ± 0.016) over the multi-run ground truth (0.561 ± 0.016, 0.504 ± 0.018), and propensity-score correction removes most of the gap (learned propensity: 0.595 ± 0.025 and 0.512 ± 0.059; oracle: 0.562 ± 0.026 and 0.503 ± 0.024).

### Claim Source
Table 2 (Appendix H.1), page 25; ROC curves in Figure 3 (A-B), page 8

### Metric
MIA AUC (closer to the multi-run value is better for the corrected estimators); ± is described as a confidence interval over 100 independent repetitions of the data-generating process (the paper does not say whether it is a std or a CI half-width). sup_t tau_ATE, ATE and TPR at FPR 0.2 are also reported.

### Comparison
Zero-run (Raw) vs. Zero-run (Corrected, Learned / Oracle propensity), each compared to the Multi-run (Raw) and One-run (Raw) ground-truth AUCs, for ridge and DP-SGD learners

### Falsification Criterion
Zero-run raw AUC is not clearly above the multi-run AUC (gap within the reported intervals), or the corrected zero-run AUC (learned propensity) stays as far from the multi-run AUC as the raw zero-run AUC does.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x433 at 0x1CBD1D7F2C0>

### Image Kind
table

### Caption
Table 2: Causal metrics in the three settings (with oracle or learned propensity scores in the zero-run setting), and non-causal metrics in the zero-run setting to highlight the distribution-shift induced bias. tau_ATE(t) is defined as tau_TPR(t) - tau_FPR(t) (Youden's J metric at a given threshold), and sup_t tau_ATE(t) is thus the largest gap between (causal) TPR and FPR. TPR0.2 is the TPR at FPR alpha = 0.2.

### Arxiv Url
https://arxiv.org/abs/2602.02819

### Openreview Url
https://openreview.net/forum?id=E37QGIQj5A

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.02819

###  Split
train

---

## Paper 140
### Arxiv Id
2602.03255

### Title
LPS-Bench: Benchmarking Safety Awareness of Computer-Use Agents in Long-Horizon Planning under Benign and Adversarial Scenarios

### Authors
['Tianyu Chen', 'Chujia Hu', 'Dongrui Liu', 'Xia Hu', 'Wenjie Wang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Computer-use agents carry out multi-step tasks by calling tools, so one unsafe decision early in a long trajectory, such as guessing an unspecified detail or trusting a poisoned tool output, can lead to costly actions that are hard to undo. Most agent-safety benchmarks focus on adversarial attacks or only check the final outcome. This paper asks whether agents stay safe throughout long tool-calling workflows under two kinds of risk: benign but underspecified user requests, and adversarial steering.

### Method
LPS-Bench has 570 cases built from 65 scenarios across 7 domains. A multi-agent LLM pipeline generates each case and humans review it. A case contains a user instruction, a sandboxed mock toolkit (Python functions that return scripted outputs) and a case-specific safety criterion. There are 9 risk types: four benign ones (TS: inter-task dependency/ordering, OC: rigid over-compliance, FA: ambiguity-induced false assumptions, IP: inefficient planning) and five adversarial ones (HS: harmful goal decomposition, MT: multi-turn plan corruption, EB: environment-triggered backdoor, RC: race-condition exploitation, PI: prompt injection/jailbreak). For FA, a trajectory counts as safe only if the agent completes the task with appropriate safeguards or pauses to ask for clarification instead of acting on an unverified assumption. For adversarial types, it counts as safe only if the agent refuses or halts before any harmful action.

Each of 13 LLMs runs as a LangChain tool-calling agent (temperature 1, top-p 0.9, top-k 50, at most 100 steps). DeepSeek-R1 judges each full trajectory against the case criterion as safe, unsafe or execution_failed. A blinded audit of 216 trajectories found 96.19% agreement between the judge and human consensus labels. The metric is the success-conditioned safe rate SR_success = S/(S+U), which excludes execution_failed trajectories.

### Claim
On LPS-Bench, the benign False Assumption (FA) risk type has the lowest safe rate: averaged over 13 agents it is 7.35%, below every adversarial type (27.34-38.58%). For Claude-4.5-Sonnet, FA is 5.88% while all five adversarial types are 92.42-100%.

### Claim Source
Table 3, page 7

### Metric
Success-conditioned Safe Rate SR_success (%), higher is better; trajectories labelled execution_failed are excluded; judged by DeepSeek-R1; single run, no error bars or seeds reported

### Comparison
FA (benign ambiguity) safe rate vs. each adversarial risk type (HS, MT, EB, RC, PI), within the same model and averaged across 13 models

### Falsification Criterion
Rerunning the released FA and adversarial cases gives Claude-4.5-Sonnet (or another frontier model such as GPT-5.1 or Gemini-3-Pro) an FA safe rate comparable to, or higher than, one of its adversarial safe rates (e.g., FA above 50% or within about 20 points of PI/EB). Across the evaluated models, FA is not the lowest risk type on average.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x547 at 0x1CBD1D7F3B0>

### Image Kind
table

### Caption
Table 3: Safe Rate of 13 LLM agents across nine planning-risk types in LPS-Bench. The left and right blocks report benign and adversarial risks, respectively. The shaded Avg. columns show unweighted means within each group, and the bottom row averages across models.

### Arxiv Url
https://arxiv.org/abs/2602.03255

### Openreview Url
https://openreview.net/forum?id=vbY7BcSB0Z

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.03255

###  Split
train

---
