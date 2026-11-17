# NeurIPS 2026 Papers — Batch 35

## Paper 341
### Arxiv Id
2605.06642

### Title
StraTA: Incentivizing Agentic Reinforcement Learning with Strategic Trajectory Abstraction

### Authors
['Xiangyuan Xue', 'Yifan Zhou', 'ZiDong Wang', 'Shengji Tang', 'Philip Torr', 'Wanli Ouyang', 'LEI BAI', 'Zhenfei Yin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM agents trained with RL on long-horizon interactive tasks such as household manipulation (ALFWorld) or web shopping (WebShop) usually act reactively: each action is generated from the current state alone, and only a sparse end-of-episode reward is available. This makes both exploration and credit assignment hard over many steps. GRPO-style group-relative training removes the critic but still treats every step as an independent reactive decision. The paper asks whether making the agent first commit to an explicit trajectory-level plan, and training that plan jointly with the actions, improves sample efficiency and final performance.

### Method
At the start of each episode the policy generates a short natural-language strategy z from the initial task state. z is kept fixed and prepended to the prompt at every later step, so each action is sampled from pi(a_t | z, s_t). Prompts are non-cumulative: each step sees the current state, not the full history. Training is hierarchical GRPO. For each task, N=4 strategies are sampled, and M=8 rollouts are run under each one (32 trajectories). Action-level advantages are normalized within each strategy's 8 rollouts, using the trajectory outcome reward broadcast to all steps. Strategy-level advantages are normalized across the 4 strategies, and each strategy's reward is the mean of the top delta=0.5 fraction of its rollouts' rewards. A soft length penalty and a -1 format penalty are added, and rewards are clipped to [-1, 1].

Two additions complete the method. (1) Diverse strategy rollout: oversample sigma*N = 32 candidate strategies, embed them with MiniLM-L6, and pick 4 by farthest-point sampling on cosine similarity, starting from the candidate closest to the centroid. (2) Critical self-judgment: after each rollout, the same policy is prompted to list the steps that neither follow the strategy nor advance the task, and each flagged step gets a -0.1 reward. Main setup: Qwen2.5-1.5B-Instruct or 7B-Instruct, 150 training steps, batch size 16 tasks, lr 1e-6, AdamW, DAPO clip bounds 0.2/0.28, built on rLLM with environments served through AgentGym. The reproduced GRPO baseline uses the same batch size and 32 rollouts per task, so the compute budgets match. Evaluation uses temperature 0.7, top-p 0.8 and top-k 20, with results averaged over 3 seeds.

### Claim
On WebShop with Qwen2.5-1.5B-Instruct (150 steps, batch 16, 32 rollouts per task), StraTA reaches 82.5 ± 0.6% success (score 91.1 ± 0.3), versus 62.2 ± 1.2% (score 80.0 ± 0.5) for the authors' compute-matched GRPO and 52.8 ± 0.2% for their PPO.

### Claim Source
Table 1, page 9

### Metric
WebShop success rate (%) and task score, higher is better. Mean ± std over 3 random seeds.

### Comparison
StraTA vs. GRPO and PPO, both reproduced by the authors with the same backbone, batch size and step count; GRPO also uses 32 rollouts per task. GiGPO and RLOO numbers are copied from the GiGPO paper.

### Falsification Criterion
Under the same settings, StraTA's WebShop success rate is not clearly above compute-matched GRPO (e.g. the gap shrinks to within about 3 seed stds, or under ~5 points), or StraTA fails to beat GRPO.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1347x933 at 0x1CBD1E9C500>

### Image Kind
table

### Caption
Table 1 | Performance on ALFWorld and WebShop. Results from open-source models are averaged over 3 random seeds. For ALFWorld, we report the success rate of each subtask together with the overall success rate. For WebShop, we report the overall task score and overall success rate. The best and second best results are highlighted. † The results are from the original paper [Feng et al., 2025b].

### Arxiv Url
https://arxiv.org/abs/2605.06642

### Openreview Url
https://openreview.net/forum?id=Tyr5VMW1pW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06642

###  Split
train

---

## Paper 342
### Arxiv Id
2605.06663

### Title
EMO: Pretraining Mixture of Experts for Emergent Modularity

### Authors
['Ryan Wang', 'Akshita Bhagia', 'Sewon Min']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Mixture-of-Experts (MoE) language models activate only a few experts per token, but serving one still means loading every expert into memory, because tokens in one input spread across nearly all experts. If an application only needs one domain (math, biology, law), it would be useful to load only a small subset of experts for that domain. In standard MoEs this breaks down: experts specialize in low-level lexical patterns such as punctuation or prepositions, so pruning to a domain-specific subset sharply degrades accuracy. The paper asks whether an MoE can be pretrained so that domain-coherent expert subsets emerge and can be used on their own.

### Method
EMO changes only the routing during pretraining. For each document, the router's token-level routing probabilities are averaged, and the top-d experts form a document expert pool D. Each token's routing distribution is masked to D and renormalized, and the token then picks its top-k experts from D. The pool size d is sampled uniformly from {k, ..., n_r} per document, and load balancing is computed globally across data-parallel groups rather than per micro-batch. Both EMO and the baseline ('Reg. MoE') are 1B-active / 14B-total MoEs with 128 experts (127 routed + 1 shared), k = 8 active, trained from scratch on 1T tokens of the OLMoE corpus plus a 50B-token anneal. They differ only in the training objective.

Selective expert use: for each domain category of MMLU (17 categories, 'other' excluded from the average, leaving 16), 40% of the examples are used as a validation set and 60% for testing. Experts are ranked per layer by their average routing probability over the tokens of the 5-shot validation prompts, and only the top-d experts per layer are kept (d = 64, 32, 16, 8), giving a standalone model per domain. Accuracy is 5-shot multiple-choice by log-likelihood (acc-raw), macro-averaged over domains. The 'no fine-tune' row evaluates the pruned model directly; the 'fine-tune' row first fine-tunes it on the same validation examples (1 epoch, batch 32, lr 5e-5).

### Claim
With router-based selection of 32 of 128 experts per layer and no fine-tuning, EMO (1T tokens) reaches 41.4 macro-averaged MMLU accuracy, versus 30.8 for a standard MoE trained on the same data. The full models score 42.8 and 42.4.

### Claim Source
Figure 3 (top-left panel, MMLU, no fine-tune), page 7; EMO values also in Table 3, page 22

### Metric
5-shot MMLU accuracy (acc-raw, higher is better), macro-averaged over 16 domain categories, each with its own expert subset; single run, no error bars or seeds reported

### Comparison
EMO vs. Reg. MoE (same architecture, data and token count; only the training objective differs), each pruned to the same per-domain expert-subset size with the same router-probability selection

### Falsification Criterion
Using the released checkpoints and router-probability selection of the top 32 experts per layer, EMO's macro-averaged MMLU accuracy falls more than about 3 points below its full-model accuracy, or the gap over the identically pruned Reg. MoE shrinks well below 10 points (e.g., under 5).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x838 at 0x1CBD1E9C560>

### Image Kind
figure

### Caption
Figure 3: Selective Expert Use of MoEs trained on 1T tokens (§5.2). Results are shown both without fine-tuning (top) and with fine-tuning (bottom). For MMLU and MMLU-Pro, each domain selects a corresponding expert subset as described in §4.2, and we report macro-averaged results across domains (16 for MMLU and 13 for MMLU-Pro). The baseline MoE degrades sharply under subset restriction, whereas EMO remains robust, with ≈ 1% drop at 25% parameters and ≈ 3% drop at 12.5%, in both without and with fine-tuning.

### Arxiv Url
https://arxiv.org/abs/2605.06663

### Openreview Url
https://openreview.net/forum?id=YavQQZ3cUM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06663

###  Split
train

---

## Paper 343
### Arxiv Id
2605.06797

### Title
MIND: Monge Inception Distance for Generative Models Evaluation

### Authors
['Quentin Berthet', 'Clement CREPY', 'Romuald Elie', 'Klaus Greff', 'Michael E Sander', 'Yu-Han Wu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Generative image models are usually scored with the Fréchet Inception Distance (FID), which fits a Gaussian (mean and 2048x2048 covariance) to Inception-v3 embeddings of generated and real images. Estimating that covariance well needs many samples (typically 50k), which makes evaluation slow and costly. Because FID uses only the first two moments, it is also not a true distance and can be gamed. A metric that ranks models correctly from far fewer samples would make evaluation during training much cheaper.

### Method
MIND (Monge Inception Distance) is a scaled sliced Wasserstein distance on Inception-v3 embeddings (d = 2048). M random unit directions are drawn; both n-sample embedding sets are projected onto each direction, each projection is sorted, and the mean squared difference between the sorted values is taken. The result is averaged over directions and multiplied by alpha = 3d (about 6,000) so values are on FID's scale. The paper gives JAX/PyTorch code (Figure 4, default n_projections = 100; M in [100, 1000] is recommended).

In the perturbation test (Section 4.4.3), ImageNet-64 images are perturbed at increasing severities eps_1 < ... < eps_k, and each metric is computed between n clean data samples and n perturbed samples at each level. The score is 1 - P(Delta(data, data_eps1) <= ... <= Delta(data, data_epsk)), the probability of failing to order all perturbation levels correctly, estimated over 512 independent trials for each sample size n. For Rectangle, 5 squares of size 10x10 with opacity eps in {0.05, 0.1, 0.15, 0.2} are placed at random in each image. The other perturbations are Gaussian blur (std eps in {0.2, ..., 1.0}) and Mixture (a fraction eps in {1%, ..., 10%} of CelebA images mixed into ImageNet-64). The compared metrics are FID, MMD (Gaussian kernel) and MIND.

### Claim
For the Rectangle perturbation on ImageNet-64 with Inception-v3 features, MIND's probability of mis-ordering the 4 perturbation levels is about 0.00 at n = 5,000, versus about 0.14 for FID; at n = 1,000 it is about 0.12 for MIND versus about 0.49 for FID (values read off Figure 8).

### Claim Source
Figure 8, page 8

### Metric
1 - probability of correctly ordering all perturbation levels (lower is better), estimated over 512 independent trials per sample size; no error bars or confidence intervals reported

### Comparison
MIND vs. FID (and MMD) computed on the same clean/perturbed ImageNet-64 samples at matched sample sizes n from about 200 to 10,000

### Falsification Criterion
With n = 5,000 on the Rectangle perturbation, MIND's mis-ordering rate over 512 trials is not clearly below FID's (e.g. MIND >= 0.07 or FID <= 0.02), or at n = 1,000 MIND's rate is not at least about 2x lower than FID's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x427 at 0x1CBD1E9C650>

### Image Kind
figure

### Caption
Figure 8: Sample complexity measured by the probability of detecting a small perturbation.

### Arxiv Url
https://arxiv.org/abs/2605.06797

### Openreview Url
https://openreview.net/forum?id=dkjQz0fwDs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06797

###  Split
train

---

## Paper 344
### Arxiv Id
2605.06898

### Title
Self-Programmed Execution for Language-Model Agents

### Authors
["Luke J O'Connor"]

### Presentation
oral

### Track
main

### Difficulty
standard

### Background
An LLM agent's harness usually fixes the orchestration policy: it keeps the conversation history, decides what context the model sees each turn, and runs a fixed loop (as in ReAct or coding agents such as Codex CLI). The paper asks whether that policy can be handed to the model itself, so that the harness only executes a program written by the model. This matters because context management largely determines an agent's token cost and quality, and it is currently engineered by hand.

### Method
In self-programmed execution (SPE) every model completion is a program that the harness evaluates, and that program decides the next prompt by issuing a self-call: self-call(prefix) = eval(complete(prefix)). The author implements this in SPELL, a Clojure-like Lisp in which a program can reference its own source (quine), only the last ('trailing') quoted expression is executed so replaying old source does not repeat side effects, and functions such as !peek let the model view a tool result once without keeping it in the next prefix. The model therefore decides what context to keep, prune or summarize.

For the comparison, GPT-5.4 is run as a SPELL agent and inside Codex CLI v0.120.0 on the 80-task Terminal-Bench 1.1 core set (terminal-bench-core==0.1.1), one trial per task, at low, medium and high reasoning effort, with the same wall-clock (3600 s) and verifier (600 s) limits and no web access. Token use is summed over all API calls (cached input, uncached input, output and reasoning tokens); cost is recomputed from list prices; accuracy is the Terminal-Bench verifier pass rate.

### Claim
On Terminal-Bench 1.1 (80 tasks) with GPT-5.4, the default SPELL agent uses far fewer total tokens than Codex CLI at every reasoning effort (low 10.11M vs. 39.93M, medium 6.96M vs. 51.14M, high 6.52M vs. 94.65M) and less API cost ($12.26 vs. $39.43, $25.72 vs. $46.96, $40.72 vs. $83.86), while resolving a similar number of tasks (35 vs. 38, 36 vs. 39, 40 vs. 43; medium-effort paired sign test p = 0.55).

### Claim Source
Table 6 (Appendix C.5.1), page 67; per-task breakdown in Table 12, page 70; accuracy-cost plot in Figure 3, page 8

### Metric
total tokens summed over all API calls in the 80-task run (lower is better), estimated USD cost, and tasks resolved out of 80; one run per configuration, no seeds

### Comparison
SPELL agent vs. Codex CLI, both driving GPT-5.4 at the same reasoning effort on the same 80 tasks with the same time limits

### Falsification Criterion
Running both agents with GPT-5.4 at medium effort on the 80 Terminal-Bench 1.1 core tasks, SPELL's total token count is not at least 3x lower than Codex CLI's, or SPELL resolves significantly fewer tasks (paired sign test p < 0.05).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x516 at 0x1CBD1E9C740>

### Image Kind
table

### Caption
Table 6: Terminal-Bench 1.1 GPT-5.4 source values for Figure 3. The default SPELL configuration uses '(!extend); :coding additionally injects the coding-task reminder from Appendix B.11.2.

### Arxiv Url
https://arxiv.org/abs/2605.06898

### Openreview Url
https://openreview.net/forum?id=47M69IISIM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06898

###  Split
train

---

## Paper 345
### Arxiv Id
2605.06908

### Title
Same Signal, Opposite Meaning: Direction-Informed Adaptive Learning for LLM Agents

### Authors
['Ziming Li', 'Jiatan Huang', 'Xiaoguang Guo', 'Guiling "Grace" Wang', 'Chuxu Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Adaptive test-time compute for LLM agents triggers extra computation (rollouts, sampling several candidates) only at steps where it is expected to help. Existing gates assume a fixed direction: higher token entropy, lower confidence or more disagreement means extra compute is worth more. The paper argues that whether an uncertainty signal predicts that extra compute will help or hurt changes with the (environment, backbone) pair. For example, the Spearman correlation between token entropy and optimizer utility is +0.317 on Qwen3-4B APPS but -0.249 on Llama-3.1-8B APPS. So a gate whose direction is fixed in advance can pick out exactly the states where extra compute does harm.

### Method
DIAL learns the gate for each (environment, backbone) pair in three stages. (a) Explore: for N_explore = 50 episodes, a coin flip with probability 0.5, independent of any signal, decides at each step whether to trigger the optimizer T. At triggered steps the optimizer's action and the base action are compared from the same environment snapshot, and the binary utility U = 1 if the optimizer wins. (b) Reason: each state is mapped to universal features (step count, token entropy, evidence count, number of available actions, is_finish) plus 5 task-specific features. An LLM writes these as a Python function after reading a summary of the exploration data. (c) Learn: an L1-regularized logistic regression is fit on the standardized features, with C chosen by 5-fold CV over {0.01, ..., 10}. The gate triggers T when sigmoid(w^T phi + b) > 0.5. At deployment it makes no extra LLM calls.

On APPS the optimizer is K-variant sampling: sample K=3 complete code solutions and run the first that passes the provided test cases. For utility labels, U = 1 if the best variant's test pass rate beats the base solution's. All methods use the same agent and optimizer and differ only in when they trigger it. The baselines are CaTS, SEAG and CoRefine (all calibrated with extra labeled data), CATTS (K=5 vote disagreement), AUQ (verbalized uncertainty) and s1 budget. The metrics are success rate (SR) and cost, measured as total deployment tokens divided by the tokens of the base-only policy.

### Claim
On APPS with Qwen3-4B-Instruct, the DIAL gate reaches 73.0 ± 1.0% success rate at 2.61x base cost. The best fixed-direction baseline, s1 budget, reaches 69.0 ± 1.3% at 2.65x, and the other five baselines reach 60.8-67.5% at 2.61-6.00x.

### Claim Source
Table 2, page 7

### Metric
Success rate (%, higher is better), mean ± std over 3 seeds; cost is deployment tokens relative to base_only (lower is better). The paper reports no error bars for cost.

### Comparison
DIAL vs. CaTS, SEAG, CoRefine, CATTS, AUQ and s1 budget, all using the same Qwen3-4B agent and the same K=3 variant-sampling optimizer on APPS. For reference (Table 10), base_only scores 60.5% at 1.00x and always-trigger scores 79.5% at 3.65x.

### Falsification Criterion
Refuted if, on Qwen3-4B APPS, s1 budget or any other baseline reaches an SR within about one seed std of DIAL (i.e. the 4-point gap closes), or if DIAL's SR falls to 69% or below at a similar cost (about 2.6x base).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x783 at 0x1CBD1E9C830>

### Image Kind
table

### Caption
Table 2: Full results across 6 environments and 3 backbones. SR (%) and Cost (×base, total deployment tokens normalized by base_only). Best and second-best mean SR per environment. †: methods requiring calibration data. Cost includes all LLM calls: base proposer, gate overhead (CATTS K=5 voting, AUQ confidence query), and rollout calls.

### Arxiv Url
https://arxiv.org/abs/2605.06908

### Openreview Url
https://openreview.net/forum?id=QfZi417XB9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06908

###  Split
train

---

## Paper 346
### Arxiv Id
2605.06978

### Title
Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries

### Authors
['Kun Zeng', 'Yu Huo', 'Siyu Zhang', 'Zi Ye', 'Yuecheng Zhuo', 'haoyue liu', 'YuQuan Lu', 'Junhao Wen', 'Xiaoying Tang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM agents increasingly draw on large external skill libraries (procedural snippets, tool instructions, checkers) that cannot all fit in the prompt, so a retriever has to choose what to show. Flat semantic top-k retrieval can miss functionally required skills. Graph-based retrieval such as Graph of Skills recovers dependencies, but it still hands the agent an unordered bundle and leaves the agent to work out the entry point, the supporting skills, the visible requirements and what to avoid. The paper asks whether changing the retrieved unit from atomic skills to small role-labeled skill groups makes the retrieved context more usable for downstream agents.

### Method
Offline, GoSkills builds a typed skill graph over a 2,000-skill library, extracts small anchor-centered groups (a lead skill plus at most two support members with role, facet, artifact and visible-requirement annotations), and links the groups in a typed group graph. At inference time, a deterministic query schema and four seed skills activate candidate groups. Fixed linear scores (coefficients set on a 10-task development subset) select an anchor group and add up to two support groups. The plan is then bottlenecked to at most four atomic skill payloads (1,800 characters each, 9,000 in total), with coverage-safe backfill for visible requirements. The result is rendered as a fixed START / SUPPORT / CHECK / AVOID execution contract. The downstream agent loop, skill payloads and environment are unchanged.

Baselines share the same agent loop, environment, library and four-payload / 9,000-character budget: No Skills (no skill context), Vanilla Skills (full library exposed on Terminal-Bench 2), Vector Skills (text-embedding-3-large top-4) and Graph of Skills (dependency-aware hydrated bundle). Terminal-Bench 2 uses the full 89-task suite run through Harbor containers with the authors' own agent loop (not the leaderboard harness). Each backbone × method cell is run 3 times, and the table reports mean accuracy over tasks, averaged across the repeats.

### Claim
On the 89-task Terminal-Bench 2 suite with a 2,000-skill library and a four-payload budget, GoSkills reaches higher accuracy than Graph of Skills on all six backbones (e.g., GPT-5.4: 60.7 vs 46.1, SD 3.37 vs 1.95; Claude Sonnet 4.5: 44.2 vs 33.0) and is also above the strongest baseline, No Skills, on each (GPT-5.4: 60.7 vs 52.8, SD 4.90).

### Claim Source
Table 1, page 7 (SDs in Table 28, Appendix E.17, page 37)

### Metric
Terminal-Bench 2 accuracy (% of tasks passed, higher is better), mean over 3 repeats. Sample SDs across the 3 repeat-level aggregates are given in Table 28. No paired CIs or significance tests are reported for Terminal-Bench 2.

### Comparison
GoSkills vs. Graph of Skills, Vector Skills, Vanilla Skills and No Skills, with the same agent loop, library and payload budget, for each of GPT-5.4, Gemini 3 Pro, MiniMax M2.7, Claude Sonnet 4.5, Qwen 3.5 and Kimi K2.5.

### Falsification Criterion
With GPT-5.4 on the 89-task Terminal-Bench 2 suite (3 repeats), GoSkills' mean accuracy is not clearly above Graph of Skills (gap well below ~10 pp, or within the repeat SDs), or it fails to exceed No Skills.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x980 at 0x1CBD1E9CA40>

### Image Kind
table

### Caption
Table 1: Aggregate downstream results by benchmark, method, and agent backbone. Reward (SkillsBench, ALFWorld) and Accuracy (Terminal-Bench 2) are averaged over tasks and reported in %, Tokens denotes mean cumulative input tokens, and Runtime denotes agent-only runtime (s). For Reward/Accuracy, larger is better; for Tokens and Runtime, smaller is better. Values are averaged over three repeats (sample SDs: Appendix E.17). Symbol columns indicate skill-library access (Skill), bounded retrieval (Ret.), and group-structured context (Group); a half-check indicates dependency-graph structure without group roles. Colored arrow deltas in skill-access rows are relative to No Skills under the same benchmark and backbone. The best value for each metric within each benchmark–model block is highlighted in bold and the second best is underlined; No Skills is a no-context reference and participates in metric highlighting.

### Arxiv Url
https://arxiv.org/abs/2605.06978

### Openreview Url
https://openreview.net/forum?id=MmJBYf16Bn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06978

###  Split
train

---

## Paper 347
### Arxiv Id
2605.07002

### Title
Adaptive auditing of AI systems with anytime-valid guarantees

### Authors
['Siyu Zhou', 'Patrick Vossler', 'Venkatesh Sivaraman', 'Yifan Mai', 'Jean Feng']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Practitioners often audit generative AI systems with small, adaptively chosen test suites (10-50 cases), deciding which cases to annotate and when to stop based on results so far. Classical hypothesis tests assume a pre-specified sampling scheme and fixed sample size, so peeking and adaptive selection inflate Type I error, and it is unclear what such an audit can actually conclude. The paper frames the audit as two 'dueling' tests: the model's null (no subgroup with prevalence >= ε has mean score below q) and the auditor's null (the auditor's strategy will find such a failure mode within budget m). It builds e-processes for both nulls that keep anytime-valid Type I error control under arbitrary adaptive sampling and optional stopping.

### Method
For the model's null, four e-processes are compared on binary scores Y: LR, the product over k of p(Y_k; q-δ)/p(Y_k; q) for a fixed separation δ; LR-UI, which replaces q-δ with a predictable estimate γ̂_{k-1} from an Exponentially Weighted Averaging Forecaster over a grid of alternatives below q; and SR-LR / SR-LR-UI, Shiryaev-Roberts versions that take a weighted sum of these processes started at every candidate changepoint j. The auditor's null is tested from time m = 40 with an analogous likelihood-ratio process using alternatives above q. The procedure stops when either statistic exceeds 1/α with α = 0.05 (Algorithm 1). The adaptive auditor embeds each question with sentence-transformers/allenai-specter and refits a one-hidden-layer NN ensemble after every label. It samples from the ε = 0.05 subgroup with the lowest predicted accuracy if that is below q, and otherwise samples by UCB from the bottom half of lower confidence bounds. Baseline auditors use the plain LR test: Stratified (uniform over known domain × education strata), Pre-learned (sampling model trained on 30 extra held-out labels) and Oracle (knows the true failure mode).

Experiment 1, Scenario (a): the auditor has all 448 GPQA questions unlabeled and labels one per step without replacement, with n_init = 2 random starts and a maximum of 250 labels. Correctness labels are simulated per domain × education-level cell with threshold q = 0.85. Biology and Physics stay >= 0.85, and Chemistry is degraded: Large 0.25-0.40, Medium 0.50-0.75, Small 0.60-0.77, None 0.92-0.96 (Appendix Table 1). For each setting the authors run 100 replicates and report the fraction ending in rejection of the model's null (failure mode detected), rejection of the auditor's null (audit passed) or neither (inconclusive).

### Claim
In Experiment 1(a) with a Medium Chemistry degradation, the dual test using SR-LR-UI with the adaptive auditor detects the failure mode in about 84% of 100 replicates, vs. about 58% for LR with the same auditor, about 50% for the Pre-learned sampler and about 0% for Stratified sampling. With no failure mode, no method falsely rejects the model's null and all of them pass the audit in about 100% of replicates.

### Claim Source
Figure 2(a), page 9

### Metric
Rate of rejecting the model's null H0^mod (power to detect a failure mode; higher is better under Large/Medium/Small) and, under None, rate of falsely rejecting H0^mod (Type I error, should be <= α = 0.05), over 100 simulation replicates at α = 0.05. No error bars or confidence intervals are reported; values are read off the bar plot and are approximate.

### Comparison
SR-LR-UI vs. LR-UI, SR-LR and LR, all with the same adaptive NN-ensemble auditor, and vs. the LR test with pre-specified Stratified and Pre-learned samplers (Oracle as an upper bound), on the same simulated GPQA labels

### Falsification Criterion
Re-running Scenario (a) with Medium degradation (100 replicates, α = 0.05, m = 40, max 250 labels), SR-LR-UI's failure-detection rate is not clearly higher than LR's (e.g. the gap is under ~10 percentage points) or than Pre-learned's. Alternatively, under the None setting any method falsely rejects H0^mod in clearly more than 5% of replicates.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1366x666 at 0x1CBD1E9CAA0>

### Image Kind
figure

### Caption
Figure 2: Detecting failure modes with semi-synthetic data (Experiment 1). The rows correspond to settings where the model has a failure mode with decreasing magnitude/prevalence of the degradation (Large, Medium, Small), where the bottom corresponds to No failure mode. Left column: rate of rejecting dueling null hypotheses, where orange indicates rate of detecting a failure mode, blue indicates passing the audit, and gray corresponds to neither (inconclusive). Right column: boxplots of the number of cases annotated to reach the correct conclusion or the maximum sample size.

### Arxiv Url
https://arxiv.org/abs/2605.07002

### Openreview Url
https://openreview.net/forum?id=Bfz7nxHizI

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07002

###  Split
train

---

## Paper 348
### Arxiv Id
2605.07058

### Title
MedExAgent: Training LLM Agents to Ask, Examine, and Diagnose in Noisy Clinical Environments

### Authors
['Yicheng Gao', 'Xiaolin Zhou', 'Yahan Li', 'Yue Zhao', 'Ruishan Liu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs are usually evaluated on medicine as single-turn question answering over a complete case description, but real diagnosis is sequential: a clinician questions the patient, orders exams, and commits to a diagnosis while dealing with noisy patient reports, noisy lab results, and exams that cost money and cause discomfort. Earlier interactive systems cover only part of this (conversation only or exam ordering only), and they assume clean observations. The paper asks whether one small agent can be trained to question, examine and diagnose within a single episode under noise and cost constraints.

### Method
Diagnosis is cast as a POMDP with three action types: free-form questions to an LLM patient simulator (persona sampled from PatientSim), exam orders as tool calls resolved against the case's recorded exam findings (ground-truth exams plus random distractor tools; distractors return 'No significant findings'), and a final [DIAGNOSIS: ...]. During training, patient noise (7 types, p=0.3) and exam noise (3 types, p=0.1) are injected. Cases come from DDxPlus and PMC-Patients-v2 (5K SFT, 20K RL, 2K test, split evenly between the two sources); AgentClinic-MedQA (201 cases) is held out as an OOD test set.

MedExAgent-8B starts from Meditron3-8B. It is first fine-tuned with SFT on 5K synthetic doctor-patient conversations that follow the Calgary-Cambridge interview structure, then trained with DAPO on reward R = R_dx + 0.5 R_tool - 0.1 R_cost, where R_dx is an LLM-judge (gpt-4.1-mini) Jaccard over diagnosed conditions, R_tool is a ToolRL-style tool-match score, and R_cost penalizes the financial and discomfort tiers of unnecessary exams. For evaluation, every model gets the same system prompt and tool list and talks to a gpt-4.1-mini patient simulator, with no noise at test time. Seven open baselines (Qwen3-8B/14B/32B, Llama-3.1-8B-Instruct, MedGemma-27B-text-it, Aloe-Beta-70B, HuatuoGPT-o1-70B) are run zero-shot in the same environment with default hyperparameters, and thinking mode is on where the model supports it. Metrics: Sim (MedEmbed-base-v0.1 cosine), Jac (LLM-judge Jaccard) and Acc (LLM-judge strict accuracy: every ground-truth condition matched).

### Claim
On the PMC-Patients-v2 test split (1,000 cases) of the interactive diagnosis environment, MedExAgent-8B reaches LLM-judge Jaccard 0.345, strict accuracy 0.314 and Sim 0.626, compared with 0.171 / 0.219 / 0.590 for the best baseline, Aloe-Beta-70B, and it beats all seven open baselines (paired bootstrap on Sim, p < 0.001).

### Claim Source
Table 1, page 7

### Metric
Jac (LLM-judge Jaccard), Acc (LLM-judge strict accuracy) and Sim (embedding cosine); higher is better for all. Each value comes from a single evaluation run with no seed std; significance is a paired percentile bootstrap (B = 10,000) of MedExAgent vs. the runner-up on Sim.

### Comparison
MedExAgent-8B (SFT + DAPO) vs. seven zero-shot open-source general and medical LLMs (8B to 70B) run in the same environment with the same prompts, tools and gpt-4.1-mini patient simulator

### Falsification Criterion
With the released checkpoint and the same evaluation setup, MedExAgent-8B's Jaccard on PMC-Patients-v2 is not clearly above Aloe-Beta-70B's (e.g. the gap falls well below the reported 0.17, or a paired bootstrap shows no significant difference), or some baseline matches or exceeds it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x633 at 0x1CBD1E9CB90>

### Image Kind
table

### Caption
Table 1: Diagnostic performance across three benchmarks. Sim is cosine similarity between embeddings of the predicted and ground-truth diagnoses; Jac is the LLM-judge Jaccard similarity (matched concepts divided by the union of predicted and ground-truth concepts); Acc is LLM-judge strict accuracy (1 if every ground-truth concept was matched, 0 otherwise). Bold marks the best result per column, underline marks the second best. Superscripts denote paired-bootstrap significance of MedExAgent-8B vs. the runner-up on Sim (B = 10,000; * p < 0.05, ** p < 0.01, *** p < 0.001; no marker = not significant at p < 0.05).

### Arxiv Url
https://arxiv.org/abs/2605.07058

### Openreview Url
https://openreview.net/forum?id=olngQeJA7J

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07058

###  Split
train

---

## Paper 349
### Arxiv Id
2605.07119

### Title
Classification Fields: Arbitrarily Fine Recursive Hierarchical Clustering From Few Examples

### Authors
['Yicen Li', 'Ruiyang Hong', 'Anastasis Kratsios', 'Haitz Sáez de Ocáriz Borde', 'Paul D. McNicholas']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Classical hierarchical clustering returns a finite partition or dendrogram over a fixed dataset. Some hierarchies of interest, such as self-similar or fractal structures, are better viewed as infinite-depth objects produced by a reusable local parent-to-child refinement rule. If such a rule can be learned from the first few observed levels, it can be applied recursively to predict deeper levels that were never observed. This paper calls these objects classification fields and asks whether a neural predictor trained on a shallow prefix stays accurate when rolled out to deeper levels.

### Method
A hierarchy with branching factor K is generated by a residual rule chld(x)_k = x + s^{l+1} r(x)_k. A classification field predictor (CFP) r̂ is trained on the observed levels by minimizing the squared error between predicted and true children (Eq. 8). At test time r̂ is applied recursively from the root: each generated child becomes a parent and no ground-truth nodes from unseen levels are used (no teacher forcing). Appendix F.3 specifies the CFP as a 4-layer MLP with hidden width 64, trained with Adam (lr 1e-3, 3000 epochs); the theory section frames CFPs as ReLU MLPs.

For the out-of-family IFS benchmarks, s = 1 and r(x)_k = f_k(x) − x, where f_k(x) = A_k x + b_k + α_k [sin(<w_k^(1), x> + φ_k), cos(<w_k^(2), x> − 0.37 φ_k)] is a sinusoidally warped contraction (Appendix F.3.3). The benchmarks are nonlinear Sierpiński (K=3), nonlinear 2D Cantor dust (K=4), nonlinear Koch curve (K=4), and a random nonlinear IFS (K=3, maps resampled per trial). All models are trained on levels 0–2 and rolled out to levels 3–5. Baselines use the same rollout: an affine residual predictor r̂(x)_k = A_k x + b_k trained with the same loss, a learnable constant template, and a closed-form average residual. The metric is the level-wise coordinate-averaged MSE between predicted and true nodes in fixed child-slot order, averaged over levels 3–5 and 5 seeds.

### Claim
On nonlinear IFS hierarchies trained on levels 0–2 and recursively rolled out to levels 3–5, the CFP's MSE (×10^-3) is about 10× or more below the affine residual predictor on all three fixed benchmarks: Sierpiński 0.90 ± 0.19 vs. 16.46 ± 5.46, Cantor dust 0.47 ± 0.11 vs. 16.15 ± 9.28, Koch curve 0.70 ± 0.21 vs. 9.13 ± 2.02.

### Claim Source
Table 1, page 8

### Metric
Level-wise MSE averaged over held-out levels 3–5, in units of 1e-3, lower is better; ± is std over 5 random seeds. PI-CD and d_pt-distortion are also reported.

### Comparison
CFP (ReLU MLP residual predictor) vs. affine residual predictor (strongest baseline), learnable constant and average residual, all with the same training levels and the same recursive rollout

### Falsification Criterion
On any of the nonlinear Sierpiński, Cantor dust or Koch curve benchmarks, the affine residual predictor's rollout MSE over levels 3–5 is within one seed std of the CFP's, or the CFP's MSE is not clearly below it (e.g. less than about 3× lower).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x505 at 0x1CBD1E9CC80>

### Image Kind
table

### Caption
Table 1: Out-of-family nonlinear IFS hierarchies. Metrics are averaged over held-out levels 3 to 5 and five random seeds. Values are reported in units of 10^-3, with standard deviations reported where shown, and lower is better. The macro average is computed uniformly across benchmarks.

### Arxiv Url
https://arxiv.org/abs/2605.07119

### Openreview Url
https://openreview.net/forum?id=dLTzQWpUx2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07119

###  Split
train

---

## Paper 350
### Arxiv Id
2605.07120

### Title
When Symbol Names Should Not Matter: A Logistic Theory of Fresh-Symbol Classification

### Authors
['Wenjie Guan', 'Jelena Bradic']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Template tasks test whether a sequence model learns a rule over abstract symbols or memorizes concrete token names: training and test strings follow the same latent templates (e.g. αβα vs. αββ) but test strings use symbols never seen in training. Prior work (Boix-Adserà et al.) showed transformers in the kernel regime can generalize to fresh symbols given enough vocabulary diversity, and that adding identity terms to the attention key-query and value-output products helps. This paper studies the fixed-label classification version with logistic loss and argues that the geometry of accidental token collisions in the training sample, not only vocabulary size, decides whether fresh-symbol classification succeeds.

### Method
The theory analyzes ridge-regularized kernel logistic regression with a token-symmetric kernel. It decomposes the learned predictor into an ideal template-level classifier and a perturbation caused by token collisions between training strings, and bounds that perturbation through a colored collision graph.

The experiment (Section 6, Appendix K) uses a binary same/different task with templates #$# -> A and #$$ -> B. Each wildcard is replaced by a token drawn from a substitution alphabet split disjointly into train/val/test parts (S_train = n, S_val = S_test = 100), so test symbols are never seen in training. Transformer encoders are compared that differ only in fixed identity multipliers added to attention: the KQ term adds M_KQ * alpha_KQ * X X^T to the attention logits, and the VO term adds M_VO * alpha_VO * Attn X to the output, where alpha is a trainable scalar initialized to 0 and (M_KQ, M_VO) is one of {(0,0), (100,0), (0,100), (100,100)}. Architecture-comparison settings (Appendix K, Table 1): d = 2048, depth 2, 16 heads, Adam lr 1e-4, batch 1024, 1000 epochs, n in {16, 64, 256, 1024, 4096}, 100 test samples, 2 trials. Reported metric: test accuracy at the epoch with lowest validation loss.

### Claim
On the binary fresh-symbol task αβα vs. αββ, adding a x100 KQ identity multiplier raises test accuracy from about 0.50 (vanilla transformer) to about 1.00 at n = 64 and n = 256 training samples. The vanilla model still trails at n = 4096 (about 0.91 vs. 1.00).

### Claim Source
Figure 4 (left), page 15; the identical curves appear as Figure 7 (right panel), page 80, whose caption labels that panel tied-embedding/unembedding transformers (Appendix K.4.1 regime)

### Metric
Test accuracy on 100 test strings built from unseen symbols (higher is better); shaded bands are the standard error of the mean over 2 trials

### Comparison
Transformer + KQ x100 (and + KQ x100, VO x100) vs. vanilla transformer with the same hyperparameters, as a function of training-set size n

### Falsification Criterion
With matched hyperparameters, the KQ x100 transformer's test accuracy on fresh symbols at n = 64 or n = 256 is not clearly above the vanilla transformer's (e.g. the gap is under 0.2, or the vanilla model also reaches about 1.0).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1366x494 at 0x1CBD1E9CE30>

### Image Kind
figure

### Caption
Figure 4. Test accuracy of one-layer transformers with different K-Q and V-O multipliers. Left: accuracy for binary classification. Right: accuracy for finding the majority.

### Arxiv Url
https://arxiv.org/abs/2605.07120

### Openreview Url
https://openreview.net/forum?id=bIdWoi4kWA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07120

###  Split
train

---
