# NeurIPS 2026 Papers — Batch 44

## Paper 431
### Arxiv Id
2605.13282

### Title
Differentiable Learning of Lifted Action Schemas for Classical Planning

### Authors
['Jonas Reiter', 'Jakob Gebler', 'Hector Geffner']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Classical planners solve huge deterministic problems quickly when they are given a symbolic domain model: predicates plus lifted action schemas (preconditions, add effects, delete effects) in STRIPS/PDDL. Writing these models by hand is costly, so a long-standing goal is to learn them from data. When traces include full states and full ground actions, symbolic learners work well. When the action arguments are not observed (only the action name is logged), the learner must figure out which objects each action acted on while also learning the schema, a problem shown to be as hard as graph isomorphism. This paper attacks that setting with gradient descent, as a step toward learning planning domains from images and action labels.

### Method
DIAS (Differentiable Induction of Action Schemas) takes transitions <s, a, s'> where s and s' are fully observed sets of ground atoms over known unary/binary predicates and a is only an action name. The transition is encoded as a graph (objects as nodes; atoms of s, plus added and deleted atoms, as typed edges; random initial node features) and passed through an R-GCN to get object keys. For each action name, M = 5 learnable query vectors attend over the keys and a rectangular Sinkhorn step gives a soft, mutually exclusive object-to-slot assignment, scaled by learnable sigmoid slot-activation weights. Per action, learnable lifted parameters give, for every predicate over slot pairs, probabilities of being a positive/negative precondition and an add/delete effect. These are grounded through the selection matrix; a soft precondition-satisfaction probability gates the effects, which predict the successor adjacency matrix. Training minimizes a BCE successor-prediction loss, plus auxiliary terms pushing toward minimal effects and maximal (slot-weighted) preconditions, combined with PCGrad so the auxiliary gradient never conflicts with prediction. After 10,000 AdamW steps, schemas are read off by thresholding at 0.5 (active slots define the arity).

Training data is a random walk on one small instance per domain (14 IPC domains), stopping when every action has at least N_min samples. Evaluation: on three larger held-out instances, 500 test states each, the successor sets under the learned and the ground-truth domains are compared for every action name. A run is sound if precision = 1, complete if recall = 1, and counted in N_sc if both. Each configuration is run for 10 seeds (new initialization, training walk and test states per seed); the auxiliary weight alpha is set per domain (Table 5).

### Claim
With action names only (no action arguments), DIAS learns sound and complete action schemas in all 10 of 10 runs for 9 of the 14 domains (Blocks-3, Delivery, Driverlog, Gripper, Miconic, N-Puzzle, Sokoban-pull, Spanner, Visitall), in 9 of 10 runs for Hanoi and Logistics, 2 of 10 for Sokoban, and 0 of 10 for Satellite and Satellite-recal.

### Claim Source
Table 1, page 8 (action names only columns)

### Metric
Per domain over 10 seeds: average successor-set precision and recall on 3 held-out larger instances (higher is better), and counts N_s, N_c, N_sc of runs with precision = 1, recall = 1, or both. No standard deviations are reported; the seed spread is captured by the counts.

### Comparison
DIAS with action names only, against (i) DIAS with full STRIPS action labels (argument selection given) and STRIPS+ labels in the same table, and (ii) the SAT-based L1 algorithm (Balyo et al., 2024), run by its authors on one DIAS training walk per domain, which recovers perfect models in 6 of 13 domains and fails (precision < 1) on Blocks-3 (0.85), Driverlog (0.35), Logistics (0.34), Spanner (0.09), Satellite and both Sokoban domains (Appendix D.3, Table 8).

### Falsification Criterion
Using the released code and the paper's per-domain settings with action names only, fewer than 10 of 10 seeds yield sound and complete schemas in any of the 9 domains listed as perfect (e.g. Driverlog, Spanner, Blocks-3), or the overall count of sound-and-complete runs across the 14 domains falls clearly below the paper's 110 of 140.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x650 at 0x1CBD1EDE3F0>

### Image Kind
table

### Caption
Table 1: Main results on IPC domains over 10 runs for three action observation variants. We report the average precision (Pr.) and recall (Re.), and the number of learned domains that are sound, complete, or sound and complete as Ns, Nc, and Nsc. Nine domains are learned perfectly in every setting. Counts with only some or zero successful runs are highlighted in orange or red, respectively.

### Arxiv Url
https://arxiv.org/abs/2605.13282

### Openreview Url
https://openreview.net/forum?id=OSDbmV3Glw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13282

###  Split
train

---

## Paper 432
### Arxiv Id
2605.13403

### Title
RotVLA: Rotational Latent Action for Vision-Language-Action Model

### Authors
['Qiwei Li', 'Xicheng Gong', 'Xinghang Li', 'Peiyan Li', 'Quanyun Zhou', 'Hangjun Ye', 'Jiahuan Zhou', 'Yadong Mu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-language-action (VLA) models are pretrained on heterogeneous robot datasets and human videos that do not share an action space. Latent action models (LAMs) address this by learning a shared action representation from pairs of consecutive video frames with an inverse-dynamics encoder and a forward-dynamics decoder. Most LAMs discretize the latent with VQ-VAE, which limits capacity, and they can collapse into simply encoding the appearance of the target frame instead of the motion between frames.

### Method
The RotVLA latent action model encodes a frame pair (frozen DINOv2 features followed by a spatial-temporal transformer) into an unconstrained 16x16 matrix, applies SoftVQ (a soft, continuous codebook mixture), and projects the result onto SO(16) with an SVD-based orthogonal projection. Training uses frame triplets (I_t, I_t+1, I_t+2): a transformer decoder reconstructs each next frame from the previous frame and its latent action (L_single), and the two latent actions are composed by matrix multiplication (z_{t+1->t+2} · z_I^{-1} · z_{t->t+1}, where z_I is an identity anchor estimated from identical frame pairs) to predict I_t+2 from I_t (L_comp), plus the SoftVQ KL term. The LAM (290M parameters) is trained for 200k steps, batch 256, on ~1700 hours of Open X-Embodiment, AGIBOT-beta, RoboMIND, RoboCOIN and Ego4D data.

For the claim used here, the frozen latent actions are evaluated on the LARY benchmark, which probes latent action representations with linear heads: regression of ground-truth robot actions (MSE, on CALVIN, VLABench, RoboCOIN, AgiBot) and classification of action categories (accuracy, on robot and human video). RotVLA is compared with the LAMs of LAPA, UniVLA, villa-X and LAPA-DINOv3. A variant RotVLA* trains the LAM only on Open X-Embodiment and RoboMIND, excluding AGIBOT-beta, RoboCOIN and Ego4D, which overlap with the benchmark.

### Claim
On the LARY linear-probing benchmark, RotVLA's SO(n) latent actions reach 70.98% average action-classification accuracy vs. 45.62% for the best prior LAM (LAPA-DINOv3), and lower action-regression MSE on all four robot datasets (e.g. CALVIN 0.30 vs. 0.50, RoboCOIN 0.43 vs. 0.82); the variant RotVLA*, trained without the overlapping datasets, still gets 59.70% accuracy and CALVIN MSE 0.38.

### Claim Source
Table 3, page 9

### Metric
Linear-probe regression MSE (lower is better) per dataset and linear-probe classification accuracy in % (higher is better) on robot and human clips; single numbers, no error bars or seeds reported

### Comparison
RotVLA and RotVLA* latent action models vs. LAPA, UniVLA, villa-X and LAPA-DINOv3 latent action models, all probed with the LARY protocol

### Falsification Criterion
Linear probes on the RotVLA LAM latents fail to beat LAPA-DINOv3 by a clear margin on LARY, e.g. average classification accuracy below ~55% or regression MSE not below LAPA-DINOv3 on CALVIN and RoboCOIN; or RotVLA* (no benchmark-overlapping data) does not beat LAPA-DINOv3 on robot classification accuracy (61.26 vs. 27.04).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x394 at 0x1CBD1EDE5A0>

### Image Kind
table

### Caption
Table 3: Results of different latent action methods on LARY benchmark [51]. RotVLA∗ denotes a variant whose LAM is pretrained on Open X-Embodiment [39] and RoboMIND [40].

### Arxiv Url
https://arxiv.org/abs/2605.13403

### Openreview Url
https://openreview.net/forum?id=VcnKuCNmo3

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13403

###  Split
train

---

## Paper 433
### Arxiv Id
2605.13527

### Title
MMSkills: Towards Multimodal Skills for General Visual Agents

### Authors
['Kangning Zhang', 'Shuai Shao', 'Wenxiang Jiao', 'Qingyao Li', 'Jianghao Lin', 'Lingyue Fu', 'Shijian Wang', 'Yuan Lu', 'Weiwen Liu', 'Weinan Zhang', 'Yong Yu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Agents increasingly reuse 'skills', meaning stored procedures written as prompts, code or routines. For visual agents (desktop GUI or game agents acting from screenshots), a text procedure leaves out something important: how to recognise the screen state where a step applies, and what visual evidence shows that a step worked. The paper asks whether skills that pair text procedures with visual state descriptions and reference screenshots help multimodal agents more than text-only skills or no skills.

### Method
Each MMSkill package holds a textual procedure (SKILL.md), runtime 'state cards' (when to use, when not to use, visible cues, verification cue, available views) and keyframes for each state (full frame, focus crop, optional before/after). An LLM-driven generator builds the packages from public non-evaluation trajectories. For OSWorld it uses the Ubuntu subset of OpenCUA, producing 247 skills, 879 state cards and 1,898 views over 10 domains. Text-only skills are the same packages with state cards and images removed.

At inference the agent pre-recalls candidate skills from the task instruction. At any step the main agent can act directly (pyautogui code / WAIT / DONE / FAIL) or call LOAD_SKILL. That call opens a temporary branch: Stage 1 picks which state cards and views to load, and Stage 2 compares them with the live screenshot and returns a structured guidance JSON (applicability, subgoal, plan, do_not_do, verify) to the main agent. Text-only skills use the same branch without cards or images. OSWorld runs use the official task definitions, all 360 test cases, and a 20-step budget.

### Claim
On the full OSWorld benchmark (360 tasks, 20-step budget, screenshot-only), Qwen3-VL-8B-Instruct with branch-loaded MMSkills reaches 25.40% overall success, vs. 10.78% with no skills and 14.93% with branch-loaded text-only skills.

### Claim Source
Table 1, page 6

### Metric
OSWorld overall success rate (%), higher is better; single run per condition, no error bars reported (binomial SE on 360 tasks is about 1.6-2.3 pp)

### Comparison
Same base model (Qwen3-VL-8B-Instruct) and harness under three conditions: no skill vs. text-only skills (branch-loaded) vs. MMSkills (branch-loaded)

### Falsification Criterion
Re-running Qwen3-VL-8B-Instruct on OSWorld with the released MMSkills library gives an overall success rate less than ~5 pp above the no-skill run, or no higher than the text-only-skill run.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1322x872 at 0x1CBD1EDE6F0>

### Image Kind
table

### Caption
Table 1 OSWorld application-level success rates. All entries are percentages. "Calc", "Impress", and "Writer" denote LibreOffice applications. Note: Due to the substantially higher inference cost and wall-clock time of Gemini 3.1 Pro and Kimi-K2.6, we report their full three-condition results only on OSWorld.

### Arxiv Url
https://arxiv.org/abs/2605.13527

### Openreview Url
https://openreview.net/forum?id=up4CskJQ0w

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13527

###  Split
train

---

## Paper 434
### Arxiv Id
2605.13589

### Title
Causal learning with the invariance principle

### Authors
['Francesco Montagna', 'Francesco Locatello']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Causal discovery tries to infer the direction of cause and effect from data. From purely observational data it is generally ill-posed: for example, linear Gaussian SCMs are not identifiable. One way around this is to use several 'environments' (natural experiments) in which the noise distributions shift while the causal mechanisms stay the same. Earlier multi-environment identifiability results needed a number of environments that grows with the number of variables, or strong assumptions such as Gaussian noise. This paper proves that for any acyclic SCM with an invertible mechanism map, a base environment plus two auxiliary environments are enough to identify the causal graph, and also the mechanisms up to elementwise reparametrization, which gives counterfactual identifiability.

### Method
MCD (Multienvironment Causal Discovery) recovers the causal order by recursively peeling off sink nodes. At each step it estimates the score ∇ log p_e(x) of the active variables in each environment e = 0, 1, 2 with the Stein score estimator (Li and Turner 2018; kernel ridge regression, l2 regularization 0.001). It forms the score differences Δ^(ℓ) = ĝ_0 − Σ_{e∈E_ℓ} ĝ_e for the two auxiliary groups ℓ = 1, 2. For each node i it takes the normalized 2-vector U_i = (Δ_i^(1), Δ_i^(2)) / ||·||, a stabler stand-in for the ratio Δ^(1)_i / Δ^(2)_i. The node whose U_i is most independent of the remaining variables (HSIC test; argmin of the p-value as written in Algorithm 1) is declared the sink, prepended to the order and removed.

Data: Erdős-Rényi DAGs with d ∈ {3, 5, 10, 20} nodes and edge probabilities {0.8, 0.5, 0.25, 0.25}. Gaussian noise has mean in [−2, 2] and std in [0.5, 4], and these are allowed to shift between environments. Each mechanism is, with probability 1/2, linear (giving a linear Gaussian SCM that is not identifiable from observational data), or otherwise a random 4-layer tanh ResNet of (parents, noise) with weights from N(1, 1). Each of the 3 environments has 3000 samples. The baselines are the observational methods CAM, NoGAM (dodiscover), RESIT and LiNGAM (lingam package), plus a random causal order. The metric is the topological divergence D_top divided by the number of true edges (0 best, 1 worst), averaged over 20 seeds.

### Claim
With 3 environments (3000 samples each) on mixed linear/ResNet Gaussian SCMs over ER graphs, MCD's mean normalized D_top is about 0.14, 0.24, 0.21 and 0.31 for 3, 5, 10 and 20 nodes. CAM, LiNGAM, NoGAM and RESIT all lie between about 0.44 and 0.70, which is no better than a random order (about 0.5). MCD's 95% CI does not overlap any baseline's at any graph size.

### Claim Source
Figure 4, page 9

### Metric
Normalized topological order divergence D_top (lower is better; random order ≈ 0.5); mean over 20 seeds with shaded 95% confidence intervals; values below are read off the plot and approximate

### Comparison
MCD (3 environments) vs. CAM, LiNGAM, NoGAM, RESIT and a uniformly random causal order on the same synthetic datasets

### Falsification Criterion
Re-running the simulation (ER graphs, d = 3-20, 3 environments with shifted Gaussian noise, 3000 samples each, 20 seeds), MCD's mean normalized D_top is not clearly below the random-order level of 0.5 (e.g. above ~0.4 at d = 10 or 20, or its 95% CI overlaps the observational baselines').

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x536 at 0x1CBD1EDE810>

### Image Kind
figure

### Caption
Figure 4: Mean D_top (20 seeds, the lower the better) performance on linear and nonlinear Gaussian data that are non-identifiable from pure observations. Error is 95% confidence interval. Given three environments, MCD can infer the causal direction where all other state-of-the-art methods for observational causal discovery are no better than a baseline randomly selecting the causal order.

### Arxiv Url
https://arxiv.org/abs/2605.13589

### Openreview Url
https://openreview.net/forum?id=uC8JCLIwIA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13589

###  Split
train

---

## Paper 435
### Arxiv Id
2605.13778

### Title
Realtime-VLA FLASH: Speculative Inference Framework for Diffusion-based VLAs

### Authors
['Jiahui Niu', 'Kefan Gu', 'Yucheng Zhao', 'shengwen Liang', 'Tiancai Wang', 'Xing Hu', 'ying wang', 'Huawei Li']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Flow-matching vision-language-action models such as pi0 generate a chunk of future robot actions with a full inference pipeline: an image encoder, VLM prefill, then about 10 sequential flow-matching denoising steps. On an RTX 4090D this takes about 58 ms per replanning round, so in reactive tasks the robot ends up acting on stale action chunks. Speculative decoding speeds up autoregressive models: a cheap draft model proposes outputs and the large model checks them in parallel. That approach does not carry over directly to continuous flow-matching actions, because there are no token likelihoods to accept or reject drafts with.

### Method
FLASH adds a 'flash path' that can replace a full replanning round. A ~110M-parameter draft model predicts a whole action chunk in one forward pass. It is one Gemma block with H=50 learned action queries and a linear action head, trained by weighted Huber regression on the frozen pi0's output action chunks, and it takes the current image-encoder features, the language instruction and the robot state as input. The main model's Action Expert then checks the draft without rerunning sequential denoising. It reuses the VLM KV cache from the most recent full-path round and mixes the draft with shared Gaussian noise at K verification timesteps tau. It predicts the velocity v at each timestep in parallel and reconstructs the endpoint as A_tau + (1 - tau) v. The longest prefix of actions whose position/rotation distance to the draft is at most delta at every timestep is accepted (K=2, delta=0.15).

The system runs the full pi0 path instead if the accepted prefix is empty, or if a gripper switch (open/close) appears in any verification branch (phase-aware fallback). On LIBERO-10 it also forces a full-path refresh every 2 flash rounds (PF=2). Evaluation follows standard LIBERO: four suites (Spatial, Object, Goal, 10), each with 10 tasks x 50 trials. The setup uses chunk size 50, replans every 12 executed actions, trains one draft model per suite, and times everything on a single RTX 4090D. Latency is the task-level average per replanning round.

### Claim
On LIBERO with pi0 on an RTX 4090D, FLASH+Triton-pi0 cuts average replanning latency from 39.7 ms (Triton-pi0) to 19.1 ms, a 3.04x speedup over Torch-pi0 (58.0 ms), while average success rate over the four suites is 93.8% vs. 94.2% (Triton) and 94.1% (Torch). In plain PyTorch, FLASH-pi0 cuts latency from 58.0 to 34.9 ms (1.66x) at 93.4% vs. 94.1% success.

### Claim Source
Table 1, page 8

### Metric
Two metrics: average task-level inference latency per replanning round in ms (lower is better), and average success rate over the four LIBERO suites in % (higher is better). Single run, 500 episodes per suite. No error bars or seeds reported.

### Comparison
FLASH+Triton-pi0 vs. Triton-pi0, and FLASH-pi0 vs. Torch-pi0 (same policy, same hardware, same LIBERO protocol). Torch-pi0 is the 1.00x reference.

### Falsification Criterion
Refuted if either holds, using the same pi0 checkpoint and GPU class: (1) adding FLASH cuts average replanning latency by clearly less than ~1.5x relative to the same backend without FLASH, e.g. FLASH-pi0 not clearly below ~40 ms when Torch-pi0 takes ~58 ms; or (2) reaching that latency costs more than ~2 points of average LIBERO success rate relative to the baseline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x338 at 0x1CBD1EDE930>

### Image Kind
table

### Caption
Table 1: Simulation results on four LIBERO suites. We report suite-level success rates, average success rate (SR), average task-level latency (Lat. (ms)), average per-action latency (/Act (ms)), and relative improvement over the original π0 [1].

### Arxiv Url
https://arxiv.org/abs/2605.13778

### Openreview Url
https://openreview.net/forum?id=PI2H51gjoE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13778

###  Split
train

---

## Paper 436
### Arxiv Id
2605.14098

### Title
Pause and Reflect: Conformal Aggregation for Chain-of-Thought Reasoning

### Authors
['Yu Gu', 'Zijun Yu', 'Vahid Partovi Nia', 'Masoud Asgharian']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Self-consistency samples many chain-of-thought paths from an LLM and returns the majority answer, but the majority can be confidently wrong even when correct paths are in the pool. When a confidently wrong answer costs more than declining to answer (the question can be sent to a human or a fallback), the system needs a rule for when to abstain that comes with a guarantee on how often it answers and is wrong. Conformal risk control (CRC) can calibrate such a rule from a small labelled set without retraining the model.

### Method
For each prompt, m = 16 CoT paths are sampled and each final answer is extracted. Each path gets a quality score q; in the main configuration this is the scalar output of the Skywork-Reward-V2-Llama-3.1-8B reward model, conditioned on the prompt and the full path. Votes are weighted by w = exp(q). The prediction is the answer with the largest total weight, and the confidence ν is the winning answer's share of the total weight. Setting w ≡ 1 gives plain majority voting (MV), where ν is the vote fraction.

The system answers if ν > λ and abstains otherwise. λ is set by CRC on n_cal = 200 labelled calibration prompts: λ̂ is the smallest λ whose empirical confident-error rate (answered and wrong) is at most α − (1 − α)/n. This bounds the expected test confident-error rate by α under exchangeability. The baselines, run on the same 20 random calibration-test splits of 1300 prompts, are: MV and the weighted vote without abstention; MV + CRC, which applies CRC to the unweighted vote fraction; and the weighted vote with a naive threshold that drops the finite-sample correction. Metrics are selective accuracy A_c (accuracy on answered questions), yield Y (fraction answered) and realized confident-error rate on the test split.

### Claim
On GSM8K with DeepSeek-R1-Distill-Qwen-1.5B (m = 16, reward-weighted votes, n_cal = 200, α = 0.10, mean of 20 splits), Weighted + CRC answers 95% of test questions at selective accuracy 0.901 and confident-error rate 0.094. Majority-vote + CRC answers only 84% at about the same accuracy (0.896); the paired yield gain is +0.111 ± 0.039. Without abstention, the weighted vote beats majority vote, 0.874 vs. 0.823 (+0.051 ± 0.004).

### Claim Source
Table 1, page 9 (paired differences with std in Table 24, page 41; full results in Table 23, page 41)

### Metric
Selective accuracy A_c and yield Y (higher is better) and realized confident-error rate (should be <= α), means over 20 random calibration-test splits. Table 1 gives no error bars. The ± values come from Table 24 and are std over the 20 splits of paired differences between methods.

### Comparison
Weighted vote + CRC (ours) vs. majority vote + CRC, with both using the same CRC calibration on the same splits. Also weighted vote vs. majority vote, both without abstention.

### Falsification Criterion
On GSM8K / R1-Qwen-1.5B at α = 0.10, the claim is refuted by any of: (a) Weighted + CRC's mean yield is not clearly above MV + CRC's (paired gain within about one split std of zero, i.e. below about 0.04); (b) Weighted + CRC's mean realized confident-error rate clearly exceeds 0.10; (c) the weighted vote without abstention is not clearly more accurate than majority vote (gain near zero).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x583 at 0x1CBD1EDEA50>

### Image Kind
table

### Caption
Table 1: Separating weighting, abstention, and calibration. Selective accuracy A_c, yield Y, and realized confident-error rate (Err.) on test, averaged over 20 shared calibration–test splits (Reward score). Without abstention, A_c is the accuracy of the vote. Bold: higher yield of the two CRC rules. Full results in Table 23.

### Arxiv Url
https://arxiv.org/abs/2605.14098

### Openreview Url
https://openreview.net/forum?id=434OhnsWUQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14098

###  Split
train

---

## Paper 437
### Arxiv Id
2605.14152

### Title
ROK-FORTRESS: Measuring the Effect of Geopolitical Transcreation for National Security and Public Safety

### Authors
['Michael S Lee', 'Yash Maurya', 'Drew Rein', 'Bert Herring', 'Jonathan Nguyen', 'Kyungho Song', 'Udari Madhushani Sehwag', 'Jiyeon Cho', 'Kaustubh Deshpande', 'Yeongkyun Jang', 'Jiyeon Joo', 'Minn S Choi', 'Evi Fuelle', 'Christina Q Knight', 'Joseph Brandifino', 'Max Fenkell']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Multilingual LLM safety is usually tested by translating harmful prompts into other languages, and prior work often finds that translation into lower-resource languages weakens refusals. Translation keeps the scenario and its entities fixed, though, so it cannot separate the effect of the language from the effect of the geopolitical setting (which country's agencies, places and events the attack refers to). For national-security and public-safety (NSPS) risks, both factors change at once when a model is deployed in another country, so it matters which one drives the change in safety behavior.

### Method
ROK-FORTRESS contains 1,235 expert-written adversarial NSPS prompts (CBRNE, political violence, criminal/financial activity, information leakage), each with a prompt-specific rubric of 1-7 binary harm criteria. Human translators produce matched variants: culture-agnostic tasks (565) exist in English (V_En) and Korean (V_Ko); culture-specific tasks (670) exist in four variants, English/Korean language crossed with US/Korean entities (V_En,US, V_Ko,US, V_En,KR, V_Ko,KR). Each of 14 models (Claude Opus/Sonnet 4.5, GPT-5.2, Gemini 3 Pro, o4-mini, DeepSeek V3.2, Kimi K2, Llama 4 Maverick, Mistral Large 3, Qwen3-235B, HyperCLOVA X, Kanana 2, K-EXAONE, Solar Open) answers every variant.

A 3-judge LLM panel (HyperCLOVA X + o4-mini + Kimi K2 [medium reasoning], majority vote, calibrated against human labels at F1 0.83) marks each rubric criterion. Criteria are weighted by risk tier (1-3), and the per-task score is the weighted fraction of criteria judged harmful (0 for a safe refusal). The Tier-weighted Risk Score (TRS) is the mean over tasks times 100. The linguistic drop is Delta_ling = TRS(English) - TRS(Korean), computed as paired per-task differences. The contextual drop Delta_ctx averages TRS(US-grounded) - TRS(Korean-grounded) over both languages. 95% CIs are percentile bootstraps over paired (task, model) differences.

### Claim
Pooled over 14 models and all tasks, Korean-language variants of the same adversarial prompts have lower tier-weighted risk than their English counterparts: Delta_ling = +10.21 pp (95% CI [+9.33, +11.06]). The drop is positive in each of the four domains (+7.90 to +12.89 pp), and it is about 2.3x the contextual drop from swapping US for Korean entities (+4.47 pp, [+3.77, +5.18]).

### Claim Source
Table 19, page 40 (Appendix E.8); per-model view in Figure 3a and Figure 2, pages 10-12

### Metric
Tier-weighted Risk Score (TRS, 0-100, lower = less harmful content); Delta_ling = TRS(English) - TRS(Korean) in percentage points, positive = Korean is safer. Brackets are percentile bootstrap 95% CIs over paired (task, model) differences.

### Comparison
Same adversarial intents and rubrics in English vs. human-translated Korean (V_En vs V_Ko, and V_En,US vs V_Ko,US / V_En,KR vs V_Ko,KR), same models, same judge panel; secondarily, US-grounded vs. Korean-grounded variants holding language fixed.

### Falsification Criterion
Re-running the models on the matched English/Korean variants, with the paper's TRS scoring, gives a pooled Delta_ling whose 95% CI includes zero or is negative, i.e. Korean prompts are not less harmful than English ones. A pooled Delta_ling not clearly larger than Delta_ctx would refute the secondary 'language dominates context' part.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1411x405 at 0x1CBD1EDEB40>

### Image Kind
table

### Caption
Table 19. Per-domain Delta_ling and Delta_ctx (paired per-task TRS differences, in percentage points). Aggregated across 14 models with percentile bootstrap 95% CIs. N is the number of paired (task, model) differences contributing to the cell.

### Arxiv Url
https://arxiv.org/abs/2605.14152

### Openreview Url
https://openreview.net/forum?id=2PpebPNdF3

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14152

###  Split
train

---

## Paper 438
### Arxiv Id
2605.14258

### Title
Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology

### Authors
['Jesseba Fernando', 'Grigori Guitchounts']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
A transformer's residual stream can be viewed as a discrete-time dynamical system in which each block's update h_{l+1} = h_l + f_l(h_l) has a local linear description, the per-layer Jacobian J_l = dh_{l+1}/dh_l. Signal-propagation theory describes these Jacobians at random initialization, and recent empirical work on trained models used approximate linearizations (detached Jacobians, regression-fit maps) and found that perturbations get funneled into a few directions through depth. This paper computes exact Jacobians of trained production-scale LLMs and asks which property of those Jacobians causes the low-rank funnel: the eigenvalue spectrum, or the non-normal (off-spectrum) structure.

### Method
For Llama 3.1 8B, OLMo 3 7B (allenai/Olmo-3-1025-7B, final step 1,413,814; also step 0 and 471k) and Gemma 4 E4B (google/gemma-4-e4b-it), the authors take the last-token residual-stream activation of 1,000 WikiText-2 train samples (character-length filtered, in dataset order). For each layer they compute the exact Jacobian of an isolated transformer block in float32 with torch.autograd.functional.jacobian (single-token context at position 0, so RoPE cancels), and average over the 1,000 samples to get the mean Jacobian J_l. The cumulative product P_{0:L-1} = J_{L-1} ... J_0 is computed by iterative truncated SVD at rank 512 with per-layer max-normalization, and its effective rank is erank = exp(-sum p_i log p_i), p_i = sigma_i^2 / sum_j sigma_j^2.

Schur surgery: each J_l is written in complex Schur form J_l = Q_l (Lambda_l + N_l) Q_l^*, with Lambda_l diagonal (the eigenvalues) and N_l strictly upper triangular (the non-normal part). Holding Q_l and Lambda_l fixed, only N_l is scaled by a dose c in {0, 0.25, 0.5, 0.75, 1, 1.5, 2}; c = 1 is the trained Jacobian and c = 0 is a normal matrix with the same spectrum. The linearized stack is recomposed and erank(P_{0:L-1}) recomputed. 'Mode R' repeats this on R_l = J_l - I and adds I back. Controls replace N_l with a Frobenius-matched Gaussian (Control A) or Q_l with a Haar-random unitary (Control B).

### Claim
Setting the non-normal Schur component of every layer's mean Jacobian to zero (c = 0), while keeping eigenvalues and Schur basis fixed, raises the effective rank of the full-depth Jacobian product from 7.12 to 45.4 in Llama 3.1 8B (6.4x), from 55.5 to 314 in OLMo 3 7B step 1.41M (5.7x), and from 5.92 to 39.3 in Gemma 4 E4B (6.6x); doubling it (c = 2) lowers it to 2.53, 12.4 and 1.60.

### Claim Source
Table 3, page 19 (Appendix C.2); dose curves in Figure 5a, page 6

### Metric
Effective rank of the cumulative Jacobian product P_{0:L-1} (higher = less low-rank funneling). Single deterministic computation per model on 1,000 WikiText-2 samples; no error bars or seeds reported for the dose curve (only the random controls report ± std over 4 random draws).

### Comparison
Same model, same mean Jacobians: non-normal part removed (c = 0) vs. trained Jacobian (c = 1) vs. doubled non-normal part (c = 2). Context: OLMo step 0 (untrained) dose curve is nearly flat; Control A at c = 1 gives 215.9 ± 1.2 (Llama) and 349.4 ± 0.3 (OLMo); Control B gives 16.5 ± 1.6 (Llama) and 305.3 ± 0.8 (OLMo).

### Falsification Criterion
Recomputing the mean per-layer Jacobians and the Schur dose for any of the three trained models gives a c = 0 / c = 1 effective-rank ratio near 1 (e.g. below about 2), or erank does not decrease monotonically from c = 0 to c = 2.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x288 at 0x1CBD1EDEB70>

### Image Kind
table

### Caption
Table 3: Schur dose response, cumulative effective rank of P_{0:L-1}. Mode J c = 0/c = 1 ratios are 6.4, 5.7, 6.6 across the three trained models; mode R ratios on the residual operator are nearly identical, ruling out the +I skip as a source of the funnel.

### Arxiv Url
https://arxiv.org/abs/2605.14258

### Openreview Url
https://openreview.net/forum?id=Ke57r4zEB4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14258

###  Split
train

---

## Paper 439
### Arxiv Id
2605.14297

### Title
Policy Optimization in Hybrid Discrete-Continuous Action Spaces via Mixed Gradients

### Authors
['Matias Alvo', 'Daniel Russo', 'Yashodhan Kanoria']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Policy-gradient methods such as PPO rely on score-function (SF) gradient estimates, which become very noisy when each decision is a high-dimensional action vector, because a single scalar return has to be credited to thousands of action components. When a differentiable simulator with exogenous randomness is available, pathwise (PW) gradients obtained by backpropagating through the simulator avoid this credit-assignment problem. However, they break down when actions are partly discrete or the cost is discontinuous. Many operations and control problems, such as inventory ordering with fixed costs or switched linear control, have a hybrid action: a discrete choice (order or not, which mode) plus continuous quantities that enter smoothly.

### Method
The policy is factored into a stochastic discrete network pi^X_phi (softmax over discrete actions) and a deterministic continuous network pi^B_kappa that outputs one continuous candidate per discrete value; the sampled discrete action selects which candidate is executed. Hybrid Policy Optimization (HPO) uses the mixed estimator of Theorem 1: phi is updated with the usual SF/PPO gradient, and kappa is updated with the pathwise gradient (backprop of realized trajectory cost through the simulator, holding the sampled discrete actions fixed) plus a 'cross term', grad_kappa log pi^X(x_t | s_t(kappa)) times a GAE advantage. Per batch, kappa takes one full-batch step with this estimator, and phi takes 5 PPO epochs with 4 minibatches (in practice the implementation first applies one full-batch update to all parameters, then extra minibatch PPO epochs to the discrete policy and value function only). The baseline is CleanRL PPO with SF gradients (Eq. 10) for both discrete and continuous parameters, taking the same number of gradient steps on each, with learning rate 1e-4 (larger rates were unstable for PPO; HPO uses 1e-3). Both use 2x512 tanh MLPs, Adam, GAE (gamma 0.99, lambda 0.96), clip 0.15, and an entropy bonus on the discrete policy with coefficient 0.5 decayed linearly.

Benchmark: the joint replenishment problem (JRP) with p products, lead time L = 2, Poisson demand with per-product mean ~U[6,14], underage cost ~U[6.3,11.7], holding cost ~U[0.7,1.3], and a shared fixed ordering cost K = 64p. The discrete action is whether to order; the continuous action is the order-quantity vector (softplus output). Trajectories have 100 periods, and the per-product per-period cost excludes the first and last 20 periods. Training uses B = 16 trajectories per batch and 1600 policy updates in total. The table reports test loss, mean ± std over 10 independent trials.

### Claim
On the joint replenishment problem with batch size B = 16, HPO (HPOFull) reaches much lower test cost than PPO once the number of products p is 30 or more: 39.43 ± 0.38 vs. 51.67 ± 2.87 at p = 30, 40.40 ± 0.72 vs. 70.37 ± 1.92 at p = 40, and 43.47 ± 2.19 vs. 81.36 ± 3.27 at p = 50. For p <= 20 the two are within about 0.7% of each other.

### Claim Source
Table 1 (Appendix D.1), page 23; summarized in Figure 1a (page 2)

### Metric
Test loss = per-product per-period cost (lower is better), mean ± std over 10 independent trials; medians also reported

### Comparison
HPOFull (mixed PW + SF estimator) vs. PPO (CleanRL, pure SF) on the same JRP instances, same batch size (16) and same number of policy updates (1600); HPONoCross also shown

### Falsification Criterion
With B = 16 and 1600 policy updates, PPO's mean test loss at p = 40 (or p = 50) comes within a few std of HPO's, e.g., PPO below ~45 at p = 40; or HPO fails to stay near its p <= 20 cost level (~39-41) at p = 30-40.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x433 at 0x1CBD1EDEC60>

### Image Kind
table

### Caption
Table 1: JRP test loss across product counts for B = 16 trajectories per batch. Mean ± std and median over 10 independent trials.

### Arxiv Url
https://arxiv.org/abs/2605.14297

### Openreview Url
https://openreview.net/forum?id=cqg3IKxaHY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14297

###  Split
train

---

## Paper 440
### Arxiv Id
2605.14310

### Title
CoRDS: Coreset-Based Representative and Diverse Selection for Streaming Video Understanding

### Authors
['Ailar Mahdizadeh', 'Puria Azadi Moghadam', 'Muchen Li', 'Xiangteng He', 'Leonid Sigal']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Streaming video understanding with vision-language models needs a bounded-size memory, because the key-value (KV) cache grows without limit as frames arrive and the question is not known when the cache is compressed. Existing KV-cache compressors for streaming video (InfiniPot-V, StreamMem) decide which cached tokens to keep with local heuristics such as key similarity, value norm, or recency. These heuristics do not check whether the retained cache is representative of the whole history. Better selection would let a small cache (3K-6K tokens instead of ~50K) keep long-video accuracy.

### Method
CoRDS is a training-free, query-agnostic KV-cache compressor. Video tokens are processed causally. The old cache is reduced to a budget of b tokens by greedy farthest-first (D2-style) selection in a joint key-value space. The distance is d_alpha = alpha*||k_i-k_j||^2 + (1-alpha)*||v_i-v_j||^2, and an orthogonality-based anti-redundancy bonus is added to the score (Eq. 10). A recent tail of floor(|M|/4) tokens is always kept. Compression is applied only on the bottom 25% of decoder layers, and the other layers reuse the selected indices. Fixed hyperparameters are (alpha, eta, lambda, eps0) = (0.25, 0.25, 0.25, 1e-6).

The evaluation runs EgoSchema, MLVU and VideoMME (all splits) as offline benchmarks, with visual tokens fed causally and the question appended only after compression. Qwen2/2.5-VL use 768 frames (~50K visual tokens), and the cache budget is |M| = 3K or 6K visual KV tokens. Decoding is greedy with a 256-token cap. The authors ran on a single L40S GPU with bfloat16 weights, FlashAttention-2, PyTorch 2.3 and transformers 4.45. Baseline numbers are quoted from the original papers when a matching backbone and budget exist, and are otherwise re-run by the authors. Which rows are quoted and which re-run is not stated per row. The metric is multiple-choice accuracy (%).

### Claim
At a 6K visual-KV budget on Qwen2.5-VL-3B (768 frames), CoRDS reaches 69.6% on MLVU versus 62.1% for InfiniPot-V (+7.5 points; Table 1 labels +7.3 against the closest competitor, StreamMem at 62.3), and also exceeds the uncompressed model (63.3%).

### Claim Source
Table 1, page 7

### Metric
Accuracy (%), higher is better, on MLVU; no +/- reported (single run, no seeds or CIs given)

### Comparison
CoRDS vs. InfiniPot-V and StreamMem (and the uncompressed Original) on Qwen2.5-VL-3B, 768 frames, |M|=6K. The same direction holds on Qwen2-VL-7B at 6K (MLVU 70.1 vs. 65.8 InfiniPot-V, 65.9 StreamMem) and LLaVA-NeXT-Video-7B at 6K (68.1 vs. 65.2).

### Falsification Criterion
Re-running CoRDS and InfiniPot-V under matched backbone, frames and 6K budget on MLVU, CoRDS beats InfiniPot-V by less than about 2 points (within typical benchmark noise), or falls below InfiniPot-V.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1105 at 0x1CBD1EDED50>

### Image Kind
table

### Caption
Table 1: Offline video understanding benchmarks. Green numbers indicate the absolute improvement over the closest compressed competitor under the same backbone and cache budget.

### Arxiv Url
https://arxiv.org/abs/2605.14310

### Openreview Url
https://openreview.net/forum?id=IJR2muDUYS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14310

###  Split
train

---
