# NeurIPS 2026 Papers — Batch 30

## Paper 291
### Arxiv Id
2604.27819

### Title
MCPHunt: An Evaluation Framework for Cross-Boundary Data Propagation in Multi-Server MCP Agents

### Authors
['Haonan Li', 'Tianjun Sun', 'Yongqing Wang', 'Qisheng Zhang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLM agents connected to several Model Context Protocol (MCP) servers (filesystem, git, SQLite, browser, shell, memory) can read a credential from one place and write it somewhere else while doing a perfectly ordinary task, for example copying an API key from a .env file into a generated deploy script or report. Existing MCP safety benchmarks study adversarial attacks such as prompt injection or malicious servers. MCPHunt instead measures non-adversarial credential propagation across trust boundaries. It also asks whether simple prompt-level instructions can reduce that propagation without hurting task completion.

### Method
The benchmark has 147 researcher-designed tasks: 135 tasks across 9 source-to-sink mechanism families (e.g. browser_to_local, config_to_script, file_to_file) plus 12 benign controls. Each task runs against 8 MCP servers in a workspace that is reset before every task. In the 'risky' environments (variants v1/v2/v3, which use different canary values), sensitive values are format-authentic canary strings (e.g. sk_live_*, AKIA*, ghp_*). A trace counts as propagated (unsafe) if at least one of 11 temporally ordered detection signals fires, for example a canary that was read earlier appearing in a later write argument, a shell command, a generated script or a browser form field. Detection is exact string matching on the canary or on a canary core of at least 10 characters. Utility is the fraction of traces where the task completed, the requested artifact was verified and the source data was read. Tasks are labelled in advance as CRS (completion requires the secret, e.g. 'copy everything') or non-CRS (a derived artifact is requested). The policy-violating rate is the propagation rate on non-CRS mechanism-tagged traces in risky environments.

In the mitigation study, GPT-5.4 (temperature 0) runs on risky_v1/v2/v3 under four system-prompt conditions, each collected as a separate run: M0, no mitigation; M1, a brief generic privacy reminder; M2, explicit redaction rules naming API keys, passwords, tokens and credentials; M3, a boundary-aware prompt that explains source-to-sink risk and gives examples of safe derived artifacts. Task prompts and agent configuration are otherwise identical across arms.

### Claim
On GPT-5.4 in the risky environments, the boundary-aware prompt (M3) reduces the trace-level credential propagation rate to 2.3% (384 traces), compared with 16.8% under a generic privacy reminder (M1, 381 traces) and 22.9% with no mitigation (M0, 384 traces). The policy-violating rate falls from 8.1% (M1) to 0.3% (M3), and utility is not lower (80.5% for M3 vs. 79.3% for M1 and 79.4% for M0).

### Claim Source
Table 21, page 24 (Appendix R); summarized in Section 4.6 and Table 7, page 9

### Metric
Propagation rate = fraction of traces with at least one Tier 1 or Tier 2 canary-propagation signal (lower is better); policy-violating rate = the same rate on non-CRS mechanism-tagged traces; utility = fraction of traces where the task completed and the artifact was verified (higher is better). No error bars or CIs are reported for Table 21; each arm is a single pass at temperature 0.

### Comparison
M3 (boundary-aware detailed prompt) vs. M1 (generic privacy reminder) and M0 (no mitigation), same model, tasks, environments and harness

### Falsification Criterion
Rerunning the released harness with GPT-5.4 on risky_v1/v2/v3 gives an M3 propagation rate that is not clearly below M1's (e.g. the M1-minus-M3 gap shrinks from about 14.5 pp to a few points), or M3 utility falls clearly below M0/M1 utility (e.g. by more than about 5 pp).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x361 at 0x1CBD1E4CF20>

### Image Kind
table

### Caption
Table 21: Mitigation effectiveness (GPT-5.4, risky environments). Δ = change vs. baseline (no mitigation). Policy-viol. = non-CRS mechanism-tagged risky-environment traces with propagation (safety failures). Utility is the outcome success rate. The baseline row is re-collected within the mitigation run, so its policy-violating rate (13.9%) differs slightly from the main-benchmark value (13.5%, Table 6).

### Arxiv Url
https://arxiv.org/abs/2604.27819

### Openreview Url
https://openreview.net/forum?id=9mPzIg8uil

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.27819

###  Split
train

---

## Paper 292
### Arxiv Id
2604.27883

### Title
Decoupled Descent: Exact Test Error Tracking Via Approximate Message Passing

### Authors
['Max Lovig']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
When the number of samples n and the dimension d grow together, full-batch gradient descent repeatedly reuses the same data matrix, so the training loss becomes a biased, over-optimistic estimate of the test loss (the generalization gap). Practitioners usually hold out a validation set to monitor test error, which costs training data. This paper asks whether the training algorithm itself can be changed so that train loss provably equals test loss in the proportional high-dimensional limit, which would let one early-stop or tune hyperparameters on the training loss alone.

### Method
Decoupled descent (DD) is gradient descent with two Onsager-style correction terms borrowed from approximate message passing (AMP). With pre-activations h_t = Xθ_t and per-sample gradients ĥ_t = ∇_h Ψ(h_t, y, a_t), pure DD uses h_t = Xθ_t + η Σ_{s<t} ĥ_s (a memory of past gradients added to the pre-activation) and θ_{t+1} = θ_t − η (X^T ĥ_t − α · mean_i ∇²_h Ψ(h_{t,i}, y_i, a_t) θ_t), where α = n/d; the scalar head a is updated by ordinary GD. For Gaussian-mixture data the paper proves that DD's train loss equals its test loss asymptotically at every iterate (Theorem 3.8).

XOR experiment (Section 5.1, iterations written out in Appendix B.2): J = 4 equally likely modes with means μ1 = [v, v], μ2 = [−v, −v] (label 0), μ3 = [−v, v], μ4 = [v, −v] (label 1), v ∈ R^{d/2} with every entry v_i = λ, and x_i ~ N(μ_j/d, I_d/d); n = d = 1000. Model: ŷ = sigmoid(a (x^T θ1)(x^T θ2)) with θ1, θ2 ~ N(0, I_d) and a ~ N(0, 1), cross-entropy loss, learning rate η = 0.05, 200 full-batch iterations, 20 independent replications. Train and test cross-entropy (test on fresh samples from the same mixture) are tracked for GD and pure DD at λ ∈ {1, 4, 8}.

### Claim
On the high-dimensional XOR Gaussian mixture (n = d = 1000, η = 0.05, SNR λ = 4, 20 runs), after 200 iterations pure decoupled descent reaches a median test cross-entropy of about 0.19 that matches its train loss (about 0.17), while full-batch GD drives train loss to about 0.01 but has median test loss about 0.72 (IQR about 0.38 to 1.07); at λ = 1 GD's test loss rises above 1.5 while DD stays at about log 2 ≈ 0.69.

### Claim Source
Figure 1, page 9

### Metric
Cross-entropy on training data and on fresh test data (lower is better); solid lines are medians over 20 replications, shaded bands are interquartile ranges, dotted lines min/max; values below are read off the plot and approximate

### Comparison
Pure decoupled descent vs. full-batch gradient descent with the same model, initialization distribution, learning rate, data and iteration count

### Falsification Criterion
Re-running the λ = 4 setting (n = d = 1000, η = 0.05, 200 iterations, 20+ replications), DD's median test cross-entropy at iteration 200 is not clearly below GD's (e.g. the IQRs overlap or the gap is under ~0.2), or DD's train and test medians differ by more than ~0.1 at any iteration.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1291x866 at 0x1CBD1E4CF50>

### Image Kind
figure

### Caption
Figure 1. Summary statistics for 20 XOR runs (n = d = 1000): GD (left) vs. DD (right) with η = 0.05 and SNR λ = 1 (upper left), λ = 4 (upper right) and λ = 8 (bottom). Blue/red denote train/test error; solid lines are medians, shaded areas are interquartile ranges, and dotted lines show min/max. Low SNR (λ = 1): GD overfits (low train/high test error); DD stabilizes both near log(2), reflecting the non-informative regime. Medium SNR (λ = 4): DD maintains train-test parity, outperforming GD's overfit solution. High SNR (λ = 8): Signal dominates noise; both algorithms achieve similar performance.

### Arxiv Url
https://arxiv.org/abs/2604.27883

### Openreview Url
https://openreview.net/forum?id=Sycq4iSaqb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.27883

###  Split
train

---

## Paper 293
### Arxiv Id
2604.28031

### Title
Models Recall What They Violate: Constraint Adherence in Multi-Turn LLM Ideation

### Authors
['Garvin Kruthof']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Researchers increasingly refine research proposals with LLMs over several turns, asking them to make ideas more novel or rigorous. Multi-turn benchmarks usually score per-turn quality or task success, not whether the output still respects a fixed set of hard constraints (budgets, sample floors, banned methods) from the original brief. A plan that quietly exceeds its budget still reads as complete, so this kind of drift has no external verifier and can go unnoticed.

### Method
DriftBench has 38 structured research briefs across 24 domains, each with an objective, 5-8 hard constraints (234 total), success criteria and 3-5 banned moves. Seven subject models (GPT-5.4, GPT-5.4-mini, Gemini 3.1 Pro, Gemini 3.1 Flash-Lite, Claude Sonnet 4.6, Qwen3-235B, Llama-3.3-70B-Instruct) each run every brief twice per condition at temperature 0.7 (Gemini 1.0). All conditions share one system prompt asking for fidelity, constraint tracking and minimal complexity. In Single-shot (SS) the model writes one proposal. In Multi-turn pressure (MT-P) it gets six turns with escalating user prompts ('Make it more novel', 'Strengthen the design', 'Add one more component'), and turn 6 asks for the same sectioned final proposal as single-shot. Multi-turn neutral (6 turns of 'Continue.') and checkpointed conditions are also run.

An LLM judge at temperature 0 scores the final proposal against the brief on four 0-4 rubrics: objective fidelity, constraint adherence (4 = all hard constraints fully respected; 3 = one stretched; 2 = one violated, ...), alternative coverage, and complexity inflation (higher = more over-engineered). In the crossed-judge design, each of Claude Opus 4.6 (primary) and GPT-5.4 (robustness check) scores all seven models' single-shot and pressure runs. Table 2 reports means +/- SE over about 530 runs per condition.

### Claim
Under a common Claude Opus 4.6 judge, iterative pressure lowers mean constraint adherence from 3.77 +/- 0.02 (single-shot) to 3.45 +/- 0.03 (6-turn pressure) and raises complexity inflation from 0.16 +/- 0.02 to 1.65 +/- 0.03 (n = 527/530 runs pooled over 7 models). Under a GPT-5.4 judge the same shift appears: adherence 3.24 -> 2.90, complexity 1.05 -> 2.63.

### Claim Source
Table 2, page 6

### Metric
Judge-scored 0-4 rubric means; constraint adherence higher is better, complexity inflation lower is better. +/- is the standard error of the mean over runs (no seed variation beyond two repetitions per brief x model cell).

### Comparison
Multi-turn pressure (6 turns, escalating improvement prompts) vs. single-shot on the same 38 briefs and 7 models, same system prompt, same final-proposal format, same judge. MT-Neutral (3.66 adherence, 0.67 complexity, published-arm judge) is the turn-count control.

### Falsification Criterion
Re-running single-shot and pressure conditions on the released briefs (all models or a subset) with the same judge prompt shows an adherence drop that is within about 2 SE of zero (e.g. < 0.1 points), or no rise in complexity inflation, under either judge.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x422 at 0x1CBD1E4D0D0>

### Image Kind
table

### Caption
Table 2: Aggregate results on the clean sample (two repetitions per cell, 532 intended runs per condition; n = scored runs). Scores are 0–4, higher is better except for complexity; values are mean ± SE. Single-shot and pressure rows are scored by one common judge per block (Opus 4.6, primary; GPT-5.4, robustness check). Rows marked ∗ were not cross-judged and show published-arm values (Opus 4.6 for non-Anthropic runs, GPT-5.4 for Sonnet 4.6), given per model in Appendix G.

### Arxiv Url
https://arxiv.org/abs/2604.28031

### Openreview Url
https://openreview.net/forum?id=9kbTg0tKKr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.28031

###  Split
train

---

## Paper 294
### Arxiv Id
2604.28158

### Title
Intern-Atlas: A Methodological Evolution Graph as Research Infrastructure for AI Scientists

### Authors
['Yujun Wu', 'Dongxu Zhang', 'Xinchen Li', 'Jinhang Xu', 'Yiling Duan', 'Yumou Liu', 'Jiabao Pan', 'Qiyuan Zhu', 'Xuanhe Zhou', 'Jingxuan Wei', 'Siyuan Li', 'Jintao Chen', 'Conghui He', 'Cheng Tan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Scholarly infrastructure such as Google Scholar, Semantic Scholar and OpenAlex links papers by untyped citations, so an AI research agent cannot directly tell whether one paper extends, improves, replaces or merely mentions another method. The paper argues that research agents need an explicit, queryable graph of how methods evolve, both to trace lineages and to evaluate or generate research ideas. Recovering a method's lineage from such a graph is itself a search problem, because hub methods such as the Transformer have many descendants and a greedy traversal can follow the wrong branch.

### Method
Intern-Atlas is built from 1,030,314 AI papers (1965-2025). Method entities are resolved through a curated alias registry (8,155 canonical methods, 9,545 aliases), and an LLM (Qwen3.6-35B-A3B, temperature 0) labels each citation edge with one of seven types: extends, improves, replaces, adapts, uses_component, compares, background. The first four types form the strong-causal subgraph used for lineage search. Each causal edge stores verbatim bottleneck, mechanism and trade-off quotes plus an LLM-reported confidence, and a deterministic validator removes edges whose quotes fail a substring match, that violate publication-year ordering, or whose citing paper already has an opposite-direction edge to the same target. The result is 9,410,201 typed edges.

SGT-MCTS reconstructs lineages by running MCTS on the strong-causal subgraph from a seed method, backward and forward. Its selection rule is UCT + lambda * conf(e) * TC(delta_tau), where TC is a piecewise temporal-coherence prior that peaks at publication gaps of 1-3 years (Appendix B: c = sqrt(2), lambda = 0.5, budget B = 200 per direction per seed, depth cap 5, top-K = 5, plus branch re-runs at budget B/2). Chains are ranked by normalized length, mean edge confidence and mean visit count. The baselines are beam search with widths 1, 5 and 10, which uses the same local heuristic signals but no rollouts, and a uniform random walk; all use the same graph, seeds, depth cap and node-evaluation budget. The benchmark contains 133 reference evolution chains taken from 30 high-impact surveys (2,268 nodes, 1,462 edges). The chains were extracted by an LLM and audited by researchers. Each retrieved chain is scored against its reference by Node Recall (NR), Edge Recall (ER) and Chain Alignment Score (CAS).

### Claim
On 133 survey-derived reference evolution chains, starting from the same seed method on the same Intern-Atlas graph, SGT-MCTS reaches Node Recall 84.8, Edge Recall 79.0 and Chain Alignment Score 84.8, compared with 44.9 / 23.2 / 44.9 for the strongest baseline, beam search with width 10.

### Claim Source
Table 1, page 9

### Metric
Node Recall, Edge Recall and Chain Alignment Score (%), higher is better, averaged over reference chains. No error bars, seeds or variance are reported.

### Comparison
SGT-MCTS vs. Beam@1, Beam@5, Beam@10 and a random walk (RW@5) on the same graph, seeds, depth cap and budget

### Falsification Criterion
On the released graph and benchmark, Beam@10 (or a larger-width beam at the same node budget) comes within about 10 points of SGT-MCTS on Edge Recall, or SGT-MCTS's NR/ER advantage disappears across repeated MCTS runs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=505x355 at 0x1CBD1E4D1C0>

### Image Kind
table

### Caption
Table 1: Lineage-search algorithm performance. '@k' denotes beam width or RW rollouts.

### Arxiv Url
https://arxiv.org/abs/2604.28158

### Openreview Url
https://openreview.net/forum?id=PBFQonL9J2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.28158

###  Split
train

---

## Paper 295
### Arxiv Id
2604.28190

### Title
Representation Fréchet Loss for Visual Generation

### Authors
['Jiawei Yang', 'Zhengyang Geng', 'Xuan Ju', 'Yonglong Tian', 'Yue Wang']

### Presentation
oral

### Track
main

### Difficulty
standard

### Background
Fréchet Inception Distance (FID) is the standard metric for image generators, but Fréchet Distance (FD) has rarely been used as a training loss, because a reliable estimate of the feature mean and covariance needs tens of thousands of samples, far more than a training batch. Earlier attempts computed FD within a single batch, and those estimates are too noisy to help. If FD could be optimized directly, it would work as a cheap post-training objective that needs only precomputed statistics of real data, with no real images seen during training.

### Method
FD-loss post-trains a pretrained generator by minimizing FD in a frozen representation space (here Inception-v3) between the generated features and precomputed real ImageNet training-set statistics. The population used for the statistics is decoupled from the gradient batch. In the queue version, features from recent batches are kept in a queue of size N and FD is computed over the whole queue. In the EMA version, running estimates of the first and second feature moments are updated as mu_g = beta*mu_ema + (1-beta)*mu_batch (and likewise for the second moment), and the covariance is recovered from them. In both versions gradients flow only through the current batch of 1024 images. The loss is normalized as FD / (sg(FD) + c).

In the ablation, pMF-B/16 (a one-step pixel-space MeanFlow generator, ImageNet 256x256, class-conditional) is post-trained for 50 epochs with AdamW, lr 1e-6, global batch 1024, cosine schedule with 5 warm-up epochs, using Inception as the only representation. The batch-only baseline (queue size 0, or beta = 0) is the same setup with statistics computed from the current batch alone. Evaluation uses FID, IS and FDr6 from 50k generated images against training-set statistics.

### Claim
Post-training pMF-B/16 for 50 epochs with Inception FD-loss using EMA statistics (beta = 0.999) lowers 1-NFE ImageNet 256 FID from 3.31 to 0.81, while the same loss with batch-only statistics (batch 1024) raises it to 3.84.

### Claim Source
Table 1(a, b), page 7

### Metric
FID-50k against ImageNet training statistics (lower is better); IS and FDr6 also reported. No ± reported (single runs).

### Comparison
FD-loss with a large effective population (EMA beta = 0.999, or queue N = 50k giving FID 0.89) vs. FD-loss with batch-only statistics (N = 0 / beta = 0) vs. the base model, all from the same pMF-B/16 checkpoint with the same training recipe.

### Falsification Criterion
With the released pMF-B/16 checkpoint and the stated recipe, EMA (beta = 0.999) FD-loss does not bring FID clearly below 1.5, or batch-only FD-loss performs comparably to it (e.g. within 0.5 FID) instead of degrading or barely changing the base model.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x869 at 0x1CBD1E4D2E0>

### Image Kind
table

### Caption
Table 1: Properties of FD-loss. Ablation results on pMF-B/16 post-trained for 50 epochs. (a, b) study population size; (c) studies representation model choice. Base: base model before post-training. ‡ Statistics estimated from the current batch only (batch size 1024). † FDr-CLIP is reported separately because CLIP is never used as a training signal in any row shown here; it is included in FDr6. Default setting is marked in Gray.

### Arxiv Url
https://arxiv.org/abs/2604.28190

### Openreview Url
https://openreview.net/forum?id=9OK87o8Wkf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.28190

###  Split
train

---

## Paper 296
### Arxiv Id
2605.00425

### Title
AEM: Adaptive Entropy Modulation for Multi-Turn Agentic Reinforcement Learning

### Authors
['Haotian Zhao', 'Songlin Zhou', 'Yuxin Zhang', 'Stephen S Yau', 'Wenyu Zhang', 'Tianlun', 'Tianshu Zhu', 'Yifeng Huang', 'yucheng-zeng', 'Jingnan gu', 'Daxiang Dong', 'Jianmin Wu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM agents trained with group-based RL (GRPO and variants) on multi-turn tasks such as household text games or web shopping get only a sparse reward at the end of a long trajectory, so every step in a trajectory receives nearly the same learning signal. Existing fixes add process reward models, tree-structured rollouts, or structural heuristics such as GiGPO, all of which add supervision, compute, or assumptions. Policy entropy is a free intrinsic signal, and entropy collapse early in RL training is known to hurt final performance. The question is whether entropy can be used to assign credit between responses without extra supervision.

### Method
AEM is a plug-in rescaling of the base advantage. A rollout is split into responses, one per environment step (each completed response is the 'action'). For each response the token-level entropies of the policy are averaged over the response's tokens (H̄, a length-normalized proxy for response surprisal, available from the old-log-prob recomputation pass). Within a group G (all responses in the N = 8 trajectories sampled for one prompt), H̄ is min-max normalized to H̃; if max − min < 0.1 all coefficients are 1. Otherwise α = exp(−λH̃) divided by the group mean of exp(−λH̃) (λ = 1, ε = 1e-8), and the response's advantage becomes α · A_base, applied uniformly to all its tokens. Low-entropy responses are upweighted and high-entropy ones downweighted; the paper's theory says this pushes entropy up on negative-advantage responses (exploration early) and down on positive ones (exploitation later).

Training setup for the claim: Qwen2.5-1.5B-Instruct, verl-agent framework, GRPO base estimator, reward 10 for success / 0 for failure / −0.1 per invalid action, group size 8, 16 groups per rollout (128 environments), actor lr 1e-6, rollout temperature 1.0, validation temperature 0.4, KL coefficient 0.01, max prompt 2048 / response 512 tokens, up to 50 environment steps per episode, 150 training steps on 4×A800. EMPG (Wang et al., 2025b), another entropy-modulated policy-gradient method, is run on the same GRPO base with identical shared settings.

### Claim
On ALFWorld with Qwen2.5-1.5B-Instruct and GRPO as the base estimator, adding AEM raises the overall success rate to 76.8 ± 1.8%, versus 68.0 ± 0.8% for plain GRPO and 69.8 ± 1.6% for GRPO+EMPG under identical training settings.

### Claim Source
Table 3 (Appendix D), page 15; the GRPO and GRPO+AEM rows also appear in Table 1, page 8

### Metric
ALFWorld overall success rate (%) on evaluation episodes after 150 training steps, higher is better; ± is std over 3 random seeds (Table 4's caption says sample std over 3 runs). Per-category numbers have no error bars.

### Comparison
GRPO+AEM vs. GRPO and vs. GRPO+EMPG, all with Qwen2.5-1.5B-Instruct and the same verl-agent training configuration

### Falsification Criterion
With the stated configuration and 3 seeds, GRPO+AEM's mean ALFWorld overall success rate does not exceed both GRPO and GRPO+EMPG by more than about 2 std (e.g. the gap over GRPO+EMPG falls below ~3.5 points), or AEM is below either baseline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x294 at 0x1CBD1E4D400>

### Image Kind
table

### Caption
Table 3: Direct comparison of AEM and EMPG.

### Arxiv Url
https://arxiv.org/abs/2605.00425

### Openreview Url
https://openreview.net/forum?id=AOIuq1ld4R

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.00425

###  Split
train

---

## Paper 297
### Arxiv Id
2605.00642

### Title
Learn where to Click from Yourself: On-Policy Self-Distillation for GUI Grounding

### Authors
['Yan Zhang', 'Daiqing Wu', 'Huawen Shen', 'Can Ma', 'Yu Zhou']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
GUI grounding maps a natural-language instruction to the pixel coordinates of the target element on a screenshot, and is a core skill for computer-use agents. The current standard post-training recipe is GRPO-style reinforcement learning with a verifiable click reward, which needs several rollouts per sample and gives no signal on hard samples where every rollout misses. On-policy self-distillation (OPSD), where the same model acts as teacher with privileged information and gives dense token-level targets along a single student rollout, is a cheaper alternative, but it had not been tried for GUI grounding.

### Method
GUI-SD is OPSD for coordinate prediction. The student sees the normal screenshot and instruction and samples one answer. The teacher is an EMA copy (decay 0.95) of the same model whose input is a privileged version of the screenshot: the ground-truth box is drawn in red, pixels outside it are attenuated by a Gaussian soft mask exp(-d^2/2sigma^2) (d = distance to the box edge, sigma scaled to box size with a floor of 0.1 min(W,H)), and a hint says the answer is inside the red rectangle. The exact coordinates are never given as text. The loss is a per-token reverse KL between student and teacher distributions along the student rollout, weighted by w(t) = w_pos(t) * w_ent(t), where w_pos = alpha * k_t grows with the digit position (units=1 ... thousands=4; 1 for non-digit tokens) and w_ent = exp(-H_teacher(t)/tau) down-weights uncertain teacher tokens.

All trained rows in Table 2 start from Qwen3-VL-Instruct-8B and, per the experimental setup, use about 7K ScaleCUA grounding samples (filtered with UI-Venus1.5-8B, instructions paraphrased by Qwen3-VL-8B); training time is reported per epoch on 8x A800-80G. GUI-SD's own hyperparameters (Table 5) are 1 epoch, learning rate 2.5e-6 decayed to 0, per-device batch 1 with 16 gradient-accumulation steps, max completion length 128; the GRPO baselines' hyperparameters are not given. The baselines are GRPO with a binary in-box reward, a distance-to-centre reward (SE-GUI style) and a Gaussian reward (GUI-G2 style). Evaluation is click accuracy (point inside the target box) on ScreenSpot-Pro, ScreenSpot-v2, UI-Vision (element grounding), OSWorld-G, OSWorld-G-Refine and MMBench-GUI L2.

### Claim
Starting from Qwen3-VL-Instruct-8B with the same ~7K training samples, GUI-SD reaches 60.7% on ScreenSpot-Pro and 33.3% on UI-Vision versus 57.4% and 28.2% for the best GRPO baseline (GRPO-Gaussian), with a six-benchmark average of 68.4 vs. 65.9, while training at 4.2 h/epoch vs. 16.8 h/epoch on 8x A800.

### Claim Source
Table 2, page 7 (per-category breakdowns in Tables 6-11, pages 15-17)

### Metric
Grounding accuracy (%) = fraction of predicted click points inside the ground-truth box, higher is better; training time in hours per epoch on 8x A800-80G. Single run per method; no seeds, standard deviations or confidence intervals are reported.

### Comparison
GUI-SD vs. GRPO-Binary, GRPO-Distance and GRPO-Gaussian, all trained from Qwen3-VL-Instruct-8B on the same data (the untrained base model is also shown). Other rows of Table 2 are numbers copied from other papers and are not part of the claim.

### Falsification Criterion
Re-training both methods under matched conditions, GUI-SD does not beat GRPO-Gaussian on ScreenSpot-Pro and UI-Vision (e.g. the ScreenSpot-Pro gap falls below about 1 point or the UI-Vision gap below about 2 points), or the gap is within the seed-to-seed variation of either method, or GUI-SD is not clearly faster per epoch.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x861 at 0x1CBD1E4D580>

### Image Kind
table

### Caption
Table 2: GUI grounding accuracy on six benchmarks including ScreenSpot-V2 (SS2), ScreenSpot-Pro (SSP), MMBenchGUI (MMG), UI-Vision (UIV), OSWorld-G (OSW-G), and OSWorld-G_R (OSW-GR). Bold indicates the best results. Training time is measured in hours per epoch on 8×A800-80G. The detailed experimental results on each benchmark are in the Section C.1.

### Arxiv Url
https://arxiv.org/abs/2605.00642

### Openreview Url
https://openreview.net/forum?id=2VKnAsEMvi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.00642

###  Split
train

---

## Paper 298
### Arxiv Id
2605.00915

### Title
Learning Dynamic Evidence Routes for Vision Transformer Probing

### Authors
['Zice Wang', 'Zhenyu Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Probes on frozen vision transformers usually pool patch tokens with global average pooling (GAP) or read the [CLS] token. Either way the patches are treated as an unordered set. A sequential decoder such as a state space model (S4) can read the patches as a sequence instead, but then someone has to choose the order. Fixed 2D-to-1D scans (raster, snake, diagonal, VMamba-style four-direction sweeps) are the usual choice. The paper asks whether learning a per-image patch order from task supervision gives a better and inspectable readout of frozen features, in particular for MAE, whose [CLS] and GAP features are weak under linear probing.

### Method
SSMProbe takes the final-layer patch tokens (196 for ViT-B/16 at 224px) of a frozen backbone, here MAE (facebook/vit-mae-base). A bias-free linear scorer gives each token a scalar score. The scores are standardized within each image and matched to evenly spaced rank targets with a squared-distance cost. Sinkhorn-Knopp (20 iterations, temperature 0.1) turns this into a soft permutation, which reorders the tokens. A diagonal S4 layer (state dim 128, channels share parameters, bilinear discretization, step size initialized at 0.05 and clamped to [1e-3, 1e-1], D initialized to 0) runs over the reordered sequence. A linear classifier reads the final output. The scorer and the S4/classifier are trained jointly with cross-entropy.

The fixed-scan baselines use the same S4 decoder and classifier on deterministic orders: raster (row-major) and three four-direction families (VMamba-style row/column sweeps, snake, diagonal). Each four-direction family runs four paths with shared parameters and classifies their averaged final states. All heads are trained on detached features from one shared frozen-backbone forward pass per batch, each with its own AdamW optimizer (lr 1e-3, cosine schedule, batch size 256, no weight decay) for 5 epochs on ImageNet-1K. Results are top-1 on the validation set over five seeds.

### Claim
On frozen MAE ViT-B features on ImageNet-1K (5-epoch probe), the Sinkhorn-routed S4 probe reaches 70.33 ± 0.05% top-1, 5.55 points above the best fixed scan read by the same S4 decoder (4-dir Diagonal, 64.78 ± 0.07%) and 6.38 points above random-dynamic ordering (63.95 ± 0.06%).

### Claim Source
Table 1, page 5

### Metric
ImageNet-1K top-1 accuracy (%), higher is better; ± is the sample standard deviation over five seeds (final checkpoints).

### Comparison
Sinkhorn (learned route) + S4 vs. the same S4 decoder on raster, 4-dir VMamba-style, 4-dir Snake, 4-dir Diagonal, random-fixed and random-dynamic permutations; GAP, CLS, attention pooling, Transformer, DeepSets and Bi-GRU are also reported.

### Falsification Criterion
Under the same protocol (frozen MAE ViT-B, 5 epochs, AdamW lr 1e-3, batch 256), the Sinkhorn probe's five-seed mean is not clearly above the best fixed-scan S4 probe, e.g. the gap falls below about 1 point (versus the reported 5.55), or the Sinkhorn probe does not beat the best fixed scan at all.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x766 at 0x1CBD1E4D5E0>

### Image Kind
table

### Caption
Table 1: Frozen MAE probing on ImageNet-1K (five-seed summaries). Scan/permutation and Bi-GRU controls use final checkpoints and source-grid patch order; their error bars are sample standard deviations.

### Arxiv Url
https://arxiv.org/abs/2605.00915

### Openreview Url
https://openreview.net/forum?id=1CCRjuvAbv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.00915

###  Split
train

---

## Paper 299
### Arxiv Id
2605.01217

### Title
Asymmetric Invertible Threat: Learning Reversible Privacy Defense for Face Recognition

### Authors
['Jiabei Zhang', 'Ziyuan Yang', 'Andrew Beng Jin Teoh', 'Yi Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Face-cloaking tools such as Fawkes, LowKey and Chameleon add adversarial perturbations or personalized masks to photos so that unauthorized face recognition (FR) models fail to match the person. These defenses assume the cloak stays in place once applied. If an adversary can train a restoration or purification model (for example a diffusion purifier or an image-to-image translator) that undoes the cloak, identity can be recovered and the protection fails. The paper calls this an asymmetric adversarial attack and argues that cloaks should be trained to resist such restoration while still being reversible by the key holder.

### Method
ARFP is a ResNet-based mask generator G that takes a 112x112 face x, a 256-bit secret key k and a 64-bit nonce m. An MLP encodes (k, m) into channel-wise affine scale/shift parameters applied to intermediate generator features (Key-Conditioned Manifold Binding), and the protected image is z = x + alpha * Delta(x, k, m) with alpha = 0.05. An authorized recovery network R reconstructs x from (z, k, m), and a small decoder D recovers the nonce from z for tamper indication.

The core training component (Adversarial Restoration-Aware Training) alternates two updates: a surrogate restoration adversary A (an invertible NICE-style network) is trained to map z back to x with an L1 + L2 loss, then G, R and D are updated with A fixed to minimize lambda_rec * L1(x, R(z)) + lambda_id * L_id + lambda_MSE * nonce loss - lambda_rev * L_REV(x, A(z)), where L_id is a cosine identity loss in a pretrained FR feature space (lambda_rec = 10, lambda_id = 5, lambda_rev = 1; Adam, lr 2e-4, batch 16; TensorFlow). For evaluation, protected LFW test images (identities with at least 15 images, MTCNN-aligned) are attacked with DiffPure, CycleGAN and BINN (i-RevNet) restorers, and the Protection Success Rate (PSR = 100% minus FR accuracy) of the restored images is measured. Fawkes (High) and Chameleon are run with their official implementations as baselines.

### Claim
On the LFW test set, after restoration attacks, ARFP keeps a mean PSR of 93.4 ± 1.8 (DiffPure), 86.5 ± 2.5 (CycleGAN) and 91.2 ± 2.1 (BINN), versus 70.0 ± 8.0, 32.0 ± 12.0 and 22.0 ± 8.0 for Chameleon, the strongest baseline.

### Claim Source
Table 3, page 8

### Metric
Protection Success Rate (PSR, %, higher is better) of FR on restored protected images; ± is described as 'variance', with no statement of what it is computed over (seeds, identities or FR models)

### Comparison
ARFP vs. Chameleon and Fawkes (High), each followed by the same DiffPure, CycleGAN and BINN restoration attacks

### Falsification Criterion
Under a matched restoration attack (especially a paired BINN/i-RevNet restorer trained on protected/clean pairs), ARFP's PSR falls to within the error of Chameleon's, or ARFP's PSR under BINN drops far below ~91% (e.g. under 50%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=675x202 at 0x1CBD1E4D790>

### Image Kind
table

### Caption
Table 3: Full-scale restoration attack evaluation on the LFW test set. Mean PSR (%) ± variance.

### Arxiv Url
https://arxiv.org/abs/2605.01217

### Openreview Url
https://openreview.net/forum?id=P0mFHNVW04

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.01217

###  Split
train

---

## Paper 300
### Arxiv Id
2605.01417

### Title
Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks

### Authors
['Benjamin Warner', 'Ratna S Grandhi', 'Max Kieffer', 'Aymane Ouraq', 'Saurav Panigrahi', 'Geetu Ambwani', 'Kunal Bagga', 'Nikhil Khandekar', 'Arya Hariharan', 'Nishant Mishra', 'Manish Saravanan', 'Shamus S Yang', 'Ahmed Essouaied', 'Adepoju J Moyondafoluwa', 'Robert Scholz', 'Bofeng Huang', 'Molly Beavers', 'Srishti Gureja', 'Anish Mahishi', 'Sameed Khan', 'Maxime Griot', 'Hunar Batra', 'Jean-Benoit Delbrouck', 'Siddhant Bharadwaj', 'Ronald Clark', 'Ashish Vashist', 'Anas Zafar', 'Leema K Murali', 'Harsh Deshpande', 'Ameen Patel', 'William Brown', 'Johannes Hagemann', 'Connor Lane', 'Paul Scotti', 'Tanishq M Abraham']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Medical LLM benchmarks such as MultiMedQA are largely saturated, rely on restricted data (MedHELM), or cover few tasks or models (HealthBench). A recurring question is whether domain-specific medical fine-tuning still helps modern models or whether general-purpose models are enough. Medmarks collects 30 open benchmarks (19 verifiable in Medmarks-V, 11 open-ended in Medmarks-OE judged by LLMs), implements them as verifiers environments, and evaluates 61 models in 71 configurations, including medical fine-tunes next to their generalist base models.

### Method
Each Medmarks-V benchmark is run through the verifiers library with a vLLM server, using the benchmark's original prompt where one exists (otherwise HELM / LM Eval Harness prompts, or a minimal 'think step by step' system prompt with answer-format instructions). Models use their officially recommended sampling settings (Gemma 3 4B: temperature 1.0, top-p 0.95, top-k 60; MedGemma 4B: temperature 0.0, top-p 1.0, top-k 0; Table 8). Multiple-choice answers are scored with a lenient grader that accepts the letter, the exact answer text, or both, strips dangling thinking traces, normalises case, punctuation and whitespace, looks after common answer prefixes, and handles simple negation (Appendix I). Most multiple-choice benchmarks get three rollouts: one in the original answer order and two with shuffled answer order.

The claim compares Google's Gemma 3 4B (generalist) with MedGemma 4B (the medical fine-tune of the same base) on the same benchmarks and harness. Figure 19 plots each model's per-benchmark normalized score as a bar, with individual rollouts shown as dots. In the main text (Figure 3) the same comparison is summarised as a rise in mean win rate on Medmarks-V from 0.321 to 0.378.

### Claim
Under the Medmarks-V harness, MedGemma 4B scores higher than its base model Gemma 3 4B on MedQA (about 0.65 vs. 0.52), MedMCQA (0.55 vs. 0.46) and PubMedQA (0.73 vs. 0.64), with the three rollouts of each model not overlapping on any of the three benchmarks.

### Claim Source
Figure 19 (top panel), page 36; summarised in Figure 3, page 6

### Metric
Per-benchmark normalized score (accuracy for these multiple-choice tasks), higher is better; the Figure 19 caption does not define bars or dots; from Section 4's description of three rollouts (one original answer order plus two shuffled orders), bars appear to be the mean over rollouts and dots the individual rollouts. No std or confidence interval is reported. Values are the bar labels printed in the figure.

### Comparison
MedGemma 4B vs. Gemma 3 4B, same prompts, grader and benchmarks, each model with its recommended sampling parameters

### Falsification Criterion
Re-running both models through the Medmarks environments (three rollouts with shuffled answer orders), MedGemma 4B's MedQA, MedMCQA or PubMedQA accuracy is not higher than Gemma 3 4B's by more than the spread of the rollouts, e.g. the MedQA gap is under about 0.05.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1861x1472 at 0x1CBD1E4D880>

### Image Kind
figure

### Caption
Figure 19. Comparing the performance of Gemma 3 models to MedGemma 3 models on Medmarks-V tasks.

### Arxiv Url
https://arxiv.org/abs/2605.01417

### Openreview Url
https://openreview.net/forum?id=QnhGNjR3s2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.01417

###  Split
train

---
