# NeurIPS 2026 Papers — Batch 56

## Paper 551
### Arxiv Id
2605.25565

### Title
RotMoLE: Enhancing Mixture of Low-Rank Experts through Rotational Gating Mechanism

### Authors
['Mengyang Sun', 'MaoChuan Dou', 'Tao Feng', 'Dan Zhang', 'Yihao Wang', 'Junpeng Liu', 'Yifan Zhu', 'Jie Tang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Mixture of Low-rank Experts (MoE-LoRA) adds several LoRA adapters plus a router to a frozen LLM so that different experts can specialize when one model is fine-tuned on several tasks or languages at once. The router only gives each selected expert a scalar weight, so it can scale an expert's output but not change its direction. The paper argues this limits how well a small pool of experts can be shared across many tasks, and proposes letting the router also rotate each expert's low-rank representation.

### Method
RotMoLE replaces each MoE-LoRA update W = W0 + sum_{i in TopK(x)} g_i B_i A_i with W = W0 + sum_{i in TopK(x)} g_i B_i R_i A_i, where R_i is an r x r rotation matrix. A rotation gate theta = 2*pi*Sigmoid(x W_theta) - pi (W_theta initialized to 0) gives one angle per expert; top-k selection still uses only the softmax scaling gate g. For rank r = 2, R_i is the standard 2D rotation by theta_i. For r > 2, each expert has a learnable r-dim vector q_i; the rotation is applied in the plane spanned by A_i x and the component of q_i orthogonal to it.

In the Table 1 experiment, the adapters are added to q/k/v/o projections of only the first quarter of layers (layers 0-6 of Llama-3.2-3B, layers 0-8 of Qwen-2.5-3B). The model is jointly fine-tuned on an equal mix of CommonsenseQA, OpenBookQA and SocialIQA (batch 135 = 45 per task; about 4,000 steps for Llama and 5,500 for Qwen; SGD, lr 3e-4 with linear decay; one fixed seed). Configurations are r in {2, 3} and (n, k) in {(2, 2), (4, 2)}. The baseline is the same MoE-LoRA with only the scaling gate. The metric is accuracy per task and its average.

### Claim
Under matched joint fine-tuning on CSQA+OBQA+SIQA, RotMoLE gets higher average accuracy than the scaling-only MoE-LoRA baseline in all 8 configurations of Table 1 (Llama-3.2-3B, Qwen-2.5-3B; r in {2,3}; n,k in {2,2; 4,2}). Gains range from +0.79 to +5.68 points, e.g. Qwen-2.5-3B r=2 n=4 k=2: 61.77 vs 56.09; Llama-3.2-3B r=3 n=2 k=2: 42.55 vs 38.67.

### Claim Source
Table 1, page 7

### Metric
Accuracy (%) on each QA task and their average, higher is better; single run with fixed seed, no error bars. 'Boost' is the relative gain in average accuracy; Std./Avg. is the relative std across the three tasks, not across seeds.

### Comparison
RotMoLE vs. MoE-LoRA with a conventional softmax scaling gate, same base model, rank, number of experts, top-k, data and training schedule

### Falsification Criterion
With multiple seeds, RotMoLE's average accuracy is not higher than MoE-LoRA's beyond seed-to-seed variation in most of the 8 configurations, or in the large-gap configurations (Qwen r=2 n=4 k=2; Llama r=3 n=2 k=2; Llama r=2 n=2 k=2).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1105x694 at 0x1CBD1F5A990>

### Image Kind
table

### Caption
Table 1: Performance of Jointly Fine-Tuning on Mixed QA Tasks

### Arxiv Url
https://arxiv.org/abs/2605.25565

### Openreview Url
https://openreview.net/forum?id=uGtHLqoW8K

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.25565

###  Split
train

---

## Paper 552
### Arxiv Id
2605.25621

### Title
StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering

### Authors
['Ming Xie', 'Zizheng Huang', 'Xudong Tan', 'Chao Wang', 'Xiangyu Zeng', 'Wenxiao Wu', 'Tao Chen', 'Limin Wang', 'Yanwei Fu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Omni-modal LLMs such as Qwen3-Omni can reason jointly over video frames and audio, but they are built for offline use, where the whole clip is available before answering. In streaming use the audio-visual context keeps growing, so the model needs a bounded memory that keeps the informative parts of the past, and it also has to decide when to answer. Most existing streaming video methods use only the visual stream. This paper proposes a memory and trigger layer on top of a frozen omni-modal model and evaluates it on streaming and offline audio-visual benchmarks.

### Method
StreamOV wraps a frozen Qwen3-Omni-30B-A3B. For each incoming observation (frames plus synchronized audio), it computes query-agnostic scores (visual change from consecutive-frame differencing, audio saliency from waveform peak detection, and an audio-visual co-burst score) and query-aware scores (CLIP similarity between the query and the frame, and CLAP similarity between the query and the audio). Each score is rank-normalized within the current observation window (S = r / r_max). The audio-query score is gated by multiplying it by max(S_a, S_cob) (gated S_qa = S_qa * max(S_a, S_cob)). The scores are then combined into visual evidence E_v = max(S_qv, S_v), audio evidence E_a = max(gated S_qa, S_a) and aligned evidence E_av = max(min(S_qv, gated S_qa), min(E_v, E_a, S_cob)). E_av is subtracted from E_v and E_a (clipped at 0), and the base score is B(t) = max of the three resulting evidence values.

Memory is the union of a short-term buffer, holding the Top-K_S observations of the current window, and a long-term buffer, holding the Top-K_L observations chosen from the existing long-term entries plus the observations leaving the short-term window. Duplicates are removed, and the retained observations are fed to the frozen model in chronological order as interleaved visual-audio input. The frame budget is 32 frames on StreamingBench. A separate 18.9M-parameter cross-attention trigger reads the last prefill hidden state and decides whether to respond; it is the only trained component. The paper does not say whether the trigger is active during StreamingBench QA scoring; the accuracy gain is presumably driven by the memory construction. The baseline is the same Qwen3-Omni-30B-A3B model run offline on video sampled at 1 FPS, with audio.

### Claim
On the StreamingBench Audio-Visual QA subset, StreamOV, built on a frozen Qwen3-Omni-30B-A3B with a 32-frame evidence-guided memory, reaches 68.6% average accuracy, compared with 61.0% for the same Qwen3-Omni-30B-A3B run offline at 1 FPS with audio (+7.6 points). It is higher on all four subtasks: ER 63.6 vs 53.6, SCU 59.2 vs 40.8, SD 79.2 vs 70.4, MA 90.4 vs 79.2.

### Claim Source
Table 2, page 9

### Metric
Multiple-choice accuracy (%), higher is better; single run, no error bars or seeds reported

### Comparison
StreamOV (frozen Qwen3-Omni-30B-A3B + evidence-guided long-short term memory, 32 frames) vs. Qwen3-Omni-30B-A3B offline at 1 FPS with audio; ROMA-7B (46.1) and Qwen2.5-Omni-7B (49.6) are weaker audio-enabled baselines

### Falsification Criterion
Running Qwen3-Omni-30B-A3B with the described evidence-guided 32-frame memory on the StreamingBench Audio-Visual QA subset gives an average accuracy that is not clearly above the same model at 1 FPS (e.g., a gain of 3 points or less), or the 1 FPS baseline itself scores well above 61.0.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x444 at 0x1CBD1F5AAB0>

### Image Kind
table

### Caption
Table 2: Evaluation on online Audio-Visual and Visual-Only benchmark: StreamingBench.

### Arxiv Url
https://arxiv.org/abs/2605.25621

### Openreview Url
https://openreview.net/forum?id=kzU6tZ4CEa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.25621

###  Split
train

---

## Paper 553
### Arxiv Id
2605.26690

### Title
Self-Improvement Imitation with Biologically Guided Search for Protein Design Under Oracle Budgets

### Authors
['Ashima Khanna-Reiter', 'Dominik G Grimm']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Protein engineering can be cast as optimizing a sequence to maximize a fitness property (thermostability, binding, activity) when each measurement is expensive, so only a small number of oracle queries are available. Methods have to explore a combinatorial sequence space while keeping every query informative. Reinforcement-learning and off-policy generative approaches are sensitive to noise in the learned surrogate used to rank candidates, and most mutation proposers are position-agnostic, so they can edit residues that are functionally critical. This paper asks whether a self-improvement imitation loop, combined with structured sampling and a biologically motivated selection score, finds higher-fitness variants than existing search and RL baselines under a fixed query budget.

### Method
SILO runs an active-learning loop for N = 10 rounds with an oracle budget of K = 128 sequences per round. Candidate generation is a Markov decision process over edit trajectories: starting from the best oracle-labeled sequence found so far, a transformer policy over frozen ESM Cambrian embeddings picks a position (level-0 head over L positions) and then a replacement amino acid (level-1 head over the 20 residues), applied iteratively for d_max edit steps (each round instantiates M = 5 search instances with mutational budgets d_max in {1,2,3}); this start sequence is re-selected each round as the highest-oracle-scoring sequence in the labeled set. Trajectories are drawn with incremental stochastic beam search without replacement (beam size 32, 480 sequences scored per round).

Sampled sequences are ranked by S(x) = UCB_proxy(x) + UCB_AFS(x), where the proxy is an ensemble of three 1D CNNs retrained each round on the labeled data, UCB_proxy = mu + 0.1*sigma, and UCB_AFS is the same UCB applied to the alanine-substituted variant A(x) in which every position the agent mutated is replaced by alanine (gamma2 = 1). The top K unique sequences go to the in silico oracle (TAPE, or FLEXS ground truth for AAV); the top P = 50 oracle-labeled sequences become imitation targets, and the policy is updated by next-action cross-entropy on their action trajectories. No value function is learned. Baselines PEX, AdaLead, GFN-AL-deltaCS, MLDE and ProSpero are reproduced by the authors under the identical budget, proxy and oracle, following the ProSpero evaluation protocol.

### Claim
Under a budget of 10 active-learning rounds x 128 oracle queries, SILO reaches a maximum oracle fitness of 0.747 +/- 0.014 on AAV and 0.262 +/- 0.004 on AMIE, above every reproduced baseline (best baselines: AdaLead 0.697 +/- 0.012 on AAV, PEX 0.245 +/- 0.004 on AMIE), averaged over 5 runs.

### Claim Source
Table 1, page 7

### Metric
Maximum oracle fitness over all generated sequences (higher is better); +/- is the standard deviation over 5 independent runs

### Comparison
SILO vs. PEX, AdaLead, GFN-AL-deltaCS, MLDE and ProSpero, all re-run by the authors with the same oracle budget (N = 10, K = 128), the same proxy ensemble and the same in silico oracle

### Falsification Criterion
On AAV or AMIE, a reproduced baseline matches or exceeds SILO's mean maximum fitness, or SILO's lead over the best baseline shrinks to within one run-to-run standard deviation (about 0.014 on AAV, 0.004 on AMIE).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x311 at 0x1CBD1F5AB10>

### Image Kind
table

### Caption
Table 1: Maximum fitness attained by all methods on 8 benchmark datasets across 10 active learning rounds. Reported values are the mean and standard deviation over 5 independent runs. Values in brackets denote wildtype (x_start) fitness. Bold: the best per each task. Underline: second-best

### Arxiv Url
https://arxiv.org/abs/2605.26690

### Openreview Url
https://openreview.net/forum?id=iQpv99SOhF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.26690

###  Split
train

---

## Paper 554
### Arxiv Id
2605.26969

### Title
Recon: Reconstruction-Guided Reasoning Synthesis for User Modeling

### Authors
['Alan Zhu', 'Mihran Miroyan', 'Carolyn Wang', 'Andrew Zhou', 'Lisa Dunlap', 'Narges Norouzi', 'Joseph Gonzalez']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
User modeling uses a language model to imitate a specific person's next action (for example their next conversation turn) from a corpus of their past context-action pairs. Recent work augments these corpora with synthesized reasoning traces, usually produced by prompting a model with both the context and the observed action. Such traces are post-hoc rationalizations: they can be consistent with the action without explaining why that action was chosen over plausible alternatives, so they may add little predictive signal when retrieved as in-context examples for new contexts.

### Method
Backward Synthesis (the baseline) prompts a reasoning model Mr with a context c and the ground-truth action a* and keeps a single first-person 'thought process' trace (prompt in Appendix C.1; temperature 0.7). Recon-Select samples N = 4 candidate traces from the same Backward Synthesis prompt (temperature 1.0), asks the action model Ma to reconstruct the action from (c, trace) only, scores the reconstructions against a* with a Gemini-3.1-Flash-Lite judge (all N candidates shown in one call, each given an alignment score in [0, 1] on style, intent and values; prompt in Appendix C.2), and keeps the trace whose reconstruction is most aligned. The reconstructor uses temperature 0.7. In the main setting Mr = Ma = Qwen3-8B. The corpus-augmentation step is applied to every retrieved training pair.

Evaluation: for each test context, the same retrieved training context-action pairs are augmented with either Backward Synthesis or Recon-Select traces and fed to the same action model (Qwen3-8B, default sampling) to generate the user's next turn (Eq. 1). k = 8 training pairs are retrieved per test context with Qwen3-4B-Embedding, using contexts as both keys and queries (Appendix D.2). A Gemini-3.1-Flash-Lite judge compares the two generated actions against the ground-truth turn pairwise (A/B order randomized), and the win rate of Recon-Select is reported excluding ties. SCOTUS data: oral-argument transcripts of Justices Antonin Scalia (2007-2015) and William Brennan (1969-1976) from the public walkerdb/supreme_court_transcripts (Oyez) mirror; per Justice about 4,096 training target turns (retrieval pool) and 512 test target turns, split at the session level with seed 42; context truncated to 4,096 tokens.

### Claim
On the SCOTUS domain with Qwen3-8B as both reasoning and action model, retrieval-augmented action generation using Recon-Select traces beats Backward Synthesis traces with a 61.3% non-tied win rate (p < 0.001; Scalia 59.6% over n = 213, Brennan 62.7% over n = 244), and 54.7% pooled over all four domains.

### Claim Source
Figure 3 (left), page 6; per-user numbers in Table 3, page 24

### Metric
Pairwise win rate of Recon-Select over Backward Synthesis as judged by Gemini-3.1-Flash-Lite against the ground-truth turn, ties excluded, higher is better (50% = parity). Error bars are the paper's 95% confidence intervals (how they are computed is not stated for Figure 3; the disjoint-judge result in Appendix E.3 uses bootstrapped CIs); asterisks are the paper's significance tests against 50%. Single run, no seeds.

### Comparison
Recon-Select (best of 4 Backward Synthesis traces by action reconstruction) vs. Backward Synthesis (one trace), same retrieved examples, same Qwen3-8B action model, same test contexts

### Falsification Criterion
Rebuilding the SCOTUS setup (Scalia and Brennan, ~512 test turns each) with Qwen3-8B and a comparable LLM judge, Recon-Select's pooled non-tied win rate over Backward Synthesis is not significantly above 50% (95% CI includes 50%), or falls below ~55%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x633 at 0x1CBD1F5ACC0>

### Image Kind
figure

### Caption
Figure 3: Recon-Select and E2E-GRPO results. Win rates against Backward Synthesis across four domains and overall. (Left) On Qwen3-8B, Recon-Select achieves a 54.7% overall win rate over baseline. E2E-GRPO achieves only a 38.4% win rate, indicating that optimizing for action accuracy alone does not produce transferable reasoning traces. (Right) On GPT-5-mini, Recon-Select achieves a 53.5% overall win rate, demonstrating consistent improvements from reconstruction-based selection. Asterisks denote win rates significantly exceeding 50% (*p < 0.05, **p < 0.01, ***p < 0.001). 95% confidence intervals shown.

### Arxiv Url
https://arxiv.org/abs/2605.26969

### Openreview Url
https://openreview.net/forum?id=RDVTaTGEKI

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.26969

###  Split
train

---

## Paper 555
### Arxiv Id
2605.27079

### Title
Trust Region Q Adjoint Matching

### Authors
['Yonghoon Dong', 'Kyungmin Lee', 'Changyeon Kim', 'Jaehyuk Kim', 'Jinwoo Shin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Pretrained flow-matching policies are attractive priors for robot control, but fine-tuning them with off-policy RL is unstable because the action is produced by a multi-step denoising chain. Q-learning with Adjoint Matching (QAM) avoids backpropagating through that chain by casting policy improvement as a stochastic optimal control (SOC) problem whose terminal cost is the negative learned critic. With a fixed temperature, however, errors in the learned critic can be amplified exponentially into large policy errors, and QAM can drift far from the pretrained policy and collapse, even with gradient clipping.

### Method
TRQAM keeps QAM's training loop (TD critic update, sample a trajectory from the fine-tuned memoryless SDE, solve the lean adjoint ODE, minimize the Adjoint Matching loss) but inserts a trust-region parameter λ inside the controlled SDE: the total diffusion is fixed, so λ only scales the control term via σ(τ) = sqrt(2(1−τ)/(λτ)). By Girsanov's theorem, λ is then exactly the weight of the path-space KL between the fine-tuned and pretrained sampling processes in the SOC objective (QAM is the special case λ = 1). The path-space KL is estimated for free from the velocity difference already computed in the loss (Eq. 6), smoothed by an EMA, and λ is updated by projected dual descent λ ← max(0, λ + η(D − ε_KL)) to keep the KL within a per-domain budget ε_KL tuned from {0.5, ..., 4.0}.

Evaluation: 50 reward-based single-task OGBench tasks (10 domains × 5 tasks). All methods are pretrained for 300K steps with behavior cloning, then fine-tuned offline for 1M steps; success rate is averaged over 8 seeds. Baselines are FQL, CGQL-Linex, DSRL, IFQL, QAM and QAM-E, using the per-domain hyperparameters reported as optimal in the QAM paper. Manipulation tasks use action chunks of size 5.

### Claim
After 1M offline training steps on 50 OGBench tasks (8 seeds), TRQAM reaches 68% mean success versus 46% for the best baseline (DSRL), 45% for QAM-E and 35% for QAM; on the cheap 1M-data domain cube-double it scores 81 ± 3 vs. QAM 71 ± 2 and DSRL 72 ± 4.

### Claim Source
Table 1, page 8 (per-task results in Table 16, page 38)

### Metric
Offline success rate (%) after 1M gradient steps, higher is better; ± is one standard deviation over 8 seeds of the 5-task domain aggregate (no ± is given for the 50-task average)

### Comparison
TRQAM vs. FQL, CGQL-L, DSRL, IFQL, QAM and QAM-E, all initialized from the same BC-pretrained flow policy with the same training schedule

### Falsification Criterion
Re-running TRQAM and QAM (same pretrained checkpoint, 8 seeds, 1M offline steps) on a domain such as cube-double or scene, TRQAM's 5-task mean success is not clearly above QAM's (gap within about one seed std), or across the 50 tasks TRQAM's mean is not clearly above the best baseline (e.g. less than ~10 points above DSRL).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1347x569 at 0x1CBD1F5AD20>

### Image Kind
table

### Caption
Table 1: Offline RL on 50 OGBench [40] tasks at 1M training steps (8 seeds). Mean success rate (%) with ±1 standard deviation. Per-task results for all 50 tasks are in Table 16.

### Arxiv Url
https://arxiv.org/abs/2605.27079

### Openreview Url
https://openreview.net/forum?id=o0QcqHlW1x

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27079

###  Split
train

---

## Paper 556
### Arxiv Id
2605.27097

### Title
Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning and Implicit Bias

### Authors
['James Town', 'Etienne Boursier', 'Ben Lewis', 'Matthias Englert', 'Ranko Lazic']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Gradient descent from small initialization is believed to give neural networks an implicit bias toward simple, low-norm solutions, but for two-layer ReLU networks trained on regression this is mostly unproven. Orthogonal training data is a tractable setting. Earlier work showed that gradient flow reaches the minimum-ℓ2-norm interpolator only with width exponential in the number of samples n, and that with mild overparameterization (width m of order log n) it interpolates but not at minimum norm. How large the norm of the reached interpolator is in that mild regime was open.

### Method
The paper analyzes gradient flow for a two-layer ReLU network trained with squared loss on n orthonormal inputs, as the initialization scale goes to 0. It proves that training follows a saddle-to-saddle jump process in which one new neuron activates at each saddle, computable without training via Algorithm 1. From this it derives Theorem 3: with high probability half the learned interpolator's squared parameter norm is at most 5(√n₊ + √n₋)·max|yᵢ| (i.e. ‖θ‖² ≤ 10(√n₊ + √n₋)·max|yᵢ|), where n₊ and n₋ count the positive and negative labels. The minimum-norm interpolator has squared norm 2√(Σ_{yᵢ>0} yᵢ²) + 2√(Σ_{yᵢ<0} yᵢ²) (eq. 2), which is also of order √n for bounded labels.

Experiment for Figure 5 (Appendix A.2): inputs are the n×n identity matrix (the dynamics are rotation invariant, so any orthonormal basis behaves the same) and labels are i.i.d. standard Gaussians. Width is m = ⌈ln(10000·n)/ln(4/3)⌉. Initialization is balanced and small: hidden neurons have random directions and norm 10⁻³⁰/√m, and output weights have random sign and absolute value 10⁻³⁰/√m. Training uses full-batch gradient descent on the MSE loss with learning rate 0.5, for 10⁶ epochs or until the loss reaches 10⁻¹⁰. The squared ℓ2 norm of all final parameters is recorded and compared with the optimal squared norm from eq. 2. Each n is run 3 times; the caption says the labels are redrawn per run and the text says the initial weights are.

### Claim
For n from about 32 to 10⁵ orthonormal points with Gaussian labels and width m ≈ log(n), gradient descent from 10⁻³⁰-scale initialization reaches an interpolator whose squared parameter norm grows like √n (log-log slope ≈ 1/2). It stays within a roughly constant factor of about 1.3-1.7 of the minimum-norm interpolator, e.g. about 1340 vs. 885 at n = 10⁵.

### Claim Source
Figure 5, page 18 (Appendix A.2)

### Metric
Squared ℓ2 norm of all network parameters after training (lower is better; the optimum is the min-norm interpolator from eq. 2). Points are means over 3 runs and shaded bands are min/max over runs (barely visible). Values below are read off a log-log plot and are approximate.

### Comparison
Achieved squared norm after GD training vs. the analytic minimum-norm interpolator squared norm, across n

### Falsification Criterion
Retraining with the stated setup, the ratio of achieved to optimal squared norm grows steadily with n (e.g. above ~2.5 by n = 10⁴-10⁵, or a log-log slope clearly above 1/2 for the achieved norm), or the network fails to interpolate with m = ⌈ln(10000n)/ln(4/3)⌉.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1255x827 at 0x1CBD1F5AE10>

### Image Kind
figure

### Caption
Figure 5: We train a two-layer ReLU network with increasing data dimensionality and number of data points n, and plot the square of the norm of of the parameters of the final network as well as that of the optimal interpolator (see eq. (2)). The hidden layer size m increases logarithmically in n, and we use a balanced initialization of scale 10^-30/√m. Each value plotted is the mean over three runs, with each run using fixed orthogonal inputs and different random labels which are standard Gaussians. We use full batch gradient descent with a learning rate of 0.5 for one million epochs or until the loss reaches 10^-10. The area between the minimum and maximum values is shaded, however they are relatively concentrated.

### Arxiv Url
https://arxiv.org/abs/2605.27097

### Openreview Url
https://openreview.net/forum?id=ouh5P3tlCS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27097

###  Split
train

---

## Paper 557
### Arxiv Id
2605.27284

### Title
FineVLA: Fine-Grained Instruction Alignment for Steerable Vision-Language-Action Policies

### Authors
['Xintong Hu', 'Xuhong Huang', 'JINYU ZHANG', 'Yutong Yao', 'Yuchong Sun', 'Qiuyue Wang', 'Mingsheng Li', 'Yitao Liu', 'Yixuan Chen', 'Yingming Zheng', 'Shuai Bai', 'Tao Yu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-Language-Action (VLA) policies are usually trained on robot trajectories paired with short goal-level instructions such as 'pick up the cup'. These instructions leave out how the task is executed (which arm, approach direction, contact region, rotation direction), so policies cannot be steered on those factors and get no language signal about them during training. The paper builds human-verified fine-grained, process-level instructions for open robot datasets and asks whether training on them, alone or mixed with the original goal-level instructions, helps or hurts policy learning.

### Method
FineVLA-Tool unifies 972K trajectories from 10 open robot datasets, picks 47,159 representative trajectories by DTW-based clustering, and annotates them with ten-dimension fine-grained descriptions (Qwen3.5-Plus draft, then human verification). For policy experiments, Section 3.2 builds two parallel datasets: an FG dataset (the annotated representative trajectories, each paired with its fine-grained description; 5,872 for AlohaMix) and a Raw dataset (all source trajectories with their original goal-level instructions; 86,662 for AlohaMix), and the FG:Raw ratio is the probability of sampling from each dataset at every training step. Appendix A.4.4 instead describes every trajectory as having both a Raw and an FG instruction, with the ratio setting the per-trajectory probability of drawing each. In both descriptions, trajectories shared by the two variants have identical action labels and visual observations; only the paired text differs. Seven settings are compared: Raw-only, 1:4, 1:2, 1:1, 2:1, 4:1, FG-only.

The policy is StarVLA-OFT (Qwen3.5-4B vision-language backbone plus an MLP head regressing continuous action chunks with L1 loss), pretrained for 100k steps on AlohaMix (86,662 ALOHA-compatible dual-arm episodes from RDT, RoboCOIN and RoboMIND, 5,872 of which have FG annotations). It is then fine-tuned for 100k steps on the RoboTwin Clean+Random training set (27,500 trajectories), with the FG:Raw mixture applied during this fine-tuning stage according to Section 4.1. Policies are evaluated on the official RoboTwin Easy and Hard splits with 20 episodes per task, and the per-task success rates are averaged.

### Claim
With StarVLA-OFT pretrained on AlohaMix, training with FG:Raw = 1:1 instruction mixing reaches 86.8% / 82.5% RoboTwin success (Easy/Hard) versus 71.8% / 71.4% for Raw-only and 78.3% / 76.1% for FG-only, with identical trajectories and actions.

### Claim Source
Table 4, page 9 (repeated as Table 22, page 36)

### Metric
RoboTwin task success rate (%), higher is better, averaged over tasks with 20 episodes per task; single run per configuration, no error bars reported

### Comparison
FG:Raw = 1:1 mixed instructions vs. Raw-only (original goal-level instructions) and FG-only, same architecture, data, actions and training budget

### Falsification Criterion
Under the same setup, the 1:1 mixture does not beat Raw-only on RoboTwin by a margin clearly larger than seed-to-seed variation (e.g. the Easy gain falls well below ~15 points or vanishes across seeds), or FG-only matches or beats the 1:1 mixture.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x422 at 0x1CBD1F5AFF0>

### Image Kind
table

### Caption
RoboTwin simulation success rate (%). We compare three training settings (RDT-OFT, RDT-GR00T, and AlohaMix-OFT) under seven FG:Raw instruction ratios. Easy/Hard follow the official RoboTwin splits. Best value per column is bold.

### Arxiv Url
https://arxiv.org/abs/2605.27284

### Openreview Url
https://openreview.net/forum?id=Cq60zqtx7v

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27284

###  Split
train

---

## Paper 558
### Arxiv Id
2605.27286

### Title
Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling

### Authors
['Yiding Liu', 'Yifan Hu', 'Hongjie Xia', 'Peiyuan Liu', 'Hongzhou Chen', 'Xilin Dai', 'Zewei Dong', 'Jiang-Ming Yang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Time series foundation models (TSFMs) are pretrained on large cross-domain corpora and applied zero-shot to new forecasting tasks. Most are univariate: each series is forecast from its own history only. Multivariate TSFMs such as Chronos-2 use group attention among the raw variates of a dataset, so the model must handle variates with different meanings and counts across datasets. The authors argue that this raw-space mixing contributes little in practice, and that a model with an explicit latent space for cross-variate interaction can actually exploit cross-variate information.

### Method
Falcon-X is a 591M-parameter encoder-only TSFM. Each variate is normalized (arcsine of the z-scored value), concatenated with relative timestamps and an observation mask, patched (length 16) and processed by 16 Time Attention layers independently per variate. Variate Attention then projects each entity's m_i variates onto C = 6 learned prototypes via a differential attention (softmax over positive prototype keys minus λ times softmax over negative prototype keys), applies 16 layers of attention over all entities' prototype tokens (Latent Entity Attention), and routes the result back to each variate (Variate Reassembly Router) with a sigmoid-gated residual onto the temporal embedding. A linear quantile head produces probabilistic forecasts.

For the inference comparison (Section 5.3, Figure 7b) the same pretrained checkpoint is evaluated on GIFT-Eval in two modes: multivariate inference (all variates of a multivariate series are passed together, so cross-variate attention is active) and univariate inference (each variate is forecast on its own). The same is done for Chronos-2 with group attention on and off. The metric is MASE aggregated over GIFT-Eval's 97 dataset/frequency/horizon configurations (geometric mean, as in the leaderboard).

### Claim
On GIFT-Eval, running the released Falcon-X checkpoint with multivariate inference gives overall MASE 0.687 vs. 0.693 with univariate (channel-independent) inference, while Chronos-2 gives 0.698 in both modes.

### Claim Source
Figure 7b, page 11

### Metric
MASE (lower is better), aggregated over all GIFT-Eval configurations; values are printed on the bars; no error bars or seeds reported (inference is a single deterministic evaluation)

### Comparison
Falcon-X multivariate inference vs. Falcon-X univariate inference (same checkpoint); Chronos-2 with vs. without group attention as reference

### Falsification Criterion
Evaluating the released Falcon-X checkpoint on GIFT-Eval in both modes gives no MASE improvement from multivariate inference (multi ≥ uni), or the improvement is confined to univariate tasks; alternatively, Chronos-2's multivariate mode is found to improve on its univariate mode by a similar or larger amount.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1319x463 at 0x1CBD1F5B110>

### Image Kind
figure

### Caption
Figure 7: (a) Ablation studies validating the necessity of key architectural components and training strategies. (b) Inference paradigm comparison, highlighting our robust multivariate modeling against Chronos-2.

### Arxiv Url
https://arxiv.org/abs/2605.27286

### Openreview Url
https://openreview.net/forum?id=ekOExPyuZS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27286

###  Split
train

---

## Paper 559
### Arxiv Id
2605.27336

### Title
PARE: Pruning and Adaptive Routing for Efficient Video Generation

### Authors
['Yutong Wang', 'Yunke Wang', 'Tianfan Xue', 'Yu Qiao', 'Yaohui WANG', 'Xinyuan Chen', 'Chang Xu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video diffusion transformers such as Wan2.1-14B produce high-quality videos, but every denoising step passes through 40 wide transformer blocks, and generation takes about 50 steps with classifier-free guidance. Structural compression methods cut per-step cost by pruning blocks or channels, but they fix one reduced architecture for all inputs and timesteps, and they treat all attention heads the same. The paper asks whether pruning that knows which heads are spatial and which are temporal, combined with input-adaptive block skipping, can roughly halve per-step compute while keeping VBench quality close to the teacher.

### Method
Width: each self-attention head is scored with a WANDA-style magnitude criterion (||W_O slice|| x ||attention-weighted value||) on 200 calibration samples across 10 timestep bins. Heads are classified as spatial (intra-frame attention ratio > 0.7), temporal (< 0.3) or mixed, and temporal-head scores are multiplied by 1.5 so that low-magnitude motion heads are not pruned. 30% of self-attention heads, cross-attention heads and FFN neurons are removed; FFN neurons are ranked by ||W_up row|| x ||W_down col|| and selected greedily while skipping neurons with high cosine similarity to ones already kept. Stage I distils the width-pruned student from the frozen teacher (feature matching + teacher-velocity + data-velocity + temporal-difference losses; 7K steps, 30K video-text pairs, 4xH200).

Depth: a small MLP router takes a sinusoidal timestep embedding and a content embedding (noisy-latent statistics for T2V, CLIP image embedding for I2V) and outputs per-block logits. The top-K(t) blocks are executed, where K(t) decreases linearly from 35 at high noise to 20 at low noise (first and last blocks always on), with straight-through gradients. Stage II jointly trains the student and router for another 7K steps. Evaluation is VBench (6 dimensions plus their average) with 50 FlowUniPC steps and CFG 5.0.

### Claim
On Wan2.1-T2V-14B, PARE (width pruning + adaptive block routing, 6.7B active params, 52% fewer) reaches a VBench 6-dimension average of 77.10, which is 2.42 points above the best structural-compression baseline NeoDragon (74.68 at 25% reduction) and above F3-Pruning (69.84) and ICMD (56.37), and 0.60 below the unpruned 14B teacher (77.70).

### Claim Source
Table 1, page 8

### Metric
VBench average of Subject Consistency, Background Consistency, Aesthetic Quality, Imaging Quality, Motion Smoothness and Dynamic Degree (%, higher is better); single run, no error bars reported

### Comparison
PARE vs. NeoDragon, ICMD and F3-Pruning applied to the same Wan2.1-T2V-14B teacher, all sampled with 50 steps and CFG; teacher as upper reference

### Falsification Criterion
A re-run of PARE on Wan2.1-T2V-14B at about 50% fewer active parameters scores a VBench average no higher than a NeoDragon-style block-pruned model at 25% reduction trained on the same data, or falls more than about 2 points below the teacher.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x719 at 0x1CBD1F5B260>

### Image Kind
table

### Caption
Table 1: Text-to-video generation results on VBench. We report VBench dimension scores (%). Bold: best among compressed methods. Underline: second best. Highlighted: our full method.

### Arxiv Url
https://arxiv.org/abs/2605.27336

### Openreview Url
https://openreview.net/forum?id=WSWLqEZjZV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27336

###  Split
train

---

## Paper 560
### Arxiv Id
2605.27490

### Title
Tree Search With Predictions

### Authors
['Michael Dinitz', 'Bob Dong']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In 'algorithms with predictions', an algorithm gets a possibly wrong hint and should do better the more accurate the hint is. The textbook example is searching a sorted array: with a predicted position, doubling binary search finds the target in O(log η) queries, where η is the prediction error. A sorted array is a path graph, so a natural generalization is searching a tree. Each query to a node returns the neighbor on the path toward the hidden target. Without a prediction, centroid search needs O(log n) queries. The paper asks whether a predicted node s can bring the cost down to something that depends on dist(s, t).

### Method
The paper proves that O(log dist(s,t)) is impossible on general trees. It then gives 'k-spine search' for trees of pathwidth k. Using a recursive decomposition (Suderman's 'main path'), removing a spine path leaves subtrees of pathwidth at most k-1. The algorithm runs doubling binary search along the spine from the point nearest the prediction, finds which off-spine subtree holds the target, and recurses. This takes O(k log dist(s,t)) queries. In the implementation, the prediction is queried first, and the search then starts from the lowest decomposition component consistent with the direction the oracle returns (Appendix C).

Experiments: four graphs from the Network Repository (Luxembourg road network, sc-msdoor, soc-orkut-dir, soc-orkut) are each turned into a DFS spanning tree rooted at a low-degree peripheral vertex (for directed graphs, after taking the undirected largest connected component). The exact pathwidth is k = 5-6. For each prediction error d, ordered (prediction, target) pairs at tree distance d are sampled uniformly. All three algorithms run on the same pairs: centroid search (no prediction), k-spine search, and naive trace (walk from the prediction toward the target, which takes d+1 queries). The reported quantity is the average number of oracle queries at each d.

### Claim
On DFS trees of four real-world graphs (pathwidth 5-6, 115K-3.1M nodes), k-spine search uses fewer average oracle queries than both centroid search and naive trace over an intermediate range of prediction errors: d = 10-22 (Luxembourg), 10-43 (sc-msdoor), 10-53 (soc-orkut-dir) and 10-67 (soc-orkut). Inside that range it typically uses about 11-14 queries, against roughly 14-17 for centroid search.

### Claim Source
Figure 1, page 9 (summarized in Table 1, page 9)

### Metric
Average number of oracle queries at a fixed prediction-error distance d (lower is better). No error bars, seeds or per-d sample counts are reported.

### Comparison
k-spine search (Algorithm 1, prediction-based) vs. centroid search (no prediction) and naive trace (follow the oracle from the prediction), on identical sampled (prediction, target) pairs

### Falsification Criterion
With a reasonably large number of sampled pairs per d, k-spine search's average query count is not below both centroid search and naive trace over most of the stated d interval on some dataset, or the empirical crossing with centroid search falls far below the reported value (e.g., below d = 15 on sc-msdoor or the Orkut trees).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x744 at 0x1CBD1F5B380>

### Image Kind
figure

### Caption
Figure 1: Zoomed pre-crossing results. The shaded region marks distances where k-spine search uses fewer average oracle queries than both baselines.

### Arxiv Url
https://arxiv.org/abs/2605.27490

### Openreview Url
https://openreview.net/forum?id=V2S3XOjOz5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.27490

###  Split
train

---
