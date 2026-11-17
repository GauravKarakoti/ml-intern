# NeurIPS 2026 Papers — Batch 66

## Paper 651
### Arxiv Id
2606.17833

### Title
HumanoidArena: Benchmarking Egocentric Hierarchical Whole-body Learning

### Authors
['Taowen Wang', 'zikang xie', 'Bin Yang', 'Yunheng Wang', 'Zizhao Yuan', 'Yuetong Fang', 'Yixiao Feng', 'Yichi Wang', 'Xingyu Chen', 'Haodong Chen', 'Qiwei Wu', 'Weisheng Xu', 'Lihan Chen', 'Lusong Li', 'zeng zecui', 'Renjing Xu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Humanoid robots doing whole-body interaction (kicking a ball, sitting on a sofa, stepping between desks) are often controlled hierarchically. A high-level visuomotor policy predicts an intermediate whole-body action, and a low-level general motion tracker (GMT), an RL-trained controller, turns it into stable joint targets. If the intermediate action is a shared interface, a policy trained with one tracker could in principle be deployed with another. Existing benchmarks do not test whether this works. HumanoidArena is a simulated benchmark of 7 leg-critical tasks built to measure that policy-tracker interface directly.

### Method
In Isaac Lab, a Unitree G1 humanoid is teleoperated through VR, from an egocentric view, to collect 100 successful demonstrations per task per GMT backend (TWIST2 and SONIC). Both backends receive the same 40D canonical action: planar root motion, root height, root orientation, 29 joint targets and binary hand open/close. A GMT-specific adapter maps this action into each tracker's input format. High-level policies (ACT, Diffusion Policy, Flow Matching, pi0.5; LeRobot implementations, 100k gradient steps each) take the egocentric RGB image, a 64D proprioceptive state and the task instruction, and predict the 40D action. A separate policy is trained per task and per GMT.

In-GMT evaluation deploys a policy with the tracker that produced its training data. Cross-GMT evaluation deploys the same trained policy with the other tracker. Every configuration is run with 3 seeds x 20 rollouts = 60 episodes on identical held-out initializations. The paper reports the absolute drop Delta_cross = SR_in - SR_cross and the retention Ret = SR_cross / SR_in.

### Claim
Diffusion Policy trained on TWIST2 demonstrations and deployed with the SONIC tracker loses most of its success rate on all 7 tasks: Football 46.7% -> ~21.7%, DoubleDesk 10.0% -> 0%, P&PBox 50.0% -> 0%, OpenDoor 68.3% -> 0%, SitSofa 73.3% -> 0%, Boxing 51.7% -> ~1.7%, VisNavi 30.0% -> ~16.7% (retention 0-56%). Across all 4 policies, 22 of the 28 TWIST2->SONIC entries reach 0% retention.

### Claim Source
Table 2, page 9 (in-GMT success rates with seed std in Table 1, page 8)

### Metric
Task success rate over 60 rollouts (3 seeds x 20), higher is better. The table reports absolute drop Delta_cross (points) and retention Ret = SR_cross/SR_in. In-GMT SRs come with mean +/- std over 3 seeds (Table 1). Cross-GMT entries have no error bars.

### Comparison
The same trained high-level policy deployed with its training GMT (in-GMT) vs. with the other GMT (cross-GMT). The headline case is DP trained on TWIST2 data and deployed with TWIST2 vs. with SONIC.

### Falsification Criterion
Using the released TWIST2 demonstrations and the paper's evaluation protocol, a Diffusion Policy deployed with SONIC keeps SR within about one in-GMT seed std (<=12 points) of its TWIST2 in-GMT SR on most of the 7 tasks. Equivalently, retention is above roughly 80% on most tasks rather than near 0%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x394 at 0x1CBD1FDD4C0>

### Image Kind
table

### Caption
Table 2: Cross-GMT evaluation. T->S denotes policies trained on TWIST2 demonstrations and deployed with the SONIC backend, while S->T denotes the reverse direction. Each policy entry reports absolute cross-GMT drop Delta_cross (lower is better) / relative transfer retention Ret (higher is better), computed with respect to the corresponding matched in-GMT performance. AFR (lower is better) denotes the task-level average fall rate under each cross-GMT deployment direction, measuring tracker-induced stability failures.

### Arxiv Url
https://arxiv.org/abs/2606.17833

### Openreview Url
https://openreview.net/forum?id=r3Vj07V062

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.17833

###  Split
train

---

## Paper 652
### Arxiv Id
2606.18195

### Title
Learning from the Self-future: On-policy Self-distillation for dLLMs

### Authors
['Yifu Luo', 'Zeyu Chen', 'Haoyu Wang', 'Xinhao Hu', 'Yuxuan Zhang', 'Zhizhou Sha', 'Shiwei Liu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion LLMs (dLLMs) such as LLaDA generate text by iteratively unmasking tokens in any order rather than left to right. Their reasoning can be improved by RL with verifiable rewards (e.g. diffu-GRPO), but that uses sparse outcome rewards and needs thousands of optimization steps. On-policy self-distillation (OPSD), where one model acts as both student and a teacher that sees privileged information, gives dense supervision and has worked for autoregressive LLMs. There, the privileged information (a reference solution) is appended to the prompt and the loss is a per-token KL, which assumes left-to-right generation and does not fit dLLMs.

### Method
d-OPSD (on LLaDA-8B-Instruct, LoRA r=128) has the student sample a full denoising trajectory for a prompt (resampling up to k=8 times until the final answer is correct). At each denoising step t, the student input is the current partially masked sequence; the teacher input is the same sequence with a random 25% (rho_teacher = 0.25) of the still-masked positions filled in with the student's own final answer tokens, i.e. the 'self-future' used as suffix conditioning. The teacher is frozen at the initial policy. The loss is the reverse KL between student and teacher token distributions, averaged over the top-k most confident masked positions that the teacher would unmask at that step (step-level supervision), with pointwise KL clipping at 0.05, averaged over steps.

The AR-style OPSD baseline (Table 4) follows Zhao et al. (2026): the teacher instead gets the dataset's reference reasoning solution appended to the prompt as a prefix, while the step-level divergence, model, and training setup are kept the same. Both are evaluated at generation length 256 (block diffusion, block length 32, 128 denoising steps) on GSM8K and MATH500 test sets, reporting the best accuracy over checkpoints evaluated every 25 steps up to step 500.

### Claim
With LLaDA-8B-Instruct at generation length 256, using the model's own sampled answer as suffix privileged information (d-OPSD) beats the AR-style OPSD teacher that prefixes the reference solution: GSM8K 81.0 vs. 78.4 and MATH500 37.2 vs. 33.4 (base model 76.0 / 31.8).

### Claim Source
Table 4, page 8

### Metric
Test accuracy (%) on GSM8K and MATH500, higher is better; single run, best checkpoint over evaluations every 25 steps; no error bars reported

### Comparison
d-OPSD (self-generated answer as suffix teacher context) vs. AR-style OPSD (reference solution as prefix teacher context) vs. untrained LLaDA-8B-Instruct, with the same step-level reverse-KL objective

### Falsification Criterion
Under matched training budget and checkpoint selection, AR-style OPSD reaches GSM8K accuracy within ~1 point of d-OPSD, or matches/exceeds it on MATH500 (gap < ~2 points), or the gap disappears across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=522x291 at 0x1CBD1FDD5B0>

### Image Kind
table

### Caption
Table 4: Reasoning performance Comparison between AR-style OPSD and our approach. Generation length is 256. Our teacher construction outperforms the AR-style baseline.

### Arxiv Url
https://arxiv.org/abs/2606.18195

### Openreview Url
https://openreview.net/forum?id=JFXGRuSGIK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.18195

###  Split
train

---

## Paper 653
### Arxiv Id
2606.18543

### Title
CEO-Bench: Can Agents Play the Long Game?

### Authors
['Haozhe Chen', 'Karthik Narasimhan', 'Zhuang Liu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Most agent benchmarks (SWE-bench, WebArena, tau-bench) test short episodes with a clear goal and quick feedback. Real-world work often needs long chains of decisions under uncertainty: reading noisy signals, coping with delayed consequences, adapting to a changing environment, and coordinating many interdependent actions. Earlier long-horizon simulations such as Vending-Bench involve a narrow set of decisions in a mostly stable world. CEO-Bench asks whether current LLM agents can run a simulated software startup for 500 days and grow its cash.

### Method
The simulator models a subscription-software company that starts with $1M cash and zero customers; the score is cash on hand at day 500, and the run ends in bankruptcy if cash drops below zero. Agents act once per simulated week (unlimited turns) through a Python package (34 tools: pricing, ads, development/R&D, capacity, support, enterprise deals, market research, social media) and a 19-table SQL database. Customer preferences, channel effectiveness and competitor moves are hidden and stochastic. Each model is run 3 times with random seed 42 at maximum reasoning effort, using the authors' minimal terminal harness (bash, read-file, edit-file), which clears history each week and keeps only the system prompt and an agent-editable memory file. The best run is the bankruptcy-free run with the highest ending cash; if all runs went bankrupt, it is the run that lasted longest.

The rule-based baseline makes no LLM calls. It fixes a price book, model tiers and quotas; spends $200/day on global development plus fixed targeted development and (from day 20) targeted ads on the highest-yield channel for the chosen customer groups, while cash stays above a floor; sets ops spend to max(100, 0.05 x active subscribers); and adjusts capacity toward 80% utilization. A grid of 24 configurations (Table 4, Appendix B) was evaluated on seed 42. The best one (mid price book, target S1 only, heavy spend, $100K floor) ends with $15.76M.

### Claim
On the 500-day CEO-Bench simulation (seed 42), every evaluated LLM agent's best of 3 runs finishes below the rule-based baseline's $15,756,408: the best agent, Claude Fable 5, reaches $12,630,078 (and goes bankrupt in 1 of 3 runs), GPT-5.6 Sol $11,313,982, Claude Opus 4.8 $2,399,209, and all other models finish below the $1M starting cash.

### Claim Source
Table 3, page 9 (baseline details in Appendix B, Table 4, page 30)

### Metric
Final cash on hand at day 500 in USD (higher is better), best of 3 runs per model; no error bars on cash. Mean survival days ± std over the 3 runs is reported separately.

### Comparison
16 LLM agents (same minimal harness) vs. the best grid-searched non-LLM rule-based policy, all on seed 42

### Falsification Criterion
The released rule-based configuration does not reach about $15.76M on seed 42, or a rerun of a top agent (e.g. Claude Fable 5 or GPT-5.6 Sol, same harness, max reasoning effort) finishes above the rule-based baseline's final cash.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1355x655 at 0x1CBD1FDD610>

### Image Kind
table

### Caption
Table 3. Benchmark results summary. Most models fail to avoid bankruptcy or finish below the initial $1,000,000 cash balance. Claude Fable 5, GPT-5.6 Sol, and Claude Opus 4.8 are the only evaluated models whose best runs finish above the starting balance, and all evaluated models remain below the rule-based baseline and the estimated upper bound of attainable final cash. CEO-Bench presents a challenging task for existing models.

### Arxiv Url
https://arxiv.org/abs/2606.18543

### Openreview Url
https://openreview.net/forum?id=GtZU4mP4EI

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.18543

###  Split
train

---

## Paper 654
### Arxiv Id
2606.18587

### Title
Dual Dimensionality for Local and Global Attention

### Authors
['Zhiyuan Wang', 'Xuan Luo', 'Sirui Zeng', 'Xifeng Yan']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In decoder-only Transformers every previous token contributes keys and values of the same dimensionality, however far it is from the token being predicted, and the KV cache that stores them dominates memory at long context. Methods such as Multi-head Latent Attention (MLA) shrink the per-token representation, but uniformly across all positions. The authors hypothesize that nearby tokens need rich representations for next-token prediction, while distant tokens mainly act as long-range memory and can use far fewer dimensions. If true, KV dimensionality could be allocated by token distance instead of uniformly.

### Method
Distance-Adaptive Representation (DAR): for each token j, hidden state h_j is also projected to a bottleneck h_j^D = h_j W_down (d_down < d) and back up, h'_j = h_j^D W_up. When a query at position i attends to token j, keys and values are computed from the full h_j if i - j < w (local window, default w = 128) and from h'_j otherwise, using the same W_K, W_V and RoPE in both paths. Training uses the plain next-token loss with no auxiliary losses; W_down and W_up are learned through the distant positions. The Uniform reduction baseline applies the same bottleneck d_down to all tokens regardless of distance (equivalent to w = 0); Vanilla is the standard full-dimensional model (d = 512).

All three are pretrained from scratch with the Pythia-70M architecture and Pythia recipe: 19,073 steps, batch size 256, sequence length 2,048, on the first 10B tokens of the deduplicated Pile. Evaluation is perplexity on subsets of FineWeb-Edu, C4 and WikiText-103 (rolling evaluation for documents longer than 2,048 tokens); Rel.(%) is the per-dataset perplexity ratio to Vanilla averaged over the three corpora.

### Claim
At the Pythia-70M scale with d_down = 128 and w = 128, DAR reaches relative perplexity 99.68 ± 0.57% of Vanilla over 3 seeds, while Uniform reduction to the same dimension reaches 103.82 ± 0.91% (single-seed Table 1: DAR 99.12% vs. Uniform 103.52%, with lower perplexity on all three corpora).

### Claim Source
Table 1, page 6 (3-seed numbers in the text of Section 3.1, page 6)

### Metric
Relative perplexity Rel.(%) = mean over FineWeb-Edu, C4 and WikiText-103 of perplexity / Vanilla perplexity (lower is better). The ± values are the paper's spread over 3 pretraining seeds (the paper does not say whether it is std or another statistic), computed relative to the mean Vanilla perplexity across seeds and given only for the d_down = 128 setting; the table itself is single-run with no error bars.

### Comparison
DAR (full-dimensional local window of 128 tokens, d_down-dimensional distant tokens) vs. Uniform reduction (d_down for all tokens) at matched d_down, with the full-dimensional Vanilla model as reference

### Falsification Criterion
Retraining DAR and Uniform reduction at d_down = 128 with the same recipe gives a Rel.(%) gap between them that is within about one seed std (roughly under 1.5 points), or DAR's relative perplexity is not lower than Uniform's on the three corpora.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x419 at 0x1CBD1FDD700>

### Image Kind
table

### Caption
Table 1: DAR validation at the Pythia-70M scale. DAR is run with window size w = 128 across all bottleneck dimensions. Perplexity is reported on three evaluation corpora: a subset of FineWeb-Edu, C4 and WikiText-103. Rel. is the average per-dataset perplexity ratio relative to Vanilla, reported as a percentage (lower is better).

### Arxiv Url
https://arxiv.org/abs/2606.18587

### Openreview Url
https://openreview.net/forum?id=Zujn6IDCvy

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.18587

###  Split
train

---

## Paper 655
### Arxiv Id
2606.18967

### Title
EfficientRollout: System-Aware Self-Speculative Decoding for RL Rollouts

### Authors
['Minseo Kim', 'Minjae Lee', 'Seunghyuk Oh', 'Kevin Galim', 'Donghoon Kim', 'Coleman Hooper', 'Harman Singh', 'Amir Gholami', 'HYUNG IL KOO', 'Wonjun Kang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In on-policy RL post-training of LLMs (e.g. GRPO), generating rollouts dominates step time, because responses are long and decoded token by token, and a few long-tailed responses decide when the rollout finishes. Speculative decoding (SD) cuts latency without changing the output distribution, but it is hard to use in RL for two reasons. A fixed drafter falls out of step with the policy as training changes it. And early in a rollout the active batch is large and compute-bound, so parallel verification can make SD slower than plain autoregressive (AR) decoding.

### Method
EfficientRollout is self-speculative decoding with a drafter derived from the target model. At the start of every training step, the current policy's FFN and QKVO projection weights are quantized to 4 bits with round-to-nearest (RTN), served with the Marlin W4 kernel in vLLM. The quantized copy drafts tokens and the full-precision policy verifies them with standard rejection sampling, so sampling stays lossless. A calibrated roofline model predicts the SD-over-AR speedup from the current batch size B, sequence length S, block efficiency tau and draft length gamma. SD is switched on, and stays on for the rest of the rollout, once the predicted speedup is at least 1.05. The draft length is picked adaptively from {5, 7, 9, 11} based on the block efficiency measured in previous steps, with a patience window.

Setup: GRPO in veRL with vLLM rollouts. Qwen2.5-7B trained on SimpleRL-8k-hard with train batch 128, group size 8, temperature 1.0, max response 8k, for 100 steps on one 8xA100-80GB node with data parallelism. Baselines in the same stack: veRL (AR) without SD, history-based drafting (Spec-RL, lossy lenience e^0.5), learned auxiliary drafting (EAGLE3, gamma=3), and always-on quantized self-SD with the best fixed gamma. Metrics are per-step averages of rollout-generation time and full training-step time.

### Claim
In GRPO training of Qwen2.5-7B on SimpleRL-8k-hard (8xA100, 100 steps), EfficientRollout cuts mean per-step rollout-generation time from 82.4 s (veRL AR) to 62.4 s (-24.2%) and step time from 132.6 s to 111.9 s (-15.6%). Final model quality is preserved; the learned-auxiliary EAGLE3 baseline reaches only 81.9 s.

### Claim Source
Table 2, page 8 (repeated-seed numbers in Appendix F.2, page 27)

### Metric
Per-step averaged rollout-generation time and training-step time in seconds (lower is better). Table 2 is a single run with no error bars. Appendix F.2 reports that over 3 paired data-order seeds the reductions are 22.2% ± 1.8 pp (rollout) and 14.0% ± 1.5 pp (step), mean ± SD.

### Comparison
EfficientRollout vs. veRL (AR), history-based drafting (Spec-RL), learned auxiliary drafting (EAGLE3) and always-on quantized self-SD, all run in the same veRL+vLLM stack on the same hardware

### Falsification Criterion
In the same setting, EfficientRollout's rollout-generation time reduction over veRL (AR) for Qwen2.5-7B comes out well below the ~20% band reported (e.g. under 15%, or several seed-SDs below 22.2%), or the training reward / validation accuracy curve departs noticeably from AR.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x766 at 0x1CBD1FDD7F0>

### Image Kind
table

### Caption
Table 2: End-to-end training acceleration across models and rollout decoding methods. We report SD-specific preparation time, average block efficiency τ (γ̄ denotes the average draft length), per-token acceptance rate α, rollout-generation time, and training-step time. Signed percentages denote relative changes from the veRL (AR) baseline. In arrow-marked columns, bold and underlined entries indicate the best and second-best values within each model group.

### Arxiv Url
https://arxiv.org/abs/2606.18967

### Openreview Url
https://openreview.net/forum?id=82Gs00xK62

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.18967

###  Split
train

---

## Paper 656
### Arxiv Id
2606.19145

### Title
OrthoReg: Orthogonal Regularization for Hybrid Symbolic-Neural Dynamical Systems

### Authors
['Till Richter', 'Niki Kilbertus']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Hybrid dynamical-system models write the vector field as a symbolic part (a sparse combination of library functions such as polynomials and sin/cos, as in SINDy) plus a neural residual that captures effects the library cannot express. To keep such a model interpretable, the neural part should not relearn terms the symbolic part could have represented. APHYNITY-style L2 regularization of the neural part guarantees this when the symbolic structure is fixed, because the problem reduces to a projection. When the symbolic support is instead discovered with an L1 sparsity penalty, coefficient shrinkage leaves in-library residual structure that the neural part can absorb. The result is redundant models and worse recovery of the true symbolic terms.

### Method
The model is f̂(x) = Σ_j w_j φ_j(x) + f̂_aug(x; ϑ). The library is PolynomialLibrary(degree 2) ⊕ FourierLibrary(1 frequency) (M = 20 feature-component pairs for the 2-D pendulum), and f̂_aug is a 3-hidden-layer tanh MLP of width 128. Training uses vector-field regression on smoothed finite-difference derivative targets, with Adam (lr 0.0089, 2000 full-batch epochs, 1000 trajectories). OrthoReg minimizes L_fit + µ‖w‖₁ + λ Σ_j ⟨f̂_aug, φ_j⟩_D², where ⟨·,·⟩_D is the empirical inner product over training states (λ = 0.005, µ = 0.003). The Hybrid L2 baseline is identical except that the regularizer is λ₂‖f̂_aug‖_D² (λ₂ = 0.005, µ = 0.001). Both sets of hyperparameters were chosen by a validation sweep on held-out in-distribution prediction loss. Coefficients are thresholded at 1e-3 to count terms and compute F1 against the true support.

The data come from a modified damped pendulum θ̈ + 0.2 θ̇ + sin θ = 0.3 cos(3θ) + 0.25 e^{−θ} + 0.15 tanh(θ̇), simulated with odeint over T = 6 with 100 time points. The three forcing terms lie outside the library by construction ('medium' library mismatch). OOD-T3 uses trajectories generated with all system parameters scaled by 1.2 and evaluates derivative MSE, normalized by the squared norm of the target.

### Claim
On the modified damped pendulum with medium library mismatch, OrthoReg recovers the symbolic support better than the L2-regularized hybrid (F1 0.93 ± 0.15 vs. 0.61 ± 0.03; 3.6 ± 1.3 vs. 6.8 ± 0.4 active terms). Its OOD-T3 (parameters ×1.2) normalized derivative MSE is 0.02 ± 0.00 ×10² vs. 7.90 ± 4.02 ×10² for L2, but it has higher in-distribution error (derivative MSE 1.89 vs. 1.41 ×10⁻²).

### Claim Source
Table 1, page 7 (repeated in Table 4 'Medium' block and Table 5 'Regular' block, pages 21-22)

### Metric
F1 of recovered symbolic support vs. ground-truth terms (higher is better); number of active terms after thresholding at 1e-3 (lower is better); normalized derivative MSE on OOD-T3 trajectories (lower is better). ± is presumably std over the 5 seeds the paper mentions, but the table does not define it

### Comparison
OrthoReg hybrid vs. L2-regularized hybrid (APHYNITY-style adaptation with sparse symbolic part), same library, MLP, optimizer and data; pure symbolic (Adam L1) also reported

### Falsification Criterion
Over 5+ seeds with the paper's settings, OrthoReg's mean F1 is not clearly above the L2 hybrid's (e.g. gap under ~0.15 or within one std), or OrthoReg does not select fewer terms, or its OOD-T3 derivative MSE is not clearly lower than the L2 hybrid's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x466 at 0x1CBD1FDD8E0>

### Image Kind
table

### Caption
Table 1: Damped Pendulum results. Scale factors ek inside parentheses are powers of ten; x/ẋ are state/derivative spaces.

### Arxiv Url
https://arxiv.org/abs/2606.19145

### Openreview Url
https://openreview.net/forum?id=DXi8r1Jvin

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.19145

###  Split
train

---

## Paper 657
### Arxiv Id
2606.19179

### Title
Compute Efficiency and Serial Runtime Tradeoffs for Stochastic Momentum Methods

### Authors
['Depen Morwani', 'Alexandru Meterez', 'Pranav Nair', 'Sham Kakade']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Momentum methods such as heavy ball (HB) speed up gradient descent on quadratics from O(κ) to O(√κ) iterations when gradients are exact, but this acceleration is known to vanish for SGD at small batch sizes. Practitioners care about two separate quantities: serial runtime (the number of steps to reach a target loss) and compute efficiency (the inverse of the total number of gradient queries, i.e. batch size × steps). Larger batches reduce serial runtime for free only while steps-to-target fall as 1/B. The paper asks how HB and accelerated SGD (ASGD, a two-term momentum family that includes Schedule-Free and AdEMAMix-like schemes) trade off these quantities as the batch size grows.

### Method
The setting is online noiseless linear regression with Gaussian covariates x ~ N(0, H) and y = <w*, x>. H has a power-law spectrum λ_i ∝ i^(-a). ASGD updates μ_t = β μ_{t-1} + (1-β) g_t and w_{t+1} = w_t - η(μ_t + ζ g_t). HB is the special case ζ = 0, and SGD has no momentum. The theory predicts that for rapidly decaying spectra (a > 1), ASGD has better small-batch compute efficiency than HB/SGD and reaches the accelerated (saturated) step count at a smaller batch size (about d^(1/2) vs. d^(a/2) for HB). For slowly decaying spectra, ASGD and HB should roughly coincide.

Experiments (Section 5): dimension D = 50,000, up to N = 500,000 samples, batch sizes from 1 to 1024 (up to 4096 in the a = 0.9 panel), averaged over 50 seeds. Each method is tuned separately at each batch size over a grid: η ∈ {1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 2, 3, 5, 10}, β ∈ {0.8, 0.9, 0.95, 0.99, 0.999, 0.9999}, ζ ∈ {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99} (ζ = 0 for HB). Figure 1 plots the best-tuned number of steps needed to reach a fixed target loss (2.16 for a = 0.9; 0.0071 for a = 2) against batch size.

### Claim
In synthetic linear regression with power-law spectrum a = 2 (target loss 0.0071), tuned ASGD reaches the target in about 2,900 steps at batch size 1 versus about 12,000 for tuned HB and 13,000 for SGD (about 4x fewer). The gap shrinks as batch size grows, and ASGD and HB nearly coincide (about 180-210 steps) from B = 256 to 1024. With a = 0.9, ASGD and HB nearly overlap at all batch sizes.

### Claim Source
Figure 1 (right panel; left panel for the a = 0.9 contrast), page 2

### Metric
Number of serial steps to reach a fixed target loss (lower is better), with hyperparameters tuned per method and batch size, averaged over 50 seeds. No error bars or seed spread are shown. Values are read off a log-scale plot and are approximate.

### Comparison
Tuned ASGD vs. tuned heavy ball (ζ = 0) vs. tuned SGD at each batch size on the same synthetic problem

### Falsification Criterion
On the a = 2 problem with per-batch-size tuning over the stated grid, ASGD at B = 1 needs about as many steps as HB (e.g. less than a 2x reduction), or ASGD's advantage does not shrink toward HB's step count at large batch sizes (B ≥ 256).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1355x780 at 0x1CBD1FDDA90>

### Image Kind
figure

### Caption
Figure 1: Batch-size tradeoffs for stochastic momentum methods in synthetic linear regression with power-law spectra. Plots show the number of serial steps needed to reach a fixed target loss as the batch size varies, after tuning hyperparameters for each method. (Left) For slow decaying power law spectra, HB and ASGD do not yield better CE, but they decrease the serial runtime. (Right) For fast decaying spectra, ASGD has better CE than HB, but has a shorter linear scaling window before it begins trading off CE for serial runtime. Experimental details are provided in Section 5.

### Arxiv Url
https://arxiv.org/abs/2606.19179

### Openreview Url
https://openreview.net/forum?id=vZu4zXa0PZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.19179

###  Split
train

---

## Paper 658
### Arxiv Id
2606.19496

### Title
Calibrating Generative Models to Feature Distributions with MMD Finetuning

### Authors
['Nathaniel L. Diamant', 'Brian L Trippe']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Generative models of molecules trained on broad drug-like chemical space can produce individually plausible molecules whose distribution of chemical features differs substantially from a specialized target class, such as known antibiotics. Directly finetuning the pretrained model on the small target set can overfit and gives the user no control over which features are matched. The paper asks how to calibrate a pretrained generator so that the distribution of user-chosen, possibly non-differentiable features of its samples matches a target distribution given only feature-space samples.

### Method
kCGM (kernel Calibrating Generative Models) finetunes a pretrained generative model p_theta to minimize an unbiased finite-sample estimator of the squared kernel maximum mean discrepancy between the feature distribution of generated samples and the empirical distribution of target features, plus lambda times the KL divergence to the pretrained model. Because gradients are score-function (REINFORCE) gradients over the sampling trajectory log-probability, the feature map h may be black-box and non-differentiable. Per-sample MMD coefficients are coupled across the minibatch, so the authors introduce an MMD-specific leave-one-out baseline (plus the standard leave-one-out baseline on the KL coefficients) as a control variate.

In the small-molecule experiment the pretrained model is G2PT-small (1M parameters, autoregressive graph transformer) trained on GuacaMol, and the target is a set of 174 antibiotics. Three feature spaces are used: 256-bit radius-2 Morgan fingerprints with the Tanimoto kernel, generic Murcko scaffolds embedded with ChemNet and reduced to 64 PCs with the energy-distance kernel, and 11 RDKit molecular descriptors with the energy-distance kernel; chemically invalid generations map to the zero vector. Baselines are CGM (Smith et al. 2026, CGM-relax; matches only the target feature mean) run on the same features with the same KL regularizer, and direct autoregressive-likelihood finetuning on the 174 antibiotics with the same KL regularizer. Each method sweeps five values of lambda; Table 1 linearly interpolates each method's curve to a common KL-to-pretrained of 25 so methods are compared at matched distance from the pretrained model. All methods train 500 epochs at batch size 192 and are evaluated with 9,600 samples, over 3 seeds.

### Claim
On the 174-antibiotic G2PT task at a matched KL-to-pretrained budget of 25, kCGM trained on Morgan fingerprints reaches Morgan MMD^2 = 0.005 (SEM 0.00017) versus 0.014 (0.00019) for CGM on the same features, while also keeping chemical validity at 95% (0.2%) versus 67% (0.093%) for direct finetuning, which reaches a comparable Morgan MMD^2 of 0.007 (7e-05).

### Claim Source
Table 1, page 28 (Appendix D.2)

### Metric
Squared MMD between generated and target Morgan-fingerprint distributions under the Tanimoto kernel, computed only on chemically valid generations (lower is better), and fraction of chemically valid generations (higher is better); parentheses are the standard error of the mean over 3 seeds, linearly interpolated to KL-to-pretrained = 25 with variance propagated across the two neighboring lambda runs

### Comparison
kCGM Morgan vs. CGM Morgan vs. direct finetuning vs. the pretrained model, all finetuning the same pretrained G2PT-small on the same 174 antibiotics with the same KL regularizer, compared at KL-to-pretrained = 25

### Falsification Criterion
At KL-to-pretrained = 25, kCGM Morgan's Morgan MMD^2 is not clearly below CGM Morgan's (e.g. the 0.005 vs. 0.014 gap shrinks to within a few SEM, or CGM matches/beats kCGM), or direct finetuning does not lose a large amount of validity relative to kCGM (e.g. its validity is not far below 95%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x475 at 0x1CBD1FDDAF0>

### Image Kind
table

### Caption
Table 1: Best metric values for runs with KL budget 25. Entries show linearly interpolated mean (SEM) at KL-to-pretrained equal to 25. SEMs are interpolated by treating the two neighboring estimates as independent and propagating variance under the linear interpolation weights. Bold indicates the best method for each metric; underline indicates the second-best method.

### Arxiv Url
https://arxiv.org/abs/2606.19496

### Openreview Url
https://openreview.net/forum?id=yNxOZb4Mxr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.19496

###  Split
train

---

## Paper 659
### Arxiv Id
2606.19662

### Title
Learning When to Denoise: Optimizing Asynchronous Schedules for Latent Diffusion

### Authors
['Bingshuo Qian', 'Xiang Cheng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multi-representation latent diffusion models such as Semantic-First Diffusion (SFD) denoise two latent groups for each image: a texture latent from an image VAE, which is decoded to pixels, and a semantic latent compressed from DINOv2 features. The semantic group is denoised ahead of the texture group, asynchronously, so global structure forms before detail. In SFD the size of this lead is a fixed temporal offset found by a small grid search. Since sample quality depends strongly on this schedule, learning it from data could improve both convergence speed and final quality.

### Method
Semantic local time is set to the global sampler time τ, and texture local time follows a learned schedule t_tex(τ; ρ). Its derivative is a normalized non-negative degree-4 polynomial (softplus coefficients), so the schedule is monotone and convex, with t_tex(0)=0, t_tex(1)=1 and t_tex(τ) ≤ τ, which means semantics always lead. The flow-matching loss is a weighted sum of texture and semantic component losses (group weights w_tex = 1, w_sem = 2).The texture term is reweighted by stop-gradient(t'_tex(τ)), so the marginal weighting over local noise levels does not change when the schedule changes. The schedule objective also adds a kinetic-energy regularizer λ·E[t'_tex² ||v_tex||² + ||v_sem||²], with λ = 4e-2.

Stage I is a 10K-step joint probe that trains a temporary denoiser (its architecture is not stated in the paper) together with ρ on the flow loss plus the kinetic regularizer (learning rate 1e-2 for ρ, 1e-4 for the denoiser). ρ is averaged over the last 5K steps and then frozen. Stage II trains a fresh LightningDiT-XL/1 (675M parameters) from scratch on the SFD-released ImageNet-256 latents with this fixed schedule and the unchanged SFD losses (including REPA), at batch size 256. Evaluation uses unguided sampling with dopri5 ODE integration (250 NFEs) and FID on 50K samples against the ADM reference statistics. Everything except the schedule and the corrected loss weighting is the same as SFD-XL.

### Claim
On class-conditional ImageNet 256×256 with a LightningDiT-XL/1 backbone and SFD latents, replacing SFD's hand-tuned semantic-first offset with the learned schedule lowers unguided FID-50K at 400K training iterations from 3.53 to 2.87. The learned schedule also gives lower FID at every other matched budget (e.g. 70K: 8.79 to 6.89; 1M: 2.82 to 2.37).

### Claim Source
Table 1, page 13

### Metric
Unguided FID-50K vs. ADM reference statistics (lower is better); single run per setting, no error bars reported

### Comparison
Learned asynchronous schedule (Ours) vs. SFD's fixed semantic-leading offset at the same training-iteration budget, same backbone, latents, auxiliary losses and sampler

### Falsification Criterion
With the same SFD codebase and latents, a model trained for 400K iterations under the learned schedule does not reach FID clearly below a matched SFD fixed-offset model (e.g. gap well under the claimed 0.66), or the SFD baseline rerun gets much closer to 2.87 than the reported 3.53.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=494x766 at 0x1CBD1FDDCA0>

### Image Kind
table

### Caption
Table 1: Unguided FID convergence. All entries use 675M-parameter XL backbones. Baseline numbers are from Pan et al. [18], Peebles and Xie [19], Yao et al. [26], Yu et al. [27].

### Arxiv Url
https://arxiv.org/abs/2606.19662

### Openreview Url
https://openreview.net/forum?id=q637ymfOaO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.19662

###  Split
train

---

## Paper 660
### Arxiv Id
2606.19802

### Title
Flow Map Denoisers: Traversing the Distortion-Perception Plane for Inverse Problems

### Authors
['Nicolas Zilberstein', 'Morteza Mardani', 'Santiago Segarra']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In image restoration there is a distortion-perception (DP) tradeoff: estimators that minimize MSE give blurry, over-smoothed images, while posterior samplers give sharp, realistic images that are less faithful to the ground truth. Which balance is best depends on the user, so it would be useful to have one model that can move along the DP frontier at inference time. Existing methods either fix one operating point, need paired supervised training or auxiliary models, or move along the frontier by retuning sampler hyperparameters.

### Method
A flow map v_theta(x, s, t) is trained from scratch (Song UNet, about 128M parameters, Lagrangian self-distillation loss) on unconditional clean images. It predicts the average velocity of the flow-matching ODE over the interval [s, t]. The authors define an 'average denoiser' D_{s,t}(x) = x + (1 - s) v_theta(x, s, t). At t = s this is the ordinary MMSE (Tweedie) denoiser; at t = 1 it transports the noisy input to the end of the flow, so its outputs follow the data distribution. The lookahead t is therefore a knob between low distortion and high perceptual quality.

For inverse problems the denoiser is placed in a Plug-and-Play loop (Algorithm 1): a gradient step on 0.5||y - f(x)||^2, re-noising to level s_k = k/N, then x_{k+1} = D_{s_k, t_k}(z~_k) with t_k = min(s_k + Delta, 1). With Delta = 0 this is exactly PnP-Flow (Martin et al., 2025); 't = 1' means Delta = 1. Both rows use the same network and the same solver hyperparameters, tuned for PSNR (on AFHQ random inpainting, N = 300 iterations, learning-rate exponent alpha = 0.05). The task is random inpainting with 90% of pixels missing and Gaussian noise sigma = 0.01. Metrics are PSNR, LPIPS, DISTS and FID, computed over 100 test images.

### Claim
On AFHQ 256x256 random inpainting (90% missing, sigma = 0.01), with the same flow map and solver, switching PnP-Flow from t = s to t = 1 lowers LPIPS from 0.162 +/- 0.013 to 0.122 +/- 0.012, DISTS from 0.135 +/- 0.008 to 0.095 +/- 0.006 and FID from 13.49 to 9.11, while PSNR drops from 24.99 to 23.23 dB.

### Claim Source
Table 4, page 19 (Appendix C.1; same numbers without error bars in Table 1, page 9)

### Metric
LPIPS and DISTS (lower is better), FID (lower is better), PSNR (higher is better). Metrics are averaged over 100 samples. The paper does not say what the +/- values are (Appendix C.1 only says 'corresponding error bars'); they appear to be per-sample spread from one run, since no seeds are reported. FID has no error bar.

### Comparison
PnP-Flow with lookahead t = 1 (the proposed flow-map average denoiser) vs. PnP-Flow with t = s (the standard instantaneous MMSE denoiser, i.e. the published PnP-Flow method), using the same trained flow map and solver settings

### Falsification Criterion
With the same trained flow map and solver, t = 1 does not reduce LPIPS and DISTS relative to t = s by more than the reported +/- (about 0.012 LPIPS, 0.007 DISTS), or does not reduce FID, or PSNR does not drop (meaning the knob does not trade distortion for perception).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x308 at 0x1CBD1FDDDC0>

### Image Kind
table

### Caption
Table 4: Quantitative results for random inpainting (90%) with sigma = 0.01 on CelebA and AFHQ. Best results are in bold.

### Arxiv Url
https://arxiv.org/abs/2606.19802

### Openreview Url
https://openreview.net/forum?id=Ds12ClkyRZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.19802

###  Split
train

---
