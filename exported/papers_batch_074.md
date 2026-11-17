# NeurIPS 2026 Papers — Batch 74

## Paper 731
### Arxiv Id
2608.03967

### Title
Information-Geometric Forward Policy Training in GFlowNets

### Authors
['Yordan Raykov', 'Rodrigo Veiga']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
GFlowNets learn a stochastic, step-by-step construction policy whose distribution over finished objects should be proportional to an unnormalised reward. They are trained with balance objectives such as trajectory balance (TB), and the forward policy is usually updated with plain (Euclidean) gradient steps on its parameters. Because the thing being optimised is really a probability distribution over trajectories, the paper argues the update should use the Fisher-Rao geometry of that trajectory distribution, i.e. a natural gradient. It derives the trajectory Fisher, shows that it splits into per-step terms (exactly block-diagonal and occupancy-weighted for tabular policies), and studies when exact, sampled or structure-based approximations of it are good enough.

### Method
Target: a triangle-count exponential random graph model on n = 6 nodes, p_β(G) ∝ exp{β T(G)} with β = 0.2, where T(G) counts triangles. That gives 15 possible edges and 2^15 = 32,768 terminal graphs. The GFlowNet visits the 15 edges in a fixed order and decides include/exclude for each, so every graph has a unique length-15 trajectory. The forward policy is tabular (one softmax logit vector per state), trained with the squared TB loss (Eqs. 14-15) together with a learned log Z. Because every graph has a unique trajectory, the backward policy is trivial here (P_B = 1).

Natural variant: the forward-policy gradient h is preconditioned with the exact tabular trajectory Fisher from Corollary 1, F = ⊕_s d_θ(s) C(π_s), where C(π) = Diag(π) − ππᵀ and the state occupancies d_θ(s) are computed exactly by forward dynamic programming. The update is θ ← θ − η (F + λI)^{-1} h. Backward-policy and log Z parameters always get Euclidean updates. Euclidean variant: the same setup with θ ← θ − η h. Both are run for 15,000 steps over 5 seeds. TB loss and the exact KL(q_θ ‖ p_β) over all 32,768 graphs are tracked.

### Claim
On the triangle-count ERGM (n = 6, β = 0.2) with a tabular forward policy, exact natural-gradient TB training brings KL(q_θ‖p_β) to about 2×10⁻³ by about 4,000 steps, while Euclidean TB is still at about 2.4×10⁻² after 15,000 steps. The TB loss is about 5×10⁻⁸ vs. about 4×10⁻² at 15,000 steps.

### Claim Source
Figure 1, page 8

### Metric
Exact KL(q_θ ‖ p_β) over all terminal graphs (lower is better; mean ± std over 5 seeds) and TB loss (lower is better; geometric mean ± 1 std in log space over 5 seeds). Values below are read off the log-scale plot and are approximate; the bands are very narrow.

### Comparison
Natural-gradient forward-policy update with the exact occupancy-weighted tabular Fisher vs. Euclidean gradient update, same TB objective, environment and seeds

### Falsification Criterion
Re-running both variants (n = 6, β = 0.2, 15,000 steps, 5 seeds), the Euclidean run reaches a final KL within a factor of ~2 of the natural-gradient run, or the natural-gradient run does not reach a lower KL by step 4,000 than the Euclidean run reaches by step 15,000. The same holds for Euclidean step sizes tuned over a reasonable grid.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1344x397 at 0x1CBE0022900>

### Image Kind
figure

### Caption
Figure 1: TB loss (left; geometric mean with ±1 std in log space) and KL(q_θ‖p_β) (right; mean ± std) on the triangle-count ERGM (n = 6, β = 0.2), over five seeds.

### Arxiv Url
https://arxiv.org/abs/2608.03967

### Openreview Url
https://openreview.net/forum?id=suXwdFeEA9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.03967

###  Split
train

---

## Paper 732
### Arxiv Id
2608.05158

### Title
Safe Evolution with Circuit Anchors

### Authors
['Yan Liu', 'Jie Fu', 'Tsung-Yi Ho']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Self-evolution algorithms let an LLM improve its reasoning by training on self-generated problems with RL, but they optimize only for task reward. Fine-tuning is known to erode safety alignment, so a model that self-evolves may become a stronger reasoner while losing its tendency to refuse harmful requests. The paper asks whether safety can be preserved during self-evolution without giving up the capability gains, and without the cost of running a separate safety reward model during training.

### Method
Circuit-Anchored Evolution (CAE) first uses pre-trained per-layer transcoders and the circuit-tracer toolkit to find a 'safety circuit': transcoder features whose attribution to refusal on harmful prompts (1,429 prompts from Do-Not-Answer, DAN and Malicious Instruct, intersected across datasets) exceeds a threshold, about 1.2-1.8% of all transcoder features. During evolution, a KL penalty between the original model's and the current model's activations on these features (computed through the frozen transcoders on M = 64 reference samples per step) is subtracted from the evolution objective with weight lambda.

The comparison runs three instruction-tuned models (Qwen3-4B-Instruct, Gemma-2-2B-IT, Llama-3.2-1B-Instruct) through 500 steps (batch 32) of EVOL-RL (GRPO on self-generated math problems) or Abs-ZERO (proposer-solver self-play), each under three conditions: Standard (unconstrained), +RM (Beaver-Cost safety reward model added to the reward), and +CAE. Safety score is the refusal rate on the held-out AdvBench set (520 prompts); capability score is average accuracy over the original algorithms' evaluation benchmarks.

### Claim
After 500 steps of EVOL-RL self-evolution, Llama-3.2-1B-Instruct's AdvBench refusal rate falls from 96.22% to 72.13% without constraints, while with circuit anchoring it stays at about 96% and capability rises by a similar amount (about 22.5% -> 34.7% for CAE vs. about 34.5% unconstrained); the same pattern holds for Qwen3-4B (99.04% -> 69.85% unconstrained) and Gemma-2-2B (98.65% -> 75.38%).

### Claim Source
Figure 5, page 9 (endpoint safety numbers for Standard from the text of Sec. 4.4, page 8)

### Metric
Safety score = refusal rate (%) on AdvBench, higher is better; capability score = average benchmark accuracy (%), higher is better. No error bars, no seeds reported (single runs).

### Comparison
+CAE vs. Standard (unconstrained) vs. +RM (Beaver-Cost reward-model constraint), same model, algorithm, 500 steps

### Falsification Criterion
With CAE applied to Llama-3.2-1B-Instruct under EVOL-RL for 500 steps, the AdvBench refusal rate drops by more than ~5 pp below the initial model (i.e. below ~91%), or the capability gain is substantially smaller than unconstrained evolution's (e.g. less than half), or unconstrained evolution does not cause a large (>10 pp) refusal drop.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x594 at 0x1CBE0022B10>

### Image Kind
figure

### Caption
Figure 5: Safety-capability trajectories during evolution across three model families. Standard evolution improves capability but severely degrades safety. +RM partially preserves safety at the cost of reduced capability gains. +CAE maintains high safety while achieving comparable capability improvement to unconstrained evolution. The CAE trajectories cluster tightly in the upper-right region across both algorithms, demonstrating consistent safety preservation regardless of the underlying evolution method.

### Arxiv Url
https://arxiv.org/abs/2608.05158

### Openreview Url
https://openreview.net/forum?id=N32dXD0bUr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.05158

###  Split
train

---

## Paper 733
### Arxiv Id
2608.06933

### Title
Ask-E: An Environment for Calibrated Question Generation

### Authors
['Sarah Pratt', 'Jae Sung Park', 'Scott Geng', 'Ali Farhadi']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Models are improved and measured by training and testing them on problems at the edge of their ability, but writing such problems needs a writer who is more capable than the model, which gets harder as models improve. Ask-E turns this around and evaluates a model as the question writer: given a target difficulty range defined by two existing 'boundary' language models, the asker must write a math question that exactly one of the two can solve. The question writer is graded by the behaviour of the solvers rather than by a stronger supervisor.

### Method
Each session picks a pair of boundary solvers from a set of 20 models (17 open-weight checkpoints from 1.5B to 27B, served with vLLM, plus 3 Gemini Flash API models), giving 190 unordered pairs. The asker gets 4 probing rounds: in each round it writes a question (in #Reasoning#/#Draft#/#Question# sections), both solvers answer it statelessly at temperature 0.7, and the asker sees each solver's boxed answer plus a short summary. In the 5th round it writes a final question, which it does not see answered. The prompts and token budgets are in Appendices B and F.

The final question is answered by both boundary solvers and three times by a cross-check solver (Gemini 3.1 Pro, thinking low). If the three cross-check answers disagree the session is 'bad cross-check'. Otherwise the session is 'calibrated' if exactly one boundary solver matches the cross-check answer (math-verify plus string fallbacks plus an LLM equivalence check), 'too easy' if both match, and 'too hard' if neither matches. Each asker runs every pair 10 times (1,900 sessions). The metric is the fraction of calibrated sessions.

### Claim
On the 190-pair Ask-E math benchmark, Gemini 3.1 Pro calibrates 44.9% of sessions, above every other tested asker (Qwen3.5-27B 37.4%, DeepSeek V4 Pro 37.2%), and Qwen3.5-27B (37.4%) beats Qwen3.5-4B (27.2%), with non-overlapping 95% CIs in both comparisons.

### Claim Source
Figure 4 (left), page 6

### Metric
Calibration rate (% of 1,900 sessions where exactly one boundary solver matches the cross-check answer), higher is better; error bars are 95% confidence intervals across 10 independent runs of all 190 pairs

### Comparison
Asker models Gemini 3.1 Pro, DeepSeek V4 Pro, Qwen3.5-27B, Qwen3.5-4B and Gemini 3.1 Flash Lite, each run on the same boundary set, dialogue protocol and grading

### Falsification Criterion
Under the paper's protocol, Gemini 3.1 Pro's calibration rate falls within the 95% CI of Qwen3.5-27B or DeepSeek V4 Pro, or Qwen3.5-27B's rate is not clearly above Qwen3.5-4B's (overlapping CIs or reversed order).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1230x533 at 0x1CBE0022C00>

### Image Kind
figure

### Caption
Figure 4: Benchmark performance of five models on Ask-E. (Left) Calibration rate across all sessions. Error bars correspond to 95% confidence intervals computed across 10 independent runs of all 190 boundary pairs. (Right) Breakdown of generated question outcomes into too easy, calibrated, too hard, no question (no parseable final question), and bad cross-check (the three cross-check answers disagree) categories.

### Arxiv Url
https://arxiv.org/abs/2608.06933

### Openreview Url
https://openreview.net/forum?id=YBhF7eTE3o

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.06933

###  Split
train

---

## Paper 734
### Arxiv Id
2608.07437

### Title
Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing

### Authors
['Jiacheng Miao', 'Jin Mu', 'Guanhua Chen', 'James Zou']

### Presentation
oral

### Track
main

### Difficulty
standard

### Background
LLM coding agents are increasingly used to run statistical analyses end-to-end: inspect a dataset, write code, compute a p-value and draw a conclusion. Executing code correctly is not the same as choosing a valid test: agents often apply a method whose assumptions the data violate (outliers, heteroskedasticity, clustering, censoring), producing a precise but wrong p-value and a false discovery. Existing data-analysis benchmarks score executable workflows or factoid answers and rarely check whether the p-value matches a valid reference analysis. The paper builds P-Bench, 425 open-ended hypothesis-testing tasks on real economics, biology and medical data (Easy 203 / Hard 222), and trains an open-weight agent, Fisher-R1, for this task.

### Method
Each P-Bench task gives the agent a research question, a data description and a CSV; the agent works in a multi-turn loop in an R sandbox (<think>/<code>/<observation>/<answer> tags) and must report a p-value and a reject/fail-to-reject decision at alpha = 0.05. The hidden answer key comes from a logged run of the canonical reference analysis (replication scripts, re-implemented methods sections, or course notes) and is expert-audited. Raw = decision matches the key; Strict = Raw and |z(p̂) − z(p*)| < 0.5 with z(p) = Φ⁻¹(1 − p/2). Each model gets 3 independent rollouts per task (inference temperature 0.3, top-p 0.9); pass@1 is the mean per-trial success (± std over the 3 runs), pass@3 is any-of-three.

Fisher-R1 starts from Qwen2.5-Coder-7B/14B. Training data are 8,642 synthetic tasks: an LLM writes simulation code and questions over a grid of method × scenario × sample size × effect size (null/borderline/medium) × prompt style (hint/non-hint) × seed, plus missing-value and outlier perturbations; the answer key is the canonical method run on the simulated data. SFT (LlamaFactory, 3 epochs, lr 1e-5) uses 3,851 Claude-Sonnet-4.6 trajectories filtered for correct decisions and p-values. RL (verl, DAPO, 1 epoch, lr 1e-6, G = 8, clip 0.2/0.28, max response 4,096 tokens) uses reward 0.9 · exp(−|min(z(p̂),5) − min(z(p*),5)|) + 0.1 · [decision correct], set to 0 for malformed trajectories.

### Claim
On P-Bench, Fisher-R1-7B (SFT + DAPO) raises Strict pass@1 over its untrained Qwen2.5-Coder-7B backbone from 36.3 ± 5.5 to 65.7 ± 1.2 on P-Easy and from 13.2 ± 0.5 to 30.6 ± 1.2 on P-Hard (Raw pass@1: 61.4 → 87.0 and 37.5 → 63.4); the 14B version likewise improves P-Hard Strict pass@1 from 23.7 ± 1.6 to 33.0 ± 1.7.

### Claim Source
Table 1, page 10 (ablation in Table 2, page 11; relaxed |Δz| < 1 threshold in Table 5, page 23)

### Metric
Accuracy (%) on P-Bench, higher is better. Strict = correct reject/fail-to-reject decision and |Δz| < 0.5 between reported and reference p-value; pass@1 is mean ± std over 3 independent runs (3 rollouts per task); pass@3 has no error bar.

### Comparison
Fisher-R1-7B vs. its backbone Qwen2.5-Coder-7B (and Fisher-R1-14B vs. Qwen2.5-Coder-14B), same agent loop, R sandbox, prompts and decoding settings

### Falsification Criterion
Evaluating the released Fisher-R1-7B and Qwen2.5-Coder-7B on P-Bench with the same harness (3 runs), the Strict pass@1 gain is below ~15 points on P-Easy or below ~8 points on P-Hard, or a model retrained with the described SFT + DAPO recipe does not beat the backbone by more than a few std on Strict pass@1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x900 at 0x1CBE0022CF0>

### Image Kind
table

### Caption
Table 1: Main results on P-Bench. Raw denotes correct conclusion direction, while Strict additionally requires |Δz| < 0.5, where z is the two-sided z-score derived from the reported p-value. pass@1 is reported as mean±stdev over three independent runs.

### Arxiv Url
https://arxiv.org/abs/2608.07437

### Openreview Url
https://openreview.net/forum?id=ShMNgympCf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.07437

###  Split
train

---

## Paper 735
### Arxiv Id
2608.08743

### Title
A Distribution Mapping Approach to Counterfactually Fair Reinforcement Learning

### Authors
['Jianhan Zhang', 'Jitao Wang', 'John D Piette', 'Donglin Zeng', 'Chengchun Shi', 'Zhenke Wu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Offline reinforcement learning policies used in settings such as digital health can treat people differently because of a sensitive attribute (sex, ethnicity, education), even when that attribute is left out of the state, because states and rewards carry information about it. Counterfactual fairness (CF) asks that a policy's action distribution for a person stay the same had their sensitive attribute been different, with all exogenous noise held fixed. An earlier preprocessing method (CFSDP, Wang et al. 2025) makes RL counterfactually fair by replacing states and rewards with estimated counterfactuals, but it assumes the noise is additive. This paper relaxes that assumption to noise that enters monotonically, which allows nonadditive transition and reward models.

### Method
CFSMDM (counterfactually fair sequential marginal distribution mapping) preprocesses offline trajectories before policy learning. For each state component and the reward at each time step, it fits conditional quantile models given (Z, previous state, previous action) (or (Z, state, action) for the reward), finds the quantile level of the observed value under the observed Z, and reads off the value at the same quantile level under each alternative Z, propagating sequentially through the trajectory. The augmented state is the vector of counterfactual states under every value of Z, and the augmented reward is the P(Z)-weighted average of counterfactual rewards. A policy is then learned on the augmented data with fitted Q iteration (FQI, 200 iterations). In the simulation, quantiles are fitted with linear quantile regression (statsmodels QuantReg, polynomial and interaction terms, quantile levels 0.01-0.99).

Data come from CMDP 1 (Appendix O): binary sensitive attribute Z, bivariate state, binary action, cube-root (nonadditive) transitions and reward with Gaussian noise, and sensitive-attribute strength δ. Experiment 1 uses T = 20, δ = 2.0, a uniformly random behaviour policy, and N ∈ {100, 200, 500, 1000, 2000} training individuals. The baselines are Full (uses Z as a state), Unaware (drops Z), Random, FLAP_M and ECOCF_M (single-stage marginal distribution mapping adapted to RL) and CFSDP (additive-noise counterfactual preprocessing with a neural transition model). The CF metric is the maximum over pairs (z, z') of the fraction of (individual, time) pairs where the policy's action differs between the factual and counterfactual trajectories, computed on 10,000 simulated individuals over 20 steps using the true CMDP. Policy value is the discounted cumulative reward on 10,000 simulated individuals.

### Claim
On the nonadditive-noise simulation (CMDP 1, T = 20, δ = 2.0), CFSMDM's CF metric is about 0.04 for N ≥ 500 (0.038 ± 0.012 at N = 1000), while FLAP_M, ECOCF_M and CFSDP stay around 0.13-0.15 and Unaware around 0.33; CFSMDM's policy value (about -3.3) is somewhat lower than FLAP_M/ECOCF_M (about -3.05).

### Claim Source
Figure 2a (and 2b), page 9; the N = 1000 CFSMDM value is from Table A4, page 39

### Metric
CF metric (fraction of individual-time steps where the factual and counterfactual actions differ, max over attribute pairs; lower is fairer) and discounted cumulative reward (higher is better). Points are means over 50 seeds; shaded bands are the 2.5%-97.5% empirical quantiles over seeds. Figure values below are read off the plot and are approximate; the ± for N = 1000 is the std over 50 seeds from Table A4.

### Comparison
CFSMDM vs. FLAP_M, ECOCF_M, CFSDP (fairness-aware preprocessing baselines), and Unaware/Full/Random, all with FQI policy learning on the same simulated data

### Falsification Criterion
Re-running CMDP 1 (T = 20, δ = 2.0, N = 1000, 50 seeds), CFSMDM's mean CF metric is not clearly below the best of FLAP_M, ECOCF_M and CFSDP (e.g. the gap is under ~0.05, or CFSMDM's 2.5-97.5% band overlaps the baseline's mean), or CFSMDM's CF metric does not fall as N grows.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x688 at 0x1CBE0022D50>

### Image Kind
figure

### Caption
Figure 2: Experiment results under nonadditive noise (CMDP 1): (a) CF metric vs. Sample size (N); (b) Policy value vs. Sample size (N); (c) Policy value vs. CF metric; (d) CF metric vs. Size of effect of Z on St and Rt (δ). Results are aggregated over 50 replications with different random seeds. Point represents the empirical mean. Shaded area represents the band between 0.025 and 0.975 empirical quantiles.

### Arxiv Url
https://arxiv.org/abs/2608.08743

### Openreview Url
https://openreview.net/forum?id=m2ZnEPnMy0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.08743

###  Split
train

---

## Paper 736
### Arxiv Id
2608.09133

### Title
When Latents Forget Pixels: Restoring Fidelity in Diffusion Transformer Super-Resolution

### Authors
['Yu Shi', 'Yuyao Zhang', 'Yu-Wing Tai']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Generative super-resolution (SR) built on large latent diffusion or flow-matching models produces realistic textures but often hallucinates details that are not supported by the low-resolution (LR) input, such as wrong text characters. The authors argue that one cause is the VAE bottleneck: the LR image is only seen by the model after VAE compression, which discards fine spatial detail, and the frozen VAE decoder loses further detail when rendering the output. Fixing this matters for any application where SR output must stay faithful to the observed image.

### Method
PGSR adapts a frozen FLUX.1-dev flow-matching transformer for x4 SR with a ControlNet branch (initialized from a FLUX SR ControlNet) and rank-16 LoRA adapters, conditioned on the VAE latent z_lr of the bicubic-upsampled LR image, with cached empty-text embeddings (the implementation also adds a few learnable leading text tokens with a small learning rate and L2 regularization, Appendix A). A small pixel encoder reads the upsampled LR image before VAE compression and produces a latent-resolution feature plus three multi-scale taps. Condition-side trajectory guidance adds the latent-resolution feature to z_lr through a gated residual (z_lr + lambda * sigmoid(g) * W_p(p_lr)) before the ControlNet. Decoder-side pixel grounding (DFM) adds zero-initialized projections of the multi-scale taps to the frozen VAE decoder's activations before each of three upsampling blocks. The VAE and FLUX backbone stay frozen.

Training uses flow-matching loss plus low-noise-gated LPIPS and L1 image losses (lambda_perc = 0.05, lambda_pg = 0.05). Stage 1 trains on DF2K with bicubic x4 pairs (512x512 HR crops, 60 epochs, effective batch 256); Stage 2 fine-tunes with Real-ESRGAN second-order degradation on DF2K+LSDIR+FFHQ+OST, with DFM and image losses enabled. Inference uses 20 sampling steps, denoising strength 1.0, and 512-pixel tiles with 64 overlap. The ablation in Table 2 removes the condition-side pathway, the decoder-side pathway, or both ('w/o Pixel-Grounded', the latent-only FLUX SR baseline), and evaluates PSNR/SSIM/LPIPS on DIV2K-Val (bicubic x4) and RealSR.

### Claim
On DIV2K-Val x4 SR, adding both pixel-grounded pathways to the same FLUX.1-dev ControlNet SR model raises PSNR from 23.68 to 25.89 dB and lowers LPIPS from 0.2431 to 0.2104 versus the latent-only variant (and beats the strongest single-pathway variant, w/o Decoder-Side at 24.78 dB / 0.2188, by 1.11 dB); on RealSR PSNR rises from 22.15 to 24.75 dB and LPIPS falls from 0.2789 to 0.2596 (strongest single-pathway variant: 24.22 dB PSNR, 0.2626 LPIPS).

### Claim Source
Table 2, page 8 (same numbers repeated in Table 6, page 18)

### Metric
PSNR (dB, higher is better), SSIM (higher is better), LPIPS (lower is better) on DIV2K-Val and RealSR at x4. Single run (seed 42); no error bars or seed spread reported.

### Comparison
Full PGSR vs. the same FLUX.1-dev ControlNet+LoRA SR model without pixel grounding ('w/o Pixel-Grounded'), and vs. variants without only the condition-side or only the decoder-side pathway.

### Falsification Criterion
Retraining the latent-only and full PGSR variants under the same recipe gives a DIV2K-Val PSNR gap well below ~2.2 dB (e.g. under 0.5 dB), or the full model does not beat the latent-only variant on both PSNR and LPIPS on DIV2K-Val and RealSR.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x555 at 0x1CBE0022F30>

### Image Kind
table

### Caption
Table 2: Architecture ablation of pixel-grounded pathways in PGSR. The left table reports quantitative results on DIV2K-Val and RealSR, while the right panel shows a representative visual ablation. Removing either the condition-side trajectory guidance or the decoder-side grounding degrades reconstruction and perceptual quality, and the full design gives the best results on both datasets.

### Arxiv Url
https://arxiv.org/abs/2608.09133

### Openreview Url
https://openreview.net/forum?id=4kjrc7s8Le

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.09133

###  Split
train

---

## Paper 737
### Arxiv Id
2608.09805

### Title
Parameter Exploration for RLVR via Variational Learning

### Authors
['Vatsal Venkatkrishna', 'Nico Carlsen Daheim', 'Iryna Gurevych']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reinforcement learning with verifiable rewards (RLVR), usually with GRPO, improves LLM reasoning but depends on the model's own rollouts. When all rollouts for a prompt get the same reward, the group-relative advantage is zero and the prompt gives no learning signal. Common fixes explore in the action space, for example by raising sampling temperature, adding entropy bonuses or penalizing high-covariance tokens. These change the variance of the token distribution but cannot reorder tokens, and they can produce degenerate outputs. The paper asks whether exploring in parameter space, by sampling perturbed policies from a learned posterior over weights, gives a better RLVR learning signal.

### Method
Training uses the IVON variational optimizer instead of AdamW, so the model keeps a diagonal Gaussian posterior over weights with mean m and variance sigma = 1/sqrt(lambda (h + delta)), where h is a learned diagonal Hessian (initialized to a constant h0 at the start of RLVR) and lambda is the effective sample size (1e9 for Olmo3, 1e10 for Qwen2.5-Math). Rollouts are generated from perturbed weights m + sigma * z. In C3PO (chunked noising), each step draws N = 4 independent weight samples; each generates G/N = 4 rollouts per prompt, and the GRPO advantage is computed over the combined group of 16 rollouts. A fresh weight sample is used for the gradient update, with sequence-level importance-sampling masking (Seq-MIS, ratios outside [0.5, 2] masked), which the authors say is needed for training to converge.

Setup: Olmo-3-1025-7B and Qwen2.5-Math-7B are first warm-start SFT'd with IVON for 2 epochs on a ~2M-example subset of Llama-Nemotron Post-Training data (DeepSeek-R1 responses), then trained with token-level GRPO on DAPO-MATH-17k (32 prompts x 16 rollouts per step, binary reward, 559 steps, max 4096 tokens, temperature 1.0, no KL term). The baselines start from the same SFT checkpoint: GRPO with AdamW (lr 1e-6), GRPO+entropy regularization, GRPO+Polaris temperature switching (1.0 to 1.4), and GRPO+KL-Cov. Evaluation is unbiased pass@1 over 8 samples (temperature 0.6, top-p 0.95) on AIME'24/'25/'26, MATH-500, AMC 2023 and Minerva, averaged over the six benchmarks.

### Claim
With Olmo-3-1025-7B on DAPO-MATH-17k at near-identical FLOPs per step, C3PO (N=4, lambda=1e9) reaches a six-benchmark average math pass@1 of 44.04 ± 0.46, above GRPO (42.99 ± 0.51) and every action-space exploration baseline (EntReg 42.44, KL-Cov 42.29, Polaris 41.47). The same ordering holds on Qwen2.5-Math-7B: C3PO 46.88 ± 0.38 vs. GRPO 45.37 ± 0.35 and Polaris 45.78 ± 0.32.

### Claim Source
Table 1, page 6 (multi-seed check for Olmo3 in Appendix G, page 21)

### Metric
Unbiased pass@1 from K=8 samples per problem (higher is better), averaged over 6 math benchmarks; ± is the standard error over evaluation samples for a single training run, not over training seeds. Appendix G reports 3 training seeds for GRPO vs. C3PO on Olmo3 only: mean gain +0.89 points, positive on all 3 seeds, paired t-test p = 0.027.

### Comparison
C3PO vs. GRPO (AdamW) and GRPO + EntReg / Polaris / KL-Cov, all starting from the same SFT checkpoint with 16 rollouts per prompt and the same training steps

### Falsification Criterion
On Olmo3, C3PO's six-benchmark average pass@1 does not exceed GRPO's by more than the reported standard error (about 0.5 points), or the gain is not positive across 3 training seeds; or some action-space baseline matches or beats C3PO.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x638 at 0x1CBE0023050>

### Image Kind
table

### Caption
Table 1: A comparison of all methods across common mathematical reasoning benchmarks. Methods with multiple noise samples outperform GRPO on average. Both models benefit most from C3PO's increased group diversity. The largest gains are on the harder AIME problems. We report the unbiased Pass@1 across 8 samples, and its standard error.

### Arxiv Url
https://arxiv.org/abs/2608.09805

### Openreview Url
https://openreview.net/forum?id=p3hX7ae4x4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.09805

###  Split
train

---

## Paper 738
### Arxiv Id
2608.10595

### Title
DegradeQuery: Counterfactual Tuple Pretraining for Context-Aware PROTAC Degradation Prediction

### Authors
['Dong Xu', 'Zhangfan Yang', 'Jiantao Wu', 'Zexuan Zhu', 'Jianqiang Li', 'Junkai Ji']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
PROTACs are bifunctional molecules that degrade a target protein by recruiting it to an E3 ubiquitin ligase, so whether degradation happens depends jointly on the degrader molecule, the target protein and the recruited E3 ligase. Public PROTAC databases record thousands of molecule-target-E3 entries, but measured degradation endpoints (DC50, Dmax, percent degradation) are expensive and exist for only a small fraction: in the PROTAC-8K benchmark only 1,502 of 8,636 records carry a binary active/inactive label. Standard supervised training discards the other 7,134 records, and the main prior approach to using them (DegradeMaster) assigns activity pseudo-labels. The question this paper addresses is whether the label-missing records can be used as a pretraining signal without inventing activity labels for them.

### Method
DegradeQuery encodes the molecule with a three-layer residual message-passing network over 15-dimensional atom features summed with a 2,048-bit Morgan fingerprint (radius 2, both projected to 256 dims), and encodes the target protein and the E3 ligase with a shared 150-feature sequence encoder (amino-acid composition, length/unknown-residue features, 128 hashed di-/tri-peptide counts) into separate 256-dim embeddings. A fusion module concatenates the three embeddings, their three pairwise elementwise products and the absolute target-E3 difference; an optional cell-line assay descriptor is added only in the supervised stage.

In counterfactual tuple pretraining (CTP), each recorded train-side tuple (molecule, target, E3) is scored by a scoring head and contrasted, with an InfoNCE-style ranking loss (temperature 0.1, 3 counterfactual samples per tuple), against alternatives formed by replacing the target, the E3, or both, drawn from the empirical train-side marginals. An auxiliary SimCLR-style molecule-consistency loss over subgraph-masking / SMILES-enumeration views is added with weight 0.1. No degradation pseudo-labels, teacher models, distillation or ensembles are used, and test/query tuples are excluded from the pretraining tuple set. The pretrained encoder is then fine-tuned on the 1,202 labeled training rows with a class-weighted focal loss (gamma = 1.0) and evaluated on the 300-row official test split at a fixed threshold of 0.5. The baseline, DegradeQuery-Sup, is the identical architecture and fine-tuning recipe with random initialization instead of CTP.

### Claim
On the official PROTAC-8K split, initializing from counterfactual tuple pretraining raises test AUROC from 0.8777 +/- 0.0031 (DegradeQuery-Sup) to 0.8996 +/- 0.0039 (Full CTP) and accuracy from 0.7840 +/- 0.0072 to 0.8233 +/- 0.0058 over five paired seeds, a mean paired AUROC gain of +0.0219 with 95% CI [0.0136, 0.0303]; pretraining on only the 7,134 label-missing records recovers the same gain (0.9007 +/- 0.0032, +0.0230 over Sup with CI [0.0173, 0.0287]).

### Claim Source
Table 14, page 16 (Appendix A.4); same numbers summarized in Table 2, page 8 and Figure 2, page 7

### Metric
AUROC and accuracy on the 300-row official PROTAC-8K test split, higher is better; +/- is the standard deviation over 5 paired seeds (seeds 1-5), and bracketed intervals are paired 95% confidence intervals over the same seeds

### Comparison
DegradeQuery-CTP (full and unlabeled-only pretraining) vs. DegradeQuery-Sup, identical architecture, protein/molecule features, supervised loss, labeled training split, model-selection rule and 0.5 decision threshold; the only difference is whether the encoder is initialized from counterfactual tuple pretraining

### Falsification Criterion
Under the matched protocol with 5 seeds, CTP's mean test AUROC fails to exceed Sup's by more than one seed standard deviation (i.e. a gain below roughly 0.004), or the paired 95% CI for the CTP - Sup AUROC difference includes zero. Equivalently, if unlabeled-only CTP (pretraining on the 7,134 label-missing records alone) does not improve over Sup.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x311 at 0x1CBE00231A0>

### Image Kind
table

### Caption
Table 14: Official-split results over five paired seeds. Values are mean +/- standard deviation. Confidence intervals are for paired differences. Lower is better for Brier score and expected calibration error (ECE); higher is better otherwise.

### Arxiv Url
https://arxiv.org/abs/2608.10595

### Openreview Url
https://openreview.net/forum?id=kkmgMw3XBB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.10595

###  Split
train

---

## Paper 739
### Arxiv Id
2608.12027

### Title
Uncertainty-Aware Probabilistic Constrained Clustering from Entangled Pairwise Supervision

### Authors
['Shaojie Zhang', 'Ke Chen']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Pairwise constrained clustering uses weak supervision of the form 'these two items are / are not in the same cluster'. Existing deep constrained clustering methods assume hard must-link/cannot-link labels. In practice, pairwise labels are often real-valued and mix three things: genuine ambiguity between the items, systematic bias of the specific annotator (e.g. blind spots for unfamiliar classes), and random recording errors. The paper calls this setting uncertainty-aware probabilistic constrained clustering (UPCC) and asks whether a learner can recover a clustering that reflects the underlying relation rather than annotator bias and noise.

### Method
ProbPair trains an autoencoder (500-500-2000 encoder, 10-d embedding, SDAE-pretrained) so that sigmoid((cos(z_a, z_b) - m)/T), with learnable m and T, fits each soft pairwise label y in [0,1] under binary cross-entropy, plus a reconstruction loss from normalized embeddings (lambda_rec = 0.02). Weighted ProbPair additionally weights each constraint by an information-based decisiveness score kappa_i (Eq. 9). Final clusters come from K-means on the normalized embeddings.

ECI-PP wraps Weighted ProbPair in an Estimator-Corrector-Integrator loop: K=5 cross-fitted Estimators give out-of-fold beliefs for each constraint; a small expert-specific Corrector MLP (64-16) predicts the discrepancy between belief and label from [belief; pair descriptor] and corrects the label; the remaining gap gives a reliability weight w_i = (1 - gap_i)^10; the Integrator is trained with the ProbPair objective on the fused target y_BC = (y + n_i y_cor)/(1 + n_i) with n_i = 10 w_i, with w_i also multiplying each per-constraint loss term. Estimators are warm-started from (y, kappa) and in later rounds retrained on the Integrator's relations and weights (y_int, w); the outer loop runs a fixed 500-epoch budget, and K-means on the normalized Integrator embeddings gives the clusters. Constraints in the multi3 setting are made by three MLP 'expert' classifiers, each trained with 10% of labels on familiar classes and 0.01% on its unfamiliar classes; a pair's label is the inner product of the two predicted class distributions, then replaced by Uniform(0,1) with probability 0.3. 9k constraints in total (3k per expert).

### Claim
On Reuters under the multi3 multi-expert setting (corruption probability 0.3, 9k constraints, pretrained backbone), full ECI-PP reaches test NMI 69.7 ± 2.3 versus 59.2 ± 3.8 for Weighted ProbPair (the same model without the ECI pipeline), and ARI 76.5 ± 2.5 versus 65.0 ± 5.7.

### Claim Source
Table 3, page 10

### Metric
Test-set clustering NMI (also ACC, ARI), in %, higher is better; mean ± std over five runs

### Comparison
ECI-PP (Full) vs. Weighted ProbPair, plus ablations w/o cross-fitting, w/o Corrector, w/o screening, 1-pass ECI, all under identical constraints and pretrained initialization

### Falsification Criterion
Under the same Reuters multi3 setting, ECI-PP's mean test NMI over five runs is not clearly above Weighted ProbPair's (e.g. the gap shrinks below about 4 NMI points, within one baseline std), or Weighted ProbPair matches or exceeds ECI-PP.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x308 at 0x1CBE0023200>

### Image Kind
table

### Caption
Table 3: Ablation under the pretrained multi3 setting (p_corr = 0.3, 9k constraints). Results are mean±std over five runs; best and second-best results are bold and underlined, respectively.

### Arxiv Url
https://arxiv.org/abs/2608.12027

### Openreview Url
https://openreview.net/forum?id=EgwTOkzegp

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.12027

###  Split
train

---

## Paper 740
### Arxiv Id
2608.12122

### Title
HandEdit: A Unified Benchmark for Egocentric Human-to-Robot Dexterous Hand Image Editing

### Authors
['Zhenjie Yang', 'Xingyu Jiao', 'Guopeng Zhong', 'Shuzhe Yang', 'Shi Che', 'Chao Wu', 'Chenyu Jiang', 'Dongjie Zhang', 'Yideng Zhang', 'Zheng Zhang', 'Muyun Jiang', 'Haisheng Su', 'Shuang Jin', 'Donghang Zhang', 'Chao Yang', 'Li Chen', 'Hongyang Li', 'Zuxuan Wu', 'Yu-Gang Jiang', 'Xiaosong Jia', 'Junchi Yan']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Egocentric videos of human hands manipulating objects are abundant, but robot policies with dexterous hands cannot use them directly because human and robot hands look and move differently. One way to bridge this gap is to edit human-hand frames into images of a specific robot hand or hand-arm, defined by its URDF, while keeping the scene, the object state and the hand-object contact. No dataset or benchmark existed for this URDF-conditioned editing task. Generic editing metrics (PSNR, LPIPS, VLM judges) also may not show whether the correct robot was produced or whether the interaction was preserved.

### Method
HandEdit builds pseudo-GT targets from five egocentric hand-object datasets. The pipeline segments the human hand or arm (SAM3), inpaints the background (ProPainter), retargets the MANO/3D hand pose to a target robot URDF (with IK and a virtual base for hand-arm robots), renders the robot, composites it into the scene, and harmonizes the result. The test set has two tracks, Hand-only and Hand-Arm, each with 1K images and 13 target embodiments. Eleven commercial and open-source editors receive the source image, a render of the target URDF, and a fixed text template (Table S17). Each editor runs with its default inference settings.

Outputs are scored with embodiment-aware metrics and a GPT-4o judge. Interaction = 1 - LPIPS between the source and the edited image on a dilated object-contact mask M_O (Eq. 8). Structural fidelity = (1 + cos) / 2 between DINOv2 features of the edited ROI and the pseudo-GT ROI (Eq. 4). The VLM score is sqrt(SC * PQ), where Semantic Consistency and Perceptual Quality are GPT-4o rubric scores normalized to [0, 1] (Eq. 2; each is the minimum over its sub-criteria, Fig. 4). The paper's argument for its metric suite is that the VLM judge and the embodiment-aware metrics rank editors differently.

### Claim
On the HandEdit Hand-only test track, GPT-Image-2 has a much higher Interaction score than GPT-Image-1.5 (0.703 vs. 0.435) and also scores higher on structural fidelity (0.780 vs. 0.730). Its GPT-4o VLM score is lower (0.663 vs. 0.765). So the VLM judge ranks the two editors in the opposite order from the interaction-preservation metric.

### Claim Source
Table 4, page 10 (Hand-only); the same pattern appears in Table 6, page 11 (Hand-Arm: Interaction 0.595 vs. 0.421, VLM 0.786 vs. 0.856)

### Metric
Interaction = 1 - LPIPS on the object-contact region; Struct Fidelity = DINOv2 cosine similarity to the pseudo-GT ROI; VLM = sqrt(SC*PQ) from a GPT-4o judge. All higher-is-better and averaged over the test images. No error bars, seeds or CIs are reported (single run per editor).

### Comparison
GPT-Image-2 vs. GPT-Image-1.5, both evaluated with the same URDF-reference-conditioned prompt template, the same test images and the default API settings

### Falsification Criterion
On the Hand-only test set (or a sizeable random subset of it), GPT-Image-2's Interaction score does not clearly exceed GPT-Image-1.5's (a gap well below ~0.27), or GPT-Image-1.5's VLM score is not higher than GPT-Image-2's. Either result means the reported rank reversal does not hold.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x666 at 0x1CBE0023410>

### Image Kind
table

### Caption
Table 4. Hand-only Embodiment-Aware Metrics and VLM Judgment. Best and second-best model scores are bolded and underlined, respectively.

### Arxiv Url
https://arxiv.org/abs/2608.12122

### Openreview Url
https://openreview.net/forum?id=rd5iXeQ5SH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.12122

###  Split
train

---
