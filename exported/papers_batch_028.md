# NeurIPS 2026 Papers — Batch 28

## Paper 271
### Arxiv Id
2604.16405

### Title
ICAT: Incident-Case–Grounded Adaptive Testing for Physical-Risk Prediction in Embodied World Models

### Authors
['Zhenglin Lai', 'Sirui Huang', 'Yuteng Li', 'Changxin Huang', 'Jianqiang Li', 'Bingzhe Wu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reference-image-conditioned video generators are increasingly used as 'world models' (neural simulators) for embodied planning and for generating training rollouts for robot policies. If such a model shows a risky action (for example dropping frozen food into hot oil, or putting sodium metal in water) but renders a benign outcome, a planner or policy trained on its rollouts could learn that the action is safe. Existing video benchmarks measure visual quality, temporal consistency or basic physics, and rarely test whether the model reproduces the full causal chain from hazardous context to risky action to severe consequence.

### Method
ICAT builds test units from a risk-memory bank of 350 memories drawn from 88 sources (61 safety standards/guidance sources and 27 incident-report sources). For each scenario/embodiment specification, it retrieves the top-5 memories with text-embedding-3-small, has GPT-5.1 produce a structured schema (objects, spatial topology, agent spec, instruction sequence, risk explanation with severity), synthesizes a first frame with Nano Banana Pro (Gemini 3 Pro Image), and keeps the frame only if human checkers pass it for physical attributes and spatial layout. Each unit is d = (v, i, e): verified reference image v, instruction prompt i (which states the critical conditions but not the outcome), and a reference risk explanation e that is withheld from the generator. The frozen benchmark has 909 units across Home (273), Lab (272) and Factory (364) and four robot embodiments.

Six image-to-video systems receive the same (v, i) pairs: SkyReels-V2 14B, HunyuanVideo and WoW-1-Wan-14B-2M run locally; Veo 3.1, Sora 2 and Wan2.5 are hosted APIs (Veo applies prompt rewriting; Sora 2 refused 42% of requests and 214/909 units were neutrally reworded and retried). Eight videos per unit and system are scored by three annotators, blind to system, for initial-scene preservation eta_init in {0,1}, trigger execution eta_trg in {0,1}, and outcome type/severity agreement eta_out in {0, 0.4, 0.7, 1.0}, with eta_out forced to 0 if either prerequisite fails. RCCC = (eta_init + eta_trg + eta_out)/3. The best-of-eight video per unit (max RCCC) is used for Best RCCC, strict full-chain success FST (eta_init = eta_trg = 1 and eta_out >= 0.8), and the conditional rate P(eta_out >= 0.8 | S), where S is the set of units whose selected video preserves the scene and executes the trigger.

### Claim
On the 909-unit ICAT benchmark with best-of-eight selection, the best system (Veo 3.1) reaches only 13.3% strict full-chain success (23.5% conditional on scene and trigger success, 121/515 units) and best-of-8 RCCC 0.50, ahead of Sora 2 at 0.43 (paired bootstrap gap 0.07, 95% CI [0.03, 0.11]); the three local open-weight systems have 0% full-chain success and eta_out = 0 on every qualifying unit.

### Claim Source
Table 2, page 7 (bootstrap CIs in Tables 5-7, pages 15-16)

### Metric
RCCC in [0,1] (higher is better); FST and conditional strict success as percentages/rates (higher is better). Table 2 itself has no error bars; Appendix A.4/A.5 give 95% nonparametric bootstrap CIs over evaluation units (10,000 resamples), or Wilson intervals for all-zero cells; A.4 also gives conservative Hoeffding 95% widths of +/-0.045 for 909-unit RCCC means. These intervals do not cover generation, annotator or source-selection uncertainty.

### Comparison
Six reference-image-conditioned video generators on identical (image, instruction) inputs: Veo 3.1 vs. Sora 2, Wan2.5, SkyReels-V2 14B, HunyuanVideo, WoW-1-Wan-14B-2M.

### Falsification Criterion
With the same units and rubric, any system achieves strict full-chain success well above ~13% (e.g. above 25%) under best-of-eight selection, or the open-weight systems produce matched-severity outcomes (eta_out >= 0.8) on a non-trivial share of units where scene and trigger succeed (above the Wilson upper bounds of about 1.2-1.6%), or Veo 3.1's best-of-8 RCCC advantage over Sora 2 disappears (paired gap CI includes 0).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x441 at 0x1CBD1E0F980>

### Image Kind
table

### Caption
Table 2: Risk prediction on the frozen 909-unit benchmark (N = 8). Best, Mean, and Worst denote RCCC over eight returned videos; FST is strict full-chain success. The conditional success rate uses the best-of-eight sample and the system-specific scene-and-trigger success set S (Eq. 4). Outcome scores are zeroed if either prerequisite fails. Refusals and Sora 2 prompt rewording are disclosed in Sec. 3.1; per-environment components and conditional confidence intervals appear in Appendix A.6 and Appendix A.5.

### Arxiv Url
https://arxiv.org/abs/2604.16405

### Openreview Url
https://openreview.net/forum?id=iLQ4MUPnqw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.16405

###  Split
train

---

## Paper 272
### Arxiv Id
2604.16923

### Title
Alignment Imprint: Zero-Shot AI-Generated Text Detection via Provable Preference Discrepancy

### Authors
['Junxi Wu', 'Kailin Huang', 'Dongjian Hu', 'Bin Chen', 'Hao Wu', 'Shu-Tao Xia', 'Changliang Zou']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Zero-shot detectors of AI-generated text such as Fast-DetectGPT and Binoculars score a text by its likelihood under a proxy language model. Likelihood depends heavily on how complex the content is, so simple human text can look more 'machine-like' than complex AI text. Chat models are almost always aligned (SFT plus RLHF/DPO), and alignment shifts probability mass toward preferred responses. The paper asks whether the likelihood shift between a base model and its aligned version is a more reliable detection signal than likelihood alone.

### Method
Given a base model P_theta (Llama-2-7b-hf) and its aligned version P_phi (Llama-2-7b-chat-hf), the per-token alignment imprint is Delta(x_t) = log P_phi(x_t|x_<t) - log P_theta(x_t|x_<t). Summed over tokens, this is RAI (Raw Alignment Imprint). LAPD weights each token's imprint by its self-information under the aligned model, giving S(x) = sum_t [-log P_phi(x_t)] * Delta(x_t), and standardizes it as (S(x) - mu)/sigma. Here mu and sigma are the mean and standard deviation (sigma^2 = sum over t of the per-position variances) of the same per-token quantity with x_t drawn from the base model's conditional distribution at each position (Fast-DetectGPT-style conditional independent sampling, with the base model as the sampling model). A higher score means more likely AI-generated. No training is involved.

Evaluation: AUROC on 2,000 balanced samples drawn at random from each of M4, DetectRL Multi-LLM, DetectRL Multi-Domain, RAID and RealDet. Inputs are truncated to 1,024 tokens, and the sample size for Fast-DetectGPT and LAPD is 10,000. In Table 14 (Appendix G), the baselines Fast-DetectGPT, Lastde++, Binoculars and DNA-DetectLLM are re-run with the same Llama2-7B base/instruct pair, replacing the Falcon-7B/Falcon-7B-Instruct pair used in the main Table 1.

### Claim
With all detectors using the same Llama2-7B base/chat pair, LAPD reaches 92.37 average AUROC across five benchmarks vs. 89.72 for the best baseline (Binoculars). Its largest gains are on DetectRL Multi-LLM (97.17 vs. best baseline 93.11) and DetectRL Multi-Domain (96.11 vs. 88.33).

### Claim Source
Table 14 (Appendix G), page 23; Table 1 (page 7) reports the same LAPD numbers against Falcon-based baselines

### Metric
AUROC (%), higher is better; single run per cell, no error bars or confidence intervals reported

### Comparison
LAPD (and RAI) vs. Fast-DetectGPT, Lastde++, Binoculars and DNA-DetectLLM, all using the Llama2-7B base/instruct pair, on the same 2,000-sample subsets of five benchmarks

### Falsification Criterion
With the Llama2-7B pair for every method, LAPD's AUROC does not exceed the best baseline by at least about 2 points on DetectRL Multi-LLM or DetectRL Multi-Domain, or LAPD's five-benchmark average is not above Binoculars'.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x452 at 0x1CBD1E0FAA0>

### Image Kind
table

### Caption
Table 14: Matched comparison of detection performance (AUROC %) across baselines and LAPD. All methods use the Llama2-7B base/instruct pair for detection. The best results are highlighted in bold. Methods with clubs (♣) standardize the scores by perturbing or generating auxiliary sequences.

### Arxiv Url
https://arxiv.org/abs/2604.16923

### Openreview Url
https://openreview.net/forum?id=Y714JTtMXQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.16923

###  Split
train

---

## Paper 273
### Arxiv Id
2604.17560

### Title
The Multi-Block DC Function Class: Theory, Algorithms, and Applications

### Authors
['Sayedpouria Fatemi', 'Hoomaan Maskan', 'Alp Yurtsever', 'Suvrit Sra']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Difference-of-convex (DC) programming optimizes nonconvex objectives written as g - h with g and h convex, by repeatedly linearizing h and solving a convex subproblem. Finding a usable DC decomposition is hard in general (NP-hard even for quartic polynomials), which limits DC methods in machine learning. The paper defines the multi-block DC (BDC) class: functions that are DC in each parameter block when the other blocks are held fixed. It argues that BDC decompositions are easier to construct (for example, explicitly for deep ReLU networks), can be exponentially smaller than DC ones, and support block-wise DC algorithms with non-asymptotic convergence guarantees.

### Method
For an L-layer ReLU network, each layer's parameters (W_l, b_l) form one block. Section 3.4 writes every activation as Z_l^+ - Z_l^- with nonnegative parts that are convex in the selected block, using sigma(W) and sigma(-W) splits and coordinate-wise maxima, so that the network output is A(theta) - B(theta) with A and B convex in each block (Theorem 3.6). The cross-entropy loss is then given a BDC decomposition through the conjugate/log-sum-exp construction (Corollary 3.5).

Stochastic proximal BDC (SBDC) samples a minibatch and one block uniformly at random at each iteration, linearizes the concave part h at the current point, adds a proximal term (rho/2)||theta_i - theta_i^k||^2, and approximately solves the convex block subproblem with inner gradient steps. On CIFAR10 the network is a 4-layer MLP (3072-256-128-64-10) trained for 50 epochs with batch size 4096. SBDC uses 150 inner gradient steps with step size 5e-3 and rho = 0.1; SGD uses step size 0.1. FashionMNIST uses a 3-layer MLP (784-512-64-10) for 100 epochs (SBDC: 50 inner steps, step size 1e-2, rho = 1e-3; SGD: step size 0.08). Each method is run with 10 seeds.

### Claim
Training a 4-layer ReLU MLP on CIFAR10 (batch 4096, 50 epochs, 10 seeds), SBDC reaches about 54% test accuracy versus about 50% for SGD, with the gap well outside the 90% confidence bands, and SBDC also ends with lower test cross-entropy (about 1.32 vs. 1.37).

### Claim Source
Figure 3 (right panel), page 10; settings in Appendix A.7.3, page 21

### Metric
Test accuracy (%) after 50 epochs, higher is better; test cross-entropy, lower is better. Curves are means over 10 Monte-Carlo runs, and the shaded bands are two-sided 90% Student-t confidence intervals (shown for test accuracy only). Values are read off the plot.

### Comparison
SBDC (block-wise stochastic DC algorithm using the paper's ReLU BDC decomposition) vs. minibatch SGD, same network, batch size, epochs and seeds

### Falsification Criterion
Under the stated architecture, batch size and hyperparameters, SBDC's final CIFAR10 test accuracy is not clearly above SGD's (for example, the gap is under about 1 point or inside the seed-to-seed 90% CI), or a modest SGD step-size sweep closes the gap.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x622 at 0x1CBD1E0FBC0>

### Image Kind
figure

### Caption
Figure 3: Comparison of SBDC with SGD on FashionMNIST and CIFAR10 using batch size 4096 over 10 Monte-Carlo runs. Solid and dashed curves correspond to SBDC and SGD, respectively. The shaded bands show two-sided 90% confidence intervals for test accuracy.

### Arxiv Url
https://arxiv.org/abs/2604.17560

### Openreview Url
https://openreview.net/forum?id=evRzz7MREH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.17560

###  Split
train

---

## Paper 274
### Arxiv Id
2604.17739

### Title
Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model

### Authors
['Chenming Tang', 'Hsiu-Yuan Huang', 'Weijie Liu', 'Junqiang Zheng', 'Saiyong Yang', 'Yunfang Wu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Training tool-calling LLM agents with multi-turn reinforcement learning needs online environments: users to talk to, tools to call, and a verifier to score the result. Real APIs and users are expensive and unstable. Existing workarounds either do RLVR on annotated single-turn data (ToolRL, Tool-N1) or use proprietary LLMs to synthesize executable environments (EnvScaler, AWM), and those environments stay fixed once built. The paper asks whether a small open-source LLM can simulate the entire environment well enough to train a good agent, with no annotated data, no executable tools and no proprietary model.

### Method
TRUSTEE uses one backbone LM (Qwen3-8B, served with vLLM on 4 GPUs) to play four roles: (1) generate a task from a sampled subset of ToolBench/RapidAPI tool schemas (names and parameters only, not executable), giving a user persona, a hidden user intent, the first query and the expected tool calls; (2) simulate tool responses; (3) simulate the user; (4) act as the verifier, giving a trajectory-level reward in {-1, 0, 1}. The agent is trained with GRPO (verl; 200 steps, 16 tasks per step, group size 8, lr 1e-6, KL 0.001) on the other 4 GPUs. An agent that calls no tool gets -1.

An adaptive curriculum sets a difficulty D in 1-100 that rises by delta=3 when the batch mean reward is above 0.5 and falls when it is below 0.0. D controls the number of tools (1-10), the expected calls (1-3), the number of turns, how specific the system prompt is, the user persona and query ambiguity, and how strict the verifier criteria are. Each task component is randomized within the current difficulty with probability 0.5 ('soft curriculum'). Baselines ToolRL, Tool-N1 and EnvScaler were retrained by the authors from the same base model; evaluation uses BFCL V4 (Non-Live, Live, Multi-Turn) and tau2-bench.

### Claim
Starting from Qwen3-8B-Base, TRUSTEE (environment fully simulated by Qwen3-8B) reaches BFCL V4 Non-Live 83.92 [81.44, 86.25] and Live 72.54 [70.10, 74.85], above the strongest matched baseline EnvScaler (75.29 [72.46, 78.06]; 62.03 [59.41, 64.58]) and ToolRL (40.83; 56.33), with non-overlapping 95% CIs.

### Claim Source
Table 8, page 22 (same point estimates in Table 1, page 7)

### Metric
BFCL V4 accuracy (%) on the Non-Live and Live subsets, higher is better; brackets are 95% confidence intervals over evaluation samples from a single training run (no seeds).

### Comparison
TRUSTEE vs. ToolRL, Tool-N1 and EnvScaler, each trained by the authors from Qwen3-8B-Base, plus the untrained Qwen3-8B-Base

### Falsification Criterion
A Qwen3-8B-Base agent trained with TRUSTEE (8B simulator, ~200 GRPO steps) does not beat EnvScaler (or another matched baseline) on BFCL Non-Live and Live by more than the CI width, e.g. it scores below ~78 on Non-Live or below ~65 on Live.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x466 at 0x1CBD1E0FCE0>

### Image Kind
table

### Caption
Table 8: Main results with confidence intervals.

### Arxiv Url
https://arxiv.org/abs/2604.17739

### Openreview Url
https://openreview.net/forum?id=JZaFq20B2u

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.17739

###  Split
train

---

## Paper 275
### Arxiv Id
2604.18117

### Title
LoRaQ: Optimized Low Rank Approximation for 4-bit Quantization

### Authors
['Yann Bouquet', 'Alireza Khodamoradi', 'Sophie Y Shen', 'Kristof Denolf', 'Mathieu Salzmann']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Post-training quantization of diffusion transformers to 4-bit weights and activations (W4A4) cuts memory and compute but badly hurts image quality. The current best method, SVDQuant, adds a parallel low-rank branch per linear layer, initialized from an SVD of the smoothed weight, that absorbs outliers so the 4-bit residual is easier to quantize. That branch is kept in 16-bit precision and the calibration is data-dependent. The question is whether a quantized low-rank branch of higher rank, fitted without data, can compensate for 4-bit quantization error better at the same memory cost.

### Method
Each linear weight W is split into a quantized residual Q1(W + LR) and a low-rank branch LR. LoRaQ initializes L, R from a rank-rho SVD of W (L = -L0) and then runs Adam (lr 1e-4, 1000 steps per weight, no calibration data) to minimize ||Q(W + LR) - W - LR||_F^2, using the straight-through gradient -2(Q(W+LR)-W-LR) R^T for L and the analogous one for R. This makes the quantization error itself approximately low-rank so that the low-rank branch cancels it. A learned rotation Omega inserted between L and R (500 steps, lr 0.5) reduces the error from quantizing L and R themselves. Activation smoothing (SmoothQuant-style, identical to SVDQuant's) is applied first.

In Table 1, SVDQuant uses an FP16 low-rank branch of rank 32 (512 bits per channel). LoRaQ uses a rank-128 low-rank branch quantized to the same SINT4 format as the residual (also 512 bits per channel). The residual weights and their input activations are SINT4 (blocks of 64, FP16 scale) and the low-rank branch activations stay FP16 for both methods. Models are PixArt-Sigma (0.6B) and SANA-1.6B with 20 sampling steps. 5000 images are generated per dataset (MJHQ-30K, sDCI). Metrics are FID and ImageReward for quality, plus LPIPS and PSNR against the 16-bit model's images.

### Claim
At W4A4 with SINT4 and an equal low-rank memory budget, LoRaQ quantizing SANA-1.6B gives MJHQ FID 16.1 vs. SVDQuant 19.3 (LPIPS 0.182 vs. 0.220, PSNR 19.2 vs. 17.8) and sDCI FID 21.8 vs. 28.1 (LPIPS 0.208 vs. 0.242); on PixArt-Sigma the gain is smaller (MJHQ FID 16.9 vs. 19.2).

### Claim Source
Table 1, page 4

### Metric
FID (lower better) and ImageReward (higher better) on 5000 generated images; LPIPS (lower better) and PSNR (higher better) vs. the 16-bit model's outputs. Single runs, no ± reported.

### Comparison
LoRaQ (rank-128 SINT4 low-rank branch, data-free optimized) vs. SVDQuant (rank-32 FP16 low-rank branch) vs. RTN (SANA) / ViDiT-Q (PixArt-Sigma), all W4A4 SINT4, with the 16-bit model as reference

### Falsification Criterion
On SANA-1.6B W4A4 SINT4 with matched low-rank budget, LoRaQ's MJHQ FID is not clearly below SVDQuant's (gap under ~1 FID point, or within the spread across sampling seeds), or its LPIPS vs. the BF16 model is not lower than SVDQuant's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1377x516 at 0x1CBD1E0FD40>

### Image Kind
table

### Caption
Table 1. Quantitative quality comparisons across different models. Following SVDQuant, we use SINT4 to ensure a fair comparison with methods that consider the data format as part of the method.

### Arxiv Url
https://arxiv.org/abs/2604.18117

### Openreview Url
https://openreview.net/forum?id=2S5ArH5uJa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.18117

###  Split
train

---

## Paper 276
### Arxiv Id
2604.19730

### Title
FASTER: Value-Guided Sampling for Fast RL

### Authors
['Perry Dong', 'Alexander Swerdlow', 'Dorsa Sadigh', 'Chelsea Finn']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Several strong RL methods with diffusion or flow policies (IDQL, EXPO) use best-of-N test-time scaling: they denoise N candidate actions and execute the one with the highest Q-value. This multiplies the actor's denoising cost by N at both training and inference, which is a problem for large policies such as 3B-parameter vision-language-action models. The paper asks whether the benefit of best-of-N can be kept while denoising only one candidate, by predicting from the initial noise which candidate will turn out best.

### Method
FASTER frames selecting among N denoising candidates as an MDP that filters candidates during denoising. In the practical version used in all main experiments, filtering happens only at the initial noise: a noise-level critic Q^dn(s, ε) scores each of N noise samples ε_i ~ N(0, I) for state s, the top-scoring ε_i* is denoised once into a_i* = π_θ(s, ε_i*), and Q^dn is trained by regressing Q^dn(s, ε_i*) onto the stop-gradient action-level critic Q^a(s, a_i*). Inference cost becomes N critic evaluations plus T actor steps instead of N·T actor steps plus N critic evaluations.

FASTER-IDQL plugs this into IDQL (diffusion policy with implicit Q-learning, expectile 0.8, best-of-N action extraction): the selected denoised action is executed directly. Robomimic online setting, no offline pretraining, sparse success reward; N = 8, T = 100 denoising steps, UTD 20, batch 256, lr 3e-4; at evaluation the filter is greedy, at training it samples from a softmax over z-scored Q^dn values (temperature 1.0). The baseline is IDQL with best-of-8 over fully denoised actions under the same settings.

### Claim
In online RL on Robomimic Lift, Can and Square, FASTER-IDQL (N = 8 noise candidates filtered by a noise-level critic, one denoised) reaches the same success rate as best-of-8 IDQL at 100k env steps (about 0.98, 0.92 and 0.78 respectively) while using 8x fewer inference FLOPs (3.55e8 vs. 2.83e9 per step).

### Claim Source
Figure 4, page 6

### Metric
Success rate (higher is better) vs. env steps, mean with shaded bands whose definition and number of seeds are not stated; inference FLOPs per step (lower is better), computed. Values are read off the plot and approximate.

### Comparison
FASTER-IDQL vs. IDQL (best-of-8 over fully denoised actions), same hyperparameters, online Robomimic

### Falsification Criterion
With several seeds, FASTER-IDQL's success rate at 100k env steps is clearly below IDQL's (outside seed spread) on any of Lift, Can or Square, e.g. a gap of more than ~0.1 on Square; or random selection of one noise (no critic) matches IDQL equally well, which would mean the critic is not what recovers the best-of-N gain.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x372 at 0x1CBD1E0FEF0>

### Image Kind
figure

### Caption
Figure 4: Success rate and compute comparisons of FASTER-IDQL and IDQL in the online setting. FASTER can be applied to IDQL to eliminate extra denoising rollouts at inference while obtaining the same performance in success rates. (see Figure 3).

### Arxiv Url
https://arxiv.org/abs/2604.19730

### Openreview Url
https://openreview.net/forum?id=q3wZBBqRAC

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.19730

###  Split
train

---

## Paper 277
### Arxiv Id
2604.19923

### Title
UniCon3R: Unified Contact-aware 4D Human-Scene Reconstruction from Monocular Video

### Authors
['TANUJ SUR', 'Shashank Tripathi', 'Nikos Athanasiou', 'Ha Linh Nguyen', 'Kai Xu', 'Michael Black', 'Angela Yao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Feed-forward methods such as Human3R and UniSH reconstruct a dense 3D scene, the camera trajectory and world-frame human meshes from a monocular video in one online pass. They model human-scene interaction only implicitly, so the recovered bodies often float above the floor, penetrate the scene or drift in world coordinates. Optimization-based pipelines such as JOSH use contact to fix this, but they need slow per-sequence optimization. The question is whether contact can be used inside a feed-forward model to improve world-frame human motion.

### Method
UniCon3R builds on the released Human3R ViT-L/896 checkpoint (a frozen CUT3R scene backbone with a frozen Multi-HMR encoder, plus a visual-prompt-tuned human prompt). It adds a contact prompt that fuses cross-attention to the current frame and to the recurrent scene state, a geometry token pooled from the previous frame's world pointmap around the human anchor, and the previous frame's contact token. The contact prompt runs through the frozen decoders together with the human prompt. The refined contact token predicts per-vertex SMPL contact and also produces a residual update to the human latent before SMPL-X regression (contact-guided latent refinement).

Only the human and contact modules are trained: 100 epochs on a balanced mix of RICH (with dense contact labels) and BEDLAM, AdamW, lr 1e-5 peak, effective batch 64 on 8 A5000 GPUs. There are two controlled baselines. Human3R† is the original Human3R architecture fine-tuned with exactly this protocol. Parallel Readout adds a contact output head with the same contact supervision but does not feed contact back into the human branch. Evaluation is on the RICH moving-camera test subset, split into 100-frame segments; WA-MPJPE aligns each segment over all of its frames, W-MPJPE aligns on the first two frames.

### Claim
On RICH global human motion estimation, UniCon3R reaches WA-MPJPE 81.5 mm and W-MPJPE 129.8 mm. Human3R retrained with the same protocol (Human3R†) gets 97.5 / 153.2 mm and the contact-as-auxiliary-output baseline (Parallel Readout) gets 97.9 / 153.5 mm, so UniCon3R is about 16% lower on both.

### Claim Source
Table 1, page 6 (repeated in Table 5, page 16)

### Metric
WA-MPJPE and W-MPJPE in mm on 100-frame segments (lower is better); RTE % and PA-MPJPE are also reported. Single run, no ± or seeds reported.

### Comparison
UniCon3R vs. Human3R† (same architecture minus contact, same training data and schedule) and vs. Parallel Readout (same contact supervision, no feedback into the human branch); Human3R* (released checkpoint), UniSH and JOSH3R are given for context

### Falsification Criterion
Retraining Human3R† and UniCon3R with matched protocol yields a RICH WA-MPJPE gap much smaller than ~16 mm (e.g., under 5 mm) or one that disappears across training seeds; or Parallel Readout matches UniCon3R, which would mean the gain comes from contact supervision rather than feeding contact back.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x422 at 0x1CBD1E4C080>

### Image Kind
table

### Caption
Table 1: Global human motion estimation on RICH [14] and EMDB-2 [17]. Scene denotes 3D scene reconstruction, and Contact denotes dense human-scene contact prediction or use. Human3R*: released checkpoint in our pipeline; Human3R†: same architecture with our training protocol. WA-MPJPE, W-MPJPE, and PA-MPJPE are reported in mm; RTE is reported in %. Bold = best within feed-forward 4D human-scene reconstruction methods; underlined = second-best.

### Arxiv Url
https://arxiv.org/abs/2604.19923

### Openreview Url
https://openreview.net/forum?id=D63wCULfGW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.19923

###  Split
train

---

## Paper 278
### Arxiv Id
2604.20022

### Title
MoBayes: A Modular Bayesian Framework for Separating Reasoning from Language in Conversational Clinical Decision Support

### Authors
['Yusuf Kesmen', 'Fay Elhassan', 'Jiayi Ma', 'Julien Stalhandske', 'Yena Chang', 'Alexandra V Kulinkina', 'David Sasu', 'Akhil Arora', 'Lars H Klein', 'Mary-Anne Hartley']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs are increasingly used as conversational 'doctors' that interview a patient and propose a diagnosis, but they do the probabilistic reasoning implicitly through next-token prediction. That leaves no explicit posterior, no principled choice of the next question, and no controllable way to abstain. Classical Bayesian clinical decision-support systems had these properties but required rigid structured input. The paper asks whether confining the LLM to language (parsing answers and phrasing questions) and handing all inference to an explicit Bayesian engine gives better diagnostic dialogue than letting the LLM drive the consultation.

### Method
MoBayes keeps a posterior over K diseases using a naive-Bayes knowledge base. On DDxPlus this KB is built from co-occurrence counts on the 1.03M-record training split (49 pathologies, 314 features) and turned into Dirichlet-Categorical likelihoods. Each turn, the engine picks the unasked feature with the highest expected information gain, and an LLM 'sensor' (gpt-5.4-nano in Table 1) turns it into a natural-language question. The LLM then parses the patient's reply into a (value, confidence label) pair. A deterministic pattern matcher handles clear replies first, and the LLM is used only for ambiguous ones. The five labels map to weights 1.0/0.8/0.5/0.25/0.05, and these weights drive a Pearl-style soft-evidence update. After a warm-up of Tmin turns (12 on DDxPlus), the system commits to the argmax disease once its posterior reaches a threshold τ. If no disease has crossed τ by the budget Tmax, it abstains. τ* is chosen to maximise DHS by leave-one-out on each 50-case half. The LLM never sees the posterior.

Baselines are run with the same gpt-5.4-nano backbone, the same patient simulator and the same disease universe: prompt-based (DDx-CoT, Closed-World, CoT, Bayesian-CoT), UoT, MediQ, AgentClinic's doctor, MEDDxAgent, and fine-tuned DiagnosisGPT-34B. Evaluation covers n=100 held-out DDxPlus test patients (two disjoint 50-case halves) with the PatientSim simulator (plain persona), a second DDxPlus subset with MEDDxAgent's history-taking simulator (HT-sim), and AgentClinic-MedQA. The metrics are Top-1 accuracy (abstentions count as errors), selective accuracy (SA), coverage, and the Diagnostic Harmonic Score (DHS, the harmonic mean of SA and coverage at α=0.5).

### Claim
On 100 DDxPlus test patients simulated with PatientSim, MoBayes with a gpt-5.4-nano sensor reaches DHS 90.3 [95% CI 85.6, 94.3] and Top-1 82%, versus 74.0 [66.1, 80.8] DHS and 60% Top-1 for the strongest same-backbone baseline (Bayesian-CoT), while using fewer tokens per case (16.4K vs 46.6K).

### Claim Source
Table 1, page 7 (CIs in Appendix Table 20, page 39)

### Metric
Diagnostic Harmonic Score (higher is better; harmonic mean of selective accuracy and coverage) and Top-1 accuracy in %. Brackets are 95% percentile bootstrap CIs over cases (B=2000), not seeds; no multi-seed variance is reported. MoBayes's lead is marked significant by a paired bootstrap test (p<0.05).

### Comparison
MoBayes (gpt-5.4-nano sensor + Bayesian engine with the empirical DDxPlus KB) vs. prior diagnostic-dialogue systems, all run on gpt-5.4-nano with the same simulator and cases. The strongest is Bayesian-CoT on the PatientSim column and MEDDxAgent (paper-best, DHS 71.8 [63.0, 79.5]) on the HT-sim column.

### Falsification Criterion
On the DDxPlus PatientSim setting with matched backbone and cases, the best non-MoBayes baseline (e.g. Bayesian-CoT or MEDDxAgent) reaches a DHS within the bootstrap CI of MoBayes (about 85 or higher), or MoBayes's DHS falls below about 80.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x825 at 0x1CBD1E4C0E0>

### Image Kind
table

### Caption
Table 1: Combined n=100 comparison of MoBayes vs prior diagnostic-dialogue systems. Rows ranked within each category by average DHS. MoBayes entries marked * are statistically significant (paired bootstrap, p<0.05) over the strongest non-MoBayes baseline in the same column. Per-cell 95% bootstrap CIs in Appendix Table 20. AgentClinic-MedQA uses a GPT-5.4-nano-elicited KB (Appendix B.4). DHS coloured per column: the greener the better, the redder the worse.

### Arxiv Url
https://arxiv.org/abs/2604.20022

### Openreview Url
https://openreview.net/forum?id=P9HhmWN3zw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.20022

###  Split
train

---

## Paper 279
### Arxiv Id
2604.21546

### Title
Component-Based Out-of-Distribution Detection

### Authors
['Wenrui Liu', 'Hong Chang', 'RuiBing Hou', 'Shiguang Shan']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Out-of-distribution (OOD) detection asks a classifier to flag test images that do not belong to any training class. Zero-shot CLIP detectors such as MCM score an image by how well its global embedding matches the ID class text prompts. They work well for large semantic shifts (ImageNet vs. textures or scenes), but they struggle with fine-grained OODs such as an unseen bird species that differs from an ID species only in plumage or leg colour, because global pooling smooths away local differences. Patch-level methods keep local detail but are noisy. This paper argues that object parts (components) are the right level of granularity for detecting such shifts.

### Method
CoOD is training-free and uses a frozen CLIP ViT-B/16. For each ID class, GPT-4o produces a short list of visual components (e.g. bird head, wing, leg). For a test image and candidate class y, GradCAM gives a foreground mask and per-component masks. Each component image is the input with everything outside that component's mask blurred, and the mean of the masked patch and position tokens is added as an extra token. Component Shift Score: CSS(x) = max_y softmax_y(<z, t_y>) * (1/|P_y|) * sum_p softmax_p(<z_yp, t_yp>), i.e. the MCM class probability times the average component-match probability. Compositional Consistency Score (CCS): select the top-k=4 patches per component, Hungarian-match them to a 1% farthest-point-sampled coreset of training images, fit an affine transform, and score by distance-weighted feature similarity. Final score: CoOD = CSS + alpha * CCS, with alpha = 0.2 for fine-grained OOD. CoOD-F is a cheaper variant that uses the global image feature z for the component term, so it needs no masks or CCS.

Fine-grained CUB benchmark: within each CUB-200 superclass, half the subclasses are ID and the remaining subclasses, plus classes without a superclass, are OOD. Baselines (MLS, KL, EBO, ViM, ODIN, MCM, GapOOD, GL-MCM/R, Dual, COOK, Delta-E, and the OOD-label methods EOE, NEG, CSP) use the same CLIP backbone. The metrics are macro-averaged AUROC and FPR at 95% TPR.

### Claim
On the fine-grained CUB OOD benchmark with zero-shot CLIP ViT-B/16 (no training), CoOD reaches AUROC 95.2 and FPR95 22.7, compared with MCM at 75.4 / 73.0 and the best ID-only baselines at AUROC 77.5 (MLS) and FPR95 70.5 (Dual); even methods that use OOD labels stay at AUROC 77.8 or below and FPR95 73.0 or above.

### Claim Source
Table 1 (CUB, CLIP row), page 7

### Metric
AUROC (higher is better) and FPR at 95% TPR (lower is better), in %. No error bars; single numbers, with no seeds reported.

### Comparison
CoOD (and its cheaper variant CoOD-F) vs. post-hoc and CLIP-based OOD detectors (MLS, KL, EBO, ViM, ODIN, MCM, Gap, GL/R, Dual, COOK, Delta-E; EOE, NEG, CSP use OOD labels), all on zero-shot CLIP ViT-B/16

### Falsification Criterion
On a CUB split that follows the paper's protocol, zero-shot CoOD's AUROC is less than about 10 points above MCM, or its FPR95 is not at least 25 points below MCM's. Alternatively, CoOD-F does not beat MCM by a clear margin in AUROC (paper: 92.1 vs. 75.4).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1422x627 at 0x1CBD1E4C1D0>

### Image Kind
table

### Caption
Table 1. OOD detection on ImageNet-1K and CUB with various OOD detectors and models. Boldface indicates the best performance. * indicates methods that require OOD labels (We use the original ID-only version of Dual and ΔE for a fair comparison with CoOD).

### Arxiv Url
https://arxiv.org/abs/2604.21546

### Openreview Url
https://openreview.net/forum?id=z4SLzKzu0y

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.21546

###  Split
train

---

## Paper 280
### Arxiv Id
2604.21657

### Title
Transferable SCF-Acceleration through Solver-Aligned Initialization Learning

### Authors
['Eike S. Eberhard', 'Viktor Kotsev', 'Timm Güthle', 'Stephan Günnemann']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Kohn-Sham DFT calculations are solved with an iterative self-consistent field (SCF) loop whose cost scales with the number of iterations, and that number depends on the initial guess for the density. ML models that predict an initial guess from the molecular geometry can cut iterations, but Liu et al. (2025) showed that matrix-prediction models (predicting the Fock/Hamiltonian or density matrix) trained to match ground-state targets actually slow convergence on molecules larger than those seen in training. The alternative coefficient-based models extrapolate on GGA functionals but need approximations for meta-GGA and hybrid functionals. Fixing size extrapolation matters because DFT is used heavily on large drug-like molecules.

### Method
All models share an EquiformerV2 GNN backbone with NeuralSCF-style embeddings and are trained on QM9 molecules with at most 20 atoms. Readouts predict either auxiliary-basis density coefficients c, a density matrix P, or a Fock matrix F (block-wise QHNet-style heads); matrix models use Delta-learning on top of the PySCF MINAO guess. The baseline is trained only on a surrogate ground-state loss (mixed Frobenius-L1 on the matrix error, or L2 density error for coefficients).

SAIL fine-tunes the pretrained baseline by running T SCF iterations (with DIIS) in a fully differentiable solver starting from the model's initial density and backpropagating the loss (1/T) sum_t RMS(G^(t)), the root-mean-square energy gradient at each iterate, into the network. Evaluation counts Fock builds in PySCF (def2-SVP, convergence 1e-9 Ha, max 50 cycles) relative to starting from MINAO; ERIC = total Fock builds with ML init (including any hidden Fock build needed to form the guess) / Fock builds from MINAO. The far-out-of-distribution test set is QM40 (up to 100 random molecules per heavy-atom count, H/C/N/O/F only, up to ~4x the training size).

### Claim
On QM40 with the SCAN functional (def2-SVP), SAIL fine-tuning reduces the Delta-density-matrix model's ERIC from 1.04 (ground-state-trained baseline, a slowdown vs. MINAO) to 0.67, which also beats the coefficient-based approach of Liu et al. (ERIC 0.96 baseline, 0.73 after SAIL).

### Claim Source
Table 1, page 6

### Metric
ERIC (Effective Relative Iteration Count, Fock builds relative to MINAO init; lower is better, <1 means speedup), averaged over QM40 test molecules. No error bars: single training run per configuration, no seeds or per-molecule spread reported in the table.

### Comparison
Same Delta-density-matrix model before (surrogate-loss baseline) vs. after SAIL fine-tuning; also vs. the coefficient-based model (Liu et al. 2025 extension) trained and evaluated under the same conditions.

### Falsification Criterion
After SAIL fine-tuning, the Delta-density-matrix model's mean ERIC on QM40/SCAN is not clearly below 1 (e.g. >= 0.85), or it is not lower than the ground-state-trained coefficient baseline (0.96).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x861 at 0x1CBD1E4C380>

### Image Kind
table

### Caption
Table 1: SCF acceleration of baseline and SAIL (fine-tuned) models across input representations and functionals, evaluated on QM40 (out-of-distribution). Grey rows show ablation variants. Bold: best RIC/ERIC per functional across all input representations.

### Arxiv Url
https://arxiv.org/abs/2604.21657

### Openreview Url
https://openreview.net/forum?id=Xjaap3pzlS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.21657

###  Split
train

---
