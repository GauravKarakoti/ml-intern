# NeurIPS 2026 Papers — Batch 70

## Paper 691
### Arxiv Id
2607.00267

### Title
Validating Causal Abstraction Metrics on Simulated Complex Systems

### Authors
['Maxime Méloux', 'Tiago Pimentel', 'François Portet', 'Maxime Peyrard']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Scientists and AI interpretability researchers propose high-level explanations of low-level systems (e.g. an ideal gas law for interacting particles, a symbolic program for a transformer), but there is no agreed metric for whether such an explanation is valid. Causal abstraction formalizes validity as consistency between interventions on the high-level model and the corresponding interventions on the low-level model under an abstraction map. Existing operationalizations mostly take the set of relevant low-level variables as given, and do not test whether the variables left out of the explanation are really causally inert, so they can accept explanations that silently ignore hidden causal pathways.

### Method
The paper defines the Causal Abstraction Error (CAE): sample multi-node interventions (top-down CAE↓ samples macro-interventions and grounds them to compatible micro-interventions via the inverse value map; bottom-up CAE↑ samples micro-interventions and lifts them), run both the micro-model M and the macro-model E, map M's output to the macro level, and average a dissimilarity (e.g. MSE) between the two. The faithfulness test adds the dummy variable Φ (all unmapped micro-variables) to the intervention pool with some probability; when chosen, the unmapped micro-variables are overwritten with noise (Gaussian for continuous, uniform {-1,0,1} for integers, resampling for Booleans) while nothing changes on the macro side. CAE_NF variants exclude Φ.

Six controlled experiments (Appendix C) each pair a valid and an invalid (M, E, τ) that are observationally indistinguishable. Two isolate faithfulness: (1) Hidden confounder: a Lotka-Volterra macro-model where the micro-model has an unmapped resource variable r that scales final prey by (1+γr), with γ=0 in the valid case and γ>0 in the invalid case; (2) XOR backup path: E is X→M→Y with unmapped a, b; in the valid M, y=m=x, in the invalid M, y = m ∨ (a ⊕ b). Each metric is computed 100 times on the valid and on the invalid condition, and a Mann-Whitney U test decides whether they are separated.

### Claim
On the hidden-confounder and XOR-backup-path controlled experiments, both faithfulness-aware CAE variants (CAE↓, CAE↑) separate the invalid from the valid abstraction at p<0.001 (Mann-Whitney U over 100 runs; invalid scores ≈1.0 and ≈0.17 respectively), whereas both faithfulness-free variants (CAE↓_NF, CAE↑_NF) and IIA do not reach significance (invalid scores ≈0).

### Claim Source
Figure 3, page 8 (values in Figure 7, page 21; power curves in Figure 4, page 9)

### Metric
Significance of a Mann-Whitney U test between 100 metric scores on the valid vs. 100 on the invalid abstraction (*** = p<0.001); cell color is Cohen's d. Metric scores are normalized errors (lower = more valid). No ± reported; the 100 runs are the spread.

### Comparison
CAE↓ and CAE↑ (with faithfulness test over unmapped variables) vs. CAE↓_NF and CAE↑_NF (same metric without it), plus IIA and ~30 observational/functional/information-theoretic baselines, on the same valid/invalid pairs.

### Falsification Criterion
On Experiments 1 or 2, a CAE_NF variant also separates valid from invalid at p<0.05, or a faithful CAE variant fails to reach p<0.001 over 100 runs (or gives clearly non-zero scores on the valid condition).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1305x400 at 0x1CBD1FDFE60>

### Image Kind
figure

### Caption
Figure 3: Controlled failure modes. Each cell reports whether a metric significantly separates the valid and invalid abstraction over 100 runs using a Mann–Whitney U test. CAE is the only family that detects all six targeted invalidities.

### Arxiv Url
https://arxiv.org/abs/2607.00267

### Openreview Url
https://openreview.net/forum?id=q05m7XZ9Y9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.00267

###  Split
train

---

## Paper 692
### Arxiv Id
2607.01202

### Title
World from Motion: Generative Dynamic Gaussian Reconstruction from Monocular Video

### Authors
['Liyuan Zhu', 'Shengyu Huang', 'Amrita Mazumdar', 'Tianye Li', 'Zan Gojcic', 'Gordon Wetzstein', 'Iro Armeni', 'Shalini De Mello', 'Alex Trevithick']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Monocular 4D reconstruction recovers a dynamic scene's geometry, appearance and motion from one casual video so that it can be rendered from new viewpoints and times. Optimization-based dynamic 3D Gaussian splatting (3DGS) methods such as MoSca and WorldTree recover well-observed regions accurately but fail on unobserved regions and novel-view dynamics. Video generative models can fill these gaps but are not multiview-consistent enough for precise reconstruction. Hybrid methods such as CAT4D and ViDAR give blurry or inconsistent results.

### Method
An initial dynamic 3DGS is built from the input video with an off-the-shelf method (WorldTree or MoSca). It is rendered along both the input and the target camera trajectories into per-frame 4D buffers: RGB, opacity, depth, normals and a rasterized 3D world-space scene flow (per-Gaussian displacement between consecutive frames). A Wan 2.1 14B video DiT with ReCamMaster-style input-video and camera conditioning receives these buffers through a VACE-style adapter and generates the target-trajectory video. Only the adapter blocks (initialized from Wan 2.1 VACE 14B), the camera encoder and the base DiT's self-attention layers are fine-tuned; all other weights stay frozen. It is trained with flow matching on MultiCamVideo pairs whose initial reconstructions come from Shape of Motion or WorldTree. At inference, a classifier-free-style guidance on the 4D-buffer tokens steers generation toward the reconstruction.

Distillation: J virtual cameras (J = 8 on DyCheck, per the supplement) are chosen by farthest-point sampling on the input trajectory and held fixed over time; test cameras are never used. A video is generated for each, and the dynamic 3DGS is re-initialized, with extra Gaussians backprojected from Depth Anything v3 depth of the generated views. It is then re-optimized (Gaussians and motion) with L1+SSIM+LPIPS losses on the input video and on the generated videos (down-weighted, λ_tgt = 0.5), plus depth, 3D track and ARAP terms. 'Ours (distill)' is this refined 3DGS rendered at held-out DyCheck test views under a static-camera protocol.

### Claim
On DyCheck under the static-camera protocol (covisible region), WorldTree + World from Motion (distill) reaches mPSNR 20.06 / mSSIM 0.721 / mLPIPS 0.187, versus the input WorldTree reconstruction at 19.28 / 0.714 / 0.246 and the strongest baseline ViDAR at 19.44 / 0.711 / 0.224.

### Claim Source
Table 1, page 8

### Metric
Masked PSNR (higher better), masked SSIM (higher better), masked LPIPS (lower better) on held-out DyCheck test views over the covisible mask, averaged over the benchmark scenes; no error bars or seeds reported

### Comparison
WT + Ours (distill) vs. WorldTree (its own initialization), ViDAR (generative hybrid), MoSca and Shape-of-Motion, all re-evaluated with fixed test-camera poses

### Falsification Criterion
Running the WorldTree + WfM distillation on DyCheck does not beat both WorldTree and ViDAR on covisible mPSNR and mLPIPS. Concretely, mPSNR does not exceed 19.44 or mLPIPS is not below 0.224.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x450 at 0x1CBE0020050>

### Image Kind
table

### Caption
Table 1: Quantitative results on the DyCheck dataset. We evaluate under the static-camera protocol using three regions (Full, Valid, Covisible), and additionally report results with per-frame pose optimization for comparison with prior work. All metrics are computed over the corresponding evaluation masks, except for the full (unmasked) evaluation.

### Arxiv Url
https://arxiv.org/abs/2607.01202

### Openreview Url
https://openreview.net/forum?id=bZYP6V0M6p

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.01202

###  Split
train

---

## Paper 693
### Arxiv Id
2607.01804

### Title
VLA-Corrector: Lightweight Detect-and-Correct Inference for Adaptive Action Horizon

### Authors
['Yi Pan', 'Miao Pan', 'Qi Lu', 'Jiaming Huang', 'Man Zhang', 'Siteng Huang', 'Xin Li', 'Jie Zhang', 'Yongliang Shen', 'Xuhong Zhang', 'Wenqi Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Vision-language-action (VLA) robot policies such as π0.5 generate a chunk of future actions per forward pass and execute the first H of them open-loop, which cuts the number of expensive policy calls but leaves the robot blind to new observations for H steps. Small slips or collisions during that window can compound into task failure. Shorter horizons restore reactivity but multiply policy calls, so a fixed horizon trades robustness against compute. The paper asks whether the robot can keep long chunks by default and cut them short only when execution visibly drifts.

### Method
VLA-Corrector leaves the VLA weights frozen. A ~40M-parameter residual MLP (the corrector) is trained on demonstration data to predict the change in the VLA's own visual-encoder latent k steps ahead, given the current latent and the executed action (loss: L2 plus a cosine term). At run time the Latent-space Vision Monitor (LVM) computes E_t = 1 - cos(predicted latent change, observed latent change) at every control step, keeps a 15-step window, and fires an interrupt when E_t exceeds median + 3·MAD for 5 consecutive steps (hysteresis off-threshold median + 2·MAD, 10-step cooldown). On interrupt, the remaining actions in the chunk are discarded and the policy is queried again.

That single recovery query uses Online Gradient Guidance (OGG): during flow-matching denoising, the first action of the current clean-chunk estimate is passed through the corrector, and the velocity field is nudged by η = 1 times the gradient of 1 - cos(predicted effect, ΔZ_exp - ΔZ_dev), where ΔZ_exp is the latent change expected at the last stable step and ΔZ_dev is the drift actually observed since then. Subsequent calls use ordinary inference. On RoboTwin v2.0, all 50 tasks are run in clean and randomized configurations with 50 paired-seed episodes each, comparing fixed-horizon H = 50, fixed H = 30 (chosen to match VLA-Corrector's per-step latency), and VLA-Corrector at H = 50.

### Claim
On RoboTwin v2.0 (all 50 tasks, clean + randomized, 5,000 episodes per method, same frozen π0.5), VLA-Corrector at H = 50 reaches 73.1% overall success [95% CI 71.9, 74.3], above the latency-matched fixed-horizon H = 30 baseline at 69.4% [68.1, 70.7] and the H = 50 baseline at 65.4% [64.1, 66.7], while using fewer policy calls per episode than H = 30 (6.88 vs. 9.41).

### Claim Source
Table 2, page 8

### Metric
Task success rate (%), higher is better, pooled over 50 tasks × 2 configurations × 50 episodes; brackets are 95% Wilson confidence intervals over episodes (no seed std). Policy calls per episode and ms/step are also reported.

### Comparison
VLA-Corrector (LVM truncation + OGG, H = 50) vs. fixed-horizon π0.5 at H = 50 and at H = 30 (latency-matched), same frozen backbone and paired initial conditions/seeds

### Falsification Criterion
With the same backbone and protocol, VLA-Corrector's overall success is not above the latency-matched H = 30 baseline by more than the CI half-width (~1.3 points), or its gain requires more policy calls per episode than the H = 30 baseline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1344x283 at 0x1CBE00201D0>

### Image Kind
table

### Caption
Table 2 RoboTwin v2.0 evaluation. Success rate (%, ↑), average policy calls per episode (↓), and per-step wall-clock latency (↓). The benchmark covers all 50 tasks in clean and randomized configurations, with 50 episodes per task/configuration (5,000 episodes per method); the same frozen π0.5 backbone is used throughout.

### Arxiv Url
https://arxiv.org/abs/2607.01804

### Openreview Url
https://openreview.net/forum?id=ro5UbANNbJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.01804

###  Split
train

---

## Paper 694
### Arxiv Id
2607.02512

### Title
Program-as-Weights: A Programming Paradigm for Fuzzy Functions

### Authors
['Wentao Zhang', 'Liliana Hotsko', 'Woojeong Kim', 'Pengyu Nie', 'Stuart Shieber', 'Yuntian Deng']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Many everyday programming tasks are 'fuzzy functions' that are easy to describe but hard to write as rules, such as triaging log lines, repairing malformed JSON or classifying intent. Developers increasingly call a remote LLM API on every input for these, which costs money, needs network access, and is not reproducible when providers update models. The paper asks whether a large model can instead be used once per function to compile a natural-language specification into a small artifact that a tiny local model executes offline.

### Method
A PAW program has two parts. An off-the-shelf Qwen3-4B-Instruct-2507 'pseudo compiler' rewrites the user's specification into a clean restatement plus a few input-output examples (the pseudo-program). A second, trained Qwen3-4B 'LoRA compiler' reads the spec, the pseudo-program and 64 learned prefix tokens; its prefix hidden states are mean-pooled, passed through an MLP, and mapped to mixing coefficients over shared LoRA bases (rank 64, 64 bases per module type, all attention and MLP projections), giving about 38.5M LoRA parameters per function. The frozen Qwen3-0.6B interpreter runs with this LoRA attached and the pseudo-program prepended to the input.

Only the LoRA compiler and mapper are trained, by next-token likelihood of the target output through the frozen interpreter, for 3 epochs on FuzzyBench-10M: (spec, input, output) triples generated by gpt-5.2 across 800+ task categories, split 80/10/10 by specification. The evaluation set is the 'verified' test split, keeping examples where gpt-5.2 and gpt-5-mini agree on the output. Baselines are direct prompting of Qwen3 0.6B/4B/8B/14B/32B (spec plus input, single sample), scored by exact match.

### Claim
On held-out FuzzyBench test specifications (verified split), Qwen3-0.6B executing PAW-compiled programs reaches 73.78% exact match, higher than direct prompting of Qwen3-32B (68.70%), Qwen3-14B (63.96%) and the same Qwen3-0.6B base (9.84%); on the unfiltered test split the ordering also holds (PAW 57.20% vs. Qwen3-32B 53.20%).

### Claim Source
Table 2, page 7 (unfiltered numbers: Table 22, Appendix U, page 31)

### Metric
Exact-match accuracy on the FuzzyBench verified test split, higher is better; single run, no error bars reported

### Comparison
PAW (frozen Qwen3-0.6B interpreter + compiled LoRA + pseudo-program) vs. direct prompting of Qwen3-0.6B, 4B, 8B, 14B and 32B on the same test examples

### Falsification Criterion
Re-evaluating the released PAW compiler/interpreter and prompting Qwen3-32B on the same FuzzyBench verified test split gives PAW an exact match that is not higher than Qwen3-32B's (or the gap shrinks to around 1 point or less, which the authors themselves say they would not interpret).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x619 at 0x1CBE0020230>

### Image Kind
table

### Caption
Table 2: Main results. FuzzyBench reports verified-test EM; unfiltered results appear in Appendix U. Following the WRENCH benchmark setup of ALCHEmist [Huang et al., 2024b], SMS uses F1 and the rest use Acc. Contained indicates the program is self-contained and executable without internet access. PS is per-program shipping size; for prompting baselines this is the prompt/spec size, and for PAW it is the deployed PEFT adapter (Q4_0 quantized for Qwen3 0.6B and Qwen3.5 0.8B; fp32 for GPT-2). †: numbers taken from Huang et al. [2024b], which uses 10-sample majority voting; the reimplementation row uses single-sample for fairness. *: zero F1 due to zero recall.

### Arxiv Url
https://arxiv.org/abs/2607.02512

### Openreview Url
https://openreview.net/forum?id=ppCD0mb6ty

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.02512

###  Split
train

---

## Paper 695
### Arxiv Id
2607.02680

### Title
K9-Bench: Evaluating Multimodal LLMs on Canine-Centric Videos

### Authors
['Khush Attarde', 'Yusuf Ali', 'Megha Thukral', 'Divye Bhutani', 'Thomas Ploetz', 'Zsolt Kira']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Video benchmarks for multimodal LLMs are almost entirely about humans, so it is unclear whether these models can follow animal behaviour, such as a dog's posture, ear and tail cues, and its interactions with people over long clips. This matters for pet-welfare monitoring and home robots. K9-Bench is a video question-answering benchmark built from 907 YouTube videos of domestic dogs, with 4,744 five-way multiple-choice questions in five categories (posture, action sequence, context, cause-effect, interaction), generated by Gemini-2.5-Flash from an expert-built canine behaviour ontology and filtered to remove questions that text-only LLMs can answer.

### Method
Questions and correct answers are generated by Gemini-2.5-Flash from the video (and audio) plus a canine-behaviour knowledge base; four distractors are generated from a text narration of the video. A 'deaf-blind' filter removes any question that a majority of three text-only frontier LLMs answer correctly (removing 42.58% of 8,263 QAs), and GLM-4.5-Flash rewrites questions to strip speaker identities and audio references.

Open-source models (Qwen3-VL 4B/8B/32B Instruct and Thinking, InternVL-3.5 8B/14B) receive 32 uniformly sampled frames plus the question and are asked to give a free-form answer (Thinking variants get up to 2,048 response tokens). The answer is embedded with Qwen3-Embedding-8B and compared by cosine similarity to the five options; it counts as correct only if similarity to the ground-truth option exceeds 0.5 and no wrong option has a higher similarity. The metric is accuracy over all 4,744 questions (chance is 20%).

### Claim
On K9-Bench (4,744 five-way questions, 32 frames, embedding-matched free-form answers), Qwen3-VL Thinking variants score below their Instruct counterparts: 4B 22.4% vs. 27.6%, 8B 25.3% vs. 28.8%, 32B 30.7% vs. 31.4%, and no open-source model exceeds 33.0% (InternVL-3.5-14B).

### Claim Source
Table 1, page 7

### Metric
Multiple-choice accuracy (%) over all 4,744 questions, higher is better; single run, no error bars or seeds reported

### Comparison
Qwen3-VL-{4B, 8B, 32B}-Thinking vs. Qwen3-VL-{4B, 8B, 32B}-Instruct under the same 32-frame input and the same embedding-based scorer; InternVL-3.5-8B/14B as the other open-source references

### Falsification Criterion
Re-evaluating with the released data and the paper's protocol, Qwen3-VL-8B-Thinking matches or beats Qwen3-VL-8B-Instruct (or 4B-Thinking matches or beats 4B-Instruct), or Qwen3-VL-8B-Instruct accuracy differs from 28.8% by more than a few points, or an open-source model of these sizes scores well above 33%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x580 at 0x1CBE0020320>

### Image Kind
table

### Caption
Table 1: MCQ evaluation results on K9-Bench: Closed-source models lead overall, while open-source models show varied strengths, particularly in interaction and context reasoning. * indicates models evaluated with 32 frames. † indicates models evaluated using a 1 FPS setting.

### Arxiv Url
https://arxiv.org/abs/2607.02680

### Openreview Url
https://openreview.net/forum?id=JleiohZb5K

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.02680

###  Split
train

---

## Paper 696
### Arxiv Id
2607.03528

### Title
Aligning Language Models with Selective Prediction

### Authors
['Gaoxiang Luo', 'Yifan Wu', 'Sinian Zhang', 'Aryan Deshwal', 'Ju Sun']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLMs used in high-stakes settings should be able to abstain when they are likely to be wrong. Selective prediction (SP) does this by answering only when a confidence score is above a threshold, trading coverage (fraction answered) against selective risk (error rate on the answered fraction). It is usually summarized by the area under the risk-coverage curve (AURC). Existing RL alignment either rewards only correctness (RLVR) or adds a calibration penalty (RLCR, a Brier score on verbalized confidence). Calibration does not guarantee that correct answers are ranked above wrong ones by confidence, and that ranking is what SP depends on.

### Method
RLSR is GRPO with a reward derived from AURC. Using the weighted form AURC = (1/N) Σ α_i·1{wrong_i}, with α_i = H_N − H_{N−r_i} (r_i = rank of sample i in ascending order of verbalized confidence, H = harmonic numbers), the authors 'lift' it to two-sided rewards: each rollout gets reward +α_i if correct and −α_i if wrong. Ranks are computed over an effective batch that pools all B×G rollouts (B = 48 prompts × G = 32 rollouts = 1536), and GRPO advantages are then computed within each prompt group without std normalization. A binary format reward enforces <think>, <answer>, <analysis>, <confidence> tags.

Base model Qwen2.5-7B (no SFT), LoRA rank 1 (α = 32) on all linear layers, no KL term, BNPO loss, TRL + vLLM, lr 1e-5 constant schedule with 5% warmup, 1 epoch over 20,000 HotPotQA-Modified examples (from the RLCR paper), max completion 1536 tokens, rollout temperature 0.7. RLVR (binary correctness reward) and RLCR (correctness minus Brier score) use identical hyperparameters. In-domain evaluation is HotPotQA-Modified and HotPotQA-Vanilla. Out-of-domain evaluation is SimpleQA, TriviaQA, GPQA, Math500, GSM8K and CommonsenseQA, with correctness from exact match, math-verify or a Llama-3.1-8B-Instruct judge. AURC is computed from the verbalized confidence.

### Claim
For Qwen2.5-7B trained on HotPotQA, RLSR reaches in-domain AURC 0.478 ± 0.006 versus 0.509 ± 0.012 for RLCR and 0.537 ± 0.008 for RLVR, and out-of-domain AURC 0.412 ± 0.009 versus 0.443 ± 0.009 (RLCR) and 0.453 ± 0.006 (RLVR) (5 seeds, temperature 0.3).

### Claim Source
Table 5, page 23 (Appendix D.2); greedy-decoding counterpart in Table 1, page 7

### Metric
AURC of verbalized confidence (lower is better), averaged over 2 in-domain or 6 out-of-domain datasets; mean ± std over 5 evaluation sampling seeds at T = 0.3 on a single trained checkpoint per method (training seeds not varied)

### Comparison
RLSR vs. RLCR and RLVR, all GRPO-trained from Qwen2.5-7B on HotPotQA-Modified with identical hyperparameters

### Falsification Criterion
After retraining all three methods with the stated recipe, RLSR's in-domain AURC is not lower than RLCR's by more than the seed std (e.g. the gap is under about 0.012), or RLSR's out-of-domain AURC is not lower than both baselines.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=580x272 at 0x1CBE0020500>

### Image Kind
table

### Caption
Table 5: The AURC (mean ± std) of Qwen2.5-7B trained on HotPotQA over 5 seeds at T = 0.3.

### Arxiv Url
https://arxiv.org/abs/2607.03528

### Openreview Url
https://openreview.net/forum?id=vXRPlOT3KJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.03528

###  Split
train

---

## Paper 697
### Arxiv Id
2607.04036

### Title
B-CALM: Bias-Limited Bayesian Borrowing for RCT-Anchored Treatment Effects under Covariate Mismatch

### Authors
['Amir Asiaee', 'Samhita Pal']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Randomized controlled trials (RCTs) give unbiased treatment effects for the trial population, but they are usually too small to estimate how the effect varies across patients (the conditional average treatment effect, CATE). Observational studies (OS) such as EHR cohorts are much larger, but treatment is confounded and the two sources often measure only partly overlapping covariates. The question is how to let the OS reduce uncertainty about the trial CATE without the biased OS taking over the estimate and producing overconfident intervals.

### Method
B-CALM models both sources on a shared latent state z, reached through source-specific encoders that are learned jointly in general. The RCT outcome surface is mu(z) + a*tau(z). The OS surface is mu(z) + a*tau(z) + b0(z) + a*b_delta(z), where b0 is a baseline bias and b_delta is a comparative (treatment-contrast) bias. Priors on b0 and b_delta control how much the OS can inform the trial CATE tau. A tight prior on b_delta (sigma_delta -> 0, prior mean 0) fully borrows the OS treatment contrast, while b0 still absorbs baseline bias. A diffuse prior (sigma_delta -> infinity) returns the contrast to RCT-only inference.

In the synthetic experiments the encoders are fixed identity maps, and mu, tau, b0 and b_delta are linear in a prespecified polynomial-trigonometric basis, so the Gaussian posterior and the 90% credible intervals are closed-form. sigma_delta is chosen per replicate by empirical-Bayes model averaging over {0.01, 0.05, 0.2, 0.5, 1.0, inf} with fixed asymmetric prior weights (Algorithm 2, Appendix B.3). The data come from a 3-d latent state (shifted for OS units) that generates trial covariates (W, U) and OS covariates (W, V) through noisy linear maps. The grid crosses 3 covariate-overlap regimes, 3 OS-bias regimes (none, baseline-only, comparative) and a comparative-bias strength sweep {0, 0.2, 0.5, 1.0} on the balanced DGP, with n_r in {250, 500}, n_o = 5,000, confounded OS treatment assignment and 50 replicates per cell (24 cells). Each replicate is scored on 600 fresh draws from the trial covariate distribution. Baselines fitted under the same harness are RCT-only, OS-only, pooled (b0 = b_delta = 0), a causal forest on the pooled data, and R-OSCAR/MR-OSCAR/CALM, which coincide in this harness and are reported as one OSCAR/CALM row.

### Claim
Averaged over the 24-cell synthetic factorial grid (50 replicates per cell), B-CALM's pointwise 90% credible intervals cover at 0.939, and its CATE RMSE is 0.206 vs. 0.318 for RCT-only, with a negative-transfer rate of 0.023. Pooled borrowing and the causal forest under-cover (0.581 and 0.811 coverage; negative transfer 0.292 and 0.299), and OSCAR/CALM reaches 0.890 coverage with RMSE 0.228.

### Claim Source
Table 1, page 10 (per-cell results in Appendix C, Table 3, pages 26-27)

### Metric
CATE RMSE (lower is better); empirical coverage of pointwise 90% intervals (target 0.90); mean interval width; negative-transfer rate = fraction of replicates where the method's RMSE exceeds RCT-only's on the same replicate (lower is better). Baseline intervals come from each method's own procedure: Gaussian posterior for RCT-only, OS-only and pooled, asymptotic influence-function SEs for CF, and a 200-replicate trial bootstrap for OSCAR/CALM. Table 1 gives grid averages with no error bars; Table 3 gives per-cell RMSE as mean ± across-seed std.

### Comparison
B-CALM vs. RCT-only, OS-only, pooled RCT+OS, causal forest on the pooled data, and the OSCAR/CALM calibrated-borrowing family, all fitted on the same simulated datasets

### Falsification Criterion
Re-running the factorial grid, B-CALM's average 90% coverage falls clearly below nominal (e.g. under 0.88), or its average RMSE is not clearly below RCT-only's (e.g. above 0.28), or pooled and causal-forest coverage under comparative bias does not fall well below B-CALM's (e.g. on the balanced DGP at bias strength 1.0, n_r = 500, the paper reports pooled 0.071 and CF 0.229 vs. B-CALM 0.897).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x350 at 0x1CBE0020620>

### Image Kind
table

### Caption
Table 1: Synthetic factorial study: metric averages over the full condition grid (24 cells × 50 replicates; Appendix B.2). Cov. and Width refer to pointwise 90% credible intervals evaluated on trial-distribution covariates; NT is the negative-transfer rate relative to RCT-only. R-OSCAR, MR-OSCAR, and CALM coincide in this harness and are reported as one OSCAR/CALM row. Per-cell results: Appendix C, Table 3.

### Arxiv Url
https://arxiv.org/abs/2607.04036

### Openreview Url
https://openreview.net/forum?id=43vGcbI7xt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.04036

###  Split
train

---

## Paper 698
### Arxiv Id
2607.04389

### Title
Decentralized Aggregation of LLM Predictions via Wagering Mechanisms

### Authors
['Yuhong Luo', 'David Pennock', 'Xintong Wang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
When several LLMs, each with different expertise or access to private context, answer the same question, their probabilistic predictions can be combined, but someone has to decide how much weight each model gets per question. Centralized methods (stacked generalization on hidden states, learned routers) need access to every model's internals or inputs. Decentralized methods either use fixed weights or self-reported confidence or perplexity, which break down when models are miscalibrated and can be gamed by a participant that wants more influence. This paper asks whether a wagering mechanism, where each model reports a prediction plus a wager used as its aggregation weight, can learn good per-question weights without central access.

### Method
WALLA pays each agent i the net payout pi_i = w_i (s(p_i, y) - b_{-i} - c3 w_i), where s is the Brier score (c1 = 1, c2 = 1/2), c3 = 1/2, and b_{-i} is a leave-one-out baseline: the wager-weighted average of the other agents' scores (WALLA I) or the score of the wager-weighted pool of their predictions (WALLA II). The best-response wager is then (expected score advantage / 2 c3)^+, and the aggregate prediction is the wager-weighted linear pool. Each LLM keeps its frozen prediction (from output-token logits) and trains a separate 2-layer MLP wager head (hidden sizes 512, 256, sigmoid output, Adam, batch size 100) on its own last-layer hidden state, regressing with MSE onto the hindsight-optimal wager ((s_i - b_{-i})/2c3)^+, which it can compute from its own payout alone. All agents' wager heads train simultaneously.

Scenario I (Table 2): M in {4, 8, 12} copies of Llama3-Aloe-8B answer yes/no PubMedQA questions (dataset balanced between yes and no, maybe dropped, 8:1:1 split). For each question, one randomly chosen copy receives the relevant abstract and the rest receive none. Aloe alone gets AUC 82.39 with the abstract and 60.65 without. Baselines: UniformAvg, SelfCertainty (KL-from-uniform confidence weights), PackLLM (inverse input perplexity weights), which are all decentralized and learning-free; and the centralized RouterDC, NIRTRouter, RouteLLM, and StackedGen (an MLP on concatenated hidden states).

### Claim
On PubMedQA with 12 Aloe-8B copies, one of which receives the relevant abstract, WALLA I's wager-weighted aggregate reaches AUC 82.10 ± 0.35 and ACC 86.66 ± 0.32, versus 73.65/78.97 for the best decentralized baseline (PackLLM) and 63.10/66.17 for uniform averaging, roughly matching the centralized StackedGen (82.26 ± 0.32 AUC).

### Claim Source
Table 2, page 11

### Metric
AUC and accuracy of the aggregated prediction on the test split, ×100, higher is better; ± is a 95% confidence interval over five independent runs (learning-free baselines are deterministic and have no interval)

### Comparison
WALLA I (decentralized learned wagers) vs. UniformAvg, SelfCertainty, PackLLM (decentralized, learning-free) at M = 12; secondary: vs. centralized StackedGen and RouteLLM w/ context

### Falsification Criterion
With M = 12, WALLA I's AUC falls within ~2 points of PackLLM's (i.e., at or below ~75.7), or its accuracy does not exceed PackLLM's 78.97 by more than the run-to-run CI; for the secondary parity claim, WALLA I's AUC falls more than ~2 points below StackedGen's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1325x350 at 0x1CBE0020680>

### Image Kind
table

### Caption
Table 2: Homogeneous models (Aloe) on PubMedQA with private contexts. For each question, one of M ∈ {4, 8, 12} models is randomly selected to receive a relevant abstract; the rest receive none. (Footnote: Aloe achieves AUC=82.39, ACC=87.57, ECE=7.38 with abstract and AUC=60.65, ACC=63.10, ECE=7.83 without.)

### Arxiv Url
https://arxiv.org/abs/2607.04389

### Openreview Url
https://openreview.net/forum?id=hTh1EZEUym

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.04389

###  Split
train

---

## Paper 699
### Arxiv Id
2607.04729

### Title
RustMizan: A Compilable, Contamination-Aware Benchmarking Framework for Rust Vulnerabilities

### Authors
['Tarek Elsayed', 'Shiping Yang', 'Eunsong Koh', 'Sanika Goyal', 'Vincent Huang', 'Paul Ngo', 'Nathan Young', 'Mohammad Omidvar Tehrani', 'Alvyn Kang', 'Arnell Kang', 'Zeyu Chen', 'Angelica Moreira', 'Xuan Feng', 'Angel Chang', 'Nick Sumner', 'Steve Ko']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
LLM agents are increasingly used for vulnerability analysis, but most vulnerability benchmarks use small non-compilable snippets taken from diffs, test only binary detection, and ignore that public datasets may already be in models' training data. RustMizan is a benchmark of 42 real Rust memory-safety CVEs from the RustSec advisory database, each packaged as standalone compilable programs at three levels of context (whole crate, single file plus dependencies, single function plus dependencies), with ground truth for detection, CWE class, and function- and line-level localization. Because the same vulnerability appears at each level, the multi-level design allows a controlled study of how much code context helps or hurts an agent.

### Method
The dataset has 173 compilable variants (77 crate-level, 39 file-level, 57 function-level), built manually from both the vulnerable (pre-patch) and, where available, patched (post-patch) versions; patched variants are labelled non-vulnerable. Single-file crates have no crate-level variant, and the function-level variant is skipped when the file is essentially one function. Each variant is analyzed by an agent in a Docker sandbox (rust:1.84.1) built with Inspect-AI, using a ReAct scaffold with bash access (message limit 100, 3600 s wall clock). The agent can explore, build and run the code, and must write results.json with is_vulnerable, cwe_type, vulnerable_functions and vulnerable_lines. The same prompt (Appendix F) is used for Claude Sonnet 4.6, GPT 5.4, Gemini 3.1 Pro and Qwen 3.6 Plus.

Line localization is scored as micro-averaged F1: TP, FP and FN are computed by set intersection between the predicted and ground-truth (file, line) pairs and summed over all variants at a given context level. Figure 4 reports this Line F1 separately for the crate, file and function variants of the vanilla (unmutated) dataset.

### Claim
On the vanilla RustMizan dataset, all four agents localize vulnerable lines better with function-level context than with the whole crate: Line F1 rises from 17.9 to 39.4 (Claude Sonnet 4.6), 15.6 to 24.7 (GPT 5.4), 16.6 to 41.3 (Gemini 3.1 Pro), and 10.7 to 37.2 (Qwen 3.6 Plus).

### Claim Source
Figure 4, page 7

### Metric
Line localization micro-F1 (%), higher is better; single run per model, no error bars or seeds reported; values are the bar labels printed in the figure

### Comparison
Function-level variants (57) vs. crate-level variants (77) (and file-level, 39) of the same CVEs, same agent scaffold, prompt and model

### Falsification Criterion
Re-running the agent with the released harness on the vanilla crate- and function-level variants, function-level Line F1 is not clearly higher than crate-level Line F1 (e.g. within a few points, or within the run-to-run spread of repeated runs) for most of the models tested.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x430 at 0x1CBE0020770>

### Image Kind
figure

### Caption
Figure 4: Line localization F1 across context levels (crate, file, function). Function-level context consistently helps. The crate-to-file differences vary across the models.

### Arxiv Url
https://arxiv.org/abs/2607.04729

### Openreview Url
https://openreview.net/forum?id=buiRmXBL93

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.04729

###  Split
train

---

## Paper 700
### Arxiv Id
2607.05019

### Title
Beyond Modality Fusion: Deep Ensembles for Multimodal Classification

### Authors
['Ilya Burenko', 'Dmitry Vetrov']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In multimodal classification, late-fusion networks concatenate features from modality-specific encoders and classify them jointly. When one modality is much more predictive than the other (modality imbalance), jointly trained late-fusion networks often underuse the stronger modality and can do worse than the best single-modality model. Many methods (OGM-GE, InfoReg, MMPareto, AUG, ReconBoost, LFM) modify gradients or losses to balance learning across modalities. This paper asks whether simply training unimodal networks independently and averaging their logits, with no explicit fusion, does better.

### Method
A heterogeneous deep ensemble (HeDE) trains n1 classifiers on modality 1 and n2 on modality 2, each independently and from a different initialization, and classifies by averaging their output logits (not probabilities). A homogeneous ensemble (HoDE) uses only one modality. For a fair comparison, an ensemble of N unimodal networks is matched to a late-fusion network with the same modality-specific encoders, which differs only in its head: a single linear layer on the concatenated features. The imbalance-aware baselines change training but not parameter count.

On CREMA-D (audio-visual emotion recognition), the authors build a clean split in which actors are disjoint between train and test, because the commonly used split leaks actor identity. Audio (log-magnitude STFT spectrograms, nfft 512, hop 353, at 22,050 Hz; the MMPareto baseline instead uses 128-bin Kaldi mel-filterbank features) and video (a single frame, 224x224) are each encoded by a ResNet-18 trained from scratch. Audio unimodal models: SGD, lr 0.1 with cosine schedule, wd 1e-4, batch 32, 64 epochs. Video unimodal models: wd 1e-3, batch 64, 256 epochs. Late-fusion models: video hyperparameters, 64 epochs. Baselines were run from their official code with the modifications listed in Appendix C. The HeDE in Table 1 has size 2 (one audio + one video ResNet-18), matching the two-encoder late-fusion networks in parameter count.

### Claim
On the actor-disjoint CREMA-D split, a heterogeneous deep ensemble of one audio and one video ResNet-18 (logit averaging) reaches 71.1 ± 3.1% accuracy, beating every imbalance-aware late-fusion method with the same encoders; the best of these, AUG, reaches 65.0 ± 1.6% and vanilla late fusion 56.7 ± 1.6%.

### Claim Source
Table 1, page 6

### Metric
Top-1 test accuracy (%) on the clean CREMA-D split, higher is better; ± is std across 5 runs

### Comparison
HeDE (size 2) vs. Vanilla late fusion, OGM-GE, LFM, AUG, InfoReg, MMPareto, ReconBoost (each a single two-encoder late-fusion network), plus audio-only and video-only HoDEs of size 2

### Falsification Criterion
With an actor-disjoint CREMA-D split, matched ResNet-18 encoders and 5 runs, the size-2 HeDE's mean accuracy fails to exceed the best imbalance-aware late-fusion baseline (AUG or LFM) by more than one std, or a baseline matches or beats it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=466x488 at 0x1CBE0020860>

### Image Kind
table

### Caption
Table 1: Mean accuracy and standard deviation across 5 runs on the clean CREMA-D split.

### Arxiv Url
https://arxiv.org/abs/2607.05019

### Openreview Url
https://openreview.net/forum?id=8Im8HCejDY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.05019

###  Split
train

---
