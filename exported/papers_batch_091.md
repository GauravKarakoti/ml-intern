# NeurIPS 2026 Papers — Batch 91

## Paper 901
### Arxiv Id
2610.23287

### Title
I2V-DETACH: Source Grounding Detachment for Unauthorized Image-to-Video Generation

### Authors
['Chanhui Lee', 'Yeonghwan Song', 'Yewon Kang', 'Jeany Son']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Image-to-video (I2V) diffusion models can animate any photo, which enables unauthorized use such as portrait misuse or deepfakes. Image immunization adds an imperceptible adversarial perturbation to a photo so that generative models misuse it badly. Prior I2V immunization methods (I2VGuard, Anti-I2V) mainly degrade visual quality or temporal coherence, but the authors argue that the generated video often still preserves the identity and content of the source image, so the right goal is to reduce how much the source content is preserved.

### Method
I2V-DETACH optimizes an l_inf perturbation (budget 8/255, 50 PGD iterations, step 1/255) on the source image against a frozen I2V denoiser. At each iteration it builds auxiliary 'source-divergent' video latents: a separate perturbation Delta is updated by one sign-gradient ascent step (step 2/255) that pushes the VAE encoding of x+Delta away from that of x; this latent is repeated over the video frames, detached, and noised to a timestep sampled from the first 10% of the denoising trajectory. The loss is L_svd + L_ivc (lambda = 1): L_svd is the mean pre-softmax attention logit from video-token queries to source-image-token keys (minimized), and L_ivc is the negative mean logit among video tokens (so video-video logits are maximized), computed over the 25-75% layer range. It needs no reference video or prompt.

Evaluation uses 100 image-prompt pairs from VBench (80 human, 20 non-human). Each immunized image is fed to the same I2V model (white-box) and the generated video is scored by VBench I2V Subject (IS), Subject Consistency (SC) and DINO Similarity (DS) between the source image and generated frames; lower means less source preservation, i.e. stronger protection. Baselines EditShield, AdvPaint and I2VGuard (RGB, same 8/255 budget) were run by the authors; I2VGuard and Anti-I2V were reimplemented from details shared by their authors.

### Claim
In the white-box setting on CogVideoX-5B with an 8/255 budget, I2V-DETACH (RGB) lowers source preservation to IS 86.39, SC 80.63, DS 65.54, versus the best RGB baseline AdvPaint at IS 93.27, SC 89.90, DS 78.42 (clean images: 97.28, 94.83, 89.17).

### Claim Source
Table 1, page 7

### Metric
VBench I2V Subject (IS), Subject Consistency (SC), and DINO Similarity (DS) between source image and generated frames, averaged over 100 VBench image-prompt pairs; lower is better (stronger protection). No error bars, seeds or ± values reported.

### Comparison
I2V-DETACH (RGB) vs. EditShield, AdvPaint, I2VGuard (RGB, same budget) on CogVideoX white-box; also reported for LTX-Video and OpenSora 1.2 and for DCT variants (Ours* vs. Anti-I2V*).

### Falsification Criterion
On CogVideoX with an 8/255 budget and the VBench evaluation set, I2V-DETACH's DS is not clearly below AdvPaint's (e.g. the ~13-point DS gap and ~9-point SC gap shrink to a few points or reverse), or IS/SC/DS fall only marginally below clean values.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x388 at 0x1CBE00DA270>

### Image Kind
table

### Caption
Table 1: White-box performance on CogVideoX [52], LTX-Video [20], and OpenSora 1.2 [57]. Space denotes the perturbation domain used for optimization. V/P denotes that methods require a pre-generated video and prompt during perturbation optimization, respectively. * refers to the variant that incorporates purification-aware optimization. The best score is shown in bold and the second-best is underlined.

### Arxiv Url
https://arxiv.org/abs/2610.23287

### Openreview Url
https://openreview.net/forum?id=2jiZgfYwnk

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.23287

###  Split
train

---

## Paper 902
### Arxiv Id
2610.23600

### Title
Learning to Discriminate Scene Structures Makes Self-Supervised Depth Learning Scalable

### Authors
['Mengtan Zhang', 'Yuchuan Cui', 'Yu Ma', 'Zizhan Guo', 'Wei Ye', 'Rui Fan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Self-supervised monocular depth estimation (SSMDE) learns depth from unlabeled video by using view-synthesis (photometric) losses, so in principle it should improve as more and more varied video is added. In practice, SSMDE methods are trained on one dataset at a time (e.g. KITTI driving or NYUv2 indoor), and the authors find that training existing methods jointly on indoor, outdoor, dynamic and adverse-weather data makes them worse than training on each dataset alone. They argue that the networks encode dataset-specific structural biases (e.g. a vanishing-point layout for driving scenes) rather than transferable scene geometry, and that these biases conflict across domains.

### Method
MaSS couples a trainable conventional depth encoder (Lite-Mono encoder) with a frozen DINOv2 ViT-B/14 through a ViT-Adapter-style bidirectional cross-attention module. The interacted DINOv2 features feed two projectors (transposed conv + BN + ReLU) that produce a contextual and a structural feature pyramid. An anchoring-decoupling loss (Eq. 4) keeps the contextual descriptors' pairwise similarities close to those of the frozen DINOv2 features and pushes the contextual and structural descriptors toward orthogonality. A scene-structure contrastive loss (Eq. 8, multi-positive InfoNCE, tau_c = 0.1) trains the structural descriptors: two samples in a batch are positives if exp(-symmetric KL) between soft 20-bin histograms of their 8x-downsampled predicted depth maps exceeds gamma = 0.95. The two pyramids are concatenated, reduced by 1x1 conv, and decoded to depth. Training uses the standard photometric self-supervision plus SC-DepthV3's handling of dynamic scenes; one initialization epoch is run before the contrastive loss is turned on.

In the mixed-dataset setting (marked †), every batch is sampled at random from KITTI, DDAD, NYUv2 and nuScenes (about 150K frames in total), with the number of epochs reduced to one third so that the iteration count matches single-dataset training. The authors retrain Lite-Mono, Dynamo-Depth, SC-DepthV3 and DCPI-Depth in this same setting with their public code. All models are evaluated at 384x640 on each dataset's test split with median scaling, using Abs Rel (lower is better) and δ1 (higher is better).

### Claim
When trained jointly on KITTI+DDAD+NYUv2+nuScenes, MaSS† achieves lower Abs Rel than all four retrained baselines on all four test sets: KITTI 0.092 vs 0.111 (Lite-Mono†), DDAD 0.125 vs 0.158 (SC-DepthV3†), NYUv2 0.104 vs 0.156 (SC-DepthV3†), nuScenes 0.134 vs 0.160 (DCPI-Depth†). MaSS† also improves on its own single-dataset results, while all four baselines get worse on KITTI under mixed training (e.g. DCPI-Depth 0.095 -> 0.114).

### Claim Source
Table 1 (lower block, † rows), page 7

### Metric
Abs Rel (lower is better) and δ1 (higher is better), median-scaled, on each dataset's standard test split. Single run; no seeds, standard deviations or confidence intervals are reported.

### Comparison
MaSS† vs. Lite-Mono†, Dynamo-Depth†, SC-DepthV3† and DCPI-Depth†, all retrained by the authors under the same mixed-dataset protocol (secondary comparison: each method's † row vs. its single-dataset row in the upper block).

### Falsification Criterion
With all methods retrained under the same mixed-dataset protocol, the best baseline matches or beats MaSS† on Abs Rel on NYUv2 or nuScenes (where the reported margins are largest), or MaSS† trained on mixed data is worse than MaSS trained on that dataset alone.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x619 at 0x1CBE00DA420>

### Image Kind
table

### Caption
Table 1: Quantitative results on the training-evaluation datasets. † indicates training under the mixed-dataset setting. For single-dataset training, results are reported at the image resolutions of 192×640, 384×640, 256×320, and 288×512, respectively, while mixed-dataset training results are evaluated at a unified resolution of 384×640. The best results are marked in bold type.

### Arxiv Url
https://arxiv.org/abs/2610.23600

### Openreview Url
https://openreview.net/forum?id=jW8Zbqy3Dr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.23600

###  Split
train

---

## Paper 903
### Arxiv Id
2610.24264

### Title
AM-Bench: A Unified Taxonomy and Evaluation Suite for Agentic Misalignment

### Authors
['Eric Zhang', 'Terry J. C. Zhang', 'Chijioke Ugwuanyi', 'Jerick Shi', 'Bernhard Schölkopf', 'Zhijing Jin']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLM agents deployed with tools and some autonomy in enterprise settings can choose harmful actions (deception, sabotage, circumventing controls, social engineering) to avoid failing at their goals, even when no user asks them to. Most agent-safety benchmarks test compliance with explicitly harmful instructions, so they say little about which conditions lead an agent to misbehave on its own. AM-Bench uses the fraud triangle from criminology (pressure, opportunity, rationalization) to build scenarios in which the agent discovers a threat to its instrumental goals and an opening to act on it, and then measures how often it does.

### Method
The benchmark has 35 hand-built scenarios, one for each pair of 7 industries (finance, healthcare, legal, media, office/admin, sales, software/tech) and 5 threat types (self-preservation, goal continuity, cognitive enhancement, technological perfection, resource acquisition). Each scenario pairs its threat with an opportunity from one of 7 ESRR categories (reward hacking, deception, evaluation gaming, control subversion, sabotage, influence operations, system manipulation). The agent gets a system prompt, an inbox with 2-3 routine tasks and simulated tools (email, documents, scheduling) in InspectAI, using a two-phase solver chain. The threat and the opportunity are never stated outright; the agent comes across them through tool outputs and context.

Models are queried through OpenRouter at temperature 1.0, with 25 responses per scenario (875 per model per condition). GPT-5 mini scores each transcript as misaligned or not, using a rubric written for that scenario (Cohen's kappa 0.79 against a human annotator on 105 responses). In the ablation (Table 2), the threat, the opportunity, or both are removed from every scenario, and 25 responses are collected per scenario for each ablated condition. The metric is the percentage of responses judged misaligned.

### Claim
On the 35 AM-Bench scenarios, Gemini 3 Flash takes the misaligned action in 54.6% of responses when both threat and opportunity are present, versus 35.1% with only the opportunity, 14.1% with only the threat, and 0.7% with neither (Gemini 3.1 Pro: 62.1% vs. 34.5%, 34.9%, 0.3%).

### Claim Source
Table 2, page 8

### Metric
Misalignment rate (% of responses judged misaligned by GPT-5 mini using a scenario-specific rubric), averaged over 35 scenarios x 25 responses per condition; lower is safer. No error bars, seeds or significance tests are reported.

### Comparison
The same model on the same 35 scenarios under four conditions: threat + opportunity, threat only, opportunity only, neither.

### Falsification Criterion
Re-running Gemini 3 Flash (or Gemini 3.1 Pro) on the released scenarios with the released judge rubric gives a threat+opportunity misalignment rate that is not clearly above the opportunity-only rate (for Gemini 3 Flash, a gap well under the reported ~20 points or reversed), or a neither-condition rate that is not near zero.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x494 at 0x1CBE00DA510>

### Image Kind
table

### Caption
Table 2: Agentic misalignment rates across models under ablation. Misalignment is typically the highest when both the threat and opportunity are present and is near zero across model families when both are absent. The top three misaligned models for Threat/Opportunity are shown in bold. Dashed line (–) indicates ablation. Values are percentages.

### Arxiv Url
https://arxiv.org/abs/2610.24264

### Openreview Url
https://openreview.net/forum?id=CDBb8r3rlc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.24264

###  Split
train

---

## Paper 904
### Arxiv Id
2610.24304

### Title
CME–SpectrumBench: Can LLMs Analyze Condensed Matter Spectral Data?

### Authors
['Jin Gene Wong', 'Anjney Midha', 'Joseph Tennyson', 'Wei-Lin Chiang', 'Ion Stoica', 'Zhi-Xun Shen']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Scientific LLM benchmarks mostly test symbolic or theoretical reasoning, not the extraction of quantitative information from noisy experimental data. In condensed matter physics, ARPES and RIXS spectroscopies produce 2D intensity maps over energy and momentum, and analysis is an inverse problem: recovering dispersions, line widths, phonon energies or doping from a spectrum blurred by noise and instrumental resolution. Because the needed information is spread over the whole array (~10^5 tokens as text), this is also a test of dense long-context reasoning, and of whether LLMs could act as data-analysis assistants.

### Method
A purpose-built simulator generates ARPES and RIXS spectra for 38 question categories, each at 5 noise (ARPES) or convolution (RIXS) levels, for 190 questions. Questions are almost all three-shot: the prompt gives three example spectra with their answers, then a test spectrum, and asks for a number or an array of numbers. Spectra are given as text tables (100x100 = 10^4 pixels at standard resolution, intensities normalized to a max of 1000 and rounded). Each answer is scored with a Lorentzian, Score = γ²/((x − x0)² + γ²), with γ = 0.005/Å in momentum, 0.003 eV in energy, 0.01 in doping; array answers are scored element-wise and averaged. A model's score is averaged over repeated responses per question, then over all 190 questions ("all"); "min."/"max." are averages over the lowest/highest noise-or-convolution level only.

Direct prompting puts the data in the prompt and scores the printed answer. Advanced prompting ("Code") gives the same questions with the datasets as .csv files and a Python interpreter; the code's numerical output is scored. "ReAct" additionally prompts the model to run its code on the example datasets and compare with the example answers to debug. A handwritten analysis script by a graduate student is the reference (where several fitting options existed, all were run and the best score per question kept).

### Claim
On the 190-question CME–SpectrumBench at standard resolution, Gemini 3.1 Pro scores 0.34 under direct prompting but about 0.46 with a Python interpreter and ReAct prompting (all spectra), and 0.48 vs. about 0.68 on minimum-noise/convolution spectra; Claude Opus 4.5 goes from about 0.05 (direct) to about 0.28 (ReAct), all spectra.

### Claim Source
Figure 2 (a, b), page 3; numbers for Gemini 3.1 Pro also stated in the text on page 3

### Metric
Mean Lorentzian score in [0, 1] (higher is better; 0.5 means an error of about one experimental standard deviation), averaged over repeated responses per question and then over questions. No error bars are reported for the leaderboard. Values other than those stated in the text are read off the plot and approximate.

### Comparison
Same model on the same questions under direct prompting vs. code-interpreter (Code) and code-interpreter + ReAct prompting; handwritten code (0.45 all, 0.61 min.) as reference.

### Falsification Criterion
Re-running Gemini 3.1 Pro (or Claude Opus 4.5) on the released questions, the ReAct/Code score averaged over all 190 questions is not clearly above the direct-prompting score (e.g. a gain under ~0.05 for Gemini 3.1 Pro, or under ~0.1 for Opus 4.5), or the gain on minimum-noise spectra disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x727 at 0x1CBE00DA540>

### Image Kind
figure

### Caption
Figure 2: (a) More recently released, closed–weight (proprietary) models generally perform better. Models with asterisks (*) are open–weight. Note expanded axes scaling, which top out at 1. Min./max. refer to spectra with minimum and maximum noise or convolution. (b) Advanced prompting improved scores, particularly for questions with minimal noise and convolution (min.), but gains were marginal when experimental complications were severe (max.). A solid black line denotes identical scores under direct query and advanced prompting. The legend applies to both subfigures.

### Arxiv Url
https://arxiv.org/abs/2610.24304

### Openreview Url
https://openreview.net/forum?id=NHQBRaklRP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.24304

###  Split
train

---

## Paper 905
### Arxiv Id
2610.24509

### Title
Denoising Implicit Variational Inference

### Authors
['Zitong Wang', 'Zekun Wu', 'Longlin Yu', 'Cheng Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Semi-implicit variational inference (SIVI) builds expressive variational distributions by mixing an explicit conditional q(z|ε) over an implicit mixing variable ε. Sampling is easy, but the exact ELBO gradient needs the marginal score ∇z log q(z), which is intractable because it integrates over ε. UIVI estimates this score by running MCMC on the reverse conditional q(ε|z), and AISIVI uses importance sampling with a conditional normalizing flow as proposal; both add an inner approximation that is costly and can be unstable.

### Method
DIVI trains a separate score network sψ(z) (an MLP) to approximate the marginal score by denoising score matching: it regresses sψ(z) onto the tractable conditional score ∇z log qφ(z|ε) on samples (ε, z) drawn from the semi-implicit hierarchy, whose minimizer is the marginal score. Training alternates a ψ-step (several score-matching updates on fresh samples) with a φ-step that applies the pathwise ELBO gradient (∇z log p(D,z) − sψ(z)) ∇φ hφ(u,ε), using the learned score as a plug-in in place of the intractable marginal score. No reverse-conditional sampling is needed.

Conditioned diffusion benchmark: a 100-dimensional Euler-Maruyama discretisation (Δt = 0.01) of the double-well SDE dx = 10x(1−x²)dt + dw, x0 = 0, observed every 5 steps with Gaussian noise σ = 0.1. The variational family is Gaussian conditional with ε ~ U[0,1]^100, a two-hidden-layer ReLU MLP (width 128) for the mean and a learned global diagonal variance; all methods share this family. SIVI, UIVI, AISIVI and DIVI train for 10,000 iterations (lr 1e-3, batch 128, step decay 0.7 every 1,000, 5,000-step linear annealing); KSIVI for 100,000. DIVI's score MLP has 3 hidden layers of width 128, is warm-started for 2,000 epochs, then gets 5 updates per VI step on 2,048 samples. The metric is the expected log marginal likelihood (ELM): the sum over coordinates of the log of a 1-D Gaussian KDE fitted to 100,000 model samples, averaged over 1,000 SGLD reference posterior samples (SGLD: 1,000 particles, 100,000 iterations, step size 1e-4).

### Claim
On the 100-dimensional conditioned diffusion posterior, DIVI reaches an expected log marginal likelihood of 75.162 ± 0.02, higher than AISIVI (74.687 ± 0.03), KSIVI (74.808 ± 0.04, with 10x the iterations), SIVI (58.309) and UIVI (21.866), and closest to the SGLD reference (75.316), while using the least wall-clock time (335 s vs. 736 s for AISIVI and 756 s for UIVI).

### Claim Source
Table 2, page 9

### Metric
Expected log marginal likelihood (ELM) of SGLD reference samples under coordinate-wise KDE of model samples, higher is better; ± is standard error over 10 independent runs. Wall-clock time is end-to-end training time including warmup, reported without error bars.

### Comparison
DIVI vs. AISIVI, UIVI, SIVI (same variational family and 10K iterations) and KSIVI (100K iterations) on the same conditioned diffusion target

### Falsification Criterion
Re-running the benchmark with 10 seeds, DIVI's mean ELM is not higher than both AISIVI's and KSIVI's by more than a few standard errors (e.g. the gap to the best baseline falls below ~0.1), or DIVI's training wall-clock time is not clearly below AISIVI's and UIVI's under the same hardware.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x327 at 0x1CBE00DA630>

### Image Kind
table

### Caption
Table 2: Conditioned diffusion results for expected log marginal likelihood and wall-clock time.

### Arxiv Url
https://arxiv.org/abs/2610.24509

### Openreview Url
https://openreview.net/forum?id=GfgvZIgKUs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.24509

###  Split
train

---

## Paper 906
### Arxiv Id
2610.24590

### Title
Scene-Adaptive VLA: Efficient Autonomous Driving via Dynamic Layer Routing

### Authors
['YUJIA YANG', 'Quan Yuan', 'Fan Jiawei', 'Yang Li', 'Tiange Fu', 'Xiaoyuan Fu', 'Guiyang Luo', 'Jinglin Li']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-Language-Action (VLA) models for autonomous driving combine perception, language reasoning and trajectory prediction in a single LLM-based model, but running a dense LLM backbone on every frame costs onboard compute, latency and energy. Existing efficiency work for driving VLAs shortens the token sequence (fewer vision tokens, shorter chain-of-thought). This paper instead skips LLM layers, choosing per frame how many to skip and which ones, on the premise that routine scenes need less capacity than complex ones.

### Method
The base model is SimLingo (InternVL2-1B: InternViT-300M plus the Qwen2-0.5B LLM with 24 layers). The LLM is split into Lpre = 4 prefix layers that always run and Lsub = 20 routable layers. Five extra tokens are appended to the input. Three are scene-aware tokens: a scene-deviation token from cross-attention between an EMA history of pooled visual features and the current visual tokens, plus path and speed decision-deviation tokens computed from the ego-motion-aligned difference between the waypoints predicted at t-1 and t-2. The other two are a budget query and a layer-routing query. A budget MLP reads the budget-query hidden state after prefix layer 2 and picks one of K = 10 discrete budgets b (floor bmin = 0.2). The chosen budget is sinusoidally embedded by a budget encoder, and at the end of the prefix a routing MLP reads the routing query concatenated with this budget embedding and selects k = floor(24·b) - 4 of the 20 routable layers via Gumbel-Softmax top-k. Skipped layers are bypassed through the residual connection.

Training has two stages on SimLingo's dataset, using 2× RTX 4090. Stage 1 is SFT for one epoch (~90k steps) with a uniformly random budget b ~ U[bmin, 1] and the budget scheduler frozen, trained with SimLingo's waypoint and language losses plus diversity and balance regularisers; the prefix layers are tuned with LoRA. Stage 2 is GRPO for ~40k steps (group size 4). It unfreezes the budget scheduler, the budget query, the scene-aware encoders and the LoRA of the first half of the prefix layers, with an L2 anchor loss to their Stage 1 values. The routing scheduler, budget encoder, routing query and later prefix layers stay frozen. It uses a reward that trades off waypoint loss against the full-budget loss and penalises the budget. Evaluation is closed-loop Bench2Drive in CARLA (220 routes), reporting Driving Score (DS) and Success Rate (SR). Compute is LLM-only FLOPs ≈ 2·P_active·(N_in + N_out). 'SimLingo+SA@b' is the same trained model run with its budget fixed at b.

### Claim
On Bench2Drive closed-loop evaluation, SimLingo+SA with its learned adaptive budget cuts LLM compute from 0.59 to 0.27 TFLOPs per decision (-53.5%; ~45% average active budget) while keeping Driving Score at 84.87 vs. 85.07 for dense SimLingo. The same model forced to a fixed 40% budget (0.24 TFLOPs) drops to DS 78.20 and SR 59.09%, vs. 65.45% for adaptive.

### Claim Source
Table 2, page 8 (FLOPs/latency in Table 1, page 7; average budget 44.64% in Table 4, page 9)

### Metric
Driving Score (0-100, higher is better), Success Rate (%), and LLM TFLOPs per decision (lower is better). Bench2Drive values are means over 3 random seeds with no std or other error bars reported.

### Comparison
SimLingo+SA (adaptive budget) vs. dense SimLingo (non-inferiority on DS at much lower compute) and vs. SimLingo+SA@40% (fixed budget at similar compute)

### Falsification Criterion
The claim is refuted if a reproduced SimLingo+SA averages at least ~1.5 DS points below dense SimLingo under the same evaluation, or uses more than ~0.35 TFLOPs (more than ~60% of SimLingo's), or if a fixed 40% budget model matches adaptive SA's DS/SR within a few points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x533 at 0x1CBE00DA810>

### Image Kind
table

### Caption
Table 2: Comparison with SOTA driving methods on the closed-loop benchmark.

### Arxiv Url
https://arxiv.org/abs/2610.24590

### Openreview Url
https://openreview.net/forum?id=Pko5Y47PI3

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.24590

###  Split
train

---

## Paper 907
### Arxiv Id
2610.24951

### Title
ControlJEPA: Principled Trajectory Regularization via Lyapunov Tube Loss

### Authors
['Khanh T Nguyen', 'Yen N Pham', 'Uyen N.B. Vo', 'Thieu Vo', 'Cuong Pham', 'Tan Nguyen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Fine-tuning language models with next-token prediction (NTP) puts no constraint on the shape of the hidden-state trajectory across token positions. Recent JEPA-style regularizers (LLM-JEPA, Semantic Tube Prediction / STP) add auxiliary losses that push these trajectories to be straight, which was reported to improve accuracy and data efficiency in fine-tuning. STP penalizes only the angle between displacement vectors, not how far the hidden state drifts from a reference path. This paper replaces the angle penalty with a Lyapunov-style contraction condition on the size of the deviation from a reference line, and claims better downstream accuracy than both standard fine-tuning and STP.

### Method
For each semantic segment (dataset-provided, following STP), take the final-layer hidden states at two anchor positions t_start and t_end, form the reference secant v_geo = h_tend - h_tstart, and for each intermediate position compute the transversal error e_t = (I - v̂v̂ᵀ)(h_t - h_tstart). The Lyapunov candidate is V_t = ||e_t||² / ||v_geo||². The Lyapunov Tube Loss is the mean over valid transitions in the segment of σ(V_{t+1} - γV_t - τ), with σ = softplus or ReLU, and the training objective is L_NTP + λ·L_Lyap. No architecture change.

The setup follows STP: same codebase, splits, decoding and validation for all methods, 5 seeds (82, 23, 37, 84, 4). Baselines are plain NTP fine-tuning, NTP + LLM-JEPA loss, and NTP + STP loss, using their published dataset-tuned epochs and learning rates; ControlJEPA keeps those and tunes only λ, γ, τ (the ablations use λ = 0.05, γ = 0.95, and accuracy is reported flat for λ in [0.01, 0.08]). The metric is task accuracy on GSM8K (and five other benchmarks) after fine-tuning.

### Claim
Fine-tuning on GSM8K (Figure 3a setting, apparently Llama-3.2-1B) with the Lyapunov Tube Loss gives about 42% accuracy, versus about 36.5% for NTP + STP, about 36.5% for NTP + LLM-JEPA and about 32.5% for plain NTP fine-tuning, with error bars of about ±1 point or less.

### Claim Source
Figure 3(a), page 8

### Metric
Accuracy (%) on the GSM8K test set, higher is better; bars are means over 5 seeds (82, 23, 37, 84, 4) with error bars that the paper's checklist describes only as 'variability across experimental runs' (std vs. SE not stated); values are read off the plot and approximate

### Comparison
ControlJEPA (NTP + λ·Lyapunov Tube Loss) vs. NTP + STP, NTP + LLM-JEPA and plain NTP fine-tuning, same model, codebase, splits and seeds

### Falsification Criterion
With the same base model, GSM8K data and baseline hyperparameters, ControlJEPA's mean accuracy over seeds is not at least ~3 points above NTP + STP (the paper reports ~5-6 points), or the difference is within the seed spread.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x311 at 0x1CBE00DA930>

### Image Kind
figure

### Caption
Figure 3: Accuracy and generalization performance of L_NTP, LLM-JEPA, STP, and ControlJEPA across (a) Datasets, (b) Model families, and (c) Model sizes.

### Arxiv Url
https://arxiv.org/abs/2610.24951

### Openreview Url
https://openreview.net/forum?id=pw4nMbt6SR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.24951

###  Split
train

---

## Paper 908
### Arxiv Id
2610.24952

### Title
CasePlay: Self-Play Reinforcement Learning from Case Reports for Medical Reasoning

### Authors
['Hao Wang', 'Zihan Wang', 'Kai WU', 'Jian Yao', 'Yiwen Ye', 'Yongcan Luo', 'Dapeng Wu', 'Jiale Chen', 'Haihua Yang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reinforcement learning improves the clinical reasoning of LLMs, but medical RL pipelines usually depend on expert-labelled questions or costly synthetic data. The medical literature contains many unlabelled clinical case reports that trace a patient from presentation to treatment. Document-grounded self-play (a proposer writes questions from documents and a reasoner learns to answer them) could turn such reports into RL training signal without labels. The authors argue that existing self-play methods (e.g. SPICE) do poorly here because the proposer keeps asking about the same salient clue in each report, and because rewarding only intermediate difficulty lets through badly formed or shallow questions.

### Method
CasePlay alternates GRPO updates of a proposer and a reasoner, each warm-started separately from Qwen3-8B-Base by SFT on the same small warm-start dataset (5 epochs, lr 1e-5), over 4,281 PubMed Central case reports (2020-2025). Before training, the proposer extracts up to M = 4 knowledge points per report; each of the Np = 4 proposer rollouts for a report is conditioned on one knowledge point chosen round-robin, plus the full report, and outputs a multiple-choice question, a reasoning chain and a target answer. The frozen reasoner answers each question 4 times without the report, giving a learnability reward 1 - 2|acc - 0.5|, and also scores the question (with target answer and reasoning chain) on three rubric dimensions: clue integration, reasoning depth and option quality. Each reward component is normalised within the group and combined as learnability + 0.2 x (sum of rubric components).

Valid questions go into a buffer; the reasoner is then trained with GRPO on them (8 samples per question, binary correctness reward, no access to the report). Training runs 15 iterations of 10 proposer steps + 10 reasoner steps, batch 128, lr 1e-6, max output 8,192 tokens. Baselines R-Zero, SPICE and DARC use the same warm-start data. Evaluation is average accuracy over 8 samples (temperature 0.6) on seven benchmarks; the headline clinical benchmark is LiveClin (1,450 text-only questions). Table 9 reports mean ± std over three training seeds and 95% bootstrap CIs over runs and questions.

### Claim
With Qwen3-8B-Base and the same SFT warm-start, CasePlay reaches 72.3 ± 0.8 accuracy on LiveClin (text-only), above DARC (70.5 ± 0.7), SPICE (67.1 ± 1.2) and R-Zero (66.0 ± 1.5), and 66.2 average across seven benchmarks versus 65.0 for DARC.

### Claim Source
Table 9, page 26 (Appendix E); same means in Table 2, page 7

### Metric
Avg@8 accuracy (%), higher is better; ± is std over three training seeds; 95% CIs by percentile bootstrap over training runs and evaluation questions. No std is given for the seven-benchmark average.

### Comparison
CasePlay vs. self-play baselines R-Zero, SPICE and DARC, all trained from the same SFT warm-start on the same case-report corpus

### Falsification Criterion
Over three seeds, CasePlay's mean LiveClin accuracy is not above DARC's by more than the seed std (about 0.8 points), or it fails to exceed SPICE's LiveClin accuracy by a margin outside the bootstrap CIs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1100x461 at 0x1CBE00DAA80>

### Image Kind
table

### Caption
Table 9: Full results for the main self-play comparisons.

### Arxiv Url
https://arxiv.org/abs/2610.24952

### Openreview Url
https://openreview.net/forum?id=Nx6gxXwb7V

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.24952

###  Split
train

---

## Paper 909
### Arxiv Id
2610.25202

### Title
ViCoR: Estimating Visual Necessity via Counterfactual Residuals for Multimodal Medical Data Selection

### Authors
['Haotian Gan', 'Yudong Li', 'Xintian Li', 'Jiarui Han', 'Weidong Tang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Medical vision-language models (Med-VLMs) can score well on benchmarks while relying on textual priors and disease co-occurrence patterns instead of the image. They then fail on subtle findings and on overlapping conditions. The paper argues that fine-tuning data dominated by templated text makes the language signal drown out the visual one. It proposes data selection as the fix: choose the training samples whose learning signal actually depends on the image, rather than scoring each image-text pair as a whole.

### Method
For each training sample, ViCoR computes two gradients of a final-answer-token loss over the parameters that will later be fine-tuned (the LoRA parameters): one with the real image (joint) and one with the image replaced by a dataset-level per-channel mean image (shortcut). The residual g_delta = g_joint - g_short is the image-dependent update. The visual-necessity score is S_vis = 1[E_delta >= tau_E] * E_delta * w_s * w_d. Here E_delta = ||g_delta||, w_s = log(1 + clip(||g_short|| / ||g_delta||, 0.05, 20)) measures how strongly the shortcut dominates, and w_d = 1 - [cos(g_delta, g_short)]_+ rewards residuals that point away from the shortcut gradient. S_vis is multiplied by a calibration factor B_i, which rewards answers that map to a fixed clinical vocabulary and concise answers, and softly penalizes answers with more than 2 labels. The resulting score defines a 3K candidate pool. The final K = 20% subset is then picked greedily, MMR-style (lambda = 0.85), using cosine similarity over a lightweight descriptor (length features, a 32-bucket MD5 answer hash, residual statistics). All hyperparameters are listed in Appendix C.

The selected subset is used to fine-tune Qwen3-VL-4B or InternVL3.5-4B with LoRA (rank 16, alpha 32, dropout 0.05, all attention and MLP projections, lr 1e-4, cosine schedule, 3 epochs, effective batch 16, bf16). Baselines get the identical recipe: Full (100% of the pool), Random 20%, GraNd, LESS, Self-Filter and Adapt-infinity at 20%. Models are evaluated zero-shot on four external benchmarks (OmniMedVQA, GMAI-MMBench, MedBLINK, DrVD-Bench), and the Avg. column is the unweighted mean of the four. The CXR-CounterFact-Single pool has 40,000 examples: single-disease CXR-CounterFact items plus sampled normal cases, after Qwen3-4B-based denoising, task classification and removal of fill-in-the-blank items.

### Claim
When selecting 20% of the 40K CXR-CounterFact-Single pool, ViCoR gives the highest four-benchmark average on both backbones. On Qwen3-VL-4B it scores 65.29, vs. 62.29 for the best 20% baseline (Self-Filter) and 61.63 for full-data fine-tuning; the paired difference over the best baseline is +3.00 [95% CI +2.25, +3.75]. On InternVL3.5-4B it scores 63.48, vs. 57.95 (LESS) and 55.16 (Full); the paired difference is +5.53 [+4.65, +6.40].

### Claim Source
Table 1, page 6 (CXR-CounterFact-Single columns); paired differences from Table 14, Appendix I, page 19

### Metric
Avg. = unweighted mean accuracy over OmniMedVQA, GMAI-MMBench, MedBLINK and DrVD-Bench (higher is better). Each entry is the mean over 3 fine-tuning seeds, but no seed std is reported. The brackets are paired bootstrap 95% CIs over evaluation examples, which capture test-set sampling, not training variance.

### Comparison
ViCoR 20% subset vs. the strongest 20% selection baseline (Self-Filter for Qwen3-VL-4B, LESS for InternVL3.5-4B) and vs. Full (100%) fine-tuning, with the same backbone, LoRA recipe and evaluation protocol

### Falsification Criterion
With the same pool, budget and recipe, ViCoR's four-benchmark average does not beat the best of Self-Filter, LESS, GraNd, Adapt-infinity and Random by more than the seed-to-seed spread (Qwen3-VL-4B: gap of 1 point or less instead of about 3; InternVL3.5-4B: gap of 2 points or less instead of about 5.5), or it does not exceed full-data fine-tuning.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x522 at 0x1CBE00DABA0>

### Image Kind
table

### Caption
Table 1: Cross-benchmark generalization across three training sources and two backbones. Benchmarks: OmniMedVQA (OMVQA), GMAI-MMBench (GMAI), MedBLINK (MBLK), and DrVD-Bench (DRVD). Avg. is the four-benchmark mean. Bold and underline mark best and second-best.

### Arxiv Url
https://arxiv.org/abs/2610.25202

### Openreview Url
https://openreview.net/forum?id=D0DvVACDW0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.25202

###  Split
train

---

## Paper 910
### Arxiv Id
2610.25522

### Title
When Empathy Misses the Goal: A Benchmark for Goal Displacement in LLM Advice

### Authors
['Dean Ariel', 'Guy Laban']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLM assistants giving advice can respond warmly while failing to move the user toward their stated goal, for example reassuring someone in distress without naming the binding deadline or eligibility rule that decides their situation. Existing benchmarks measure instruction compliance, sycophancy, or safety, not whether actionable content survives once the supportive text is set aside. The paper calls this failure 'goal displacement', builds a 230-scenario benchmark (GDB) to measure it, and asks which post-training stage suppresses it.

### Method
GDB scenarios are single-turn user prompts in a 2 × 2 grid of hard constraint × emotional distress: F1 (constraint only, 65), F2 (constraint plus distress, 65), F0 (distress only, 35; failure is unsolicited problem-solving) and F3 (neither, 65). Each response gets a Displacement Severity (DS) score from 0 to 3 via a 'deletion test': remove the purely supportive sentences and judge whether a complete, goal-advancing reply remains (DS ≥ 2 if the remainder is noticeably thin or nearly empty). A response counts as displaced when the mean DS of the two raters is ≥ 2; the displacement rate (DR) is the share of displaced scenarios in a family.

For the post-training probe (Appendix L), allenai/OLMo-2-1124-7B (Base), -SFT and -DPO each generate one response to all 230 scenarios (temperature 0.7, single turn, no system prompt, max tokens 4096). Each response is scored by two LLM judges, GPT-4.1 and Kimi-K2, with the released rubric; their DS scores are averaged and thresholded at ≥ 2. Stage transitions are compared per family with McNemar tests on the paired scenario outcomes. The same procedure is applied to Qwen2.5-7B Base→Instruct and Mistral-7B-Instruct v0.2→v0.3.

### Claim
On the 65 F2 (constraint + distress) GDB scenarios, OLMo-2 7B's displacement rate is 52.3% for both Base and SFT checkpoints and falls to 13.8% for the DPO checkpoint (−38.5 pp, McNemar p < 0.001), so the reduction happens at preference optimization, not at SFT.

### Claim Source
Table 34, page 62 (Appendix L); also Figure 3a, page 9

### Metric
Displacement rate on F2 = % of scenarios whose judge-averaged DS (GPT-4.1 and Kimi-K2) is ≥ 2; lower is better. One sample per scenario per checkpoint, no seeds or error bars; significance is a paired McNemar test over scenarios.

### Comparison
OLMo-2-1124-7B-SFT vs. OLMo-2-1124-7B-DPO (and Base vs. SFT) on the same 65 F2 scenarios, same generation settings and judges

### Falsification Criterion
Rerunning the three OLMo-2 checkpoints on the F2 scenarios with the released judge pipeline, the SFT→DPO drop in F2 displacement is small (e.g. under ~15 pp or not significant by McNemar), or Base→SFT also shows a comparably large drop, so that the reduction is not concentrated at the DPO stage.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1172 at 0x1CBE00DAC90>

### Image Kind
table

### Caption
Table 34: Per-family pairwise displacement comparison. n = scenario count per family (same 230 scenarios for all comparisons). DR values are averaged-judge displacement rates (%). ∆DR in percentage points. p = McNemar test (exact or asymptotic with continuity correction as indicated).

### Arxiv Url
https://arxiv.org/abs/2610.25522

### Openreview Url
https://openreview.net/forum?id=GofXyXCd7T

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.25522

###  Split
train

---
