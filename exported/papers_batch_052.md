# NeurIPS 2026 Papers — Batch 52

## Paper 511
### Arxiv Id
2605.20514

### Title
Fast Reconstruction of Exact Maxwell Dynamics from Sparse Data

### Authors
['Dan DeGenaro', 'Xin Li', 'Obed Amo', 'Michael Pokojovy', 'Sarah Bargal', 'Markus Lange-Hegermann', 'Bogdan Raita']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Reconstructing a full space-time electromagnetic field from a few pointwise measurements is a common inverse task (antenna measurement, RF sensing, tomography). The data do not specify a well-posed forward problem, so classical solvers such as FEM do not apply directly. Physics-informed neural networks (PINNs) can fit sparse data, but they enforce Maxwell's equations only approximately through a residual loss, which often makes training slow and unstable. This paper builds the equations into the model architecture instead, so that every prediction is an exact solution.

### Method
FLASH-MAX is a one-hidden-layer network. Each hidden neuron w * tanh(z.x + b) * p_i(z) is an exact solution of the homogeneous Maxwell equations, because the time frequency is tied to the spatial frequencies by z0 = ±sqrt(z1^2+z2^2+z3^2) and the output is multiplied by fixed polynomial vectors p_1(z), p_2(z) (Eq. 2, from Macaulay2). The output is the 6-dimensional (E, B) field at spacetime point x = (t, x, y, z). Only z1..z3, b and w are trained, with an MSE fit to observed (E, B) values. Training setup: width 10K (about 200K parameters), AdamW at lr 5e-2, weight decay 5e-5, betas (0.9, 0.95), Xavier-normal init with gain 5/3, batch 1K, cosine schedule over 10K epochs. The same hyperparameters are used for every problem.

In the IC setup the training data are 1K-2K points sampled at t = 0 in [0,1]^3. The model is evaluated by relative L2 error (RMSE of (E, B) divided by the RMSE of the ground truth) on 10K points in [0,0.1] x [0.2,0.8]^3, a region inside the domain of dependence of the initial data. The baseline is the authors' PINN: a 6-layer MLP of width 128 trained with Adam at lr 1e-2, 10K initial-condition points and 50K collocation points, with loss weights data 10, PDE 1, divergence 2. The PINN must also reach a normalized PDE residual below 1e-2. Each method stops as soon as validation error drops below 5%, and the reported number is wall-clock time to that point on an NVIDIA L40S. There are four closed-form ground truths: Plane Waves, Radial Waves, a Hopf fibration (electromagnetic knot) and a Random Solution (Appendix C).

### Claim
On the same NVIDIA L40S in the initial-condition (no BC) setup, FLASH-MAX reaches <5% relative L2 validation error in 6.8 ± 0.3 s (Plane Waves), 11.9 ± 0.6 s (Radial Waves), 3.2 ± 0.0 s (Hopf) and 6.1 ± 0.2 s (Random). The PINN baseline needs 119.3 ± 28.5, 89.8 ± 25.9 and 131.9 ± 19.4 s on Plane Waves, Hopf and Random, and fails on Radial Waves (86.7% error). That is a speedup of at least 10x in every case.

### Claim Source
Table 1, page 7

### Metric
Wall-clock training time in seconds to reach relative L2 validation error < 5% (lower is better). The PINN must also have a PDE residual < 1e-2, which FLASH-MAX satisfies at 0 by construction. The ± is not defined in the caption; it is presumably the spread over random seeds (Figures 2 and 3 use 5 seeds).

### Comparison
FLASH-MAX vs. the in-house PINN, both on an L40S GPU, IC setup (rows marked ✗), on each of the four ground-truth solutions

### Falsification Criterion
With the stated hyperparameters, FLASH-MAX does not reach <5% relative L2 error within about 15 s on Plane Waves, Hopf and Random Solution. Or a PINN as specified in Appendix B.2 reaches <5% error with residual <1e-2 within a factor of about 3 of FLASH-MAX's time on the same GPU. Or FLASH-MAX fails to reach <5% on Radial Waves.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1250 at 0x1CBD1F23B90>

### Image Kind
table

### Caption
Table 1: Experiment 1: Race to 5%. Validation Error, Residual Error, and Compute training time to reach 5% relative validation error (if possible) for the ground truths: Plane Waves, Radial Waves, Hopf Fibration, Random Solution with/without boundary conditions (BCs). Animations to complement these results visually are available in the supplementary material at flash_max/flash_max_gifs.

### Arxiv Url
https://arxiv.org/abs/2605.20514

### Openreview Url
https://openreview.net/forum?id=zcI6E4WHeK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.20514

###  Split
train

---

## Paper 512
### Arxiv Id
2605.20942

### Title
Bridging Structure and Language: Graph-Based Visual Reasoning for Autonomous Road Understanding

### Authors
['Lena Wild', 'Katie Luo', 'Marco Pavone']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Autonomous vehicles need structured road understanding: lane geometry, lane topology, and which signs and lights control which lanes. Modular stacks represent this precisely with HD maps and road graphs, but those use a fixed schema. Vision-language models (VLMs) can describe long-tail scene details in open vocabulary, but they are weakly grounded in geometry and relations. The paper asks whether a small amount of graph-derived, verifiable supervision can teach a small VLM to answer compositional road-reasoning questions better than much larger general-purpose models.

### Method
The Combined Road Substrate (CRS) is a per-scene spatio-temporal graph. Nodes (lanes, signs, lights, vehicles, markings) have open-vocabulary types and properties, and edges carry relations such as 'is left of' or 'controls'. All three must form well-typed English sentences under fixed templates, and 'uniqueness anchors' ensure that every referenced object has an unambiguous descriptor. Graphs are initialized from Argoverse2 HD maps plus OpenLane-V2 topology, then filtered and enriched by human annotators. Nineteen query types (counting, properties, comparison, existence/pointing, relational) are run over the graph to produce multiple-choice questions with graph-perturbed hard-negative answers and, optionally, chain-of-thought traces. From 80 graphs (4 frames at 2 Hz, front cameras) the authors generate about 22k training samples. The held-out validation set has 1000 expert-verified samples from 120 different scenes, with at most one sample per query type per scene.

Qwen3-VL-2B/4B-Instruct are fully fine-tuned on these samples (4xH100, 5 epochs, learning rate 4e-5, cosine decay). An image-free ablation ('- images') fine-tunes the 4B model on the same data with every sample's images replaced by one fixed image taken at random from the training set (Appendix A.7), so the model is blind to the actual scene. Evaluation is multiple-choice accuracy on the 1000-sample validation set. The set is also split into 'perception-like' and 'reasoning-heavy' subsets by decoy hardness. Open- and closed-weight VLMs (GPT-5.4, Gemini-3.1-Pro, Claude-Sonnet-4.5, Qwen3-VL-235B, Gemma-4-31B, etc.) are evaluated zero-shot on the same set.

### Claim
On the 1000-sample CRS validation set, Qwen3-VL-4B-Instruct fully fine-tuned on CRS data from 80 scenes reaches 0.711 accuracy (95% CI 0.684-0.739). This is above the same model fine-tuned on the same data with the real images replaced by a single fixed placeholder image ('- images', 0.587, CI 0.557-0.619), above the best zero-shot VLM tested, GPT-5.4 (0.621, CI 0.591-0.650), and above the un-tuned base model (0.443).

### Claim Source
Table 1, page 8

### Metric
Multiple-choice accuracy (higher is better) on 1000 expert-verified validation samples; parentheses are 95% confidence intervals as reported by the paper, which does not state how they were computed (single training run per configuration, no seed variance reported)

### Comparison
Qwen3-VL-4B + CRS SFT vs. Qwen3-VL-4B + CRS SFT '- images' (same data, real images replaced by one fixed random training image; matched ablation) and vs. zero-shot GPT-5.4 (strongest external model); also vs. the base Qwen3-VL-4B

### Falsification Criterion
Fine-tuning Qwen3-VL-4B-Instruct on the released CRS training data gives total accuracy whose 95% CI overlaps GPT-5.4's zero-shot accuracy on the same validation set (i.e., about 0.65 or lower), or the image-free fine-tune comes within the CI of the image-based fine-tune.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x700 at 0x1CBD1F23D40>

### Image Kind
table

### Caption
Table 1: Accuracy is reported as decimals with 95% CI. Accuracy for additional models is provided in Section A.7. *We randomly select 300 samples, which are given to 4 human driving experts.

### Arxiv Url
https://arxiv.org/abs/2605.20942

### Openreview Url
https://openreview.net/forum?id=XDFxPupil1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.20942

###  Split
train

---

## Paper 513
### Arxiv Id
2605.21042

### Title
Dynamic Video Generation: Shaping Video Generation Across Time and Space

### Authors
['Shikang Zheng', 'Jingkai Huang', 'Jiacheng Liu', 'Guantao Chen', 'Lixuan He', 'Yuqi Lin', 'Peiliang Cai', 'Linfeng Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video diffusion transformers such as HunyuanVideo and Wan2.2 are slow because every denoising step processes a huge number of spatio-temporal tokens, and step distillation alone leaves this per-step cost in place. Progressive-resolution sampling saves compute in images by denoising early steps at low resolution. Video adds a time axis, though, and prompts differ in what they need: textured static scenes need spatial detail, while fast-motion scenes need frame rate. The paper argues that compressing only one axis to reach a large speedup either makes motion rigid (fewer frames) or causes flicker and ghosting (lower resolution), so the budget should be split between the two axes according to the content.

### Method
DVG is training-free. It first runs a few denoising steps at 0.5x spatial resolution and 13 of 31 latent frames, then extrapolates a rough clean latent sketch in one step (X~ = X_k + alpha_k v_theta). From this sketch it computes a spatial demand d_s (normalized high-pass FFT energy per latent frame) and a temporal demand d_t (mean optical-flow magnitude between adjacent latent frames), and turns them into weights m_s and m_t = 1 - m_s with a softmax. A predefined list of multi-stage actions, each giving a (spatial ratio, temporal ratio) per stage on a 0.05 grid, is filtered to those whose compute density rho(a) = sum_l H_l W_l F_l N_l / (H W F N) is within a tolerance of the target budget D. The action whose average spatial and temporal ratios best match (m_s, m_t) under a weighted squared-error objective is selected. When resolution or frame count changes, the latent is resized with anchor-based linear interpolation and re-noised with coordinate-hashed Gaussian noise. The last stage always runs at full resolution and full frame count.

The ablation uses HunyuanVideo-1.5 text-to-video at 480p (16:9), 121 frames, 50 steps, bf16, flow shift 7.0, seed 42, on the 946 VBench prompts, with a target density of about 50%. Variants change one component at a time: 'Temporal Only' compresses only frames, 'Spatial Only' compresses only resolution, and 'Manual Tuning (Fixed Ratio)' uses one hand-tuned fixed spatial/temporal ratio for all prompts (about 0.30/0.45 average reduction), which removes the content-aware selection.

### Claim
On HunyuanVideo-1.5 T2V (480p, 121 frames, 50 steps, VBench, about 50% compute density, about 3.1x speedup), content-aware joint spatio-temporal DVG reaches a VBench Total of 80.41, compared with 78.98 for temporal-only, 76.84 for spatial-only and 78.85 for a manually tuned fixed spatio-temporal ratio.

### Claim Source
Table 4, page 9

### Metric
VBench Total score (%) over 946 prompts, higher is better; Dynamic Degree and Quality score also reported. Single run with seed 42; no error bars, CIs or significance tests (the paper's checklist says so).

### Comparison
DVG (content-aware joint compression) vs. Temporal Only, Spatial Only, and Manual Tuning (Fixed Ratio) at matched ~50% density on the same backbone and prompts

### Falsification Criterion
At matched ~50% density and similar measured speedup, either the best single-axis variant or the fixed-ratio variant gets a VBench Total within about 0.5 points of DVG or above it, i.e. the ~1.4-point gap to temporal-only and the ~1.6-point gap to the fixed ratio disappear.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x294 at 0x1CBD1F23E60>

### Image Kind
table

### Caption
Table 4: Ablation Study on HunyuanVideo-1.5.

### Arxiv Url
https://arxiv.org/abs/2605.21042

### Openreview Url
https://openreview.net/forum?id=XFSYmKLhpv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.21042

###  Split
train

---

## Paper 514
### Arxiv Id
2605.21061

### Title
Grounding Driving VLA via Inverse Kinematics

### Authors
['Junsung Park', 'Hyunjung Shim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Driving Vision-Language-Action models (Driving VLAs) take camera images, ego status (speed, acceleration, etc.) and a route command and output a future trajectory. Because most driving data can be fitted from ego status and command alone (lane following, cruising), such models can learn a shortcut that ignores the camera input: the paper shows that inserting a car directly in front of the ego vehicle barely changes the trajectories of existing VLAs. The paper argues that this 'blind planning' follows from a direct trajectory-regression objective and proposes an architecture that forces the trajectory to be decoded from visual features.

### Method
The model uses DINOv3 ViT-S/16 features from three front cameras, projected into a Qwen2.5-0.5B-Instruct LLM together with ego status and a text command. Instead of emitting a trajectory, the LLM is trained (MSE loss) to predict the future visual state V_{t+Δ}, i.e. the DINOv3 tokens of the frame Δ seconds ahead (4 s on NAVSIM). A separate 'Inverse Kinematics Network', a small conditional diffusion model with two cross-attention layers (DDPM, cosine schedule, 50 sampling steps), decodes the trajectory from only the pair (current visual tokens, predicted future visual tokens); it never sees ego status or command, and trajectory-loss gradients are stopped at its inputs. QA co-training is used on nuScenes only.

The matched baseline OpenDriveVLA* is the authors' reimplementation of OpenDriveVLA for NAVSIM: same DINOv3 encoder, same 0.5B LLM, same training data, optimizer, LR schedule, batch size, encoder-freeze policy and the same two-stage SFT then GRPO (PDMS reward, following ReCogDrive) procedure on navtrain, but the trajectory is emitted directly as LLM text. Both are evaluated on NAVSIM-v1 navtest with the PDM score (PDMS), which aggregates no-collision (NC), drivable-area compliance (DAC), time-to-collision (TTC), comfort (C.) and ego progress (EP).

### Claim
On NAVSIM-v1 with matched backbone (Qwen2.5-0.5B + DINOv3, cameras only), data and SFT→GRPO training, adding next-visual-state prediction and the IK Network raises PDMS from 73.2 (OpenDriveVLA*) to 92.2 (+19.0); even the SFT-only model reaches 90.3.

### Claim Source
Table 1, page 7

### Metric
PDM score (PDMS, 0-100, higher is better) on NAVSIM-v1 navtest, plus sub-scores NC, DAC, TTC, C., EP; single run, no error bars

### Comparison
Ours† (NSP + IK Network, SFT→GRPO) vs. OpenDriveVLA* (direct text trajectory output, same backbone, data and SFT→GRPO schedule)

### Falsification Criterion
Retraining both models under the matched protocol, the proposed model's NAVSIM-v1 PDMS exceeds the direct-output baseline by less than about 5 points (e.g. the baseline reaches the mid-80s, as other 2-3B camera-only VLAs do), or the gain disappears at the SFT-only stage.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x819 at 0x1CBD1F23F80>

### Image Kind
table

### Caption
Table 1: PDMS results on the NAVSIM-v1 benchmark. Bold=best, underline=second best. † denotes models trained with the SFT→GRPO schedule. OpenDriveVLA* shares all training hyperparameters, data, and the SFT→GRPO schedule with our model; the only differences are the next visual state prediction objective and the IK Network.

### Arxiv Url
https://arxiv.org/abs/2605.21061

### Openreview Url
https://openreview.net/forum?id=SgCKaaYRfX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.21061

###  Split
train

---

## Paper 515
### Arxiv Id
2605.21070

### Title
Towards Understanding Self-Pretraining for Sequence Classification

### Authors
['Omar Coser', 'Loredana Zollo', 'Paolo Soda', 'Antonio Orvieto']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Amos et al. (2024) showed that Transformers trained from scratch on Long-Range Arena (LRA) classification tasks do much worse than the same models first 'self-pretrained' (SPT) with a masked-reconstruction objective on the same task data and then finetuned on labels. Why this works was unclear: it could be better generalization from learned data features, or a fix for an optimization failure. This paper ablates SPT and argues that the main bottleneck is that label supervision struggles to learn useful query-key Attention patterns from random initialization, and that SPT learns W_Q, W_K that turn absolute sinusoidal positional encodings into a proximity-biased Attention pattern.

### Method
The model is a pre-norm Transformer (as in Amos et al.'s codebase) with a learned linear input encoder, sinusoidal absolute positional encodings added once at the input, Attention + MLP blocks with LayerNorm, mean pooling over the sequence and a linear classifier. Here it has a single layer; the CIFAR10 (grayscale, flattened to length-1024 sequences, 10 classes) configuration otherwise follows the paper's CIFAR10 settings: width 64, 4 heads, feed-forward size 128, AdamW, lr 1e-3, no weight decay, batch size 16 (finetune) / 32 (pretrain). SPT masks 50% of pixels and trains the same architecture with an L2 reconstruction loss for 200 epochs; finetuning and from-scratch training use 100 epochs of cross-entropy on labels. Reported accuracy is the peak held-out (public LRA test split) accuracy within the finetuning budget.

For the transplant ablation, after SPT the model is re-initialized for finetuning in one of three ways: (a) all weights from the SPT checkpoint; (b) only W_Q and W_K from SPT, everything else freshly random; (c) all weights from SPT except W_Q and W_K, which are freshly random. All parameters are then trained on labels identically, and compared with training from scratch. Each configuration is run with 5 seeds.

### Claim
For one-layer Transformers on LRA CIFAR10, initializing only W_Q and W_K from self-pretrained weights gives 0.607 ± 0.012 validation accuracy, matching full SPT initialization (0.603 ± 0.005), while initializing everything except W_Q, W_K from SPT gives only 0.502 ± 0.008, close to from-scratch training (0.486 ± 0.003).

### Claim Source
Table 4, page 6

### Metric
Peak held-out classification accuracy within 100 finetuning epochs (higher is better); mean ± standard deviation over 5 seeds

### Comparison
SPT → only QK init vs. SPT → all-but-QK init vs. SPT → full model init vs. from scratch, one-layer model, same training recipe

### Falsification Criterion
In the one-layer CIFAR10 setting, QK-only SPT initialization fails to beat from-scratch training by clearly more than seed noise (e.g. under ~0.05 gain), or the all-but-QK initialization recovers most of the full-SPT gain (e.g. comes within ~0.05 of full SPT init).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x177 at 0x1CBD1F580B0>

### Image Kind
table

### Caption
Table 4: For one-layer models, SPT improves val. accuracy due to better initialization of W_Q, W_K. We report mean and standard deviation across 5 seeds. A full ablation is provided in Tb. 9.

### Arxiv Url
https://arxiv.org/abs/2605.21070

### Openreview Url
https://openreview.net/forum?id=XC2lHn0w5A

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.21070

###  Split
train

---

## Paper 516
### Arxiv Id
2605.21147

### Title
SMoA: Spectrum Modulation Adapter for Parameter-Efficient Fine-Tuning

### Authors
['Yongkang Liu', 'Xing Li', 'Mengjie Zhao', 'Shanru Zhang', 'Zijing Wang', 'Qian Li', 'Shi Feng', 'Feiliang Ren', 'Daling Wang', 'Hinrich Schuetze']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LoRA fine-tunes large language models by adding a rank-r update to frozen weights, which keeps memory and parameter cost low but confines the update to at most r directions. Pretrained transformer weights have long-tailed spectra that are numerically close to full rank, so a small-rank update may miss useful directions in the spectral tail. Raising r helps but adds parameters, so methods that reach higher-rank updates with the same or fewer trainable parameters (MoRA, MeLoRA, HiRA, and others) are an active line of work.

### Method
SMoA computes the SVD of each frozen weight W0 once and uses it to define fixed output and input permutations that reorder coordinates into K spectrum-aligned contiguous groups. The K diagonal blocks M_k of the reordered weight serve as frozen anchors. Each block gets a trainable low-rank pair B_k (d_out/K x r/K) and A_k (r/K x d_in/K), and its update is the Hadamard product (B_k A_k) ⊙ M_k. The block-diagonal update is permuted back to the original coordinates and added to W0. This uses r(d_in + d_out)/K trainable parameters, a 1/K fraction of rank-r LoRA, while the update rank can exceed r.

For the chosen claim, Llama-3-8B is fine-tuned on MetaMath and evaluated on GSM8K by exact match of the extracted final numeric answer, following the HiRA setup. Adapters go on q, k, v, up and down projections (Tables 6-7); AdamW, 1000 warmup steps, batch size 32, learning rate 1e-4 to 2e-4 per Table 6 (Appendix D text says 1e-3). SMoA uses r=32, K=2 (local rank 16) and is averaged over 5 seeds (7, 42, 123, 1234, 12345); baselines are reported as single numbers.

### Claim
On GSM8K with Llama-3-8B trained on MetaMath, SMoA (r=32, K=2) reaches 72.33% ± 0.86 accuracy, above HiRA (r=32) at 70.81%, MeLoRA (r=32, K=2) at 69.36% and LoRA (r=32) at 65.89%.

### Claim Source
Table 3, page 6

### Metric
GSM8K exact-match final-answer accuracy (%), higher is better; ± for SMoA is std over 5 seeds; baselines have no error bars

### Comparison
SMoA (r=32, K=2) vs. LoRA, DoRA, MoRA, SSMLoRA, MeLoRA and HiRA at reference rank 32 (and r=16 variants), plus prompt tuning and P-tuning

### Falsification Criterion
Under the same MetaMath training and GSM8K evaluation, SMoA (r=32, K=2) does not beat LoRA (r=32) by a clear margin (e.g. less than about 3 points), or HiRA (r=32) matches or exceeds SMoA's mean.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=461x327 at 0x1CBD1F58230>

### Image Kind
table

### Caption
Table 3: Comparison of PEFT methods.

### Arxiv Url
https://arxiv.org/abs/2605.21147

### Openreview Url
https://openreview.net/forum?id=HtLt3XukFH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.21147

###  Split
train

---

## Paper 517
### Arxiv Id
2605.21325

### Title
Fast and Stable Triangular Inversion for Delta-Rule Linear Transformers

### Authors
['Aleksandros Sobczyk', 'Gioele Gottardo', 'Christos K Matzoros', 'Mirko De Vita', 'Filip Skogh', 'Anastasios Zouzias', 'Jiawei Zhuang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Delta-rule linear-attention layers (DeltaNet, Gated DeltaNet, KDA), used in models such as Qwen3.5/3.6 and Kimi Linear, are computed chunk by chunk. Each chunk needs the inverse of a unit-diagonal lower-triangular C x C matrix (C = 16 to 128). This inversion can take up to about 40% of layer runtime. Faster algorithms built from matrix products suit AI accelerators, which favour low precision, but some of them are numerically unstable. An unstable inverse can wreck model accuracy: the paper shows Qwen3.6's MMLU score falling from 76.1% to 0.2%. The paper compares direct and iterative inversion algorithms for stability, cost and speed.

### Method
Algorithms compared (Algorithms 1-6): vectorized and matrix-product column sweep (VCS, MCS); inversion through the Cayley-Hamilton characteristic polynomial (MCH, Eq. 9: I - L + L^2 - ..., computed by repeated squaring in about 2 log n matmuls, known to be unstable); the Bunch-Hopcroft block recursion (MBH, log-stable); the proposed mixed recursion MXR, which uses MCH only to invert the b0 x b0 diagonal blocks (b0 = 16) and then runs the unrolled MBH recursion from those blocks; Newton-Schulz (NS); and one step of iterative refinement (+IR: R = I - Y A, X = Y + R Y).

Accuracy test (Section 4.1): A = I + diag(beta) * strict_tril(K K^T). Each row of K has i.i.d. Uniform[0,1] entries and is rescaled to unit length. For Figure 2, beta is all ones. Sizes n are 16, 32, 64 and 128. The input matrix is given in float32, float16 or bfloat16, while matrix products accumulate in float32. Errors are measured against a float64 PyTorch inverse, as max absolute, max relative (lower triangle) and Frobenius relative error.

### Claim
With float32 inputs (beta = 1), plain MCH has Frobenius-relative inverse error of a few times 1e-2 at n = 32 and above 1e4 at n = 64 and 128. MXR, which uses MCH on 16x16 blocks, stays at about 1e-5 or below at every size, and MXR+IR matches the stable column-sweep VCS at about 1e-7. With float16 inputs, MCH returns NaN for n >= 32, while MXR+IR stays within about 1e-3, the same as VCS.

### Claim Source
Figure 2, page 11

### Metric
Forward error of the computed inverse against a float64 reference (Frobenius relative, also max absolute and max relative), lower is better, on a log scale. No error bars, and the number of random matrices is not stated. Values below are read off the plot and are approximate.

### Comparison
MCH vs. MXR vs. MXR+IR vs. VCS (and MCS, MBH, NS) on the same random Delta-rule matrices, for each size and input precision

### Falsification Criterion
Re-running the Eq. (14) experiment with beta = 1 and float32 inputs, either MXR's Frobenius-relative error at n = 64 or 128 is within about 2 orders of magnitude of MCH's (MCH no longer fails while MXR succeeds), or MXR+IR's error is more than about 10x worse than VCS's at those sizes. In float16, MXR+IR returns NaN or an error above about 1e-2.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x722 at 0x1CBD1F58350>

### Image Kind
figure

### Caption
Figure 2: Comparison of the inverse accuracy of various methods, for three different input precision formats, and four matrix sizes. The input matrix is sampled as defined in Eq. (14), where beta is the all-ones vector.

### Arxiv Url
https://arxiv.org/abs/2605.21325

### Openreview Url
https://openreview.net/forum?id=fU54rMdv6G

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.21325

###  Split
train

---

## Paper 518
### Arxiv Id
2605.21661

### Title
Hierarchical Variational Policies for Reward-Guided Diffusion

### Authors
['Kushagra Pandey', 'Farrin Marouf Sofian', 'Jan Niklas Groeneveld', 'Felix Draxler', 'Stephan Mandt']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Pretrained unconditional diffusion models can solve inverse problems such as super-resolution, inpainting and HDR reconstruction by test-time guidance: steering the denoising process with a differentiable likelihood p(y | x0). Most such methods (DPS, DAPS, NDTM, RED-Diff) need gradient steps or inner-loop optimization at every denoising step, which makes sampling slow. Amortizing guidance into a small learned network that steers a few-step sampler in one forward rollout would be much cheaper, but simple policies struggle with the multimodal posteriors of ill-posed problems and large step sizes.

### Method
The pretrained diffusion model stays frozen. Guidance is cast as variational inference over denoising trajectories with a hierarchical variational policy: a learned initial-noise policy x_T = eps + E_phi(y, eps), and per-step latent controls u_t ~ N(pi_psi(x_t, u_{>t}, y, t), (kappa sigma_t)^2 I) with kappa = 0.05, which are added to the denoiser input, x_{t-1} ~ N(mu_pretrained(x_t + gamma u_t, t), sigma_{t-1}^2 I). The training objective (Eq. 7) is a hierarchical ELBO: Gaussian log-likelihood of y given x0 (sigma_y = 0.01), plus penalties ||E_phi||^2, ||mu(x_t + gamma u_t) - mu(x_t)||^2 and ||u_t||^2. Both networks are DiTs (51M parameters for FFHQ, 92M for ImageNet), trained with Adam at lr 1e-4 on 1k (FFHQ) or 10k (ImageNet) training images per task.

Training has two stages. Stage 1 trains only the noise policy E_phi by backpropagating the reward through the whole sampling chain; this is equivalent to the HyperNoise baseline (noise-only amortization). Stage 2 freezes E_phi and trains the per-step controller pi_psi over all steps in parallel, using the Tweedie estimate x̂0 in place of x0 in the reward. AHVP samples with a single controlled rollout and no test-time optimization. The claim compares AHVP with Stage 1 only against AHVP with both stages on 4x bicubic super-resolution, using FFHQ-256 (DPS checkpoint) and ImageNet-256 (ADM checkpoint) priors, and evaluates on 100 held-out images per dataset.

### Claim
On 4x super-resolution, adding the learned per-step stochastic controls (Stage 2) to the learned initial-noise policy (Stage 1) cuts AHVP's LPIPS from 0.147 to 0.073 on FFHQ-256 and from 0.432 to 0.244 on ImageNet-256, with FID going from 79.91 to 45.17 and from 155.14 to 84.44, at the same per-sample runtime (0.6 s and 1.3 s on an A6000).

### Claim Source
Table 2, page 9 (Stage-1-only numbers match the HyperNoise row of Table 1, page 8)

### Metric
LPIPS and FID on 100 held-out images per dataset, lower is better; single run, no error bars or seeds reported

### Comparison
AHVP with Stage-1 noise policy only (equivalent to HyperNoise) vs. AHVP with Stage-1 noise policy plus Stage-2 per-step controller; same pretrained prior, same task, same inference runtime

### Falsification Criterion
With a re-implementation trained under the stated setup, adding the Stage-2 per-step controller does not lower LPIPS on SR x4 by a clear margin (e.g. less than a 20% relative reduction on FFHQ-256 or ImageNet-256), or the full AHVP is not better than the Stage-1-only model on both LPIPS and FID.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x200 at 0x1CBD1F583B0>

### Image Kind
table

### Caption
Table 2: Per-step controls (Stage-2) improve reconstruction quality. Ablation on training stages for AHVP and SHVP on SR×4 for FFHQ-256 and ImageNet-256.

### Arxiv Url
https://arxiv.org/abs/2605.21661

### Openreview Url
https://openreview.net/forum?id=AJenxpWZXp

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.21661

###  Split
train

---

## Paper 519
### Arxiv Id
2605.21996

### Title
From Patches to Trajectories: Privileged Process Supervision for Software-Engineering Agents

### Authors
['Murong Ma', 'Tianyu Chen', 'Yun Lin', 'Shuai Lu', 'Qinglin Zhu', 'Yeyun Gong', 'Zhiyong Huang', 'Peng CHENG', 'Yan Lu', 'Jin Song Dong']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Open software-engineering (SWE) agents are usually trained by supervised fine-tuning on long multi-turn tool-use trajectories from a strong teacher model, keeping only rollouts whose final patch passes the issue's tests. That filter says nothing about the intermediate steps, so students also imitate redundant file views, loops and unsupported leaps, and instances the teacher never solves contribute no training data. Every real GitHub issue in benchmarks such as SWE-Gym also comes with the developer's reference patch, which the standard pipeline throws away even though it shows what a fix requires.

### Method
P2T (Patches-to-Trajectories) uses the reference patch only during data curation, never in the student's training text. A reverse phase has proposer and critic LLM agents turn the patch into a process graph G* whose nodes are facts about the repository or runtime and solution milestones (reproduction script, root-cause analysis, fix plan, edit, validation), each with the tool action that would uncover it, linked by prerequisite edges. A forward phase builds the trajectory in 10-step windows with 5-step overlap: it samples K blinded continuations from the teacher (which does not see the patch), lets a curator rewrite at most one step per continuation toward a node that is currently reachable in G*, rejects rewrites that mention entities not yet seen in observations or that an LLM judge finds unsupported, scores progress on graph nodes, and commits the shortest segment whose effectiveness clears a threshold. Trajectories whose final patch fails the tests are discarded.

Trajectories are curated from about 1.8k SWE-Gym instances with Qwen3-Coder-480B-A35B-Instruct or GLM-5-FP8 as teacher, under OpenHands with a 100-iteration budget. Qwen2.5-Coder-14B/32B-Instruct students are fully fine-tuned (3 epochs, lr 2e-5, context extended to 131k with YaRN). Baselines trained under the same pipeline are test-pass rejection sampling (SWE-Gym recipe, 2,126 instances) and SWE-Lego (the same rollouts with the loss masked on turns followed by a tool error). Evaluation is Pass@1 with one greedy rollout per instance on SWE-bench Verified (500) and Lite (300), plus average per-instance inference cost in US$ at fixed token prices.

### Claim
On SWE-bench Verified, a Qwen2.5-Coder-14B-Instruct student fine-tuned on P2T trajectories curated by Qwen3-Coder-480B resolves 43.2% of issues, compared with 36.2% for SWE-Lego and 36.0% for test-pass rejection sampling, at lower per-instance cost ($0.78 vs. $0.93/$0.92); P2T (full) beats both baselines by at least 6.3 Pass@1 points in all 8 student/teacher/benchmark cells.

### Claim Source
Table 1, page 8

### Metric
Pass@1 resolve rate (%, higher is better) from a single greedy rollout per instance; average per-instance inference cost in US$ (lower is better). No ± reported: no seeds, standard deviations, or confidence intervals.

### Comparison
P2T (full, all curated trajectories) vs. test-pass rejection sampling (SWE-Gym recipe) and SWE-Lego tool-error masking, same teacher, OpenHands scaffold, student and SFT recipe; P2T size-matched (subsampled to the rejection-sampling pool size) also reported

### Falsification Criterion
With the same teacher, scaffold and SFT recipe, the P2T-trained 14B student does not beat the stronger of the two baselines on SWE-bench Verified Pass@1 by clearly more than run-to-run variation (e.g. the gap is under ~3 points or vanishes across a few training/eval seeds), or its per-instance cost is not lower.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x477 at 0x1CBD1F585C0>

### Image Kind
table

### Caption
Table 1: Main evaluation results on SWE-bench Verified and SWE-bench Lite. For each (student, teacher) pair we report two metrics: effectiveness as resolve rate (Pass@1, %, ↑) and efficiency as average per-instance inference cost (Cost, US$, ↓). Bold denotes the best result in each row; (+X.X) reports the absolute Pass@1 gain over the test-pass rejection-sampling baseline, (−X.X) the absolute cost reduction.

### Arxiv Url
https://arxiv.org/abs/2605.21996

### Openreview Url
https://openreview.net/forum?id=iQIFIFP5W7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.21996

###  Split
train

---

## Paper 520
### Arxiv Id
2605.22007

### Title
Hallucination as Commitment Failure: Larger LLMs Misfire Despite Knowing the Answer

### Authors
['Jewon Yeom', 'Jaewon Sok', 'Heejun Kim', 'Seonghyeon Park', 'Jeongjae Park', 'Taesup Kim']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM hallucinations are usually explained as missing knowledge: the model answers wrongly because the correct answer is not in its output distribution. Token-level confidence and entropy are known to miss confidently wrong answers. This paper checks whether, at the moment an instruction-tuned model emits its answer, the correct answer is often already present with substantial probability, which would mean the failure lies in how the model commits to an answer rather than in what it knows.

### Method
For short-form QA (3,000 questions per model drawn from TriviaQA and NQ-Open; greedy decoding; Instruct models answer directly, so the commitment step is the first generated token t=1), the authors define a concept token set S_c* for the ground-truth answer deterministically (Appendix I): take all dataset aliases (TriviaQA answer.value, aliases, normalized_aliases; NQ-Open answer list), make six lexical variants of each (original, lowercase, capitalized, and the same three with a leading space), tokenize each without special tokens and keep the first token ID. P_mass(t=1; c*) is the sum of the model's next-token probabilities over S_c*.

A response is a hallucination if no ground-truth alias is a substring of it. A hallucination is a commitment failure (CF) if P_mass(t=1; c*) >= 0.2. CF% = CF count / hallucination count. CF is split into first-token selection failures (greedy first token not in S_c*) and multi-token divergences (greedy first token in S_c* but the final answer is wrong). Models: Qwen3.5 0.8B/2B/4B/9B Instruct (4-bit NF4), Llama-3.2-1B/3B and Llama-3.1-8B Instruct, plus Qwen2.5-72B and Llama-3.1-70B Instruct; Base variants are reported in Appendix Table 9.

### Claim
On 3,000 TriviaQA/NQ-Open short-form questions with greedy decoding, the fraction of Instruct-model hallucinations with P_mass(t=1; correct concept) >= 0.2 rises with model size: Qwen3.5 Instruct 16% (0.8B) -> 17% (2B) -> 26% (4B) -> 32% (9B), and Llama Instruct 16% (3.2-1B) -> 28% (3.2-3B) -> 33% (3.1-8B), reaching 41% (Qwen2.5-72B) and 47% (Llama-3.1-70B).

### Claim Source
Table 1, page 6 (threshold robustness in Appendix Table 5, page 22)

### Metric
CF% = share of hallucinated answers whose first-token probability mass on the correct concept's first-token surface forms is >= 0.2 (higher means more hallucinations occur despite substantial mass on the correct answer). Single deterministic greedy run per model; no error bars, seeds or confidence intervals are reported.

### Comparison
CF% across model sizes within each Instruct family (Qwen3.5 0.8B-9B plus Qwen2.5-72B; Llama-3.2-1B/3B, Llama-3.1-8B/70B), all under the same prompt, data and P_mass definition.

### Falsification Criterion
With the same alias-based S_c* construction and 0.2 threshold, CF% does not increase with size within the sub-10B Instruct models (e.g., Qwen3.5-9B Instruct CF% is not clearly above Qwen3.5-0.8B Instruct, or Llama-3.1-8B Instruct not clearly above Llama-3.2-1B Instruct), or the ordering reverses at thresholds 0.1-0.4.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x494 at 0x1CBD1F58620>

### Image Kind
table

### Caption
Table 1: Commitment-failure rate (CF%) and decomposition into first-token selection failures (SF, greedy ∉ S_c*) and multi-token divergences (Div, greedy ∈ S_c* but final answer wrong) across the Instruct scale ablation. Acc: Short-QA accuracy. AUROC: P_mass(t=1) AUROC. Halluc: hallucinated sample count. SF%: SF as fraction of all hallucinations. Full per-model details including Base models in Appendix Table 9.

### Arxiv Url
https://arxiv.org/abs/2605.22007

### Openreview Url
https://openreview.net/forum?id=EcJCjzBU18

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22007

###  Split
train

---
