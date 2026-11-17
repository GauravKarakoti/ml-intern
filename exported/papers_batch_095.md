# NeurIPS 2026 Papers — Batch 95

## Paper 941
### Arxiv Id
2610.37952

### Title
SAG-Sep: Sparse Augmented Graphs and Onion-Guided Search for Rounded Capacity Cut Separation

### Authors
['Haoran Liu', 'Guanyi Wang', 'Yu Yang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Exact solvers for the capacitated vehicle routing problem (CVRP) tighten the LP relaxation with rounded capacity cuts (RCCs), but finding a violated RCC is NP-hard, and exact separation is far too slow on large instances. Solvers rely on the CVRPSEP heuristic, which works well on small instances but adds few useful cuts on large ones. NeuralSEP-style neural separators predict cut-defining customer subsets from the fractional LP solution, but rely on slow recursive graph coarsening. This paper proposes a single-pass neural separator and a training-free decoder that turns its node scores into many violated cuts.

### Method
SAG-Sep encodes the current fractional LP solution as a sparse augmented graph: the LP-support graph (edges with x̄_ij ≥ τ1) plus synthetic edges to all 2-hop neighbours, each edge carrying (bottleneck flow along the widest shortest path, hop distance). The graph is replicated M = ⌈d(V+)/C⌉ times, replica m conditioned on m/max(M-1,1), and a six-layer transformer with edge-biased masked attention outputs, in one forward pass, a probability p_i^(j) that customer i belongs to an RCC-defining subset for vehicle-count level j. The threshold readout takes S^(j) = {i : p_i^(j) ≥ τ} (τ = 0.5) per replica.

Onion-Sweep (OS) reuses the same probabilities with no extra forward pass and no retraining: per replica it sorts customers by score, computes the RCC violation 2⌈d(P_r)/C⌉ − x̄(δ(P_r)) of every prefix incrementally, and emits the most violated prefix; across replicas it sorts by the mean score and emits each prefix at which ⌈d(P_k)/C⌉ reaches a new level. Violated, non-duplicate cuts are added and the LP is re-solved until no violated cut is found or a 3600 s root time limit is hit. The metric is the root optimality gap 100(U − L)/U against the best known solution, on the 10 NeuralSEP benchmark test instances per size, with one CPU thread for the LP and one NVIDIA L4 GPU.

### Claim
On the NeuralSEP CVRP benchmark at N = 50, 75, 100 and 200 customers, decoding the same SAG-Sep checkpoint with Onion-Sweep instead of the threshold readout lowers the root gap on all 40 instances, by a mean of 1.77 ± 0.29, 2.11 ± 0.51, 1.68 ± 0.28 and 1.49 ± 0.15 pp (mean gaps 2.60/3.80/5.43/7.62% vs. 4.37/5.91/7.11/9.10%), at equal or lower root runtime.

### Claim Source
Table 19, page 36 (paired statistics, Appendix D.6); mean gaps and runtimes from Table 3, page 11

### Metric
Root optimality gap (%) to the best known solution, lower is better; Δ = threshold gap minus OS gap per instance, reported as mean ± standard error over the 10 instances per size, with win/loss/tie counts and the worst-case Δ. One run per instance; no seeds.

### Comparison
SAG-Sep+OS vs. SAG-Sep with threshold readout (same trained encoder, same LP loop and time limit), paired on the same instances

### Falsification Criterion
Re-running both decoders with the released checkpoint on the 10 benchmark instances at N = 50-200, OS fails to beat the threshold readout on most instances at some size, or the mean paired improvement falls below about 0.5 pp (or within two SE of zero) at any of these sizes.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1319x605 at 0x1CBE011CE90>

### Image Kind
table

### Caption
Table 19: Paired per-instance comparison of SAG-Sep+OS on the ten benchmark instances per size. W/L/T counts instances on which OS attains a better/worse/equal root bound; Δ is the opponent's gap minus the OS gap in percentage points (positive favors OS), reported as mean ± standard error and as the worst case over the ten instances.

### Arxiv Url
https://arxiv.org/abs/2610.37952

### Openreview Url
https://openreview.net/forum?id=yAJk2oHY8u

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.37952

###  Split
train

---

## Paper 942
### Arxiv Id
2610.38238

### Title
Variational Consequence-Driven Offline Reinforcement Learning

### Authors
['Wen Jiang', 'Ke Jiang', 'Jin Wang', 'Xiaoyang Tan']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Offline RL learns a policy from a fixed dataset, and the main failure mode is distribution shift: the learned policy picks actions the data does not cover and the value function overestimates them. The dominant fix is behavior regularization, which keeps the policy's action distribution close to the behavior policy's (MSE in TD3+BC, VAE density in SPOT, flow matching in FQL). The authors argue this ignores dynamics: in dynamics-sensitive states a small action deviation can lead to very different next states that are outside the data, so the constraint should be on the induced next-state (consequence) distribution instead. That distribution is intractable without a dynamics model, which motivates a cheap latent surrogate.

### Method
StBR (Structural Behavior Regularization) trains, alongside a TD3-style actor-critic, a variational-information-bottleneck model (State Belief Gaussian Fitting): a Gaussian encoder p_theta(z|s,a), a decoder q_psi(s'|z) that reconstructs the next state, and a Gaussian state-belief encoder p_phi(z|s). The loss (Eq. 8) is next-state reconstruction + beta * KL(p_theta(z|s,a) || p_phi(z|s)) + KL(p_phi(z|s) || N(0,I)), so p_phi is fit to the aggregate latent of dataset actions. The policy loss (Eq. 12) is -Q(s,a)/alpha + lambda * KL(p_theta(z|s,a) || p_phi(z|s)) for a ~ pi(s), using the closed-form Gaussian KL, with alpha the minibatch mean |Q|. The policy is deterministic; 2 critics plus 2 target critics (Table 2 lists '4, including 2 target networks'), batch 256, 1M gradient steps, encoders 750-750 MLPs with latent dim 1.2 x state dim. For hopper-medium, lambda = 0.03, beta = 0.001 (beta = 0.003 for subsets below 10%).

For the dataset-size ablation, trajectory subsets of 1% to 100% of hopper-medium-v2 are sampled at random and both StBR and SPOT (a TD3-based method that regularizes the policy with a VAE estimate of the behavior action density) are trained on the same subsets. Scores are D4RL normalized returns, mean and std over 5 seeds.

### Claim
On D4RL hopper-medium-v2 trained on random trajectory subsets, StBR beats the VAE-based action-regularization baseline SPOT at 25% data (99.5 ± 1.5 vs. 83.6 ± 6.2) and at 10% data (97.2 ± 4.1 vs. 72.9 ± 4.5), and at every other size from 100% to 1%.

### Claim Source
Table 5, page 26 (Appendix C.3)

### Metric
D4RL normalized score (higher is better), mean ± std over 5 seeds

### Comparison
StBR vs. SPOT trained on the same randomly subsampled hopper-medium-v2 datasets (100, 50, 25, 10, 5, 1% of trajectories)

### Falsification Criterion
At 25% or 10% data, SPOT's mean comes within roughly one seed std of StBR's, or StBR's mean at 10% data falls below ~85 (losing its claimed robustness to dataset size).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1055x200 at 0x1CBE011CEF0>

### Image Kind
table

### Caption
Table 5: Normalized scores with varying dataset-size. Results are averaged over 5 seeds.

### Arxiv Url
https://arxiv.org/abs/2610.38238

### Openreview Url
https://openreview.net/forum?id=ou9IEnOfiY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.38238

###  Split
train

---

## Paper 943
### Arxiv Id
2610.38241

### Title
MEV: A Multi-Event Video Dataset for Long-Take Generation

### Authors
['Peiyuan Zhu', 'Shaoan Xie', 'Yifan Shen', 'Wen Tian', 'Zijian Li', 'Guangyi Chen', 'Kun Zhang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Text-to-video datasets mostly contain short clips that show a single event, or long clips with one coarse caption. Models trained on them have little supervision for long, single-shot ('long-take') videos in which a subject performs several events in sequence, and they often drift, skip events or order them wrongly. MEV is a dataset of about 8k long-take videos (720p-4K) split into 25k events, each with human-verified start/end timestamps and event captions, plus global structured captions, camera-motion labels, semantic attributes and VBench quality scores. The paper argues that this event-grounded supervision improves multi-event video generation.

### Method
MEV-Wan fine-tunes Wan2.1-T2V-1.3B with a MinT-style multi-event adaptation: each DiT block keeps the global text cross-attention (fed the video-level middle caption) and adds a temporal cross-attention branch fed the ordered event captions, merged through a tanh gate initialised near zero, with ReRoPE (rescale length 8) binding event tokens to their frame ranges. Training samples are contiguous groups of 2-5 events from a video, with the 81 frames (480x832) allocated to events in proportion to annotated durations. LoRA rank 32 on q,k,v,o,ffn.0,ffn.2, AdamW, lr 1e-5, effective batch 128, 8 epochs, on the MEV train split (6,413 videos; 80/20 split at the original-video level).

Ultra-Wan is the matched baseline: the same backbone and MinT-style adaptation, fine-tuned on an UltraVideo-Long subset with the same number of videos. Its events come from temporal connectives ('then', 'after', 'before') in the summarized captions, with uniform temporal boundaries. Wan2.1-1.3B and the official LongLive checkpoint are evaluated without fine-tuning. Evaluation draws 128 prompts from the MEV test split five times and averages the results. MEV-Eval uses Gemini 2.5 Pro as a blinded judge, given the generated video, the global prompt, the ordered event captions and the normalised durations. It scores Event Execution Accuracy (EEA, fraction of events executed), Event Order Accuracy (EOA, pairwise order correctness), Temporal Grounding Accuracy (TGA, fraction of duration regions that mainly show their assigned event) and Boundary Transition Coherence (BTC, 1-5 rating per adjacent boundary, normalised to [0,1]).

### Claim
On the MEV test split (128 prompts x 5 random draws), Wan2.1-1.3B with MinT-style adaptation fine-tuned on MEV (MEV-Wan) scores EEA 0.61, EOA 0.45, TGA 0.60, BTC 0.64 under the Gemini 2.5 Pro MEV-Eval judge, versus 0.46, 0.33, 0.42, 0.50 for the identical adaptation fine-tuned on an equal-size UltraVideo-Long subset (Ultra-Wan), and above the strongest other baseline LongLive (0.47, 0.39, 0.46, 0.58).

### Claim Source
Table 2, page 8 (human-judged check on one fixed 128-prompt subset in Table 24, page 35)

### Metric
EEA, EOA, TGA, BTC in [0,1], higher is better, judged by Gemini 2.5 Pro; mean over five random 128-prompt draws from the MEV test split. No standard deviations or confidence intervals are reported.

### Comparison
MEV-Wan vs. Ultra-Wan (same backbone, adaptation and number of training videos, different training data/annotations); also vs. Wan2.1-1.3B and LongLive checkpoints without further fine-tuning

### Falsification Criterion
Retraining both models under the matched recipe and judging with MEV-Eval, MEV-Wan's advantage over Ultra-Wan shrinks to within draw-to-draw variation on EEA and TGA (e.g. a gap under about 0.05), or Ultra-Wan or LongLive matches or beats MEV-Wan on most of the four metrics.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=538x350 at 0x1CBE011CFE0>

### Image Kind
table

### Caption
Table 2: MEV-Eval event-centric generation results. Metrics are averaged over the same five random 128-prompt draws as Table 3.

### Arxiv Url
https://arxiv.org/abs/2610.38241

### Openreview Url
https://openreview.net/forum?id=blH6L8WmTv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.38241

###  Split
train

---

## Paper 944
### Arxiv Id
2610.38278

### Title
BudSplat: Feed-forward 3D Gaussian Splatting under a Rendering Budget

### Authors
['MUYU XU', 'Fangneng Zhan', 'Yu Wei', 'Ling Shao', 'Shijian Lu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Feed-forward 3D Gaussian Splatting predicts Gaussian primitives directly from images in one network pass instead of optimizing each scene. As the number of input views grows (tens of views), pipelines such as AnySplat and WorldMirror produce millions of Gaussians, because repeatedly observed smooth regions generate many redundant primitives, and rendering cost scales with the number of visible Gaussians. Simple pruning by opacity or confidence tends to keep large, stable, smooth regions and drop thin structures and boundaries that matter for perceived quality. The question is whether a feed-forward model can keep only a small fixed fraction of Gaussians without losing rendering quality.

### Method
BudSplat builds on an AnySplat-style pipeline: a pretrained VGGT backbone predicts dense points, confidences and image-aligned features from unposed views, and candidates are merged by spatial voxelization into Gaussians. Three additions are made. (1) A detail score per patch: tokens from VGGT layers {4, 11, 17, 23} pass through a rank-64 down-up projection, and the residual (token minus reconstruction) feeds a linear head; the score is trained with BCE against a target built from source-view rendering residuals and RGB/depth/normal gradients. (2) Importance-preserving voxel fusion: contributors in a voxel are weighted by softmax(1.0*confidence + 1.5*detail + 0.5*support prior). (3) Quality-aware pruning: each fused Gaussian is ranked by r = log(opacity + eps) + 1.0*D - 0.15*log(1 + voxel support), and the budget K = ceil(rho*M) is distributed over VGGT patch bins (base quota proportional to candidate count, rest by detail strength) and then filled by r within each bin. A soft gate with a straight-through hard mask makes this trainable.

Training: from VGGT weights, on a 0.7/0.3 mix of RealEstate10K and DL3DV, 8K steps, batch 1 per GPU on 8 H100s, 4-24 context views, 448x224 resolution, keep ratios sampled from {0.05, 0.10, 0.20, 0.40}. Evaluation uses a low-overlap stress test derived from the NoPoSplat protocol (endpoint view overlap < 30%, intermediate target views), with all methods on the same context/target views and rendered at 448x224. Baselines (GGN, AnySplat, WorldMirror, and posed VolSplat) use official implementations. #GS is the number of Gaussians used for rendering.

### Claim
On RE10K under the low-overlap protocol, BudSplat keeping 5% of fused Gaussians matches or beats AnySplat in PSNR and SSIM with 14-20x fewer Gaussians: 22.48 vs 21.72 PSNR (65K vs 1298K Gaussians) at 16 views, 23.08 vs 22.69 (97K vs 1363K) at 32 views, and 23.52 vs 23.48 (173K vs 3461K) at 72 views; LPIPS is slightly worse at 32 and 72 views.

### Claim Source
Table 1, page 8 (20/24/48-view results in Table 3, page 16)

### Metric
PSNR (higher better), SSIM (higher better), LPIPS (lower better) on target views, plus #GS (number of rendered Gaussians, lower better). Single numbers, no error bars, seeds or confidence intervals reported.

### Comparison
BudSplat at keep ratio 5% (and 40%) vs AnySplat, WorldMirror, GGN (unposed) and VolSplat (posed reference) on identical context/target views

### Falsification Criterion
Re-running on the RE10K low-overlap split at 16/32/72 views, BudSplat at rho = 5% has clearly lower PSNR than AnySplat (e.g. more than 0.3 dB below) at any view count, or its #GS is not at least ~10x smaller than AnySplat's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x711 at 0x1CBE011D1F0>

### Image Kind
table

### Caption
Table 1: Main quantitative comparison under increasing input views. We report PSNR, SSIM, LPIPS, and the number of rendered Gaussians (#GS). For our method, Oursρ denotes retaining a ρ-fraction of fused Gaussians after pruning. Pink and orange cells indicate the best and second-best results under each dataset and view setting, following the metric direction indicated by the arrows. OOM denotes out-of-memory during inference.

### Arxiv Url
https://arxiv.org/abs/2610.38278

### Openreview Url
https://openreview.net/forum?id=urqSXSQAnY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.38278

###  Split
train

---

## Paper 945
### Arxiv Id
2610.38694

### Title
Geometry Matters in Packed 3D Attention

### Authors
['Amil Khan', 'Anantajit Subrahmanya', 'B.S. Manjunath']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Transformers on 3D volumes (e.g. live-cell microscopy) patchify the volume and flatten it into a token sequence, which can be stored in raster, Morton (Z-order), block-contiguous or any other memory order for systems efficiency. If the positional mechanism is indexed by sequence position (learned absolute embeddings or 1D RoPE on the packed index), the model may learn the memory layout rather than the 3D geometry, so it breaks when the packing changes. The paper argues that for packed 3D fields, attention should be indexed by physical token-grid coordinates instead of memory order, and that this matters in particular for local-global attention that compresses distant context into block summaries.

### Method
PACK3D is a local-global attention operator: exact attention over a coordinate-defined local neighborhood, plus attention from every token to one summary per contiguous 3D block, with a learned tokenwise gate mixing the two branches. Its only positional mechanism is axial RoPE: queries and keys (not values) are rotated by R(c_i), where c_i = (z, y, x) is the token's 3D grid coordinate and the head dimension is split across the three axes. Keys are rotated before being averaged into block summaries, so query-to-summary logits remain a weighted sum of query-relative 3D displacements.

For the claim used here (Appendix C.2), the authors build a controlled synthetic 3D labeling task with a fixed geometric rule. Each positional mechanism (none, learned PE, packed-sequence RoPE indexed by sequence position, axial grid-coordinate RoPE) is trained on raster-packed tokens and then evaluated on the same physical task after changing only the memory order of the tokens (Morton, block-contiguous, random). Coordinates and labels are held fixed; only the packing changes. The metric is Dice of the predicted labels.

### Claim
On a synthetic 3D labeling task trained on raster packing, learned PE and packed-sequence RoPE both reach 1.000 Dice on the training layout but drop to 0.449 (Morton), 0.418 (block-contiguous) and 0.378 (random) under test-time repacking, below the 0.554 no-position baseline, while axial grid-coordinate RoPE keeps 1.000 Dice under every repacking.

### Claim Source
Table 9 (Appendix C.2), page 20; summarized in the abstract and contribution 4

### Metric
Dice of predicted labels on the synthetic task (higher is better); single values, no seeds or error bars reported

### Comparison
Axial grid-coordinate RoPE vs. learned positional embeddings, packed-sequence (1D index) RoPE and no positional encoding, all trained on raster packing and tested on raster, Morton, block-contiguous and random packings of the same tokens

### Falsification Criterion
Under an equivalent synthetic setup, either (a) axial grid-coordinate RoPE loses noticeable Dice under Morton, block-contiguous or random repacking, or (b) learned PE / packed-sequence RoPE, after fitting the raster layout, do not fall clearly below their raster-layout Dice (e.g. stay above the no-position baseline) under repacking.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x383 at 0x1CBE011D310>

### Image Kind
table

### Caption
Task-level synthetic repacking benchmark. Each model is trained on raster-packed tokens and evaluated on the same physical 3D labeling rule after changing only the token memory order. Sequence-indexed mechanisms solve the training layout and collapse under repacking — below the position-blind baseline — while axial grid-coordinate RoPE is invariant.

### Arxiv Url
https://arxiv.org/abs/2610.38694

### Openreview Url
https://openreview.net/forum?id=oLN3S4iIZn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.38694

###  Split
train

---

## Paper 946
### Arxiv Id
2610.39031

### Title
FairSplit: Decomposing the Embedding Space for Fair Classification

### Authors
['Andrii Shkabrii', 'Anna Beer', 'Ylli Sadikaj', 'Claudia Plant']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In-processing fair classification methods add a fairness objective during training so that a classifier's predictions depend less on a sensitive attribute such as gender or race, while keeping accuracy high. Most existing methods regularize the predictions directly and are designed only for binary targets with binary sensitive attributes. Real deployments often involve multiclass targets or sensitive attributes with more than two groups, such as intersectional groups like gender × age, and existing methods mostly cannot handle these settings.

### Method
FairSplit trains an encoder f(x) = z together with a binary mask b that splits the embedding into a Fair Space z_f = b ⊙ z and a Sensitive Space z_s = (1 − b) ⊙ z. Only z_f is fed to a linear classification head. The loss is cross-entropy + structural compression (λ_f times the within-class variance in z_f, plus λ_s times the within-sensitive-group variance in z_s) + ρ_f·HSIC(Z_f, S) − ρ_s·HSIC(Z_s, S), with a Gaussian-kernel HSIC. Training alternates two steps. First, Adam updates the network with the mask fixed. Second, the mask is updated in closed form: b_j = V_j^(s) / (V_j^(y) + V_j^(s)), where V^(y) and V^(s) are the per-dimension within-class and within-group variances. The mask is then smoothed with an EMA (α = 0.99) and binarized at 0.5, so the size of the Fair Space is learned rather than fixed.

For the COMPAS experiment, the data uses ProPublica preprocessing restricted to African-American and Caucasian defendants. The target is binary two-year recidivism, and the sensitive attribute is gender × age (≤25 vs. >25), which gives 4 groups with p_min = 0.05. The encoder is an MLP with hidden layers [512, 256, 64]. Training uses Adam with lr 1e-3, StepLR (step 50, γ = 0.1), 150 steps in total, batch size 1024, and a 50-step classification-only warm-up for every fairness method. All methods share the FFB protocol. Each method's hyperparameters are grid-searched, and the configuration with the lowest mean validation ΔDP among those reaching ≥95% of ERM's validation AP is selected. For FairSplit on COMPAS, that is λ_f = 0.01, λ_s = 0.2, ρ_f = 0.3, ρ_s = 0.005, σ = 2. For HSIC(Y, S), it is λ = 200, σ = 1. ABCC is the area between the per-group CDFs of predicted probabilities, maximized over pairs of groups.

### Claim
On COMPAS with a 4-group intersectional (gender × age) sensitive attribute, FairSplit attains ABCC 1.2 ± 0.4. This is below HSIC(Y, S) at 6.7 ± 0.7, AdvDebias at 13.9 ± 3.1 and ERM at 17.9 ± 1.8, while all methods keep ≥95% of ERM's validation AP (FairSplit test AP 66.8 vs. 67.9 for HSIC(Y, S)).

### Claim Source
Table 3, page 8

### Metric
ABCC (area between group-wise CDF curves of predicted probabilities, max over group pairs, in percent; lower is better), mean ± std over 5 seeds; test AP is reported as the utility check

### Comparison
FairSplit vs. HSIC(Y, S), AdvDebias and ERM, all with the same MLP encoder, training schedule and hyperparameter-selection rule (the other baselines are binary-only and cannot be run)

### Falsification Criterion
With the same protocol (≥95% of ERM's validation AP, lowest validation ΔDP selected), FairSplit's mean ABCC over 5 seeds is not clearly below HSIC(Y, S)'s, for example the gap is under about 2 points or within one seed std, or FairSplit only reaches low ABCC by falling below the 95%-of-ERM AP threshold.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x363 at 0x1CBE011D370>

### Image Kind
table

### Caption
Table 3: Performance on multiclass and intersectional settings. UTKFace-AR has a 3-class age target and 3 racial groups, with F1 as utility. COMPAS has a binary target and an intersectional gender × age attribute, with AP as utility. Methods restricted to binary targets or sensitive attributes are omitted (Table 1). As in Table 2, all configurations achieve at least 95% of ERM's validation utility, and bold and underline mark the best and second-best results. Results are averaged over 5 seeds. With more than two groups, ∆π is the largest base-rate gap over pairs of groups and classes.

### Arxiv Url
https://arxiv.org/abs/2610.39031

### Openreview Url
https://openreview.net/forum?id=wKZHeFrUHc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.39031

###  Split
train

---

## Paper 947
### Arxiv Id
2610.39160

### Title
CLaW: Codec-Guided Adaptive Latent Watermarking for Traceable Diffusion Image Generation

### Authors
['Huangchao Song', 'Lingyun Yu', 'Cong Li', 'Peiqi Jiang', 'Mingqi Fang', 'Hongtao Xie']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Text-to-image diffusion services increasingly need to trace a generated image back to the user who produced it, even after the image has been compressed, cropped, blurred or otherwise edited during redistribution. Existing watermarks either require retraining or fine-tuning the diffusion model, need slow diffusion inversion at detection time, perturb the initial noise so strongly that image fidelity drops, or (for post-hoc image watermarks such as RivaGAN) are fragile under image transformations. The paper targets multi-bit, user-specific watermarks that survive common transformations while keeping the image close to the unwatermarked generation.

### Method
CLaW first pretrains a watermark codec in the latent space of a frozen VAE, following AquaLoRA: a secret encoder Es maps a 48-bit payload b to an additive latent residual δs = Es(b), the watermarked image is Dvae(Evae(x0) + δs), and a secret decoder Ds recovers the bits after an augmentation layer (identity, JPEG simulation, crop-and-resize, Gaussian blur, Gaussian noise, color jitter). Loss: bitwise cross-entropy plus LPIPS (weight 5.0) and PRVL (weight 1.5) between VAE reconstruction and watermarked image. Trained on MS-COCO train at 512x512, AdamW lr 1e-3, weight decay 1e-4, batch 5, 40 epochs, StepLR (step 2, factor 0.8), warm-up with bit loss only. Es and Ds are then frozen.

At generation time the diffusion backbone (SD3.5-medium or FLUX.1-dev, 512x512, 50 FlowMatch-Euler steps, CFG 7.5, fp16) is untouched. The residual, scaled by the VAE scaling factor, is added to the noisy latent before each sampler update in the last 10% of steps (ρs, ρe = 0.9, 1.0) with a linear normalized schedule and α = 1.0. At each step in the window the current latent is VAE-decoded and passed through Ds; if the mean target-bit probability is below τ = 0.98 the gain is raised to clip(1 + 2.0·(τ − Pm), 0.75, 1.5). A terminal anchor 0.1·δ̄s is added to the final latent. Detection is one forward pass of Ds on the image; the decoded 48 bits are matched to the registry by maximum bit agreement, accepted only above a binomial false-positive threshold. Trace Acc. (Adv.) is trace accuracy after the post-generation attack suite (JPEG q=50, crop 0.8 + resize, blur r=3, Gaussian noise σ=25, brightness 1.5, 8 masks of ratio 0.18, 16 overlay strokes, adaptive noise 0.9).

### Claim
On SD3.5-medium, matching decoded 48-bit payloads against a registry of 10^6 users after common image attacks, CLaW reaches attacked trace accuracy 0.9649 vs. 0.8570 for RivaGAN and 0.4464 for DWT-DCT-SVD (0.9786 vs. 0.9001 at 10^5 users, 0.9861 vs. 0.9231 at 10^4), while clean trace accuracy is about 0.99-1.00 for all three.

### Claim Source
Table 5, page 9

### Metric
Trace accuracy (fraction of watermarked images attributed to the correct registered user under the binomial threshold), higher is better; '(Adv.)' is under the post-generation image-attack suite. Single run, no error bars reported.

### Comparison
CLaW vs. RivaGAN and DWT-DCT-SVD (the evaluated methods that decode explicit bit strings), same generated images/backbone, same 48-bit payloads and registries of 10^4, 10^5, 10^6 users

### Falsification Criterion
On SD3.5-medium with ~1,000 watermarked images and a 10^6-user registry, CLaW's attacked trace accuracy is not at least ~0.05 above RivaGAN's (e.g. CLaW below ~0.91 or RivaGAN above ~0.91), or CLaW's PSNR vs. the clean generation falls far below the reported ~41 dB at the stated settings.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x352 at 0x1CBE011D550>

### Image Kind
table

### Caption
Table 5: User-level traceability with increasing registry sizes. Trace accuracy is computed by matching each decoded 48-bit payload to a registry of candidate users. Higher is better.

### Arxiv Url
https://arxiv.org/abs/2610.39160

### Openreview Url
https://openreview.net/forum?id=nI6z2amVXh

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.39160

###  Split
train

---

## Paper 948
### Arxiv Id
2610.39293

### Title
Unlocking Any-Order Generation in Pretrained Autoregressive Image Models

### Authors
['Rishav Pramanik', 'Marco Pedersoli', 'Zhaozheng Yin']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Standard autoregressive (AR) image generators such as LlamaGen and RAR predict VQ image tokens in a fixed raster-scan order, so they cannot condition on non-contiguous context and cannot natively inpaint, outpaint or edit. Existing any-order generators (RandAR, MAR, discrete diffusion such as MaskGIT) are trained from scratch at roughly 3x the compute of raster-scan training, and discrete diffusion also gives up KV caching and AR serving stacks like vLLM. The paper asks whether an already-pretrained raster-scan AR model can instead be cheaply adapted into an any-order generator.

### Method
Starting from a released raster-scan checkpoint (LlamaGen-L/XL or RAR-L/XL), the authors continue training on ImageNet-1k with the any-order objective: each training example gets a token permutation sigma, tokens are reordered by sigma, and the positional encoding (RoPE for LlamaGen, learned absolute table for RAR) is indexed by the spatial position sigma(t) rather than the sequence step. Two additions are made. (1) Future-aware positional embeddings: a learned table E (zero-initialized for LlamaGen, loaded from the checkpoint for RAR, trained at 10x the base LR) whose row for the next target position sigma(t+1) is added to the input at step t, with a learned null embedding at the final step; this tells the causal model which position it is predicting. (2) An ordering curriculum: sigma is raster scan with probability 1-alpha and uniformly random with probability alpha, with alpha ramped linearly from 0 to 1 over the first S_ramp epochs (e.g. LlamaGen-L: 100 adaptation epochs, S_ramp = 25; LlamaGen-XL: 25 epochs, S_ramp = 10). Other hyperparameters match pretraining (AdamW, cosine decay, bf16).

For inpainting and outpainting, the observed tokens are placed first in the generation order and the remaining tokens are sampled sequentially with the same causal model and KV cache, with no task-specific training. Inpainting uses center masks; outpainting extends a centered 128x128 crop to 256x256. Baselines are released ImageNet checkpoints of MaskGIT (original cosine schedule and Halton schedule) and MAR-L, evaluated with the same masks and protocol. FID, IS, Precision and Recall are computed over the full image on 50,000 validation samples with TF-Inception.

### Claim
On ImageNet 256x256 with identical masks, the adapted AR model reaches inpainting FID 6.21 and outpainting FID 5.84, lower than MaskGIT with the Halton schedule (7.82 / 7.91), MaskGIT cosine (10.44 / 12.17) and MAR-L (6.63 / 6.86), without any inpainting or outpainting training.

### Claim Source
Table 3, page 8

### Metric
FID over the full image on 50,000 ImageNet validation samples, TF-Inception (lower is better); IS, Precision, Recall also reported. No error bars or seed variation are reported (single run).

### Comparison
Adapted any-order AR model ('Ours') vs. MaskGIT (cosine), MaskGIT (Halton) and MAR-L, all from released checkpoints, same masks and evaluation protocol

### Falsification Criterion
With the released adapted checkpoint and the same center-mask / centered-128x128-crop protocol, the adapted model's inpainting or outpainting FID is not lower than MaskGIT (Halton)'s, or the margin shrinks to well under 1 FID. Beating MAR-L is the secondary part of the claim; a reversal of a few tenths of FID would be consistent with the authors' own 'competitive' wording.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x327 at 0x1CBE011D670>

### Image Kind
table

### Caption
Table 3: Inpainting and outpainting on ImageNet 256 × 256, evaluated on 50,000 samples with TF-Inception. Inpainting uses center masks; outpainting extends a centered 128 × 128 crop to full resolution. Lower is better for FID; higher for IS, Precision, Recall.

### Arxiv Url
https://arxiv.org/abs/2610.39293

### Openreview Url
https://openreview.net/forum?id=UVG9WWadYE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.39293

###  Split
train

---

## Paper 949
### Arxiv Id
2610.39399

### Title
ACD-GS: Asymmetric Curvature-aware Densification for 3D Gaussian Splatting

### Authors
['Houqiang Zhong', 'Tianchi Zhu', 'Qiang Hu', 'Xiaoyun Zhang', 'Li Song', 'Wenjun Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
3D Gaussian Splatting (3DGS) represents a scene as millions of anisotropic Gaussians optimized for novel view synthesis. During training, Gaussians are cloned or split whenever their accumulated screen-space positional gradient exceeds a fixed threshold. This first-order signal does not tell real geometric edges apart from texture or noisy residuals, so the method creates many redundant primitives, which increases storage, memory and training time. Earlier density-control variants (AbsGS, Pixel-GS, GDAGS) change the gradient statistic but still rely on single-view first-order signals.

### Method
ACD-GS replaces the densification step of 3DGS. From the rendered depth map it computes the absolute discrete Laplacian, clips it at mean + 3 std, normalizes it, and soft-thresholds it (tau = 0.15) into an edge-confidence map E. Each Gaussian samples E at its projected center (e_i), and its gradient is modulated asymmetrically: g_clone = g(1 - 0.8 e_i) and g_split = g(1 + 1.5 e_i), so cloning is suppressed and splitting promoted near depth discontinuities.

Before each densification step, K = 8 training views are rendered and their mean absolute RGB residuals are binarized. A Gaussian becomes a densification candidate only if the fraction of valid views in which its projected center lands on a high-residual pixel is at least tau_mv. The densification threshold is adaptive: it caps the number of densified Gaussians at 0.8% of the current count (top-10% fallback, lower-bounded by 0.8 x the base threshold). The opacity-pruning threshold is annealed linearly from alpha_min to alpha_max over training. Density control runs every 100 iterations from iteration 600 to the end of 30K iterations on one RTX 5090.

### Claim
On Tanks & Temples (Train, Truck; 30K iterations), ACD-GS ends with a mean of 0.64M Gaussians and 150.4 MB, against 1.35M / 319.5 MB for GDAGS (the most compact baseline) and 1.58M / 373.1 MB for vanilla 3DGS (a reduction of 53-60%), while its mean PSNR (23.37 dB) is within 0.4 dB of both (GDAGS 23.51, 3DGS 23.76).

### Claim Source
Table A6 (Appendix B), page 21; summarized in Table 3, page 8

### Metric
Final Gaussian count (M) and storage (MB), lower is better; test-view PSNR (dB), higher is better. Single runs, no error bars (the paper's checklist states that it reports no error bars or significance tests).

### Comparison
ACD-GS vs. GDAGS, AbsGS, 3DGS, Mip-Splatting, Pixel-GS and Mini-Splatting, all trained 30K iterations on the same scenes and GPU; GDAGS (smallest baseline) and vanilla 3DGS are the key comparisons

### Falsification Criterion
Re-training on Train and Truck, ACD-GS does not use at least ~40% fewer Gaussians (or less storage) than GDAGS/3DGS trained under the same setup, or its mean PSNR falls more than ~0.5 dB below 3DGS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1033x719 at 0x1CBE011D7C0>

### Image Kind
table

### Caption
Table A6: Per-scene quality and efficiency on Tanks & Temples.

### Arxiv Url
https://arxiv.org/abs/2610.39399

### Openreview Url
https://openreview.net/forum?id=kkbCZPoC5n

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.39399

###  Split
train

---

## Paper 950
### Arxiv Id
2610.39435

### Title
Verifiable LLM-Guided Focal SMT Solving for Quantified Arrays

### Authors
['Kunhang Lv', 'Rui Han', 'Fuqi Jia', 'Yuhang Dong', 'Feifei Ma', 'Jian Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
SMT solvers are central to software verification, but formulas that combine arrays with quantifiers are undecidable in general and often defeat standard quantifier-instantiation heuristics (E-matching, MBQI). This happens when the ground term needed to instantiate a quantifier, or the case split that makes the problem easy, is hidden behind auxiliary variables, guards and nested store/select terms. LLMs can often spot such semantic structure, but their outputs cannot be trusted as proofs, so the question is whether an LLM can guide a solver through an interface where the solver still certifies every answer.

### Method
LinguaArray preprocesses a formula F into negation normal form with shortened identifiers (F'), then runs up to R = 10 rounds, each with two branches. UNSAT branch: the LLM proposes an Instantiation Focus Set (ground witness terms for universally quantified variables); positive universals in F' are replaced by the finite conjunction of their instances, and if the backend solver says this over-approximation is unsat, F is unsat. SAT branch: the LLM proposes a Constraint Focus Set (ground constraints such as i != j or array-cell assignments) that is conjoined to F'; if the solver finds this under-approximation sat, F is sat (an unsat result is accepted only after checking F' => c for every added constraint). Proposals that use unknown symbols or fail sort checking are discarded; failed proposals are fed back to the LLM in later rounds. When the rounds are exhausted, the backend solver runs on the original F for the remaining time. Every run has a 1200 s end-to-end timeout that includes LLM latency.

Benchmark: 1015 quantified-array instances from SMT-COMP 2025 / SMT-LIB (ABV 400 and ALIA 400 sampled uniformly with seed 42; all of ABVFP 60, ABVFPLRA 77, ANIA 78). Backends: Z3 4.15.0 (default) and CVC5 1.3.2 (tuned flags). LLM: DeepSeek-V3.2-chat at temperature 0. Controls run through the same harness with the same budget: Harness-only (empty focus sets) and Randomized (IFS witnesses sampled uniformly from well-typed ground subterms of F' by sort; CFS built from random well-typed atomic equalities, disequalities and order relations, resampled each round).

### Claim
On 1015 SMT-LIB quantified-array instances with a 1200 s end-to-end timeout, LinguaArray with Z3 and DeepSeek-V3.2 solves 701 instances (69.06%), versus 436 (42.96%) for the same harness with a randomized proposer, 143 for the harness with empty focus sets, and 141 for plain Z3.

### Claim Source
Table 1, page 7

### Metric
Number of instances solved (sat or unsat, solver-certified) within 1200 s, higher is better. Single run per configuration; no error bars in Table 1. Appendix D.1 reports 3 runs with the successor model DeepSeek-V4-Flash + Z3: 689.7 +/- 4.0 solved (sample std).

### Comparison
LinguaArray (Z3) vs. Randomized (Z3), Harness-only (Z3) and plain Z3; the same comparison with CVC5 as backend (659 vs. 445 vs. 322 vs. 321).

### Falsification Criterion
With the released code, Z3 4.15.0, a DeepSeek chat model at temperature 0 and the same 1015 instances and 1200 s budget, LinguaArray (Z3) solves no more than about 100 instances more than the randomized-proposer control (e.g. under ~540 vs. ~436), or the randomized control alone already reaches LinguaArray's count.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x366 at 0x1CBE011D8E0>

### Image Kind
table

### Caption
Table 1: Results on five logics with a 1200s timeout (including LLM latency). LinguaArray uses DeepSeek-V3.2-chat. For each logic, we report #SAT / #UNSAT and success rate (SR).

### Arxiv Url
https://arxiv.org/abs/2610.39435

### Openreview Url
https://openreview.net/forum?id=xKdsfTFSJo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.39435

###  Split
train

---
