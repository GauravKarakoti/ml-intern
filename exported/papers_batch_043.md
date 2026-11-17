# NeurIPS 2026 Papers — Batch 43

## Paper 421
### Arxiv Id
2605.12938

### Title
CRePE: Curved Ray Expectation Positional Encoding for Unified-Camera-Controlled Video Generation

### Authors
['Seonghyun Jin', 'youngmin Kim', 'Sunwoo Park', 'Jong Chul Ye']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Camera-conditioned video generation asks a video diffusion model to follow a given camera trajectory and lens. Recent methods put the camera geometry into the attention positional encoding. UCPE encodes each token's viewing ray under the Unified Camera Model (UCM), so it can handle wide-angle and fisheye lenses, but a ray alone does not say where along it the scene content lies. RayRoPE adds a depth interval along the ray but assumes a pinhole camera. CRePE combines the two: a positional encoding that is aware of depth along the ray and works with non-pinhole lenses.

### Method
CRePE starts from a frozen Wan2.1-T2V-1.3B DiT with a UCPE-style camera adapter. A shared geometry head predicts, for each key token, a log radial-distance centre mu and half-width |sigma|, treated as a uniform distribution over log radial distance. K = 5 evenly spaced breakpoints in log radius are lifted along the source token's UCM ray, transformed into the query camera, and projected through the query UCM. The expected RoPE phasor along this curved projected path is computed by analytically integrating each piecewise-linear segment (Eq. 3). The resulting rotary coefficients modulate Q, K, V and the output in a geometric attention branch, but only in the middle 10 DiT blocks (11-20). The other blocks keep UCPE's relative-ray modulation.

The geometry head gets auxiliary supervision from pseudo radial-distance maps from UniK3D (validity-filtered, 20 m far-field cut, per-clip normalised, uncertainty-weighted L1 loss, lambda_rad = 1e-3). The pseudo maps are not used at inference. The adapter is trained for 10K AdamW steps on the PanShot train split with the backbone frozen. Baselines are UCPE (same backbone and adapter interface, without CRePE or radial supervision) and ReCamMaster. Camera control is measured by recovering relative pose from the generated videos with ViPE (frame stride 1) and computing CamMC, following UCPE.

### Claim
On the 340-clip PanShot test split (pose stride 1), CRePE has lower camera-motion error (CamMC) than the matched UCPE adapter: 15.33 vs. 18.50 on pinhole clips and 19.02 vs. 20.60 on non-pinhole clips (overall 18.15 vs. 21.87, Table 7). It also has lower lens-distortion errors (k1 0.157 vs. 0.183, k2 0.116 vs. 0.154 on non-pinhole clips).

### Claim Source
Table 2, page 7 (overall numbers in Table 7, page 18)

### Metric
CamMC (camera-motion consistency error from ViPE-recovered poses; lower is better). k1/k2 are radial-distortion coefficient errors from GeoCalib (lower is better). Single-run point estimates with no error bars or seeds reported.

### Comparison
CRePE (K = 5, middle 10 blocks, UniK3D-supervised, 10K steps) vs. UCPE (same Wan2.1-1.3B backbone and adapter, no CRePE) and ReCamMaster, on the pinhole and non-pinhole subsets of the PanShot test split

### Falsification Criterion
With matched training budget and evaluation protocol, CRePE's CamMC is not lower than UCPE's on the pinhole subset or on the overall test split, or the gap shrinks to within the variation seen across re-runs with different seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x444 at 0x1CBD1EDD9D0>

### Image Kind
table

### Caption
Table 2: Pinhole and non-pinhole camera-generation comparison (340 PanShot test clips; pose stride 1). We report representative metrics across pose control, text/image alignment, lens distortion, orientation, and VBench quality. Non-pinhole and pinhole subsets are grouped by rows for readability. CRePE consistently improves over UCPE and ReCamMaster on the representative camera-control, geometry-aware, and VBench quality metrics.

### Arxiv Url
https://arxiv.org/abs/2605.12938

### Openreview Url
https://openreview.net/forum?id=msKXlv69Pt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12938

###  Split
train

---

## Paper 422
### Arxiv Id
2605.12940

### Title
The Expressivity Boundary of Probabilistic Circuits: A Comparison with Large Language Models

### Authors
['Zhiyu Zhao', 'Xuejie Liu', 'Muhan Zhang', 'Anji Liu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Probabilistic circuits (PCs) are generative models that allow exact marginal and conditional inference, but they still fall well short of Transformers at language modeling. The paper looks at both models as autoregressive context encoders and identifies two bottlenecks. The first is the output layer: PCs mix distributions in probability space, while Transformers project in logit space. The second is context encoding: a structured-decomposable PC fixes, through its vtree, which groups of variables can interact, whereas attention routes information differently for each input. The theory (Theorem 1 and Proposition 1) says such a PC can match Transformer separation rank only on partitions aligned with its vtree.

### Method
Two synthetic autoregressive datasets of length-N sequences with tokens drawn uniformly from a vocabulary of size V. Local-copy ('Adjacent Data'): x = (a1, a1, a2, a2, ..., a_{N/2}, a_{N/2}), loss over all positions. Induction-style prefix-copy ('Distant Data'): x = (a1..a_{N/2}, a1..a_{N/2}), loss only on the second half. Both are evaluated by token-level NLL on held-out data.

The PC is a structured-decomposable circuit over a balanced binary vtree: log2 N stages of a sum layer followed by a product layer that merges adjacent tree positions, C channels per node, categorical leaves, and a final root sum. Only the leaf permutation changes. The standard layout uses the identity order, so adjacent tokens are siblings. The shifted-induction layout makes position k and position N/2 + k siblings and orders the pairs by bit-reversal. Next-token conditionals come from exact marginalization over future positions. The baseline is a causal Transformer with 5 layers, 4 heads, hidden size 256, context 32, about 4.09M parameters, trained on the same next-token objective.

### Claim
With architecture fixed and only the vtree leaf order changed, a structured-decomposable PC whose vtree matches the data reaches NLL near the Transformer (3.158 vs 3.018 on local-copy; 3.144 vs 3.018 on prefix-copy). With the mismatched vtree, NLL rises by about 3.1 nats (6.283 and 6.297), while all stds are at most 0.002.

### Claim Source
Table 1, page 7

### Metric
held-out token-level NLL in nats (lower is better), mean ± std (the paper does not state the number of seeds)

### Comparison
Same PC architecture with the standard (local-aligned) vtree layout vs. the shifted-induction (copy-aligned) layout, each evaluated on the dataset it matches and the one it does not, with a causal Transformer as reference

### Falsification Criterion
The claim fails if, on either dataset, the mismatched-layout PC's NLL is not substantially higher than the matched-layout PC's (for example, a gap under 1 nat or within seed noise), or if the matched-layout PC is not close to the Transformer (for example, more than about 0.5 nats worse).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x333 at 0x1CBD1EDDA30>

### Image Kind
table

### Caption
Table 1: Performance of structured-decomposable PCs with two different vtree layouts and a Transformer baseline on the local-copy and induction-style prefix-copy datasets. The standard layout is aligned with local dependencies and the shifted-induction layout is aligned with nonlocal prefix-copy dependencies. A matched layout achieves performance close to the Transformer, while a mismatched layout degrades substantially, consistent with Theorem 1 and Proposition 1.

### Arxiv Url
https://arxiv.org/abs/2605.12940

### Openreview Url
https://openreview.net/forum?id=8fmVgVtzrZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12940

###  Split
train

---

## Paper 423
### Arxiv Id
2605.12978

### Title
Useful Memories Become Faulty When Continuously Updated by LLMs

### Authors
['Dylan Zhang', 'Yanshan Lin', 'Zhengkun Wu', 'Yihang Sun', 'Bingxuan Li', 'Dianqi Li', 'Hao Peng']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Agentic-memory systems such as CLIN, Agent Workflow Memory, Dynamic Cheatsheet and ACE let an LLM agent rewrite its past trajectories into a textual memory bank that it updates after every interaction, promising self-improving agents without weight updates. These designs implicitly assume that each consolidation step is at worst neutral. The paper tests that assumption in settings where the input experience is useful by construction (problems the model already solves, or ground-truth solutions), so any loss in performance can be attributed to the consolidation step itself rather than to bad trajectories.

### Method
ARC-AGI Stream is a synthetic testbed built on the ARCGEN generator with a known task-family taxonomy (following ConceptARC) and programmatic ground-truth solutions. In the in-distribution regression experiment (Fig. 2 / §4.1), GPT-5.4 streams problems together with their ground-truth solutions (GT regime) through a Stream consolidation loop that updates a textual memory after each problem; the model is then evaluated, with the consolidated memory in context, on the same problems it had been consolidating. The paper does not spell out the Table 2 protocol separately: it is presented as a ten-run repetition of that experiment on an expanded task set, and 'epoch' appears to correspond to the refresh rounds R of Fig. 2 (passes over the stream). Whether raw episodes persist (Force vs. Auto control loop) is not stated for this table.

The task set for Table 2 is every ARC-AGI Stream task that GPT-5.4 solves at least 50% of the time without memory across ten runs (33 tasks). The whole pipeline (consolidation plus evaluation) is repeated ten times end-to-end. pass@1 is reported as mean ± std over the ten runs and pass@10 as the fraction of the 33 tasks solved in at least one of the ten runs.

### Claim
On the 33 ARC-AGI Stream tasks GPT-5.4 can solve without memory, consolidating ground-truth solutions into a streamed textual memory lowers pass@1 from 58.5 ± 5.4 (no memory) to 38.5 ± 5.3 after 10 consolidation epochs, and pass@10 coverage from 33/33 to 20/33.

### Claim Source
Table 2, page 6 (also Table 20, page 74)

### Metric
pass@1 accuracy (%) on the 33 tasks, higher is better, mean ± std over ten end-to-end runs; pass@10 = share of tasks solved in at least one of ten runs (no error bar)

### Comparison
No-memory GPT-5.4 vs. GPT-5.4 with streamed consolidated memory after epoch 1 and after epoch 10, same 33 tasks

### Falsification Criterion
With the same task set and consolidation procedure, epoch-10 consolidated-memory pass@1 is within about one run-to-run std (~5 points) of the no-memory baseline, or pass@10 coverage stays near 33/33.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1436x375 at 0x1CBD1EDDB20>

### Image Kind
table

### Caption
Table 2: The regression is not sampling noise, and it shows up as lost coverage. Over ten end-to-end runs on the 33 tasks solvable without memory, consolidated memory leaves a third of them unsolved by epoch 1 and 40% by epoch 10 (pass@10), while mean accuracy falls from 58.5 to 38.5. The headline 100% → 54% in-distribution regression thus survives repetition and an expanded task set.

### Arxiv Url
https://arxiv.org/abs/2605.12978

### Openreview Url
https://openreview.net/forum?id=vagovELSsT

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.12978

###  Split
train

---

## Paper 424
### Arxiv Id
2605.13027

### Title
PRISM: Prior Rectification and Uncertainty-Aware Structure Modeling for Diffusion-Based Text Image Super-Resolution

### Authors
['Zihang Xu', 'Xiaoyang Liu', '郑 陈', 'Yulun Zhang', 'Xiaokang Yang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Text image super-resolution (Text-SR) restores high-resolution text-line images from degraded low-resolution inputs. Unlike generic super-resolution, a small error in a stroke can change which character is read, especially for dense scripts such as Chinese. Recent diffusion-based Text-SR methods produce sharp outputs, but they take their text conditioning from the degraded input, which can be wrong under heavy degradation. They are also slow because they need many sampling steps (e.g. 200 for DiffTSR, 50 for TeReDiff).

### Method
PRISM is a one-step restoration model built on Stable Diffusion 2.1-base with a rank-16 LoRA on the UNet and a fixed timestep of 399. FMPR (Flow-Matching Prior Rectification) is trained in two stages of 100K iterations each. First, a prior encoder sees the concatenated LQ and HQ VAE latents and produces a 'privileged' token embedding c*, which serves as the cross-attention key/value for warming up the one-step backbone. Second, an LQ-only prior encoder produces c_l, and a velocity field is trained by flow matching on the straight path from c_l to c*. It is integrated with K = 16 Euler steps to give the recovered prior ĉ, which conditions the backbone at inference. The first stage uses L1 + LPIPS on the image. The second stage, in which the backbone (initialized from the first-stage backbone) is further adapted with ĉ, adds an L1 loss between ĉ and c*.

SURE (Structure-guided Uncertainty-aware Residual Encoder) is then trained for 50K iterations with FMPR and the backbone frozen. A spatial cue extractor predicts the mean and log-variance of a structural cue, which is sampled by reparameterization and decoded to an edge map supervised by a Sobel map of the HQ image, with a KL penalty to N(0, I). A residual encoder, initialized from the UNet encoder, takes (z_l, ĉ, cue) and injects residuals into the UNet skip connections. Training data is BTL-train: 80K of the 100K BTL pairs (BTL = 50K filtered real Chinese/English crops from CTR and SA-Text plus 50K synthetic text lines, with LQ inputs from BSRGAN/Real-ESRGAN degradation pipelines; the other 20K pairs form BTL-test). RealCE-val (1,037 pairs after the authors' filtering and annotation fixes) tests real-world generalization. OCR ACC and NED use PP-OCRv5.

### Claim
On real-world RealCE-val at ×4, PRISM (trained only on BTL-train) reaches OCR accuracy 65.19% and FID 47.83. The strongest retrained baseline, MARCONet, gets 60.62% and 74.52, and DiffTSR gets 54.00% and 74.94.

### Claim Source
Table 1(b), page 7

### Metric
OCR accuracy (ACC) computed with PP-OCRv5 as the recognizer (higher is better) and FID (lower is better); PSNR, LPIPS and NED also reported. Single run, no error bars or seeds reported.

### Comparison
PRISM vs. TSRN, TBSRN, TATT, MARCONet, DiffTSR, StyleSRN, TeReDiff, all retrained or fine-tuned on BTL-train following their official settings, evaluated on the same 1,037 RealCE-val pairs.

### Falsification Criterion
With PRISM and MARCONet trained on the same BTL-train data and evaluated on RealCE-val ×4 with PP-OCRv5, PRISM's ACC lead over MARCONet is under about 1 point, or its FID is not clearly lower than both MARCONet and DiffTSR (e.g. within ~5 FID).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x772 at 0x1CBD1EDDCD0>

### Image Kind
table

### Caption
Table 1: Quantitative comparison on BTL-test and RealCE-val under ×2 and ×4 text image super-resolution. Best and second-best results are shown in bold and underlined, respectively.

### Arxiv Url
https://arxiv.org/abs/2605.13027

### Openreview Url
https://openreview.net/forum?id=X9LUYLbbp6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13027

###  Split
train

---

## Paper 425
### Arxiv Id
2605.13041

### Title
EgoForce: Robust Online Egocentric Motion Reconstruction via Diffusion Forcing

### Authors
['Inwoo Hwang', 'Donggeun Lim', 'Hojun Jang', 'Young Min Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
AR glasses and embodied agents record egocentric data that gives the wearer's head pose and, only when the hands are in view, the wrist poses. Reconstructing full-body motion from these sparse, noisy signals is needed for AR/VR and assistive applications, and those applications need it online: each frame has to be estimated from past and current observations only. Existing online methods are deterministic causal transformers that cope poorly with missing or corrupted inputs, while diffusion-based methods handle uncertainty well but denoise whole fixed-length windows offline or autoregressively, which is slow and produces discontinuities where windows are stitched together.

### Method
EgoForce applies Diffusion Forcing to motion: a denoiser is trained on 25-frame windows (h = 5 history frames, the current frame, f = 19 future frames) where each frame gets an independently sampled noise level k ~ U{0..K}, K = 100. Observed quantities (past generated poses, the current head pose and visible wrist poses) are injected into the noisy window through a binary visibility mask that is concatenated to the input, and DINOv2 image features from past and current egocentric frames are fused via cross-attention. The model predicts the clean window under an L2 loss. Poses are 22 joints plus a device reference point in global translation + 6D rotation, in a head-centric canonical frame, plus foot contacts.

At inference the window slides forward one frame at a time. Future frames carry a noise level rising linearly with distance (k_{t+i} = i * K/(f+1)), so each new step only needs to remove dK = 5 diffusion steps: the current frame becomes clean, future frames are partially refined and a new pure-noise frame is appended. A small noise level (n = 2) is re-injected into history frames for stability. Baselines (AvatarJLM, RPM, a re-implemented HMD2, EgoAllo, UniEgoMotion) are trained on the same EE4D-Motion data (10 FPS); offline baselines use 80-frame windows that are stitched. Metrics are computed on full sequences.

### Claim
On EE4D-Motion under strict online (causal) inference, EgoForce reaches full-body MPJPE 0.073 m and MPJRE-F 0.138, versus 0.115 m / 0.364 for RPM and 0.127 m / 0.245 for HMD2 (the best online baselines), and also beats the offline UniEgoMotion (0.091 m / 0.497), at 0.08 s per-frame latency.

### Claim Source
Table 1, page 8

### Metric
MPJPE in metres (lower is better) and MPJRE-F (rotation error, Frobenius norm, lower is better); also semantic similarity (TMR, higher), FID (lower), peak jerk and area under jerk. No ± reported; single numbers with no seeds or intervals.

### Comparison
EgoForce (online) vs. online baselines AvatarJLM, RPM, HMD2† and offline baselines EgoAllo, UniEgoMotion, all trained and evaluated on EE4D-Motion

### Falsification Criterion
Retraining EgoForce and RPM (or HMD2) on EE4D-Motion with the same splits, EgoForce's MPJPE is not clearly below the best online baseline (e.g. the gap shrinks to within run-to-run variation across seeds, or EgoForce MPJPE is above ~0.10 m), or EgoForce does not beat UniEgoMotion on MPJPE.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x516 at 0x1CBD1EDDDF0>

### Image Kind
table

### Caption
Table 1: Quantitative egocentric motion reconstruction results on the EE4D-Motion dataset, comparing online and offline baselines. Our method achieves state-of-the-art performance under strict online causal constraints. Best values are highlighted in blue and second-best values in red. † denotes our adapted re-implementation because the official code is not publicly available.

### Arxiv Url
https://arxiv.org/abs/2605.13041

### Openreview Url
https://openreview.net/forum?id=fS4wDYJZpa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13041

###  Split
train

---

## Paper 426
### Arxiv Id
2605.13063

### Title
Ergodic Trajectory Design by Learned Pushforward Maps: Provable Coverage via Conditional Flow Matching

### Authors
['Ehsan Aghazadeh', 'Masoud Malekzadeh', 'Ahmad Ghasemi', 'Hossein Pishro-Nik']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Ergodic coverage asks for a continuous trajectory whose long-run time-averaged occupancy matches a prescribed spatial density, for example a UAV that should spend time over a city in proportion to user demand. The trajectory must also respect operational limits such as no-fly zones and energy budgets. Existing approaches either re-optimize each trajectory online (spectral/Fourier ergodic control, per-query flow-matching control), which costs time for every target and agent, or use analytical constructions such as time-warping. Those constructions are provably convergent, but they must be re-derived for each new target or constraint and have no way to add penalties.

### Method
A latent trajectory z(t) on the annulus δ ≤ ||z|| ≤ 1 runs radial out-and-back cycles along i.i.d. uniformly random directions, with radial profile r(s) = sqrt(δ² + (1 − δ²)s), so its occupancy is exactly uniform on the annulus. A map G_θ is learned offline with optimal-transport conditional flow matching (OT-CFM). An MLP velocity field v_θ(s, y) is trained on Sinkhorn-coupled minibatch pairs (uniform-annulus sample, target-density sample) with the loss ||v_θ(s, y_s) − (x1 − z0)||², where y_s = (1 − s)z0 + s·x1. G_θ is the time-1 RK4 flow of v_θ, and the flown trajectory is x(t) = G_θ(z(t)). Constraints enter as additive penalties. For a no-fly-zone (NFZ) disc with centre c and radius r_nfz, the '+NFZ' variant adds λ_nfz · E_z[max(0, r_nfz − ||G_θ(z) − c||)²] to the CFM loss.

Milano setup (Appendix F): the target density is the Milan telecom grid (100×100 cells, Nov–Dec 2013). All five channels are summed, averaged over time, Gaussian-smoothed with σ = 1.5 cells, floored at 1e-12 and normalised on [−1, 1]². v_θ is a 12-layer, 256-wide SiLU MLP (~920K parameters), trained with Adam (lr 2e-3, cosine schedule) for 3000 epochs at batch size 2048, with Sinkhorn ε = 1e-2 and δ = 0.05. Trajectories use 128 cycles × 200 points and 30 RK4 inference steps. λ_nfz = 5 was chosen from {0.5, 5, 50, 500, 5000} in a single-seed sweep. Coverage ρ is the Pearson correlation between the target density and the trajectory's achieved occupancy on a grid. NFZ frac is the percentage of trajectory points inside any NFZ disc. Baselines are time-warping (Malekzadeh et al.), static OT, SAC, TOES and two FMEC variants (Sun et al.), all evaluated under the same two NFZ configurations: one disc (1D), or four disjoint discs (MD).

### Claim
On the Milano UAV-coverage target with a single no-fly disc, OT-CFM +NFZ reaches Pearson coverage ρ = 0.865 ± 0.001 with 0.011 ± 0.010% of trajectory points inside the no-fly zone, versus ρ = 0.690 ± 0.04 and 9.11 ± 1.4% for the time-warping baseline, the strongest baseline on coverage.

### Claim Source
Table 1, page 7

### Metric
Pearson ρ between target and achieved occupancy density (higher is better) and NFZ frac, the % of trajectory points inside an NFZ (lower is better); mean ± std over 3 seeds

### Comparison
OT-CFM +NFZ (proposed, with NFZ penalty) vs. time-warping [9], static OT, SAC, TOES, FMEC-Stein, FMEC-Sinkhorn, and unconstrained OT-CFM, on the Milano single-disc (1D) configuration

### Falsification Criterion
Re-running both methods on the Milano 1D configuration gives a coverage ρ for time-warping within the combined seed std of OT-CFM +NFZ (or higher), or OT-CFM +NFZ's NFZ violation fraction is not clearly below time-warping's (e.g. not below about 1%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x600 at 0x1CBD1EDDE50>

### Image Kind
table

### Caption
Table 1: Headline metrics on Milano under two no-fly configurations: single-disc (1D) and multi-disc (MD). Mean±std over 3 seeds; best per column among coverage-competitive methods (ρ ≥ 0.5); ‡ achieves low violation at degraded coverage. Full coverage, energy, and NFZ tables in Appendix N.1. († Low P̄ and zero NFZ frac are artifacts of degenerate coverage (ρ ≤ 0.29).)

### Arxiv Url
https://arxiv.org/abs/2605.13063

### Openreview Url
https://openreview.net/forum?id=xKCytZZNNd

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13063

###  Split
train

---

## Paper 427
### Arxiv Id
2605.13122

### Title
Early Semantic Grounding in Image Editing Models for Zero-Shot Referring Image Segmentation

### Authors
['Jingxuan He', 'Xiyu Wang', 'Yunke Wang', 'Mengyu Zheng', 'Chang Xu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Referring image segmentation (RIS) asks for a pixel mask of the object described by a natural-language expression (e.g. 'kid on left in blue'). Zero-shot RIS avoids pixel-level annotations, and most existing zero-shot methods combine SAM mask proposals with CLIP-based mask selection, sometimes adding linguistic preprocessing. Instruction-based image editing models must work out where to apply an edit such as 'remove the kid on the left', so they implicitly perform language-conditioned grounding. This paper asks whether that grounding can be read out of a pretrained editor's internal representations and used directly as a segmentation, without training and without SAM.

### Method
Each referring expression is turned into an editing instruction by prepending 'Remove', then rewritten by Step1X-Edit's built-in instruction-refinement pipeline (told to keep the meaning). The image and instruction are passed through the editor's MM-DiT for a single denoising step at t = 0; no image is generated. Attention-based region proposal: the image-to-prompt attention submatrix for the clean reference-image tokens is summed over prompt tokens and over all DiT blocks to give a coarse attention map; the image-to-image attention submatrix is row-normalized into a transition matrix and applied to the image-to-prompt attention (affinity propagation) before aggregation, giving a refined attention map (min-max normalized).

Feature-based semantic localization: the refined attention map is thresholded at τ = 0.8 to give a high-confidence mask. The multi-modal self-attention (MMSA) output features of the clean image tokens at t' = 0 in block l' = 40 of 57 (Step1X-Edit) are L2-normalized, foreground and background prototypes are formed by masked average pooling, the feature map is upsampled to image resolution, and each pixel is assigned to whichever prototype has higher cosine similarity. For Table A4 the authors also run Global-Local and HybridGL on the same refined expressions (with the 'remove' directive stripped) and on the original expressions. Metrics are oIoU (cumulative intersection over cumulative union) and mIoU (mean per-sample IoU) on the val splits of RefCOCO, RefCOCO+ and RefCOCOg.

### Claim
With the same Step1X-Edit-refined referring expressions, the training-free Step1X-Edit (12B) method reaches oIoU 53.94 / 44.38 / 51.23 on the RefCOCO / RefCOCO+ / RefCOCOg val splits, vs. 44.14 / 38.53 / 43.74 for HybridGL, a margin of 9.80 / 5.85 / 7.49 oIoU points.

### Claim Source
Table A4, page 17

### Metric
oIoU (higher is better) on val splits; mIoU also reported. Single deterministic run, no error bars or seeds reported.

### Comparison
Ours (Step1X-Edit, single step at t = 0, ARP + FSL) vs. HybridGL and Global-Local, all using the same refined expressions; also all three using the original expressions

### Falsification Criterion
Re-running the pipeline with Step1X-Edit on the val splits gives an oIoU advantage over HybridGL (run on the same refined expressions) of under ~3 points on any of the three datasets, or no advantage at all.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x344 at 0x1CBD1EDDF40>

### Image Kind
table

### Caption
Table A4: Impact of editing instruction refinement. We compare our method against Global-Local [53] and HybridGL [25] using both the original and refined referring expressions.

### Arxiv Url
https://arxiv.org/abs/2605.13122

### Openreview Url
https://openreview.net/forum?id=ShIHKjhGRF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13122

###  Split
train

---

## Paper 428
### Arxiv Id
2605.13137

### Title
LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving

### Authors
['Guoxiong Gao', 'Zeming Sun', 'Jiedong Jiang', 'Yutong Wang', 'jd xu', 'Peihao Wu', 'Bryan Dai', 'Bin Dong']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Writing Lean 4 proofs against Mathlib, a library of over 100,000 declarations, depends on finding the right existing lemmas and definitions. Several Mathlib search engines take a natural-language query and return ranked declarations (LeanExplore, LeanFinder), but users phrase queries in very different ways: Lean-style, LaTeX, plain English, slogans, nicknames, or special cases of a more general statement. This paper builds a better single-query Mathlib search engine (standard mode) and uses it as the base of an LLM-driven retrieval loop that finds the full set of premises a theorem's proof needs (reasoning mode).

### Method
Standard mode: every extractable Mathlib declaration (Mathlib v4.28.0-rc1, extracted with the Jixia static-analysis tool) is informalized bottom-up in dependency order with Qwen3-32B (Gemini 2.5 Pro as a fallback), so each description can draw on the already-informalized descriptions of its dependencies. Each item becomes a structured passage from a template: a task instruction, declaration kind, type signature, informal description and, for definitions/classes/instances, the value field. Passages are embedded with Qwen3-Embedding-8B and retrieved by cosine similarity. The top 50 are reranked by Qwen3-Reranker-8B using P(yes) with a kind-aware instruction. Neither model is fine-tuned on Mathlib.

Evaluation: MathlibQR has 200 expert-chosen declarations with up to six query styles each (946 queries). The main comparison uses the 'fair' subset of 810 queries (171 declarations) whose ground truth exists in every system's Mathlib snapshot. Each query has one relevant declaration (binary relevance). The paper reports nDCG@k and Recall@k for LeanExplore, LeanFinder, LeanSearch v2 retriever-only (no reranker) and LeanSearch v2 with reranking.

### Claim
On the 810-query fair subset of MathlibQR, LeanSearch v2 standard mode (Qwen3-Embedding-8B + Qwen3-Reranker-8B over a hierarchy-informalized Mathlib corpus) reaches nDCG@10 0.623 and Recall@10 0.780, versus 0.533 and 0.698 for LeanFinder, the strongest baseline, and 0.393 / 0.569 for LeanExplore.

### Claim Source
Table 1, page 7

### Metric
nDCG@k and Recall@k with single-document binary relevance, higher is better; point estimates over 810 queries, no error bars or confidence intervals reported

### Comparison
LeanSearch v2 (embed + rerank) vs. LeanFinder and LeanExplore (existing Mathlib search engines), plus a LeanSearch v2 retriever-only ablation, on the same 810 queries

### Falsification Criterion
Re-running LeanSearch v2 standard mode and LeanFinder on the 810-query fair subset of MathlibQR, LeanSearch v2's nDCG@10 lead over LeanFinder is under about 0.03 or reversed, or its Recall@10 is not above LeanFinder's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x350 at 0x1CBD1EDE0F0>

### Image Kind
table

### Caption
Table 1: Search task on MathlibQR. Numbers are nDCG@k and Recall@k over 810 query rows on the shared 171-declaration corpus subset (intersection of the four systems' Mathlib snapshots). LLM judge reports mean rank (lower is better, range 1-4) by Claude Sonnet 4.5 over 2430 blinded judgments per system. Best per column in bold.

### Arxiv Url
https://arxiv.org/abs/2605.13137

### Openreview Url
https://openreview.net/forum?id=5RERl0ybCa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13137

###  Split
train

---

## Paper 429
### Arxiv Id
2605.13148

### Title
Understanding Generalization through Decision Pattern Shift

### Authors
['Huiqi Deng', 'Yibo Li', 'Quanshi Zhang', 'Peng Zhang', 'Hongbin Pei', 'Xia Hu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Why deep networks fail to generalize to some test samples is usually studied through external factors: shifts in the data, in learned representations, or in output/loss behaviour. This paper instead asks whether the model's internal decision logic stays the same from training to test samples, and proposes a per-sample measure of how far a test sample's decision logic drifts from what the model learned for that class during training. If that drift tracks the test-minus-train loss closely, it could be used to diagnose generalization failures at the sample, class and dataset level.

### Method
For a CNN with a final convolutional layer of K channels, the decision pattern of sample x for class c is the vector p^c(x) with entries p^c_k = w^c_k * GAP(A_k), where A_k is channel k's activation map, GAP is global average pooling, and w^c_k = (1/Z) * sum_ij dg^c(x)/dA^k_ij is the GradCAM channel weight (spatially averaged gradient of the class-c logit). Each pattern is L2-normalized (Appendix A.1), and the class reference pattern is the mean normalized pattern over training samples of class c.

Sample-level DPS for a test sample x of true class c is 1 - cos(p^c(x), mean training pattern of class c). The per-sample generalization gap is the test sample's cross-entropy loss minus the mean training loss of its class (Eq. 10). Models (ResNet-32/34, VGG16, GoogLeNet/InceptionV4) are trained on CIFAR-100, TinyImageNet and a 50-class ImageNet subset, and the Pearson correlation between DPS and the generalization gap is computed over test samples (sample level) and over per-class means (class level).

### Claim
For VGG16 trained on CIFAR-100, the sample-level Decision Pattern Shift of test samples is linearly correlated with their per-sample generalization gap (test loss minus class-mean training loss) with Pearson r = 0.930, and the class-level correlation is r = 0.925.

### Claim Source
Figure 6, page 8 (the 0.930 value is repeated in Section 6 and Figure 11, page 14, as the 0% label-noise setting)

### Metric
Pearson correlation coefficient between DPS and generalization gap (higher is stronger); single run, no error bars or seeds reported; p < 0.001 stated for sample level

### Comparison
DPS vs. per-sample (and per-class) generalization gap; no competing predictor is reported in this figure

### Falsification Criterion
Retraining VGG16 on CIFAR-100 under the described protocol and computing DPS as defined gives a sample-level Pearson r well below 0.9 (e.g. below 0.8), or the class-level r falls well below 0.9.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x605 at 0x1CBD1EDE270>

### Image Kind
figure

### Caption
Figure 6: Linear correlation between Decision Pattern Shift (DPS) and the generalization gap on CIFAR100, TinyImageNet, and ImageNet across multiple architectures, including ResNet-32/34, VGG16, and GoogLeNet (InceptionV4). (a) Sample-level correlation between per-sample DPS and generalization gap. Each point corresponds to a test sample, and the fitted line shows the overall linear trend. (b) Class-level correlation between the average DPS and the class-level generalization gap. Each point represents a single class in the dataset.

### Arxiv Url
https://arxiv.org/abs/2605.13148

### Openreview Url
https://openreview.net/forum?id=bNwHDu1zwM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13148

###  Split
train

---

## Paper 430
### Arxiv Id
2605.13190

### Title
N-vium: Mixture-of-Exits Transformer for Accelerated Exact Generation

### Authors
['Aleksander Lorenc', 'Frédéric Berdoz', 'Joël Mathys', 'Roger Wattenhofer']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Autoregressive transformers decode one token at a time through every layer, so per-token latency scales with depth even though logit-lens studies show many tokens' predictions settle well before the last layer. Early-exit methods such as CALM exploit this by stopping at an intermediate layer, but they treat the early prediction as an approximation of the final layer, need hand-tuned confidence thresholds, and skip or copy the KV cache for the bypassed layers. Quality drops as a result. The question is whether a model trained from scratch to exit early can decode faster on standard hardware without losing perplexity.

### Method
N-vium splits a LLaMA-2-style decoder of L layers into N_V equal blocks and attaches a junction after each block. Each junction has an RMSNorm, a router MLP that outputs an exit probability w_k, and an adapter MLP feeding the LM head W_lm, which all junctions share. The next-token distribution is the mixture pi_mix = sum_k p_k pi_k with p_k = w_k * prod_{j<k}(1 - w_j) and w_{N_V} = 1. Training minimises -log pi_mix plus beta times the expected normalised exit depth (a compute penalty), with a router-balancing term during the first 5% of steps. At inference a Bernoulli(w_k) draw at each junction decides whether to sample the token from pi_k, which is exactly a sample from pi_mix. The skipped upper layers of an exited token are not dropped: they are deferred and run batched alongside later tokens' forward passes ('piggybacking'), so the KV cache is complete and total compute equals that of a dense model.

For the chosen claim, a 4-vium (N_V = 4, junctions at layers 6/12/18/24) with 24 layers and hidden size 768 (226M params) is pretrained on C4 for 20 tokens per parameter with beta = 0.15. The baseline is a dense decoder of the same depth whose MLP is slightly wider to match parameter count, trained with plain cross-entropy under identical data and settings. Perplexity is measured on 5M held-out C4 validation tokens. Speedup is the reduction in ms/token on a single A100 over SpecBench (six categories, up to 128 generated tokens per prompt, three runs, averaged over categories).

### Claim
At 24 layers x 768 width (226M params), 4-vium with beta = 0.15 reaches C4 validation perplexity 18.21 vs. 18.9 for the parameter- and data-matched dense baseline (3.6% lower) while decoding 26.8% faster per token on an A100 (SpecBench).

### Claim Source
Table 2, page 8

### Metric
C4 validation perplexity (lower is better) and wall-clock latency reduction per token in % (higher is better). No ± reported: single training run per model; speedup averaged over 3 runs and 6 SpecBench categories, with variance described as negligible but not reported.

### Comparison
4-vium (beta = 0.15) vs. a dense LLaMA-2-style decoder with the same depth, parameter count (wider MLP), data and token budget, trained with standard cross-entropy

### Falsification Criterion
Retraining both 24L/768 models under the stated recipe gives 4-vium perplexity that is not lower than the dense baseline's (or worse by more than seed-to-seed spread), or a measured per-token decoding speedup well below ~27% (e.g. under 15%) on an A100 with exact sampling and complete KV cache.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x638 at 0x1CBD1EDE390>

### Image Kind
table

### Caption
Table 2: Depth and width scaling results with β = 0.15. ∆ (%) is the relative perplexity difference over the parameter-matched dense baseline. Positive values indicate lower perplexity. Speedup is the measured percentage reduction in latency per token over the dense baseline, measured on a single A100 GPU.

### Arxiv Url
https://arxiv.org/abs/2605.13190

### Openreview Url
https://openreview.net/forum?id=AbwLJoCyB5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.13190

###  Split
train

---
