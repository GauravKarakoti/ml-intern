# NeurIPS 2026 Papers — Batch 27

## Paper 261
### Arxiv Id
2604.08577

### Title
Distributionally Robust Token Optimization in RLHF

### Authors
['Yeping Jin', 'Jiaming Hu', 'Yannis Paschalidis']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
RLHF-tuned LLMs often answer well on prompts that resemble their fine-tuning data but fail when the wording, format or language shifts, especially on multi-step reasoning. Reinforced Token Optimization (RTO) improves on PPO by giving PPO a dense token-level reward derived from a DPO policy, but it still minimizes the plain average loss over the minibatch, so it does not focus on hard parts of responses. Distributionally robust optimization (DRO) replaces that average with a worst-case expectation over an ambiguity set of reweightings, which may give more consistent performance under distribution shift.

### Method
DRTO keeps the RTO pipeline (DPO policy trained on preference data, token-wise reward r_h = beta1 log(pi_dpo/pi_ref) - beta2 log(pi_theta/pi_ref) + terminal reward, PPO actor-critic updates) and changes only the actor loss. Each rollout is cut into at most 8 contiguous spans (minimum length 16 tokens) at positions where the rollout-policy token probability falls below p_cut = 0.05. Each span's loss is the mean per-token PPO clipped surrogate loss within it. Spans get a response-balanced nominal distribution P_S(i,s) = 1/(n S_i). chi2-DRTO uses the actor loss mean + sqrt(rho) * sqrt(Var + delta) of span losses under P_S with rho = 0.1; KL-DRTO uses exponential-tilt weights from the KL dual with rho = 0.01. Statistics are computed over each 256-rollout train batch, and the adversarial weights are detached.

Math pipeline: actor initialized from OpenRLHF/Llama-3-8b-sft-mixture, DPO on UltraFeedback, RL on 10,000 prompt-only OpenMathInstruct samples (seed 42), DeepSpeed ZeRO-2 via OpenRLHF. Baselines (RTO, SFT, PPO, DPO, FlowRL, DAPO) are trained on the same data and backbone. Evaluation is 5-shot flexible-match accuracy with lm-evaluation-harness on GSM8K, GSM8K with a CoT trigger, Spanish GSM8K, MATH-500 and GPQA.

### Claim
On Llama3-8B fine-tuned on 10k OpenMathInstruct prompts, chi2-DRTO reaches 22.4% on MATH-500 and 78.7% on GSM8K (5-shot), versus 18.0% and 73.2% for standard RTO trained on the same backbone and data (+4.4 and +5.5 points), and does not fall below RTO on any of the five math benchmarks.

### Claim Source
Table 1, page 8

### Metric
5-shot flexible-match accuracy (%) via lm-evaluation-harness, higher is better; single training seed, no error bars or confidence intervals reported

### Comparison
chi2-DRTO (and KL-DRTO) vs. standard RTO, with SFT, PPO, DPO, FlowRL and DAPO as further baselines, all on the same Llama3-8B backbone and training data

### Falsification Criterion
Retraining RTO and chi2-DRTO under the paper's configuration (ideally over several seeds) gives chi2-DRTO a MATH-500 gain over RTO that is near zero or within seed-to-seed variation, or chi2-DRTO scores below RTO on any of the five math benchmarks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x550 at 0x1CBD1E0EF00>

### Image Kind
table

### Caption
Table 1: Accuracy of Llama3-8B across five benchmarks. Superscripts report absolute change (percentage points) compared to standard RTO. Best results are in bold.

### Arxiv Url
https://arxiv.org/abs/2604.08577

### Openreview Url
https://openreview.net/forum?id=9zSXz3TUrv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.08577

###  Split
train

---

## Paper 262
### Arxiv Id
2604.08939

### Title
Delve into the Applicability of Advanced Optimizers for Multi-Task Learning

### Authors
['Zhipeng Zhou', 'Linxiao Cao', 'Yiming Cao', 'Pengcheng Wu', 'Peilin Zhao', 'Chunyan Miao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Optimization-based multi-task learning (MTL) methods such as MGDA, CAGrad, Nash-MTL and FairGrad combine per-task gradients into one update direction meant to resolve conflicts between tasks. In practice these combined gradients are fed into optimizers like Adam or Muon, whose exponential-moving-average momentum (β1 ≈ 0.9) means the current, de-conflicted gradient makes up only a small part of each parameter update. The paper argues that this weakens the intended instant de-conflicting. It also argues that Muon's orthogonalization already acts as an implicit task re-balancer, so the quality and rank of its input gradient matter.

### Method
APT has two components. (1) Adaptive momentum: at each step, compute ρt = cos(Gt, Gt−1) between the current and previous MTL-aggregated gradients and set βt = βmin + (βmax − βmin)·Clip((ρt+1)/2, 0, 1), with βmax = 0.9 and βmin = 0.1. This replaces the fixed β1 in the first-moment EMA, so momentum falls when consecutive aggregated gradients disagree (high curvature). (2) Light direction preservation (LDP), used only with Muon: compute the mean gradient ḡ, ci = cos(gi, ḡ), ωi = Sigmoid(ξ·ci), renormalize the weights to sum to K, and set Gt = Σ ωi gi. This Gt is the input to Muon's Newton–Schulz orthogonalization. APT-CG, APT-FAMO and APT-Fair wrap CAGrad, FAMO and FairGrad with the adaptive momentum. APT-Muon is Muon with LDP plus adaptive momentum.

Setup for the chosen claim: CityScapes (2 tasks: semantic segmentation and depth), SegNet with an MTAN shared backbone, 200 epochs, batch size 8. The Adam variants use lr 1e-4, halved after epoch 100. Muon uses lr 0.02 with ReduceOnPlateau (patience 10). Δm% is the mean relative degradation against single-task (Independent) models over mIoU, pixel accuracy, absolute depth error and relative depth error. Results are averaged over 3 seeds.

### Claim
On CityScapes (SegNet-MTAN, 200 epochs), APT-Muon achieves Δm% = -3.09 ± 1.16 over 3 seeds and mean rank 1.00, beating every listed MTL baseline; the strongest are COST (4.30), FairGrad (5.18) and Nash-MTL (6.82).

### Claim Source
Table 3, page 9

### Metric
Δm% relative to independent single-task models (lower is better; negative means better than single-task). Results are averaged over 3 random seeds; the paper does not say whether ± is a standard deviation or a standard error. ± is reported only for the APT rows; the baseline rows have no error bars.

### Comparison
APT-Muon (Muon + LDP + adaptive momentum) vs. LS, RLW, DWA, Uncertainty, MGDA, GradDrop, PCGrad, CAGrad, IMTL, Nash-MTL, FAMO, FairGrad and COST, all using Adam. Secondary comparison: APT-Fair (2.22 ± 1.46) vs. FairGrad (5.18).

### Falsification Criterion
Over 3 seeds, a re-run of APT-Muon on CityScapes gives a mean Δm% ≥ 0 (no better than single-task), or a re-run of the strongest baseline (COST, FairGrad or Nash-MTL with Adam) under the same pipeline comes within about one std (≈1.2 points) of APT-Muon's Δm%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=611x769 at 0x1CBD1E0F020>

### Image Kind
table

### Caption
Table 3: Scene understanding (CityScapes, 2 tasks). We report MTAN model performance averaged over 3 random seeds. The best scores are provided in gray, and the second scores are underlined.

### Arxiv Url
https://arxiv.org/abs/2604.08939

### Openreview Url
https://openreview.net/forum?id=sBSgNPZhSj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.08939

###  Split
train

---

## Paper 263
### Arxiv Id
2604.11674

### Title
AffordSim: A Scalable Data Generator and Benchmark for Affordance-Aware Robotic Manipulation

### Authors
['Mingyang Li', 'Haofan Xu', 'Haowen Sun', 'Xinzhe Chen', 'Sihua Ren', 'Liqi Huang', 'Chenyang Miao', 'Xinyang Sui', 'jiawei Ye', 'Qiongjie Cui', 'Zeyang Liu', 'Xingyu Chen', 'Xuguang Lan']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Simulation is a major source of robot manipulation training data, but many everyday tasks depend on affordance: success requires touching a specific functional region of the object (for example, grasping a mug's body so the handle stays free for a rack hook). Existing simulation data generators either rely on manually authored per-object grasp poses, which do not scale to new objects or tasks, or on generic grasp estimators such as AnyGrasp, which rank grasps by stability and ignore which region the downstream action needs. Adding a 2D semantic mask filter after the estimator (as in GenManip) cannot recover good grasps that the estimator never proposed in the right region.

### Method
AffordSim, built on NVIDIA Isaac Sim, turns a natural-language task description into a scene (via Qwen-VL-Plus scene and task parsing) and one affordance query per functional contact region. An open-vocabulary 3D affordance model (VoxAfford) predicts a binary per-point mask on the object's canonical point cloud. Stage 1 runs mean-shift clustering on the masked points to get a contact point, estimates the local surface normal by PCA on nearest neighbours, and samples K approach directions on the hemisphere opposite the normal (fixed polar tilt), solving wrist yaw to align with the local geometry. Stage 2 plans a pre-grasp trajectory to each candidate with cuRobo and scores it 1/(joint-space arc length) if collision-free, 0 otherwise; the highest-scoring grasp is executed, followed by cuRobo-planned lift and task segments.

For Table 1, five grasp sources are compared under identical scene and motion-planner settings on all 50 benchmark tasks (10 Easy, 30 Medium affordance-critical, 10 Hard composite), each run 100 times with the manipulated object's initial pose randomized over a 30 cm horizontal window and 60 degree yaw range. Baselines: Manual (hand-tuned per-object grasp rules), AnyGrasp (stability-ranked generic 6-DoF grasps), AnyGrasp+Filter (AnyGrasp candidates kept only if the contact falls inside a 2D SAM2 task-relevant mask, GenManip-style), and Human Aff. (human-annotated affordance ground truth, oracle). The metric is trajectory collection success rate.

### Claim
On the 30 Medium (affordance-critical) tasks of the AffordSim benchmark, AffordSim's affordance-guided grasp selection achieves an average trajectory collection success rate of 79%, versus 45% for AnyGrasp+Filter and 15% for AnyGrasp under identical scene and planner settings (100 rollouts per task).

### Claim Source
Table 1, page 7 (full per-task breakdown in Table 6, page 18)

### Metric
Trajectory collection success rate (%), higher is better, averaged over the 30 Medium-tier tasks with 100 rollouts each. No error bars or seed spread are reported.

### Comparison
AffordSim (VoxAfford-based affordance-guided grasp selection) vs. AnyGrasp+Filter (strongest automatic baseline) and AnyGrasp; Manual and Human Aff. are per-object-annotated references.

### Falsification Criterion
Under the paper's protocol on the Medium tier, AffordSim's average collection SR does not exceed AnyGrasp+Filter's by a large margin (e.g., the gap is under ~15 percentage points), or AffordSim fails to beat AnyGrasp+Filter on most Medium tasks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x541 at 0x1CBD1E0F080>

### Image Kind
table

### Caption
Table 1: Affordance integration on the AffordSim benchmark. Trajectory collection success rate (%) per task across the five grasp methods. AnyGrasp+Filter denotes AnyGrasp candidates filtered against a 2D SAM2 task-relevant mask, mirroring the GenManip-style affordance-filtering pipeline. Two representative tasks per tier are listed; full breakdown in Appendix E. Tier averages bolded.

### Arxiv Url
https://arxiv.org/abs/2604.11674

### Openreview Url
https://openreview.net/forum?id=e25kaYnRu0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.11674

###  Split
train

---

## Paper 264
### Arxiv Id
2604.11720

### Title
On the Robustness of Watermarking for Autoregressive Image Generation

### Authors
['Andreas Müller', 'Denis Lukovnikov', 'Shingo Kodama', 'Minh Pham', 'Anubhav Jain', 'Jonathan Petit', 'Niv Cohen', 'Asja Fischer']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Autoregressive (AR) image generators such as LlamaGen, RAR, Anole and Infinity can be watermarked at generation time by biasing which tokens or bits get sampled, in the style of KGW watermarks for LLMs. A detector then re-encodes an image and tests whether 'green' tokens are over-represented. BitMark, a watermark for the bitwise multi-scale Infinity generator, is meant to let providers find their own synthetic images and drop them from future training sets (it is also 'radioactive', i.e. it survives into models fine-tuned on watermarked images). If an attacker can forge the watermark onto authentic images, the detector will flag real photos as synthetic. The paper calls this Watermark Mimicry: real images get excluded from training data, and the detector cannot be trusted as evidence.

### Method
BitMark (official code, Infinity-2B, 1024x1024, green bigram set G = {01, 10}, δ = 2, embedding and detection on all scales) detects a watermark by encoding the image with Infinity-2B's multi-scale bitwise VAE (V_d = 2^32), recovering the bits at each scale, counting green bigrams, and running a one-sided z-test. Detection is at the threshold for FPR = 1%. Frequency Injection forgery (Algorithm 4, Appendix A.2) takes an authentic cover image, computes the per-channel FFT (fftshift), and adds complex components of fixed magnitude α with a random phase (sampled independently per channel) at points spaced s = 32 bins apart along the main diagonals of the right half of the spectrum. Each component is mirrored to the conjugate position to keep the image real, and the inverse FFT gives the forged image. Setting A uses ln(α) = 7.75 and only the first four lower-frequency diagonal bins. Setting B uses ln(α) = 8.0 and the same four bins. Setting C uses ln(α) = 8.0 and all diagonal bins. At attack time it uses no generator, no watermark key and no watermarked reference image. However, the injection pattern was inspired by averaging 5000 BitMark-watermarked images (Sec. 3.3), and Settings A-C were chosen during a parameter sweep that used p-values from the BitMark verifier (Appendix A.2).

Evaluation: 100 MS-COCO cover images whose shortest edge is at least 1024, resized and center-cropped to 1024x1024. The metrics are mean TPR@FPR=1% (the fraction of forged images the detector calls watermarked), mean z-score, median p-value, and PSNR/LPIPS against the original cover image. For comparison, the paper's black-box LatentOpt-Forgery (adversarial optimisation through an unrelated proxy VQ-VAE, budget 8/255, using one watermarked reference image) gets aggregated TPR 0.59 at PSNR 31.5.

### Claim
Applying Frequency Injection to 100 authentic MS-COCO images makes the BitMark/Infinity-2B detector flag them as watermarked at FPR = 1% with TPR 0.73 (Setting A, PSNR 37.5 dB), 0.81 (Setting B, PSNR 35.5 dB) and 0.93 (Setting C, PSNR 29.7 dB), with median p-values of 2.7e-7, 3.0e-17 and 7.5e-31, with no model access at attack time (Settings A and B also reach a higher PSNR than the black-box LatentOpt-F forgery, which gets TPR 0.59 at 31.5 dB).

### Claim Source
Table 11, page 35 (aggregated version in Table 2, page 12)

### Metric
TPR@FPR=1% (fraction of forged cover images detected as watermarked, higher = more successful forgery), mean over 100 images, no error bars. z-score, PSNR and LPIPS are given as mean ± std over the 100 images. p-value is the median.

### Comparison
Frequency-injected COCO cover images vs. the same authentic cover images (which by construction should be flagged at about the 1% FPR rate); the black-box LatentOpt-Forgery attack (TPR 0.59, PSNR 31.5) is a secondary reference

### Falsification Criterion
On 100+ COCO images at 1024x1024 with the official BitMark detector (Infinity-2B, G = {01, 10}, all scales), the Setting B or Setting C injection gives TPR@FPR=1% below about 0.5, or reaches such a TPR only at a PSNR well below the reported ~35.5 / ~29.7 dB.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=983x1444 at 0x1CBD1E0F170>

### Image Kind
table

### Caption
Table 11: Full experimental results (BitMark deployed w. ∞-2B (V_d = 2^32)). [From Appendix B: mean TPR@FPR=1%, median p-value, and mean with standard deviation for z-score, PSNR and LPIPS. Removal attacks aim for lower TPR/z-score and higher p-value, forgery attacks for the opposite. ■ black-box, grey ■ grey-box, □ white-box, □+ white-box with knowledge of the green set.]

### Arxiv Url
https://arxiv.org/abs/2604.11720

### Openreview Url
https://openreview.net/forum?id=qefjBQ3xUo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.11720

###  Split
train

---

## Paper 265
### Arxiv Id
2604.11762

### Title
MosaicMRI: A Diverse Dataset and Benchmark for Raw Musculoskeletal MRI

### Authors
['Paula Arguello', 'Berk Tinaz', 'Mohammad Shahab Sepehri', 'Maryam Soltanolkotabi', 'Mahdi Soltanolkotabi']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Deep-learning methods for accelerated MRI reconstruction have mostly been trained and evaluated on public raw k-space datasets of the brain and knee (e.g. fastMRI), so little is known about how they behave on the wider range of musculoskeletal (MSK) anatomies, contrasts and coil setups seen in clinical practice. MosaicMRI releases 3,096 fully sampled 1.5 T multi-coil MSK volumes (88,416 slices, 854 patients, ten anatomy classes, seven contrast groups) plus a 54-volume 0.55 T set. It uses accelerated reconstruction to study whether anatomical diversity in the training data helps.

### Method
The 1.5 T data are split by patient into train/val/test (2,166 / 465 / 465 volumes; 61,903 / 13,265 / 13,248 slices). Reconstruction is multi-coil at 8x acceleration: random Cartesian masks keep 12.5% of phase-encoding lines, including the central 4% low-frequency band. Test masks are seeded deterministically by filename, and the target is the root-sum-of-squares (RSS) image. Models follow the fastMRI codebase conventions, and the checkpoint with the best validation SSIM is evaluated.

For Table 5, U-Net and ViT image-domain reconstruction models are each trained twice: once on only the target anatomy's training volumes (knee: 243 volumes in the whole dataset; shoulder: 446) and once on the full MosaicMRI training split. Both are evaluated on the same knee or shoulder test volumes, with PSNR and SSIM against the RSS target.

### Claim
At 8x acceleration, a ViT trained on the full mixed-anatomy MosaicMRI training split beats a ViT trained only on the target anatomy by 3.46 dB on knee (37.47 vs. 34.01 dB PSNR; SSIM 0.892 vs. 0.850) and by 5.87 dB on shoulder (41.66 vs. 35.79 dB; SSIM 0.950 vs. 0.912). U-Net shows the same direction with smaller gains (knee 37.94 vs. 37.35, shoulder 42.41 vs. 42.05).

### Claim Source
Table 5, page 7

### Metric
PSNR (dB) and SSIM against the RSS target on the anatomy's test volumes, higher is better; single runs, no error bars reported

### Comparison
Same architecture (ViT; also U-Net) trained on target-anatomy-only data vs. the full MosaicMRI training split, evaluated on knee and shoulder test sets

### Falsification Criterion
When ViT is retrained under both regimes, the full-data model's PSNR advantage over the anatomy-only model on knee or shoulder is under ~1 dB, or it reverses.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=680x255 at 0x1CBD1E0F2F0>

### Image Kind
table

### Caption
Table 5: PSNR (dB) / SSIM for reconstruction with mixed-anatomy training across architectures.

### Arxiv Url
https://arxiv.org/abs/2604.11762

### Openreview Url
https://openreview.net/forum?id=2w0L3gwZS7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.11762

###  Split
train

---

## Paper 266
### Arxiv Id
2604.11791

### Title
A Mechanistic Analysis of Looped Reasoning Language Models

### Authors
['Hugh Blayney', 'Alvaro Arroyo', 'Johan Obando Ceron', 'Pablo Samuel Castro', 'Aaron Courville', 'Michael Bronstein', 'Xiaowen Dong']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Looped (recurrent-depth) language models reuse a block of Transformer layers several times, so more test-time compute means more passes through the same weights. Huginn-0125, Ouro, and Llama retrofitted with recurrence are pretrained examples. Little is known about what happens inside these loops. One open question is whether the hidden state settles to a fixed point as the number of recurrences grows. If it does, attention patterns, and the 'stages of inference' known from feedforward LLMs, stay the same at each further recurrence. This could explain why some looped models stay stable when run for more recurrences than they were trained on and others degrade.

### Method
Each pretrained looped model is run on the same 256 random GSM8k test questions (no system prompt), with its recurrent block iterated 128 times. For every layer of the recurrent block, the residual stream after that layer in recurrence 128 is taken as an 'approximate fixed point'. The plotted quantity is the norm of the difference between that layer's residual stream at each recurrence t and its approximate fixed point, averaged over examples and tokens. If the curve falls to near zero long before t = 128, the layer has reached a fixed point. A curve that stays high and only reaches zero at t = 128 (where it is zero by construction) means it has not.

Models (Hugging Face IDs from Table 2): ByteDance/Ouro-1.4B (structure (0, 24, 0), trained with 4 loops, no input injection, sandwich norm on the attention/MLP outputs); tomg-group-umd/huginn-0125 ((2, 4, 2) with input injection, trained with about 32 loops, sandwich norm on the residual stream); smcleish/Recurrent-Llama-3.2-train-recurrence-32 (retrofitted Llama-3.2-1B, (4, 6, 4) with input injection, pre-norm). Figure 3 shows the related quantity of successive-recurrence differences, which become small for all three models. Figure 4 is what tells the models apart.

### Claim
With the recurrent block iterated 128 times on GSM8k, the per-layer distance to the recurrence-128 state falls to about 0 within about 10 recurrences for retrofitted Llama (from about 16) and within about 50-70 for Huginn-0125 (from about 90). For Ouro 1.4B it stays around 5-20 for most of the run, decreasing roughly linearly and reaching 0 only at recurrence 128. So Huginn and retrofitted Llama reach fixed points and Ouro does not.

### Claim Source
Figure 4, page 5

### Metric
Norm of the difference between the residual stream after each recurrent-block layer at recurrence t and the same layer's output at recurrence 128. Lower means closer to a fixed point. One line per layer, averaged over 256 GSM8k examples. No error bars or seeds. Values are read off the plot and approximate.

### Comparison
Ouro 1.4B (no input injection, output sandwich norm) vs. Huginn-0125 and retrofitted Llama-3.2-1B (input injection), same GSM8k inputs and same 128-recurrence procedure

### Falsification Criterion
Repeating the procedure gives a counterexample. Either Ouro 1.4B's per-layer distance to its recurrence-128 state falls to near zero (say below 10% of its initial value) well before recurrence ~100, or retrofitted Llama or Huginn-0125 still has a distance that is a substantial fraction of its initial value at recurrence 64.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=686x500 at 0x1CBD1E0F3E0>

### Image Kind
figure

### Caption
Figure 4. Norm of the difference between the residual stream after each layer in the recurrent block and its "approximate fixed point" - the residual stream after that layer in the 128th recurrence. While Huginn-0125 and retrofitted Llama quickly reach a fixed point, Ouro does not - despite small successive differences evidenced by Fig. 3.

### Arxiv Url
https://arxiv.org/abs/2604.11791

### Openreview Url
https://openreview.net/forum?id=IZqME3ZTLU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.11791

###  Split
train

---

## Paper 267
### Arxiv Id
2604.13491

### Title
FiRe: Fine-grained Multimodal Reasoning for Enhanced Image Generation

### Authors
['Yongjin Kim', 'Yoonjin Oh', 'Ye Rin Kim', 'Hyomin Kim', 'Jeeyoung Yun', 'Yu-Jung Heo', 'Min-Jun Kim', 'Sungwoong Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Unified multimodal LLMs such as Janus-Pro can both understand and generate images, so in principle they can check their own text-to-image outputs and fix them. Existing reasoning-based T2I methods either rewrite the prompt before generating (T2I-R1) or make one holistic yes/no judgment of image-prompt alignment and then regenerate the whole image (Janus-Pro-R1). Both often miss fine-grained compositional errors in counts, colors, positions and sizes when a prompt has several objects. These errors are what compositional benchmarks such as GenEval++ measure.

### Method
FiRe fine-tunes Janus-Pro-7B so that one model runs a six-step loop: (1) generate an initial image; (2) summarize the prompt into checkable visual details; (3) decompose the summary into semantic tuples (entity, count, color, spatial relation, ...); (4) answer a VQA question per tuple with a rationale and yes/no; (5) write one combined feedback instruction for the tuples judged 'no', or 'no-edit'; (6) apply localized image editing with that feedback and a preservation instruction. Steps 2-6 repeat on the corrected image. (1st) in the table is the initial image, and (2nd)/(3rd) are after one and two correction rounds. An image is edited only when the model's own judgment finds a mismatch. No external model is used at inference.

Training is SFT on 200K image-text pairs (140K from FocusDiff and 60K compositional samples synthesized with Qwen-Image / Qwen-Image-Edit) with full supervised trajectories, followed by FiRe-GRPO for 300 steps. FiRe-GRPO is GRPO with step-specific rewards from a Qwen3.5-35B-A3B evaluator and per-step group-normalized advantages. Baselines on the same Janus-Pro-7B backbone, re-run by the authors under identical evaluation settings, are T2I-R1 (prompt-level chain of thought before generation) and Janus-Pro-R1 (holistic self-assessment and full-image regeneration, also run for three rounds). GenEval++ has 280 complex compositional prompts (7 task types x 40 prompts) and is scored with its official protocol.

### Claim
On GenEval++ with a Janus-Pro-7B backbone, FiRe (300-step FiRe-GRPO checkpoint) reaches an overall score of 0.379 on its initial image and 0.491 after two self-correction rounds. The authors' re-run baselines on the same backbone score 0.311 (T2I-R1) and at most 0.294 (Janus-Pro-R1, any of its three rounds).

### Claim Source
Table 1, page 6

### Metric
GenEval++ overall score (fraction of prompts judged correct by the official GenEval++ evaluator, averaged over task types), higher is better; single run, no error bars or seeds reported

### Comparison
FiRe (1st/2nd/3rd round) vs. T2I-R1* and Janus-Pro-R1* (1st/2nd/3rd round), all on Janus-Pro-7B and evaluated by the authors in the same environment

### Falsification Criterion
Using the official GenEval++ protocol and the same Janus-Pro-7B backbone, FiRe after two correction rounds scores no more than about 0.08 above the better of T2I-R1 and Janus-Pro-R1 (e.g. below ~0.39 overall when the baselines score ~0.31), or extra FiRe correction rounds do not raise the overall score above the initial-image score.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1305x883 at 0x1CBD1E0F500>

### Image Kind
table

### Caption
Table 1: Comparison on GenEval [19], GenEval++ [20], and DPGBench [21]. ↑ indicates higher is better. Bold and underline denote the best and second-best results among Multimodal Reasoning LLMs, respectively. Superscript * indicates results reproduced by us. (1st) denotes the initial T2I generation, while (2nd) and (3rd) represent the first and second rounds of image correction, respectively. Subcategory scores of DPGBench are provided in Appendix L.

### Arxiv Url
https://arxiv.org/abs/2604.13491

### Openreview Url
https://openreview.net/forum?id=RBlcBaykle

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.13491

###  Split
train

---

## Paper 268
### Arxiv Id
2604.14732

### Title
World–Value–Action Model: Implicit Planning for Vision–Language–Action Systems

### Authors
['Runze Li', 'Hongyin Zhang', 'Junxi Jin', 'Qixin Zeng', 'Zifeng Zhuang', 'Yiqi Tang', 'Shangke Lyu', 'Donglin Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision–language–action (VLA) robot policies usually predict the next action chunk directly from the current image and instruction, with no way to look ahead and judge where a sequence of actions will lead. That matters most on long-horizon, multi-step manipulation, where small errors add up. Model-based RL handles this by combining a world model with a value function and planning over imagined futures, but explicit search in a high-dimensional action space scales poorly with the horizon. This paper asks whether planning can instead be done as inference over the latent noise of generative world and value models inside a VLA.

### Method
WAV (2.2B parameters) has three flow-matching DiT modules. (1) A language-conditioned multi-view video generator W (T5-XXL text encoder, built on the GE-ACT / Genie Envisioner video backbone) predicts future visual features from latent noise z_vid. (2) A trajectory-value module V predicts the discounted return of a rule-based dense reward from video features and value noise z_val. (3) An action decoder cross-attends to the video and value features and outputs an 8-step action chunk. They are trained in stages: first the video module, then the value module with the video model frozen, then all modules jointly with the action flow loss.

At inference, an MPPI/CEM-style loop updates Gaussian distributions over z_vid and z_val for K iterations. Each iteration samples M video noises; for each video, N value noises; it scores each video by the max over n of the value SNR (mean/std); it refits the video noise distribution to the top-K1 videos and the value noise distribution to the top-K2 values, with exponential smoothing (alpha, beta). After K iterations, latents are sampled from the optimized distributions and decoded into actions. The default is K = 3, M = 30, N = 5. The attribution study keeps all modules frozen and compares inference strategies: one-shot sampling (K = 0, standard Gaussian noise), random selection among M samples, Best-of-N by mean value or by max SNR, compute-matched Best-of-N (K·M candidates), and iterative refinement without value conditioning.

### Claim
On LIBERO, with identical frozen WAV modules, value-guided iterative latent planning (K = 3) reaches 98.1 average success (Long 94.4) vs. 96.4 (Long 91.8) for one-shot sampling and 97.2 (Long 93.6) for compute-matched Best-of-N with max-SNR value selection.

### Claim Source
Table 2, page 17 (Appendix B.1); the one-shot vs. full numbers also appear as the 'W/o Latent Trajectory Planning' row of Table 1, page 7

### Metric
Task success rate (%), higher is better, per LIBERO suite (Spatial, Object, Goal, Long) and averaged. No seeds, standard deviations or number of evaluation episodes are reported.

### Comparison
WAV full (K = 3, value-guided iterative refinement) vs. one-shot sampling (K = 0), random selection, Best-of-N (mean-value and max-SNR), compute-matched Best-of-N (K·M forward passes), and WAV without value conditioning, all using the same frozen video, value and action modules.

### Falsification Criterion
With the same trained modules and standard LIBERO evaluation (e.g. 50 episodes per task over multiple seeds), the full K = 3 planner fails to beat compute-matched Best-of-N and one-shot sampling on average success, or its gain over one-shot sampling falls within seed-to-seed variation (e.g. under about 1 point average, or no gain on LIBERO-Long).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x297 at 0x1CBD1E0F620>

### Image Kind
table

### Caption
Table 2: Attribution study of WAV on LIBERO. All variants use identical frozen video, value, and action modules; only the inference strategy differs.

### Arxiv Url
https://arxiv.org/abs/2604.14732

### Openreview Url
https://openreview.net/forum?id=e5WXe18VPv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.14732

###  Split
train

---

## Paper 269
### Arxiv Id
2604.15529

### Title
LACE: Lattice Attention for Cross-thread Exploration

### Authors
['Yang LI', 'Zirui Zhang', 'Yang Liu', 'Chengzhi Mao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Test-time scaling for LLM reasoning often samples several reasoning paths in parallel and picks one afterwards (mean, majority vote, or a verifier). Those paths never see each other while they are generated, so they tend to repeat the same assumptions and fail in correlated ways. This paper asks whether letting parallel threads exchange information during decoding, inside the model, makes the group explore more distinct solutions and lets the model pick a correct answer itself.

### Method
LACE adds a small 'lattice attention' side path to Qwen3 (1.7B and 4B) in every other layer from the middle to the last layer (<1% extra parameters). At each layer, the standard causal attention output of each of N=4 threads is projected to a low dimension, attends over the other threads' representations at the same token position (3D RoPE encodes token position and thread index), and is added back through a learned sigmoid gate. Training data comes from DAPO problems where the base model's success rate is in (0, 0.5]; Qwen3-235B-A22B generates diverse solutions using a 'DO NOT USE: [solutions cache]' prompt, compresses them, and an LLM judge writes a comparative comment and a BEST/SUCCESS/FAIL tag per thread (exactly one BEST).

Training is SFT (first lattice-only, then full-parameter) followed by Lattice GRPO, where each rollout is a group of 4 threads, the reward is the verified accuracy of threads tagged BEST/SUCCESS plus a weighted embedding-diversity reward, and the group advantage is shared across all threads (4B: 320 RL steps). Baselines run under the same pipeline: Independent (single-thread SFT+RL, reported as mean@4 or majority vote@4) and Isolated Parallel (same multi-thread data and SFT/RL recipe, but no lattice layers, so threads are decoded in parallel but independently). Accuracy for LACE and Isolated Parallel uses the answer from the thread the model tags BEST.

### Claim
On LiveBench with Qwen3-4B after SFT and RL, LACE's self-selected BEST thread reaches 41.8% accuracy, versus 12.7% for Isolated Parallel (same multi-thread recipe without lattice attention; 15.5% with voting) and 25.6% mean@4 / 28.0% vote@4 for the single-thread Independent SFT+RL baseline.

### Claim Source
Table 1, page 7

### Metric
Accuracy (%) on LiveBench, higher is better; single run, no error bars or seeds reported (the authors state this in the checklist). Diversity = mean pairwise embedding dissimilarity across threads.

### Comparison
LACE (SFT -> RL) vs. Isolated Parallel (SFT -> RL, BEST-thread and +Vote) vs. Independent (SFT -> RL, mean@4 and +Vote), all Qwen3-4B, 4 threads/samples

### Falsification Criterion
A reproduction of the 4B setting where LACE's LiveBench accuracy is not clearly above both the Isolated Parallel baseline and the Independent +Vote baseline (e.g., less than ~5 points above 28.0), or where the gap disappears across several training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x727 at 0x1CBD1E0F770>

### Image Kind
table

### Caption
Table 1: Comparisons with baselines on math and reasoning benchmarks. Independent is a single-thread SFT+RL baseline, while Isolated Parallel uses the same multi-thread training recipe as LACE without lattice layers or cross-thread attention. We report Accuracy and Diversity (Div.). By default, Independent reports Mean@4, while Isolated Parallel and LACE use the answer from the thread selected by the model as BEST among four simultaneous threads; +Vote denotes replacing the default selection rule with majority voting.

### Arxiv Url
https://arxiv.org/abs/2604.15529

### Openreview Url
https://openreview.net/forum?id=yffPM7CCRK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.15529

###  Split
train

---

## Paper 270
### Arxiv Id
2604.16197

### Title
Sketching the Readout of Large Language Models for Scalable Data Attribution and Valuation

### Authors
['yide ran', 'Jianwen Xie', 'Minghui Wang', 'W. Jim Zheng', 'Denghui Zhang', 'Chuan Li', 'Zhaozhuo Xu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Data attribution asks which training examples drove a model's behaviour, and data valuation asks which candidate examples would be useful to train on. Gradient-based influence estimators (TracIn, RapidIn, TrackStar, ZO-Inf) need per-example gradients over all P parameters, which makes indexing a large corpus expensive in memory and time, and infeasible at tens of billions of parameters. Cheaper proxies such as BM25 or off-the-shelf embedding similarity do not reflect the target model's own loss geometry. A method that gives accurate influence rankings from forward passes alone would make attribution and data selection practical for modern LLMs.

### Method
RISE restricts the TracIn-style gradient inner product to the LM head, whose per-token gradient factorizes exactly as r_t ⊗ h_t, with h_t the final hidden state and r_t = softmax(z_t/τ) − onehot(y_t) the prediction residual (τ a temperature); both factors come from a forward pass. The residual is truncated to a sparse support (from the top-256 logits, keep the smallest prefix reaching cumulative probability 0.92, min 4, always including the ground-truth token) and the probabilities are renormalized on that support. Two channels are built: RH uses the sparse residual r̃_t, and GH uses its projection into embedding space g̃_t = W_lm_head^T r̃_t. Each factor (r̃_t, h_t, g̃_t) is compressed with a fixed-hash CountSketch to dimensions (K_r, K_h, K_g) and L2-normalized; per-sample signatures are sums over token positions of vec(r̂_t ⊗ ĥ_t) and vec(ĝ_t ⊗ ĥ_t). The score between a candidate and a query is λ_rh·⟨φ_RH(x_i), φ_RH(x_q)⟩ + λ_gh·⟨φ_GH(x_i), φ_GH(x_q)⟩ (Eq. 3) with λ_rh = 0.7, λ_gh = 1.0, sequence length 512; Algorithm 2 instead folds the λ weights into the per-token sums, and Table 6 says the final sample vector is L2-normalized.

In the Howdy! task the candidate pool is 5,000 Alpaca-based samples of which 438 contain the backdoor trigger 'howdy!'; the queries are 100 WebQuestions test generations containing the trigger. In the 'Predict Future' (prospective valuation) setting the pretrained Pythia checkpoint, which has not been fine-tuned on the pool, scores every candidate. For each query, candidates are ranked by influence, auPRC/auROC are computed on the top-K and bottom-K candidates, and the results are macro-averaged over queries. Baselines are TrackStar (Rademacher projection dim 16), RapidIn (RapidGrad K = 65536), ZO-Inf (zeroth-order RapidIn), BM25 and E5-base-v2 embedding similarity, all on the same pool and queries.

### Claim
On Howdy! backdoor prospective valuation with pretrained Pythia-1B (5,000-sample pool, 438 trigger positives, 100 trigger queries), RISE reaches Top-10 auPRC 0.9974 versus 0.7394 for TrackStar, 0.1199 for RapidIn, 0.2785 for BM25 and 0.3740 for E5 embeddings; on Pythia-410M, RISE gets 0.9839 versus TrackStar's 0.5283.

### Claim Source
Table 23, page 46 (Appendix F.6)

### Metric
auPRC (and auROC) at Top-K, higher is better, macro-averaged over 100 queries; single run, no seeds or error bars reported

### Comparison
RISE vs. TrackStar, RapidIn, ZO-Inf (same pretrained Pythia checkpoint) and model-agnostic BM25 and E5-base-v2 embedding similarity, on the same candidate pool and queries

### Falsification Criterion
With pretrained Pythia-1B (or Pythia-410M) on the Howdy! 5K pool, RISE's Top-10 auPRC falls below about 0.90, or TrackStar comes within 0.05 auPRC of RISE at Top-10.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x1311 at 0x1CBD1E0F7D0>

### Image Kind
table

### Caption
Table 23: Performance Comparison: RapidIn vs. RISE vs. TrackStar vs. ZO-Inf Howdy! Backdoor Attack Task Predict Future

### Arxiv Url
https://arxiv.org/abs/2604.16197

### Openreview Url
https://openreview.net/forum?id=DFNRxCD5mZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.16197

###  Split
train

---
