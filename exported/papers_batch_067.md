# NeurIPS 2026 Papers — Batch 67

## Paper 661
### Arxiv Id
2606.20118

### Title
Pose6DAug: Physically Plausible Multi-View Object Swapping for Robot Data Augmentation

### Authors
['Jonghoon Lee', 'Seong Hyeon Park', 'Minha Lee', 'Byungwoo Jeon', 'Jinwoo Shin']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-language-action (VLA) robot policies often fail on object instances whose appearance or geometry differs from their training data, and collecting new multi-view teleoperation demonstrations for each failure is expensive. Existing augmentation alternatives each have drawbacks: 2D video-editing models (e.g. VACE) edit each camera view independently and can produce multi-view-inconsistent or physically implausible objects, while simulation-based trajectory adaptation (e.g. MimicGen) needs simulator access and often fails to produce valid rollouts for hard object geometries.

### Method
Pose6DAug takes a successful multi-view episode with a source object and replaces the object with a target object while keeping the robot's recorded action trajectory. The target mesh is reconstructed with SAM3D from a single rendered image of the target object (the simulator's ground-truth asset is not used directly), assumed to share the source mesh's canonical frame, and given the source object's per-timestep world-frame 6D pose (from simulator state in RoboCasa). The source object is masked out and the background filled with a video inpainting model (VOID); the target mesh is rendered into each calibrated camera view at the shared pose and composited back-to-front, with robot/gripper pixels restored on top. Random rotations/flips, translations along the gripper approach axis, and vertical rescaling (when the target is too short for the gripper) diversify the episodes.

Experiments use the RoboCasa365 Counter-to-Cabinet pick-and-place task and GR00T-1.5. Eight hard target meshes (base-policy success <= 30%) are paired with same-category source episodes from the training set; Pose6DAug and VACE (Wan2.1-VACE-1.3B, applied per view) each produce 176 augmented episodes with the same pairings, while MimicGen (32 attempts per pair, only successful rollouts kept) yields 33. For Table 1, GR00T-1.5 is fine-tuned for 30K steps on the original demonstrations plus each method's augmented episodes (AdamW, lr 1e-5, cosine decay), and evaluated on failure episodes, i.e. object instances on which the base policy never succeeded, split into ID and OOD object categories.

### Claim
On RoboCasa365 Counter-to-Cabinet failure episodes, GR00T-1.5 fine-tuned on original data plus Pose6DAug augmentations reaches 22.8% average success rate, versus 16.4% with the same number of VACE-edited episodes and 15.8% with MimicGen (base policy 0.0%); turnover ratio is 24.5% vs. 18.2% and 17.2%.

### Claim Source
Table 1, page 6

### Metric
Success rate (%) on failure episodes, higher is better; turnover ratio (%) = fraction of never-succeeding meshes that achieve at least one success. Reported as means over 3 seeds; no standard deviations or intervals given.

### Comparison
Pose6DAug vs. VACE (per-view 2D video editing, matched pairings and 176 episodes) vs. MimicGen (simulation-based, 33 valid episodes) vs. base GR00T-1.5 policy, all fine-tuned with the same recipe

### Falsification Criterion
With matched pairings and episode counts, the Pose6DAug-augmented policy's average success rate on failure episodes is not above the VACE-augmented policy's, or the gap is within seed-to-seed variation across 3 seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x427 at 0x1CBD1FDDEE0>

### Image Kind
table

### Caption
Table 1: Overall performance on failure episodes. Success rate (%) and turnover ratio (%) evaluated on failure episodes: instances where the base policy never succeeded in completing the task with the target object. Results are split into in-distribution (ID) and out-of-distribution (OOD) object categories unseen during training, and averaged over 3 independent seeds. Higher is better for both metrics. Bold indicates the best result.

### Arxiv Url
https://arxiv.org/abs/2606.20118

### Openreview Url
https://openreview.net/forum?id=97Qo8sjV7p

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.20118

###  Split
train

---

## Paper 662
### Arxiv Id
2606.21116

### Title
ConnectomeBench2: A Unified Benchmark for Automated Connectomic Proofreading

### Authors
['Jeff Brown', 'Tim Farkas', 'Gleb Razgar', 'Edward Boyden']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Connectomics reconstructs neurons and their synapses from 3D electron-microscopy volumes. Automatic segmentation leaves two kinds of errors: split errors, where one neuron is broken into pieces, and merge errors, where several neurons are fused. Correcting them by hand ('proofreading') is the main bottleneck in building whole-brain wiring maps. Earlier automated proofreading systems were usually trained and evaluated on one species and one error type, and earlier benchmarks were too small to train on. This paper releases a large multi-species benchmark built from expert proofreading edits and trains a single vision model on it.

### Method
The dataset takes non-reverted expert proofreading edits from four public connectomes (MICrONS mouse, FlyWire fly, H01 human, Fish1 zebrafish). Positives are real merge edits (fixing split errors) and real split edits (fixing merge errors). Negatives are synapse partners and spatially adjacent segments (for split-error correction) and skeleton junctions on proofread neurons (for merge-error identification). Each sample is rendered as 3 orthographic mesh-geometry views (7 channels: normals, depth, two segment masks, silhouette) and 4 EM slice views (3 channels: EM plus two segment masks). Train/val/test splits are assigned by (80 µm)^3 spatial cubes (75/12.5/12.5).

The model is one ImageNet-initialized ViT-B/16 (224x224) with two patch embeddings, a 7-channel one for geometry and a 3-channel one for EM, feeding a shared encoder. Classification heads on the CLS token cover split-error correction, merge-error identification and an auxiliary synapse task, and a CNN decoder predicts a 2-channel mask for merge-error correction. It is trained jointly across species, modalities and tasks with masked cross-entropy (label smoothing 0.1) plus a permutation-invariant CE+Dice mask loss, using AdamW with a cosine schedule for 20 epochs. At test time, view probabilities are averaged within each operation and thresholded at 0.5. Table 1 compares the full model with geometry-only and EM-only variants. The text says modalities and channels can be ablated independently at inference time, and channel dropout is used in training.

### Claim
On the held-out spatial test split, the jointly trained mesh+EM ViT-B reaches 93.0% [92.7, 93.2] per-operation balanced accuracy on merge-error identification, versus 90.6% [90.4, 90.9] for geometry-only and 91.1% [90.9, 91.4] for EM-only. On split-error correction it reaches 97.0% [96.9, 97.2] versus 96.2% and 94.2%.

### Claim Source
Table 1, page 6

### Metric
Per-sample (per-operation, views averaged) balanced accuracy at threshold 0.5, higher is better; brackets are 95% cluster-bootstrap CIs over operations (one training run, no seed variance reported)

### Comparison
Full ViT-B (geometry + EM views) vs. the same ViT-B with only geometry views and with only EM views; human expert reference (93.0% split, 84.1% merge) is also reported

### Falsification Criterion
On the released test split, the full mesh+EM ViT-B's merge-error bAcc is not above both single-modality variants by more than their CIs (e.g. a gap under ~1 point), or its split-error bAcc does not exceed the geometry-only variant.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x600 at 0x1CBD1FDDFD0>

### Image Kind
table

### Caption
Table 1: Peak performance and ablations on the held-out test set. Per-sample (one prediction per operation; views aggregated). bAcc is reported at threshold 0.5 alongside mIoU (mask GT is rendered on geometry views only, so the EM-only row's mIoU is '—'). Brackets are 95% cluster-bootstrap confidence intervals.

### Arxiv Url
https://arxiv.org/abs/2606.21116

### Openreview Url
https://openreview.net/forum?id=ceOs8fK1Ev

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.21116

###  Split
train

---

## Paper 663
### Arxiv Id
2606.21271

### Title
Reward-free Pretraining for Reinforcement Learning via Occupancy Coverage Maximization

### Authors
['Marco Pratticò', 'Pietro Novelli', 'Massimiliano Pontil', 'Carlo Ciliberto']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In sparse-reward reinforcement learning the agent gets no useful signal until it reaches the goal, so the behavior it starts with matters a lot. Reward-free pretraining lets the agent interact with the environment before any reward is defined. Many intrinsic-reward methods (RND, SMM, APT, CIC) collect diverse data during pretraining, but their objectives change as the data changes, so the final policy may only visit a small region even though the replay buffer is diverse. When the downstream reward cannot be evaluated offline to relabel stored data, what transfers is the policy itself, so the final policy's coverage is what matters.

### Method
ROVER pretrains a stationary policy to minimize the squared RKHS norm of the kernel mean embedding of its discounted state occupancy, J(pi) = ||mu_{d^pi}||^2, which with a Dirac kernel equals the sum of squared state-occupancy probabilities (equivalent to maximizing Rényi-2 entropy or matching the uniform distribution in MMD). Each round it collects transitions with the current policy, learns an L1-normalized state representation phi with an InfoNCE next-state prediction loss, fits a linear transition operator by kernel ridge regression from state-action features phi(x) ⊗ e_a to next-state features (with a Nyström approximation), and then runs closed-form policy mirror descent using the dual gradient of J through the resolvent (I - gamma T P_pi)^{-1}. The transition operator is augmented with a virtual absorbing 'sink' state with norm epsilon so that unsupported state-action pairs are routed to the sink instead of to zero.

Figure 3 evaluates coverage on two custom MiniGrid-style environments with 4 discrete actions: Maze (108 states) and Multiple Rooms (5 rooms in a corridor, 109 states, horizon 300), with either one-hot state observations or 84x84 RGB pixels. Baselines are CIC, SMM, ICM-APT and RND (following the URLB codebase). The bottom row ('Resampling') takes each method's final pretrained policy and plots the percentage of states visited as a function of the number of environment observations collected by rolling out that policy (up to 10 x 10^3). The top row ('Replay') plots coverage of the replay buffer during pretraining (up to 100 x 10^3).

### Claim
Rolling out each method's final reward-free pretrained policy in the one-hot-state Maze, ROVER's policy visits about 100% of states within about 6 x 10^3 observations, while the best baseline (CIC) reaches only about 52% after 10 x 10^3 observations and ICM-APT, SMM and RND stay at or below about 10%; similar gaps hold in the pixel Maze and both Multiple Rooms settings.

### Claim Source
Figure 3 (bottom row), page 9

### Metric
State coverage (% of reachable states visited), higher is better, as a function of environment observations collected with the final pretrained policy; lines are means with shaded bands whose definition and number of seeds are not stated; values below are read off the plot and approximate

### Comparison
Final pretrained policy of ROVER vs. final pretrained policies of CIC, SMM, ICM-APT and RND, same environments and observation budget

### Falsification Criterion
Re-running pretraining for ROVER and at least one strong baseline (e.g. CIC) on the one-hot Maze or Multiple Rooms environment, ROVER's final policy does not reach clearly higher coverage within 10 x 10^3 observations (e.g. less than 20 percentage points above the best baseline, or below about 90% itself).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1350x750 at 0x1CBD1FDE000>

### Image Kind
figure

### Caption
Figure 3: State-space coverage sample efficiency in Multi-Rooms and Maze. On the x-axis, the observations are obtained by sampling from the environment. Top: pretraining samples required to reach full coverage. We displayed values until 100 × 10^3. The red-dotted line shows when the full coverage is reached by resampling with ROVER's learned policy. Bottom: samples required to reach full coverage by resampling from the final policy. We displayed values until 10 × 10^3, an order of magnitude less than exploring from scratch.

### Arxiv Url
https://arxiv.org/abs/2606.21271

### Openreview Url
https://openreview.net/forum?id=tzOD9WpnO4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.21271

###  Split
train

---

## Paper 664
### Arxiv Id
2606.21982

### Title
CoDMD: Copula-aware Distribution Matching Distillation for Fast Video Generation

### Authors
['Wenhu Zhang', 'Kun Cheng', 'Changyuan Wang', 'Shiyao Li', 'Yuechen Zhang', 'Wenbo Li', 'Jiajun Zha', 'Jingyi Zhang', 'Kang Zhao', 'Jiaya Jia']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video diffusion models such as Wan-2.1 need about 50 denoising steps with classifier-free guidance (100 network evaluations) per clip, which is slow to deploy. Distribution Matching Distillation (DMD) trains a few-step student by pushing its output distribution toward the teacher's with a reverse-KL gradient built from the difference between a frozen teacher score and an online 'fake' score model. At 4 steps, DMD-distilled video models often show weak or collapsed motion, broken layouts and oversaturation. The authors argue this happens because DMD's gradient is coordinate-wise and does not constrain relations across samples or across frames.

### Method
CoDMD adds a relational regularizer to standard DMD that reuses the teacher and fake-model predictions already computed in each DMD step. At batch level, each video is average-pooled over frames and space to a C-dim channel vector and a B_g x B_g cosine-similarity matrix is built (gathered across GPUs); at frame level, each frame is pooled over space and an F x F cosine-similarity matrix is built per video. This is done for the student output (S_stu), the teacher prediction (S_real) and the fake-model prediction (S_fake). The loss is KL(softmax((S_stu - (S_fake - S_real))/tau) || softmax(S_stu/tau)) with the target detached, tau = 0.1. The total generator loss is L_DMD + 0.1 * L_batch + 0.1 * L_frame.

The official 50-step Wan-2.1-T2V teachers (1.3B and 14B) are distilled into 4-step students at 832x480, 81 frames, CFG 3.5, using text prompts only (no real videos). The 1.3B setting uses batch size 128, student lr 2e-6, fake-score lr 4e-7 and 5 fake-score updates per student update. Models are scored with the VBench protocol (Quality, Semantic and Total scores). All baselines are re-evaluated in the authors' codebase; DMD is the primary baseline and is the same recipe with the relational weights set to 0.

### Claim
Distilling Wan-2.1-T2V-1.3B into a 4-step student, adding the copula-aware relational loss to DMD raises the VBench Total score from 83.38 to 84.46 (Quality 84.53 -> 85.50, Semantic 78.78 -> 80.27), with a similar gain at 14B (83.81 -> 84.87).

### Claim Source
Table 1, page 7

### Metric
VBench Total score (higher is better), plus Quality and Semantic sub-scores; single run, no ± reported

### Comparison
CoDMD (DMD + batch- and frame-level relational loss, lambda = 0.1) vs. plain DMD, both 4-step students of the same Wan-2.1-T2V teacher, evaluated in the same codebase; rCM, sCM, DCM, AVD and the 50-step teacher also listed

### Falsification Criterion
A 4-step DMD student and a CoDMD student trained under the same recipe on Wan-2.1-T2V-1.3B differ by less than about 0.5 VBench Total points, or the gap falls within the spread across training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x622 at 0x1CBD1FDE1B0>

### Image Kind
table

### Caption
Table 1: VBench results for Wan-2.1-T2V on 480p resolution. A full per-attribute breakdown is provided in Appendix C, where CoDMD leads on the majority of individual VBench dimensions.

### Arxiv Url
https://arxiv.org/abs/2606.21982

### Openreview Url
https://openreview.net/forum?id=AtixmYM4CB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.21982

###  Split
train

---

## Paper 665
### Arxiv Id
2606.22352

### Title
On the Sparsity-Storage-Accuracy Tradeoff in Parsimoniously Activated Dictionary Learning

### Authors
['Zihui Zhao', 'Yang Li']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Dictionary learning represents each data vector as a sparse combination of learned atoms. Classical L1 sparse coding controls how many coefficients each sample uses, but not how many atoms the whole dataset uses, and that second number determines storage cost. A family of methods adds a row-wise L-infinity penalty that charges for each atom used by any sample, but their two regularization weights have to be tuned by grid search. This paper derives that objective as MAP estimation under a Beta coefficient prior plus a latent per-atom activation variable. From that derivation it gets closed-form estimates of lambda1, lambda2 and the activation threshold delta, so the method is claimed to need no hyperparameter search while reconstructing better with fewer active atoms.

### Method
PADL minimizes ||X - DR||_F^2 + lambda1 ||R||_1 + lambda2 sum_k ||r_k||_inf over a dictionary D (unit-norm columns) and coefficients R projected to [0,1], using alternating projected gradient descent. After a warm-up phase of t_s iterations with (lambda1, lambda2, delta) = (0, 1, 0), it fits Beta(1, beta) to the empirical coefficients, sets lambda1 = beta - 1 and lambda2 = 1, solves Eq. 13 for the optimal activation threshold delta*, reinitializes, and trains. At test time D is fixed and only R is solved.

Data: CIFAR-100 and SVHN images converted to grayscale, cut into non-overlapping 8x8 patches (d = 64), with 20,000 random training patches and 2,000 test patches. The nominal dictionary has K = 128 atoms. The matched baseline 'L1-Regularized DL' is the same learner without the L-infinity term (also listed as 'w/o L-infinity' in the Table 4 ablation). The metrics are test-patch RMSE, PSNR and SSIM, given as mean +/- std over 10 repeated runs.

### Claim
On CIFAR-100 grayscale 8x8 patches with a 128-atom dictionary, PADL reaches test PSNR 20.56 +/- 0.55 dB versus 18.98 +/- 0.54 dB for the same dictionary learner with only L1 regularization (RMSE 0.099 +/- 0.009 vs 0.112 +/- 0.006), over 10 runs.

### Claim Source
Table 2, page 8 (same numbers with more decimals in Table 10, page 23; the ablation in Table 4, page 8)

### Metric
Test-patch PSNR in dB (higher is better); RMSE and SSIM are also reported. +/- is the standard deviation over 10 repeated runs.

### Comparison
PADL (L1 + row-wise L-infinity, data-estimated lambda1, lambda2, delta*) vs. L1-Regularized DL (same pipeline without the L-infinity term), on CIFAR-100. Other baselines (KSVD, DDL, GDDL, BPFA, IBP, CRsAE, JumpReLU SAE) are listed for context.

### Falsification Criterion
Under the same protocol and 10 runs, PADL's mean CIFAR-100 PSNR exceeds the L1-only baseline's by less than about 0.55 dB (one std), or not at all; or PADL does not reach that PSNR with fewer active atoms than the L1-only dictionary.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x350 at 0x1CBD1FDE2D0>

### Image Kind
table

### Caption
Table 2: Reconstruction performance comparison on CIFAR-100 and SVHN. For recent baselines and PADL, results are reported as mean ± standard deviation over 10 repeated runs.

### Arxiv Url
https://arxiv.org/abs/2606.22352

### Openreview Url
https://openreview.net/forum?id=Ck8F9vHTAH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.22352

###  Split
train

---

## Paper 666
### Arxiv Id
2606.22521

### Title
Robust Diffusion Models via Divergence-Induced Weighted Denoising

### Authors
['Lei Li', 'Yuexiao Dong']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion models are trained with a weighted mean squared error on the denoising residual, so every training image counts equally however corrupted or atypical it is. When part of the training set is corrupted, those images pull the model toward generating artifacts. The paper asks whether swapping the quadratic loss for a bounded-influence transformation, derived from an f-divergence, makes diffusion training robust to such contamination, as redescending losses do in robust M-estimation.

### Method
With the standard ε-parameterization, the per-step mismatch is m_t = w_t ||ε − ε_θ(x_t, t)||^2, with w_t = β_t^2 / (2 α_t (1 − ᾱ_t) σ_t^2). Standard DDPM (KL) minimizes m_t. The proposed objective minimizes h_G(m_t), so each sample's gradient is multiplied by the influence weight h'_G(m_t). For squared Hellinger (HD), h_HD(m) = 4(1 − e^{−m/4}) and the weight is e^{−m/4}. For the negative exponential divergence (NED), h_NED(m) = E[e^{1−U_m}] − 1 with log U_m ~ N(−m, 2m); it has no closed form, and the weight h'_NED(m_t) is approximated with 64-node Gauss–Legendre quadrature over U_m. The update is θ ← θ − η h'_G(m_t) w_t ∇_θ||ε − ε_θ(x_t, t)||^2; nothing else in DDPM training changes. Baselines: Huber loss (δ=1.0) and clipped MSE (threshold τ=10); the paper does not say whether these act on the raw residual or on m_t.

Setup: 35M-parameter DDPM U-Net (128 base channels, multipliers (1,2,2,2), attention at 16×16), linear β schedule from 1e-4 to 0.02, T=1000, Adam lr 2e-4, batch 128, bf16, gradient clipping 1.0, 100K steps, unconditional. Contamination: a fraction ε of CIFAR-10 training images is replaced by a uniform mixture of four corruptions (8×8 patch noise, Gaussian blur σ=1.5, salt-and-pepper p=0.05, contrast shift ±0.4). FID uses 5K samples from a 50-step DDIM sampler, computed against the clean test split.

### Claim
On CIFAR-10 with 30% of training images corrupted, training the DDPM with the HD or NED divergence-induced loss gives FID 56.2 and 55.1, versus 94.0 for Huber loss and 90.5 for clipped MSE (single seed, 100K steps).

### Claim Source
Table 3, page 8

### Metric
FID on 5K samples vs. the clean CIFAR-10 test split (lower is better). Table 3 is a single seed (42) with no error bars; Table 2 gives mean ± std over 3 seeds (42, 123, 456) for KL/HD/NED only.

### Comparison
HD and NED losses vs. Huber (δ=1.0) and clipped MSE (τ=10), with identical architecture, hyperparameters and budget, at ε = 0.30 (with ε = 0.10 and 0.20 as supporting rows)

### Falsification Criterion
At ε=0.30, averaged over several seeds, the better of Huber and clipped MSE reaches FID within the cross-seed std of HD/NED, or below them; or the HD/NED advantage at ε=0.30 shrinks to a few FID points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x583 at 0x1CBD1FDE420>

### Image Kind
table

### Caption
Table 2: CIFAR-10 FID (lower is better) at 100K steps under ε-contamination, mean ± std over 3 seeds. Bold: best per row. Table 3: CIFAR-10 FID: divergence-induced objectives vs. standard robust losses (single seed, 100K steps). Bold: best per row.

### Arxiv Url
https://arxiv.org/abs/2606.22521

### Openreview Url
https://openreview.net/forum?id=RdBtgbn9Tb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.22521

###  Split
train

---

## Paper 667
### Arxiv Id
2606.23061

### Title
MotionHalluc: Diagnosing Kinematic Hallucinations in Fine-Grained Motion Reasoning

### Authors
['Weile Guo', 'Shenghong He', 'Danying Mo', 'Chengdong Xu', 'Xuexun Liu', 'Chao Yu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Motion instruction generation asks a model to compare a query video of someone exercising with a reference video and produce corrective feedback (e.g. 'keep your torso more upright'). Large multimodal models often produce instructions that sound plausible but do not match the actual kinematic difference: they get the direction backwards, name the wrong joint, or compare mismatched phases of the movement. MotionHalluc is a benchmark of 1540 closed-form questions over 553 Fit3D video pairs (32 fitness actions) that tests these three failure modes, Directional (DH), Attributional (AH) and Temporal (TH) hallucination. The paper also asks whether giving the model explicit kinematic measurements reduces these errors.

### Method
Benchmark tasks: DH is binary yes/no on whether a human-annotated instruction is accurate for (query, reference); half the items are 'Reversed', with the videos swapped so the correct answer is No. AH is a 2-way choice between a true instruction and a GPT-5-perturbed one (same joint or different joints). TH is a 3-way choice of which reference clip matches the query clip's action phase. Overall accuracy is the mean of DH, AH and TH accuracies. Videos are sampled at 4 FPS; open-source models use greedy decoding, and API models are averaged over 3 runs.

PPV (Perceive-Parse-Verify) is training-free. (1) Get 3D motion for both videos: 4D-Humans reconstruction plus DTW alignment, or, in the PPV-GT variant, Fit3D ground-truth motion capture (22-joint HumanML3D skeleton). (2) A text-only semantic parser (gemini-3-flash-preview) turns the action description and each candidate instruction into structured calls from a fixed library of 4 frame-localization functions (extremum of a joint angle, joint-axis offset, pelvis height, or bone-to-world-direction angle) and 4 measurement functions (three-joint angle, joint-axis offset, pelvis Y, bone-to-world angle). (3) These are executed on both motion sequences, and the resulting query vs. reference measurements are given as text to the evaluated model along with the original videos and question.

### Claim
Adding PPV kinematic measurements computed from ground-truth motion raises overall MotionHalluc accuracy for all five evaluated LMMs, with paired 95% bootstrap CIs on the gain excluding zero, e.g. LLaVA-OV-1.5-8B 48.37 -> 59.65 (+11.28 [9.07, 13.51]), InternVL3.5-8B +6.58 [4.16, 9.08], Qwen3-VL-8B +4.96 [2.60, 7.29], Gemini-3-Flash +18.03 [15.30, 20.62].

### Claim Source
Table 9 (Appendix H.1), page 22; reconstructed-motion version in Table 3, page 7

### Metric
Overall accuracy (%) = mean of DH, AH, TH accuracies, higher is better. Brackets are percentile 95% CIs from 10,000 action-stratified cluster bootstrap resamples (video pairs as clusters, same draws for Base and PPV-GT). The LOAO range is the min-max gain over 32 leave-one-action-out evaluations.

### Comparison
Each model with PPV-GT measurements injected vs. the same model on the same questions without measurements (Base)

### Falsification Criterion
Re-running Base and PPV-GT on MotionHalluc for any of the open models (LLaVA-OV-1.5-8B, InternVL3.5-8B, Qwen3-VL-8B) gives an overall-accuracy gain whose 95% cluster-bootstrap CI includes zero, or a gain far below the reported interval (e.g. < +9 pp for LLaVA-OV-1.5-8B, < +4 pp for InternVL3.5-8B).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x344 at 0x1CBD1FDE480>

### Image Kind
table

### Caption
Table 9: Overall accuracy under Base and PPV-GT. Accuracy is reported in percent; gains (PPV-GT minus Base) are in percentage points. Brackets denote 95% bootstrap confidence intervals. Gains use unrounded scores. The LOAO range gives the minimum and maximum gains across 32 action exclusions.

### Arxiv Url
https://arxiv.org/abs/2606.23061

### Openreview Url
https://openreview.net/forum?id=6aIVKV32ea

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.23061

###  Split
train

---

## Paper 668
### Arxiv Id
2606.23254

### Title
SteerVTE: Seamless Video Text Editing with Style and Glyph Control

### Authors
['Kai Zeng', 'Moran Li', 'Zhengwei Wang', 'Yingchen Yu', 'Yiheng Lin', 'Ruichuan An', 'Ming Lu', 'Qi She', 'Wentao Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Visual text editing means replacing the text in an image or video with new text while keeping the original font, color and effects and leaving everything else unchanged. Image text editors are strong, but applying them frame by frame causes flicker and style drift. Editing only the first frame and propagating it with image-to-video generation loses fidelity to the source video. General video editing models built on video foundation models (Wan, HunyuanVideo, LTX) have weak text-rendering priors and tend to produce garbled or unedited text. Video text editing therefore needs character-level accuracy, style fidelity and temporal coherence all at once.

### Method
SteerVTE freezes the VACE 14B video diffusion transformer and adds a Text Context Adapter (LoRA rank 64 plus two linear connectors) that injects three signals. (1) Mask-guided positional conditioning: VAE latents of the masked foreground and background, the downsampled mask, and the VAE latent of a line-level glyph image of the target text rendered in a neutral font. (2) A style encoder: Qwen2.5-VL-3B reads the masked text crop from one source frame with a prompt about typography; its last two hidden states are projected and fed in by cross-attention. (3) A character-level glyph encoder: each target character is rendered separately and encoded with PP-OCRv3, then fed in by cross-attention. Training follows a three-stage curriculum: connectors only on 500k easy synthetic images; connectors plus LoRA on 300k real image edits derived from AnyWord-3M; then 200k hard synthetic 49-frame videos with flow matching plus the GLAS loss (a mask-weighted latent loss with gamma = 3.0, plus an OCR feature/CTC loss on decoded frames with lambda = 0.1, applied only for t < 0.3).

Evaluation uses VTE-Bench-Synth: 100 synthetic videos (50 easy, 50 hard) with ground-truth edited videos. Five frames are sampled per video and OCR'd with PP-OCRv4, which differs from the PP-OCRv3 used in training. The text metrics are precision, recall, F-score, NED (1 minus normalized Levenshtein distance) and sentence accuracy (exact string match). Baselines get the source video, mask (if supported), a line-level glyph image and the prompt 'Change the text from {source} to {target}, while keeping the text style consistent.' All open-source models use 20 sampling steps. Seedance 2.0 is called through its official 480p API.

### Claim
On VTE-Bench-Synth (100 synthetic videos), SteerVTE reaches sentence accuracy 0.61 and NED 0.962, compared with 0.33 and 0.863 for the strongest baseline, Seedance 2.0. Every open-source video editor, including its own backbone VACE given the same mask and glyph image, scores NED at or below 0.16, and the per-frame image editor FLUX-Text scores 0.28.

### Claim Source
Table 1, page 7

### Metric
Sentence accuracy (exact OCR match with PP-OCRv4, higher is better) and NED (higher is better), averaged over 5 sampled frames and 100 videos. Single run, no error bars or seeds reported.

### Comparison
SteerVTE vs. FLUX-Text (per-frame image editing), VACE, VideoPainter, VIVA, UniVideo, Kiwi-Edit and Seedance 2.0 on the same benchmark inputs (Table 1); Appendix Table 7 adds STRIVE*, TextCtrl, AnyText2 and FLUX2, all of which score below Seedance 2.0.

### Falsification Criterion
On a regenerated VTE-Bench-Synth style benchmark, SteerVTE's sentence accuracy is not clearly above Seedance 2.0's (for example, a gap under 10 points), or its NED does not exceed Seedance 2.0's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x355 at 0x1CBD1FDE690>

### Image Kind
table

### Caption
Table 1: Quantitative comparison on VTE-Bench-Synth. SteerVTE consistently outperforms other approaches across all metrics, including OCR accuracy and style consistency. Bold is the best.

### Arxiv Url
https://arxiv.org/abs/2606.23254

### Openreview Url
https://openreview.net/forum?id=vMuUnsiZxf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.23254

###  Split
train

---

## Paper 669
### Arxiv Id
2606.23669

### Title
GeoFidelity-Bench: Evaluating Block-Conditioned Geographic Fidelity in Text-to-Image Street-View Generation

### Authors
['Kaizhen Tan']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Text-to-image models can produce believable street scenes for a prompt like 'a street in New York City', but standard metrics (FID, CLIPScore, LPIPS) measure image quality or text alignment and cannot tell whether an image looks like the requested place or just a generic version of the city. GeoFidelity-Bench tests geographic fidelity at the level of named street blocks: each block (a named OpenStreetMap way, or a segment of one) has a panel of real Mapillary street-view images, so generated images can be compared with the real appearance of that street and with other streets in the same city.

### Method
The benchmark has 112 named street blocks in 25 cities, each with a filtered panel of real Mapillary images (7,563 block-image assignments, at least 25 and on average 67.5 per block; four images per block are held out as real queries and the rest form the reference panel). Prompts come in three levels sharing a photorealistic, daytime, clear-weather suffix: L0 'taken in {city}, {country}'; L1 'taken on {street} in the {neighborhood} district of {city}, {country}'; L2 = L1 plus 'near GPS coordinates ({lat}, {lon})'. Six open-weight models (SDXL, SD 3.5 Large, FLUX.1-dev, FLUX.1-schnell, PixArt-Σ, HunyuanDiT) each generate four 1024×1024 images per block and prompt level, with fixed per-model settings (e.g. SDXL 30 steps, guidance 5.0, fp16) and a shared negative prompt (not used for FLUX). L0 images for a block are drawn from a pool of city-only generations for its city.

The main metric, CosSim, encodes every image with DINOv2 ViT-B/14, averages the embeddings within the four-image generated panel and within the block's reference panel, and takes the cosine similarity of the two means. The prompt ablation computes, for each (model, block) pair, CosSim(L1) − CosSim(L0), and reports the mean over the 672 pairs with a 95% interval from 5,000 bootstrap resamples of the matched pairs, plus a city-balanced estimate that averages within each city first.

### Claim
Adding the street and neighborhood names to a city-only prompt (L1 vs. L0) raises DINOv2 panel CosSim to the target block's real reference panel by +0.036 on average over 672 matched (model, block) pairs (bootstrap 95% CI [0.029, 0.042]; city-balanced +0.042 [0.025, 0.060], positive in 21 of 25 cities), and the gain is positive for all six models (e.g. SDXL 0.512 → 0.536, SD 3.5 Large 0.432 → 0.515).

### Claim Source
Table 6, page 7 (per-model values from Table 5, page 6)

### Metric
CosSim: cosine similarity between mean DINOv2 ViT-B/14 embeddings of the four-image generated panel and the block's real reference panel, higher is better. Brackets are 95% bootstrap intervals; the paper states they use 5,000 resamples of the matched (model, block) pairs, and for the city-balanced column says only that estimates average within each city first and then weight cities equally (no separate resampling unit is specified). Table 5 per-model values have no error bars.

### Comparison
L1 prompts (city + street + neighborhood names) vs. L0 prompts (city + country only), same models, same blocks, same reference panels, paired by (model, block)

### Falsification Criterion
Regenerating L0 and L1 images with the stated settings and scoring them against the released reference panels gives a matched mean CosSim gain whose 95% bootstrap interval includes zero, or (for a single-model check) SDXL's L1 − L0 gain is near zero or negative instead of roughly +0.02.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x238 at 0x1CBD1FDE780>

### Image Kind
table

### Caption
Table 6: Prompt-ablation uncertainty checks for CosSim. Matched units are (model, block) pairs; city-balanced units give each city equal weight.

### Arxiv Url
https://arxiv.org/abs/2606.23669

### Openreview Url
https://openreview.net/forum?id=LSACZLYAsF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.23669

###  Split
train

---

## Paper 670
### Arxiv Id
2606.23993

### Title
Learning to Trigger: Reinforcement Learning at the Large Hadron Collider

### Authors
['Zixin Ding', 'Shaghayegh Emami', 'Giovanna Salvi', 'Cecilia Tosciri', 'Abhijith Gandrakota', 'Jennifer Ngadiuba', 'Nhan Tran', 'Christian Herwig', 'David W Miller', 'Yuxin Chen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LHC experiments keep only a tiny fraction of collisions, using triggers that accept an event when a score (for example total jet transverse energy H_T, or an autoencoder anomaly score) exceeds a threshold. The background acceptance rate has to stay inside a fixed bandwidth (here 100 ± 10 kHz), but pileup and detector conditions drift during a run. Static, hand-tuned thresholds then fall out of the band, and simple feedback controllers such as PID react only to the scalar rate error. The paper casts online threshold tuning as reinforcement learning: keep the rate in the tolerance band while maximizing efficiency on rare signal processes.

### Method
A single scalar threshold is controlled for each trigger (H_T, or the AD reconstruction-loss score from an autoencoder with latent dimension 2). At each micro-step (5,000 events; chunks of 50K events on MC and 20K on CMS) the policy sees a recurrent summary of the last K event scores plus pileup (N_pv), controller context (threshold, observed rate, last change) and near-threshold occupancy features. It picks a discrete threshold increment, clipped by a safety shield. The reward (Eq. 2) combines rate tracking around the target r_B* = 0.25% with tolerance τ = 0.025%, a mix of tt̄ and h→4b signal efficiencies (α = 0.7), and a move penalty (λ1 = 0.25, λ2 = 1.0). GRPO is adapted with γ = 0, sampling G candidate increments and normalizing rewards within the group. GFPO samples G = 64 candidates and keeps K = 16 before normalizing. GFPO-F keeps the 16 with the smallest window rate error. GFPO-FR keeps feasible (in-band) candidates first, ranked by signal efficiency, and pads with the closest-to-feasible candidates if needed. The update is skipped when no candidate is feasible.

Policies are trained on the first 80% of the Monte Carlo background stream, frozen, and deployed with argmax actions and no gradient updates on real CMS Open Data Run 283408 (1.99M background events; the AD autoencoder is trained on Run 283876). Baselines: constant threshold, PID, DSPOT, DQN, DQN-F, PPO, ADT, GRPO, Lagrangian GRPO (L-GRPO) and CPO (with group-relative advantages). InBand is the fraction of steps whose observed background rate lies within [0.225%, 0.275%] (90-110 kHz). The first 10 calibration chunks are excluded.

### Claim
With MC-trained policies frozen and deployed zero-shot on CMS Run 283408, GFPO-F keeps the AD-trigger background rate in the 90-110 kHz band on 0.689 ± 0.04 of steps, vs. at most 0.541 for every baseline (PPO, ADT, GRPO, L-GRPO, CPO; PID 0.405), and on the H_T trigger on 0.99 vs. at most 0.905 (CPO; PID 0.432).

### Claim Source
Table 2, page 6

### Metric
InBand fraction (higher is better): fraction of control steps with background rate inside r_B* ± τ. Values in parentheses are std over 3 training seeds; many entries show (0) because the frozen argmax policy is deterministic or the method is non-learning. MAE, P95|e| and overall and in-band signal efficiencies are also reported.

### Comparison
GFPO-F and GFPO-FR vs. Constant, PID, DSPOT, DQN, DQN-F, PPO, ADT, GRPO, L-GRPO and CPO, all trained on the same 80% MC and deployed frozen on the same CMS run

### Falsification Criterion
On the AD trigger, frozen GFPO-F's InBand on CMS Run 283408 falls to within seed std of the best baseline (about 0.54), or a re-run baseline (e.g. GRPO or CPO) reaches about 0.69; or on H_T, GFPO-F does not exceed CPO's 0.905.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x836 at 0x1CBD1FDE7B0>

### Image Kind
table

### Caption
Table 2: Single-trigger control on CMS data (zero-shot transfer). MC-trained policies from Table 1 are frozen and deployed on real collision data without fine-tuning. GFPO-FR (ours) attains the highest signal efficiency on both triggers and the highest InBand on AD; GFPO-F (ours) attains the lowest MAE on both. See Appendix F.4 for results on online training for CMS data.

### Arxiv Url
https://arxiv.org/abs/2606.23993

### Openreview Url
https://openreview.net/forum?id=xahR4qVXvQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.23993

###  Split
train

---
