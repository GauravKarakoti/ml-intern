# NeurIPS 2026 Papers — Batch 53

## Paper 521
### Arxiv Id
2605.22074

### Title
From Reasoning Chains to Verifiable Subproblems: Curriculum Reinforcement Learning Enables Credit Assignment for LLM Reasoning

### Authors
['Xitai Jiang', 'Wenze Lin', 'Zihan Tang', 'Yang Yue', 'Shenzhi Wang', 'Gao Huang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
RL from verifiable rewards (RLVR), e.g. GRPO, trains LLMs on math by rewarding only a correct final answer. On hard problems, correct rollouts are rare, so whole groups of rollouts get zero reward and give no gradient, and a near-miss attempt gets the same credit as a total failure. Curriculum methods try to help by giving the model hints or partial reference solutions as a prefix, but then the model never has to derive those intermediate steps itself.

### Method
SCRL (Subproblem Curriculum RL) uses an external LLM (DeepSeek-V3.2) to turn each training problem's reference solution into K = 4 self-contained, verifiable subproblems ordered by difficulty, with the 4th equal to the original problem. A curriculum prompt shows all 4 at once, and the policy answers them in one rollout inside tags <p1>...</p1> ... <p4>...</p4>. Each answer is checked separately. Progress-aware correction keeps only the longest solved prefix, so (1,1,0,1) becomes (1,1,0,0). Rewards are then normalized across the rollout group separately for each subproblem position j (subproblem-level normalization), and advantage A_i^(j) is applied only to the tokens inside the <pj> span. Tokens outside the spans get zero advantage.

Mixed-group training: of G = 8 rollouts per problem, 4 come from the curriculum prompt (using the per-span advantages above) and 4 come from the original problem (standard GRPO outcome advantage), all in one clipped objective with no KL term. Training uses verl on hard_1024 (1,024 random problems from a hard competition-math set), lr 1e-6, batch 128, max response 8192, temperature 0.6, 300 steps. The baselines are GRPO, DAPO, QuestA (partial-solution hints, 50% then 25%) and NuRL (self-generated abstract hints), trained on the same data for the same number of steps. Evaluation picks the best-validation checkpoint, samples 64 rollouts per test problem, and reports pass@1 on 7 math benchmarks and their average.

### Claim
On Qwen3-4B-Base trained on hard_1024 for 300 steps, SCRL reaches a 7-benchmark average pass@1 of 35.0, vs. 32.0 for QuestA (best baseline) and 30.9 for GRPO, and is best on every one of the 7 benchmarks.

### Claim Source
Table 1, page 9

### Metric
pass@1 (%) estimated from 64 samples per problem at temperature 0.6, averaged over OlympiadBench, Minerva, MATH-500, AIME24, AIME25, AMC, IMO-Bench (higher is better). Single training run per method; no seeds, std or confidence intervals reported.

### Comparison
SCRL vs. GRPO, DAPO, QuestA, NuRL and SFT, all on the same base model, training data and step budget

### Falsification Criterion
Retraining GRPO and SCRL on Qwen3-4B-Base with the paper's setup, SCRL's 7-benchmark average pass@1 does not beat GRPO by at least about 2 points (paper: +4.1), or it falls below QuestA's average.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1377x716 at 0x1CBD1F587D0>

### Image Kind
table

### Caption
Table 1: Main Results on mathematical reasoning benchmarks. The best results are highlighted in bold, and the second-best results are underlined.

### Arxiv Url
https://arxiv.org/abs/2605.22074

### Openreview Url
https://openreview.net/forum?id=QIDIchi6N0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22074

###  Split
train

---

## Paper 522
### Arxiv Id
2605.22335

### Title
Learning Causal Orderings for In-Context Tabular Prediction

### Authors
['Sascha Xu', 'Sarah Mameche', 'Jilles Vreeken']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Tabular foundation models such as TabPFN predict a target from all other columns using in-context learning, so they can rely on non-causal correlations that break when the data distribution shifts or a mechanism is intervened on. Causal discovery methods can recover which variables cause which, but they are usually per-dataset optimizers that are separate from predictive models. Amortized causal discovery methods (e.g. AVICI) need supervised training on ground-truth graphs. This paper asks whether one in-context transformer can learn a causal variable order without supervision and use it to restrict which features each prediction depends on.

### Method
TabOrder embeds each cell (value plus missingness bit) and runs two transformers that alternate row-wise and column-wise attention. The order-inference branch (6 blocks, width 128) decodes a scalar score s_i per column, averaged over rows. The scores define a hard column-attention mask A_ij = 1(s_j <= s_i), applied as an additive attention bias in the forward pass (scale annealed from -5 to -20), with a sigmoid((s_i - s_j)/t) straight-through relaxation in the backward pass (t annealed from 1.0 to 0.1). The prediction branch (4 blocks) uses this mask for column attention, keeps row attention unrestricted, and decodes a per-cell Gaussian mean and a per-variable variance (averaged over rows). A learned per-cell variance increment is added for each column earlier in the order that is missing in that row (Eq. 7). Training is unsupervised: 20% of entries are masked at random and the Gaussian log-likelihood of the masked entries is maximized. No ground-truth graphs are used. The model is pretrained for 25,000 steps (batch 4, 100,000 datasets in total) on synthetic nonlinear SCMs with 5-10 variables and 512-1024 rows and Gaussian noise (in the non-additive setting, mechanisms are random-Fourier-feature approximations of RBF Gaussian-process draws; Appendix B, C.1).

For the Sachs et al. (2005) flow-cytometry data (11 phosphoproteins), the order learned by TabOrder in a single forward pass is compared with a consensus DAG. This is the bnlearn Sachs network with Erk->Akt and PKC->PKA replaced by PIP3->Akt and PIP2->PKC (Appendix C.2, Figure 9). The metric is topological divergence d_TOP, which counts true edges whose direction disagrees with the order (shown normalized, lower is better). It is computed for each of 13 experimental conditions (b2camp is excluded). Baselines are CAM, SCORE, DAS, NoGAM, NOTEARS, TOPIC, AVICI and the sorting heuristic R2SRT, all run with default settings from public implementations (causal-learn / do-discover).

### Claim
On the Sachs protein-signaling benchmark, TabOrder's inferred causal orders have a mean topological divergence of 0.26 across 13 experimental conditions (0.21 on the reference cd3cd28 condition), lower than every baseline; the best baseline, R2SRT, has a mean of 0.37 (0.35 on cd3cd28), and the other methods range from 0.49 to 0.57.

### Claim Source
Figure 11, page 20 (extends Figure 4b, page 7)

### Metric
Normalized topological divergence d_TOP against the consensus Sachs DAG (lower is better). The paper reports no error bars, seeds or confidence intervals for this experiment.

### Comparison
TabOrder (pretrained, unsupervised order learning) vs. CAM, SCORE, DAS, NoGAM, NOTEARS, TOPIC, AVICI and R2SRT on the same 13 Sachs conditions and the same consensus graph.

### Falsification Criterion
With the same consensus graph and conditions, a retrained TabOrder has mean d_TOP across conditions that is not clearly below R2SRT's (e.g. >= 0.35), or it is not the lowest-divergence method on the reference cd3cd28 condition.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1236x1119 at 0x1CBD1F588F0>

### Image Kind
figure

### Caption
Figure 11: Causal Order Inference in Real-World Data (extends Fig. 4b). Shown is the average topological divergence (d_TOP, lower is better) between ground truth and estimated causal orders on the real-world causal discovery benchmark by Sachs et al. [2005]. For each available dataset c (vertical) corresponding to one experimental condition, we show each method (horizontal) and how the causal order pi_c it discovers in dataset c differs from the consensus graph G_c0. The consensus graph G_c0 represents a summary of causal relationships that likely best represents the near-observational condition cd3cd28. Figure 4b reports the corresponding bar-plot results for this condition.

### Arxiv Url
https://arxiv.org/abs/2605.22335

### Openreview Url
https://openreview.net/forum?id=Htb1iiN3Fx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22335

###  Split
train

---

## Paper 523
### Arxiv Id
2605.22469

### Title
MaSC: A Masked Similarity Metric for Evaluating Concept-Driven Generation

### Authors
['Patryk Bartkowiak', 'Lennart Petersen', 'Bartosz Kotrys', 'Dominik L Michels', 'Soeren Pirk', 'Wojtek Palubicki']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Papers on subject-driven text-to-image personalization (DreamBooth, IP-Adapter, etc.) report Concept Preservation (CP, does the generated subject look like the reference?) with CLIP-I or DINO image-image cosine, and Prompt Following (PF) with CLIP-T. DreamBench++ collected human ratings and showed that these metrics agree with humans only at about Krippendorff α ≈ 0.3, roughly half the inter-annotator agreement, while GPT-4o judges do much better but are API-bound and opaque. The authors argue that the gap comes from global pooling, which mixes the subject with the background that humans ignore when judging identity, rather than from the encoder.

### Method
MaSC encodes the reference image and the generated image once each with a frozen SigLIP2 SO400M-NaFlex vision tower (N = 1024 patch tokens for square inputs). A foreground mask of the subject, obtained on DreamBench++ with SAM3 prompted by the subject's canonical name, is downsampled to the patch grid (bilinear, threshold 0.5). The CP score (masked-maxcos) is: for each reference patch inside the reference foreground mask, take the maximum cosine similarity against all patches of the generated image (no mask on the output side), then average over the foreground reference patches. Pairs whose output mask covers under 5% of the image are dropped, and subjects whose reference mask covers under 5% are dropped entirely; this filter is applied to all metrics.

Scores are compared with pooled DreamBench++ human CP ratings using Krippendorff α (and Spearman ρ) on a 7,135-key subset that is the intersection on which all metrics were scored. Baselines include the same SigLIP2 checkpoint with its global attention pool and image-image cosine (same-backbone ablation), DreamSim, DINOv3, DIFT-SDXL, DINO-I, AM-RADIO C-RADIOv4-SO400M, CLIP-I, and the GPT-4V and GPT-4o judge scores shipped with DreamBench++.

### Claim
On the 7,135-key DreamBench++ concept-preservation subset, MaSC's masked-maxcos score reaches Krippendorff α = +0.471 with pooled human ratings, above the same SigLIP2 SO400M-NaFlex checkpoint with global pooling (+0.369) and every other non-LLM metric tested, the best of which is DreamSim (+0.421).

### Claim Source
Table 1, page 6

### Metric
Krippendorff α (higher is better) between metric scores and pooled human CP ratings; Spearman ρ also reported. No error bars, CIs or bootstrap are reported (the metric is deterministic).

### Comparison
MaSC (SigLIP2 patch tokens + masked-maxcos) vs. SigLIP2 global pool on the same checkpoint, DreamSim, DINOv3, DIFT-SDXL, DINO-I, AM-RADIO, CLIP-I; GPT-4V and GPT-4o judge scores as reference points

### Falsification Criterion
Recomputing on the same DreamBench++ subset, MaSC's α does not exceed the same-backbone SigLIP2 global-pool α by a clear margin (e.g. the 0.102 gap shrinks to near zero), or DreamSim (or another non-LLM baseline) matches or exceeds MaSC's α.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x488 at 0x1CBD1F58950>

### Image Kind
table

### Caption
Table 1: Concept Preservation on DreamBench++. Krippendorff α (Kd_o) and Spearman ρ against pooled human ratings on the 7,135-key apples-to-apples subset. Bold: ours — the only non-LLM, non-human metric to beat GPT-4V; sits Δα = −0.028 behind GPT-4o and reaches 72% of the honest human inter-rater ceiling.

### Arxiv Url
https://arxiv.org/abs/2605.22469

### Openreview Url
https://openreview.net/forum?id=s74oBrTreh

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22469

###  Split
train

---

## Paper 524
### Arxiv Id
2605.22507

### Title
Generative Modeling by Value-Driven Transport

### Authors
['Pablo Moreno-Muñoz', 'Adrian Müller', 'Gergely Neu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Most generative models (diffusion, flow matching, Schrödinger bridges) learn a continuous-time vector field and need many numerical integration steps at sampling time. Optimal transport (OT) paths with squared Euclidean cost are straight lines between coupled source and target points, so a model that learns the OT solution should in principle sample in very few steps. This paper casts dynamic OT as a discrete-time stochastic control problem with H+1 steps and learns the problem's value function directly. The question is whether the learned transport really is straight enough to sample in few steps.

### Method
The discrete-time dynamic OT problem is written as a linear program over occupancy measures, whose dual variables are value functions V_h. The value-driven transport (VDT) policy moves a state as x_{h+1} = x_h - (1/(H_test+1)) ∇_x V(x_h, h/H_test). Training (Algorithm 1) uses a single neural network V_θ(x, t). For each minibatch of source and target samples it initializes particle pairs for every time step on the linear interpolation between coupled source and target points (Eq. 9), runs K=5 noisy Wasserstein gradient-descent steps on the particles (Eq. 7, stepsize 0.5, noise 1e-3), and then takes an Adam step on θ using the dual gradient of Eq. 8. 'VDT+' couples each minibatch with an exact OT matching (Hungarian algorithm via scipy linear_sum_assignment); plain 'VDT' uses the naive (independent) pairing. Both train with horizon H=100.

2D setup (Appendix D.1): the value network is a 3-layer MLP with 64 units and a 32-dim time embedding; batch 100, T=20,000 Adam steps, lr 1e-4. Source is a standard Gaussian and targets are moons, scurve and 8gaussians; the fourth task is moons to 8gaussians. Evaluation uses 10,000 generated samples. The metrics are the W2 distance to a fresh target sample, computed with the Hungarian algorithm, and the path energy sum_h c(X_h, X_{h+1}), which should approach the squared W2 'oracle' for OT paths. All results are the mean ± std over 5 runs, for test horizons H_test from 1 to 100.

### Claim
On the four 2D benchmarks, OT-initialized VDT+ trained with H=100 and sampled with only 10 steps matches its 100-step W2 within one std (e.g. moons-8gaussians 0.626 ± 0.097 vs 0.652 ± 0.151). Its 10-step path energy is near the OT oracle (29.99 ± 0.28 vs oracle 30.02 on moons-8gaussians), whereas 10-step naive-coupling VDT reaches W2 1.360 ± 0.077 with path energy 76.49 ± 2.68.

### Claim Source
Table 2, page 26 (Appendix D.1); subset shown in Table 1, page 8

### Metric
Wasserstein-2 distance between generated and target samples (lower is better) and path energy (closer to the oracle squared-W2 is better); mean ± 1 std over 5 independent runs

### Comparison
VDT+ (OT minibatch coupling for particle initialization) vs VDT (naive coupling), both run by the authors with the same architecture and training budget, across test horizons H_test in {1, 2, 5, 10, 20, 50, 100}; path energy also compared to the oracle squared-W2 estimate

### Falsification Criterion
Refuted if 10-step VDT+ W2 is worse than 100-step VDT+ W2 by more than one std on the datasets, or if 10-step VDT+ path energy is not close to the oracle (for example, more than 10% above it on moons-8gaussians), or if VDT+ does not beat naive VDT at 10 steps by more than the reported std on moons, scurve and moons-8gaussians (W2) and on all four datasets (path energy).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x730 at 0x1CBD1F58A40>

### Image Kind
table

### Caption
Table 2: Sampling quality as measured by Wasserstein-2 distance to target and path energy for the 2D experiments. We report the mean and standard deviation of 5 independent runs, with best results highlighted in bold (somewhat generously, to help guide the attention of the reader). Results for all competing methods taken from Tong et al. [58]. Methods marked with "+" use an OT coupling for forming minibatches, and methods using a full OT plan over the entire data set for initialization are marked with "++".

### Arxiv Url
https://arxiv.org/abs/2605.22507

### Openreview Url
https://openreview.net/forum?id=ThBmruiLEV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22507

###  Split
train

---

## Paper 525
### Arxiv Id
2605.22607

### Title
Enhancing Gaze Reasoning in Vision Foundation Models for Gaze Following

### Authors
['SHIJING WANG', 'Yihua Cheng', 'CHAOQUN CUI', 'Yaping Huang', 'David Wong', 'Alexandros Neophytou', 'Hyung Jin Chang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Gaze following means predicting where a given person in an image is looking, output as a heatmap over the image. Recent methods such as GazeLLE use a frozen vision foundation model (DINOv2) as the scene encoder plus a light decoder that takes the queried head position, and they set the state of the art. The authors argue that these models often predict semantically salient objects (a held phone, a conversation partner, the center of an event) rather than following the person's actual gaze direction. So they do well when the target is the salient object and poorly when it is not. Improving true 'gaze reasoning' without hurting the scene understanding the foundation model already provides is the goal.

### Method
The method is built on GazeLLE: a frozen DINOv2 backbone (ViT-B or ViT-L), a lightweight gaze decoder trained with a BCE heatmap loss, and an optional in/out head. Head-Conditioned Local LoRA (HCLoRA) adds LoRA branches to the frozen backbone projections, Y = W(X) + (XA ⊙ M(b)) B. M(b) is produced by a small gating network from a Gaussian map centred on the queried head box, so the low-rank update mostly acts on tokens near the head. The out-of-cone (OOC) penalty attaches small auxiliary heads to the low-rank features of the last L = 4 adapted layers. Each head produces a spatially softmaxed gaze-evidence map, and the loss is the probability mass falling outside a soft 30° cone (α = 40) from the head centre towards the ground-truth gaze point, weighted by λ = 0.02. Training on GazeFollow uses 448×448 inputs, 15 epochs, batch size 60, Adam at lr 1e-3 with a cosine schedule.

For evaluation, the GazeFollow test set (in-frame only) is split into 3,179 'consistent' and 1,603 'inconsistent' samples. Qwen3-VL-32B-Instruct is prompted to box up to four semantically plausible attention targets for the queried person (hand object, social target, action target, semantic centre). A sample is consistent if more than half of its ground-truth gaze annotations fall inside one of the boxes. Metrics are AUC, average and minimum L2 distance (normalised image coordinates), and average and minimum angular error between the predicted and ground-truth gaze directions from the head centre. Baselines run with the same backbone are GazeLLE and GazeLLE with full fine-tuning, VPT, or standard LoRA.

### Claim
On the GazeFollow inconsistent subset (1,603 samples where the gaze target is not a VLM-identified salient region), HCLoRA + OOC with a ViT-B backbone reduces Avg. L2 to 0.1353 and Min. Ang. to 4.85°, compared with 0.1519 / 7.22° for GazeLLE and 0.1487 / 6.86° for GazeLLE + standard LoRA. On the consistent subset it stays at least as good (Avg. L2 0.0777 vs. 0.0834 and 0.0789).

### Claim Source
Table 1, page 7

### Metric
Avg. L2 and Min. L2 (lower is better, normalised image coordinates), Avg./Min. angular error in degrees (lower is better), AUC (higher is better). Single run, with no error bars or seeds reported.

### Comparison
Ours (ViT-B, HCLoRA + OOC penalty) vs. GazeLLE, GazeLLE + FT, GazeLLE + VPT and GazeLLE + LoRA, all on the same frozen DINOv2 ViT-B and evaluated on the same consistent/inconsistent split

### Falsification Criterion
Retrained on GazeFollow with ViT-B, HCLoRA + OOC fails to beat GazeLLE + standard LoRA on inconsistent-subset Avg. L2 by a clear margin (e.g. the gap is under ~0.005 or within the seed-to-seed spread of the baselines). Or its gain on the inconsistent subset is no larger than on the consistent subset.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x488 at 0x1CBD1F58BF0>

### Image Kind
table

### Caption
Table 1: Comparison with state-of-the-art gaze-following methods on GazeFollow. Our method shows best performance, with particularly large improvements on the inconsistent subset.

### Arxiv Url
https://arxiv.org/abs/2605.22607

### Openreview Url
https://openreview.net/forum?id=7qK9e9Gt6l

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22607

###  Split
train

---

## Paper 526
### Arxiv Id
2605.22629

### Title
H-Flow: Self-supervised Human Scene Flow via Physics-inspired Joint Multi-modal Learning

### Authors
['Zhanbo Huang', 'Xiaoming Liu', 'Yu Kong']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Dense 3D scene flow assigns a motion vector to every visible point, which is what is needed to capture clothing and soft-tissue motion on people. Parametric body models (SMPL-style meshes driven by linear blend skinning) recover skeletal pose but cannot represent surfaces that move independently of the skeleton, such as a skirt. Generic scene flow methods are dense but rely on local rigidity priors that break on articulated, non-rigid human bodies, and there is no real-world dense ground truth for human scene flow to supervise a model directly.

### Method
H-Flow is a single transformer over a frozen DINOv3 ViT-L/16 backbone that jointly predicts per-pixel depth, forward 3D scene flow, a soft human mask, 3D joint positions and camera from monocular video (DPT-style dense head for depth/flow/mask, learnable query tokens for pose and camera). It is trained with no flow ground truth, using four physics-inspired constraints as losses: silhouette edge alignment (depth/flow gradients pulled to the mask boundary), skeletal-surface coupling (flow of each unprojected foreground point must match the motion of its nearest bone up to a distance-dependent tolerance), center-of-mass support (projected CoM inside the ground-contact polygon), and a minimum-jerk trajectory prior on pose. A margin-based distillation anchor to SAM 3D Body (pose) and Depth Pro (depth) supplies metric scale, plus a camera consistency term.

The model is pretrained on all Human3.6M subjects from RGB video only, then fine-tuned (1x10^5 iterations, still self-supervised) on the Fit3D train split (S3, S4, S5, S7, S8, S9) and tested on S10 and S11. Fit3D scene flow ground truth is the per-vertex displacement of the mocap-fitted SMPL-X mesh (subjects wear tight clothing). Baselines are two scene flow methods (ZeroMSF, Self-Mono-SF, both fine-tuned on Fit3D), two optical-flow-lifting pipelines (Depth Pro + H-MoRe, Depth Pro + RAFT) and two mesh-residual methods (SAM 3D Body, WHAM). Metric is 3D end-point error (EPE) in mm.

### Claim
On the Fit3D test subjects (S10, S11), H-Flow trained without flow labels reaches a 3D scene flow EPE of 24.2 mm, versus 38.3 mm for the strongest baseline (Depth Pro + H-MoRe optical-flow lifting) and 49.6 mm for SAM 3D Body mesh residual, a 37% reduction over the best baseline.

### Claim Source
Table 2, page 8

### Metric
3D End-Point-Error in mm (lower is better); also 1-Cos and fraction of pixels within 50/100 mm (Acc.S/Acc.R). Single numbers, no seeds or error bars reported.

### Comparison
H-Flow vs. ZeroMSF*, Self-Mono-SF* (fine-tuned on Fit3D), Depth Pro + H-MoRe, Depth Pro + RAFT, SAM 3D Body, WHAM on Fit3D in-domain (and DynAct4D zero-shot)

### Falsification Criterion
A reproduced H-Flow on Fit3D S10/S11 does not get EPE clearly below the Depth Pro + H-MoRe lifting baseline evaluated on the same frames (e.g. H-Flow EPE above ~33 mm, or the gap shrinks to a few mm).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x338 at 0x1CBD1F58D40>

### Image Kind
table

### Caption
Table 2: Scene flow estimation on Fit3D and DynAct4D. End-Point-Error (EPE) in millimeters; 1−Cos is one minus cosine similarity between predicted and ground-truth flow vectors; Acc.S and Acc.R are the fractions of pixels within 50 mm and 100 mm of the ground-truth flow. Best results in bold, second-best underlined.

### Arxiv Url
https://arxiv.org/abs/2605.22629

### Openreview Url
https://openreview.net/forum?id=DWyZbRK6fi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22629

###  Split
train

---

## Paper 527
### Arxiv Id
2605.22678

### Title
Swift Sampling: Selecting Temporal Surprises via Taylor Series

### Authors
['Dahye Kim', 'Bhuvan Sachdeva', 'Karan Uppal', 'Naman Gupta', 'Vineeth N Balasubramanian', 'Deepti Ghadiyaram']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video LLMs can only take a fixed number of frames, so long videos are usually reduced by uniform sampling, which wastes the frame budget on redundant stretches and can miss short, informative events. Training-free alternatives score frames by visual uniqueness, optical flow or codec statistics, but most need a separate vision encoder over all candidate frames, which nearly doubles inference cost. A selector that picks informative frames using features the VLM already computes would improve long-video question answering at almost no extra cost.

### Method
From each video, 128 candidate frames are sampled uniformly. Each frame is passed through the first transformer layer (l = 0) of the VLM's own vision encoder (SigLIP for LLaVA-OneVision); the key projections are mean-pooled over the 14x14 spatial tokens to give a per-frame feature f_t. A Taylor predictor of order N = 3, built from backward finite differences of the preceding frames' features (velocity, acceleration, jerk), predicts f_t, and the Taylor residual r_t = ||f_t - f_hat_t||_2 is the frame's surprise score.

Frames that are local maxima of the residual sequence (r_t > r_{t-1} and r_t > r_{t+1}) are candidates; the K = 32 with the largest residuals are kept (if fewer than K maxima exist, the remaining slots go to the highest-residual non-maxima). The selected 32 frames are fed to LLaVA-OneVision-7B, unchanged and without training, for multiple-choice VQA on Video-MME, LongVideoBench (LVB) and MLVU. Baselines in Table 2 use the same backbone and the same 128 -> 32 setting: uniform, Cosine Uniqueness, frame difference, I-frame and P-frame packet size, RAFT optical flow, adapted DySeg, and MaxInfo.

### Claim
With LLaVA-OneVision-7B selecting 32 of 128 frames, Swift Sampling raises LongVideoBench overall accuracy from 55.3 (uniform) to 57.9 and Video-MME overall from 58.3 to 59.0, outperforming Cosine Uniqueness (52.5 / 55.7) and matching MaxInfo (57.8 / 58.9) at 1.02x instead of 1.79x FLOPs.

### Claim Source
Table 2, page 6

### Metric
Multiple-choice VQA accuracy (%) on Video-MME, LVB and MLVU, overall and by duration subset (higher is better); FLOPs relative to uniform sampling. Single runs; no error bars or seeds reported.

### Comparison
Swift Sampling vs. uniform sampling and seven other query-agnostic training-free selectors on the same LLaVA-OneVision backbone, all selecting K=32 from 128 candidates

### Falsification Criterion
Re-running LLaVA-OneVision-7B on LongVideoBench with 32 frames chosen by Swift Sampling (layer-0 keys, N=3, local maxima) does not beat 32 uniformly sampled frames from the same 128-frame pool by a clear margin (e.g. gain under about 1 point), or Swift Sampling falls below Cosine Uniqueness.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x300 at 0x1CBD1F58E60>

### Image Kind
table

### Caption
Table 2: Comparison with additional query-agnostic baselines on LLaVA-OneVision. All methods select K=32 frames from a pool of 128 candidates. FLOPs report inference cost relative to uniform sampling. Bold: best, underline: second best.

### Arxiv Url
https://arxiv.org/abs/2605.22678

### Openreview Url
https://openreview.net/forum?id=ZACohTphcr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22678

###  Split
train

---

## Paper 528
### Arxiv Id
2605.22715

### Title
AnyMo: Geometry-Aware Setup-Agnostic Modeling of Human Motion in the Wild

### Authors
['Baiyu Chen', 'Zechen Li', 'Wilson Wongso', 'Lihuan Li', 'Xiachong LIN', 'Hao Xue', 'Benjamin Tag', 'Flora Salim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Wearable IMU signals (acceleration and angular velocity) depend heavily on the sensing setup: which body part the device is on, where on that part, its orientation, hardware, and sampling rate. Models trained for one setup transfer poorly to others, and labelled IMU data is scarce and fragmented across datasets with small closed label sets. This limits wearable motion models to closed-set recognition on a fixed setup, rather than open-vocabulary activity recognition that works across devices and datasets.

### Method
AnyMo simulates synthetic IMU signals from Nymeria body mesh/skeleton motion at many candidate vertices on the body surface of each of 23 anatomical segments, with a surface-based sensor frame, random in-plane mounting rotation, and device-noise priors estimated from real Nymeria IMU. An ST-GCN graph encoder over the 23-segment body graph is pre-trained with a masked cross-view predictive contrastive objective: two full-body views are built by sampling different surface placements per segment, 1-5 segments are kept visible in a masked view, and a Transformer predictor maps the masked view's latent sequence to the other view's full latent sequence under an InfoNCE loss. A product-quantized VAE (2 codebooks x 2,048 entries) then turns the frozen encoder's latents into discrete IMU tokens.

The IMU tokens are added to the vocabulary of Qwen2.5-0.5B (embeddings projected from the codebook vectors), which is first trained with next-token prediction on IMU token sequences and then with multi-task contrastive instruction tuning on Nymeria: IMU-narration contrastive loss, supervised label contrastive loss, and next-token loss on captioning and multiple-choice recognition prompts. For zero-shot HAR, a real sparse IMU window plus its wearable-location context is embedded and matched against activity-label text embeddings. No downstream HAR dataset is used in training.

### Claim
On zero-shot activity recognition averaged over 14 unseen wearable datasets, AnyMo reaches 35.7 Accuracy / 29.5 macro-F1 / 57.5 Recall@2, versus 31.9 / 26.4 / 46.9 for the strongest baseline, UniMTS, and at most 19.7 / 13.0 / 33.9 for every other baseline.

### Claim Source
Table 2, page 8

### Metric
Accuracy, macro-F1 and Recall@2 (%, higher is better), unweighted average over 14 datasets; single run, no error bars or seeds reported. The '+11.7%/+11.6%/+22.6%' in the table are relative gains over the best baseline average.

### Comparison
AnyMo vs. ImageBind, IMU2CLIP, IMUGPT, HARGPT, UniMTS, NormWear, Gemma 4 26B (text input) and Gemma 4 26B (plot input), all evaluated zero-shot on the same 14 datasets

### Falsification Criterion
A reproduced AnyMo does not beat UniMTS on the 14-dataset average for Accuracy, F1 and R@2 (e.g. average Accuracy at or below ~31.9 or R@2 at or below ~46.9 under the same protocol), or the R@2 margin shrinks to within run-to-run variation across training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x1011 at 0x1CBD1F58FB0>

### Image Kind
table

### Caption
Table 2: Zero-shot HAR comparison. The best is in bold, while the second-best is underlined.

### Arxiv Url
https://arxiv.org/abs/2605.22715

### Openreview Url
https://openreview.net/forum?id=G4z36ToJi1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22715

###  Split
train

---

## Paper 529
### Arxiv Id
2605.22869

### Title
FuRA: Full-Rank Parameter-Efficient Fine-Tuning with Spectral Preconditioning

### Authors
['Yequan Zhao', 'Ruijie (Ray) Zhang', 'Liyan Tan', 'Niall Moran', 'Tong Qin', 'Zheng Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Parameter-efficient fine-tuning (PEFT) methods such as LoRA train a small low-rank update instead of all weights, but usually trail full fine-tuning (Full FT) in accuracy. Both LoRA and Full FT add updates without regard to the singular-value structure of the pretrained weights. The authors argue that confining updates to the pretrained column space and scaling them by the pretrained singular values (spectral preconditioning) improves generalization, and that this can be done at LoRA-level cost while keeping full-rank update capacity.

### Method
FuRA reparameterizes each pretrained linear layer W (d_out x d_in) by splitting its input dimension into n column blocks of width b (d_in = n*b) and taking the full-rank SVD of each block, W_k = U_k Σ_k V_k^T. It sets L_k = U_k (d_out x b, frozen), S_k = diag(Σ_k) (length b, trainable) and R_k = V_k^T (b x b, trainable), so W' = [L_1 diag(S_1) R_1 | ... | L_n diag(S_n) R_n]. At initialization this is exactly W. Only R and S are trained (about 1.46% of LLaMA-3-8B parameters); after training the cores merge back into a dense matrix. On LLaMA-3-8B the block shapes are (n=32, b=128) for Q/K/V/O, (n=64, b=64) for Gate/Up and (n=112, b=128) for Down; FuRA is applied to all seven linear projections.

Setup for the claim: LLaMA-3-8B fine-tuned on Commonsense-170K (LLM-Adapters) for 3 epochs, AdamW, LR 2e-4 for FuRA, linear schedule, 3% warmup, effective batch 16, max length 2048, bf16, and evaluated on BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-e, ARC-c and OBQA. Baselines: Full FT, LoRA (r=64), DoRA (r=64), PiSSA (r=128), MiLoRA (r=64), RandLoRA (r=64). PiSSA, MiLoRA and RandLoRA were run in-house under the same recipe and evaluation harness with a per-method LR sweep; the Full FT, LoRA and DoRA rows follow the LIFT paper's settings (LLM-Adapters recipe, adapters on q,k,v,up,down).

### Claim
On LLaMA-3-8B fine-tuned on Commonsense-170K, FuRA (1.46% trainable parameters) reaches an 8-task average accuracy of 88.01 (std 0.09 over 3 seeds), above Full FT (86.64) and every baseline at a comparable ~1.4% trainable budget: PiSSA r=128 (85.90, the strongest), DoRA r=64 (85.04) and LoRA r=64 (83.46).

### Claim Source
Table 3, page 8 (seed breakdown in Table 14, page 18)

### Metric
Average accuracy (%) over the 8 commonsense tasks, higher is better. FuRA is the mean of 3 seeds (42, 43, 44; per-seed 88.13, 87.91, 88.00; std 0.09). Baselines are single runs with no error reported.

### Comparison
FuRA vs. Full FT, LoRA, DoRA, PiSSA, MiLoRA and RandLoRA on LLaMA-3-8B, same training data, epochs and evaluation suite

### Falsification Criterion
Under the stated recipe, FuRA's 8-task average on LLaMA-3-8B does not exceed a properly LR-tuned PiSSA or DoRA run by at least ~1 point, or does not exceed Full FT (86.64 or a re-run Full FT).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x511 at 0x1CBD1F59010>

### Image Kind
table

### Caption
Table 3: Commonsense reasoning, fine-tuned on Commonsense-170K.

### Arxiv Url
https://arxiv.org/abs/2605.22869

### Openreview Url
https://openreview.net/forum?id=zf1vYk0XnQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22869

###  Split
train

---

## Paper 530
### Arxiv Id
2605.22907

### Title
VideoOdyssey: A Benchmark for Ultra-Long-Context and Omni-Modal Video Understanding

### Authors
['He Haichen', 'Jiayi Zhou', 'Sifeng SHANG', 'Yihan Hu', 'Yuanhan Zhang', 'Kaiyang Zhou']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Long-video benchmarks have grown in raw video duration, but most of their questions can still be answered from a short, isolated clip. VideoOdyssey adds a measure called continuous certificate length (CCL): the stretch of video a human must watch without a break to answer a question for certain. The benchmark has 100 YouTube videos (average 109 minutes, all over 60 minutes) and two subsets. VideoOdyssey-V has 1,618 visual multiple-choice questions with an average CCL of 16 minutes. VideoOdyssey-AV has 1,062 audio-visual multiple-choice questions with an average CCL of 12.8 minutes. The paper's diagnostic argument is that models fail for two reasons: they cannot find the relevant evidence (retrieval), and they cannot reason over it once found (comprehension).

### Method
Every question has four options and a human-annotated CCL window: the shortest continuous interval that contains all the evidence needed to answer it. In the full-video setting, a model sees N frames sampled uniformly and deterministically across the whole video (N = 64 for the AV subset), plus the audio track for omni-modal models. It is prompted to output a single option letter (prompts in Appendix G). The metric is accuracy, overall and split into five CCL bins: [0,0.5), [0.5,3), [3,15), [15,60) and [60,inf) minutes.

In the certificate-window (CW) settings, the model sees only the ground-truth CCL window instead of the whole video. 'CW, matched frames' samples the full budget of N frames inside the window, or 1 fps for windows shorter than N seconds, so it also raises frame density. 'CW, matched rate' keeps the full-video sampling interval and samples N_CW = max(1, round(N*L/T)) frames, where L is the window length and T the video length. This isolates the effect of localization from the effect of denser sampling. Table 15 reports all three settings for two V-subset models and two AV-subset models.

### Claim
On VideoOdyssey-AV with a 64-frame full-video budget and video+audio input, giving Qwen3-Omni-30B only the ground-truth certificate window at the same sampling rate raises overall accuracy from 28.7% to 38.6%, and at the same 64-frame count it reaches 48.6%.

### Claim Source
Table 15, page 28 (Appendix F.1)

### Metric
Multiple-choice accuracy (%) over all 1,062 VideoOdyssey-AV questions; higher is better; 25% is chance. No error bars or repeated runs are reported (the checklist says variance is negligible under deterministic/low-temperature decoding).

### Comparison
Full video (w/o CW) vs. CW at matched sampling rate vs. CW at matched frame count, for the same model, frame budget and prompt

### Falsification Criterion
With Qwen3-Omni-30B on VideoOdyssey-AV at N = 64, matched-rate CW accuracy is not clearly above full-video accuracy (a gain of roughly 3 pp or less, instead of the reported +9.9 pp), or full-video accuracy differs substantially from 28.7%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x658 at 0x1CBD1F59100>

### Image Kind
table

### Caption
Table 15: Full-video, matched-frame CW, and matched-rate CW accuracy (%). CCL intervals are in minutes; N denotes the full-video frame budget.

### Arxiv Url
https://arxiv.org/abs/2605.22907

### Openreview Url
https://openreview.net/forum?id=HIUX5RHWKs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.22907

###  Split
train

---
