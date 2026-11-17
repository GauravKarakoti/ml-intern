# NeurIPS 2026 Papers — Batch 9

## Paper 81
### Arxiv Id
2511.19706

### Title
Selective Disk Bispectrum: A Complete and Rotation Invariant Image Descriptor

### Authors
['Adele Lantow', 'Nina Miolane']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Many vision tasks (microscopy, aerial imagery, cryo-EM) need features that do not change when the image is rotated. Hand-crafted rotation invariants (Hu/Zernike moments, SIFT-like descriptors) are cheap but throw away phase information, so different images can share a descriptor; learned equivariant networks are discriminative but need training, and pooling them to invariance also discards structure. The disk bispectrum, built from products of disk-harmonic coefficients, is a rotation invariant that keeps relative phase, but in full form it has O(m^3/N_m) coefficients and had no known inversion. The paper derives an inversion and shows that a small subset of coefficients, the selective disk bispectrum (SDB), is a complete rotation invariant.

### Method
An L x L image is masked to a disk and expanded in disk harmonics a_{n,k} (Bessel-function radial part times e^{in theta}), keeping coefficients with lambda_{nk} below the bandlimit pi*L/2. The SDB (Definition 1) keeps only b_{0,0,k} = a_{0,1}^2 a*_{0,k} and b_{2,n,k} = a_{1,1} a_{n,1} a*_{n+1,k} for n = 0..N_m-1, which is O(m) complex values (feature size 194 / 194 / 406 for 28 / 56 / 112 pixel images per Fig. 2c). These are rotation invariant because a_{n,k} picks up the phase e^{in phi} under rotation and the phases cancel in each product. The SDB has no learned parameters.

Classification (Sec. 5, App. H): MNIST and FashionMNIST, train images rotated uniformly in [0, 90] degrees and test images in [90, 180] degrees, Gaussian noise of variance sigma^2 in {0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4} added to both splits. Each feature extractor feeds an MLP with a 10k/50k/500k parameter budget (0-2 hidden layers), trained 15 epochs, lr 0.005, dropout 0.1, batch 512, 20% of train held out for validation, 5 seeds. Baselines: max- and average-pooled G-CNNs, the Selective G-Bispectrum and the G-Triple Correlation layer (24 filters each, trained end-to-end with the MLP), and frozen DINOv3 ViT-B/16, EVA-02 ViT-B and OpenCLIP ViT-L/14 features (images upsampled to 224 x 224).

### Claim
On rotated noisy MNIST (28x28, 50k-parameter MLP, test rotations disjoint from train rotations), an MLP on SDB features stays at roughly 0.85-0.70 test accuracy as noise variance rises from 0.1 to 0.4, while every convolution-based rotation-invariant baseline (pooled G-CNNs, Selective G-Bispectrum, G-Triple Correlation) falls to about 0.4 or below once any noise is added and to about 0.2-0.3 for sigma^2 >= 0.1; at sigma^2 = 0.4 the SDB (~0.70) also beats frozen DINOv3, EVA-02 and OpenCLIP features (~0.50-0.55).

### Claim Source
Figure 2 (panel a, MNIST, Image Size 28x28), page 8

### Metric
test accuracy (higher is better), mean over 5 seeds with std shaded; values are read off the plot and approximate

### Comparison
SDB + MLP vs. G-CNN max pool, G-CNN avg pool, Selective G-Bispectrum, G-Triple Correlation (trained end-to-end with the same MLP), and frozen DINOv3 / EVA-02 / OpenCLIP features + the same MLP budget

### Falsification Criterion
On rotated MNIST 28x28 with a 50k-parameter MLP and the 0-90 / 90-180 degree train/test split, SDB accuracy at sigma^2 in {0.1, 0.2, 0.4} is not at least 0.3 higher than the best convolution-based baseline, or at sigma^2 = 0.4 SDB does not exceed the best frozen-transformer feature by more than the seed std.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x944 at 0x1CBD1D2F410>

### Image Kind
figure

### Caption
Figure 2: Classification results on rotated noisy MNIST (left) and FashionMNIST (right). The SDB and transformers outperform convolution-based methods on noisy rotated images, across (a) image size (shown for 50,000 parameter MLP) and (b) MLP parameter budgets (shown for image size 28x28). Mean is reported across seeds, with standard deviation shaded. (c) The SDB encodes images into a lower-dimensional representation than the G-Triple Correlation, Selective G-Bispectrum, and transformers, as represented by marker sizes. However, unlike G-CNN max and average pooling, it does not discard structural information. Training time includes MLP training and feature computation; transformer training time would increase substantially without pre-trained models.

### Arxiv Url
https://arxiv.org/abs/2511.19706

### Openreview Url
https://openreview.net/forum?id=ZBFrV7kiwX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.19706

###  Split
train

---

## Paper 82
### Arxiv Id
2511.21075

### Title
Aligning LLMs with Biomedical Knowledge using Balanced Fine-Tuning

### Authors
['Zhenchao Tang', 'Fang Wang', 'Haohuai He', 'Jiale Zhou', 'Tianxu Lv', 'Jun Zhu', 'Shou Z Chen', 'Minghao Yang', 'Yu Wang', 'Jiayang Wu', 'Yidong Song', 'Yaokun Li', 'Jiehui Huang', 'Jun Zhou', 'Bing He', 'Jianhua Yao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Post-training LLMs on biomedical text with standard supervised fine-tuning (SFT) gives every token equal weight, and Dynamic Fine-Tuning (DFT) down-weights each token by its own predicted probability to stabilize training. The authors argue that in biomedical text, low-confidence tokens often come in dense runs (rare entities, pathway steps, causal chains) that carry the actual knowledge, so DFT's absolute-confidence rule suppresses exactly the content that matters. They also want models that act as backbones for biomedical agent pipelines and that serve as good starting points for sparse-reward RL.

### Method
Balanced Fine-Tuning (BFT) changes only the per-token loss weights of SFT. For each response token t with confidence c_t = p(y_t | y_<t, x), it computes a local mean confidence C_loc over a centered window of g = 256 response tokens. The token weight is w_t = stopgrad(clip(c_t / (C_loc + eps), 0, 1)), so a low-confidence token inside a confident window is suppressed (much as in DFT), but one inside a uniformly low-confidence window keeps most of its signal. A sample weight s_b = stopgrad(1 - min_t C_loc) upweights sequences whose weakest local window is hard. The loss is the batch mean of s_b times the masked, weighted token cross-entropy average. BFT-token sets s_b = 1; BFT-sample sets w_t = 1.

DeepSeek-R1-Distill-Llama-70B is full-parameter fine-tuned with SFT, DFT, or BFT under one recipe (LlamaFactory, AdamW, lr 1e-5, cosine, 2 epochs, global batch 64, cutoff 4096) on 51,056 synthetic samples: 2,820 HealthBench-Consensus medical responses written by GPT-5.1, and 48,236 instruction-response pairs generated by GPT-OSS-120B from NCBI gene/protein summaries (the GenePT corpus). Each fine-tuned model then replaces Gemini-2.5-Flash as the backbone of the unchanged VCWorld pipeline, which predicts Up / Down / No differential expression for chemical perturbations on five held-out cancer cell lines. The metric is 3-class accuracy.

### Claim
As the VCWorld backbone on chemical-perturbation reasoning (5 cell lines), DeepSeek-R1-Distill-Llama-70B fine-tuned with BFT reaches 0.70 average accuracy, vs. 0.56 for SFT and 0.49 for DFT under the same recipe. Over three fine-tuning seeds the averages are BFT 0.696/0.679/0.708 (SD 0.015) vs. SFT 0.562/0.541/0.578 (SD 0.019).

### Claim Source
Table 1, page 6 (seed variability: Table 6, page 18)

### Metric
3-class (Up/Down/No) accuracy averaged over 5 held-out cell lines, higher is better. In Table 1, ± is SD over 8 stochastic inference passes of a single checkpoint (decoding variability only). Table 6 gives SD across 3 independent fine-tuning seeds.

### Comparison
BFT 70B vs. SFT 70B and DFT 70B (same data, optimizer and schedule; only the loss weights differ), with BFT-token and BFT-sample ablations; the original Gemini-2.5-Flash backbone is a reference

### Falsification Criterion
Under the shared recipe, BFT's VCWorld average accuracy is not clearly above SFT's: the gap is under ~0.05 (vs. the reported 0.134), or the seed ranges overlap. A smaller-scale check would also count against the claim if BFT fails to beat SFT on Llama-3.1-8B or Qwen2.5-14B (reported 0.52 vs 0.42 and 0.57 vs 0.47).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x561 at 0x1CBD1D2F650>

### Image Kind
table

### Caption
Table 1: Chemical perturbation reasoning accuracy for joint Up/Down/No classification. Upper block: original VCWorld; middle: aligned 70B replacements; lower: after GRPO. Cells are mean ± SD over eight stochastic inference passes of one checkpoint (decoding, not training, variability). Displayed averages are rounded to two decimals; tests use unrounded cell-line means. Best in each column is shown in bold.

### Arxiv Url
https://arxiv.org/abs/2511.21075

### Openreview Url
https://openreview.net/forum?id=p2HWge7bRt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.21075

###  Split
train

---

## Paper 83
### Arxiv Id
2511.22688

### Title
Test-time Scaling of Diffusions with Flow Maps

### Authors
['Amirmojtaba Sabour', 'Michael Albergo', 'Carles Domingo i Enrich', 'Nicholas Boffi', 'Sanja Fidler', 'Karsten Kreis', 'Eric Vanden-Eijnden']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
A common way to make a pretrained diffusion or flow model produce samples that score highly under a user-specified reward is to add the reward's gradient to the generative dynamics. The reward is usually defined only on clean data at the end of generation, so during sampling it has to be evaluated on a guess of where the current noisy state will end up. The usual guess is the one-step denoiser E[x1 | x_t], which is blurry and off the data manifold at high noise, so the reward signal early in the trajectory is weak or misleading. Flow maps, which learn the solution operator X_{s,t} of the probability-flow ODE, can jump from any x_t to its endpoint in one or a few steps.

### Method
FMTT (Flow Map Trajectory Tilting) samples the reward-tilted distribution rho_1(x) exp(r(x)) / Z with the SDE dx_t = v_{t,t}(x_t) dt + eps_t [s_t(x_t) + grad r_t(x_t)] dt + sqrt(2 eps_t) dW_t, where v_{t,t} is the velocity implied by the flow map, s_t is the score derived from it, and the time-dependent reward is r_t(x) = t * r(X_{t,1}(x)), i.e. the reward evaluated at the flow-map look-ahead. The paper shows that with this choice the Jarzynski importance weights reduce to A_t = integral_0^t r(X_{s,1}(x_s)) ds, and uses them for SMC resampling (Sampling mode, used here) or top-n selection (Searching mode, used for images). The baselines replace the look-ahead with nothing (r_t(x) = t * r(x)) or with the one-step denoiser (r_t(x) = t * r(D_t(x))), with the weights from Eq. (17) in each case.

In the 2D toy (Appendix D.1), a flow-matching model is trained on a ring-shaped distribution and then distilled into a flow map (both 100,000 steps, batch size 8092). The reward is high on a zigzag-shaped subset of the ring and flat away from the data. SMC (Eqs. 13 and 17, default chi_t = 0) is run with 10,000 particles for 50, 100, 200 and 500 steps, resampling when the effective sample size drops below 0.9, with eps_t = 0.1 * (1 - t). Outputs are compared against ground-truth tilted samples obtained by rejection sampling using MMD and sliced Wasserstein-2 (SW2).

### Claim
In 2D SMC sampling of a ring distribution tilted toward a zigzag, flow-map look-ahead matches the tilted target far better than no look-ahead or denoiser look-ahead at every step count: MMD 0.043/0.065/0.065/0.031 vs. best baseline 0.996/0.460/3.016/3.459 and SW2 0.060/0.083/0.126/0.089 vs. 0.578/0.443/0.902/0.857 at 50/100/200/500 steps, with only 5-10 resampling events vs. 46-198.

### Claim Source
Table 3 (Appendix D.1), page 30; summarized in Figure 5 and Section 3.4 of the main text

### Metric
MMD and SW2 between SMC output and rejection-sampled tilted target (lower is better); number of resampling steps (lower = more stable weights). Single run per setting; no error bars reported.

### Comparison
Flow-map look-ahead vs. no look-ahead vs. 1-step denoiser look-ahead, same trained model, same SMC sampler, particles, schedule and stochasticity, at 50/100/200/500 steps

### Falsification Criterion
At any of the four step counts, the flow-map look-ahead's MMD or SW2 is not clearly lower (for example, within a factor of 2) than the better of the no-look-ahead and denoiser look-ahead baselines, or the flow-map variant needs a comparable number of resampling steps.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x625 at 0x1CBD1D2F6B0>

### Image Kind
table

### Caption
Table 3: Quantitative results for the 2D toy experiment. We compare no-lookahead, denoiser-lookahead, and flow map-lookahead across different numbers of SMC steps. Lower Maximum Mean Discrepancy (MMD) and Sliced Wasserstein-2 (SW2) indicate better agreement with the tilted target distribution.

### Arxiv Url
https://arxiv.org/abs/2511.22688

### Openreview Url
https://openreview.net/forum?id=EtFrLaqiA4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.22688

###  Split
train

---

## Paper 84
### Arxiv Id
2511.22991

### Title
Guiding Visual Autoregressive Models through Spectrum Weakening

### Authors
['Chaoyang Wang', 'Tianmeng Yang', 'Yunhai Tong']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Visual autoregressive (AR) image generators usually rely on classifier-free guidance (CFG), which needs a trained unconditional branch and is undefined for unconditional generation. Diffusion models have alternatives that guide with a deliberately weakened copy of the model (e.g. perturbed attention, timestep or token perturbations), but these rely on diffusion timesteps or a full-image layout, which AR decoding with a KV-cache does not have. The paper asks whether a training-free, condition-free weak model can be built for AR generators so that they can be guided even without a prompt.

### Method
Spectrum Weakening Guidance (SWG) builds the weak branch from the same pretrained model at inference time. In selected modules (e.g. the attention Q/K/V representations), each token's feature vector is mapped with a DFT along the channel dimension, a binary diagonal mask keeps only a subset of the spectral components (e.g. the first 10% in DFT order), and the inverse DFT's real part is taken. The magnitude is then restored either in the spectral domain (SWG-f, rescale the masked spectrum to the original spectral norm) or in the spatial domain (SWG-s, rescale the reconstructed vector to the original norm). No retraining or architectural change is involved.

At each decoding step the guided logits are z = z_c + w_s (z_c - z_p), where z_c is the normal prediction and z_p is the prediction of the spectrally weakened pass; CFG can optionally be added on top. For the claim, NOVA (0.3B continuous-token text-to-image AR model) generates unconditionally (null prompt) and is evaluated against COCO; SWG is compared with two other training-free weak branches: averaging feature elements (Avg) and pruning specific layers (Pruning).

### Claim
For unconditional NOVA generation evaluated on COCO, guiding with the spectrally weakened model gives FID 104.51 (SWG-f) / 105.98 (SWG-s), better than the alternative weak branches built by layer pruning (110.87) or feature averaging (112.79), and far better than no guidance (139.75).

### Claim Source
Table 3, page 10

### Metric
FID (lower is better) against COCO; also IS and LAION aesthetic score (higher is better). Single numbers, no seeds, standard deviations or confidence intervals reported.

### Comparison
SWG-f and SWG-s vs. Avg-feature and layer-pruning weak-model guidance vs. no guidance, same NOVA model, unconditional generation

### Falsification Criterion
With a reasonable tuning of each method's guidance scale, SWG's unconditional FID on COCO is not lower than the layer-pruning weak branch's, or the gap is within the FID variation across sampling seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x327 at 0x1CBD1D2F860>

### Image Kind
table

### Caption
Table 3: Comparison of unconditional generation on the COCO dataset. NOVA is used for evaluation. AS denotes aesthetic score. Bold indicates the best entries. SWG-s and SWG-f indicate spatial and spectral renormalization, respectively.

### Arxiv Url
https://arxiv.org/abs/2511.22991

### Openreview Url
https://openreview.net/forum?id=PoNh97Mzdl

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.22991

###  Split
train

---

## Paper 85
### Arxiv Id
2512.00469

### Title
FairMT: Fairness for Heterogeneous Multi-Task Learning

### Authors
['Guanyu Hu', 'Tangzheng Lian', 'Na Yan', 'Dimitrios Kollias', 'Xinyu Yang', 'Oya Celiktutan', 'Siyang Song', 'Zeyu Fu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Most work on algorithmic fairness considers one classification task at a time. Multi-task models that jointly predict detection, classification and regression outputs, often from datasets where each sample is labeled for only some tasks, have no common fairness objective. Standard MTL optimizers such as MGDA constrain only the shared encoder, so the task heads can pick up group bias. Fairness methods usually equalize groups symmetrically, which can lower accuracy for the better-served group instead of raising it for the worse-served one.

### Method
FairMT defines one-sided (asymmetric) per-task fairness violations: for binary detection, Asymmetric Equalized Odds penalizes only groups whose soft TPR falls below the best group's TPR or whose FPR rises above the lowest group's FPR (Eq. 1). Multi-class tasks use a class-wise version (Eq. 2) and regression uses Asymmetric Error Parity, the gap to the lowest group error (Eq. 3). Partial labels are handled by masks. The per-task violations are combined by AHFDA, max over simplex weights w of w^T Psi - (mu/2)||w||^2, solved with Frank-Wolfe, which puts the weight on the most-violated tasks (Eq. 4, Alg. 1).

Training is primal-dual: a dual multiplier eta on the constraint Phi <= epsilon is updated by projected ascent (Eq. 18). Task weights alpha come from an MGDA-style min-norm problem that includes the fairness gradient (Eq. 15). That problem is approximated by a head-aware quadratic program built from the final linear head weights W and average logit sensitivities u, with K = Diag(u) W W^T Diag(u) (Eqs. 19-22). Shared and head parameters then take gradient steps on the Lagrangian. On CelebA all 29 binary facial attributes are detection tasks, with age (Young/Old) and gender as sensitive attributes.

### Claim
On CelebA 29-attribute multi-task detection, FairMT reaches 88.4% (age) / 88.1% (gender) mean accuracy with EOD 3.4 / 6.4, versus MGDA's 87.7% with EOD 11.4 / 22.5, while the fairest baselines (UFaTE, MGDA-UFaTE) reach EOD 6.8 (age) and 12.2 (gender) only at 75-79% accuracy.

### Claim Source
Table 1(a), page 7

### Metric
Mean accuracy over the 29 attribute tasks (%, higher is better) and Equalized Odds / Equal Opportunity disparity across sensitive groups (%, lower is better); single numbers, no error bars or seeds reported

### Comparison
FairMT vs. MTL optimizers (MGDA, GradNorm), fairness-only methods (LNL, UFaTE) and hybrids (MGDA-Mean, MGDA-UFaTE), separately for age and gender as the sensitive attribute

### Falsification Criterion
Re-run on CelebA, FairMT's age EOD is not clearly below the best baseline's (6.8) or its gender EOD is not clearly below 12.2, or its mean accuracy falls more than about 1 point below MGDA's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=861x416 at 0x1CBD1D2F9E0>

### Image Kind
table

### Caption
Table 1. Comparison of FairMT with multi-task (†), fairness-only (*), and hybrid fair-MTL (†*) baselines. Utility metrics (Acc, F1, CCC) are denoted with ↑ (higher is better), while fairness metrics (EOD, EO, KS, CSP) are denoted with ↓ (lower is fairer). (a) Attribute Detection (in %).

### Arxiv Url
https://arxiv.org/abs/2512.00469

### Openreview Url
https://openreview.net/forum?id=y4pCWEetw2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2512.00469

###  Split
train

---

## Paper 86
### Arxiv Id
2512.01707

### Title
StreamGaze: Gaze-Guided Temporal Reasoning and Proactive Understanding in Streaming Videos

### Authors
['Daeun Lee', 'Subhojyoti Mukherjee', 'Branislav Kveton', 'Ryan Rossi', 'Viet Lai', 'David Seunghyun Yoon', 'Trung Bui', 'Franck Dernoncourt', 'Mohit Bansal']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Streaming video assistants (for example on AR glasses) must answer questions using only frames seen so far, and sometimes must decide on their own when to speak. Human eye gaze is a strong signal of what a user is attending to and what they will do next, but existing streaming video benchmarks ignore gaze, and existing gaze QA benchmarks use short clips and are not streaming. StreamGaze is a benchmark that tests whether multimodal LLMs can use gaze for past, present and proactive reasoning over egocentric video.

### Method
The authors take egocentric videos with eye tracking from EGTEA+, EgoExoLearn and HoloAssist, extract fixations from the raw gaze (spatial-dispersion and minimum-duration thresholds plus a scene-consistency check), and use InternVL3.5-38B to list objects inside and outside a circular field-of-view around each fixation. Human annotators verify these object lists, and the resulting scanpaths are turned by an LLM into 8,521 QA pairs over 285 videos across 10 tasks: four past tasks (NFI, OTP, SR, GSM), four present tasks (OI easy/hard, OAR, FAP), all 4-way multiple choice, and two proactive alert tasks (GTA, OAA) scored as yes/no decisions at checkpoints around the target event.

Models are evaluated zero-shot and strictly causally: past tasks see video from 0 to the query time, present tasks a 60 s window, proactive tasks the cumulative prefix at each checkpoint. Gaze is given as a visual prompt (green dot at the gaze point, red circle for the FOV drawn on each frame) plus an instruction explaining the overlay. Metric is accuracy per task; Overall is the mean over the 10 task columns. A human score is reported for each task.

### Claim
On StreamGaze with visual gaze prompting, every evaluated MLLM scores far below humans: the best open-source model, Qwen2.5-VL-7B, reaches 0.478 overall accuracy and the best model overall (Claude Opus 4.8) 0.598, versus 0.827 for humans; humans lead on every one of the 10 tasks.

### Claim Source
Table 2, page 8

### Metric
Accuracy (higher is better), per task and averaged over the 10 tasks (Overall); multiple-choice exact match for past/present tasks, per-checkpoint yes/no accuracy for proactive tasks. No ± reported (single run).

### Comparison
Human performance vs. 8 closed-source MLLMs, AssistGaze, 7 open-source MLLMs and 5 streaming MLLMs, all zero-shot under the same causal protocol and gaze overlay.

### Falsification Criterion
Running Qwen2.5-VL-7B (or another open 7-8B model in Table 2) with the paper's protocol and gaze overlay gives Overall accuracy far from the reported value (e.g. above ~0.6, closing more than half the gap to 0.827), or a re-measured human score on a sample of questions is close to the model scores.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x772 at 0x1CBD1D2FA40>

### Image Kind
table

### Caption
Table 2: Comparison of various MLLMs across StreamGaze tasks. We evaluate four categories of models, reporting accuracy for past, present and proactive tasks. Each section is sorted by overall performance, and the best per task across all models (excluding Human) is bolded.

### Arxiv Url
https://arxiv.org/abs/2512.01707

### Openreview Url
https://openreview.net/forum?id=5OWuaFLDP6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2512.01707

###  Split
train

---

## Paper 87
### Arxiv Id
2512.05024

### Title
Model-Free Assessment of Simulator Fidelity via Quantile Curves

### Authors
['Yu-Shiou Lin', 'Kaizheng Wang', 'Garud Iyengar']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Generative models, especially LLMs, are increasingly used as simulators of real systems, for example to stand in for human survey respondents. How far a simulator is from reality changes from one scenario (such as a survey question) to the next. Both the real and the simulated output distributions for each scenario are seen only through finite samples, often of different sizes. Average-error summaries hide rare large failures, and standard conformal methods cover observable outcomes, not latent per-scenario parameters. The paper aims to estimate the full quantile function of the per-scenario sim-to-real discrepancy, with finite-sample guarantees and no assumptions about the simulator.

### Method
For each scenario j, the method builds a gamma_j confidence set C_j around the real-world plug-in estimate p̂_j from n_j human samples. It then takes the pseudo-discrepancy Δ̂_j = sup_{u in C_j} L(u, q̂_j), where q̂_j is the simulator estimate from k samples. V̂_m(τ) is the empirical τ-quantile of {Δ̂_j}. The calibrated curve evaluates V̂_m at the inflated index γ̄_m τ + (1 - γ̄_m), where γ̄_m is the average coverage (Eq. 3.5). Theorem 3.1 says this upper-bounds the τ-quantile of the true discrepancy Δ_ψ = L(p_ψ, q̂_ψ) up to finite-m terms. Coverage is set adaptively as γ_j = 1 - n_j^(-1/3).

Experiment (Section 5): WorldValueBench, 235 World Values Survey questions with answers mapped to [-1, 1], so p_j is the mean response. The confidence set is Hoeffding (Example 3.2), L(p, q) = (p - q)^2, and the simulator is GPT-4o prompted with demographic profiles, k = 200 samples per question. The mean over all available respondents for each question (up to 96,220) stands in for the true p_j and gives an oracle curve of Δ*_j = L(p_j, q̂_j). For n_j in {50, 500, 1000, 5000} subsampled respondents, the calibrated curve is compared with the oracle curve, under adaptive γ_j (Figure 5) and fixed γ_j = 1/2 (Figure 6).

### Claim
On 235 WorldValueBench questions with GPT-4o (k=200), adaptive-coverage calibrated quantile curves stay above the oracle curve at all τ. For n_j >= 500 they are close to it (at τ=0.5, about 0.07-0.11 vs. oracle about 0.04; n_j=50 gives about 0.34). With fixed γ_j=1/2, a clear gap remains even at n_j=5000: the curve is about 0.05 at τ=0 and about 0.17 at τ=0.5, vs. oracle about 0.00 and 0.04 (adaptive n_j=5000: about 0.01 and 0.07).

### Claim Source
Figures 5 and 6, page 14

### Metric
Calibrated quantile value V̂ (squared error of the mean response on the [-1, 1] scale) as a function of quantile level τ; lower and closer to the oracle curve is tighter. It must not fall below the oracle curve. Single run, no error bars or repeated subsamples reported.

### Comparison
Calibrated curves at n_j in {50, 500, 1000, 5000} vs. oracle quantile curve (full-population p_j); adaptive γ_j = 1 - n_j^(-1/3) (Fig. 5) vs. fixed γ_j = 1/2 (Fig. 6)

### Falsification Criterion
Any of these refutes the claim: the calibrated curve falls clearly below the oracle curve over a non-trivial range of τ for some n_j; with adaptive γ_j at n_j >= 500 the curve stays as far from the oracle as the n_j = 50 curve; or fixed γ_j = 1/2 at n_j = 5000 is as tight as adaptive γ_j (no persistent gap at low τ).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1319x1577 at 0x1CBD1D2FBF0>

### Image Kind
figure

### Caption
Figure 5: Tightness analysis for varying n_j under GPT-4o. The dotted black curve is the oracle quantile curve Δ*; the colored curves are calibrated curves computed from subsamples with n_j = 50 (blue), n_j = 500 (orange), n_j = 1000 (green), and n_j = 5000 (red). The corresponding adaptive average coverage levels shown in the legend are γ̄ ≈ 0.73, 0.87, 0.90, and 0.94, respectively. Figure 6: Tightness analysis for varying n_j under GPT-4o with fixed γ_j = 1/2. Colors match Figure 5.

### Arxiv Url
https://arxiv.org/abs/2512.05024

### Openreview Url
https://openreview.net/forum?id=GwnlXWrqUF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2512.05024

###  Split
train

---

## Paper 88
### Arxiv Id
2512.05325

### Title
LYNX: Learning Dynamic Exits for Confidence-Controlled Reasoning

### Authors
['Ömer Faruk Akgül', 'Yusuf H Kalayci', 'Rajgopal Kannan', 'Willie Neiswanger', 'Viktor Prasanna']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reasoning LLMs such as DeepSeek-R1 often keep generating chain-of-thought after they already have the answer. This wastes inference compute and sometimes talks the model out of a correct answer. Early-exit methods try to stop the reasoning once it is sufficient. Existing methods use token-entropy heuristics (DEER), extra speculative sampling (Think-or-Not), or external verifiers. They also need thresholds hand-tuned per model and temperature, and they give no statistical control over how often an early exit is wrong.

### Method
LYNX considers exiting only at naturally occurring cue tokens ('hmm', 'wait', 'alternatively') inside the <think> block. To get training labels, the authors run one CoT rollout per Hendrycks MATH problem at T = 0.6. At each cue they force an exit: they cut the CoT before the cue, append '</think> Final Answer: \boxed{', let the same model produce a short answer, and label the cue 1 if that answer matches the gold answer and 0 otherwise. The probe input is the cue token's hidden states from two middle layers and the final layer, concatenated. The probe is a small MLP (Appendix B: hidden sizes [256, 64], GELU, Adam lr 1e-3, weight decay 1e-4) trained with class-weighted BCE. For DeepSeek-R1-Distill-Qwen-1.5B the data is 400 training and 200 calibration problems per MATH category (2,800 / 1,400).

Split conformal calibration: on the calibration set, nonconformity scores s = 1 - p are computed for positive cues only. The threshold q is the (1 - δ) quantile of these scores, with confidence c = 1 - δ. At test time the model decodes normally and exits at the first cue where 1 - p ≤ q. The probe and thresholds are trained once on MATH and reused unchanged on GSM8K, MATH-500, AMC23, AIME24 and CommonsenseQA. Baselines are vanilla CoT, DEER and Think-or-Not, all run from the authors' public code with matched prompts, T = 0.0 and a maximum of 13,000 CoT tokens. Tokens are counted as all generated tokens, including the answer rollout after an exit and ToN's hidden sampling.

### Claim
On GSM8K (1,319 test problems, T = 0.0) with DeepSeek-R1-Distill-Qwen-1.5B, LYNX at c = 0.90 reaches 78.70% accuracy with 792 average generated tokens (-54.8% vs. baseline). DEER reaches 69.14% with 716 tokens (-59.1%), and the vanilla CoT baseline reaches 75.97% with 1,751 tokens. LYNX is about 9.6 points more accurate than DEER at a similar token budget and also beats the full-length baseline.

### Claim Source
Table 2, page 13

### Metric
Pass@1 accuracy (higher is better) and mean generated tokens per question (lower is better); a single greedy (T = 0.0) run, no error bars or seeds reported. The '∆ vs base' accuracy column is a relative change in %, not percentage points.

### Comparison
LYNX (c = 0.90, probe trained and calibrated on Hendrycks MATH) vs. DEER and vanilla CoT on the same model, prompts, decoding settings and 13k-token cap; ToN (67.93%, 893 tokens) is a weaker secondary baseline.

### Falsification Criterion
Re-running GSM8K with DeepSeek-R1-Distill-Qwen-1.5B at T = 0.0, LYNX at a confidence level with token savings similar to DEER (about 50-60%) is not clearly more accurate than DEER (e.g. the gap is under ~3 points), or LYNX's accuracy falls clearly below the full-CoT baseline at that operating point.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1433x1650 at 0x1CBD1D2FD10>

### Image Kind
table

### Caption
Table 2: Accuracy–efficiency tradeoffs at temperature T = 0.0 for DeepSeek-R1-Distill-Qwen-1.5B and QwQ-32B. For each dataset we report vanilla chain-of-thought (Baseline), DEER, Think-or-Not (ToN), and LYNX for multiple confidence levels c. ∆Acc vs base and ∆Tokens vs base are relative changes (%) with respect to each model's own Baseline. For ToN, the Tokens column reports total generated tokens.

### Arxiv Url
https://arxiv.org/abs/2512.05325

### Openreview Url
https://openreview.net/forum?id=rSKYIHN4OX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2512.05325

###  Split
train

---

## Paper 89
### Arxiv Id
2512.06776

### Title
From Next-Token to Next-Block: A Principled Adaptation Path for Diffusion LLMs

### Authors
['Yuchuan Tian', 'Yuchen Liang', 'Shuo Zhang', 'Yingte Shu', 'Guangwen Yang', 'Wei He', 'Sibo Fang', 'Tianyu Guo', 'Kai Han', 'Chao Xu', 'Hanting Chen', 'Xinghao Chen', 'Yunhe Wang']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Diffusion language models (DLMs) can decode several tokens in parallel, but training them from scratch is expensive. A shortcut is to start from an off-the-shelf autoregressive (AR) LLM and adapt its weights into a DLM. Earlier adaptations either moved to full-sequence diffusion by randomly annealing the attention mask from causal to bidirectional, or dropped AR weights directly into a block-diffusion training recipe. Block diffusion decodes left-to-right one block at a time with bidirectional attention inside the block, so AR is the special case of block size 1. The paper asks what attention pattern and training path make this AR-to-block-diffusion adaptation work best.

### Method
The model is trained as a block-diffusion LM with a parallel recipe: a noised copy of the sequence is concatenated with the clean sequence, and a structured 2L x 2L mask lets each noised block attend bidirectionally within itself and to all earlier clean blocks, while the clean copy never reads the noised copy. The masked-diffusion loss is computed on masked tokens in all blocks in one forward pass. Target block size is 32.

The claim compares two choices for how the clean context attends to itself. Block-Causal (as in Block Diffusion / SDAR / D2F): tokens in committed blocks attend bidirectionally within their block and causally across blocks. Context-Causal (proposed): the clean context stays strictly token-level causal, exactly as in the AR model, and only the active (noised) block is bidirectional. Each variant is adapted from the same (unnamed) AR model for 2000 iterations and evaluated on GSM8K, MATH, HumanEval and MBPP; the paper does not say whether the Table 1 runs also used the parallel recipe, AR loss or block growth. The full method additionally adds an auxiliary AR loss (lambda = 0.5) on the clean branch and grows block size 1 -> 2 -> ... -> 32 during training; Section 5 runs use sequence length 8K, global batch 1024, lr 1e-5, Adam.

### Claim
When adapting an AR LLM into a block-diffusion model (block size 32) for 2000 iterations, keeping the context strictly causal (Context-Causal) yields an average of 48.6 over GSM8K/MATH/HumanEval/MBPP vs. 31.4 for Block-Causal, winning every benchmark (GSM8K 68.8 vs. 60.1, MATH 36.8 vs. 1.6, HumanEval 41.5 vs. 24.4, MBPP 47.4 vs. 39.4).

### Claim Source
Table 1, page 5

### Metric
Benchmark accuracy / pass@1 (%), higher is better; single runs, no error bars reported

### Comparison
Context-Causal vs. Block-Causal context attention, same AR initialization and 2000-iteration adaptation budget

### Falsification Criterion
Under matched adaptation from the same AR checkpoint, Context-Causal does not beat Block-Causal on average across the four benchmarks by a clear margin (e.g., under ~5 points), or Block-Causal does not collapse on MATH relative to Context-Causal.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x213 at 0x1CBD1D2FE90>

### Image Kind
table

### Caption
Table 1: Comparison of Block-Causal and Context-Causal attention schemes. Context-Causal gains a clear advantage in adaptation from AR.

### Arxiv Url
https://arxiv.org/abs/2512.06776

### Openreview Url
https://openreview.net/forum?id=VLjkAcK9fS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2512.06776

###  Split
train

---

## Paper 90
### Arxiv Id
2512.12602

### Title
Exact Flow Linear Attention: Exact Solution from Continuous-Time Dynamics

### Authors
['Jingdi Lei', 'Di Zhang', 'Soujanya Poria']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Delta-rule linear attention (DeltaNet and its gated variants) keeps a matrix-valued memory that is updated at each token by erasing the component along the current key and writing a new key-value pair, giving linear-time sequence models with chunkwise-parallel training. The update is usually motivated as one gradient step of an online regression objective. The paper observes that, if key and value are held fixed within a token interval (zero-order hold), this update is exactly an explicit Euler step of a linear ODE. Euler steps are only first-order accurate and can become inaccurate or unstable when the effective step (learning rate times squared key norm) is large, for example with high-magnitude inputs.

### Method
EFLA replaces the Euler step with the exact solution of the ODE dS/dt = -k k^T S + k v^T over one interval of length beta. Because k k^T is rank 1, the matrix exponential and the input integral collapse to closed form: S_t = (I - alpha_t k_t k_t^T) S_{t-1} + alpha_t k_t v_t^T, with alpha_t = (1 - exp(-beta_t lambda_t)) / lambda_t and lambda_t = ||k_t||^2. This is DeltaNet's update with beta_t replaced by alpha_t, so the parameter count, the WY/UT chunkwise kernels and the cost are unchanged. The numerator is computed with expm1, lambda is clipped below at 1e-12, and the authors report that scaling keys by sqrt(d), not L2-normalising them, is needed for EFLA to differ from DeltaNet.

Robustness test: each 28x28 MNIST image is flattened to a pixel sequence of length 784 and fed to a linear-attention classifier with hidden dimension 64, trained with AdamW at batch size 128, using either the DeltaNet or the EFLA update. The trained models are evaluated on test inputs perturbed by (i) Bernoulli pixel dropout with probability p, (ii) multiplying the input intensity by a scale factor (1 to 10), and (iii) additive Gaussian noise with std 0 to 1. The top row of Figure 1 uses learning rate 1e-3 for both models; the bottom row uses 3e-3 for EFLA and 1e-3 for DeltaNet.

### Claim
On pixel-level sequential MNIST with a d=64 linear-attention classifier and matched learning rate 1e-3, EFLA and DeltaNet both reach about 92% clean accuracy. Under input intensity scaling, EFLA keeps about 58% at scale 3 and 45% at scale 10, while DeltaNet drops to about 23% and 20%. Under additive Gaussian noise with std 0.2, EFLA keeps about 59% and DeltaNet about 19%.

### Claim Source
Figure 1 (top row), page 7

### Metric
Test classification accuracy (%) under perturbation, higher is better; single run, no error bars reported

### Comparison
EFLA update vs. DeltaNet (Euler) update in the same sMNIST linear-attention classifier at the same learning rate (1e-3), across perturbation strength for pixel dropout, intensity scaling and Gaussian noise

### Falsification Criterion
With matched architecture, training and learning rate, EFLA's accuracy under intensity scaling (scale >= 3) or Gaussian noise (std 0.2) is not at least ~15 points higher than DeltaNet's when averaged over several seeds, or the gap is within seed-to-seed spread.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x502 at 0x1CBD1D2FF80>

### Image Kind
figure

### Caption
Figure 1: EFLA outperforms DeltaNet in both convergence speed and robustness on sMNIST. The plots illustrate training dynamics and robustness against dropout, intensity scaling, and additive Gaussian noise. EFLA maintains higher accuracy as perturbation intensity increases, especially under the larger learning-rate setting 3 x 10^-3.

### Arxiv Url
https://arxiv.org/abs/2512.12602

### Openreview Url
https://openreview.net/forum?id=GOjRwLmiSD

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2512.12602

###  Split
train

---
