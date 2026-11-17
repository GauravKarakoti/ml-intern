# NeurIPS 2026 Papers — Batch 21

## Paper 201
### Arxiv Id
2603.02667

### Title
Unifying Contrastive and Generative Objectives for Visual Understanding and Text-to-Image Generation

### Authors
['Chao Li', 'Tianhong Li', 'Sai V Nuthalapati', 'Hong-You Chen', 'Satya Narayan Shukla', 'Jianpeng Cheng', 'Yonghuan Yang', 'Jun Xiao', 'Xiangjun Fan', 'Aashu Singh', 'Dina Katabi', 'Shlok K Mishra']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Contrastive image-text models such as CLIP learn strong visual representations, and masked generative models such as MAR/FLUID learn to generate images from text, but training both objectives jointly in one end-to-end model with an unfrozen shared encoder has been unstable. The paper argues that the root cause is the masking ratio: contrastive alignment needs most image tokens visible, while masked generative modeling needs heavy masking. Existing unified models avoid the conflict by freezing an encoder, using an external teacher, or splitting training into stages.

### Method
DREAM is a ViT encoder-decoder over Stable Diffusion VAE latents (L config: 32 layers, 16 encoder and 16 decoder, width 1024, about 570M parameters). The encoder sees only unmasked tokens plus learnable buffer tokens and is trained with a CLIP-style InfoNCE loss against a CLIP text transformer (computed only for samples with masking ratio at most 75%). The decoder, conditioned on frozen T5-XXL text via cross-attention, predicts masked tokens with a MAR-style per-token MLP diffusion loss (computed only for samples with masking ratio above 50%). Total loss is L_diff + 0.005 * L_clip. Training is on CC12M at 256x256 for 49 epochs, batch size 2048, AdamW.

The masking ratio for each sample comes from a Gaussian truncated to [0, 1] with sigma = 0.45. Table 1 compares three schedules for the mean with everything else held fixed: FX (mean fixed at 1.0, as in FLUID), CD (mean decreases linearly from 1.0 to 0.0 over the first 36 epochs, then stays at 0), and WM, Masking Warmup (mean increases linearly from 0.0 to 1.0 over the first 36 epochs, then stays at 1.0). Representations are evaluated by ImageNet-1K linear probing (LP) on average-pooled encoder features, and generation by FID on CC12M (50K samples) without Semantically Aligned Decoding.

### Claim
With architecture, data, 49-epoch budget, contrastive weight (0.005) and sigma = 0.45 held fixed, the Masking Warmup schedule (WM) gives ImageNet-1K linear-probe accuracy 72.5% and CC12M FID 4.57, while a fixed high-masking schedule (FX) collapses to 4.6% LP with no usable generation, and the reversed cooldown schedule (CD) gets 73.1% LP but a worse FID of 5.80.

### Claim Source
Table 1, page 6 (schedule definitions in Appendix C.1, page 20)

### Metric
ImageNet-1K linear-probing top-1 accuracy (%, higher is better) and CC12M FID over 50K samples (lower is better, no SD). Single runs; no error bars or seeds reported. N/A means FID not reported (non-converged or no generator).

### Comparison
Masking Warmup (WM) vs. fixed high masking (FX) and masking cooldown (CD) within the same DREAM jointly trained model; single-objective baselines FLUID (LP 48.1, FID 4.53) and CLIP (LP 71.6) shown for reference.

### Falsification Criterion
Under matched settings, FX joint training reaches LP comparable to WM (e.g. above ~60%) with converged generation, or WM fails to beat CD on FID (CD FID <= ~4.6), or WM's LP falls well below CLIP's (e.g. under 70%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=675x486 at 0x1CBD1DD72F0>

### Image Kind
table

### Caption
Table 1 Component and Schedule Ablations. Isolating the contribution of masking warmup, diffusion reconstruction, and masking schedule design. DREAM (WM + reconstruction) achieves the best balance between representation (LP) and generation (FID).

### Arxiv Url
https://arxiv.org/abs/2603.02667

### Openreview Url
https://openreview.net/forum?id=iUP2tlq1du

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.02667

###  Split
train

---

## Paper 202
### Arxiv Id
2603.02883

### Title
SemanticDialect: Semantic-Aware Mixed-Format Quantization for Video Diffusion Transformers

### Authors
['Wonsuk Jang', 'Thierry Tambe']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video diffusion transformers (VDiTs) such as Open-Sora generate good videos, but their size and the many denoising steps over long spatiotemporal token sequences make them expensive to run, especially on edge devices. 4-bit post-training quantization of weights and activations would cut memory and compute, but VDiT activations vary a lot across tokens and timesteps, and existing 4-bit schemes (MXFP4, NVFP4, ViDiT-Q, Q-VDiT) often visibly degrade video quality. Block-wise mixed-format quantization, where each small block picks its best 4-bit format from a set of candidates, is one way to fit diverse block distributions.

### Method
SemanticDialect builds on FB4, a 4-bit block format. Each block (16 or 32 elements) gets a power-of-two shared scale (5-bit exponent) and a 5-bit dialect ID choosing one of 32 'dialects', each a set of 8 unsigned-integer magnitudes in 0-15 (plus a sign bit per element). Dialect selection for activations is done online: the block is split into g=8 groups, the max of each group is taken, the dialects compatible with the block's maximum form a sub-formatbook, and the dialect with the smallest summed lookup-table approximate error over the group maxima is picked; elements are then quantized through a per-dialect value LUT. Weights use exact MSE-based dialect selection offline.

Two additions complete SemanticDialect. Activation decomposition: for quantization-sensitive layers (attn_temp.qkv and mlp.fc2 in Open-Sora 1.0), the residual Act - Q(Act) is quantized again with FB4 and added back, but only for one salient token per spatial tile, chosen by mean pre-softmax attention to local neighbours. SeDA (semantic-aware dialect assignment): on MLP layers, anchor tokens and the tokens they strongly attend to are forced to share one 8-dialect sub-formatbook built from dialect-frequency counts on the anchors, with SeDA skipped in the first 20% of timesteps and updated periodically. Evaluation is Open-Sora 1.0 (724M, 16 frames at 512x512, 100 steps, CFG 4.0) on 8 VBench dimensions using the official VBench prompt sets with three videos per prompt (different seeds).

### Claim
On Open-Sora 1.0 with block size 16, SemanticDialect (W4.63/A5.10 effective bits) scores higher than NVFP4 (4.5/4.5) on VBench Imaging Quality (59.52 vs 52.46), Aesthetic Quality (54.00 vs 51.41) and Scene Consistency (32.15 vs 16.28), approaching FP16 (62.03, 58.00, 36.17).

### Claim Source
Table 1, page 7

### Metric
VBench dimension scores (higher is better for Aesthetic Quality, Imaging Quality, Scene Consistency); computed over three videos per prompt with different seeds, but no error bars or std are reported.

### Comparison
SemanticDialect vs. NVFP4 (strongest baseline) at block size 16 on Open-Sora 1.0; also vs. MXFP4, BlockDialect, ViDiT-Q, Q-VDiT and FB4 alone.

### Falsification Criterion
Reimplemented SemanticDialect at block size 16 on Open-Sora 1.0 does not exceed NVFP4 on Imaging Quality by more than a few points or does not clearly exceed it on Scene Consistency, or NVFP4 with a matched activation bit budget (e.g., with the same extra decomposition budget) closes the gap.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x741 at 0x1CBD1DD7410>

### Image Kind
table

### Caption
Table 1: Text-to-video generation quality on VBench benchmark suite for Open-Sora 1.0 and 2.0.

### Arxiv Url
https://arxiv.org/abs/2603.02883

### Openreview Url
https://openreview.net/forum?id=OUu9rCOcuz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.02883

###  Split
train

---

## Paper 203
### Arxiv Id
2603.04478

### Title
Standing on the Shoulders of Giants: Rethinking EEG Foundation Model Pretraining via Multi-Teacher Distillation

### Authors
['Chenqi Li', 'Yu Liu', 'Shuo Zhang', 'Timothy Denison', 'Tingting Zhu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
EEG foundation models such as CBraMod and LaBraM are pretrained with self-supervised masked reconstruction on large clinical EEG corpora (TUEG), then fine-tuned for downstream tasks such as motor imagery, emotion recognition, sleep staging and seizure detection. EEG data are scarce and noisy, so reconstruction objectives may spend capacity modelling artifacts. This paper asks whether foundation models from data-rich modalities (the vision model DINOv3 and the time-series model Chronos) can serve as teachers and give a better or more data-efficient EEG pretraining signal than masked reconstruction.

### Method
MTDP has two stages, both on unlabeled TUEG EEG (16 channels, 200 Hz, 30 s segments, with TUAB/TUEV samples removed). The teachers are DINOv3-ViT-B/16, which takes EEG min-max normalized to [0,1] as a C×T image replicated over 3 channels, and the Chronos-Bolt-Base encoder, which embeds each channel as a univariate series and takes the mean over channels. Both teachers are frozen. Stage 1: a 2-layer MLP gate with a softmax takes the concatenated teacher representations of a masked input (a contiguous 1-2 s segment mask plus one dropped channel) and outputs one weight per teacher. The weighted sum of the masked representations is passed through per-teacher linear heads, which must predict each teacher's unmasked representation (MSE). Training runs for 1 epoch. Stage 2: with the gate frozen, a randomly initialized CBraMod student (4M parameters, criss-cross transformer) plus a linear projection head is trained for 40 epochs to maximize cosine similarity to the gated fused teacher representation of the unmasked input. Teacher representations are precomputed. The learned weights are about 0.56 for DINOv3 and 0.43 for Chronos.

For evaluation, CBraMod's own fine-tuning code is used unchanged: the last-layer representations are flattened into a 3-layer MLP classifier, the model is fine-tuned for 50 epochs with a grid over backbone LR {5e-5, 1e-4, 5e-4} and multi-LR {yes, no}, the checkpoint is selected on validation, and results are reported on the subject-independent test split. The baselines are CBraMod pretrained by masked reconstruction on 25% and 100% of TUEG.

### Claim
On BCIC-IV-2a (4-class motor imagery), CBraMod pretrained with MTDP on only 25% of TUEG reaches 59.63 balanced accuracy, compared with 49.31 for CBraMod pretrained by masked reconstruction on the same 25% and 51.38 for CBraMod pretrained on 100% (AUROC 58.81 vs 48.74 / 49.84). On BCIC2020-3 (5-class imagined speech) the corresponding figures are 59.87 vs 44.00 / 53.73.

### Claim Source
Table 2, page 7 (repeated in Appendix Tables 6-7, pages 14-15)

### Metric
Balanced accuracy (%) on the subject-independent test split, higher is better; AUC-PR and AUROC also reported. Single numbers with no ± and no number of seeds stated.

### Comparison
CBraMod-MTDP 25% vs. CBraMod 25% and CBraMod 100% (masked-reconstruction pretraining), same architecture, pretraining corpus and fine-tuning protocol

### Falsification Criterion
Distilling from DINOv3 and Chronos into CBraMod on 25% of TUEG and fine-tuning with the CBraMod protocol does not beat reconstruction-pretrained CBraMod on BCIC-IV-2a by a clear margin (e.g. less than ~4 points of balanced accuracy, or within the seed-to-seed spread across several fine-tuning seeds).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1375x1550 at 0x1CBD1DD7560>

### Image Kind
table

### Caption
Table 2. Comparison of EEG foundation model performance on 12 downstream tasks. “25%” and “100%” indicate pretraining dataset size. Metrics acronyms: Balanced Accuracy (B. Acc.), Weighted F1 (F1-W), Cohen’s Kappa (Kappa).

### Arxiv Url
https://arxiv.org/abs/2603.04478

### Openreview Url
https://openreview.net/forum?id=j4s4yXToW0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.04478

###  Split
train

---

## Paper 204
### Arxiv Id
2603.04807

### Title
Does Sparse Connectivity Improve Generalization? Convolutional Networks Below the Edge of Stability

### Authors
['Tongtong Liang', 'Esha Singh', 'Rahul Parhi', 'Alex Cloninger', 'Yu-Xiang Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Gradient descent with a fixed step size η usually drives networks into the Edge of Stability, where the top Hessian eigenvalue hovers near 2/η. Prior work showed that for two-layer fully connected ReLU networks (FCNs), the solutions GD can stably reach (below the edge of stability, BEoS) are only weakly regularized on near-spherical high-dimensional inputs, so generalization guarantees become vacuous there. Yet convolutional networks trained on normalized images, which lie near a sphere, generalize well. The paper asks whether sparse connectivity (each neuron sees only a small patch) changes what the BEoS stability constraint enforces.

### Method
The model is a two-layer ReLU 'sparsely connected network' (SCN): K shared filters applied to every patch of the input, ReLU, global average pooling over patches, then a linear output layer (Eq. 1). Theorem 4.1 shows the BEoS condition bounds a path norm weighted by the geometry of the training patch multiset; Theorem 4.2 turns this into a non-vacuous generalization bound on spherical data when the patch size m is much smaller than d, and Theorem 4.3 shows memorization is still possible when single patches can be isolated by a half-space.

The CIFAR-10 test (Appendix G.4): inputs are n_train = 1024 CIFAR-10 images (R^3072; G.4 does not state the input preprocessing, though Section 5 applies standard torchvision normalization in the Figure 4 patch analysis). Targets are y = f_true(x) + ξ with ξ ~ N(0, 1), where f_true is a frozen random SCN of width 20 using 3×3×3 patches, stride 1, no padding (900 patches of dimension 27). An SCN with the same patchification and an FCN (m = d, one patch), both width K = 1024, Kaiming-normal hidden weights and zero biases, are trained with full-batch GD on squared loss (no momentum, no weight decay) at η = 0.2 with gradient clipping for 5000 epochs. Excess risk is the MSE to f_true on the 10,000 CIFAR-10 test images; sharpness λ_max is computed with PyHessian.

### Claim
On CIFAR-10 noisy-label regression (n = 1024, σ² = 1, width 1024, full-batch GD η = 0.2, 5000 epochs), both networks reach sharpness ≈ 2/η = 10, but the conv SCN ends with excess risk ≈ 0.12 and train loss ≈ σ² = 1, while the same-width FCN interpolates (train loss ≈ 1e-5) with excess risk ≈ 0.45.

### Claim Source
Figure 5 (right and left panels), page 8; setup in Appendix G.4, page 40

### Metric
Excess risk = MSE between the network and the teacher f_true on the CIFAR-10 test split, lower is better; train loss is the empirical squared loss. Values are read off a log-scale plot and are approximate. Shaded bands are shown but neither their meaning nor the number of seeds is stated for this figure (the G.1 setup it 'repeats' averages 5 seeds).

### Comparison
Two-layer SCN (3×3 conv, stride 1, no padding, weight sharing, GAP) vs. two-layer FCN of the same width, same data, same optimizer and step size

### Falsification Criterion
Under the stated setup, the SCN's final excess risk is not clearly below the FCN's (e.g. less than a 2x gap, or the per-seed ranges overlap), or the SCN also interpolates the noisy labels (train loss far below σ² = 1) while at BEoS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x555 at 0x1CBD1DD7680>

### Image Kind
figure

### Caption
Figure 5: Generalization on CIFAR-10 with noisy labels. Two-layer SCN (3 × 3 convolution, stride 1, no padding) vs. FCN of the same width, both trained with full-batch GD (η = 0.2). Left: Training loss (solid) and generalization gap (dashed) over epochs. The SCN stabilizes near the noise floor; the FCN interpolates. Middle: Sharpness λmax(∇²L). Both networks hover around 2/η ≈ 10 after ∼3k epochs (before that the loss of FCN has not started to converge), confirming the BEoS regime. Right: Excess risk over training epochs. After 2k epochs the SCN stabilizes at a much lower excess risk than the FCN.

### Arxiv Url
https://arxiv.org/abs/2603.04807

### Openreview Url
https://openreview.net/forum?id=Hq5Gl3Qj0N

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.04807

###  Split
train

---

## Paper 205
### Arxiv Id
2603.05066

### Title
Reward-Conditioned Reinforcement Learning

### Authors
['Michal Nauman', 'Marek Cygan', 'Pieter Abbeel']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Single-task RL agents are trained under one fixed reward function, usually a hand-tuned weighted combination of components such as forward progress, control cost and posture terms. Such policies cannot change their behaviour when the reward weights change, and the reward weighting is often misspecified. Multi-task and multi-objective RL learn under many rewards, but they normally collect data under each one. This paper asks whether an off-policy agent can be trained on many counterfactual reward weightings computed from data collected under a single nominal reward, and whether doing so also helps on the nominal task.

### Method
RCRL keeps the usual single-task data-collection loop: the agent acts conditioned on the nominal reward parameterization ψ*, and the replay buffer stores the individual reward components c1..ck rather than only the scalar reward. At each update, every transition in the batch independently gets a parameterization ψ drawn from a mixture: ψ* with probability α = 0.5, otherwise an alternative. The reward is recomputed as r_ψ = f(ψ, c1..ck), and the actor and critic both take [s, ψ] (or a learned embedding of ψ) as input. Nothing else about the backbone algorithm changes.

For the single-task claim, the backbone is SimbaV2 with its original hyperparameters (UTD 2, critic width 512, categorical critic with 101 atoms, batch 256). The alternative rewards come from Perturbed Reward Conditioning (PRC): each nominal reward coefficient is multiplied by a factor Δi drawn from a stratified log-uniform distribution on [0.25, 4.0]. Agents are trained for 1M environment steps on 23 tasks: 4 DMC (dog-stand/walk/trot/run), 5 Gym MuJoCo v4 (HalfCheetah, Ant, Hopper, Walker2d, Humanoid) and 14 HumanoidBench h1 tasks. Each benchmark's scores are normalized with random/optimal reference scores, and evaluation always uses the nominal reward.

### Claim
Evaluated under the nominal reward after 1M environment steps, averaged over 23 single-task tasks (DMC dogs, Gym, HumanoidBench) and 10 seeds, SimbaV2+RCRL (PRC) reaches a normalized score of about 1.00 versus about 0.90 for vanilla SimbaV2, and the 95% bootstrap CIs do not overlap.

### Claim Source
Figure 1 (Single-Task panel), page 2; per-benchmark curves in Figure 3 (top row), page 5, and Figures 13-15 in the appendix

### Metric
Benchmark-normalized return at the final training step (higher is better), pooled over 23 tasks x 10 seeds; error bars are 95% confidence intervals from nonparametric bootstrapping (RLiable). Values are read off the plot and approximate.

### Comparison
SimbaV2+RCRL (PRC, α = 0.5) vs. vanilla SimbaV2 with identical hyperparameters, environment-step budget and evaluation protocol

### Falsification Criterion
Over the 23 tasks (or a pre-registered subset) with 10 seeds, SimbaV2+RCRL's aggregate normalized final score is not higher than vanilla SimbaV2's, or the gain shrinks enough that the 95% bootstrap CIs overlap.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1166x427 at 0x1CBD1DD77A0>

### Image Kind
figure

### Caption
Figure 1: Results summary. When evaluated under the nominal rewards, RCRL substantially improves the final-step performance in both single and multi-task settings, with smaller gains in the vision-based benchmark (Figure 3). Furthermore, RCRL enables zero-shot transfer and policy steerability that is absent in state-of-the-art single-task RL (Figures 4 and 5).

### Arxiv Url
https://arxiv.org/abs/2603.05066

### Openreview Url
https://openreview.net/forum?id=WpXOM0WTKa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.05066

###  Split
train

---

## Paper 206
### Arxiv Id
2603.05432

### Title
Ensembling Language Models with Sequential Monte Carlo

### Authors
['Robin Chan', 'Tianyu Liu', 'Samuel Kiegeland', 'Clemente Pasti', 'Jacob Vigly', "Timothy O'Donnell", 'Ryan Cotterell', 'Tim Vieira']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Ensembling several predictors is a standard way to improve accuracy, and practitioners increasingly want to combine frozen pretrained language models or several prompts to one model. A proper ensemble of LMs should aggregate probabilities of whole strings, but normalizing such a string-level ensemble is intractable, so prior work combines next-token distributions locally, almost always by averaging token probabilities. Local averaging is a biased approximation of the string-level ensemble, and an equal-weight mixture's expected accuracy can never exceed the better of its component models.

### Method
The paper defines f-ensembles Phi(x) proportional to f(p_1(x), ..., p_K(x)) over complete strings, focusing on generalized means with power tau: min (tau -> -inf), product (tau = 0), mixture/sum (tau = 1) and max (tau -> +inf). Min and product are 'consensus-seeking' (mass on the intersection of supports), mixture and max are 'coverage-seeking'. Sampling uses sequential Monte Carlo: M particles are extended token by token from a proposal equal to the locally normalized shaping function f applied to the experts' prefix probabilities, importance weights correct towards the string-level target, and multinomial resampling is triggered when effective sample size drops below 0.9 M.

For the claim, the within-model setting combines one instruction-tuned model (Llama-3.1-8B-Instruct) under two different prompts (K = 2, equal weights), run at the token level with M = 10 particles, temperature 1.0, on 100 randomly sampled instances of BIG-Bench Hard word sorting. The metric is expected accuracy under the ensemble, estimated as the normalized-importance-weighted fraction of particles whose output is correct (Eq. 10). Baselines are each prompt alone and the other f-ensembles, notably the mixture (probability averaging) run with the same SMC sampler.

### Claim
On BBH word sorting with Llama-3.1-8B-Instruct and two prompts, the token-level SMC (M = 10) min ensemble reaches 43.2 ± 1.3% expected accuracy and the product ensemble 41.2 ± 0.9%, versus 37.1 ± 0.7% for the best single prompt and 37.5 ± 1.0% for the probability-averaging mixture ensemble.

### Claim Source
Table 3, page 23 (summarized in Fig. 2 and Fig. 3b, pages 8-9)

### Metric
Expected accuracy (%) under the ensemble, estimated from weighted SMC particles (higher is better); ± is the 95% confidence interval across 5 seeds; 100 evaluation instances

### Comparison
min and product f-ensembles vs. best single prompt (Prompt 1) and vs. mixture (probability averaging) and max f-ensembles, all with the same model, prompts and SMC settings

### Falsification Criterion
With the same model, prompts, M = 10 and 5 seeds, the min (or product) ensemble's 95% CI overlaps that of the best single prompt or of the mixture ensemble on BBH word sorting for Llama, or the min/product ensemble scores at or below the mixture ensemble.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x377 at 0x1CBD1DD7800>

### Image Kind
table

### Caption
Table 3: Comparison of f-ensemble functions (token-level SMC). Bold: highest average expected accuracy in column, unless a single prompt is higher. †: non-overlapping 95% CIs with best baseline. Shaded: strongest single-prompt baseline.

### Arxiv Url
https://arxiv.org/abs/2603.05432

### Openreview Url
https://openreview.net/forum?id=zWigIoVsHo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.05432

###  Split
train

---

## Paper 207
### Arxiv Id
2603.07279

### Title
Learning When Visual Context Matters for Mouse Behavior Analysis

### Authors
['Weihan Li', 'Jingyang Ke', 'Qinheng Pu', 'Yule Wang', 'Chengrui Li', 'Anqi Wu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Mouse behavior analysis usually runs on pose keypoints extracted from video. Pose drops body texture and scene context and becomes unreliable when animals occlude each other, which happens constantly in social recordings. Adding features from a video foundation model helps, but running a vision encoder on every frame is expensive, and simply concatenating video and pose features adds little. The paper asks whether a model can tell from pose alone which frames actually need visual context.

### Method
ResiFuse pretrains a pose-based motion encoder per dataset: a temporal tokenizer maps per-frame pose features to latents z_e, which are discretized with two-level residual vector quantization (RVQ), then passed through temporal and cross-animal Transformers. Pretraining combines masked pose reconstruction, RVQ reconstruction, RVQ commitment, and an auxiliary cross-modal loss that predicts frozen VideoPrism features of future frames (cosine loss). The quantization residual r_t = ||z_e,t - z_q,t||_2 measures how badly the codebook represents frame t.

At fine-tuning the motion encoder is frozen. For each window, the top-k frames by residual (k = budget x window length) get VideoPrism features, which are linearly projected and added to the motion representation through LayerNorms; other frames get zero visual input. A small classifier predicts per-frame behavior labels. In Table 8 the budget is fixed at 25% on Mouse Triplet (supervised, 4 social behaviors) and only the rule for choosing the vision frames changes: none, uniform, highest-residual, or lowest-residual.

### Claim
On Mouse Triplet supervised classification with vision on a fixed 25% of frames, choosing the highest-residual frames gives macro F1 0.680 ± 0.002, versus 0.666 ± 0.006 for uniformly chosen frames and 0.635 ± 0.003 for the lowest-residual frames (no vision: 0.654 ± 0.005).

### Claim Source
Table 8, page 28 (Appendix C.10)

### Metric
Test macro F1 over 4 behavior classes (higher is better); ± is std over 3 runs (5 for lowest-residual). p-values are Welch's t-tests against no vision; no test of highest-residual vs. uniform is reported.

### Comparison
Residual-guided selection (highest-residual 25%) vs. uniform 25% vs. lowest-residual 25% vs. no vision, all with the same frozen motion encoder, VideoPrism features, labels and classifier

### Falsification Criterion
With the same pipeline and a 25% vision budget on Mouse Triplet, highest-residual selection does not beat uniform selection by more than run-to-run std (e.g. gap < ~0.006 macro F1), or lowest-residual selection does as well as highest-residual.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x305 at 0x1CBD1DD79B0>

### Image Kind
table

### Caption
Table 8: Fixed amount of vision on Mouse Triplet (supervised): 25% of frames receive visual features, chosen by different rules. Macro F1 (mean ± std) follows Table 1, over three runs (five for the lowest-residual rule); p-values are from Welch's t-test against no vision.

### Arxiv Url
https://arxiv.org/abs/2603.07279

### Openreview Url
https://openreview.net/forum?id=c7qXkgNCJB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.07279

###  Split
train

---

## Paper 208
### Arxiv Id
2603.07887

### Title
Reject, Resample, Repeat: Understanding Parallel Reasoning in Language Model Inference

### Authors
['Noah Golowich', 'Fan Chen', 'Dhruv Rohatgi', 'Raghav Singhal', 'Carles Domingo i Enrich', 'Dylan J Foster', 'Akshay Krishnamurthy']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Inference-time methods that sample many partial generations from a language model and prune or replicate them using a process reward model (PRM) are a common way to steer LLMs, and particle filtering methods such as Sequential Monte Carlo (SMC) often beat Best-of-N. There is little theory for when they work. This paper treats steering as sampling from a target distribution pi* proportional to pi_ref times a reward, and proves that SMC with N particles reaches total-variation error of order sqrt(H^2 C_act (C_chi2 + 1) / N), where C_act bounds how much pi* reweights any next action relative to pi_ref (action-level coverage) and C_chi2 bounds the chi-square divergence between the true intermediate targets pi*_h and the PRM-induced targets pi_hat_h. The experiments test whether these two quantities actually predict SMC's sampling error with a real LLM.

### Method
Prompt-switching task: a language model M (Qwen3-0.6B) defines pi_ref = M(. | p_ref) and the target pi* = M(. | p*), so the exact value function is V*(a_1:h) = M(a_1:h | p*) / M(a_1:h | p_ref) and both distributions can be sampled and scored exactly. SMC runs token by token with N = 32 particles. Sampling error is the P-logprob discrepancy LPD_P(E[nu_hat_H], pi*_H) with P = {p_ref, p*}: for each prompt in P, the absolute difference between the mean summed token log-probabilities under M of SMC outputs and of true target samples, summed over P (estimated from 200 SMC runs per instance).

Figure 2a (coverage): 50 instances share p_ref (a short-story prompt) and each instance's target p(i) asks for the story in a different style (prompts generated by GPT-5.2); the PRM is exact (alpha = 0, V_hat = V*), H = 32 tokens. The x-axis is (1/H) KL(pi*(i) || pi_ref), an average-case proxy for action-level coverage. Figure 2b (PRM error): p_ref = p*, H = 64, and the PRM for instance i is V_hat(i)(a_1:h) = [pi*(a_1:h)/pi_ref(a_1:h)] * [pi(i)(a_1:h)/pi*(a_1:h)]^((1 - h/H) alpha) with alpha = 2, so early on it points toward the perturbed style p(i) and becomes exact at h = H. The x-axis is KL(pi*_h || pi_hat_h) at h = 32, estimated with 1000 Monte Carlo rollouts (Appendix G.2, Eq. 9-10).

### Claim
On the prompt-switching task with Qwen3-0.6B and SMC with N = 32 particles, SMC's sampling error (P-logprob discrepancy) rises with both theory quantities across 50 prompt instances: with the KL proxy for action-level coverage (exact PRM; error mostly about 7-16 at proxy below 0.3 versus about 22-58 at proxy above 0.6; Pearson r = 0.83-0.89 on four further prompt sets, Figure 6) and with KL(pi*_h || pi_hat_h) of the PRM (Pearson r = 0.81 in Figure 2b; 0.70-0.83 on three further prompt sets).

### Claim Source
Figure 2, page 4 (Pearson r values from Appendix G.2 text and Figures 6-8, pages 38-41)

### Metric
P-logprob discrepancy between SMC's output distribution and the target (lower is better), estimated from 200 SMC runs per instance; association measured by Pearson correlation across 50 instances. No error bars or confidence intervals on the points or on r.

### Comparison
Correlation of SMC sampling error with (a) average-case action-level coverage proxy (1/H) KL(pi* || pi_ref), PRM held exact, and (b) PRM divergence KL(pi*_h || pi_hat_h), coverage held fixed by p_ref = p*

### Falsification Criterion
Re-running with Qwen3-0.6B, N = 32 and 50 regenerated style-prompt instances, the Pearson correlation between SMC sampling error and either KL proxy is weak (e.g. r < 0.5) or negative, or does not replicate across several independently generated prompt sets.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1366x713 at 0x1CBD1DD7AD0>

### Image Kind
figure

### Caption
Figure 2: Empirical validation for our theory on the prompt-switching task (see Section 4). (a) We vary the action-level coverage (as measured by a KL-divergence proxy) across many prompts while keeping V_hat = V* fixed, and observe that action-level coverage predicts the sampling error of SMC. (b) We fix pi_ref = pi* (so that action-level coverage is fixed) and observe that D_KL(pi*_h || pi_hat_h) predicts the sampling error of SMC.

### Arxiv Url
https://arxiv.org/abs/2603.07887

### Openreview Url
https://openreview.net/forum?id=tsudCyj5ju

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.07887

###  Split
train

---

## Paper 209
### Arxiv Id
2603.07917

### Title
SageSched: Efficient LLM Scheduling Confronting Demand Uncertainty and Hybridity

### Authors
['Zhenghao Gan', 'Yichen Bao', 'Yifei Liu', 'Chen Chen', 'Quan Chen', 'Minyi Guo']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM serving backends must decide the order in which queued requests are served, and the order strongly affects average time-to-last-token (TTLT). Default engines such as vLLM use first-come-first-serve, which suffers head-of-line blocking; recent schedulers approximate shortest-job-first by predicting a single output length per request with a fine-tuned small model. The paper argues that these miss two properties of LLM requests: output length is uncertain (a distribution, not a number), and cost depends on both compute and KV-cache memory, so prompt length matters, not only output length.

### Method
SageSched, built on vLLM v0.8.2, has three parts. (1) A training-free predictor embeds each incoming prompt, retrieves recent requests (FIFO window of 10,000, FAISS IndexFlat) whose prompt embeddings have cosine similarity at least 0.8, and uses their output lengths as the predicted output-length distribution. (2) Each output length O is mapped to a cost C = O^2/2 + I*O (I = prompt length), derived to hold in both memory-bound and compute-bound regimes. (3) Requests are queued by the Gittins index of their cost distribution, G(D) = inf over Delta of E[min(X, Delta)] / P(X <= Delta), smaller first, with preemption and the index refreshed at bucket boundaries (bucket size 200).

Baselines, all run in the same setup with default hyperparameters: FCFS (vLLM), FastServe (MLFQ), SSJF (fine-tuned BERT length predictor), LTR (OPT-125M learning-to-rank), and TRAIL (MLP on LLM-layer embeddings, SRPT-like). Requests arrive by a Poisson process. Figure 8 runs each dataset (ShareGPT, Alpaca-PubMed summarization, Document-Write) separately and reports average TTLT normalized to SageSched; the testbed uses Llama3.1-8B on one A40-48GB or Qwen3-32B on one H800-96GB, at temperature 0.6.

### Claim
When serving only Alpaca-PubMed summarization requests (long prompts), SageSched has the lowest average TTLT, and the best baseline (LTR) has 1.55x its average TTLT (SSJF 1.63x, TRAIL 1.59x, FCFS 2.73x, FastServe 3.36x).

### Claim Source
Figure 8, page 7

### Metric
Average time-to-last-token normalized to SageSched (lower is better). Error bars are drawn but their meaning (seeds/runs) is not stated; the number of runs is not given.

### Comparison
SageSched vs. LTR, SSJF, TRAIL, FCFS and FastServe on the same backend and request stream, per dataset

### Falsification Criterion
On Alpaca-only workloads, the best of LTR/SSJF/TRAIL reaches an average TTLT within about 20% of SageSched's (normalized value below 1.2) or below it, across repeated runs at the paper's load.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=705x322 at 0x1CBD1DD7BF0>

### Image Kind
figure

### Caption
Figure 8. End-to-end performance respectively with each dataset.

### Arxiv Url
https://arxiv.org/abs/2603.07917

### Openreview Url
https://openreview.net/forum?id=KmvVWPeI4v

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.07917

###  Split
train

---

## Paper 210
### Arxiv Id
2603.08898

### Title
Towards Visual Query Segmentation in the Wild

### Authors
['Bing Fan', 'Minghao Li', 'Hanzhi Zhang', 'Shaohua Dong', 'NAGA PRUDHVI MAREEDU', 'Xiaoqiong Liu', 'Weishi Shi', 'Yunhe Feng', 'Yan Huang', 'Heng Fan']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Visual query localization (VQL) asks a model to find an object in an untrimmed video, given an image crop of that object taken from outside the video. The standard benchmark (Ego4D VQ2D) only asks for a bounding box around the object's last appearance. The paper proposes visual query segmentation (VQS): segment every pixel-level occurrence of the queried object across the whole video. This differs from video object segmentation because the reference comes from outside the video and the target appears only sparsely among distractors. The authors release VQS-4K (4,111 YouTube videos, 222 categories, 1.3M frames at 6 fps, manual masklets for all occurrences) and a baseline method.

### Method
VQ-SAM extends SAM 2 (Hiera-B+ encoder). The query image and its mask are encoded into an initial memory. Over K = 2 stages, the current memory is fused into the video-frame features, a spatial-temporal Transformer block is applied, and SAM 2's mask decoder produces 3 candidate masks per frame. Target Feature Generation keeps the top n_t = 2 best masks with IoU score above 0.5, and Distractor Feature Generation keeps the top n_d = 1 alternative mask by divergence times IoU score. An Adaptive Memory Generation module learns softmax weights over the initial memory, target features and distractor features to form the next memory. In the last stage each frame outputs its highest-IoU mask if the occlusion score is above 0, and nothing otherwise. Training: 144 epochs, AdamW, lr 5e-6, 768x768 input, 7-frame clips. At inference the video is split into non-overlapping 7-frame windows.

Baselines are VOS methods (Cutie-b, OASIS, LOMM, SAM 2, SAM2.1++, SAM2Long, SAM 3), given the query image and mask as the reference, and VQL methods (VQLoC, PRVQL, REN), given an added mask head. All except the training-free REN are trained on VQS-4K train (3,289 videos) and evaluated on VQS-4K test (822 videos). Metrics: mean spatio-temporal mask IoU (mSTIoU), temporal IoU (mTIoU), Recovery and Success.

### Claim
On VQS-4K test (822 videos), VQ-SAM reaches 26.0 mSTIoU and 29.6 mTIoU, beating every adapted baseline trained on the same split: the best baseline is SAM2Long at 18.6 mSTIoU / 24.4 mTIoU, and plain SAM 2 fine-tuned on VQS-4K gets 12.9 / 13.0.

### Claim Source
Table 3, page 8

### Metric
mSTIoU and mTIoU in % (higher is better), plus Recovery and Success; single runs, no error bars

### Comparison
VQ-SAM vs. 7 adapted VOS methods and 3 adapted VQL methods, all trained on VQS-4K train except training-free REN

### Falsification Criterion
A retrained VQ-SAM (or the released checkpoint) gets mSTIoU on VQS-4K test within about 2 points of SAM2Long (i.e. below ~20.6), or a SAM 2 baseline fine-tuned on VQS-4K train with the same recipe gets close to VQ-SAM's 26.0 mSTIoU.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1088x402 at 0x1CBD1DD7CE0>

### Image Kind
table

### Caption
Table 3: Comparison with current approaches on VQS-4K Tst.

### Arxiv Url
https://arxiv.org/abs/2603.08898

### Openreview Url
https://openreview.net/forum?id=Gx9LtAgUon

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.08898

###  Split
train

---
