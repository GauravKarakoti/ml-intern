# NeurIPS 2026 Papers — Batch 24

## Paper 231
### Arxiv Id
2603.20526

### Title
Does This Gradient Spark Joy?

### Authors
['Ian Osband']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Policy-gradient training computes a backward pass for every sampled action, even though the backward pass costs more than the forward pass and most samples (actions the policy already prefers or already avoids) teach the model little. The Delightful Policy Gradient (DG), from the same author, weights each sample by 'delight', the product of its advantage and its surprisal (negative log-probability), which is available from the forward pass alone. This paper asks whether delight can decide which samples get a backward pass at all, so that most backpropagation can be skipped without hurting learning.

### Method
The Kondo gate computes delight χ = U · (−log π(A|H)) for every sample in the batch from the forward pass, sets a price λ to the (1−ρ)-quantile of delight within the batch, and draws a Bernoulli gate with probability σ((χ − λ)/η). Only samples with gate = 1 get a backward pass, contributing U ∇ log π(A|H) to the update; the others are never differentiated. With target gate rate ρ = 0.03, about 3% of samples are backpropagated. ρ = 1 recovers full DG.

Setting: MNIST as a 10-action contextual bandit. The policy is a two-layer MLP (100 hidden units per layer) with softmax over digits; reward is 1 if the chosen digit equals the label, else 0. All methods use the expected-confidence baseline b = Σ_a π(a) r(a) (= π(y*)), Adam, batch B = 100 drawn with replacement, 10,000 gradient steps (1M forward passes), learning rate swept over {1e-4, 3e-4, 1e-3, 3e-3} (optimum 1e-3 for all). Compared methods: PG (REINFORCE), DG (all samples, delight-weighted) and DG-K (DG with the Kondo gate at ρ = 0.03). The metric is classification error, averaged over 30 seeds.

### Claim
On the MNIST contextual bandit, DG with the Kondo gate at ρ = 0.03 reaches about 2.4% classification error after 1M forward passes while using only about 30k backward passes, below standard policy gradient (about 3.8%, using 1M backward passes) and close to full DG (about 1.8%, 1M backward passes).

### Claim Source
Figure 1, page 3

### Metric
Classification error (lower is better) vs. forward passes and vs. backward passes; mean over 30 seeds, shading is ±1 standard error; values below are read off a log-scale plot and are approximate

### Comparison
DG-K (ρ = 0.03) vs. PG and full DG, same architecture, optimizer, baseline and learning-rate tuning

### Falsification Criterion
Re-running with the stated setup (30 seeds, 1M forward passes), DG-K at ρ = 0.03 does not end with lower error than PG (difference not clearly larger than a few standard errors), or DG-K's final error is more than about twice DG's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x530 at 0x1CBD1E0CD70>

### Image Kind
figure

### Caption
Figure 1: PG, DG, and Kondo gate (DG-K) at ρ = 0.03 on MNIST. (a) The Kondo gate matches DG despite computing 3% of backward passes. (b) It dominates by two orders of magnitude in backward-pass space. Averaged over 30 seeds; shading shows ±1 standard error.

### Arxiv Url
https://arxiv.org/abs/2603.20526

### Openreview Url
https://openreview.net/forum?id=niiWgYRYxH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.20526

###  Split
train

---

## Paper 232
### Arxiv Id
2603.20687

### Title
Neuronal Self-Adaptation Enhances Capacity and Robustness of Representation in Spiking Neural Networks

### Authors
['Zhuobin Yang', 'Liao Yu', 'Yeyao Bao', 'Lv L Fu', 'Daqing Guo', 'Jian Zhang', 'Xiaohong Li', 'Yunliang Zang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Spiking neural networks (SNNs) are trained with surrogate gradients and are usually built from leaky integrate-and-fire (LIF) neurons, which either reset the membrane potential to zero after a spike (hard reset) or subtract the threshold (soft reset). The authors argue that both variants have a limited dynamic range: soft reset carries over residual potential that makes repeated firing easier and amplifies noise, while hard reset throws away history. They propose a neuron with an extra adaptive state, inspired by potassium currents, that damps inputs and deepens the reset after spikes, and claim it improves SNN classification accuracy and noise robustness at little cost.

### Method
KvLIF adds a state K[t] to the LIF neuron (Eq. 16, Algorithm 1): the input current is scaled by (1 - γ·sigmoid(K[t-1])) (synaptic shunting); U[t] = λU[t-1] + shunted input; S[t] = H(U[t] - V_th); K[t] = αK[t-1] + βU[t] + S[t]; and after a spike the membrane is reset by U[t] - S[t]·(V_th + sigmoid(K[t])) (adaptive repolarization). Settings: V_th = 1, λ = 0.5, rectangular surrogate gradient with width 1, α = 0.8, γ = 0.05; β = 0.1 for CIFAR100 per Table 4.

For CIFAR100 the network is a Spiking ResNet-18 with direct encoding (pixels repeated at each time step), random crop with 4-pixel padding, horizontal flip and Cutout, TET loss (λ = 0.05), SGD with lr 0.1, batch 128, weight decay 5e-4, 300 epochs, seed 1000. The baselines LIF-S (soft reset) and LIF-H (hard reset) use the same network and training setup with only the neuron swapped. Table 6 also reports ALIF and adLIF (spike-frequency-adaptation neurons) in the same ResNet-18/T = 4 setting.

### Claim
With a Spiking ResNet-18 on CIFAR100 at T = 4 time steps, replacing LIF neurons with KvLIF raises test accuracy to 77.76% (3-seed mean 77.85 ± 0.15), versus 74.64% for hard-reset LIF and 69.24% for soft-reset LIF (and 75.75% for ALIF in Table 6), a gain of at least 2 points over every matched neuron baseline.

### Claim Source
Table 5, page 15 (appendix E); multi-seed KvLIF value from Table 9 (page 17); ALIF/adLIF from Table 6 (page 16)

### Metric
Top-1 test accuracy (%), higher is better. Table 5 values are single runs (seed 1000), no error bars; Table 9 gives KvLIF mean ± std over 3 seeds; baselines have no reported variance.

### Comparison
KvLIF vs. LIF-S and LIF-H (and ALIF, adLIF from Table 6) in the same Spiking ResNet-18, T = 4, same training recipe; a ReLU ANN (78.31%) is shown for reference

### Falsification Criterion
Retraining Spiking ResNet-18 on CIFAR100 at T = 4 with the authors' recipe, KvLIF's accuracy is not at least ~1.5 points above the better of LIF-H and ALIF (e.g. LIF-H or ALIF reaches ≥76.3% while KvLIF stays near 77.8%, or KvLIF falls to ≤77.2% while ALIF stays near 75.75%), averaged over a few seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=866x683 at 0x1CBD1E0CF50>

### Image Kind
table

### Caption
Table 5: Performance comparison with conventional LIF models.

### Arxiv Url
https://arxiv.org/abs/2603.20687

### Openreview Url
https://openreview.net/forum?id=zcRb4le7TY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.20687

###  Split
train

---

## Paper 233
### Arxiv Id
2603.20826

### Title
Simple Projection-Free Algorithm for Contextual Recommendation with Logarithmic Regret and Robustness

### Authors
['Shinsaku Sakaue']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In contextual recommendation (online inverse linear optimization), a learner sees a feasible action set each round, recommends the action that maximizes its current estimate of a hidden user preference vector, and then observes the action the user actually chose. Regret is the cumulative utility gap between the user's and the learner's actions. The best previous efficient method (Sakaue et al., based on Online Newton Step, ONS) achieves O(d log T) regret but needs a Mahalanobis projection every round, which costs about O(d^3) and is the bottleneck in high-dimensional or kernelized settings.

### Method
CoRectron (Algorithm 1) keeps the cumulative residual ζ_t = Σ_s (x̂_s − x_s) and a preconditioner A_t = λI + Σ_s g_s g_sᵀ with g_s = x̂_s − x_s. Each round it predicts ŵ_t = −A_{t−1}^{-1} ζ_{t−1}, recommends x̂_t ∈ argmax_{x∈X_t} ⟨ŵ_t, x⟩, observes the user action x_t, and updates A and ζ. There is no projection, because rescaling ŵ_t does not change the recommendation, so ŵ_t needs no norm constraint. In the linear contextual model the parameter is a matrix W ∈ R^{n×p} and the residual is g_t = g_t^base z_tᵀ (vectorized, d = np).

Experiment (Appendix H.1, Linear setting): contextual m-out-of-n with n = 10, m = 5, p = 10 (d = 100); actions are {0,1}^n vectors with m ones scaled by 1/√10. Contexts z_t ~ N(0, I_p), projected onto the unit ball; the true utility is u_t = U* z_t with ‖U*‖_F = 1, and the user picks the optimal action. T = 10,000, 10 seeds, all methods see the same sequence. Baselines: ONS on the unit ball with exp-concave surrogate (η_sur = 1/10, γ_ons = 1/2, A_0 = εI, Mahalanobis projection onto the unit ball) and projected OGD on the unit ball. The regularization of each method is swept over c ∈ {1e-3, ..., 1e3}: λ = c·100 for CoRectron, ε = c·100 for ONS, η_OGD = η̄_OGD / c for OGD, with a reference step size η̄_OGD of order 1/√T (see Appendix H.1, page 21). The best final regret over the sweep is compared.

### Claim
In the linear contextual 10-choose-5 setting (n = p = 10, T = 10,000, optimal-action feedback), CoRectron-L's best final cumulative regret over the regularization sweep is 6.351, versus 15.34 for ONS and 15.40 for OGD (each at their best coefficient), i.e. less than half, averaged over 10 seeds.

### Claim Source
Figure 1 (left panel), page 20; 95% CIs in Figure 3, page 22

### Metric
Final cumulative regret R_T at T = 10,000, lower is better; mean over 10 seeds, best value over the 7-point coefficient sweep. Figure 1 has no error bars; Figure 3 shows 95% Student-t confidence bands over seeds for CoRectron-L vs. ONS (visually narrow at the best coefficients).

### Comparison
CoRectron-L vs. ONS (Sakaue et al. 2025 method) and projected OGD, each with its best regularization coefficient, on the same round sequences

### Falsification Criterion
Re-running the Linear setting with 10 seeds and the same coefficient sweep, CoRectron-L's best mean final regret is not clearly below half of the best ONS or best OGD value (e.g. ratio above ~0.6, or overlapping 95% CIs with ONS).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1319x452 at 0x1CBD1E0CFB0>

### Image Kind
figure

### Caption
Figure 1: Overall comparison in the Linear setting. Final regret and runtime over the coefficient grid are shown. All values are means over 10 seeds. In each algorithm block, darker points correspond to smaller c, and c increases from left to right. For final regret, the annotated value is the best over the coefficient sweep.

### Arxiv Url
https://arxiv.org/abs/2603.20826

### Openreview Url
https://openreview.net/forum?id=uGztbZRzrg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.20826

###  Split
train

---

## Paper 234
### Arxiv Id
2603.22241

### Title
MemDLM: Memory-Enhanced DLM Training

### Authors
['Zehua Pei', 'Hui-Ling Zhen', 'Weizhe Lin', 'Sinno Pan', 'Yunhe Wang', 'Mingxuan Yuan', 'Bei Yu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion language models (DLMs) such as LLaDA generate text by iteratively unmasking tokens, but they are trained with a static single-step masked-prediction objective (MDLM) that never shows the model its own progressive denoising trajectory. All context must also be carried through token-space attention, which gets diluted in long contexts. The paper asks whether adding a transient parameter-space memory during training improves long-context retrieval in DLMs, even when that memory is thrown away at inference.

### Method
MemDLM trains with first-order bi-level optimization. For each batch, an inner loop starts from zero-initialized fast-weight LoRA adapters (r=32, alpha=64, on FFN modules of the last 10% of layers) and takes two SGD steps (lr 0.1, per-parameter clipping 1.0): first denoising a noisier state x_tpre (mask ratio 1.5x the anchor's) toward the anchor x_t, then denoising x_t toward the clean x_0. The outer loop then updates the base model's LoRA (r=32, alpha=64, AdamW lr 2e-5, cosine schedule) on the standard weighted MDLM loss at the same anchor x_t, conditioned on the fast weights; fast weights are discarded after each batch. The baseline, Standard MDLM, is exactly the outer loop alone.

Both are instruction-tuned on LongAlpaca (filtered to <=4,096 tokens; prompt tokens unmasked and excluded from the loss) from LLaDA-MoE-7B-A1B-Base loaded in 4-bit, for 5 epochs (960 steps, batch 2 per device on 8 GPUs). 'Train-Only' evaluates the MemDLM-trained model with the inner loop disabled, so at inference it is architecturally identical to the baseline. Evaluation uses lm-evaluation-harness on RULER (Multi-Value, Variable Tracking, Common Words Extraction) at 4K/8K and BABILong at 2K/4K/8K, with single-block generation, one token per denoising step.

### Claim
On LLaDA-MoE-7B-A1B-Base fine-tuned on LongAlpaca, MemDLM training with the inner loop disabled at inference (Train-Only) raises RULER Variable Tracking at 8K from 78.84 to 94.84 and BABILong at 2K from 46.00 to 59.40 compared with Standard MDLM fine-tuning, and is at least as good on all 9 RULER/BABILong settings.

### Claim Source
Table 1, page 5

### Metric
Task accuracy/score (%) on RULER sub-tasks and BABILong, higher is better; single run, no error bars or seeds reported

### Comparison
MemDLM (Train-Only) vs. Standard MDLM, same backbone, data, LoRA configuration, steps and decoding; MemDLM (Train & Inference) also reported

### Falsification Criterion
With matched training budget and decoding, a MemDLM Train-Only model does not beat Standard MDLM on RULER-VT 8K by a margin well beyond seed-to-seed variation (e.g., gap under ~5 points or within the spread of a few seeds), or the BABILong-2K gain disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x361 at 0x1CBD1E0D190>

### Image Kind
table

### Caption
Table 1: Needle-in-a-Haystack results on RULER and BABILong. We report Standard MDLM, MemDLM (Train-Only), and MemDLM (Train & Inference). Bold indicates the best result within each backbone block.

### Arxiv Url
https://arxiv.org/abs/2603.22241

### Openreview Url
https://openreview.net/forum?id=KtZGBbCGLY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.22241

###  Split
train

---

## Paper 235
### Arxiv Id
2603.22327

### Title
Evaluating AI-based Scientific Knowledge Synthesis with Epidemiological Systematic Reviews

### Authors
['Shreyansh Padarha', 'Ryan Othniel Kearns', 'Tristan M Naidoo', 'Lingyi Yang', 'Łukasz Borchmann', 'Piotr Blaszczyk', 'Christian Morgenstern', 'Ruth McCabe', 'Sangeeta Bhatia', 'Philip Torr', 'Jakob Foerster', 'Scott Hale', 'Thomas Rawson', 'Anne Cori', 'Elizaveta Semenova', 'Adam Mahdi']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Systematic literature reviews (SLRs) in infectious-disease epidemiology involve screening thousands of articles against inclusion criteria, then extracting parameters such as reproduction numbers or case-fatality ratios along with their population context. LLMs could speed this up, but the risk is high: a wrongly excluded study is lost for good, and the findings can inform public-health policy. The paper builds AgentSLR, a harness and dataset based on expert annotations from the Pathogen Epidemiology Review Group's (PERG) peer-reviewed reviews of WHO priority pathogens. It is used to score LLMs separately on each SLR stage.

### Method
The released dataset matches 16,248 open-access article records (titles, abstracts, PDFs) across seven pathogens (Marburg, Ebola, Lassa, SARS-CoV-1, Zika, MERS-CoV, Nipah) to PERG's human include/exclude screening labels. In title-and-abstract screening, each article's title and abstract is given to an LLM with a prompt that follows the ScreenPrompt template: study objectives, expert inclusion/exclusion criteria (Appendix H), chain-of-thought instructions and a structured output format. The LLM returns include or exclude.

Five reasoning models are run with the same prompt: gpt-oss-120b, GLM-4.7, DeepSeek-V3.2 and Kimi-K2.5 (open weights, served with vLLM on H200s) and GPT-5.2 (API). Reasoning is set to high where possible, with a 64K-token generation cap. Decisions are scored against PERG labels using precision, recall and macro F1, per pathogen and overall (the mean across pathogens).

### Claim
In title-and-abstract screening against PERG expert labels, Kimi-K2.5 has the highest macro F1 on all 7 pathogens (it ties gpt-oss-120b on Marburg at 0.69) and overall: 0.77, vs. 0.74 for gpt-oss-120b, 0.72 for GLM-4.7, 0.65 for GPT-5.2 and 0.62 for DeepSeek-V3.2. The gap comes from recall: Kimi-K2.5 reaches 0.75, while GPT-5.2 and DeepSeek-V3.2 reach only 0.61 and 0.59 despite similar precision (0.82-0.83).

### Claim Source
Table 13, page 28 (summarised in Figure 2, page 6)

### Metric
Macro F1, precision and recall against PERG include/exclude labels (higher is better); 'Overall' is the mean over 7 pathogens. Single run per model; no seeds or confidence intervals. Figure 2 reports error bars only as std across pathogens.

### Comparison
Kimi-K2.5 vs. gpt-oss-120b, GLM-4.7, GPT-5.2 and DeepSeek-V3.2, all with the same screening prompt, inputs and labels

### Falsification Criterion
Re-running the same prompt on the released data and finding that Kimi-K2.5 is not the top model by overall F1, or loses to some model on several pathogens, or that the recall gap between Kimi-K2.5 (about 0.75) and GPT-5.2/DeepSeek-V3.2 (about 0.60) shrinks to a few points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x488 at 0x1CBD1E0D1F0>

### Image Kind
table

### Caption
Table 13: Title and abstract screening metrics across LLMs. Green and Red denote the best- and worst-performing pathogens for each model (in terms of F1 score). Bold indicates the best-performing model for each pathogen, and Underline indicates the second-best. P = precision; R = recall; F1 = F1-Score.

### Arxiv Url
https://arxiv.org/abs/2603.22327

### Openreview Url
https://openreview.net/forum?id=8HqJ3tXDtH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.22327

###  Split
train

---

## Paper 236
### Arxiv Id
2603.22570

### Title
CanViT: Toward Active-Vision Foundation Models

### Authors
['Yohaï-Eliel BERREBY', 'Sabrina Du', 'Audrey Durand', 'B. S Krishna']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Active vision models perceive a scene through a sequence of small, localized glimpses, as human eye movements do, instead of processing the whole image at once. Such models have lagged far behind passive vision encoders, especially on dense prediction: prior active models reach only about 25-28% mIoU on ADE20K segmentation. The paper proposes a general-purpose, policy-agnostic active-vision foundation model whose output resolution is decoupled from its low-resolution glimpse input, and asks whether this decoupling helps even in the single-glimpse (passive) case.

### Method
CanViT-B is a ViT-B/16 backbone that processes 128x128 px glimpses (8x8 patches) and interacts with a persistent scene-wide latent grid, the canvas, through 'Canvas Attention' read/write cross-attention layers (QKVO projections only on the glimpse side; no MLPs or self-attention on canvas tokens). Glimpse and canvas tokens share scene-relative 2D RoPE. The canvas grid size can be set at inference time. CanViT-B is pretrained from scratch on 13.2M ImageNet-21k images (512 px) for 2M steps by regressing frozen DINOv3 ViT-B/16 patch and CLS features of the full 512 px scene, using linear heads on the canvas, from glimpse sequences (per scene, one rollout that starts with the full-scene viewpoint and then samples random viewpoints, plus one fully random rollout; mean length 4; 32x32 canvas).

For the claim, the model is frozen and evaluated with a single full-scene glimpse (t = 0, viewpoint (0,0,1)) of a 512x512-resized ADE20K image, i.e. the whole scene downsampled to 128 px. A linear segmentation probe (LayerNorm, then dropout 0.1, BatchNorm, 1x1 conv; 40k AdamW steps, lr 3e-4, batch 16, scale-jittered 512 px crops and flips) is trained on canvas patches, with one probe per canvas grid size. During CanViT probe training, glimpse viewpoints are drawn i.i.d. at random (R-IID) over T = 10 timesteps, not only from the t = 0 full-scene view. The baseline is the frozen DINOv3 ViT-B/16 teacher with the same head on its patch features (without the extra LayerNorm, because its features are already layer-normalized), evaluated at input resolutions of 128-512 px (one probe per resolution). mIoU is computed on the ADE20K validation set with images resized to 512x512 for both models.

### Claim
On ADE20K semantic segmentation with frozen features and linear probes, a single 128 px full-scene glimpse into CanViT-B with a 32x32 canvas reaches 38.5% mIoU at 15.8 GFLOPs, above its DINOv3 ViT-B/16 teacher at the same 128 px input (28.8%, 12.0 GFLOPs) and at a higher-FLOP 160 px input (33.2%, 18.4 GFLOPs).

### Claim Source
Table 9 (Appendix D.5), page 25; summarized in Figure 5A/C and the abstract

### Metric
ADE20K validation mIoU (%), higher is better; single deterministic evaluation, no error bars or seeds reported for this table

### Comparison
Frozen CanViT-B (t = 0, 128 px full-scene glimpse, 32x32 canvas) vs. frozen DINOv3 ViT-B/16 at 128 px (input-matched) and at 144/160 px (FLOP-matched or more FLOPs), all with independently trained linear probes

### Falsification Criterion
With the released CanViT-B checkpoint and a re-trained linear probe, single-glimpse 32x32-canvas mIoU is not clearly above (by, say, >3 points) DINOv3 ViT-B/16 at 160 px input under the same probe recipe and 512x512 evaluation, or is not above DINOv3 ViT-B/16 at 128 px.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1091 at 0x1CBD1E0D2E0>

### Image Kind
table

### Caption
Table 9: Passive-vision comparison: ADE20K mIoU at t = 0 (single full-scene glimpse). CanViT-B vs. DINOv3 ViT-B/16 and ViT-S/16 at various input and output resolutions. All models use frozen features with a linear segmentation probe.

### Arxiv Url
https://arxiv.org/abs/2603.22570

### Openreview Url
https://openreview.net/forum?id=cnV9GA4pKU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.22570

###  Split
train

---

## Paper 237
### Arxiv Id
2603.23433

### Title
Mecha-nudges for Machines

### Authors
['Giulio Frey', 'Kawin Ethayarajh']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
As AI agents start to browse, recommend and buy on behalf of people, the environments they act in (product pages, listings, documents) may adapt to influence them. The paper calls such changes 'mecha-nudges': changes to how choices are presented that systematically steer AI agents without materially degrading the environment for humans. To measure them on a common scale, it uses V-usable information, an observer-relative version of Shannon information. The empirical question is whether this is already happening on a real marketplace, here Etsy after the release of ChatGPT.

### Method
About 1.06M pre-ChatGPT (before Nov 30, 2022) and 5.0M post-ChatGPT USD-priced Etsy listings are scraped (Bright Data, Nov 2025 snapshot); the main experiment uniformly samples about 500K listings per period and splits each 80/10/10. GPT-5-mini is shown each listing's title and description with the 'Selective Curator' prompt (V4) and forced via a JSON enum to answer SELECT or PASS; this label is Z_M. Each period is subsampled to equal SELECT/PASS counts (about 154K pre, 45K post).

For each period, Llama-3.1-8B-Instruct is LoRA-fine-tuned twice: a content model g' that predicts Z_M from the listing text, and a null model g that sees an empty input (lr 2e-4, effective batch 768, 3 epochs, best validation checkpoint). Pointwise V-information on each held-out test listing is PVI = log2 g'[x](y) - log2 g[empty](y). PVI is then regressed by OLS on a post-ChatGPT indicator (PVI_i = alpha + beta * after_i); beta is the claimed change in machine-usable information. Two placebos run through the same pipeline: (i) pre-period listings rewritten by GPT-5-mini ('Etsy listing optimizer' prompt) vs. the original pre-period listings, and (ii) DailyMed FDA drug labels pre vs. post Nov 30, 2022 with a prescribing prompt.

### Claim
With GPT-5-mini SELECT/PASS labels and Llama-3.1-8B-Instruct content/null models, Etsy listings created after ChatGPT's release carry 0.143 (SE 0.015) more bits of machine-usable information than pre-release listings (pre-period mean PVI 0.645), while LLM-rephrasing pre-period listings raises PVI by only 0.018 (SE 0.008) and DailyMed drug labels show 0.003 (SE 0.016).

### Claim Source
Table 10, page 21 (also Figure 3, page 8, and Table 1, page 15)

### Metric
OLS coefficient on the post-period indicator in a regression of held-out per-listing PVI (bits); higher = more machine-usable information. Values in parentheses are classical OLS standard errors (the paper reports HC0-HC3 robust SEs are nearly identical). The paper also reports that 5 training seeds give no significant difference in the estimated effect (ANOVA p = 0.853), but no per-seed spread.

### Comparison
Etsy post- vs. pre-ChatGPT listings, compared with two placebos run through the same pipeline: LLM-rephrased vs. original pre-period listings, and DailyMed drug labels post vs. pre.

### Falsification Criterion
Re-running the pipeline on a comparable sample of Etsy listings gives a post-ChatGPT coefficient whose 95% CI includes zero, or one that is not clearly larger than the rephrasing placebo (e.g. below about 0.05 bits).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x555 at 0x1CBD1E0D3D0>

### Image Kind
table

### Caption
Table 10: Baseline and Placebo Tests. OLS regression results for the three main experiments. Column (1): Etsy product listings, SELECT/PASS tokens, balanced dataset (baseline). Column (2): LLM-rephrased pre-period listings vs. original pre-period listings; after denotes 'after rephrasing' in this context. Column (3): DailyMed pharmaceutical drug labels from the pre- and post-periods, GPT-5-mini labeling, class-balanced dataset.

### Arxiv Url
https://arxiv.org/abs/2603.23433

### Openreview Url
https://openreview.net/forum?id=1GN874s1AI

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.23433

###  Split
train

---

## Paper 238
### Arxiv Id
2603.24517

### Title
AVO: Agentic Variation Operators for Autonomous Evolutionary Search

### Authors
['Terry Chen', 'Zhifan Ye', 'Bing Xu', 'Zihao Ye', 'Timmy Liu', 'Ali Hassani', 'Tianqi Chen', 'Andrew Kerr', 'Haicheng Wu', 'Vedaanta Agarwalla', 'Fengzhe Zhou', 'Shangda Li', 'Yang Xu', 'Yu-Jung Chen', 'Hanfeng Chen', 'Aditya Kane', 'Ronny Krashinsky', 'Ming-Yu Liu', 'Vinod Grover', 'Luis Ceze', 'Roger Bringmann', 'John Tran', 'Wei Liu', 'Feng Xie', 'Michael Lightstone', 'Humphrey Shi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Attention is the central GPU kernel in Transformers, and on NVIDIA Blackwell (B200) GPUs the best implementations, FlashAttention-4 (FA4) and NVIDIA's closed-source cuDNN, took months of expert hand-tuning. LLM-driven evolutionary search systems such as FunSearch and AlphaEvolve limit the LLM to generating candidates inside a fixed sample-generate-evaluate pipeline. The paper asks whether making an autonomous coding agent the whole variation operator, with the ability to read documentation, profile, debug and revise, can produce kernels that beat these expert implementations.

### Method
AVO replaces Vary(P) = Generate(Sample(P)) with a single agent run Agent(P, K, f). P is the lineage of earlier kernels and their scores, K is a knowledge base (CUDA/PTX docs, Blackwell specs, FA4 source), and f scores correctness against a reference and throughput in TFLOPS on each benchmark configuration. The paper studies a single lineage. A new version is committed only if it passes correctness and matches or beats the best score so far, and a supervisor agent steps in when progress stalls. A 7-day run with an internal general-purpose coding agent produced 40 committed versions of a CUDA/inline-PTX multi-head attention (MHA) forward kernel.

Benchmark: forward prefill, head dim 128, 16 heads, BF16, sequence lengths 4K/8K/16K/32K with batch size set so the total is 32K tokens (bs 8/4/2/1), causal and non-causal. Baselines are cuDNN 9.19.1 and FA4 (official implementation, commit 71bf77c). All are timed on B200 with CUDA 13.1 and PyTorch 2.10.0, using the FA4 repo's benchmark_attn.py with FA4's warm-up and repeat settings, over 10 runs (mean and std).

### Claim
On causal BF16 MHA forward prefill on a B200 (head dim 128, 16 heads, 32K total tokens), the AVO-evolved kernel beats FlashAttention-4 at every tested sequence length: 1392 vs. 1259 TFLOPS at 4K (+10.5%), 1482 vs. 1412 at 8K (+5.0%), 1582 vs. 1502 at 16K, and 1637 vs. 1550 at 32K. It also matches or beats cuDNN (1344/1477/1551/1590).

### Claim Source
Figure 3 (right panel), page 6

### Metric
Forward throughput in TFLOPS, higher is better; bars are means over 10 runs with error bars = std over the 10 runs (the std bars are visually tiny for causal); values are the bar labels printed on the figure

### Comparison
AVO evolved kernel vs. FlashAttention-4 (commit 71bf77c) and cuDNN 9.19.1, same GPU and timing script

### Falsification Criterion
On a B200 with the same configs and FA4 timing script, the AVO kernel's causal throughput is not clearly above FA4's (e.g. under ~3% faster at 4K or 32K), or not at least on par with cuDNN at any of the four sequence lengths.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x508 at 0x1CBD1E0D610>

### Image Kind
figure

### Caption
Figure 3: Multi-head attention forward-pass prefilling throughput (TFLOPS) on NVIDIA B200 with head dimension 128, 16 heads, and BF16 precision. Batch size and sequence length are varied with a fixed total of 32k tokens.

### Arxiv Url
https://arxiv.org/abs/2603.24517

### Openreview Url
https://openreview.net/forum?id=MFTuhhh6v1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.24517

###  Split
train

---

## Paper 239
### Arxiv Id
2603.24755

### Title
SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks

### Authors
['Gabriel Orlanski', 'Devjeet R Roy', 'Alexander Yun', 'Changho Shin', 'Alex Gu', 'Albert Ge', 'Dyah Adila', 'Nicholas Roberts', 'Frederic Sala', 'Aws Albarghouthi']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Most coding-agent benchmarks score a single attempt against a fixed specification, so they cannot show whether an agent's early design decisions make later extensions harder. SlopCodeBench gives an agent a sequence of evolving specifications (36 problems, 196 checkpoints) and has it extend its own previous workspace each time, with hidden tests. Besides correctness, it tracks two static code-quality measures, verbosity and structural erosion, to test whether agent code accumulates 'slop' as it is extended, and how that compares with human-maintained code.

### Method
Structural erosion: each callable f gets mass(f) = CC(f) × sqrt(SLOC(f)) (CC = cyclomatic complexity, as computed by Radon-style tooling); erosion is the share of total mass held by callables with CC > 10. Verbosity: the fraction of lines of code that are either flagged by any of 137 ast-grep rules for wasteful patterns or are structural clone lines, |flagged ∪ clone| / LOC, in [0, 1]. Both are computed on each checkpoint's workspace regardless of test outcome.

Agents (15 models in their native CLI harnesses: Claude Code, Codex CLI, Cursor CLI, Kimi CLI, OpenCode) run each checkpoint in a fresh Docker container with only the working directory carried forward, a 2-hour limit, and the minimal 'just-solve' prompt. The human panel is 473 Python repositories stratified by GitHub stars (Hobby <100, Niche 100-1k, Established 1-10k, Major >=10k); the same two metrics are computed on each repository's most recent (HEAD) commit. Table 2 compares the human HEAD snapshots with 2869 agent checkpoints pooled across runs.

### Claim
Agent-written code on SlopCodeBench has mean verbosity 0.44 ± 0.18 and erosion 0.68 ± 0.20 over 2869 checkpoints, versus 0.19 ± 0.11 and 0.34 ± 0.22 at HEAD for 473 human-maintained Python repositories (2.3× and 2.0× higher), and every star tier of human repositories stays at or below 0.21 verbosity and 0.37 erosion.

### Claim Source
Table 2, page 8

### Metric
Verbosity and structural erosion, both fractions in [0, 1], lower is better; ± is the standard deviation across repositories or agent checkpoints (per-sample spread), not across seeds

### Comparison
Agent checkpoints (pooled over models, just-solve prompt) vs. HEAD snapshots of 473 open-source Python repositories, overall and by GitHub-star tier

### Falsification Criterion
Computing the paper's verbosity and erosion metrics on (a) a sample of the human repositories at HEAD and (b) the checkpoints from an agent run on SlopCodeBench gives agent means that are not clearly above human means (e.g., agent verbosity below ~0.30 or erosion below ~0.50 while human means stay near 0.19 / 0.34), or the agent/human ratio falls well below 2× on either metric.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x288 at 0x1CBD1E0D670>

### Image Kind
table

### Caption
Table 2: Verbosity and erosion at HEAD commit, by GitHub-star tier and against agent checkpoints.

### Arxiv Url
https://arxiv.org/abs/2603.24755

### Openreview Url
https://openreview.net/forum?id=xxD8UZjGl8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.24755

###  Split
train

---

## Paper 240
### Arxiv Id
2603.25342

### Title
From Intent to Evidence: A Categorical Approach for Structural Evaluation of Deep Research Agents

### Authors
['Shuoling Liu', 'Zhiquan Tan', 'Kun Yi', 'Hui Wu', 'Yihan Li', 'Jiangpeng Yan', 'Liyuan Chen', 'Kai Chen', 'Qiang Yang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Deep research agents (LLM systems that search the web, read sources and write evidence-based answers) are usually evaluated with broad report-quality or single-answer benchmarks, which do not say which part of the pipeline fails. This paper models deep research with category theory: a Search Functor maps a question's dependency structure to retrieved evidence, and a Reasoning Functor maps evidence to logical conclusions, with hallucination defined as asserting an implication with no evidentiary pre-image and the final report defined as a colimit. From this it builds a 296-question bilingual benchmark of four task types (multi-hop chains, pullback-style cross-source verification, re-ordering of retrieved data, and Yoneda-style rejection of false premises) and proposes two agent modules motivated by the theory.

### Method
The authors build an API-based deep research agent with a coordinator and researcher sub-agents (web search, page reading, PDF parsing), conservative parallelism and a reflection step after each action. 'Tracked search' writes every query, timestamp, returned snippets and URLs into a per-task evidence file so retrieval history is preserved across sub-questions. 'Category tools' add two steps between evidence collection and the final answer: a pullback-style verifier that keeps only facts on which two partially overlapping sources agree about the same object, and a colimit-style synthesizer that merges verified fragments while preserving provenance and downgrading ungrounded claims.

The ablation compares 'tracked search' against 'tracked search + category tools' with the same backbone (GPT-5 or Grok-4.1-fast), on DeepResearchBench and on the authors' 296-question benchmark. On the benchmark each question is scored binary (0/1) by GPT-5 as a judge against predefined rubrics, followed by manual review by domain experts; the reported number is the average accuracy (%).

### Claim
With a GPT-5 backbone, adding category tools (pullback verifier + colimit synthesizer) to a tracked-search agent raises accuracy on the paper's 296-question structural benchmark from 10.48% to 13.29% (+2.81) and on DeepResearchBench from 45.68% to 47.53%; with Grok-4.1-fast the gains are smaller (10.82% to 11.84%, 40.94% to 42.40%).

### Claim Source
Figure 6, page 15

### Metric
Accuracy (%), higher is better; binary per-question scoring by GPT-5 judge with human verification on the paper's benchmark; DeepResearchBench uses its own scoring. Single run, no error bars, seeds or confidence intervals reported.

### Comparison
API agent with tracked search vs. the same agent with tracked search + category tools, for GPT-5 and Grok-4.1-fast backbones (closed-source Grok Deep Research and OpenAI Deep Research shown for reference, not matched)

### Falsification Criterion
Re-running both GPT-5 variants on the same benchmark (ideally several runs), the category-tools variant does not score higher than tracked search alone, or the difference is within run-to-run variation of the same configuration.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x616 at 0x1CBD1E0D880>

### Image Kind
figure

### Caption
Figure 6: Performance comparison between DeepResearchBench and our benchmark. Grok Deep Research and OpenAI Deep Research are closed-source end-to-end products; the remaining systems are our API-based implementations. Brackets indicate the gains from adding category tools on top of tracked search.

### Arxiv Url
https://arxiv.org/abs/2603.25342

### Openreview Url
https://openreview.net/forum?id=I6Icjutm2f

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.25342

###  Split
train

---
