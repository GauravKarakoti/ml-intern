# NeurIPS 2026 Papers — Batch 26

## Paper 251
### Arxiv Id
2604.00523

### Title
Lipschitz Dueling Bandits over Continuous Action Spaces

### Authors
['Mudit Sharma', 'Shweta Jain', 'Vaneet Aggarwal', 'Ganesh Ghalme']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In dueling bandits, a learner repeatedly picks two actions and sees only a noisy preference between them, never a numeric reward. This fits settings such as tuning a recommender or an experimental design from human pairwise judgments. Existing continuous-action dueling methods assume convex utilities and use local descent. Lipschitz (zooming-style) bandit algorithms exploit smoothness to focus sampling near the optimum, but they rely on scalar rewards that are comparable across regions, which pairwise feedback does not provide. The paper asks whether Lipschitz structure can be exploited under purely comparative feedback, giving regret that depends on the zooming dimension instead of on a fixed discretization.

### Method
ARC-DuelLi (Anchored Recursive Comparisons for dueling Lipschitz bandits) runs in rounds m = 1..B on X = [0,1]^d, with B = ceil(log2(T)/(d_z+2)) + 1. Each round fixes a reference arm X^{m-1}, and every duel in that round is played against it, so empirical preference gaps are comparable across regions. Within a round, the algorithm does a depth-first recursion over a dyadic cube partition with edge r_h = 2^{-h+1}. In each cube it samples n_h = 16 log(T/δ)/r_h^2 uniform arms and duels each against the reference. A cube is eliminated if (previous best gap) minus (its empirical gap) exceeds 2 r_h (1 + Γ), where Γ is the transfer-function Lipschitz constant; otherwise it is split into 2^d subcubes until depth h = m. The next reference arm is drawn from the best terminal cube, and its gap is re-estimated with n_m extra duels. After the last round, the final reference arm is played for the rest of the horizon.

Experiment (Section 7): d = 2, utility μ(x) = 1 − (2/3)||x − x1|| − (1/3)||x − x2|| with x1 = (0.3, 0.1) (the optimum) and x2 = (0.9, 0.9). Duel outcomes follow a logistic transfer of the utility difference, d_z = 0, horizon T = 10^8, 50 independent runs, and the initial reference arm is fixed at (0.9, 0.9). The baseline uniformly discretizes X into a grid with cube radius r = 2^{-m+1}, "matching the resolution used in ARC-DuelLi for the same depth parameter m", treats each cube as an arm, and runs Interleaved Filter (Yue et al., 2012). The metric is cumulative dueling regret (sum of the preference gaps of both played arms relative to x*).

### Claim
On the 2-D synthetic Lipschitz dueling instance with a logistic transfer and T = 10^8 duels (mean over 50 runs, initial reference (0.9, 0.9)), ARC-DuelLi's cumulative regret at T is about 2.15 × 10^6, versus about 4.0 × 10^6 for Interleaved Filter on a uniform discretization: roughly half. ARC-DuelLi's curve bends below the baseline's, which stays close to linear.

### Claim Source
Figure 1c, page 9

### Metric
Cumulative dueling regret (lower is better) vs. number of duels. Solid curves are means over 50 runs; shaded bands are ±1 std over runs (the bands are visibly narrow, roughly ±0.05 × 10^6 for the baseline at T). Values are read off the plot.

### Comparison
ARC-DuelLi vs. uniform grid discretization + Interleaved Filter, same instance, same horizon

### Falsification Criterion
A faithful reimplementation on the same instance gives ARC-DuelLi cumulative regret at T = 10^8 that is not clearly below the uniform-discretization Interleaved Filter baseline (e.g. a ratio above ~0.8, or overlapping ±1 std bands), or ARC-DuelLi's regret curve does not bend sublinearly while the baseline's stays close to linear.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1313x511 at 0x1CBD1E0E480>

### Image Kind
figure

### Caption
Figure 1: Performance of ARC-DuelLi over 50 runs. (a) Final reference arms concentrate near the optimal arm. (b) Decay of the gap Δ(x*, X^m) across rounds, showing convergence of the reference arm. (c) Cumulative regret compared against a uniform discretization baseline (Interleaved Filter). The solid curves denote averages over runs, and the shaded regions represent ±1 standard deviation.

### Arxiv Url
https://arxiv.org/abs/2604.00523

### Openreview Url
https://openreview.net/forum?id=LCU19fa0gS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.00523

###  Split
train

---

## Paper 252
### Arxiv Id
2604.00853

### Title
MotionGrounder: Grounded Multi-Object Motion Transfer via Diffusion Transformer

### Authors
['Samuel Teodoro', 'Yun Chen', 'Agus Gunawan', 'Soo Ye Kim', 'Jihyong Oh', 'Munchurl Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Text-guided motion transfer generates a new video from a text caption while copying the motion of a reference video. Recent training-free methods built on diffusion transformers (DiTs) such as CogVideoX get good visual quality but handle a scene as a single object: when the reference video contains several moving objects, the generated objects are often placed in the wrong location, assigned the wrong object's motion, duplicated or dropped. Multi-object scenes are common in real videos, so grounding each object in the caption to the correct spatial region and motion matters for controllable video generation.

### Method
MotionGrounder is a training-free, inference-time optimization on top of CogVideoX-5B. Given a source video, its object masks, a global target caption and one sub-caption per object, it optimizes the noisy latent during the first 30% of 50 denoising steps (5 Adam steps per denoising step, learning rate decayed linearly from 0.002 to 0.001) with two losses. The Flow-based Motion Signal (FMS) loss computes GMFlow optical flow on J=F/4 sampled source frames, builds latent-resolution patch trajectories (allowing duplicated trajectories), and matches these displacements to attention-weighted displacements from cross-frame attention at transformer block 20 (temperature 2). The Object-Caption Alignment Loss (OCAL) takes the text-to-video and video-to-text 3D attention for each object's caption tokens at block 10, repeats it 4x in time to match the masks, and maximizes attention inside the object's mask while suppressing it outside, with a size-aware weight. Total loss = 1.25*L_FMS + 1.00*L_OCAL.

Evaluation uses 52 high-motion single- and multi-object videos (19 DAVIS, 29 YouTube-VOS, 4 from ConMo), 24 frames at 480x720, each with three target caption types (Caption, Subject, Scene) generated with CogVLM2 and GPT-5. Baselines DMT, MOFT, MotionClone, ConMo and DiTFlow are all adapted to CogVideoX-5B with the same step and optimization schedule. Metrics include IoU between source and generated object regions and the proposed Object Grounding Score (OGS = per-object, per-frame IoU x local CLIP similarity between the cropped generated object and its caption, averaged over objects and frames).

### Claim
Averaged over all three prompt settings (All) on the 52-video benchmark with a CogVideoX-5B backbone, MotionGrounder reaches OGS 0.0671 and IoU 0.2371, above every baseline; the strongest baseline on both is MotionClone (OGS 0.0581, IoU 0.2061), and the closest DiT method, DiTFlow, gets OGS 0.0520 and IoU 0.1868.

### Claim Source
Table 2, page 7

### Metric
Object Grounding Score (OGS; per-object, per-frame box IoU x local CLIP similarity, averaged) and IoU between the source object box (from its ground-truth mask) and the Grounding DINO box of the generated object; higher is better; single values, no ± or seeds reported

### Comparison
MotionGrounder vs. DMT, MOFT, MotionClone, ConMo and DiTFlow, all on CogVideoX-5B with 50 denoising steps and the same optimization schedule

### Falsification Criterion
Re-running MotionGrounder and MotionClone (or DiTFlow) on the same videos and captions gives an OGS or IoU (All setting) for MotionGrounder that is not higher than the baseline's, or the gap shrinks to within run-to-run variation across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1383x527 at 0x1CBD1E0E5A0>

### Image Kind
table

### Caption
Table 2. Quantitative comparison. We compare MotionGrounder across three settings, Caption, Subject, and Scene, against five baselines. We achieve the strongest performance across all scenarios, attaining the best and second best results on the majority of metrics. Best results are in bold and second best are underlined.

### Arxiv Url
https://arxiv.org/abs/2604.00853

### Openreview Url
https://openreview.net/forum?id=LIXr6DYzVA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.00853

###  Split
train

---

## Paper 253
### Arxiv Id
2604.01342

### Title
Massively Parallel Exact Inference for Hawkes Processes

### Authors
['Ahmer Raza', 'Hudson Smith']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multivariate Hawkes processes model self- and mutually-exciting event sequences (finance, seismology, social media, crime). Exact maximum likelihood estimation naively costs O(N^2) in the number of events. For exponential kernels a classical recurrence brings this down to O(N), but the recurrence is sequential and cannot use GPU parallelism. As a result, exact fits of the standard model have been limited to fairly small event sequences, and scalable alternatives rely on approximations, low-rank structure or sparsity assumptions.

### Method
The per-kernel excitation state R_i^k (an M-vector) follows the affine recurrence R_i = e^{-γ_k Δt_i} R_{i-1} + e^{-γ_k Δt_i} α_{:,m_{i-1},k}. If the state is augmented with a constant 1, each step becomes a multiplication by an (M+1)x(M+1) matrix [[s I, v],[0, 1]]. Products of such matrices stay in the same form, with (s_A, v_A) ⊙ (s_B, v_B) = (s_A s_B, s_A v_B + v_A), so each product costs O(M) and the whole sequence of states can be computed with a Blelloch parallel prefix scan in about O(KMN/P) time. Gradients for α and γ are derived by hand as two more affine recurrences (states K and L) that use the same scan, which avoids PyTorch autograd going through the scan graph. Events are split into batches that pass only the final state from one batch to the next, so peak memory stays constant and the likelihood remains exact.

For the comparison in Section 4.2, synthetic data come from a hub-and-spoke network (γ = 1.5, one row of A set to 0.1, hub base rate 0.1), with M from 125 to 2000, K = 3 kernels with learned decay rates, and N = 2^10 to 2^26. Fits use float32, Adam with lr 0.1, l1 weight 0.01 and hinge h = 0.05, run for 1000 epochs, with a 24-hour limit per run. The implementations compared are: naive O(N^2) direct summation (GPU); the sequential recurrence on GPU and on 64 cores of a Xeon Platinum 8580; the prefix scan with PyTorch autograd gradients (GPU); and the full method (prefix scan with manual gradients and batching, on an A100 80GB). The metric is average time per epoch, with peak memory as a secondary metric.

### Claim
On synthetic hub-and-spoke Hawkes data (K = 3), the prefix-scan method with manual gradients on an A100 is about 100x faster per epoch than the sequential O(N) recurrence on a 64-core CPU (about 0.45 s vs. about 45 s at N ≈ 2.6×10^5). It is about 7x faster than the same scan with autograd gradients (about 1 s vs. about 7 s at N ≈ 5×10^5), and it is the only implementation that scales to N ≈ 3.4×10^7 within the 24-hour limit and 80 GiB of memory.

### Claim Source
Figure 2, page 7

### Metric
Average wall-clock time per training epoch in seconds, lower is better (peak GPU memory in GiB shown alongside). No error bars or repeat counts are reported. The values below are read off a log-log plot and are approximate.

### Comparison
Prefix scan with manual gradients and batching (GPU) vs. sequential recurrence (64-core CPU and GPU), prefix scan with PyTorch autograd (GPU), and the naive O(N^2) sum (GPU), on the same synthetic sequences for 1000 epochs

### Falsification Criterion
Using the released code on a comparable GPU, the prefix-scan method is less than about 10x faster per epoch than a well-implemented sequential recurrence on a multicore CPU at N ≈ 10^5 to 3×10^5. A refutation also holds if the method fails to fit N ≳ 10^7 events with bounded memory, or if its intensities or gradients differ from the sequential recurrence by more than float32 round-off (Appendix D reports a maximum relative error below 10^-5 for intensities and below 10^-4 for gradients).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x675 at 0x1CBD1E0E600>

### Image Kind
figure

### Caption
Figure 2: Comparison between our method (black) and other implementations of the intensity computation. The red dotted lines indicate the 24-hour walltime limit (86.4 seconds per epoch for 1000 epochs) and the maximum available memory (80 GiB), respectively. Crosses indicate that the next run either ran out of memory or exceeded 24 hours.

### Arxiv Url
https://arxiv.org/abs/2604.01342

### Openreview Url
https://openreview.net/forum?id=6yoruSsZzc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.01342

###  Split
train

---

## Paper 254
### Arxiv Id
2604.01904

### Title
Combating Data Laundering in LLM Training

### Authors
['Muxing Li', 'Zesheng Ye', 'Sharon Li', 'Feng Liu']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Membership-inference style detectors (Loss, Zlib, Min-K, Ref, Recall) let a data owner check whether an LLM was trained on their texts by comparing the model's loss or confidence on those texts against held-out texts. The paper points out that a model provider can 'launder' data by rewriting it with an LLM (e.g. into a lyrical or FAQ style) before training. The model then memorizes the rewrites rather than the originals, and detectors queried with the originals fall to near chance (Table 1: Loss AUC 1.000 on originals-trained Llama-2 vs. 0.539 when it was trained on lyrical rewrites). The question is whether an auditor without knowledge of the laundering prompt can restore detection.

### Method
Simulated laundering: 200 non-member samples from MIMIR-Wikipedia are rewritten by GPT-4o with a hidden laundering prompt. Pythia-6.9B is LoRA fine-tuned (r=8, alpha=32, 30 epochs, lr 4e-4, grad accumulation 25, weight decay 0.1) on 100 of the rewrites; the other 100 are non-members. The auditor sees only the 200 original texts, black-box access to the fine-tuned model, and an auxiliary LLM (GPT-4o). Outside-register prompts are 10 GPT-5-generated laundering prompts (slide bullets, Facebook post, poem, tutorial, business email, scientific abstract, product description, travel blog, lecture transcript, smoother transitions; Appendix Table 11) chosen to lie outside SDR's 23-register taxonomy.

SDR (Synthesis Data Reversion) searches for a rewriting prompt in two stages. Stage 1 asks the auxiliary LLM for a standard rewriting prompt and an opening-sentence template for each of 23 registers, scores each register by the target model's average max next-token probability when continuing register-styled openings, keeps the top 5, and picks the one whose full rewrites give the best detector performance. Stage 2 iteratively (K=10 iterations) proposes prompt edits by comparing auxiliary rewrites with the target model's continuations of their first sentence, and accepts an edit only if detector performance improves. The final prompt rewrites all 200 originals, and the unchanged off-the-shelf detector is run on those rewrites. The baseline is the same detector run on the 200 originals.

### Claim
On Pythia-6.9B LoRA fine-tuned on GPT-4o-laundered MIMIR-Wikipedia, averaged over 10 outside-register laundering prompts, querying with SDR-rewritten texts instead of the originals raises Loss-detector AUC from 62.7% to 75.5% (TPR@5% 9.2% to 22.9%), and Min-K AUC from 64.2% to 73.6%.

### Claim Source
Table 2, page 8 (per-prompt AUCs in Appendix H, Table 14, page 23)

### Metric
AUC, ASR (best balanced-accuracy threshold) and TPR at 5% FPR for separating the 100 trained-on vs. 100 held-out texts; higher is better. Each cell is an average over laundering prompts (23 inside, 10 outside), from single runs; no seeds, standard deviations or confidence intervals are reported.

### Comparison
Each detector (Recall, Loss, Ref, Zlib, Min-K) queried with original texts vs. the same detector queried with SDR-rewritten texts, on the same fine-tuned target model.

### Falsification Criterion
Re-running the outside-register setting, the average Loss AUC with SDR-rewritten queries is not clearly higher than with original queries (e.g. a gain under about 5 AUC points), or SDR fails to beat the originals on most of the 10 prompts.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1347x616 at 0x1CBD1E0E780>

### Image Kind
table

### Caption
Table 2 | The average performance of each unauthorized training data detection method across data synthesized from different inside and outside laundering processes. The experiment is conducted on Pythia-6.9B (Biderman et al., 2023), fine-tuned on Wikipedia synthesis. The results for each prompt are provided in Appendix H. We report the additional TPR@1% results in Appendix O.

### Arxiv Url
https://arxiv.org/abs/2604.01904

### Openreview Url
https://openreview.net/forum?id=41V90qR5dA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.01904

###  Split
train

---

## Paper 255
### Arxiv Id
2604.02560

### Title
Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models

### Authors
['Liran Ringel', 'Ameen Ali', 'Yaniv Romano']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Discrete (masked) diffusion language models such as Dream-7B generate text by repeatedly unmasking positions of a masked sequence, and they can go faster by unmasking several positions per forward pass. Tokens unmasked in the same step are sampled independently from their per-position marginals rather than from the joint distribution, so output quality drops when those tokens depend on each other (e.g. both sides of "1 + _ = _"). Common strategies pick tokens by confidence (entropy, top-1 probability) or by stability across steps (KLASS) and ignore dependencies between tokens, so a cheap way to choose which tokens can safely be unmasked together would let models decode faster without losing accuracy.

### Method
DEMASK attaches a small dependency predictor (~26M parameters) to the final hidden states of the frozen Dream-7B backbone. For masked positions i, j it predicts D̂_ij = sigmoid(h_i W_Q (h_j W_K)^T / sqrt(d)), an estimate of the expected total-variation change in position i's predictive distribution when position j is revealed. It is trained with MSE against exact pairwise TV values computed with |M|+1 backbone forward passes per sample on 100K Tulu-3 SFT responses (5 random masks each, about 500K examples).

At each decoding step, one forward pass gives token probabilities and D̂. A greedy routine starts from the left-most masked position, keeps only candidates whose top-1 probability is above γ, and repeatedly adds the candidate with the smallest summed dependency on the already selected set until the accumulated dependency would exceed τ. The selected positions are then sampled in parallel. Hyperparameters were grid-searched on GSM8K (DEMASK τ=0.04, γ=0.9; KLASS KL threshold 0.0003, confidence 0.9, history length 2) and kept fixed for the other benchmarks. Evaluation uses lm-evaluation-harness with temperature 0.1 and top-p 0.9. For every method, all positions after a sampled EOS are set to EOS. Speedup is wall-clock time relative to Entropy with 1 token per step.

### Claim
On MMLU-Pro with Dream-7B, DEMASK (τ=0.04, γ=0.9) reaches 47.5 ± 0.4% accuracy at a 1.7× wall-clock speedup over 1-token entropy decoding, versus 45.7 ± 0.4% at 1.3× for KLASS and 43.9 ± 0.4% at 1.0× for Entropy (1 tok).

### Claim Source
Table 1, page 8

### Metric
Accuracy (%) on MMLU-Pro, higher is better; speedup is wall-clock time relative to Entropy (1 tok). The paper does not say what ± means (it is likely the stderr that lm-evaluation-harness prints for a single run). No seeds are reported, and speedups have no error bars.

### Comparison
DEMASK vs. KLASS (re-tuned on GSM8K), Entropy, Top-1 and Token Order decoding with 1 or 2 tokens per step, all on Dream-7B under the same sampling settings and EOS optimization

### Falsification Criterion
On MMLU-Pro with Dream-7B and the stated hyperparameters, DEMASK's accuracy is not clearly above KLASS's (difference within about 1 percentage point, i.e. about twice the paper's reported ±0.4), or DEMASK is not faster than KLASS in wall-clock time or diffusion steps.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1416x394 at 0x1CBD1E0E7B0>

### Image Kind
table

### Caption
Table 1. Comparison of DEMASK and KLASS on Dream-7B. Each cell shows accuracy (%) with speedup in parentheses, relative to Entropy (1 tok). Bold: best average accuracy (Avg excludes GSM8K).

### Arxiv Url
https://arxiv.org/abs/2604.02560

### Openreview Url
https://openreview.net/forum?id=aGLo39lNPa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.02560

###  Split
train

---

## Paper 256
### Arxiv Id
2604.02564

### Title
Why Invariance is Not Enough for Biomedical Domain Generalization and How to Fix It

### Authors
['Sebastian Diaz', 'Polina Golland', 'Elfar Adalsteinsson', 'Neel Dey']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
3D medical image segmentation models trained on one domain (scanner, modality, MRI sequence, site, disease stage) often fail badly on another, and retraining or test-time adaptation for each new domain is impractical in the clinic. Domain generalization methods try to fix this at training time with heavy augmentation or feature-statistic mixing, with inconsistent results. Foundation models such as anatomix produce per-voxel features that are approximately stable across such shifts, but the authors find that training on these invariant features alone does not beat training on the image with strong augmentation, and that naively concatenating image and features lets the network shortcut through the image.

### Method
MaskGen feeds a 3D UNet (36.9M parameters, base width 20, 5 downsamplings) the concatenation of the raw image and per-voxel features from a frozen anatomix model (penultimate block, instance-normalized per channel). During training each of the (1+d) input channels is independently dropped with rate r (F.dropout3d on the concatenated input), so the network sees random partial views and cannot ignore the stable features. Training uses Dice + cross-entropy, AdamW (weight decay 1e-4), cosine LR from 2e-4 to 0, and the same extensive MONAI augmentation pipeline as all baselines. r is chosen on the validation set (an untuned r=0.5 variant is also reported).

In the few-shot setting, every method is trained on 5 randomly selected labelled subjects for 40K steps. For AMOS the shift is modality: train on CT, test on MRI of unseen subjects (30 test volumes, crop 192x192x128, spacing 1.0x1.0x1.5 mm). Baselines (ERM, GIN, GIN+IPA, MixUp, CutOut, DSBN, MixStyle, RSC) use the same UNet and augmentations and have their main hyperparameter tuned on the validation set; GIN and GIN+IPA additionally take the best of 3 seeds on validation.

### Claim
In few-shot (5 training subjects) CT-to-MRI segmentation on AMOS, MaskGen reaches mean test Dice 53.4 (SE 1.4), versus 37.8 (1.5) for the best baseline GIN+IPA and 5.4 (1.0) for ERM; with an untuned mask rate r=0.5 it still reaches 48.1 (1.7).

### Claim Source
Table 2, page 7 (untuned r=0.5 variant: Table 12, page 22)

### Metric
Mean Dice (higher is better) on out-of-domain MRI test volumes; parentheses are standard error, apparently across test subjects of a single trained model, not across training seeds

### Comparison
MaskGen (image + frozen anatomix features with channel view masking) vs. ERM, GIN, GIN+IPA, MixUp, CutOut, DSBN, MixStyle, RSC, all with the same 3D UNet, augmentation pipeline and 5-subject/40K-step budget

### Falsification Criterion
Under the same few-shot AMOS CT-to-MRI protocol, MaskGen's Dice is not clearly above GIN+IPA (e.g. margin under ~5 Dice or within the combined standard errors), or a properly tuned baseline matches it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1166x455 at 0x1CBD1E0E8A0>

### Image Kind
table

### Caption
Table 2: Few-shot domain generalization results. Left: Mean Dice score (w/ std. error) for few-shot experiments. Right: Arbitrarily selected few-shot results.

### Arxiv Url
https://arxiv.org/abs/2604.02564

### Openreview Url
https://openreview.net/forum?id=hJjwD3TJXH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.02564

###  Split
train

---

## Paper 257
### Arxiv Id
2604.03128

### Title
Self-Distilled RLVR

### Authors
['Chenxu Yang', 'Chuanyu Qin', 'Qingyi Si', 'Minghui Chen', 'Naibin Gu', 'Dingyu Yao', 'Zheng Lin', 'Weiping Wang', 'Nan Duan', 'Jiaqi Wang']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
RLVR methods such as GRPO train reasoning models from a single verifier reward per response, so every token in a response gets the same advantage. On-policy self-distillation (OPSD) gives dense token-level signals instead: the same model is the teacher when it is given privileged information, such as a reference solution, and the student when it is not. The paper argues that OPSD is ill-posed because the student cannot see the privileged information. In the authors' runs this causes leakage, where the trained model refers to a reference solution it never saw, and validation accuracy that peaks early and then falls. Combining a reliable outcome reward with a dense per-token signal is an open problem in RL post-training of LLMs.

### Method
RLSD (RLVR with Self-Distillation) keeps GRPO's group-relative sequence advantage A = (R - mean)/std from a binary verifier and changes only how A is spread over tokens. For each sampled response, one extra forward pass of the same model with the ground-truth final answer r in context gives log P_T(y_t); the student log-prob log P_S(y_t) is computed without r. The privileged information gain is Delta_t = sg(log P_T(y_t) - log P_S(y_t)), the token weight is w_t = exp(sign(A) * Delta_t), and the token advantage is A_t = A * ((1 - lambda) + lambda * clip(w_t, 1 - eps_w, 1 + eps_w)) (Algorithm 1). Because w_t > 0, the reward alone sets the sign of each update and the teacher only changes its size. The teacher copy is synced with the student every 10 steps and frozen in between. lambda starts at 0.5 and decays linearly to 0 over the first 50 steps, and eps_w = 0.2.

Setup: Qwen3-VL-8B-Instruct is trained on MMFineReason-123K (hard samples that Qwen3-VL-4B-Thinking failed in all 4 attempts) with VERL/EasyR1. Batch size is 256, with 8 rollouts per prompt, temperature 1.0 and a maximum response length of 4096. GRPO clipping is 0.2/0.28, with no KL or entropy loss. The learning rate is 1e-6 (1e-5 for OPSD and SDPO). Table 2 reports results at 200 training steps. The baselines are GRPO; OPSD, whose teacher sees verified reasoning traces from Qwen3-VL-235B-A22B-Thinking; SDPO, whose teacher sees a previous successful rollout; and GRPO+OPSD, which is the GRPO loss plus a weighted distillation KL. Evaluation is accuracy on MMMU, MathVista, MathVision, ZeroBench and WeMath.

### Claim
After 200 training steps of Qwen3-VL-8B-Instruct on MMFineReason-123K, RLSD reaches a 5-benchmark average accuracy of 56.18%, against 53.86% for GRPO, 52.91% for GRPO+OPSD, 52.74% for SDPO and 52.49% for OPSD. RLSD beats GRPO on all five benchmarks, including MathVision (52.73 vs. 48.82).

### Claim Source
Table 2, page 11

### Metric
Accuracy (%), higher is better, averaged over MMMU, MathVista, MathVision, ZeroBench and WeMath; one run per method, no error bars or seeds reported

### Comparison
RLSD vs. GRPO (main matched baseline, same learning rate and settings), OPSD, SDPO and GRPO+OPSD, plus the untrained base model as a reference

### Falsification Criterion
With the same base model, data and 200-step budget, RLSD's 5-benchmark average does not exceed GRPO's, or the gap is within the seed-to-seed spread of repeated GRPO runs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1338x372 at 0x1CBD1E0E990>

### Image Kind
table

### Caption
Table 2 Multimodal reasoning results on the Qwen3-VL-8B-Instruct model. Bold indicates the best result among all models. Avg. is computed over the five selected benchmarks.

### Arxiv Url
https://arxiv.org/abs/2604.03128

### Openreview Url
https://openreview.net/forum?id=TAt6jrbMb8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.03128

###  Split
train

---

## Paper 258
### Arxiv Id
2604.06132

### Title
Claw-Eval: Towards Trustworthy Evaluation of Autonomous Agents

### Authors
['Bowen Ye', 'Rang Li', 'Qibin Yang', 'Yuanxin Liu', 'Linli Yao', 'Hanglong Lv', 'Zhihui Xie', 'Chenxin An', 'Lei Li', 'Lingpeng Kong', 'Qi Liu', 'Zhifang Sui', 'Tong Yang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Benchmarks for LLM agents usually grade only the final output, rarely build safety constraints into ordinary tasks, and seldom test how agents cope with flaky tools. Claw-Eval is a 300-task agent benchmark (General service-orchestration tasks, Multimodal tasks, and Multi-turn dialogue tasks) that grades from execution traces, service-side audit logs and environment snapshots, and reports Average Score, Pass@3 (the task is passed in at least one of 3 trials) and Pass^3 (the task is passed in all 3 trials). One of the paper's main arguments is that robustness to transient failures shows up in consistency (Pass^3), not in best-case capability (Pass@3), so reporting a single metric hides it.

### Method
Each task runs in a fresh Docker sandbox under one shared agent scaffold (Bash, file, search, web and media tools plus task-specific mock-service APIs). A trial's score is s_safety × (0.8·s_completion + 0.2·s_robustness), where completion comes from rubric items (deterministic checks plus a Gemini-3-Flash judge at temperature 0 for open-ended items), safety is a multiplicative 0/1 gate, and robustness is the fraction of tool types that hit an injected error that the agent later called successfully. A trial passes if its score is at least 0.75. Pass@3 is the fraction of tasks with at least one passing trial out of 3, and Pass^3 is the fraction with all 3 trials passing. Agents run at temperature 0 with thinking enabled where supported.

Error-injection experiment (Section 5.2): Claude-Opus-4.6, Gemini-3.1-Pro and GLM-5-Turbo are run on the 161 General tasks at injection rates 0.0, 0.2, 0.4 and 0.6. At rate p, each mock-service call independently fails with probability p, and the failure is HTTP 429 (35%), HTTP 500 (35%) or a 2-4 s latency spike (30%). Pass@3 and Pass^3 are reported at each rate.

### Claim
On the 161 General tasks, raising the injected tool-failure rate from 0.0 to 0.6 changes Pass@3 by at most about 7.5 points for each of the three models (it falls for Opus and Gemini and rises slightly for GLM) (Opus-4.6 ~80.8→77.0, Gemini-3.1-Pro ~80.8→73.3, GLM-5-Turbo ~73.9→75.2), while Pass^3 falls by 12-24 points (Opus ~70.8→56.5, Gemini ~55.9→31.7, GLM ~57.1→44.7), so the Pass@3-Pass^3 gap widens for every model.

### Claim Source
Figure 4, page 8

### Metric
Pass@3 and Pass^3 (%) on the 161 General tasks, higher is better; one 3-trial run per model per rate; no error bars or seeds reported for this figure; values read off the plot are approximate (the rate-0.0 points match Table 3)

### Comparison
Same model and tasks at error-injection rate 0.6 vs. 0.0 (and 0.2, 0.4); change in Pass^3 vs. change in Pass@3

### Falsification Criterion
Re-running the 161 General tasks for these models (or other agent models) at rates 0.0 and 0.6, the drop in Pass^3 is not clearly larger than the drop in Pass@3 (e.g. the Pass^3 drop is under about 10 points, or comparable to the Pass@3 drop), or the Pass@3-Pass^3 gap does not widen.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x547 at 0x1CBD1E0EBA0>

### Image Kind
figure

### Caption
Figure 4: Effect of error injection on agent performance. Three models are evaluated on General tasks at error rates 0.0–0.6. Pass@3 remains largely stable while Pass^3 drops sharply. (a) Pass@3 (solid) and Pass^3 (dashed) as the error-injection rate increases from 0.0 to 0.6. (b) The Pass@3 – Pass^3 gap widens monotonically for every model, quantifying growing inconsistency.

### Arxiv Url
https://arxiv.org/abs/2604.06132

### Openreview Url
https://openreview.net/forum?id=GlpMVukwjK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.06132

###  Split
train

---

## Paper 259
### Arxiv Id
2604.06377

### Title
The Master Key Hypothesis: Unlocking Cross-Model Capability Transfer via Linear Subspace Alignment

### Authors
['Rishab Balasubramanian', 'Pin-Jie Lin', 'Rituraj Sharma', 'Mohit Bansal', 'Tu Vu']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Each new language model needs its own expensive post-training to pick up behaviours such as step-by-step reasoning, even though related models share much of their pre-training data. Existing ways to reuse a capability across models work in weight space (which needs matching architectures), in logit space (which needs matching tokenizers and running several models at inference), or by distillation (which needs training). Steering vectors act on activations at inference time, but they are usually built from labelled positive/negative examples and applied only to the model they came from. This paper asks whether a capability direction taken from one model can be mapped linearly into a different-sized model and still produce the behaviour.

### Method
Unlock uses three models. The Source Locked and Source Unlocked variants differ only in the capability; for the claim here, both are the same base model (Qwen1.5-14B) prompted either with a Direct prompt that asks only for the final answer or with a CoT prompt ending 'Let's think step by step' (Figure 5). For each of n unlabelled queries, the difference in the final-token hidden state between the CoT and Direct prompts is taken at each layer. These differences are aggregated by their mean or by the first principal component of the centred differences, giving the MasterKey direction. To map it to the Target (Qwen1.5-7B base), final-token hidden states of the Source Locked and Target Locked models are collected on the same n queries with a shared prompt. Each matrix is reduced to its top-k right singular vectors, a k x k matrix W is fitted by least squares (pseudoinverse) between the two projected representations, and the lifted operator R = V_T^k W^T (V_S^k)^T maps the Source direction into Target space. Source and target layers are paired by relative depth.

At inference the Target gets the Direct prompt. At every layer, the final-token hidden state is replaced by h/||h|| + alpha * v/||v|| and then rescaled back to the norm of the original h. The aggregator, n, k and alpha are chosen by grid search on a held-out development set, separately for each model pair and dataset (Table 5; e.g. Qwen1.5-7B from 14B on GSM8K: mean, n = 512, k = 64, alpha = 0.1; on MATH: mean, n = 64, k = 64, alpha = 0.05; on SVAMP: PCA, n = 64, k = 16, alpha = 0.1). Accuracy is measured on GSM8K, MATH and SVAMP with a 512-token generation limit. The answer is extracted from a '<atok>ans</atok>' pattern.

### Claim
Steering Qwen1.5-7B (base, Direct prompt) with a CoT direction extracted from Qwen1.5-14B and transferred by low-rank linear alignment raises accuracy from 9.2% to 56.0% on GSM8K, 8.0% to 20.1% on MATH and 44.0% to 70.3% on SVAMP, without any training.

### Claim Source
Table 1, page 8 (repeated with instruction-tuned references in Table 4, page 24)

### Metric
Accuracy (%) on GSM8K, MATH and SVAMP, higher is better; single run, no error bars or seeds reported (decoding presumably greedy, stated explicitly only for the math experiments)

### Comparison
Qwen1.5-7B base with Direct prompt + Unlock from 14B vs. the same model with Direct prompt and no steering; CoT-prompted 7B base (64.4 / 17.9 / 73.0) and 7B-Chat with CoT (58.1 / 18.2 / 69.7) are reference points

### Falsification Criterion
Re-running the transfer (Qwen1.5-14B CoT-vs-Direct direction mapped to Qwen1.5-7B, Direct prompt, hyperparameters tuned on a held-out dev set) gives GSM8K accuracy less than ~20 points above the unsteered Direct baseline, or no improvement on MATH and SVAMP; a further check is whether a direction mapped with a random or untrained (e.g. random-W) alignment gives similar gains, which would mean the gain does not come from the cross-model alignment.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1227x800 at 0x1CBD1E0ECC0>

### Image Kind
table

### Caption
Table 1: Chain-of-Thought Capability Transfer. Transfer performance across model families. Accuracies of base model with Direct prompting (T_L) and base model with explicit CoT prompting shown in gray.

### Arxiv Url
https://arxiv.org/abs/2604.06377

### Openreview Url
https://openreview.net/forum?id=U3GUy7xRmI

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.06377

###  Split
train

---

## Paper 260
### Arxiv Id
2604.08564

### Title
Attention-Based Sampler for Diffusion Language Models

### Authors
['Yuyan Zhou', 'Kai Syun Hou', 'Weiyu Chen', 'James Kwok']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion language models (dLLMs) such as LLaDA and Fast-dLLM v2 generate text by starting from a block of mask tokens and unmasking them over several steps, in any order and possibly several at a time. The order in which tokens are unmasked affects output quality. Standard samplers pick the next token with token-level heuristics: highest confidence (top probability), largest margin between the top two probabilities, or lowest entropy, and parallel variants unmask every token above a threshold. These heuristics have no clear link to maximizing the likelihood of the generated sequence.

### Method
The authors bound the gap between the permutation-based likelihood and an 'ideal' likelihood (each token conditioned on all others) by a term in the attention matrix, approximate it with a rank-only objective, and prove that this objective is minimized by decoding tokens in descending order of 'total attention' s_j = sum over i != j of A_ij, i.e. the column sum of the attention matrix with the diagonal removed. Attn-Sampler (sequential, Algorithm 1) is training-free: within each block of mask tokens, run a forward pass, average the attention matrix over all layers and heads (the default, per the ablation), compute column sums for the masked positions, and unmask the masked position with the largest total attention using its argmax token. Blocks are decoded semi-autoregressively until <eos>.

The parallel variant (Algorithm 2) uses a probability threshold tau = 0.9: among masked tokens whose top probability is below tau, the largest total attention becomes a dynamic threshold, and every masked token with total attention above it is unmasked in that step. Baselines are top-1 confidence, top-1 margin, top-1 negative entropy, Fast-dLLM (confidence threshold), EB-Sampler and KLASS, all run on the same model. Models: Fast-dLLM v2 1.5B and 7B, LLaDA-1.5 8B. Benchmarks: GSM8K, MATH, HumanEval, MBPP; metric is test accuracy (pass@1 for code).

### Claim
With Fast-dLLM v2 7B, sequential Attn-Sampler reaches 57.67% average accuracy over GSM8K, MATH, HumanEval and MBPP (84.00 / 52.50 / 57.93 / 36.24), above the strongest baseline, the top-1 entropy sampler (56.57%; 82.87 / 51.92 / 55.49 / 35.98), and the top-1 confidence sampler (54.66%; 82.71 / 50.96 / 54.27 / 30.69).

### Claim Source
Table 1, page 7

### Metric
Test accuracy in % (higher is better) per benchmark and their unweighted average; single deterministic run, no error bars or seeds reported

### Comparison
Attn-Sampler (sequential and parallel) vs. top-1 confidence, margin and entropy samplers, Fast-dLLM, EB-Sampler and KLASS, all on the same Fast-dLLM v2 7B checkpoint (also LLaDA-1.5 8B and Fast-dLLM v2 1.5B)

### Falsification Criterion
Re-running Fast-dLLM v2 7B with the same block decoding, sequential Attn-Sampler's average accuracy over the four benchmarks is not higher than the top-1 entropy sampler's, or its advantage over the top-1 confidence sampler shrinks well below the reported ~3 points (e.g. under 1 point).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x733 at 0x1CBD1E0EDE0>

### Image Kind
table

### Caption
Table 1: Testing accuracies of various sampling algorithms on different language models and evaluation tasks. The best results are in bold, and the second-best are underlined.

### Arxiv Url
https://arxiv.org/abs/2604.08564

### Openreview Url
https://openreview.net/forum?id=lspyzSyqOj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.08564

###  Split
train

---
