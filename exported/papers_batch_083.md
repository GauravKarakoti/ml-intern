# NeurIPS 2026 Papers — Batch 83

## Paper 821
### Arxiv Id
2609.39351

### Title
On the Complexity of Preference-Based Bandits

### Authors
['Ahmed Ben Yahmed', 'Marc Abeille', 'Clément Calauzènes']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In preference-based (dueling) bandits a learner picks a pair of arms each round and sees only which arm won, drawn from a Bradley-Terry model P(x beats x') = sigmoid(f*(x) - f*(x')), while it is scored on the reward of the arms it plays. This setting models recommendation, ranking and RLHF-style feedback. Because the sigmoid link is non-linear, existing algorithms and their regret bounds pay a problem-dependent constant kappa = sup 1/sigmoid'(f*(x) - f*(x')), which grows like exp(2S) with the reward range S. The paper argues that preference feedback need not cost this factor in the leading regret term.

### Method
GINOP (Generic INformative OPtimism) computes at each round the maximum-likelihood reward estimate f_hat_t under the Bradley-Terry log-loss and a log-loss confidence set F_t. It then plays the pair (x, x') that jointly maximises f_hat_t(x) + f_hat_t(x') + omega_t(x, x'), where omega_t is the largest disagreement over F_t on the reward gap f(x) - f(x'). Both arms are chosen in a single optimisation step, and the bonus is zero for identical arms.

In the linear case (f*(x) = <theta*, x>), omega_t(x, x')^2 is proportional to beta_t ||x - x'||^2 in the norm induced by H_t^{-1}, where H_t = sum_s sigmoid'((x_s - x'_s)^T theta_hat_t)(x_s - x'_s)(x_s - x'_s)^T. This curvature-weighted design matrix replaces the unweighted V_t used by the baselines (Appendix E.1). In the experiment: d = 10, S = 2, theta* in the radius-S ball, 30 arms drawn uniformly from {-1/sqrt(d), 1/sqrt(d)}^d, horizon T = 2000, 20 independent trials, and cumulative regret is reported. Baselines are MaxInP (no tuning); CoLSTIM with c = C_thresh = eta = sqrt(d log T), tau = t0 = d|X|, p_t = min(1, sqrt(d/(t - tau)) log(dT)); and FGTS.CDB with eta = 0.25, mu = 1/(10 e^S sqrt(T)).

### Claim
In the linear Bradley-Terry dueling bandit (d = 10, S = 2, 30 arms, T = 2000, 20 trials), GINOP reaches cumulative regret of about 400 at T = 2000, versus about 1,330 for FGTS.CDB, 2,150 for CoLSTIM and 2,400 for MaxInP. Its regret curve flattens while the baselines' curves grow nearly linearly.

### Claim Source
Figure 1(a), page 9 (repeated with d = 15 and d = 20 in Figure 2, page 26)

### Metric
cumulative regret at round T = 2000 (lower is better), mean over 20 independent trials. Shaded bands are shown but the paper does not say what they represent (std or CI). Values are read off the plot and approximate.

### Comparison
GINOP vs. MaxInP, CoLSTIM and FGTS.CDB on the same synthetic linear instances and horizon

### Falsification Criterion
With the stated setup, GINOP's mean cumulative regret at T = 2000 is not clearly below FGTS.CDB's, the strongest baseline (for example, less than about a 2x gap, or overlapping across-trial standard deviations), or it is not below MaxInP and CoLSTIM.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x597 at 0x1CBE0098B30>

### Image Kind
figure

### Caption
Figure 1: We benchmark GINOP against several baselines across different settings, reporting in each case the cumulative regret over a horizon of T = 2000 rounds, averaged over 20 independent trials and considering an action set of 30 arms. (a) In the linear setting, we take d = 10 and benchmark against MaxInP (Saha, 2021), CoLSTIM (Bengs et al., 2022), and FGTS.CDB (Li et al., 2024). (b) In the kernelized setting, we adopt the Ackley function as the reward and employ the Matérn kernel with smoothness parameter ν = 2.5; we benchmark against POP-BO (Xu et al., 2024), MaxMinLCB (Pásztor et al., 2024), and MR-LPF (Kayal et al., 2025). (c) In the neural setting, we consider a cosine reward function and benchmark against the neural-network-based approaches NDB-UCB and NDB-TS (Verma et al., 2025).

### Arxiv Url
https://arxiv.org/abs/2609.39351

### Openreview Url
https://openreview.net/forum?id=SMuPx3NKeW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.39351

###  Split
train

---

## Paper 822
### Arxiv Id
2609.40333

### Title
I Have a Stream: Making Self-Supervised Learning Work on Continuous Video

### Authors
['Ivan Martinović', 'Lukas Knobel', 'Yuki Asano']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Self-supervised image encoders such as MAE, DINO and MoCo v3 are trained on shuffled, multi-epoch image collections in which each batch holds diverse, unrelated images. A camera, robot or embodied agent instead sees a temporally ordered video stream in which consecutive frames are near-duplicates. The paper asks whether SSL can learn good image representations from scratch when frames are consumed in temporal order through sliding-window batches, with no global shuffling, no multi-epoch replay and no long-term replay buffer. It reports that contrastive and distillation methods degrade badly in this setting and that MAE degrades less but still trails i.i.d. MAE trained on the same frames. It attributes the gap to high intra-batch similarity (near-duplicate frames within a batch), not to the overlap between consecutive batches.

### Method
Streaming protocol: a walking-tour video (WT++12h = one 12-hour London walking tour, 60 FPS subsampled by k = 16 to 3.75 FPS, 1280×720) is consumed in temporal order. Each step takes a sliding window of B = 2048 consecutive frames with stride s = 1. DataDrop keeps a random 25% of the window, giving an effective batch of 512; dropped frames are not forwarded. Training is from random init with a ViT encoder, AdamW (betas 0.9, 0.95), base lr 4e-5 for ViT-B scaled by Beff/256, and a constant lr after linear warm-up. The streaming MAE baseline is standard MAE (mask ratio 0.75, normalized-pixel loss, decoder dim 512, depth 8, a single 224×224 random-resized crop with horizontal flip, no color jitter) trained under the same protocol, also with DataDrop.

StreamMAE keeps the MAE objective and changes only the input pipeline and regularization: color jitter (MoCo v3 settings, p = 0.5), a linear drop-path schedule reaching 0.25 in the last block, and two-stage cropping with motion-biased crop selection. A fixed-size first-stage crop is chosen and the standard MAE random-resized crop is then applied inside it. With probability 0.5, the first-stage crop is the one of K = 4 random candidates with the highest mean patch-level L1 frame difference from the previous frame; otherwise standard random resized cropping is used. Evaluation is end-to-end fine-tuning: a linear per-patch head on ADE20K (40k steps, 512 crops) and Cityscapes (20k steps, 1024 crops), following Kerssies et al., and the MAE fine-tuning protocol on ImageNet-1K.

### Claim
With ViT-B/16 pretrained from scratch on the WT++12h stream, StreamMAE beats streaming MAE after end-to-end fine-tuning: Cityscapes 69.5 ± 0.4 vs. 58.9 ± 0.5 mIoU and ADE20K 32.9 ± 0.6 vs. 26.6 ± 0.2 mIoU. This matches or exceeds i.i.d. MAE trained on the same frames (68.1 ± 0.4 and 32.8 ± 0.1).

### Claim Source
Table 13 (Appendix A.2), page 15; single-seed versions of the same comparison in Table 4 (page 9) and, for ViT-S, Table 3 (page 8)

### Metric
Validation mIoU after full fine-tuning, higher is better; ± is std over 3 fine-tuning seeds of one fixed pretrained checkpoint (2 seeds for ImageNet-1K top-1). Pretraining variance is not reported.

### Comparison
StreamMAE vs. streaming MAE (with DataDrop, the stronger baseline config) on the same WT++12h chronological stream, same backbone, iterations and effective batch size; i.i.d. MAE on the same frames as a reference

### Falsification Criterion
Re-running ViT-B/16 pretraining on WT++12h with both methods, StreamMAE's Cityscapes mIoU exceeds streaming MAE's by less than ~3 mIoU, or its ADE20K mIoU by less than ~2 mIoU. That is roughly a third of the reported gaps, which are already well beyond the fine-tuning std.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x311 at 0x1CBE0098C20>

### Image Kind
table

### Caption
Table 13: Results across repeated downstream fine-tuning runs for fixed ViT-S/16 and ViT-B/16 checkpoints pretrained on WT++12h. We report mean and standard deviation over two seeds for ImageNet-1K and three seeds for ADE20K and Cityscapes.

### Arxiv Url
https://arxiv.org/abs/2609.40333

### Openreview Url
https://openreview.net/forum?id=YycCzzfac3

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.40333

###  Split
train

---

## Paper 823
### Arxiv Id
2610.00952

### Title
A Matched-Budget Audit Framework for Recaptioned Image-Text Supervision Distributions

### Authors
['Giyeong Oh', 'Junghun Park', 'Yuhan Bae', 'Youngjae Yu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Text-to-image models are now usually trained on recaptioned corpora, where a vision-language model (VLM) replaces web alt-text with dense descriptions. Public recaption releases are mostly compared by mean caption length or by downstream text-to-image benchmark scores, which mix the caption corpus with the training recipe. This paper treats a recaptioned corpus as a supervision distribution set by a captioning policy, a captioner and a source corpus, and audits it directly at the caption level before any generator is trained. It also releases its own recaption corpus (about 490M images), written with a policy that phrases captions like user prompts.

### Method
The released captions ('Ours') are produced by Qwen3.5-35B-A3B-FP8 under a prompt-ordered policy (dominant subject first, then scene structure, then camera framing). For each of four source corpora (DataComp, LAION-pop, PD12M, Danbooru), Ours is paired with a public reference recaption of the same source rows (Recap-DataComp, LAION-pop-Llama, PD12M released, Danbooru-Florence). Each caption is cut to its first B = 64 whitespace-delimited words.

A claim extractor (Qwen3.5-397B-A17B-FP8) reads each 64-word window caption-only and returns 'controllable basic units' (CBUs): claims of eight types (object, attribute, relation, count, style, camera, lighting, text-rendering). Each CBU is then re-asked against the paired image by two judges, the Qwen3.5-397B model and Gemma-4-31B-IT, with deterministic schema-constrained answers (supported / unsupported / uncertain). Supported CBU per caption is the mean number of claims a judge labels supported; Risk is unsupported CBUs divided by all claimed CBUs. About 5,000 paired captions per surface are judged.

### Claim
At a 64-word budget, on all four cross-corpus pairs and under both judges, the released captions yield more image-supported claims per caption (Gemma judge: DataComp 8.00 -> 12.94, LAION-pop 10.22 -> 13.61, PD12M 8.23 -> 13.53, Danbooru 6.15 -> 11.85) and lower unsupported-claim risk (e.g. Gemma 0.219 -> 0.081 on DataComp) than the reference recaptions of the same images; the gain holds on the length-matched LAION-pop pair (180.3 vs 182.9 lexical units).

### Claim Source
Table 5, page 7 (bootstrap SDs in Appendix Table 19, page 22)

### Metric
Supported CBU per caption (higher is better) and Risk = unsupported / claimed CBU (lower is better), at B = 64 on about 5,000 paired captions per surface. Table 5 shows no error bars; Appendix Table 19 gives caption-level bootstrap SDs (2,000 resamples) of about 0.04-0.06 for supported CBU/cap and 0.001-0.003 for risk.

### Comparison
Released prompt-ordered captions (Ours) vs. the public reference recaption of the same source rows, per source corpus, under the same extractor, budget and two judges.

### Falsification Criterion
With the same 64-word truncation, extractor and judge setup on a random sample of paired captions, the reference surface reaches supported CBU per caption within about 1 of Ours or lower risk than Ours on any pair (in particular the length-matched LAION-pop pair), or the ordering flips under the independent Gemma judge.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x294 at 0x1CBE0098DA0>

### Image Kind
table

### Caption
Table 5: Cross-corpus results at B = 64. Cells a -> b report Ref->Ours (bold = Ours). Pool-wins counts the seven prompt pools where Ours raises prompt-mass support; Qwen and Gemma Judges re-ask the same CBUs on approximately 5,000 paired captions per surface; Risk is unsupported / claimed CBU. Per-pool deltas in Appendix Figure 3, full descriptors in Appendix Tables 14, 16.

### Arxiv Url
https://arxiv.org/abs/2610.00952

### Openreview Url
https://openreview.net/forum?id=JobgYHJvPo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.00952

###  Split
train

---

## Paper 824
### Arxiv Id
2610.00970

### Title
RelationVGGT : Visual Geometry Transformers for 3D Spatial Relation Segmentation

### Authors
['Minsu Kim', 'Jaesung Choe', 'Jiwoo Lee', 'Frank Wang', 'Seon Joo Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Open-vocabulary 3D scene understanding methods (LangSplat, OpenGaussian, feed-forward models built on DUSt3R/VGGT-style geometry backbones) segment objects named by a text query. They do not handle spatial relations between objects, such as 'the desk the monitor is resting on'. The closest prior method, RelationField, learns relation features inside a per-scene radiance field. It needs calibrated camera poses and hours of optimization per scene, and finding a target means searching the whole 3D volume. The paper defines a feed-forward, pose-free task: given unposed multi-view images, a mask of a subject object in one reference view, and a relation phrase, segment the target object in every other view without being told its category.

### Method
RelationVGGT extracts frozen DINOv2 features and Pi3 geometry-encoder tokens for every view and fuses them per patch with an input mixer (a linear projection plus a few RoPE transformer blocks). The reference-view tokens are multiplied by the downsampled subject mask, which keeps only subject patches. The tokens of all target views are concatenated into one sequence and passed through a ViT-S-sized relation transformer that alternates cross-attention to the masked subject tokens with global self-attention across all target views. A DPT head upsamples the result to per-pixel relation features at 512×388. The relation phrase is embedded with Jina Embeddings v3. The mask is sigmoid(feature · text embedding) thresholded at τ = 0.3, with no negative prompts and no post-processing. Training uses a multi-query sigmoid focal loss (several compatible phrasings of the same relation each supervise the same target mask) plus a Dice loss.

Training data comes from 900 ScanNet++ scenes labelled automatically: Set-of-Mark prompting of Qwen3-VL-8B on posed frames, keeping relations proposed in at least 3 frames, geometric filtering with 3D boxes and centroids, and GPT-5.2 rephrasing of predicates. Training runs 200 epochs on 4 H200 GPUs (AdamW, lr 1e-4, cosine decay). Evaluation uses a hand-annotated benchmark of 119 queries: 40 on ScanNet++ (26 from RelationField plus 14 new), 31 on LERF (3 scenes) and 48 on Replica (8 scenes). Baselines are optimized per scene from posed images. RelationField receives the target category name for object retrieval; RelationField† uses only its relation embedding.

### Claim
On the hand-annotated 3D spatial-relation benchmark, feed-forward RelationVGGT (unposed images, no target category given) reaches mIoU 0.445 on ScanNet++ (40 queries) vs. 0.307 for per-scene-optimized RelationField, and 0.446 vs. 0.349 (best baseline, OpenGaussian) on Replica (48 queries). Its 3-split macro average is 0.382 mIoU / 0.549 mAcc vs. RelationField's 0.303 / 0.480.

### Claim Source
Table 1, page 8

### Metric
mIoU of the predicted target masks across target views (higher is better), plus mAcc = fraction of queries with IoU > 0.25. Single run, no error bars or seed variation reported.

### Comparison
RelationVGGT vs. LangSplat, OpenGaussian, RelationField (given the target category for object retrieval) and RelationField† (relation embedding only), all evaluated on the same benchmark queries

### Falsification Criterion
With RelationVGGT retrained on the auto-annotated ScanNet++ data and evaluated on the same benchmark, its ScanNet++ mIoU does not clearly exceed RelationField's (e.g. a gap well under the reported 0.138), or its Replica mIoU does not exceed the best baseline's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x383 at 0x1CBE0098E90>

### Image Kind
table

### Caption
Table 1: Quantitative comparison on the Replica, LERF, and ScanNet++ benchmarks. RelationField† denotes the relation-only variant without target-object retrieval; Avg. is the macro average across the three benchmarks.

### Arxiv Url
https://arxiv.org/abs/2610.00970

### Openreview Url
https://openreview.net/forum?id=sV4QSsSN7r

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.00970

###  Split
train

---

## Paper 825
### Arxiv Id
2610.01238

### Title
Mixture-Trained Merging for Unified Multi-Objective Models

### Authors
['SeongHyeon Kim', 'Chaeyun Jang', 'Seungyoo Lee', 'Jiyeon Ham', 'Yunju Bak', 'Boseop Kim', 'Juho Lee']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Post-training one language model to be good at several things at once (math, code, instruction following, think/no-think modes) is usually done on a single training trajectory, which makes the result sensitive to data ratios, ordering and stopping. Weight-space merging of separately trained experts is a modular alternative, but merging experts that were each fine-tuned on a single objective often degrades one domain or collapses behavioral modes. The paper argues that whether branches can be merged depends on how they were trained, and that branches trained on objective-biased data mixtures stay compatible in weight space.

### Method
Starting from Qwen3-4B-Base, the paper fine-tunes two branches with full SFT on 10K examples each, using prompts from Dolci-Instruct-SFT (math and code categories) with responses generated by Qwen3-4B-Instruct-2507 in no-think mode (AdamW, LR 2e-5 constant with 3% warmup, effective batch 128, max length 10,000, loss on assistant tokens only, plateau-based early stopping on validation token accuracy). Hard branches are trained on a single domain (math only, code only). Soft branches are trained on complementary mixtures: the math-leaning branch on 70% math / 30% code and the code-leaning branch on 30% math / 70% code, with the same total size of 10K examples.

Each pair of branches is linearly merged as θ_base + (1−a)(θ_math − θ_base) + a(θ_code − θ_base), sweeping the code-expert ratio a from 0.1 to 0.9 in steps of 0.1. Each merged model is evaluated on MATH-500 and MBPP+ with NeMo-Skills (average of one greedy and three sampled generations at T = 0.7, top-p = 0.95). The full MTM method (iterative rounds, MOBO over the merge simplex, mixture propagation) is not needed for this claim.

### Claim
On Qwen3-4B-Base, linearly merging hard (single-domain) math and code experts drops MATH-500 accuracy from about 85-86 at code-expert ratios 0.1-0.3 to about 66 at 0.5 and about 47-52 at 0.7-0.8, whereas merging soft branches trained on (0.7, 0.3) math/code mixtures keeps MATH-500 at about 82-85 across ratios 0.1-0.8, with MBPP+ staying at about 66-69 for both.

### Claim Source
Figure 2, page 3

### Metric
MATH-500 and MBPP+ accuracy (pass@1 averaged over 4 generations per prompt), higher is better; single training run per branch (seed 42), no error bars; values below are read off the plot and approximate

### Comparison
Linear merges of hard single-domain branches vs. linear merges of soft mixture-trained branches, same base model, data sources, training size and merge-ratio sweep

### Falsification Criterion
With hard and soft branches trained as described, the soft merge's MATH-500 accuracy at code-expert ratios 0.5-0.8 is not at least ~15 points higher than the hard merge's, or the hard merge does not lose more than ~15 MATH-500 points between ratio 0.3 and ratio 0.7.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=555x455 at 0x1CBE0098FB0>

### Image Kind
figure

### Caption
Figure 2: Domain-expert merging on Qwen3-4B-Base. Following Section 5, Hard branches are trained on single domains, whereas Soft branches use complementary Math/Code mixtures with a (0.7, 0.3) split.

### Arxiv Url
https://arxiv.org/abs/2610.01238

### Openreview Url
https://openreview.net/forum?id=8Ljh5OkXTi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.01238

###  Split
train

---

## Paper 826
### Arxiv Id
2610.01741

### Title
ATI-VLA: Action-Centric Predictive Vision–Language–Action Models via Actionable Alignment Then Adaptive Injection

### Authors
['Yijie Zhu', 'Rui Shao', 'Jie He', 'Wei Li', 'Bo Zhao', 'Yelin Wang', 'Xiaochen Yuan', 'Tao Tan', 'Miao Zhang', 'Xiaojiang Peng', 'Zitong YU']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision–language–action (VLA) models map camera images and a language instruction to robot actions. 'Predictive' VLAs also forecast future observations or world states, hoping this look-ahead improves action generation. The authors find that predictive VLAs often do no better than direct action models such as OpenVLA-OFT. They give two reasons: the predicted-observation representations are poorly aligned with the action space, and adding a prediction loss to the action loss creates conflicting gradients that slow and destabilise training.

### Method
ATI-VLA uses the OpenVLA-OFT framework with an OpenVLA-7B backbone (LoRA rank 32, alpha 64) and trains in two stages. Stage 1 (alignment): the current observation and action are encoded by modality-specific encoders and vector-quantized into one shared codebook. A unified self-attention/cross-attention decoder then predicts the future observation and the future action (n steps ahead) from these discrete latents, trained with a weighted sum of observation and action prediction losses. The module is then frozen.

Stage 2 (injection): the frozen Stage-1 module maps the current observation to a quantized predictive latent. At every s-th LLM layer (s = 8 for the 32-layer LLaMA-2-7B), a lightweight side path refines this latent with a residual FFN. The action-query tokens cross-attend to it, and the result is added back scaled by a learnable scalar beta_l. Stage 2 is trained with the action loss only. On RoboTwin 2.0 the action chunk size is 25 and the batch size is 32. The comparison baseline is OpenVLA-OFT, reproduced by the authors (marked †).

### Claim
On four RoboTwin 2.0 bimanual tasks (100 trials each), ATI-VLA reaches a 72.3% average success rate vs. 58.8% for the authors' reproduction of its base model OpenVLA-OFT. It wins on every task: Click Bell 91 vs. 78, Open Laptop 87 vs. 66, Place Container Plate 90 vs. 82, Place Bread Skillet 21 vs. 9.

### Claim Source
Table 2, page 7 (also Table 10, page 18)

### Metric
task success rate (%), higher is better, over 100 evaluation trials per task; no seeds or error bars reported for RoboTwin

### Comparison
ATI-VLA vs. OpenVLA-OFT† (same OpenVLA-7B backbone and framework, reproduced by the authors). RDT, ACT, DP and π0 numbers are also listed but were not re-run under matched conditions.

### Falsification Criterion
Training OpenVLA-OFT and ATI-VLA under the same RoboTwin 2.0 data and budget gives an average success-rate gap well below 13.5 points (e.g. under ~5 points), or ATI-VLA fails to beat OpenVLA-OFT on most of the four tasks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=627x344 at 0x1CBE0099190>

### Image Kind
table

### Caption
Table 2: Simulation Results on RoboTwin 2.0 Benchmark. Comparison of task success rates. "†" indicates our reproduced results.

### Arxiv Url
https://arxiv.org/abs/2610.01741

### Openreview Url
https://openreview.net/forum?id=PgXh7Sncl1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.01741

###  Split
train

---

## Paper 827
### Arxiv Id
2610.01742

### Title
World Motion Models: Flexible Sequence Modeling of SE(3) Trajectories

### Authors
['Jiahui Lei', 'Qianqian Wang', 'Trevor Darrell', 'Angjoo Kanazawa']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Agents that act in the physical world need a generative prior over how things move in 3D: how a scene will evolve, how a body or robot should move to reach a goal, and how one embodiment's motion maps to another's. Existing motion models are usually tied to one morphology (SMPL humans, MANO hands, a specific robot) or operate in dense observation spaces such as pixels, point tracks or 3D flow, so a separate model and interface is needed for each task. The paper proposes one representation and one model for many of these tasks.

### Method
A dynamic scene is represented as a set of rigid SE(3) trajectories, one per entity (a body joint, robot link, object, or tracked scene point). Each pose at each time step is one token, a 9-vector made of the position x and two points x + δr1 and x + δr2 built from the first two rotation-matrix columns (δ = 0.2). Each entity also carries a time-constant feature: for TraceGen this is the DINO feature at the query pixel. A transformer with per-token AdaLN conditioning, learnable registers and factored attention (time-axis, entity-axis, register-only and full) is trained with flow matching in which every token gets its own independently sampled noise level. At inference, observed tokens are set to noise level 0 and unknown tokens to 1, so the same network can do future prediction, infilling, policy or retargeting.

For the TraceGen benchmark, the model receives a single RGB-D start frame and a language instruction and predicts the 3D motion of 400 keypoints over 32 steps. Each keypoint is an entity with a 3D position plus an orientation from local Procrustes on the tracks, starting at t=0. Separate checkpoints are trained per dataset (Droid, EpicKitchen) and jointly on both, at training windows of P=128 randomly sampled trajectories or all P=400. Even when trained with P=128, the model infers all 400 trajectories at test time. Metrics are MSE, MAE and endpoint MSE of the 3D trajectories (each ×100), following the TraceGen protocol.

### Claim
On the TraceGen 3D trajectory-generation benchmark, a per-dataset WMM trained with P=128 trajectories has lower error than TraceGen on all six metrics: Droid MSE 0.151 vs. 0.206, MAE 1.129 vs. 1.289, endpoint 0.200 vs. 0.285; EpicKitchen MSE 0.322 vs. 0.445, MAE 2.130 vs. 2.721, endpoint 0.556 vs. 0.791.

### Claim Source
Table 3, page 7

### Metric
3D trajectory MSE, MAE and endpoint MSE (each ×100), lower is better; single numbers, no error bars, seeds or confidence intervals reported

### Comparison
WMM (per-dataset and joint, P=128 and P=400) vs. TraceGen on the Droid and EpicKitchen test splits of the TraceGen benchmark

### Falsification Criterion
A retrained per-dataset WMM (P=128) does not beat TraceGen's reported numbers on Droid or EpicKitchen MSE and endpoint error, or its advantage shrinks to within the run-to-run variation seen across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1063x275 at 0x1CBE00991F0>

### Image Kind
table

### Caption
Table 3: TraceGen. 3D-trajectory metrics on the Droid and EpicKitchen test splits.

### Arxiv Url
https://arxiv.org/abs/2610.01742

### Openreview Url
https://openreview.net/forum?id=nTTIRxpVbW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.01742

###  Split
train

---

## Paper 828
### Arxiv Id
2610.01864

### Title
From Isolated feature to Orbits: Discovering Music Concepts via Multi-SAE Alignment

### Authors
['Liwei Lin', 'Gus Xia']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Music foundation models such as MuQ and MusicFM learn frame-level audio representations that work well on downstream tasks, but it is unclear how musical concepts are organized inside them. Probing tests whether predefined labels are linearly recoverable, and sparse autoencoders (SAEs) find individual features that are labelled after the fact. Many music concepts are relational instead of isolated: the 12 major chords form a cycle under pitch transposition, so finding the whole ordered set ('orbit') at once would let a few labelled anchors name all of its members.

### Method
Each 30-second training segment is pitch-shifted to five views at -2 to +2 semitones (torchaudio phase vocoder, resampled to keep frames aligned), and S = 3 consecutive views are sampled at random for each training example; frame-level representations are extracted from a frozen foundation model (MuQ layer 2 or MusicFM layer 4, d = 1024, 25 fps). One Top-K SAE (K = 48) is trained per view on 326 Slakh2100 songs, with a shared pre-encoder bias and a shared Top-K support mask: the K indices are chosen jointly from the RMS-normalized activations, taking the max over views, so the same feature index is pushed to encode adjacent transpositions of one concept. After training, a successor map inside the middle SAE is built from decoder cosine similarities (reference is the middle SAE, s = 1: the destination j of feature i maximizes the mean of cos(w_i in SAE-2, w_j in SAE-1) and cos(w_i in SAE-1, w_j in SAE-0); the transition is accepted if the larger of these two cosines is at least tau, and when several features map to the same destination only the most confident transition is kept). Iterating this map gives rings (cycles), fixed points and open chains.

For chord recognition, the recovered 12-feature major-chord and minor-chord rings are labelled with a few anchor examples (a batched script for the tables). Activations are smoothed with a 9-frame moving average and averaged within each chord segment, and the argmax over the 24 (root, quality) features is taken; no-chord segments come from the reference no-chord labels under Oracle Bd and from discovered silence features under Est. Bd. No classifier is trained on the ring activations. Segments come from reference chord boundaries (Oracle Bd) or from peaks of a discovered chord-boundary feature (Est. Bd). Baselines: a supervised 25-class linear probe on the same frozen layer, decoded with the same oracle-boundary procedure (Probe); a standard single SAE whose features are picked by cosine similarity to the probe weights (s-SAE); and the released LVCR chord-transcription checkpoint. The metric is mir_eval weighted chord recall on POP909, RWC and Slakh2100.

### Claim
Using MuQ layer-2 representations and oracle chord boundaries, the unsupervised orbit-recovered major/minor chord rings (o-SAE) reach Root WCR of 85.29 / 86.21 / 84.67 on POP909 / RWC / Slakh2100, within 1.4 points of (and on POP909 and RWC above) a supervised 25-class linear probe on the same layer (84.17 / 86.01 / 86.05).

### Claim Source
Table 1, page 8

### Metric
Root weighted chord recall (%, mir_eval Root vocabulary, higher is better); MajMin WCR also reported. Single numbers with no error bars; seed variation is shown only qualitatively in a radar plot (Appendix I.2, Figure 18).

### Comparison
o-SAE chord rings (MuQ layer 2, Oracle Bd) vs. the supervised linear probe on the same layer and decoding; also vs. s-SAE (probe-matched standard SAE features), LVCR, and the same pipeline on MusicFM layer 4

### Falsification Criterion
With MuQ layer 2, K = 48 and oracle boundaries, the recovered chord rings score more than about 3 Root WCR points below the matched linear probe on any of the three datasets, or 12-member major and minor chord rings are not recovered from the multi-SAE alignment at all.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1069x461 at 0x1CBE00993D0>

### Image Kind
table

### Caption
Table 1: Weighted Chord Recall (WCR) across Different Models.

### Arxiv Url
https://arxiv.org/abs/2610.01864

### Openreview Url
https://openreview.net/forum?id=OiLTPYgHYL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.01864

###  Split
train

---

## Paper 829
### Arxiv Id
2610.02019

### Title
Controllable Multi-label Video Safety Detection via Adaptive Tversky Policy Optimization

### Authors
['Guangyu Yang', 'Jingbiao Mei', 'Mingsheng Sun', 'Jinghong Chen', 'Yingtong Bu', 'Pengda Qin', 'Da Chen', 'Bill Byrne']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Automated moderation of video content usually treats harmful-video detection as binary (safe vs. unsafe), although unsafe videos often belong to several harm categories at once (e.g. violence and abuse), and moderation pipelines need different precision-recall operating points for different audiences and categories. Vision-language models (VLMs) can classify videos zero-shot but do poorly on the multi-label version of the task. The paper fine-tunes VLMs with reinforcement learning (GRPO) for multi-label video safety detection and asks how the set-level reward should be designed.

### Method
The model (Qwen2.5-VL-7B-Instruct, videos sampled at 1 FPS) receives the video plus category definitions and outputs reasoning and a predicted set of unsafe categories P, compared with the ground-truth set G via TP = |P ∩ G|, FP = |P \ G|, FN = |G \ P|. Training is a 1-epoch LoRA SFT warmup (rank 64, lr 1e-5) on 11,036 SafeWatch-Bench training videos under two minutes, then 3 epochs of GRPO (group size 8, temperature 1.0, KL coefficient 0.01) from that same SFT-1ep checkpoint. Baselines are GRPO with an Exact Match reward and GRPO with the Static Tversky Reward (STR) TP / (TP + α FP + β FN) with fixed α, β (α = β = 1 gives the Jaccard reward).

ATPO-G (Global Adaptive Tversky Reward) keeps the Tversky form but adapts α, β during training with a feedback controller: batch-level FP and FN counts from the rollouts are smoothed by an EMA (λ = 0.95), the observed ratio r_t = (FN_ema + ε)/(FP_ema + ε) is compared with a target r*, a logit is updated u_{t+1} = u_t + η (log r_t − log r*) with η = 0.01, and α = 2(1 − σ(u)), β = 2σ(u) (so α + β = 2). ATPO-C does the same per category with micro-aggregated rewards. Evaluation is on the SafeWatch-Bench-Real (820 videos) and SafeWatch-Bench-GenAI test subsets with the example-based Jaccard index, micro/macro F1 and binary F1.

### Claim
Starting from the same SFT-1ep Qwen2.5-VL-7B checkpoint, GRPO with the adaptive G-ATR reward (ATPO-G) reaches a Jaccard index of 75.44 on SafeWatch-Bench-Real and 74.29 on SafeWatch-Bench-GenAI, versus 70.09 and 69.12 for GRPO with the static Tversky reward (STR) and 63.36 and 62.23 for GRPO with Exact Match; ATPO-G also beats STR on macro F1 (76.10 vs. 63.88 Real, 74.46 vs. 64.38 GenAI).

### Claim Source
Table 2, page 8 (Qwen3-VL-8B replication in Table 6, Appendix F, page 20)

### Metric
Jaccard index (example-based intersection over union of predicted and true label sets, %, higher is better); also micro, macro and binary F1. Single training run per method; no error bars or seeds reported (checklist answers [No] for statistical significance).

### Comparison
GRPO with adaptive Tversky reward (ATPO-G / ATPO-C) vs. GRPO with static Tversky reward (STR) and Exact Match reward, all from the same SFT-1ep checkpoint, same training data and same GRPO configuration

### Falsification Criterion
Re-training from a matched SFT-1ep checkpoint, ATPO-G's Jaccard on SafeWatch-Bench-Real is not more than ~2 points above GRPO with STR (α = β = 1), or the gap falls within the run-to-run spread observed over several seeds of each method.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x488 at 0x1CBE0099520>

### Image Kind
table

### Caption
Table 2: Training comparison on Qwen2.5-VL-7B. GRPO uses static rewards (Exact Match and STR), whereas ATPO-G and ATPO-C use adaptive rewards G-ATR and C-ATR, respectively. All RL methods start from the SFT-1ep checkpoint. Micro, Macro, and Binary denote F1 scores. Bold and underlining indicate the best and second-best results per column.

### Arxiv Url
https://arxiv.org/abs/2610.02019

### Openreview Url
https://openreview.net/forum?id=66AVx7heNO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.02019

###  Split
train

---

## Paper 830
### Arxiv Id
2610.02206

### Title
KaliBench: A Fine-Grained Benchmark for Cybersecurity Tool Use on Kali Linux with Runtime-Free Verifiable Rewards

### Authors
['Pengfei Li', 'Naufal Suryanto', 'Sicheng Zhang', 'Muhammad Muzammal Naseer']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLMs are increasingly asked to turn an analyst's request into a concrete command for a security tool, but command-line interfaces are unforgiving: a wrong flag, alias or argument order makes the command fail. Existing cybersecurity benchmarks test knowledge (multiple choice) or end-to-end agent behaviour (CTFs), and function-calling benchmarks assume tools are described by JSON schemas in the prompt. KaliBench measures schema-free natural-language-to-CLI translation for Kali Linux tools, scoring tool choice and each argument separately so that failures can be attributed to tool selection or to argument construction.

### Method
The dataset has 8,504 query-command pairs over 1,642 Kali tools, generated by Qwen3-Max from official tool documentation and filtered by LLM verification, sandboxed execution in a kali-linux-everything Docker image, and human review. It is split into a 5,000-example test set (all 1,642 tools) and a 3,504-example training set. Each example stores the tool name, alias-aware optional flag-value pairs, and ordered positional arguments. Model outputs are parsed with Python's shlex and scored deterministically: Tool Accuracy, Optional-Argument F1 (alias-aware), Positional-Argument F1 (multiset), Total Score (mean of tool and argument scores), and Exact Correct (tool and all arguments match).

Each model is evaluated in three prompt modes: Unrestricted (query only), Restricted (query plus a random list of 20 candidate tool names including the correct one), and Hinted (Restricted plus the official documentation of the candidate tools, truncated to an 8,192-token input budget). Models under 72B (including Qwen3-8B) run locally with vLLM in BF16, and models of 72B or more run through the OpenRouter API; all use temperature 0.2 with 8,192 input and 8,192 output tokens, and documentation is truncated only when the prompt exceeds the input budget. Table 1 reports all metrics for 24 open-weight configurations, including Qwen3-8B with thinking disabled.

### Claim
For Qwen3-8B (non-thinking) on the 5,000-query KaliBench test set, adding 20 candidate tool names (Restricted) raises Tool Accuracy from 68.9% to 95.6% but Exact Correct only from 18.3% to 24.1%, while also adding tool documentation (Hinted) raises Exact Correct to 73.1% (Optional-Argument F1 43.4% -> 88.2%); the same pattern holds on the 24-model average (Tool Acc. 72.0 -> 95.2, Exact Correct 22.3 -> 28.3 -> 73.1).

### Claim Source
Table 1, page 7

### Metric
Exact Correct, Tool Accuracy, Optional-Argument F1 (%), higher is better. The paper reports one number per model and mode (temperature 0.2), with no standard deviations, repeated seeds or confidence intervals.

### Comparison
Same model (Qwen3-8B, thinking off) under Unrestricted vs. Restricted vs. Hinted prompts; secondarily the average over all 24 open-weight configurations.

### Falsification Criterion
Refuted if, for Qwen3-8B, the Restricted-minus-Unrestricted gain in Exact Correct is comparable to the gain in Tool Accuracy (e.g. Exact Correct rises by more than ~15 points), or if Hinted mode does not raise Exact Correct by at least ~30 points over Restricted.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x816 at 0x1CBE0099610>

### Image Kind
table

### Caption
Table 1: Open-weight model query-to-command performance across three modes. Columns report Unrestricted (U), Restricted (R), and Hinted (H). † indicates thinking-enabled models, and ⋆ denotes cybersecurity-tuned models. Bold/underline mark the best and second-best within each size group. Models are sorted by Averaged Total Score. MoE parameters use Total/Active (e.g., 685/37B).

### Arxiv Url
https://arxiv.org/abs/2610.02206

### Openreview Url
https://openreview.net/forum?id=BUajyUxKK6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.02206

###  Split
train

---
