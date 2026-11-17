# NeurIPS 2026 Papers — Batch 88

## Paper 871
### Arxiv Id
2610.13369

### Title
Opening the Black Box of Classifier-Free Guidance via Information Bottleneck

### Authors
['Jiayang Gao', 'Tianyi Zheng', 'Jiayang Zou', 'Fengxiang Yang', 'Luyao Fan', 'Lv Tang', 'Bo Li', 'Jia Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Classifier-free guidance (CFG) mixes conditional and unconditional predictions of a diffusion model to strengthen conditioning, but applying it at every denoising step hurts sample diversity and FID. Interval Guidance (Kynkäänniemi et al., 2024) showed that turning CFG on only during part of the trajectory helps, but the interval is set by hand. This paper casts the diffusion trajectory as a time-dependent information bottleneck and argues that conditional information only becomes useful after a Fisher-information balance point, which suggests a data-driven rule for when to switch CFG on.

### Method
At each reverse step the model is run on a mini-batch with conditional and null labels. A batch-wise guidance-gain statistic is computed: ΔĴ(t) = mean over the batch of ||s_θ(x_t, t, c)||² − ||s_θ(x_t, t, ∅)||², where s_θ is the score obtained from the predicted velocity (for SiT). Scanning from t = T toward 0, CFG is off (plain conditional prediction, scale 1) until ΔĴ(t) first crosses a threshold n/(m(t)β*). From then on, standard CFG with scale ω is applied for all remaining steps. In the released Appendix D code for SiT, the rule is implemented as log(max(E_cond − E_uncond, 0) + 1e-12) > −log β*, with mean-squared (per-pixel) score norms, and CFG is also forced on once t ≤ guidance_high. The activation time is shared by the whole batch, and it is training-free.

For the chosen claim: SiT-XL/2 (REPA) on class-conditional ImageNet 256×256, SDE (Euler–Maruyama) sampler, 50 steps, 10k samples, batch size B = 32. Interval Guidance baseline: ω = 1.8, t_l = 0, t_h = 0.7. Ours: ω = 1.9, log β* = 5.9. Each is run with three random seeds, and FID and IS are reported.

### Claim
On ImageNet 256×256 with SiT-XL/2 (REPA), SDE sampler, 50 steps, 10k samples and B = 32, adaptive CFG activation (ω = 1.9, log β* = 5.9) gives FID 4.98 ± 0.06 and IS 298.1 ± 2.6 over 3 seeds, vs. FID 5.18 ± 0.08 and IS 284.1 ± 3.3 for Interval Guidance (ω = 1.8, t_h = 0.7). It has lower FID and higher IS on every seed.

### Claim Source
Table 4, page 10

### Metric
FID (lower is better) and IS (higher is better) on 10k samples; ± is std over 3 random seeds (0, 1, 2)

### Comparison
Information-bottleneck adaptive CFG activation vs. Interval Guidance (fixed interval t ∈ [0, 0.7]), same model, sampler, step count, sample count and batch size; guidance scales differ (1.9 vs. 1.8)

### Falsification Criterion
Over 3+ seeds in this setting, the adaptive method's mean FID is not lower than Interval Guidance's by more than about one seed std (i.e. gap under ~0.08), or its IS gain disappears. Another refutation: the gain vanishes when Interval Guidance is run at the same ω = 1.9.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=455x244 at 0x1CBE00D8290>

### Image Kind
table

### Caption
Table 4: Multi-seed stability. FID and IS over three seeds on SiT-XL/2.

### Arxiv Url
https://arxiv.org/abs/2610.13369

### Openreview Url
https://openreview.net/forum?id=wfY4Srt4qX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.13369

###  Split
train

---

## Paper 872
### Arxiv Id
2610.13730

### Title
SeoulMMOD: A Large-Scale Multimodal Origin-Destination Flow Benchmark

### Authors
['Taeyoung Yu', 'Seonbin Jo', 'Jiwon Kim', 'Junyoung Byun']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Origin-destination (OD) flow forecasting predicts how many trips will go from each zone to each other zone in the next hours, which feeds timetable planning, bus control and shared-fleet rebalancing. Public OD benchmarks usually cover one transport mode, or at most two, and span weeks to months, so it is hard to tell whether a demand change is a shift between modes or a change in total travel, or whether models generalize across years. SeoulMMOD releases three years (2023-2025) of hourly OD flows for six intra-urban modes (metro bus, local bus, subway, walk, car, other) across Seoul's 25 districts (625 OD pairs) and 426 sub-districts (181,476 OD pairs), estimated from KT mobile-network signalling data published by the Seoul Metropolitan Government, plus travel time/distance, calendar, rainfall and POI signals.

### Method
Task: given the past T hours of OD flow for all P = Z² OD pairs and M = 6 modes, predict the next H hours (T = H; H ∈ {6, 12, 24}). The main split is chronological 70/10/20 train/val/test within calendar year 2024. All learned baselines run through BasicTS-compatible configs with Adam, up to 100 epochs, early stopping (patience 10 where enabled), masked-MAE loss, and checkpoint selection on validation MAE; metrics are MAE, RMSE and wMAPE in trip-count units after inverse scaling.

For the joint-vs-separate comparison (Section 4.4), four spatio-temporal models (STID, AGCRN, STAEformer, MTGNN) are trained at the district level, 24h→24h horizon, in two ways: 'Joint' uses the six modes as input and output channels of one model (output dimension 6, no explicit cross-mode mechanism); 'Sep' trains one model per mode. Per-mode and average test MAE are compared.

### Claim
At the district level (625 OD pairs, 24h→24h, 2024 test split), training one STID model per mode lowers average MAE from 24.63 (joint six-mode model) to 20.34 (−17.4%), with Sep better on all six modes; the average-MAE advantage also holds for AGCRN (30.37 → 26.13, Sep better on all six modes) and MTGNN (27.40 → 23.91, though Sep is worse on 'other').

### Claim Source
Table 4, page 9

### Metric
Test MAE in estimated trips per OD pair per hour, lower is better; single run per setting, no error bars or seeds reported

### Comparison
One model per mode (Sep) vs. one joint six-output model (Joint), same architecture, split, horizon and training protocol; STID is the primary (cheapest) case, AGCRN, STAEformer and MTGNN are the other three

### Falsification Criterion
Re-running STID on the district 24h→24h task (ideally over several seeds), the per-mode models' average MAE is not clearly below the joint model's (e.g. the relative reduction is under ~5% or within seed-to-seed spread), or Sep loses on several modes.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x386 at 0x1CBE00D82F0>

### Image Kind
table

### Caption
Table 4: Joint training vs one model per mode for four spatio-temporal models at the district 24h horizon. Bold marks the lower MAE per (model, mode). ∆ is (Sep − Joint)/Joint.

### Arxiv Url
https://arxiv.org/abs/2610.13730

### Openreview Url
https://openreview.net/forum?id=9Odwt5ID8o

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.13730

###  Split
train

---

## Paper 873
### Arxiv Id
2610.13915

### Title
Where to Look Matters: Rethinking Sub-Volume Sampling in 3D Medical Self-supervised Learning

### Authors
['Junkai Liu', 'Le Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Self-supervised pretraining for 3D medical images (CT/MRI) typically trains on fixed-size sub-volumes drawn by random cropping from each scan. Even after foreground cropping, random crops often land on body boundaries, homogeneous tissue or regions already seen, so much of the fixed crop budget goes to low-information views. The paper asks whether choosing where to crop, rather than cropping uniformly at random, improves the representations learned by existing 3D medical SSL methods without changing their objectives or architectures.

### Method
VolumeProbe-Lite builds, offline and without training, a per-volume bank of K = 40 crop centers in normalized coordinates. Each volume is divided into a coarse 4x4x2 grid of bins; bins are scored by A(v) + alpha*I(v), where the anatomy term A is a location prior (1 minus a z-down-weighted distance to the volume center) plus a margin from the volume boundary, and the informativeness term I is the normalized mean gradient magnitude plus normalized intensity entropy. The top M = 24 bins are refined into the bin center plus up to six axis-offset neighbors, rescored on a crop-sized local patch, and K centers are picked greedily by maximizing A + alpha*I - beta*D, where D is an axis-wise product redundancy penalty against centers already in the bank (alpha = beta = 1, eta = 0.35).

During pretraining, 70% of crop centers are drawn from the cached bank (each center jittered per axis by a uniform integer offset within +/-round(0.05 x the crop size on that axis), then clipped to the image) and 30% by standard random cropping; everything else follows the official VoCo / S2DC / MedGMAE recipes (VoCo-10k corpus of ~9.9k CT volumes, 100k steps; VoCo uses one 64^3 crop, S2DC one 96^3 crop). The pretrained encoders are fine-tuned as Swin-UNETR (VoCo, S2DC) for segmentation on BTCV, AMOS, WORD and Atlas-MRI with 1%, 10% and 100% of labels (1000 epochs for 100%), reporting Dice. The baseline is the same SSL method with random cropping.

### Claim
Replacing random cropping with VolumeProbe-Lite during VoCo pretraining raises AMOS 100%-label segmentation Dice from 84.44 ± 0.1 to 87.52 ± 0.1 (WORD 100%: 84.06 ± 0.2 to 85.56 ± 0.2), and for S2DC raises AMOS 100% Dice from 84.68 ± 0.2 to 87.17 ± 0.1; for VoCo on AMOS 100% it also beats the strongest matched non-random sampler, Uniform-Grid bank sampling (85.79; Table 4, page 7, single run without std).

### Claim Source
Table 9, page 20 (Appendix C.1; same means as Table 1, page 6)

### Metric
Dice score (%) on the official test split, higher is better; ± is std over three downstream fine-tuning runs (different optimization seeds for 100% labels), not over pretraining runs

### Comparison
VoCo + VolumeProbe-Lite vs. VoCo with random cropping; S2DC + VolumeProbe-Lite vs. S2DC with random cropping; same data, steps, crop size and downstream protocol. Secondary: VoCo + VolumeProbe-Lite vs. VoCo with matched Uniform-Grid / Center-Biased bank sampling (same 70/30 bank/random mix, Table 4)

### Falsification Criterion
With matched pretraining (same corpus, steps and settings) and the same fine-tuning protocol, VoCo + VolumeProbe-Lite does not exceed random-crop VoCo on AMOS 100%-label Dice by clearly more than run-to-run std (e.g. gain under ~1 Dice point), or the gain disappears when pretraining is repeated with a different seed.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x361 at 0x1CBE00D84A0>

### Image Kind
table

### Caption
Table 9: Multi-run robustness on segmentation tasks. Dice Score (%) is reported as mean±std over three independent runs.

### Arxiv Url
https://arxiv.org/abs/2610.13915

### Openreview Url
https://openreview.net/forum?id=gPf82LsVMO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.13915

###  Split
train

---

## Paper 874
### Arxiv Id
2610.14315

### Title
MvFFN: Multi-view Floor-Plan Feed-Forward Network for Unposed Wide-Baseline Panorama Layout Reconstruction

### Authors
['Yuguang Li', 'Yichuan (Ethan) Deng', 'Zixuan Liu', 'Ivaylo Boyadzhiev', 'Xiuyuan Wu', 'Xinyu Zou', 'Linda Shapiro', 'Alex Colburn']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reconstructing a multi-room floor plan and the camera poses from a few unposed, wide-baseline 360° indoor panoramas is useful for real-estate tours, AR and digital twins, but existing systems assume known poses, small baselines or human-in-the-loop correction. Modular pipelines that first estimate poses, then per-view geometry, then vectorize a top-down layout tend to produce duplicate or missing walls and wrong junctions when poses and fused geometry are noisy. The paper asks whether predicting local cross-view wall instances and within-room wall connectivity directly from the images gives more accurate structured floor plans.

### Method
MvFFN is a feed-forward multi-view transformer over panorama column tokens (EfficientNet-v2 + height compression, 256 column patches per view). Stage 1 trains a 12-layer VGGT-style alternating-attention geometry branch to predict 3-DoF camera poses, floor boundaries, floor point maps and wall-line parameters. It is conditioned on camera rotations from 2-view CovisPose + spanning tree, and its early global attention is masked using CovisPose correspondences. Stage 2 freezes this branch and trains a semantic branch fused with the frozen geometry tokens, plus a 4-layer query decoder. For every anchor column it predicts the Multi-view Ordered Wall Instance Segmentation (MOIS) field: which columns in all views belong to the anchor's wall and to its next K-1 = 2 clockwise adjacent walls in the same room.

A deterministic Layout Chaining step clusters these dense predictions into global wall instances and directed within-room adjacency, takes longest paths as room wall sequences, fits wall lines from predicted point maps, and intersects consecutive walls to obtain corners. Baselines are modular pipelines: CovisPose+greedy spanning tree poses, LGT-Net per-panorama boundaries (pretrained ZInD checkpoint), and either LGT heuristic post-processing (LGT-PP) or RoomFormer/PolyRoom fine-tuned on ZInD-XV top-down density maps. A GT-pose LGT-PP variant is included as a control. Evaluation uses instance-matched wall and junction precision/recall/F1 and matched-wall distance on 5-view and 8-view test tuples of ZInD-XV.

### Claim
On ZInD-XV, MvFFN + Layout Chaining reaches 5-view wall F1 88.1 and junction F1 73.3 (8-view: 88.4 / 75.0), versus 73.4 / 57.3 (8-view: 74.5 / 59.1) for the strongest modular baseline CovisPose + LGT-Net + LGT-PP, and it also beats that baseline given ground-truth poses (74.4 / 58.1; 8-view 75.3 / 59.9).

### Claim Source
Table 2, page 8

### Metric
Instance-matched wall and junction F1 (%, higher is better), plus precision, recall and matched-wall distance in cm (lower is better). Single numbers with no seeds, standard deviations or confidence intervals.

### Comparison
MvFFN + Layout Chaining vs. modular pipelines CovisPose + RoomFormer, CovisPose + PolyRoom, CovisPose + LGT-Net + LGT-PP, and GT-pose + LGT-Net + LGT-PP, on the same 5-view and 8-view ZInD-XV test tuples

### Falsification Criterion
A retrained MvFFN does not exceed CovisPose + LGT-Net + LGT-PP by a clear margin (e.g., more than 5 F1 points) in wall F1 and junction F1 at 5 and 8 views on the ZInD-XV test tuples, or it does not beat the GT-pose LGT-PP control.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x263 at 0x1CBE00D85C0>

### Image Kind
table

### Caption
Table 2: Floor-layout evaluation on ZInD-XV. Distance is in cm. Geom. denotes the intermediate geometric input and Layout denotes the vectorization backend. GT-pose denotes a control group.

### Arxiv Url
https://arxiv.org/abs/2610.14315

### Openreview Url
https://openreview.net/forum?id=Jj9p7hflDa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.14315

###  Split
train

---

## Paper 875
### Arxiv Id
2610.14497

### Title
DEFT: Disentanglement-Enhanced Fine-Tuning for EEG Foundation Models

### Authors
['Yuqiu Deng', 'Muyun Jiang', 'Zongpeng Zhang', 'Mingqing Xiao', 'Yansen Wang', 'Peiliang Gong', 'XINLIANG ZHOU', 'Yi Ding', 'Ziyu Jia', 'Cuntai Guan', 'Chenyu Liu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
EEG foundation models (EFMs) such as CBraMod, LaBraM, CodeBrain and CSBrain are pretrained on large multi-subject EEG corpora and then fine-tuned with a classification head for downstream tasks. The paper argues that pretrained EFM tokens make subject identity easy to read out, so in cross-subject (subject-disjoint) evaluation the downstream head has to discount subject-specific structure while also learning the task. It proposes splitting the pretrained tokens into a task 'content' branch and a subject 'style' branch before classification.

### Method
DEFT is a post-backbone adapter (about 2.07M parameters). The backbone token grid Z (M channel groups x W windows x D) is averaged over channel groups to a window sequence. A Recursive Gaussian Disentangler runs four alternating precision-weighted Gaussian (Kalman-style) updates: a style branch with identity transition and a content branch with a gated mixture of 16 learnable transition matrices, where each branch update first subtracts a learnably gated copy of the other branch's current estimate. The window-level content and style are put back into the token grid with a residual (z_mw - mean_w + c_w), and only the content tokens go to the classification head.

Training loss = cross-entropy on the content branch + λ_ord·max(0, m + Var(S) − Var(C)) + λ_sty·Var(S) (temporal variance across windows) + λ_con·supervised contrastive loss on trial-pooled style vectors with same-subject positives (subject-balanced sampler; subject IDs used only in training) + λ_rec·reconstruction of the mixed window features from content via FiLM parameters predicted from pooled style. The backbone, adapter and head are all fine-tuned (AdamW, lr 1e-4, batch 64, 20 epochs; CBraMod weights λ_ord 0.1, λ_sty 0.01-0.02, λ_con 0.2, λ_rec 0.02). The vanilla baseline fine-tunes the same backbone and head without the adapter. Checkpoints are selected on a subject-disjoint validation split.

### Claim
With the CBraMod backbone under subject-disjoint evaluation, DEFT reaches balanced accuracy 0.7292 ± 0.0059 on MentalArith. (binary workload) and 0.5579 ± 0.0310 on BCIC-IV-2a (4-class motor imagery), beating a parameter-matched Generic Adapter (0.6597 ± 0.0371 and 0.4806 ± 0.0403; +0.070 and +0.077) and vanilla fine-tuning (0.6316 ± 0.0148 and 0.4630 ± 0.0327; +0.098 and +0.095).

### Claim Source
Table 1, page 7 (CBraMod rows); parameter-matched adapter control in Table 15, page 27

### Metric
Test balanced accuracy (B-ACC), higher is better; mean ± std over seeds 0-2

### Comparison
DEFT adapter + fine-tuning vs. (a) a parameter-matched Generic Adapter (MLP between backbone and classifier, task loss only, same subject-balanced sampler) and (b) vanilla fine-tuning (backbone + head), all from the same public CBraMod checkpoint, same split, same backbone update policy

### Falsification Criterion
Re-running CBraMod Generic Adapter vs. DEFT (and vanilla vs. DEFT) for 3 seeds on the paper's subject-disjoint splits, the mean B-ACC gain of DEFT over the Generic Adapter on MentalArith. or on BCIC-IV-2a is below ~0.03 or not larger than the seed std of either arm.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x861 at 0x1CBE00D86E0>

### Image Kind
table

### Caption
Table 1: Main results on six representative downstream datasets. All metrics report multi-seed mean±std over available seeds. Bold marks the best value in each metric column, and Delta is the absolute improvement of DEFT over vanilla fine-tuning. Chance B-ACC is 0.250, 0.111, 0.200, 0.500, 0.333, and 0.500 for BCIC-IV-2a, FACED, ISRUC-S1, MentalArith., BCIC-Speech, and Mumtaz2016, respectively.

### Arxiv Url
https://arxiv.org/abs/2610.14497

### Openreview Url
https://openreview.net/forum?id=raum5BFSpu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.14497

###  Split
train

---

## Paper 876
### Arxiv Id
2610.14939

### Title
VC-OPD: Visual Counterfactual On-Policy Distillation for Grounded Vision-Language Reasoning

### Authors
['Jiahe Feng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
GRPO-style reinforcement learning has improved reasoning in vision-language models (VLMs), but its sequence-level reward gives little credit assignment to individual tokens. On-policy distillation (OPD) fixes this by letting a larger teacher score every token of student-generated responses, giving a dense per-token signal. Standard OPD, however, weights all teacher-preferred tokens equally, even though many tokens in a VLM's reasoning are generic templates or language-prior continuations that do not depend on the image. The paper asks whether focusing distillation on image-dependent tokens improves multimodal reasoning.

### Method
VC-OPD has two stages. Stage I warm-starts the student with supervised fine-tuning on teacher-generated responses whose boxed final answer is correct. Stage II is on-policy distillation: the student samples a response under the real image; the teacher scores the same response twice, once with the original image and once with a counterfactual image (default: 60% patch dropout). The per-token direction term is log p_teacher(original) - log p_student (the standard reverse-KL OPD signal, normalized). The visual-dependence score is log p_teacher(original) - log p_teacher(counterfactual); it is turned into a soft weight sigmoid((delta - tau)/T), tuned so roughly 10% of tokens are emphasized, and then mass-normalized so the weights in each response sum to the number of response tokens. The token advantage is weight x direction, used in a policy-gradient loss.

Main setting: student Qwen2.5-VL-3B-Instruct, teacher Qwen2.5-VL-7B-Instruct, training on ViRL39K (~39K verifiable visual reasoning examples) for 200 optimization steps with the verl framework (lr 5e-6, max response length 8192). Baselines from the same student checkpoint: GRPO, PAPO, and RKL (vanilla reverse-KL on-policy distillation). Evaluation is exact-match accuracy at the '@8' setting with temperature 1.0 on seven benchmarks (Geometry3K, MathVerse, MathVista, We-Math, MMMU-Pro, LogicVista, Super-CLEVR Counting), with the unweighted mean reported.

### Claim
With a Qwen2.5-VL-7B teacher and Qwen2.5-VL-3B student trained on ViRL39K, VC-OPD reaches 48.87 average exact-match accuracy over seven multimodal reasoning benchmarks, vs. 46.64 for reverse-KL on-policy distillation (RKL) and 44.47 for GRPO, and beats RKL on all seven benchmarks.

### Claim Source
Table 1, page 7

### Metric
Exact-match accuracy (%) after answer extraction, @8 setting at temperature 1.0, unweighted mean over 7 benchmarks; higher is better. No ± reported (single run, no seeds or confidence intervals).

### Comparison
VC-OPD vs. RKL (vanilla on-policy distillation), GRPO and PAPO, all from the same Qwen2.5-VL-3B-Instruct checkpoint and 7B teacher, same data and training budget

### Falsification Criterion
Under the 7B-teacher / 3B-student setting, VC-OPD's 7-benchmark average is not clearly above RKL's (e.g. gain under ~1 point, or within the run-to-run spread across a few seeds), or VC-OPD fails to beat RKL on most of the seven benchmarks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x802 at 0x1CBE00D8800>

### Image Kind
table

### Caption
Table 1: Main results on multimodal reasoning benchmarks. We report exact-match accuracy under the @8 setting with inference temperature 1.0. Avg. denotes the unweighted average over all listed benchmarks.

### Arxiv Url
https://arxiv.org/abs/2610.14939

### Openreview Url
https://openreview.net/forum?id=UIRHh7xJPJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.14939

###  Split
train

---

## Paper 877
### Arxiv Id
2610.15711

### Title
What DNA Foundation Models Learn Beyond Sequence Composition

### Authors
['Vincenzo Y. Civale', 'Andrew Bagdanov', 'Alberto Magi']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
DNA foundation models (FMs) are often evaluated on genomic classification tasks such as promoters, enhancers, splice sites and transcription-factor binding. Many of these tasks can be partly solved from short-motif frequencies and nucleotide content alone, yet FM evaluations rarely include a simple compositional control such as normalized k-mer counts. The paper asks whether frozen FM embeddings carry predictive information beyond global k-mer composition, and which models actually add value when combined with it.

### Method
The authors use 57 classification datasets from the DNA Foundation Models Benchmark (Feng et al., 2025), with the train/test splits that the benchmark provides. For each sequence they compute L1-normalized global 6-mer frequencies (4096 dimensions, K6) and frozen, mean-pooled final-layer embeddings X from five FMs: NTv3-650M, Caduceus-Ph, HyenaDNA, DNABERT-2 and Evo2-1B. No features are scaled.

In the T6 incremental-utility protocol, a Random Forest is trained on K6 alone and on the concatenation [K6; X] (fixed order: 6-mer then FM). Model selection happens within the training split by stratified 4-fold CV (shuffle, seed 42) over 200 or 500 trees, with max depth 20, sqrt feature subsampling and min split size 2. Tuning uses AUROC for binary tasks and accuracy for multiclass tasks. The selected model is refit and evaluated on the held-out test split. The reported quantity is ΔMCC = MCC([K6; X]) − MCC(K6) per dataset, summarized as mean, median and the count of datasets that improve.

### Claim
Under a matched Random Forest protocol on 57 genomic classification datasets, concatenating frozen mean-pooled NTv3-650M embeddings with 6-mer frequencies improves test MCC over 6-mer features alone on 46/57 datasets (mean ΔMCC +0.072, median +0.055), whereas HyenaDNA, DNABERT-2 and Evo2-1B lower mean MCC (−0.016, −0.034, −0.075).

### Claim Source
Table 2, page 5

### Metric
Test MCC difference (higher = FM adds value), [6-mer; FM] minus 6-mer alone, per dataset; mean, median and count of improved datasets over 57. Single run per dataset; no error bars, seeds or significance test reported for this comparison.

### Comparison
Random Forest on [6-mer; FM embedding] vs. the same Random Forest protocol on 6-mer frequencies alone, for each of five FMs

### Falsification Criterion
Rerunning the matched protocol (with the 6-mer baseline refit under the same CV) gives NTv3 a mean ΔMCC near zero or negative, or improves clearly fewer than half of the 57 datasets; or HyenaDNA, DNABERT-2 and Evo2 show gains comparable to NTv3.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x311 at 0x1CBE00D8860>

### Image Kind
table

### Caption
Table 2: Incremental utility in the T6 protocol, using exact 6-mer frequencies and frozen, mean-pooled FM embeddings. Differences are test MCC of [6-mer; FM] minus test MCC of 6-mer alone. Positive/negative/tie counts are based on unrounded dataset-level differences.

### Arxiv Url
https://arxiv.org/abs/2610.15711

### Openreview Url
https://openreview.net/forum?id=2xsiapjtot

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.15711

###  Split
train

---

## Paper 878
### Arxiv Id
2610.15888

### Title
Variance-Optimal State Resampling for Reinforcement Learning with Verifiable Rewards

### Authors
['Yibo Wang', 'Yuanxin Liu', 'Zhaoran Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In GRPO-style RL with verifiable rewards, a rollout group where every sample fails (or every sample succeeds) has zero group-relative advantage and gives no gradient. On hard tasks most groups launched from the initial prompt fail, so much of the rollout budget is wasted. Intermediate states partway along a trajectory often give mixed outcomes, which carry learning signal, but on-policy rollouts from the prompt rarely reach them. The paper asks which state distribution minimizes the variance of the policy-gradient estimator under a fixed rollout budget. Under homogeneity assumptions it derives a Neyman allocation µ(s) ∝ d^π(s) σ^π(s), where σ^π(s) is the standard deviation of the reward from state s.

### Method
VSR (Variance-driven State Resampling) is a plug-in to GRPO/GiGPO. It keeps a recency-windowed replay buffer of prefix states taken from recent successful trajectories, which stands in for d^π. A replay ratio ρ of each batch is launched from buffered prefixes instead of fresh prompts. Prefixes are sampled in proportion to a zero-cost score σ̂ = sqrt(p̂(1−p̂)) with p̂ = (1−α)·p0(x) + α·R(τ), where α is the prefix's normalized position in the trajectory and p0(x) is the success rate of the prompt's fresh rollout group. Prefix tokens are masked out of the loss, and the usual group-relative loss is applied to the newly generated continuations. No density-ratio correction is applied.

In the agentic setting, Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct are trained with GiGPO as the base algorithm on Sokoban and three BabyAI levels (SynthLoc, OneRoom, MiniBoss). The buffer is filled only from the model's own trajectories, with no expert cold start. Hyperparameters (Table 5): replay ratio 0.3, recency window 5 steps, group size 8, batch size 32, learning rate 1e-6, no KL penalty, max response length 256, 150 updates for 1.5B, on one H200. GiGPO and VSR+GiGPO use matched model, environment, reward and training settings. Success rate is averaged over 128 fixed map seeds per environment.

### Claim
On BabyAI with Qwen2.5-1.5B-Instruct, adding VSR to GiGPO raises average success over SynthLoc/OneRoom/MiniBoss from 30.4% to 47.6% (SynthLoc 32.3→51.2, OneRoom 27.9→54.6, MiniBoss 30.9→36.9). Three independent VSR runs average 48.2 ± 2.4 SD.

### Claim Source
Table 2, page 8 (VSR repeat runs: Table 7, page 26)

### Metric
Task success rate (%) over 128 fixed map seeds per level, higher is better. The Table 2 entries are single training runs with no error bars. The only reported run-to-run spread is for VSR on Qwen2.5-1.5B BabyAI (runs 47.6/50.8/46.1, mean 48.2 ± 2.4 SD).

### Comparison
VSR+GiGPO vs. GiGPO under matched model, environment, reward and training settings (Qwen2.5-1.5B-Instruct, BabyAI average)

### Falsification Criterion
A matched reproduction gives a BabyAI average for VSR+GiGPO that is not clearly above GiGPO. For example, the gap is under about 5 points, or it falls within the run-to-run spread of the two methods when each is trained with several seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1077x333 at 0x1CBE00D8A10>

### Image Kind
table

### Caption
Table 2: Agentic-task success rates (%) on Sokoban and BabyAI. Best result is in bold.

### Arxiv Url
https://arxiv.org/abs/2610.15888

### Openreview Url
https://openreview.net/forum?id=ZqLrUQLTaa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.15888

###  Split
train

---

## Paper 879
### Arxiv Id
2610.16161

### Title
Fisher information and the geometry of memorization in neural networks

### Authors
['Daniel Bernstein', 'Chase Goddard', 'Luca Di Carlo', 'Vudtiwat Ngampruetikorn', 'David Schwab']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural networks can memorize their training data, including random inputs and wrong labels, yet still learn features that generalize. Recent work on language models (Merullo et al., 2025) argued that the top of the Fisher information (loss-curvature) eigenspectrum holds generalizing structure while low-curvature directions hold memorized samples, so projecting weights onto top Fisher directions can remove memorized content. The intuition is that the Fisher is an average of per-sample Fishers: directions shared across many samples add up, while sample-specific directions are diluted by a factor of about 1/|D|. This paper tests that picture in controlled settings where the memorized content is known: CIFAR-10 image classifiers with injected noise, a small transformer doing in-context regression, and a solvable linear model.

### Method
Input-noise setting: the CIFAR-10 training set is augmented with 500 synthetic images (1% of the training set). Each is sampled from a Gaussian whose mean and variance match a randomly chosen CIFAR-10 class, and it is given the label of an independently chosen random class, so it can only be fit by memorization. A ResNet-20 is trained to 100% training accuracy (200 epochs, SGD, lr 0.1 decayed 10x at epochs 100 and 150, batch size 128, weight decay 1e-4, momentum 0.9).

For one layer at a time, the exact per-layer Fisher F = (1/N) Σ_i Σ_c p(c|x_i) s_ic s_ic^T, with s_ic the gradient of log p(c|x_i) with respect to that layer's weights, is computed over the full training set (CIFAR-10 plus Gaussian images) and diagonalized (no K-FAC approximation). The layer's weights are then projected onto the span of the top-k eigenvectors, all other layers are left unchanged, BatchNorm statistics are re-estimated, and accuracy is measured on CIFAR-10 train, CIFAR-10 test and the Gaussian set (under their assigned labels) as a function of k.

### Claim
Projecting the first conv layer of a ResNet-20 (trained on CIFAR-10 plus 500 memorized Gaussian images) onto its top k ≈ 45 Fisher eigenvectors keeps CIFAR-10 train/test accuracy at about 94%/78% (vs. 100%/83% unprojected) while accuracy on the memorized Gaussian images is only about 23%; the same projection on the last layer gives no such separation.

### Claim Source
Figure 1A (and 1B), page 4

### Metric
Classification accuracy (higher is better) on CIFAR-10 train, CIFAR-10 test, and the 500 Gaussian images under their assigned labels, as a function of the number k of retained top Fisher eigenvectors. Shaded bands are shown but not defined in the caption (Appendix Fig. 7 reports per-layer curves averaged over n = 4 models). Values below are read off the plot and are approximate.

### Comparison
Accuracy on clean CIFAR-10 (train and test) vs. accuracy on memorized Gaussian images after the same first-layer Fisher projection, across k; also first layer vs. last layer.

### Falsification Criterion
After retraining the setup and projecting the first conv layer onto its top-k Fisher eigenvectors (Fisher computed on the full training set), there is no k at which CIFAR-10 test accuracy is within ~5 points of the unprojected model while Gaussian-set accuracy is below ~40%, i.e. the clean and memorized curves rise together as they do for the last layer.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x697 at 0x1CBE00D8A70>

### Image Kind
figure

### Caption
Figure 1: Layer-dependent decoupling of memorization and generalization via Fisher projection: memorized Gaussian images. Classification accuracy as a function of the number of retained top Fisher eigenvectors k, computed over the full training set (CIFAR-10 and Gaussian images) for a single layer of a ResNet-20. Green: CIFAR-10 test; blue: CIFAR-10 train; red: memorized Gaussian samples. A) In the first layer, CIFAR-10 train and test accuracy rise in tandem and reach a maximum at k ≈ 45, while accuracy on memorized Gaussian samples remains at ≈ 30%, demonstrating selective de-memorization at negligible cost to generalization. B) In the last layer, all three curves rise sharply even for very small k, with no separation between them at any point, indicating that memorized and structured representations have merged and can no longer be separated.

### Arxiv Url
https://arxiv.org/abs/2610.16161

### Openreview Url
https://openreview.net/forum?id=NirHtZJlvn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.16161

###  Split
train

---

## Paper 880
### Arxiv Id
2610.16177

### Title
DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation

### Authors
['ZHIFAN ZENG', 'Wenbo Xiao', 'Arcot Sowmya', 'Changming Sun']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Open-vocabulary 3D segmentation on 3D Gaussian Splatting (3DGS) asks which Gaussians belong to the object named by a free-form text query. Most methods give each Gaussian a single semantic feature (a CLIP embedding or an instance ID), usually learned by 1-4 hours of per-scene gradient training. Recent closed-form approaches such as Splat Feature Solver remove that training. Either way, a Gaussian that sits on the boundary between two objects must commit to one feature, which blurs or aliases rendered mask edges and hurts retrieval accuracy.

### Method
DIGS starts from a fixed, pre-reconstructed Mip-Splatting scene (30k iterations) and runs two training-free stages. Stage 1 (class-agnostic mapping) streams the training frames. For each frame it computes SAM ViT-H automatic masks (after mask NMS), Hungarian-matches them on IoU to a label map rendered from the current state, and back-projects the matched labels onto each pixel's top-K contributing Gaussians. Each Gaussian keeps an evidence accumulator, updated by a tempered Dirichlet rule H_ij += eta_i W_ij with eta_i = tau / (S_i + W_i + tau), and sparsified to its top-M labels. A visibility-aware decay is applied first, and per-instance match/miss counters filter out unstable instances. Label maps are rendered by 'late argmax', which takes the argmax over labels of the alpha-weighted sum of each contributing Gaussian's top-M distribution, instead of giving each Gaussian a hard label before rendering. Hyperparameters: tau=5, M=3, gamma=0.95, theta_iou=0.4, lambda=0.7.

Stage 2 renders each stable instance in isolation from its top-B training views and averages Open CLIP ViT-B/16 image embeddings of the crops. In the LLM+CLIP variant, GPT-4.1 receives paired context and isolated view crops of the instance and writes a one-line attribute description. That description's CLIP-text embedding is fused as lambda*visual + (1-lambda)*text with lambda=0.7. A query is CLIP-text-encoded and matched by cosine similarity to pick one instance. The deployed numbers also apply retrieval thresholds: a top-1/top-2 cosine-margin filter Delta_min=0.12 and an absolute fused-cosine floor sigma_abs=0.25 (Appendix D.1). The paper does not say what is output when a query is rejected. For an accepted query, the predicted mask is the late-argmax label map at the test view restricted to that instance. Evaluation follows the OpenGaussian 3D-native protocol on LERF-OVS (4 scenes) with mIoU and mAcc@0.25.

### Claim
On LERF-OVS under the OpenGaussian 3D-native protocol, DIGS (LLM+CLIP) reaches 71.95 mean mIoU versus 62.16 for the authors' reproduction of the training-free Splat Feature Solver and 60.55 for their reproduction of LaGa, and DIGS has the higher mIoU on every one of the four scenes.

### Claim Source
Table 2, page 8

### Metric
mIoU (%) per scene and mean over the 4 LERF-OVS scenes, higher is better; mAcc@0.25 also reported. Single run, no error bars or seeds reported (the paper's checklist answers [No] on statistical significance).

### Comparison
DIGS (LLM+CLIP) and DIGS (CLIP only) vs. Splat Feature Solver† and LaGa† (both re-run by the authors under the same protocol); other rows are copied from papers or re-evaluated by OpenGaussian.

### Falsification Criterion
Running the released DIGS code (with the released description cache) and the SFS code under the OpenGaussian LERF-OVS protocol gives a DIGS (LLM+CLIP) mean mIoU that is not clearly above SFS, e.g. a gap under about 3 mIoU, or SFS winning on two or more of the four scenes.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x522 at 0x1CBE00D8C20>

### Image Kind
table

### Caption
Table 2: LERF-OVS (mIoU / mAcc, %). OpenGaussian (OG) 3D-native protocol unless ‡ (LangSplat-family 2D). ∗ re-eval by OG [8]; † our reproduction; unmarked: paper-reported.

### Arxiv Url
https://arxiv.org/abs/2610.16177

### Openreview Url
https://openreview.net/forum?id=5pWANdn0Cl

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.16177

###  Split
train

---
