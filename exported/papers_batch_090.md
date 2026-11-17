# NeurIPS 2026 Papers — Batch 90

## Paper 891
### Arxiv Id
2610.19472

### Title
MemCode: Discrete Semantic Representations for Long-Term Agent Memory

### Authors
['Xin Li', 'Liang Hu', 'Duoqian Miao', 'Ming Peng', 'Qi Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM agents that talk to users across many sessions need an external long-term memory, because model weights are static and long contexts are expensive and poorly used. Most memory systems write dialogue fragments into a store and retrieve them by nearest-neighbor search over dense embeddings. The paper argues that this has two problems: fragments detached from the dialogue lose speakers, times and referents, so they are hard to retrieve, and dense nearest-neighbor search misses evidence that is logically related to the question but lexically distant. Benchmarks such as LoCoMo and LongMemEval-S test this with multi-hop, temporal, open-domain and single-hop questions over long multi-session conversations.

### Method
MemCode ingests a conversation turn by turn. An LLM (the same backbone as the answerer, here GPT-4o-mini) rewrites each turn, with the last 10 sentences of the previous turn as read-only background (LoCoMo setting, Table 7), into self-contained atomic memory units (AMUs): canonicalized facts with resolved speakers, absolute timestamps and pointers to the source utterances. Each AMU gets two index keys: a 768-d bge-base-en-v1.5 dense vector (FAISS), and a discrete fingerprint from a VQ-VAE built on a T5-base encoder with a stride-1 projection and a 1024-entry codebook. The VQ-VAE is trained once on DailyDialog context-response pairs (predict the response from the quantized context) and frozen before evaluation; adjacent duplicate codes are removed to form the fingerprint.

At query time, Path A retrieves the top 20 AMUs by dense similarity. Path B builds a code co-occurrence matrix over all AMU fingerprints, scores each code reached in one hop from the query's codes by source-code IDF times transition probability, scores each AMU by its best code, and adds the top 20 AMUs not already retrieved by Path A. Source pointers recover raw dialogue turns (25 on LoCoMo), and the evidence is sorted by time and given to the LLM for a single answer call. GPT-4o-mini judges answers against the reference (LLM-as-a-judge accuracy). The claim below uses MemCode without the optional asynchronous consolidation stage.

### Claim
On LoCoMo with GPT-4o-mini as writer/reader, MemCode (without consolidation) reaches 78.12% overall accuracy (six-run mean 78.26 ± 0.35), beating the strongest baseline Full Text (73.83%) by 4.3 points and LightMem (71.95%) by 6.2 points.

### Claim Source
Table 2, page 8 (GPT-4o-mini block); repeated-run variability in Appendix Table 9, page 17

### Metric
Overall LLM-as-a-judge accuracy (%) on 1,540 LoCoMo questions, higher is better. Table 2 gives single runs with no error bars; Appendix Table 9 reports six repeated MemCode runs (mean ± std 78.26 ± 0.35, range 77.86-78.70). No repeated runs are reported for baselines.

### Comparison
MemCode vs. Full Text, Naive RAG, A-MEM, MemoryOS, Mem0 and LightMem, all with GPT-4o-mini as backbone and GPT-4o-mini as judge, under the same incremental turn-by-turn ingestion protocol

### Falsification Criterion
A reimplementation of MemCode on LoCoMo with GPT-4o-mini does not exceed Full Text (full conversation in context, same backbone and judge) by more than about 1 point overall, or does not exceed LightMem by more than about 1 point.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x605 at 0x1CBE00D9790>

### Image Kind
table

### Caption
Table 2: Category-level accuracy and memory-construction cost on LoCoMo. Asyn. denotes asynchronous consolidation. Bold and underline denote the best and 2nd-best results on each backbone.

### Arxiv Url
https://arxiv.org/abs/2610.19472

### Openreview Url
https://openreview.net/forum?id=PYZcd99axs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.19472

###  Split
train

---

## Paper 892
### Arxiv Id
2610.19559

### Title
Learning Visual Speech Representations via Cross-Modal Distillation and Joint Face-Lip Modeling

### Authors
['Jingxuan Zhang', 'Genshun Wan', 'Jia Pan', 'Jianqing Gao', 'Yumei Zhang', 'Lichen Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Lipreading (visual speech recognition) transcribes speech from video of the speaker without audio. It is hard because several phonemes look the same on the lips, and because the input degrades with head pose and low video resolution. Most audio-visual self-supervised methods (AV-HuBERT, RAVEn, BRAVEn) use only a cropped lip region of interest (ROI), which becomes unreliable for turned heads, low resolution or poor crops. Some recent work uses the full face instead. This paper asks whether processing face and lip crops together in one encoder gives more accurate and more robust lipreading than using either one alone.

### Method
FLARE is a visual speech encoder pretrained by cross-modal distillation. Deep features from Whisper-Large (the teacher, run on clean audio) are normalized and quantized into discrete targets with a frozen random projection and a frozen random codebook (V = 8192, Dq = 32), as in BEST-RQ. The student predicts these codes for masked and unmasked frames with a cross-entropy loss. Masking replaces spans of video frames with other spans from the same utterance. The student has two parallel 3D-conv + ConvNeXt frontends, one for the full-face video and one for the lip-ROI video (each 88x88), plus a feed-forward projection of noisy audio filterbanks. Their features are concatenated along the channel dimension, linearly projected, and passed to an 'enhanced Conformer' context encoder (RoPE, GQA, SwiGLU, RMSNorm). Modality dropout picks audio/video/audio-visual with probabilities 0/0.75/0.25 and face-only/lip-only/face+lip with 0.25/0.25/0.5. A missing stream's features are set to zero, so one model accepts face-only, lip-only or joint input at test time.

For the claim, FLARE-Large (342M encoder, 18 blocks, hidden size 768) is pretrained and then finetuned with a 6-layer Transformer decoder (cross-entropy, no CTC, no external LM), both on 4966 h of audio-visual data. The same model is evaluated on the LRS2 and LRS3 test sets with face-only, lip-only or face+lip input. The test videos are spatially downsampled to 0.75x, 0.5x and 0.25x of their original resolution (the paper does not say how they are brought back to the 88x88 input size).

### Claim
With the same FLARE-Large model, joint face+lip input gives lower WER than both face-only and lip-only input at every resolution (1x, 0.75x, 0.5x, 0.25x) on both LRS2 and LRS3. At full resolution: LRS3 ~15.9% vs. 18.9% (face) and 22.5% (lip); LRS2 ~13.6% vs. 18.7% (face) and 15.5% (lip). At 0.25x: LRS3 ~21.2% vs. 27.1% and 30.1%; LRS2 ~31.7% vs. 47.8% and 42.7%.

### Claim Source
Figure 2, page 8 (Section 4.4); the 1x face+lip values match Table 2 (FLARE 342M, 4966h: 13.6 LRS2, 15.9 LRS3), page 6

### Metric
Word error rate (%) on the LRS2 and LRS3 test sets, lower is better; single run, no error bars or significance tests (the paper's checklist says so). Values are read off the plot and are approximate.

### Comparison
Joint face+lip input vs. face-only and lip-only input, all fed to the same trained FLARE-Large model (the missing stream is zeroed), at four spatial resolutions

### Falsification Criterion
Evaluating the released FLARE-Large checkpoint on the LRS2 or LRS3 test set, face+lip WER is not lower than the better single-input WER at some resolution, or the full-resolution gap on LRS3 (face+lip vs. face-only) is under ~1 WER point.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1069x386 at 0x1CBE00D98B0>

### Image Kind
figure

### Caption
Figure 2: Word error rate (WER) comparison across different video resolutions.

### Arxiv Url
https://arxiv.org/abs/2610.19559

### Openreview Url
https://openreview.net/forum?id=pVrKNRkHe2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.19559

###  Split
train

---

## Paper 893
### Arxiv Id
2610.20881

### Title
Pixels to Tokens: Token Space Efficient Active Learning for Low-Budget Semantic Segmentation

### Authors
['Utku Cicek', 'Mahip Singh', 'Ziyao Shang', 'Kimathi Kaai', 'C Thomas', 'Pablo Guerrero', 'Alexander Wong', 'Sirisha Rambhatla']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Pixel-level active learning for semantic segmentation asks an annotator to label only a few individual pixels per image (as few as one), which cuts annotation cost far below dense or region labels. Prior low-budget methods (PixelPick, the diffusion-driven 2-stage eDALD) select pixels on dense pixel-resolution feature maps. With a ViT backbone, those per-pixel features are interpolations of patch tokens, so diversity and uncertainty criteria can be drawn to token boundaries where interpolation creates artificial variation rather than real semantic variety. The paper asks whether doing the selection on the ViT's native token grid works better when only 1 to 10 pixels per image are labeled.

### Method
TEAL uses a frozen DINOv3-base (ViT-B/16) backbone on 256x256 images (a 16x16 token grid) and trains only a small Mini-DPT segmentation head. The head takes per-layer fixed-normalized features from layers {2,5,8,11} and predicts logits on a 64x64 grid (4x4-pixel cells). It is trained with cross-entropy on the labeled pixels only (Adam, lr 1e-4, 10 epochs per round, warm-started, early stop at 95% training accuracy). Each active learning round has two stages. Stage 1 runs two-level MaxHerding (an RBF-kernel greedy coverage objective, bandwidth = 2 x the median pairwise distance) on token descriptors built from layers {8,9,10,11}: it picks k = 20 tokens per image, then herds the union globally down to half its size, which gives the candidate token set C_t.

Stage 2 scores every 64x64 decoder cell that overlaps a candidate token and whose center pixel is still unlabeled by margin uncertainty (top-1 minus top-2 softmax probability). It queries the center pixels of the m most uncertain cells across the dataset. Budgets are 1 and 10 labeled pixels per image on average, and mIoU is reported at the final round. In Table 2, the baselines PixelPick and 2-Stage eDALD (MaxHerding over upsampled pixel features plus eBALD uncertainty) are re-run with the same frozen DINOv3 features, so the comparison isolates the acquisition strategy.

### Claim
On CamVid at 256x256 with all methods using the same frozen DINOv3 backbone, TEAL reaches 49.54 ± 0.37 mIoU at 1 labeled pixel per image vs. 47.07 ± 0.28 (PixelPick) and 45.88 ± 1.68 (2-Stage eDALD), and 55.93 ± 0.11 at 10 pixels per image vs. 53.79 ± 0.27 and 53.98 ± 0.57.

### Claim Source
Table 2, page 8

### Metric
mIoU on the validation set at the final active-learning round (higher is better), mean ± std over three seeds (seed count stated in Appendix tables 7-8 and A.1)

### Comparison
TEAL vs. PixelPick and 2-Stage eDALD (Kim et al. 2026), both re-run by the authors on the same frozen DINOv3-base features with the same training schedule (10 epochs, Adam 1e-4, early stop at 95% training accuracy); the paper does not state explicitly that the baselines use the Mini-DPT head, at budgets of 1 and 10 pixels per image

### Falsification Criterion
On CamVid with a matched DINOv3 backbone, the best baseline's mean mIoU comes within 1 mIoU of TEAL (or exceeds it) at either budget; the paper reports margins of 2.47 at 1 px and 1.95 at 10 px.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x691 at 0x1CBE00D9910>

### Image Kind
table

### Caption
Table 2: Matched-backbone comparison across datasets and labeling budgets. Green values indicate absolute improvement over the previous two-stage method [Kim et al., 2026]. Ceiling reports the fully supervised mIoU obtained using dense labels and the DINOv3 backbone, shared by all methods. The final column reports the fraction of the fully supervised performance recovered at the 10-pixel budget. All methods use DINOv3 features for a matched-backbone comparison.

### Arxiv Url
https://arxiv.org/abs/2610.20881

### Openreview Url
https://openreview.net/forum?id=xBIIoVBT4V

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.20881

###  Split
train

---

## Paper 894
### Arxiv Id
2610.21087

### Title
SIEVE: Overcoming Topological Obstruction in Equivariant Self-Supervised Learning

### Authors
['Jongann Lee', 'Sun Woo Park', 'Yun Young Choi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Masked-autoencoder self-supervised learning on 3D point clouds usually replaces masked inputs with a learnable constant token or random noise. SE(3)-equivariant networks are attractive for point clouds because their outputs transform consistently under rotations and translations, but the paper argues, using vector-bundle theory, that combining them with constant or geometry-independent masks makes it impossible to reconstruct point clouds of differing topology: the vector pipeline collapses. This matters for anyone trying to build pose-invariant self-supervised point cloud encoders.

### Method
SIEVE is an equivariant masked autoencoder. The encoder (an SE(3)-equivariant network such as GATr) takes the point coordinates as the vector input and i.i.d. Gaussian noise as the scalar input, and outputs per-point invariant scalar embeddings; its vector output is discarded. The decoder receives those scalars plus a masked vector input and must reconstruct each point's coordinates under an L1 loss. SIEVE's mask is the spherical projection mask: each point x_i is replaced by mean + (x_i - mean)/||x_i - mean||, which keeps global pose but removes local shape.

The collapse test (Section 4.2, details in Appendix B.2) uses a synthetic dataset of solid cuboids (homeomorphic to a 3-ball) and square toroids (a torus), 120 instances per class, 100/20 train/test split. Three masks are compared under identical initialization and hyperparameters: a learnable constant vector token, an ellipsoid noise mask (uniform samples on an ellipsoid with semi-axes (2, 1, 0.5) aligned with the cloud's PCA axes, so still equivariant), and the spherical projection mask (no added noise here). Backbones are GATr and SE(3)-Transformer (kNN edges, k=50), both with encoder 6 layers and decoder 2 layers, hidden (32 scalar, 8 vector) channels, trained for 200 epochs, batch size 4, cosine LR with peak 3e-4 and 10% warmup, gradient clipping at 10, no weight decay.

### Claim
On the synthetic cuboid/toroid reconstruction task, SE(3)-equivariant autoencoders with the spherical projection mask reach validation L1 loss below 0.01 after 200 epochs (about 0.0013 with GATr, about 0.007 with SE(3)-Transformer), while the same models with a constant vector mask or an ellipsoid noise mask stay at about 0.5 on both training and validation loss and output a collapsed 'blob'.

### Claim Source
Figure 4, page 7 (text on page 8; reconstructions in Figure 5, page 8)

### Metric
validation L1 point reconstruction loss (lower is better), log scale; single run per configuration, no error bars

### Comparison
spherical projection mask vs. learnable constant vector mask vs. PCA-aligned ellipsoid noise mask, same backbone, initialization and hyperparameters, on GATr and on SE(3)-Transformer

### Falsification Criterion
With either backbone, the constant or noise mask model reaches validation L1 below ~0.05 (no collapse), or the spherical-mask model fails to get below 0.01, under the stated setup.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x425 at 0x1CBE00D9A00>

### Image Kind
figure

### Caption
Figure 4: Validation Loss of SIEVE on two baselines: GATr and SE(3)-Transformer. Trained on the synthetic dataset.

### Arxiv Url
https://arxiv.org/abs/2610.21087

### Openreview Url
https://openreview.net/forum?id=iw5WbeKHOu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.21087

###  Split
train

---

## Paper 895
### Arxiv Id
2610.21391

### Title
NOCE-Net: Representation Learning for Battery Operational Context via Nested Sequence Modelling

### Authors
['Arnab Bhattacharjee', 'Wayes Tushar', 'Tapan K Saha']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Battery management and health-aware control need models that predict how a battery's voltage will respond to planned future charge/discharge inputs over its whole life, accounting for how degradation changes that response. Most data-driven battery models instead rely on features computed from measured responses (e.g. dV/dQ curves) or on short early-life windows, so they cannot be run forward on hypothetical future operation, and public aging datasets differ in resolution, recorded fields and cycling protocols, which limits training across many chemistries and usage patterns.

### Method
The re-BatteryData pipeline converts 10 public aging datasets (~700 cells) into a common format: six input features (charge current, discharge current, temperature, time, charge and discharge throughput) at uniform temporal resolution, battery metadata 'task' features (chemistry, form factor, nominal capacity, voltage limits), and segmentation into Full Equivalent Cycles (FECs), each covering absolute charge throughput of 2x nominal capacity. Six datasets (ISU-ILCC, NASA-Rand, TJU, MATR, UMICH, XJTU-Partial) are used for training (6:2:2 train/val/in-sample-test split); five datasets (NASA-PCoE, Stanford-EV, HUST, XJTU-Full, evTOL) are held out entirely for zero-shot testing.

NOCE-Net (2.5M params) encodes each FEC's input sequence with multi-patch Conv1D embeddings (patch sizes 4, 16, 32) plus task, FEC-position and learnable aggregator tokens through a 6-layer Transformer; the three aggregator tokens feed a 2-layer GRU across FECs (initial state from task features); a 3-layer Transformer decoder plus transposed-convolution output layer reconstructs the per-FEC voltage sequence. It is trained on lifetime voltage prediction with MSE + derivative + upper-quartile-error loss. Baselines (TimerXL, AutoTimes, TTM, MAMBA, thuml implementations) are trained with the same loss for 50 epochs in three modes: M1 (nested, with MPATCH/VARSEQ variants), M2 (flattened single sequence), and Indep. (each FEC independent). Metric is MAE and MAPE of predicted voltage on zero-shot test batteries over their whole life.

### Claim
On zero-shot (held-out-dataset) lifetime voltage prediction, NOCE-Net reaches aggregate Total-Unseen MAE 0.0656 and MAPE 13.71%, versus best baselines MAMBA+M2 (MAE 0.1001, 34.5% higher) and TTM+Indep. (MAPE 24.41%, 43.8% higher), with the stated run-to-run std of 5-10%.

### Claim Source
Table 2, page 9

### Metric
MAE and MAPE (%) of predicted voltage on zero-shot test batteries, lower is better; Total-Unseen is a macro-average over out-of-sample test batteries. Values are means over 5 runs; the only error information is a caption statement 'std. 5%-10%' (relative), not per-cell std.

### Comparison
NOCE-Net vs. TimerXL, AutoTimes, TTM and MAMBA in M1 (4 MPATCH/VARSEQ variants), M2 (flattened) and Indep. (per-cycle) modes, all trained on the same six training datasets with the same loss

### Falsification Criterion
When retrained on the same split, the best baseline (e.g. MAMBA+M2 or TTM M1 with MPATCH=True) reaches a Total-Unseen MAE within ~10% of NOCE-Net's, or NOCE-Net's Total-Unseen MAE is not clearly below 0.10.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1227x766 at 0x1CBE00D9AF0>

### Image Kind
table

### Caption
Table 2: Zero-shot and few-shot voltage prediction results. Total-Seen and Total-Unseen are macro-averages over in-sample and out-of-sample test batteries respectively. Values are means over 5 runs, (std. 5%-10%, higher when VarSeq=True). Independent and TimerXL baselines omitted from few-shot due to computational overhead and consistent underperformance respectively. Bold = best, underline = second best.

### Arxiv Url
https://arxiv.org/abs/2610.21391

### Openreview Url
https://openreview.net/forum?id=FpnVbelG5q

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.21391

###  Split
train

---

## Paper 896
### Arxiv Id
2610.22130

### Title
DropKV: Decoupling Residual-Output Perturbation for Near-Optimal KV-Cache Eviction

### Authors
['Aozhong Zhang', 'Selcuk Gurses', 'Yanxia Deng', 'Naigang Wang', 'Chi-Chun (Charlie) Liu', 'Davis Wertheimer', 'Derrick Liu', 'Xin Li', 'Zi Yang', 'Felix X.-.F Ye', 'Penghang Yin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
During long-context LLM inference the key-value (KV) cache grows linearly with sequence length and can dwarf the model weights (about 48 GB at 128K tokens for Phi-3-mini), so eviction methods keep only a small fraction of cached tokens. Most eviction scores rank tokens by attention weight alone (SnapKV, PyramidKV) and ignore the value vectors. Recent output-aware methods (CriticalKV, AnDPro) try to minimise the change in the attention output caused by eviction, but the exact subset-selection problem is NP-hard and they rely on loose bounds or relaxations.

### Method
For a query q with attention weights p and output a = sum_i p_i v_i, evicting token j alone shifts the output by p_j/(1-p_j) (a - v_j). DropKV ignores interactions between evicted tokens and scores each token by its own squared perturbation summed over an observation window of the last w = 8 queries: score_j = sum_t [p_j^(t)/(1-p_j^(t))]^2 ||a^(t) - v_j||^2. The scores are max-pooled with kernel size 11, the window tokens are always kept, and the tokens with the smallest scores are evicted (per head, at prefill) until the cache budget is reached. The paper proves a constant-factor approximation to the exact subset problem under a 'cone condition' on the residuals a - v_j, and provides fused Triton kernels for the scoring.

Evaluation: RULER (11 tasks, average accuracy) at 16K-128K tokens and LongBench, on Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct-1M and MegaBeam-Mistral-7B-512K, with KV-cache budgets of 5%, 10% and 30%. Baselines (SnapKV, PyramidKV, StreamingLLM, KeyDiff, CAKE, CriticalKV, AnDPro) use the same window and pooling settings, mostly from NVIDIA/kvpress, and everything runs in one lm-evaluation-harness pipeline on an A100-80GB.

### Claim
On RULER at 32K sequence length with a 5% KV-cache budget, DropKV reaches a RULER average of 87.34 on Qwen2.5-7B-Instruct-1M versus 82.00 for the best baseline (AnDPro), 80.49 for CriticalKV and 79.73 for SnapKV (full KV: 91.40); on Llama-3.1-8B-Instruct it reaches 89.54 versus 86.51 for the best baseline (CAKE).

### Claim Source
Table 7 (Appendix A.1), page 18; the 128K counterpart is Table 1, page 7

### Metric
RULER average accuracy over 11 tasks (N-S1..3, N-MK1..2, N-MQ, N-MV, VT, FWE, QA-1, QA-2), higher is better; single run, no error bars or seeds reported

### Comparison
DropKV vs. SnapKV, PyramidKV, StreamingLLM, KeyDiff, CAKE, CriticalKV and AnDPro at the same 5% cache budget, same model, same 32K RULER set

### Falsification Criterion
Under the same setup (32K, 5% budget, w=8, pooling kernel 11), DropKV's RULER average on Qwen2.5-7B-Instruct-1M is within about 1 point of AnDPro or CriticalKV, or below them; or on Llama-3.1-8B-Instruct it does not exceed CAKE and SnapKV.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1216x1794 at 0x1CBE00D9CD0>

### Image Kind
table

### Caption
Table 7: RULER results at 32K sequence length and 5%, 10% and 30% KV-cache budget. The best result is highlighted in gray, and the second-best is underlined.

### Arxiv Url
https://arxiv.org/abs/2610.22130

### Openreview Url
https://openreview.net/forum?id=UVbaJoD3Qa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.22130

###  Split
train

---

## Paper 897
### Arxiv Id
2610.22370

### Title
Which Tokens to Merge? Diffusion Dynamics for Efficient Image Generation

### Authors
['SeungJu Cha', 'Ye-Chan Kim', 'HyunGee Kim', 'Sungho Koh', 'Dong-Jin Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion transformers spend most of their inference cost on self-attention over many image tokens at every denoising step. Token merging is a training-free speed-up: it averages redundant tokens into representative ones for some layers and then unmerges them. Which tokens to merge decides the quality: ToMeSD merges by feature similarity and distorts DiT outputs, and the recent importance-based method of Wu et al. [9] protects tokens with a large conditional-unconditional (CFG) noise-prediction gap. The authors argue the CFG signal is prompt-centric and static over time, so background objects and boundaries not named in the prompt get merged away and the image drifts from what the unmerged model would produce.

### Method
DaTMe (Dynamics-aware Token Merging) scores tokens at each denoising step from the Tweedie clean-image estimate x̂0(t) = (x_t − σ_t ε_θ)/α_t (or x_t − t·v_θ for rectified flow). A temporal map M_temp = |x̂0(t) − x̂0(t−1)| marks tokens still changing, and a spatial map M_spat = |x̂0(t) − Up_s(Down_s(x̂0(t)))| (s = 4) marks high-frequency structure. For target compression ratio r (merge ⌊rN⌋ tokens), the constraint set (never merged) is the intersection of the top-(1−r) fractions on both maps; the source set is the intersection of the bottom-r fractions, topped up to the budget by uniform sampling of the remaining unassigned tokens within P = 4 spatial grid cells. The destination pool is every token in neither the source nor the constraint set; each source token is merged into its spatially nearest destination token (locality-constrained matching, as in [9]), and constraint tokens pass through unmerged. Merging starts at the second step, since the temporal map needs the previous estimate.

On PixArt-α: 20 steps, guidance 4.5, merging in transformer layers 9–19, 10k COCO 2014 val prompts, r ∈ {0.3, 0.5, 0.7}. Baselines are ToMeSD and CFG-importance merging [9]. SSIM, PSNR and LPIPS are computed between each compressed output and the uncompressed PixArt-α output for the same prompt and seed; FID, CLIP-T, HPSv2 and an aesthetic score are also reported.

### Claim
On PixArt-α with 10k COCO prompts, DaTMe preserves the uncompressed output better than both CFG-importance token merging and ToMeSD at every compression ratio: SSIM 0.811 vs 0.714 (CFG) / 0.731 (ToMeSD) and LPIPS 0.150 vs 0.237 / 0.243 at r = 0.3; SSIM 0.730 vs 0.633 / 0.674 and LPIPS 0.226 vs 0.325 / 0.315 at r = 0.5; SSIM 0.658 vs 0.570 / 0.630 and LPIPS 0.308 vs 0.413 / 0.368 at r = 0.7.

### Claim Source
Table 2, page 8 (with Table 1, same page, for FID/CLIP-T/latency)

### Metric
SSIM↑, PSNR↑, LPIPS↓ against the uncompressed PixArt-α image for the same prompt/seed, averaged over 10k images; no error bars, seeds or confidence intervals reported

### Comparison
DaTMe vs. CFG-importance merging [9] and ToMeSD [10] at identical compression ratios (0.3, 0.5, 0.7) on PixArt-α

### Falsification Criterion
At any of r = 0.3, 0.5, 0.7 on PixArt-α, DaTMe's SSIM is not higher (or LPIPS not lower) than the better of CFG-importance merging and ToMeSD, or the gap is a small fraction of the reported margins over that best baseline (SSIM ≈ +0.08 / +0.06 / +0.03, LPIPS ≈ −0.09 / −0.09 / −0.06 at r = 0.3 / 0.5 / 0.7). The r = 0.7 PSNR gap over ToMeSD is only 0.05 dB and is not part of the claim.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1155x544 at 0x1CBE00D9DF0>

### Image Kind
table

### Caption
Table 1: Text alignment and efficiency scores on PixArt-α. DaTMe achieves the best overall quality-efficiency trade-off, preserving strong text alignment with minimal degradation under token compression. Table 2: Image fidelity score on PixArt-α. DaTMe achieves stronger structural preservation and image-level fidelity under token compression.

### Arxiv Url
https://arxiv.org/abs/2610.22370

### Openreview Url
https://openreview.net/forum?id=cDWOMIJrbJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.22370

###  Split
train

---

## Paper 898
### Arxiv Id
2610.22514

### Title
Towards Reconstructing Geographically Diverse Architecture with 3D Foundation Models

### Authors
['Nicky Kriplani', 'Yiwen Zhang', 'Angelina Wang', 'Hadar Averbuch-Elor']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
3D foundation models (3DFMs) such as VGGT, Depth Anything 3 and pi3 predict cameras and dense geometry from a set of images in one forward pass, and are increasingly used on internet photo collections, including for cultural-heritage digitization. Existing evaluation sets with dense ground truth are either captured in controlled settings or are geographically skewed (MegaScenes is about 83% Europe), so it is unknown whether reconstruction quality differs across world regions. The paper builds ArchWorld, a benchmark of 396 in-the-wild landmarks across eight regions with metric-scale dense MVS ground truth and landmark masks, and runs a disaggregated evaluation.

### Method
ArchWorld scenes come from MegaDepth-X reconstructions plus 69 new MegaScenes scenes (COLMAP with at least 50 registered images, outdoor, man-made, manually checked), each with a hand-annotated metric scale factor and a 3D landmark mask so only the target building is evaluated. For each scene, 50 images are chosen by a greedy view-coverage selection, resized to width 518, and fed to the frozen public checkpoints (facebook/VGGT-1B, depth-anything/DA3-LARGE-1.1, yyfz233/Pi3). Predicted depth and poses are unprojected to a point map (pi3 outputs point maps directly), aligned to the masked ground truth with Umeyama and then ICP, and scored by Chamfer distance; each scene is evaluated 5 times and averaged.

The disparity metric is normalized Chamfer distance CD-hat = (Accuracy + Completeness) / (2 x BoundingBoxSize) (the paper writes 'bounding box size'; elsewhere it measures scene extent as the bounding-box diagonal), reported x10^3, which removes the dependence of error on landmark size. Per region the paper reports the median over scenes with a percentile-bootstrap 95% CI (2,000 resamples).

### Claim
On ArchWorld, the best 3DFM (pi3) has median normalized Chamfer distance (x10^3) of 2.75 [95% CI 2.15, 4.42] on East Asian landmarks vs. 1.34 [1.09, 1.59] on Southeast Asian landmarks, and the same non-overlapping gap holds for VGGT (6.63 [4.50, 13.69] vs. 2.85 [2.15, 3.48]), with East Asia and North America the two worst regions for all three models.

### Claim Source
Table 10 (Appendix B.4), page 23; same medians with IQRs in Table 2, page 6

### Metric
Per-region median normalized Chamfer distance CD-hat (x10^3, lower is better); brackets are percentile-bootstrap 95% CIs over scenes (2,000 resamples). Each scene's CD is the mean of 5 evaluation runs.

### Comparison
Same frozen model, same evaluation pipeline, across geographic regions: East Asia (43 scenes) and North America (44) vs. Southeast Asia (50) for pi3, VGGT and DA3

### Falsification Criterion
Re-running pi3 (or VGGT) on ArchWorld with the paper's protocol gives an East Asia median CD-hat whose bootstrap 95% CI overlaps the Southeast Asia CI, or East Asia/North America are no longer the two worst regions.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x516 at 0x1CBE00D9E50>

### Image Kind
table

### Caption
Table 10: Benchmarking 3DFMs by geographic regions with bootstrapped confidence intervals. For each model and region, we report the median CD and CD-hat with bootstrapped 95% confidence intervals in parentheses; the number of evaluated scenes is listed alongside each region name. The top sub-table shows each model's median CD across all scenes in each region. The bottom sub-table shows CD-hat (scaled up by 10^3 for readability) across all scenes in each region. The order of the region columns is based on the ordering of pi3, the best-performing model.

### Arxiv Url
https://arxiv.org/abs/2610.22514

### Openreview Url
https://openreview.net/forum?id=qbpVyvprTf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.22514

###  Split
train

---

## Paper 899
### Arxiv Id
2610.22907

### Title
COMET: Decoupled Distillation, Routing, and Capacity Control for Task-Agnostic Continual Vision--Language Learning

### Authors
['Seungyoon Woo', 'Keonhee Park', 'Gunhee Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
CLIP-style vision-language models can classify images zero-shot, but deployed models often need to learn a sequence of new tasks (for example medical, microscopy or satellite images) with no stored data from earlier tasks, no task identity at test time, and no budget to retrain the backbone. The X-TAIL protocol tests this: after each task the model must classify over all classes seen so far plus unseen ones. Existing approaches either fine-tune or interpolate CLIP weights (WiSE-FT, ZSCL), which limits how far the model can move toward distant domains, or add small adapters to a frozen CLIP (MoE-Adapters, LADA), which may lack capacity for domains far from CLIP's pre-training data.

### Method
COMET keeps a frozen CLIP ViT-B/16 teacher and trains a separate full TinyCLIP expert (~58M parameters, initialized from TinyCLIP) for each task, for 1,000 AdamW iterations at lr 1e-5 and batch size 64. The per-task loss is the supervised task loss plus Tri-Affinity Distillation (TAD: Frobenius loss between student and teacher image-image and text-text cosine-similarity matrices, plus a teacher-to-student KL on image-to-text and text-to-image logits, weight 0.2) and Student-Aware Cross-Expert Distillation (SACED, weight 1.0: matches the student-teacher attention distance to that of compatible prior experts). Both distillation losses are computed on a fixed reference pool of 10,800 Conceptual Captions validation image-text pairs. After training, a contextual bandit decides whether to keep the new expert or merge it into a prior one.

At test time, each retained expert has a small autoencoder router trained on that task's frozen-CLIP image features. Reconstruction errors are converted into calibrated likelihood-ratio scores and a softmax gate, the top-k (k <= 2) experts are run, and their class-text similarity logits are averaged with the gate weights. Transfer is the accuracy on tasks not yet trained on, averaged across the stream; Average is the mean accuracy over all evaluation steps; Last is the accuracy after the final task.

### Claim
On a 4-task full-shot continual sequence far from CLIP pre-training (Covid19, Kather-Texture, NCT100K, SEM), COMET reaches a mean Transfer accuracy of 31.2%, compared with 12.5% for the best baseline (ZSCL), and is higher on each of the three Transfer columns (KT 19.8 vs. 12.7, NCT 40.5 vs. at most 1.6, SEM 33.4 vs. at most 24.8).

### Claim Source
Table 2, page 9

### Metric
Transfer accuracy (%), higher is better; single run, no error bars or seeds reported

### Comparison
COMET vs. CLIP-FT, WiSE-FT, ZSCL, MoE-Adapters and LADA on the same 4-task sequence (zero-shot TinyCLIP and CLIP-B/16 also shown)

### Falsification Criterion
Reimplemented COMET's mean Transfer on this sequence is not clearly above the best of ZSCL/WiSE-FT/MoE-Adapters/LADA (e.g. a margin under ~5 pp), or the NCT100K Transfer gain (40.5 vs. <= 1.6) does not appear.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x933 at 0x1CBE00DA000>

### Image Kind
table

### Caption
Table 2: Heterogeneous 4-dataset full-shot results. Transfer, Average, and Last scores (%). The best result in each metric and column is in bold. ZS: zero-shot; Cov19: Covid19; KT: Kather-Texture; NCT: NCT 100K.

### Arxiv Url
https://arxiv.org/abs/2610.22907

### Openreview Url
https://openreview.net/forum?id=RsE3HOXbTn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.22907

###  Split
train

---

## Paper 900
### Arxiv Id
2610.23092

### Title
Towards High Semantic Fidelity: Hyperdimensional Symbolic Messages in Multi-Agent Communication

### Authors
['Shoucheng Song', 'Youfang Lin', 'Chang Yao', 'Hao Wu', 'Sheng Han', 'Kai Lv']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In communicating multi-agent reinforcement learning (MARL), agents exchange messages over a channel that may be noisy or adversarially perturbed. Common message formats are numerical (e.g. Q-value lists), which are easy to interpret but fragile under noise, or learned neural embeddings, which can be made more robust but are black boxes. This paper proposes to send hyperdimensional computing (HDC) vectors instead. Random high-dimensional vectors are nearly orthogonal, which should make messages tolerant to perturbation, and their bind/bundle algebra can be inverted to decode what a message says.

### Method
Herm encodes each agent's message without any learned parameters, using Holographic Reduced Representations (HRR, circular-convolution binding). Observations are encoded entity by entity: attribute and value hypervectors are bound, bundled over attributes, bound to an entity-identity vector and bundled over entities. Continuous values are discretized, and nearby values share dimensions through 'cyclic replacement' encoding. The last w actions are bound to time-index vectors and bundled. The receiver binds each incoming message with its own encoding (ego-binding). It then fuses the observation parts weighted by softmax(-cosine similarity), so dissimilar views get more weight, and the action parts weighted by softmax(+cosine similarity). The fused vectors pass through a single mapping layer into a GRU-based local Q-network trained with QMIX (PyMARLzoo+, Adam, lr 5e-4, batch 32). On Hallway the paper uses H = 64 and w = 1.

Adversarial test (Table 1): each message is perturbed at test time with FGSM, m̂ = m + η_f · sign(∇_m f(m)) · φ, where f is the cross-entropy between the noisy and noise-free policies and φ is the mean of the per-message maximum values. η_f ∈ {0.1, 0.3, 0.5}. PGD uses 5 steps with an L2-ball projection. Baselines are CroMAC (a certified-robust message method) and MAIC with AME message ablation (K of N-1 sources kept, 10 ablation votes at test time). The metric is the test win/success rate (%).

### Claim
On Hallway 4 under an FGSM message attack with η_f = 0.3, Herm keeps a 95.5 ± 0.4% success rate while CroMAC drops to 6.0 ± 0.1%. On Hallway 5 the corresponding numbers are 93.5 ± 0.8% vs. 24.6 ± 0.3%. Without the attack, both methods are near 100% on both maps.

### Claim Source
Table 1, page 8

### Metric
Test success rate (%), higher is better; ± is not defined in the paper (Figure 3 curves use 4 random seeds, so it is likely std over seeds)

### Comparison
Herm (HDC symbolic messages) vs. CroMAC and MAIC-AME, with the same FGSM/PGD attacks applied to the messages at test time

### Falsification Criterion
After training Herm and CroMAC on Hallway 4 and 5 and applying FGSM with η_f = 0.3 (or 0.5) to the messages, Herm's success rate is not at least ~50 points above CroMAC's on Hallway 4, or not at least ~40 points above it on Hallway 5. Separately, if Herm drops below ~80% under FGSM 0.3 while CroMAC stays near its clean performance, the claim is refuted.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x411 at 0x1CBE00DA150>

### Image Kind
table

### Caption
Table 1: Robustness Evaluation in Adversarially Noisy Environments.

### Arxiv Url
https://arxiv.org/abs/2610.23092

### Openreview Url
https://openreview.net/forum?id=KXTbANIGZW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.23092

###  Split
train

---
