# NeurIPS 2026 Papers — Batch 98

## Paper 971
### Arxiv Id
2611.04472

### Title
Beyond Token Representations: Explicit Visual Object Grounding for Video Reasoning Segmentation

### Authors
['Jun Huang', 'zhangjunyang', 'Zijie Yue', 'Bingkun Wang', 'Yong Luo', 'Miaojing Shi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Video reasoning segmentation (VRS) asks a model to segment, across all frames of a video, the object that an implicit query refers to (e.g. 'the tool used to cut the tomato'), so the model has to reason about which object is meant before it localizes it. Most current methods, starting with VISA, have a multimodal LLM emit one or a few special <SEG> tokens whose embeddings prompt a mask decoder such as SAM/SAM2, and then propagate keyframe masks with a tracker. The authors argue that these tokens carry little semantic or spatial information, so the decoder is poorly guided. Referring video object segmentation (RVOS) benchmarks such as MeViS are used as the same task with explicit queries.

### Method
Spatial-aware prompt generation and refinement (SPGR): Qwen2.5-VL (3B or 7B, LoRA rank 16) is prompted with the video and query to output, for each frame, a bounding box and K=7 points with confidence scores in a fixed text format. The point set is then refined over several dialogue turns, where the MLLM is given its previous points and asked to keep the reliable ones and replace the rest (R=4 refinement steps during training, 2 at inference). Training losses are a point calibration loss (confidence vs. whether the point falls inside the GT mask), a box loss, BCE+Dice mask loss, and a cross-query consistency loss (weight 0.2) between predictions for the original query and an MLLM-generated auxiliary query (box IoU plus symmetric KL between Gaussians fitted to the two point sets; training only). The box and points prompt a frozen SAM2 on N=3 keyframes, chosen by the average of a SAM2 target-confidence score and the fraction of points inside the box, and frozen Cutie propagates the masks to the remaining frames.

The ablation 'Ours w/o SPGR' removes explicit box/point prompts and instead, following VISA, has the MLLM produce token-level target representations that prompt the mask decoder. Everything else is unchanged. Ablations follow UniPixel's protocol on MeViS and report region similarity J, contour accuracy F, and their mean J&F. Training samples T=4 frames per video at a 10-frame interval and uses AdamW at lr 1e-4 on 4 NVIDIA A40 GPUs.

### Claim
On MeViS with the Qwen2.5-VL-7B + SAM2 pipeline, replacing token-level target representations with the explicit box-and-point prompts of SPGR raises J&F from 45.5 to 60.1 (+14.6), and dropping only the point set lowers J&F to 49.5.

### Claim Source
Table 6, page 9

### Metric
J&F (mean of region similarity J and contour accuracy F, %), higher is better; single run, no error bars reported

### Comparison
Full model (explicit box + refined points) vs. 'Ours w/o SPGR' (VISA-style segmentation tokens) in the same pipeline; also vs. box-only ('SPGR w/o point') and points-only ('SPGR w/o box') variants

### Falsification Criterion
With a matched training setup on MeViS, the explicit-prompt model beats the token-based variant by less than about 5 J&F, or the token-based variant reaches J&F at or above 55.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=561x258 at 0x1CBE011EDE0>

### Image Kind
table

### Caption
Table 6: Ablation study on the SPGR module.

### Arxiv Url
https://arxiv.org/abs/2611.04472

### Openreview Url
https://openreview.net/forum?id=6eYrXF03nQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.04472

###  Split
train

---

## Paper 972
### Arxiv Id
2611.04489

### Title
Bridging CLIP with DINO: Cross-Modal Information Maximization for Online Test-Time Adaptation

### Authors
['Taehoon Kim', 'Wonjun Hwang', 'Hyunsouk Cho']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Online test-time adaptation (TTA) updates a pretrained model on a stream of unlabeled, distribution-shifted test batches. Recent work uses CLIP as the backbone because it gives a zero-shot classifier for any class list, but under image corruptions CLIP's accuracy drops sharply and it makes confident errors. Entropy-minimization adapters such as TENT then reinforce those errors, and the predicted labels collapse onto a few classes. Methods such as BATCLIP, Mint and SubTTA adapt CLIP with multimodal alignment objectives, but all rely on CLIP's own text-aligned features.

### Method
CDIM adds a frozen DINO v2-base (ViT-B/14, no ImageNet fine-tuning) next to CLIP ViT-B/16. For each batch, CLIP text prototypes T are projected into DINO space through the batch cross-covariance of the l2-normalized image features, M = (1/B) C^T D, T_D = colnorm(M^T T^T); DINO logits are 20 * D T_D, CLIP logits are 100 * C T^T, and the two are averaged. Only the affine parameters of the normalization layers in CLIP's image and text encoders are trained, with one gradient step per batch on GT-IM: the mean entropy over the samples kept by a gate (drop the ceil(0.05 B) samples with the highest negative log-sum-exp of the ensembled logits) minus the entropy of the full-batch mean prediction. T_D gets no gradient and DINO is never updated.

At prediction time, online logit adjustment subtracts log of an EMA (alpha = 0.9, initialized uniform) of the batch-mean softmax predictions from the ensembled logits. Evaluation is the standard online protocol: top-1 accuracy at severity 5, averaged over the 15 corruptions, with the model reset before each corruption. CIFAR100-C uses Adam, lr 5e-4, batch size 200 (BATCLIP's settings). The control in Table 9 adds the same DINO v2 logit ensemble (Eq. 3) to TENT and to BATCLIP.

### Claim
On CIFAR100-C (severity 5, online TTA, CLIP ViT-B/16 + DINO v2-base, batch size 200), CDIM reaches 48.2% mean accuracy, versus 44.6% for BATCLIP with the same DINO v2 logit ensemble and 40.0% for TENT with it.

### Claim Source
Table 9, page 25 (Appendix B.3)

### Metric
Top-1 accuracy (%) averaged over 15 corruptions, higher is better. Table 9 has no error bars (single fixed seed). Table 7 gives CDIM 48.2 (std 0.1) over five seeds at B=200 on CIFAR100-C; no seed variation is reported for the baselines.

### Comparison
CDIM vs. BATCLIP + DINO v2 ensemble (strongest matched baseline) and TENT + DINO v2 ensemble, all with CLIP ViT-B/16 and DINO v2-base

### Falsification Criterion
Re-running both on CIFAR100-C under the stated protocol, CDIM's mean accuracy exceeds BATCLIP + DINO v2 ensemble by less than about 1 point, or CDIM falls well below 48.2% (e.g. under 47%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x255 at 0x1CBE011EED0>

### Image Kind
table

### Caption
Table 9: Accuracy (%) of TENT and BATCLIP with and without the DINO v2 logit ensemble (default setting: CLIP ViT-B/16 and DINO v2-base).

### Arxiv Url
https://arxiv.org/abs/2611.04489

### Openreview Url
https://openreview.net/forum?id=PeeVlwPgi8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.04489

###  Split
train

---

## Paper 973
### Arxiv Id
2611.04554

### Title
SEEK-VAU: Towards Evidence-Faithful Video Anomaly Understanding via Agentic Search

### Authors
['MINGHE WANG', 'Weijun Zeng', 'Dapeng Luo', 'Xinyue Wang', 'Nong Sang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video anomaly understanding (VAU) asks a model to say whether a video contains an anomaly, what kind, when it happens, and why, with visual evidence. Most current systems, including multimodal LLMs and reasoning-tuned VAU methods, reason over a fixed bundle of frames chosen before inference (e.g. uniform sampling). If that bundle misses the precursor, trigger or aftermath of the event, the model cannot go back and look for it. The paper asks whether letting the model search the video itself, and check whether its evidence is sufficient before answering, recovers more of the anomaly event chain under the same frame budget.

### Method
SEEK-VAU is a tool-using Qwen3-VL-8B policy with four actions: scan (6 uniform frames over the whole video, kept as a protected global map), seek (the policy picks a time interval, a text query and an event-chain role, and the tool deterministically returns 4 uniform frames from that interval, committed as an evidence window), verify (the policy labels its committed evidence sufficient/insufficient/redundant, gives an anomaly confidence and lists missing stages; only 'sufficient' allows finalization) and finalize (emits a structured case: existence, category, anomaly interval, evidence windows, explanation). An episode has at most 8 turns and 3 seeks, so at most 18 acquired frames, with at most 16 visible at once. Training is SFT on protocol traces built from SEEK-Bench train episodes, then trajectory-level GRPO (G=4, KL 0.1, lr 4e-7) with an answer reward (category, temporal IoU, QA judged by a fixed GPT-5.4 judge) and, in the full model, the EFCV counterfactual evidence reward.

The claim uses the matched acquisition-mode ladder (Table 4). All rows share the backbone, SEEK-Bench training episodes and targets, update count, answer reward, 18-frame cap, decoding, parser and evaluator. 'Two-stage matched' sees the 6-frame overview, then commits up to three windows at once before seeing any returned frame, gets 4 frames per window, and answers with no verify, replanning or EFCV. 'Closed-loop w/o verify' can choose later windows based on returned frames but has no verify gate. 'SEEK-VAU w/o EFCV' adds the verify gate, trained with the answer reward only. Evaluation is on the 576-episode, video-disjoint SEEK-Bench val split (from MSAD and ECVA videos): Temporal mIoU of the anomaly interval and Evidence F1 (one-to-one window matching at tIoU >= 0.3), both averaged over anomalous episodes, and QA accuracy judged for semantic equivalence.

### Claim
On the SEEK-Bench val split (576 episodes) with a matched Qwen3-VL-8B backbone, training and 18-frame cap, closed-loop search with a verify gate (SEEK-VAU w/o EFCV) beats one-shot two-stage retrieval by +6.2 Temporal mIoU (54.4 vs. 48.2), +11.6 QA accuracy (42.7 vs. 31.1) and +9.3 Evidence F1 (41.6 vs. 32.3), with paired-bootstrap 95% CIs of [+3.0, +9.2], [+7.0, +16.0] and [+5.0, +13.5].

### Claim Source
Table 4, page 9; bootstrap CIs in Appendix F, page 19

### Metric
Temporal mIoU, QA accuracy and Evidence F1 (%, higher is better) on SEEK-Bench val. Single training run; no seed std. The only uncertainty reported is the paired validation-episode bootstrap 95% CI for this one contrast.

### Comparison
SEEK-VAU w/o EFCV (closed-loop seek with verify gate) vs. Two-stage matched (one-shot adaptive retrieval, no verify) under matched backbone, data, update count, answer reward and frame cap; the full SEEK-VAU with EFCV and Closed-loop w/o verify are additional rows.

### Falsification Criterion
Retrained under the matched protocol, the closed-loop verify-gated policy does not beat the two-stage one-shot control on any of the three metrics, or a paired bootstrap CI over the val episodes includes zero on Temporal mIoU, QA accuracy or Evidence F1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=977x219 at 0x1CBE011F080>

### Image Kind
table

### Caption
Table 4: Matched acquisition-mode ablation.

### Arxiv Url
https://arxiv.org/abs/2611.04554

### Openreview Url
https://openreview.net/forum?id=UzdlnV0B2v

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.04554

###  Split
train

---

## Paper 974
### Arxiv Id
2611.04574

### Title
Spectral Quantum Memory for Implicit Neural Representations

### Authors
['Daniel A Moroz-Broitman', 'Eliya Nachmani']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Implicit neural representations (INRs) fit a small network that maps coordinates (time, pixel position) to signal values, and their quality depends mostly on how they represent high frequencies. Quantum INRs (QINRs) such as QIREN use data-reuploading quantum circuits, which compute finite Fourier series in the input, as feature extractors decoded by a classical layer. In existing multiband QINRs each quantum block works independently and their outputs meet only in the classical decoder. This paper asks whether letting quantum blocks share a coherent quantum memory register improves compact (few-hundred-parameter) signal fitting.

### Method
SQMM maps a coordinate x through a fixed positional encoding (for 1D: the raw coordinate plus 16 dyadic sinusoidal frequencies) and per-band affine maps into rotation angles. It has 5 sequential quantum bands, each with 2 data qubits and [2, 3, 4, 4, 5] RY reuploads with local entangling layers, plus a shared 2-qubit memory register that is initialized from the encoding by RY/RX uploads. Each band reads the memory through controlled-RY couplings before its first upload and writes back through XY couplings (bands 1-4); the band's data qubits are then traced out and the memory state is passed to the next band. Every band emits Pauli Z and ZZ expectations, which are concatenated and decoded by an MLP with one hidden layer of width 5 and GELU. Total: 642 parameters in 1D. Simulation is exact (mixed-state, PennyLane + PyTorch) unless shots are specified.

Training: full-batch Adam, lr 0.03, MSE loss, bands added one at a time (one band per 25 updates for 300-epoch runs, 5-update fade-in), plus a spectral memory alignment loss (λ_align = 3) that matches the normalized Pauli-probed Fourier power spectrum of the memory after band i to the stop-gradient FFT power spectrum of the features of bands 1..i; this loss is switched off after four growth intervals. The Cello benchmark follows QIREN: the Bach cello excerpt sampled at 1000 points with stride 5, amplitude normalized, timestamps in [-1, 1], 300 epochs. Baselines (QIREN, IGA, FINER, SIREN, MSA-INR, CAFE (enc.)) are configured at a similar parameter budget (649-703), learning rate selected from [3e-2, 1e-3], trained for the same epochs and evaluated at their best-epoch weights.

### Claim
On the Cello audio reconstruction benchmark (1000 samples, 300 epochs, ~650 parameters), SQMM with exact expectations reaches MSE 0.48 ± 0.08 ×10^-3, versus 3.60 ± 0.60 for the best baseline CAFE (enc.), 3.73 ± 0.44 for FINER and 6.79 ± 0.35 for the quantum baseline QIREN; even with 2048-shot estimates SQMM reaches 0.76 ± 0.06.

### Claim Source
Table 1, page 8

### Metric
MSE ×10^-3 between reconstruction and normalized target signal, lower is better; mean ± SD over 5 runs (SQMM; Table 15 confirms 5 runs); baselines evaluated at best-epoch weights

### Comparison
SQMM (642 params) vs. QIREN (649), IGA (673), FINER (691), SIREN (673), MSA-INR (673), CAFE (enc.) (703), all fitted to the same Cello signal

### Falsification Criterion
Re-training SQMM on Cello under the stated protocol gives a mean MSE that is not clearly below the best ~650-parameter baseline (e.g. above ~2 ×10^-3, or within one SD of FINER/CAFE (enc.) re-run under the same budget), or QIREN reaches within a factor of 2 of SQMM.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x372 at 0x1CBE011F0E0>

### Image Kind
table

### Caption
Table 1: MSE↓ (×10^-3) on sound and image representation tasks, mean ± SD. ⋆ marks our model and its subscript the number of shots. QVF has no audio configuration. Best runs of all models are in Table 15. Best in bold.

### Arxiv Url
https://arxiv.org/abs/2611.04574

### Openreview Url
https://openreview.net/forum?id=TvwErOvfcr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.04574

###  Split
train

---

## Paper 975
### Arxiv Id
2611.04760

### Title
Koopman Generative Operators for Efficient Probabilistic Time-Series Forecasting

### Authors
['Raz Marshanski', 'Liran Nochumsohn', 'Mayank Jauhari Iitr', 'Boris Oreshkin', 'Omri Azencot']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Probabilistic time-series forecasting asks a model for a full predictive distribution over future values, not just a point forecast, so that uncertainty can inform decisions in areas such as energy and finance. Diffusion and flow-matching forecasters can represent flexible distributions, but they need many iterative sampling steps at inference. Latent-dynamics models such as K2VAE are cheaper, but they tie uncertainty to a sampled initial latent state. The ProbTS benchmark compares these model families on standard datasets using CRPS (probabilistic accuracy) and NMAE (point accuracy).

### Method
KGO normalizes the input with RevIN, splits it into non-overlapping patches and encodes them with an sLSTM. Koopman Patch Embedding (KoPE) then rolls the last latent state forward with powers of a learned linear operator K (spectrally normalized so ||K||_2 <= 1), which gives one latent per future patch. These latents feed two decoders. A residual-MLP decoder produces a deterministic forecast. Koopman Flow Matching (KoFM) lifts a noise/data interpolant conditioned on the KoPE latent, transports it with a closed-form affine map e^{(1-tau)A} z + (1-tau) b, and decodes the result. At inference tau = 0, so sampling takes a single step. An Adaptive Uncertainty Gate (AUG) mixes the two forecasts with per-variate, per-horizon weights g in [0,1]. The model is trained end-to-end with an energy-score (sample CRPS) loss plus a quantile pinball loss.

Evaluation follows the ProbTS long-term protocol: context length 96, horizons {96, 192, 336, 720}, CRPS estimated from 100 samples, mean and std over 5 independent retraining runs. Baselines are TSDiff, CSDI, TimeGrad, GRU MAF, Trans MAF, GRU NVP and K2VAE.

### Claim
On ETTh2 long-term forecasting (context 96), KGO has lower CRPS than K2VAE, the strongest baseline, at every horizon: 0.134±0.001 vs 0.162±0.009 (H=96), 0.155±0.002 vs 0.186±0.018 (192), 0.173±0.002 vs 0.257±0.023 (336), 0.177±0.002 vs 0.280±0.014 (720). Averaged over horizons this is 0.160 vs 0.221, about 27% lower.

### Claim Source
Table 5, page 21 (horizon averages in Table 1, page 7)

### Metric
CRPS (lower is better) from 100 forecast samples, ProbTS evaluator; ± is the std over 5 independent retraining and evaluation runs

### Comparison
KGO vs. K2VAE (and TSDiff, CSDI, TimeGrad, GRU MAF, Trans MAF, GRU NVP) on ETTh2-L at horizons 96/192/336/720

### Falsification Criterion
Retraining KGO on ETTh2 under the ProbTS long-term protocol gives a horizon-averaged CRPS that is not clearly below K2VAE's 0.221 (for example, above about 0.20), or KGO's CRPS at H=96 or H=192 lands within one K2VAE std of K2VAE's mean.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x1283 at 0x1CBE011F1D0>

### Image Kind
table

### Caption
Table 5: Full long-term probabilistic forecasting results across all baselines and datasets; protocol as in Table 1. Lower CRPS values indicate better predictions. Each cell reports the mean ± standard deviation of the CRPS across 5 independent runs of retraining and evaluation. Red bold: best; blue underline: second best. Due to the excessive time and memory consumption, some results are unavailable and denoted as "–".

### Arxiv Url
https://arxiv.org/abs/2611.04760

### Openreview Url
https://openreview.net/forum?id=JfDahUWjah

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.04760

###  Split
train

---

## Paper 976
### Arxiv Id
2611.04903

### Title
Heads That Write, Not Just Point: Image Retrieval Heads in Vision-Language Models

### Authors
['Junsung Park', 'Uiwon Hwang', 'Donghun Kang', 'Yeongtak Oh', 'Jaewon Jeong', 'Gyeongtae Yoo', 'Han Cheol Moon', 'Jungbeom Lee', 'Sungroh Yoon']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Large vision-language models (LVLMs) can take many interleaved images and text in one prompt, but to answer a question about one image they must first find that image in context ('in-context image retrieval'). Accuracy on multi-image benchmarks falls as the number of images grows, yet it is unclear which internal components perform this selection. Prior head-level analyses identify specialized heads by where they attend; this paper asks whether attention alone identifies the heads that the model actually relies on, or whether what a head writes into the residual stream also matters.

### Method
Heads are scored on ICIR-MCQ, a probe built from MS-COCO images interleaved with MM-NIAH text passages: the model must pick which of four captions describes the one image that contains a queried category (5 or 6 candidate images, 6,000 samples). At the last token of the final category mention (the 'cattok'), the pointer criterion ranks each head by whether its attention mass over each image's visual-token span puts the target image first (R@1). The writer criterion trains, per head, a tiny dual-encoder probe (one linear layer on the head's value-weighted output and one on the mean-pooled LVLM image embedding, 256-d, InfoNCE) and ranks heads by R@1 of retrieving the target from a held-out pool of 1,200 images.

The union of the pointer top-100 and writer top-100 is split into three disjoint sets: overlap (in both), pointer-only, and writer-only. On Visual Haystacks (Yes/No questions such as 'In the image that contains a sofa, is there a bottle?', 1,000 samples per haystack size N), the top-K heads of each set (ordered by pointer rank, or by writer rank for writer-only) are zero-ablated before o_proj from the anchor-object token to the last prefill token, for K in {5,...,30}. Each arm is compared with ablating K uniformly random heads (mean of 3 seeds). Decoding is greedy, so runs are deterministic apart from the random-head draw.

### Claim
In LLaVA-OneVision-7B on Visual Haystacks with N in {2, 3, 5} images and K = 10 ablated heads, ablating pointer-writer overlap heads lowers accuracy by 0.165 to 0.193 relative to the matched random-head control, versus 0.055 to 0.094 for pointer-only heads and at most 0.005 for writer-only heads.

### Claim Source
Table 14 (Appendix J.2), page 25; same pattern for the four main models in Figure 3 (page 8) and Figure 7 (page 24)

### Metric
Yes/No accuracy minus accuracy under matched-K random-head ablation (mean of 3 random seeds); more negative means more damage. n = 1,000 samples per N; no ± reported, but the paper reports the overlap drop is significant by McNemar (p < 0.05) against all 3 random seeds in 24 of 30 (N, K) cells and against at least 2 seeds in all 30

### Comparison
Zero-ablation of top-K pointer-writer overlap heads vs. top-K pointer-only heads vs. top-K writer-only heads vs. K random heads, same model, same samples, same intervention window

### Falsification Criterion
With independently re-derived pointer and writer rankings for LLaVA-OneVision-7B, at N in {2, 3, 5} and K = 10, the overlap arm's accuracy drop relative to random is not at least ~0.05 larger than the pointer-only drop, or writer-only ablation drops accuracy by more than ~0.03 relative to random.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x600 at 0x1CBE011F2C0>

### Image Kind
table

### Caption
Table 14: LLaVA-OneVision-7B set-partition ablation: accuracy minus the matched random control (mean of three seeds) for the pointer-and-writer overlap (first row per N), pointer-only, and writer-only sets. Baseline is the unablated accuracy at each haystack size.

### Arxiv Url
https://arxiv.org/abs/2611.04903

### Openreview Url
https://openreview.net/forum?id=x59KtHPgHO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.04903

###  Split
train

---

## Paper 977
### Arxiv Id
2611.04907

### Title
Cool Graphs: Active Property Search Towards Quantum Nano-Refrigerators

### Authors
['Sofia Blyufer', 'Amir Kleiner', 'Uri Peskin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Nanoscale electronic junctions can, in some configurations, absorb energy from their bosonic (e.g. phonon) environment under a voltage bias, a necessary condition for a quantum nano-refrigerator. Checking a single configuration requires solving a many-body master equation whose size grows as 2^N in the number of orbitals, and under uniform random sampling of the physical parameters only about 1.2-9.2% of configurations show positive bosonic energy flux. Finding such configurations is therefore a rare-event search problem in which each oracle call is expensive, and the paper asks whether a learned surrogate with active learning can find them far more efficiently than random or standard Bayesian-optimization search.

### Method
Each candidate is a rectangular grid of n sites (8 training topologies from 1x2 to 3x3) with parameters sampled from the ranges in Table 1 (site energies, inter-site coupling, decay constants, electrode and bath couplings, temperature). An oracle builds Born-Markov/secular rate matrices in the 2^N Fock space, solves for the steady state, and computes the bosonic energy flux F_E; the label is positive if F_E > 10^5 eV/s. The system is encoded as a graph (site nodes with features [alpha_i, T, eta_(i,L), eta_(i,R)], bath nodes with only T non-zero; site-site edges weighted by h_sys couplings and site-bath edges by W; features signed-log1p transformed and z-scored) and a GVAE (multi-head GAT encoder, auxiliary node/edge reconstruction decoders, attention pooling, MLP classification head; latent dim 32, hidden 128) is trained with reconstruction + KL + classification losses, in two stages.

Active learning starts from a 28,000-graph labelled pool. In each of 32 cycles, 10,000 candidates are freshly sampled, 20 MC-dropout forward passes estimate the predictive variance, the 500 most uncertain candidates are simulated with the oracle, and the GVAE is retrained on the enlarged pool (16,000 oracle calls per trajectory). Baselines at the same 16,000-call acquisition budget: random acquisition (same starting pool), and Gaussian-process Bayesian optimization (one GP per topology, Matern-5/2 + white noise, EI or UCB on signed-log F_E, 2,000 calls per topology, 1,200 candidates scored per step, started cold from 12 random points). A five-member deep ensemble variant of the uncertainty acquisition is also reported.

### Claim
At a matched budget of 16,000 oracle calls, MC-dropout uncertainty-driven acquisition with the GVAE finds 4477 ± 105 positive-flux configurations, versus 670 ± 14 for random acquisition (6.68x enrichment, 3.58 vs. 23.88 oracle calls per positive) and 3073 ± 580 / 2923 ± 1076 for GP Bayesian optimization with UCB / EI.

### Claim Source
Table 3, page 8 (per-topology breakdown in Table 7, Appendix J, page 19)

### Metric
Number of positive-flux configurations (F_E > 10^5 eV/s) among the 16,000 acquired points, higher is better; ± is the sample standard deviation over three independent search trajectories (different random seeds)

### Comparison
MC-dropout active learning (GVAE surrogate) vs. random acquisition from the same sampler and starting pool, and vs. per-topology GP-BO (EI and UCB), all with 16,000 oracle calls over the 8 training topologies

### Falsification Criterion
With the authors' sampler, oracle and protocol, MC-dropout acquisition finds fewer than ~3x the positives of random acquisition at 16,000 calls, or its mean positive count does not exceed the GP-BO (UCB) mean by more than the GP-BO trajectory spread (i.e. below ~3650).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1155x544 at 0x1CBE011F3B0>

### Image Kind
table

### Caption
Table 3: Search results at a matched budget of 16,000 oracle calls, three independent trajectories per strategy. The held-out rows are obtained by retraining a GVAE from scratch on the shared 28,000-graph initial pool plus that strategy's 16,000 acquisitions, giving a 44,000-graph pool in every case, so they isolate which points were acquired rather than how many; the rows above them concern the search itself, which for GP-BO uses no initial pool. Enrichment is the ratio of positives found to the random strategy at the same budget. The two GP-BO columns are the same Gaussian-process surrogate under different acquisition functions; it divides its budget evenly across the eight topologies, because a Gaussian process requires a fixed-dimensional input space, whereas the active-learning loop reallocates (Appendix J).

### Arxiv Url
https://arxiv.org/abs/2611.04907

### Openreview Url
https://openreview.net/forum?id=PRkY0xcxEL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.04907

###  Split
train

---

## Paper 978
### Arxiv Id
2611.04974

### Title
LLMs as MDP Designers: A Dependency-Aware Agentic Framework for Automated Robot Policy Generation

### Authors
['Hong Je-Gal', 'Jinwoo Kim', 'Chanbin YI', 'Hyun-Suk Lee']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Training a robot with reinforcement learning (RL) requires someone to formulate the problem as a Markov decision process (MDP): choose observations, actions, reward terms and termination conditions, and then implement them in a simulator. This is done by hand by experts and is easy to get wrong; a formulation can produce code that runs but a policy that never learns the task. The paper asks whether LLMs can do this design work automatically from a natural-language task description, so that the output is a standalone trained RL policy, and argues that general-purpose coding agents tend to produce executable environments with misaligned MDPs.

### Method
ARPG is a multi-agent pipeline in which all agents use GPT-5.2. In the modeling phase, a parameter agent reads the task description and a robotics agent summarizes the robot's Isaac Lab Python/USD spec; then a fixed sequence of agents produces the objective, decision/state variables, constraints, a mathematical formulation (LaTeX) and finally a state-action-reward (SAR) MDP specification. Each agent outputs a self-assessed confidence score; below a threshold, an error-correction agent checks the artifact against an agent-specific checklist and the same agent is re-invoked with the diagnosis while upstream artifacts stay fixed. In the implementation phase, configuration agents generate Isaac Lab manager-based modules in three stages (scene/policy; action/observation/event/termination; reward), a coding agent assembles them, and runtime errors are routed back to the responsible module agent, with at most five revision rounds.

Baselines receive the same task description, robot/USD information and per-configuration Isaac Lab documentation: one-shot GPT-5.2 and Gemini-3, iterative GPT-5.2 (revises code from execution error logs, up to five rounds), and the off-the-shelf agents Codex (GPT-5.2) and Claude Code (Claude Sonnet 4.6). Tasks are CartPole, Ant, Humanoid, Franka Reach and Franka Lift in Isaac Lab 2.1.0 / Isaac Sim 4.5.0. Each method-task pair is run in 10 independent generation-and-training trials. PGSR (policy generation success rate) counts a trial as successful if the trained policy passes at least 16 of 20 fixed-seed evaluation episodes under automatic task criteria (e.g. Ant: survive 16 s, base height >= 0.31 m, mean forward velocity >= 0.5 m/s, up-projection > 0.93 and heading projection > 0.80 from 1 s to 16 s; Reach: end-effector error <= 0.10 m over the final 1-s hold for each of three 4-s targets). Trials that fail earlier count as failures.

### Claim
With 10 trials per cell, ARPG's policy generation success rate is 0.9 on Ant and 0.9 on Reach, versus at most 0.4 (Ant, Codex) and 0.3 (Reach, Claude Code) for every baseline, and ARPG has the highest PGSR on all five Isaac Lab tasks (summed over tasks, 36/50 successful trials vs. 13/50 for Codex and for Claude Code and 11/50 for iterative GPT-5.2).

### Claim Source
Table 2, page 9 (Wilson CIs in Table 13, Appendix F.3, page 26)

### Metric
PGSR: fraction of 10 independent generation-and-training trials whose trained policy passes >= 16/20 fixed-seed evaluation episodes under task-specific criteria; higher is better. No ± in the table; the paper gives 95% Wilson intervals by success count (e.g. 9/10: [0.60, 0.98]; 4/10: [0.17, 0.69]; 3/10: [0.11, 0.60]). Table entries are MSR / EISR / PGSR triplets; the 50-trial totals in the statement are sums of the table's counts, not a statistic reported by the paper.

### Comparison
ARPG (GPT-5.2) vs. iterative GPT-5.2, Codex (GPT-5.2) and Claude Code (Sonnet 4.6), all given the same inputs and up to five execution-feedback revision rounds; one-shot GPT-5.2 and Gemini-3 are also reported but score 0 PGSR everywhere.

### Falsification Criterion
Re-running 10 trials per method on Ant and Reach, ARPG's PGSR is not clearly higher than the best of Codex and Claude Code (e.g. ARPG <= 0.6 or a baseline >= 0.7 on either task), or summed over the five tasks ARPG's successful trials are not well above the best baseline's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x366 at 0x1CBE011F560>

### Image Kind
table

### Caption
Table 2: Success rates across benchmark tasks. All results are reported as triplets in the order of MSR, EISR, and PGSR. Bold indicates the best value for each metric within a task. Corresponding 95% Wilson confidence intervals are provided in Appendix F.3.

### Arxiv Url
https://arxiv.org/abs/2611.04974

### Openreview Url
https://openreview.net/forum?id=bvhaE5w1Z4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.04974

###  Split
train

---

## Paper 979
### Arxiv Id
2611.05041

### Title
Positional Encoding Is All You Need For Scalable Equivariance Constraint Relaxation

### Authors
['Hagay Michaeli', 'Haggai Maron', 'Daniel Soudry']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Equivariant networks build known symmetries (rotations, translations, permutations) into their layers, which often improves sample efficiency, but the constrained parameterization can make optimization harder, and the data may only approximately satisfy the symmetry. Recent work relaxes the constraint during training by adding non-equivariant dense branches in parallel to each equivariant layer and annealing them to zero, so the final model is strictly equivariant again. These dense branches greatly increase parameter count and training time. This paper proposes a cheaper relaxation: add a symmetry-breaking positional encoding (PE) to the input during training and anneal it away.

### Method
The relaxed model is h_λ(x) = f_θ(x, λγp), where f_θ is the unchanged equivariant network, p is a positional encoding fixed in the canonical frame (not rotated with the input), γ is a learnable scalar initialized to 1, and λ(t) is a schedule that reaches 0 by the end of training, so the evaluated model is the original strictly equivariant architecture. For VN-PointNet (Vector Neurons, Sn × SO(3) equivariant), the best additive variant uses a sinusoidal per-point-index encoding p ∈ R^{N×3} (Eq. 4, Vaswani-style with 3 coordinates), added to the input points x' = x + λγp, with a linear decay λ(t) = 1 − t/T. The loss is L_task + β‖λ(t)γp‖² with β = 0.001 (concat variant: x' = [x, λγp] ∈ R^{N×6}, β = 0.005).

Setup: ModelNet40 classification, 300 points per cloud, SO(3)/SO(3) protocol (random rotations during both training and evaluation), training hyperparameters from Pertigkiozoglou et al. (2024): batch 32, Adam lr 1e-3, weight decay 1e-4, StepLR. The baseline CR method (Pertigkiozoglou et al.) adds a dense linear layer over flattened vector channels in parallel to every VN layer, annealed to zero; its schedule and β were tuned over the same search space (best: triangular schedule, β = 0.01). Validation is done with PE removed. Accuracy is the best validation instance accuracy over training, averaged over 5 seeds.

### Claim
On ModelNet40 under the SO(3)/SO(3) protocol (300 points), VN-PointNet trained with additive sinusoidal PE relaxation (PE removed at evaluation) reaches 79.6 ± 0.4% instance accuracy, above dense-layer constraint relaxation (74.0 ± 1.9%) and the strict VN-PointNet baseline (67.5 ± 0.5%), with essentially unchanged parameters (1.97M vs. 8.98M for CR) and time per epoch (27.9 s vs. 97.6 s for CR).

### Claim Source
Table 1, page 8

### Metric
Instance accuracy on the ModelNet40 validation set (higher is better), taken as the best validation accuracy during training; mean ± std over 5 random seeds. Parameters and time per epoch on one RTX A6000 also reported.

### Comparison
VN-PointNet + PE (additive and concat) vs. VN-PointNet + dense-layer CR [Pertigkiozoglou et al.] vs. strict VN-PointNet, same training hyperparameters and same relaxation-hyperparameter search for PE and CR

### Falsification Criterion
Re-running VN-PointNet on ModelNet40 (SO(3)/SO(3), 300 points, 5 seeds) with additive sinusoidal PE annealed to zero gives a mean accuracy within about 2 points of a tuned CR run, or no more than a few points above the strict baseline (the paper reports +5.6 over CR and +12.1 over the baseline).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x600 at 0x1CBE011F5C0>

### Image Kind
table

### Caption
Table 1: ModelNet40 classification accuracy and training cost. Results for VN-PointNet and VN-DGCNN under strict equivariance, dense-layer constraint relaxation (CR), and our positional-encoding relaxation (PE; additive and concatenative variants). Accuracy is the average best validation accuracy over training (mean ± std over 5 random seeds). All models are trained and evaluated on randomly rotated point clouds (SO(3)/SO(3)). "Parameters" counts trainable parameters in the trained architecture, and "Time per epoch" is computed by dividing total wall-clock training time on a single NVIDIA RTX A6000 with batch-size 32 by the number of epochs.

### Arxiv Url
https://arxiv.org/abs/2611.05041

### Openreview Url
https://openreview.net/forum?id=cYC8wdYHgB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.05041

###  Split
train

---

## Paper 980
### Arxiv Id
2611.05066

### Title
VIGOR: Visual Gain Ordering for Hallucination Mitigation in Multimodal Discrete Diffusion Language Models

### Authors
['Junzhe Chen', 'Tian Qin', 'Eugenie Shi', 'Tianshu Zhang', 'Qiang Ju', 'Lijie Wen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multimodal discrete diffusion language models (e.g. LLaDA-V, Lumina-DiMOO) generate an answer by starting from a fully masked sequence and repeatedly unmasking ('committing') the masked positions they are most confident about, in blocks. Like autoregressive vision-language models, they hallucinate content that is plausible under language priors but not present in the image. The authors argue that in diffusion decoding part of the problem is the order of commitment: positions whose high confidence comes from language priors get committed early and then bias the remaining positions through bidirectional attention. Existing hallucination fixes (contrastive decoding, activation steering) were designed for left-to-right decoding and only change which token is chosen, not when a position is committed.

### Method
VIGOR keeps the base model, block schedule, generation length and per-step unmask budget unchanged, and changes only the score used to pick which masked positions to commit at each denoising step. At every step it runs the usual image-conditioned forward pass and a second 'visual-ablation' pass in which the image input is replaced by [MASK] (projected image embeddings replaced by the [MASK] embedding for LLaDA-V; VQ image tokens replaced by [MASK] tokens for Lumina-DiMOO), with the text and current mask pattern unchanged. For each masked position the candidate token is the argmax of the image-conditioned distribution; its confidence under the two passes, c_img and c_noimg, gives the score s = (c_img - c_noimg) + log((c_img + 1e-8)/(c_noimg + 1e-8)). The top-k positions by s in the current block are committed to their image-conditioned argmax tokens. Decoding is greedy (temperature 0), so runs are deterministic; cost is about 2x the baseline decoding time.

Baselines on POPE are vanilla confidence-ordered decoding, VCD (logit contrast against a Gaussian-noised image, applied at every denoising step, with commit decisions driven by the clean branch) and ICT (head-level activation shifts from probes trained on clean/blurred image pairs, applied over the whole generation span). POPE asks balanced yes/no questions about whether an object is in an image (random, popular and adversarial negative sampling) over MSCOCO, A-OKVQA and GQA images; accuracy and F1 are reported for each of the nine subsets.

### Claim
On POPE-COCO with Lumina-DiMOO, VIGOR raises F1 to 79.3 / 79.3 / 74.8 on the random / popular / adversarial splits, versus 70.1 / 68.1 / 66.2 for the best adapted baseline (ICT) and 67.7 / 66.8 / 65.1 for vanilla decoding, a margin of at least 8.6 F1 points over every baseline on every split.

### Claim Source
Table 1, page 7

### Metric
POPE F1 (higher is better; accuracy also reported). Single deterministic run with greedy decoding; no error bars or seeds reported.

### Comparison
VIGOR ordering vs. vanilla confidence ordering, VCD and ICT on the same Lumina-DiMOO checkpoint, same block schedule and generation settings

### Falsification Criterion
Re-running Lumina-DiMOO on POPE-COCO (random, popular, adversarial), VIGOR's F1 is not at least ~5 points above both vanilla decoding and the best of VCD/ICT on each split, or VIGOR's gain over vanilla falls below ~5 F1 points on any of the three splits.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x1105 at 0x1CBE011F6B0>

### Image Kind
table

### Caption
Table 1: Main results on POPE. We compare VIGOR against the vanilla Baseline, VCD and ICT. The values highlighted in green indicate the best metric under each setting. Arrows next to each value report the change vs. Baseline (↑/↓ = improvement on higher-/lower-is-better metrics).

### Arxiv Url
https://arxiv.org/abs/2611.05066

### Openreview Url
https://openreview.net/forum?id=2ZlTG9IUvR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.05066

###  Split
train

---
