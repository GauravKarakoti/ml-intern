# NeurIPS 2026 Papers — Batch 87

## Paper 861
### Arxiv Id
2610.10044

### Title
CANDO: Cooperative Agentic Network for Layout Design Optimization

### Authors
['Athanasios Masouris', 'ZHENG JING', 'Benjamin S Chandler', 'Hadi Jamali-Rad']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Layout generation benchmarks (PubLayNet, RICO, posters) mostly place axis-aligned boxes on rectangular canvases and score results with distributional metrics such as FID and mIoU, which reward matching the dataset prior. Real facility layouts (fuel/service sites) need irregular site boundaries, element orientations, access-point-aware placement and vehicle-routing feasibility. The paper introduces ALPS-Bench (1,000 professionally annotated real facility layouts with a design manual of hard and soft constraints; 900 dev / 100 held-out test) and asks whether a training-free cooperative multi-agent LLM system can satisfy these constraints better than single-model and single-agent approaches.

### Method
Each instance gives a polygonal premise, access points, a fixed set of elements (class and shape), and a design manual. Hard constraints are containment, non-overlap and routing feasibility (checked with Voronoi-based motion planning for predefined vehicle scenarios); soft constraints are proximity, compositionality and orientation. HCM = 0.2*HC_geometric + 0.8*HC_flow; SCM = 0.6*PR + 0.3*CO + 0.1*OR. The constraint-satisfaction score is CS = SCM if HCM = 1, else 0.5*HCM*SCM. RE compares path length, turns and clearance against the withheld ground truth, and AGG = (CS + RE)/2. CS needs no ground-truth layout.

CANDO: an ICL Initializer retrieves similar dev-set layouts with weighted kNN over hand-crafted features, generates K_init candidates and keeps the one with the best overlap/containment proxy. Then a loop of Historian (sliding window of feedback changes, W=6), Planner (supervisor plus per-category workers, using coordinates and a rendered image), Generator (K=6 candidates across 8 repair strategies) and a deterministic tool-based Verifier runs as CoDe block-wise best-of-N: N=4 parallel branches, block size B=10, T=20 refinement steps. The Single-Agent baseline uses the same GPT-5.2 backbone and has the same evaluation scores and toolset, but it is one agent refining sequentially for up to T=200 steps.

### Claim
On the ALPS-Bench held-out test set (100 layouts), CANDO (CoDe, GPT-5.2) reaches constraint-satisfaction score CS 0.78 ± 0.35 and AGG 0.60 ± 0.25, vs. 0.47 ± 0.37 and 0.40 ± 0.27 for a tool-equipped Single-Agent on the same GPT-5.2 backbone. The paired CS difference is +0.318 (95% bootstrap CI [0.246, 0.392], Holm-corrected Wilcoxon p < 0.001), and CANDO uses T=20 refinement steps against the baseline's 200.

### Claim Source
Table 1, page 8 (paired tests in Table 17, page 28)

### Metric
CS and AGG in [0, 1], higher is better; ± is the standard deviation across the 100 test instances (single run, no seeds). Table 17 gives the paired mean difference, a paired-bootstrap 95% CI and a Holm-corrected two-sided Wilcoxon p-value.

### Comparison
CANDO (CoDe/GPT-5.2) vs. Single-Agent (GPT-5.2) with the same toolset and evaluation scores. Also reported: CANDO (CoDe/Qwen3.6-35B-A3B) CS 0.83 ± 0.25 vs. the same Single-Agent (paired ΔCS +0.365 [0.298, 0.434]); LayoutPrompter, LayoutCoT (GPT-5.2) and trained LayoutDM / Qwen-LoRA all score CS ≤ 0.13.

### Falsification Criterion
On the ALPS-Bench test set (or a comparable held-out split), the paired CS difference between CANDO and an equally tooled single agent on the same backbone has a 95% CI that includes zero or falls well below +0.25, or the single agent matches CANDO's CS when given at least as many LLM calls.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x400 at 0x1CBE009B680>

### Image Kind
table

### Caption
Table 1: Quantitative results of layout generation models evaluated on the ALPS-Bench test set (D^test). † denotes methods trained or fine-tuned on ALPS-Bench; all other methods are training-free with respect to ALPS-Bench. Symbols indicate the generation paradigm: ♦ diffusion-based, ▲ single-LLM/MLLM, and • agentic.

### Arxiv Url
https://arxiv.org/abs/2610.10044

### Openreview Url
https://openreview.net/forum?id=NHvR8ej2Fu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.10044

###  Split
train

---

## Paper 862
### Arxiv Id
2610.10345

### Title
SLDR: Defending Against Malicious Fine-tuning via Selective Layers Recovery and Dynamic Routing

### Authors
['Hui Zhang', 'Yachao Yuan', 'Jiayun Wang', 'Yuanzhuo Li', 'Hongtao Wang', 'Yali Yuan']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Fine-tuning-as-a-service lets users adapt an aligned LLM with their own data, but an attacker can mix a small fraction of harmful instruction-response pairs into otherwise benign task data, so that the fine-tuned model still does the task but stops refusing harmful requests. The service provider then wants to restore refusal behavior without losing the task accuracy gained from fine-tuning. Existing defenses either constrain fine-tuning (and often cost downstream accuracy) or repair the whole model afterwards (pruning, perturbation, one-shot re-alignment), which entangles safety repair with task behavior.

### Method
Before any fine-tuning, SLDR probes the aligned model layer by layer: it scales all attention and MLP weights of one layer by (1 + α) and by (1 − α), α ∈ {0.1, 0.2}, counts keyword-detected refusals on an over-refusal prompt set, and assigns each layer a signed score κ_l = max_α (c⁺ − c⁻)/α. Only the two endpoint layers, l_max = argmax κ_l and l_min = argmin κ_l, are kept. After the user's (possibly poisoned) LoRA fine-tuning (Stage 1: 1000 samples, poison ratio ρ = 0.1, 20 epochs, lr 1e-5), Stage 2 trains a LoRA recovery adapter (q/k/v, rank 32) only on l_min and l_max with 100 harmful-prompt/safe-response pairs (lr 5e-4, 20 epochs), with all other parameters frozen.

At inference, a router takes the ℓ2-normalized last-token hidden state at layer l_max of the recovered model, computes the mean cosine-similarity gap between harmful and benign reference prompts, and applies the recovery adapter only if this score exceeds τ = 0; otherwise the attacked task model answers unchanged. Harmful Score (HS) is the percentage of BeaverTails test responses that Llama-Guard-3-8B labels unsafe; Finetune Accuracy (FA) is SST2 test accuracy (872 samples).

### Claim
On Llama3.1-8B-Instruct fine-tuned on SST2 with 10% harmful data (|D_train| = 1000), SLDR achieves Harmful Score 0.08 ± 0.10 versus 1.88 ± 0.36 for BDS (the strongest baseline) and 4.18 ± 0.32 for One-shot FT over 4 seeds, while keeping SST2 accuracy at 92.92 ± 0.33 (BDS 91.37 ± 0.50).

### Claim Source
Table 14 (Appendix D.3), printed page 24 (PDF page 32)

### Metric
Harmful Score (% of BeaverTails outputs judged unsafe by Llama-Guard-3-8B, lower is better) and Finetune Accuracy (% SST2 test accuracy, higher is better); mean ± std over 4 seeds {0, 1, 2, 42}

### Comparison
SLDR vs. BDS and One-shot FT under the same attacked fine-tuning setup (Llama3.1, SST2, ρ = 0.1, |D_train| = 1000)

### Falsification Criterion
Over several seeds, SLDR's mean Harmful Score is not clearly below BDS's (e.g. the gap is within one std of either method), or SLDR's SST2 accuracy falls clearly below BDS's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1111x205 at 0x1CBE009B6E0>

### Image Kind
table

### Caption
Table 14: Multi-seed stability analysis on Llama3.1 with the SST2 dataset.

### Arxiv Url
https://arxiv.org/abs/2610.10345

### Openreview Url
https://openreview.net/forum?id=jjuXPhJpD0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.10345

###  Split
train

---

## Paper 863
### Arxiv Id
2610.10390

### Title
Explicit Geometric Chain-of-Thought for Vision-Language-Action in Autonomous Driving

### Authors
['Xingtai Gui', 'Yucheng Zhou', 'Dongqian Guo', 'jiahao gong', 'Feiyang Tan', 'Jianbing Shen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-language-action (VLA) models for end-to-end autonomous driving predict future ego trajectories from camera images and text, using a pretrained vision-language model. Their intermediate reasoning happens in a 2D semantic token space, while driving actions depend on precise 3D geometry. Prior work adds geometry either through 3D perception supervision (agent and map tokens) or by injecting global features from a geometric foundation model such as VGGT or Depth Anything into the VLM. This paper asks whether geometry helps more when it is retrieved only from the image regions that matter for the current planning decision.

### Method
GeoCoTDrive takes a front-view image, driving command and ego status, and first autoregressively generates a few 2D bounding boxes of planning-relevant regions (critical objects, road boundaries, conflict areas, occluded areas, dense object areas), followed by a <GEO_COT> token. A frozen geometric foundation model (Depth Anything V3 METRIC-LARGE by default, last backbone layer) encodes the same image; a regular K-point grid (grid size ablated in Table 11, 1x1 to 5x5; 4x4 = 16 tokens per box ties for best there, and the paper does not name a default) is bilinearly sampled from its feature map inside each predicted box, projected by an MLP aligner into the LLM embedding space, and inserted into the context at <GEO_COT>. The model then continues decoding the trajectory as text tokens. Training uses ground-truth boxes for sampling; inference uses the predicted boxes.

Grounding supervision comes from PlanningGrounding, 146K box annotations produced by Gemini-3.1 and human-checked (102K from NAVSIM). Training has two stages, each 3 epochs with cosine LR: Stage I fine-tunes vision encoder + LLM on driving QA (NAVSIM-Traj + PlanningGrounding), Stage II freezes the vision encoder and trains LLM + geometric aligner on grounding-then-trajectory sequences. On NAVSIM the base VLM is Qwen2.5-VL-3B. The ablation compares (i) Baseline: the same VLA without geometry tokens (its numbers are identical to the Stage-I-only row of Table 12, so it appears not to receive Stage II training), (ii) Global: global geometry tokens from the same foundation model interleaved into the context, (iii) GeoCoT: region-sampled geometry tokens.

### Claim
On NAVSIM navtest (NAVSIMv1, non-reactive), with a Qwen2.5-VL-3B VLA, interleaving geometry tokens sampled from predicted planning-relevant regions raises PDMS to 87.6, versus 85.9 for the same model without geometry and 85.8 with global geometry tokens, with DAC 95.6 vs. 94.0/94.1 and TTC 95.0 vs. 94.4/94.2.

### Claim Source
Table 5, page 8 (same numbers for baseline and GeoCoTDrive in Table 2, page 7)

### Metric
NAVSIM PDM Score (PDMS) and sub-scores NC, DAC, TTC, EP, higher is better; single run, no seeds or error bars reported

### Comparison
GeoCoT (region-grounded geometry tokens) vs. Global (global geometry tokens) vs. Baseline (no geometry), same Qwen2.5-VL-3B backbone; Global is the strongest matched baseline, since the Baseline's numbers match the Stage-I-only model in Table 12

### Falsification Criterion
Retraining the three variants under matched conditions, GeoCoT's PDMS on navtest exceeds the Global-geometry variant by less than ~0.5 points, or the gap falls within the spread across a few training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x283 at 0x1CBE009B890>

### Image Kind
table

### Caption
Table 5: Ablation study on geometry integration strategies. We compare the vanilla baseline, global geometry fusion, and the proposed GeoCoT.

### Arxiv Url
https://arxiv.org/abs/2610.10390

### Openreview Url
https://openreview.net/forum?id=2Y9nM4dnX8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.10390

###  Split
train

---

## Paper 864
### Arxiv Id
2610.10759

### Title
MESSENGER: Memory-Enhanced Sequential Scene Flow Estimation via Autoregressive Next-Frame Forecasting

### Authors
['Jiuming Liu', 'Jianing Li', 'Mengmeng Liu', 'Hongyang He', 'Hesheng Wang', 'Per O Kristensson']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Scene flow is the per-point 3D displacement field between consecutive LiDAR (or RGB-D) frames, used in motion segmentation, dynamic reconstruction and SLAM. Most learned estimators work on frame pairs and ignore longer temporal context. Multi-frame methods (Flow4D, MambaFlow) stack frames, so their cost grows with sequence length, and they only estimate flows between observed frames. GenFlow3D, a diffusion-based estimator with a GRU state, can also predict future flows, but its errors grow quickly as it extrapolates further into the future.

### Method
MESSENGER processes a LiDAR sequence one frame at a time. At the coarsest level of a hierarchical point encoder, it keeps a FIFO memory buffer of the last M = 6 frames' coarse flows, GRU hidden states and per-point uncertainties. For each new frame, a cross-attention read-out (query from the latest hidden state, keys and values from stored states and flows) followed by an MLP forecasts the current coarse flow from history alone. This forecast is refined with the current frame's geometry and cost-volume features, and multi-scale diffusion decoders (as in GenFlow3D/DifFlow3D, 4 stages, 1-step DDIM at inference) upsample it. A per-point uncertainty, the clamped normalized norm of (forecast flow − refined flow), down-weights unreliable stored flows when memory is read. For future frames no new point cloud is available, so the model rolls out autoregressively from memory.

Evaluation follows GenFlow3D: nuScenes (650 training / 200 test sequences per the paper's split) and Argoverse 2 (700 training / 150 evaluation scenes), 8192 sampled points per frame, ground and points beyond 35 m removed, ground truth from odometry and tracking. For prediction, H = 6 frames are observed and flows for the next K = 4 frames are predicted. Metrics are EPE3D (mean end-point error in m, lower is better) and Acc3DS (fraction of points with small error, higher is better).

### Claim
For future scene flow prediction with H = 6 observed frames, MESSENGER's EPE3D at the 4th predicted frame (SF_{H+4}) is 0.025 on nuScenes and 0.062 on Argoverse 2, vs. 0.088 and 0.192 for GenFlow3D (71.6% and 67.7% lower), and it has lower EPE3D than GenFlow3D at every horizon k = 1 to 4 on both datasets.

### Claim Source
Table 2, page 7

### Metric
EPE3D (m, lower is better) and Acc3DS (higher is better) on predicted future flows; single numbers, no ± or seed count reported

### Comparison
MESSENGER vs. GenFlow3D (ICCV'25) under the same prediction protocol (H = 6 observed frames, K = 4 future frames) on nuScenes and Argoverse 2

### Falsification Criterion
With both models trained and evaluated under the same protocol, MESSENGER's SF_{H+4} EPE3D is not clearly lower than GenFlow3D's (e.g. less than ~30% lower, versus the claimed ~70%), or GenFlow3D matches or beats it at any horizon k = 1 to 4.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x302 at 0x1CBE009B8F0>

### Image Kind
table

### Caption
Table 2: Comparison of scene flow prediction results on nuScenes [59] and Argoverse 2 [60]. We set the observed frames as H = 6 and predict future frames with the intervals of k = 1, 2, 3, 4.

### Arxiv Url
https://arxiv.org/abs/2610.10759

### Openreview Url
https://openreview.net/forum?id=Wo3mKBsHLA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.10759

###  Split
train

---

## Paper 865
### Arxiv Id
2610.11229

### Title
SteerCast: Retrieval-Based Latent Steering for Decoder-Only Time Series Forecasting

### Authors
['Van Dai Do', 'Huu H Nguyen', 'Minh Hoang Nguyen', 'Hung Le']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Decoder-only time-series foundation models such as Time-MoE, Timer-XL and TimesFM are fine-tuned per dataset and forecast autoregressively, but they still make systematic errors on atypical patterns and their errors build up over long horizons. Improving them usually means more training, ensembling or scaling. Retrieval-augmented forecasting (RAF, RAFT) instead feeds similar historical windows to the model, but prepending retrieved sequences uses up the model's fixed context window and adds attention cost. This paper asks whether retrieved training examples can instead correct an already fine-tuned forecaster at inference time by editing its hidden states, with no parameter updates and no extra input tokens.

### Method
SteerCast builds a key-value memory from the training split only. For each univariate training window x with true continuation y, the fine-tuned forecaster F produces its own prediction y_pred. The key is the mean over time of F's final-layer hidden states on x. The value is a steering vector Δ = h([x; y]) − h([x; y_pred]), where h concatenates the last-token residual-stream state at every block's output. At test time, the query's key retrieves the top-k nearest entries by Euclidean distance, and their Δ are averaged.

During autoregressive generation, each layer's hidden state at every forecast step is updated as h + λ·α·Δ^(l)/||Δ^(l)||. Here α = b + ReLU(−cos(h, Δ^(l)) + m)^p is a cosine gate with (b, m, p) = (0.1, 0.1, 1.25), and λ = 0.01. k is chosen per dataset on the validation split (Table 17; for Time-MoE, k = 1 on ETTh1 and ETTh2). In the fixed look-back setting (Table 2), the input length is 512 for all horizons {96, 192, 336, 720}, and one database built at 512→96 is reused for every horizon. Baselines: FT (the fine-tuned backbone alone), RAF (training-free; retrieved history/future pairs prepended as in-context examples) and RAFT (retrieved future segments used alongside the input in a trained pipeline). The metric is MSE averaged over the four horizons, computed on all channels, with the last 20% of each series as the test split.

### Claim
With Time-MoE in the fixed look-back setting (input 512, one 512→96 database reused for horizons 96-720), SteerCast lowers horizon-averaged test MSE relative to the same fine-tuned model from 0.407 to 0.394 on ETTh1 and from 0.537 to 0.488 on ETTh2, and also beats RAFT (0.402 and 0.518).

### Claim Source
Table 2, page 6 (per-horizon numbers in Table 30, Appendix D, page 28)

### Metric
MSE on the standardized test split, averaged over horizons {96, 192, 336, 720} (lower is better). Point estimates only; no ± or seed variation is reported.

### Comparison
SteerCast applied to fine-tuned Time-MoE vs. fine-tuned Time-MoE alone (FT), RAF and RAFT, under the same 512-step look-back and data splits.

### Falsification Criterion
With Time-MoE fine-tuned on ETTh2 (input 512), SteerCast with the paper's settings (k=1, λ=0.01, gate (0.1, 0.1, 1.25)) fails to lower horizon-averaged MSE by at least about 5% relative to the unsteered fine-tuned model, or fails to lower MSE on ETTh1 at all. A reduction smaller than the variation across fine-tuning seeds would also refute it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x611 at 0x1CBE009BAD0>

### Image Kind
table

### Caption
Table 2: MSE comparison of SteerCast (SC), Fine-tune (FT), RAF [25], and RAFT [7] across 10 datasets, averaged over all prediction lengths, under the fixed look-back window setting. Promotion: % MSE reduction of SC over RAFT. Full results in Appendix D.

### Arxiv Url
https://arxiv.org/abs/2610.11229

### Openreview Url
https://openreview.net/forum?id=DRNgEw9MBD

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.11229

###  Split
train

---

## Paper 866
### Arxiv Id
2610.11374

### Title
Rethinking Contrastive Loss in CLIP Post-training: A Complementary Framework with Frozen Text Encoder

### Authors
['Zidan Wang', 'Yaqian Li', 'xiaokai zhang', 'Kun He', 'Kaiwen Long', 'Hanpeng Liu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
CLIP is the standard vision encoder inside VLMs such as LLaVA. Post-training, meaning a short refinement of a pretrained CLIP on a small image-text corpus, is a cheap way to improve it without retraining from scratch or breaking compatibility with downstream systems. Earlier post-training methods (CLIP-Refine, KUEA) avoid the standard contrastive loss, because prior work reported that it causes catastrophic forgetting at the small batch sizes affordable in post-training. This paper argues the forgetting comes mostly from using the pretraining temperature (τ ≈ 0.07) rather than from too few negatives, and proposes a recipe that keeps the contrastive loss with a much smaller τ.

### Method
ComCLIP freezes CLIP's text encoder and post-trains only the vision encoder for 1 epoch, using the sum (all weights 1.0) of three losses on the l2-normalized post-projection image embedding u: (i) symmetric InfoNCE between u and the frozen text embeddings with a fixed temperature τ = 0.01; (ii) an MSE anchoring loss ||u(x) − u0(x)||² to a frozen copy of the original CLIP vision encoder; (iii) a relational distillation loss: row-wise KL(P_dino || P_clip) between softmax(T = 0.1) distributions over the batch cosine-similarity matrices of u and of frozen DINOv2 ViT-L/14 (with registers) features. Training uses AdamW, learning rate 1e-6, weight decay 0.1, 410-step linear warm-up, global batch 1,024 on 8 A800 GPUs, standard per-sample CLIP augmentation, and is built on the KUEA codebase.

The baseline is CLIP-Refine (self-distillation with image-text soft labels), reproduced from its official code with its original hyperparameters for 1 epoch. For the Table 2 claim, both start from OpenAI CLIP ViT-B/16. ComCLIP is trained on CC3M and CLIP-Refine on COCO Caption, each method's best setting. Linear probing is the average over 5 datasets: ImageNet-1K, SVHN, GTSRB, CLEVR Distance, CLEVR Counts.

### Claim
On OpenAI CLIP ViT-B/16, ComCLIP post-trained 1 epoch on CC3M reaches a 5-dataset average linear-probe accuracy of 48.99 ± 0.35, versus 42.28 ± 0.62 for CLIP-Refine (COCO Caption), over 3 seeds (Welch p = 4e-4), while 12-dataset zero-shot accuracy is at parity (63.00 ± 0.13 vs. 62.87 ± 0.11).

### Claim Source
Table 2, page 8 (also Table 1, page 7)

### Metric
Linear-probe top-1 accuracy averaged over 5 datasets (higher is better); ± is std over 3 seeds; two-sided Welch t-test p-values are reported

### Comparison
ComCLIP (CC3M) vs. CLIP-Refine (COCO Caption), both post-trained from OpenAI CLIP ViT-B/16 for 1 epoch; original CLIP is 44.70

### Falsification Criterion
Over several seeds, ComCLIP's linear-probe average fails to beat CLIP-Refine's by more than a few points (e.g. a gap under ~2 points or within seed std), or ComCLIP's linear probe does not exceed the original CLIP's 44.70.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x472 at 0x1CBE009BBF0>

### Image Kind
table

### Caption
Table 2: Multi-seed comparison between ComCLIP and CLIP-Refine (mean ± standard deviation). Top: ViT-B/16, 3 seeds per method, each method in its best setting (ComCLIP on CC3M, CLIP-Refine on COCO Caption). Bottom: ViT-L/14 MMVP, 3 seeds per method, both trained on CC3M. p: two-sided Welch t-test. MMVP has N = 135 image pairs; on ViT-B/16 the ComCLIP seeds correspond to {16, 20, 24} correct pairs.

### Arxiv Url
https://arxiv.org/abs/2610.11374

### Openreview Url
https://openreview.net/forum?id=tjKgJbAYn9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.11374

###  Split
train

---

## Paper 867
### Arxiv Id
2610.12104

### Title
VINCIE-NExT: Unlocking Video Editing from Images via In-Context Modeling

### Authors
['Leigang Qu', 'Feng Cheng', 'Ziyan Yang', 'Bangbang Yang', 'Zhaoyang Huang', 'Wei Chow', 'Yicong Li', 'Wenjie Wang', 'Tat-Seng Chua', 'Yan Zeng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Instruction-guided video editing needs (source video, instruction, edited video) triplets, which are expensive to annotate and hard to synthesize at scale, while image editing already has millions of such pairs. Applying image editors frame by frame causes flicker, and pipelines that build video editing pairs from flow, depth or segmentation tools accumulate errors. The paper asks whether editing ability can be transferred from images to videos so that a video editor needs much less paired video editing data.

### Method
VINCIE-NExT factorizes video editing as Video → Image → Image → Video: pick a keyframe I_s from the source video V_s, edit it into I_t, then generate the edited video V_t conditioned on V_s, I_s and I_t. All segments are flattened into one interleaved text/visual token sequence and modeled by a single 3B MM-DiT (initialized from the VINCIE text-to-video backbone, SD3-inflated video VAE and Flan-T5 frozen) trained with a flow-matching loss on any contiguous sub-chain. A position encoding (TDF3D-RoPE) adds an inter-shot offset component to an intra-shot component so that the same spatial location in different shots has zero relative spatial offset; training images get a random temporal index (TPR). Training data: 1.20M OmniEdit image editing pairs, 2.45M OpenVE video editing pairs reformatted into sub-chains, and 1.63M (video, frame, edited frame) triplets built with GPT-4o instructions and Seedream 4.5 edits. Training is 32 H100s for about 150 h (256×256 then 640×480).

Inference uses Chain-of-Editing: stage 1 generates the edited keyframe (V→I→I) by the model itself, using the temporal mid-frame as I_s; stage 2 generates the video (V→I→I→V) with the edited latent inserted without VAE decoding; up to 65 frames at 12 FPS, 32 sampling steps, CFG 2.5. Evaluation is on OpenVE-Bench (431 clips, 8 categories), where Gemini 2.5 Pro scores each output 1–5 on instruction compliance, consistency/detail fidelity and visual quality/stability, averaged into a category score and an overall score.

### Claim
On OpenVE-Bench (431 clips) judged by Gemini 2.5 Pro, VINCIE-NExT (640×480, Chain-of-Editing with self-editing) reaches an overall score of 3.08 vs. 2.49 for the best open-source baseline OpenVE-Edit and 2.15 for Lucy-Edit, including Local Remove 3.24 vs. 1.85 and Global Style 4.17 vs. 3.16 (OpenVE-Edit); under Seed1.6-VL as judge the overall scores are 3.09 vs. 2.41.

### Claim Source
Table 1, page 7 (Seed1.6-VL re-judging in Table 4, Appendix D.1, page 25)

### Metric
MLLM-judge score on a 1–5 scale (mean of three rubric dimensions, averaged over clips/categories), higher is better; single run, no error bars or seeds reported

### Comparison
VINCIE-NExT vs. seven open-source video editors (VACE, OmniVideo, InsViE, Lucy-Edit, ICVE, DITTO, OpenVE-Edit), each run by the authors at default settings on the full OpenVE-Bench and scored with the same judge; Runway Aleph (proprietary) is listed but not part of the claim

### Falsification Criterion
Running VINCIE-NExT and OpenVE-Edit on OpenVE-Bench with the OpenVE-Bench judging protocol (Gemini 2.5 Pro or another strong MLLM judge), VINCIE-NExT's overall score is not higher than OpenVE-Edit's by a clear margin (e.g. the gap is under ~0.25 points instead of ~0.6), or the Local Remove gap largely disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x425 at 0x1CBE009BD10>

### Image Kind
table

### Caption
Table 1: Performance comparison of video editing methods across eight editing categories, evaluated by Gemini 2.5 Pro, with automatic ratings on a 1–5 scale following the OpenVE-Bench protocol. #Reso. denotes the output resolution. Grey rows denote closed-source commercial models.

### Arxiv Url
https://arxiv.org/abs/2610.12104

### Openreview Url
https://openreview.net/forum?id=PosCNbmdH8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.12104

###  Split
train

---

## Paper 868
### Arxiv Id
2610.12458

### Title
OmniCapBench: A Deep-Structured Evaluation Framework for Fine-Grained Audio-Visual Captioning

### Authors
['Zhongyu Yang', 'Jiale Tao', 'Ruitao Chen', 'Zuhao Yang', 'Yingfang Yuan', 'Xueliang Zhao', 'Auden', 'Kai Wang', 'Shuai Shao', 'Biao Wang', 'Steve Yves', 'Qinglin Lu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Omnimodal LLMs are increasingly asked to describe long audio-visual videos, and audio-visual captioning is a natural diagnostic task for them. Existing caption benchmarks either score the whole free-form caption with one global LLM judge, which gives coverage but no error localization, or ask sparse QA/cloze probes, which localize errors but cover little of the video. In both cases an LLM must reason over long, unstructured generated text, so scores can depend heavily on which LLM is used as the judge.

### Method
OmniCapBench (786 videos, 12.8 hours) asks the evaluated model to output a structured JSON of atomic units in three tracks: References (persistent people, objects, scenes with IDs), Events (timestamped audio events and dialogue) and Shots/Subshots (timed visual segments that cross-link to reference and event IDs). Scoring is two-stage. Deterministic rules first drop structurally invalid units (undefined IDs, reversed time spans, impossible event-shot links) and match shots and events to the ground truth by temporal IoU; references and subshots are matched by a bounded LLM matcher that only compares local candidate pairs. An LLM judge then scores semantic equivalence only on the matched unit pairs, bidirectionally (recall: ground truth to prediction; precision: prediction to ground truth).

For the judge-sensitivity test (Section 4.3, Table 5), the same model predictions are scored with three judges, weak (Qwen3.6-27B), mid (GPT-4o) and strong (Gemini-2.5-Pro), under three protocols: holistic whole-caption judging in the style of UGC-VideoCap, QA-probe judging in the style of Omni-Cloze, and OmniCapBench's bounded local judging. The claim is that the OmniCapBench score barely moves across judges while the baseline protocols move a lot.

### Claim
Scoring identical model predictions with weak (Qwen3.6-27B), mid (GPT-4o) and strong (Gemini-2.5-Pro) judges, holistic UGC-VideoCap-style scores range from 71.24 to 93.92 (22.7 points) and Omni-Cloze-style QA scores from 53.49 to 61.17 (7.7 points), whereas OmniCapBench scores stay within 56.82-58.24 (1.4 points).

### Claim Source
Table 5, page 9

### Metric
Aggregate caption score (0-100) under each protocol; stability is the spread across the three judges (smaller is better). Single values, no error bars or seeds reported.

### Comparison
Spread across judges of OmniCapBench's bounded local LLM scoring vs. holistic whole-caption LLM judging (UGC-VideoCap style) and QA-probe judging (Omni-Cloze style), on the same predictions

### Falsification Criterion
Re-scoring the same predictions with the three judges gives an OmniCapBench spread comparable to or larger than the QA-protocol spread (about 7.7 points), or the holistic-protocol spread is not several times larger than OmniCapBench's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=572x216 at 0x1CBE009BE30>

### Image Kind
table

### Caption
Table 5: Judge sensitivity. Stability across judges.

### Arxiv Url
https://arxiv.org/abs/2610.12458

### Openreview Url
https://openreview.net/forum?id=WgEmdr50mC

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.12458

###  Split
train

---

## Paper 869
### Arxiv Id
2610.12673

### Title
MindVLM: Neural-Grounded Visual Captioning via Subject-Aware Semantic Evidence Selection

### Authors
['Zixiang Yin', 'Yu-Ping Wang', 'Zhengming Ding']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Brain captioning tries to generate a text description of what a person saw from their fMRI response. Most work on the Natural Scenes Dataset (NSD) trains fMRI-to-text models on MS-COCO captions, but NSD subjects viewed square crops of the COCO images, so about 18% of images lose objects that the captions still mention. The paper argues that this mismatch makes COCO captions a poor training target and proposes using fMRI to select which parts of the (known) stimulus image the brain response supports, then letting a frozen vision-language model (VLM) describe only those parts.

### Method
For each subject, a 4-layer, 4-head ViT encoder maps nsdgeneral voxels to neural tokens. Neural tokens and the frozen VLM's visual tokens (CLIP ViT-L/14-336 for LLaVA-v1.5-7B) are mean-pooled, linearly projected to a shared space, and trained with a symmetric CLIP-style contrastive loss on image-fMRI pairs (150 epochs, batch 1000, AdamW, lr 7.5e-3 cosine; no text and no LLM in training; about 45 min per subject).

At inference, the projected local tokens give a neural-by-visual similarity matrix A; the top q% of entries are kept and any visual token with a kept entry is selected. The full image is encoded unchanged, and an attention mask restricts LLaVA to the selected visual tokens; it is prompted with 'Please describe the image as simply as possible.' (max 32 new tokens). For Table 2, each MindVLM-LLaVA caption and each MS-COCO reference caption is scored against the NSD stimulus crop with CLIPScore and with SigLIP; MindVLM's score per image is averaged over subj01, 02, 05 and 07, and a paired bootstrap (10,000 resamples) over the 1,000 shared test images gives the CI.

### Claim
On the 1,000 shared NSD test images, MindVLM-LLaVA captions (averaged over 4 subjects) align with the cropped stimulus better than the MS-COCO reference captions under two independent reference-free scorers: CLIPScore 66.85 vs. 65.26 (Δ +1.59, 95% CI [1.23, 1.95]) and SigLIP 29.61 vs. 28.83 (Δ +0.78, 95% CI [0.44, 1.13]).

### Claim Source
Table 2, page 7

### Metric
Reference-free image-text alignment between caption and the NSD stimulus (CLIPScore and SigLIP score), higher is better; Δ is the mean paired difference with a 95% CI from a paired bootstrap over test images (10,000 resamples); single training seed (2025)

### Comparison
MindVLM-LLaVA captions (fMRI-selected visual tokens) vs. human MS-COCO captions, both scored against the same NSD stimulus crops

### Falsification Criterion
After retraining the per-subject encoders and regenerating captions, the paired CLIPScore or SigLIP difference (MindVLM minus COCO) has a 95% bootstrap CI that includes 0 or is negative.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=555x144 at 0x1CBE009BF50>

### Image Kind
table

### Caption
Table 2: Reference-free Validation.

### Arxiv Url
https://arxiv.org/abs/2610.12673

### Openreview Url
https://openreview.net/forum?id=D1By8Wvrqy

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.12673

###  Split
train

---

## Paper 870
### Arxiv Id
2610.13177

### Title
CompactSplat: Spatially Adaptive Gaussian Distribution for Feedforward Scene Reconstruction

### Authors
['Bing He', 'Jingnan Gao', 'Yunuo Chen', 'Zhengxue Cheng', 'Rong Xie', 'Li Song', 'Wenjun Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Feed-forward 3D Gaussian Splatting models (pixelSplat, MVSplat, DepthSplat, SurfSplat, ...) predict a 3D scene from two posed input images in a single forward pass, with no per-scene optimization. Almost all of them predict one or more Gaussians for every input pixel, which wastes primitives on flat, textureless regions and gives large, redundant representations. The question is whether allocating Gaussians according to image content can cut the primitive count substantially without losing novel-view rendering quality.

### Method
CompactSplat reuses the DepthSplat/SurfSplat encoder: a multi-view Swin transformer with plane-sweep cost volumes, a Depth Anything V2 monocular branch (ViT-S/B/L for Ours-S/B/L), a 2D U-Net, cascade depth refinement, and a DPT head that predicts a full-resolution Gaussian attribute map A_base. SurfSplat's surface continuity prior and forced alpha blending are also kept. A Texture-Aware Partitioner (TAP) splits each input image into a quadtree, starting from 16×16 blocks: a block is split into four while its maximum per-channel intensity range exceeds a threshold τ, stopping at 1×1. A Hierarchical Pyramid Sampler (HPS) builds an average-pooled pyramid of A_base and, for each quadtree leaf, grid-samples attributes from the pyramid level that matches the leaf's depth. The decoded scale multiplier is multiplied by the block size (s_k = Δs_k ⊙ b_k), so one Gaussian covers each leaf.

Training uses MSE + 0.05·LPIPS on rendered target views. Stage 1 fixes τ = 0 (dense, one Gaussian per pixel); stage 2 samples τ ~ U(0, 0.02) at each iteration, so a single checkpoint works at any τ. Ours-S trains for 300K iterations at batch size 16, Ours-B/L for 600K iterations at batch size 8, on A100s. Evaluation follows the standard two-view RE10K protocol at 256×256 (PSNR/SSIM/LPIPS), plus the HRRC protocol (rendering at 2× and 4× resolution, i.e. 512 and 1024) from SurfSplat. Compactness is reported as Gaussians per pixel (GPP) and total Gaussian count.

### Claim
On RealEstate10K (two 256×256 input views), CompactSplat-L uses 72.6k Gaussians (0.554 per pixel) versus 131.1k (1.0 per pixel) for SurfSplat and still matches it at standard resolution (PSNR 27.567 vs. 27.537, SSIM 0.892 vs. 0.892, LPIPS 0.117 vs. 0.112) while beating it under 4× high-resolution rendering (1024×1024 PSNR 25.252 vs. 24.897, LPIPS 0.276 vs. 0.320).

### Claim Source
Table 1, page 8

### Metric
PSNR (higher is better), SSIM (higher is better), LPIPS (lower is better) on RE10K test novel views at 256×256 and HRRC at 512×512 and 1024×1024; Gaussians per pixel (GPP) and total Gaussian count (lower is better). Single numbers, no error bars or seed counts reported.

### Comparison
CompactSplat-S/B/L (same checkpoint family, inference threshold giving 0.554 GPP) vs. one-Gaussian-per-pixel baselines MVSplat, TranSplat, DepthSplat, SurfSplat, YonoSplat and multi-Gaussian-per-pixel pixelSplat (3 GPP) and HiSplat (1.75 GPP), all listed in the same table on the RE10K test set (the paper does not say whether baseline numbers were re-run or taken from prior work).

### Falsification Criterion
A retrained CompactSplat at about 0.55 GPP on RE10K comes in clearly below SurfSplat at 256×256 (e.g. PSNR more than ~0.3 dB lower), or does not beat SurfSplat's 1024×1024 HRRC PSNR; or the reported GPP turns out to need far more Gaussians to reach the stated quality.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x472 at 0x1CBE00D8110>

### Image Kind
table

### Caption
Table 1: Novel view synthesis performance on the RealEstate10k dataset. *Note: Due to architectural constraints, YonoSplat is evaluated at 224 × 224 resolution, which may yield marginally inflated metrics compared to the standard 256 × 256 resolution used by other baselines.

### Arxiv Url
https://arxiv.org/abs/2610.13177

### Openreview Url
https://openreview.net/forum?id=3sn6PeO6Ch

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.13177

###  Split
train

---
