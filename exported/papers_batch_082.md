# NeurIPS 2026 Papers — Batch 82

## Paper 811
### Arxiv Id
2609.38287

### Title
Social Choice Foundations for Simulation-Augmented Generation

### Authors
['Sonja Kraiczy', 'Smitha Milli', 'Ratip Emin Berker', 'Avinandan Bose', 'Brandon Amos', 'Jamelle Watson-Daniels', 'Maximilian Nickel', 'Edith Elkind', 'Ariel Procaccia']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Simulation-augmented generation (SAGE) answers contentious user queries by consulting LLM simulations of individuals from a target population and synthesizing their views. Querying every simulation at inference time is too slow and costly, so a router must pick a small set of k simulations to query. The open question is how to pick them so that their responses still proportionally represent the whole population of simulations, in the sense that any large enough group with cohesive views gets a fair share of the k slots.

### Method
Representation is measured with metric proportional justified representation plus (mPJR+): a slate X of k points satisfies it if, for every l in [k], every unselected candidate c and every group S of at least l*n/k voters, at least l slate members are within distance max_{i in S} d(v_i, c) of some member of S. The proposed router, Predictive Route-then-Simulate, runs the Spatial Expanding Approval Rule (SEAR: grow balls around all candidates at a common rate; when the voters inside a candidate's ball have total remaining budget >= n/k, select it and deduct n/k from those voters' budgets) on predicted viewpoint embeddings theta_i(p), which serve as both voters and candidates. It then queries only the k selected simulations.

In the experiments, psi is the preference embedding model embeddings-for-preferences-st5-xl (Blair et al. 2026). The proxy theta is a LoRA fine-tune (r=8, alpha=16, q/v modules, lr 1e-5, 1 epoch, loss = MSE + 1 - Pearson over pairwise distances) of a copy of psi that maps 'User: {user context}\nQuestion: {prompt}' to the embedding of that user's simulated response. Ground truth for evaluation is c_i(p) = psi(A_i(p)), the embeddings of all n simulated responses, used as both voters and candidates when checking mPJR+ (He et al. 2026 FPT verifier). On Remesh, the simulators are Llama-3.1-8B-Instruct role-play prompts for n = 310 participants (demographics, past answers and agree/disagree votes as context), and the evaluation uses 1,000 Claude-generated prompts on 10 related topics. Baselines: k-means on the same theta embeddings (taking the simulation nearest each center) and uniform random selection. The oracle (SEAR on the true c_i) satisfies mPJR+ by construction.

### Claim
On Remesh (n = 310 simulated participants), routing with SEAR on predicted viewpoint embeddings satisfies mPJR+ on a larger share of test prompts than both k-means on the same embeddings and random selection at every k from 3 to 10. For k = 6-10 it leads the best baseline (random) by about 16-22 points: roughly 65 vs. 47% at k = 6, 58 vs. 36% at k = 8 and 47 vs. 28% at k = 10. k-means reaches only 11-25% at these k.

### Claim Source
Figure 3 (left panel, Remesh), page 12

### Metric
Percentage of test prompts whose k selected simulations satisfy mPJR+ with respect to the true response embeddings of all n simulations (higher is better). The figure has error bars of about ±4 points, but the paper does not say what they are. There is one proxy-training seed (seed 42).

### Comparison
Predictive Route-then-Simulate with SEAR (ours) vs. the same pipeline with k-means in place of SEAR vs. random selection of k simulations. All routed methods use the same proxy embeddings. The oracle Simulate-then-Route SEAR (100% by construction) serves as an upper bound.

### Falsification Criterion
On Remesh test prompts with a re-trained proxy, SEAR's mPJR+ satisfaction rate is not higher than both random and k-means by more than about 5 points at each k in 6-10. Alternatively, random or k-means matches or beats SEAR at any k in 3-10.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1277x650 at 0x1CBE0057F50>

### Image Kind
figure

### Caption
Figure 3: mPJR+ Satisfaction Rate by Simulation Selection Method. Left: Remesh; right: Reddit AITA. Solid: Route-then-Simulate with SEAR (ours), k-means, random; dashed: Simulate-then-Route SEAR (oracle).

### Arxiv Url
https://arxiv.org/abs/2609.38287

### Openreview Url
https://openreview.net/forum?id=xjWS1jZydQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.38287

###  Split
train

---

## Paper 812
### Arxiv Id
2609.38347

### Title
TrackFish3D: Self-Supervised 3D Tracking of Schooling Fish from Multi-view Videos

### Authors
['Patt Phurtivilai', 'Zhiyang (Frank) Dou', 'Yifan Wu', 'Kinfung Chu', 'Yuan Liu', 'Lei Yang', 'Wenping Wang', 'Taku Komura']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Studying collective fish behaviour needs dense, identity-consistent 3D trajectories for every fish in a school. Multi-camera 3D tracking has to solve two coupled problems: matching 2D detections of the same fish across synchronized cameras (spatial association) and linking the resulting 3D points over time (temporal association). Schooling fish look almost identical and occlude each other often, so appearance-based re-identification works poorly, and identity labels, temporal annotations and 3D ground truth are rarely available for training.

### Method
TrackFish3D takes per-camera, per-frame 2D detections (from SAM 3 or YOLO26+SAM2) plus calibrated cameras. Each detection is turned into a 9-D geometry-only feature (normalised centroid, box size, camera index, detector score, back-projected world-ray direction), encoded by a small MLP, and processed jointly with all other detections in the frame by a 4-layer transformer with 2D RoPE. A pairwise head predicts whether two detections from different cameras are the same fish. Training labels come from geometry alone: a cross-camera pair is a pseudo-positive if its triangulated point reprojects inside both bounding boxes, weighted by reprojection error (confidence-weighted BCE). After a 100-epoch warm-up on this loss, an InfoNCE contrastive loss (same multi-view group = positive) and a temporal loss (an MLP predictor maps a group embedding at frame t to its matched group at t+1, weighted MSE) are added; training runs 400 epochs total, about 655K parameters, no identity labels or 3D ground truth.

At inference, cross-view pairs are scored by A = 0.6*P + 0.4*(cos(h_i, h_j)+1)/2 (cosine of transformer embeddings rescaled to [0,1]), matched with Hungarian per camera pair, merged, triangulated by DLT and validated by reprojection; groups are linked over time with a cost combining 3D distance and embedding similarity, with predictor-based embedding roll-forward for gaps and post-hoc fragment merging. All 13 baselines, including SAM3 + Hungarian + 3D constant-velocity Kalman linking (3D-SORT), use the same detections, calibration and post-processing (gap interpolation, ghost-track removal), and learned baselines are fine-tuned on the same training split. SynFish is an Unreal Engine 5 synthetic dataset with 3 cameras; training uses 8 scenes and testing 6 held-out scenes (4, 5, 8, 16, 16, 16 fish; one test rig unseen in training).

### Claim
On the 6 held-out SynFish test scenes, TrackFish3D with SAM 3 detections reaches 95.8% 3D MOTA (IDSw 0.0, MT 95.8%), versus 87.7% (IDSw 4.0, MT 77.1%) for the strongest baseline, SAM3 + Hungarian + 3D-SORT Kalman linking, using the same detections and post-processing.

### Claim Source
Table 2, page 8 (per-scene breakdown in Table 12, page 23)

### Metric
3D MOTA (higher is better), averaged over 6 test scenes, with predictions matched to ground truth under a fixed 3D distance threshold per frame. Single run; no error bars, seeds or confidence intervals reported.

### Comparison
TrackFish3D (SAM3) vs. SAM3 + 3D-SORT (strongest baseline), SAM3 + Hungarian/Greedy, MCTR, ReST, ASNet, Self-MVA, SambaMOTR, MOTIP; all on identical SAM 3 detections and calibration

### Falsification Criterion
Retraining TrackFish3D on the 8 SynFish training scenes (or several seeds of it) and evaluating on the 6 test scenes gives average MOTA within about 2 points of the 3D-SORT baseline (87.7%), or below it; or the 16-fish scenes (test4-test6) no longer show a clear advantage over 3D-SORT.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=638x469 at 0x1CBE0098140>

### Image Kind
table

### Caption
Tab. 2: 3D tracking results on the SynFish test set, averaged over 6 held-out scenes (4–16 fish). Best result in each column among methods with MOTA>0 is bolded; per-scene breakdown is in Appendix Table 12.

### Arxiv Url
https://arxiv.org/abs/2609.38347

### Openreview Url
https://openreview.net/forum?id=QoMSgn3Pyt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.38347

###  Split
train

---

## Paper 813
### Arxiv Id
2609.38455

### Title
AdaM-Rec: Adaptive Modality Routing for Multimodal Recommendation

### Authors
['Honghao Fu', 'Jiacheng Chen', 'Manxi Lin', 'Junjun Zheng', 'Xiangheng Kong', 'Yiwei Wang', 'Xin Yu', 'Miao Xu', 'Yuning Jiang', 'Yujun Cai']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multimodal recommenders usually fuse text and image signals in a fixed way, assuming the relative value of each modality is the same for every request. In practice it varies: an appearance-driven query ('sneakers with a thick wavy sole') benefits from visual evidence, while a specification-driven one ('70W MacBook USB-C charger') can be hurt by visually similar but functionally wrong items. The paper studies query-based personalized recommendation, where a user issues a natural-language query and the system must recall and rank items from the full catalogue using both the query and the user's history.

### Method
Offline, an MLLM (Qwen3-VL-8B-Instruct) turns every item into a structured text profile, while the item's raw text description is embedded with a text encoder (Qwen3-Emb.-0.6B) and its main image plus raw text with a multimodal encoder (Qwen3-VL-Emb.-2B). For each user, the profiles of the items in their history are summarized by the LLM policy (Qwen3-8B) into a preference profile. At query time, recall takes the top α·K items by text-embedding similarity and the top β·K items by multimodal-embedding similarity (α + β = 1, K ≤ 1000), adds positive items of the 5 most preference-similar users, and ranks candidates by the LLM's expected 1–5 relevance score given query, user preferences and item profile.

The routing parameters (α, β, K) are chosen per user and query: the LLM initializes them from similar users' routing parameters, rewrites the actual query into pseudo-queries of the same granularity that point to the user's own relevant positively interacted items, runs both recall branches on each pseudo-query, observes the rank of the known target in each branch, and iteratively updates (α, β, K) with a memory of past steps. The ablation 'w/o Adaptive Modality Routing' replaces this with the best static setting found by grid search in Figure 3 (α = β = 0.5, K = 800) while keeping the rest of the pipeline.

### Claim
On TAIRA's Amazon Beauty query-based recommendation set (374 user-query pairs, full-corpus ranking), the full AdaM-Rec with adaptive modality routing reaches candidate Recall 0.4278 and HR@40 0.2193 / NDCG@40 0.1077, versus 0.3743 and 0.1898 / 0.0866 when routing is replaced by the best static split (α = β = 0.5, K = 800).

### Claim Source
Table 3, page 8 (the static grid it compares against is Figure 3, page 9)

### Metric
Recall = hit rate of the ground-truth item in the routed candidate set; HR@K and NDCG@K of the final ranked list over the full corpus; higher is better; values are medians over five trials, no ± reported

### Comparison
Full AdaM-Rec (adaptive per-query α, β, K) vs. the same pipeline with fixed α = β = 0.5, K = 800 ('w/o Adaptive Modality Routing'); same LLM policy, encoders, collaborative augmentation and scoring

### Falsification Criterion
Re-running both variants on the Amazon Beauty query set, adaptive routing does not improve candidate Recall over the best static (α, β, K) by more than ~0.02 (about the binomial SE for 374 queries), or the HR@40 gain is under ~0.01, or another static setting from the grid matches the adaptive result.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x558 at 0x1CBE00982C0>

### Image Kind
table

### Caption
Table 3: Ablation studies on agent policy and core components. The metric "Recall" denotes the HR of candidates recalled with routed parameters. "@K" denotes the HR and NDCG scores computed over top-K ranked items. Bold highlights the default config and the strongest policy variant.

### Arxiv Url
https://arxiv.org/abs/2609.38455

### Openreview Url
https://openreview.net/forum?id=zXa9cVWJdT

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.38455

###  Split
train

---

## Paper 814
### Arxiv Id
2609.38683

### Title
Unveiling the Value of Motion for Cinematic Camera Trajectories

### Authors
['Ziqi Zhou', 'Yujian Yuan', 'Laura Sevilla-Lara']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Text-conditioned camera trajectory generators (CCD, E.T., GenDoP) and their evaluators (CLaTr) represent a camera path as a sequence of absolute per-frame poses. Human descriptions of camera motion ('dolly in, then pan right') describe how the camera moves rather than where it is, so the paper argues that pose-centric inputs make text-trajectory alignment harder than necessary, and that this matters both for retrieval-style evaluation and for generation.

### Method
POSE9D represents each frame as the 6D continuous rotation of R_t concatenated with translation t_t (9 dims). DIRSPEED computes frame-to-frame velocities, Δt_t = t_t − t_{t−1} and ω_t = log_SO(3)(R_{t−1}^T R_t) (zero at t=1), and splits each into a unit direction and a log-speed: d = v/(||v||+ε), s = log(||v||+ε), giving an 8D per-frame vector [d_tr, d_rot, s_tr, s_rot].

Alignment is measured with a purely contrastive evaluator: a frozen CLIP ViT-L/14 text encoder (pooled EOS, trainable linear 768→256 head) and a 4-layer Transformer trajectory encoder (d_model 256, CLS pooling, ~3.6M params), trained only with symmetric InfoNCE (τ = 0.1, false-negative masking of captions with text-text cosine > 0.99), AdamW lr 2e-4 cosine, batch 64, up to 150 epochs with early stopping. Training pairs are CineScript trajectories (extracted with VIPE from ~28K movie clips) and motion captions generated with the E.T. motion-tagging + Mistral-7B pipeline. Retrieval is trajectory-to-text on the validation set (2,578 clips per Table 12). The same evaluator is trained once with DIRSPEED inputs and once with POSE9D inputs.

### Claim
With an identical purely contrastive text–trajectory evaluator (3.6M params) trained on CineScript motion captions, DirSpeed inputs give higher trajectory-to-text retrieval than Pose9D inputs: R@1 25.2 vs. 17.8, R@10 49.0 vs. 31.4, MedR 11 vs. 51, AlignScore 66.3 vs. 46.6; the gap also holds inside the CLaTr evaluator (R@1 19.7 vs. 6.9).

### Claim Source
Table 1, page 6 (supported by Tables 13, 16, 17, 18 in Appendix H, pages 21-22)

### Metric
Trajectory-to-text retrieval on the CineScript validation set: R@1/5/10 (higher better), median rank (lower better), AlignScore = 100 × mean clipped cosine of matched pairs (higher better). Single runs; no seeds, std or confidence intervals reported.

### Comparison
DIRSPEED vs. POSE9D trajectory representation, with evaluator architecture, data split and training protocol held fixed (both for the authors' contrastive evaluator and for CLaTr)

### Falsification Criterion
Training the same contrastive evaluator on the same caption-trajectory pairs, DIRSPEED does not beat POSE9D on R@1 and MedR by a margin larger than the seed-to-seed spread (e.g., R@1 gap well below ~7 points or within seed variance).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x266 at 0x1CBE00983E0>

### Image Kind
table

### Caption
Table 1: Alignment evaluator validation on motion captions. We compare CLaTr and our purely contrastive protocol under both trajectory representations.

### Arxiv Url
https://arxiv.org/abs/2609.38683

### Openreview Url
https://openreview.net/forum?id=G6OlxDRMK9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.38683

###  Split
train

---

## Paper 815
### Arxiv Id
2609.38864

### Title
AdaOcc: Adaptive 3D Occupancy Prediction for Embodied Tasks

### Authors
['Jinglong Wang', 'Yunjie Wang', 'Zhiyang Zhang', 'Jiawei He', 'Ye Yuan', 'Bo Qiu', 'Jing Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
3D semantic occupancy prediction labels every voxel in a local 3D volume around an agent as empty or as one of several semantic classes, giving robots a dense map for navigation and manipulation. Most existing methods use dense voxels or Gaussian primitives, assume a fixed sensor setup, and run with a fixed compute budget. The indoor benchmark Occ-ScanNet (built from ScanNet RGB-D scans) asks a model to predict a 60x60x36 grid at 0.08 m voxels from RGB images. The recent Gaussian-based method SplatSSC is the strongest prior method that uses the same depth prior from RGB (Depth Anything v2).

### Method
AdaOcc is a point-based occupancy predictor. A dual-branch encoder extracts multi-scale image features (default C-RADIOv3-B; the AdaOcc† variant uses SplatSSC's EfficientNet encoder) and geometric features: depth maps estimated from the RGB input by Depth Anything v2 are lifted to a 3D point cloud, voxelized, encoded with a sparse 3D CNN and compressed into three orthogonal feature planes (xy, xz, yz). Query points are initialized by sampling locations from this point cloud. A 6-layer decoder, following OPUS, refines each query by sampling image and plane features around its reference point and predicts a growing number of semantic points per query (1, 2, 4, 8, 16, 32 across layers). The predicted points are voxelized for evaluation.

Training uses focal loss on semantic logits, density-aware Chamfer distance to ground-truth occupied voxel centers, and a new containment loss (C.P.O.) that penalizes predicted points that land in supervised empty space by their Smooth-L1 distance (plus a margin m = 0.04) to the nearest occupied voxel box. Progressive query learning raises the active query count by 100 every 40 epochs up to 500, over 200 epochs. For Table 4, AdaOcc† (EfficientNet encoder) is evaluated at 500 queries and SplatSSC is trained with 1131 anchors, both on Occ-ScanNet-mini, with latency and memory measured on one NVIDIA H20 GPU.

### Claim
On Occ-ScanNet-mini with the same EfficientNet image encoder, AdaOcc† with 500 queries reaches 57.97 mIoU and 65.16 IoU at 64.4 ms per sample, versus 48.46 mIoU and 60.86 IoU at 85.1 ms for the best SplatSSC setting (1131 anchors).

### Claim Source
Table 4, page 9

### Metric
mIoU over 11 occupied semantic classes and occupied (binary) IoU, higher is better; latency (ms) and memory (MiB) on one H20 GPU, lower is better. Table 4 has no error bars. Table 13 (p. 22) gives 5-seed std for the default RADIO-encoder AdaOcc on the same split: 0.20 mIoU, 0.10 IoU (mean 58.46 / 65.41). No seed spread is reported for AdaOcc† or SplatSSC.

### Comparison
AdaOcc† (EfficientNet encoder, 500 queries) vs. SplatSSC (EfficientNet encoder, 1131 anchors, the best of 600/1131/1911/2596 anchors), same dataset split and same GPU

### Falsification Criterion
Retrained under matched conditions, AdaOcc† at 500 queries does not exceed SplatSSC's best anchor setting by at least ~5 mIoU on Occ-ScanNet-mini, or it does not beat SplatSSC on IoU, or it is not faster per sample on the same GPU.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x408 at 0x1CBE0098530>

### Image Kind
table

### Caption
Table 4: Efficiency and adaptability analysis on the Occ-ScanNet-mini dataset using a single NVIDIA H20 GPU. All results use the same EfficientNet image encoder as SplatSSC for a controlled comparison. (a) Query-number ablation for AdaOcc†. (b) Anchor-number ablation for SplatSSC. (c) Decoder-layer output ablation for AdaOcc†. Within each panel only the listed factor is varied while all other settings are fixed.

### Arxiv Url
https://arxiv.org/abs/2609.38864

### Openreview Url
https://openreview.net/forum?id=QlTrxoZXUR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.38864

###  Split
train

---

## Paper 816
### Arxiv Id
2609.38908

### Title
CellMSA: Context Modeling for Single-Cell Representation Learning

### Authors
['Suyuan Zhao', 'Minghao Liu', 'Yizhen Luo', 'Zaiqing Nie']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Single-cell RNA-seq profiles are high-dimensional, sparse and affected by batch effects, which makes learning good cell representations hard. Most single-cell foundation models (scGPT, Geneformer, etc.) encode each cell on its own, and the few that use multi-cell context (CellPLM, STATE, Stack) compress each cell and use only cells from the same batch. The paper asks whether giving the model a richer context of related cells, analogous to the multiple sequence alignment used in protein structure models, gives better cell embeddings for downstream tasks such as cell type and disease-state classification.

### Method
For each target cell, CellMSA builds an MSA-like context of 40 retrieved cells: 16 of the same type and batch, 16 of the same type from other batches, and 8 from biologically similar cell types (from a hierarchical clustering of cell-type mean profiles). Each cell is a scGPT-style sequence of gene tokens with binned expression values; context rows get a relation-type embedding. A low-dimensional CellMSA-Module (AlphaFold-style outer-product mean and pair-weighted averaging) summarizes the context into a gene-pair representation, which a GenePairformer injects as an attention bias while encoding the target cell; the <cls> output is the cell embedding. The model is pretrained for one epoch on ~109M CELLxGENE human cell observations with masked gene expression modeling (the same gene positions are masked in the target and context rows), expression-profile reconstruction from the cell embedding, and a cell-level InfoNCE contrastive loss (positive from the same cell type, negatives from the same batch).

For classification, cell embeddings are extracted from the pretrained model and a three-layer MLP head is trained on top (the paper describes no CellMSA fine-tuning; all foundation-model baselines are explicitly run zero-shot with official checkpoints and default settings). Ground-truth labels of validation and test cells are not used to build their context: HVGs + PCA + KNN in PCA space determine the cell type used to select their context cells. Data are split by donor 7:1:2 and the experiment is repeated five times. Tasks: cell type annotation on Tabula Sapiens-Blood (cell types with at least 1% of cells) and 3-way proximal tubule state classification (aPT, dPT, dPT/DTL) on the Kidney Atlas (healthy, AKI and CKD donors).

### Claim
With frozen embeddings and the same MLP head over 5 donor-split runs, CellMSA reaches higher accuracy than the strongest baseline on Tabula Sapiens-Blood cell type annotation (0.962 ± 0.002 vs. CellPLM 0.931 ± 0.003) and on Kidney Atlas PT cell state classification (0.958 ± 0.004 vs. Stack 0.936 ± 0.008; macro-F1 0.931 ± 0.006 vs. best 0.912 ± 0.009).

### Claim Source
Table 2, page 8

### Metric
Classification accuracy (and macro-F1) on the held-out donor test split, higher is better; ± is std over five random donor splits/runs

### Comparison
CellMSA embeddings vs. scVI, scGPT, Geneformer, STATE-SE, Stack and CellPLM embeddings, each with the same three-layer MLP head and splits

### Falsification Criterion
CellMSA's mean accuracy does not exceed the best baseline by more than the run-to-run std on either task (e.g. Blood accuracy at or below ~0.935, or PT accuracy at or below ~0.944 when CellPLM/Stack are rerun under the same protocol).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x361 at 0x1CBE0098590>

### Image Kind
table

### Caption
Table 2: Results of cell type and cell state classification. Entries with ± report mean and standard deviation over five runs.

### Arxiv Url
https://arxiv.org/abs/2609.38908

### Openreview Url
https://openreview.net/forum?id=aqtv1iusCF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.38908

###  Split
train

---

## Paper 817
### Arxiv Id
2609.38968

### Title
Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion

### Authors
['Zeyu Wang', 'Mingyu Ge', 'Haiyu Song', 'Haoran Duan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multi-modal image fusion (MMIF) merges two registered images of the same scene, such as infrared + visible or MRI + PET, into a single image. No ground-truth fused image exists, so nearly all learned fusion networks are trained with losses that pull the output toward the source images themselves (intensity and gradient L1 to the max of the two sources, SSIM, etc.). The paper argues that treating both sources as simultaneous targets forces a pixel-level compromise or a bias toward one modality. It proposes supervising fusion in a learned feature space built from frozen pretrained models instead.

### Method
A learnable feature adapter (LFA) takes frozen DINO (layers 4 and 8) and CLIP (layer 6) features of each source image, projects them to a 16x16 token grid with 256 channels, and aligns them with an MLP. A pair encoder then produces pair-conditioned representations z_A and z_B plus three per-token relation parameters: sharedness m, dominance d and coordination radius r. The fused image is encoded with the same adapter as the self-pair (F, F) to give z_F. A frozen token-wise MLP G_shr, pretrained CDDFuse-style, splits each representation into a shared part c and an offset u = z - c. The relation-constrained supervision (RCS) is L_rel = L_shr + L_cmp + L_crd. L_shr is the cosine distance of c_F to c_A and to c_B. L_cmp = (1-m)·cosdist(u_F, d·u_A + (1-d)·u_B). L_crd is a hinge max(0, ||u_F|| - r).

Training: the fusion network (two-branch encoder-decoder; CNN, Mamba or Transformer blocks) is warmed up for 20 epochs with the conventional loss ||F - max(A,B)||_1 + 2·||∇F - max(∇A,∇B)||_1. The adapter is pretrained for 50 epochs with a self-supervised margin ranking loss (matched source pairs and matched source-fused triples must score higher than pairs with one source swapped for an unpaired image). Training then alternates for 5 rounds: 30 adapter epochs with the fusion net frozen, then 20 fusion epochs with the adapter frozen, using only L_rel. Settings are AdamW, lr 3e-4 halved every 10 epochs, batch 4. IVF trains on 1,000 MSRS pairs and tests on 50 RoadScene pairs. MIF uses 200 Harvard Medical pairs. The 'w/o RCS' ablation replaces RCS with conventional source-preservation supervision on the same backbone.

### Claim
With the same Transformer fusion backbone, replacing conventional source-preservation supervision with relation-constrained supervision improves all 7 fusion metrics on both RoadScene IVF and MRI-PET MIF, e.g. RoadScene MI 2.803 -> 3.179, Q_AB/F 0.497 -> 0.564, Q_M 0.581 -> 0.643; MRI-PET AG 8.604 -> 9.690, Q_AB/F 0.541 -> 0.627, Q_P 0.405 -> 0.481.

### Claim Source
Table 3 (row (a)(4) 'w/o RCS' vs. 'Full Model (Transformer)'), page 9; same rows repeated in Table 7, page 23

### Metric
No-reference fusion metrics AG, EN, SD, MI, Q_AB/F, Q_M, Q_P (all higher is better), averaged over test pairs; single run, no error bars reported

### Comparison
Full model (Transformer backbone, relation-constrained supervision) vs. the same backbone with RCS replaced by conventional source-preservation supervision ('w/o RCS')

### Falsification Criterion
Retraining the Transformer backbone with conventional source-preservation loss and with RCS under the same schedule gives RCS no improvement in MI and Q_AB/F on RoadScene or MRI-PET, or an improvement smaller than the run-to-run spread across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x416 at 0x1CBE0098740>

### Image Kind
table

### Caption
Table 3: Ablation study of the proposed method on the IVF RoadScene and MIF MRI-PET datasets. The best results are highlighted in bold. More ablation variants are provided in the appendix.

### Arxiv Url
https://arxiv.org/abs/2609.38968

### Openreview Url
https://openreview.net/forum?id=fOruP1Bc1v

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.38968

###  Split
train

---

## Paper 818
### Arxiv Id
2609.38979

### Title
Mitigating Object Hallucination in Large Vision-Language Models via False Discovery Controlled Visual Data Splitting

### Authors
['Chang Liu', 'Yu Tian', 'Rui Xie']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Large vision-language models (LVLMs) often hallucinate objects: they say an object is in an image when it is not, usually because the language prior wins over weak visual evidence. Training-free decoding methods such as VCD, MARINE and AGLA reduce this by contrasting logits from original and altered visual inputs. However, they judge each object query on its own and give no explicit control over how many hallucinated objects are kept per image. This paper treats the problem as multiple hypothesis testing and aims to control the false discovery rate (FDR) of hallucinated objects within each image while keeping power, the fraction of truly present objects that are retained.

### Method
CORAL is training-free. For each image, the patch-level visual embeddings v from the vision encoder are perturbed with a single shared Gaussian noise draw Z with opposite signs: v+ = v + τZ and v- = v - τZ, where τ is calibrated once per backbone by a coarse sweep (τ ∈ {0.01, 0.05, 0.10, 0.20, 1.00}) on a small subset disjoint from the evaluation images at q = 0.1 and then kept fixed; the paper does not report the selected τ values (Appendix C.2, Figs. 10-11). For each generated token, the model computes logit differences Δ+ = logit(y|v) - logit(y|v+) and Δ- = logit(y|v) - logit(y|v-) under the same prompt and decoding history. It then forms the Gaussian-mirror statistic Δ = |Δ+ + Δ-| - |Δ+ - Δ-|. For an object that spans several tokens, the object-level statistic is the minimum Δ over its tokens.

FDR at threshold s is estimated as #{Δ ≤ -s} / max(#{Δ ≥ s}, 1). The threshold T_q is the smallest s whose estimated FDR is at most q = 0.1. Objects with Δ ≥ T_q are kept and the rest are suppressed. On POPE (MSCOCO, 500 images, 6 yes/no questions per image, random/popular/adversarial negative sampling), the paper reports per-image FDR and power, averaged over images. The comparison covers Regular decoding, VCD, MARINE and AGLA, with each baseline run at its published default hyperparameters, on LLaVA-OneVision-7B, Qwen2.5-VL-7B and InternVL3-8B.

### Claim
On POPE-MSCOCO adversarial at target q = 0.1, CORAL achieves higher overall power than the strongest baseline (AGLA) on all three backbones: LLaVA-OneVision-7B 88.33 ± 1.45 vs. 75.77 ± 1.28, Qwen2.5-VL-7B 83.63 ± 1.55 vs. 73.99 ± 1.11, InternVL3-8B 87.59 ± 1.33 vs. 81.36 ± 1.78, with comparable or lower FDR (0.069-0.084 vs. 0.078-0.090).

### Claim Source
Table 1, page 7

### Metric
Overall power (%), the mean over images of per-image power (higher is better), with overall FDR as a secondary check (lower is better). ± is the std over 3000 evaluation resamplings in which model outputs are held fixed (Appendix B.7), not over independent seeds or runs.

### Comparison
CORAL vs. Regular decoding, VCD, MARINE and AGLA (baselines run at their papers' default hyperparameters) on three LVLMs, POPE-MSCOCO adversarial split

### Falsification Criterion
On POPE-MSCOCO adversarial, CORAL's overall power does not exceed AGLA's by more than a few points (for example, less than about 3 points, roughly two reported std) on at least two of the three backbones, or CORAL's overall FDR is clearly higher than AGLA's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x608 at 0x1CBE00988C0>

### Image Kind
table

### Caption
Table 1: Evaluation of overall FDR control and overall power across multiple LVLM architectures on MSCOCO (3000 runs). Overall FDR and power denote averages of per-image FDR and power. Bold indicates the best result and underline indicates the second-best result.

### Arxiv Url
https://arxiv.org/abs/2609.38979

### Openreview Url
https://openreview.net/forum?id=ek5KY0D3CL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.38979

###  Split
train

---

## Paper 819
### Arxiv Id
2609.39101

### Title
Beyond Prediction: Steering VLM Agents with Retrospective World Modeling

### Authors
['Yongjiang Liu', 'Jie ZHANG', 'Haoyue Zhang', 'Jingcai Guo', 'Deze Zeng', 'Song Guo']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
VLM agents trained with RL for multi-turn tasks (grid puzzles, embodied navigation, manipulation) increasingly reason with an internal 'world model': they describe the current state and predict the next state before acting (e.g., VAGEN). This prediction is open-loop: nothing checks whether the executed action actually explains the observed state change, and the agent still learns only from sparse end-of-episode rewards. The paper asks whether adding a backward check, inferring which action caused an observed transition, gives a useful dense training signal.

### Method
Retrospective World Modeling (RWM) extends VAGEN's reasoning trace (<Obs> state, <Rea> candidate action, <Pred> predicted next state, <Ans> action) with a <Retro> step. After a transition (s_t, s_{t+1}) is observed, the same policy VLM, given a history-agnostic prompt containing only the two textual belief states and the candidate action set, scores every action from the logits of the action tokens. The Self-Consistency Reward is the normalized margin between the executed action's score and the best other action's score, r^i_t = (v^{a_t} - max_{a != a_t} v^a) / (S_max - S_min). It is assigned back to turn t and added to the extrinsic reward with weight alpha (r_t = r^e_t + alpha * r^i_t).

The policy (Qwen2.5-VL-3B) is trained with PPO and a value head. In the 'Base' configuration both VAGEN-Base and RWM-Base use standard token-level GAE with sparse task and format rewards; RWM-Base additionally receives the self-consistency reward. ('Full' adds Bi-Level GAE and a GPT-4.1-nano LLM-as-judge reward to both.) Training: batch 128, actor lr 1e-6, critic lr 1e-5, max 4 turns per episode. Evaluation: success rate at temperature 1.0, averaged over 3 evaluation runs on 128 generated test cases per environment. FrozenLake is 4x4 and non-slippery; Sokoban Standard is 6x6.

### Claim
With a Qwen2.5-VL-3B backbone and identical sparse-reward PPO (token-level GAE), adding the retrospective self-consistency reward (RWM-Base) raises test success rate over the prospective-only VAGEN-Base from 0.43 to 0.75 on FrozenLake (4x4) and from 0.41 to 0.58 on Sokoban (6x6 standard).

### Claim Source
Table 1, page 7

### Metric
task success rate (higher is better), mean over 3 evaluation runs on 128 test cases; no ± or seed std reported

### Comparison
RWM-Base vs. VAGEN-Base (same backbone, same rewards and credit assignment, differing only in the retrospective reasoning step and self-consistency reward)

### Falsification Criterion
Retraining both configurations under matched settings, RWM-Base's success rate exceeds VAGEN-Base's by less than about 0.10 on FrozenLake or less than about 0.08 on Sokoban standard (roughly 3 binomial standard errors at 384 evaluation episodes), or the gap disappears across training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x908 at 0x1CBE00989E0>

### Image Kind
table

### Caption
Table 1: Main results on the 4 general agentic benchmarks. We report average task success rates across Sokoban, Navigation, ManiSkill, and FrozenLake benchmarks. We adopt Qwen2.5-VL-3B as the backbone for the trained models. The best and second-best performance among open-source models/methods are highlighted in bold and underline, respectively.

### Arxiv Url
https://arxiv.org/abs/2609.39101

### Openreview Url
https://openreview.net/forum?id=8sWyZTPe9o

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.39101

###  Split
train

---

## Paper 820
### Arxiv Id
2609.39329

### Title
PatchKV: Weight Space Compensation of KV Cache

### Authors
['Chanryeol Lee', 'Chanhyuk Lee', 'Yeonwoo Choi', 'Donggyun Kim', 'Seunghoon Hong']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In long-context LLM serving where one context is read once and queried many times, the KV cache grows linearly with context length and dominates memory and bandwidth per query. Token-eviction (e.g. KVzip) and cache-approximation (e.g. Attention Matching) methods shrink the cache, but accuracy degrades sharply at aggressive budgets (the paper studies cache ratios of at most 20%), because facts needed by later queries are dropped. The paper asks whether a context-specific weight update can carry part of the information lost by compression, so that the cache can be smaller without changing per-query cost.

### Method
PatchKV takes an off-the-shelf compressed cache (here KVzip, which evicts KV pairs that get low attention during a teacher-forced 'repeat the context' pass) and computes a patch ΔW to the MLP down-projection of every transformer block. Reference sequences derived only from the context (repeat-context: the context re-fed after a 'Repeat the previous context' prompt; self-study: the full-cache model's own answers to fixed generic instructions such as 'Aggregate all key facts'; joint: both) are teacher-forced through the model twice: once attending to the full cache (teacher) and once to the compressed cache (student). For each reference token, the target is t_i = W(h_i − h'_i) + (z_i − z'_i), where h is the MLP intermediate activation and z the attention output, and ΔW solves the ridge regression ΔW = T^T H' (H'^T H' + λI)^{-1} with λ = λ0·||H'^T H'||_F^2 / tr(H'^T H'). Blocks are patched sequentially (later blocks see student activations from already-patched earlier blocks), and the sufficient statistics are accumulated in 5K-token chunks.

The patch is merged into the weights and the model then answers downstream questions using only the compressed cache. The evaluation varies the KV cache ratio b/n ∈ {0, 0.01, 0.02, 0.05, 0.1, 0.2} on Qwen2.5-7B-1M and compares PatchKV (three reference-query variants) against the same compressed cache without a patch ('Cache-only') and the full KV cache.

### Claim
On SQuAD with Qwen2.5-7B-1M and KVzip compression, adding the PatchKV weight patch (joint reference queries) raises exact-match accuracy from about 12% to about 68–75% at KV cache ratios 0–0.02 and from about 17% to about 81% at ratio 0.05 (full KV ≈ 93%). With no cache at all, PatchKV recovers up to 73% of full-KV accuracy (as stated in Sec. 3.2).

### Claim Source
Figure 2(a), SQuAD panel, page 6 (the 73% figure is stated in Sec. 3.2, page 7)

### Metric
SQuAD exact-match accuracy (%), higher is better; single runs, no error bars or seeds reported; values read off the plot (approximate)

### Comparison
KVzip compressed cache + PatchKV patch (joint / self-study / repeat-context reference queries) vs. the same KVzip compressed cache without a patch (Cache-only), with full KV cache as the upper reference, same model and budget

### Falsification Criterion
At KV cache ratio ≤ 0.05 on SQuAD with Qwen2.5-7B-1M + KVzip, PatchKV (joint or self-study) does not beat the cache-only baseline by a large margin (e.g. less than 30 points), or it fails to reach a non-trivial accuracy (for example under 40%) at ratio 0.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x1038 at 0x1CBE0098A40>

### Image Kind
figure

### Caption
Figure 2: Benchmark results using Qwen2.5-7B-1M with PatchKV applied on top of (a) an eviction based method (KVzip) and (b) an approximation based method (Attention Matching). In (b), † marks shortened (tiny) task variants for SCBench retrieval tasks.

### Arxiv Url
https://arxiv.org/abs/2609.39329

### Openreview Url
https://openreview.net/forum?id=fTgwQmKmJx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.39329

###  Split
train

---
