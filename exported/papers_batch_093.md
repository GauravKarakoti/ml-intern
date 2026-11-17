# NeurIPS 2026 Papers — Batch 93

## Paper 921
### Arxiv Id
2610.30756

### Title
Primal-Dual Representation Learning for Low-Rank Constrained MDPs

### Authors
['Chenhao Zhou', 'zhang chao', 'Wensong Bai', 'Hanbin Zhao', 'Hui Qian']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Constrained MDPs (CMDPs) formalize safe reinforcement learning: maximize reward while keeping a cumulative utility or cost within a budget. Provable CMDP algorithms exist for tabular problems and for linear CMDPs with known features, but they do not cover continuous-state problems whose transition features are unknown. In unconstrained low-rank MDPs, representation learning (fitting transition features from data) has made exploration efficient. The paper extends this approach to low-rank CMDPs. This is harder because representation error affects both reward optimization and constraint satisfaction.

### Method
The theoretical algorithm REP-PD-TEG collects data with a decaying epsilon-greedy mixture policy, fits low-rank transition features by MLE, builds covariance-based uncertainty bonuses, and plans with an optimistic Lagrangian (primal-dual) objective. For the tested claim, the authors' practical neural variant REP-PD-NN (Algorithm 3, Appendix H.2) replaces the full-batch MLE step with a mini-batch SPEDER-style representation objective. Reward and cost critics take the learned state-action representation phi(s,a) as input. The actor is trained with a SAC-style Lagrangian objective, and the multiplier lambda gets a dual update toward the cost budget after each episode.

The baseline uses the same Lagrangian SAC skeleton without the representation network: the critics and actor see raw (s, a). Any difference is therefore attributed to the learned representation. Both methods train for 1M environment steps on Safety Gym PointGoal1, PointPush1 and PointPush2 with 3 seeds and are evaluated at the final deterministic checkpoint.

### Claim
On Safety Gym PointGoal1, PointPush1 and PointPush2 after 1M steps, adding the learned representation (REP-PD-NN) to the same Lagrangian SAC backbone raises final evaluation return from about -1.4 (raw state: -1.38 ± 0.58, -1.40 ± 0.60, -1.40 ± 0.71) to near zero (-0.14 ± 0.03, -0.17 ± 0.12, -0.03 ± 0.01), with no increase in evaluation cost.

### Claim Source
Table 3 (Appendix H.2), page 44

### Metric
final deterministic evaluation return (higher is better) and evaluation cost (lower is better), mean +/- std over 3 seeds at 1M environment steps

### Comparison
REP-PD-NN (Lagrangian SAC on learned SPEDER-style representation) vs. raw-state Lagrangian SAC with an identical training skeleton

### Falsification Criterion
On any of the three tasks, REP-PD-NN's mean final evaluation return does not exceed the raw-state baseline by more than the baseline's seed std, or REP-PD-NN's mean evaluation cost is clearly higher than the raw baseline's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x277 at 0x1CBE00DB770>

### Image Kind
table

### Caption
Table 3: Safety Gym results for the practical neural implementation REP-PD-NN. Metrics are the mean and standard deviation over 3 seeds at the final deterministic evaluation checkpoint after 1M environment steps.

### Arxiv Url
https://arxiv.org/abs/2610.30756

### Openreview Url
https://openreview.net/forum?id=ZKslJI2cOt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.30756

###  Split
train

---

## Paper 922
### Arxiv Id
2610.31623

### Title
F2G-Pose: Geometry-Aware Foundation Feature Lifting for Direct RGB-D Category-Level Object Pose Estimation

### Authors
['Jinyu Zhang', 'Haitao Lin', 'Jiashu Hou', 'Xiangyang Xue', 'Yanwei Fu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Category-level RGB-D object pose estimation recovers an object's 3D rotation, translation and metric size for unseen instances of known categories, without a CAD model or reference views. It is hard because of intra-class shape variation, symmetries and partial, noisy depth. Deterministic methods rely on intermediate structures (canonical coordinates, correspondences, shape priors) that can compound errors, while diffusion-based methods such as GenPose++ sample many pose hypotheses and then score, filter and cluster them, which is slow (about 4 FPS) and makes the final accuracy depend on candidate extraction. The Omni6DPose benchmark (SOPE synthetic, ROPE real scanned objects, 149 categories) is the standard large-scale testbed.

### Method
F2G-Pose takes an RGB crop and a segmented partial point cloud. A frozen RADIOv2.5 backbone produces dense image features (layers 8, 16, 23 fused with 1x1 convs and learned softmax weights, refined to 1024 channels); each 3D point gets the feature of the patch it projects to. The concatenated point-plus-feature set is tokenized by a DGCNN encoder into 128 tokens of dimension 512, which pass through Transformer blocks whose FFNs are Mixture-of-Experts layers (8 experts, top-2 routing, soft load-balancing loss with weight 0.01), and are pooled into a global object vector.

Two heads read the global vector in one feed-forward pass: a pose-size head that regresses a 6D continuous rotation, translation and metric size (Smooth L1 losses; rotation loss is the minimum over symmetry-equivalent ground-truth rotations), and a camera-frame shape-completion head (coarse 512 points, confidence-based fusion with observed points, upsampled to 2048 points, Chamfer-L1 supervision). The network is trained only on the SOPE training split (100 epochs, batch 512, AdamW, lr 1e-4) and evaluated on SOPE and ROPE with the Omni6DPose metrics: AUC of 3D-box IoU at 25/50/75%, VUS at joint rotation-translation thresholds, and mean rotation/translation error.

### Claim
On the SOPE test set, F2G-Pose reaches IoU50 AUC 43.7 vs. 31.9 for GenPose++ (IoU75 16.5 vs. 6.4) and lowers mean rotation error from 19.9 to 15.7 degrees, while running at 28 FPS (pose-only) vs. 4 FPS.

### Claim Source
Table 1, page 6

### Metric
AUC of 3D bounding-box IoU at 25/50/75% (higher is better), VUS at rotation/translation thresholds (higher is better), mean rotation (deg) and translation (cm) error (lower is better). Single run; no seeds, std or confidence intervals reported.

### Comparison
F2G-Pose vs. GenPose++ (strongest baseline with full metrics on SOPE) and NOCS, SGPA, IST-Net, HS-Pose, GenPose on the Omni6DPose SOPE/ROPE benchmark. Baseline accuracies are taken from the Omni6DPose paper; FPS is measured by the authors on one RTX 4090 under a unified protocol.

### Falsification Criterion
Evaluating F2G-Pose on SOPE under the Omni6DPose protocol gives an IoU50 AUC that is not clearly above GenPose++'s 31.9 (e.g. below ~36), or a mean rotation error not below GenPose++'s 19.9 degrees; or GenPose++ re-run under the same masks and crops matches F2G-Pose.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x766 at 0x1CBE00DB890>

### Image Kind
table

### Caption
Table 1: Category-level pose-size estimation on ROPE and SOPE under the shared SOPE/ROPE category taxonomy. '–' indicates unavailable or non-hardware-normalized metrics. Joint-RegDiff and RFMPose are report-only comparisons from their papers. * indicates our pose-only inference mode (shape head disabled); the full model runs at 23.7 FPS including shape completion.

### Arxiv Url
https://arxiv.org/abs/2610.31623

### Openreview Url
https://openreview.net/forum?id=hJJz7BT9Hr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.31623

###  Split
train

---

## Paper 923
### Arxiv Id
2610.31681

### Title
Rethinking Structured Generation: Can Graph-Based Reasoning Resolve Ambiguity?

### Authors
['Ratun Rahman', 'Atit Pokharel']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Structured generation maps natural language to formal outputs such as SQL queries or visualization specifications. It is usually trained and evaluated as a one-to-one mapping against a single reference, even though many inputs are underspecified and admit several structurally different but valid outputs (for example, different aggregations or execution-equivalent SQL). The paper argues that single-reference training suppresses valid alternatives and that selecting among sampled candidates by token likelihood or LLM judgment ignores relational structure.

### Method
LLaMA-2-13B samples k = 5 candidate outputs per input (temperature 0.7, top-k filtering); the same pool is generated offline and shared by all candidate-based methods. Each candidate is deterministically converted into a typed graph: for nvBench, nodes are attributes, chart types, encoding channels, aggregation functions, filters, grouping fields and values, with edges such as attribute-to-encoding, aggregation-to-attribute and grouping dependencies; for Spider, nodes are tables, columns, operators, conditions, values and aggregation functions, with edges for table-to-column, joins, condition dependencies, operator-argument and condition-to-value links. Node features come from LLM contextual token embeddings. A 2-layer edge-aware GNN with mean pooling gives a graph embedding h_s, and three learned scoring heads over h_s, the input encoding h_x and their interaction (semantic, structural, relational) are summed linearly into Score(s, x). The highest-scoring candidate is the output.

The GNN and scorer are trained jointly, separately for each benchmark, with a multi-valid softmax loss (Eq. 6) that maximizes the total probability of all valid candidates in the pool, where validity means execution equivalence for Spider and comparable visual encodings for nvBench. Adam, lr 1e-4, batch 32, up to 10 epochs with early stopping, 3 seeds. The strongest baseline, Candidate + LLM Rerank, reranks the same candidate pool with an extra LLM pass that scores semantic plausibility.

### Claim
Selecting from the same 5 LLaMA-2-13B candidates, the graph-based multi-valid scorer reaches 58.9 ± 0.3 exact match on nvBench and 70.3 ± 0.4 on Spider, against 54.7 ± 0.4 and 66.8 ± 0.5 for LLM reranking, gains of 4.2 and 3.5 EM points.

### Claim Source
Table 13 (Appendix C.2.1), page 20; same means as Table 2, page 7

### Metric
Exact Match (%) against the reference structure, higher is better; mean ± std over 3 seeds (different initialization and decoding randomness)

### Comparison
Ours (graph scorer, multi-valid loss) vs. Candidate + LLM Rerank, Candidate + Likelihood and Deterministic LLM, all on the same LLaMA-2-13B outputs and prompts

### Falsification Criterion
With the same LLaMA-2-13B k=5 candidate pools, the graph scorer's EM is not above LLM reranking by more than about 1 point (a few seed std) on nvBench or on Spider.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=613x233 at 0x1CBE00DB9B0>

### Image Kind
table

### Caption
Table 13: Performance stability across runs (mean ± std).

### Arxiv Url
https://arxiv.org/abs/2610.31681

### Openreview Url
https://openreview.net/forum?id=Uo6FQhB7p7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.31681

###  Split
train

---

## Paper 924
### Arxiv Id
2610.32235

### Title
Correct but Unselectable: The Hidden Interface Tax in Multi-Candidate Reasoning

### Authors
['Qianli Ma', 'Zhiqing Tang', 'Fanshuai Meng', 'Zhi Yao', 'Hanshuai Cui', 'Weijia Jia']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Small language models are often used with multi-candidate generate-then-rerank: sample several answers, then let a fixed verifier pick one. More samples do not always raise accuracy. A correct answer can be in the pool and still be lost because it is cut off, cannot be parsed, or uses the wrong answer format (for example a number where a choice letter is expected). The paper calls this loss the 'hidden interface tax'. It splits final accuracy into oracle coverage (some candidate is correct) times conversion (the verifier picks a correct one, given one is present).

### Method
Qwen3-1.7B samples a raw pool of 16 candidates, each at most 128 new tokens. A fixed verifier-reranker scores candidates with two yes/no continuation scores and picks one. The verifier is Qwen3-1.7B fine-tuned on GSM8K training-split candidate pairs with a binary yes/no objective (checkpoint qwen3_17b_gsm8k512_verifier_yesno_v1). At most K = 8 candidates are kept. The answer is scored by numeric exact match on the final (boxed) span. Base sends the raw pool to the selector.

CACC (Compatibility-Aware Candidate Construction) is a rule-based layer between the generator and the selector. It does not train or change either one. It has three parts. CCR (completion-centric replacement) repairs fragments and candidates with no final answer: it runs one extra batch of 4 completions of at most 160 new tokens per example and uses them to replace fragments. AMC (answer-mode compatibility) normalizes the final numeric span and protects boxed answers. SCH (selector-compatible hygiene) removes scaffold residue and near-duplicates. The rules come from a rulebook frozen offline from audited traces, and online routing uses no gold labels. After these steps the pool is merged, deduplicated, parse-checked and cut to K = 8, then passed to the same verifier.

### Claim
With the same Qwen3-1.7B generator, retained cap of 8, parser and fixed verifier, CACC raises final accuracy on GSM8K test (N = 1319) from 0.2873 to 0.3632 (379 to 479 correct, +7.59 pp). On competition_math numeric (N = 3199) it rises from 0.1519 to 0.2579 (486 to 825 correct, +10.60 pp). Oracle coverage rises from 0.4882 to 0.6391 and from 0.3210 to 0.4436.

### Claim Source
Table 1, page 8 (counts in Appendix Table 5, page 16)

### Metric
Final accuracy (fraction of questions where the verifier-selected candidate parses to the gold numeric answer), higher is better. Oracle = some retained candidate is correct; V|O = Final / Oracle. Single run; the paper reports no error bars, seeds or paired test for these rows.

### Comparison
CACC vs. Base: the raw Qwen3-1.7B generate-then-rerank pool, with the same generator, retained cap, parser and verifier. The SP and CACC+SP rows use a Qwen3-8B proposer and are a different compute regime.

### Falsification Criterion
Re-running Base and CACC with Qwen3-1.7B (16 samples × 128 tokens, K = 8, same yes/no verifier, numeric exact match), CACC's final accuracy on GSM8K test exceeds Base by clearly less than ~7.6 pp (e.g. under 3 pp), or by less than ~10.6 pp on competition_math numeric (e.g. under 4 pp).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x600 at 0x1CBE00DBB00>

### Image Kind
table

### Caption
Table 1: Candidate-interface results. ∆Final and Ratio are computed against the Base row within the same dataset. † uses a Qwen3-8B proposer (different compute regime from the Qwen3-1.7B generator). Paired tests for CACC vs Base are in Appendix Table 10.

### Arxiv Url
https://arxiv.org/abs/2610.32235

### Openreview Url
https://openreview.net/forum?id=Uj1fB00bWb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.32235

###  Split
train

---

## Paper 925
### Arxiv Id
2610.32337

### Title
TENET: Time-point Encoding Network for Multivariate Time Series Anomaly Detection

### Authors
['Dongchan Cho', 'Juwon Hwang', 'Keumyeong Kang', 'Jiho Han', 'Namsoon Jung']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Unsupervised multivariate time series anomaly detection (MTSAD) trains only on normal operation and must flag abnormal time points in sensor or server-metric streams. Most methods score anomalies by reconstruction or forecasting error, but normal data often contain fluctuations that are hard to reconstruct, so large errors do not always mean abnormal behavior. Latent one-class methods (Deep SVDD, THOC, DAGMM) score a learned representation instead. This paper argues that the bottleneck is how the scored representation is built, and that it should represent the current time point rather than summarize the whole window.

### Method
TENET takes a window of length L = 20 ending at the current point. A temporal layer with separate parameters for each variable embeds the univariate window (value embedding concatenated with a lag embedding that is 0 at the current point). It starts an anchor state from the last time step's embedding and runs M = 2 blocks of anchored cross-attention: the query comes from the anchor and the keys and values from the whole window. A sigmoid gate mixes the query and the retrieved context, followed by an FFN. This gives one token per variable (d = 256). A 2-block Transformer then applies self-attention across the variable tokens, and the tokens are summed after a 2-layer GELU MLP and passed through a linear+GELU layer, giving the current-point system state c in R^256.

Training and scoring use the same fixed standard-normal NLL, A(X) = 0.5 ||c||^2 + const, minimized on normal training windows only (AdamW, batch 1024, 10 epochs, lr 1e-6 for PSM/SWaT/SWAN and 5e-5 for SMD). The anomaly score of time t is A(X_t). Baselines are rerun in a shared TAB-based pipeline (same loading, train-fitted StandardScaler, point-wise scoring, metric code) with their own recommended hyperparameters, over seeds {10, 23, 30, 31, 37}. Metrics are AUC-ROC, AUC-PR, VUS-ROC and VUS-PR (VUS tolerance range 0 to 10), with no score post-processing.

### Claim
On PSM, TENET reaches A-ROC 86.14 ± 0.69 and V-PR 74.21 ± 1.70, above every one of 19 baselines rerun in the same pipeline; the best baselines are CAROTS on A-ROC (75.48 ± 1.21) and GPT4TS on V-PR (56.14 ± 0.55).

### Claim Source
Table 1, page 6 (seed std in Table S3, page 23)

### Metric
AUC-ROC, AUC-PR, VUS-ROC, VUS-PR in percent (higher is better), mean over 5 seeds; ± is the std over 5 seeds from Appendix Table S3 (unavailable for IF, PCA, OCSVM, Chronos)

### Comparison
TENET vs. 19 baselines (classical: IF, PCA, OCSVM; latent one-class: DAGMM, THOC; reconstruction, forecasting and representation methods such as OmniAnomaly, CAROTS, SARAD, CrossAD, ModernTCN; foundation models TTM, Timer, Chronos, GPT4TS) on PSM

### Falsification Criterion
A faithful reimplementation of TENET trained on PSM as described (L=20, 10 epochs, lr 1e-6, fixed standard-normal NLL) gets A-ROC below about 76 or V-PR below about 57 averaged over 5 seeds, i.e. no longer clearly above CAROTS / GPT4TS under the same evaluation code; or a rerun of the best baseline closes the gap to within seed std.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x700 at 0x1CBE00DBB60>

### Image Kind
table

### Caption
Table 1: Multivariate time series anomaly detection performance on real-world datasets. All metrics are reported in percent and averaged over five random seeds. Bold indicates the best score.

### Arxiv Url
https://arxiv.org/abs/2610.32337

### Openreview Url
https://openreview.net/forum?id=OfstlhHWVn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.32337

###  Split
train

---

## Paper 926
### Arxiv Id
2610.32459

### Title
MDMR-Bench: A Multi-Dimensional Benchmark for Multi-Reference Image Generation

### Authors
['Bowen Zheng', 'Jintao Lin', 'Chang-Heng Yi', 'HAORAN YANG', 'Binxiao Huang', 'Chenyang Lei', 'Rui Liu', 'Xihui Liu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Recent image generators (Qwen-Image-Edit, FLUX.2, GPT-Image, Nano Banana, Seedream) accept several reference images plus a text instruction, for example 'put the hat from Image 2 on the person in Image 1'. Existing benchmarks for this multi-reference setting are small, cover a narrow set of tasks, and mostly use a VLM that assigns a single holistic score per aspect, which is unstable across judges. Without a reliable benchmark it is hard to tell how far open-source models are behind proprietary systems and which multi-reference capabilities are still weak.

### Method
MDMR-Bench has 2,390 cases with 2 to 4 reference images (from LAION and synthetic images) across five task families: Entity Fusion (936), Attribute Transfer (982), Multi-Element Extraction (101), Infographic Manipulation (278) and Visual Reasoning. For each case, Gemini-3-Pro generates a checklist of yes/no questions at the global and atomic level for five dimensions: Following, Consistency, Composition, Minimality and Quality. Each model generates one output per case at the closest supported resolution. Gemini-3-Pro (the default judge) then answers every checklist item for that output.

Each dimension is scored as its yes-rate. Overall is a weighted sum with weights 0.20/0.25/0.25/0.20/0.10 for Following/Consistency/Composition/Minimality/Quality. Scores are first averaged within each subtask, then across subtasks, then equally across the five task families. Six proprietary models (GPT-Image-2, Nano Banana Pro, Nano Banana 2, Seedream 5.0 Lite, Seedream 4.0, GPT-Image-1.5) and five open-source models (FLUX.2, Qwen-Image-Edit, BAGEL, DreamOmni2, OmniGen2) are evaluated on the same cases with the same checklists and judge.

### Claim
On MDMR-Bench under the Gemini-3-Pro checklist judge, every proprietary model scores higher Overall (77.5-88.8) than every open-source model (28.6-51.3); e.g. Nano Banana Pro scores 85.1 vs. FLUX.2 51.3 and Qwen-Image-Edit 49.9.

### Claim Source
Table 2, page 7

### Metric
Checklist Overall score in percent (weighted yes-rate, hierarchically averaged over task families), higher is better. No ± in Table 2; Appendix A.6 reports std over 3 independent generation+judge runs on the Multi-Element Extraction subset of 0.05-1.51 points for four proprietary models.

### Comparison
Proprietary models (GPT-Image-2, Nano Banana Pro, Nano Banana 2, Seedream 5.0, Seedream 4.0, GPT-Image-1.5) vs. open-source models (FLUX.2, Qwen-Image-Edit, BAGEL, DreamOmni2, OmniGen2), all evaluated on the same 2,390 cases with the same Gemini-generated checklists and Gemini-3-Pro judge.

### Falsification Criterion
With the released benchmark, checklists and evaluation code, FLUX.2 or Qwen-Image-Edit reaches an Overall score within about 10 points of Nano Banana Pro, or above the weakest proprietary model (GPT-Image-1.5, 77.5). On a subset-only check (e.g. Multi-Element Extraction), the claim is refuted if Nano Banana Pro's lead over FLUX.2 (87.2 vs. 54.1 in Table 3) shrinks to a few points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x522 at 0x1CBE00DBC50>

### Image Kind
table

### Caption
Table 2: Primary leaderboard under the default Gemini-3-Pro judge, in percent. GPT-5.4 results are reported separately in Appendix A.2.

### Arxiv Url
https://arxiv.org/abs/2610.32459

### Openreview Url
https://openreview.net/forum?id=ddLIPQMQ8H

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.32459

###  Split
train

---

## Paper 927
### Arxiv Id
2610.32485

### Title
PCFBench: How Far Can Large Vision-Language Models Go in Physics-aware Photonic Inverse Design?

### Authors
['Shengchao Chen', 'Ting Shu', 'Sufen Ren']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Designing photonic crystal fibers (PCFs) is a manual inverse-design loop: an engineer inspects a cross-section image and the simulated mode field, works out why loss is high, and proposes a geometry change, which is then checked by slow FDTD simulation. Vision-language models (VLMs) could automate parts of this loop, but it is unclear whether they reason about waveguide physics or only recognise visual patterns. PCFBench is a benchmark of 26 tasks built from about 220K Meep FDTD samples across 18 fiber families, and its main finding is a 'perception-design gap': models that identify fiber geometry better do not make better physics-aware design decisions.

### Method
Each benchmark sample pairs a 336x336 structure image (refractive-index map) with FDTD mode-field images at 1310 and 1550 nm, geometric parameters, and expert annotations. Family Classification gives the model the structure image and asks for one of 18 family labels (accuracy). Closed-Loop Improvement gives the structure image plus the 1550 nm mode field and asks for a new pitch value (numeric, 128-token budget); success is scored against family-specific expert physics rules (Appendix D.5). All queries use temperature 0.1, the system prompt "You are an expert in photonic crystal fibers.", fixed prompt templates with rule-based answer extraction, and a stratified 200-sample evaluation subset per task drawn with a fixed seed.

To ask whether the gap is visual or physical, the authors add k in {0, 2, 4, 8} in-context exemplars (labelled support examples) to the prompt for both tasks and report the mean over five random support-set draws, for Gemini-3-Flash, GPT-5, GPT-4o-mini, Qwen2.5-VL-72B and Qwen2.5-VL-7B.

### Claim
Adding in-context exemplars improves perception but not design: going from k=0 to k=8 exemplars raises family-classification accuracy for all five models (e.g. Qwen2.5-VL-7B .096 -> .172, GPT-4o-mini .130 -> .291, Gemini-3-Flash .668 -> .763), while closed-loop design success changes by at most .009 for any model (Qwen2.5-VL-7B .638 -> .641).

### Claim Source
Table 4, page 8

### Metric
Family classification accuracy and closed-loop improvement success rate (both higher is better) on the 200-sample subset, mean over five support-set draws; no std or CI is reported for Table 4. For scale, Table 22 gives paraphrase-sensitivity std at k=0 for Qwen2.5-VL-7B of .011 (family acc) and .021 (CL success).

### Comparison
Same model and test samples with k=0 vs. k=2, 4, 8 in-context exemplars, on a perception task (Family Acc) vs. a design task (CL Succ.)

### Falsification Criterion
For a model such as Qwen2.5-VL-7B, k=8 exemplars do not raise family accuracy by clearly more than the run-to-run spread (about .01-.02), or they raise closed-loop success by a similar or larger margin than family accuracy (e.g. CL success moves by more than about .03).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=805x361 at 0x1CBE00DBD40>

### Image Kind
table

### Caption
Table 4: Family accuracy and closed-loop success with k in-context exemplars (mean over five support-set draws).

### Arxiv Url
https://arxiv.org/abs/2610.32485

### Openreview Url
https://openreview.net/forum?id=FQXg2OPgnz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.32485

###  Split
train

---

## Paper 928
### Arxiv Id
2610.32501

### Title
DRIVE: Fine-tuning via Data Contribution- and Diversity-aware Weighting with Prior Regularization

### Authors
['qing liu', 'Xinrui Chen', 'Weiyao Zhu', 'Yi Du', 'Ou Wu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Fine-tuning a pre-trained model on a new task often causes catastrophic forgetting of general capabilities, and in practice the pre-training data is usually not available to replay. Per-sample loss weighting is a cheap lever that needs no extra data: some methods upweight hard samples to speed up adaptation, while FLOW upweights samples that the pre-trained model already fits well (easy samples) to limit forgetting. Each favours either retention or adaptation, and none has a single objective that also accounts for how diverse the weighted set is.

### Method
DRIVE computes per-sample weights w (on the simplex) at every training step by maximizing J(w) = sum_i w_i c_i + eta log|Sigma_w| - tau KL(w || p). The contribution score is c_i = lambda a_i + (1 - lambda) t_i, with a_i = -loss of sample i under the frozen pre-trained model (for vision: the frozen ImageNet backbone with a task-specific linear-probe head trained on the downstream training set) (anti-forgetting, FLOW-like) and t_i = loss under the current model (task adaptation, hard-sample-like); lambda decays linearly from 1 to 0 over fine-tuning. Sigma_w = sum_i w_i x_i x_i^T is the weighted covariance of centered penultimate-layer features of the current model, projected to k = 128 dimensions with a fixed Gaussian random matrix, and its log-determinant rewards diversity. p is a uniform prior. The maximizer is found by the fixed-point iteration w_i proportional to p_i exp((c_i + eta x_i^T Sigma_w^{-1} x_i)/tau), at most 10 iterations, ridge 1e-5, over the current mini-batch plus a FIFO buffer of the 128 most recent samples; weights are then restricted and renormalized to the batch and used in a weighted cross-entropy loss. Defaults: eta = 1, tau = 10th percentile of pre-training loss.

Vision setup: ImageNet-1K-pretrained ResNet-50 is fully fine-tuned on CIFAR-10 (20 epochs, lr 5e-4), CIFAR-100 (25 epochs, lr 1e-3) or Flowers102 (25 epochs, lr 1e-2), SGD momentum 0.9, weight decay 5e-4, cosine schedule, batch size 128. Retention is measured as ImageNet-1K top-1 accuracy after restoring the original ImageNet classification head; 'Avg Acc.' is the mean of ImageNet-1K accuracy and target test accuracy. Baselines (same training configuration; the paper reports a learning-rate search over {5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4} on a held-out validation split for Standard FT, Linear Probe and DRIVE): Standard FT, Linear Probe, WiSE-FT, l2-regularization towards the pre-trained weights, DEFT-UCS, FLOW.

### Claim
With ImageNet-pretrained ResNet-50, DRIVE reaches the highest average of ImageNet-1K and target accuracy on all three datasets, beating the strongest baseline by 2.00 points on CIFAR-10 (84.17 ± 0.03 vs. FLOW 82.17 ± 0.02; Linear Probe 81.28), 1.54 on CIFAR-100 (72.34 ± 0.02 vs. FLOW 70.80 ± 0.03) and 0.88 on Flowers102 (83.85 ± 0.01 vs. Linear Probe 82.97 ± 0.02; FLOW 80.69).

### Claim Source
Table 2, page 6

### Metric
Avg Acc. = mean of ImageNet-1K top-1 accuracy (original head restored) and target test accuracy, in %, higher is better; ± is reported but the paper does not say how many seeds the vision runs use (LLM results are mean ± std over 5 runs)

### Comparison
DRIVE vs. Standard FT, Linear Probe, WiSE-FT, l2-Reg., DEFT-UCS and FLOW, all on ResNet-50 with the same training configuration

### Falsification Criterion
On any of CIFAR-10, CIFAR-100 or Flowers102 with ResNet-50, DRIVE's Avg Acc. is not above both FLOW and Linear Probe by more than the seed-to-seed spread, or DRIVE's gain over FLOW shrinks to within noise when both are re-run under identical settings.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x594 at 0x1CBE00DBF20>

### Image Kind
table

### Caption
Table 2: Performance comparison of models fine-tuned on vision benchmarks (Accuracy in %). Best in bold, second in underlined.

### Arxiv Url
https://arxiv.org/abs/2610.32501

### Openreview Url
https://openreview.net/forum?id=aZomMEAGSq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.32501

###  Split
train

---

## Paper 929
### Arxiv Id
2610.33096

### Title
Inverse Modeling for Laser Pulse Shape Design in Inertial Confinement Fusion

### Authors
['Ricardo Luna Gutierrez', 'Vineet Gundecha', 'Rahman Ejaz', 'Varchas Gopalaswamy', 'Riccardo Betti', 'Sahand Ghorbanpour', 'Aarne Lees', 'Soumyendu Sarkar']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In inertial confinement fusion (ICF), the laser pulse shape (the 3 ns temporal power profile driving the fuel pellet implosion) largely determines implosion performance, and small changes in timing or amplitude have nonlinear effects. Pulse design today relies on sweeps of expensive radiation-hydrodynamics simulations (LILAC) and expert iteration. An inverse model that maps desired implosion outcomes and pellet parameters directly to candidate pulses would make design exploration much cheaper.

### Method
The authors generate 1 million LILAC simulations (pulse l as a length-256 sequence, pellet parameters p of size 5, implosion outcomes m of size 12) and train a surrogate S_phi(l, p) -> m (about 1.4% average error), which is then frozen. Inverse models G_theta(m, p) -> l are trained: a conditional DDIM diffusion model, deterministic LSTM and Transformer autoregressive predictors (MSE loss), and generative LSTM variants (Gaussian, mixture-of-Gaussians, categorical output).

The full objective is lambda_L L + lambda_S S + lambda_P P, where L is the reconstruction loss (diffusion noise MSE or autoregressive MSE/NLL), S is the MSE between target outcomes m and the frozen surrogate's prediction S_phi(G_theta(m, p), p) (added after a reconstruction-only warmup; for diffusion the clean pulse is estimated with the DDIM x0 formula), and P is a hinge penalty on total pulse energy exceeding that of the reference pulse. The ablation retrains each model without S. The 'm error' metric is the MAPE between the target outcomes and the surrogate's prediction on the generated pulse, on a held-out test set, over 5 training runs x 10 seeds.

### Claim
Training through the frozen surrogate (the S term) more than halves implosion-outcome error on the simulation test set: m error is 1.93 ± 0.046% vs. 4.50 ± 0.014% without S for the diffusion model, 1.65 ± 0.09% vs. 3.90 ± 0.011% for the LSTM, and 1.94 ± 0.11% vs. 4.40 ± 0.016% for the Transformer.

### Claim Source
Table 1, page 6

### Metric
m error: mean absolute percentage error (%) between target implosion outcomes and surrogate-predicted outcomes of the generated pulse (lower is better); ± is std over 5 training runs x 10 seeds

### Comparison
Full LPDS objective (L + S + P) vs. the same model trained without the surrogate loss S (L + P), for Diff, LSTM and Transformer

### Falsification Criterion
Retraining a model (e.g. the LSTM) with and without S under matched settings gives m errors whose gap is within a few std, or the model trained without S matches the full model's m error; also refuted if the gap vanishes when outcomes are evaluated with an independently trained surrogate or the true simulator.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x638 at 0x1CBE011C080>

### Image Kind
table

### Caption
Table 1: ICF model performance. ± denotes standard deviation over seeds and training runs. For the predictive autoregressive models (LPDS_LSTM and LPDS_Transformer), diversity is not defined because they are deterministic. The LILAC-error column reports true simulator validation rather than surrogate evaluation and is available only for the strongest models because simulator access is limited. The ablation experiments for the loss terms were performed for a subset of the models due to computational constraints.

### Arxiv Url
https://arxiv.org/abs/2610.33096

### Openreview Url
https://openreview.net/forum?id=MDNitDIl0Q

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.33096

###  Split
train

---

## Paper 930
### Arxiv Id
2610.33647

### Title
Speeding up Log-Sum-Exp: Kernel Fusion at the Memory Wall, Integer Arithmetic at the Compute Wall

### Authors
['Lingyun Yao', 'Martin Andraud', 'Niki Loppi', 'Andrea Pilzer', 'Anji Liu', 'Guy Van den Broeck', 'Martin Trapp']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Log-Sum-Exp (LSE) is the numerically stable way to sum probabilities in log space, and ML code calls it constantly: per-token log-probabilities over the vocabulary in RLHF, sum nodes in probabilistic circuits, and weight normalization in particle filters. On GPU, torch.logsumexp runs as a chain of nine CUDA sub-kernels (max, subtract, exp, sum, log, ...) that send the input through HBM about 6 times per call, so it is about 6x slower than a plain torch.sum over the same tensor. Compilers such as torch.compile and XLA fuse the chain but keep a two-pass max-then-sum structure.

### Method
FuseLSE is a single-pass CUDA kernel built on the pair-wise identity LSE(x, y) = max(x, y) + log(1 + exp(-|x - y|)), which folds each element into a running accumulator without a separate pass for the global max. For a float32 (B, N) input it launches one 256-thread block per row. Each thread reads its share of the row with float4 loads and folds the elements into a register accumulator using the SFU intrinsics __expf/__logf. The partial results are reduced with warp-shuffle butterflies and a small shared-memory buffer. Each input element is read from HBM once (about 1x input traffic), at the cost of N-1 log calls per row instead of one.

The claim comes from the appendix benchmark at (B, N) = (512, 128,256): per-call latency of eager torch.logsumexp, torch.compile(torch.logsumexp) (PyTorch 2.8), jax.nn.logsumexp under XLA (JAX 0.7.1), and FuseLSE on V100, H100, H200 and B300, excluding compilation time. The related benchmarks draw inputs from U(-100, 0). The paper's second kernel, IntLSE, replaces exp/log with integer arithmetic and matters only on CPU; it is not part of this claim.

### Claim
At (B, N) = (512, 128,256) float32, the single-pass FuseLSE kernel is 1.8-2.1x faster per call than both compiler-fused baselines (compile time excluded) on V100, H100 and H200: 0.310 vs. 0.605 (torch.compile) / 0.651 ms (XLA) on V100, 0.0894 vs. 0.163 / 0.184 ms on H100, and 0.0674 vs. 0.120 / 0.134 ms on H200. It is also 6.3-6.9x faster than eager torch.logsumexp on all four GPUs.

### Claim Source
Table 6 (Appendix A.2), page 15; summarized in Section 4.2, page 7

### Metric
Per-call LSE latency in ms (lower is better) and FuseLSE speedup; single reported values with no error bars or seed spread

### Comparison
FuseLSE vs. torch.compile(torch.logsumexp), JAX/XLA jax.nn.logsumexp, and eager torch.logsumexp, at the same shape on the same GPU, compile time excluded

### Falsification Criterion
On any of V100, H100 or H200 at (512, 128,256) float32, FuseLSE is less than ~1.5x faster than torch.compile or JAX/XLA (compile time excluded), or less than ~4x faster than eager torch.logsumexp.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x263 at 0x1CBE011C0E0>

### Image Kind
table

### Caption
Table 6: LSE latency (ms) at (B, N) = (512, 128,256), excluding compilation; FuseLSE speedup in parentheses. –: toolchain does not support B300.

### Arxiv Url
https://arxiv.org/abs/2610.33647

### Openreview Url
https://openreview.net/forum?id=Xz4CvAU4eg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.33647

###  Split
train

---
