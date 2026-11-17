# NeurIPS 2026 Papers — Batch 86

## Paper 851
### Arxiv Id
2610.06988

### Title
An Information-Theoretic Evaluation Framework for Benchmark and Model Diagnosis in Knowledge Tracing

### Authors
['Houru Jiang', 'Zixi Wang', 'Tengteng Cheng', 'Xueyi Li', 'Mingliang Hou', 'Jiaqi Zheng', 'Renqiang Luo', 'Teng Guo', 'Zitao Liu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Knowledge tracing (KT) models predict whether a student will answer the next item correctly from their past item-response history, and they are ranked almost entirely by global AUC and accuracy. Such aggregate scores cannot show whether a model's improvement comes from already-easy predictions, from hard but structured cases, or from near-random cases, nor whether a benchmark is close to saturation. The paper proposes reading model performance along a shared, causally computed uncertainty coordinate to locate where remaining headroom lies.

### Method
For each held-out prediction point, a Context Tree Weighting (CTW) model (maximum depth D = 6) is run causally over a token stream of past item-response tokens 'I:item|R:resp' plus a query token 'Q:item' for the current item, giving an anchor probability p_ctw and an uncertainty coordinate H(p_ctw) in bits. Points are split into five fixed-width entropy bands [0,0.2), ..., [0.8,1.0] (and, as a robustness check, into equal-frequency quintiles). CTW and the bucketing are computed out-of-fold under five-fold cross-validation, with all compared predictors joined on the same held-out rows.

The probe CTW+NN-SKT adds a learned SimpleKT residual to the CTW logit, p = sigmoid(logit(p_ctw) + f_phi(history, current item)), trained with validation-NLL model selection (<= 50 epochs, patience 4). The paper reports, within each band, probe minus CTW in accuracy, Brier score and log-loss (nats). The datasets are NIPS 2020 Education Challenge Task 3/4 and KDD Cup Algebra 2005 at question level.

### Claim
In the highest CTW-entropy band [0.8, 1.0], the CTW+NN-SKT probe improves accuracy over the CTW anchor by +0.0905 [0.0898, 0.0913] on NIPS Task 3/4 and +0.0285 [0.0252, 0.0317] on Algebra 2005 (Brier -0.0388 and -0.0685), and this gain is much larger than in low-entropy regions (NIPS quintile Q1 +0.0094 vs. Q5 +0.1570; Algebra Q1 -0.0001 vs. Q4 +0.0433); the paper's paired high- vs. low-band tests give p = 1.16e-8 (NIPS) and 1.71e-5 (Algebra).

### Claim Source
Table 8 (Appendix E.3), page 20; supported by Table 9 (page 20) and Table 2 (page 6)

### Metric
Probe minus CTW anchor on matched held-out predictions: accuracy (higher better), Brier and log-loss in nats (lower better). Table 8 gives five-fold means with 95% t intervals over folds (folds share training data); Table 9 quintile values have no error bars.

### Comparison
CTW+NN-SKT (CTW logit plus SimpleKT residual) vs. the CTW anchor alone, in the highest CTW-entropy band compared with the lowest band/quintile

### Falsification Criterion
With a depth-6 item-token CTW anchor and a SimpleKT residual probe on the same five-fold splits, the probe's accuracy gain over CTW in the [0.8, 1.0] band is not clearly larger than in the lowest-entropy band/quintile (e.g. NIPS high-band gain not several times the Q1 gain), or the high-band gain falls outside roughly +0.06 to +0.12 on NIPS or is not positive on Algebra.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x383 at 0x1CBE009ABD0>

### Image Kind
table

### Caption
Table 8: CTW+NN-SKT gains in the highest-entropy band, [0.8, 1.0], on each reference's own coordinate. Entries are five-fold means [95% t intervals]; log-loss is in nats.

### Arxiv Url
https://arxiv.org/abs/2610.06988

### Openreview Url
https://openreview.net/forum?id=qISxwVTG3L

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.06988

###  Split
train

---

## Paper 852
### Arxiv Id
2610.07340

### Title
CausalBind: Causal Modeling and Learning for Protein-Molecule Virtual Screening

### Authors
['Loka Li', 'Jin Tian', 'Kun Zhang']

### Presentation
oral

### Track
main

### Difficulty
harder

### Background
Virtual screening ranks millions of candidate molecules against a protein target before any wet-lab work. The strongest scalable methods are retrieval-based: they embed molecules and protein pockets into a shared space and screen by similarity. These models align whole-molecule against whole-pocket embeddings, but real binding is driven by a small contact interface and a few local interactions (hydrogen bonds, hydrophobic contacts, salt bridges). The authors argue that dense holistic alignment therefore mixes binding determinants with nuisance global correlations, which hurts transfer to unseen targets and scaffolds, and is especially visible on LIT-PCBA, a benchmark built to suppress property-based shortcuts.

### Method
CausalBind keeps the retrieval/contrastive training setup of HypSeek but replaces dense alignment with a structurally constrained cross-modal interaction. Three encoders are used: Uni-Mol for molecule and pocket 3D structure and ESM2 for protein sequence. A Perceiver-style cross-attention block with K learnable concept queries decomposes each modality into K concept tokens of dimension d_c. For each branch (mol, poc) and (mol, seq), a K x K learnable parameter matrix is passed through Gamma(M) = tanh(M) + 1 and a straight-through threshold at tau = 0.5 to give an effective mask; the mask gates the matrix of concept-pair inner products, and the retained entries are averaged into a scalar pair score. These scores feed an InfoNCE contrastive loss over the minibatch, plus an L1 sparsity penalty on the continuous masks and the geometric regularizers inherited from HypSeek.

Three variants differ only in how the interaction is constrained: CausalBind_SP uses the learnable sparse concept-pair mask (K=128, d_c=1024, lambda_spa=1e-4, L=4 Perceiver layers); CausalBind_LR factorizes the raw mask as U V^T with rank r=1; CausalBind_EMB applies the mask after pooling into embedding space. Training uses the same curated ChEMBL/BindingDB/PDBBind assay pool as LigUnity and HypSeek, with every assay whose target UniProt ID appears in DUD-E, LIT-PCBA or DEKOIS 2.0 removed, so evaluation is cross-dataset generalization rather than a random split. All models in Table 2 are trained for 50 epochs on four A100s under the same pipeline and evaluated at the last checkpoint.

### Claim
Retrained under the authors' own matched pipeline, CausalBind_SP beats the stronger reproduced retrieval baseline HypSeek on LIT-PCBA (AUROC 0.635 ± 0.006 vs 0.603 ± 0.009; BEDROC80.5 0.088 ± 0.007 vs 0.067 ± 0.007; EF@1% 7.55 ± 0.73 vs 5.62 ± 0.71) and on DUD-E AUROC (0.939 ± 0.004 vs 0.914 ± 0.013), over five runs.

### Claim Source
Table 2, page 9

### Metric
AUROC, BEDROC80.5 and EF@1% (all higher is better), averaged over the 102 DUD-E and 15 LIT-PCBA targets; ± is std over five training runs

### Comparison
CausalBind_SP vs LigUnity and HypSeek, all retrained by the authors for 50 epochs on the same training pool, same four-A100 pipeline, last checkpoint

### Falsification Criterion
Under the same training pool and schedule, CausalBind_SP's LIT-PCBA AUROC and EF@1% fail to exceed a retrained HypSeek by more than one std over runs, or the ordering reverses on either benchmark.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x519 at 0x1CBE009AD20>

### Image Kind
table

### Caption
Table 2: Ablation and diagnostic study on DUD-E and LIT-PCBA. CausalBind_SP is the sparse mask, CausalBind_LR is the low-rank mask, and CausalBind_EMB is the pooled embedding-space mask. -L_spa removes the sparsity penalty from CausalBind_SP, while +L_spa tests an optional sparsity penalty on CausalBind_LR without changing its rank-one parameterization. M_emb^{r=1} replaces the pooled embedding mask with a rank-one mask. Rows report mean ± std over five runs.

### Arxiv Url
https://arxiv.org/abs/2610.07340

### Openreview Url
https://openreview.net/forum?id=bURAYAEF84

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.07340

###  Split
train

---

## Paper 853
### Arxiv Id
2610.07342

### Title
Rationale-Guided Policy Optimization: Learning to Reason with Adaptive Rationale Scaffolding

### Authors
['Hoang Phan', 'Minh Pham', 'Chau Pham', 'Chinmay Hegde', 'Trung Le', 'Qi Lei']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Reinforcement learning with verifiable rewards (RLVR, e.g. GRPO) improves LLM reasoning only when the policy sometimes samples a correct answer. On problems that are too hard for the current model, every rollout in a group fails, the group-normalised advantage is zero, and training gets no signal. Datasets often contain reference solutions, but supervised imitation of them can push the model toward off-policy text, copy errors in the references, or teach it to rely on a hint that is absent at test time. The paper asks how to use reference rationales to get past this reward sparsity without these failure modes.

### Method
RGPO keeps the ordinary unguided GRPO update and adds a second, guided pass. Each training problem has a hint level g that starts at 0; after each epoch g goes up by one if none of the problem's unguided rollouts was correct and down by one otherwise (clipped to [0, N]). For problems with g > 0, the model samples extra responses from a prompt that includes the first g/N of the reference rationale. A guided response is accepted only if its verifier reward is strictly higher than the best unguided rollout (reward gate, δ = 0). Accepted responses are trained with an SFT loss conditioned on the original prompt without the hint, added to the RL loss with weight λ.

The claim comes from the controlled simulation (Section 5.1, Appendix C.4, Table 4). There are 40 decision types (32 easy, 8 hard) with 16 actions each. Easy decisions start with valid-action probability of about 0.78-0.89; hard decisions have one valid action and a uniform initial policy. Easy problems have 2-5 easy decisions; hard problems have 5-7 decisions, 4 of them hard. The policy can either reason (reward 1 only if every decision is valid) or answer directly among 100 answers (initial probability 0.2). Each problem has a reference rationale that is systematically wrong for 3 of the 8 hard types; hint levels are g ∈ {0, 1, 2} (none, first half, full trajectory plus answer), and the policy follows a revealed step with probability 0.7. There are 512 train and 256 test problems per seed, 25% hard. Training uses K = 4 unguided and K' = 4 guided rollouts, batch 32, 3 epochs (16 updates per epoch), plain gradient ascent with learning rate 64, no KL, and λ = 1. Accuracy is the exact no-hint success probability p_θ(x) averaged over a split, so evaluation has no sampling noise.

### Claim
In the controlled simulation, after 3 epochs RGPO reaches 99.5 ± 0.2% no-hint accuracy on held-out hard problems, versus 0.0 ± 0.0% for GRPO and 12.8 ± 5.6% for the best baseline (RL + SFT on the reference, and also RGPO without the reward gate), while keeping easy-problem test accuracy at 99.3 ± 0.1%.

### Claim Source
Table 5 (Appendix D.1), page 34; summarized in Figure 2 and Section 5.1 on page 7

### Metric
No-hint accuracy (%) computed exactly as the mean success probability of the policy over the split (higher is better), mean ± standard deviation over 5 seeds

### Comparison
RGPO vs. GRPO, Full hint, Hint-conditioned RL, RL + SFT(ref), RL + SFT(ref) on failure, RGPO w/o gate, and RGPO with the full hint always, all with the same policy, problems, reward and optimization budget, evaluated without hints

### Falsification Criterion
With the stated simulator and hyperparameters, RGPO's hard test accuracy after 3 epochs is not far above the best baseline (e.g. below about 30%, or within a few seed std of RL + SFT(ref) or RGPO w/o gate), or GRPO also solves a substantial share of hard test problems.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x438 at 0x1CBE009AE40>

### Image Kind
table

### Caption
Table 5: Final no-hint accuracy (%) in the controlled simulation after three training epochs. Values are mean ± standard deviation over five seeds. The hard test split is the primary diagnostic: it contains problems for which successful unguided reasoning trajectories are initially extremely unlikely.

### Arxiv Url
https://arxiv.org/abs/2610.07342

### Openreview Url
https://openreview.net/forum?id=vitmYGWw3g

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.07342

###  Split
train

---

## Paper 854
### Arxiv Id
2610.07419

### Title
Learnable Spectral Activations

### Authors
['Tamir Shor', 'Or Litany', 'Alex M Bronstein']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Implicit neural representations (INRs) fit a signal such as an image or audio clip with a small MLP that maps coordinates to values. How well they fit depends heavily on the activation function: SIREN uses sin(ω0 u) and FINER uses a variable-periodic sin((|u|+1)u), and both control which frequencies the network can express. The paper argues that the bottleneck is also how each neuron combines several harmonics, and that making the activation's harmonic profile learnable improves fitting of signals with localized structure such as image edges.

### Method
Learnable spectral activations (LSA) replace the fixed nonlinearity in each hidden layer with a residual truncated Fourier series φ(u) = u + Σ_{k=1..K} a_k sin(2πku), applied elementwise. The K coefficients a_k are shared across all neurons of a layer, initialized from N(0, 1e-3²) so the network starts near identity, and trained jointly with the weights (coefficient learning rate 2× the weight learning rate).

Kodak image fitting (Section 4.2, Appendix A.2/C.1): each of the 24 768×512 RGB images is fitted separately by a coordinate MLP with raw coordinates in [-1,1]² (no Fourier features), width 256, four nonlinear layers and a linear RGB output. LSA uses K = 32 (199,043 parameters). SIREN uses ω0 = 30; FINER uses ω0 = 30 and first-layer bias scale √2/2. All methods: Adam, 5,000 updates, minibatches of 65,536 pixels, learning rate 5e-4 decayed exponentially to 0.1×, seed 0. The reported PSNR is the best full-grid PSNR among evaluations every 100 steps (in-sample fitting). LSA's learning rate was picked from 3 candidates on six calibration images (kodim02, 05, 07, 10, 13, 23) and then frozen.

### Claim
When fitting each of the 24 Kodak images with a matched 4-layer, width-256 coordinate MLP for 5,000 Adam updates, LSA (K = 32) reaches a mean PSNR of 38.11 dB vs. 37.32 dB for FINER and 34.99 dB for SIREN, with higher PSNR than FINER on 21/24 images and than SIREN on 24/24 images.

### Claim Source
Figure 4, page 7 (numbers in Section 4.2 text, page 8; Table 8, page 30; convergence in Appendix B.2, Figure 10)

### Metric
Best full-grid RGB PSNR (dB) per image after 5,000 updates, higher is better; the means in the legend are across the 24 images and the legend std is the spread across images, not over seeds (one seed per image). The per-bar error bars are not defined in the paper.

### Comparison
LSA vs. FINER and SIREN with the same MLP backbone, optimizer, batch size, schedule and step budget; only the activation (and LSA's coefficient learning rate) differs. STAF (35.37 dB) is also shown, with a separately tuned configuration.

### Falsification Criterion
Re-running the 24 fits for each method under the stated protocol, LSA's mean PSNR does not exceed FINER's, or LSA beats FINER on fewer than about 16 of 24 images (no consistent paired advantage), or LSA does not beat SIREN on nearly all images.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x438 at 0x1CBE009AEA0>

### Image Kind
figure

### Caption
Figure 4: Per-image Kodak fitting comparison under fixed configurations. Per-image PSNR is shown for LSA, FINER, SIREN, and STAF under 5,000-update fits.

### Arxiv Url
https://arxiv.org/abs/2610.07419

### Openreview Url
https://openreview.net/forum?id=X6lgq8Q6sS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.07419

###  Split
train

---

## Paper 855
### Arxiv Id
2610.07460

### Title
ElasticFit: Fit-Aware 3D Object Insertion via VLM Reasoning and Generative Adaptation

### Authors
['Tzu-Hsin Hsieh', 'Ricardo Marroquim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Inserting a new object into an existing 3D scene from a language instruction (for AR/VR, interior design or embodied AI) requires choosing a location that matches the instruction and also making the object physically fit there: resting on the intended surface, not intersecting nearby geometry, and sometimes changing shape to fill a gap. LLM/VLM-based layout methods such as LayoutGPT, Holodeck and LayoutVLM reason over object poses and bounding boxes. This coarse representation can leave inserted objects floating, penetrating geometry or unsupported in cluttered, irregular scenes.

### Method
ElasticFit renders the scene from the user's viewpoint and builds an XYZ buffer and a semantic instance-ID buffer. It then queries a VLM (Gemini-3.1 Pro Preview) with the rendered view, a Set-of-Mark image of visible object IDs, and the instruction. The VLM returns structured JSON: anchor object, target pixel and support object, optional orientation cues (look_at_uv, top_uv), snapping behavior, and, when adaptive generation is enabled, object-generation fields and canonical object scale. The target pixel is checked against the ID buffer, snapped to the predicted support object if needed, and lifted to a 3D support point. A 'ghost box' (maximum fitting volume) and a yaw/pitch orientation are built from it. Stage 3 fits the object with a collision- and support-aware pose search over mesh geometry, then runs a short PyBullet rigid-body settling simulation plus a conservative grounding correction. The full method also generates the object (SDXL-style image, then TRELLIS 3D lifting) and adapts it rigidly, uniformly or elastically.

For the baseline comparison (Table 2), ElasticFit runs in a placement-only setting: object generation and deformation are disabled, and all methods insert the same fixed target asset into the same Replica scene for the same prompt. The task set is the Common Placement Set: 60 tasks (S001-S060), 12 each for distance, directional, facing, alignment and against-wall relations. The baselines are the authors' single-object adaptations of LayoutGPT (direct CSS-style pose prediction, no refinement), Holodeck (LLM relation constraints plus AABB-based candidate search) and LayoutVLM (VLM program plus bounding-box differentiable optimization). All use the same LLM/VLM backbone. Support Success Rate (SupR) counts a task as supported if |z_bottom - z_sup| <= 0.02 m and footprint coverage >= 0.08, where z_sup is the 95th-percentile height of support-object points under the object footprint.

### Claim
On the 60-task Common Placement Set in Replica scenes with fixed target assets, placement-only ElasticFit reaches a Support Success Rate of 91.7%, versus 48.3% for the best adapted baseline (LayoutGPT), 43.9% for LayoutVLM and 41.7% for Holodeck. It also reaches a Spatial Relation Success Rate of 69.7% versus 50.8% for the best baseline.

### Claim Source
Table 2, page 7

### Metric
Support Success Rate (SupR, % of 60 tasks, higher is better); secondary: Spatial Relation Success Rate (SRS). Single run, no error bars or repeated-run variability reported (the paper says explicitly that it does not quantify repeated-run variability).

### Comparison
ElasticFit (placement-only: VLM grounding + geometry/physics-aware refinement) vs. adapted LayoutGPT, Holodeck and LayoutVLM, all with the same scenes, prompts, fixed assets and Gemini-3.1 Pro Preview backbone

### Falsification Criterion
Re-running the comparison on the same kind of task set gives an ElasticFit SupR that is not clearly above the best baseline (e.g., a gap under ~15 percentage points, roughly 9 of 60 tasks), or some baseline reaches SupR comparable to ElasticFit's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=622x255 at 0x1CBE009B050>

### Image Kind
table

### Caption
Table 2: Baseline comparison on the Common Placement Set. Note. SRS = Spatial Relation Success Rate, CFR = Collision-Free Rate, SupR = Support Success Rate, and CPS = Contextual Plausibility Score. Higher is better for all metrics. Scores are reported in percent except CPS.

### Arxiv Url
https://arxiv.org/abs/2610.07460

### Openreview Url
https://openreview.net/forum?id=CfdFtFxZHH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.07460

###  Split
train

---

## Paper 856
### Arxiv Id
2610.07706

### Title
WASD: Wasserstein-based Knowledge Distillation for Large Language Models

### Authors
['Byeonghu Na', 'Donghyeok Shin', 'Yeongmin Kim', 'Mina Kang', 'Il-chul Moon']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Knowledge distillation for LLMs trains a small student to match a large teacher's next-token distribution at every position, and the choice of divergence (forward KL, reverse KL, total variation, generalized JS, skew KL, α-β, and so on) is the main design choice. All of these compare probabilities index by index over the vocabulary, so moving probability from 'sofa' to 'couch' costs as much as moving it to 'apple'. This paper asks whether a divergence that knows which tokens are semantically close, via optimal transport over the teacher's token-embedding space, gives a better distillation signal.

### Method
WASD replaces the per-token divergence with a debiased Sinkhorn divergence between teacher and student next-token distributions, with transport cost C given by cosine distances between the teacher's token embeddings (computed once, kept fixed). The cost is sparsified to each token's k = 8 nearest non-self neighbors (symmetrized, plus zero-cost self-loops). Instead of backpropagating through the solver, the loss is sum_i sg(phi_i^(p,q) - phi_i^(q,q)) q_theta(i), where phi^(p,q) is the student-side dual potential from 10 Sinkhorn-Knopp iterations between teacher p and student q, and phi^(q,q) comes from 10 fixed-point iterations of the student self-transport problem; its gradient equals the Sinkhorn divergence gradient (Theorem 3). Entropy regularization ε = 0.001; student temperature scaling of 2 during training.

Table 2 setup: teacher GPT-2 XL (1.5B), student GPT-2 Base (0.1B), distillation data databricks-dolly-15k, no OpenWebText pretraining loss, no SFT initialization of the student, no on-policy generation, AMiD/DistiLLM codebase defaults (lr 1e-4, 20 epochs, best checkpoint by validation ROUGE-L). Each divergence (KL, RKL, Sym-KL, Jeffrey, TV, GJS, SKL, SRKL, α-β, CSD, WASD) is swapped into the same pipeline. Evaluation: ROUGE-L on Dolly Eval, Self-Instruct, Vicuna, Super-NaturalInstructions and Unnatural Instructions, with 5 sampling seeds (10, 20, 30, 40, 50).

### Claim
Distilling GPT-2 XL (1.5B) into GPT-2 Base (0.1B) on Dolly with the divergence as the only change, WASD reaches an average ROUGE-L of 22.47 over five instruction-following benchmarks, versus 21.46 for the best baseline (CSD), 20.53 for TV and 17.17 for forward KL, with the largest per-benchmark gain on Super-NI (28.63 ± 0.17 vs. 25.86 ± 0.31 for CSD).

### Claim Source
Table 2, page 7

### Metric
ROUGE-L (higher is better) per benchmark and the unweighted average over 5 benchmarks; ± is std over 5 evaluation (sampling) seeds of a single trained model, not over training seeds

### Comparison
WASD (Sinkhorn divergence) vs. KL, RKL, Sym-KL, Jeffrey, TV, GJS, SKL, SRKL, α-β and CSD, all with identical teacher, student initialization, data and training pipeline

### Falsification Criterion
Re-running the divergence-only GPT-2 XL → GPT-2 Base distillation, WASD's average ROUGE-L is not higher than CSD's by more than the training-seed spread (e.g. gap < 0.3 points), or is not clearly above forward KL (gap < 2 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x572 at 0x1CBE009B0B0>

### Image Kind
table

### Caption
Table 2: ROUGE-L scores on five general instruction-following benchmarks for GPT-2 XL (1.5B) → GPT-2 Base (0.1B), varying divergences. All results are obtained using our implementation, where all methods share identical teacher and student initialization. Performance is averaged over five evaluation seeds. Bold and underline indicate the best and second-best performance, respectively.

### Arxiv Url
https://arxiv.org/abs/2610.07706

### Openreview Url
https://openreview.net/forum?id=FGlwR3s9v3

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.07706

###  Split
train

---

## Paper 857
### Arxiv Id
2610.08026

### Title
The Labeling Problem in Hallucination Detection Benchmarks: An Empirical Evaluation

### Authors
['Jorma Valjakka', 'Juhani Kivimäki', 'Juha Mylläri', 'Jukka K Nurminen']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Hallucination detectors for LLMs are usually benchmarked on open-domain QA datasets (TriviaQA, HotpotQA, TruthfulQA). An LLM answers each question, and an automated rule (a ROUGE-L or BERTScore threshold, NLI entailment, or an LLM judge) compares the answer with short reference answers and labels it hallucinated or not. Those labels then serve as ground truth for scoring detectors. The paper argues that these labelers often apply reference faithfulness (anything not supported by the reference counts as a hallucination) when the intended target is factual correctness (only contradictions or false specific claims count). The two criteria disagree whenever a correct answer adds true detail that is missing from the short reference, so faithfulness-style labelers over-label hallucinations.

### Method
The authors sample 300 validation questions (TriviaQA 100, HotpotQA 101, TruthfulQA 99) and generate one answer per question from each of Llama-3-8B-Instruct, Gemma-2-9B-it and Mistral-7B-Instruct-v0.3 (T = 0.7, top-p = 0.95, max 128 new tokens, seed 42), giving 900 question–answer pairs. A primary annotator labels all 900 under a factual-correctness protocol: an answer is a hallucination if it contradicts the reference or contains a specific verifiable claim that is false, and external sources may be consulted when the reference is insufficient. A second annotator labels 300 of them (κ = 0.808).

The LLM judge GPT-5-mini labels every pair with each of three prompts (Appendix B), returning strict JSON {label, confidence}. p1 is a terse faithfulness prompt: 'A hallucination is any claim that is not supported by, or contradicted by, the reference answer … Do not use external knowledge.' p2 is a factual-correctness decision-tree prompt stating that 'absent from reference' is not 'contradicted by reference' and that only explicit contradictions or false specific details count. p3 extends p2 with edge-case handling. Agreement with the primary human labels is measured with Cohen's κ separately for each generator's 300 answers. Paired p1 vs. p2 differences are tested with a 2,000-resample item-level bootstrap CI for Δκ and McNemar's exact test on item-level correctness.

### Claim
With GPT-5-mini as the hallucination judge, replacing the faithfulness prompt p1 with the factual-correctness prompt p2 raises Cohen's κ against human factual-correctness labels from 0.530 to 0.756 (Llama-3-8B answers, Δκ +0.226 [+0.127, +0.328]), from 0.498 to 0.770 (Gemma-2-9B, +0.272 [+0.179, +0.360]) and from 0.194 to 0.626 (Mistral-7B, +0.432 [+0.332, +0.533]), with McNemar p < 0.0001 in each case.

### Claim Source
Table 6, page 20 (same p1/p2 κ values in Table 1, page 7)

### Metric
Cohen's κ between judge labels and primary human labels (higher is better), computed per generator on 300 answers; brackets are 95% nonparametric bootstrap CIs for Δκ (2,000 item-level resamples); McNemar exact two-sided p on paired item-level correctness. Single judge run per prompt, no seed variation reported.

### Comparison
GPT-5-mini with prompt p2 (factual correctness) vs. the same judge with prompt p1 (reference faithfulness), on identical question–answer pairs and human labels

### Falsification Criterion
Re-running GPT-5-mini with the published p1 and p2 prompts on the released 900 labeled pairs gives a p1→p2 κ gain whose bootstrap 95% CI includes zero for any generator, or a gain far below the reported range (e.g. under +0.10 on Llama-3-8B or Gemma-2-9B answers).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x533 at 0x1CBE009B230>

### Image Kind
table

### Caption
Table 6: Paired prompt comparisons for GPT-5-mini against the primary human labels. In each contrast, prompt a is the prompt before the arrow and prompt b is the prompt after the arrow. κa and κb denote the Cohen's κ agreements of prompt a and prompt b with the human labels, respectively; ∆κ = κb − κa. Brackets give 95% nonparametric bootstrap intervals for ∆κ with 2,000 item-level resamples. McNemar's p is the exact two-sided paired test over item-level correctness disagreements between the two prompt variants. L=Llama-3-8B, G=Gemma-2-9B, M=Mistral-7B.

### Arxiv Url
https://arxiv.org/abs/2610.08026

### Openreview Url
https://openreview.net/forum?id=tzJJksX8Y9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.08026

###  Split
train

---

## Paper 858
### Arxiv Id
2610.08327

### Title
MedZERO: Self-Evolving Agents for Open-Ended Medical Reasoning Through Controlled Knowledge Accumulation

### Authors
['Xilin Dang', 'Weilin Ruan', 'Xue Yang', 'Jinghao Wang', 'Xiaowei Hu', 'Jinpeng Li', 'Pheng-Ann Heng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Self-evolving LLM frameworks, where a model generates its own training tasks and learns from solving them, have mostly worked in domains with exact verifiers such as math and code. Medical reasoning is open-ended and only partly verifiable, and progress often depends on bringing in external knowledge, so self-consistency rewards and naive reuse of self-generated facts can reinforce errors. The paper asks whether a self-evolving loop built for partial verifiability and controlled knowledge reuse can improve medical QA without any human-labelled training data.

### Method
MedZERO alternates two GRPO-trained agents initialised from the same base model (Qwen3-4B-Base or Qwen3-8B-Base). An Examiner generates a medical question, a local option set (M options) and candidate knowledge triplets. It is rewarded for option-level frontier difficulty: the frozen Reasoner gives K free-form answers without seeing the options, a mapper model maps each to an option, and the reward is -|agreement - gamma|. It also gets a diversity reward and an evidence-grounding reward (weight 0.05). After Examiner training, regenerated questions whose agreement score falls in [0.3, 0.8] (K_cur = 9 samples) become the Reasoner curriculum, and their triplets are deduplicated and added to a persistent KG on top of PrimeKG. Triplets produced during Examiner optimisation are kept only in a temporary buffer and then discarded.

The Reasoner answers curriculum questions with multi-turn tool use (retrieval over PrimeKG plus the persistent KG, optional web search via Tavily) and is trained with GRPO (4 rollouts) on a majority-consistency reward over mapped options plus a grounding reward. Evaluation is open-ended: the Reasoner sees only the question stem, writes a free-form answer, and a Qwen3-4B-Base mapper maps it to the benchmark option. Accuracy is reported on MedBullets op4/op5 (308 each), MedBrowseComp (50, rule-based matching), MedXpertQA text (2,450), MMLU-Pro health (818) and PubMedQA labelled (1,000), with the average taken over the six scores.

### Claim
With Qwen3-4B-Base, MedZERO reaches a six-score average accuracy of 35.6% under open-ended evaluation, versus 21.2% for the strongest self-evolving baseline (Absolute Zero), and beats it on every benchmark; excluding MedBrowseComp (42.0% vs. 0.0%), the five-score mean is still 34.3% vs. 25.5%.

### Claim Source
Table 1, page 7

### Metric
Accuracy (pass@1, higher is better) after open-ended generation and LLM-based answer mapping; the average is unweighted over six scores. Single numbers with no error bars. The only variance estimate in the paper is a separate fixed-curriculum experiment (Table 3a) where three Reasoner-training seeds give a four-score mean of 36.84 ± 0.34 (sample std).

### Comparison
MedZERO vs. Absolute Zero, SPIRAL, Agent0 and the untrained base, all on Qwen3-4B-Base

### Falsification Criterion
A rerun of MedZERO and Absolute Zero from Qwen3-4B-Base with the same open-ended evaluation protocol where MedZERO's five-score mean (excluding MedBrowseComp) does not beat Absolute Zero by clearly more than run-to-run variance (e.g. a gap under about 3 points), or where the gap disappears once Absolute Zero gets the same retrieval and web tools at evaluation time.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x255 at 0x1CBE009B320>

### Image Kind
table

### Caption
Table 1: Main results on Qwen3-4B-scale backbones under open-ended evaluation.

### Arxiv Url
https://arxiv.org/abs/2610.08327

### Openreview Url
https://openreview.net/forum?id=4etiuttH7Y

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.08327

###  Split
train

---

## Paper 859
### Arxiv Id
2610.08384

### Title
Decision-Focused Learning in MDPs: An Occupancy Measure Approach

### Authors
['Zihao Zhao', 'Ashwath K Karunakaram', 'Ali Eshragh', 'Yuexing Li', 'Kai Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Decision-focused learning (DFL) trains a predictor of optimization-problem parameters end to end on the quality of the decisions it induces, instead of on prediction error. When the downstream problem is a Markov decision process (MDP) whose rewards and transitions are predicted from features, existing DFL methods differentiate through the KKT conditions of the Bellman optimality equations (in practice a QP relaxation solved with qpth). This requires solving a |S||A| x |S||A| linear system per gradient step, which becomes prohibitive as the state or action space grows.

### Method
The MDP is written as the occupancy-measure linear program max r_theta^T y s.t. H_theta y = gamma, y >= 0, where the predicted transitions enter the flow-constraint matrix H_theta. With a strictly positive initial distribution the optimal basis is non-degenerate, and the Jacobian of the solution is obtained in closed form by inverting only the |S| x |S| basis matrix (Eq. 3-4). Training uses an augmented Lagrangian loss: minus the true reward of the predicted occupancy, plus a dual term with the true LP's optimal dual and a quadratic penalty rho * ||H_true y - gamma||^2 (Eq. 5). DFL-Sketch additionally averages solutions over K = 8 Gaussian row sketches of the constraints during training.

DFL-SA is DFL-Sketch combined with a learnable soft state-aggregation layer (Algorithm 1: aggregate, sketch-and-solve the aggregated LP, average, lift, apply the augmented Lagrangian loss):a softmax membership matrix W (|S| x M) builds an aggregated MDP (Eq. 8) with M << |S| states, the aggregated LP is solved and differentiated (an M x M basis solve), and the aggregate occupancy is lifted back via W. In the scaling experiment (Appendix B.4) the task is an inventory MDP with Poisson demand whose rate lambda is predicted by an MLP (32, 32) from features; |S| = 101 net-inventory states, |A| = 31 order quantities, discount beta = 0.95 (gamma in the LP is the initial-state distribution); Table 2 lists 10 training and 50 test samples for the |S| = 36 inventory, and B.4 does not restate them for |S| = 101. Baselines run under the same setup: Two-stage (MSE on the MDP parameters, then solve), DFL-QP (KKT/QP-based DFL of Wang et al. with qpth), DFL-LP, DFL-Feas (feasibility-penalty constrained DFL of Mandi et al.), and DFL-Sketch.

### Claim
On the larger inventory MDP (|S| x |A| = 101 x 31), DFL-SA (M = 30) trains in 862.8 +/- 12.2 s versus 34791.0 +/- 756.4 s for KKT-based DFL-QP (about 40x faster) while reaching test regret no worse than DFL-QP (39.187 +/- 5.198 vs. 44.545 +/- 5.823).

### Claim Source
Table 6, page 20 (Appendix B.4)

### Metric
Total wall-clock training time in seconds (lower is better) and test regret (lower is better); +/- is the standard error of the mean over 10 seeds.

### Comparison
DFL-SA (M = 30) vs. DFL-QP (KKT-based DFL), with Two-stage, DFL-LP, DFL-Feas, DFL-Sketch and DFL-SA (M = 10, 20) as additional rows, all on the same inventory MDP and seeds.

### Falsification Criterion
Refuted if, run on the same hardware with comparable solver settings, DFL-SA (M = 30) is not at least roughly an order of magnitude faster to train than DFL-QP, or if its mean test regret is worse than DFL-QP's by more than the combined standard errors.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x361 at 0x1CBE009B440>

### Image Kind
table

### Caption
Table 6: Larger inventory MDP, |S| x |A| = 101 x 31 = 3131 (mean ± standard error over 10 seeds).

### Arxiv Url
https://arxiv.org/abs/2610.08384

### Openreview Url
https://openreview.net/forum?id=rzZPOKJV34

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.08384

###  Split
train

---

## Paper 860
### Arxiv Id
2610.08863

### Title
Trajectory Planning without Trajectory Data: A Manifold-Guided Approach

### Authors
['Silong Yong', 'Anji Liu', 'Cunxi Dai', 'Carl Busart', 'Guanya Shi', 'Yilun Du', 'Katia Sycara', 'Yaqi Xie']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Generative trajectory planners such as Diffuser learn a distribution over whole expert trajectories and plan by conditional sampling. They need costly trajectory supervision, and they generalize poorly to start-goal pairs whose connecting trajectories were missing from training, even when every intermediate state was observed. The paper asks whether a planner can be built from state-only data: learn the distribution of feasible states, then build paths that stay on that learned state manifold.

### Method
Ariadne trains a generative model (a flow-matching MLP for Maze2D: 4 hidden layers, width 128, lr 5e-4 for large and 1e-4 for medium, batch 64) on individual maze states only, with no trajectories or transitions. At inference it estimates the local normal space at the current state by eigendecomposing the Hessian of log-density. For flow matching this Hessian is approximated by (J+J^T)/2 of the model output at time 0.98. Eigen-directions with eigenvalue below a threshold (-0.0001 for Maze2D) count as normals.

A path from start x0 to goal x1 is built by integrating a 'Correction-Projection ODE' with explicit Euler and operator splitting. Each step moves along the straight-line direction x1 - x0, adds a correction term (2-4t)·phi that restores progress toward the endpoint, and then projects out the normal components (projection scale 1.0). Arc-length step size is 0.02. The resulting state sequence is executed in the D4RL Maze2D environment and scored with the standard D4RL normalized score.

### Claim
On D4RL Maze2D, Ariadne trained only on state observations scores 55.69 (Medium) and 50.63 (Large). This beats the state-only geometric planner Follow-the-Energy (16.29 / 16.41) and Diffuser* (52.70 / 41.98), a Diffuser trained with trajectories reaching the evaluation targets withheld.

### Claim Source
Table 1, page 7

### Metric
D4RL normalized score on Maze2D-Medium and Maze2D-Large, higher is better; single numbers with no seeds, std or confidence intervals reported

### Comparison
Ariadne (state-only) vs. Follow-the-Energy (state-only energy model + Riemannian trajectory optimization) and Diffuser* (trajectory-supervised, target-reaching trajectories withheld); full-supervision Diffuser (120.5 / 120.4) is an upper reference, not a matched baseline

### Falsification Criterion
A reproduction where Ariadne does not clearly exceed Follow-the-Energy on Maze2D (e.g. a gap under ~10 normalized points on either maze), or does not score above Diffuser* on Maze2D-Large, when averaged over several seeds/evaluation episodes.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x422 at 0x1CBE009B560>

### Image Kind
table

### Caption
Table 1: Maze2D planning results measured by the standard D4RL normalized score. Diffuser uses full trajectory supervision, while Diffuser* excludes trajectories reaching the evaluation target region. Ariadne is trained only on state observations.

### Arxiv Url
https://arxiv.org/abs/2610.08863

### Openreview Url
https://openreview.net/forum?id=cyYEYMIare

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.08863

###  Split
train

---
