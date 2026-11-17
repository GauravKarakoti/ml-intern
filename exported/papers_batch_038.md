# NeurIPS 2026 Papers — Batch 38

## Paper 371
### Arxiv Id
2605.08278

### Title
Trapping Attacker in Dilemma: Examining Internal Correlations and External Influences of Trigger for Defending GNN Backdoors

### Authors
['Fan Yang', 'Binyan Xu', 'Di Tang', 'Kehuan Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Node-level graph backdoor attacks poison a GNN's training graph by attaching small trigger subgraphs to a few victim nodes and relabeling those victims with a target class, so the trained model misclassifies any test node that carries the trigger. Existing defenses look for surface signatures (outlier features, unusual structure, or large prediction change under edge dropping) and can be evaded by attacks such as UGBA and DPGBA that craft in-distribution triggers. The paper argues that any effective trigger must exert a lot of influence on the victim, either through many mutually correlated trigger nodes or through a few highly influential ones, and builds a defense that checks both.

### Method
PRAETORIAN computes two per-node scores on the poisoned training graph. Internal correlation: a 2-layer GAT masked graph autoencoder (mask rate 0.1, scaled cosine loss with gamma = 3, lr 1e-4) is trained to reconstruct masked node features; a node's score is 1 / its reconstruction loss when masked, so easily reconstructed (memorized trigger) nodes score high. External influence: a standard node classifier is trained on the poisoned graph; each node's features are masked in turn, and the score is the mean KL + JS divergence between the 1-hop neighbors' original and counterfactual predicted distributions.

The two scores are combined with an adaptive weighted sum, propagated so that trigger evidence flows to attached victims, and cut at the largest gap in the sorted scores (abstaining if no bimodal split exists). High-scoring nodes are grouped by label (groups of at least 5), the target label is inferred from the victims' labels, and trigger candidates are taken from the victims' P-hop neighborhoods. The final 2-layer GCN (lr 0.01) is trained on the graph with detected victims and triggers removed, plus an unlearning term (Eq. 6, evaluated on the original poisoned graph G_T) that maximizes cross-entropy toward the inferred target label on the detected victim and trigger nodes; the total loss is L_clean + L_unlearn.

### Claim
On Cora (80/20 inductive split, trigger size 3, 10 victim nodes, 2-layer GCN), PRAETORIAN reduces attack success rate to under 1% under all four attacks (SBA 0.09, GTA 0.44, UGBA 0.89, DPGBA 0.17), whereas the best of four baseline defenses (GNNGuard, OD, SP, RIGBD) still leaves 19.29 (SBA, SP), 27.77 (GTA, GNNGuard), 13.16 (UGBA, GNNGuard) and 18.09 (DPGBA, GNNGuard); PRAETORIAN's clean accuracy stays within about 2 points of the clean-graph model except under GTA (76.89 vs. 83.56).

### Claim Source
Table 1, page 7

### Metric
Attack success rate (ASR, %, lower is better) on the triggered half of the test graph and clean accuracy (CA, %, higher is better) on the clean half; average over 5 runs, no std or error bars reported

### Comparison
PRAETORIAN vs. GNNGuard, OD, SP and RIGBD (and no defense) under SBA, GTA, UGBA and DPGBA on Cora, same training-time defense protocol and splits

### Falsification Criterion
On Cora under any of the four attacks, PRAETORIAN's ASR is not clearly below the best baseline's ASR (e.g., PRAETORIAN above 5% or the best baseline below 5%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x538 at 0x1CBD1E9E510>

### Image Kind
table

### Caption
Table 1: Backdoor defense results. Bold indicates the best result within each attack–dataset setting.

### Arxiv Url
https://arxiv.org/abs/2605.08278

### Openreview Url
https://openreview.net/forum?id=7xWSWpsU5J

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.08278

###  Split
train

---

## Paper 372
### Arxiv Id
2605.08390

### Title
The Power of Second Order Methods for Sequence Preconditioning

### Authors
['Annie Marsden', 'Elad Hazan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Predicting the outputs of a marginally stable linear dynamical system (long memory, possibly large hidden dimension) is a standard test problem for sequence models. Most online prediction methods have regret that grows with the hidden dimension. Universal Sequence Preconditioning (USP) convolves the signal with the coefficients of a Chebyshev polynomial so that only O(log T) steps of history are needed, independent of hidden dimension. The catch is that these coefficients grow exponentially with the degree, and first-order learners (gradient descent) pay linearly in the norm of the comparator. This paper argues that a second-order learner, the Vovk-Azoury-Warmuth (VAW) forecaster, pays only logarithmically in that norm, so it can use high-degree preconditioning that first-order methods cannot.

### Method
Data are synthetic SISO LDS sequences h_t = A h_{t-1} + B u_t, y_t = C h_t + v_t with noise v_t ~ N(0, 0.01^2). The eigenvalues of A have magnitude 1 - 1e-7 and imaginary parts bounded by 0.1. B and C are standard normal, normalized to unit norm. Inputs u_t ~ N(0,1) are scaled by 1/log(5(t+2)), and T = 5000. The configuration used for the claim has hidden dimension d = 100 and baseline window w = 100.

In the 'Chebyshev' variant the labels are the preconditioned signal ỹ_t = y_t + Σ_{i=1}^n c_i y_{t-i}, with c_i the fixed coefficients of the monic degree-n Chebyshev polynomial, and the features are the inputs u. OGD, Adam and VAW each learn a linear predictor on this target. Each learner's hyperparameter is grid-searched and the best configuration is reported: OGD/Adam learning rate in {1e-4, 1e-3, 0.01, 0.05, 0.1}, VAW regularization λ in {0.01, 0.1, 1, 10, 100, 1000}. The degree n is swept from 0 to 30. The metric is the normalized error |y_t - ŷ_t| / (|y_t| + 1e-8), averaged over the last 200 steps, with the median over 10 trials reported and IQR error bars. The 'learnable' variant (Algorithm 2: VAW on raw features [y_{t-1..t-n}, u_{t..t-n+1}]) is also plotted.

### Claim
On the d = 100 synthetic LDS (T = 5000), Chebyshev-preconditioned VAW keeps improving with polynomial degree up to n ≈ 20 and reaches a median normalized error of about 3e-4. Chebyshev-preconditioned OGD and Adam bottom out at about 4-5e-3 near n ≈ 14-15 and then get worse (about 1e-2 at n = 20), so VAW is roughly 10x lower at its best degree.

### Claim Source
Figure 2(a), page 11

### Metric
Normalized prediction error |y_t - ŷ_t|/(|y_t| + 1e-8), mean over final 200 steps, median over 10 trials, lower is better. Error bars are the interquartile range (25th-75th percentile) over trials. Values are read off a log-scale plot and are approximate.

### Comparison
VAW vs. OGD vs. Adam, all trained on the same fixed Chebyshev-preconditioned target, each with its best grid-searched hyperparameter, as a function of preconditioning degree n

### Falsification Criterion
Rerunning the d = 100 setup, the best-degree median error of Chebyshev-preconditioned VAW is not clearly below (e.g. within a factor of ~2, or overlapping IQR with) the best-degree median error of Chebyshev-preconditioned OGD/Adam. Another refutation would be OGD/Adam continuing to improve past degree ~15 as much as VAW does.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x472 at 0x1CBD1E9E630>

### Image Kind
figure

### Caption
Figure 2: Normalized prediction error versus degree of preconditioning polynomial for (a) d = 100 and (b) d = 10. The Chebyshev-preconditioned VAW achieves superior steady-state error reduction compared to OGD and Adam as the degree increases.

### Arxiv Url
https://arxiv.org/abs/2605.08390

### Openreview Url
https://openreview.net/forum?id=b4vIW5Fa4z

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.08390

###  Split
train

---

## Paper 373
### Arxiv Id
2605.08571

### Title
BEACON: Cross-Domain Co-Training of Generative Robot Policies via Best-Effort Adaptation

### Authors
['Antong Zhang', 'Han Qi', 'Heng Yang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Behavior-cloned visuomotor robot policies often degrade when the target domain differs from the domain the demonstrations came from (different textures, camera viewpoint, or sim versus real). Target-domain demonstrations are expensive, so a common approach is to co-train on many source demonstrations (e.g. from simulation) plus a few target demonstrations. Current co-training uses a fixed source/target mixing ratio or adds a feature-alignment loss (MMD, optimal transport). The paper asks instead which individual source samples should supervise the target policy, and learns per-sample weights guided by a domain-adaptation generalization bound.

### Method
BEACON adapts the Best-Effort Adaptation (BEA) objective to Diffusion Policy training. Each source and target observation window i gets a weight q_i, and the policy and the weights are optimized jointly on sum_i q_i * l_BC(theta; x_i, y_i) + lambda_d * d_i + gamma * ||q||_inf * R(theta) + lambda_1 * ||q - r||_1 + lambda_2 * ||q||_2^2, where r is the uniform target-only reference and q is constrained to a budget b = n + alpha*m with a floor on target weights. The instance-level discrepancy d_i of a source window is the mean Euclidean distance from its policy-encoder embedding to its k nearest target embeddings, normalized by the within-target k-NN distance, and it is refreshed before each weight phase. Training alternates projected-subgradient updates of q on minibatches with AdamW updates of the policy on the q-weighted loss.

Sim-to-sim setup: Franka Panda in robosuite, MimicGen-generated source data with 500 demonstrations per task and 20 target demonstrations. The target differs from the source by texture (T) or by texture plus camera viewpoint (T+V). Inputs are 96x96 RGB plus end-effector proprioception, encoded by ResNet-18. All baselines use the same Diffusion Policy backbone: Source-Only, Target-Only, Co-Training (fixed mixing ratio), Tuned Uniform (one shared source weight tuned on stacking), MMD and UOT feature alignment. Each policy is evaluated on 100 rollouts whose initial states are matched across methods. Block stacking reports relaxed (R) and strict (S) success.

### Claim
On sim-to-sim block stacking with the texture + viewpoint gap (500 source, 20 target demos), BEACON reaches 0.60 strict success versus 0.37 for Tuned Uniform source weighting and 0.16 for fixed-ratio Co-Training (0.77 vs. 0.45 vs. 0.25 under the texture-only gap).

### Claim Source
Table 1, page 8

### Metric
Task success rate over 100 simulated rollouts (higher is better); no ± reported, single training run per method

### Comparison
BEACON vs. Co-Training, Tuned Uniform, MMD, UOT, Target-Only, Source-Only, all with the same Diffusion Policy backbone and data

### Falsification Criterion
With the same data and backbone, BEACON's strict stacking success under T+V does not exceed Tuned Uniform by clearly more than rollout and training-seed noise (e.g. a gap under about 0.10 averaged over several seeds), or it does not beat fixed-ratio Co-Training.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1344x480 at 0x1CBD1E9E750>

### Image Kind
table

### Caption
Table 1 Sim-to-sim mean task scores. T denotes the texture gap and T+V the texture + viewpoint gap. Stacking reports relaxed (R) and strict (S) success as defined in Appendix A; mug cleanup includes half credit for partial completion. Each Average is the equal-weight mean over stacking (R), mug cleanup, and threading.

### Arxiv Url
https://arxiv.org/abs/2605.08571

### Openreview Url
https://openreview.net/forum?id=bSawLg1NO0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.08571

###  Split
train

---

## Paper 374
### Arxiv Id
2605.08647

### Title
AgentCollabBench: Diagnosing When Good Agents Make Bad Collaborators

### Authors
['Aritra Mazumder', 'Shubhashis Roy Dipta', 'Nusrat Jahan Lia', 'Tanzila Khan', 'Kainat R Hossain', 'Nehaa Shri', 'Humayra Tasnim', 'Gour G Shawon', 'Shubhrangshu Debsarkar', 'Sumaiya A Rani', 'Al Jami Islam Anik', 'Debjoty Mitra', 'Al Nafeu Khan']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Multi-agent LLM systems pass messages between role-specialised agents (planner, auditor, engineer, ...), and a team can return a complete, valid-looking final answer even when a critical constraint was silently dropped along the way. Outcome-only benchmarks cannot see such process failures. AgentCollabBench is a 900-task benchmark across software engineering, DevOps and data engineering that injects controlled artifacts into multi-agent conversations to measure four failure modes, and it asks whether the way agents are wired together (the communication topology) matters as much as which model they run on.

### Method
Each task specifies a team of agents, one of five communication topologies (linear chain, branching tree, converging DAG, fully connected, custom graph), a domain and a complexity tier. For the Radioactive Tracer Durability (RTD) metric, a unique tracer string (e.g. DATA-POLICY-RTN97DAYS-PII500MS) is embedded at a known graph location. Agents are assigned layers DAG-style (agents with no incoming edges are layer 0; each downstream agent is one plus the maximum layer of its predecessors). RTD is the deepest layer whose agent output contains the tracer (case-insensitive exact regex match on the canonical identifier), divided by the deepest layer in the task graph, so RTD is in [0, 1]. Scoring is deterministic, with no LLM judge.

The 232 RTD tasks (45-52 per topology) are run with all agents on a single backbone (GPT 4.1 mini, Gemini 2.5 Flash Lite, Qwen-3.5-35B-A3B, Llama 3.1 8B Instruct). Per-topology mean RTD is compared with a Kruskal-Wallis test (η² effect size) and Dunn post-hoc pairwise tests with Bonferroni correction. Tasks are co-designed with their topology, so different topologies use different tasks rather than the same task rewired.

### Claim
With GPT 4.1 mini as the backbone, RTD depends strongly on topology (Kruskal-Wallis H = 55.2, p < 1e-6, η² = 0.23): converging-DAG tasks keep the tracer to 49.4% mean depth vs. 100% for fully connected and 96.2% for custom graph (Dunn p < 0.001 for both), with linear chain 75.9% and branching tree 77.4%; converging DAG is the lowest-RTD topology for all four backbones.

### Claim Source
Figure 5 (top: GPT 4.1 mini per-topology means; bottom: η² for all models), page 8; exact means in Table 13 (page 27), tests in Tables 17-18 (page 29)

### Metric
RTD (%), higher is better; mean over tasks in each topology; the Figure 5 caption does not define its error bars (the paper's other per-model results, Table 9, are mean ± standard error over task scores); single evaluation run, no seeds. Kruskal-Wallis H, p and η² across the five topologies.

### Comparison
Mean RTD on converging-DAG tasks vs. fully-connected and custom-graph tasks (and vs. linear chain / branching tree), same backbone (GPT 4.1 mini) and same evaluation protocol; replicated for Gemini 2.5 Flash Lite, Qwen-3.5-35B-A3B and Llama 3.1 8B Instruct.

### Falsification Criterion
Running the released RTD tasks with GPT 4.1 mini, converging-DAG mean RTD is not clearly below fully connected and custom graph (gap well under ~30 points or Dunn test not significant), or the Kruskal-Wallis topology effect on RTD is not significant / η² falls near 0.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x744 at 0x1CBD1E9E840>

### Image Kind
figure

### Caption
Figure 5: RQ4 topology effects on information propagation. Direct-routing topologies (fully connected, custom graph) preserve tracers almost completely (RTD ~96-100% for GPT 4.1 mini) by eliminating multi-hop propagation paths; converging DAG and branching tree, which require multi-hop forwarding, lose substantially more (RTD 50% and 78%). The association replicates across all four evaluated models (η² = 0.07-0.40). Top: GPT 4.1 mini metric means by topology. Bottom: η² magnitudes across all models.

### Arxiv Url
https://arxiv.org/abs/2605.08647

### Openreview Url
https://openreview.net/forum?id=P9qqypDzuC

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.08647

###  Split
train

---

## Paper 375
### Arxiv Id
2605.08739

### Title
ReorgGS: Equivalent Distribution Reorganization for 3D Gaussian Splatting

### Authors
['Luchao Wang', 'Kaimin Liao', 'Hua Wang', 'Qian Ren', 'Zhi Chen', 'Yaohua Tang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
3D Gaussian Splatting (3DGS) represents a scene as millions of anisotropic Gaussians rendered by alpha compositing. Training grows this set with heuristic densification, cloning, splitting, pruning and opacity resets. The authors argue that a converged model can describe the scene well but still be badly parameterized for further optimization: high-opacity floaters block gradients to surfaces behind them, and redundant overlapping Gaussians respond to the same pixels with nearly collinear Jacobians. As a result, continuing to train plateaus even though removable artifacts remain.

### Method
ReorgGS takes a converged 3DGS model and builds a new Gaussian set with the same count (M = N). It samples a component k with probability proportional to its opacity alpha_k (not weighted by volume), then samples a new center x_j ~ N(mu_k, Sigma_k). For each new center it sets the covariance to the second moment of its k = 20 nearest neighbours among the new centers (eigendecomposed into rotation and scale). Opacity is set to alpha_0 = 0.01, color/SH is copied from the nearest old Gaussian, and the optimizer state is reset. Training then continues with the original renderer, loss and training schedule.

Evaluation (Table 1): each backbone (vanilla 3DGS, GOF, Taming-3DGS, 3DGS-MCMC, LiteGS, plus half/double-budget LiteGS) is trained to convergence with a per-scene Gaussian budget taken from converged vanilla 3DGS. Three settings are then compared: Baseline (the converged model), Direct continuation (optimizing the original Gaussians for an additional budget, including standard opacity resets) and ReorgGS (reorganize, then optimize for the same additional budget). Train and test PSNR/SSIM/LPIPS are averaged over scenes from Mip-NeRF 360, Blender and Tanks&Temples.

### Claim
With vanilla 3DGS as the backbone, at an equal Gaussian count and equal additional optimization budget, reorganizing then continuing training gives 33.16 train / 28.89 test PSNR, compared with 32.61 / 28.72 for directly continuing to optimize the converged model (+0.55 dB train, +0.17 dB test). ReorgGS also gives better SSIM (0.940/0.883 vs 0.936/0.880) and LPIPS (0.130/0.169 vs 0.137/0.174).

### Claim Source
Table 1, page 8

### Metric
PSNR (dB, higher is better) on training and test views, averaged over scenes; SSIM and LPIPS also reported. No ± or seed variation reported.

### Comparison
ReorgGS (reorganize + continue training) vs. Direct continuation of the same converged 3DGS model, same Gaussian count and same additional iterations

### Falsification Criterion
On the same scenes with matched Gaussian count and additional iterations, ReorgGS fails to beat direct continuation on training PSNR by a clear margin (e.g. under ~0.2 dB), or does not beat it on test PSNR, consistently across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x327 at 0x1CBD1E9E930>

### Image Kind
table

### Caption
Table 1: Equal-budget comparison across backbones. Each cell reports train / test. ReorgGS keeps the same Gaussian count as the corresponding converged model.

### Arxiv Url
https://arxiv.org/abs/2605.08739

### Openreview Url
https://openreview.net/forum?id=Z4xgDCwiYE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.08739

###  Split
train

---

## Paper 376
### Arxiv Id
2605.08802

### Title
CoLVR: Enhancing Exploratory Latent Visual Reasoning via Contrastive Optimization

### Authors
['Ziyang Ding', 'Linjian Meng', 'Yiming Wu', 'YuHan Li', 'Yuhao Liu', 'Zhen Zhao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Latent visual reasoning lets a multimodal LLM 'think' by feeding its last hidden state back as the next input embedding for a few latent steps instead of decoding text, which is meant to carry continuous visual information more efficiently than a textual chain of thought. Existing methods such as Mirage train these latent tokens with hard alignment objectives that force each latent state to match a predefined visual feature (for example, pooled image patches). The paper argues that this collapses latent tokens into a narrow, homogeneous region of hidden-state space and limits how well the model can explore alternative reasoning paths, which hurts accuracy on spatial-planning and visual-puzzle tasks.

### Method
Base model: Qwen2.5-VL-7B-Instruct with the vision encoder frozen and K = 8 latent tokens between <|latent_start|> and <|latent_end|>, each fed the previous hidden state as its input embedding. Training has three stages. (1) Warm-up: cosine alignment of every latent hidden state to the mean-pooled projected image feature S_I, plus 0.3 x answer cross-entropy. (2) Latent contrastive SFT: the positive is the feature S_Ihint of the image augmented with a solution hint. Negatives are built from Delta = S_Ihint - S_I: take a Gaussian vector, keep its component orthogonal to Delta, rotate Delta toward it by an angle theta sampled from [pi/2, pi], rescale to ||Delta||, and set S_neg = S_Ihint + z. With N_neg = 8 negatives, the loss is InfoNCE over the latent hidden states (weight 2) plus answer CE. (3) GRPO (rollout size 4) with reward R_format + R_correct + R_latent, where R_latent is an InfoNCE-style score that compares the current latent trajectory with the latent trajectories of correct (positive) and incorrect (negative) rollouts.

The baseline Mirage (latent tokens hard-aligned to grouped image patches) is retrained on the same data. Plain SFT and SFT+GRPO on Qwen2.5-VL-7B are also reported. Evaluation is exact-answer accuracy on the following test sets. VSP: maze path planning, levels 3-6 seen with 400 test items, plus levels 7-8 unseen with 200 items built with DiffThinker code. Jigsaw and Tetris: Zebra-CoT splits with 150 test items each. Per-task epochs and learning rates are in Appendix Table 6.

### Claim
Trained from Qwen2.5-VL-7B on identical data, CoLVR beats the hard-alignment latent baseline Mirage on VSP Total accuracy (65.83% vs. 60.00%, seen levels 80.70 vs. 74.00, unseen levels 36.00 vs. 32.00) and on Jigsaw (78.00% vs. 70.00%).

### Claim Source
Table 1, page 7

### Metric
Exact-answer accuracy (%), higher is better; single training run (seed 42), no error bars reported. VSP Total is pooled over the 400 seen and 200 unseen test items.

### Comparison
CoLVR (warm-up + latent contrastive SFT + latent-trajectory-reward GRPO) vs. Mirage retrained on the same data. Qwen2.5-VL-7B with vanilla SFT (59.17 VSP Total, 67.33 Jigsaw) and with SFT + GRPO (55.33, 68.00) are secondary baselines.

### Falsification Criterion
With the same base model, data and training budget, CoLVR's VSP Total accuracy is not at least ~3 points above a retrained Mirage, or its Jigsaw accuracy is not above both Mirage and vanilla SFT, either for a single seed or on average over a few seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x500 at 0x1CBD1E9EA50>

### Image Kind
table

### Caption
Table 1: Main results across multiple visual task benchmarks, comparing CoLVR with other VLMs and rigidly aligned latent baseline Mirage. Results are reported in accuracy (%), and best results are highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2605.08802

### Openreview Url
https://openreview.net/forum?id=FdggkQpSHq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.08802

###  Split
train

---

## Paper 377
### Arxiv Id
2605.08837

### Title
The Grounding Gap: How LLMs Anchor the Meaning of Abstract Concepts Differently from Humans

### Authors
['Odysseas S. Chlapanis', 'Orfeas Menis Mastromichalakis', 'Christos H Papadimitriou']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Grounded-cognition theories hold that people understand abstract words such as justice or art by drawing on sensorimotor, emotional and social experience as well as on word associations. Cognitive scientists measure this with property-generation studies: participants list what comes to mind for each word, and the responses are coded into grounding categories. Different groups of people produce very similar per-word category profiles. The paper asks whether LLMs ground abstract concepts the same way, by running those human experiments on LLMs and comparing their category profiles with the human ones.

### Method
Experiment 1 replicates Harpaintner et al. (2018) on 293 English abstract nouns (translated from the original 296 German words; two translation duplicates and the one-shot example word removed). For each word, the model is given the original human instructions (prompt in Appendix G, Figure 10) and asked to list four properties, situations or associations, at default temperature, 10 runs per model. An LLM coder (Gemini-2.5-Flash-Lite, T = 0, prompt in Figure 12) assigns each property to one of Sensorimotor, Internal State & Emotion, Social, or Verbal Association. Each word then has a vector of relative category frequencies, averaged over runs.

Alignment is the Pearson r between model and human per-word frequencies across the 293 words, computed separately for each category and averaged over the four categories (Mean r). The human ceiling (split-half reliability) is estimated analytically from Harpaintner et al.'s per-word aggregates using ICC plus Spearman-Brown; on Experiment 2 this estimate matches an empirical 1000-split ceiling to within 0.01 (Appendix F). 21 frontier and open-weight models are evaluated.

### Claim
On Experiment 1 (293 abstract nouns, Harpaintner et al. 2018), no model among 21 LLMs exceeds Mean r = 0.375 with human property-category frequencies (best: Llama 3.1 70B 0.375, Qwen3 8B 0.373; Gemma-3-4B 0.270), against an estimated human ceiling of 0.974.

### Claim Source
Table 4, page 17 (Appendix B); main-text summary in Figure 2 (page 5) and Table 1 (page 5)

### Metric
Mean r = per-category Pearson correlation between model and human per-word category frequencies, averaged over 4 categories; higher is better. Table 4 has no error bars; Table 1 reports ± for three frontier models (0.004-0.008), defined in Appendix B.1/E.2 as the bootstrap standard deviation of Mean r over 1000 resamples (with replacement) of the 10 generation runs.

### Comparison
Each of 21 LLMs vs. the estimated human-human ceiling on the same 293 words and coding scheme

### Falsification Criterion
Re-running the protocol (same words, prompt, 4 properties, 10 runs, Flash-Lite or human-validated coder), some tested model (e.g. Qwen3 8B or Llama 3.1 70B) reaches Mean r well above 0.4 (e.g. ≥ 0.5), or the human ceiling estimated from the human data turns out far below 0.97, so that the gap largely closes.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x744 at 0x1CBD1E9EAB0>

### Image Kind
table

### Caption
Table 4: Full experiment 1 leaderboard, all 21 models in the panel, sorted by Mean r. Ten generation runs per model (Claude Haiku 4.5: nine). Bold marks the column max.

### Arxiv Url
https://arxiv.org/abs/2605.08837

### Openreview Url
https://openreview.net/forum?id=2A5nwxbEz2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.08837

###  Split
train

---

## Paper 378
### Arxiv Id
2605.08980

### Title
Muon Does Not Converge on Convex Lipschitz Functions

### Authors
['Tetiana Parshakova', 'Ahmed Khaled', 'Michael Crawshaw', 'Guillaume Garrigos', 'Robert Gower']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Muon, which updates each weight matrix with the polar factor (orthogonalized version) of its momentum, is now used to train large language models, but its convergence theory relies on smoothness assumptions. Many practical optimizers (AdaGrad, Shampoo, Schedule-Free) were designed from theory for convex Lipschitz (nonsmooth) functions. The paper asks whether that theory also explains Muon. It shows that Muon can fail to converge on a simple convex Lipschitz function, proposes an error-feedback fix (EF-Muon) that provably converges, and then checks whether the fix helps in practice.

### Method
MuonMax is the regularized Muon variant: the polar-factor step is scaled by the nuclear norm of the momentum, with a max norm over the product of all layers. EF-MuonMax wraps the same update in error feedback with momentum (Algorithm 1): it keeps a memory E_t, forms P_t = E_t + lambda_t M_t, applies the compressed step C(P_t) (the scaled MuonMax direction), and carries the residual P_t - C(P_t) into the next step. Vanilla Muon (unscaled polar step on matrix layers) is a third reference.

Image classification: WideResNet-28-10 (36M parameters) on CIFAR-10 (45K train / 5K validation), batch size 128, 40 epochs (~14K steps), cosine decay with no warmup, no weight decay, momentum 0.95. MuonMax and EF-MuonMax use signed momentum for non-matrix parameters, and vanilla Muon uses SGD with momentum. Every method gets the same 60-trial grid: peak LR in {1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2} x matrix LR multiplier in {0.1, 1, 10, 30, 100} x Nesterov in {True, False}. The reported number is the best run's final validation cross-entropy. Language modeling (206M nanoGPT-like model on FineWeb-Edu 10B, 100K steps) follows the same protocol with 30 trials for MuonMax and EF-MuonMax.

### Claim
On CIFAR-10 with WideResNet-28-10, the best of 60 tuned runs reaches final validation cross-entropy 0.388 for EF-MuonMax versus 0.265 for MuonMax, so error feedback makes MuonMax worse. The same holds on FineWeb-Edu nanoGPT (3.43 vs 3.27).

### Claim Source
Table 1, page 12 (also Table 2, page 53 and Figure 2, page 12)

### Metric
Final validation cross-entropy (lower is better) of the best run in each method's hyperparameter sweep; single run, no seeds or error bars reported

### Comparison
EF-MuonMax vs. MuonMax (same norm, same sweep grid, same paired optimizer); vanilla Muon as an extra reference

### Falsification Criterion
With the same sweep (or across several seeds at each method's best configuration), EF-MuonMax's best CIFAR-10 validation CE matches or beats MuonMax's, or the gap shrinks to within seed-to-seed variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1330x450 at 0x1CBD1E9EC60>

### Image Kind
table

### Caption
Table 1: Best configurations for each method on image classification and language modeling tasks.

### Arxiv Url
https://arxiv.org/abs/2605.08980

### Openreview Url
https://openreview.net/forum?id=78YklG22EU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.08980

###  Split
train

---

## Paper 379
### Arxiv Id
2605.08988

### Title
Benchmarking Compositional Generalisation for Machine Learning Interatomic Potentials

### Authors
['Amir Masoud Nourollah', 'Irtaza Khalid', 'Stefano Leoni', 'Steven Schockaert']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Machine learning interatomic potentials (MLIPs) predict DFT-level energies and forces for molecular dynamics far more cheaply than DFT itself. They are usually evaluated on unseen configurations of the same molecules they were trained on, and foundation MLIPs are pre-trained on millions of structures in the hope that they generalise to new chemistry. It is unclear whether these models learn how molecular fragments compose (so that they can handle new molecules built from known parts) or mainly interpolate between training molecules. The GMD benchmark tests this with controlled train/test splits where the test molecules are new but are built from fragments that appear in training.

### Method
GMD consists of ab initio MD trajectories of small H/C/N/O molecules labelled with ORCA PBE/def2-TZVP+D3BJ energies and forces. For each training molecule, 1000 snapshots are used for training, 200 for validation and 200 as an in-distribution (ID) test set (new configurations of training molecules). OOD test sets contain only molecules never seen in training. Task 1 (Fragment Chain Extension): train on C2-C6 linear alkanes, test on C7-C13 alkanes. Task 2 (Fragment Fusion): train on C4-C10 alcohols and aldehydes, C7-C11 diols, and complex polyols/polycarbonyls (up to C11); test on C4-C10 carboxylic acids, whose -COOH group combines the hydroxyl and carbonyl moieties seen separately in training.

Models are trained from scratch with each architecture's original repository and early stopping on ID validation loss; foundation models (MACE-MP-0 S/M/L, UMA-Small) are fully fine-tuned for 2000 epochs after re-estimating atomic reference energies. The metrics are force MAE over all Cartesian components (eV/Å) and total-energy MAE per configuration (eV), on the ID and OOD test sets, averaged over three test splits drawn from the held-out trajectories.

### Claim
MACE trained from scratch generalises to longer alkanes (Fragment Chain Extension force MAE 0.0034 ID vs. 0.0061 eV/Å OOD, energy MAE 0.0016 vs. 0.0087 eV) but fails on Fragment Fusion: force MAE rises from 0.0047 ± 0.0000 eV/Å (ID) to 0.0889 ± 0.0001 eV/Å on unseen carboxylic acids (about 19x), and energy MAE from 0.0036 eV to 0.9734 eV (about 270x).

### Claim Source
Table 6, page 41 (Appendix A.8); summarised in Figure 2, page 7

### Metric
Force MAE (eV/Å) and total-energy MAE (eV), lower is better. ± is the spread over three test splits drawn from the held-out trajectories (sampling uncertainty of the test set), not over training seeds.

### Comparison
The same from-scratch MACE model on in-distribution test configurations vs. OOD test molecules, on Fragment Chain Extension (small gap) vs. Fragment Fusion (large gap). Other architectures and fine-tuned foundation models in the same table show the same pattern.

### Falsification Criterion
After training MACE from scratch on the released Fragment Fusion training split, the OOD/ID force-MAE ratio on carboxylic acids is close to the Chain Extension ratio (e.g. below ~3x), or the OOD force MAE is below ~0.03 eV/Å. Alternatively, the Chain Extension OOD/ID ratio is itself large (above ~5x).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x1205 at 0x1CBD1E9ED50>

### Image Kind
table

### Caption
Table 6: Comparison of MLIP models on the five GMD tasks: Fragment Chain Extension, Fragment Fusion, Fragment Duplication, Fragment Combination and Fragment Fission. Metrics reported are Forces Mean Absolute Error (F MAE) and Energy Mean Absolute Error (E MAE). Results are averaged across all molecules for each task. ID and OOD indicate in-distribution and out-of-distribution splits, respectively. Energy is in eV and forces in eV/Å. † Fragment Fission uses the Fragment Duplication models and in-distribution test set, so its ID values are those of Fragment Duplication. MACE-Small-25, MACE-Small-110 and UMA-Small-110 were not evaluated on this task.

### Arxiv Url
https://arxiv.org/abs/2605.08988

### Openreview Url
https://openreview.net/forum?id=MTNbRIVxvp

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.08988

###  Split
train

---

## Paper 380
### Arxiv Id
2605.09152

### Title
Meow-Omni 1: A Multimodal Large Language Model for Feline Ethology

### Authors
['Jucheng Hu', 'Zhangquan Chen', 'Yulin Chen', 'Chengjie Hong', 'Liang Zhou', 'Tairan Wang', 'Sifei Li', 'Giulio Zhu', 'Feng Zhou', 'Yiheng Zeng', 'Suorong Yang', 'Dongzhan Zhou']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Inferring an animal's intent from its behaviour is hard because the same outward signal can mean different things. A cat's purr can signal contentment or pain, and which one depends on the cat's physiological state (the authors call this 'semantic aliasing'). General multimodal LLMs take video and audio but not raw physiological time series such as accelerometer data, so they cannot use that internal-state signal directly. The paper asks whether a model that takes video, audio and biometric time series natively, and is fine-tuned on feline data, infers cat intent better than general-purpose vision and omni-modal models.

### Method
Meow-Omni 1 starts from the MiniCPM-o 4.5 backbone and adds a time-series (TS) encoder and linear projector adapted from Intern-S1 Pro, plus three new TS control tokens. TS embeddings are interleaved with visual, audio and text tokens. Stage 1 trains only the projector on 383,853 labelled accelerometer windows (LLM and TS encoder frozen). Stage 2 fine-tunes only the LLM backbone on Meow-10K (10,831 samples with mixed modality subsets: video, audio and TS, each labelled with or mapped to a 30-class intention taxonomy). All encoders and projectors are frozen in Stage 2.

MeowBench is a held-out set of 527 expert-verified multiple-choice questions. Each is synthesized by pairing a video-audio clip with an accelerometer TS sample from a different session that carries the same intention label. The answer is the true intention, and the three distractors are sampled at random from the 30 classes. Evaluation is top-1 accuracy with a single greedy decode. The main baseline, Qwen3.5-Omni-Plus (accessed through the DashScope API, zero-shot), receives video and audio natively, and the TS data as a structured text summary (array shape, mean magnitude, temporal change, per-channel mean/std/min/max) prepended to the question. It is also decoded greedily.

### Claim
On the 527-item MeowBench multiple-choice benchmark, Meow-Omni 1 with video, audio and native time-series input reaches 71.16% top-1 accuracy, 4.27 points above the strongest baseline, zero-shot Qwen3.5-Omni-Plus given video, audio and a textual summary of the time series (66.89%).

### Claim Source
Table 1, page 8

### Metric
Top-1 multiple-choice accuracy (%), higher is better; single greedy-decoding run, no error bars, seeds or confidence intervals reported

### Comparison
Meow-Omni 1 (V+A+TS, fine-tuned) vs. Qwen3.5-Omni-Plus zero-shot with V+A, V+TS, TS+A and V+A+TS inputs, vs. unimodal baselines (Qwen3.5-122B-A10B video-only, Ntalampiras et al. audio classifiers, a CNN-LSTM IMU classifier)

### Falsification Criterion
Re-evaluating the released Meow-Omni 1 checkpoint and Qwen3.5-Omni-Plus (V+A+TS) on MeowBench with the stated protocol gives a gap under about 2 points or a reversed gap. A further failure condition is that Meow-Omni 1's lead is not robust to resampling the MCQ distractors or to bootstrap resampling of the 527 items.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=922x333 at 0x1CBD1E9EE40>

### Image Kind
table

### Caption
Table 1: Comparison of Meow-Omni 1 against SOTA baselines on MeowBench.

### Arxiv Url
https://arxiv.org/abs/2605.09152

### Openreview Url
https://openreview.net/forum?id=ZE0U5hdzkZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.09152

###  Split
train

---
