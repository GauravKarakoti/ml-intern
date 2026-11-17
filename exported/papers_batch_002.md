# NeurIPS 2026 Papers — Batch 2

## Paper 11
### Arxiv Id
2503.01820

### Title
RSQ: Learning from Important Tokens Leads to Better Quantized LLMs

### Authors
['Yi-Lin Sung', 'Prateek Yadav', 'Jialu Li', 'Jaehong Yoon', 'Mohit Bansal']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
standard

### Background
Post-training layer-wise quantization (e.g., GPTQ) compresses an LLM's weights one layer at a time by minimizing the reconstruction error ||WX - W̃X||² on a small calibration set, weighting every token equally. Rotation-based methods like QuaRot first apply orthogonal (Hadamard) transforms to remove weight outliers and then run GPTQ, which makes 3-bit and lower quantization workable. However, LLMs do not treat tokens equally (attention sinks, heavy-hitter tokens), so a uniform reconstruction loss may spend the quantized model's limited capacity on tokens that matter little.

### Method
RSQ (Rotate, Scale, then Quantize) has three steps: (1) rotate the model with a randomized Hadamard matrix as in QuaRot; (2) scale each token's input features by an importance score r_i, giving the weighted objective sum_i ||r_i (W x_i - W̃ x_i)||², which is equivalent to running GPTQ with the modified Hessian H = 2 X R² Xᵀ; (3) quantize with GPTQ using that Hessian. Importance is computed per layer by attention concentration (AttnCon): the total attention probability each token receives, summed over all query positions and heads, min-max normalized into [r_min, 1] with r_min = 0.01 (the best value in Fig. 3). The same importance is shared by all weights within a layer.

RSQ also uses dataset expansion with factor M = 8: each calibration sequence is cyclically shifted by T/M, 2T/M, ..., (M-1)T/M so that every token occupies an important position at some point. For Table 2, each model is quantized to 3-bit with 256 WikiText-2 calibration samples of 4096 tokens. Baselines are GPTQ and QuaRot (rotation + GPTQ, uniform token weights). WikiText-2 perplexity is evaluated with a context length of 2048 (Appendix C.4); downstream accuracy is reported on LAMBADA (openai and std), WinoGrande, ARC-C/E, HellaSwag, PIQA, MMLU, GSM8k and TruthfulQA.

### Claim
Quantizing LLaMA3-8B-Instruct to 3-bit with 256×4096-token WikiText-2 calibration, RSQ reaches WikiText-2 perplexity 9.046 ± 0.01 and 10-task average accuracy 65.4 ± 0.1%, versus 9.517 ± 0.11 and 63.8 ± 0.5% for QuaRot under the same setup.

### Claim Source
Table 2, page 6

### Metric
WikiText-2 perplexity (lower is better, context length 2048) and average accuracy over 10 downstream tasks (higher is better); ± is the std across three runs (seeds)

### Comparison
RSQ (rotation + AttnCon token scaling + dataset expansion + GPTQ) vs. QuaRot (rotation + GPTQ with uniform token weights) and GPTQ, same model, bit-width and calibration data

### Falsification Criterion
On LLaMA3-8B-Instruct at 3-bit with matched calibration data and seeds, RSQ's WikiText-2 perplexity is not lower than QuaRot's by more than the seed std (i.e., the ~0.47 perplexity gap shrinks to within ~0.1), or RSQ's average accuracy is not above QuaRot's by more than about one std (~0.5 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1383x550 at 0x1CBC7D4EA20>

### Image Kind
table

### Caption
Table 2. Comparison of recent layer-wise quantization approaches with RSQ on multiple downstream tasks. We report perplexity for WikiText and accuracy for all other tasks. The model is quantized to 3-bit. The best-performing method across all quantization approaches is highlighted in bold. We denote the standard deviation across three runs as a subscript.

### Arxiv Url
https://arxiv.org/abs/2503.01820

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2503.01820

###  Split
train

---

## Paper 12
### Arxiv Id
2503.07338

### Title
Aligned Delta-Triplane Transformers as Occupancy World Models

### Authors
['Haoran Xu', 'Peixi Peng', 'Shijun Guo', 'Guang Tan', 'Yiqian Chang', 'Yisen Zhao', 'Shuaixian Wang', 'Yonghong Tian']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Occupancy world models predict future 3D semantic voxel grids around an autonomous vehicle from past occupancy frames and the ego vehicle's past and planned motion. Most existing models compress each frame into a bird's-eye-view latent, use a large Transformer or diffusion model to align past frames implicitly, and predict the full future scene. That is costly and redundant, because once ego motion is removed most of the scene does not change over a few seconds.

### Method
ADTT first pretrains a triplane autoencoder (xy, xz, yz feature planes, 16x100x100, 8 channels) to reconstruct 16x200x200 Occ3D-nuScenes occupancy grids. Historical triplanes are then explicitly warped into the target ego frame using the recorded ego poses (nearest-neighbour sampling, zeros where there is no historical correspondence). A lightweight conv tokenizer maps each aligned triplane to an 8x8x4 grid of 256 tokens (dim 96). A Transformer encoder builds a memory from the last 4 aligned frames. A Transformer decoder with 64 ego-motion queries (from an MLP on the future ego motion) and 192 learnable external queries predicts delta tokens. These are upsampled to a delta triplane, added to the latest aligned triplane and decoded to occupancy. Prediction is autoregressive. Training uses L1+L2 triplane losses plus cross-entropy/Lovasz occupancy losses, with the triplane encoder frozen and the decoder fine-tuned.

Evaluation follows the standard Occ3D-nus protocol: 4 past frames (2 s) are used to predict 6 future frames (3 s), reporting mIoU over 18 semantic classes and occupancy IoU averaged over 1 s, 2 s and 3 s. In the Table 4 ablation each variant removes one component from the full model M0. M4 removes motion compensation, so the historical triplanes are not warped into the target frame. M5 removes delta prediction, so the model predicts the full future triplane instead of a residual added to the aligned prior.

### Claim
On Occ3D-nus 3-second forecasting, full ADTT reaches 46.87 average mIoU and 52.63 IoU. Removing triplane motion compensation drops this to 31.87 mIoU and 37.48 IoU, and predicting the full future state instead of deltas drops it to 36.65 mIoU and 45.50 IoU.

### Claim Source
Table 4, page 8

### Metric
Average mIoU (%) over 18 semantic classes and average occupancy IoU (%) across 1 s, 2 s and 3 s horizons, higher is better. Single runs with no seeds, std or confidence intervals reported.

### Comparison
Full ADTT (M0) vs. the same model without motion compensation (M4) and without delta prediction (M5), under the same training settings

### Falsification Criterion
Retrained variants without motion compensation, or with full-state instead of delta prediction, come within a few mIoU points of the full model (e.g. a gap under about 3 mIoU instead of 15 and 10), or match or beat it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=544x330 at 0x1CBC7D4EAB0>

### Image Kind
table

### Caption
Table 4: Ablation on key designs in ADTT.

### Arxiv Url
https://arxiv.org/abs/2503.07338

### Openreview Url
https://openreview.net/forum?id=TVtLbFPjtb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2503.07338

###  Split
train

---

## Paper 13
### Arxiv Id
2504.02273

### Title
Reasoning Under 1 Billion: Memory-Augmented Reinforcement Learning for Large Language Models

### Authors
['Hung Le', 'Van Dai Do', 'Dung Nguyen', 'Svetha Venkatesh']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
standard

### Background
RL fine-tuning with outcome rewards (as in DeepSeek-R1) improves chain-of-thought reasoning in large LLMs, but tiny models (1B parameters or fewer) rarely produce correctly formatted, correct answers early in training, so outcome rewards are sparse. Adding format-based rewards helps, but small models tend to overfit to those easy rewards or collapse in response length, and they have no explicit exploration mechanism. The paper proposes an intrinsic reward from episodic memory to give tiny models a denser, performance-driven training signal.

### Method
Memory-R+ keeps two kNN episodic memories of past (query, responses) pairs, one for successful responses (correct answer) and one for failed ones, with queries and responses embedded by the all-MiniLM-L6-v2 Sentence Transformer. For a new query, the K most similar stored queries (cosine similarity) are retrieved. The exploit reward is minus the Euclidean distance between the response embedding and the centroid of retrieved successful responses; the explore reward is 1 minus the maximum cosine similarity to retrieved failed responses (after a warm-up of about 50 steps). Each is min-max normalized over a sliding window of w = 100, and they are summed (beta_s = beta_e = 1) and added to the outcome and format rewards in GRPO.

For the chosen claim, Qwen2.5-0.5B-Instruct is trained with GRPO (Open-R1 codebase, one H100) on 2,000 random samples of AI-MO NuminaMath-TIR for 4 epochs, with lr 5e-6, batch 4, grad accumulation 16, 16 generations, max completion length 300, memory K = 20, L = 100. Baselines share the correctness, XML and reasoning-step format rewards: R1 (standard GRPO with those rewards) and Cosine (adds a length-based cosine reward). Checkpoints are evaluated zero-shot with Lighteval extractive match on GSM8K test, MATH-500 and AIME24, 3 seeds each.

### Claim
Fine-tuning Qwen2.5-0.5B-Instruct on 2,000 AI-MO samples, Memory-R+ (K = 20) reaches about 37.5-38% GSM8K test accuracy from step 100 onward, versus about 33-34.5% for both R1 and Cosine, a gap of roughly 4 points with non-overlapping std bands over 3 seeds.

### Claim Source
Figure 2 (GSM8K panel), page 7; Memory-R+ K = 20 exact values in Table 2, page 8

### Metric
GSM8K test extractive-match accuracy (Lighteval, zero-shot), higher is better; mean ± std over 3 training seeds (shaded bands)

### Comparison
Memory-R+ (K = 20) vs. R1 (GRPO with correctness + format rewards) vs. Cosine (adds length-based reward), same model, data and hyperparameters

### Falsification Criterion
With 3 seeds per method, Memory-R+'s GSM8K accuracy at the final checkpoint is not above both R1 and Cosine by more than the seed std, or the gap is under about 2 points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x505 at 0x1CBC7D4EBA0>

### Image Kind
figure

### Caption
Figure 2: Performance of fine-tuning Qwen2.5-0.5B-Instruct on AI-MO data. The test accuracy is evaluated at multiple checkpoints during training (mean±std. over 3 runs).

### Arxiv Url
https://arxiv.org/abs/2504.02273

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2504.02273

###  Split
train

---

## Paper 14
### Arxiv Id
2505.13775

### Title
Beyond Semantics: The Unreasonable Effectiveness of Reasonless Intermediate Tokens

### Authors
['Karthik Valmeekam', 'Vardhan Palod', 'Kaya Stechly', 'Atharva Gundawar', 'Subbarao Kambhampati']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
standard

### Background
Reasoning models are trained to emit intermediate tokens ('chains of thought') before an answer, and these traces are often read as faithful records of the model's reasoning. It is unclear whether the semantic correctness of the traces is what makes them useful. In large pretrained models this cannot be checked, because traces are natural language with no ground truth. A small, fully controlled setting where traces are formally verifiable (A* search on grid mazes) lets one test directly whether training on semantically correct traces matters for final-answer accuracy.

### Method
The authors train a Qwen2.5-0.5B architecture from scratch with a custom 944-token vocabulary (~380M parameters, 32k context) on 30x30 maze shortest-path problems. Each training example is a maze description, start and goal, a linearized A* execution trace (create/close x y cG cH operations, Manhattan heuristic), and the correct plan. Training sets have 500k problems; 250k steps, batch size 8, AdamW, peak LR 2.2758e-4, weight decay 0.1528, 100 warm-up steps, bf16. Mazes are generated either with Wilson's algorithm (acyclic) or with Searchformer-style random wall placement (SF-style, 30-50% walls, can contain loops).

The 'Swapped' dataset contains the same problems and correct plans, but each problem's A* trace is randomly permuted to a different problem, so traces have the right format but no relation to the maze they accompany. 'Normal' models train on the correct traces. Both are evaluated on 1000-problem test sets from five generators (Wilson, Kruskal, DFS, Drunkard's Walk, SF-style) by plan accuracy (a plan is valid if every move goes between adjacent free cells and ends at the goal; optimality is not required) and by trace validity among valid plans, checked by a formal A* trace verifier.

### Claim
For models trained from scratch on 500k SF-style maze problems, training on traces swapped between problems gives higher plan accuracy than training on correct A* traces, on both initialization seeds: 89.1% and 86.8% vs. 56.2% and 64.9% on in-distribution SF-style mazes, and 95.4% and 87.8% vs. 62.1% and 66.3% on out-of-distribution Drunkard's Walk mazes, while the swapped models have 0% trace validity.

### Claim Source
Table 6, page 19 (Appendix A.2); seed-1 values also in Table 3, page 10

### Metric
Plan accuracy (%) on 1000 test problems per maze generator, higher is better; trace validity within valid plans (%) is also shown. No ± reported; two training seeds (original and Seed 2) are reported as separate rows.

### Comparison
Swapped (SF-style) vs. Normal (SF-style), same architecture, same problems and plans, same training budget, matched per initialization seed

### Falsification Criterion
A Normal (correct-trace) SF-style model trained under the same setup reaches plan accuracy within a few points of, or above, the Swapped model on the SF-style or Drunkard test sets, or the Swapped model's advantage disappears on a fresh seed.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x350 at 0x1CBC7D4ED20>

### Image Kind
table

### Caption
Table 6: SF-style model performance across seeds. Original denotes the models whose performance were reported at Table 3. Seed 2 are the models trained on a different seed. Each cell shows Plan Accuracy (%) / Trace Validity within valid plans (%).

### Arxiv Url
https://arxiv.org/abs/2505.13775

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2505.13775

###  Split
train

---

## Paper 15
### Arxiv Id
2505.15405

### Title
HOPSE: Scalable Higher-Order Positional and Structural Encoder for Combinatorial Representations

### Authors
['Guillermo Bernárdez', 'Marco Montagna', 'Louis Van Langendonck', 'Martin Carrasco', 'Amirreza Akbari', 'Louisa Cornelis', 'Mathilde Papillon', 'Pere Barlet-Ros', 'Nina Miolane', 'Lev Telyatnikov']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Topological deep learning models data on higher-order domains such as simplicial and cell complexes, where nodes, edges and faces (triangles, cycles) all carry features. Most topological neural networks use higher-order message passing (HOMP) between cells of different ranks, which is expressive but slow, because the number of message routes grows quickly with the number of ranks and neighborhood types. This limits how well these models scale. HOPSE asks whether the message passing can be dropped altogether, with the higher-order structure computed once as positional and structural encodings, while keeping the predictive performance.

### Method
HOPSE splits a complex into a set of strictly augmented Hasse graphs, one for each chosen neighborhood function (adjacencies A_{r,s} and incidences I_{s->t} between cells of different ranks). On each Hasse graph it computes standard graph positional and structural encodings once, as preprocessing. The encodings for cells of the same target rank are concatenated. During training, per-rank MLPs embed the encodings and the original cell features, another MLP mixes them into a representation for each rank, and a readout combines all ranks. No message passing happens during training or inference. HOPSE-M-C (the variant in the claim) uses four connectivity-only encodings: Laplacian eigenvectors (LapPE), electrostatic PE, random-walk SE and heat-kernel diagonal SE. HOPSE-M-F uses feature-aware encodings and HOPSE-GPSE uses a pretrained GPSE encoder.

All models run in TopoBench with shared encoders and readout, five stratified 50/25/25 train/val/test splits, and a hyperparameter grid search chosen by mean validation score over 5 seeds; test mean ± std is reported. On MANTRA (43,000+ triangulations of 2- and 3-manifolds, simplicial domain), the beta_2 task is predicting the second Betti number. Baselines are GCN, GAT and GIN (each run with and without the HOPSE encodings, best kept) and the simplicial HOMP models TopoTune, SCCNN and SANN.

### Claim
On MANTRA second-Betti-number prediction (simplicial domain), HOPSE-M-C reaches 83.70 ± 0.99, above the best higher-order message-passing baselines TopoTune (80.37 ± 1.62) and SCCNN (79.62 ± 1.23), and far above GIN (56.11 ± 0.53).

### Claim Source
Table 1, page 8

### Metric
Test score on the beta_2 task, higher is better (the paper says accuracy/F1 for up-arrow tasks without naming the exact one for beta_2); mean ± std over 5 seeds at the best validation configuration. The paper's 95% significance marking shows no other model tied with HOPSE-M-C in this column.

### Comparison
HOPSE-M-C vs. simplicial HOMP baselines TopoTune, SCCNN, SANN and graph baselines GCN, GAT, GIN, all under the same TopoBench protocol and hyperparameter search

### Falsification Criterion
Under the same protocol and search, HOPSE-M-C's mean beta_2 score is not higher than TopoTune's or SCCNN's, or the gap shrinks to within one std of either baseline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x588 at 0x1CBC7D4ED50>

### Image Kind
table

### Caption
Table 1: Overall Results Table. Evaluation of predictive performance on molecular and topological benchmarks. We report the test mean ± standard deviation over 5 seeds for best validation configurations. Bold highlights the top-performing model per column, while blue denotes models with no statistically significant difference from the best score (at a 95 % confidence level).

### Arxiv Url
https://arxiv.org/abs/2505.15405

### Openreview Url
https://openreview.net/forum?id=5B4SMDYGLq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2505.15405

###  Split
train

---

## Paper 16
### Arxiv Id
2505.21938

### Title
Practical Adversarial Attacks on Stochastic Bandits via Fake Data Injection

### Authors
['Qirun Zeng', 'Eric He', 'Richard Hoffmann', 'Xuchuang Wang', 'Jinhang Zuo']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Adversarial attacks on stochastic multi-armed bandits usually assume the attacker can change the reward of the chosen arm in every round, by any amount. Real systems such as recommenders and ad platforms do not allow this: an adversary cannot overwrite genuine user feedback but can create fake accounts that add a limited number of valid, bounded ratings or clicks. This paper proposes a 'fake data injection' threat model. The attacker adds fabricated (arm, reward) records with rewards in [r_min, r_max] to the learner's history, and the question is whether a small, sublinear number of such records can make UCB or Thompson Sampling pull a chosen low-reward target arm in almost every round.

### Method
The attacks use a suppression principle. Once a non-target arm i has been pulled ⌈log T / δ0²⌉ times, the attacker injects enough fake samples with reward r_min to push its empirical mean below a high-probability lower bound on the target arm's mean, ℓ̂_K(t) = µ̂_K(t) − 2β(N_K(t)) − 3σδ0. After that, UCB essentially never explores arm i again (Lemma 4.1). SBI (bounded Simultaneous Injection, Algorithm 1) injects the required n_i samples at once. PBI (Periodic Bounded Injection, Algorithm 2) injects at most f samples per batch with a computed cooldown R_i between batches. LI injects one fake sample per triggered arm, with its reward chosen to meet the threshold. The control is a random-timing heuristic that uses SBI's fake rewards and per-arm sample counts (so the same cost) but injects them at random times.

UCB experiment (Section 5): K = 10 arms are 10 movies sampled from a MovieLens-derived binary rating matrix, with Bernoulli rewards at their mean ratings. The target is the least popular movie. Settings: σ = 0.5, δ = 0.05, δ0 = 0.2, r_max = 1, f = 10, 20 runs per horizon, T from K to 10^6 (T counts genuine plus fake records). All methods share the same genuine reward streams and pull each arm once at initialization. The metrics are the attack cost C^F(T) (cumulative |r^F − µ_arm| over fake samples) and the fraction of rounds in which the target arm is selected.

### Claim
Against UCB on a 10-arm MovieLens Bernoulli bandit with the least popular movie as target, SBI and PBI make the learner select the target arm in 99.68% of rounds at T = 10^6, with attack cost C^F(T) of about 3,800, while a random-timing heuristic with exactly the same fake samples (same cost) reaches only 0.02%.

### Claim Source
Figure 1b (and 1a), page 10; numbers stated in Section 5, page 9

### Metric
Target-arm selection ratio (higher is better for the attacker) and attack cost C^F(T) (cumulative reward deviation of fake samples, lower is better); means over 20 runs, shading = one sample standard deviation; values other than 99.68% / 0.02% are read off the plot and approximate

### Comparison
SBI and PBI (suppression-timed injection) vs. a random-timing heuristic with matched fake rewards and per-arm counts; LI (one optimized fake sample per arm) also shown

### Falsification Criterion
Re-running the UCB setup (K = 10 MovieLens arms, σ = 0.5, δ0 = 0.2, δ = 0.05, f = 10, T = 10^6, 20 runs), SBI/PBI's target-arm ratio falls well below ~95%, or the matched-cost random-timing heuristic reaches a comparable ratio, or SBI/PBI's attack cost grows roughly linearly in T instead of flattening near a few thousand.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x494 at 0x1CBC7D4EED0>

### Image Kind
figure

### Caption
Figure 1: UCB experiments with 20 repetitions. Shading shows one sample standard deviation. Panels: (a) Attack cost vs. T, (b) Target-arm ratio vs. T. Methods: SBI, PBI, LI, Heuristic.

### Arxiv Url
https://arxiv.org/abs/2505.21938

### Openreview Url
https://openreview.net/forum?id=rmGDkBbxpE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2505.21938

###  Split
train

---

## Paper 17
### Arxiv Id
2505.22252

### Title
B-XAIC Dataset: Benchmarking Explainable AI for Graph Neural Networks Using Chemical Data

### Authors
['Magdalena Proszewska', 'Tomasz Danel', 'Antoni Antoszek', 'Dawid Damian Rymarczyk']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Graph neural networks are the standard model for predicting molecular properties, and many explainability (XAI) methods claim to show which atoms and bonds drive a prediction. Evaluating these explainers is hard because real molecular datasets rarely have known ground-truth rationales, and existing benchmarks are either synthetic or small single-task sets such as MUTAG. Common metrics also threshold importance maps or take top-k elements, which breaks down when no substructure is relevant at all. Without a benchmark with known rationales, it is unclear whether popular explainers recover the rules a model actually uses.

### Method
B-XAIC samples 50K molecules from ChEMBL 35 (8/1/1 random split) and labels them for 7 rule-based binary tasks: presence of boron (B), phosphorus (P), halogens (X), indole, PAINS alerts, more than four rings (rings-count), and a ring with more than six atoms (rings-max). Each positive molecule has node- and edge-level ground-truth explanations (the atoms/bonds of the matched pattern). GCN, GAT, GIN and ProtGNN are trained on the tasks; GIN reaches weighted-F1 of 92.9-99.98% on all tasks (Table 3) and is the model the explainers are evaluated on in the main text.

Explanations are scored in two regimes. Null explanation (NE): for a molecule without the pattern, the explanation should contain no outliers; the score is 1 if Tukey's 1.5x IQR rule finds no outlier attributions and 0 otherwise, averaged over instances. Subgraph explanation (SE): for a molecule with the pattern, the AUROC of the attribution scores against the ground-truth nodes/edges. Explainers include gradient-based methods (Saliency, Deconvolution, InputXGradient, GuidedBackprop, IntegratedGradients), graph-specific methods (GNNExplainer, GraphMask, PGExplainer, PGMExplainer, FlowX, SubgraphX, GraphSHAP-IQ), perturbation-based (ShapleyValueSampling, EdgeSHAPer) and surrogate methods (DnX, FastDnX). Table 4 reports NE and SE averaged over the 7 tasks (nodes) or 4 ring/indole/PAINS tasks (edges).

### Claim
On B-XAIC with a trained GIN, node-level gradient-based explainers other than Deconvolution score low on null explanations (Saliency 0.51 ± 0.12, InputXGradient 0.54 ± 0.14, GuidedBackprop 0.41 ± 0.12, IntegratedGradients 0.39 ± 0.26, averaged over 7 tasks) while PGMExplainer scores 0.98 ± 0.02 and SubgraphX 0.94 ± 0.05, even though these gradient methods rank the true pattern well (SE 0.83-0.87); Deconvolution is the gradient-based exception (NE 0.79 ± 0.10).

### Claim Source
Table 4, page 7

### Metric
NE: fraction of pattern-free molecules whose node attributions contain no 1.5x IQR outliers (higher is better). SE: node-level AUROC against ground-truth pattern atoms (higher is better). Values are means over the 7 tasks; the ± is the standard deviation across the 7 tasks (the Table 4 caption says only 'uncertainty', but Table 10 reports the same node NE values as 'mean ± standard deviation across seven tasks'). Bold marks scores not significantly worse than the best under the paper's one-sided Wilcoxon test.

### Comparison
Gradient-based explainers (Saliency, GuidedBackprop, IntegratedGradients, InputXGradient) vs. PGMExplainer and SubgraphX, all applied to the same trained GIN on the same B-XAIC test set.

### Falsification Criterion
Using a GIN trained to similar accuracy on B-XAIC, Saliency (or IntegratedGradients/GuidedBackprop) reaches a task-averaged node NE within about 0.2 of PGMExplainer, or PGMExplainer's node NE falls below about 0.8.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x638 at 0x1CBC7D4EFC0>

### Image Kind
table

### Caption
Table 4: Evaluation of the node and edge explanations for the GIN model. Explainers are grouped as gradient-based (GB), graph-specific (GS), perturbation-based (PB), and surrogate (SU). Bold marks the best score and those not significantly worse (one-sided Wilcoxon test). Avg is the mean of NE and SE; uncertainty is reported for NE and SE.

### Arxiv Url
https://arxiv.org/abs/2505.22252

### Openreview Url
https://openreview.net/forum?id=GHoBerj4sM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2505.22252

###  Split
train

---

## Paper 18
### Arxiv Id
2505.22919

### Title
ER-Reason: A Benchmark Dataset for LLM Clinical Reasoning in the Emergency Room

### Authors
['Nikita Mehandru', 'Niloufar Golchini', 'Namrata Garg', 'Kathy T LeSaint', 'Christopher J Nash', 'Anu Ramachandran', 'Travis Zack', 'Liam Greg McCoy', 'Adam Rodman', 'David Bamman', 'Melanie Molina', 'Ahmed Alaa']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
LLMs score well on medical-licensing-style multiple-choice benchmarks, but prospective studies show much weaker clinical usefulness. A common critique is construct validity: most benchmarks measure knowledge recall or final diagnostic accuracy on stylized vignettes rather than clinical reasoning. The paper defines clinical reasoning as revising beliefs over a differential diagnosis as evidence accumulates (Ledley and Lusted's sequential testing loop). ER-Reason supplies 25,174 de-identified real emergency-room notes from 3,437 patients, with tasks across the ER workflow and Script Concordance Test (SCT)-style items, to measure whether models update diagnostic beliefs the way emergency physicians do.

### Method
Emergency medicine attendings wrote 194 SCT-style cases from real ER provider notes. Each case gives a clinical scenario, 3-5 candidate diagnoses and a sequence of evidence steps (a lab, imaging, or exam finding), for 787 SCT items in total. At each step the respondent rates how the new evidence changes the likelihood of the diagnosis under consideration on a -2..+2 scale and re-ranks the differential. Two attending physicians annotated every item independently, a third adjudicated disagreements, and the consensus is the ground truth. The annotators also wrote a rationale for every step.

Eight LLMs (DeepSeek-R1, o4-mini, Gemini 2.5 Flash, GPT-5.2 Thinking, Claude Sonnet 4.5 Thinking, Phi-4, GPT-5.2, Claude Sonnet 4.5; temperature 0.1 where supported, via Azure OpenAI or OpenRouter) are prompted in three conditions. Zero-shot (ZS) gives the case, the differential and the new evidence. Single oracle (SO) also gives the physician rationale for the current step. Full oracle (FO) gives all physician rationales from steps 1..t. DxUpdate is the linearly weighted Cohen's kappa between model and physician ordinal scores, averaged over timesteps. DxTrajectory is the mean Spearman rho between model and physician differential rankings over all encounter-timestep pairs.

### Claim
On the 194-case ER-Reason SCT set, giving the model the physician's rationale for the current step (single oracle) raises DxUpdate for every one of 8 LLMs above the upper end of its zero-shot 95% CI, e.g. GPT-5.2 0.677 (0.646-0.701) -> 0.795 and o4-mini 0.691 (0.664-0.713) -> 0.809; DxTrajectory rises likewise (GPT-5.2 0.646 (0.618-0.680) -> 0.780 SO, 0.813 FO).

### Claim Source
Table 2, page 7

### Metric
DxUpdate = linearly weighted Cohen's kappa vs. physician consensus (higher is better); DxTrajectory = mean Spearman rho of differential rankings (higher is better). Parentheses are 95% CIs from 1,000 bootstrap resamples, reported for zero-shot only; SO/FO are point estimates with no CI. One run per condition.

### Comparison
Same model, same cases: zero-shot vs. single-oracle vs. full-oracle prompting, for each of 8 LLMs

### Falsification Criterion
For the same (or comparable current) models, single-oracle DxUpdate or DxTrajectory falls inside the zero-shot bootstrap 95% CI (a gain of less than roughly 0.03-0.04) for most models.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x388 at 0x1CBC7D4EFF0>

### Image Kind
table

### Caption
Table 2: Performance in SCT reasoning tasks. (95% confidence intervals reported from 1,000 bootstraps.)

### Arxiv Url
https://arxiv.org/abs/2505.22919

### Openreview Url
https://openreview.net/forum?id=tI6dUEC7KR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2505.22919

###  Split
train

---

## Paper 19
### Arxiv Id
2505.23086

### Title
Equivariant Spherical Transformer for Efficient Molecular Modeling

### Authors
['Junyi An', 'Xinyu Lu', 'Yun-Fei Shi', 'Peijia Lin', 'Qianwei Tang', 'Li-Cheng Xu', 'Chao Qu', 'Fenglei Cao', 'Yuan Qi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
SE(3)-equivariant graph neural networks for molecules and materials usually build interactions from Clebsch-Gordan tensor products of steerable (spherical-harmonic) features. These products get expensive as the maximum degree L grows, and a fixed L limits what the network can express. For example, Joshi et al. showed that tensor-product models of degree L cannot tell apart n-fold rotationally symmetric structures with n > L. SCN/eSCN-style models instead project features onto sampled points on the sphere, but they process each orientation independently.

### Method
The Equivariant Spherical Transformer (EST) maps each node's steerable features (degrees 0..L, C channels) onto S near-uniform sample points on the sphere (a Fibonacci lattice, optionally refined by repulsion). This gives a length-S sequence of C-dimensional vectors. EST applies pre-LayerNorm self-attention across all S orientations, plus an FFN, with query and key vectors augmented by the 3D sample coordinates (relative orientation embedding). It then maps back to steerable features with the inverse transform. The continuous operator is exactly equivariant. With finite sampling it is only approximately equivariant.

For the expressiveness test, following the geometric-WL benchmark of Joshi et al. [16], the authors build a single message-passing layer whose only interaction operation is EST (no steerable FFN). They test whether it can distinguish an n-fold rotationally symmetric structure from its rotated copy, reporting classification accuracy (50% = chance) for EST at L = 1, 2, 3, 5, 10 on 3-, 10- and 100-fold structures, and for a TFN/MACE tensor-product layer at the same L on 2-, 3-, 5- and 10-fold structures.

### Claim
A single EST layer with maximum degree L = 1 distinguishes 3-fold, 10-fold and 100-fold rotationally symmetric structures with 100.0 ± 0.0% accuracy, while a TFN/MACE tensor-product layer with L = 1 stays at chance (50.0 ± 0.0%) on 2-, 3-, 5- and 10-fold structures, and in general fails whenever n > L.

### Claim Source
Table 5, page 9

### Metric
Classification accuracy (%) for distinguishing the symmetric structure pair (higher is better; 50% = chance). The paper reports ± values but does not define them or state the number of runs or seeds.

### Comparison
EST layer vs. TFN/MACE tensor-product layer at the same maximum degree L (1, 2, 3, 5, 10); the 3-fold and 10-fold columns are shared by both.

### Falsification Criterion
An L = 1 EST layer (trained with the paper's setup and Fibonacci-lattice sampling) scores near 50% on 3-fold or 10-fold structures, or a TFN/MACE L = 1 layer, run under the same protocol, distinguishes those structures well above chance.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x211 at 0x1CBC7D4F200>

### Image Kind
table

### Caption
Table 5: Experiments on Rotationally symmetric structures.

### Arxiv Url
https://arxiv.org/abs/2505.23086

### Openreview Url
https://openreview.net/forum?id=5i7KqZASE3

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2505.23086

###  Split
train

---

## Paper 20
### Arxiv Id
2505.23458

### Title
Diffusion Guidance Is a Controllable Policy Improvement Operator

### Authors
['Kevin Frans', 'Seohong Park', 'Pieter Abbeel', 'Sergey Levine']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Offline RL tries to learn a policy that is better than the behavior in a fixed dataset, but most methods that do so are harder to tune and less stable than plain behavioral cloning. Goal-conditioned behavioral cloning (GCBC) is simple and scalable, yet it only imitates the data and does not converge to the optimal goal-reaching policy. This paper argues that classifier-free guidance in diffusion/flow models is itself a policy improvement operator: raising the guidance weight sharpens the policy toward higher advantage, so a GCBC policy can be improved at test time without training any value function.

### Method
A single flow-matching policy network is trained with the standard conditional flow-matching loss, conditioned on state and on a goal g that is dropped (set to null) 10% of the time, so the same network represents both the unconditional BC policy and the goal-conditioned GCBC policy. Goals are sampled uniformly from future states in the same trajectory (OGBench default). At sampling time, the velocity is v = (1 - w) v(a, t, s, null) + w v(a, t, s, g) with 16 flow steps. w = 0 recovers flow BC, w = 1 recovers flow GCBC, and CFGRL uses w = 3 for all tasks. The paper shows that w > 1 corresponds to a product policy pi_hat(a|s) p(g|s,a)^w, which provably improves on the w = 1 policy.

Experiments use the 'oraclerep' variants of OGBench goal-conditioned tasks (ground-truth goal representations), MLP [512]x4 with GELU, 1M gradient steps, batch 1024 for state-based tasks, success rate averaged over 8 seeds. Baselines are Gaussian BC, flow BC, Gaussian GCBC and flow GCBC.

### Claim
On OGBench pointmaze-giant-navigate (state-based, oraclerep), a flat flow policy sampled with CFG weight w = 3 (CFGRL) reaches 30 ± 10% success versus 4 ± 2% for flow GCBC (w = 1) and 2 ± 2% for Gaussian GCBC; on humanoidmaze-medium-navigate it reaches 19 ± 6% versus 8 ± 3% for flow GCBC.

### Claim Source
Table 3, page 9

### Metric
Goal-reaching success rate (%) on OGBench evaluation goals, higher is better; ± is standard deviation over 8 seeds (state-based tasks) or 4 seeds (pixel tasks)

### Comparison
CFGRL (flow policy, guidance w = 3) vs. flow GCBC (w = 1), flow BC (w = 0), Gaussian GCBC and Gaussian BC, all trained without a value function

### Falsification Criterion
On pointmaze-giant-navigate with 8 seeds, CFGRL at w = 3 does not exceed flow GCBC by more than the seed std (e.g. CFGRL mean below ~15% while flow GCBC stays near 4%), or on humanoidmaze-medium-navigate CFGRL is not above flow GCBC.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x736 at 0x1CBC7D4F260>

### Image Kind
table

### Caption
Table 3: Improving on GCBC. CFGRL consistently improves performance over GCBC across the board. Numbers at or above the 95% of the best performance in each category are boldfaced, as in OGBench [57].

### Arxiv Url
https://arxiv.org/abs/2505.23458

### Openreview Url
https://openreview.net/forum?id=aQYvs5JZpu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2505.23458

###  Split
train

---
