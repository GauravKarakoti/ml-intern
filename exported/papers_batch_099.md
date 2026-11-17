# NeurIPS 2026 Papers — Batch 99

## Paper 981
### Arxiv Id
2611.05083

### Title
Manifold Embedding of Deep Image Features for Image Matching via Neural Adjoint Maps

### Authors
['Nafie El Amrani', 'Moritz Heep', 'Florian Bernard']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Semantic correspondence means finding matching points between images of different object instances from the same category (for example two different cars). Features from foundation models such as DINOv2 and Stable Diffusion are strong descriptors, and zero-shot methods usually match them by nearest-neighbour (NN) search. NN matching has no notion of global structure, so dense matches are noisy and not smooth. Functional maps, which regularise matching through a low-dimensional spectral basis of the Laplace-Beltrami operator (LBO), work well for 3D shapes, but a flat image grid has no informative geometry from which to build such an operator.

### Method
Each image's deep feature map is treated as a 2D surface embedded in feature space: every feature-map pixel is a vertex of a quad mesh whose d-dimensional position is its feature vector. A discrete LBO L = M^-1 K is derived with Galerkin's method using bilinear hat functions, the metric tensor g_ij = <d_i E, d_j E> of the embedding, four-point quadrature and a lumped mass matrix, so no kernel scale has to be chosen (unlike the graph Laplacian of Cheng et al. [16]). The first k = 50 eigenfunctions are computed with Lanczos. Stable Diffusion (v1.5) features are used to build the LBO.

For each image pair, a Neural Adjoint Map (NAM) h_theta (a bias-free linear layer plus a residual 2-hidden-layer MLP of width 128, LeakyReLU, output scaled by 0.01) is optimised from scratch with Adam (lr 1e-2, 200 iterations) to minimise ||Phi_s - Pi_ts h_theta(Phi_t)||_F^2, where Pi_ts is the NN correspondence between DINOv2-ViT-B/14 features of the two images. The final dense map is NN search between Phi_s and h_theta(Phi_t). Neural ZoomOut refinement is not used for the reported numbers. The evaluation is PCK@0.05 (threshold relative to image size) on the TSS dataset (400 pairs from FG3DCar, JODS, PASCAL).

### Claim
On TSS dense correspondence, the method (SD-v1.5 LBO + DINOv2-ViT-B/14 NAM, k = 50) reaches PCK@0.05 of 86.7 weighted average (84.3 unweighted), versus 78.7 (75.4) for nearest-neighbour matching on concatenated SD + DINOv2 features (FUSE) and 78.9 (75.6) for the spectral baseline of Cheng et al., and also above the best zero-shot NN baseline, CleanDIFT, at 85.5 (83.1).

### Claim Source
Table 1, page 8

### Metric
PCK@0.05 on TSS (higher is better), threshold 0.05 x image size; per-subset values plus unweighted (Avg.) and pair-count-weighted (Wtd. Avg.) averages. No error bars in Table 1; Table A9 reports 86.7 +/- 0.034 (std over 10 NAM initialisation seeds; the value matches the weighted average) for Ours; no variance is reported for any baseline.

### Comparison
Ours vs. zero-shot NN matching on DINOv1, DINOv2, DINOv3, Stable Diffusion, CleanDIFT, FUSE (SD + DINOv2) and Fuse2Match features, and vs. the functional-map method of Cheng et al. [16]

### Falsification Criterion
Running the released pipeline on TSS gives a weighted PCK@0.05 that is not clearly above NN (FUSE) on the same SD + DINOv2 features (e.g. gap of less than ~3 points instead of ~8), or that falls at or below NN (CleanDIFT) at 85.5.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x688 at 0x1CBE011F7A0>

### Image Kind
table

### Caption
Table 1: Quantitative results (PCK@0.05↑) on the TSS dataset [85]. Methods are grouped into supervised, unsupervised and zero-shot. Our approach substantially outperforms all zero-shot baselines (bold face) and is on par with unsupervised task-specific methods. NN stands for nearest-neighbour matching. We report both the unweighted (Avg.) and weighted (Wtd. Avg.) averages over the three data subsets following [8] and [16], respectively. *: backbone fine-tuned on TSS.

### Arxiv Url
https://arxiv.org/abs/2611.05083

### Openreview Url
https://openreview.net/forum?id=pVexlKkL27

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.05083

###  Split
train

---

## Paper 982
### Arxiv Id
2611.05591

### Title
C-GRPO: Conformal Group Relative Policy Optimization

### Authors
['Arya Fayyazi', 'Seyedarmin Azizi', 'Mehdi Kamal', 'Massoud Pedram']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
GRPO trains reasoning LLMs with RL by sampling a fixed group of G completions per prompt and using within-group reward differences as the advantage. A fixed G wastes compute on easy prompts, where all completions are correct and the advantage is zero, and under-explores hard prompts, where no completion succeeds. Adaptive-budget methods exist but use heuristic stopping rules. This paper uses split-conformal calibration to decide, per prompt, when enough rollouts have been drawn, aiming to cut training compute without hurting accuracy.

### Method
C-GRPO samples rollouts on a budget grid K = {2, 4, 8, 16, 32}. For math, each prompt's extracted answers define an APS (adaptive prediction set) nonconformity score; on a held-out calibration set of 200 prompts, the current policy's scores give a conformal threshold q̂_k for each budget k. During training a prompt first gets k=2 samples; if the APS prediction set at threshold q̂_k is a singleton, sampling stops, otherwise the prompt is expanded to the next grid point, up to 32. The miscoverage level δ is set automatically from the policy's solve rate at k=32 (δ = clip(1 − solve rate + 0.05, 0.05, 0.95)), and thresholds and δ are re-calibrated every 50 steps with the current policy. Zero-variance groups are dropped and advantages are normalised over the whole batch.

Setup for the claim: Qwen2.5-7B-Instruct with LoRA (r=16, α=32, dropout 0.05), AdamW lr 2e-6, batch 4, 300 steps, 2,000 GSM8K training samples, KL β=0.05, binary verifier reward. Static GRPO baselines use the identical pipeline with fixed G ∈ {2, 4, 8, 10, 16, 32, 64, 128}. Metrics: k̄_train = mean rollouts per prompt at step 300; pass@1 = Ave@32 single-sample accuracy at temperature 1 on a held-out GSM8K test split of 200–400 problems.

### Claim
On GSM8K with Qwen2.5-7B-Instruct (LoRA, 300 steps), C-GRPO uses 10.4 training rollouts per prompt versus 32 for static GRPO (G=32), a 68% reduction, while reaching pass@1 57.2% versus 54.8%, i.e. not lower than G=32 (or any static G up to 128, best 55.3%).

### Claim Source
Table 7, page 19 (also Table 2, page 9)

### Metric
Mean training rollouts per prompt k̄_train at step 300 (lower is better) and pass@1 (%) on the held-out GSM8K test split (higher is better). Single run per method, no ±; the authors give a binomial standard error of 2.5–3.5 pp for accuracies near 57%.

### Comparison
C-GRPO (adaptive budget) vs. static GRPO trained at fixed G = 2, 4, 8, 10, 16, 32, 64, 128 under the same pipeline

### Falsification Criterion
Under the same setup, C-GRPO's mean training rollouts per prompt at step 300 are not well below 32 (e.g. above 16, i.e. under 50% savings), or its pass@1 is more than about 3 pp (one binomial SE) below static GRPO with G=32.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x477 at 0x1CBE011F890>

### Image Kind
table

### Caption
Table 7: Full static-G sweep (Qwen2.5-7B-Instruct, 300 steps, 1×H100). Every static row is trained at fixed G.

### Arxiv Url
https://arxiv.org/abs/2611.05591

### Openreview Url
https://openreview.net/forum?id=TrdqzzvFCs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.05591

###  Split
train

---

## Paper 983
### Arxiv Id
2611.05742

### Title
Learning Hierarchical Patch Splitting Policies for Faster Vision Transformers

### Authors
['Aditya Gupta', 'Jean S Dandurand', 'Kai Qiu', 'Rohan Choudhury', 'László Jeni']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision Transformers split every image into a uniform grid of patches, so sequence length, and the quadratic attention cost, depend only on resolution and not on content. Adaptive patchification methods such as APT give larger patches to visually simple regions to shorten the sequence before the transformer runs, but they decide where to split using pixel-level heuristics such as local entropy. Those heuristics can waste fine tokens on busy but task-irrelevant textures and under-resolve smooth but important regions, which limits how far the token count can be cut without losing accuracy.

### Method
SPLIT keeps APT's multi-scale patch embedding but replaces the entropy rule with a learned decision network. For each coarse parent patch, a small cross-attention module uses the parent embedding as query and its four child-patch embeddings as keys/values; the pooled summary is concatenated with the parent embedding and passed to a two-layer MLP plus sigmoid to give a split probability. At inference a patch is split if p > 0.5. Classification uses a single splitting stage.

Training starts from an ImageNet-fine-tuned timm ViT checkpoint. A one-epoch warm-start trains the decision network with binary cross-entropy on pseudo-labels (split if any child's cosine dissimilarity to the parent exceeds a threshold tuned by dual ascent to hit the token budget) and also fine-tunes the backbone on these layouts. Then, with the backbone frozen, one epoch of PPO trains the policy: several masks are sampled per image, the cost is (task error + lambda * token fraction)/(1 + lambda), advantages are leave-one-out within the image, and lambda is updated by dual ascent toward the target token fraction rho. For Figure 5a, SPLIT and APT are compared on ViT-L at 336x336 with patch size 14 across several token budgets, reporting ImageNet-1K validation accuracy against the realized % of tokens.

### Claim
On ImageNet-1K with ViT-L at 336x336 (patch 14), SPLIT achieves higher validation accuracy than APT at every token budget tested, and the gap widens as the budget tightens: at about 55% of tokens SPLIT reaches ~87.6% vs. APT ~87.1% (about +0.5 pp), and around 68-70% tokens it is ~88.0% vs. ~87.6%.

### Claim Source
Figure 5a, page 8

### Metric
ImageNet-1K top-1 validation accuracy (%) vs. realized % tokens relative to the dense 577-token sequence; higher accuracy at equal tokens is better. No error bars or seeds reported; values are approximate readings from the plot.

### Comparison
SPLIT (learned cross-attention splitting policy, warm-start + PPO) vs. APT (entropy-based patch splitting) using the same multi-scale patch embedding and ViT-L 336/14 backbone, swept over token budgets.

### Falsification Criterion
At a matched token fraction of about 55-65%, SPLIT's ImageNet validation accuracy is not higher than APT's, or the gap is under roughly 0.2 pp (comparable to run-to-run noise), or the gap does not grow as the token budget shrinks from ~85% to ~55%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1416x486 at 0x1CBE011FA70>

### Image Kind
figure

### Caption
Figure 5: Comparison of our method against APT. (a) Accuracy vs. % tokens for ViT-L 336/14. (b) Sequence length distribution at same mean % tokens.

### Arxiv Url
https://arxiv.org/abs/2611.05742

### Openreview Url
https://openreview.net/forum?id=6sIQyaLLcq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.05742

###  Split
train

---

## Paper 984
### Arxiv Id
2611.05849

### Title
A low-rank decoder bottleneck bounds reliability in foundation-model perturbation prediction

### Authors
['Zheyu Zhang', 'Yuanhao Huang', 'Fan Feng', 'Jie Liu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Models that predict how cells respond to a genetic perturbation (for example a CRISPRi knockdown) are meant to help biologists choose which experiments to run. They are usually judged by aggregate accuracy over held-out perturbations, and simple linear baselines often match them on those benchmarks. To act on a single prediction, a user needs to know whether that particular prediction is reliable before running the experiment. The paper studies STATE-style predictors, where a frozen single-cell foundation-model encoder embeds control cells and a trained state-transition (ST) transformer decoder predicts post-perturbation expression. It proposes a per-prediction confidence score that can be computed without measuring the perturbation.

### Method
Three frozen encoders (SE-600M, scGPT, Tahoe-x1) are each paired with an ST decoder with the same architecture and training recipe. The decoders are trained under the STATE few-shot protocol on the Replogle–Nadig CRISPRi panel. For each target cell line (HepG2, Jurkat, RPE1, K562), the decoder trains on all perturbations of the other three lines plus the training perturbations of the target line, and it is tested on the remaining 945–1,084 perturbations of the target line. That gives 12 encoder–cell configurations. SE+ST uses the published few-shot checkpoints of Adduri et al.; scGPT+ST and Tahoe+ST were trained by the authors with the same configuration. Each prediction averages 64 predicted cells into a pseudobulk over 2,000 HVGs. Accuracy is the per-perturbation Pearson delta correlation (PDC): the Pearson correlation across genes between the predicted change (ŷ_p − predicted control) and the observed change (y_p − observed control mean).

Predicted-NN-distance is min over training perturbations q of cosine_distance(Δ_pred_p, Δ_train_q), where Δ_pred_p = ŷ_p − predicted control and Δ_train_q = y_q − observed control mean, both over the 2,000 HVGs. It is compared with four other scores computed from the prediction and the training responses: (b) the norm of the predicted response, (c) the mean cosine distance to the ten nearest training responses, (d) the Euclidean distance to the nearest training response, and (e) the alignment of the predicted response with the leading axis of the training responses. Each score is evaluated by its Spearman |ρ| with per-perturbation PDC over the held-out perturbations of each configuration. The oracle distance, computed from the observed response instead of the prediction, reaches mean |ρ| 0.88 and serves as a reference.

### Claim
Across the 12 encoder–cell-line configurations, predicted-NN-distance has mean Spearman |ρ| 0.806 with per-perturbation PDC. That is higher than the ten-nearest-neighbour mean distance (0.784), alignment with the leading training axis (0.664) and Euclidean nearest distance (0.555), with paired Wilcoxon p < 0.01 for each. Predicted-NN-distance beats (c) and (e) in all 12 configurations and beats (d) in 11 of 12.

### Claim Source
Table 15, page 31 (Appendix F.1); summarised in Section 4.3, page 8

### Metric
Spearman |ρ| between the score and per-perturbation PDC on held-out perturbations (higher is better; the sign of ρ for the distances is negative). Point estimates only, with no error bars per configuration. Significance comes from a paired Wilcoxon test over the 12 configurations.

### Comparison
Predicted-NN-distance (a) vs. the predicted-response norm (b), the mean cosine distance to the 10 nearest training responses (c), the Euclidean nearest-training distance (d) and alignment with the leading training axis (e). All scores are computed from the same predictions and the same training responses.

### Falsification Criterion
With the same models and splits, predicted-NN-distance's mean |ρ| across configurations is not above that of score (c), (d) or (e), or it falls well below about 0.8 (e.g. below 0.7). For a reduced check on the 4 SE+ST configurations, it fails to beat (c), (d) and (e) in each cell line.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x600 at 0x1CBE011FB90>

### Image Kind
table

### Caption
Table 15: Spearman |ρ| between each score and PDC on the held-out perturbations. (a) predicted-NN-distance (cosine, nearest training response); (b) norm of the predicted response; (c) mean cosine distance to the ten nearest training responses; (d) Euclidean distance to the nearest training response; (e) alignment of the predicted response with the leading axis of the training responses.

### Arxiv Url
https://arxiv.org/abs/2611.05849

### Openreview Url
https://openreview.net/forum?id=DjV66HdJ1r

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.05849

###  Split
train

---

## Paper 985
### Arxiv Id
2611.06027

### Title
Practical Estimation of the Bayes Optimal Fairness-Accuracy Tradeoff with Soft Labels

### Authors
['mohit sharma', 'Okan Koc', 'Amit Jayant Deshpande', 'Takashi Ishida', 'Gang Niu', 'Rajiv Ratn Shah', 'Masashi Sugiyama']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
The Bayes error is the lowest error any classifier can reach on a distribution. For binary classification it can be estimated without features or training, directly from soft labels c = P(Y=1|x) as the mean of min(c, 1-c), and this is used to benchmark models and detect overfitting. When a classifier must also satisfy a group-fairness constraint (demographic parity or equal opportunity), the best achievable error rises, giving a fairness-accuracy Pareto frontier. This paper asks whether that optimal frontier can also be estimated from soft labels and group membership alone, so that fair-classification algorithms can be compared against the theoretical limit.

### Method
The Bayes-optimal lambda-fair classifier is a group-dependent threshold on the soft label: for DP, predict 1 iff c >= 1/2 + (2a-1)lambda/(2 pi_a); for EOP, iff c >= 1/(2 - (2a-1)lambda/pi_1a). The soft-label dataset {(c_i, a_i)} is split into D_alpha, used to estimate the priors pi_a, pi_1a and hence the thresholds, and D_beta, used to estimate the error R = mean((1-2c_i) I(c_i >= alpha_hat_{a_i})) + pi_hat and the unfairness (difference in estimated positive rates for DP, or soft-label-weighted TPRs for EOP between groups). Algorithm 1 runs a bisection search over lambda in [0, lambda_max] if the unconstrained (lambda = 0) unfairness is positive, or [lambda_min, 0] if it is negative (lambda_max = 1/inf|w|, which the paper states as max_a pi_a for DP and max_a pi_1a for EOP), recording (error, unfairness) points until the target unfairness is reached; lambda = 0 gives the unconstrained Bayes error. No features and no model training are needed.

CIFAR-10H: soft labels are averages of about 50 human annotations per CIFAR-10 test image (setup and code from Ishida et al.); the 10 classes are grouped into two binary partitions, one used as the label and the other as the sensitive attribute. Baselines trained or post-processed on the same data: Fairlearn Exponentiated Gradient (Exp-Grad), FairRet, OxonFair, and (DP only) MIFPO, which is fed the same soft scores. Results are averaged over 5 runs.

### Claim
On CIFAR-10H, the soft-label estimate of the optimal fairness-error tradeoff lies well to the left of every trained fair classifier: at near-zero unfairness the estimated error is about 0.08 (DP) and about 0.035 (EOP), versus about 0.10-0.12 for Exp-Grad and OxonFair under DP and about 0.13-0.17 for FairRet, Exp-Grad and OxonFair under EOP.

### Claim Source
Figure 2 (top row), page 10

### Metric
Test error rate (x-axis) vs. signed unfairness (DP or EOP difference, y-axis); a lower error at the same unfairness is better and the Bayes-optimal frontier should lower-bound all classifiers. Points are averaged over 5 runs; the main text does not define the error bars, and the paper's checklist says only that 'the experiments are performed with bootstrapping' (it does not say whether the bars are std, SE or a CI). Values below are read off the plot and are approximate.

### Comparison
Soft-label estimated Bayes-optimal tradeoff (Algorithm 1) vs. Fairlearn Exp-Grad, FairRet, OxonFair (and MIFPO for DP) on the same CIFAR-10H binary task

### Falsification Criterion
Re-running the estimator and baselines on CIFAR-10H, some trained fair classifier reaches a test error at or below the estimated frontier at matched unfairness (e.g. EOP |unfairness| <= 0.02 with error <= ~0.04), or the estimated error at near-zero unfairness is not clearly below the best baseline (gap under ~0.02 for DP or ~0.05 for EOP).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x1055 at 0x1CBE011FCB0>

### Image Kind
figure

### Caption
Figure 2: Unfairness-error tradeoffs on Cifar-10H and the Adult Dataset, for Demographic Parity (DP) and Equal Opportunity (EOP) constraints. The proposed estimate (green) establishes a lower bound against competing algorithms, except MIFPO (red), which computes a high-variance data-dependent lower bound different from the Bayes optimal. Dotted lines denote the unconstrained Bayes Optimal classifier at λ = 0.

### Arxiv Url
https://arxiv.org/abs/2611.06027

### Openreview Url
https://openreview.net/forum?id=kTv8UGGoPJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.06027

###  Split
train

---

## Paper 986
### Arxiv Id
2611.06438

### Title
Understanding the Out-of-Distribution Generalization of Chain-of-Thought Reasoning in LLMs

### Authors
['Nuojing Liang', 'Xiaotong Yuan', 'Pan Zhou']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Chain-of-thought (CoT) training and prompting improve LLM reasoning, but it is not well understood why a model trained on short or partial reasoning traces can solve longer, unseen compositions of steps. The paper frames CoT as compositional out-of-distribution generalization: the model only sees in-distribution single-step transitions (state -> next update) and must chain them at test time. It proves that the target-task risk is bounded by the sum of per-step risks with a depth-independent O(k) factor, and an estimation term growing like sqrt(T/n) in the number of steps T. The experiments test the qualitative prediction that a shared step predictor trained with explicit intermediate states generalizes from short to long chains, while direct input-to-answer training does not.

### Method
Atom-Task: sequences over a six-symbol alphabet are transformed by chains of five atomic operations (Reverse, Substitute symbol pairs, Duplicate each symbol, Deduplicate consecutive repeats, Rotate first element to the end). In the CoT format each step writes the remaining task chain, the current input, the output and the updated chain (explicit state tracking); the No-CoT format trains the model to emit only the final output. Training sets are matched to about 5,000 atomic transitions: Single-Step (5k one-step samples), Three-Step (1.66k three-step samples), Mixed 3+5 (833 three-step plus 500 five-step chains using at most 2 distinct operations).

Qwen3-4B is fine-tuned with LoRA (rank 16, alpha 32, all attention and MLP linear layers) for 3 epochs at lr 5e-5 on one RTX 4090, separately in CoT and No-CoT formats, and evaluated by exact-match accuracy on held-out 3-, 5-, 7- and 9-step test sets of 500 samples each (max_new_tokens 2048). Each configuration is run with seeds 42, 2026 and 12345.

### Claim
With Qwen3-4B LoRA-fine-tuned on Atom-Task chains of only 3 steps, CoT-format training reaches 95.73 ± 0.68 / 88.87 ± 1.54 / 79.27 ± 3.03 % exact-match accuracy on unseen 5-, 7- and 9-step chains, whereas No-CoT training on the same chains reaches only 30.20 ± 0.65 / 11.00 ± 0.85 / 5.13 ± 0.09 %; with single-step training only, CoT still gets 91.80 % on 3-step chains vs. 10.93 % for No-CoT.

### Claim Source
Table 1, page 8

### Metric
exact-match accuracy (%) on 500 held-out test chains per length, higher is better; mean ± std over 3 seeds (42, 2026, 12345)

### Comparison
CoT-format vs. No-CoT-format fine-tuning of Qwen3-4B on the same training chains (Single-Step, Three-Step, Mixed 3+5), evaluated on longer test chains

### Falsification Criterion
With 3-step training, CoT accuracy on 7- or 9-step test chains is not far above No-CoT accuracy (e.g. the gap is under ~20 points), or CoT accuracy collapses at 9 steps to the No-CoT level.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x258 at 0x1CBE011FD10>

### Image Kind
table

### Caption
Table 1: Accuracy (%) by training data and test steps. All entries are means over 3 seeds (42, 2026, 12345); standard deviations are shown as subscripts.

### Arxiv Url
https://arxiv.org/abs/2611.06438

### Openreview Url
https://openreview.net/forum?id=CwFstPZgCZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.06438

###  Split
train

---

## Paper 987
### Arxiv Id
2611.06991

### Title
Robust Stream Classification using Time Neutralising Decision Trees

### Authors
['Brandon Gower-Winter', 'Georg Krempl']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In stream classification the data distribution can change over time (concept drift). As a result, old training examples can conflict with the current concept and hurt a deployed model. The usual approach pairs incremental trees such as Hoeffding Trees with drift detectors that reset the model. Drift detectors only say when drift happened, not where in feature space, and the reset throws away information that might become relevant again. Recent work suggests that when instances can be stored, simply retraining batch learners on recent data beats incremental stream learners. This raises the question of whether a batch tree can learn which stored instances to keep.

### Method
A Time Neutralising Tree (TNT) is a batch information-gain decision tree that also receives each instance's arrival index t during training. At each node it compares the best split on time with the best feature split. If BestTimeSplit > BestFeatureSplit + λ (λ = 0.2), it builds a subtree that splits only on time until purity, N_min = 20 or an information-gain floor τ = 0.05 is reached. It then runs a Mann-Whitney U test (α = 0.05) comparing each older time leaf's label distribution with the most recent leaf's. Leaves that do not differ significantly are kept, the rest are discarded ("neutralised"), and the feature split is recomputed on the kept instances. Time is not used at inference. Impure leaves use a logistic-regression model, and 15 split thresholds are considered per feature. Hyperparameters were tuned only on 5 synthetic streams.

Evaluation is test-then-train on 24 real and semi-real USP DS streams, with numeric features standardised. Batch models are retrained from scratch every 50 instances. DT_n is a scikit-learn decision tree (min_samples_leaf = 10) trained on the last n instances. TNT500 uses the same protocol on the last 500 instances, and TNT/DT∞ train on all past instances. The metric is Cohen's kappa over each block of 50 instances (the first 50 are a warm start), averaged over the stream and over 10 seeded replicates. Methods are ranked per stream with a Mann-Whitney U test (Holm-Bonferroni) and summarised as a mean rank and a critical-difference diagram.

### Claim
With the same 500-instance sliding window and the same retraining every 50 instances, TNT500 gets a higher mean prequential Cohen's kappa than a plain decision tree (DT500) on 17 of 24 USP DS streams and a better mean rank (4.79 vs. 5.21). The largest gains are on Yoga (0.55 vs. 0.47), Rialto (0.65 vs. 0.57) and Keystroke (0.88 vs. 0.83), with Insects-Reoccurring (0.60 vs. 0.56) among several streams gaining 0.04.

### Claim Source
Table 7, page 23 (appendix); also Figure 4b, page 9, and Table 8, page 24

### Metric
Cohen's kappa over consecutive 50-instance blocks, averaged over the stream and 10 replicates (higher is better). Table 7 reports no ± values. Significance is given only as per-stream Mann-Whitney U tests (bold/underline, Table 8 ranks) and a CD diagram (Fig. 3).

### Comparison
TNT500 vs. DT500, with the same window, retraining cadence and data. Secondary: TNT (all data) vs. DT∞, with mean ranks 5.21 vs. 7.02. Incremental trees and drift-detector-reset Hoeffding Trees are also listed.

### Falsification Criterion
Using the authors' protocol, TNT500's mean kappa is not higher than DT500's on most streams, or the specific gains on Yoga, Rialto, Insects-Reoccurring and Keystroke disappear (e.g. TNT500 − DT500 ≤ 0.01 on those streams over 10 replicates).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1950x1011 at 0x1CBE011FEC0>

### Image Kind
table

### Caption
Table 7: Cohen's Kappa for each method (column) and data stream (row). Bolded values indicate the statistically best performing method. Underlined values are used to indicate top performing methods when no single method is best. Mean rank per method is reported with a bold value indicating lowest (best) rank. * Dataset not large enough to statistically distinguish performance over entire stream.

### Arxiv Url
https://arxiv.org/abs/2611.06991

### Openreview Url
https://openreview.net/forum?id=0Qrvmgx85z

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.06991

###  Split
train

---

## Paper 988
### Arxiv Id
2611.08035

### Title
Should We Pay This Much for Robustness? Efficient Proxy Certificates with Marginal Guarantees

### Authors
['Sayed Soroush Haj Zargarbashi', 'Mohammad Sadegh Akhondzadeh', 'Aleksandar Bojchevski']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Randomized smoothing (RS) gives model-agnostic robustness certificates for any black-box classifier, but each certified input costs thousands of noisy forward passes (e.g. 2000), which is too expensive for large models or high-throughput deployment. Deterministic verifiers are cheap at test time but need white-box access and do not scale to large architectures. This paper asks whether one can drop pointwise soundness and instead guarantee only that, over future inputs (clean or adversarially perturbed), at most a fraction α are approved while their prediction is actually flipped, in exchange for certifying with one forward pass.

### Method
ProxC replaces the expensive certificate with a thresholded proxy ĥ(z, λ) = I[f(z)_y > λ] evaluated on a single Gaussian-noised copy of the input (σ = 0.5). The threshold λ is calibrated on an unlabeled holdout set D_n with conformal risk control: the backbone RS certificate (2000 MC samples, 50 for the majority-vote label and 1950 for the certificate) is run once on each calibration point; points it certifies contribute zero risk, and λ* is the smallest value for which the one-point-corrected empirical rate of proxy approvals (on one noise draw per point) among non-certified points is ≤ α_r = c↓(α, B⁻¹), the Gaussian-smoothing lower bound of α at radius r (Eq. 6, Prop. 2). Smoothing bounds then transfer the marginal guarantee to all ℓ2 perturbations within radius r.

For Table 13 the backbone is the Cohen et al. (2019) ResNet-110 trained with σ = 0.5 noise on CIFAR-10. The RS certificate is computed once on all 10,000 test images; for each calibration size n, 500 random calibration sets are drawn and the remaining images serve as test points. Reported are the proxy's empirical false-approval risk (approved and not certified by the backbone) and certified ratio (CR, fraction approved), with α = 5%, at r ∈ {0, 0.12, 0.25, 0.5}.

### Claim
On CIFAR-10 (ResNet-110, σ = 0.5, α = 5%) with n = 500 unlabeled calibration points, the single-forward ProxC proxy at r = 0.12 has false-approval risk 2.80 ± 0.76% (target α_r = 2.97%) and certifies 47.0 ± 3.9% of test images, versus 71.1% for 2000-sample randomized smoothing; at r = 0 it gives risk 5.00 ± 0.93% (α_r = 5.00%) and CR 69.4 ± 3.4% vs. 81.3%.

### Claim Source
Table 13, page 26 (Appendix E)

### Metric
False-approval risk (%, should be ≤ α_r on average) and certified ratio (%, higher is better); ± is std over 500 random calibration splits

### Comparison
ProxC proxy certificate (1 forward per test point for the certification decision) vs. its randomized-smoothing backbone certificate (1950 forwards) on the same test images, across calibration-set sizes n from 25 to 5000

### Falsification Criterion
With n = 500 calibration points, the mean false-approval risk over many calibration splits clearly exceeds α_r (e.g. > 3.3% at r = 0.12 or > 5.5% at r = 0), or the proxy's mean certified ratio at r = 0.12 falls well below the reported range (e.g. < 39%, about two std below 47.0%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x400 at 0x1CBE011FF20>

### Image Kind
table

### Caption
Table 13: Effect of the calibration-set size n = |D_n| on CIFAR-10 (ResNet-110, σ = 0.5, α = 5%). Proxy risk and certified ratio (CR) in %, mean ± std over 500 random calibration splits; the test set is all images not used for calibration. Infeasible: 1/(n + 1) > α_r, so the proxy approves nothing.

### Arxiv Url
https://arxiv.org/abs/2611.08035

### Openreview Url
https://openreview.net/forum?id=KfO6qMzPTr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.08035

###  Split
train

---

## Paper 989
### Arxiv Id
2611.08128

### Title
FreeOcc: Decoupling Ego-Motion for Efficient 4D Occupancy Forecasting via Continuous Flow Matching

### Authors
['Zeping Zhang', 'Zhuoya Zhao', 'Samy Metari', 'Robert Laganiere']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
4D occupancy forecasting predicts a sequence of future 3D voxel occupancy grids from recent LiDAR sweeps, which gives a motion planner the scene's future geometry without explicit detection or tracking. Recent world models (OccWorld, ViDAR, Copilot4D) learn to separate the ego vehicle's own motion from the motion of other agents using cross-attention or deep recurrence, which costs parameters and latency. FreeOcc's premise is that the ego vehicle's future trajectory is already known from the planner. An explicit SE(2) warp can therefore remove ego-motion, so the learned model only has to handle residual scene dynamics.

### Method
Each of K = 4 past LiDAR sweeps is encoded into a BEV feature map by a PointPillars encoder with a sinusoidal range encoding and a ResNet-FPN. The sweeps are fused by a two-layer ConvGRU with timestamp embeddings and a delay-aware gate, giving a present-state map H_t. For each of N = 6 future steps (0.5 s apart), H_t is warped into the future ego frame with a bilinear SE(2) affine warp built from the known future ego pose (odometry in training, planner at deployment). A ConvGRU then adds a residual on top of the warped map, giving the BEV prior C_tau.

Each prior C_tau is decoded two ways. A discriminative 3D decoder predicts occupancy logits and a per-voxel log-variance. A 3D U-Net velocity field is trained with conditional flow matching on the binary occupancy grid, with loss weights that up-weight occupied voxels and voxels where the decoder is uncertain. At inference the flow model is integrated with a 10-step midpoint ODE. FreeOcc-E blends the two outputs per voxel with weight sigmoid(-log-variance) on the decoder. Training uses a composite loss (focal BCE, Lovasz, Dice, sparsity, temporal consistency, ray-traced free-space, mass conservation, velocity TV smoothness, range weighting, heteroscedastic uncertainty) on nuScenes with a 200x200x16 grid at 0.4 m over [-40, 40] m. The metric is class-agnostic voxel IoU against future LiDAR-derived occupancy, averaged over the 6 horizons.

### Claim
On nuScenes 4D occupancy forecasting (200x200x16 grid, 0.4 m, 6 horizons over 3 s), FreeOcc-E reaches 32.1% average class-agnostic mIoU against 28.9% for OccWorld retrained from scratch under the same protocol. FreeOcc-E is higher at every horizon (43.6 vs 39.7 at tau=1, 24.9 vs 21.6 at tau=6) and also higher on F1 (49.6 vs 44.8).

### Claim Source
Table 2, page 8

### Metric
Class-agnostic 3D voxel IoU (%) per horizon and averaged, plus precision, recall and F1; higher is better. Single run; the paper reports no standard deviations, seeds or confidence intervals.

### Comparison
FreeOcc-E (uncertainty-blended decoder + flow-matching ODE) vs. OccWorld trained from scratch with its released code on the same data and metric; also vs. FreeOcc-D (decoder only, 28.4) and FreeOcc-G (ODE only, 30.3). 4D-Occ and ViDAR are evaluated by voxelizing their point-cloud outputs.

### Falsification Criterion
A faithful reimplementation of FreeOcc-E, trained and evaluated on nuScenes under this protocol, does not beat a retrained OccWorld on average mIoU by a clear margin (e.g. the gap is under about 1.5 points or reverses), or the gap disappears across a few seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x416 at 0x1CBE0160110>

### Image Kind
table

### Caption
Table 2: 4D Occupancy Forecasting on nuScenes. Evaluated via Class-Agnostic 3D Voxel mIoU (%) ↑. * Indicates the models whose output point clouds we voxelize for evaluation.

### Arxiv Url
https://arxiv.org/abs/2611.08128

### Openreview Url
https://openreview.net/forum?id=mu2BHamTXA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.08128

###  Split
train

---

## Paper 990
### Arxiv Id
2611.08216

### Title
ProQuant: Progressive Quantization-aware Training for Edge MLLMs

### Authors
['Yufei Xue', 'Yushi Huang', 'Jiawei Shao', 'Pingcheng Dong', 'Yonghao Tan', 'Shiyao Li', 'Kwang-Ting Cheng', 'Jun Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multimodal LLMs are expensive to run on edge devices, and quantizing both weights and activations to low bit-widths (W4A8, W4A4) cuts memory and compute. Post-training quantization works at W8A8 but loses a lot of accuracy at 4-bit, especially for the small 2B-4B models suited to edge deployment. Quantization-aware training (QAT) can recover accuracy, but MLLMs face two extra problems: open multimodal fine-tuning data does not match the model's own output distribution, and quantization damages multimodal understanding and language modeling at the same time.

### Method
ProQuant is a weight-activation QAT recipe for MLLMs (vision encoder frozen; LLM backbone weights and quantization scales trained with STE). Self-relabeling (SRL): the prompts of LLaVA-680K are kept but the responses are regenerated by the full-precision target model itself (vLLM sampling, top_p 0.8, top_k 20, temperature 0.7, max 512 tokens). Progressive block activation (PBA): for each decoder layer a vision-sensitivity factor tau (mean output-gradient magnitude on vision tokens divided by that over all tokens) is computed; quantization is first enabled for the 50% of layers with the highest tau, then 75%, 88% and 100% at 30%, 40% and 50% of training (logarithmic schedule), with the other layers running in full precision until activated.

The loss is alpha * forward KL + (1 - alpha) * reverse KL to the BF16 teacher plus beta * cross-entropy on the SRL labels. Training is 5 epochs on one 8xH200 node (per-device batch 32, grad accumulation 2, AdamW, constant LR). The LLM-QAT baseline is adapted to multimodal inputs and trained with the same data, budget and optimization settings. Evaluation uses LMMs-Eval on AI2D, ChartQA, DocVQA, MMMU, ScienceQA, SeedBench and TextVQA (Avg. is the mean of these seven) plus MME.

### Claim
On Qwen3-VL-2B-Instruct at W4A8, ProQuant reaches a 7-benchmark average accuracy of 72.54 (BF16: 73.63), vs. 65.94 for LLM-QAT trained with the same data, budget and optimizer, a gain of 6.6 points.

### Claim Source
Table 1, page 6

### Metric
Average accuracy (%) over AI2D, ChartQA, DocVQA, MMMU, ScienceQA, SeedBench, TextVQA (higher is better); single run, no seeds or error bars reported

### Comparison
ProQuant vs. LLM-QAT (matched data, budget, optimization) and PTQ baselines SmoothQuant and MBQ, all at W4A8 on Qwen3-VL-2B-Instruct; BF16 as the reference

### Falsification Criterion
A matched re-run in which ProQuant's W4A8 average on Qwen3-VL-2B is not clearly above LLM-QAT's (gap well under the reported 6.6 points), or in which ProQuant falls more than about 1 point short of BF16 (73.63) where the paper reports a 1.09-point drop.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1194x930 at 0x1CBE0160230>

### Image Kind
table

### Caption
Table 1: Weight-activation quantization results for Qwen VL series. The headers represent model architectures, bitwidth, quantization methods, AI2D, ChartQA, DocVQA, MMMU, ScienceQA, SeedBench, TextVQA, average accuracy, and MME scores, respectively. The superscript † indicates down_proj activations are quantized to 8-bit under W4A4 settings.

### Arxiv Url
https://arxiv.org/abs/2611.08216

### Openreview Url
https://openreview.net/forum?id=vCwUxyqgph

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.08216

###  Split
train

---
