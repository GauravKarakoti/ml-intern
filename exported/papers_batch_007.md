# NeurIPS 2026 Papers — Batch 7

## Paper 61
### Arxiv Id
2510.13879

### Title
Catch Your Breath: Adaptive Computation for Self-Paced Sequence Production

### Authors
['Alexandre Galashov', 'Matt Jones', 'Nan Rosemary Ke', 'Yuan Cao', 'Vaishnavh Nagarajan', 'Michael Mozer']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
One way to give a transformer more computation per token without making it deeper is to insert <pause> tokens into the input stream, so each real token gets extra parallel forward steps before the next prediction. The standard recipe (Think Before You Speak, TBYS; Goyal et al. 2024) trains with ordinary cross-entropy read out only at the last pause, so the model cannot decide for itself when it is ready and, under causal masking, has to be ready to answer at every step. The paper asks whether letting the model choose when to read out within a fixed pause budget makes better use of the same compute.

### Method
Catch Your Breath (CYB) inserts M-1 pause tokens after every real token (all pauses get the RoPE position of the preceding real token and distinct identities <pause1>, <pause2>, ...). At each step i the model outputs a <don't know> probability d_i (a repurposed unused vocabulary token, renormalised out of the next-token distribution and initialised with a high prior of 0.9 by adding a logit offset) and a next-token distribution whose target probability is t_i. With no forced stops (omega = 0:...:0:1) and no discounting (gamma_i = 1), the step at which the model answers has probability Pr(S=i) = (1 - d_i) * prod_{j<i} d_j (d_M = 0), and the loss per token is -log sum_i Pr(S=i) t_i. All pause steps are computed in parallel in one causal pass, so compute and memory equal TBYS.

TBYS uses the same pause insertion and position scheme but the loss -log t_M (cross-entropy at the final pause only). Pretrained Gemma3-4B is fine-tuned on 6.4M C4 sequences of 2048 real tokens (expanded to 4096/6144/8192 with 1/2/3 pauses), batch 64, 100k iterations, cosine LR with peak 1e-4/sqrt(d_model). Evaluation is perplexity of the real tokens on 160k C4 validation sequences (59.8M tokens); for CYB the prediction is the expected-accuracy mixture over readout steps implied by the loss. Baselines without pauses are fine-tuned on 2048 real tokens (data-matched) and on 8192 real tokens (compute-matched, 'Baseline 4xseq').

### Claim
Fine-tuning Gemma3-4B on C4 with 3 pause tokens after every real token, the CYB loss reaches C4 eval perplexity 10.131 vs. 10.359 for TBYS cross-entropy under identical pauses, data and compute (3-seed values 10.131/10.134/10.129 vs. 10.359/10.360/10.358); CYB with 1 pause (10.351) also matches TBYS with 3 pauses.

### Claim Source
Table F.2 (Appendix F.1), page 22; seed replications in Section 4 text, page 6; same comparison shown in Figure 3 (right)

### Metric
C4 validation-set perplexity (lower is better). The table reports single values; the text reports three replications (different data order) for baseline, CYB-3-pause and TBYS-3-pause only, with spread ~0.005. No error bars for 1- and 2-pause variants.

### Comparison
CYB vs. TBYS at 1, 2 and 3 pauses per token, matched in pause insertion, position encoding, data and compute; plus no-pause baselines (data-matched and 4x-sequence compute-matched)

### Falsification Criterion
With matched fine-tuning (same model, data, pauses and budget), CYB with 3 pauses does not achieve lower C4 eval perplexity than TBYS with 3 pauses by clearly more than the seed-to-seed spread (e.g., the gap is below ~1% relative or reverses).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x450 at 0x1CBD1D2DF70>

### Image Kind
table

### Caption
Table F.2: Results for fine-tuned (on C4) Gemma3-4B. Perplexity on eval set of C4. For relative improvement, we use the formula (5). In bold we highlight the best result – the lowest perplexity and the highest relative improvement.

### Arxiv Url
https://arxiv.org/abs/2510.13879

### Openreview Url
https://openreview.net/forum?id=RfZGk8kzTr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.13879

###  Split
train

---

## Paper 62
### Arxiv Id
2510.16014

### Title
STAR: Boosting Time Series Foundation Models for Anomaly Detection Through State-Aware Adapter

### Authors
['Hanyin Cheng', 'Ruitong Zhang', 'Yuning Lu', 'Yang Shu', 'Peng Chen', 'Yuan Jun', 'Meng Wang', 'Bin Yang', 'Chenjuan Guo']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Time series foundation models (TSFMs) are increasingly used for multivariate time series anomaly detection. Industrial data often mixes numerical sensor channels (flow, speed) with discrete state variables (valve open/closed, machine position, day of week) that act as conditions on how the numerical channels should behave. TSFMs usually embed state variables with the same linear layers as numerical ones, and the authors show (Figure 1c) that adding state variables this way gives little benefit or even hurts detection. The paper asks whether a dedicated fine-tuning adapter that treats state variables as categorical conditions can recover that lost information.

### Method
STAR is an adapter trained during fine-tuning while the TSFM backbone is frozen; only the numerical variables pass through the backbone. A State Extractor embeds each state variable from sinusoidal encodings of its variable index and current state value, routed (soft top-K) into a small learnable State Memory of N vectors with a load-balancing loss, followed by MLP intra/inter-patch temporal encoders and a weighted aggregation over state variables to give one state embedding per patch. A Conditional Bottleneck Adapter modifies backbone weights as ΔW = A R B ⊙ D, where A and B come from a frozen truncated SVD of the pretrained weight and the r×r matrix R (with a learned dynamic row mask) and vector D are generated per patch from the state embedding. A Numeral-State Matching module trains patch-level numeral and state embeddings with an InfoNCE contrastive loss (matched patch = positive).

Training loss is numerical reconstruction + λ1·load-balance + λ2·matching. At test time the anomaly score is the reconstruction MSE (averaged over numerical variables) multiplied by a softmax of the interpolated patch-level matching score. Table 1 fine-tunes each backbone (DADA, UniTS, Moment, Timer) on 10% of the downstream data under three regimes: standard fine-tuning, LoRA fine-tuning, and STAR, on MSL, SMAP, SWaT, Genesis and NYC, reporting threshold-free AUC-ROC, VUS-ROC and VUS-PR.

### Claim
On the Genesis dataset, adding STAR to a frozen TSFM gives higher VUS-ROC than the stronger of LoRA and standard fine-tuning of the same backbone for all four backbones: DADA 0.911 vs 0.832 (standard; LoRA 0.818), UniTS 0.850 vs 0.777 (LoRA), Moment 0.950 vs 0.908 (LoRA), Timer 0.944 vs 0.887 (LoRA).

### Claim Source
Table 1, page 8

### Metric
VUS-ROC (V-R), higher is better; AUC-ROC and VUS-PR also reported. Single numbers per cell; no seeds, standard deviations or confidence intervals are reported.

### Comparison
Backbone + STAR vs. the stronger of Backbone + LoRA and standard fine-tuning (LoRA for UniTS, Moment and Timer; standard fine-tuning for DADA) for DADA, UniTS, Moment and Timer, each fine-tuned on 10% of the Genesis data

### Falsification Criterion
Re-running the three fine-tuning regimes on Genesis, STAR's V-R fails to exceed the better of LoRA and standard fine-tuning for at least two of the four backbones, or the average margin over that baseline falls below ~0.02 or within the seed-to-seed spread of the reproduction.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x597 at 0x1CBD1D2E090>

### Image Kind
table

### Caption
Table 1: Results of adapters for different TFSMs. The better results are highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2510.16014

### Openreview Url
https://openreview.net/forum?id=KCWC9dFVBr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.16014

###  Split
train

---

## Paper 63
### Arxiv Id
2510.16157

### Title
Zeroth-Order Sharpness-Aware Learning with Exponential Tilting

### Authors
['Xuchen Gong', 'Tian Li']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Zeroth-order (gradient-free) optimizers such as MeZO fine-tune language models using only loss evaluations at randomly perturbed parameters, so they need about as much memory as inference. The standard two-point estimator implicitly minimizes the average loss in a neighborhood of the parameters, which acts as a weak sharpness penalty (the Hessian trace). First-order sharpness-aware minimization (SAM) instead penalizes the worst-case loss in the neighborhood, which tends to find flatter minima that generalize better and are more robust to label noise, but it needs backpropagation and extra memory. The paper asks whether a zeroth-order method can target a SAM-like objective at no extra cost.

### Method
ZEST minimizes the tilted SAM objective F_t(x) = (1/t) log E_eps[exp(t f(x+eps))], which interpolates between the average loss (t -> 0, i.e. MeZO) and the max loss (t -> infinity, i.e. SAM). Per step it samples k random Gaussian directions v_i (regenerated from seeds rather than stored), evaluates the minibatch loss at x + rho v_i and x - rho v_i, forms a_i^± = exp(t f(x ± rho v_i)) normalized by their sum Z, and updates x <- x - eta (w_i / (t rho)) v_i for each i. ZEST_N uses w_i = ā_i^+ - ā_i^- (naive ratio-of-expectations plug-in). ZEST_BC multiplies this by a bias-correction factor.

Experiments use the MeZO code base, data processing and prompts (Malladi et al., 2023). RoBERTa-base is fine-tuned with prompts on 8 GLUE-style tasks, sampling 512 training examples per class. In the noisy variant, 30% of training labels are switched uniformly at random to another label. Zeroth-order settings: Gaussian perturbations, rho = 0.002, k = 5, batch size 128, learning rate tuned over {2e-5, 1e-5, 5e-6}, up to 700 epochs with early stopping, t tuned over {1, 5, 20} on validation data (MeZO is ZEST with t = 0). Test accuracy is reported.

### Claim
When RoBERTa-base is fine-tuned on 512 examples per class with 30% of labels flipped, ZEST_N beats MeZO in test accuracy by 5.9 points on QQP (68.3 vs. 62.4), 5.7 on SNLI (64.9 vs. 59.2) and 3.1 on MNLI (63.4 vs. 60.3), with identical zeroth-order budget and memory.

### Claim Source
Table 3, page 9

### Metric
Test accuracy (%), higher is better; single number per cell, no error bars or seed count reported

### Comparison
ZEST_N (tilted zeroth-order estimator, t tuned in {1,5,20}) vs. MeZO (vanilla two-point zeroth-order estimator, equivalent to t = 0) on RoBERTa-base with 30% noisy labels; first-order SGD/ESAM/SAM/TSAM shown for reference

### Falsification Criterion
Over several seeds with the same tuning grids, ZEST_N's mean test accuracy on noisy QQP, SNLI and MNLI does not beat MeZO's by clearly more than the seed-to-seed spread (e.g. the gap falls below ~1 point or flips sign on at least two of the three tasks).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x391 at 0x1CBD1D2E1E0>

### Image Kind
table

### Caption
Table 3: Experiments on RoBERTa-Base (512 training examples per class with 30% noisy labels). The objectives of each method are in Table 1.

### Arxiv Url
https://arxiv.org/abs/2510.16157

### Openreview Url
https://openreview.net/forum?id=8LXSBQlinu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.16157

###  Split
train

---

## Paper 64
### Arxiv Id
2510.16937

### Title
Prediction-Augmented Trees for Reliable Statistical Inference

### Authors
['Vikram Kher', 'Argyris Oikonomou', 'Manolis Zampetakis']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Prediction-powered inference (PPI) and its tuned variant PPI++ build confidence intervals for a quantity such as a population mean from a small set of n labeled samples, a large set of N unlabeled samples, and a black-box ML predictor f. They add the mean prediction on the unlabeled data to a single global estimate of the mean residual Y - f(X) from the labeled data. When the residuals vary systematically across the feature space, one global correction leaves variance unexplained, so the intervals are wider than they need to be. Narrower intervals that still have valid coverage mean fewer expensive labels are needed for the same precision.

### Method
PART (Prediction-Augmented Residual Tree) builds a CART-style binary tree over the feature space. Candidate split thresholds are midpoints between consecutive empirical quantiles (levels 1/n, ..., (n-1)/n) of each feature in the unlabeled data. Each split greedily minimizes the Variance of Mixture of Splits criterion VMS = p_left^2 * s_left^2 / n_left + p_right^2 * s_right^2 / n_right, where p is the unlabeled-data mass of the child region and s^2 is the sample variance of the labeled residuals in it. Splitting stops at maximum depth D or when a region has fewer than m labeled points. The estimate is mean_N f(X~) + sum_l p_l * rbar_l, where rbar_l is the mean residual in leaf l. The variance estimate is sum_l p_l^2 * s_l^2 / n_l, which gives a Wald interval. With depth 0, PART reduces to PPI.

For the wine experiment, the dataset is Vinho Verde wine quality (Cortez et al.) with 11 physicochemical features and a 0-10 quality score. The paper describes the dataset as 1,280 wine samples. A Random Forest classifier is trained on 20% of the data and predicts scores for the remaining 80%, which form the M evaluation samples (the paper does not state M; see caveats). For each n in {300, 375, 450, 525, 600}, n of the M samples are randomly kept as labeled and the other N = M - n are treated as unlabeled. PART with depth 2 and PPI++ are run on the same split, recording the interval width and whether the interval covers the true mean of all M labels. This is repeated 100 times per n.

### Claim
When estimating mean Vinho Verde wine quality with random-forest predictions, depth-2 PART gives narrower confidence intervals than PPI++ at every labeled size n from 300 to 600: about 0.128 vs 0.150 at n=300 and 0.093 vs 0.107 at n=600 (roughly 10-15% narrower). Both methods' coverage stays at or above the 0.90 target.

### Claim Source
Figure 4, page 17

### Metric
Average confidence-interval width over 100 random labeled/unlabeled splits (lower is better). Error bars are one standard deviation of the width across the 100 trials. Empirical coverage is also reported, against a nominal 0.90 target. Values are read off the plot.

### Comparison
PART (max depth 2) vs. PPI++ (power-tuned PPI) on identical splits, predictions and confidence level

### Falsification Criterion
Over 100 random splits, PART's average CI width at some n in 300-600 is not clearly below PPI++'s (for example, the gap is within one std of the width). Also refuted if PART's empirical coverage falls clearly below the 0.90 target, for example below about 0.85.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1325x494 at 0x1CBD1D2E240>

### Image Kind
figure

### Caption
Figure 4: Estimating the mean quality of Portugese Vinho Verde wine [20] (see Section 5 for testing methodology).

### Arxiv Url
https://arxiv.org/abs/2510.16937

### Openreview Url
https://openreview.net/forum?id=fLL6UFq9R4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.16937

###  Split
train

---

## Paper 65
### Arxiv Id
2510.17385

### Title
Strengthening LLMs for Tabular Prediction with Structural Priors

### Authors
['Pengxiang Cai', 'Zihao Gao', 'Wanchen Lian', 'Guocong Li', 'Jintai Chen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Tabular prediction is dominated by gradient-boosted trees and specialised models such as TabPFN, while LLMs, despite cross-task transfer and readable reasoning, remain weak on tables. RL post-training with GRPO has improved LLM reasoning in maths, but on tabular prediction the outcome reward is sparse (a base model often gets few rollouts right), so group-relative advantages carry little signal. This paper uses a structural prior of tables, that the label does not change when columns are reordered, to obtain denser training signal from each labelled row.

### Method
Each table row is serialised as 'The [feature] is [value].' sentences plus a task question. PRPO samples m label-preserving column permutations of a row, generates G rollouts per permutation, and gives each rollout a rule-based reward (classification: 1.0 correct, 0.1 wrong but well-formatted, 0 otherwise; regression: 1.0 if NMAE < 0.1, 0.1 if valid but NMAE >= 0.1, 0 otherwise). Advantages are computed both within each permutation group (intra) and over all m*G rollouts pooled (inter) and combined as alpha*intra + (1-alpha)*inter (alpha = 0.1 in Table 4), then used in the usual GRPO clipped objective with KL penalty. Base model Qwen3-8B-Base, verl, lr 1e-6, KL 0.001, batch 128, m = 4, G = 5, max response 1024 tokens.

The ablation (Figure 4) holds the rollout budget at 20 rollouts per original row and compares A0 standard GRPO (m=1, G=5), A1 GRPO with G=20, A2 GRPO with random column order per sample (m=1, G=20), A3 intra-only advantages (m=4, G=5), A4 inter-only advantages (m=4, G=5) and A5 full PRPO (m=4, G=5). Curves show mean test accuracy over the classification datasets and mean NMAE over the regression datasets as training proceeds to step 700. The final A5 values (0.843 / 0.150) match the fully supervised setting of Table 1 (50 classification and 15 regression OpenML datasets, trained and tested on each dataset's own split).

### Claim
Under a matched budget of 20 rollouts per row, full PRPO post-training of Qwen3-8B-Base reaches about 0.843 mean classification accuracy at step 700, versus about 0.745 for GRPO with 20 rollouts (A1), 0.739 for standard GRPO (A0) and 0.765 for GRPO with random column order (A2, a stated gap of +0.078); on regression PRPO reaches about 0.150 mean NMAE versus about 0.163-0.166 for the GRPO variants.

### Claim Source
Figure 4, page 9 (exact gaps stated in Section 3.3, page 8)

### Metric
Mean test accuracy over classification datasets (higher is better) and mean NMAE over regression datasets (lower is better) against training step; single run, no error bars or seeds reported; values read off the plot are approximate except the gaps stated in the text

### Comparison
Full PRPO (A5, m=4, G=5) vs. standard GRPO (A0, G=5), GRPO with more rollouts (A1, G=20), GRPO with random column-order training (A2, G=20), intra-only (A3) and inter-only (A4) permutation advantages, all at 20 rollouts per original sample

### Falsification Criterion
Re-running the compute-matched comparison on the same datasets, full PRPO's final mean classification accuracy is less than about 0.03 above GRPO with 20 rollouts (A1) or random column-order GRPO (A2), or the gap is within the spread across seeds; or PRPO's regression NMAE is not lower than the GRPO variants.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x513 at 0x1CBD1D2E3F0>

### Image Kind
figure

### Caption
Figure 4: Attribution ablation on classification and regression datasets. A0 is standard GRPO; A1–A5 isolate rollout count, random column order, intra-only, inter-only, and full PRPO under matched rollout budgets.

### Arxiv Url
https://arxiv.org/abs/2510.17385

### Openreview Url
https://openreview.net/forum?id=pTunYUdPGz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.17385

###  Split
train

---

## Paper 66
### Arxiv Id
2510.18239

### Title
LIME: Link-based User-item Interaction Modeling with Decoupled XOR Attention for Efficient Test Time Scaling

### Authors
['Yunjiang Jiang', 'Ayush Agarwal', 'Yang Liu', 'Yihan Wu', 'Haoran Liu', 'Bi Xue']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Ranking models for recommendation trade accuracy against serving cost. Two-tower models are cheap because the user and item representations are computed independently, but they interact only through a final dot product. Target-attention transformers such as DIN or HSTU let each candidate attend over the user's interaction history and are more accurate, but their cost grows with history length (quadratically for self-attention) and linearly with the number of candidates, which makes them too expensive for large candidate sets. The paper aims for transformer-like accuracy at close to two-tower cost.

### Method
LIME introduces ℓ learned global 'link embeddings' L. On the user side, L is contextualized with user features (MLP) and then personalized by attending over the user history E, producing L^P. In LIME-XOR this user module is a 3-layer HSTU-style block with an 'XOR' mask: history tokens attend only to link tokens and link tokens attend only to history tokens (no history-to-history attention), so the cost is O(ℓ·N) rather than O(N²). The personalized links are the sum of the layer outputs (Eq. 8).

On the candidate side, decoupled attention uses the raw, user-independent links as keys and the personalized links as values: O = φ(T Lᵀ) L^P (Eq. 4). The attention weights φ(T Lᵀ) depend only on the item and can be precomputed and cached, so per-candidate scoring is a weighted sum over ℓ vectors followed by a shallow MLP. Taobao-Ad experiments use the FuxiCTR preprocessing (max sequence length 50); Table 1 uses 32 links (VISTA with 32 seed embeddings as the matched budget), five seeds, and identical other components across models. TTSN is the sum-pooling two-tower baseline.

### Claim
On Taobao-Ad with five seeds, LIME-XOR (32 links) reaches AUC 0.646799 ± 0.000239, above the efficient baselines TTSN (0.645368 ± 0.000216) and VISTA with 32 seed embeddings (0.646075 ± 0.000224), and has the lowest log loss of all five models (0.192545 ± 0.000111).

### Claim Source
Table 1, page 8

### Metric
AUC (higher is better), also gAUC and log loss (lower is better); mean ± standard deviation over 5 seeds (VISTA label says 32 seeds, which refers to its 32 seed embeddings)

### Comparison
LIME-XOR (32 links) vs. TTSN (sum-pooling two-tower) and VISTA (authors' implementation, 32 seed embeddings), with DIN and HSTU as more expensive target-attention references, all on the same Taobao-Ad split and training protocol

### Falsification Criterion
Over 5 seeds on Taobao-Ad (32 links, matched protocol), LIME-XOR's mean AUC does not exceed both TTSN's and VISTA's by more than one seed std. (The log-loss lead over VISTA, DIN and HSTU is smaller than one reported std, so log loss alone should not be used to confirm or refute the claim.)

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1322x322 at 0x1CBD1D2E540>

### Image Kind
table

### Caption
Table 1: Five-seed Taobao-Ad results (mean ± standard deviation). Lower log loss is better.

### Arxiv Url
https://arxiv.org/abs/2510.18239

### Openreview Url
https://openreview.net/forum?id=Lhbpwyn5ox

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.18239

###  Split
train

---

## Paper 67
### Arxiv Id
2510.19773

### Title
Estimating Model-Level Membership Inference Vulnerability Without Reference Models

### Authors
['Euodia Dodd', 'Natasa Krco', 'Igor Shilov', 'Matthew R Wicker', 'Yves-Alexandre de Montjoye']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Membership inference attacks (MIAs) are the standard way to measure how much a trained model leaks about its training data, usually reported as the attack's true positive rate at a very low false positive rate. The strongest attack, LiRA, needs tens to hundreds of reference models trained like the target model, which makes privacy auditing too expensive for routine use such as hyperparameter search or repeated retraining. Cheaper attacks like RMIA still need at least one or two reference models. The paper asks whether a model's vulnerability to LiRA can be estimated from the target model's own train and test loss distributions, with no reference models.

### Method
The target is an image classifier trained on a random 50% of a dataset's training split (members), with the other 50% held out (non-members), following Carlini et al. (2022). Ten architectures (ResNet-20, ResNet-18, WRN28-2, WRN40-4, WRN28-10, MobileNetV2, DenseNet121, VGG11, VGG16, plus ImageNet-pretrained ViT-B-16 fine-tuned on CIFAR-10 only) are trained on MNIST, CIFAR-10, CINIC-10 and CIFAR-100 (37 configurations) with SGD, momentum 0.9, cosine LR schedule, batch size 256, 50-200 epochs, weight decay and augmentation, to training accuracy above 90%. Ground truth is online LiRA with K = 64 reference models (32 IN, 32 OUT) and 2 mirror augmentations, reported as TPR at FPR = 1e-3.

The proposed reference-free estimator is the LOSS attack TNR: using only the target model's per-sample losses at the final epoch, choose the loss threshold so that the false negative rate on members equals 1e-3, then report the fraction of non-members whose loss is above the threshold. Each candidate statistic (LOSS TNR, LOSS AUC, LT-IQR AUC, KS distance, train-test accuracy gap, and the TPR of online RMIA with 2 reference models) is mapped to LiRA TPR with a one-parameter least-squares line anchored at that statistic's no-signal point (the origin, or 0.5 for AUC-type statistics), and the fit is scored by R^2, RMSE and MAE across the 37 configurations.

### Claim
Across 37 image-classifier configurations (10 architectures x 4 datasets), a one-parameter linear fit of reference-free LOSS TNR@FNR=1e-3 predicts online LiRA TPR@FPR=1e-3 (K=64) with RMSE 0.036 (R^2 0.944), better than RMIA with 2 reference models (RMSE 0.046) and the best reference-free baselines LT-IQR AUC and LOSS AUC (RMSE 0.068 each).

### Claim Source
Table 1, page 8 (scatter in Figure 3, page 8; extended baselines in Table 4, page 23)

### Metric
R^2, RMSE and MAE of a one-parameter anchored linear fit to LiRA TPR@FPR=1e-3 across configurations; lower RMSE is better. No error bars on these values (the paper reports only bootstrap confidence bands around the fitted line in Figure 3).

### Comparison
LOSS TNR (reference-free) vs. RMIA with 2 reference models, LT-IQR AUC, LOSS AUC, KS distance and train-test accuracy gap, all fit against the same LiRA TPR values

### Falsification Criterion
On a reproduced set of image configurations, the anchored linear fit of LOSS TNR to LiRA TPR@FPR=1e-3 has RMSE no lower than that of LOSS AUC (or of RMIA with 2 reference models), or its RMSE is far above 0.036 (e.g. above 0.068).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x472 at 0x1CBD1D2E660>

### Image Kind
table

### Caption
Table 1: Performance of reference-free statistics and RMIA as predictors of LiRA TPR@FPR=10^-3, across the 10 image-classification architectures and 4 datasets of Section 4. Each statistic is mapped to LiRA TPR by a one-parameter least-squares fit anchored at that statistic's no-signal point: the origin for tail statistics, gaps and distances, and chance (0.5) for AUC-type statistics. Baselines are ordered by RMSE; our estimator is set off below them. LOSS TNR is the strongest predictor, ahead even of RMIA, which requires training two reference models.

### Arxiv Url
https://arxiv.org/abs/2510.19773

### Openreview Url
https://openreview.net/forum?id=cEP6vewR7h

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.19773

###  Split
train

---

## Paper 68
### Arxiv Id
2510.20535

### Title
ARC-Encoder: learning compressed text representations for large language models

### Authors
['Hippolyte Pilchen', 'Edouard Grave', 'Patrick Perez']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
harder

### Background
Long contexts from retrieval-augmented generation or chain-of-thought make LLM inference expensive, because prefill cost grows with the number of input tokens. Hard compression such as LLMLingua2 deletes tokens and works with any model, but it only achieves about 2x compression. Soft compression maps text to a few dense vectors (memory tokens, gist tokens, xRAG, PISCO), but most such methods fine-tune the target decoder, which can hurt its general abilities and ties each encoder to a single decoder. The paper asks whether an external trainable encoder can produce compressed representations that an unmodified decoder reads in place of token embeddings, at a fixed compression ratio, without losing much accuracy compared with reading the full text.

### Method
ARC-Encoder is Llama3.2 3B with its last two layers removed and no causal mask. In the self-attention of its final layer, consecutive queries are averaged in groups of x (the pooling factor, 4 or 8) and attend to the unpooled keys and values, so the encoder outputs n/x vectors for n input tokens. A 2-layer MLP without activation (3072 -> 2048 -> 4096) maps these vectors into the decoder's embedding space. The decoder (Mistral 7B base) stays frozen; the compressed vectors replace the context's token embeddings, followed by a learned <Cont> token. The encoder, MLP and special tokens are pretrained on about 2.6B Common Crawl tokens (80k steps), alternating between reconstruction (20%) and continuation tasks. They are then fine-tuned (4k steps) on a mix of QA with retrieved passages, reading comprehension, summarization and synthetic translation data, in an interleaved 5-shot format. The training sets of the evaluation benchmarks are excluded. ARC4 uses the encoder pretrained at PF 8 and fine-tuned at PF 4.

Evaluation is 5-shot with every context document compressed: NQ, TriviaQA, HotpotQA (top-5 passages retrieved with NV-Embed v2 from Atlas Wikipedia) and SQuAD use exact match; FLORES (En->Da/Fr/De/Es) uses BLEU; CNN-DailyMail uses ROUGE-L. Baselines on the same decoder are closed-book, open-book (full text), LLMLingua2 (off-the-shelf), and ICAE-like, xRAG-like and PISCO-like re-implementations. The authors fine-tuned these re-implementations on their own data and few-shot format; PISCO-like also fine-tunes the decoder with LoRA, and one variant uses 128-token chunks to get a fixed 4x ratio.

### Claim
With a frozen Mistral 7B base decoder and 5-shot evaluation, ARC4-Encoder (4x pooling) averages 46.5 over NQ/TQA/HQA/SQuAD/FLORES/CNN, versus 41.4 for LLMLingua2 (1.9x), 39.5 for PISCO-like at 4x and 38.4 for ICAE-like; the open-book full-text score is 49.2. On SQuAD it scores 71.1 EM vs. 59.2 for the best baseline.

### Claim Source
Table 1, page 7

### Metric
Exact match (NQ, TQA, HQA, SQuAD), BLEU (FLORES), ROUGE-L (CNN), and their unweighted average; higher is better. Table 1 reports single runs (fine-tuning seed fixed to 0) with no error bars. For reference, Tables 5-7 report std over 3 fine-tuning seeds for a closely related ARC8 model: about 0.1-0.4 on the average and up to 2.0 on SQuAD.

### Comparison
ARC4-Encoder^M (Mistral-specific) vs. LLMLingua2, PISCO-like (~32 memory tokens and 4x chunked), ICAE-like and xRAG-like, all with the same frozen Mistral 7B decoder (PISCO-like also LoRA-tunes the decoder); closed-book and open-book as reference points.

### Falsification Criterion
A reproduced ARC4-Encoder on Mistral 7B averages within about 1 point of the best re-run compression baseline (LLMLingua2 or PISCO-like 4x) under the same 5-shot protocol, or fails to beat LLMLingua2 on average.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1311x1150 at 0x1CBD1D2E6C0>

### Image Kind
table

### Caption
Table 1: Main comparison of ARC-Encoder and other models. 'PF' (pooling factor): the token reduction factor (e.g., 4x) for fixed-ratio methods or the number of compressed tokens used, e.g. ~16, when this number is fixed as this yields benchmark-dependent ratios; 'Param.': number of parameters of the encoder; 'Avg. length': mean number of tokens per context document. The superscript on ARC-Encoder indicates if the model is specifically trained for one decoder (M for Mistral or L for Llama) or both simultaneously (⊗). † marks modified re-implementations, see details in Appendix D.1. Best context compression results are in bold, second best are underlined.

### Arxiv Url
https://arxiv.org/abs/2510.20535

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.20535

###  Split
train

---

## Paper 69
### Arxiv Id
2510.23254

### Title
Optimal In-context Adaptivity and Distributional Robustness of Transformers

### Authors
['Tianyi Ma', 'Tengyao Wang', 'Richard J Samworth']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In-context learning (ICL) theory usually assumes that a Transformer is tested on the same task distribution it was pretrained on. In practice, models are pretrained on a mixture of tasks of different difficulty and tested on a shifted distribution. The paper asks whether a Transformer pretrained on a mixture of nonparametric regression tasks with random smoothness can, in-context, reach the optimal convergence rate for the smoothness of each new test task (adaptivity), and whether this still holds when the test distribution is shifted from the pretraining prior (robustness). It proves that it can, by viewing the pretrained Transformer as an approximation of the posterior regression function and applying posterior contraction theory.

### Method
Simulation (Section 5, Appendix I): single-index regression tasks with n = 30 in-context examples, ambient dimension d = 5, index dimension p = 1, noise sigma = 0.01 and covariates uniform on the unit ball. The regression link function is a random Besov function with smoothness alpha in {2, 2.5, 3, 4}, generated by a random wavelet-type expansion (eq. 41) with C0 = 2 and coefficients (a_k), (b_{l,gamma}) i.i.d. Unif[-1, 1]. One GPT-2-medium-style Transformer (L = 24, H = 16, d_model = 1024, d_ffn = 4096, GELU, pre-LN) is pretrained to predict the query output. It is trained with AdamW (lr 3e-4, cosine schedule, weight decay 1e-3, gradient clipping) for 200,000 steps of 576 sequences each (36 functions x 16 prompts). The curriculum is: d raised from 1 to 5 over the first 10k steps (alpha = 4), then a smoothness curriculum for 50k steps, then a uniform mixture over alpha for the last 140k steps.

Test: 100,000 fresh random functions for each fixed alpha, under (i) no shift (same generator as pretraining) and (ii) within-support shift, where the coefficients (a_k) are drawn from Unif[0, 1] instead of Unif[-1, 1]. The metric is query MSE with 90% CIs. Theorem 4.3 predicts a rate n^{-2alpha/(2alpha+1)}, so log MSE should be roughly linear in 2alpha/(2alpha+1).

### Claim
A single Transformer pretrained on a uniform mixture of single-index regression tasks with smoothness alpha in {2, 2.5, 3, 4} reaches test MSE that decreases strictly with alpha, from about 4.5e-3 at alpha = 2 to about 0.3e-3 at alpha = 4 (no shift), with log MSE approximately linear in 2alpha/(2alpha+1). Under the within-support coefficient shift, MSE stays close to the unshifted value (about 5.3e-3 vs. 4.5e-3 at alpha = 2, and nearly equal at alpha = 4).

### Claim Source
Figure 4, page 10 (also Figure 2, page 2; more shifts in Figure 5, page 45)

### Metric
Test-time query MSE (lower is better) over 100,000 random test functions per alpha; error bars are 90% confidence intervals over test functions (single training run, no seeds)

### Comparison
MSE across smoothness levels alpha for the same pretrained model, and shifted vs. unshifted test distributions. No competing estimator is evaluated.

### Falsification Criterion
MSE is not monotonically decreasing in alpha (CIs overlap or the order reverses between adjacent alpha levels), or log MSE departs clearly from a linear trend in 2alpha/(2alpha+1), or the shifted MSE is many times larger than the unshifted MSE at some alpha.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x508 at 0x1CBD1D2E870>

### Image Kind
figure

### Caption
Figure 4: MSE and log MSE at test time based on 100,000 random test functions. Error bars represent 90% confidence intervals. (a) MSE against alpha. (b) Log MSE against 2alpha/(2alpha+1).

### Arxiv Url
https://arxiv.org/abs/2510.23254

### Openreview Url
https://openreview.net/forum?id=5YXJKkV5dy

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.23254

###  Split
train

---

## Paper 70
### Arxiv Id
2510.25110

### Title
DEBATE: A Large-Scale Benchmark for Evaluating Opinion Dynamics in Role-Playing LLM Agents

### Authors
['Yun-Shiuan Chuang', 'Ruixuan Tu', 'Chengtao Dai', 'You Li', 'Binwei Yao', 'Michael Tessler', 'Sijia Yang', 'Dhavan Shah', 'Robert Hawkins', 'Junjie Hu', 'Timothy T Rogers']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Researchers increasingly simulate how opinions change in groups by having role-playing LLM agents (RPLAs) talk to each other, but such simulations are known to drift toward unnatural consensus, and there has been little real human group data to check them against. DEBATE collects 4-person online deliberations on 107 controversial topics from U.S. Prolific participants (2,788 participants in 697 groups after cleaning), with private Likert opinions before and after three rounds of tweet-like posts and dyadic chats. This makes it possible to compare how much simulated groups converge with how much the matched real groups did.

### Method
Each human participant is paired with a 'digital twin' agent whose prompt (memory) holds the participant's demographics, initial 6-point Likert opinion with free-text justification, their first tweet, and the interaction history. In Full Dynamics Simulation (the paper's primary setting), the four agents of a group roll out rounds 2 and 3 recursively: later tweets and chat utterances are generated by the agents and fed back into memory, starting from the human round-1 tweet and the human initial opinion. At the end, each agent produces a final private opinion (Likert rating plus justification). Public tweet stances are scored 1-6 by a gpt-5-mini stance judge; seven LLMs are evaluated zero-shot (gpt-5-mini, gpt-4o-mini, Gemini-2.5-Flash-Lite, Mistral-7B, Qwen2.5-32B, Llama-3.1-70B, Llama-3.1-8B), plus an SFT-tuned Llama-3.1-8B and a fitted DeGroot baseline.

Convergence for a group g is ΔSD_g = SD(final stances of the 4 members) − SD(initial stances); in the private channel these are the final and initial reported opinions. Figure 4 reports the mean ΔSD over groups of the group-generalization test split (136 groups) for humans and for each system, with bootstrap standard errors over groups. More negative means stronger convergence.

### Claim
On the DEBATE group-generalization test split under Full Dynamics Simulation, zero-shot Llama-3.1-8B-Instruct agent groups over-converge in private opinions relative to the matched human groups: mean within-group private-opinion ΔSD is −0.41 for the agents vs. −0.13 for humans (p ≈ 0.020), and every one of the seven zero-shot LLMs is more convergent than humans in the private channel.

### Claim Source
Figure 4 (left panels), page 8; numbers in Section 5.3 text and Appendix Q (page 28)

### Metric
Mean over groups of ΔSD = SD(final) − SD(initial) of the 4 members' 6-point private opinions (more negative = more convergence). Error bars are bootstrap standard errors over groups; the p-value is the paper's normal approximation on the aggregate bars. Single simulation run per model, no seed variance reported.

### Comparison
Simulated agent groups (zero-shot Llama-3.1-8B-Instruct, plus the six other zero-shot LLMs) vs. the real human groups they are twins of, on the same 136 test groups and topics

### Falsification Criterion
Re-simulating the group-generalization test split with Llama-3.1-8B-Instruct in Full Dynamics Simulation gives a private-opinion mean ΔSD within about one bootstrap SE of the human value (≈ −0.13), or less negative than it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1366x430 at 0x1CBD1D2E8D0>

### Image Kind
figure

### Caption
Figure 4: Post-training convergence summaries and stance-SD trajectories on the group-generalization test split. The left two panels report public and private C^c(m); the right two show the matching stance-SD trajectories. More negative bars indicate stronger convergence. Error bars denote bootstrap standard errors, and the reference baselines are defined in Sec. 5.1. Appendix I gives DeGroot-fitting details, and Appendix S shows the same convergence summary on the topic-generalization split.

### Arxiv Url
https://arxiv.org/abs/2510.25110

### Openreview Url
https://openreview.net/forum?id=qfFstz92T6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.25110

###  Split
train

---
