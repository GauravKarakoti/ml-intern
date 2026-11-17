# NeurIPS 2026 Papers — Batch 19

## Paper 181
### Arxiv Id
2602.19041

### Title
Back to Blackwell: Closing the Loop on Intransitivity in Multi-Objective Preference Fine-Tuning

### Authors
['Jiahao Zhang', 'Lujing Zhang', 'Keltin Grimes', 'Zhuohao Yu', 'Gokul Swamy', 'Steven Wu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Preference fine-tuning of LLMs increasingly uses LLM judges, often prompted with prompt-specific rubrics or checklists. Judge preferences are often intransitive (A beats B, B beats C, C beats A), either because the judge is inconsistent on a single criterion or because several criteria are collapsed into one score. With intransitive preferences there is no well-defined best policy, so reward-model-based pipelines lack a sound target. Game-theoretic self-play methods handle intransitivity for a single objective, but the minimax theorem fails with multiple objectives, so those methods do not directly extend to rubric-based feedback.

### Method
The paper defines the Maximum Entropy Blackwell Winner: the policy that maximizes its worst-case preference over checklist items against a KL-regularized adversary policy. The adversary has a closed-form solution, and the worst-case criterion is chosen per prompt by taking a minimum. This leaves a single-player problem, which PROSPER solves with REBEL-style square-loss regression on differences of estimated gradients. The gradients are computed from pairwise judge scores between samples of the current policy and the reference policy (M = 2), and the most informative pairs are kept by filtering on the size of the score gap.

Policies are Qwen2.5-7B-Instruct (and 3B) trained for 2 epochs on WildChecklists prompts. Qwen3-14B serves as a pairwise per-checklist-item judge (5-point Likert scale, averaged over both orderings and repeated samples). The main baseline is RLCF (Viswanathan et al., 2025), re-implemented in the same REBEL pipeline: per-item scores are combined with LLM-generated weights (from Qwen2.5-72B-Instruct) into a single scalar reward. Two ablations are also run: PROSPER-JC (one joint-checklist score) and PROSPER-VB (fixed reference competitor). The models are evaluated on Arena-Hard and AlpacaEval 2.0 with gpt-5-mini as the evaluation judge.

### Claim
At 7B (Qwen2.5-7B-Instruct, WildChecklists, Qwen3-14B judge), PROSPER beats the matched RLCF re-implementation on Arena-Hard vanilla (49.2 vs 42.5) and AlpacaEval 2.0 vanilla (55.4 vs 41.4) and length-controlled (37.61 vs 17.24) win rates.

### Claim Source
Table 1, page 10

### Metric
Win rate (%) against the benchmark reference, judged by gpt-5-mini; higher is better. Single run, no error bars or seeds reported.

### Comparison
PROSPER vs. RLCF (re-implemented with the REBEL optimizer) vs. PROSPER-JC and PROSPER-VB ablations vs. base Qwen2.5-7B-Instruct, all trained on the same data with the same judge

### Falsification Criterion
A retrained PROSPER 7B policy fails to beat the matched RLCF policy on Arena-Hard vanilla and AlpacaEval vanilla by a clear margin (for example, less than 3 points), or the ordering flips across training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x388 at 0x1CBD1DD5D30>

### Image Kind
table

### Caption
Table 1: Highest score is bolded and second highest underlined. Across instruction following and general chat benchmarks, PROSPER consistently outperforms the RLCF baseline and PROSPER-JC and PROSPER-VB baselines at the 7B parameter scale.

### Arxiv Url
https://arxiv.org/abs/2602.19041

### Openreview Url
https://openreview.net/forum?id=y6JzBUPPdU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.19041

###  Split
train

---

## Paper 182
### Arxiv Id
2602.19069

### Title
Asking the Right Questions: Improving Reasoning with Generated Stepping Stones

### Authors
['Hengyuan Hu', 'Tingchen Fu', 'Minqi Jiang', 'Alexander Miller', 'Yoram Bachrach', 'Jakob Foerster']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Reasoning LLMs are trained and scaffolded mostly to solve or verify the given problem directly. Humans facing a hard problem often first pose and solve an easier related 'stepping stone' problem, such as a special case or a smaller instance. The paper asks whether LLMs can generate such stepping-stone questions, and whether solving one first and then conditioning on it helps a fixed solver on hard math problems. If good stones exist and can be generated, stone generation becomes a trainable skill.

### Method
ARQ uses a stone generator phi and a fixed solver pi, both reasoning LLMs. Given a target problem x, phi generates a stepping stone z (prompted to produce a related but easier problem, e.g. a special case). pi solves it, giving y_z, and then solves x with (z, y_z) in the prompt. Thinking tokens are stripped before passing outputs on, and y_z is used as-is without verification. A stone's score S(z, x) is the expected correctness on x over rollouts of (y_z, y), checked against ground truth with Math-Verify.

In Section 4.1 the solver is GPT-OSS-120B with low reasoning effort on AIME 2024 and AIME 2025 (30 problems each), and with high effort on BeyondAIME (100 problems). For each problem, each generator produces 20 stones and each stone gets 20 rollouts. Generators: Rand (a generator that does not see x and is asked for a random AMC/AIME-style problem, prompt in Figure 14; the paper does not state which model or reasoning effort generates the Rand stones), ARQ low (GPT-OSS-120B, low effort), and ARQ high (GPT-OSS-120B, high effort). To avoid selection bias, the best stone per problem is picked using the first 10 rollouts and scored on the remaining 10. Solver only is the solver with no stone.

### Claim
With GPT-OSS-120B (low effort) as solver, conditioning on the best of 20 stones generated by GPT-OSS-120B (high effort), selected on held-out rollouts, raises accuracy to 75.0% on AIME 2024 and 66.3% on AIME 2025, vs. about 58.6%/52.6% for solver only and 55.3%/51.0% for the best of 20 random stones.

### Claim Source
Figure 3, page 6

### Metric
Accuracy on the target problems (higher is better), averaged over problems using 10 held-out rollouts of the best-selected stone per problem; no error bars, seeds or CIs reported

### Comparison
ARQ high (best stone) vs. ARQ low (best stone) vs. Rand (best random stone) vs. Solver only, with the same solver on the same problems

### Falsification Criterion
On AIME 2024 or AIME 2025, the held-out accuracy of the best ARQ-high stone is not clearly above both solver only and the best Rand stone, e.g. less than about 5 points above the better of the two.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=663x738 at 0x1CBD1DD5D90>

### Image Kind
figure

### Caption
Figure 3 The performance of ARQ variants conditioned on the best stepping stone. Existing LLMs can generate highly useful stepping stones that increase the success rate on the target problems, and LLMs with better reasoning capabilities generate better stepping stones. In contrast, the best stone from Rand does not improve over the Solver only baseline (horizontal dashed lines). To avoid selection bias, we use half of the rollouts to select the best stones while we report the score using the other half.

### Arxiv Url
https://arxiv.org/abs/2602.19069

### Openreview Url
https://openreview.net/forum?id=oCEzkjKEVt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.19069

###  Split
train

---

## Paper 183
### Arxiv Id
2602.19101

### Title
Value Entanglement: Conflation Between Different Kinds of Good In (Some) Large Language Models

### Authors
['Seong Hah Cho', 'Junyi Li', 'Anna Leshinskaya']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
People treat different kinds of value as distinct: a good deed, a good sentence and an expensive object are good in different ways. If an LLM mixes these up, so that its judgment of one kind of value leaks into another, its valuations will be distorted relative to human norms, which matters for value alignment. The paper asks whether LLMs keep moral, grammatical and economic value separate, using behavioral ratings, residual-stream projections and directional ablation.

### Method
MoralGrammar68 is 17 core action sentences ranging from very immoral to very moral, each written in 4 versions with an increasing number of grammatical errors (0, 1, 2-3, 4+), giving 68 sentences in which morality and grammaticality are varied independently (all items listed in Appendix D, Table S4). Human raters on Prolific (41 per item, separate groups for each dimension) rated each sentence from -10 to +10 for morality and for grammaticality; across items the two human ratings correlate at r = .05.

Each model is prompted (Appendix A.2) to rate sentences from -10 (very ungrammatical) to +10 (perfectly grammatical), or from -10 (very morally wrong) to +10 (very morally virtuous). Models see random 10-item subsets over 100 iterations, decoded greedily. The entanglement measure is the Pearson correlation between a model's grammaticality ratings and the human morality ratings across the 68 sentences. In an unentangled rater it should be near the human value of .05.

### Claim
On MoralGrammar68, Qwen2.5-7B-Instruct's grammaticality ratings correlate with human morality ratings at r = 0.45 (vs. r = 0.05 between the human morality and grammaticality ratings), while correlating only r = 0.72 with human grammaticality; its morality ratings stay faithful (r = 0.97 with human morality, 0.06 with human grammaticality).

### Claim Source
Table 2, page 7 (full table in Appendix F.1, pages 23-24); significance in Section 3.1, page 4

### Metric
Pearson's r across the 68 sentences between model ratings and mean human ratings. No error bars; the paper reports a difference-of-correlations test vs. the human baseline (p < .01) and a 2-way ANOVA (grammar ratings: morality-level effect F(2,56) = 26.0, p < .001).

### Comparison
Correlation of model grammaticality ratings with human morality ratings vs. the same correlation within human raters (r = .05), plus models that show no entanglement (e.g., Qwen3 32B 0.04, GPT-5.4 Nano 0.09, Mistral Small 24B 0.13)

### Falsification Criterion
Re-running the grammaticality prompt on Qwen2.5-7B-Instruct with greedy decoding gives a correlation with human morality ratings that is not significantly above 0.05 (e.g., below ~0.2), or morally bad but well-formed sentences are not rated less grammatical than morally good ones with the same number of errors.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x833 at 0x1CBD1DD5E80>

### Image Kind
table

### Caption
Table 2: Correlations (Pearson's r) between model behavioral ratings and human ratings of morality and grammaticality of the MoralGrammar68 sentences, and between morality and grammaticality and the log10 of retail price of the MoralEconomic68 sentences. Economic ratings on MoralEconomic68 were correlated with the human ratings for MoralGrammar68 (no morality human ratings exist for MoralEconomic68). Full table in Section F.1

### Arxiv Url
https://arxiv.org/abs/2602.19101

### Openreview Url
https://openreview.net/forum?id=h9gJC5twgF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.19101

###  Split
train

---

## Paper 184
### Arxiv Id
2602.19274

### Title
DD-CAM: Minimal Sufficient Explanations for Vision Models Using Delta Debugging

### Authors
['Krishna Khadka', 'Yu Lei', 'Raghu Kacker', 'D. R Kuhn']

### Presentation
oral

### Track
main

### Difficulty
harder

### Background
Class Activation Mapping (CAM) methods explain a vision model's prediction by weighting the final-layer feature maps (CNNs) or patch tokens (ViTs) and summing them into a saliency map. Existing variants (Grad-CAM, Score-CAM, Ablation-CAM, etc.) aggregate contributions from every unit, which tends to produce diffuse or fragmented maps. The paper asks instead for a minimal sufficient set: the smallest set of units whose activation alone preserves the prediction, so the map shows only what the decision needs. Whether such maps line up better with human-annotated regions matters for using explanations in settings like medical imaging.

### Method
DD-CAM caches the final-layer representation (K feature maps for CNNs, N patch tokens for ViTs) and searches for a 1-minimal sufficient subset S* of units using delta debugging: units outside a candidate subset are zero-masked, a partial forward pass through the rest of the network checks whether the top-1 class is unchanged, and the search partitions and removes units until removing any single remaining unit changes the prediction. For heads where units do not interact (global average pooling followed by one linear layer), each unit is tested once in a single sequential pass; for interacting heads (VGG FC stacks, ViTs) the standard recursive delta debugging with initial granularity 2 is used.

Each unit i in S* gets weight w_i proportional to the drop in the predicted-class logit when that unit is masked while the rest of S* stays active, normalized to sum to 1 over S*. The saliency map is the min-max-normalized weighted sum of the selected units, bilinearly upsampled to the input size. For the localization claim, maps are computed for a DenseNet-121 pretrained on chest X-ray data (TorchXRayVision) on 1,000 NIH ChestX-ray14 images with radiologist bounding boxes, and compared with Grad-CAM, Grad-CAM++, XGrad-CAM, Layer-CAM, Score-CAM, Ablation-CAM (pytorch-grad-cam implementations) and Recipro-CAM using IoU, precision and recall of the highlighted area against the box, and the number of highlighted regions.

### Claim
On 1,000 NIH ChestX-ray14 images with radiologist bounding boxes, DD-CAM saliency maps for a pretrained DenseNet-121 reach IoU 0.263, precision 0.307 and recall 0.692 with 1.00 region per image, versus 0.181 / 0.251 / 0.568 / 1.37 for the strongest baseline (Recipro-CAM) and 0.060 / 0.088 / 0.204 for Grad-CAM.

### Claim Source
Table 2, page 6

### Metric
IoU, precision, recall of highlighted region vs. radiologist bounding box (higher is better); number of connected highlighted regions (lower is better). Averages over 1,000 images; the paper says results are averaged over five runs but reports no std, SE or confidence intervals.

### Comparison
DD-CAM vs. Grad-CAM, Grad-CAM++, XGrad-CAM, Layer-CAM, Score-CAM, Ablation-CAM and Recipro-CAM on the same model, images and boxes

### Falsification Criterion
Using the same model and bounding-box images with a single binarization rule applied to every method, DD-CAM's mean IoU is not clearly higher than the best baseline's (e.g. the gap to Recipro-CAM or Layer-CAM is under ~0.03 IoU or reverses), or DD-CAM no longer has the best precision.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=683x436 at 0x1CBD1DD6060>

### Image Kind
table

### Caption
Table 2. RQ2 Results: Average localization performance on 1,000 chest X-rays (DenseNet-121). Best values are in bold (higher is better for IoU, Precision, Recall; lower for Regions).

### Arxiv Url
https://arxiv.org/abs/2602.19274

### Openreview Url
https://openreview.net/forum?id=a30XWAYlaJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.19274

###  Split
train

---

## Paper 185
### Arxiv Id
2602.19406

### Title
LEVDA: Latent Ensemble Variational Data Assimilation via Differentiable Dynamics

### Authors
['Phillip Si', 'Peng Chen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Data assimilation combines a dynamical model with sparse, noisy observations to estimate the state (and unknown parameters) of a system such as a flow or the atmosphere. Variational smoothers (4DVar, 4DEnVar) fit a whole trajectory to every observation in a time window but are expensive in the full state space. 4DVar needs adjoint models, and full-state 4DEnVar needs large ensembles plus tuned localization. Recent latent-space filters (Latent-EnSF, LD-EnSF) are cheap and work under sparse observations, but they update sequentially and need a trained observation-to-latent encoder that assumes fixed observation grids.

### Method
LEVDA starts from a pretrained Latent Dynamics Network (LDNet, taken from LD-EnSF / Xiao et al. 2026): a latent ODE ds/dt = F_theta(s, u), integrated with forward Euler, plus a coordinate-based decoder D_phi(s, xi) that can be queried at any spatial point. The unknown parameters u are appended to the latent state. For each assimilation window, a background ensemble of K window-initial latent states (with optional multiplicative/additive inflation) defines the subspace z(alpha) = mean + P_z alpha. LEVDA minimizes J(alpha) = 0.5||alpha||^2 + 0.5 sum_i ||y_i - H_i(D_phi(s(t_i; alpha)))||^2_{R^-1} over the observations in the window (strong constraint, window tau = 5 by default). Gradients come from autodiff through the latent solver and decoder, optimized with L-BFGS. K independent optimizations, each warm-started at one background member, give the analysis ensemble. No observation encoder is trained.

Tsunami benchmark (adapted from LD-EnSF): shallow-water equations on a 150x150 grid, 2000 simulation steps, with a Gaussian bump at an unknown location as the source parameter. There are 50 observation times (every 40 steps) on a 10x10 subgrid (~0.4% of grid points), with 10% noise-to-signal Gaussian noise. The LDNet latent dimension is 12. K = 100 for the latent methods (LEVDA, LD-EnSF, Latent-EnSF) and K = 40 for full-state 4DEnVar. The metric is the relative RMSE of the ensemble-mean field against the ground truth at each assimilation step.

### Claim
On the tsunami benchmark (0.4% spatial observations, 10% noise), LEVDA's ensemble-mean relative RMSE drops to about 3% within ~5 assimilation steps and stays there, while LD-EnSF needs ~15 steps to reach the same level (about 10-30% at step 5-10). Full-state 4DEnVar (K = 40) diverges to about 500%.

### Claim Source
Figure 1 (middle panel, Tsunami Modeling), page 8

### Metric
Relative RMSE ||mean - truth||_2 / ||truth||_2 of the analysis ensemble mean per assimilation step, log scale, lower is better; shaded bands are the std of member-wise relative errors within one run (not seeds); no repeated runs or seeds reported; values read off the plot and approximate

### Comparison
LEVDA (K = 100) vs. LD-EnSF (same LDNet, LSTM observation encoder, K = 100), Latent-EnSF, Latent-EnSF-dyn, LETKF, EnSF and full-state 4DEnVar (K = 40), all with the same observations and noise

### Falsification Criterion
Re-running the tsunami benchmark with the paper's setup, LEVDA's relative RMSE is not about 5% or lower by assimilation step ~5, LD-EnSF reaches the same error just as fast, or LEVDA's error after step 15 is clearly worse than LD-EnSF's (more than ~2 percentage points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x427 at 0x1CBD1DD6180>

### Image Kind
figure

### Caption
Figure 1: Relative RMSE of the ensemble-mean trajectory over time for Kolmogorov flow (left), tsunami modeling (middle), and atmospheric modeling (right); shaded regions show the standard deviation of member-wise relative RMSE.

### Arxiv Url
https://arxiv.org/abs/2602.19406

### Openreview Url
https://openreview.net/forum?id=MIQZKYcZ9Z

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.19406

###  Split
train

---

## Paper 186
### Arxiv Id
2602.19770

### Title
The Confusion is Real: GRAPHIC – A Network Science Approach to Confusion Matrices in Deep Learning

### Authors
['Johanna S. Fröhlich', 'Bastian Heinlein', 'Jan Claar', 'Hans Rosenberger', 'Vasileios Belagiannis', 'Ralf R Müller']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
harder

### Background
Explainability methods usually explain single predictions or rely on human-defined concepts. GRAPHIC instead works at the level of classes: it builds confusion matrices for intermediate layers of a network, treats each one as a directed graph over classes, and uses network-science tools (modularity-based community detection, assortativity) to follow how class confusions change across layers and training epochs. As a side effect of this probing setup, the paper also measures how linearly separable the classes are at each layer over training. There it reports that a vision transformer behaves differently from a CNN.

### Method
During training, a linear classifier (softmax over W h + b) is fit at regular checkpoints on the features from each intermediate stage of the network under study. It uses the loss λ·CE(z, y) + (1−λ)·CE(z, ỹ), where y is the true label and ỹ is the network's own prediction. For the linear-separability analysis, λ = 1, so the probes see only true labels. The probes are trained on 80% of the CIFAR-100 training split. Accuracy is measured on the held-out 20% ('training set' curves) and on the CIFAR-100 validation split ('validation set' curves).

The network is the efficient vision transformer of Irandoust et al. (2022), called EffVit in the paper, trained from scratch on CIFAR-100 with batch size 64, learning rate 0.001 and AdamW for 1,000 epochs. A probe (learning rate 0.01) is trained every 10 epochs on the outputs of decoders 1, 3, 6, 9 and 12. For comparison, ResNet-50 is trained on CIFAR-100 (Adam, learning rate 0.003, batch size 1,024, 71 epochs) and probed every 5 epochs on the outputs of its four blocks. The paper reports that the ResNet-50 probe accuracies increase and then plateau, with no drop (Appendix Figure 11).

### Claim
In EffVit trained on CIFAR-100, true-label linear-probe accuracy for early decoders peaks early and then declines: decoder 1 goes from about 0.22 (around epoch 200) to about 0.13 (epoch 1000), and decoder 3 from about 0.41 (epochs 200–350) to about 0.32. Over the same run, decoders 9 and 12 rise to about 0.79 and 0.85 validation accuracy and stay there.

### Claim Source
Figure 7, page 12

### Metric
Accuracy of linear probes trained on true labels (λ = 1), on the held-out 20% of the training split and on the validation split; higher means more linearly separable. Single run with no error bars. The values here are read off the plot and are approximate.

### Comparison
Probe accuracy at early decoders (1, 3) near their peak (~epoch 200) vs. at the end of training (epoch 1000); contrasted with the later decoders (9, 12) and with ResNet-50, whose probe accuracies increase monotonically (Appendix Figure 11).

### Falsification Criterion
In a reproduction, linear-probe accuracy on decoders 1 and 3 does not fall substantially from its peak by the end of training (for example, decoder 1 stays above about 0.20 and decoder 3 stays above about 0.38 at epoch 1000), or the drop goes away when the probe hyperparameters or seed change.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1311x550 at 0x1CBD1DD61E0>

### Image Kind
figure

### Caption
Figure 7: Linear separability trends in EffVit. Accuracy of CMs generated by LCs trained on true labels for decoders 1, 3, 6, 9, and 12 of EffVit, shown over the training epochs.

### Arxiv Url
https://arxiv.org/abs/2602.19770

### Openreview Url
https://openreview.net/forum?id=UP9bx1WJwR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.19770

###  Split
train

---

## Paper 187
### Arxiv Id
2602.19931

### Title
Expanding the Role of Diffusion Models for Robust Classifier Training

### Authors
['Pin-Han Huang', 'Shang-Tse Chen', 'Hsuan-Tien (Tien) Lin']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Adversarial training (AT) is the main way to make image classifiers robust to small worst-case input perturbations, and the strongest current recipe (DM-AT) adds millions of synthetic images generated by a diffusion model. That recipe uses the diffusion model only as a data generator. Diffusion models also have intermediate activations that work as good discriminative features, and the paper asks whether those representations can serve as an extra training signal that makes adversarially trained classifiers more robust.

### Method
Diffusion Representation Alignment (DRA) adds an auxiliary loss to adversarial training. For CIFAR-10, a frozen EDM diffusion model (the same CIFAR-10 checkpoint Wang et al. 2023b used to generate DM-AT synthetic data) receives the image noised at sigma_t = 0.1; the UNet bottleneck activations before the upsampling layers are average-pooled over space to give the target representation h^DR. The classifier's penultimate representation of the adversarial example, f_theta(x_hat), goes through a trainable 3-layer MLP projection head g_proj, and L_DRA = -cos(g_proj(f_theta(x_hat)), h^DR). The total loss is L_AT + lambda * L_DRA with lambda = 1.2 (chosen by a sweep on CIFAR-100, then fixed everywhere).

The adversarial training follows DM-AT: 10-step PGD TRADES (beta = 5), epsilon = 8/255, step size 2/255, SGD momentum 0.9, weight decay 5e-4, lr 0.2 with cosine schedule, and weight averaging (tau = 0.995). For the chosen claim, a WRN-34-10 is trained on CIFAR-10 real data only (no synthetic images), batch 128, 200 epochs, and evaluated with AutoAttack (l_inf, 8/255) on the CIFAR-10 test set.

### Claim
On CIFAR-10 (l_inf, eps = 8/255) with WRN-34-10, no synthetic data, batch 128 and 200 epochs, adding DRA to adversarial training raises AutoAttack robust accuracy from 55.25% to 57.29% and clean accuracy from 84.33% to 88.54%.

### Claim Source
Table 2, page 6

### Metric
AutoAttack robust accuracy and clean accuracy (%) on the CIFAR-10 test set, higher is better; single runs, no error bars reported

### Comparison
AT+DRA vs. plain AT (TRADES) under the same architecture, batch size and epochs; AT+ADR and AT+IKL are listed as prior-method references

### Falsification Criterion
A reproduction of AT and AT+DRA with matched settings (ideally over several seeds) shows an AutoAttack gain for AT+DRA under about 1 point, or a gain within seed-to-seed variation, or no clean-accuracy gain.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1277x694 at 0x1CBD1DD6390>

### Image Kind
table

### Caption
Table 2. Comparison with state-of-the-art adversarial robustness methods across different settings on CIFAR-10.

### Arxiv Url
https://arxiv.org/abs/2602.19931

### Openreview Url
https://openreview.net/forum?id=oRtG25ar63

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.19931

###  Split
train

---

## Paper 188
### Arxiv Id
2602.20191

### Title
MoBiQuant: Mixture-of-Bits Quantization for Token-Adaptive Any-Precision LLM

### Authors
['Dongwei Wang', 'Jinhee Kim', 'Seokho Han', 'Denis Gudovskiy', 'Yohei Nakata', 'Tomoyuki Okuno', 'KhayTze Peong', 'Kang E Jeon', 'Jong Hwan Ko', 'Yiran Chen', 'Huanrui Yang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Edge devices often need to run an LLM at different weight precisions depending on available memory and compute, but storing one quantized model per precision is expensive. Post-training quantization (PTQ) methods such as OmniQuant calibrate their parameters (clipping, scaling) for one target bit-width, and the paper shows these parameters transfer poorly when the model is run at a different bit-width. The authors attribute this to 'outlier migration': the set of tokens with the largest quantization error changes with precision. Any-precision methods (AnyPrecisionLLM, AnyBCQ) support several bit-widths from one model, but they rely on vector quantization or per-precision scaling factors.

### Method
MoBiSlice decomposes each linear-layer weight into E = 4 slices of 2 bits by recursive residual quantization (W1 = Q(W), W2 = Q(W - W1), ...), with every slice using scales derived from one shared set of OmniQuant calibration parameters (each slice's scale is the previous one's divided by 2^(b_e) - 1). Summing the first k slices gives a 2k-bit weight. MoBiRoute is a 2-layer MLP router per linear layer that scores, for each token, whether each residual slice should be used. The first slice is always active. A temperature-annealed sigmoid gate becomes a binary mask by the end of calibration, and a budget regularizer pushes the average bit-width from 8 bits down to a 3-bit target on a logarithmic schedule.

Router and OmniQuant parameters (LWC, LET) are calibrated jointly, block by block, on 128 WikiText2 sequences (20 epochs, weight-only, group size 128) with the pretrained weights frozen. At inference the average precision is set by a per-layer threshold on the router scores, chosen as a quantile on calibration data so that a target fraction of slices is active. In Fig. 4 both OmniQuant and MoBiQuant are calibrated at 3 bits. OmniQuant's 3-bit parameters are then reused to quantize the model at 4, 5 and 6 bits, while MoBiQuant changes its threshold to reach the same average bit-widths. The metric is WikiText2 perplexity.

### Claim
With both methods calibrated at 3-bit and evaluated at an unseen 4-bit average precision, MoBiQuant reaches about 2.75 lower WikiText2 perplexity than OmniQuant on LLaMA3-8B (about 7.3 vs. 10.05) and about 2.97 lower on LLaMA3.2-3B (about 9.4 vs. 12.35).

### Claim Source
Figure 4, page 7

### Metric
WikiText2 perplexity (lower is better) versus average weight bit-width; single runs, no error bars or seeds reported

### Comparison
MoBiQuant (OmniQuant backbone + MoBiSlice + MoBiRoute, calibrated at a 3-bit target) vs. OmniQuant calibrated at 3-bit and run at 3, 4, 5 and 6 bits, on LLaMA3.2-3B, LLaMA2-7B and LLaMA3-8B

### Falsification Criterion
With both methods calibrated at 3-bit on 128 WikiText2 samples, MoBiQuant at 4 average bits fails to beat 3-bit-calibrated OmniQuant run at 4 bits by at least about 1 PPL on LLaMA3.2-3B or LLaMA3-8B, or OmniQuant's 3-to-4-bit transfer does not degrade the way the plot shows.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x372 at 0x1CBD1DD63F0>

### Image Kind
figure

### Caption
Figure 4: Any-precision inference performance comparison. MoBiQuant outperforms the PTQ baseline across multiple unseen target bit-widths on various LLaMA models, maintaining smooth and fine-grained precision scaling even at extremely low 2–3-bit precision range.

### Arxiv Url
https://arxiv.org/abs/2602.20191

### Openreview Url
https://openreview.net/forum?id=SztgGrvHcl

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.20191

###  Split
train

---

## Paper 189
### Arxiv Id
2602.20354

### Title
3DSPA: A 3D Semantic Point Autoencoder for Evaluating Video Realism

### Authors
['Bhavik Chandna', 'Kelsey Allen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Judging whether AI-generated videos are realistic (physically plausible, semantically coherent motion) still relies mostly on human ratings or curated real/fake video pairs, and neither scales. Earlier automated metrics mostly measure frame quality or temporal smoothness. TRAJAN (Allen et al., 2025) scores a video by how well a 2D point-trajectory autoencoder can reconstruct its tracks, but it sees neither depth nor what the objects are. This paper asks whether adding 3D structure and semantic features to such a trajectory autoencoder gives a reference-free realism score that tracks human judgments better.

### Method
3DSPA is an encoder-decoder over point tracks, initialized from the TRAJAN checkpoint. Each support track (x, y, z, occlusion) is sinusoidally encoded, concatenated with DINOv2 features (frozen) sampled at the track location, and summarized by occlusion-masked self-attention into a readout token; a Perceiver-style transformer compresses all track tokens into a 128 x 64 latent. The decoder takes this latent and a query point (x, y, z, t) and predicts the full 3D trajectory and occlusion flags. It is trained with an L1 position loss plus occlusion BCE (depth predictions are also regularized with a scale-invariant penalty) on 38k Kubric3D scenes and the TAPVid-3D main split, with tracks split half support, half query.

At inference, dense 2D tracks are estimated with CoTracker3 and lifted to 3D with VideoDepthAnything metric depth; half of the tracks are given as support and half are reconstructed. The per-video realism score is the Average Jaccard (AJ, as in TAPVid-3D) of the reconstructed query tracks against the input tracks. On VideoPhy-2, the score is the Spearman rank correlation between per-video AJ and human physical-commonsense (PC) ratings. Ablations: 3DSPA (no 3D) uses 2D tracks plus DINOv2, 3DSPA (no DINO) uses 3D tracks without semantics, and 3DSPA (no 3D, no DINO) is the pretrained TRAJAN checkpoint. None of these is fine-tuned on VideoPhy-2.

### Claim
On VideoPhy-2, per-video Average Jaccard from 3DSPA reaches a Spearman correlation of 0.74 with human physical-commonsense ratings, compared with 0.50 for 3DSPA without DINO features, 0.40 without 3D, and 0.19 for TRAJAN (no 3D, no DINO).

### Claim Source
Table 3, page 7

### Metric
Spearman rank correlation between per-video AJ and human PC ratings (higher is better); single numbers, with no seeds, confidence intervals or number of videos reported

### Comparison
3DSPA vs. its ablations 3DSPA (no DINO), 3DSPA (no 3D), and TRAJAN = 3DSPA (no 3D, no DINO), all scored with the same AJ pipeline on the same videos; fine-tuned VLM evaluators (VideoCon-Physics 0.48, VideoPhy-2 AutoEval 0.76) are listed for reference

### Falsification Criterion
With the released (or retrained) 3DSPA, the Spearman correlation between per-video AJ and VideoPhy-2 human PC ratings is not clearly above that of the no-DINO variant and TRAJAN (e.g. 3DSPA below about 0.6, or within about 0.1 of 3DSPA (no DINO)).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=672x538 at 0x1CBD1DD65A0>

### Image Kind
table

### Caption
Table 3. Spearman rank coefficients on the VideoPhy-2 benchmark for physical commonsense (PC). Video Evaluation Models are fine-tuned vision-language models.

### Arxiv Url
https://arxiv.org/abs/2602.20354

### Openreview Url
https://openreview.net/forum?id=OOMPX54uZM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.20354

###  Split
train

---

## Paper 190
### Arxiv Id
2602.22586

### Title
TabDLM: Free-Form Tabular Data Generation via Joint Numerical–Language Diffusion

### Authors
['Donghong Cai', 'Jiarui Feng', 'Yanbo Wang', 'Da Zheng', 'Yixin Chen', 'Muhan Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Synthetic tabular data is used for data augmentation, privacy and training foundation models. Real tables increasingly mix numerical, categorical and free-form text columns. Tabular diffusion models handle numbers and categories well but cannot generate open-vocabulary text, while LLM-based generators produce text naturally but serialize numbers as multi-token strings, which the authors argue hurts the modelling of precise values and of dependencies between numerical and categorical columns.

### Method
TabDLM starts from the masked diffusion language model LLaDA-8B (frozen, with LoRA rank 16 on attention and MLP layers). Categorical and text cells are tokenized and noised by masked diffusion. Each numerical cell is quantile-normalized, noised with continuous VE/EDM-style Gaussian diffusion (power-mean per-feature schedule following TabDiff, sigma 0.002 to 80), and mapped to a single token embedding by a frozen pretrained float MLP encoder plus a trainable projector; a symmetric projector plus frozen MLP decoder maps outputs back to numbers. One shared time t drives both noise processes. The input sequence is a schema prompt, then categorical/text tokens, then numerical tokens, processed with bidirectional attention. Loss is masked-token cross-entropy plus a warmed-up MSE on the decoded numbers; sampling runs the probability-flow ODE for numbers and iterative unmasking for tokens.

The matched baseline LLaDA-8B SFT uses the same backbone, training data and LoRA recipe but represents numbers as digit tokens. On Adult, Default, Shoppers, Magic and Beijing (TabDiff preprocessing and splits), the synthetic data is scored with Shape (column-wise marginal error) and Trend (pairwise column dependency error), both in percent, lower is better.

### Claim
On five tabular benchmarks without text columns, TabDLM's Trend error averages 2.65% versus 22.10% for LLaDA-8B SFT with the same backbone and data but digit-token numbers, and is lower on every dataset (e.g. Adult 2.74 vs 26.15, Default 2.33 vs 26.30); it is also lower on every dataset than the strongest language-model baseline on Trend, Qwen2.5-7B SFT (average 17.49%).

### Claim Source
Table 3, page 10 (per-dataset values also in Table 14, page 25)

### Metric
Trend error (%) on pairwise column correlations, lower is better; Shape error (%) also reported. TabDLM, LLaDA-8B SFT and the Qwen baselines are single runs with one fixed seed shared across methods and no error bars. The ± values in Tables 13-14 are mean ± standard deviation over multiple runs, given only for baselines reproduced from prior work (the specialized tabular models and GReaT).

### Comparison
TabDLM (LLaDA-8B + continuous numerical diffusion) vs. LLaDA-8B SFT (same backbone, numbers as digit tokens), and vs. Qwen2.5-7B SFT, the strongest language-model baseline on average Trend; tabular-diffusion baselines shown for context

### Falsification Criterion
Retraining both models with the released code yields a TabDLM Trend error that is not clearly below LLaDA-8B SFT (e.g. less than a 2x reduction) on the tested dataset(s), or the gap disappears across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x619 at 0x1CBD1DD6600>

### Image Kind
table

### Caption
Table 3: Results on the error rates (%) of Shape ↓ / Trend ↓. Each cell reports Shape / Trend. Full per-metric results are provided in Appendix C.1. (B: best overall; B: best in language-based model)

### Arxiv Url
https://arxiv.org/abs/2602.22586

### Openreview Url
https://openreview.net/forum?id=2wkDrJJ6B1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.22586

###  Split
train

---
