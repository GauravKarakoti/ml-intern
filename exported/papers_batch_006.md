# NeurIPS 2026 Papers — Batch 6

## Paper 51
### Arxiv Id
2510.05416

### Title
Correlating Cross-Iteration Noise for DP-SGD using Model Curvature

### Authors
['Xin Gu', 'Yingtai Xiao', 'Guanlin He', 'Jiamu Bai', 'Daniel Kifer', 'Kiwan Maeng']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
DP-SGD trains models with differential privacy by clipping per-example gradients and adding Gaussian noise, but this costs a lot of accuracy. DP-MF methods such as DP-BandMF instead add noise that is correlated across iterations through a mixing matrix C, so that later noise partly cancels earlier noise at the same privacy cost. C is chosen by minimizing a data-independent proxy for the error, which only counts the noise added to each gradient. It ignores the fact that earlier noise also moves the point where later gradients are taken, an effect governed by the loss curvature (Hessian).

### Method
NoiseCurve keeps the DP-BandMF framework unchanged (banded X = C^T C with unit diagonal, the same batch sampling and privacy accounting, and C recovered by Cholesky) and replaces only the objective used to choose X. The new objective is Tr((V^T M V) X^{-1}), where M = Diag(mu_0..mu_{p-1}) holds the eigenvalues of a Hessian upper bound H_hat, and V[i,j] = (1 - eta*mu_i)^{T-j-1} depends on the learning rate eta and the number of steps T. It comes from an exact analysis of the expected final loss under quadratic loss.

H_hat is estimated from unlabeled public data (6,000 TinyImageNet samples for CIFAR-10, per Appendix A.1): the model is pre-trained on the public data with random labels, the Hessian is computed at the resulting weights, and negative eigenvalues are set to 0. For the Table 1(a) setting (only the last linear layer of an ImageNet-pretrained torchvision ResNet152 is finetuned on CIFAR-10, so the loss is convex), the full H_hat is computed. Training runs for 20 epochs with batch size 450, a constant learning rate, no momentum and delta=1e-5. Learning rate, clip norm and band size b (in [1,20]) are tuned with Optuna on a 10% validation split held out from the training set.

### Claim
On CIFAR-10 last-layer finetuning of an ImageNet-pretrained ResNet152 (delta=1e-5), NoiseCurve reaches 78.3 ± 0.05% test accuracy at eps=2 and 80.14 ± 0.28% at eps=5, compared with DP-BandMF's 77.33 ± 0.09% and 78.35 ± 0.07% (DP-SGD: 77.14 ± 0.17% and 78.31 ± 0.23%).

### Claim Source
Table 1(a), page 7

### Metric
Test accuracy (%) on CIFAR-10, higher is better; mean ± std over runs (caption says 6 runs, text and Appendix A.3 say 3 seeds per cell)

### Comparison
NoiseCurve vs. DP-BandMF and DP-SGD, same model, data, epochs, batch size and validation-based hyperparameter tuning, at eps = 1, 2, 5

### Falsification Criterion
At eps=2 or eps=5, NoiseCurve's mean accuracy is within about one std of DP-BandMF's (e.g. less than ~0.3 points ahead), or DP-BandMF with tuned band size matches or beats it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=744x455 at 0x1CBD1D2D3A0>

### Image Kind
table

### Caption
Table 1. Test mean accuracy and standard deviation (over 6 runs). (a) Last layer finetuning of ResNet152 (convex loss). (b) Full finetuning of a small CNN (nonconvex loss).

### Arxiv Url
https://arxiv.org/abs/2510.05416

### Openreview Url
https://openreview.net/forum?id=Z96zEg7guN

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.05416

###  Split
train

---

## Paper 52
### Arxiv Id
2510.05849

### Title
ESS-Flow: training-free guidance as Bayesian inference in source space

### Authors
['Adhithyan Kalaivanan', 'Zheng Zhao', 'Jens Sjölund', 'Fredrik Lindsten']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Training-free guidance steers a pretrained diffusion or flow model toward samples with a target property without retraining it. Most such methods (DPS, D-Flow, PnP-Flow, DAPS) need gradients of the reward or likelihood, and sometimes of the generative map too. In scientific design problems those gradients are often unavailable, for example when the generator rounds discrete atom types or the reward comes from an external simulator. Gradient-based guidance can also get stuck in disconnected modes of the data distribution, such as different atomic compositions.

### Method
ESS-Flow treats a flow model with a Gaussian source as a deterministic transport map x = T(z), z ~ N(0, I), and samples the target pi(z) proportional to g(T(z)) N(z; 0, I) directly in source space using elliptical slice sampling (ESS). Each MCMC step draws nu ~ N(0, I), proposes z' = z cos(theta) + nu sin(theta) along the ellipse, and accepts if log g(T(z')) exceeds log g(T(z)) + log u. On rejection it shrinks the angle bracket and tries again. The method only needs forward evaluations of T and g, with no gradients and no tuning.

For materials, the prior is FlowMM (Riemannian flow matching on MP-20). The atom types are rounded to discrete values, so the generator is not differentiable. The potential is g = exp(-(P - y)^2 / 2 sigma^2), where P is predicted by ALIGNN models trained on JARVIS-DFT. Targets are bulk modulus 300 GPa (4 atoms, sigma = 10 GPa) and shear modulus 200 GPa (4 atoms, sigma = 10 GPa), both above the prior's 99th percentile. ESS-Flow uses 50 ODE steps and 1000 parallel chains run for 201 MCMC steps, keeping the final state of each chain (200 burn-in). The baselines are D-Flow, PnP-Flow, and DAPS. They use soft atom embeddings (D-Flow, PnP-Flow) or Metropolis-Hastings bit flips for atom types (DAPS), with hyperparameters given in Appendix Table 7. The metric is the absolute error between the predicted property and the target over the generated samples.

### Claim
When guiding FlowMM toward bulk modulus 300 GPa and shear modulus 200 GPa with ALIGNN-predicted properties, ESS-Flow reaches a mean absolute error of 8.99 ± 6.69 GPa and 10.53 ± 9.21 GPa. The best gradient-based baselines reach 39.14 ± 26.47 (DAPS) and 75.48 ± 33.45 (PnP-Flow).

### Claim Source
Table 2, page 7

### Metric
Mean absolute error between the ALIGNN-predicted property of generated materials and the target, in GPa (lower is better). ± is the standard deviation across generated samples (1000 samples, one run), not across seeds.

### Comparison
ESS-Flow vs. D-Flow, PnP-Flow, and DAPS. All use the same FlowMM prior, the same ALIGNN predictor, and the same target and atom count.

### Falsification Criterion
With the same FlowMM prior, ALIGNN predictor and settings, ESS-Flow's mean absolute error on bulk or shear modulus is not clearly lower than the best of DAPS or PnP-Flow. For example, the best baseline comes within ~2x of ESS-Flow, or ESS-Flow's bulk-modulus MAE exceeds ~20 GPa.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x250 at 0x1CBD1D2D400>

### Image Kind
table

### Caption
Table 2: Mean and standard deviation of absolute errors between the sample properties and targets, and of energy above hull values.

### Arxiv Url
https://arxiv.org/abs/2510.05849

### Openreview Url
https://openreview.net/forum?id=qokTHEVYpp

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.05849

###  Split
train

---

## Paper 53
### Arxiv Id
2510.06388

### Title
Truthful Calibration Errors for Multi-Class Prediction

### Authors
['Yuxuan Lu', 'Yifan Wu', 'Jason Hartline', 'Lunjia Hu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Binned calibration errors such as the Expected Calibration Error (ECE) are widely used to evaluate and compare probabilistic classifiers, but prior empirical work (Nixon et al. 2019; Minderer et al. 2021) found that model rankings by calibration error can reverse when only the number of bins changes. The paper argues that this happens because standard binned errors are not truthful: a predictor can lower its measured error by reporting coarser, distorted probabilities instead of the true conditional distribution. It proposes truthful squared binned errors for multiclass prediction and argues that among nearly calibrated predictors they should rank models consistently with downstream loss, whatever the binning.

### Method
The truthful classwise error LinCE^cw_B averages, over the k classes, a squared binned residual for each one-vs-all coordinate: for class r, bin the scalar reports p_i^(r) with an outcome-independent rule B, then compute (1/n^2) * sum over bins of (sum_{i in bin} (p_i^(r) - 1[y_i = r]))^2. The paper also defines a corrected confidence error ConfCE^corr (squared binned confidence residual plus a (1/n)(1 - accuracy) correction). The baselines are the standard l1 confidence ECE with fixed equal-width bins (ConfECE) and the squared confidence error without the correction (ConfCE), both of which the paper shows are non-truthful. Cal_(qua,m) means m quantile bins and Cal_(fix,m) means m fixed bins, with m in {2000, 20, 5}.

CIFAR-100 keeps the 50k training images, and the official 10k test set is split into 5k validation and 5k test (seed 42). The within-model pool uses 40 fine-tuning traces of ImageNet-pretrained timm mobilenetv3_small_100 trained on random subsets of 2.5% to 100% of the training data (steps of 2.5%), with 224x224 inputs, SGD (momentum 0.9), lr 1e-3, weight decay 5e-4, cosine schedule, batch size 256 and 100 epochs. Every epoch checkpoint (excluding warm-up epochs) is temperature-scaled on validation cross-entropy with L-BFGS and evaluated on the test split. Table 1 reports Spearman correlations across all checkpoints between classification error and each calibration error, and between the same error computed with different bin counts.

### Claim
On the within-model MobileNetV3-Small-1.0 CIFAR-100 checkpoint pool, the truthful classwise error with 5 quantile bins keeps a Spearman correlation of 0.884 ± 0.007 with classification error, whereas the standard confidence ECE with 5 fixed bins gives -0.277 ± 0.030 and the uncorrected squared confidence error with 5 quantile bins gives -0.121 ± 0.032. Across bin counts, LinCE^cw(2k) vs. LinCE^cw(5) correlate at 0.895 ± 0.007, against -0.285 ± 0.030 for ConfECE(2k) vs. ConfECE(5).

### Claim Source
Table 1 (Appendix F), page 22; illustrated in Figure 3, page 12 and Figure 1, page 3

### Metric
Spearman rank correlation over temperature-scaled checkpoints (higher = more consistent ranking); ± is 1.96 standard deviations (the paper does not say how the std is estimated); no seed replication

### Comparison
Truthful LinCE^cw (quantile bins) vs. non-truthful ConfECE (fixed bins) and ConfCE (quantile bins), with each error computed at 2000, 20 and 5 bins on the same checkpoints

### Falsification Criterion
On a re-run within-model pool, the Spearman correlation between classification error and LinCE^cw_(qua,5) is not clearly positive and not clearly higher than that of ConfECE_(fix,5) (e.g. LinCE^cw below about 0.6, or ConfECE_(fix,5) also above 0.6), or LinCE^cw_(qua,2k) and LinCE^cw_(qua,5) disagree in ranking about as much as ConfECE_(fix,2k) and ConfECE_(fix,5).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1338x1247 at 0x1CBD1D2D4F0>

### Image Kind
table

### Caption
Spearman rank correlations on the test split for the calibration-error comparisons in our binning-robustness analysis. For each calibration-error family, the table reports the correlation between classification error and each calibration error, as well as the pairwise correlations among calibration errors computed with different bin choices. The last two columns compare the within-model MobileNetV3-Small-1.0 setting and the cross-model setting. The reported ± values denote 1.96 standard deviations for confidence estimation. Truthful calibration errors remain stable across binning choices, whereas non-truthful calibration errors are substantially more sensitive to the choice of bin size. In particular, truthful errors display better rank correlation among errors computed with different binning sizes.

### Arxiv Url
https://arxiv.org/abs/2510.06388

### Openreview Url
https://openreview.net/forum?id=q98y9pHu2F

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.06388

###  Split
train

---

## Paper 54
### Arxiv Id
2510.06627

### Title
POME: Post Optimization Model Edit via Muon-Style Projection

### Authors
['Yong Liu', 'di fu', 'Yang Luo', 'Zirui Zhu', 'Minhao Cheng', 'Cho-Jui Hsieh', 'Yang You']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Fine-tuning a pretrained LLM with Adam yields a weight update Delta W = W_ft - W_pre whose singular-value spectrum is dominated by a few directions. Matrix-aware optimizers such as Muon orthogonalize each step's update so that all directions contribute equally, but doing this every step is awkward in sharded (ZeRO/FSDP) training. The paper asks whether a fine-tuned model can be improved using only W_pre and W_ft, with no extra data or training, by applying a Muon-style projection once to the final accumulated update.

### Method
For each selected layer, POME computes the SVD of Delta W = U Sigma V^T, keeps the top-k singular vectors (k = 0.5 * rank(Delta W) by default), sets all retained singular values to one, and rescales: Delta W_hat = alpha * U_k V_k^T, with alpha = beta * ||Delta W|| / ||U_k V_k^T|| (Eq. 12) and beta chosen on a small held-out validation set (Appendix A.3 suggests training accuracy can be used). The edited model is W_E = W_pre + Delta W_hat; all other layers are left unchanged. Based on a per-layer-type study (Table 1), the main experiments edit only the FFN up_proj matrices.

For the chosen claim, POME is applied to the publicly released MetaMath-Mistral-7B (huggingface.co/meta-math/MetaMath-Mistral-7B), with Delta W computed against its pretrained base checkpoint (the paper does not name it; presumably Mistral-7B-v0.1) and, per the paper's stated default for main experiments, only up_proj edited, and both the original and edited models are evaluated on GSM8K and MATH test sets (vLLM inference).

### Claim
Applying POME (up_proj layers, k = 0.5 * rank) to the public MetaMath-Mistral-7B checkpoint raises GSM8K accuracy from 77.9% to 79.5% (+1.6) and MATH accuracy from 28.1% to 28.5% (+0.4), with no extra data or training.

### Claim Source
Table 3, page 7

### Metric
Test accuracy (%) on GSM8K and MATH, higher is better; single evaluation, no error bars or seeds reported

### Comparison
MetaMath-Mistral-7B as released vs. the same checkpoint after the POME edit

### Falsification Criterion
With POME applied as described (up_proj, k = 0.5 * rank, beta tuned on held-out or training data, not the test set), the edited model does not improve GSM8K accuracy over the unedited checkpoint evaluated with the same prompt and decoding, or the gain is within the variation obtained across reasonable beta values / evaluation settings.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x238 at 0x1CBD1D2D6D0>

### Image Kind
table

### Caption
Table 3: Effect of POME on the publicly available MetaMath-Mistral-7B model, demonstrating generalization to externally trained checkpoints.

### Arxiv Url
https://arxiv.org/abs/2510.06627

### Openreview Url
https://openreview.net/forum?id=zA8hNLdmm6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.06627

###  Split
train

---

## Paper 55
### Arxiv Id
2510.08141

### Title
SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training

### Authors
['Chen Wang', 'Zhaochun Li', 'Bai Jionghao', 'Hexuan Deng', 'Guanting Dong', 'Ge Lan', 'Yue Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
GRPO is a common RL algorithm for post-training reasoning LLMs with verifiable rewards. During training its policy entropy tends to fall steadily (entropy collapse), so sampled outputs become homogeneous and exploration stops early. The usual fixes, entropy bonuses and clip-higher variants such as DAPO, can raise entropy, but the paper reports that they often make it oscillate and lower the reward. The paper wants a way to hold entropy at a chosen level so that exploration stays stable and the link between entropy and performance can be measured.

### Method
SCOPE-RL adds an auxiliary policy-gradient term to the GRPO objective. At each update it samples extra rollouts at temperature T = clip(1 + H0 - H(pi_old), 0.8, 1.2), where H(pi_old) is the mean token entropy of the previous update and H0 = 0.5 is the target. Only correct (reward = 1) auxiliary trajectories are kept, with a target of 64 per update against 512 x 8 = 4096 standard rollouts. Their clipped likelihood ratio, taken against the untempered pi_old with no importance correction for the temperature, is added with weight alpha = 1/64. When entropy is below the target, high-temperature positive samples push it up; when it is above, low-temperature positive samples pull it down.

For the Llama extension (Appendix A.1), Llama-3.1-8B-Instruct is trained on Math12K for four epochs (91 updates) with seeds 1, 2 and 3. Rollout budgets are matched: the number of standard rollouts is reduced by the number of auxiliary rollouts, so every method uses the same total. Baselines are GRPO, DAPO, KL-Cov and CISPO (CISPO's training failed). Evaluation reports Pass@1 at sampling temperature 0.1, top-p 0.95 and 8192 max tokens on 12 math and knowledge benchmarks.

### Claim
On Llama-3.1-8B-Instruct trained on Math12K with matched rollout budgets (3 seeds), SCOPE-RL beats GRPO, DAPO and KL-Cov by more than the seed std on AIME24 (11.25 ± 1.00 vs. best baseline KL-Cov 8.58 ± 0.79, GRPO 7.74 ± 0.34) and on Minerva (29.17 ± 0.56 vs. best baseline GRPO 25.73 ± 1.33).

### Claim Source
Table 6 (Appendix A.1), page 14

### Metric
Pass@1 accuracy (%), higher is better; mean +/- std over 3 training seeds

### Comparison
SCOPE-RL vs. GRPO, DAPO, KL-Cov (CISPO failed to train) on Llama-3.1-8B-Instruct, same data, same number of updates and same total rollout count

### Falsification Criterion
With 3 seeds under matched rollout budgets, SCOPE-RL's mean Pass@1 on AIME24 or on Minerva does not exceed the best of GRPO, DAPO and KL-Cov by more than the larger of the two seed stds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1130x527 at 0x1CBD1D2D820>

### Image Kind
table

### Caption
Additional results on Llama-3.1-8B-Instruct over three independent random seeds. All methods use identical rollout budgets. Results are reported as mean ± standard deviation.

### Arxiv Url
https://arxiv.org/abs/2510.08141

### Openreview Url
https://openreview.net/forum?id=Vt62uaRwMd

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.08141

###  Split
train

---

## Paper 56
### Arxiv Id
2510.08799

### Title
SkipSR: Faster Super-Resolution with Token Skipping

### Authors
['Rohan Choudhury', 'Shanchuan Lin', 'Jianyi Wang', 'Hao Chen', 'Qi Zhao', 'Feng Cheng', 'Lu Jiang', 'Kris Kitani', 'László Jeni']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion-based video super-resolution (SR) is the slow, expensive final stage of cascaded video generation and of video restoration, and its cost grows steeply with resolution because diffusion transformers use self-attention over all patches. Existing speed-ups reduce the number of diffusion steps or sparsify attention, but still spend the same compute on every patch. Many video regions (sky, plain walls, blurry backgrounds) have little high-frequency detail, so they could be upsampled cheaply instead of being refined by the transformer.

### Method
The paper splits a high-resolution video I (T x H x W x 3) into non-overlapping 4 x 16 x 16 x 3 patches and calls a patch skippable if MSE(P, U(D(P))) <= tau, where D is 4x spatial area downsampling, U is bilinear upsampling and tau = 0.0002 (Eq. 1). To check that skipping does not degrade quality in the latent-diffusion setting, they encode I with the video VAE (8x spatial, 4x temporal compression; one skippable pixel patch corresponds to a 1 x 2 x 2 latent patch), replace the latents at skippable positions with the latents of U(D(I)), decode, and compute PSNR, SSIM and LPIPS against I. Expected speed-up is estimated by removing the skippable tokens from the SeedVR2 3B diffusion transformer and profiling it.

SkipSR itself trains a small 4-layer 3D-conv predictor on VAE latents of the low-resolution input to predict this mask, routes only unskipped tokens through the transformer (keeping their original RoPE positions and shifted-window assignments), and fine-tunes SeedVR/SeedVR2 3B with this masking. That training stage is not needed for the chosen claim.

### Claim
With the oracle mask (tau = 0.0002, 4x downsampling), 44.8% of patches are skippable on VBench 720p videos and 31.2% on VideoLQ 720p, and swapping them for bilinear-upsampled latents still gives PSNR 42.24 / 46.61 and LPIPS 0.0400 / 0.0239 against the original, with an estimated diffusion speed-up of 1.8x / 1.5x on SeedVR2.

### Claim Source
Table 1, page 4

### Metric
Skippable % of 4x16x16 patches; PSNR (higher better), SSIM (higher better), LPIPS (lower better) of the VAE-decoded swapped video vs. the original high-resolution video; speed-up of the SeedVR2 diffusion transformer from dropping skippable tokens. Point estimates only; no error bars or seeds reported.

### Comparison
Original high-resolution video vs. the same video with oracle-skippable latent patches replaced by latents of its 4x down-then-up-sampled version; dense SeedVR2 vs. SeedVR2 with skippable tokens removed (speed only).

### Falsification Criterion
On the same datasets at 720p, the skippable fraction under Eq. 1 with tau = 0.0002 is far lower (e.g. under 20% on VBench or AIGC-30), or the swapped reconstruction falls clearly below the reported quality (e.g. PSNR under 40 dB or LPIPS above 0.05 on VBench/VideoLQ), or removing the skippable tokens from SeedVR2-3B yields well under the reported speed-up (e.g. under 1.3x on VBench).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x433 at 0x1CBD1D2D970>

### Image Kind
table

### Caption
Table 1: Oracle Mask Analysis. Using the oracle mask, we measure the reconstruction error of upsampling and swapping simple patches, as well as the resulting expected speedup. We spatially downsample by 4x in all cases.

### Arxiv Url
https://arxiv.org/abs/2510.08799

### Openreview Url
https://openreview.net/forum?id=fVcbQE6MZo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.08799

###  Split
train

---

## Paper 57
### Arxiv Id
2510.12266

### Title
HiLoRA: Adaptive Hierarchical LoRA Routing for Training-Free Domain Generalization

### Authors
['Ziyi Han', 'Huanyu Wang', 'Zeyu Zhang', 'Xiangxiang Dai', 'Xutong Liu', 'John C. S. Lui']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Community hubs host thousands of task-specific LoRA adapters, which suggests serving new inputs by reusing existing adapters instead of training new ones. In practice inputs come without task labels, may belong to tasks with no matching adapter, and activating a fixed number of whole adapters either brings in interfering parameters or leaves out useful ones. Existing routing methods often need task labels or trained gates, or use a fixed top-k, so a training-free router that adapts how much adapter capacity it activates per input would make LoRA reuse more practical.

### Method
HiLoRA treats each rank of a LoRA (a row of the down-projection A paired with a column of the up-projection B) as a rank-one component (ROC). At the sequence level, each LoRA is represented by a Gaussian fitted to instructor-base embeddings of m = 20 examples from its training task; the input's length-normalised log-likelihood under each Gaussian is its score. If some score is positive, all LoRAs with positive score are kept; otherwise the top max(|max score|, k=3) are kept. A total ROC budget of gamma = 40% of the selected LoRAs' summed rank is split across them by multinomial sampling with softmax-of-score probabilities. At the token level, within each selected LoRA the o_i ROCs with the largest projection a^T x are activated, and the summed output is rescaled by sqrt(mean rank / budget). No parameters are trained.

In the within-cluster setting, ten FLAN-v2 NLI tasks are used: five are seen (their LoRAs are in the pool: ANLI-r1, ANLI-r3, MNLI, QNLI, SNLI) and five are unseen (ANLI-r2, CB, MNLI-mismatched, RTE, WNLI). LoRAs are downloaded from HuggingFace. Baselines, all training-free over the same pool except Phatgoose (trained gates), are Retriever (top-3 LoRAs by cosine similarity), LEGO (ROC clustering and merging), Arrow, Phatgoose, Ensemble (average all LoRAs), Merged (merge all LoRAs), plus two single-level ablations. Metric is per-task accuracy, averaged over the ten tasks.

### Claim
On the ten-task NLI within-cluster setting with LLaMA2-7B (five seen, five unseen tasks), HiLoRA reaches 63.41% average accuracy, versus 56.99% for the best non-HiLoRA baseline (Retriever) and 41.61% for Merged, close to the 65.13% of the oracle task-specific LoRA.

### Claim Source
Table 1, page 7

### Metric
Accuracy (%) per task, higher is better, averaged over 10 NLI tasks; single run, no error bars reported

### Comparison
HiLoRA vs. Retriever, LEGO, Arrow, Phatgoose, Ensemble, Merged and the HiLoRA-GS / HiLoRA-ROC ablations; oracle per-task LoRA as upper reference

### Falsification Criterion
With the same LLaMA2-7B LoRA pool and seen/unseen split, HiLoRA's 10-task average accuracy is not at least about 3 points above Retriever (and the other external baselines), or the gap falls within the spread across several random seeds of HiLoRA's multinomial ROC allocation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x477 at 0x1CBD1D2DA90>

### Image Kind
table

### Caption
Table 1: Performance on the NLI cluster using LLaMA2-7B and FLAN-T5-large. Tasks with a white background are set as seen tasks, while those with a gray background are set as unseen tasks. For each task, the best accuracy among all methods is in bold, and the second best is underlined.

### Arxiv Url
https://arxiv.org/abs/2510.12266

### Openreview Url
https://openreview.net/forum?id=ZbObuTCYWv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.12266

###  Split
train

---

## Paper 58
### Arxiv Id
2510.12793

### Title
ViCO: A Training Strategy towards Semantic Aware Dynamic High-Resolution

### Authors
['Long Cui', 'Weiyun Wang', 'Jie Shao', 'Zichen Wen', 'Gen Luo', 'Zhang', 'Linfeng Zhang', 'Wenhai Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multimodal LLMs such as InternVL3.5 use dynamic high-resolution tiling: an image is split into up to 12 patches plus a thumbnail, each encoded as 256 visual tokens, so a single image can cost over 3,000 tokens and visual tokens dominate inference cost for documents, multi-image inputs and video. Existing token-reduction methods (e.g., FastV, SparseVLM) prune tokens with fixed hyperparameters, which tends to hurt vision-sensitive tasks such as OCR. The paper asks whether the number of tokens can be chosen per patch according to its semantic content instead.

### Method
ViCO adds a second MLP connector with 16x downsampling (64 tokens per patch) beside the standard 4x connector (256 tokens per patch). In Consistency Training, a policy model sees images in which a random fraction (uniform in [0,1]) of patches use the 64-token connector, and is trained to minimize the KL divergence between its token-level response distribution and that of a frozen reference model that sees all patches uncompressed. In Router Training, the MLLM is frozen and a lightweight Visual Resolution Router (attention pooling over ViT features of a patch, then an MLP and softmax, ~50M parameters for 8B) is trained with cross-entropy to predict whether compressing that patch increases the consistency loss beyond a threshold (60th percentile of a sliding window of loss ratios).

At inference the router sends each patch to either 64 or 256 tokens. In Table 3, all variants are built on InternVL3.5-8B and evaluated on DocVQA (val), ChartQA, InfoVQA (val), TextVQA, OCRBench, AI2D, MMStar and BLINK. The comparison methods FastV and SparseVLM are applied to the original InternVL3.5-8B at a 'comparable average compression ratio'; the average column is performance relative to the uncompressed Vanilla model.

### Claim
On InternVL3.5-8B, ViCO (trained router, 55.0% of patches compressed on average) retains 99.6% of the uncompressed model's average score across 8 benchmarks, versus 95.9% for FastV and 91.2% for SparseVLM at comparable compression; the gap is largest on InfoVQA (78.6 vs 71.6 vs 55.2) and DocVQA (90.8 vs 87.5 vs 75.9).

### Claim Source
Table 3, page 7

### Metric
Benchmark accuracy/score (higher is better) and average relative to Vanilla InternVL3.5-8B (=100%); single runs, no error bars reported.

### Comparison
ViCO (InternVL3.5-8B with consistency training + patch-level router) vs. FastV and SparseVLM applied to vanilla InternVL3.5-8B at comparable average compression; Vanilla uncompressed model as the 100% reference.

### Falsification Criterion
With the released ViCO-8B (InternVL3.5-8B-Flash) checkpoint and FastV run on vanilla InternVL3.5-8B at a matched fraction of removed visual tokens, ViCO's InfoVQA/DocVQA scores are not clearly above FastV's (e.g., InfoVQA gap below ~2 points), or ViCO's average relative score falls below FastV's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1411x544 at 0x1CBD1D2DC10>

### Image Kind
table

### Caption
Table 3. Ablation and comparative study of ViCO across general and strongly OCR-dependent benchmarks. Experiments are conducted on InternVL3.5-8B. For DocVQA and InfoVQA, the validation sets are used for performance evaluation.

### Arxiv Url
https://arxiv.org/abs/2510.12793

### Openreview Url
https://openreview.net/forum?id=g3Qk3mOpuu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.12793

###  Split
train

---

## Paper 59
### Arxiv Id
2510.13397

### Title
Assessing the robustness of heterogeneous treatment effects in survival analysis under informative censoring

### Authors
['Yuxin Wang', 'Dennis Frauen', 'Jonas Schweisthal', 'Maresa Schröder', 'Stefan Feuerriegel']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Clinical studies often lose patients to dropout, and when dropout depends on survival time (informative censoring), standard estimators of the conditional average treatment effect (CATE) on survival time, which assume censoring is independent of survival, are biased and the CATE is not point-identified. The paper instead bounds the CATE: lower and upper bounds that remain valid under informative censoring, so clinicians can check whether a subgroup's treatment benefit stays positive regardless of how dropouts would have fared.

### Method
For each treatment a, the conditional mean survival time is bounded below by mu-(x,a) = E[T~ | X=x, A=a] (the observed time min(T,C)) and above by mu+(x,a) = nu(0,x,a)[1 - xi(x,a)] + nu(1,x,a) xi(x,a) + gamma(x,a) xi(x,a), where nu(delta,x,a) = E[T~ | Delta=delta, X=x, A=a], xi(x,a) = P(censored | x,a), and gamma is a user-specified bound on expected post-dropout survival (Case 1, domain knowledge; gamma = 50 for the exponential scenario and 30 for sin and logistic-sin). Case 2 (conservative) uses t_max instead. CATE bounds are differences of these CAPO bounds.

The plug-in learner fits nu and xi with random forests and substitutes them into the bound formulas. The SurvB-learner is a two-stage, doubly robust meta-learner: nuisance functions (nu, xi, propensity pi) are fit with random forests under 3-fold cross-fitting, AIPW-style pseudo-outcomes (Eqs. 11-13) are built, and the pseudo-outcomes are regressed on X with a default random forest. Synthetic data (Appendix F): X ~ U[10,100], latent frailty U ~ N(0,1) that shortens both survival T and censoring time C (informative censoring), three treatment-effect functions (exponential, sin, logistic-sin), c0 tuned to censoring rates 0.2/0.4/0.6, 2000 samples per setting and seed. The metric is RMSE of the estimated bounds against oracle bounds computed from the true nuisance functions.

### Claim
With domain-knowledge bounds (Case 1) on synthetic informatively-censored data, SurvB-learner has lower bound-RMSE than the plug-in learner in all 9 scenarios, by margins several times the std over 5 runs, e.g. exponential xi=0.2: 2.541 ± 0.138 vs. 3.244 ± 0.152; sin xi=0.2: 0.799 ± 0.020 vs. 1.400 ± 0.067; logistic-sin xi=0.6: 1.739 ± 0.025 vs. 2.362 ± 0.051.

### Claim Source
Table 1, page 9

### Metric
RMSE of estimated CATE/CAPO bounds (upper and lower) vs. oracle bounds, lower is better; ± is std over 5 random runs

### Comparison
SurvB-learner (doubly robust two-stage meta-learner) vs. plug-in learner, both using default random forests for nuisance estimation, Case 1 domain-knowledge bounds

### Falsification Criterion
In the Case 1 domain-knowledge setting, SurvB-learner's mean RMSE is not lower than the plug-in learner's by more than one std over 5 seeds in a majority of the 9 (function, censoring strength) scenarios.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=519x597 at 0x1CBD1D2DC70>

### Image Kind
table

### Caption
Table 1: Results for experiments with synthetic data. The experiments serve two purposes: (i) to show that our SurvB-learner obtains values close to the oracle bounds, and (ii) to demonstrate that the plug-in learner is not robust and therefore inferior. Experimental details are in Appendix H. We report the mean ± standard deviation of the RMSE compared to the oracle bound over 5 random runs for different synthetic datasets. Overall, we generate over 60 different datasets under varying scenarios. Our SurvB-learner outperforms the plug-in learner by a clear margin.

### Arxiv Url
https://arxiv.org/abs/2510.13397

### Openreview Url
https://openreview.net/forum?id=pYwXc4sHCJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.13397

###  Split
train

---

## Paper 60
### Arxiv Id
2510.13669

### Title
CanvasMAR: Improving Masked Autoregressive Video Prediction With Canvas

### Authors
['Zian Li', 'Muhan Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Masked autoregressive (MAR) models generate an image as continuous tokens, a few at a time in random order, with a small diffusion head per token. Applied to video prediction frame by frame, each frame starts from a fully masked grid. With only a few spatial sampling steps the early token sets have no global structure to build on, so frames become distorted, and the errors compound as frames are rolled out. That forces a trade-off between sampling speed and fidelity, which matters for low-latency or interactive video generation.

### Method
CanvasMAR factorises generation into temporal and spatial autoregression. A Temporal ViT (causal across frames, bidirectional within a frame) encodes past latent frames into a temporal embedding. A Canvas ViT takes this embedding and the most recent frame and, in one deterministic forward pass, predicts a 'canvas': a blurred estimate of the next frame, trained with an L2 reconstruction loss through a linear head (weight 0.1). A Spatial MAR then generates the next frame's tokens set by set. Where vanilla MAR fills masked positions with a single learnable mask embedding, CanvasMAR uses the canvas embedding at those positions, and also conditions on the temporal embedding. The paper also adds a staticness head that orders sampling from low-motion to high-motion regions (MAS), and compositional classifier-free guidance.

For the claim, the authors train a model identical to CanvasMAR but without the canvas component, from scratch, and compare it with CanvasMAR (with and without MAS) under otherwise identical settings, without CFG, while varying the number of spatial autoregressive steps per frame. The BAIR setup is a 211M-parameter model on 64x64 frames (16x16 latents from a causal 3D CNN VAE), batch 192, 600 epochs, with 1 conditioning frame and 16 predicted frames. The metric is debiased FVD with K = 20 samples per test video over the 256 test videos.

### Claim
On BAIR video prediction without CFG, adding the canvas to an otherwise identical video MAR lowers debiased FVD at every step count from 1 to 8. At 4 autoregressive steps per frame (the default), FVD drops from about 50 without the canvas to about 32 with the canvas, and at 8 steps from about 35 to about 30.5.

### Claim Source
Figure 3(a), page 9

### Metric
Debiased FVD on BAIR (lower is better), K = 20 generated clips per test video, 256 test videos. No error bars, seeds or confidence intervals are reported. Values are read off the plot and are approximate.

### Comparison
CanvasMAR (with canvas, with or without motion-aware sampling) vs. the same architecture trained from scratch without the canvas component, both without classifier-free guidance, across 1-8 spatial AR steps per frame

### Falsification Criterion
A matched re-implementation in which the no-canvas model reaches FVD within a few points of the canvas model at 2-4 AR steps on BAIR (e.g. no-canvas FVD below about 40 at 4 steps when the canvas model is about 32), or in which the gap shrinks to within seed-to-seed variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=986x491 at 0x1CBD1D2DE50>

### Image Kind
figure

### Caption
Fig. 3: Component-level analysis. In the first two figures, classifier-free guidance is not used, and MAS represents the motion-aware sampling order. (a) Effectiveness of canvas and motion-aware sampling on BAIR. (b) Effectiveness of canvas and motion-aware sampling on UCF-101. (c) Effectiveness of compositional classifier-free guidance, where sCFG represents spatial (canvas) CFG, and tCFG represents the temporal CFG. The metric is FVD; the lower, the better.

### Arxiv Url
https://arxiv.org/abs/2510.13669

### Openreview Url
https://openreview.net/forum?id=znXlOaeZCI

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.13669

###  Split
train

---
