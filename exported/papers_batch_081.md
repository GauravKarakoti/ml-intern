# NeurIPS 2026 Papers — Batch 81

## Paper 801
### Arxiv Id
2609.36429

### Title
Towards Scalable Context-Aware Single-Cell Spatial Transcriptomics Prediction from Histology Images

### Authors
['Zijun Gao', 'Chunbin Gu', 'Xiangde Luo', 'Jinxi Xiang', 'Pheng-Ann Heng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Spatial transcriptomics measures gene expression at known tissue locations, but it is expensive, whereas H&E-stained histology slides are cheap and routine. Most methods that predict expression from H&E work at the level of Visium spots, which average dozens of cells. Platforms such as 10x Xenium now give single-cell expression paired with H&E, so it is possible to train models that predict expression for each cell. The open question is how to build good per-cell image features: either crop each cell and run a pathology foundation model on it (slow, loses context), or use segmentation-mask CNNs (no strong pretrained features).

### Method
CELLO runs one pathology foundation model (Virchow2 by default) forward pass per 224x224 H&E patch. It reshapes the patch tokens into a 2D feature map and bilinearly samples (grid_sample) a feature at each cell centroid. That query is then refined by multi-head cross-attention over all patch tokens, using 2D RoPE and an additive Gaussian distance-decay bias -||s_i - c_m||^2 / (2p^2). The output is layer-normalized and passed to a two-layer MLP that predicts log-normalized expression over a 1,915-gene union vocabulary, with the loss restricted to each sample's measured panel. Training uses a cell-level Huber loss plus 0.5 x a patch-sum Huber loss. The backbone is progressively unfrozen: frozen for the first 10% of epochs, gradually unfrozen with a linearly increasing backbone learning rate (up to 2e-5) over the next 30%, and fully fine-tuned thereafter. Training runs 200 epochs with AdamW on 4 H100s.

Benchmark: 52 HEST-1k Xenium/H&E pairs across 12 organs, split 36 train / 4 val / 12 test. The in-distribution (ID) test set has one slide each for Lung, Breast, Bowel, Skin, Pancreas and Lymphoid. Baselines are trained on the same split: UNet3+ on cell masks (GHIST-style), DeepSpot2Cell (per-cell crops through a frozen foundation model), and Grid (CELLO without the cross-attention). The metric is the mean per-gene Pearson correlation over HVG-k, which the paper defines as the top-k most predictive genes among the highly variable genes, computed per test slide over that slide's measured genes.

### Claim
On the 6 in-distribution Xenium test slides, CELLO reaches an average HVG PCC-50 of 0.4390 vs. 0.2773 for DeepSpot2Cell, the strongest prior-method baseline (0.2044 for UNet3+), and beats DeepSpot2Cell on every one of the 6 tissues (e.g. Bowel 0.6599 vs. 0.4163, Breast 0.5243 vs. 0.3583).

### Claim Source
Table 1, page 7 (MPG/SVG versions in Table 5, page 18)

### Metric
Mean Pearson correlation between predicted and measured per-cell expression over HVG-50, defined in the paper as the top-50 most predictive genes among the highly variable genes (HVG PCC-50), higher is better; single seed (42), no error bars or confidence intervals reported

### Comparison
CELLO (Virchow2, fine-tuned) vs. DeepSpot2Cell, UNet3+ and Grid, all trained by the authors on the same 36-slide training split and evaluated on the same 6 ID test slides

### Falsification Criterion
Retrained under the paper's protocol, CELLO's average ID HVG PCC-50 does not exceed DeepSpot2Cell's by a clear margin (e.g. the gap is under 0.05 instead of about 0.16), or CELLO does not beat DeepSpot2Cell on most of the 6 ID tissues.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1083 at 0x1CBE0057560>

### Image Kind
table

### Caption
Table 1: HVG results on the 10X-Xenium-52 benchmark. ID tissues are shown on the left and OOD tissues on the right. Higher PCC values are better. The best results within each tissue are highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2609.36429

### Openreview Url
https://openreview.net/forum?id=ZvH7ZrvJgK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.36429

###  Split
train

---

## Paper 802
### Arxiv Id
2609.36472

### Title
DisCoMBO: Steering Expert-in-the-Loop Black Box Optimization via Distributional Conformance

### Authors
['Jonas Seng', 'Bennet Wittelsbach', 'Kristian Kersting']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Sequential model-based optimization (SMBO, e.g. Bayesian optimization) tunes expensive black-box functions such as neural network hyperparameters, material designs or wind-farm layouts by alternating between fitting a surrogate model and choosing the next point to evaluate. Experts often want to inject knowledge (e.g. 'learning rate should be near X') into this loop. IBO-HPC (Seng et al., 2025) used probabilistic circuits (PCs), tractable generative models over (configuration, performance), as surrogates, so priors can be applied by conditional sampling. However, it chooses candidates purely by sampling from p(x | y = y*) and has no notion of epistemic uncertainty, so it has no principled exploration-exploitation trade-off. This paper adds such an uncertainty proxy to PCs.

### Method
The Distributional Conformance score (DisCo) is computed in one bottom-up pass over a PC. Each leaf gives a two-tailed probability 2·min(F(x), 1−F(x)) from its CDF, sum nodes take the weighted average of their children's scores, and product nodes combine their k children with Fisher's method, 1 − F_χ²(−2 Σ ln ρ_i; 2k). The result lies in [0, 1], and 1 − ρ is used as an uncertainty proxy.

DisCoMBO (Algorithm 1) fits a Mixed Sum-Product Network with LearnSPN on the observed data (K-means plus RDC tests, threshold 0.3; the surrogate stays unchanged for L = 5 iterations). At each step it samples N = 1000 candidates from p(x | y = y*) (perturbed by 5%, following IBO-HPC), optionally adds random candidates, and scores them with DisCo. It then sorts them into K bins on [0, 1] skewed by an annealing exponent β_t from a cosine schedule s(t) = (β0+β1)/2 + (β0−β1)/2·cos(πt/c) (β0 = 3, β1 = 0.3, c = 20), where a high β favours low-conformance (exploratory) bins and a low β favours high-conformance (exploitative) bins, and evaluates a candidate from a randomly chosen bin. The initial design size J = K (K = 20 for JAHS and NAS-Bench-201, 10 for HPO-B, 5 for PV and Floris). The no-prior setting used here applies no expert prior. All methods share the same evaluation budget (50/100/250 iterations depending on the task), and each run is repeated over 50 seeds.

### Claim
Without expert priors, on JAHS (CIFAR-10) DisCoMBO reaches a final normalized regret of ≈0.125, versus ≈0.19 for the strongest baselines (DynaBO, HEBO, IBO-HPC, CMA-ES, BO w/ TPE; ≈34% lower), ≈0.20 for BO w/ RF and ≈0.24 for SMAC. The curves are separated by far more than their standard-error bands over 50 seeds.

### Claim Source
Figure 7, page 28 (JAHS (CIFAR-10) panel); relative improvement vs. IBO-HPC in Figure 19, page 35 (≈+35% for DisCoMBO vs. ≈0-5% for the other baselines)

### Metric
Normalized regret (lower is better) vs. benchmark-reported cumulative wall-clock time (×1e7 s). Curves are means over 50 seeds with shaded bands that the paper's checklist says are standard error. All values are read off the plot and are approximate.

### Comparison
DisCoMBO vs. the strongest matched baselines (DynaBO, HEBO, IBO-HPC, CMA-ES, BO w/ TPE) and also BO w/ RF and SMAC, all under the same budget, seeds and benchmark, with no priors

### Falsification Criterion
Re-running DisCoMBO and the strongest baselines (HEBO, IBO-HPC; DynaBO if available) with the released code over many seeds (≥ 20) on JAHS (CIFAR-10) under the paper's budget, DisCoMBO's final mean normalized regret is not clearly lower than the best baseline's (e.g. the relative reduction is under ~10% or the standard-error bands overlap).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1269x1111 at 0x1CBE00575C0>

### Image Kind
figure

### Caption
Figure 7: DisCoMBO achieves top-tier performance without external priors. Without guidance with external priors, DisCoMBO achieves top-tier performance on 8/9 tasks. On Floris, we still significantly improve upon IBO-HPC, however, DisCoMBO cannot fully catch up with top-tier baselines (see App. C.4) for further discussion.

### Arxiv Url
https://arxiv.org/abs/2609.36472

### Openreview Url
https://openreview.net/forum?id=Gy6WP1zaMc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.36472

###  Split
train

---

## Paper 803
### Arxiv Id
2609.36590

### Title
SEED: Self-Speculative Decoding via Implicit Encoder–Decoder

### Authors
['Hankun Lin', 'Patrick Pynadath', 'Ruqi Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Speculative decoding speeds up LLM inference by letting a cheap drafter propose several tokens that the full model verifies in one forward pass. Self-speculative methods draft with the target model itself, so no separate draft model has to be deployed. They face a tradeoff: early-exit methods (e.g. LayerSkip) draft cheaply from shallow intermediate layers, which gives low-quality drafts, while multi-token-prediction methods draft from the final hidden states but need a full forward pass per drafting step.

### Method
SEED treats a decoder-only transformer as an implicit encoder-decoder: for Qwen3-1.7B-Base (28 layers) the first 26 layers are the 'encoder' and the last 2 layers the 'decoder'. To draft, the 2-layer decoder takes the raw token embedding of the latest token (skipping layers 1-26) and attends to the layer-27/28 KV cache that the full model already computed for the verified prefix during the previous verification pass. The full model then verifies the drafts in one forward pass, which also refreshes that deep KV cache. No new parameters are added.

Training is standard SFT plus one auxiliary loss, L = (L_CE + λ L_spec)/(1+λ) with λ = 1. L_spec trains the last 2 layers to predict each token from raw embeddings of tokens within the current block (block size 10, block-causal mask) while attending to the decoder KV cache of all preceding blocks, computed in parallel after one full forward pass. Fine-tuning: 30,000 steps, batch size 1, LR 1e-5 with 100-step warmup and cosine decay, max length 768, seed 1. Inference uses greedy decoding with confidence-based dynamic draft length (τ = 0.7) and top-p tree-based verification; throughput is measured on one NVIDIA A6000, stopping at <|endoftext|>. Baselines AR and LayerSkip (early exit at layer 8, trained with TRL) are fine-tuned from the same base model with the same schedule and budget.

### Claim
On GSM8K with Qwen3-1.7B-Base fine-tuned under the same training budget, SEED decodes at 91.8 tokens/s versus 37.9 for standard AR fine-tuning (2.4x) and 47.0 for LayerSkip (2.0x) on a single A6000 with greedy decoding, while its 0-shot accuracy (57.1%) is not lower than AR (56.3%), unlike LayerSkip (42.2%).

### Claim Source
Table 1 (Qwen3-1.7B-Base block, GSM8K columns), page 7

### Metric
Decoding throughput in tokens/s (higher is better) on one NVIDIA A6000, generation stopped at <|endoftext|>; 0-shot pass@1 accuracy (%) on the GSM8K test split via lm-eval flexible match. Single training run (seed 1); no ± reported.

### Comparison
SEED (2-layer decoder, block size 10, λ = 1, dynamic drafting + tree verification) vs. AR SFT and the trained early-exit baseline LayerSkip, all fine-tuned from Qwen3-1.7B-Base on GSM8K with the same optimizer schedule and 30k steps

### Falsification Criterion
Under the same setup, SEED's throughput is less than 1.5x the AR model's or not clearly higher (e.g. under 1.3x) than a trained LayerSkip model's, or SEED's GSM8K accuracy is more than ~2 points below the AR fine-tuned model's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1038 at 0x1CBE00576B0>

### Image Kind
table

### Caption
Table 1: Performance comparison on Qwen3-1.7B-Base and Qwen3-4B-Base. 0-shot pass@1 accuracy (Acc.) is reported in %, and decoding throughput (Tput) in tokens/s. For CNN/Daily Mail, we report ROUGE-1 (R-1), ROUGE-2 (R-2), and ROUGE-L (R-L). For methods that keep the target model frozen, we report only their throughput. Given the size of its released drafter weights, PARD is evaluated only on Qwen3-4B-Base. The highest throughput and average speedup are shown in bold, and the second highest results are underlined.

### Arxiv Url
https://arxiv.org/abs/2609.36590

### Openreview Url
https://openreview.net/forum?id=NnLRTrv3cO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.36590

###  Split
train

---

## Paper 804
### Arxiv Id
2609.36882

### Title
Less Supervision, Better Generalization: Weakly Supervised Fake Region Localization in Diffusion-Edited Images

### Authors
['Junhee Lee', 'JeonDongHyeon', 'Taeoh Kim', 'beomYoung Kim', 'MyeongAh Cho']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion-based editing tools can change parts of an image in ways that are hard to see, so forensic systems need to localize which regions were generated or edited, not just flag the whole image as fake. Existing localizers are trained with pixel-level edit masks from controlled inpainting pipelines. Those masks are unavailable for many commercial, text-driven editors, and they can also be wrong: latent encoding, decoding and blending leave diffusion traces outside the intended mask, yet mask supervision labels every out-of-mask pixel as real. The paper argues that this pushes models toward source-specific, mask-shaped cues that transfer poorly to unseen generators.

### Method
ReGFLoW is trained on OpenSDID's SD1.5 split using only image-level real/fake labels. A frozen CLIP ViT-L/14 global encoder and a trainable MAE ViT-B/32 side-adapter local encoder (as in OpenSDI/IMDLBenCo, 512x512 input) produce features. The local features are pooled to a 16x16 grid. A reconstruction residual r = |I - D(E(I))| from the frozen Stable Diffusion 1 VAE is encoded by a 3-layer conv prior encoder and injected in two ways: a tanh-gated residual offset added to the local features, and a zero-initialized, tanh-gated logit bias added to the patch score map. The 16x16 patch logits are aggregated per image with a standardized softmax (soft top-k, kappa = 2) and trained with a pairwise fake-vs-real softplus margin loss (margin 0.5), plus image-level cross-entropy and small regularizers (real-image top-10% suppression, edge-aware smoothness, sparsity, patch contrastive). At inference the map is upsampled, calibrated per image from its own mean, std and mean response (fixed parameters, Appendix B.6), and thresholded at 0.5. Training: 10 epochs, batch 8, AdamW lr 5e-5, one GPU, seed 42.

For the matched comparison (Appendix D.1), ReGFLoW-FS keeps the same backbone and reconstruction guidance but replaces the MIL head with a segmentation head trained on pixel masks. Both are trained on OpenSDID-SD1.5 under the P+F protocol (partially edited and fully synthetic fakes in training and evaluation) and evaluated with pixel-level F1 on SD1.5 (in-domain) and on SD2.1, SDXL, SD3 and Flux.1 (unseen generators).

### Claim
With the same ReGFLoW backbone and reconstruction guidance trained on OpenSDID-SD1.5 (P+F), weak image-level MIL supervision gives higher pixel-level F1 than pixel-mask supervision on the three generators most distant from SD1.5: SDXL 30.1 vs. 16.89, SD3 32.2 vs. 15.46, Flux.1 29.4 vs. 3.41. OOD average is 31.3 vs. 25.25, while full supervision wins in-domain (SD1.5 92.22 vs. 35.6) and on SD2.1 (65.26 vs. 33.4).

### Claim Source
Table 8(b) (Appendix D.1), page 20

### Metric
Pixel-level F1 (%) of the calibrated, thresholded localization map, higher is better; single run (seed 42), no error bars reported

### Comparison
ReGFLoW (weak, image-level labels, MIL head) vs. ReGFLoW-FS (same backbone and reconstruction prior, segmentation head trained with pixel masks), both trained on OpenSDID-SD1.5 under P+F

### Falsification Criterion
Retraining both variants on OpenSDID-SD1.5 (P+F), ReGFLoW's pixel F1 does not exceed ReGFLoW-FS's by a clear margin (e.g. at least ~5 points) on SDXL, SD3 and Flux.1, or its OOD average (SD2.1, SDXL, SD3, Flux.1) is not higher than ReGFLoW-FS's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x344 at 0x1CBE0057860>

### Image Kind
table

### Caption
Table 8: Controlled supervision comparisons under P+F. Each pair shares the backbone architecture and non-head components but changes the localization head and supervision. Pixel-level F1 (%); bold marks the better result within each pair.

### Arxiv Url
https://arxiv.org/abs/2609.36882

### Openreview Url
https://openreview.net/forum?id=H5AFWh3aMx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.36882

###  Split
train

---

## Paper 805
### Arxiv Id
2609.36903

### Title
MultiTalk: Scaling Full-Duplex Speech Models to Long, Multi-Party, Bilingual Conversation

### Authors
['Ke Wang', 'Houxing Ren', 'Zimu Lu', 'Yunqiao Yang', 'ZHUOFAN ZONG', 'Mingjie Zhan', 'Hongsheng Li']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Full-duplex speech models such as Moshi listen and speak at the same time, but they are trained and evaluated almost only on short two-person conversations. Real deployments such as meetings, group lessons and social robots are long, involve several speakers, and may be in more than one language. Open multi-party speech corpora add up to only a few hundred hours, and existing speech-to-speech benchmarks are dyadic and short. The paper releases a synthetic training corpus and a benchmark built from real recordings for long, multi-party, English-Chinese full-duplex dialogue, and trains a Moshi model on the corpus.

### Method
Training data comes from an LLM-scripted, TTS-rendered (IndexTTS2) data engine that produces parallel-stream audio with word-level alignments. Moshi-MTB starts from kyutai/moshiko-pytorch-bf16 and keeps Moshi's architecture unchanged. Phase 1 pre-trains on MultiTalkPT (54.4k h of bilingual dyadic dialogue, about 60% English and 40% Chinese) for 5,000 steps at peak LR 3e-5. Phase 2 fine-tunes on MultiTalkFT (3.2k h of multi-party dialogue, with all non-target speakers mixed into the user channel) for 200 steps at LR 2e-6 (temporal transformer) and 4e-6 (depth transformer). Both phases use full-parameter AdamW with a one-cycle schedule, a global batch of 21 h of audio, and a jointly supervised user stream.

MultiTalkBench has 104 samples drawn from the test splits of real close-mic multi-party recordings: AMI, ICSI, CHiME-6, AISHELL-4, AliMeeting, AISHELL-5 and MagicData-RAMC. The model plays one named participant, given a persona prompt, and the other participants come from the real audio. The model's offline output is spliced into the ground-truth transcript and scored by a Gemma-4-31B-it judge in six calls. The judge rates 1-5 ordinal dimensions in three groups (General, Multi-Party IQ, Role-conditional), each normalized to 0-100. Final Score is the equal-weight mean of the three groups. A mechanical Participation score (time-span ratio matching) is reported separately and is not part of the Final Score.

### Claim
On MultiTalkBench (104 samples, Gemma-4-31B judge), Moshi-MTB reaches a Final Score of 13.15. This is higher than its Moshiko-7B initialization (4.66) and than all open baselines: MiniCPM-o-4.5 (11.05), Qwen3-Omni-30B (4.94) and PersonaPlex-7B (2.52). The largest margin over the strongest baseline is on the Role-conditional group (12.16 vs. 7.81), while on Multi-Party IQ it trails MiniCPM-o-4.5 (8.56 vs. 9.00).

### Claim Source
Table 2, page 8

### Metric
MultiTalkBench Final Score (0-100, higher is better): the equal-weight mean of the General, Multi-Party IQ and Role-conditional LLM-judge group scores. No error bars, seeds, repeated runs or confidence intervals are reported (each sample is judged once by six judge calls).

### Comparison
Moshi-MTB (Moshiko-7B trained on MultiTalkPT + MultiTalkFT) vs. Moshiko-7B, PersonaPlex-7B, MiniCPM-o-4.5 and Qwen3-Omni-30B-A3B-Instruct, all evaluated on the same 104 MultiTalkBench samples with the same judge

### Falsification Criterion
Re-scoring the models on MultiTalkBench with the released judge pipeline gives Moshi-MTB a Final Score that is not higher than MiniCPM-o-4.5's. A weaker check: Moshi-MTB does not clearly exceed Moshiko-7B, for example by less than 2x.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x755 at 0x1CBE00579B0>

### Image Kind
table

### Caption
Table 2: Detailed results on MultiTalkBench, broken down by sub-dimension. Bold: best result among models per row. The ∆ column reports relative change of Moshi-MTB over its Moshiko-7B backbone. Italics: human reference (oracle upper bound).

### Arxiv Url
https://arxiv.org/abs/2609.36903

### Openreview Url
https://openreview.net/forum?id=G9Adf8ZYoP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.36903

###  Split
train

---

## Paper 806
### Arxiv Id
2609.37061

### Title
A Comprehensive View of Fairness through Distributional Stability

### Authors
['Gayane Taturyan', 'Charlotte Laclau', 'Stephan Clémençon']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Group-fairness criteria such as demographic parity (DP) and equal opportunity (EO) are measured on one fixed data distribution, but deployed models face populations whose protected-group composition differs from the training data (other regions, times, institutions). A model that satisfies DP at the training group proportion can still have a positive-prediction rate that drifts with the deployment group proportion. The paper recasts fairness as stability of a prediction-rate functional under perturbations of the protected-group marginal. It then asks for a predictor whose rate stays close to a fixed target level t for every deployment composition, which is a stronger requirement than a small fairness gap at the training composition.

### Method
For DP, the functional is Phi(h; pi) = P_pi(h(X)=1), the positive-prediction rate when the share of group G=1 is set to pi while P(X,Y|G) is kept fixed. Shifts are simulated with importance weights. STABLE draws K=30 values pi_k from Pi = U[pi_bar, 1-pi_bar] and trains one importance-weighted L2 logistic regression (C=1, lbfgs) per value. The dictionary is enlarged with 2Kc=20 logistic regressions trained on label-flipped data and with the two constant predictors 0 and 1. Mixture weights alpha on the simplex minimize the linearized risk sum_k alpha_k R(eta_k) subject to the second-order-cone constraint ||A alpha - t 1||_2 <= sqrt(m delta), where A_jk = Phi_hat(eta_k; pi'_j) is evaluated on m=60 stratified perturbation points. The budget is delta = delta0^2 Var_Pi, and the SOCP is solved with cvxpy. The target t is ERM's mean prediction on the training set (DP). The model is unaware: G is not an input at prediction time.

ACS Income experiment (Appendix E.3): models are trained on California (n=80,000 subsampled), pi_bar and the dictionary are chosen on 3 validation states, and evaluation is on 11 held-out test states with White-resident share from 68% to 95%. All methods use the same fixed budget delta0 = 0.01. Baselines are unconstrained ERM, ERM + constraint (fairlearn Exponentiated Gradient), PostProc (entropic post-processing), STABLE_DRO (the same dictionary and perturbations with an SA-DRO-style objective, at its least unfair lambda) and Shifty. The deployment gap is |Phi(h; pi_state) - t|, and the worst value over held-out states is reported, as mean +/- std over 5 seeds.

### Claim
On ACS Income under the DP constraint (train California, 11 held-out states, delta0 = 0.01), STABLE has a worst-state deployment gap of 0.015 ± 0.002, lower than every baseline: ERM 0.032 ± 0.007, STABLE_DRO 0.036 ± 0.007, ERM+DP 0.055 ± 0.007, PostProc 0.069 ± 0.008, Shifty 0.403 ± 0.010. Its accuracy is 0.764 ± 0.006, at least as high as any baseline's.

### Claim Source
Table 4, page 29 (Appendix E.3); qualitatively Figure 3, page 10

### Metric
Worst-state deployment gap max over held-out states of |Phi(h; pi_state) - t| (lower is better); also mean accuracy (higher is better). ± is std over 5 seeds.

### Comparison
STABLE vs. ERM, ERM + constraint (Exponentiated Gradient), PostProc, STABLE_DRO (DRO-objective ablation) and Shifty, all at the same fairness budget and with logistic-regression base learners

### Falsification Criterion
With the same protocol (train on California ACS Income, evaluate on the 11 held-out states, delta0 = 0.01, 5 seeds), STABLE's worst-state DP deployment gap is not below ERM's and STABLE_DRO's by more than their seed std, or STABLE's accuracy falls clearly below ERM+DP's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x322 at 0x1CBE0057A10>

### Image Kind
table

### Caption
Table 4: ACS Income, held-out states, at the fixed budget of Figures 3 and 7 (δ0 = 0.01; STABLE_DRO at its least unfair λ): mean accuracy and mean U(h) over the states, worst-state deployment gap, and absolute slope of π_state ↦ Φ. Mean ± std over 5 seeds.

### Arxiv Url
https://arxiv.org/abs/2609.37061

### Openreview Url
https://openreview.net/forum?id=MKUF4BK3dQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.37061

###  Split
train

---

## Paper 807
### Arxiv Id
2609.37151

### Title
FlowMAS: Learning Multi-Agent Workflow Topology via Information-guided Generative Flow Network

### Authors
['Haitao Wang', 'Chenjing Liang', 'Haipeng Zhang', 'Jiawei Hu', 'SiCheng Wang', 'Songzhu Mei', 'Chenglu Wen', 'Siqi Shen', 'Cheng Wang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM multi-agent systems are often organized as workflows, i.e. directed acyclic graphs of operators (CoT, self-refine, programmer, ensemble, etc.) that pass messages to each other. Designing these topologies by hand is laborious, and automated approaches each have drawbacks: search-based methods such as AFlow and ADAS spend many LLM tokens exploring a large design space, and generation-based methods such as MaAS (MLP controller), G-Designer (VAE) or GTD (graph diffusion) may not model discrete, dependency-heavy graphs well and tend to produce low-diversity topologies. A better way to generate query-specific workflows would raise accuracy and cut the token cost of multi-agent pipelines.

### Method
FlowMAS treats workflow construction as a sequence of graph-edit actions (add operator node, add edge, early stop) and trains a Generative Flow Network with a trajectory-balance objective so that the probability of a finished workflow is proportional to its reward. States are encoded by embedding the task text, the operator pool and the current topology (e.g. with MiniLM). The terminal reward is the task score minus a token-cost penalty, max(0, s - lambda_cost * c), in [0, 1].

Two intermediate per-transition rewards are added to the flow: (1) a curiosity reward (random-network-distillation style prediction error) that favors structurally novel partial topologies, weighted by alpha = 0.2; (2) an information-guided reward, weighted by beta = 0.8, computed whenever a fan-in/fan-out appears, which combines a PID-inspired synergy score (cosine similarities between embeddings of upstream messages and the ground-truth answer) and an effective-channel score (spectral entropy of the Gram matrix of upstream output embeddings). Each benchmark is split 1:4 into train/validation and test following AFlow (HumanEval: 33 train, 131 test). FlowMAS is trained on the train split and evaluated on the test split with temperature 0.2, over 5 independent trials.

### Claim
With Llama-3.1-8B-Instruct as the backbone, FlowMAS reaches 69.6 ± 1.5 pass@1 on the HumanEval test split (131 problems), above the best automated-workflow baselines AFlow (65.1 ± 1.4) and MaAS (62.7 ± 0.9) and the best non-automated baseline LLM-Majority (56.6 ± 0.0).

### Claim Source
Table 1, page 7

### Metric
HumanEval pass@1 (%), higher is better; mean ± std over 5 independent trials

### Comparison
FlowMAS vs. AFlow, MaAS, SELFORG, ADAS, AgentNet and 10 single-agent / hand-crafted multi-agent baselines, all with Llama-3.1-8B-Instruct at temperature 0.2 on the same split

### Falsification Criterion
Under the same backbone and split, FlowMAS's mean pass@1 over 5 runs is not clearly above AFlow's (e.g. the gap shrinks below ~1.5 points, one std), or AFlow/MaAS match or exceed it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x705 at 0x1CBE0057B00>

### Image Kind
table

### Caption
Table 1: Main results on Llama-3.1-8B-Instruct. We bold the best results and underline the second-best results. Each experiment is run five times to record the mean and standard deviation.

### Arxiv Url
https://arxiv.org/abs/2609.37151

### Openreview Url
https://openreview.net/forum?id=Q5E25NvUNs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.37151

###  Split
train

---

## Paper 808
### Arxiv Id
2609.37243

### Title
Codebook-Guided Cross-Modal Knowledge Distillation for Structurally Heterogeneous Features

### Authors
['Dae Ung Jo', 'Jongin Lim', 'YoungJoon Yoo', 'Daeho Um']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Cross-modal knowledge distillation trains a student on one modality (for example audio) with help from a teacher trained on another (for example video), which matters when the richer modality is available only at training time. Feature-level distillation methods usually assume the teacher and student features can be matched unit by unit (pixel to pixel, token to token), but a 2D spatial video feature map and a 1D temporal audio sequence have no such correspondence, so these methods fall back to pooled features or prediction-level transfer.

### Method
The method replaces direct feature matching with a vector-quantized teacher codebook. Stage 1 freezes the teacher, projects its intermediate features into a code space, quantizes them with a learnable codebook (512 codes of dim 128 on RAVDESS) and trains a codebook-branch head with task, codebook and commitment losses, jointly with the student and a term matching the codebook-branch prediction q(t) to the student prediction. Stage 2 scores each code by leave-one-code-out: how much removing it raises the teacher task loss (task relevance) plus how much it raises the teacher-student prediction gap (student compatibility), and keeps the top 50% of codes.

Stage 3 re-initializes the student and trains it with its task loss plus lambda=0.01 times (a student-side codebook branch that quantizes student features onto the fixed selected teacher codes, with task and commitment losses, and an L2 match between the student prediction and q(t)). On RAVDESS (speech subset, 8 emotions, 60/20/20 split) audio uses frozen Wav2Vec2-Base features (768 x 179) and video uses frozen ResNet-18 layer-3 features averaged over 10 frames (256 x 14 x 14), each followed by a small conv classifier trained 100 epochs with AdamW, lr 1e-3, batch 64.

### Claim
On RAVDESS with the data split and teacher checkpoint fixed, the codebook-guided student beats the strongest baseline (MGDFR) over 10 runs in both directions: audio-to-video 0.9420 ± 0.0071 vs. 0.9271 ± 0.0080 accuracy (paired t-test p = 0.001) and video-to-audio 0.7556 ± 0.0120 vs. 0.7351 ± 0.0144 (p = 0.007).

### Claim Source
Table 13 (Appendix B.2), page 20; the 5-run, varying-split version is Table 1 (page 6) / Table 8 (page 17)

### Metric
student test accuracy (higher is better) at the best-validation checkpoint, mean ± std over 10 runs with fixed split and teacher; two-sided paired t-test

### Comparison
proposed method vs. MGDFR (best of 10 KD/CMKD baselines in Table 1) under the same split, teacher, features and student architecture

### Falsification Criterion
With a fixed split and teacher, over 10 runs the method's mean accuracy on RAVDESS A->V or V->A is not higher than MGDFR's, or the paired difference is not significant at p < 0.05.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x550 at 0x1CBE0057CB0>

### Image Kind
table

### Caption
Table 13: Controlled significance tests against the runner-up methods for the classification results. The data split and the teacher checkpoint are fixed, and results are reported as mean ± standard deviation over ten runs. p-values are computed using a two-sided paired t-test. The runner-up is STXD for MM-IMDB T→I and MGDFR for all other settings.

### Arxiv Url
https://arxiv.org/abs/2609.37243

### Openreview Url
https://openreview.net/forum?id=7C9JPmZMKT

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.37243

###  Split
train

---

## Paper 809
### Arxiv Id
2609.37297

### Title
Why Cross-Skeleton Retargeting Is Non-Identifiable: Structural Limits of Generative Motion Models

### Authors
['Zhiyuan Li', 'Wenyan Yang', 'Pekka Marttinen', 'Joni Pajarinen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Cross-skeleton retargeting asks a model to take a motion clip on one body (a human, a coyote) and produce a motion on a different body that keeps both the action and the particular way the source clip performs it. Progress is usually measured by an action-level retrieval AUC: is the generated motion recognizable as the requested action on the target body? That test cannot tell a model that transfers the source clip apart from one that ignores the source and outputs a typical motion for the action. The paper argues that in sparse multi-body motion libraries the source-conditioned map is non-identifiable under standard objectives. Matching each body's latent marginals leaves a free relative 'gauge' between bodies (Theorem 1). Squared-error regression onto random same-action targets converges to the cell mean (Proposition 1.1). The paper proposes Source-Instance Fidelity (SIF) to detect this.

### Method
SIF is computed per (source skeleton, target skeleton, action) group with at least three source clips. For every pair of source clips i, j and their outputs, both sides are cropped to their common duration and Procrustes-aligned (removing translation, rotation and isotropic scale), and per-frame discrepancies d_src(i,j) and d_out(i,j) are computed. SIF is the Pearson correlation between {d_src} and {d_out} within a group, macro-averaged over groups. A model that ignores the source scores near 0, and a correct map scores near 1. The paper also reports output variation (median ratio of output spread to source spread), action AUC, and a realism score (share of outputs whose nearest real G1 pose is within the 95th percentile of held-out real motion).

In the human-to-G1 study, BONES-SEED provides human motion-capture clips with retargeted counterparts on the Unitree G1 humanoid. The authors select 90 action groups with 3-4 clips each (355 clips). One small transformer (4 layers, width 256) is trained three ways with the same data, number of steps and optimizer. (1) The unpaired objective is two VAEs, one per body, coupled through a shared Gaussian latent and each trained only on its own motions (Theorem 1 class). (2) The averaging objective regresses each human clip with squared error onto a robot clip from the same group, drawn at random at every step (Proposition 1.1 class). (3) The true-pair model is the same regressor trained on the true counterparts. Two reference rows need no training: the true counterpart itself and a random same-action G1 clip.

### Claim
On human-to-G1 retargeting (BONES-SEED, 90 action groups, 355 clips, identical test items), the same transformer trained on true pairs reaches SIF +0.900 with output variation 0.52, while the unpaired shared-latent objective reaches only +0.203 / 0.001 and the random same-action squared-error objective +0.379 / 0.05. Both degraded objectives collapse output variation to at most a tenth of the true-pair model's.

### Claim Source
Table 2, page 10 (extended with length-controlled SIF in Table 27, page 30; six-robot replication in Tables 28, 29 and 32, pages 32-33)

### Metric
SIF (Pearson correlation of source-pair vs. output-pair distances, raw scoring, higher is better) and output variation (median ratio of output spread to source spread; collapse = near 0). No error bars or seed counts are reported for Table 2.

### Comparison
Same 4-layer transformer, same data, steps and optimizer: trained on true human-G1 pairs vs. the unpaired VAE objective (Theorem 1 class) vs. random same-action pairing with squared error (Proposition 1.1 class). Reference rows: the true counterpart (+0.960) and a random same-action clip (-0.008).

### Falsification Criterion
Under matched training, the random-pairing squared-error model or the unpaired shared-latent model reaches SIF within about 0.2 of the true-pair model, or keeps output variation above about half of the true-pair model's, or the true-pair model fails to reach SIF of about 0.6 or more.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x322 at 0x1CBE0057DD0>

### Image Kind
table

### Caption
Table 2: Human-to-G1 evaluation on identical test items (90 action groups, 355 clips). SIF uses raw scoring; variation is the median ratio of output spread to source spread; realistic is the share of outputs whose nearest real G1 pose lies within the 95th percentile of held-out real motion.

### Arxiv Url
https://arxiv.org/abs/2609.37297

### Openreview Url
https://openreview.net/forum?id=4KPh2cXttv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.37297

###  Split
train

---

## Paper 810
### Arxiv Id
2609.37331

### Title
OFBD: Object-Focused Background Debiasing for Long-Tailed Learning

### Authors
['Shenghan Chen', 'Yiming Liu', 'Zhipeng Deng', 'Haolin Wang', 'Jiale Zhou', 'Zhijian Wu', 'Lu Xiankai', 'yafei ou', 'Yefeng Zheng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Real-world image datasets are long-tailed: a few head classes have many examples and most tail classes have very few, so classifiers trained on them do poorly on tail classes. Existing fixes re-balance sampling or losses, change the architecture, or add augmentation, which mostly make up for the small number of samples. This paper argues that tail classes also suffer from background bias: with few, low-diversity images, tail-class backgrounds are correlated with the label, so the network learns background shortcuts instead of object features.

### Method
OFBD is a plug-in added on top of an existing long-tailed method. FG-CutMix is a CutMix variant that keeps a selected 'foreground' region of the image and pastes in background from another image. N random region proposals are generated. A small RL region selector, operating on the encoder feature map, samples K=6 of them without replacement. It is trained with a GRPO-style clipped objective (advantages normalized within the K-candidate pool), a KL penalty (beta=0.02) to a frozen previous-epoch reference selector, and an auxiliary CE term (alpha=1.0) aligning selector confidence with the reward. The reward is 1 if the classifier gives the mixed image a higher probability for the foreground-source class than for the background-source class, and 0 otherwise. Mixed labels are corrected as in CutMix, and FG-CutMix is applied with probability 0.5. The K mixed samples are aggregated into a single feature f^a with mixed label y~.

BFR (Background-guided Feature Rectification) is parameter-free and is applied to the final conv feature map of the original sample. It first computes SimAM-style neuron scores S_du = sigmoid((F_du - mu_d)^2 / (4(sigma_d^2+eps))), with mu_d and sigma_d^2 taken over spatial locations. Effective channels at location u are those with S_du >= S̄_u, the mean score over channels at u (Eq. 6). The mean of S_du over these channels gives a foreground contribution T_u. The background score is B_u = sigmoid((mean T - T_u)/(std T + eps)). The pooled feature becomes f' = (1/HW) sum_u (1 - lambda B_u) F_u with lambda=0.5, and f' is fed to the classifier and, when present, the projection head. The loss is L = 0.5[l_LT(h(f^a), y~) + l_LT(h(f'), y)] + 0.8 x L_RL, where l_LT is the base method's long-tailed loss. For CIFAR the setup is ResNet-32, 200 epochs, batch 256, SGD (momentum 0.9, wd 5e-4), LR warmed up to 0.15 over 20 epochs and decayed 0.1x at epochs 160 and 180. Contrastive baselines keep their original contrastive objectives unchanged.

### Claim
On CIFAR-100-LT with imbalance ratio 100 (ResNet-32), adding OFBD to the strongest baseline, MKP, raises overall Top-1 accuracy from 53.21% to 54.42% (+1.21) and Few-class accuracy from 34.91% to 37.29% (+2.38), with Many-class accuracy 67.28% vs 67.57%.

### Claim Source
Table 1, page 7

### Metric
Top-1 accuracy (%) on the balanced test set, higher is better. Table 1 reports single numbers with no error bars, and baselines are single reproduced runs with fixed seeds. The only spread in the paper is Appendix Table 17, where the K=6 OFBD entry is 53.96 ± 0.19. The paper does not say what ± denotes or which base method and setting it uses (likely BCL+OFBD on CIFAR-100-LT r=100). No spread is reported for MKP or MKP+OFBD.

### Comparison
MKP (CVPR'26) vs. MKP + OFBD (FG-CutMix + BFR), with the same ResNet-32 backbone, schedule and data. The authors reproduced the baselines with official code and fixed seeds. For reference, OFBD on BCL: 51.84 -> 54.19 (+2.35); on GBG: 51.92 -> 54.23 (+2.31).

### Falsification Criterion
Over several seeds, MKP+OFBD's mean overall accuracy on CIFAR-100-LT (r=100) beats MKP's by less than ~0.5 points, or by less than the seed std of either run.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x466 at 0x1CBE0057EF0>

### Image Kind
table

### Caption
Table 1: Comparisons on CIFAR-LT [4] datasets with varying imbalance ratios (r). Results are reported across all classes as well as different groups based on training sample sizes ("Many", "Med", and "Few"). For each method, the first row reports the original baseline accuracy, and the second row shows the performance after applying OFBD.

### Arxiv Url
https://arxiv.org/abs/2609.37331

### Openreview Url
https://openreview.net/forum?id=OuD9gP9e2o

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.37331

###  Split
train

---
