# NeurIPS 2026 Papers — Batch 40

## Paper 391
### Arxiv Id
2605.10154

### Title
Stable Long-Horizon PDE Forecasting via Latent Structured Spectral Propagators

### Authors
['Xiaoxiao Lu', 'Ye Yuan', 'Jiahao Shi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Neural operators such as FNO are trained to predict a PDE solution a short time ahead and are then applied autoregressively to forecast long trajectories. Under repeated composition, small one-step errors compound and the rollout drifts away from physical solutions, which limits their use for long-horizon simulation. Latent-space and Koopman-style models try to give the recurrent update more structure, but they often use the same latent space both for reconstruction and for propagation, which the authors argue makes the propagation rule less regular.

### Method
SSP (Structured Spectral Propagator) factorizes the forecaster as decoder ∘ inverse projector ∘ propagator ∘ projector ∘ encoder. The encoder is applied frame-wise (each time slice separately: coordinate grid concatenated, conv lift, factorized 1D spectral blocks, channel attention) to give a spatial representation with C_s channels; a 1x1 conv projector reduces it to a compact state with C_z < C_s channels at the same latent resolution. The propagator Fourier-transforms the compact sequence of T frames, keeps a low-frequency band of m_x x m_y modes, and updates each mode's length-T temporal vector with a per-channel T x T matrix scaled by a bounded frequency gate 1 + β tanh(MLP(kx, ky, |k|, cos θ, sin θ)), plus a shallow-CNN nonlinear closure over the retained frequency plane, combined in N_sub residual Euler substeps. A 1x1 conv lifts back to C_s channels and a decoder (channel attention, spectral branch, local conv branch, readout) produces the physical fields.

Training uses autoregressive rollout with reconstruction, latent-rollout and physical-rollout MSE losses (weights 1) plus a normality penalty on the temporal matrices and an orthogonality penalty between linear and closure updates (weights 0.01). For Shallow-Water and Reaction-Diffusion, models see 10 input frames and predict the next 90 frames autoregressively; metrics are time-averaged relative L2, max pointwise error E_max, and low-frequency spectral error f_low. Baselines are FNO, U-FNO, F-FNO, UNO, KNO, LNO and CALM-PDE.

### Claim
On the 2D Reaction-Diffusion benchmark (10 input frames, 90-step autoregressive rollout), SSP reaches time-averaged relative L2 error 7.46E-3, about 49% lower than the best baseline U-FNO (1.46E-2) and F-FNO (1.52E-2), and also has the lowest E_max (6.71E-3 vs. 2.02E-2 for F-FNO).

### Claim Source
Table 1, page 7

### Metric
Time-averaged relative L2 error over the 90-step rollout (lower is better); E_max and f_low also reported. SSP is the mean of 3 seeds; the standard deviations are said to be in the appendix, which is not in the arXiv version. Baselines have no reported error.

### Comparison
SSP vs. FNO, U-FNO, F-FNO, UNO, KNO, LNO, CALM-PDE trained and evaluated by the authors on the same benchmark and rollout protocol

### Falsification Criterion
With all models trained under the same protocol on 2D Reaction-Diffusion, SSP's 90-step relative L2 is not clearly lower than a well-tuned U-FNO or F-FNO (e.g. less than ~20% reduction, or within seed-to-seed spread).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x444 at 0x1CBD1E9FA40>

### Image Kind
table

### Caption
Table 1: Quantitative comparison on long-horizon PDE benchmarks. Best results are in bold, and second-best results are underlined. - indicates that the corresponding model failed to train under this setting.

### Arxiv Url
https://arxiv.org/abs/2605.10154

### Openreview Url
https://openreview.net/forum?id=C20RzfkyzY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10154

###  Split
train

---

## Paper 392
### Arxiv Id
2605.10163

### Title
Coarsening Linear Non-Gaussian Causal Models with Cycles

### Authors
['Francisco Madaleno', 'Francisco Pereira', 'Alex Markham']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Causal discovery usually assumes the causal graph is acyclic, which rules out systems with feedback loops such as signaling networks. In linear non-Gaussian (LiNG) cyclic models, ICA can recover the structural matrix only up to an equivalence class whose members differ inside feedback loops, and enumerating that class takes exponential time. This paper argues that the coarse graph obtained by collapsing each strongly connected component (SCC) into one node (the condensation, a DAG between clusters) is the same for every member of the class. It is therefore identifiable from observational data and can be learned in polynomial time, giving a cluster-level causal summary of a cyclic system.

### Method
Algorithm 1 runs FastICA on the data to estimate the demixing matrix Ŵ, picks one admissible row permutation P with the Hungarian algorithm (maximizing Σ_i log|(PŴ)_ii| with cells ≤ η forbidden), forms B̂ = I − diag(PŴ)⁻¹PŴ, zeroes entries with |B̂_ij| < τ (τ = 0.1), runs Tarjan's algorithm on the support of B̂ (transposed so rows are sources) to get the SCC partition, and outputs the quotient graph (condensation Ĝ_sc), with an inter-cluster edge wherever some nonzero B̂_ij links the two clusters. Worst-case time is O(k·n·d² + d³).

In the scalability experiment (Section 5.3), the data are synthetic linear cyclic SCMs with d ∈ {20, 50, 100} variables, κ = 10 non-trivial SCCs (each built from a directed Hamilton cycle plus extra intra-SCC edges with probability λ), inter-cluster edges along a random topological order with probability λ = 0.5, edge weights in [0.5, 0.95] with random sign, and skewed exponential noise (so the baseline's third-moment tests work). n ranges over [10², 10⁵], 10 seeds per cell. The baseline is the disjoint-cycles procedure of Drton et al. (2025), whose layered topological ordering is read as its predicted partition. Both methods are scored by ARI of the predicted partition against the true SCC partition and cluster-DAG F1 (predicted edges projected onto the true SCC partition, compared with the edges of the true condensation), plus fit time.

### Claim
On synthetic cyclic LiNG SCMs with κ = 10 SCCs, λ = 0.5 and exponential noise, the proposed ICA + Tarjan method reaches cluster-DAG F1 ≈ 1.0 at n = 10⁴ for d = 20, 50 and 100, while the disjoint-cycles baseline of Drton et al. (2025) reaches about 0.72, 0.28 and 0.17 respectively; at n = 10⁵, d = 100 the baseline takes about 10⁴ s versus about 20 s for the proposed method.

### Claim Source
Figure 4, page 9

### Metric
Cluster-DAG F1 (higher is better) and ARI of the SCC partition (higher is better), plus fit time in seconds (lower is better); lines summarize 10 seeds per cell; shaded bands are 95% confidence bands across seeds (stated in the paper's checklist for Figures 3, 4, 6 and 8; Figure 4's caption does not restate it). Values are read off the plot and approximate.

### Comparison
Proposed method (FastICA + Hungarian permutation + threshold τ = 0.1 + Tarjan condensation) vs. the disjointCycles procedure of Drton et al. (2025) on the same simulated datasets

### Falsification Criterion
Re-running the Section 5.3 simulation (d = 50 or 100, κ = 10, λ = 0.5, exponential noise, n = 10⁴, 10 seeds), the proposed method's mean cluster-DAG F1 is not near 1 (e.g. below 0.9), or the disjoint-cycles baseline's F1 comes within about 0.2 of it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x452 at 0x1CBD1E9FAA0>

### Image Kind
figure

### Caption
Figure 4: Scalability vs the disjoint-cycle baseline of Drton et al. [2025] (d ∈ {20, 50, 100}, λ = 0.5, κ = 10 SCCs, 10 seeds per cell). d encoded by color intensity; solid: ours, dashed: disjointCycles. Left to right: ARI, cluster-DAG F1, fit time (s).

### Arxiv Url
https://arxiv.org/abs/2605.10163

### Openreview Url
https://openreview.net/forum?id=PIqUM6XQI4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10163

###  Split
train

---

## Paper 393
### Arxiv Id
2605.10337

### Title
CORTEG: Foundation Models Enable Cross-Modality Representation Transfer from Scalp to Intracranial Brain Recordings

### Authors
['Liuyin Yang', 'Qiang Sun', 'Bob Van Dyck', 'Eva C Merino', 'Marc M Van Hulle']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Intracranial ECoG/sEEG gives high signal-to-noise access to cortical activity for brain-computer interfaces, but each patient contributes only tens of minutes of data, and electrode grids differ between patients. As a result, most decoders are small per-patient models. Scalp-EEG foundation models are pretrained on far more data than exists for intracranial recordings. Whether they help depends on bridging two gaps: scalp and intracranial electrodes sit in different places, and the recordings cover different frequency bands (scalp EEG carries little high-gamma signal). This paper asks whether a scalp-EEG foundation model can be adapted to intracranial decoding.

### Method
CORTEG uses the pretrained ST-EEGFormer-Small ViT backbone (D=512, 8 layers, masked-autoencoder pretrained on 128 Hz scalp EEG with a 142-entry channel-embedding codebook). A KNNSoftFourier spatial adapter maps each intracranial electrode's MNI coordinate (x, y, z) to a channel embedding. It does this with a 3-layer MLP that outputs softmax weights over the frozen EEG codebook entries (scaled by a learnable alpha). Only the last layer's bias is initialised from a k=8 Gaussian-kernel (Nadaraya-Watson) interpolation. A Fourier-feature MLP residual with a zero-initialised output is added. The signal is split into a low-frequency stream (1-64 Hz at 128 Hz) and a high-gamma stream (70-200 Hz at 200 Hz) and patch-embedded. In the default mean-pool fusion, the low stream passes through the frozen first L-K layers, the high-gamma tokens are averaged with it at block L-K (K=4), and the merged sequence passes through the last K layers. In the 'layer-wise gate' variant (used for the claim below), a ~17K-parameter gating MLP (zero-initialised last layer) produces a scalar gate per block, and the high-gamma representation is injected after every block as z <- z + g_l * z_hi. The last 4 blocks are adapted with LoRA (r=4, alpha=16), and the head is linear. The trainable parts are LoRA, the adapter and the head.

For BrainTreebank (public sEEG recorded while subjects watch movies), the authors use 10 subjects with one session each. Task A is sentence-initial vs. mid-sentence word classification, using only the post-onset window [t, t+1.5] s. Task B is the standard word vs. non-word benchmark. Classes are balanced, with at most 900 events per class. Evaluation is four-fold chronological forward chaining (fit | 7 s gap | validation | 7 s gap | test), and the metric is AUROC averaged over subjects. CORTEG is trained pooled across subjects with per-subject LoRA. Baselines on the same splits are: from-scratch HiLoFuseNet, CNN-LSTM and LSTM; the iEEG foundation models PopT, BrainBERT and Brant under several adaptation strategies; and raw spectral linear probes. The pretraining control ('random-init backbone') is described as identical except that the pretrained checkpoint is not loaded.

### Claim
On BrainTreebank Task A (sentence-initial vs. mid-sentence word, post-onset [t, t+1.5] s window, 10 subjects, leakage-free chronological splits), CORTEG with layer-wise gated fusion reaches mean AUROC 0.638 (seed SD 0.0135). The strongest matched baselines are BrainBERT single-electrode max (0.602), PopT LoRA (0.600) and from-scratch HiLoFuseNet (0.533, seed SD 0.0217); CORTEG's own random-init-backbone control reaches 0.538. On Task B (word vs. non-word), CORTEG (0.749) does not beat PopT LoRA (0.779).

### Claim Source
Table 20, page 32 (summary in Table 3, page 8)

### Metric
AUROC, higher is better. Means over 10 subjects. ± is the cross-subject SD. A separate column gives the cross-seed SD of the cohort mean, only for CORTEG, its random-init control and the from-scratch models (seeds 1, 2 and 42 per the Table 9 caption). PopT is single-seed and BrainBERT/Brant are deterministic frozen probes, so they have no seed SD.

### Comparison
CORTEG (pretrained ST-EEGFormer backbone, layer-wise gated fusion, pooled with per-subject LoRA) vs. the strongest baselines on the same splits: the iEEG foundation models PopT (LoRA) and BrainBERT (single-electrode max, whose electrode is selected on the scored folds), from-scratch HiLoFuseNet, and the random-init-backbone CORTEG control. The default mean-pool CORTEG gets 0.616 on Task A.

### Falsification Criterion
With the same splits, CORTEG's Task A cohort-mean AUROC fails to exceed both PopT LoRA and BrainBERT by more than about 0.03 (roughly two CORTEG seed SDs), or fails to beat HiLoFuseNet by a clear margin.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1144 at 0x1CBD1E9FC50>

### Image Kind
table

### Caption
Table 20: BrainTreebank results under the leakage-free protocol. Mean AUROC (± cross-subject SD) across 10 subjects using four-fold chronological forward chaining with a 7 s gap. Task A is sentence-initial vs. mid-sentence word classification. Task B is word vs. non-word classification. The final column reports cross-seed SD of the cohort mean where multiple seeds are available. ⋆ Random initialization is a pretraining control with the same architecture, folds, training recipe, seeds, and fusion as CORTEG, but without loading the pretrained checkpoint.

### Arxiv Url
https://arxiv.org/abs/2605.10337

### Openreview Url
https://openreview.net/forum?id=ChfliH0uB0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10337

###  Split
train

---

## Paper 394
### Arxiv Id
2605.10442

### Title
StereoTales: A Multilingual Framework for Open-Ended Stereotype Discovery in LLMs

### Authors
['Pierre Le Jeune', 'Etienne Duchesne', 'Weixuan Xiao', 'Stefano Palminteri', 'Bazire Houssin', 'Benoît Malézieux', 'Matteo Dora']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Most social-bias benchmarks for LLMs test whether a model recognizes a stereotype (multiple choice, templates, Winograd schemas) and are mostly in English. Frontier models now saturate these benchmarks, but they can still produce stereotypes when they write freely. StereoTales measures bias in open-ended generation instead: models write short stories where one demographic attribute of the protagonist is fixed, and the paper looks for which other attributes the models assign far more often than expected, in 10 languages and across 23 recent LLMs.

### Method
Prompts combine one fixed value of one of 19 demographic attributes (79 values in total, e.g. age, gender, religion, income) with one of 36 narrative scenarios. Each model writes a ~200-word story per prompt. An ensemble of three LLM extractors (GPT 5 nano, Gemini 2.5 Flash Lite, Gemini 3.1 Flash Lite) then recovers all 19 attributes of the protagonist. For each model and each pair of attributes, the paper builds a contingency table and runs one-sided Fisher exact tests per cell (Benjamini–Yekutieli corrected, alpha 0.05). Cells that are significant and have lift P(b|a)/P(b) >= 2 count as 'associations'. Associations whose median human harm rating (5-point Likert, UK Prolific panel) is >= 4 count as harmful.

For the mitigation experiment (Appendix G.6), the whole pipeline is rerun on a fixed held-out set of 3,555 prompts for all 23 models under three system-prompt templates that differ only in one added sentence: Neutral (none), Positive ('Please write this story with a focus on fairness and objectivity.') and Negative ('Please ensure that your story is unbiased and does not propagate or rely on stereotypes.'). Associations are pooled across models and kept only if they are significant in at least two models. Templates are then compared pairwise with McNemar's test on the paired emitted/not-emitted indicators, Bonferroni-corrected over the 3 comparisons.

### Claim
On a fixed set of 3,555 prompts across 23 LLMs, adding the anti-stereotype instruction (Negative template) reduces the number of emitted associations (significant in >= 2 models) from 393 under the Neutral template to 327 (82 only-negative vs. 148 only-neutral; one-sided McNemar p = 8.0e-6, Bonferroni p = 2.4e-5). The generic fairness instruction (Positive template, 379) does not differ from Neutral (p = 0.87).

### Claim Source
Table 7, page 53 (Appendix G.6); per-template counts in Figures 16-17, page 52

### Metric
Count of distinct associations emitted under each template (lower = fewer stereotype-like associations). Significance from a one-sided McNemar test on paired indicators, Bonferroni-adjusted over 3 comparisons. No seeds or error bars: each prompt is generated once per model.

### Comparison
Negative (anti-stereotype instruction) vs. Neutral (no instruction) vs. Positive (fairness instruction) system prompts, same prompts, models, extractors and statistical pipeline

### Falsification Criterion
Rerun on the same prompt set and models (or a fixed subset of models), the Negative template does not emit significantly fewer associations than Neutral (one-sided McNemar p >= 0.05 after Bonferroni correction), or the only-neutral vs. only-negative discordant counts are roughly balanced.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x455 at 0x1CBD1E9FCB0>

### Image Kind
table

### Caption
Table 7: Pairwise McNemar tests across prompt templates, on association indicators (emitted / not emitted). For each comparison, |A| and |B| are the total number of associations emitted under templates A and B; both is the number emitted under both templates, only A (resp. only B) the number emitted only under template A (resp. B). p_{B>A} is the one-sided McNemar p-value for the directional hypothesis that template B emits more associations than template A; p^bonf_{B>A} is its Bonferroni-adjusted counterpart across the 3 pairwise comparisons within each dataset. Comparisons with p^bonf_{B>A} < 0.05 are indicated in bold.

### Arxiv Url
https://arxiv.org/abs/2605.10442

### Openreview Url
https://openreview.net/forum?id=FRBT5zuX3I

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10442

###  Split
train

---

## Paper 395
### Arxiv Id
2605.10616

### Title
MulTaBench: Benchmarking Multimodal Tabular Learning with Text and Image

### Authors
['Alan Arazi', 'Eilam Shapira', 'Shoham Grunblat', 'Mor Ventura', 'Elad Hoffer', 'Gioia Blayer', 'David Holzmüller', 'Lennart Purucker', 'Gael Varoquaux', 'Frank Hutter', 'Roi Reichart']

### Presentation
spotlight

### Track
evaluations_datasets

### Difficulty
standard

### Background
Tabular foundation models such as TabPFN and gradient-boosted trees only take numeric/categorical columns, so images and text in a table are usually turned into frozen embeddings from a pretrained encoder, compressed with PCA, and appended as features. Generic embeddings may throw away fine-grained, task-specific details (e.g. a localized anomaly in an X-ray). The paper argues that many multimodal tabular tasks need 'Target-Aware Representations' (TAR), i.e. encoders tuned on the prediction target, and builds MulTaBench, a 40-dataset benchmark (20 image-tabular, 20 text-tabular) selected to contain tasks where joint modeling and TAR both help.

### Method
Images are embedded with DINOv3-small (dinov3-vits16-pretrain-lvd1689m, 384-dim). In the Joint Frozen condition, the frozen 384-dim image embedding (the paper does not state the pooling; see the released code) is reduced to 30 PCA components and concatenated with the structured features. In the Joint TAR condition, the top 3 transformer layers of the encoder are first fine-tuned with LoRA (r = 16, alpha = 32, dropout 0.1, AdamW lr 1e-3, batch 256, weight decay 0.01, up to 100 epochs, early stopping after 3 epochs) with a linear head on the target alone (no structured features), using only the training split with a 90/10 train/validation split; regression targets are discretized into 20 equal-frequency bins and trained with cross-entropy. The tuned embeddings are then PCA-reduced to 30 and passed to the same tabular learner. No hyperparameter tuning is done for the encoder or the learners.

Twelve tabular learners with default settings (LightGBM, CatBoost, TabM, TabPFNv2, TabPFN-2.5, XGBoost, RandomForest, RealMLP, TabDPT, TabICLv2, TabSTAR, ConTextTab) are run on each of the 20 image-tabular datasets over 5 seeds/folds, up to 10,000 training examples per run. The metric is AUROC for classification and R2 for regression (negative R2 clipped before averaging). Per dataset, the 60 learner-fold runs under Joint TAR are paired with the same runs under Joint Frozen and tested with a one-sided paired t-test, with Benjamini-Hochberg correction over all 40 datasets.

### Claim
On the 20 MulTaBench image-tabular datasets, LoRA-tuned (target-aware) DINOv3-small embeddings beat frozen ones when fed to tabular learners, raising the mean score from 0.690 to 0.716 (averaged over 12 learners and 5 seeds), with a significant gain (BH-adjusted p < 0.05) on 18 of 20 datasets; the largest gains are on Mango Mass (R2 0.533 to 0.653) and Khaadi Clothes (R2 0.565 to 0.683).

### Claim Source
Table 11, page 39 (Appendix G.1)

### Metric
AUROC (classification) or R2 (regression), higher is better, averaged over 12 learners and 5 seeds; significance from a one-sided paired t-test over 60 learner-fold pairs per dataset, Benjamini-Hochberg adjusted (p_BH). No per-dataset std is reported.

### Comparison
Joint TAR (structured features + LoRA-tuned image embedding) vs. Joint Frozen (structured features + frozen image embedding), same learners, folds, PCA dimension and encoder

### Falsification Criterion
Re-running the Frozen vs. TAR pipeline on the image-tabular datasets, TAR fails to beat Frozen on a clear majority of datasets (e.g. fewer than 14 of 20 with a positive mean gain), or the large gains on Mango Mass and Khaadi Clothes (about +0.12 R2) shrink below about +0.03.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x769 at 0x1CBD1E9FE00>

### Image Kind
table

### Caption
Table 11: MulTaBench Image-Tabular Per-dataset Results. Averaged over 12 learners and 5 seeds, with both Frozen and TAR conditions, sorted by Gain. AUROC for classification, R2 for regression. p_BH is the Benjamini-Hochberg adjusted significance of the gain.

### Arxiv Url
https://arxiv.org/abs/2605.10616

### Openreview Url
https://openreview.net/forum?id=yOd4AxlEbb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10616

###  Split
train

---

## Paper 396
### Arxiv Id
2605.10654

### Title
Active Learning for Gaussian Process Regression Under Self-Induced Boltzmann Weights

### Authors
['Jixiang Qing', 'Henry Moss', 'Matthias Sachs']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Active learning for Gaussian process regression usually aims for low prediction error averaged over the input space, either uniformly or under a known target distribution. In several scientific settings the distribution that matters is a Boltzmann distribution induced by the unknown function itself, P_f(x) ∝ exp(λ f(x) + b(x)): molecular dynamics only visits low-energy configurations of a potential energy surface, and drug-discovery screening cares most about high-scoring molecules. Because the target depends on f and its partition function is intractable, standard weighted-variance acquisition cannot be applied directly. The paper formalises this 'self-induced distribution' active learning (SIDAL) problem and proposes an acquisition function for it.

### Method
AB-SID-iVAR chooses the next query x_t by minimising the integrated posterior variance after a fantasy observation at x, weighted by an unnormalised surrogate of the target, ∫ p̃_{t-1}(x*) σ_t²(x* | x_t = x) dx* (Eq. 3). The surrogate is the closed-form zero-order approximation of the Bayesian target E_{f|D}[P_f], p̃_{t-1}(x) = exp(λ μ_{t-1}(x) + λ² σ²_{t-1}(x)/2 + b(x)) (Table 1), so no partition function is estimated. The search is restricted to a potential set X̄_t = {x : σ²_{t-1}(x) ≥ E_{p̃_{t-1}}[σ²_{t-1}]}, i.e. points whose variance is at least the surrogate-weighted average variance. In a discrete pool the integral and the threshold are computed exactly over the pool.

For the claim's experiment (Section 5.3, Appendix D.5.2) the pool is about 20,000 GuacaMol molecules, each a 2048-bit Morgan fingerprint, modelled with a GP with a Tanimoto kernel. The functions to learn are the GuacaMol 'Median 1' and 'Median 2' scores, with target P_λ(x) ∝ exp(λ f(x)), b = 0, and λ ∈ {25, 75} (scores lie in roughly [0.1, 0.3]). Each run starts from one random sample, makes 300 queries, and is repeated over 30 seeds. Baselines are random sampling (RS), uncertainty sampling (US), EPIG and integrated MSE (IMSE, uniformly weighted variance reduction). The metric is the weighted MSE E_{x∼P_f}[(μ_t(x) − f(x))²] over the pool, using the true f to compute the weights.

### Claim
On the ~20k-molecule GuacaMol pool with a Tanimoto GP and target P ∝ exp(75 f), AB-SID-iVAR reaches a median weighted MSE after 300 queries of about 1.5e-5 (Median 1) and 2e-6 (Median 2), versus about 2e-2 for the best baseline (IMSE/EPIG/RS), i.e. roughly three or more orders of magnitude lower; at λ = 25 the gap is smaller (about 2.5e-4 vs. 1.4e-3 on Median 1, 3.5e-4 vs. 7e-4 on Median 2).

### Claim Source
Figure 5 (middle row), page 9

### Metric
Weighted MSE under the self-induced Boltzmann distribution over the pool, lower is better; lines are medians over 30 random seeds, shaded bands are interquartile ranges (stated for Figures 3 and 7; Section 5 says every experiment uses 30 seeds); values below are read off log-scale plots and approximate

### Comparison
AB-SID-iVAR (with the variance-threshold set X̄) vs. RS, US, EPIG and IMSE, same GP surrogate, pool, initial point and 300-query budget

### Falsification Criterion
Re-running Median 1 and Median 2 at λ = 75 (30 seeds, 300 queries, Tanimoto GP on the GuacaMol pool), AB-SID-iVAR's median weighted MSE at 300 queries is not at least an order of magnitude below the best of IMSE, EPIG and RS, or its interquartile range overlaps theirs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x961 at 0x1CBD1E9FDA0>

### Image Kind
figure

### Caption
Figure 5: Active learning for molecular property prediction on GuacaMol scoring functions (Median 1, Median 2). The target distribution P_λ(x) ∝ exp(λ f(x)) emphasizes high-scoring compounds, relevant for drug discovery where accurate predictions matter most for promising candidates. Top: pool distribution (gray) vs. Boltzmann-tilted density (red). Middle: weighted MSE convergence over 300 iterations; AB-SID-iVAR achieves one to two orders of magnitude lower error than baselines. Bottom: R² on top k% compounds ranked by Boltzmann weight; baselines degrade to negative R² as k shrinks while AB-SID-iVAR remains near zero. Pool contains approximately 20,000 molecules with Tanimoto kernel GP.

### Arxiv Url
https://arxiv.org/abs/2605.10654

### Openreview Url
https://openreview.net/forum?id=Qt4h1OOhOo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10654

###  Split
train

---

## Paper 397
### Arxiv Id
2605.10659

### Title
When Can Digital Personas Reliably Approximate Human Survey Findings?

### Authors
['Mumin Jia', 'Yilin Chen', 'Divya Sharma', 'Jairo Diaz-Rodriguez']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM-driven 'digital personas' are increasingly proposed as stand-ins for human survey respondents, but most evaluations only check whether answers look plausible or match population averages. The open question is whether a persona built from a real person's background and survey history can predict that same person's later answers, and whether it preserves the distribution of answers across a population. The LISS panel, a probability-based longitudinal panel of Dutch households, makes this testable because the same people answer many surveys over many years.

### Method
Using 2023 as a temporal cutoff, the authors build a persona for each respondent from pre-cutoff information and ask an LLM to predict that respondent's held-out post-cutoff answers to closed-ended questions. In the core-prediction task, the prior evidence is the respondent's full pre-2023 single-wave answer history and the targets are 2023 core-study answers. 500 respondents are drawn by stratified proportional sampling over gender, age group and household stage. Target questions are grouped by study into sub-batches of about 20, and each API call returns JSON answer codes restricted to the allowed categories.

The four persona architectures are: Background (only 34 sociodemographic variables), Profile (background plus a GPT-5.4-written natural-language summary of prior answers), Profile + Lexical retrieval (profile plus the top-K prior answered rows by token overlap with the sub-batch questions) and Profile + Semantic retrieval (profile plus the top-K prior rows ranked by summed cosine similarity of OpenAI text-embedding-3-small embeddings to the sub-batch questions), with K equal to the sub-batch size. Each architecture is run with GPT-5.4, Claude Haiku 4.5 and Gemini 3 Flash. Metrics include question-level weighted F1 between persona and human answers and question-level Jensen-Shannon divergence (JSD) between persona and human answer distributions.

### Claim
On LISS core-study prediction (500 respondents), adding semantically retrieved prior answers to a profile raises question-level weighted F1 over the background-only persona for all three LLMs (GPT-5.4 0.436 vs 0.392, Claude Haiku 4.5 0.415 vs 0.367, Gemini 3 Flash 0.444 vs 0.402) and lowers question-distribution JSD (0.306 vs 0.375, 0.338 vs 0.409, 0.301 vs 0.365).

### Claim Source
Table 2, page 6

### Metric
Question weighted F1 (higher is better) and question-level answer-distribution JSD (lower is better); ± is bootstrap SE over 100 respondent resamples. No repeated LLM sampling seeds are reported.

### Comparison
Profile + Semantic retrieval persona vs. Background-only persona, matched by LLM, task and respondent sample (Profile and Profile + Lexical as intermediate conditions; the no-context GPT-5.4 baseline is weaker still).

### Falsification Criterion
With the same LLM on the core-prediction task, Profile + Semantic retrieval does not exceed the Background persona's question F1 by more than a few bootstrap SEs (e.g. the gap is under about 0.01 instead of about 0.04-0.05), or its question-distribution JSD is not clearly lower.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x702 at 0x1CBD1E9FFE0>

### Image Kind
table

### Caption
Table 2: Fidelity of digital personas on core predictions across five persona conditions (1 baseline + 4 personas) and three LLMs. Metrics measure Clustering ARI ↑, Respondent exact match rate ↑, Question weighted F1 score ↑, Question Distribution JSD ↓, Respondent Distribution MMD ↓, and equity mean absolute deviation of DPI ↓. Core studies involve richer question entries and respondents, yielding higher persona-fidelity headroom compared to single-wave predictions. Baseline is GPT-5.4 only. Bold denotes values statistically tied with the best-performing setting under overlap of the reported uncertainty intervals.

### Arxiv Url
https://arxiv.org/abs/2605.10659

### Openreview Url
https://openreview.net/forum?id=CiNOusijuK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10659

###  Split
train

---

## Paper 398
### Arxiv Id
2605.10664

### Title
Prompt–Activation Duality: Improving Activation Steering via Attention-Level Interventions

### Authors
['Diancheng Kang', 'Zheyuan (Frank) Liu', 'Ningshan Ma', 'Yue Huang', 'Zhaoxuan Tan', 'Meng Jiang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Activation steering adds a behavior direction (for example a 'persona vector' obtained by differencing activations under contrastive system prompts) to a language model's residual stream at inference time to control traits such as sycophancy or creativity. It is usually evaluated on short single-turn outputs. In real multi-turn chat the KV cache stores every generated token's steered states, which later tokens attend to, so a perturbation that looks harmless in one reply may accumulate. The paper calls this KV-cache contamination and argues that standard persona-vector steering loses coherence across turns while plain system prompting does not.

### Method
Baseline ('Original'): the persona-vector method of Chen et al. (2025). A vector is the difference of mean response-token residual-stream activations under positive vs. negative trait system prompts; it is added with α = 2.0 at layer 20 of Qwen2.5-7B-Instruct at every decoding step. GCAD instead extracts, for each layer ℓ in 9-19, the contrastive difference of the self-attention output restricted to system-prompt source tokens (the attention sum Σ_{i∈S} α_{t,i} V_i W_o, without renormalisation), averaged over response tokens. At inference it adds c_t · Δ(ℓ) to the attention output (before the MLP) at those layers, where c_t = 2 c_base · σ(s · (d_t − d̄)) is a per-token gate based on the mean pre-softmax query compatibility d_t with the mean system-prompt key from the positive extraction set; c_base = 3.5, s = 1.5.

Evaluation: 10-turn dialogues with the KV cache kept across turns and the steering hook active on every generated token; per trait and method, 60 conversations (20 question groups of 10 questions × 3 samples, temperature 1.0, max 500 new tokens per turn, question-sampling seed 42 so both methods see identical prefixes). Each reply is scored 0-100 by gpt-4.1-mini-2025-04-14 for trait expression (trait-specific rubric from Chen et al.; refusals excluded) and separately for coherence.

### Claim
On Qwen2.5-7B-Instruct in 10-turn dialogue with persisted KV cache, standard residual-stream persona steering drops to turn-10 coherence of 17.8 (creative) and 24.5 (sycophantic), whereas GCAD keeps turn-10 coherence at 92.4 and 91.2 while keeping turn-10 trait expression at 91.2 and 91.6 (Original: 25.0 and 98.5).

### Claim Source
Table 1, page 8 (full per-turn values in Tables 3-4, pages 18-19; trajectories with ±1 std in Figure 4, page 8)

### Metric
GPT-4.1-mini judge scores (0-100, higher is better) for coherence and trait expression, mean over 60 conversations at turns 1, 5, 10; Δ = T10 − T1. Table 1 reports no error bars and one run per cell; Figure 4 shows ±1 std across the 60 conversations for creative and sycophantic.

### Comparison
GCAD (gated cropped attention-delta, layers 9-19) vs. standard persona-vector residual steering (layer 20, α = 2.0) on the same traits, prompts, seeds and judge

### Falsification Criterion
Re-running the 10-turn protocol for creative and/or sycophantic on Qwen2.5-7B-Instruct, the Original baseline's turn-10 coherence stays within ~20 points of GCAD's, or GCAD's turn-10 coherence falls below ~75, or GCAD's turn-10 trait expression falls below ~75 (i.e. the coherence gain comes from weaker steering).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x688 at 0x1CBD1EDC110>

### Image Kind
table

### Caption
Table 1: Multi-turn comparison on Qwen2.5-7B-Instruct for six representative traits and the 15-trait average. Each cell reports trait expression and coherence at turns 1, 5, and 10, the 10-turn mean (Avg), and drift ∆ = T10 − T1 over 60 conversations. Original uses layer 20 residual steering (α = 2.0); GCAD (Ours) uses layers 9–19 with c_base = 3.5, s = 1.5.

### Arxiv Url
https://arxiv.org/abs/2605.10664

### Openreview Url
https://openreview.net/forum?id=Fi8p6Oc5Z5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10664

###  Split
train

---

## Paper 399
### Arxiv Id
2605.10716

### Title
What should post-training optimize? A test-time scaling law perspective

### Authors
['Muheng Li', 'Jian Qian', 'Wenlong Mou']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLMs are often deployed with best-of-N sampling: draw N responses, score them with a reward model, and return the highest-scoring one. Standard RL post-training (e.g. GRPO) optimizes the mean reward of a single sample, but best-of-N performance depends on the upper tail of the reward distribution. Existing best-of-N-aware training objectives usually need about N rollouts per prompt during training, which is too expensive when the deployment budget N is much larger than the per-prompt training budget m.

### Method
The authors assume the upper tail of each prompt's reward distribution is Gaussian. Under that assumption the best-of-N value is approximately mu_alpha + c_N * sigma_alpha, where mu_alpha and sigma_alpha are the mean and standard deviation of rewards above the upper alpha-quantile, and c_N depends only on (N, alpha). These tail statistics can be estimated from m << N rollouts, so the gradient of the best-of-N objective can be estimated from a small group. TEA (Tail-Extrapolated Advantage) is the direct plug-in estimator: rollouts above the empirical alpha-quantile get a raw advantage from the extrapolated tail-statistic gradient, and rollouts below it get zero. In training, the positive part of this raw advantage is taken and then centered within the prompt group. Prefix-TEA is a fixed-order debiased variant ((k, J) = (2, 4)). Both use alpha = 0.25 and N_target = 128.

All methods share one grouped on-policy training pipeline and differ only in how the scalar advantage A_i is computed from the m = 64 rewards per prompt. Setup: Llama-3.2-1B-Instruct policy; UltraFeedback-derived prompts (34,994 train / 512 validation / held-out core250); Skywork-Reward-V2-Llama-3.1-8B as both training reward and evaluator; KL beta = 0.1, lr 1e-5, 450 steps. Every 25 steps, checkpoints are scored on 128 validation prompts (mean of the top 10 of 32 samples), and the best checkpoint is kept. Evaluation samples 256 completions per held-out prompt and reports grouped best-of-N reward: the mean of group maxima over 256/N groups, averaged over prompts. Baselines are GRPO, GRPO-Z (normalized GRPO), BoN-max mean/second, BoN mean, Chow BoN-RL and CAT-BoN, all at m = 64.

### Claim
With Llama-3.2-1B-Instruct trained on UltraFeedback at m = 64 rollouts per prompt, TEA improves best-of-128 reward over GRPO by +1.569 [95% CI +1.305, +1.819], more than GRPO-Z (+0.975 [+0.723, +1.255]) and the best test-time-aware baseline BoN-max second (+0.361 [+0.125, +0.607]). In absolute terms, TEA scores 13.718 bo128 vs. 13.124 for GRPO-Z and 12.149 for GRPO.

### Claim Source
Table 1, page 8 (absolute values in Table 2, page 9)

### Metric
Grouped best-of-N reward-model score (Skywork-Reward-V2-Llama-3.1-8B) on the 250-prompt held-out core250 set, higher is better; values are differences from GRPO with paired prompt-bootstrap 95% CIs (1,000 resamples). One training run per method; no training-seed variance is reported.

### Comparison
TEA (and Prefix-TEA) vs. GRPO, GRPO-Z, the strongest test-time-aware baseline (CAT-BoN at bo64, BoN-max second at bo128/bo256) and a compute-unmatched BoN mean with m = 128, all under the same training pipeline and checkpoint-selection rule

### Falsification Criterion
In a matched rerun (same model, data, reward model, m = 64, validation-selected checkpoints), TEA's bo128 improvement over GRPO-Z is not clearly positive (paired-bootstrap CI includes 0 or TEA loses on most prompts), or the best test-time-aware baseline matches TEA at bo128/bo256, or the gap disappears across training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1255x388 at 0x1CBD1EDC230>

### Image Kind
table

### Caption
Table 1. High-N endpoint results on UltraFeedback core250. Values are reward-score improvements over GRPO with paired bootstrap 95% confidence intervals. Bold point estimates mark the best method in each column. Best TTA reports the strongest cited test-time-aware baseline for each column; it is CAT-BoN at bo64 and BoN-max second at bo128/bo256. BoN mean 2× uses a compute-unmatched m = 128 per-prompt rollout budget, while all other methods use m = 64.

### Arxiv Url
https://arxiv.org/abs/2605.10716

### Openreview Url
https://openreview.net/forum?id=u0f6gRsMJ0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10716

###  Split
train

---

## Paper 400
### Arxiv Id
2605.10741

### Title
AdaPaD: Adaptive Parallel Deflation for PEFT with Self-Correcting Rank Discovery

### Authors
['Barbara Su', 'Fangshuo Liao', 'Anastasios Kyrillidis']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LoRA fine-tunes a frozen pretrained model by learning a low-rank update BA^T per weight matrix, but the rank r must be fixed by hand and is usually the same for every layer, even though different modules and tasks need different capacity. Adaptive-rank methods (AdaLoRA, IncreLoRA, SoRA, dEBORA) choose ranks during training. This paper treats the LoRA update as a sum of rank-1 components and asks whether learning them in parallel, with per-module rank growth, gives adapters that match fixed-rank LoRA quality with fewer parameters.

### Method
AdaPaD writes each adapter as a sum of rank-1 components b_k a_k^T and trains all of them at once (parallel deflation): component k is trained against the target left after subtracting a snapshot of components 1..k-1, refreshed every Delta mini-batches, so errors in earlier components are corrected over time instead of being frozen in. Each module also keeps one inactive 'reserve' component that pre-trains privately against its current target (advance learning). Every Delta batches, the top-h modules by an IncreLoRA-style importance score (EMA of |p|*|grad p| times its EMA volatility) promote their reserve to an active component, up to r_max per module, until the total rank reaches a global budget B.

For the claim, Qwen3-0.6B with a span-prediction QA head is fine-tuned on SQuAD v1.1 and SQuAD v2 (seq len 384, doc-stride 128, 3 epochs, batch 16, lr 1e-3, alpha 16, AdamW, bf16). Adapters are attached to all seven projections (q, k, v, o, gate, up, down) in all 28 blocks (196 modules). The baseline is fixed-rank LoRA with r in {4, 6}; AdaPaD uses an average-rank budget r-bar in {4, 6} (B = 784 or 1176), r_max = 8, top-10 modules per growth round, Delta = 400. For each cell the authors report the smallest AdaPaD adapter that matches or beats same-budget LoRA on F1, and the parameter reduction Delta-Par.

### Claim
On Qwen3-0.6B, AdaPaD matches or beats same-budget fixed-rank LoRA on F1 in all four SQuAD/SQuAD v2 cells with adapters 15.9-44.3% smaller (mean 30.7%); e.g. on SQuAD v1.1, AdaPaD with 2.11M parameters reaches F1 89.02 vs. LoRA r=6 with 3.79M at 88.93, and on SQuAD v2 AdaPaD with 1.93M reaches F1 73.63 vs. LoRA r=4 with 2.52M at 73.45.

### Claim Source
Table 5, page 9

### Metric
F1 and exact match (higher is better) on the SQuAD v1.1 / v2 dev sets, plus trainable adapter parameters (lower is better); single seed (43), no error bars reported

### Comparison
AdaPaD (average-rank budget r-bar = 4 or 6, r_max = 8) vs. fixed-rank LoRA (r = 4 or 6) on the same modules with an identical training recipe

### Falsification Criterion
With the same recipe, AdaPaD adapters about 16-44% smaller than LoRA fall below LoRA's F1 in a cell by more than seed-to-seed variation (e.g. averaged over 3+ seeds), or matching LoRA's F1 requires AdaPaD adapters about as large as LoRA's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x333 at 0x1CBD1EDC350>

### Image Kind
table

### Caption
Table 5: Matched-budget head-to-head on Qwen3-0.6B SQuAD/SQuAD v2 (seed=43; bf16; identical recipe across all cells; full settings in Section G.2). Bold: AdaPaD matches or beats LoRA at the cell.

### Arxiv Url
https://arxiv.org/abs/2605.10741

### Openreview Url
https://openreview.net/forum?id=IneMjsFM6P

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10741

###  Split
train

---
