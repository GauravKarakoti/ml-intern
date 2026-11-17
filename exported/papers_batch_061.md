# NeurIPS 2026 Papers — Batch 61

## Paper 601
### Arxiv Id
2606.04757

### Title
Near-Optimal Decentralized Stochastic Convex Optimization over Networks

### Authors
['Amit Attia', 'Nitai Kluger', 'Tomer Koren']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In decentralized stochastic optimization, M workers minimize an average of local convex objectives using local stochastic gradients and gossip averaging with neighbors over a fixed network. A key question is how many workers can be used under a total sample budget N while keeping the centralized O(1/sqrt(N)) statistical rate. The best prior method, DAT-SGD (Eisen et al.), keeps this rate for M up to about rho*sqrt(N), where rho is the network's spectral gap, while centralized accelerated minibatching reaches N^{3/4}. This paper proposes an accelerated decentralized method claimed to reach rho*N^{3/4}, with only logarithmic dependence on data heterogeneity, and backs it with a synthetic benchmark.

### Method
DDA-SGD (Algorithm 1) runs in macro steps of B synchronous rounds. In each macro step every worker draws B stochastic gradients at a fixed one-step-delayed query point q_{t,i} and averages them, while in the same B rounds it runs B steps of Nesterov-accelerated gossip (V = Y^{(s-1)} + beta_g (Y^{(s-1)} - Y^{(s-2)}), Y^{(s)} = (1 - alpha_g) V + alpha_g V P) on the current primal copies X_t, giving mixed copies X~_t. The next query is Q_{t+1} = X~_t + m_t (1 + m_{t+1}) (X~_t - X~_{t-1}); then locally Z_{t+1} = Z_t - eta_t G_t and X_{t+1} = (1 - theta_t) X_t + theta_t Z_{t+1}. Each worker outputs its column of X~_T. Two schedules: the 'theorem' schedule (alpha_g = 1/2, beta_g = (1 - sqrt(rho/2))/(1 + sqrt(rho/2)), theta_t = 2/(t+2), m_t = (t-1)/(t+2), eta_t = eta (t+2)/2) and a 'constant momenta' variant (theta_t = 0.1, m_t = 0.9, eta_t = eta/0.1, alpha_g = 1/2, beta_g = 0.9).

Benchmark (following Eisen et al.): worker i has f_i(x) = 1/2 ||A_i x - b_i||^2 with A_i in R^{50x50} i.i.d. standard normal, b_i = A_i (x# - delta_i), x# ~ N(0, I/d), delta_i ~ N(0, zeta^2/d I); stochastic gradients add N(0, sigma^2/d I) noise; all workers start at a common x0 ~ N(0, I). Ring (weights 1/3) and 2D torus (weights 1/5) gossip matrices, M in {4, 9, 25, 49, 100}. Every method runs 10^5 communication rounds with one stochastic gradient per worker per round (N = 10^5 M). Baselines: D-SGD (last iterate) and DAT-SGD (averaged iterate, exchanges two vectors per round). Stepsize tuned per configuration over {1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1}; for DDA-SGD B is tuned jointly over 20 values from 1 to 5000. Metric is (1/M) sum_i ||x_i - x*||^2, mean and sample std over 3 seeds.

### Claim
On the synthetic least-squares benchmark with sigma^2 = zeta^2 = 1 and 10^5 rounds, DDA-SGD with constant momenta reaches lower final error than DAT-SGD on every ring and torus size M in {4, ..., 100}, e.g. 6.3e-10 vs 3.0e-5 (ring, M = 49) and 3.0e-10 vs 9.1e-7 (torus, M = 100); the smallest margin is about 7x (ring, M = 100: 9.2e-5 vs 6.7e-4).

### Claim Source
Table 3, page 43 (Appendix F.1); Table 2 on page 12 shows the same numbers without std

### Metric
Final mean squared distance to the minimizer, (1/M) sum_i ||x_i - x*||^2, lower is better; value(std) is mean and sample standard deviation over 3 seeds

### Comparison
DDA-SGD (constant momenta and theorem schedule) vs. DAT-SGD and D-SGD under the same number of rounds and samples, each with its stepsize tuned on the same grid

### Falsification Criterion
Re-running the benchmark (sigma^2 = zeta^2 = 1, 10^5 rounds, tuned stepsizes), DDA-SGD with constant momenta does not beat DAT-SGD by a clear factor (e.g. at least 3x, well outside seed std) on most of the 10 (graph, M) configurations, or loses to DAT-SGD in any configuration.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x544 at 0x1CBD1F99E20>

### Image Kind
table

### Caption
Table 3: Final error for sigma^2 = zeta^2 = 1, the top-left panel of Fig. 2. The parenthetical number on each error is the standard deviation across three seeds, in the same units. The integer after a DDA-SGD entry is the selected block length. The lowest error in each row is in bold.

### Arxiv Url
https://arxiv.org/abs/2606.04757

### Openreview Url
https://openreview.net/forum?id=oYnS7HBW5L

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.04757

###  Split
train

---

## Paper 602
### Arxiv Id
2606.05073

### Title
Learning What Not to Impute: An Uncertainty-Aware Diffusion Framework for Meaningful Missingness

### Authors
['Lixing Zhang', 'Yidong Ouyang', 'Weifu Li', 'Guang Cheng', 'Shixiang Zhu', 'Liyan Xie']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Standard imputation methods assume every missing cell hides a regular value that should be filled in. In many tables, though, some cells are missing because the value genuinely does not exist (for example, employment income for an unemployed respondent, or battery life for a book), while others are missing only because of how the data was recorded. Both show up as the same 'na' token. Filling in the meaningfully missing cells distorts the data and removes information, so a method has to decide not only what value to impute but whether to impute at all, without labels saying which kind of missingness each cell is.

### Method
Diff-Joint trains a diffusion model (EDM backbone) on a joint state (x, c), where x is the completed table and c is a binary mask marking meaningfully missing (MM) cells. It starts by randomly filling missing cells and setting c = 0, then alternates: (i) fit the diffusion model on the current joint state; (ii) draw K = 30 conditional samples per row given the observed cells, set each imputed value to the sample mean (continuous) or mode (discrete), and compute a per-cell uncertainty score (sample std or entropy). Within each MM candidate column, k-means with k = 2 splits missing cells into high- and low-uncertainty groups; a cell is marked MM if it falls in the high-uncertainty group OR the majority of sampled masks say MM. The final output keeps na where c = 1 and the imputed value elsewhere. Ten outer iterations are used on the synthetic data, and the MM candidate columns are assumed known.

The synthetic dataset is a 5-variable Bayesian network (C1, C2 continuous; D1, D2, D3 discrete; 14,000 train / 6,000 test rows, full generative spec in Appendix C.1) in which D2, D3 and C1 take a true 'na' state under specified conditions. Observation-induced missingness is then added under MCAR, MAR or MNAR at 10-40%. The metric ACC_out is token-level accuracy on test-set missing cells in the discrete MM candidate columns: a cell counts as correct only if the predicted state (a regular category or na) matches the ground truth. Baselines (Mean/Mode, missForest, CMAE i.e. CACTI without embeddings, DiffPuter) always impute a regular value.

### Claim
On the synthetic Bayesian-network data with 10% MCAR observation-induced missingness, Diff-Joint reaches 78.34% token-level accuracy on missing discrete cells versus 35.21% for the best baseline (CMAE), 31.74% for DiffPuter and 30.40% for missForest and Mean/Mode, and it stays ahead of every baseline at all ratios (10-40%) and mechanisms (MCAR/MAR/MNAR).

### Claim Source
Table 1, page 8

### Metric
ACC_out: test-set token-level accuracy on missing cells in discrete MM candidate columns (higher is better), counting na as a valid predicted state; mean over 5 seeds, no ± reported in this table. RMSE_out on continuous non-MM columns (lower is better) is also reported.

### Comparison
Diff-Joint vs. CMAE, DiffPuter, missForest and Mean/Mode under matched data, missingness mechanism and ratio

### Falsification Criterion
On regenerated Bayesian-network data at 10% MCAR, Diff-Joint's ACC_out is not clearly above the best baseline (e.g. the gap is under ~10 points instead of ~43), or Diff-Joint fails to beat the baselines at a majority of the 12 ratio/mechanism settings.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1322x866 at 0x1CBD1F99F10>

### Image Kind
table

### Caption
Table 1: Method comparison on Bayesian Network data under various missing mechanisms/ratios.

### Arxiv Url
https://arxiv.org/abs/2606.05073

### Openreview Url
https://openreview.net/forum?id=CWRww54NWF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.05073

###  Split
train

---

## Paper 603
### Arxiv Id
2606.05138

### Title
Generating Financial Time Series by Matching Random Convolutional Features

### Authors
['Konrad Mueller', 'Nikita Zozoulenko', 'Ben Wood', 'Thomas Cass', 'Lukas Gonon']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Financial applications such as risk estimation, hedging and portfolio optimisation need many plausible future price paths conditioned on recent history, but usually only one historical path of a few thousand daily observations is available. Adversarial training (GANs) tends to overfit or memorise in this regime, so recent work instead trains generators to match the mean of a fixed, untrained feature map (typically truncated or randomised path signatures) between real and generated paths. Signatures at tractable truncation depths can miss relevant properties such as long-range or oscillatory autocorrelation, while random convolutional feature maps (Rocket, Hydra) are known to be strong unsupervised features for time series classification but are not differentiable and so cannot supervise a generator.

### Method
The paper introduces SOCK, a differentiable random convolutional feature map. Each input path is augmented (posneg(int(X)): the path, its cumulative sum, and positive/negative parts), normalised, and randomly projected to M = 256 channels; channels are split into groups of width 2 and convolved with K = 8 random zero-sum, l1-normalised kernels of length 9 at dilations 1, 2, 4, 8. At each time step a softmax at temperature tau = 0.1 over the K kernel responses gives 'win probabilities', and the feature for each kernel is the standard deviation of its win probability over time (soft-deviation pooling). Features are standardised per coordinate using the real training segments.

A conditional GRU generator (hidden size 128) maps a context of q = 5 past steps plus Gaussian noise to a T = 64-step future. It is trained for 100k AdamW steps to minimise the squared distance between the batch mean of SOCK features of real joined past+future segments and generated ones, with the random SOCK parameters resampled every R = 100 steps. Baselines use the same generator and protocol with truncated signature features (Sig, depth 3), randomised signatures (rSig, resampled every 100 steps), and the conditional Sig-Wasserstein GAN objective (cSig); Diffusion-TS (DTS) is run with the authors' code. On V10 (3-dimensional VAR with X_t = phi1 X_{t-5} + phi2 X_{t-10} + eps, r = omega = 0.8), each model is trained on a single path of length 2048 and evaluated on 2048 independent out-of-sample continuations of length 2048. The RNN metric trains a GRU classifier to tell real from generated joined segments on half the evaluation set and reports |accuracy - 0.5| on the other half (averaged over 10 classifier trainings).

### Claim
On the synthetic V10 dataset, the generator trained by SOCK feature matching reaches an RNN discriminative score of 0.12 ± 0.03, versus 0.24 ± 0.04 for the best baseline (truncated-signature matching, Sig), 0.29 for rSig, 0.37 for Diffusion-TS and 0.38 for cSig; it also has the lowest autocorrelation error (ACF 0.026 ± 0.002 vs. 0.055 ± 0.01 for the best baseline, DTS).

### Claim Source
Figure 7 (V10 panel), page 18 (Appendix A.1)

### Metric
RNN discriminative score |accuracy - 0.5| of a GRU real-vs-generated classifier (lower is better; 0 means indistinguishable); ACF = mean absolute difference of channel-wise autocorrelations up to lag floor(T/3) (lower is better). Values are mean (std) over 5 seeds, each seed resampling the training path, evaluation paths and training randomness.

### Comparison
SOCK feature matching vs. Sig, rSig, cSig (same GRU generator and training protocol) and Diffusion-TS, all trained on one length-2048 V10 path with q = 5 context and T = 64 horizon.

### Falsification Criterion
With the paper's protocol on V10, the SOCK-trained generator's mean RNN score over 5 seeds is not clearly below the best baseline's (e.g. the gap to Sig or rSig falls within one seed standard deviation), or SOCK's ACF error is not below all baselines.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x1408 at 0x1CBD1F9A000>

### Image Kind
figure

### Caption
Figure 7: Detailed results on synthetic datasets. Each cell reports the mean metric value across 5 seeds (standard deviation in parentheses), where seeds vary both the data draw and training randomness. Cell color encodes the mean value (lighter is better). The color is based on the averaged metrics.

### Arxiv Url
https://arxiv.org/abs/2606.05138

### Openreview Url
https://openreview.net/forum?id=tLVW1Y9hBz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.05138

###  Split
train

---

## Paper 604
### Arxiv Id
2606.05239

### Title
HyFAD: Hybrid Time-Frequency Diffusion with Frequency-Aware Embedding for Time Series Imputation

### Authors
['Hongfan Gao', 'Wangmeng Shen', 'Bin Yang', 'Jilin Hu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multivariate time series from sensors and medical records often have missing entries, and imputation fills them in from the observed values. Diffusion models such as CSDI are strong imputers, but they add and remove isotropic Gaussian noise only in the time domain. Real series concentrate most of their energy at low frequencies, so weak mid- and high-frequency components get over-smoothed. This matters most when observations are sparse.

### Method
HyFAD keeps CSDI's temporal/feature transformer backbone and conditioning, and adds a second, frequency-domain diffusion process that is coupled with the time-domain one. At every forward step, Gaussian noise is first injected into an orthonormal real DFT (rDFT) representation of the series and then into the time domain. A balancing coefficient lambda (0.75 on PhysioNet) sets the share of time-domain noise. In reverse (DDIM-style, deterministic, 50 steps), a cascaded two-branch network first predicts and removes the time-domain noise and then the frequency-domain noise. Training minimizes a time-noise loss, a frequency-noise loss and a consistency loss (weight omega = 0.4), restricted to the masked target positions.

The frequency branch replaces the standard sinusoidal step embedding with a 'frequency-aware' one, which modulates it per frequency band using a noise-aware gate, a low-to-high stage schedule and a missing-aware band reliability weight. On PhysioNet (4000 ICU records, 35 features, 48 hourly steps), 10/50/90% of the observed values are held out as imputation targets. MAE and RMSE are computed on those targets. Removing the frequency process from both diffusion stages reduces HyFAD to CSDI.

### Claim
On PhysioNet with 90% of observed values held out as targets, HyFAD reaches MAE 0.448 ± 0.003 and RMSE 0.782 ± 0.028 (5 runs). CSDI gets MAE 0.492 ± 0.0005 and RMSE 0.851, and LSCD gets MAE 0.492 and RMSE 0.845, so HyFAD's MAE is about 9% lower.

### Claim Source
Table 9 (Appendix A.13.3), page 21; same means in Table 1, page 8

### Metric
MAE and RMSE on the held-out imputation targets (lower is better), mean (std) over 5 independent runs; 95% CI and Welch-style p-values are also reported

### Comparison
HyFAD vs. CSDI (its time-domain-only counterpart) and LSCD, with the same CSDI data preprocessing, train/val/test splits and evaluation

### Falsification Criterion
On PhysioNet at 90% missingness, over several seeds, HyFAD's mean MAE is not clearly below CSDI's, for example a gap under ~0.01 or within the run-to-run std.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x202 at 0x1CBD1F9A0F0>

### Image Kind
table

### Caption
Table 9: Detailed comparison of HyFAD, LSCD and CSDI.

### Arxiv Url
https://arxiv.org/abs/2606.05239

### Openreview Url
https://openreview.net/forum?id=lWM3u6LGyO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.05239

###  Split
train

---

## Paper 605
### Arxiv Id
2606.05261

### Title
NIV: Neural Axis Variations for Variable Font Generation

### Authors
['Nadav Benedek', 'Ariel Shamir', 'Ohad Fried']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Variable fonts (OpenType) let one font file vary continuously along design axes such as weight (wght), width (wdth), slant (slnt) and optical size (opsz). The variation is stored in the gvar table as per-point displacement 'tuples' that are active over regions of the design space and combined with tent-function weights. Building these tables by hand takes expert designers a lot of work, so most fonts remain static. The paper asks whether a neural model trained on existing variable fonts can predict these per-point displacements for any static font, including multi-axis interactions, and so convert it into a working variable font automatically.

### Method
NIV is a non-autoregressive transformer encoder (d=256, 6 blocks, 8 heads) over a glyph's ordered control points plus 4 phantom points. Each point carries normalized (x, y) coordinates (scaled by 2/UPM), an on/off-curve/phantom indicator, and contour-position features. Axis conditioning uses a 'Property Embedding': each of the A axes has a learned positive and a learned negative embedding (2A in total); the corresponding embedding for each active axis (selected by a binary mask) is weighted by the absolute axis value (the paper says 'the product of the absolute axis values'), all weighted embeddings are summed and the resulting vector is normalized, then used to produce the scale and shift of AdaLN in every block. A point-wise head regresses (dx, dy) per point, trained with MSE against the total ground-truth displacement at the tuple's peak axis coordinate (the sum of all tuples of that glyph weighted by their tent functions). Data come from the 733 variable Google Fonts (filtered to wght, wdth, opsz, slnt tuples; composite glyphs and glyphs with more than 500 points are excluded), using a font split with 15% of fonts held out for test. Training: AdamW, lr 2e-4, micro-batch 32, bf16, 80 epochs, about 4 days on one RTX 3090.

For Table 13, the same trained font-split model is evaluated two ways on the font-split test set. 'Joint axes' feeds the full multi-axis vector v at once (Eq. 7). 'Additive per-axis' runs the model once per active axis a in S, each time with only that axis unmasked, and sums the predicted deltas (Eq. 8). Test RMSE is the root of the mean squared Euclidean per-point displacement error, averaged over all points (including phantom points) and all test (glyph, tuple) examples.

### Claim
On the font-split test set, conditioning NIV jointly on all active axes gives test RMSE 0.05205 ± 0.00088, whereas summing separate single-axis predictions from the same model gives 0.05737, showing that the model relies on cross-axis interactions.

### Claim Source
Table 13, page 21 (Appendix H)

### Metric
Test RMSE of per-point displacement in normalized units (1.0 = half the em box), lower is better; ± is std over 3 training runs (seeds), given only for the joint protocol; the additive number is a single value

### Comparison
Joint multi-axis conditioning (Eq. 7) vs. additive per-axis decomposition (Eq. 8), both evaluated with the same trained model on the font-split test set

### Falsification Criterion
The additive per-axis evaluation gives test RMSE within about one std (0.00088) of the joint evaluation, or lower, on the font-split test set, using the same trained model(s).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x266 at 0x1CBD1F9A2A0>

### Image Kind
table

### Caption
Table 13: RMSE for additive, per-axis decomposition versus a joint conditioning, on the font-split dataset. For the main method we report mean ± one standard deviation (1σ) over 3 runs to indicate statistical stability.

### Arxiv Url
https://arxiv.org/abs/2606.05261

### Openreview Url
https://openreview.net/forum?id=F4kv6kdkQw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.05261

###  Split
train

---

## Paper 606
### Arxiv Id
2606.05878

### Title
TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning

### Authors
['Etienne Le Naour', 'Tahar Nabil', 'Adrien Petralia']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Time series foundation models (TSFMs) such as Chronos-2 and TiRex give strong zero-shot forecasts, but they are built on regular, patch-based grids. They do not natively impute missing values, and most cannot use exogenous covariates. Tabular foundation models adapted to time series (TabPFNv2.5-TS, TabICLv2-TS) can impute and can use covariates, but they rely on handcrafted time features and are slow at inference. Real-world series, for example in energy, are often partially observed and come with informative covariates such as weather, so one zero-shot model that imputes with covariates is useful in practice.

### Method
TS-ICL is a 27M-parameter probabilistic encoder-regressor Transformer that works on timestamp-value pairs rather than a fixed grid. A Perceiver-style encoder compresses each channel (target and each covariate, channel-independently) into M latent tokens. A channel mixer lets the target tokens cross-attend to the covariate tokens. A temporal query module embeds any timestamp with frequency features and cross-attends to the latent tokens, giving a representation H(t). An in-context regressor treats the observed (H(t), value, covariates) pairs as a training set and predicts dense quantiles at the target timestamps (smoothed pinball loss). Imputation uses a dedicated imputation checkpoint trained on real and synthetic series, with covariate-target structures generated from random DAGs whose non-root nodes apply structural causal mechanisms sampled from a registry (linear, MLP, convolutional, GRU-based RNN, polynomial, discretize, product).

Evaluation is zero-shot on the known-covariates part of fm-impute-bench: 6 energy datasets (PV-OCC, PV-PACA, Wind-HDF, Wind-GE with irradiance or wind-speed covariates; Load-France 21/22 with temperature), four-week windows, and four masking scenarios (50% or 70% pointwise missingness, two or four disjoint one-day gaps), giving 24 tasks and about 1K windows. Baselines are TabPFNv2.5-TS and TabICLv2-TS (with and without covariates, using the TabICLv2-TS feature pipeline), TS-ICL without covariates, and ridge regression on the covariates. Metrics are NMAE and CRPS (computed as a weighted quantile loss), averaged arithmetically across tasks, plus pairwise per-task win rates.

### Claim
On the 24 known-covariate imputation tasks of fm-impute-bench, TS-ICL with covariates reaches mean CRPS 0.074 (NMAE 0.077), against 0.115 (0.121) for TabPFNv2.5-TS and 0.134 (0.141) for TabICLv2-TS, both also given the covariates, and beats TabPFNv2.5-TS w/ covariates on 95.8% (23/24) of tasks by CRPS.

### Claim Source
Table 13, page 35 (also Figure 3b, page 6, and Figure 4b, page 7)

### Metric
CRPS (weighted quantile loss) and NMAE, lower is better, arithmetic mean over 24 tasks; ± is the std across tasks (not across seeds; no seed variation is reported). Pairwise CRPS win rate per task from Figure 4b.

### Comparison
TS-ICL (w/ covar) vs. TabPFNv2.5-TS (w/ covar) and TabICLv2-TS (w/ covar) on the same windows and masks; also vs. TS-ICL w/o covar, TFMs w/o covar, and ridge on covariates

### Falsification Criterion
Rerunning the 24 known-covariate tasks, TS-ICL w/ covariates' mean CRPS is not clearly below TabPFNv2.5-TS w/ covariates (e.g. less than about 15% relative improvement), or TS-ICL wins on fewer than about 75% of tasks by CRPS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x244 at 0x1CBD1F9A300>

### Image Kind
table

### Caption
Table 13: Aggregated imputation performance metrics across the 24 tasks of the known covariates setting in fm-impute-bench (mean ± std). Best in bold.

### Arxiv Url
https://arxiv.org/abs/2606.05878

### Openreview Url
https://openreview.net/forum?id=urL7kBfWB5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.05878

###  Split
train

---

## Paper 607
### Arxiv Id
2606.06113

### Title
Where, What, Why, and Importance: Structured Defect Grounding for Text-to-Image Feedback

### Authors
['Huaisong Zhang', 'Hao Yu', 'Yuxuan Zhang', 'Jiahe Wang', 'Xinrui Chen', 'Haoxiang Cao', 'Feng Lu', 'Wendong Zhang', 'Changqian Yu', 'Chun Yuan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Text-to-image models still produce localized failures such as malformed hands, garbled text, or content that contradicts the prompt. Scalar preference scores cannot say where a defect is, what kind it is, why it is wrong, or how much it matters, and recent dense-feedback methods (RichHF, ImageDoctor) predict heatmaps that do not bind a reason or severity to each individual defect and are not a native output of autoregressive vision-language models. A detector that outputs an explicit set of defect instances would be useful both for evaluating generators and as a spatial reward for training them.

### Method
The authors build SDG-30K: 30,096 images (1024x1024) generated from Pick-a-Pic prompts by FLUX.2-dev, Z-Image-Turbo, LongCat-Image and SANA-1.5 (about 7.5K each), with human-drawn bounding boxes labelled artifact or misalignment plus short descriptions; Gemini 3 Pro expands the descriptions, writes a three-step reasoning trace, and assigns a 1-100 importance score. The split is prompt-disjoint: 28,945 train and 1,151 test images. Each defect is a (box in [0,1000] coordinates, type, description, importance) tuple, and the model outputs a variable-length JSON list of them after a <think> trace.

The SDG detector is Qwen3-VL-4B-Instruct, first SFT-trained (vision encoder frozen, coordinate jitter of +/-10) on the reasoning trace plus defect set, then trained with GRPO (8 samples per prompt) on a format-gated reward of 0.6 localization (Hungarian matching with DIoU cost) + 0.25 description cosine similarity + 0.15 importance accuracy. Evaluation (SDG-Eval) matches predictions to ground truth of the same type by class-aware Hungarian matching on IoU and reports, per type, BoxF1 at IoU 0.1 and 0.5 on images that contain that defect type, plus image-level detection F1, clean-image accuracy, description cosine and importance accuracy. Baselines GPT-5.4 and Gemini 3 Pro are prompted zero-shot with the same structured output format.

### Claim
On the SDG-30K test set, the GRPO-trained 4B SDG detector reaches BoxF1@0.5 of 0.263 (artifact) and 0.387 (misalignment), above the best zero-shot proprietary VLM, Gemini 3 Pro, at 0.200 and 0.307 (GPT-5.4: 0.035 and 0.292).

### Claim Source
Table 2, page 7

### Metric
BoxF1@0.5 (higher is better): F1 of predicted vs. ground-truth boxes of the same defect type after Hungarian matching at IoU >= 0.5, computed on test images with at least one ground-truth defect of that type. Single run; no seeds, standard deviations or confidence intervals are reported.

### Comparison
SDG (SFT) and SDG (GRPO), Qwen3-VL-4B fine-tuned on SDG-30K, vs. zero-shot GPT-5.4 and Gemini 3 Pro given the same structured-output prompt; human re-annotation (16 independent annotators) as an upper bound.

### Falsification Criterion
Re-evaluating the released SDG GRPO checkpoint and zero-shot Gemini 3 Pro on the released SDG-30K test split with SDG-Eval gives SDG artifact or misalignment BoxF1@0.5 that is not higher than Gemini 3 Pro's, or SDG's artifact/misalignment BoxF1@0.5 falls clearly below the reported 0.263/0.387 (e.g. below 0.200/0.307).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x286 at 0x1CBD1F9A510>

### Image Kind
table

### Caption
Table 2: Defect grounding results on SDG-30K test set. Human row: localization upper bound from 16 independent re-annotators. Bold: best; underline: second best.

### Arxiv Url
https://arxiv.org/abs/2606.06113

### Openreview Url
https://openreview.net/forum?id=L8plGNGlQq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.06113

###  Split
train

---

## Paper 608
### Arxiv Id
2606.06224

### Title
Symb-xMIL: Symbolic Explanations for Multiple Instance Learning in Digital Pathology

### Authors
['Yanqing Luo', 'Julius Hense', 'Niklas Prenißl', 'Andreas Mock', 'Klaus-Robert Müller', 'Thomas Schnake', 'Mina Jamshidi Idaji']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multiple instance learning (MIL) models in digital pathology classify a whole-slide image from a bag of patch embeddings, and are usually explained with heatmaps that give each patch a relevance score. Heatmaps are first-order: they do not say whether the model needs two tissue types together (AND), accepts either one (OR), or treats one as evidence against the prediction (NOT). Symbolic XAI (Schnake et al.) aligns a model with logical formulas over input features, but it uses Harsanyi-dividend relevances and was not designed for bags of instances. This paper adapts it to MIL so that a model's decision for a bag can be described by the best-matching logical rule over semantic patch groups.

### Method
Each instance in a bag is mapped to a semantic group (here: digit 4, digit 7, or R = any other digit). For each subset S of the groups, the MIL model is run on the sub-bag containing only instances from those groups, giving f(X_S) (the empty bag gives output 0). A logical query q over the groups defines a binary indicator λ_q(S) (e.g. for 4 ∧ 7, λ = 1 iff both 4 and 7 are in S). The alignment score is the correlation across all 2^3 = 8 subsets between λ_q(S) and f(X_S); the best query is the one with the highest score. The query space has 39 non-redundant formulas over {4, 7, R} built with ∧, ∨, ¬ (Appendix A). The baseline (original Symbolic XAI, Appendix B) instead correlates λ_q(S) with the Harsanyi dividend μ(X_S) = Σ_{L⊆S} (-1)^{|S|-|L|} f(X_L).

Data: three synthetic MNIST-bag datasets whose bag label is 4 ∧ 7 (both digits present), 4 ∨ 7 (either present) or 4 → 7 (4 absent or 7 present); 2000 train, 500 validation and 200 test bags each, with bag size sampled from 1 to 30 during training so the model stays accurate on small sub-bags. Model: a two-layer CNN encoder trained end-to-end with TransMIL from scratch, early stopping (up to 200 epochs); test accuracy is reported as 99.99%. Alignment scores are averaged over the positive (y = 1) test bags.

### Claim
On all three synthetic MNIST-bag MIL datasets, Symb-xMIL's top-ranked query among 39 is the ground-truth rule, with mean alignment 0.951 (4 ∧ 7), 0.992 (4 ∨ 7) and 0.967 (4 → 7) versus 0.761, 0.675 and 0.779 for the runner-up query; the original Harsanyi-based Symbolic XAI, applied to the same models, ranks the true rule first only for 4 → 7 (0.666) and ranks 4 ∧ 7 sixth and 4 ∨ 7 fourth.

### Claim Source
Table 3, page 7 (baseline: Table S2, page 15)

### Metric
Mean alignment score (Pearson correlation over the 8 subsets between query indicator and model output, averaged over positive test bags), higher is better; rank of the ground-truth query among 39. No ± reported (single trained model per dataset, no seeds).

### Comparison
Ground-truth query vs. all other 38 queries under Symb-xMIL alignment; and Symb-xMIL (raw sub-bag predictions) vs. original Symbolic XAI (Harsanyi dividends) on the same trained TransMIL models.

### Falsification Criterion
After retraining the MIL models (several seeds), the ground-truth rule is not the top-ranked Symb-xMIL query on one of the three datasets, or its margin over the runner-up shrinks to near zero (e.g. under 0.05); or the Harsanyi-based Symbolic XAI also ranks the ground truth first on 4 ∧ 7 and 4 ∨ 7, removing the claimed advantage.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x422 at 0x1CBD1F9A570>

### Image Kind
table

### Caption
Table 3: Results of simulated experiments. The top row shows the Top-3 symbolic queries aligned with the Transformer-based MIL model trained to learn the logic of each dataset. The bottom row shows the ground-truth queries corresponding to the other two synthetic datasets. The alignment score (see Eq. 1) is averaged over all test bags with a positive label (y = 1). Symb-xMIL identifies the ground-truth rules with the highest correlation in all cases.

### Arxiv Url
https://arxiv.org/abs/2606.06224

### Openreview Url
https://openreview.net/forum?id=OwuMiUXJ26

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.06224

###  Split
train

---

## Paper 609
### Arxiv Id
2606.06523

### Title
Lean4Agent: Formal Modeling and Verification for Agent Workflow and Trajectory

### Authors
['Ruida Wang', 'Jerry Huang', 'Pengcheng Wang', 'Xuanqing Liu', 'Chris Kong', 'Tong Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM agents are often run through explicit multi-step workflows (graphs of LLM steps that read and write variables), but there is no formal way to check whether a workflow's natural-language specification is self-consistent before running it, or to find which step caused a failure afterwards. Mathematics solved a similar ambiguity problem with dependent-type formal languages such as Lean. This paper asks whether Lean4 can model agent workflows and whether passing its formal check actually predicts better task performance.

### Method
FormalAgentLib is a Lean4 library that models an AgentSPEX YAML workflow as a typed graph of nodes and edges (Layer 1, structural checks) and attaches Hoare-style pre- and postcondition predicates to every LLM step (Layer 2). The predicates, including graph-level ones about information flow and context visibility (e.g. evaluateChoicesIndependent), are annotated automatically by an LLM from the step instructions. Under the LLMExec assumption (an LLM step whose preconditions hold produces its postconditions), Layer 2 checks that every step's preconditions are entailed by the parameters and the postconditions of its predecessors; a workflow passes or fails this check.

Experiment: Claude-Opus-4.6 generates 40 candidate workflows per task; those failing the workflow-language linter are dropped, Layer-2 specs are generated and verified, and 3 verification-passing and 3 verification-failing workflows are picked at random. Each workflow is run with 5 models (GPT-5.2, GLM-5, Kimi-K2.5, Gemma-4-31B-it, Qwen-3.5-27B) via the AgentSPEX engine (temperature 1.0, context 163,840) on a random 50-problem hard subset of SWE-Bench-Verified and a random 100-question subset of ELAIP-Bench (multiple-choice AI-paper understanding). The metric is the mean task pass rate of the 3 passing workflows minus that of the 3 failing workflows.

### Claim
Workflows that pass FormalAgentLib Layer-2 verification outperform verification-failing workflows in task pass rate averaged over 5 models, by 14.80 points on a 50-problem hard SWE-Bench-Verified subset (58.27% vs 43.47%, 95% CI [10.00, 19.60]) and by 9.07 points on a 100-question ELAIP-Bench subset (36.60% vs 27.53%, 95% CI [5.66, 13.07]).

### Claim Source
Table 6 and Table 7, page 14 (same numbers as Table 1, page 7)

### Metric
Task pass rate (%), higher is better, averaged over 3 workflows per group; Diff. = passed minus failed. Lower/Upper CI are 95% paired bootstrap CIs from 10,000 resamples (the paper does not say exactly what is resampled; most likely problems). No seed repeats are reported.

### Comparison
3 randomly chosen verification-passing workflows vs. 3 randomly chosen verification-failing workflows (all generated by the same LLM for the same task), each run with the same 5 execution models on the same problems

### Falsification Criterion
With freshly generated workflows split by FormalAgentLib Layer-2 verification, the passing group's mean pass rate is not higher than the failing group's, or the average gap falls well below the reported CI (under 10.00 points on the SWE subset or under 5.66 points on the ELAIP subset), or the gap's CI includes zero.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=922x772 at 0x1CBD1F9A660>

### Image Kind
table

### Caption
Table 6: SWE-Bench Jimenez et al. [2024] subset's results with 95% CI. Table 7: ELAIP-Bench-Verified Dai et al. [2025] subset's results with 95% CI.

### Arxiv Url
https://arxiv.org/abs/2606.06523

### Openreview Url
https://openreview.net/forum?id=HBViYASFJz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.06523

###  Split
train

---

## Paper 610
### Arxiv Id
2606.07036

### Title
STREAM: Stochastic Riemannian Flow Matching with Anisotropic Decoder for Digital Histopathology Image Generation

### Authors
['Won June Cho', 'Daeky Jeong', 'Hyeongyeol Lim', 'Hongjun Yoon']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Synthetic histopathology images could ease patient-privacy limits on data sharing and supply training data for pathology foundation models. Current state-of-the-art histopathology generators (ZoomLDM, PixCell) run diffusion in a VAE latent space conditioned on a pathology vision foundation model (VFM) embedding, so most of their output diversity comes from the conditioning and they need a VFM at inference. Recent natural-image work (RAE, SVG) instead generates directly in frozen VFM feature space. Pathology VFM patch tokens are L2-normalized on the unit hypersphere, which suggests that flow matching should respect that geometry instead of treating the features as Euclidean.

### Method
A frozen UNI encoder (ViT-L/16) maps each 256x256 patch at 20x to 256 L2-normalized tokens of dimension 1024 on the unit sphere. Stage 1 trains a LightningDiT-XL (about 676M parameters, 95k steps, batch 1024) with Riemannian flow matching on the product of spheres. The source is uniform on the sphere, the conditional path is the SLERP geodesic perturbed by tangent Gaussian noise with a Brownian-bridge schedule sigma(t) = sigma_max sin(pi t), and the network predicts the normalized data endpoint under a chord (ambient L2) loss. Sampling uses 25 Riemannian midpoint steps (NFE = 50).

Stage 2 trains a ViT-XL pixel decoder from scratch (90k steps, batch 512, L1 + LPIPS + cosine round-trip + adversarial loss with a Kaiko ViT-S/8 discriminator). Its training features are corrupted with anisotropic tangent noise: a small sigma_H = 0.002 along the top-k* left singular vectors of the trained DiT's velocity-field Jacobian at t = 0.99 (cached per k-means centroid and token, with k* set by a 0.90 energy threshold) and a large sigma_L = 0.02 along the complement. All baselines (ZoomLDM, PixCell, RAE, SVG, REPA-E) are retrained by the authors on the same data with the same UNI encoder and their published hyperparameters, with only the step count changed so that every method (STREAM included) trains for the ImageNet-equivalent of 80 epochs given its batch size, and all are evaluated with 50k generated samples against the same reference set.

### Claim
On TCGA-BRCA 20x patches with the same frozen UNI encoder, STREAM reaches generation FID 6.16, against 15.84 for the Euclidean VFM-latent baseline RAE and 17.37 for SVG at matched NFE = 50. It also beats the strongest overall baseline, ZoomLDM, at 7.43. A three-seed re-measurement gives 6.12 +/- 0.04 vs. 15.88 +/- 0.04 for RAE.

### Claim Source
Table 3, page 8 (seed re-measurement in Table 24, page 33)

### Metric
gFID (FID of 50k generated images against real images, lower is better). Table 3 is a single run with no error bars. Table 24 gives mean +/- SD over 3 sampling seeds at 50k samples with trained weights fixed, so it does not include training-seed variance.

### Comparison
STREAM vs. RAE and SVG (diffusion in the same UNI latent space), plus ZoomLDM, PixCell and REPA-E (VAE-latent models using UNI for conditioning or alignment), all retrained on BRCA by the authors

### Falsification Criterion
A STREAM model retrained on BRCA UNI features with the paper's settings does not reach a clearly lower gFID than RAE trained on the same features at matched NFE, for example if the gap shrinks from about 9.7 to a few points or reverses. A secondary check is STREAM failing to beat ZoomLDM's 7.43.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x522 at 0x1CBD1F9A750>

### Image Kind
table

### Caption
Table 3: Generation results on BRCA and COADREAD 20x patches (256x256), with all six methods on the same UNI encoder. All metrics lower-is-better; best bold, second-best underlined within each block. LPIPS is reconstruction-only.

### Arxiv Url
https://arxiv.org/abs/2606.07036

### Openreview Url
https://openreview.net/forum?id=pP7kJXjPeY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.07036

###  Split
train

---
