# NeurIPS 2026 Papers — Batch 33

## Paper 321
### Arxiv Id
2605.06067

### Title
Normalized Architectures are Natively 4-Bit

### Authors
['Maxim Fishman', 'Brian Chmiel', 'Ron Banner', 'Daniel Soudry', 'Boris Ginsburg']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Training LLMs in 4-bit floating point (NVFP4, natively supported on NVIDIA Blackwell GPUs) saves compute and memory, but standard transformers trained fully in NVFP4 tend to lose quality or diverge unless extra machinery is added: randomized Hadamard transforms (RHT) to spread outliers, dynamic per-tensor scaling, and stochastic rounding. These add overhead. The paper asks whether an architecture can be intrinsically robust to 4-bit arithmetic, and studies nGPT, a transformer whose weights and hidden states are constrained to the unit hypersphere.

### Method
The analysis uses two 12-layer, hidden-size D = 4096, 3.6B-parameter models built on nanoGPT: a standard GPT and an nGPT (weights normalized along the embedding dim after every step, normalized residual updates with learnable interpolation, normalized and rescaled q/k, no RMSNorm/LayerNorm, no weight decay or warmup; in this paper all GEMM inputs are normalized, including the attention out-projection and FFN2 inputs, unlike the official nGPT). After training (the paper does not state the data or budget for these analysis models; its Section 5 training runs use Nemotron pretraining data), weights w and activations x of every forward matmul are quantized to NVFP4 and the SNR = ||T||^2 / ||T - T_hat||^2 (in dB) is measured at four stages: individual weights, individual activations, element-wise products w_k x_k, and the full dot product sum_k w_k x_k vs. sum_k w_hat_k x_hat_k, averaged over all 12 layers (Figure 1 does not name the inputs used; the related Figure 2 analysis uses validation activations).

The paper's explanation is that per-element quantization error is the same for both models, but in nGPT the products w_k x_k have weak positive pairwise correlation (rho_s about 1.3e-3 vs. 9.3e-5 for GPT) so the signal adds coherently across D terms while the noise stays uncorrelated, giving a larger 'averaging gain' from product-level to dot-product SNR.

### Claim
In 3.6B-parameter (12-layer, D = 4096) nanoGPT-based models under NVFP4 quantization, element-wise SNRs are about equal for GPT and nGPT (weights 19.3/19.3 dB, products 16.4/16.6 dB), but the full dot-product SNR is 26.0 dB for nGPT vs. 18.6 dB for GPT (a 7.4 dB gap), and nGPT is higher in every one of the 12 layers.

### Claim Source
Figure 1, page 4

### Metric
SNR in dB = 10 log10(||T||^2 / ||T - T_hat||^2), higher is better; averaged over validation activations and all forward matmuls; no error bars, seeds or spread reported

### Comparison
nGPT vs. standard GPT of the same size and depth, both after training, both quantized with NVFP4; stages: weights, activations, element-wise products, full dot product

### Falsification Criterion
With matched trained GPT and nGPT models at D = 4096, the NVFP4 dot-product SNR gap is small (e.g. under about 3 dB) or reversed, or the gap appears already at the element/product level rather than only after summation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x544 at 0x1CBD1E4EF30>

### Image Kind
figure

### Caption
Figure 1: (a): SNR at each stage of a matrix multiplication under NVFP4, averaged over all 12 layers. The first three stages (individual weights, activations, and their products) are identical for both models. The difference appears only at the final summation step. (b): Dot product SNR under NVFP4 at each layer. nGPT maintains a consistent ~7 dB advantage in all layers. Both graphs are based on a 3.6B model, built on the nanoGPT baseline [9].

### Arxiv Url
https://arxiv.org/abs/2605.06067

### Openreview Url
https://openreview.net/forum?id=dcb94zxXYq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06067

###  Split
train

---

## Paper 322
### Arxiv Id
2605.06081

### Title
Fast Gauss-Newton for Multiclass Cross-Entropy

### Authors
['Mikalai Korbit', 'Mario Zanon']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Second-order optimizers based on the generalized Gauss-Newton (GGN) matrix are a natural fit for softmax cross-entropy, but in the multiclass case the GGN contains the C x C softmax covariance diag(p) - pp^T. Every curvature-vector product therefore has to pass through all C logits, so even matrix-free conjugate-gradient (CG) solvers become more expensive as the number of classes grows. A cheaper curvature model that keeps the exact loss and gradient could make Gauss-Newton training faster without hurting accuracy.

### Method
The paper writes softmax cross-entropy exactly as softplus(s), where s = logsumexp of the competitor logits minus the true-class logit. It shows that the multiclass GGN splits exactly into H_FGN = p_true * p_rest * J_s^T J_s (a rank-one true-vs-rest term per example) plus a positive semidefinite within-competitor covariance term. Fast Gauss-Newton (FGN) keeps only the first term; the loss and gradient are unchanged. Because each example contributes one Jacobian row, the damped step (H_FGN + lambda I) d = -g reduces to a b x b whitened row-space system (K + b*lambda I) u = r~, which is solved with matrix-free CG using JVPs/VJPs of the margin map, then back-projected to d = -J~^T u.

For the chosen claim, an affine softmax head (2048 x 196 weights plus bias, 401,604 parameters) is trained on frozen, standardized ImageNet-pretrained ResNet-50 average-pooled features for Cars196 (8144 train / 8041 test). Baselines are SGN (stochastic Gauss-Newton with the full softmax GGN, parameter-space CG, warm-started) and Adam (lr 3e-4). SGN and FGN both use step size 0.1, constant damping lambda = 1, at most 5 CG iterations, tolerance 1e-5; FGN uses a closed-form row-space Gram K_ij = sqrt(q_i q_j)(h_i^T h_j + 1)(a_i^T a_j) and no warm start. Batch size 128, 9600 steps (150 epochs), 10 seeds. Accuracy is interpolated on a wall-time grid and reported at the shared 7.27 s horizon; wall time excludes feature extraction, compilation and evaluation. Run on one RTX A4000.

### Claim
On Cars196 frozen-feature head optimization, FGN matches full-GGN SGN test accuracy at the 7.27 s horizon (44.43 ± 0.07% vs. 44.33 ± 0.10%) while reaching 43% and 44% test accuracy sooner in wall time (1.41 s and 3.45 s vs. 1.97 s and 4.44 s).

### Claim Source
Table 2, page 27 (also stated in Section 5.2, page 10, and Figure 3a, page 9)

### Metric
Test accuracy (%) at a shared 7.27 s wall-time horizon (higher is better), mean ± 1 std over 10 seeds; time (s) for the seed-mean accuracy curve to reach 42/43/44% (lower is better), single numbers with no error bars

### Comparison
FGN vs. SGN (full softmax GGN, same step size, damping and CG cap) and Adam, under matched batch size, steps and features

### Falsification Criterion
FGN's final test accuracy is clearly below SGN's (by more than about 2 seed std, i.e. more than ~0.2 points), or with matched settings FGN does not reach 43% and 44% test accuracy faster than SGN in wall time (equivalently, FGN's per-step update is not cheaper than SGN's).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x266 at 0x1CBD1E4F050>

### Image Kind
table

### Caption
Table 2: Frozen-feature head optimization on Cars196. Test accuracy and cross-entropy at the shared 7.27 s horizon, reported as mean ±1 standard deviation over 10 seeds. Threshold times are in seconds.

### Arxiv Url
https://arxiv.org/abs/2605.06081

### Openreview Url
https://openreview.net/forum?id=KiUlDWxNTi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06081

###  Split
train

---

## Paper 323
### Arxiv Id
2605.06106

### Title
The Pareto Frontier of Randomized Learning-Augmented Online Bidding

### Authors
['Mathis Degryse', 'Imrane Zaakour', 'Christoph Dürr', 'Spyros Angelopoulos']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In online bidding, a player submits an increasing sequence of bids until one reaches an unknown threshold u, and pays the sum of all bids made so far. The goal is to keep this cost small relative to u. Many problems reduce to it, including incremental clustering, searching on a line and interruptible algorithms. In the learning-augmented version, the algorithm gets a prediction û of the threshold. It should do well when the prediction is right (consistency C) and still have a worst-case guarantee when it is wrong (robustness R). For randomized algorithms the best possible C for a given R was unknown. The best previous algorithm was the piecewise-exponential randomized sequence of Angelopoulos et al. (class D).

### Method
The paper represents a randomized bidding sequence by a nondecreasing 'bidding function' B: bids are B(i + λ) for i in Z, with λ ~ U[0,1]. For R ≥ 2/ln 2 ≈ 2.885, the proposed function A (Definition 3) is 1 on [0,1], equals e^{(t-1)/w̄} for t ≥ 1, and for t ≤ 0 equals p_k(s) with k = ⌈−t⌉ and s the fractional part of −t, where p_0 = 1, p_1(s) = x(μ − 1 + s), p_{k+1}(s) = p_k(0) − x∫_s^1 p_k(u) du (this solves the delay differential equation R·B'(t) = B(t+1)). Here x = 1/R, μ = R − w̄, and w̄ = −1/W_0(−1/R) (principal Lambert branch; the larger root of w·e^{1/w} = R, ≈ 2.80 at R = 4). Theorem 6 proves cons(A) = R − w̄ and rob(A) = R. Two comparison classes are also defined: D, functions that are exponential on each [i, i+1) with a constant ratio B(t+1)/B(t), which captures the prior method of [7]; and I, continuous functions that are exponential on each [i, i+1). For each class the best R-robust member is used (Appendix A.1).

Numerical evaluation (Section 6): the oracle outputs û, and the true threshold is u = û·exp(η) with η ~ N(0, σ²), so σ² measures prediction error. The plotted quantity is the expected normalized cost E[cost(X,u)/u] over the bid randomness and the noise, at robustness R = 4, for σ² in [0, 4]. Crosses at σ² = 0 mark each algorithm's theoretical consistency. Appendix D repeats this for R = 3 and R = 2.73.

### Claim
At robustness R = 4 with log-normal prediction noise u = û·exp(η), η ~ N(0, σ²), algorithm A has the lowest expected normalized cost of the three algorithms for every σ² ≤ 1.19. For example, at σ² = 0.5 it scores about 2.47, against about 2.62 for I and about 2.72 (≈ e) for the prior state-of-the-art D.

### Claim Source
Figure 2, page 8 (Section 6); text states the σ² ≤ 1.19 crossover

### Metric
Expected normalized cost E_σ²[cost/u], lower is better; computed in expectation, with no seeds or error bars reported

### Comparison
Algorithm A (proposed, Pareto-optimal for R ≥ 2.885) vs. best R-robust function from class D (prior state of the art [7]) and from class I, all at R = 4

### Falsification Criterion
A correct implementation of A, D and I at R = 4 gives A an expected normalized cost at or above D or I for some σ² ≤ 1.19, or puts the A-vs-D crossover far from σ² ≈ 1.19. A theoretical consistency of A different from R − w̄ ≈ 1.2 (with w̄ = −1/W_0(−1/4) ≈ 2.80, the largest root of w·e^{1/w} = 4) would also refute it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=819x600 at 0x1CBD1E4F170>

### Image Kind
figure

### Caption
Figure 2: Expected normalized cost as function of σ² ∈ [0, 4].

### Arxiv Url
https://arxiv.org/abs/2605.06106

### Openreview Url
https://openreview.net/forum?id=ahakqyD1h0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06106

###  Split
train

---

## Paper 324
### Arxiv Id
2605.06126

### Title
AffectGPT-RL: Revealing Roles of Reinforcement Learning in Open-Vocabulary Emotion Recognition

### Authors
['Zheng Lian', 'Fan Zhang', 'Lan Chen', 'Yazhou Zhang', 'Rui Liu', 'Jinyang Wu', 'Haoyu Chen', 'Xiaobai Li', 'Xiaojiang Peng', 'Bin He', 'Jianhua Tao']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Open-vocabulary multimodal emotion recognition (OV-MER) asks a model to describe a person's emotion in a video clip with free-form emotion words rather than one of six fixed labels. Because synonyms are allowed, it is scored with emotion-wheel (EW) metrics that group predicted and true words into emotion-wheel clusters before computing an F1-style overlap. Prior generative models (e.g. AffectGPT) are trained with token-level cross-entropy, which does not match these metrics ("joyful" and "awful" share tokens but not meaning), and the EW metrics are not differentiable. The paper asks whether reinforcement learning that uses the EW metric directly as a reward closes this gap.

### Method
AffectGPT-RL keeps the AffectGPT multimodal architecture (audio, video and text encoders feeding a Qwen2.5-7B-Instruct LLM, default AffectGPT hyperparameters). Stage 1 (cold start) is supervised training on MER-Caption+ (31,327 clips with emotion descriptions and open-vocabulary labels). Stage 2 is GRPO (G = 4 samples per input, lr 1e-5, batch size 1, one A100) on MER2025-OV (1,000 clips with human-annotated open-vocabulary labels), with the accuracy reward R = EW(predicted emotion words, ground-truth words), the average F1 over 5 emotion wheels. In the default setting the model outputs only the answer (no <think> block), as Section 4.2 found that removing the reasoning trace improves results; optional length penalties P1-P3 counter the tendency to list many synonyms.

The control in Table 5 is plain AffectGPT (token-level SFT) trained either on MER-Caption+ alone or on MER-Caption+ followed by MER2025-OV, so the RL model and the stronger control see the same data. All models are evaluated on OV-MERD+ (532 clips) with the EW metric (audio, video and text inputs; Table 5 does not state the modality, but its 62.52 SFT entry matches the audio-video-text AffectGPT row of Table 3).

### Claim
On OV-MERD+, AffectGPT-RL (SFT on MER-Caption+ then GRPO with the EW accuracy reward on MER2025-OV) scores 68.39, versus 62.84 for AffectGPT trained with token-level SFT on the same two datasets and 62.52 for SFT on MER-Caption+ alone, a gain of about 5.5 points.

### Claim Source
Table 5, page 9 (run-to-run spread in Table 4, page 9; same SFT vs. RL numbers in Table 7, page 23)

### Metric
EW-based score on OV-MERD+ (average over 5 emotion wheels of an F1-style set overlap after mapping words to wheel clusters, x100), higher is better. Table 5 values are single runs; Table 4 reports RL multi-run std of 0.10-0.33 over 3 runs (with length penalties); no spread is given for the SFT baselines.

### Comparison
AffectGPT-RL vs. AffectGPT trained by SFT on MER-Caption+ & MER2025-OV (matched data) and vs. AffectGPT trained on MER-Caption+ only

### Falsification Criterion
With the same backbone and training data, GRPO with the EW reward does not beat SFT on MER-Caption+ & MER2025-OV on OV-MERD+ by more than about 1 point (several times the reported 0.1-0.33 run-to-run std), e.g. the RL model scores below ~64.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x250 at 0x1CBD1E4F2C0>

### Image Kind
table

### Caption
Table 5: Performance gain analysis. This table reveals that our performance gains stem from reinforcement learning rather than from an increase in data. (Crop also shows Table 4: Stability test. Following the experiments in Section 4.3, we report both single-run and multi-run results.)

### Arxiv Url
https://arxiv.org/abs/2605.06126

### Openreview Url
https://openreview.net/forum?id=nUblZoo4wF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06126

###  Split
train

---

## Paper 325
### Arxiv Id
2605.06153

### Title
Secure Seed-Based Multi-bit Watermarking for Diffusion Models from First Principles

### Authors
['Enoal Gesny', 'Eva Giboulot']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Seed-based watermarking for diffusion models (Tree-Rings, Gaussian-Shading, PRC watermarks) hides a message in the initial noise seed and recovers it by inverting the diffusion process. These schemes are usually judged by empirical robustness and image quality (FID), which depend on the diffusion model, solver and VAE used. Their security is argued in cryptographic terms. The authors argue that this setup cannot rank schemes, and that encrypting the message does not stop a spoofing attacker. Gaussian-Shading and PRC leave the encrypted codeword readable as the sign of the seed, so a single watermarked image is enough to forge new seeds carrying the same codeword.

### Method
The paper models the decision step as binary symmetric channels whose flip probability p(σ) depends on the noise variance σ² that inversion plus an image edit adds in latent space. It scores schemes by Shannon capacity, by fidelity (KL divergence of the watermarked seed distribution from N(0, I)), and by a security ratio η: the number of watermarked samples, in units of the latent size L, that a PCA attacker needs before an eigenvalue of the empirical seed covariance leaves the Marchenko-Pastur support. The proposed SSB scheme samples each codeword bit (z_u)_i from a mixture of truncated Gaussians restricted to the correct cells of a coarse alternating lattice of cell size Δ, nested with a fine lattice of size δ (Algorithm 1). The seed is z = (I − UUᵀ)z′ + U z_u, where the secret key U is an L×M′ matrix with columns summing to one. Decoding applies the coarse lattice function to Uᵀ f(x), where f is inverse flow matching with the Euler solver. (Δ, δ) = (+∞, +∞) reduces to the sign decision of Gaussian-Shading. (1.6, 0) gives watermarked coordinates with unit variance, which the paper calls perfect security (η = +∞).

Empirical validation (Section 4.2): for each scheme, 500 images are generated with Sana 600M 512px (25 steps, latent size L = 8192) from Gustavosta/Stable-Diffusion-Prompts. The images are optionally transformed (brightness 0.2, JPEG QF80/QF50, contrast 2.0, center crop 50%) and then inverted. The empirical codeword bit accuracy 1 − p(σ) is computed and compared with the theoretical value at the σ² from Table 1. Rate, fidelity loss and security ratio are derived from it. SSB is assumed to work at Shannon capacity, Gaussian-Shading uses its repetition code at decoding error ≤ 1e-6, and PRC uses BP+OSD at ≤ 1e-2.

### Claim
On 500 Sana-generated images with no transformation, (1.6, 0)-SSB reaches a codeword bit accuracy of about 0.92, versus about 0.86 for both Gaussian-Shading and (+∞, +∞)-SSB, while being perfectly secure against the PCA attack (η = +∞ vs. η ≈ 4 for (+∞, +∞)-SSB and ≈ 0 for Gaussian-Shading and PRC). For the identity, brightness, JPEG and contrast transforms, the empirical bit accuracies match the theoretical predictions from Table 1's noise variances to within a few hundredths (the 50% center crop is the exception: theory predicts ~0.7 for (+∞, +∞)-SSB, but every scheme is at chance empirically).

### Claim Source
Figure 4, page 8

### Metric
Codeword bit accuracy 1 − p(σ), higher is better. Opaque bars are empirical and transparent bars are theoretical; error bars are 95% asymptotic confidence intervals. Values are read off the plot and are approximate.

### Comparison
(1.6, 0)-SSB vs. (+∞, +∞)-SSB vs. Gaussian-Shading (vs. PRC for rate and security), with the same Sana model, prompts and inversion pipeline. Each scheme's empirical result is also compared with its theoretical prediction.

### Falsification Criterion
With the same Sana inversion setup and no transformation, (1.6, 0)-SSB's bit accuracy is not clearly above Gaussian-Shading's (gap under ~0.03 or overlapping CIs). Or, for a transform other than the 50% center crop, the empirical bit accuracy of a scheme differs from its theoretical value 1 − p(σ), computed with Proposition 2 at the measured σ², by more than ~0.03. Or a PCA attack on (1.6, 0)-SSB seeds shows outlier eigenvalues outside the Marchenko-Pastur support.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1166x361 at 0x1CBD1E4F3E0>

### Image Kind
figure

### Caption
Figure 4: Empirical validation of the model defined in Section 2 for current seed-based approaches – Gaussian-Shading and PRC – as well as our method SSB. Transparent boxes correspond to theoretical values, opaque to empirical ones. We display 95% asymptotic confidence intervals.

### Arxiv Url
https://arxiv.org/abs/2605.06153

### Openreview Url
https://openreview.net/forum?id=L9bouam6wJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06153

###  Split
train

---

## Paper 326
### Arxiv Id
2605.06187

### Title
In-Context Black-Box Optimization with Unreliable Feedback

### Authors
['Nicolas Samuel Blumer', 'Julien Martinelli', 'Samuel Kaski']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In Bayesian optimization of expensive experiments, a cheap auxiliary signal is often available, such as an expert, a simulator, a low-fidelity model or a related task. It can speed up search when it is aligned with the objective, but it can also mislead the search when it is biased, and its reliability is unknown in advance. Existing feedback-aware BO methods such as pi-BO weight the feedback with a fixed, hand-set decay schedule, and amortized (in-context) optimizers usually ignore auxiliary feedback altogether. This paper asks whether an in-context optimizer pretrained on many tasks with feedback of varying reliability can learn to trust or discount a feedback source on the fly, based on how well it agrees with the objective values observed so far.

### Method
FICBO is a transformer-based, pool-based in-context optimizer. Every candidate token embeds its features x and the auxiliary feedback u(x), and observed history points also embed y. A policy head outputs a categorical distribution over the remaining candidates and is trained with REINFORCE on the improvement reward, and a Gaussian-mixture inference head is trained with NLL. Pretraining uses synthetic GP tasks drawn from a 'feedback prior' that controls how the source relates to the objective. The Mixture prior builds the source from a masked, reweighted mix of real and decoy latent GP components. The Additive prior gives the source different input features and a relevance weight w, and (in the full model) passes the degraded source signal through an amortized GP fitted once to source-private points, whose predictive mean is the feedback. Both priors then apply random degradations: noise, constant shift, additive GP bias, local distortion and catastrophic failure.

Airfoil Lift evaluation: maximize the lift-to-drag ratio C_L/C_D from a large NeuralFoil model over (angle of attack, thickness, camber), d=3, with a pool of 300 candidates and horizon T=30. The feedback is C_L alone, which keeps favoring high angles of attack past the true C_L/C_D optimum. Baselines use the same pool and the same initial points: pi-BO-EI and pi-BO-UCB (a GP-prior in-context surrogate whose EI/UCB is multiplied by softmax(u)^(beta/(t+1)), beta=2), greedy ranking by feedback, and random search. The metric is cumulative normalized simple regret after 30 steps, over 100 replicas.

### Claim
On Airfoil Lift (lift-only feedback that is structurally biased against the C_L/C_D objective), FICBO with the Mixture prior reaches a final cumulative regret of 3.617 ± 2.401, versus 7.807 ± 2.486 for pi-BO-EI, 8.167 ± 2.834 for pi-BO-UCB, 24.179 ± 5.486 for greedy feedback and 12.692 ± 7.489 for random search.

### Claim Source
Table 4, page 10

### Metric
Final normalized cumulative regret after T=30 steps (lower is better); ± is the std across 100 replicas (per-replica spread, not standard error).

### Comparison
FICBO (Mixture prior) vs. pi-BO-EI (strongest baseline listed in Table 4), with pi-BO-UCB, greedy Feedback and Random as additional references; all run on the same candidate pools and initial observations.

### Falsification Criterion
Over 100 replicas on Airfoil Lift, the mean final cumulative regret of FICBO (Mixture) is not clearly below pi-BO-EI's (e.g., the gap is under one per-replica std, or FICBO's mean is above about 5.5), or FICBO's regret approaches the greedy-feedback baseline, which would mean it follows the misleading lift signal.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=577x452 at 0x1CBD1E4F500>

### Image Kind
table

### Caption
Table 4: Final cumulative regret (↓) on Airfoil Small and Airfoil Lift. Mean ± std over 100 seeds. (a) The direct-source branch of Eq. (12) is used.

### Arxiv Url
https://arxiv.org/abs/2605.06187

### Openreview Url
https://openreview.net/forum?id=9slt6ZbEiI

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06187

###  Split
train

---

## Paper 327
### Arxiv Id
2605.06216

### Title
TIDE: Every Layer Knows the Token Beneath the Context

### Authors
['AJAY JAISWAL', 'Lauren Hannah', 'Han-Byul Kim', 'Duc Hoang', 'Mehrdad Farajtabar', 'Minsik Cho']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In a standard transformer LLM, the token index is looked up once at the input embedding layer and never consulted again. The authors argue this causes two problems: rare tokens' embeddings receive far less gradient signal than common ones and stay under-trained (Zipf's law), and distinct tokens that appear in near-identical contexts (e.g. 'their'/'there', '1847'/'1851') end up with nearly indistinguishable hidden states at depth, which no Lipschitz FFN can separate. They propose re-injecting a context-free token-identity signal at every layer.

### Method
TIDE adds an EmbeddingMemory to a LLaMA-style transformer: K independent embedding tables E_k (|V| x d_b, each followed by RMSNorm) are looked up once per forward pass from the raw token indices. At every layer, a per-layer linear router takes the post-attention normalized hidden state and outputs softmax weights over the K blocks plus a parameter-free 'null bank' (a zero vector). The routed memory vector is added to the residual stream alongside the FFN output: h_l = h~_l + FFN(RMSNorm(h~_l)) + sum_k alpha_k^l M_k(v). Variants are named TIDE-KE-<size> (K = 2, 4, 8, 16, 24).

Baseline and TIDE models are trained from scratch with the same configuration (Table 7): DCLM-baseline-1.0, Llama-3.1 tokenizer (128,256 vocab), sequence length 2048, Adam (beta 0.9/0.95, wd 0.1), cosine LR 1e-4 to 1e-5 with 10k warmup, z-loss 1e-6, 400-500B tokens. Models are evaluated zero-shot on ARC-C, ARC-E, BoolQ, HellaSwag, LAMBADA, OBQA, PIQA and SciQ (normalized accuracy except BoolQ and LAMBADA), plus LAMBADA perplexity.

### Claim
At the 1B scale under the same training recipe, TIDE-8E-1B beats LLaMA-Base-1B on LAMBADA perplexity (4.89 vs. 5.19) and on the 8-task zero-shot average (63.0 vs. 61.4), and every TIDE-1B variant in Table 2 (K = 2, 8, 16, 24) improves both metrics, with K = 24 reaching 4.60 PPL and a 63.7 average.

### Claim Source
Table 2, page 10

### Metric
LAMBADA perplexity (lower is better) and mean zero-shot accuracy over 8 tasks (higher is better, %); single runs, no seeds, standard deviations or confidence intervals reported

### Comparison
TIDE-{2,8,16,24}E-1B vs. LLaMA-Base-1B trained with the same data, tokenizer and optimizer configuration (also 750M and 3B pairs with K = 8)

### Falsification Criterion
A from-scratch reimplementation of TIDE-8E-1B and the LLaMA-Base-1B baseline under matched training shows no LAMBADA perplexity improvement or a zero-shot average gain within seed-to-seed variance; or a baseline given the same extra embedding parameters matches TIDE.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1344x569 at 0x1CBD1E4F620>

### Image Kind
table

### Caption
Table 2 Benchmark results for LLaMA-Base and TIDE variants at 750M, 1B and 3B parameter scales. PPL is LAMBDA perplexity (lower is better); BoolQ and LAMBADA use accuracy; all other columns use normalized accuracy (%). Best results per scale are bolded.

### Arxiv Url
https://arxiv.org/abs/2605.06216

### Openreview Url
https://openreview.net/forum?id=PiL1EEzHt9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06216

###  Split
train

---

## Paper 328
### Arxiv Id
2605.06219

### Title
Joint Consistency: A Unified Test-Time Aggregation Framework via Energy Minimization

### Authors
['Yunzhen Yao', 'Hongye Wang', 'Yahong Wang', 'Michael Gastpar', 'Jiang Bo', 'Lie He']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Test-time aggregation produces several reasoning traces for one question and combines them into a single final answer. Common rules are majority vote over final answers (Self-Consistency), majority vote weighted by a per-trace quality score (Weighted Self-Consistency), and Best-of-N. All of these score each trace on its own. Pairwise judgments ('is response 1 better than response 2?') may be more reliable than absolute scores, but there was no principled and affordable way to combine many of them into one answer. Knockout tournaments use pairwise judgments but can drop the correct answer after a single noisy comparison.

### Method
Joint Consistency (JC) chooses one answer group by minimizing an Ising-type energy H(x) = −μ⟨h, x⟩ − xᵀJx over indicator vectors x = 1_{I_k}, where I_k is the set of traces whose final answer is a(k). The external field h_i is an LLM-judge score in {0, 0.1, ..., 1.0} for each trace, judged alone (prompt in Appendix E.1.1). The interaction matrix is J = CCᵀ with C_ij = sqrt(p(y_i ⪰ y_j) / (n_i² n_j)), where p(y_i ⪰ y_j) is the judge's stated probability that trace i is better than trace j (prompt in Appendix E.1.2) and n_i is the size of trace i's answer group. Because there are only K feasible x, the minimization is exact and takes O(K) time. To keep the cost down, pairwise judgments are made between answer groups by sampling a constant number of traces from each group, and only among the top-κ most frequent answers. With J ≡ 0, JC reduces to WSC, and with h ≡ 1 as well it reduces to Self-Consistency.

For Table 2, models in MathArena are ranked by their AIME 2025 Pass@1 and only traces from the R lowest-ranked models are kept (R ∈ {3, 5, 10, 15, 20, 30}). All other settings are the same as the MathArena-Full experiment: the judge is GPT-OSS-20B with low reasoning effort at temperature 1.0 for both h and J, results are repeated over 10 independent trials, and KT's pairwise budget is matched to the sampling budget used for J. The baselines are Pass@1, Best-of-N (highest h), Knockout Tournament, Self-Consistency and WSC.

### Claim
When aggregating MathArena traces from only the R lowest-ranked generator models, JC (GPT-OSS-20B judge) beats Weighted Self-Consistency with the same judge: 61.3±4.9 vs. 51.6±4.9 at R = 10, 80.0±4.0 vs. 68.7±4.6 at R = 15, 90.0±3.0 vs. 77.7±4.2 at R = 20, and 96.0±2.0 vs. 88.2±3.2 at R = 30.

### Claim Source
Table 2, page 9

### Metric
Final-answer accuracy (%) after aggregation, higher is better; ± is not defined in the paper (experiments are stated to be repeated over 10 independent trials)

### Comparison
JC (h + J) vs. WSC (h only, J ≡ 0), Self-Consistency, Best-of-N, Knockout Tournament and Pass@1 on the same lower-tier trace pools with the same judge

### Falsification Criterion
Re-running aggregation on the R = 10/15/20/30 lower-tier MathArena trace pools with GPT-OSS-20B as judge, JC's accuracy is within about one reported ± (roughly 4 points) of WSC's, or below it, for most of these R.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x355 at 0x1CBD1E4F740>

### Image Kind
table

### Caption
Table 2: Performance of TTA methods on traces from lower-tier models. R denotes the subset of the R lowest-ranked models whose traces are aggregated, and models are ranked by their Pass@1 accuracy on AIME 2025.

### Arxiv Url
https://arxiv.org/abs/2605.06219

### Openreview Url
https://openreview.net/forum?id=W8HVeMuJMZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06219

###  Split
train

---

## Paper 329
### Arxiv Id
2605.06258

### Title
The Weight Gram Matrix Captures Sequential Feature Linearization in Deep Networks

### Authors
['Taehun Cha', 'Daniel Beaglehole', 'Adityanarayanan Radhakrishnan', 'Donghun Lee']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
There is no general account of how hidden representations change when a deep network is trained with gradient descent. Kernel (NTK) analyses treat features as fixed, and provable feature-learning results cover only specific toy problems. The paper argues that the weight Gram matrix W^T W of each layer is the object that carries feature learning. It notes the chain-rule identity grad_h L · h^T = W^T grad_W L, which links weight gradients to feature gradients. If W^T W really carries the learning signal, then the part of the gradient that leaves W^T W unchanged should matter little for training.

### Method
Gradient whitening (Section 2, Appendix B.2): at each step the gradient G = grad_W L of each weight matrix is replaced by a 'whitened' update Delta. Delta is the smallest-norm update whose weight Gram matrix (W - gamma*Delta)^T (W - gamma*Delta) equals that of the standard GD step (W - gamma*G)^T (W - gamma*G). In other words, the component of G that only rotates W without changing W^T W is removed. In practice this is an orthogonal Procrustes problem: W+ = U V^T (W - gamma*G), where U Sigma V^T is the SVD of W (W - gamma*G)^T, and U V^T is computed with Newton-Schulz iterations as in the Muon optimizer.

Fully connected networks are trained on CIFAR-10 and CIFAR-100 for 20 epochs with SGD, once with ordinary gradients (Orig.) and once with the whitened update (Whit.). Everything else is identical, and test accuracy is reported at epochs 5/10/15/20, as mean ± std over 5 runs. Table 1 varies width {128, 256, 512} and depth {2, 3, 4}. Table 2 (single runs) varies learning rate {0.1, 0.05, 0.01, 0.005} and momentum {0.8, 0.6, 0.4, 0.2}. Figure 2 in the main text shows the same comparison on MNIST, SVHN, CIFAR-10 and CIFAR-100 with a three-layer MLP.

### Claim
On CIFAR-10 with fully connected networks trained by SGD for 20 epochs, the Gram-preserving whitened update matches or beats standard GD in test accuracy at every width and depth tested. For example, at width 256 at epoch 20 it reaches 50.93 ± 0.70% vs. 47.29 ± 1.12%, and at width 512 it reaches 52.42 ± 0.78% vs. 49.91 ± 0.35%. This means that removing the part of the gradient that leaves W^T W unchanged does not hurt training.

### Claim Source
Table 1 (Appendix B.3), page 17; main-text version in Figure 2, page 3

### Metric
Test accuracy (%) at epochs 5/10/15/20, higher is better; ± is the standard deviation over 5 runs

### Comparison
Whitened (Gram-preserving) update vs. standard SGD, same architecture, data, learning rate and number of epochs

### Falsification Criterion
On CIFAR-10 under the Table 1 setup, standard GD beats the whitened update at epoch 20 by more than the run-to-run std at any of widths 128/256/512 or depths 2/3/4. A weaker but still damaging result: the whitened update falls well below standard GD (several points) on CIFAR-10, i.e. W^T W alone does not carry the learning signal.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x427 at 0x1CBD1E4F860>

### Image Kind
table

### Caption
Table 1: Test accuracy (%) of standard GD (Orig.) and the whitened update (Whit.) for varying width and depth. We report mean ± standard deviation over 5 runs. The higher mean in each pair is in bold.

### Arxiv Url
https://arxiv.org/abs/2605.06258

### Openreview Url
https://openreview.net/forum?id=PZQcUnAHHK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06258

###  Split
train

---

## Paper 330
### Arxiv Id
2605.06288

### Title
A Topological Sorting Criterion for Random Causal Directed Acyclic Graphs

### Authors
['Alexander Reisach', 'Antoine Chambaz', 'Gilles Blanchard', 'Sebastian Weichwald']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Causal discovery algorithms are mostly evaluated on synthetic data whose DAGs are sampled as Erdős-Rényi (ER) or scale-free graphs with a random node order. Earlier work showed that such benchmarks contain artifacts (variance and R² increasing along the causal order) that simple baselines can exploit, and new data generators (iSCM, DaO, UUMC) were designed to remove them. This paper points to a different, purely topological artifact: in these random DAGs the number of 'relatives' (nodes connected through an open path) grows along the causal order, so sorting by it approximately reveals the causal order whatever the edge weights are.

### Method
Relatives of a node y are all descendants of its ancestors; for a node in a faithful linear Gaussian model these are exactly the variables marginally correlated with it. rel-SortnRegress estimates the number of relatives of each variable by counting entries of the sample correlation matrix whose absolute value exceeds the threshold for a two-sided t-test at α = 0.05, sorts variables in ascending order of that count, and then regresses each variable on its predecessors with a BIC-tuned adaptive Lasso, taking nonzero coefficients as edges (ordering-based search as in R²-SortnRegress).

Data: ER DAGs with n = 30 nodes and density parameter c ∈ {1,...,10} (about cn edges), 10 graphs per c; linear SCMs with edge weights from Unif(0.5, 1) and Gaussian noise with std from Unif(0.5, 1), transformed by the iSCM procedure (internally standardized SCMs, Ormaniec et al. 2025), m = 10,000 samples per graph. Baselines are R²-SortnRegress (CausalDisco), DAGMA (L2 loss, defaults) and FLOP (CPDAG search, penalty 2, 10 restarts; undirected edges dropped). The metric is the normalized structural intervention distance (SID) to the true DAG.

### Claim
On iSCM data from ER DAGs with n = 30 nodes, rel-SortnRegress reaches a normalized SID of about 0.08 at c = 2 and about 0.22 at c = 3, far below R²-SortnRegress (about 0.46 and 0.52) and DAGMA (about 0.7 and 0.97), and close to the CPDAG method FLOP (about 0.07 and 0.10); at c = 1 all methods are similar and for c ≥ 6 rel-SortnRegress is no better than R²-SortnRegress.

### Claim Source
Figure 3b, page 7

### Metric
Normalized structural intervention distance (SID) between estimated and true DAG, lower is better; lines are means over 10 random graphs per c with shaded bands (band definition not stated); values below are read off the plot and approximate

### Comparison
rel-SortnRegress vs. R²-SortnRegress, DAGMA and FLOP on the same iSCM-generated datasets

### Falsification Criterion
Re-running the simulation (ER DAGs, n = 30, c = 2 and 3, iSCM, m = 10,000, 10+ graphs), rel-SortnRegress's mean normalized SID is not clearly lower than R²-SortnRegress's (e.g. the gap at c = 2 is under ~0.15 or the bands overlap).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x313 at 0x1CBD1E4F8C0>

### Image Kind
figure

### Caption
Figure 3: Comparative SID (lower is better) performance of rel-SortnRegress on ER DAGs. Panels: (a) sSCM, (b) iSCM, (c) DaO, (d) UUMC.

### Arxiv Url
https://arxiv.org/abs/2605.06288

### Openreview Url
https://openreview.net/forum?id=B65Mjlgily

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06288

###  Split
train

---
