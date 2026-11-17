# NeurIPS 2026 Papers — Batch 104

## Paper 1031
### Arxiv Id
2611.12016

### Title
Speculative Self-Distillation enables Efficient Knowledge Internalization

### Authors
['Shayan Talaei', 'Agam Bhatia', 'Arshia Soltani Moakhar', 'Jonas Hübotter', 'Amin Saberi', 'Azalia Mirhoseini']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Self-distillation is used to put new knowledge (private documents, post-cutoff facts, domain skills) into a language model's weights. The same model acts as teacher when given the source material in context, and the student, without that context, is trained to match the teacher's next-token distributions. Off-policy self-distillation trains on teacher-generated rollouts. It learns fast but trains on states the student will not visit at test time, and it plateaus lower. On-policy self-distillation (SDFT) trains on student-generated rollouts. It reaches higher accuracy, but needs many more supervised tokens, because the teacher has little to correct once the student's rollout drifts into generic text.

### Method
All methods minimise the same per-token loss: the forward KL from teacher πT(·|x, C, y<t) to student πθ(·|x, y<t), averaged over every response position, where C is the privileged context. The teacher uses the frozen initial weights, with an optional EMA. The methods differ only in the rollout policy. Off-policy uses teacher rollouts, trained with either cross-entropy (SFT) or forward KL (FKL), and the figure shows the better of the two. On-policy (SDFT) uses student rollouts. SSD lets the student generate by default, but at each position where a switching divergence between the teacher's and student's next-token distributions exceeds a threshold τ, the teacher samples that token instead. The loss is still applied at every position, whichever model emitted the token.

Setup for the claim: student and teacher are both Qwen3-4B-Instruct-2507. The Science Q&A task is SciKnowEval Chemistry Level-3 multiple choice (2674 train / 507 test questions, <answer>X</answer> format), with a 1024-token generation cap and greedy evaluation. Training uses AdamW, LR 5e-5, batch size 8 for every method, a cosine schedule, and rollouts at temperature 1.0 and top-k 20. The selected SSD switch on Science Q&A is reverse KL with τ = 1.0. Training runs 4 epochs for SSD and 8 for on-policy. Supervised tokens count every response position that receives the loss, summed over training, and a reused off-policy target counts on every pass.

### Claim
On Science Q&A (SciKnowEval Chemistry-L3) with Qwen3-4B-Instruct-2507, SSD reaches the on-policy (SDFT) peak test accuracy of about 65% after about 3.1M supervised tokens, versus about 10.1M for on-policy (69% fewer, accuracy +0.15 points), and it plateaus about 10 points above the best off-policy baseline (~55%).

### Claim Source
Figure 4 (right panel, Science Q&A), page 6; also Table 1 (Qwen3-4B row), page 7

### Metric
Held-out test accuracy (%) versus cumulative supervised tokens, higher accuracy at fewer tokens is better. Curves are means over 3 training seeds, and shading is ±1 sample std. Values are read off the plot and are approximate. The 69% and +0.15 figures come from the text. Table 1 reports 95% CIs at the final evaluation.

### Comparison
SSD vs. on-policy self-distillation (SDFT) vs. the best of off-policy SFT/FKL, with the same model, data, loss, batch size and hyperparameter search

### Falsification Criterion
In a three-seed rerun, SSD needs more than about 50% of on-policy's supervised tokens to reach on-policy's peak accuracy, or SSD's plateau is not clearly above the off-policy ceiling (the ±1 std bands overlap).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x672 at 0x1CBE0162C00>

### Image Kind
figure

### Caption
Figure 4: SSD approaches or exceeds the on-policy plateau with a fraction of the supervised tokens. Test accuracy versus cumulative supervised tokens on Company Memo (left), Wikipedia (middle), and Science Q&A (right). Each curve is the mean over three independent training seeds; shading is ±1 sample standard deviation. Each panel compares the stronger off-policy baseline (SFT or FKL), the on-policy baseline (SDFT), and SSD. Arrows show the reduction in supervised tokens from the highest-accuracy on-policy point to the first SSD point that reaches that accuracy. For Company Memo, we use SSD's highest-accuracy point instead.

### Arxiv Url
https://arxiv.org/abs/2611.12016

### Openreview Url
https://openreview.net/forum?id=6DlaA6eBt7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.12016

###  Split
train

---

## Paper 1032
### Arxiv Id
2611.12060

### Title
COMPASS: Composable Policy-Amortized Structured Search for LLM-Based Optimization Modeling

### Authors
['Nguyen Le Minh Hoang', 'Van D Cuong', 'Bui Trong Duc', 'Huynh Thi Thanh Binh']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs can translate natural-language optimization problems (e.g. production planning, routing, scheduling) into solver code such as Gurobi programs, but they often pick the wrong formulation. Structured-retrieval methods such as OptiTree improve accuracy by retrieving modeling templates from a hierarchical taxonomy, but their traversal rules are fixed or driven by an LLM at inference time, so retrieval does not improve from past successes and failures. This paper asks whether template retrieval can instead be learned as a policy from solver-execution and judge feedback.

### Method
COMPASS stores optimization templates in a directed acyclic graph: internal nodes are modeling families (routing, scheduling, ...) and leaves are executable Gurobi templates, each with text metadata. Problems and nodes are embedded with all-MiniLM-L6-v2 (384-d); a node embedding is projected to 64-d with a ReLU layer, concatenated with the problem embedding, and an MLP (width 256) outputs Q(x, e_v). At inference, beam search (K = 2) descends from the root, scoring each child by Q + λ·ℓ(c, p) with λ = 0.3, where ℓ ∈ [0, 1] is an LLM-assigned compatibility score; the retrieved leaf templates are merged and given to the generator LLM, which writes solver code that is executed.

Q is trained by DQN-style TD learning (Huber loss, γ = 0.95, prioritized replay, target network, 2 passes) on 1,731 OR-Instruct training problems, with terminal reward R = 0.3·R_judge (LLM structural-match score) + 0.7·R_exec (1 if the benchmark checker accepts the solver output). Guarded DAG expansion lets the LLM add new templates after repeated training failures. The DAG-Greedy baseline uses the same DAG, template library, DeepSeek-V3 generator and executor, but traverses greedily using only the LLM prior ℓ (no learned Q). Metric: exact accuracy, i.e. the generated program executes and its objective/solution is accepted by the benchmark checker.

### Claim
With DeepSeek-V3 as generator and the same template DAG, COMPASS's learned traversal reaches 61.6% exact accuracy on MAMO-Complex (211 problems) vs. 54.5% for DAG-Greedy (+7.1 points; 17 discordant wins vs. 2 losses, McNemar p < 0.001), and 85.9% vs. 82.4% on MAMO-Easy (652 problems; 33 wins vs. 10 losses, p < 0.001).

### Claim Source
Table 3, page 7 (paired McNemar counts in Table 4, page 8)

### Metric
Exact accuracy (%), higher is better: program executes and the checker accepts the solution. Single run per setting, no error bars or seeds; significance is given only as exact-binomial McNemar tests on discordant pairs for the MAMO splits.

### Comparison
COMPASS (learned Q + λ·LLM prior, beam K = 2) vs. DAG-Greedy (greedy traversal using only the LLM prior) with identical DAG, templates, DeepSeek-V3 generator and executor

### Falsification Criterion
Re-running both retrieval policies over the same DAG and generator, COMPASS's MAMO-Complex accuracy is not clearly above DAG-Greedy's (e.g. gap under ~3 points, or a McNemar test on discordant pairs gives p > 0.05); MAMO-Easy gain disappearing would also count against the claim.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x180 at 0x1CBE0162CF0>

### Image Kind
table

### Caption
Table 3: Accuracy (%) comparison between COMPASS and DAG-Greedy using DeepSeek-V3.

### Arxiv Url
https://arxiv.org/abs/2611.12060

### Openreview Url
https://openreview.net/forum?id=jF68qSbugj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.12060

###  Split
train

---

## Paper 1033
### Arxiv Id
2611.12527

### Title
WaveGen: Truly End-to-End Waveform Generation via Internal Spectral Trajectory Learning

### Authors
['Sang-Hoon Lee', 'Ha-Yeong Choi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Most zero-shot text-to-speech (TTS) systems are multi-stage. They generate an intermediate representation (codec tokens, a Mel-spectrogram or a VAE latent) and then convert it to audio with a separately trained decoder or vocoder, often with GAN training and with external aligners or pretrained text encoders. Fully end-to-end text-to-waveform models are simpler, but they have been hard to train: raw 24 kHz audio has very high temporal resolution, so the model struggles to learn the alignment between text and speech. The paper asks whether a single conditional flow-matching (CFM) model can generate waveforms directly from text, without a codec, vocoder, duration predictor, SSL features or adversarial losses.

### Method
WaveGen reshapes 24 kHz audio into 100 Hz frames (240 samples per frame) and trains a DiT with CFM and masked infilling for prompted zero-shot TTS. Text conditioning is average-pooled text embeddings upsampled to the speech length (as in ZipVoice), so there is no external text encoder or duration predictor. Spectral Forcing is the key component. Alongside the noisy waveform, the model also receives a noisy low-resolution Mel-spectrogram of the same audio and is trained to denoise both jointly: they are concatenated into shared DiT blocks (14) that feed two disentangled DiT heads, one per representation. The model predicts clean targets (x-prediction), but the loss is computed in velocity space (v-loss), plus a multi-scale energy-normalized spectral v-loss on the waveform (weight 0.1). The spectral-trajectory loss has weight 0.1.

Table 4 ablates Spectral Forcing on the small model (WaveGen-S, 113M params), trained on LibriTTS (utterances of 12 s or less, about 0.5k hours) for 1.1M steps, batch size 128, AdamW at lr 1e-4. Inference uses an Euler sampler with NFE 32 and CFG 2. It compares no Spectral Forcing (waveform trajectory only) with Mel-spectrogram Spectral Forcing at 256/128/80/64/32 bins and linear-spectrogram forcing. Zero-shot results are evaluated on Seed-TTS-Eval English (Seed-en): WER with Whisper-large-v3, SIM as the WavLM-large speaker-verification cosine similarity to the prompt, and DNSMOS.

### Claim
For a 113M end-to-end waveform CFM TTS model trained on LibriTTS for 1.1M steps, removing Spectral Forcing makes the model fail to align text and speech (Seed-en WER 123.67, SIM 0.19, DNSMOS 3.20). Jointly generating a 64-bin Mel trajectory gives WER 4.96, SIM 0.47 and DNSMOS 3.72.

### Claim Source
Table 4, page 7

### Metric
WER % (lower is better), SIM speaker cosine similarity (higher is better), DNSMOS (higher is better) on Seed-en; single run, no error bars reported

### Comparison
WaveGen-S with no Spectral Forcing vs. WaveGen-S with Mel-spectrogram Spectral Forcing (64 bins, the adopted setting), same architecture, data, steps and sampling. The No-SF row's numbers are identical to Table 7's x-pred/v-loss/no-SF row, which is trained without the multi-scale spectral v-loss, so the 64-bin row (which uses it) may differ from No SF by that loss term too; Table 7's 123.67 vs. 5.57 is the strictly loss-matched pair. Additional Mel bin counts (256, 128, 80, 32) and linear-spectrogram forcing (diverges to NaN)

### Falsification Criterion
With the same architecture, data and training budget, the no-Spectral-Forcing model reaches an intelligible WER (e.g. under about 20%), or the 64-bin Mel Spectral Forcing model fails to bring WER down to a low single-digit value (e.g. stays above about 15%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=605x341 at 0x1CBE0162EA0>

### Image Kind
table

### Caption
Table 4: Comparison of Spectral Forcing

### Arxiv Url
https://arxiv.org/abs/2611.12527

### Openreview Url
https://openreview.net/forum?id=U9I8LBgt7t

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.12527

###  Split
train

---

## Paper 1034
### Arxiv Id
2611.12603

### Title
Direct Conditioning of Audio Diffusion Transformers on fMRI Reveals Cortical Contributions to Sound Reconstruction

### Authors
['Matteo Ciferri', 'Tonio Weidler', 'Matteo Ferrante', 'Nicola Toschi', 'Elia Formisano']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Reconstructing heard sounds from fMRI is much harder than reconstructing images. Existing brain-to-audio pipelines are two-stage: they first regress brain activity onto a fixed stimulus embedding (CLAP, YamNet, text embeddings) and then use that predicted embedding to drive a generative model. This intermediate embedding can act as an information bottleneck and drop stimulus-specific spectrotemporal detail. Recent vision work instead conditions the generator directly on brain activity, but audio diffusion transformers such as Stable Audio only accept text conditioning through cross-attention, so the idea has not been carried over to audio.

### Method
Data: 7T fMRI from Santoro et al. (2017) / Giordano et al. (2023). Five participants heard 288 one-second natural sounds from six categories, split into four sets of 72 for 4-fold cross-validation (train on 3 sets, test on 1). Each sound gets one ridge-estimated beta per voxel. Six bilateral auditory ROIs are used (HG, PT, PP, pSTG, mSTG, aSTG). In each ROI the 1024 most responsive voxels are kept, ranked by a YamNet ridge encoding model fit on the training split only. Participants are pooled, so each input is a 6x1024 matrix.

MAAS: a region-specific linear projection maps each ROI to 768-d. A one-layer transformer decoder with Q=16 learned queries and ROI position embeddings turns these into brain tokens. The tokens enter Stable Audio Open's DiT through a parallel cross-attention branch with its own key/value projections, scaled by a learnable lambda; RoPE is not applied to brain keys and the GQA heads are replicated. The text prompt is empty during training and testing. The VAE and most of the DiT are frozen; the adapter and the DiT cross-attention keys, values and layer norms are trained with a Min-SNR-weighted v-prediction MSE (AdamW, lr 1e-4, batch 64, 60 epochs, CFG dropout 0.05, guidance scale 3). Two-stage baseline ('Two-stage fMRI-to-latent', described in the text as Brain-to-text): ridge regression predicts flan-T5 embeddings of the sound captions from brain activity, and the predicted sequence conditions the same DiT. Evaluation is on the 72 held-out sounds per fold, aggregated over folds and participants. The metric is pairwise identification accuracy as in Park et al. (2025), alongside CLAP similarity, Mel-SSIM and log-mel distance.

### Claim
On held-out sounds from the 7T dataset (4-fold CV, 5 participants), MAAS reaches 85.4 ± 4.2% pairwise identification accuracy, versus 70.1 ± 5.9% for the two-stage fMRI-to-latent (ridge to flan-T5 embedding) baseline on the same Stable Audio backbone.

### Claim Source
Table 1, page 7

### Metric
Pairwise identification accuracy (%), higher is better, chance 50%. The paper does not say what ± is over; Table 2's caption calls the same 85.4 ± 4.2 value 'mean ± SD', presumably over folds and/or participants. No significance test is given for Table 1.

### Comparison
MAAS (adapter + cross-attention fine-tuning, empty text prompt) vs. the two-stage fMRI-to-latent baseline. Other brain-conditioned ablations in the table: MAAS without backbone fine-tuning (73.1%), Brain-plus-empty (63.1%), Brain-only (58.3%).

### Falsification Criterion
A re-run under the same data, folds and backbone in which MAAS's pairwise identification accuracy is not clearly above the two-stage ridge-to-T5 baseline (e.g. a gap of less than about one SD, ~5 points), or in which the baseline matches or beats MAAS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x483 at 0x1CBE0162F00>

### Image Kind
table

### Caption
Table 1: Reconstruction performance. Higher is better for CLAP similarity, pairwise identification (ID) accuracy, and Mel-SSIM; lower is better for log-mel distance. Caption-based conditions use ground-truth test captions.

### Arxiv Url
https://arxiv.org/abs/2611.12603

### Openreview Url
https://openreview.net/forum?id=OlCa72ym7P

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.12603

###  Split
train

---

## Paper 1035
### Arxiv Id
2611.12713

### Title
Hidden Tails: Certifying Tail-Risk Claims under Selective Labels

### Authors
['El Mustapha Mansouri']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
When historical decisions decide which outcomes get recorded (for example, repayment is only seen for loans that were issued), a predictor's largest errors can sit among the hidden cases. Population tail risk, measured as conditional value-at-risk (CVaR, the average loss in the worst (1-alpha) fraction of cases), is then only partially identified: even infinite historical data leaves a range of compatible risks. If more hidden outcomes can be recovered, for example through record linkage or audits, the practical question is which hidden labels to recover so that this range shrinks as much as possible for a given cost.

### Method
Hidden outcomes are restricted by a sensitivity parameter Gamma: hidden-to-observed outcome odds at the same covariates lie within [1/Gamma, Gamma]. For binary outcomes and bounded loss, sharp lower and upper CVaR bounds are minimizations over a cutoff eta of eta + E[excess loss]/beta, where hidden cases get the smallest or largest allowed expected excess loss. At a fixed predictor f and cutoff eta, the gap between the upper and lower objectives decomposes across cases. Each hidden case contributes its tail identification value (TIV), proportional to s_Gamma(x) * |d_{f,eta}(x)| / beta. Here s_Gamma is the width of the allowed hidden-outcome probability interval (computed from the fitted observed-outcome probability p1), and d is the change in excess loss (loss minus eta, floored at 0) when the label flips from 0 to 1. Revealing hidden labels in decreasing order of TIV per unit cost is the minimum-cost allocation (fractional knapsack).

Experiment (Section 6.4, Appendix D.6): the 53,367 mature issued 2012 LendingClub loans with known repayment. 20 outcome-dependent masks are applied with true sensitivity Gamma0 = 3, leaving about 45% of labels observed. The predictor is gradient boosting with five-fold cross-fitting, Brier loss, alpha = .95, assumed Gamma = 3, and unit cost per hidden label. Fixed protocol: the predictor, nuisance fits and upper-endpoint-minimizing threshold are frozen. Eight batches of 2% of the initially hidden pool are revealed (about 16% in total), and the remaining fixed-threshold gap is reported as a percentage reduction from round zero within each mask. Sequential protocol: an 80/20 split is made, the predictor is retrained and TIV is recomputed after each batch, and the retained plug-in interval width is reported on the training pool. Baselines are random, lowest estimated revelation propensity, predicted loss, predictive uncertainty and sensitivity width.

### Claim
On masked LendingClub issued loans (gradient boosting, alpha = .95, Gamma = 3, 20 masks), revealing about 16% of hidden labels ranked by TIV removes a median 61% of the estimated fixed-threshold CVaR gap. The best baseline, random acquisition, removes 16%, and the other baselines remove at most 9%. With sequential retraining, the median final interval width is .035 for TIV vs .067 for random.

### Claim Source
Table 5, page 38 (also Figure 4, page 10; Table 6, page 39)

### Metric
Fixed protocol: median over 20 masks of the within-mask percentage reduction of the estimated fixed-threshold gap (higher is better). Sequential protocol: median over 20 runs of the estimated retained-sensitivity interval width (lower is better). Table 5 gives no error bars. Table 6 adds that TIV has lower width than random in all 20 paired runs (median paired difference -.0332).

### Comparison
TIV-per-label-cost acquisition vs. random, lowest revelation propensity, predicted loss, predictive uncertainty and sensitivity-width acquisition, all at the same label budget of about 16%

### Falsification Criterion
Under the same masking and fixed protocol, the median gap reduction from TIV at a 16% budget is not clearly above random's (for example, under 2x random's reduction, or about 30% or less). Or, in the sequential protocol, TIV's final width is not lower than random's in most paired masks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x400 at 0x1CBE0162FF0>

### Image Kind
table

### Caption
Table 5: Complete fixed and sequential audit comparison at the nominal 16% budget. Fixed reductions are medians of within-mask percentage reductions; estimated sequential widths are medians across the 20 runs. Integer rounding gives actual median budget fractions of 16.013% of the fixed initial hidden pool and 16.018% of the sequential initial hidden training pool.

### Arxiv Url
https://arxiv.org/abs/2611.12713

### Openreview Url
https://openreview.net/forum?id=FnMwOr3VoG

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.12713

###  Split
train

---

## Paper 1036
### Arxiv Id
2611.12769

### Title
Learning Rate Decay Can Exponentially Accelerate SGD for Global Optimization of Nonconvex Functions

### Authors
['Guneykan Ozgul', 'Dylan Herman', 'Junhyung Lyle Kim', 'Shree H Sureshbabu', 'Shouvanik Chakrabarti']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
SGD with injected or minibatch noise can escape local minima, but for fixed step size η the expected time to reach the global minimum of a landscape with constant-height barriers scales as exp(Θ(E/η)) (Azizian et al. 2025). With η = O(ε/d), small enough for ε-accuracy, this is exponential in dimension. Practitioners routinely decay the learning rate, yet whether decay gives a provable asymptotic advantage for global nonconvex optimization was open. The paper proves that for block-separable functions (e.g. multi-well potentials, Rastrigin) SGD with arithmetic learning-rate decay reaches an ε-optimal point in poly(d, 1/ε) gradient queries, whereas any fixed η = O(ε/d) needs exp(Ω(d)), and it checks this separation numerically.

### Method
Both algorithms use x_{k+1} = x_k − η_k ∇f(x_k) + η_k Z_k with Z_k ~ N(0, I_d) (the same η scales gradient and noise). Runs start at X0 = c_f·1_d + 0.05ξ, ξ ~ N(0, I_d), near the spurious local minimum (c_f ≈ 0.9510504 for Rastrigin, ≈ 0.9601496 for the double wells), and stop as soon as ||x − x*||_∞ < δ (δ = 0.3 for Rastrigin, 0.5 for the double wells); the recorded quantity is the number of updates. Test functions: separable double-well Σ[(x_i² − 1)² + 0.3x_i], Soft Rastrigin Ad + Σ[x_i² − A cos(2πx_i)] with A = 1, and a non-separable coupled double-well.

Annealed SGD uses M arithmetic levels η_j = η0 + j/(M−1)(η_end − η0), each held for N_p updates. For Rastrigin: η0 = 0.10, η_end = 0.064/[1 + (d−1)/200], M = max(3d, 15), N_p = 20, plus up to max(2000, 1000d) extra updates at the last level with η_j ≥ 0.065 and 20⌈max(1000, 50d)/20⌉ extra updates at the final rate if not yet converged. Fixed-step-size SGD uses the annealed schedule's terminal rate η_end throughout, capped at 10^9 updates. Ten trials per method and dimension d ∈ {1, 5, 10, ..., 35}; the median number of updates is plotted with IQR error bars.

### Claim
On Soft Rastrigin (A = 1), started near a spurious minimum, the median number of updates to reach ||x − x*||_∞ < 0.3 grows roughly exponentially (fit ∝ e^{0.23d}) for fixed-step SGD, reaching about 3×10^6 at d = 35, but only polynomially (fit ∝ d^{1.6}) for arithmetically annealed SGD, about 1.5×10^3 at d = 35; the same exponential-vs-polynomial pattern appears for the separable double-well (e^{0.34d} vs d^{2.4}).

### Claim Source
Figure 3 (bottom row), page 9

### Metric
Median number of SGD updates until ||x − x*||_∞ < δ, lower is better; error bars are the interquartile range over 10 runs; values below are read off a log-scale plot and approximate

### Comparison
Annealed SGD (arithmetic learning-rate decay) vs. fixed-step-size SGD at the annealed schedule's terminal rate, same noise model, initialization and stopping rule

### Falsification Criterion
Re-running Soft Rastrigin with the Appendix E settings, fixed-step SGD's median iteration count does not grow roughly exponentially with d (e.g. it is within about 10x of annealed SGD at d = 20-35), or annealed SGD's median grows faster than a low-degree polynomial over d = 1-35.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x755 at 0x1CBE01630E0>

### Image Kind
figure

### Caption
Figure 3: Median number of iterations to convergence as a function of dimension d for fixed-rate SGD (blue) and annealed SGD (orange), both with h_k = η_k. Error bars show the interquartile range over 10 runs. Dashed curves are descriptive fits; the coupled annealed power-law fit is weak.

### Arxiv Url
https://arxiv.org/abs/2611.12769

### Openreview Url
https://openreview.net/forum?id=m0MNdJBi8K

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.12769

###  Split
train

---

## Paper 1037
### Arxiv Id
2611.12901

### Title
Rethinking in Spikes: Mitigating Hallucinations in MDLMs with Step-Aware Decoding

### Authors
['Zhongxing Xu', 'Zhonghua Wang', 'Zhe Qian', 'Shiyan Su', 'Ming Hu', 'Xiaocheng Zou', 'Wei Feng', 'MINGQUAN LIN', 'Yuyin Zhou', 'Yifan Peng', 'Hamid Rezatofighi', 'Zongyuan Ge']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multimodal diffusion language models (MDLMs) such as LLaDA-V and Dream-VL produce text by starting from an all-[MASK] sequence and, over T denoising steps, predicting every masked position in parallel and committing a subset of the predictions as discrete tokens. Like autoregressive VLMs they hallucinate content that is not in the image. Most inference-time work on diffusion LMs targets speed (caching, step scheduling), and quality-oriented decoders (re-masking, continuous token representations) treat all denoising steps alike. The paper observes that the mean entropy over masked positions falls over the course of denoising but has occasional local 'entropy spikes', and that tokens committed at those steps account for most hallucinated tokens.

### Method
StepRefine is a training-free change to decoding. At each step t it computes the mean Shannon entropy H_t of the predicted distributions over the masked positions and the change dH_t = H_t - H_{t+1}. A step is flagged as an entropy spike if dH_t > mu_t + sigma_t, where mu_t and sigma_t are the mean and std of the previous w = 16 stepwise changes. Ordinary steps use standard greedy prediction plus low-confidence remasking.

At a spike step the model does not commit tokens straight away. It replaces the [MASK] embedding at each masked position with the probability-weighted average of token embeddings, E_{v~p}[e(v)], runs another forward pass, and repeats until the mean KL divergence between consecutive distributions over masked positions falls below epsilon = 0.01. It then decodes and remasks from the refined distribution. Each extra forward pass is charged against the step budget (the next step index becomes t-1-k), so the total number of forward passes is unchanged. All main experiments use generation length L = 256, T = 256 steps and low-confidence remasking. The baseline ('Base') is the same model with the same settings and no refinement.

### Claim
On LLaDA-V-8B with L = 256, T = 256 and low-confidence remasking, StepRefine raises POPE (random split) accuracy from 89.6 to 91.5 (+1.9) and MathVision accuracy from 25.6 to 29.1 (+3.5) compared with standard decoding at the same forward-pass budget; on Dream-VL-7B the same comparison gives 82.6 to 85.7 on POPE-R and 26.7 to 30.9 on MathVision.

### Claim Source
Table 1, page 6

### Metric
accuracy (%) on POPE random split (~3,000 yes/no questions) and MathVision (3,040 problems), higher is better; single run, no error bars reported (binomial SE is about 0.5-0.8 points at these sizes)

### Comparison
StepRefine vs. Base decoding (same model, same L, T, remasking strategy, same total number of forward passes) on LLaDA-V-8B and Dream-VL-7B; Table 1 also lists CoTA, ReMix and WINO for LLaDA-V-8B

### Falsification Criterion
With matched decoding settings, StepRefine's accuracy gain over Base on LLaDA-V-8B is below about 1 point (within roughly two binomial SEs) on POPE-R or on MathVision, or is negative.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1005 at 0x1CBE01632C0>

### Image Kind
table

### Caption
Table 1: Benchmark results of StepRefine with different MDLMs across four benchmark categories. Scores are reported for MMHalu (0-6) and Bingo (1-5); accuracy is reported for all other benchmarks.

### Arxiv Url
https://arxiv.org/abs/2611.12901

### Openreview Url
https://openreview.net/forum?id=NS7JAOxOVv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.12901

###  Split
train

---

## Paper 1038
### Arxiv Id
2611.12937

### Title
Tracing Psychometric Inference in Large Language Models

### Authors
['Chih-Hao Hsu', 'Feng-Chun B Chou', 'Pin-Hao A Chen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLMs prompted with a person's answers on one questionnaire can predict that person's answers on other questionnaires, and the predicted cross-scale correlations resemble (and often exaggerate) those in human survey data. It is unclear whether this reflects internal representations of psychological constructs organised like the human trait structure, or only output-level pattern matching. The paper uses 7 scales (114 items, 16 subscales) answered by N = 272 Taiwanese university students as the human reference and compares it with behaviour and internal activations of 14 Llama 3 and Qwen 2.5 variants (0.5B-14B, base and instruct).

### Method
Contrastive directions (Section 4.1, App. J): for each of the 16 subscales, a 'mega-prompt' lists all 114 items of the 7 scales (Traditional Chinese wording) with responses; in the high condition the target subscale's items are set to the scale maximum, in the low condition to the minimum, and all other items are randomized independently per replication. The prompt is followed by one of 20 open-ended Traditional Chinese probe questions (not questionnaire items); the model generates up to 128 tokens and the mean residual-stream activation over the generated tokens is recorded at candidate mid-to-late layers. With 10 random backgrounds x 20 probe questions per condition (16 x 2 x 10 x 20 = 6,400 generations per model), the direction for subscale k is mean(high) - mean(low). Raw-text prompts are used (no chat template) for both base and instruct models.

Geometry score: the 16 x 16 matrix of pairwise cosine similarities between directions is compared with the 16 x 16 human subscale correlation matrix (computed over the 272 participants) by a Mantel test (10,000 permutations); the reported number is the Mantel r. The layer is selected post hoc per model by this metric (Qwen 14B Instruct: layer 36 of 48, candidates {16, 20, 24, 28, 32, 36}).

### Claim
With identical contrastive-direction extraction, Qwen2.5-14B-Instruct's 16 subscale directions align with the human subscale correlation matrix at Mantel r = 0.66 (95% interval [0.567, 0.747]), whereas Qwen2.5-14B Base gives r = 0.13; likewise Llama 3 8B Instruct r = 0.37 vs. Llama 3 8B Base r = -0.06, and all seven base variants have r <= 0.14.

### Claim Source
Figure 3, page 5 (values stated in Section 4.2 text); 95% interval from Table 3, page 14

### Metric
Mantel r between contrastive-direction cosine-similarity matrix and human 16 x 16 subscale correlation matrix (higher = more aligned); Qwen 14B Instruct interval resamples matrix pairs (descriptive, pairs are dependent); no interval or seeds reported for the base models or the Llama pair

### Comparison
Instruct vs. base variant of the same model at the same size (Qwen2.5 14B; Llama 3 8B), same prompts, same extraction procedure

### Falsification Criterion
Re-running the contrastive extraction on Qwen2.5-14B Base and Instruct (scanning the same candidate layers for both), the best-layer Mantel r of the Instruct model does not exceed that of the Base model by a clear margin (e.g. Instruct below ~0.45 or Base above ~0.35), or the Instruct r falls outside its reported interval [0.567, 0.747].

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x480 at 0x1CBE01633E0>

### Image Kind
figure

### Caption
Figure 3: Representational psychometric geometry across 14 variants. Mantel r between contrastive-direction cosine similarity and the human subscale correlation matrix, as a function of model size. This assay detects its strongest human alignment in the tested Qwen 7B/14B and Llama 8B instruct variants; low direction reliability limits interpretation of small-model estimates.

### Arxiv Url
https://arxiv.org/abs/2611.12937

### Openreview Url
https://openreview.net/forum?id=urjQ6t9arH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.12937

###  Split
train

---

## Paper 1039
### Arxiv Id
2611.13150

### Title
VIGOR: Benchmarking Visual Rationale Correctness in Multimodal Large Language Models

### Authors
['Yanlin Chen', 'Tang Li', 'Xi Peng']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Multimodal LLMs are usually scored on whether their answers are correct, not on whether the image evidence they used supports what they say. A model can mention 'traffic lights' correctly while its internal attention sits on the wrong region. Existing grounding datasets mostly cover objects, parts and referring expressions, so they cannot score lower-level concepts (colors, edges, textures, shapes) or higher-level ones (actions, spatial relations). VIGOR provides pixel-level evidence masks for concepts at four levels (primitive, intermediate, object, scene) so that a model's internal visual rationale for each concept it processes can be scored against ground truth.

### Method
VIGOR has 1,000 images (drawn from COCO / LVIS / PACO / Visual Genome-type sources), 3,011 concepts and 31,433 masks. 18,038 masks are reused from source annotations and 13,395 are generated by proposal tools (SAM3, Grounded-SAM, CLIPSeg, CLIP-CAM, attention ensembles), then kept only when at least 2 of 3 MLLM verifiers select them. To avoid confounds from what each model chooses to mention, every image gets one fixed caption, written by gpt-5.4 to contain all annotated concepts, and all models are run on the same image-caption pair.

For each concept, the rationale map is the attention from the concept's caption tokens to the image tokens, averaged over matched tokens, all layers and all heads. It is reshaped to the visual-token grid, upsampled to image resolution and normalized to [0, 1]. Pixel-level AP ranks GT-mask pixels against background. Pointing Accuracy checks whether the argmax pixel falls inside the mask. Both are averaged over all (image, concept) pairs. The random baseline draws maps uniformly from [0, 1]. Appendix C.4 repeats the evaluation with GradCAM and LogitLens rationale maps in place of attention.

### Claim
On VIGOR with the fixed-caption protocol, concept-token attention rationales from InternVL3.5-8B reach an overall AP of 30.6 and Pointing Accuracy of 38.2. This is far above a uniform-random map (5.8 / 5.7) but far from full alignment, and no evaluated model (1B-38B, 4 families) exceeds 31.2 AP or 38.7 Pointing. For the same model, attention clearly beats GradCAM (16.3 / 19.6) and LogitLens (13.9 / 16.5).

### Claim Source
Table 2, page 6 (GradCAM and LogitLens comparisons: Tables 10 and 11, page 31)

### Metric
Pixel-level Average Precision and Pointing Accuracy (%) between rationale map and GT rationale mask, higher is better, averaged over all image-concept pairs; no ± reported (single deterministic evaluation)

### Comparison
Attention-based rationale of InternVL3.5-8B (and the other 25 models) vs. a random rationale map; secondarily, attention vs. GradCAM vs. LogitLens rationale extraction on the same model

### Falsification Criterion
Re-running the released evaluation for InternVL3.5-8B gives an overall AP outside about 26-35 or a Pointing Accuracy outside about 34-43. Also refuted if GradCAM or LogitLens on the same model matches or beats attention AP, or if a re-run model in Table 2 reaches above ~40 AP.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x872 at 0x1CBE0163500>

### Image Kind
table

### Caption
Table 2: Main results on VIGOR benchmark. We report AP and Pointing Accuracy for overall grounding and for primitive, intermediate, object, and scene-level concepts. The best performing model in each column is bolded and the second best in underlined.

### Arxiv Url
https://arxiv.org/abs/2611.13150

### Openreview Url
https://openreview.net/forum?id=xlHEXHYvlZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.13150

###  Split
train

---

## Paper 1040
### Arxiv Id
2611.13324

### Title
Robust Flow Matching under Target Corruption and Label Noise

### Authors
['Mert Can Kurucu', 'Erik Englesson', 'Hossein Azizpour']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Flow Matching (FM) trains a generative model by regressing a neural vector field onto velocity targets along paths from noise to data, with a squared loss. Like any least-squares regression, it is sensitive to outliers: if a fraction of the training targets are corrupted (for example off-manifold samples or noisy images), the learned model reproduces them. Generic robust-regression fixes (L1/Huber losses, mixture-model reweighting such as DeepGUM) do not use the time structure of FM, where a corrupted endpoint displaces the interpolation state by t times the corruption, so corruption should be most visible at late FM times.

### Method
FM-TRS (Temporal Residual Score) keeps one score per training sample: an exponential moving average (decay 0.99 in 2D) of that sample's squared FM residual ||v_theta(x_t, t) - (x1 - x0)||^2, computed at FM times drawn from the late-biased density pi(t) = 2t (t = sqrt(U(0,1))). The same sampled time and residual are used for the training loss. After a warmup of 25% of training (weights = 1), each sample's loss is multiplied by w_i = sigmoid(-(S_i - q)/tau), where q is the 70th percentile of the current score buffer and tau in {0.001, 0.01}.

2D setup: a spirals dataset plus extra corrupted samples equal to 20% of the clean set, drawn from a Gaussian blob N(mu, 0.3^2 I) placed at distance 4.0 from the clean centroid. Model: 4-layer MLP, width 256, SiLU, 64-dim sinusoidal time embedding; Adam, lr 1e-3, batch 4096; Euler sampling with 20 steps. Evaluation: W2, MMD and Coverage between 50,000 generated samples and the clean spirals distribution. Baselines share the backbone and only change the robustness mechanism: OT-FM, OT-FM with L1 or Huber (delta=1) loss, FM-DeepGUM (Gaussian-uniform mixture weights on EMA residual scores), and TRS with uniform instead of late-biased time sampling.

### Claim
On 2D spirals with 20% off-manifold Gaussian-blob target corruption, FM-TRS (tau=0.01) reaches W2 0.434 ± 0.011 and MMD 0.048 ± 0.007, versus 0.727 ± 0.018 / 0.129 ± 0.007 for FM-DeepGUM and 1.199 ± 0.097 / 0.279 ± 0.033 for standard OT-FM.

### Claim Source
Table 1, page 8

### Metric
Wasserstein-2 distance and MMD to the clean distribution (lower is better), Coverage (higher is better); mean ± std over 3 seeds

### Comparison
FM-TRS (late-biased time sampling, tau 0.001/0.01) vs. OT-FM, OT-FM (L1), OT-FM (Huber), FM-DeepGUM, and FM-TRS with uniform time sampling, same MLP and training budget

### Falsification Criterion
Under the same corruption setup, FM-TRS's W2 is not clearly below FM-DeepGUM's (e.g. within one seed std, or not at least ~25% lower), or not substantially below OT-FM's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x333 at 0x1CBE0163560>

### Image Kind
table

### Caption
Table 1: 2D target corruption results for spirals. FM-TRS improves over robust-regression baselines under off-manifold target corruption. "Uniform" denotes TRS scoring with uniform rather than late-biased time sampling, and bold numbers indicate the best performance in each column.

### Arxiv Url
https://arxiv.org/abs/2611.13324

### Openreview Url
https://openreview.net/forum?id=IjeT9T6KVY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.13324

###  Split
train

---
