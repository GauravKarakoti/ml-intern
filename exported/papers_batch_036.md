# NeurIPS 2026 Papers — Batch 36

## Paper 351
### Arxiv Id
2605.07139

### Title
Structural Rationale Distillation via Reasoning Space Compression

### Authors
['Jialin Yang', 'Jiankun Wang', 'Jiajun Wu', 'Henry Leung', 'Jiayu Zhou', 'Steve Drew']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Distilling chain-of-thought reasoning from a large teacher LLM into a small student usually means fine-tuning the student on teacher-written rationales. The teacher's rationales for similar problems often differ a lot in structure and strategy, so the student sees many one-off solution patterns instead of a few reusable ones. The paper asks whether constraining the teacher to a small, shared set of high-level solution strategies gives more consistent supervision that small students learn from better.

### Method
D-RPC builds a 'reasoning path bank'. The teacher (GPT-5.1) labels every training question with a category and an intent. On a category-balanced 5% seed set, the teacher writes high-level reasoning paths (short ordered lists of abstract steps). Within each category, the intent strings are embedded with all-MiniLM-L6-v2 and clustered with DBSCAN (eps 0.25, min_samples 2) into canonical intents, each of which stores its observed paths. For each training question, the question embedding is matched to a canonical intent, the top-K_ret paths are retrieved by cosine similarity, and the teacher picks or refines one and writes a supervision tuple (path, detailed rationale, answer). All tuples are kept regardless of whether the answer is correct. Novel paths that reach a correct answer are buffered and periodically re-clustered into the bank.

The student is LoRA-fine-tuned (r=64, alpha=128, q/k/v/o projections, lr 1e-4, 2 epochs, effective batch 16, max length 2048) on the tuples, and the final checkpoint is evaluated with greedy decoding by exact-match accuracy. Baselines use the same teacher and the same SFT configuration: Zero-shot CoT distillation, Freeform (the teacher chooses its own step structure), SuperCorrect (hierarchical XML templates), DCoT, and SGFT.

### Claim
On MATH (5000 test problems), Qwen 3 1.7B distilled with D-RPC reaches 59.72 ± 0.39% accuracy, versus 54.91 ± 0.34% for the best baseline (DCoT), 49.21 ± 0.40% for CoT distillation and 48.09 ± 0.26% for Freeform, all using the same GPT-5.1 teacher and LoRA configuration.

### Claim Source
Table 1, page 7

### Metric
Exact-match accuracy (%), higher is better. ± is the std over 10 repeated executions with seed fixed to 42, so it captures only nondeterministic GPU variation and not variation across training seeds or teacher sampling.

### Comparison
D-RPC vs. CoT, Freeform, SuperCorrect, DCoT, SGFT distillation, all with the GPT-5.1 teacher and the same SFT/LoRA setup, Qwen 3 1.7B student, MATH test set

### Falsification Criterion
With the same teacher, student, and LoRA setup, D-RPC's MATH accuracy for Qwen 3 1.7B is not clearly above DCoT (e.g., the margin falls below about 2 points or within the spread across training seeds), or is not above CoT and Freeform.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x672 at 0x1CBD1E9CF50>

### Image Kind
table

### Caption
Table 1: Post-distillation accuracy (%) across five benchmarks and two student models. Values are mean ± std over 10 repeated executions with seed 42. Bold marks the best result per column. Shading marks D-RPC. Dashes mark inapplicable settings.

### Arxiv Url
https://arxiv.org/abs/2605.07139

### Openreview Url
https://openreview.net/forum?id=UK2XjwZOOP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07139

###  Split
train

---

## Paper 352
### Arxiv Id
2605.07157

### Title
Learned Lagrangian Models of PDEs via Euler–Lagrange Residual Minimization

### Authors
['Lyra Zhornyak', 'Eric Forgoston', 'M. Ani Hsieh']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Neural networks can learn Lagrangians or Hamiltonians of physical systems from data, but long-horizon forecasting with such learned models is usually done with a generic integrator, so small per-step errors accumulate and break energy conservation. Classical symplectic and variational integrators avoid this for known equations, but they require symbolic manipulation of the Lagrangian and, for PDEs, a fixed spatial discretization. Earlier learned variational integrators handle only ODEs, and Lagrangian Neural Networks (LNN) applied to PDEs learn a discrete Lagrangian tied to a fixed spatial stencil.

### Method
ELM (Euler–Lagrange Minimization) learns a continuous, pointwise Lagrangian density L(q, q_t, q_x) with an MLP trained to minimise the squared Euler–Lagrange residual R^2 on samples from random plane-wave superpositions, plus soft gauge constraints that fix the affine ambiguity of L (Eq. 8). For the 1D wave (q_tt = 0.05 q_xx), network C is an MLP with three hidden layers of width 400 and Softplus activations, input (q, q_t, q_x), trained for 50,000 steps on 5,000 plane-wave samples (k_bound = 4), single seed.

To integrate, each node stores Hermite degrees of freedom (q, q_t, q_x, q_tx). On local space-time patches, a monomial-basis Hermite interpolant is fit to known and unknown node states, the squared EL residual is summed over n_omega quadrature points (3 in time, 6 in space) to form a patch error J, and the new-time-step state is found by damped Newton iteration on J, swept over patches by Jacobi iteration (n_r = 3). The LNN baseline (network B) is the Cranmer et al. MLP (3 x 400, Softplus) taking a 3-node stencil of (q, q_t), trained with the original code on 1D wave trajectories (best of 200 seeds), and integrated with velocity Verlet on 100 nodes. Both are rolled out for 10,000 s from a Gaussian initial condition with periodic boundaries; the metric is final relative energy error |E_t - E_0|/E_0.

### Claim
On the 1D wave equation q_tt = 0.05 q_xx (periodic, Gaussian initial condition, 10,000 s rollout), ELM with 21 nodes and dt = 0.4 ends with 21% relative energy drift versus 680% for an LNN with 100 nodes and the same dt (235 s vs 141 s wall-clock), and ELM's drift falls to 1.9% at 51 nodes, dt = 0.1, while LNN's grows to 1,680% at dt = 0.1.

### Claim Source
Table 1, page 13 (Appendix B); same experiment shown in Figure 3b, page 7

### Metric
Final relative energy error |ΔE/E_0| after 10,000 s (lower is better); single run per configuration, no error bars or seeds reported

### Comparison
ELM (learned continuous Lagrangian density, network C, 322,801 params) at three resolutions vs. LNN (learned discrete stencil Lagrangian, network B, 324,001 params) with velocity Verlet at dt = 0.4 and dt = 0.1

### Falsification Criterion
A re-implementation of ELM on this problem gives final energy drift comparable to (within a factor of ~2 of) a comparably trained LNN at the same dt over 10,000 s, or ELM's energy drift does not decrease as resolution increases (n=21 to n=51).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x783 at 0x1CBD1E9D040>

### Image Kind
table

### Caption
Table 1: Configuration, computational cost, and final energy drift for each method in Section 4. Methods sharing a letter in the Net column use the same architecture and the same trained weights. More details on architecture and training can be found in Appendix C. Computational cost excludes JIT compilation. The double pendulum experiments run on CPU (float64) while wave experiments run on GPU (float32).

### Arxiv Url
https://arxiv.org/abs/2605.07157

### Openreview Url
https://openreview.net/forum?id=clkBSNjrrR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07157

###  Split
train

---

## Paper 353
### Arxiv Id
2605.07208

### Title
FAME: Forecasting Academic Impact via Continuous-Time Manifold Evolution

### Authors
['Jianrong Ding', 'Jianyuan Zhong', 'Zhengyan Shi', 'Qiang Xu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs are increasingly used to judge the novelty and likely impact of research ideas, but whether those judgments are right is hard to check because impact takes years to appear. The paper uses forecasting the impact of already-written arXiv papers as a checkable stand-in: models only see data up to a cutoff date and must rank later papers by how impactful they eventually became. It reports that frontier LLM judges do poorly at this, and proposes a model that uses the time evolution of research topics rather than static text alone.

### Method
Each paper is embedded with OpenAI text-embedding-3-large and assigned to a topic by KMeans. An inspiration graph is built by keeping citation pairs with embedding cosine similarity > 0.6 and a time gap > 60 days, taking the top 12 candidates per paper, and keeping only pairs that gpt-4.1-mini confirms as genuine inspiration (LLM confidence threshold 0.6). Two MLPs are trained: a mapper z_i = M_map(x_i, TimeEncode(t_i)) and a topic-spine model mu_k(t) = M_spine(E_k, TimeEncode(t)) with a learnable embedding E_k per topic. The loss is alpha*L_spine (squared L2 pull of z_i to its topic spine mu_{c_i}(t_i)) + beta*L_inspire (for each graph edge (i,j), a hinge max(0, 0.5 - cos(z_j - z_i, mu'_{c_j}(t_j))) with finite-difference momentum mu'(t) ~ mu(t) - mu(t - 0.01), plus an L2 pull term ||z_i - z_j||^2) + gamma*L_vanguard (training papers with impact at or above the median of same-topic papers within a time window get a hinge pushing cos(z_i - mu(t_i), mu'(t_i)) above a margin equal to their min-max-normalized impact; lower-impact papers are penalized by max(0, that cosine)), with alpha=1, beta=0.1, gamma=1, lr 1e-4. An unseen paper's predicted impact is cos(z_new - mu_c(t_new), mu'_c(t_new)).

The ground-truth impact weight is w_i = sum over GitHub stars, citations, influential citations and Altmetric score of log_b(a*s + 1), all collected at the end of the study. The dataset has 3,200 arXiv papers from Time Series Forecasting, Sparse Attention and Image Generation. Evaluation is an 18-month sliding window (June 2024 to November 2025): for each cutoff T, models train on papers up to T and rank the papers in the next 2-month window, scored by Spearman correlation. Baselines are XGBoost, SVR, Transformer and TGCN (on the inspiration graph) trained on the same text embeddings and labels, frontier LLMs prompted few-shot with 30 labelled hint papers, and SciJudge-4B scored by pairwise tournament.

### Claim
In the 18-month prospective sliding-window evaluation, FAME's Spearman correlation with realized impact averages 0.535, 0.513 and 0.532 over the three 6-month blocks, versus at most 0.278, 0.399 and 0.297 for the best matched ML baseline (Transformer, SVR, SVR) and at most 0.302 for any LLM or SciJudge-4B.

### Claim Source
Table 1, page 6

### Metric
Spearman rank correlation between predicted scores and ground-truth composite impact weights within each 2-month test window (higher is better); ± is std over 3 runs per month; the Avg column is the mean over 6 months with no error reported

### Comparison
FAME vs. XGBoost, SVR, Transformer, TGCN trained on the same text embeddings and labels; also vs. GPT-4.1-mini, GPT-4.1, GPT-5.2, Gemini-3-Flash/3.1-Pro, DeepSeek-V3.2 (few-shot) and SciJudge-4B

### Falsification Criterion
With the same data and windows, the best of SVR/Transformer/TGCN/XGBoost reaches a 6-month-block average Spearman within ~0.05 of FAME, or FAME's average across all 18 windows falls below ~0.45 while SVR stays around 0.3-0.4.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1011 at 0x1CBD1E9D070>

### Image Kind
table

### Caption
Table 1: Prospective forecasting performance across an 18-month sliding window evaluation from June 2024 to November 2025. Performance is measured by the Spearman rank correlation ρs between predicted and ground-truth composite impact weights. The experiments are carried out three times, and the standard deviation of the performance is reported. Best results are shown in bold.

### Arxiv Url
https://arxiv.org/abs/2605.07208

### Openreview Url
https://openreview.net/forum?id=dUYwNu0iG4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07208

###  Split
train

---

## Paper 354
### Arxiv Id
2605.07351

### Title
Disambiguating 2D-3D Correspondences in Gaussian Splatting-based Feature Fields for Visual Localization

### Authors
['Miso Lee', 'Sangeek Hyun', 'Yerim Jeon', 'Jae-Pil Heo']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Visual localization estimates the 6-DoF camera pose of a query image against a prebuilt 3D map, usually by matching 2D pixels to 3D points and solving PnP inside RANSAC. Gaussian Splatting-based feature fields (GSFFs) attach a descriptor to each 3D Gaussian so the Gaussians can be used directly as the 3D map. The strongest such direct-matching method, STDLoc, needs about two hours of per-scene feature-field training. This paper argues that photometrically trained Gaussians are a poor fit for PnP: one Gaussian covers a volume and gets matched to many pixels while being represented by a single 3D point, and these many-to-one correspondences destabilize RANSAC.

### Method
PlugGS-Loc builds a feature field from a pretrained RGB 3DGS without training. For each training view it rasterizes the Gaussians and keeps, per Gaussian, the maximum composition weight over pixels where that weight is at least τ = 0.1. A Gaussian's score is the mean of these per-view weights; following STDLoc, anchor Gaussians are sampled, their k-nearest neighbours grouped, and only the highest-scoring Gaussian per group is kept. Each kept Gaussian gets a descriptor equal to the softmax-weighted sum of the L2-normalized SuperPoint features at its strongest pixel in each view.

SplitGS-Loc first splits every Gaussian into three children along its major axis by moment matching a 1D Gaussian with a three-component mixture: weights 1/6, 2/3, 1/6, side means at ±βs with β = 1.4, and variance (1 − β²/3)s² for all components. Sampling uses the parent's averaged child score (Eq. 9) and keeps all three children of a selected parent, with twice as many anchors as PlugGS-Loc; each child gets its own aggregated descriptor. At test time SuperPoint query features are matched to the Gaussian descriptors and the pose is solved with PoseLib PnP+RANSAC, with no iterative refinement. Table 4 compares this to STDLoc's direct 2D-3D matching (its trained feature field, without the dense refinement stage) under two RANSAC iteration budgets on the five Cambridge Landmarks scenes.

### Claim
On Cambridge Landmarks with direct 2D-3D matching and no pose refinement, SplitGS-Loc gets an average median error of 8.7 cm / 0.15° vs. 11.2 cm / 0.20° for STDLoc under the default RANSAC setting (10^3-10^5 iterations), and 8.9 cm vs. 12.8 cm under the efficient setting (10^2-10^3), with fewer many-to-one PnP inputs (199 vs. 313).

### Claim Source
Table 4, page 9

### Metric
Average over the 5 Cambridge Landmarks scenes of the per-scene median translation (cm) / rotation (°) error, lower is better; also counts of many-to-one PnP inputs, final inliers, and runtime. Single run; no error bars or seeds reported.

### Comparison
SplitGS-Loc vs. STDLoc, both doing direct 2D-3D matching with the same SuperPoint features and PoseLib PnP+RANSAC under identical RANSAC min/max iteration settings

### Falsification Criterion
Re-running both pipelines on the 5 Cambridge Landmarks scenes under the default RANSAC setting, SplitGS-Loc's average median translation error is not clearly below STDLoc's (e.g. gap under ~1 cm or reversed), or SplitGS-Loc does not produce fewer many-to-one PnP inputs than STDLoc.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x327 at 0x1CBD1E9D220>

### Image Kind
table

### Caption
Table 4: PnP convergence. We investigate the correlation between PnP convergence and accuracy on Cambridge Landmarks [10], comparing STDLoc [9] and our SplitGS-Loc under efficient (a,c) and default (b,d) setting. By mitigating the pixel-Gaussian matching ambiguity, SplitGS-Loc produces fewer many-to-one inputs and more valid inliers, achieving the best accuracy with stable convergence.

### Arxiv Url
https://arxiv.org/abs/2605.07351

### Openreview Url
https://openreview.net/forum?id=SWuCpRLccL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07351

###  Split
train

---

## Paper 355
### Arxiv Id
2605.07384

### Title
StreamPhy: Streaming Inference of High-Dimensional Physical Dynamics via State Space Models

### Authors
['Panqi Chen', 'Yifan Sun', 'Shikai Fang', 'Xiao Fu', 'Lei Cheng']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Many science and engineering applications need to reconstruct a full spatiotemporal physical field (fluid velocity, ocean sound speed, active-matter concentration) from sparse, irregularly placed sensor measurements that arrive over time. Existing approaches either fit a functional tensor decomposition to a single sequence (LRTFR, CATTE, OFTD), or learn a latent diffusion model and reconstruct by posterior sampling (SDIFT). Most of them need the whole time sequence before inference, generalize poorly to new sequences, or are slow at inference. Attention-based sensor encoders (Senseiver) reconstruct each frame from its sensors directly.

### Method
StreamPhy is trained end-to-end on many records of a physical system. At each time step the set of observed (coordinate, value) pairs is encoded: each continuous coordinate is mapped per mode by a Fourier-feature MLP, concatenated with the observed value, linearly projected to D = 512, and pooled by multi-head cross-attention with a learned query (4 heads), then an MLP, giving z_t of size P = 64. A HiPPO-LegS state-space model with bilinear discretization (state size L = 32, step size from the actual time gap) updates a latent state X_t = A_bar X_{t-1} + b_bar ∘ z_t online. The decoder (FT-FiLM) produces a scale matrix Γ_t and shift β_t from [vec(X_t), z_t] by MLPs and predicts the field at any coordinate as f_φ(Γ_t u_n + β_t), where u_n is the coordinate's functional-tensor embedding. During training a random fraction (rate sampled from U[0.1, 1]) of observations is masked, and the loss is the RMSE of the full-field reconstruction, trained with Adam.

Turbulent Flow (Zenodo 14037782) uses 600 records of 48 frames x 918 irregular spatial points: 500 for training and 100 for testing, with ranks R = (64, 64). At test time a fraction ρ of points is observed at every frame, either spread uniformly or in slabs, and the full field is reconstructed. The metric is VRMSE, the RMSE divided by the standard deviation of the ground truth, averaged over 10 repeats. Baselines are LRTFR, OFTD, CATTE (per-sequence functional tensor methods), Senseiver (attention-based) and SDIFT (functional-Tucker latent diffusion), configured as in Appendix E.

### Claim
On Turbulent Flow with uniform sampling, StreamPhy (multi-head) reaches a test VRMSE of 0.0935 at ρ = 3% and 0.0696 at ρ = 5%. The best baseline, Senseiver, gets 0.2779 and 0.2361, and SDIFT gets 0.3248 and 0.2821, so StreamPhy's error is roughly 3x lower.

### Claim Source
Table 1, page 8

### Metric
VRMSE (RMSE divided by the ground-truth std; lower is better), mean over 10 repeated runs. Table 1 reports no std or confidence interval.

### Comparison
StreamPhy (MH) vs. Senseiver, SDIFT, LRTFR, OFTD and CATTE on the same Turbulent Flow test records and sampling masks

### Falsification Criterion
In a re-run on Turbulent Flow with uniform ρ = 3% and 5%, StreamPhy (MH)'s VRMSE is not clearly below Senseiver's: for example, StreamPhy is above about 0.18 at ρ = 3%, or the gap is less than 2x, or it falls within the spread across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1100x444 at 0x1CBD1E9D340>

### Image Kind
table

### Caption
Table 1: Average VRMSEs under two sampling patterns across datasets and observation ratios.

### Arxiv Url
https://arxiv.org/abs/2605.07384

### Openreview Url
https://openreview.net/forum?id=ng9cOq8Ghi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07384

###  Split
train

---

## Paper 356
### Arxiv Id
2605.07398

### Title
Exposing and Mitigating Temporal Attack in Deepfake Video Detection

### Authors
['Zheyuan Gu', 'Minghao Shao', 'Zhen Wang', 'Keyu Mao', 'Ailiang Lin', 'Shijie Zhang', 'hao jiang', 'mingyou liang', 'Mingkun Xu', 'Yusong Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Spatiotemporal deepfake video detectors (3D-CNN, recurrent and video-transformer models) reach high AUC on standard benchmarks, but they may rely on fragile statistics in the temporal frequency spectrum of facial regions rather than on the content of facial motion. Common operations such as temporal filtering, denoising and re-encoding change the amplitude of these temporal spectra, so an attacker could evade detection by reshaping the amplitude spectrum while keeping the video visually and semantically unchanged. The paper shows that suppressing single temporal frequency bands drops existing detectors' AUC by up to 41% and proposes a training method that makes the detector invariant to such amplitude changes.

### Method
Attacks and augmentation operate on per-patch temporal signals: the facial ROI of a T = 16 frame clip is split into M patches, the mean intensity of each patch over time is transformed with a 1D DFT, the amplitude spectrum is modified while the phase is kept fixed, and the clip is reconstructed with the inverse DFT (Hermitian-symmetric so the signal is real). SpInShield trains a VideoMAE V2 (ViT-B) detector on FF++ (c23). A lightweight learnable spectral adversary G_phi outputs a per-bin multiplicative amplitude modulation exp(alpha * tanh(G_phi(normalized amplitude))), with alpha = 0.6, and is trained to maximize the detector's cross-entropy plus an MMD shift between clean and perturbed features, minus a penalty keeping the mask near identity. The detector and generator are updated alternately.

The detector is a weight-sharing Siamese VideoMAE that sees the clean clip and the perturbed clip. Its loss is cross-entropy on both views, plus a symmetric KL term between the two views' class predictions (lambda_sym = 0.9), plus a domain-confusion loss: a discriminator behind a gradient reversal layer tries to tell clean from perturbed features (lambda_blind = 0.7). Only the clean branch is used at test time. Evaluation (Table 2) trains on FF++ and tests cross-dataset on CDF-v2, DFD, DeeperForensics, WildDeepfake, and DiffSwap/DaGAN sets built on FFHQ (1,000 real + 1,000 fake each), after applying one of four fixed hand-crafted amplitude attacks that were not used in training: random band masking (1-3 Tukey-tapered bands of 1-4 bins), a narrow-band notch (1-2 bins at a random non-DC, non-Nyquist bin), spectral tilt (log-amplitude + b1*w + b2*w^2, b1, b2 ~ U(-1.5, 1.5)), and Gaussian noise added to the log-amplitude.

### Claim
Trained on FF++ (c23) and tested cross-dataset under four amplitude-spectrum attacks, SpInShield reaches average AUC (over 6 test sets) of 89.35 / 90.47 / 88.47 / 87.43 (band mask / notch / tilt / noise), versus 69.07 / 71.37 / 66.64 / 63.46 for the best of 9 video-level baselines and 59.20 / 60.77 / 56.74 / 54.60 for a plain fine-tuned VideoMAE(B), an average gain of 21.30 points over the best baseline.

### Claim Source
Table 2, page 8

### Metric
Video-level AUC in % (higher is better), averaged over six cross-dataset test sets; no std or CI reported, only a marker for a two-tailed t-test (p < 0.05) against the strongest baseline on the average

### Comparison
SpInShield vs. FakeSTormer, AltFreezing, PTFD, TALL, SLF, NACO, AFW, DFD-FCG, FTCN and plain VideoMAE(B), all trained on FF++ and evaluated under the same four amplitude-spectrum attacks

### Falsification Criterion
Under any of the four attacks, a re-run SpInShield's average AUC is less than about 10 points above the best re-run baseline (e.g. SLF or PTFD), or SpInShield trained with the same recipe is not clearly more robust than the plain VideoMAE(B) fine-tuned on FF++ without the adversary and invariance losses.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x627 at 0x1CBD1E9D460>

### Image Kind
table

### Caption
Table 2: Robustness evaluation under amplitude spectrum attacks. ∗ indicates statistically significant improvements over the strongest baseline via a two-tailed t-test (p < 0.05) on the average metric.

### Arxiv Url
https://arxiv.org/abs/2605.07398

### Openreview Url
https://openreview.net/forum?id=QSc3qGboAK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07398

###  Split
train

---

## Paper 357
### Arxiv Id
2605.07461

### Title
Think-with-Rubrics: From External Evaluator to Internal Reasoning Guidance

### Authors
['Jiachen Yu', 'Zhihao Xu', 'junjie wang', 'Yujiu Yang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Rubric-as-reward RL trains LLMs on open-ended, unverifiable tasks such as instruction following by scoring each response against a list of criteria (a rubric) and using the fraction satisfied as the reward. In existing setups the rubric is used only after the response is written, as an external evaluator. This paper asks whether having the policy itself write a rubric before answering, and rewarding it for following that rubric, improves instruction following compared with the standard rubric-as-reward setup.

### Method
The policy (Qwen3-8B-Base, non-thinking mode) outputs <rubric> r̂ </rubric> then <answer> y </answer>. An SFT warm-up (5k OpenRubrics prompts, responses distilled from Gemini-2.5-Flash, 200 steps, lr 1e-5, batch 32) teaches the format. RL uses DAPO without KL on a 27k OpenRubrics split (batch 32, 8 rollouts per prompt, lr 1e-6, best at about 90 steps). The reward is R = 0.3·R_gold + 0.5·R_self + 0.2·R_fmt, where R_gold = S(y, golden rubric), R_self = S(y, self-generated rubric), and S is a weighted fraction of criteria judged 'met' (hard rules weight 2, principles weight 1) by a Qwen3-8B rubric verifier distilled from Qwen3-32B on a separate 2k OpenRubrics split. R_fmt is 1 only if both tags parse, scaled by max(0, 1 − |n(r̂) − 10|/5) for the number of rubric items.

Baselines (Rubric-as-Reward) use the same two-stage SFT + DAPO pipeline on the same data but are rewarded only with R_gold: one answers directly, the other first writes free-form step-by-step reasoning and then the answer in <answer> tags. Evaluation uses IFEval and IFBench (strict prompt- and instruction-level accuracy) and InfoBench; the Average is the mean of IFEval prompt, IFBench prompt and InfoBench.

### Claim
On Qwen3-8B-Base, Think-with-Rubrics trained with DAPO on the mixed reward reaches an average score of 57.88 (IFEval prompt-strict 65.61, IFBench prompt-strict 24.83, InfoBench 83.20), versus 54.01 (59.70, 22.11, 80.22) for the best Rubric-as-Reward baseline (SFT with free-form thinking + DAPO on golden-rubric reward), a gain of 3.87 average points and 5.91 IFEval prompt-level points.

### Claim Source
Table 1, page 6

### Metric
Strict prompt-level accuracy (%) on IFEval and IFBench, InfoBench score (%), and their mean; higher is better. Single run, no error bars or seeds reported.

### Comparison
Think-with-Rubrics + DAPO (mixed reward) vs. Rubric-as-Reward + DAPO (golden rubric reward) with direct answer and with free-form thinking, all from the same Qwen3-8B-Base, data, verifier and training pipeline

### Falsification Criterion
Re-running both pipelines under matched settings, the Think-with-Rubrics mixed-reward model does not beat the best Rubric-as-Reward + DAPO baseline on the 3-benchmark average by more than about 1 point, or its IFEval prompt-strict accuracy is not clearly higher (e.g. gap under 2 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x616 at 0x1CBD1E9D580>

### Image Kind
table

### Caption
Table 1: Main results on three instruction-following benchmarks. For IFEval and IFBench, we report both prompt-level and instruction-level scores under strict evaluation. The Average column is computed using the prompt-level scores of IFEval and IFBench together with the InfoBench score. Best results are in bold and second-best results are underlined (the same in other tables).

### Arxiv Url
https://arxiv.org/abs/2605.07461

### Openreview Url
https://openreview.net/forum?id=bJbfVJRNJX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07461

###  Split
train

---

## Paper 358
### Arxiv Id
2605.07482

### Title
SHRED: Retain-Set-Free Unlearning via Self-Distillation with Logit Demotion

### Authors
['Zizhao Hu', 'Ameya Godbole', 'Johnny Wei', 'Mohammad Rostami', 'Jesse Thomason', 'Robin Jia']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Machine unlearning for LLMs tries to remove specific memorized content (private data, copyrighted text, fictitious facts in a benchmark) from a trained model without retraining from scratch, while keeping its general abilities. Most methods (GradDiff, NPO, DPO, RMU, ...) add a 'retain set' of neighbouring data to stop the model's utility from collapsing, but a good retain set is often unavailable in practice. Methods that train on the forget set alone usually damage utility or over-forget. SHRED is a method that uses only the forget set.

### Method
SHRED is self-distillation from a frozen copy of the model to be unlearned. For each forget-set sequence, the frozen teacher gives next-token distributions p(.|x<t) at every position after a context prefix (the QA question or document prefix). Positions are sorted by the probability of the actual token, and the lowest-P fraction (default P = 50%) are 'forget positions'; the rest act as an implicit retain set. At forget positions the KL target is the teacher distribution with the memorized token's logit set to -inf (Variant A; Variant B also removes the top-0.9 nucleus), renormalised over the teacher's top-K vocabulary indices; at the other positions the target is the unmodified teacher distribution. The student (initialised from the model) is trained with one top-K KL loss summed over all positions, with no retain data.

For the claimed result: TOFU forget10 (400 fictitious-author QA pairs), Full model = Llama-3.2-1B-Instruct fine-tuned on TOFU (per Table 3), Target = model retrained without forget10. Typical SHRED setting is P = 50%, LR 1e-5, batch size 2, about 10k steps. Baselines (GradAscent, GradDiff+RT, NPO+RT, SimNPO+RT, DPO+RT, RMU+RT, CEU+RT) are re-run with the OpenUnlearning framework; +RT means the retain set is added as an NLL term. Metrics: fkm (Forget KnowMem, mean probability of the ground-truth answer on forget queries, lower is better), MU (TOFU model utility, harmonic mean of retain, real-author and world-facts sub-metrics, higher is better) and PrivLeak (MIA-based, 0 matches the retrained Target). Every method is reported at the Pareto-optimal end of its training run.

### Claim
On TOFU forget10, SHRED (no retain set) reaches forget KnowMem 0.055 with model utility 0.637 and PrivLeak -38.6, while every retain-set baseline either forgets less (DPO+RT 0.162 fkm, MU 0.606; NPO+RT 0.294, MU 0.557) or over-unlearns with |PrivLeak| > 90 (GradDiff+RT 0.000/0.625/+99.7, CEU+RT 0.002/0.630/+97.3).

### Claim Source
Table 1 (TOFU columns), page 6

### Metric
fkm (lower is better, but the retrained Target sits at 0.148), MU (higher is better; Full 0.627, Target 0.612), PrivLeak (closer to 0 is better). Single runs; no seeds, std or confidence intervals reported.

### Comparison
SHRED vs. GradAscent, GradDiff+RT, NPO+RT, SimNPO+RT, DPO+RT, RMU+RT and CEU+RT, all re-run in OpenUnlearning on the same TOFU Full model; Full and Target as reference points

### Falsification Criterion
Re-running SHRED on TOFU forget10 (P = 50%) does not reach fkm at or below the Target's 0.148 while keeping MU at or above the Target's 0.612 and |PrivLeak| <= 50; or a re-run retain-set baseline (e.g. DPO+RT or NPO+RT with tuned budget) matches SHRED on all three of fkm, MU and PrivLeak.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x883 at 0x1CBD1E9D6A0>

### Image Kind
table

### Caption
Table 1: Main results. Metrics unified across benchmarks: fkm = forget set knowledge-memorization probe; fvm = forget verbatim-memorization ROUGE; rkm = retain set knowledge-memorization; MU = model utility. PrivLeak is the MIA-based privacy-leak score; → 0 matches the retrained oracle Target, large |·| signals detectable departure (negative = under-unlearning, positive = over-unlearning). N/A = not applicable (DPO requires Q/A preference pairs unavailable for free-form pretraining benchmarks; RWKU lacks a retrained oracle). Coloring uses Target τf, τu and Full forget Ff as references: Blue = real win on that axis (forget: 0.3τf ≤ v ≤ 1.5τf and companion utility ≥ 0.6τu; utility: v ≥ 0.99τu and companion forget ≤ 1.5τf; PrivLeak: |v| ≤ 50). Red = the value looks competitive in isolation but the companion metric reveals a problem (forget: severe over-unlearning v < 0.3τf or utility collapse vu < 0.5τu; utility: v ≥ 0.97τu but forget stayed near Full vf ≥ 0.6Ff with vf > 1.3τf; PrivLeak: |v| ≥ 90). RWKU has no Target so coloring uses Full as the reference instead.

### Arxiv Url
https://arxiv.org/abs/2605.07482

### Openreview Url
https://openreview.net/forum?id=WRwsWAq0SG

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07482

###  Split
train

---

## Paper 359
### Arxiv Id
2605.07537

### Title
Multi-Environment POMDPs with Finite-Horizon Objectives

### Authors
['Léonard Brice', 'Filip Cano', 'Krishnendu Chatterjee', 'Thomas Henzinger', 'Stefanie Muroya']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
A POMDP is a sequential decision problem where an agent acts in a stochastic environment but only receives partial observations of the state. In a multi-environment POMDP (MEPOMDP) the initial state is additionally unknown and chosen adversarially from a finite set, so the agent must find one policy that is good against every possible start. Computing the optimal finite-horizon value is PSPACE-complete, and the only previous tool (Bovy et al., NeurIPS 2025) targets the infinite-horizon discounted case, so finite-horizon instances on standard benchmarks have been slow or unsolvable within an hour.

### Method
Algorithm 3 computes, bottom-up over the horizon, the set of multi-expected payoff vectors (one coordinate per initial state) achievable by deterministic policies from each multi-belief. For each action and each observation it recursively builds the frontier for horizon ℓ − 1 from the updated multi-belief, combines one point per observation via the Bellman update, and prunes every point that is Pareto-dominated by another. The optimal value is then read from the convex hull of the final frontier (randomising over deterministic policies), i.e. checking whether Conv(X^k) intersects [λ, ∞)^n.

Benchmarks: RockSample RS_{m,g,t} (m×m grid, g good of t rocks, initial states = all good/bad assignments, as in Bovy et al.), Robot Navigation RN_{map,d} (CIT/MIT/Pentagon/SUNYSB maps, 2 initial states within distance d of the goal, 28 observations), and Identification Friend-or-Foe IFF_{d1,d2,v1,v2} (3 initial states). The baseline is Bovy et al.'s own tool. Both are run on an Intel Xeon E5-2680 v3 with 16 GB RAM and a 3600 s timeout; wall-clock time to solve is reported for each (model, horizon k).

### Claim
On finite-horizon MEPOMDP benchmarks, Algorithm 3 is much faster than the tool of Bovy et al. [1]: e.g. RS_{3,1,3} (n=3, k=3) 0.058 s vs. 2.43 s, IFF_{1,3,0,2} (k=3) 0.61 s vs. 213.5 s, RN_{CIT,3} (k=2) 0.022 s vs. 304.2 s, and it solves RS_{4,1,2} (k=7, 154 s), RS_{3,4,7} (|S|=574, n=35, k=5, 784 s) and RN_{MIT,3} (k=5, 70 s) where [1] times out at 3600 s.

### Claim Source
Table 1 and Table 2, page 9 (full results in Tables 3-14, Appendix F.4, pages 18-24)

### Metric
Wall-clock solve time in seconds, lower is better; TO = timeout at 3600 s; single runs, no error bars

### Comparison
Algorithm 3 (ours) vs. the MEPOMDP solver of Bovy et al. (NeurIPS 2025) on the same instances, horizon and hardware

### Falsification Criterion
With both tools run on the same hardware with a 3600 s timeout, the baseline solves the instances listed as TO (e.g. RS_{3,1,3} at k=4, RS_{3,2,7} at k=5) within the timeout while Algorithm 3 does not, or Algorithm 3 is not at least ~10x faster on the small instances where both finish (e.g. RS_{3,1,3} k=3, IFF_{1,3,0,2} k=3, RN_{CIT,3} k=2); or the two tools return different optimal values.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x300 at 0x1CBD1E9D700>

### Image Kind
table

### Caption
Table 1: Rock Sampling. Table 2: Robot Navigation and Identification.

### Arxiv Url
https://arxiv.org/abs/2605.07537

### Openreview Url
https://openreview.net/forum?id=34zwwAq9bJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07537

###  Split
train

---

## Paper 360
### Arxiv Id
2605.07565

### Title
Ensemble Distributionally Robust Bayesian Optimisation

### Authors
['Tigran Ramazyan', 'Denis Derkach']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In contextual Bayesian optimisation the objective f(x, c) depends on a design x chosen by the learner and on a random context c drawn from an unknown distribution P, and the goal is to maximise the expected value E_{c~P}[f(x, c)]. Because P has to be estimated from the contexts observed so far, optimising against this estimate can pick poor designs. Distributionally robust BO (DRBO) guards against this by optimising against the worst distribution in an ambiguity set around the estimate. Existing DRBO methods either discretise the context space, which scales poorly, or use a single GP surrogate, which can be fragile on highly non-convex objectives.

### Method
EDRBO fits an ensemble of M = 4 Gaussian processes on (x, c, y) data, using Squared Exponential, Rational Quadratic, Matérn-3/2 and Matérn-5/2 kernels. The ensemble prediction is the Wasserstein barycentre of the per-GP posteriors: the mean of the GP means mu_t and the mean of the GP standard deviations sigma_t. A per-point radius eps_hat_t(x, c) is the largest 2-Wasserstein distance between any single GP posterior and the barycentre, sqrt((mu_m - mu_t)^2 + (sigma_m - sigma_t)^2). Using a Wasserstein-DRO Lipschitz regulariser, the robust acquisition becomes x_t = argmax_x E_{c~Q_t}[mu_t(x,c) + beta_t sigma_t(x,c) + eps_hat_t(x,c)/sqrt(2)], where Q_t is the empirical distribution of the contexts observed so far. The learner then observes c_t ~ P and y_t = f(x_t, c_t) + noise.

Baselines (UCB, SBO-KDE, DRBO-KDE, DRBO-MMD, DRBO-MMD Minmax, StableOpt, WDRBO, ERBO) are adapted from the WDRBO / SBO-KDE code, all on BoTorch with a single RBF-kernel GP. Each method runs 200 iterations (5 of them initial points) on each of 9 problems with 10 random seeds. The metric is final cumulative expected regret, sum_t (E_P[f(x*, c)] - E_P[f(x_t, c)]). Ackley: x in [0,1]^2, c ~ N(0.5, 0.2^2) clipped to [0,1]. Newsvendor: f(x,c) = 9 min{x,c} + max{0, x-c} - 5x, with c drawn from a Burr XII distribution (alpha=2, beta=20) clipped to [0,1].

### Claim
After 200 iterations, EDRBO has lower final cumulative regret than all 8 baselines on Ackley (273.96 ± 62.91 vs. 453.82 ± 127.19 for the best baseline, ERBO) and on Newsvendor (8.03 ± 1.46 vs. 13.54 ± 2.63 for the best baseline, SBO-KDE).

### Claim Source
Table 1, page 8

### Metric
Final cumulative expected regret after 200 iterations (lower is better); ± is the standard deviation over 10 random seeds

### Comparison
EDRBO (4-kernel GP ensemble) vs. UCB, SBO-KDE, DRBO-KDE, DRBO-MMD, DRBO-MMD Minmax, StableOpt, WDRBO, ERBO (single RBF GP), same benchmarks, budget and seeds

### Falsification Criterion
Over 10 seeds on Ackley or Newsvendor, some baseline (in particular ERBO, SBO-KDE or WDRBO) reaches a mean final cumulative regret within one std of EDRBO's or below it; equivalently, EDRBO's Ackley mean is not clearly below about 450, or its Newsvendor mean is not clearly below about 13.5.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x641 at 0x1CBD1E9D7F0>

### Image Kind
table

### Caption
Table 1: Mean ± standard deviation of final cumulative regret across all experiments. The best and the second best results per experiment are in bold and underlined, respectively. The Average rank is computed over all experiments.

### Arxiv Url
https://arxiv.org/abs/2605.07565

### Openreview Url
https://openreview.net/forum?id=qzmJlrajPM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.07565

###  Split
train

---
