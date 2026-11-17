# NeurIPS 2026 Papers — Batch 54

## Paper 531
### Arxiv Id
2605.23019

### Title
PACE: Two-Timescale Self-Evolution for Small Language Model Agents

### Authors
['Chen Ling', 'Pei Chen', 'Xiangchen Guan', 'Jiaming Qu', 'Shayan Ali Akbar', 'Madhu Gopinathan', 'Erwin Cornejo']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Agents built on language models usually need people to hand-tune prompts, output parsers, validators and retry logic. Self-evolving agents automate this by having the model revise its own prompt or code from execution feedback, but most such frameworks assume a frontier model that can reliably diagnose failures and judge its own edits. This paper asks whether a frozen small language model (4B-14B parameters, no weight updates, no stronger teacher) can improve its own agent pipeline, and argues that prompt edits (cheap, stable, but they saturate) and control-logic edits (powerful, but SLM-written code often regresses) should be scheduled and gated differently.

### Method
An agent is a pair (P, C): textual prompt artifacts P and an executable Python solver function C (sampling, parsing, verification, repair, retry). The same frozen SLM is both the task model inside the solver and the controller that proposes edits. PACE first runs prompt evolution with C fixed: candidates come from handcrafted mutations (role, reasoning directives, temperature), failure-guided reflection, and crossover; they are scored on training mini-batches, kept on an accuracy-vs-token-cost Pareto front, and the best one on validation is kept. When validation improvement from a prompt round falls to ε = 0.01 or below, the controller summarizes recent failures and proposes a bounded free-form edit to the solver function (e.g. 3-way sampling with majority vote and a verification call on MMLU). A candidate solver is committed only if it beats the current one by more than δ = 0.02 on a freshly sampled validation subset from the training pool; after an accepted edit, prompt evolution restarts. Runs are capped at 20 outer steps.

Each benchmark task is a single-module DSPy ChainOfThought program served via vLLM. MMLU uses 200 training and 800 held-out test questions (letter-match accuracy). Baselines on the same splits: Vanilla (task prompt, T = 0.2), +PE (prompt evolution to convergence, no solver edits), +CE (solver edits allowed from the start, no dedicated prompt phase), GEPA and MIPROv2 (DSPy, auto="medium"), Gödel Agent and ACE. Each configuration is run 10 times with different random seeds; mean ± std is reported.

### Claim
With frozen Qwen3.5-9B on a fixed 800-question MMLU test subset, PACE reaches 0.889 ± 0.007 accuracy versus 0.835 ± 0.019 for control-logic-only evolution (+CE), 0.835 ± 0.024 for Gödel Agent, 0.832 ± 0.007 for prompt-only evolution (+PE) and 0.832 ± 0.006 for GEPA (vanilla 0.818).

### Claim Source
Table 6, page 15 (means also in Table 1, page 7)

### Metric
MMLU letter-match accuracy on the held-out 800-question test subset, higher is better; ± is standard deviation over runs (Section 4.1 says 10 independent runs with different random seeds; the Table 6 caption says only 'multiple runs', and Appendix A.1 says 'All experiments use seed 0')

### Comparison
PACE vs. +CE, +PE, Gödel Agent, GEPA, MIPROv2, ACE and Vanilla, all with frozen Qwen3.5-9B and identical train/test splits

### Falsification Criterion
Reimplementing PACE and the +PE/+CE ablations with Qwen3.5-9B on MMLU (200 train / 800 test, ≤20 evolution steps, several seeds), PACE's mean test accuracy is not clearly above the best of +PE and +CE (e.g. a gap under ~2 points, or within one std of the runs), or PACE does not exceed ~0.86.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x861 at 0x1CBD1F591F0>

### Image Kind
table

### Caption
Table 6: Performance comparison across SLM backbones. CE denotes control-logic evolution only, PE denotes prompt evolution only, and PACE denotes the full two-timescale framework. Results are reported as mean ± standard deviation over multiple runs. Best result per backbone is bolded.

### Arxiv Url
https://arxiv.org/abs/2605.23019

### Openreview Url
https://openreview.net/forum?id=oJZW5RKOB4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23019

###  Split
train

---

## Paper 532
### Arxiv Id
2605.23070

### Title
Flow Mismatching: Unsupervised Anomaly Detection via Velocity Discrepancies in Flow Matching Models

### Authors
['Shengzhe Chen', 'Mehrdad Moradi', 'Kamran Paynabar', 'Hao Yan']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Industrial visual anomaly detection must find and localize rare, varied manufacturing defects using a training set that contains only normal images. Reconstruction-based detectors (autoencoders, GANs, diffusion and flow models) flag pixels where a 'normalized' reconstruction differs from the input, but generative models can also reconstruct plausible defects, weakening the signal; feature-based detectors need memory banks or pretrained feature extractors. Flow matching learns a velocity field that transports Gaussian noise to the normal-image distribution, which raises the question of whether that field can be queried directly, without reconstruction, to reveal anomalies.

### Method
A class-conditional attention U-Net (64 base channels) is trained with the standard conditional flow-matching objective on normal MVTec-AD training images at 128x128 (2,000 epochs, StableAdamW, lr 1e-4, batch 32). At test time, for an image y, K = 10 Gaussian sources x0^k are drawn and the affine paths x_t = (1 - t) x0^k + t y are evaluated at T = 10 interior times t = j/(T+1). At each pixel i the per-path squared discrepancy Z_t^k(i) = ||v_theta(x_t^k, t)(i) - (y - x0^k)(i)||^2 (norm over RGB) is computed, the K paths are aggregated by the minimum, and the heatmap is H(i) = (1/T) sum_t t^2 min_k Z_t^k(i), followed by Gaussian smoothing (sigma = 4 on MVTec). The image score is max_i H(i) plus the mean of the top 1% of H. This is KT = 100 forward passes per image, with no ODE integration or backpropagation.

ReconFlow, the key matched baseline, uses the same trained checkpoint but makes an explicit reconstruction: it noises y to t_init = 0.5 with a Gaussian source, integrates the learned ODE to t = 1 with T = 10 steps to obtain y_hat, uses the squared pixel residual ||y - y_hat||^2 as the heatmap, and takes the pixel-wise minimum over K = 10 sources. Other flow-matching baselines (Reflect, TCCM, WT-Flow, D-Flow) are re-implemented on the same U-Net backbone and protocol. Metrics are image- and pixel-level AUROC, AP, F1-max and pixel AUPRO, averaged over the 15 MVTec-AD categories.

### Claim
On MVTec-AD (128x128, same trained flow-matching U-Net), Flow Mismatching beats the reconstruction-style ReconFlow on all seven metrics, e.g. image AUROC 98.7 vs. 96.6, pixel AP 67.5 vs. 61.2 and AUPRO 91.9 vs. 87.2, and beats every other flow-matching baseline re-run on the same backbone.

### Claim Source
Table 2, page 10

### Metric
Mean over 15 MVTec-AD categories of image AUROC/AP/F1-max and pixel AUROC/AP/F1-max/AUPRO (%, higher is better). Table 2 has no error bars; Appendix D.3 (Table 9) reports test-time std over 15 inference seeds with a fixed checkpoint (e.g. I-AUROC 98.60 ± 0.05, P-AP 67.39 ± 0.06, AUPRO 92.03 ± 0.20). No variance over training seeds is reported.

### Comparison
Flow Mismatching vs. ReconFlow (same checkpoint, reconstruction-residual inference) and vs. D-Flow, Reflect, TCCM, WT-Flow (RGB and WRN) adapted to the same U-Net and protocol

### Falsification Criterion
Training a class-conditional flow-matching U-Net on MVTec-AD normal images and scoring the test set with both procedures, Flow Mismatching does not beat ReconFlow on the same checkpoint by a clear margin, e.g. the pixel-AP gap is under ~2 points or the image-AUROC gap is under ~0.5 points, or ReconFlow wins on most of the seven metrics.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1033x466 at 0x1CBD1F593A0>

### Image Kind
table

### Caption
Table 2: Comparison of flow-matching-based anomaly detection methods on MVTec-AD.

### Arxiv Url
https://arxiv.org/abs/2605.23070

### Openreview Url
https://openreview.net/forum?id=uo8TtP3G5g

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23070

###  Split
train

---

## Paper 533
### Arxiv Id
2605.23200

### Title
Adaptive Mass-Segmented KV Compression for Long-Context Reasoning

### Authors
['Junzhe Yang', 'Xiaoyu Shen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reasoning LLMs generate long chains of thought, so the KV cache grows linearly during decoding and memory traffic dominates latency. Decoding-time KV compression periodically evicts cached tokens to keep a fixed budget, usually by scoring each token (attention, expected attention, key geometry, redundancy) and keeping a global or per-head Top-k. The authors argue that global Top-k tends to evict whole contiguous stretches of intermediate reasoning ('Region Wipe-out'), which causes the model to drift from the problem, overturn correct intermediate results, or fall into repetition loops under tight budgets.

### Method
AMS (Adaptive Mass-Segmented) is a training-free wrapper around an existing token scorer. At each compression event (every I=512 generated tokens), for each layer and KV head, it turns recent-window attention usage (last W=128 queries, 1D-average-pooled) into a normalized 'quality mass' over cached positions, optionally mixed with an EMA credit of past mass (lambda=0.9, beta=0.9). It cuts the sequence where the cumulative mass crosses multiples of Delta=0.1, then splits/merges segments to lengths in [16, 256]. Each segment gets a minimum quota q_min=1 plus a share of the remaining budget proportional to its mass. The base scorer (TOVA or expected attention) then picks the top-q_i tokens inside each segment; 4 sink tokens and a recent suffix are always kept, and the result is trimmed/backfilled to exactly T_keep and gathered into a compact cache.

Evaluation uses DeepSeek-R1-Distill-Qwen-7B on MATH500 (pass@1, one fixed seed), implemented in KVPress v0.4.0. All methods share the same per-layer cache cap T_keep in {256, 512, 1024}, the same compression interval (512), prompts, sink/recent rules and decoding settings; only the token-retention policy changes. AMS-TOVA is compared with TOVA (same scorer, global selection), and AMS-Expected with AdaKV-ExpE2 (head-adaptive allocation with the expected-attention scorer, mask-based) and the other baselines.

### Claim
On MATH500 with DeepSeek-R1-Distill-Qwen-7B at a per-layer KV budget T_keep=256, AMS-Expected reaches 48.6% pass@1 versus 32.6% for AdaKV-ExpE2 (same expected-attention scorer) and 37.2% for the best other baselines in Table 1 (ChunkKV-Expected, R-KV); AMS-TOVA reaches 36.4% versus 29.2% for plain TOVA.

### Claim Source
Table 1, page 7

### Metric
Pass@1 accuracy (%) on MATH500 (500 problems), higher is better. Single run with a fixed random seed; no error bars or seed variation reported.

### Comparison
AMS-Expected vs. AdaKV-ExpE2, ChunkKV-Expected, R-KV, RPC, PyramidKV, StreamingLLM, KeyDiff; AMS-TOVA vs. TOVA; all at T_keep=256, interval 512, same backbone and prompts. Uncompressed Full KV = 52.8%.

### Falsification Criterion
Under the same budget and schedule, AMS-Expected fails to beat the best Table 1 baseline (37.2%) by a clear margin (e.g. lands within a few points of it), or AMS-TOVA does not clearly beat TOVA at T_keep=256; ideally checked over several seeds/samples to see whether the gap exceeds run-to-run variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x772 at 0x1CBD1F594C0>

### Image Kind
table

### Caption
Table 1: Pass@1 accuracy (%) under decoding-time KV compression with per-layer effective cache length T_keep ∈ {256, 512, 1024}. Baselines are grouped by their underlying compression paradigm. AMS-TOVA uses TOVA as the base scorer, while AMS-Expected uses the expected-attention scorer. We discuss their absolute improvements over the corresponding baselines in the main text. Additional plug-in results with other scorers are provided in Table 5. AMS variants are placed immediately below their corresponding base scorers for paired visual comparison. Bold numbers denote the best compressed result in each column.

### Arxiv Url
https://arxiv.org/abs/2605.23200

### Openreview Url
https://openreview.net/forum?id=M9KP5PrKtK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23200

###  Split
train

---

## Paper 534
### Arxiv Id
2605.23231

### Title
Beyond Normal References: Discriminative Few-Shot Anomaly Detection

### Authors
['Huan Wang', 'Jun Shen', 'Jun Yan', 'Guansong Pang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Few-shot anomaly detection (FSAD) aims to flag defective or abnormal images (and localize the anomaly) using only a handful of reference images from the target dataset. 'Generalist' FSAD methods train one detector on an auxiliary dataset and apply it to new datasets by comparing each query against a few normal reference images, without retraining. In practice a few confirmed anomalous examples are often also available (e.g., flagged defects), but normal-only methods cannot use them. Naively matching queries against such anomalous references risks overfitting to the specific anomaly types that were seen and failing on new ones.

### Method
IDEAL uses a frozen DINOv2 ViT-S/14 encoder on 448x448 images to get patch features for the query, the L1 normal references and the L2 anomalous references (with anomaly masks). A Normal Variation Eraser computes residuals between each anomalous-reference patch and its nearest normal-reference patch, then removes the component lying in a local PCA subspace (top r = 4 components) of its k = 12 nearest normal patches (scaled by alpha = 0.8). An Intrinsic Deviation Encoder (cross-attention from M = 45 learnable vectors to the masked anomalous patches, then an FFN) learns 'intrinsic deviation vectors', with a loss that encourages discriminability and orthogonality. The patch anomaly score averages (a) how well the query's denoised deviation is preserved after projection onto the deviation vectors and (b) the cosine distance to the nearest normal reference patch. The image score is the mean of the top 1% of patch scores. Only the IDE is trained (Focal + Dice + BCE + dual loss, 20 epochs, AdamW lr 1e-3, batch 16).

Evaluation is cross-dataset: the model is trained on MVTecAD and tested on the other datasets, and trained on VisA when testing on MVTecAD. For each target dataset one fixed reference set is drawn: L1 normal images plus L2 anomalous images from one randomly chosen anomaly type. In the 'Hard' setting, test samples of that anomaly type are removed, so every test anomaly is unseen. The baseline NAGL (which also uses normal + anomalous references) is re-run with the same DINOv2 ViT-S/14 backbone, 448x448 input and fixed-reference protocol.

### Claim
In the hard (unseen-anomaly-only) setting on MPDD (trained on MVTecAD) with 1 normal + 1 anomalous reference, IDEAL reaches 74.5 image-level / 97.2 pixel-level AUROC vs. 63.7 / 91.8 for NAGL. The lead holds at N2A1 (77.0 vs. 71.7), N4A1 (84.3 vs. 75.8) and N8A4 (84.9 vs. 76.6) image AUROC. On MVTecAD, IDEAL's image-AUROC lead over NAGL is 1.4-2.7 points.

### Claim Source
Table 2, page 8

### Metric
Image-level and pixel-level AUROC (%), higher is better; reported as the average of three independent runs, with no std or other error bars given. Arrows show the drop relative to the general setting (Table 1).

### Comparison
IDEAL vs. NAGL (both using fixed normal + anomalous references, same backbone) in the hard setting on MVTecAD and MPDD under N1A1, N2A1, N4A1, N8A4.

### Falsification Criterion
Re-running both methods on MPDD in the hard setting (N1A1, references fixed from one randomly chosen anomaly type, that type removed from the test set), averaged over several reference draws/seeds, IDEAL's image AUROC is not clearly above NAGL's (e.g. a gap under ~3 points or within run-to-run spread), or NAGL does not degrade relative to the general setting while IDEAL does.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=680x355 at 0x1CBD1F59610>

### Image Kind
table

### Caption
Table 2: Comparison results (Hard) with AUROC on MVTecAD and MPDD, together with task difficulty values (purple) that measures a seen-to-unseen anomaly similarity.

### Arxiv Url
https://arxiv.org/abs/2605.23231

### Openreview Url
https://openreview.net/forum?id=MZQzx0Papt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23231

###  Split
train

---

## Paper 535
### Arxiv Id
2605.23522

### Title
PRECISE: SDE-Consistent Stochastic Sampling for RL Post-Training of Flow-Matching Models

### Authors
['Bo Peng', 'Tao Huang', 'Weijie Kong', 'Junzhe Li', 'Yue Wu', 'Qi Tian', 'Jiangfeng Xiong', 'Jian-Wei Zhang', 'Liefeng Bo', 'Zhao Zhong']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Online RL post-training (GRPO-style) of flow-matching image generators needs a stochastic policy, so the deterministic reverse ODE is replaced by a reverse-time SDE. RL rollouts use few denoising steps (6-30) to save compute, so how this SDE is discretized matters. The Euler–Maruyama step used by Flow-GRPO and Dance-GRPO holds the velocity and score fixed within a step and ignores how the newly injected noise changes them. This adds extra noise at coarse step sizes and pushes the model off the trajectories it was trained on, which hurts sample quality and reward optimization.

### Method
PRECISE writes the reverse SDE in terms of the clean-latent posterior mean ẑ0(t)=E[z0|zt] and assumes that ẑ0 stays constant over one reverse step (Assumption 4.2). The SDE is then linear and has an exact closed-form transition: z_{t'} = (1−t')ẑ0(t) + t'·ρ·ε̂(t) + t'·sqrt(1−ρ²)·w, where ρ(t',t) = (t'(1−t)/(t(1−t')))^{η²/2} under the exploration schedule ε_t = η·sqrt(t/(1−t)). Here ε̂(t) = (zt − (1−t)ẑ0)/t, and ẑ0 is the model's clean-latent prediction. Euler–Maruyama instead takes one step z + (−u_t + ½ε_t²∇log p_t)Δt + ε_t√Δt·w with the velocity and score held fixed.

Diagnostic (Appendix A.3): SD3.5-M, the 10-NFE anchors of the training scheduler, η = 1.5, no CFG, eight held-out PickScore prompts with one noise realization each. A reference path integrates the reverse SDE (Eq. 4) with 400 Euler–Maruyama substeps per coarse step and re-evaluates the model at every substep. At each coarse anchor t_i, both one-step branches start from the reference state and use the reference's fine-grid Gaussian increments (Euler sums them; PRECISE uses the weighted sum implied by its exact transition). The error E_i is the per-coordinate RMS distance between the branch's z(t_{i+1}) and the reference's. The eight interior steps i=1..8 are reported; the entrance step at t=1 and the terminal step are excluded.

### Claim
On SD3.5-M at 10-NFE anchors with η = 1.5, one PRECISE step has a mean one-step RMS error to a 400-substep reverse-SDE reference of 0.0480 ± 0.0082, versus 0.4854 ± 0.0065 for one Euler–Maruyama step on the same SDE (mean PRECISE/Euler ratio 0.1117 ± 0.0240). PRECISE is closer to the reference on all 64 trajectory–step pairs.

### Claim Source
Table 5, page 16 (Appendix A.3); summarized in Figure 2 and Section 4.4, page 6

### Metric
Per-coordinate RMS distance between the one-step branch output and the fine-grid reference state at t_{i+1} (lower is better). ± is the sample standard deviation over 8 trajectories (prompts); the 'Mean over i' row first averages the 8 interior steps within each trajectory.

### Comparison
PRECISE frozen-posterior-mean exact transition vs. one-step Euler–Maruyama (velocity and score frozen) on the same SDE (η = 1.5), with the same starting state and shared Gaussian innovations

### Falsification Criterion
With the same protocol, the mean PRECISE/Euler error ratio is not clearly below 1 (e.g. above ~0.5), or Euler is closer to the reference on a substantial fraction of the 64 trajectory–step pairs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1363x383 at 0x1CBD1F59790>

### Image Kind
table

### Caption
Table 5: Direct diagnostics of the frozen posterior-mean closure on SD3.5-M (10-NFE anchors, η = 1.5, eight trajectories). Entries are mean±standard deviation over trajectories.

### Arxiv Url
https://arxiv.org/abs/2605.23522

### Openreview Url
https://openreview.net/forum?id=GDousLQnYE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23522

###  Split
train

---

## Paper 536
### Arxiv Id
2605.23591

### Title
Asymmetric Scaling Laws from Sparse Features

### Authors
['John Sous', 'Michael Winer']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural scaling laws describe how test loss falls as a power law in model size N and dataset size D. Solvable models (random features on Gaussian data with power-law covariance, e.g. Maloney et al. 2022) predict the same exponent for N and D, while empirical LLM fits suggest the two exponents can differ. This paper proposes that sparse input activations (rare but informative coordinates that most training examples never activate) break that symmetry: rare coordinates that never appear in the training set cannot be learned, so data becomes a bottleneck that model size cannot fix.

### Method
Inputs x in R^M have independent coordinates: coordinate j is zero with probability 1 - j^-(alpha1+1) and otherwise ±j^-(alpha2+1)/2, so Var(x_j) = j^-(alpha1+alpha2+2). Features are phi = u x with a frozen random u in R^{N x M}, u_ij ~ N(0, 1/N); the target is y = w^T x with w_j ~ N(0,1); the readout theta is the minimum-norm least-squares solution (pseudoinverse, float64, rtol 1e-10). Theory predicts alpha_N = alpha1 + alpha2 + 1 and, for alpha1 > 0, alpha_D = (alpha1 + alpha2 + 1)/(alpha1 + 1). With (alpha1, alpha2) = (1.0, 0.3) this gives alpha_N = 2.30 and alpha_D = 1.15.

The dense baseline uses Gaussian inputs with Var(x_j) = j^-(alpha+1), alpha = alpha1 + alpha2 + 1 = 2.3, which matches the sparse model's variance spectrum, so any asymmetry comes only from sparsity. Setup (Appendix F, Experiment 1): M = 10,000; N-sweep N in {4,...,256} at D = 50,000; D-sweep D in {10,...,1280} at N = 16,000; 20 seeds per configuration (data and u resampled); n_test = 50,000. Exponents are least-squares slopes on log-log axes over the last 6 points of each sweep. One shared exponent is fitted jointly to the sparse N-, dense N- and dense D-sweeps (separate intercepts), and the sparse D-sweep gets its own fit.

### Claim
In the linear sparse random-feature model with (alpha1, alpha2) = (1.0, 0.3), the sparse D-sweep loss decays with exponent alpha_D ≈ 1.11 (theory 1.15), while the sparse N-sweep and the matched dense N- and D-sweeps share a single exponent alpha ≈ 2.0 (theory 2.30), giving an asymmetry ratio of about 1.8.

### Claim Source
Figure 5, page 32 (Appendix F)

### Metric
Fitted power-law exponent of test MSE vs N or D (log-log least squares over the last 6 points). Points in the plot are mean over 20 seeds with ±1 standard error bars; no uncertainty is reported for the fitted exponents.

### Comparison
Sparse-input D-scaling exponent vs. the sparse N-scaling exponent and the dense-input (matched variance spectrum) N- and D-scaling exponents

### Falsification Criterion
With the stated setup, the sparse D-sweep exponent is not clearly smaller than the sparse N-sweep and dense D-sweep exponents (e.g. ratio alpha_N/alpha_D near 1 rather than about 1.8-2), or the dense D-sweep is also shallow like the sparse one.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=702x1172 at 0x1CBD1F597F0>

### Image Kind
figure

### Caption
Figure 5: Two-exponent scaling validates linear theory. Test loss scaling under the linear feature map phi(x) = ux, computed via the closed-form min-norm least-squares solution; (alpha1, alpha2) = (1.0, 0.3), 20 seeds. Top: sparse; bottom: dense. Left: N-sweep at D = 50,000; right: D-sweep at N = 16,000. A single exponent alpha ≈ 2.0 (dashed lines, jointly fitted with separate intercepts) describes the sparse N-, dense N-, and dense D-sweeps, in close agreement with the linear-theory prediction alpha_N = alpha1 + alpha2 + 1 = 2.30. The sparse D-sweep requires its own shallower fit, alpha_D ≈ 1.11, matching the predicted sparse exponent alpha_D = (alpha1 + alpha2 + 1)/(alpha1 + 1) = 1.15 and breaking the dense-baseline symmetry alpha_N = alpha_D.

### Arxiv Url
https://arxiv.org/abs/2605.23591

### Openreview Url
https://openreview.net/forum?id=nPOMra0Pqu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23591

###  Split
train

---

## Paper 537
### Arxiv Id
2605.23605

### Title
DiLaDiff: Distilled Latent-augmented Diffusion for Language Modeling

### Authors
['Jean-Marie Lemercier', 'Tomas Geffner', 'Morteza Mardani', 'Karsten Kreis', 'Arash Vahdat', 'Ante Jukić']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Masked diffusion language models (MDLMs) generate text by iteratively unmasking tokens, and in principle they can decode many tokens per model call. In practice, the denoiser predicts each masked token independently, so it ignores correlations between tokens decoded in the same step. This forces a trade-off: fewer decoding steps give faster but less coherent text. Continuous latent diffusion over text representations can capture global structure, but contextual latents are hard to decode back to tokens. This paper combines the two: a continuous latent carries sentence-level correlations, and a discrete masked diffusion decoder produces the tokens conditioned on it.

### Method
An MDLM (bert-base-uncased tokenizer, sequence length 1024) is trained on OpenWebText for 1M steps at batch size 512. An auto-encoder is then fine-tuned from this checkpoint for 200k steps. The encoder is a Perceiver-style module that compresses frozen BERT hidden states into a latent z (2x compression, 512 latent vectors). The decoder is the MDLM with zero-initialized cross-attention layers added so that it attends to z, trained with the MDLM loss conditioned on z. Regularization: coordinate-wise normalization, masking of BERT features and latents (p=0.7), Gaussian noise on BERT features (sigma=0.5), and replacing z with Gaussian noise 75% of the time.

LaDiff trains a DiT latent denoiser (data prediction) on the frozen auto-encoder's latents (Section 4 says 150k steps at lr 2e-4; Appendix C.2 says 500k steps at batch size 512), using a tanh-logSNR variance-preserving schedule (d=10) and self-conditioning. At sampling time, a latent is generated with Ncont=200 Euler steps of the probability-flow ODE. Tokens are then generated by ancestral masked-diffusion sampling with Ndisc=1024 steps, conditioned on that latent (temperature 1, nucleus p=0.9). Quality is measured by GenPPL under GPT2-Large, unigram entropy (to detect degenerate output) and MAUVE. The MeanFlow-distilled variant (DiLaDiff) is not needed for this claim.

### Claim
On unconditional OpenWebText generation with Ncont=200 latent steps and Ndisc=1024 discrete steps, LaDiff reaches GenPPL 62.9 (entropy 5.40). The authors' re-implemented MDLM, which LaDiff is fine-tuned from, reaches 90.5 (entropy 5.50), and their re-implemented SDDM reaches 75.3 (entropy 5.31).

### Claim Source
Table 3, page 8

### Metric
Generative perplexity under GPT2-Large (lower is better), with unigram entropy as a degeneracy check (higher is better). Single numbers; no seeds, std or confidence intervals are reported.

### Comparison
LaDiff (temperature 1) vs. MDLM (ours) and SDDM (ours), both re-trained by the authors with the same tokenizer, data and architecture. The MDLM and DUO rows are copied from other papers and are not matched.

### Falsification Criterion
With matched training (MDLM checkpoint, then auto-encoder and LaDiff on top), LaDiff's GenPPL at Ndisc=1024 is not clearly below the re-trained MDLM baseline (e.g. the gap shrinks to a few points or reverses across sampling seeds), or the GenPPL gain comes with a large entropy drop (below about 5.3), which would signal degenerate text.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=541x388 at 0x1CBD1F599A0>

### Image Kind
table

### Caption
Table 3: Many-step generative performance on OpenWebText. Ncont = 200, Ndisc = 1024.

### Arxiv Url
https://arxiv.org/abs/2605.23605

### Openreview Url
https://openreview.net/forum?id=l1EueDpKBW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23605

###  Split
train

---

## Paper 538
### Arxiv Id
2605.23819

### Title
Not Too Generative, Not Too Discriminative: The Human Alignment Sweet Spot

### Authors
['Jorge Chang Ortega', 'Bastien Le Lan', 'Thomas Serre', 'Victor Boutin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
It is debated whether human-like visual representations come from discriminative learning (mapping images to labels) or generative learning (modelling the distribution of images). Most comparisons between the two pit models against each other that also differ in architecture, scale and training data, so the effect of the objective itself is confounded. Joint Energy-Based Models (JEMs) reinterpret a classifier's logits as an energy over image–label pairs, so one network can be trained discriminatively, generatively, or with any mix of the two while everything else stays fixed.

### Method
A JEM uses classifier logits f(x) to define p(y|x) as the usual softmax and p(x) ∝ Σ_y exp(f(x)[y]). Training maximises L = α · (‖∇L_D‖/‖∇L_G‖) · L_G + (1 − α) · L_D, where L_D is the cross-entropy term, L_G is the generative log-likelihood approximated by contrastive divergence with SGLD negatives (20 Langevin steps, replay buffer), and the gradient-norm ratio is a stop-gradient scalar that puts both terms on the same scale. α = 0 is purely discriminative and α = 1 purely generative; α is swept from 0 to 1 in steps of 0.1. For CIFAR-10 the backbone is a WRN-28-10 without batch norm (LeakyReLU, following the original JEM code), trained with Adam at lr 1e-4, cosine schedule with 1000 warmup steps, input noise ~0.05, mixed precision; 5% of the training set is held out for model selection, and the α = 1 model is selected at its best-FID epoch.

Each α is trained with 3 seeds on standard CIFAR-10 (random crop and flip only, no label smoothing) and evaluated on the 10,000 CIFAR-10 test images against the CIFAR-10H human label distributions (about 51 human labels per image). The alignment metric is the cross-entropy between the human soft-label distribution and the model's softmax p(y|x), averaged over images (lower is better; the human inter-group ceiling is 0.55 nats). KL divergence and top-1 accuracy are also reported. No training on CIFAR-10H soft labels is done.

### Claim
On CIFAR-10H, the hybrid JEM with α = 0.8 reaches a cross-entropy to human label distributions of about 0.59, far below the purely discriminative JEM (α = 0, about 1.26 ± 0.03 SEM) and the purely generative JEM (α = 1, about 1.29 ± 0.14 SEM), while keeping about 87% CIFAR-10 accuracy (vs. about 91% at α = 0).

### Claim Source
Figure 14b (with 14a, 14c), page 29; same data summarised in Figure 2c, page 6

### Metric
Cross-entropy between CIFAR-10H human label distribution and model softmax, lower is better; points are means over 3 seeds and error bars are standard error of the mean. Values below are read off the plot and are approximate.

### Comparison
JEMs with identical WRN-28-10 architecture and data, varying only α ∈ {0, 0.1, ..., 1}; main contrast α = 0.8 vs. α = 0 and α = 1 (and vs. the neighbouring α = 0.7). The strongest separately trained discriminative baseline (ResNet, same CIFAR-10 setup and augmentations but Adam lr 1e-3, no error bars shown) sits at about 1.05 in Figure 2c, also well above α = 0.8.

### Falsification Criterion
Retraining JEMs on CIFAR-10 with the paper's recipe, the α = 0.8 model's CIFAR-10H cross-entropy is not clearly lower than that of the α = 0 model (e.g. the gap is under ~0.2 nats or within seed SEM), or an endpoint model (α = 0 or 1) achieves the lowest cross-entropy in the sweep.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1166x1055 at 0x1CBD1F59A00>

### Image Kind
figure

### Caption
Figure 14. CIFAR-10 and CIFAR-10H evaluation across α. Figure 15. CIFAR-10 classification performance and alignment with CIFAR-10H human soft labels as a function of the generative–discriminative trade-off parameter α. Each point shows the mean across three seeds, and error bars denote the standard error of the mean (SEM).

### Arxiv Url
https://arxiv.org/abs/2605.23819

### Openreview Url
https://openreview.net/forum?id=XYmvp2YQdC

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23819

###  Split
train

---

## Paper 539
### Arxiv Id
2605.23902

### Title
PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion

### Authors
['Yifan Lu', 'Qi Wu', 'Jay Zhangjie Wu', 'Zian Wang', 'Huan Ling', 'Sanja Fidler', 'Xuanchi Ren']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Latent diffusion and autoregressive image generators produce a compact latent, and a reconstruction-oriented VAE (or RAE) decoder maps it back to pixels. To get 2K or 4K images, practical pipelines decode at low resolution and then run a separate super-resolution model (often a one-step diffusion SR model), which adds latency and cannot fix artifacts already present in the latent. This paper asks whether one generative decoder can turn a low-resolution latent straight into a 4x-upscaled image, faster and with better quality than the cascade.

### Method
PiD starts from the 1.3B-parameter PixelDiT pixel-space text-to-image diffusion transformer, fine-tuned to 2K resolution with NTK-aware RoPE. A ControlNet-style convolutional adapter maps the (possibly noisy) latent to the patch-token grid and injects it every two DiT blocks through a sigma-aware sigmoid gate. The decoder is trained with rectified flow on latents corrupted with noise level sigma ~ U(0, 0.8), so it can decode partially denoised latents (early termination of the base LDM, written PiD(M/N) for stopping at step M of N). It is then distilled with DMD2 (including CFG distillation) into a 4-step student.

Evaluation: 1,000 DPG-Bench prompts are run through FLUX.1 [dev] (28 steps) to get latents for 512x512 images. PiD(24/28) decodes them directly to 2048x2048. Baselines decode with the FLUX.1 VAE or SSDD and then apply a 4x upsampler (Real-ESRGAN, SeedVR2-3B, TSD-SR, InvSR-1), plus the latent upsampler LUA. Outputs are scored with eight no-reference IQA metrics, including NIQE and Unipercept-IAA. End-to-end decoder latency (low-res decode + SR + any high-res decode for baselines) is measured on one GB200 GPU, both eager and with torch.compile.

### Claim
When decoding FLUX.1 [dev] latents of 512x512 images to 2048x2048 on 1,000 DPG-Bench prompts, PiD(24/28) gets NIQE 3.50 and Unipercept-IAA 66.21, against the best cascade baseline's 4.04 (SSDD + InvSR-1) and 64.12 (VAE + InvSR-1). It also runs in 211 ms with torch.compile on a GB200, versus 725-1269 ms for every diffusion-based SR cascade (SeedVR2-3B, TSD-SR, InvSR-1).

### Claim Source
Table 1, page 10 (FLUX.1 VAE / FLUX.1[dev] block)

### Metric
NIQE (lower is better), Unipercept-IAA (higher is better), and decoder latency in ms (lower is better, GB200, torch.compile). All are single numbers with no ± or seed information.

### Comparison
PiD(24/28), a 4-step distilled pixel diffusion decoder, vs. FLUX.1 VAE decoder or SSDD followed by Real-ESRGAN / SeedVR2-3B / TSD-SR / InvSR-1 4x super-resolution, and vs. LUA, all on the same FLUX.1 [dev] generated latents

### Falsification Criterion
With the released PiD checkpoint on FLUX.1 [dev] DPG-Bench latents, PiD's NIQE is not below the best diffusion-SR cascade (e.g. VAE + TSD-SR or + InvSR-1), or its Unipercept-IAA is not above it, or PiD's compiled latency on the same GPU is not clearly lower (under ~half) than VAE decode + TSD-SR.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1347x1722 at 0x1CBD1F59BE0>

### Image Kind
table

### Caption
Table 1: Image quality and latency across decoding pipelines. For each cascaded baseline, we apply a state-of-the-art upsampler to match PiD's target output resolution. PiD attains the highest visual quality while running substantially faster than diffusion-based upsamplers. Red, blue, and green denote the best, second-best, and third-best per metric. "QA." refers to Q-Align, "Uni." to Unipercept, and "VQ-R1" to VisualQuality-R1. Latency is reported under both eager execution and torch.compile on a single GB200 GPU.

### Arxiv Url
https://arxiv.org/abs/2605.23902

### Openreview Url
https://openreview.net/forum?id=tkGw4mDy71

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23902

###  Split
train

---

## Paper 540
### Arxiv Id
2605.23992

### Title
A World Model of Radiologist Reading for Medical Image Representation Learning

### Authors
['Yiwei Li', 'Zihao Wu', 'huaqin zhao', 'Yifan Zhou', 'Chao Cao', 'Dajiang Zhu', 'Tianming Liu', 'Lin Zhao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Radiologist eye-tracking data record where and in what order experts look while reading an image. Earlier medical-imaging work either collapses gaze into static heatmaps used as attention priors (for example EGMA) or predicts scanpaths as a separate output task, so the temporal order in which radiologists gather evidence is not used to learn diagnostic representations. This paper asks whether using the order of expert fixations as a self-supervised prediction structure gives better chest X-ray representations.

### Method
GazeWorld refines a pretrained MedCLIP Swin-Tiny image encoder on MIMIC-EYE (3,032 chest radiographs with radiologist fixation sequences; 2,729 train). Fixations are mapped to their nearest image patch, and repeat visits are merged, keeping first-visit order. Each visited patch token is combined with a spatial embedding, a temporal-rank embedding and a dwell-duration feature. An 8-layer causal Transformer (hidden size 768) then predicts the representation of the next fixated patch from the prefix, with targets taken from an EMA momentum copy of the encoder (SmoothL1 between the layer-normalized prediction and the stop-gradient target; AR loss). A 2-layer cross-attention decoder predicts the representations of all unvisited patches, using queries built from a learnable mask token plus the patch's spatial embedding and keys/values from the predictor's full gaze-context tokens (SC loss; SmoothL1 against layer-normalized EMA targets). The total loss is L_AR + 1.0 * L_SC. The model is trained with AdamW at lr 3e-4, weight decay 0.04 and batch size 32 for 15 epochs at 224x224, and the encoder is trained jointly with the other modules.

In the ordering ablation, the same pretraining is run but the expert chronological patch order is replaced by a raster-scan order or a random order. The resulting frozen encoders are evaluated zero-shot (no task-specific fine-tuning) on CheXpert 5x200, RSNA Pneumonia and SIIM-ACR Pneumothorax, reporting AUROC, accuracy and F1.

### Claim
Pretraining GazeWorld with the radiologists' chronological fixation order gives higher zero-shot AUROC than the identical pipeline with a random patch order on all three benchmarks: CheXpert 5x200 58.13 vs. 52.25, RSNA 62.84 vs. 51.58, and SIIM-ACR 64.29 vs. 55.06. Raster-scan order is similarly worse (52.18 / 50.39 / 53.50).

### Claim Source
Table 4, page 9

### Metric
Zero-shot AUROC (higher is better); accuracy and F1 also reported. Single run, no error bars or seeds reported.

### Comparison
GazeWorld trained with expert fixation order vs. the same model trained with raster-scan or random patch order (same data, objective and evaluation); also AR-only and SC-only objective ablations

### Falsification Criterion
Re-running GazeWorld pretraining on MIMIC-EYE with expert order and with random order (several seeds) and evaluating zero-shot under the same protocol, the expert-order model's AUROC is not clearly higher than the random-order model's, e.g. the gap on RSNA or SIIM-ACR is under ~3 AUROC points or within seed-to-seed variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x455 at 0x1CBD1F59D00>

### Image Kind
table

### Caption
Table 4: Ablation on fixation ordering, backbone initialization, and objective components. "AR only" denotes next-fixation prediction without spatial completion, and "SC only" denotes spatial completion without autoregressive prediction. All metrics are zero-shot: AUROC, Accuracy, and F1 are computed without task-specific fine-tuning.

### Arxiv Url
https://arxiv.org/abs/2605.23992

### Openreview Url
https://openreview.net/forum?id=DJzM2q9amM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.23992

###  Split
train

---
