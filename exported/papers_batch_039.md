# NeurIPS 2026 Papers — Batch 39

## Paper 381
### Arxiv Id
2605.09209

### Title
Select-then-differentiate: Solving Bilevel Optimization with Manifold Lower-level Solution Sets

### Authors
['Saeed Masiha', 'Zebang Shen', 'Negar Kiyavash', 'Niao He']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Bilevel optimization trains an inner (lower-level) model for given outer variables, such as per-example data weights or source-mixture weights, and tunes the outer variables to minimize a validation loss of the trained model. Standard hyper-gradient methods assume the inner problem has a unique minimizer. Overparameterized neural networks have many minimizers, though, and the hyper-objective can then be non-differentiable or badly behaved, depending on which minimizer the inner solver happens to reach. The paper studies the optimistic formulation, in which the outer objective is evaluated at the inner minimizer with the best validation loss.

### Method
The paper shows that, under a local Polyak-Lojasiewicz condition, the optimistic hyper-objective is differentiable whenever the optimistic selection is unique, with a pseudoinverse-based hyper-gradient formula. Based on this it proposes HG-MS (Hyper-Gradient with Minima Selection): at each outer step, generate N candidate lower-level solutions, select the one with the smallest upper-level (validation) loss, then compute the hyper-gradient through that candidate using a ridge-regularized conjugate-gradient solve with Hessian-vector products. The analysed version samples candidates with Langevin dynamics; the experiments instead use N parallel optimizer branches.

In the MNIST data hyper-cleaning benchmark, 5,000 training points from MNIST have a fraction rho in {0.4, 0.6, 0.8} of labels randomly corrupted; 500 clean validation points and 10,000 test points come from the same MNIST training split. The outer variable is one sigmoid weight per training example; the lower level trains a 784-300-10 sigmoid MLP on the weighted cross-entropy (L2 coefficient 1e-4); the upper level is clean validation cross-entropy. HG-BASELINE (Lorraine et al. 2020) differentiates through a 20-step AdamW unroll (lr 5e-3). HG-MS uses 8 branches, each with 20 lower updates (lr 2e-2, batch 256), picks the branch with the lowest validation loss, and computes the hyper-gradient by CG (ridge 1e-2, at most 30 iterations). Both use an AdamW upper optimizer with lr 0.1 (HG-MS uses a cosine decay to 0.01). Every method gets the same wall-clock budget on one H100 (60 s for rho 0.4 and 0.6), and test accuracy is reported at the end of the budget.

### Claim
On MNIST data hyper-cleaning with a 60 s per-method wall-clock budget, HG-MS reaches test accuracy 86.98 ± 1.02% vs. 81.22 ± 1.45% for HG-BASELINE at 40% label corruption, and 80.08 ± 2.52% vs. 73.09 ± 4.86% at 60% corruption.

### Claim Source
Table 6, page 61 (Appendix F.2)

### Metric
Test accuracy (%), higher is better; ± is the 95% two-sided t-interval over 5 independent runs

### Comparison
HG-MS (8-branch minima selection) vs. HG-BASELINE (single-branch AdamW-unroll hyper-gradient), plus V-PBGD, G-PBGD and IAPTT-GM, all under the same wall-clock budget

### Falsification Criterion
At rho = 0.4 (or 0.6), the 95% CIs of HG-MS and HG-BASELINE test accuracy overlap, or HG-MS's mean is not above HG-BASELINE's, when both get the same wall-clock budget and 5 seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x355 at 0x1CBD1E9EF60>

### Image Kind
table

### Caption
Table 6: Data hyper-cleaning (MNIST): train/test accuracies under different corruption rates. Mean ± 95% CI accuracies (in %) at a fixed wall-clock budget per algorithm: 60s for ρ ∈ {0.4, 0.6} (5 runs each), and 120s for ρ = 0.8 (5 runs).

### Arxiv Url
https://arxiv.org/abs/2605.09209

### Openreview Url
https://openreview.net/forum?id=NLXLf4kGZu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.09209

###  Split
train

---

## Paper 382
### Arxiv Id
2605.09498

### Title
Spectral Transformer Neural Processes

### Authors
['XIANHE CHEN', 'Hao Chen', 'Yingzhen Li']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural Processes (NPs) meta-learn a map from a small context set of input-output pairs to a predictive distribution at new target inputs, and are used for time series, spatial data and images. Transformer Neural Processes (TNPs) and translation-equivariant variants (ConvCNP, TETNP) handle translational structure, but when functions are periodic or quasi-periodic these models tend to underfit, sometimes collapsing to near-mean predictions, because their time-domain embeddings (e.g. ReLU MLPs) do not let attention relate points that are far apart but in phase.

### Method
STNP adds a Spectral Aggregator to a TNP-Diagonal backbone. From the context set it computes an empirical energy spectrum on a fixed log-spaced grid of K = 128 frequencies (cosine/sine projections of mean-centred context outputs), feeds per-frequency summaries to a small 1D CNN along the frequency axis that softly assigns each grid frequency to one of Q = 6 components, and compresses the spectrum by moment matching into a Gaussian spectral mixture (weights, means, variances). It samples D0 = 8 frequencies per component by reparameterisation and builds weighted cos/sin features of x, which are concatenated with the usual MLP token embedding and projected to model width before the standard masked-attention TNP. In expectation the inner product of these features is a spectral-mixture kernel inferred from the context.

For the claim, all models are trained for 100,000 steps on 1D functions sampled online from a GP with a periodic kernel (amplitude s ~ U(0.1, 1), lengthscale l ~ U(0.6, 1), period p ~ U(0.1, 0.5), noise 0.02, x ~ U[-2, 2]). The context size is m ~ U[m_min, 47] with m_min = 20, and the number of targets is U[3, 50 - m]. Evaluation uses a fixed cached set of 3000 batches of 16 tasks shared by all methods; the metric is target-point log-likelihood. Baselines use default hyperparameters from their papers, with similar parameter counts (~0.22-0.36M).

### Claim
On 1D regression with functions drawn from a periodic-kernel GP (m_min = 20), STNP reaches a target log-likelihood of 1.12 ± 0.02, versus 0.44 ± 0.02 for the best baseline (SConvCNP), 0.20 ± 0.02 for TETNP and -0.35 ± 0.01 for TNP.

### Claim Source
Table 1, page 6

### Metric
Target-point log-likelihood (higher is better), mean ± std over 5 training seeds

### Comparison
STNP vs. NP, CNP, ANP, CANP, BNP, BANP, ConvCNP, SConvCNP, TNP, TETNP, all trained and evaluated on the same synthetic task distribution and the same cached evaluation set

### Falsification Criterion
On the periodic-kernel task with m_min = 20, STNP's mean target log-likelihood is not clearly above SConvCNP's (e.g. the gap is under ~0.1 nats, within a few seed stds), or TNP with the same backbone reaches a comparable log-likelihood without the spectral branch.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x255 at 0x1CBD1E9EFC0>

### Image Kind
table

### Caption
Table 1: Comparison of STNP with the baselines on log-likelihood of the target points on various synthetic regression tasks. We train each method with 5 different seeds and report the mean and standard deviation. For the Periodic task, the reported results use m_min = 20.

### Arxiv Url
https://arxiv.org/abs/2605.09498

### Openreview Url
https://openreview.net/forum?id=GNyLIJGdwZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.09498

###  Split
train

---

## Paper 383
### Arxiv Id
2605.09552

### Title
Phases of Muon: When Muon Eclipses SignSGD

### Authors
['Elliot Paquette', 'Noah Marshall', 'Lucas Benigni', 'Guangyuan Wang', 'Atish Agarwala', 'Courtney Paquette']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Muon, which orthogonalizes a momentum buffer of matrix gradients using Newton–Schulz iterations, often trains faster than Adam, but it is not well understood when and why. This paper studies stochastic Muon on a high-dimensional matrix-valued linear regression whose gradients have the rank-one outer-product structure of a linear layer. It compares Muon with stochastic SignSGD, which is Adam with β1 = β2 = 0 and serves as a diagonal-preconditioning stand-in for Adam. It derives deterministic risk recursions for both methods. With isotropic data, the paper predicts that once each method's learning rate is tuned, Muon is at most a constant factor faster than SignSGD, and that around B_eff ≈ N Muon can be slower. Any real advantage of Muon must therefore come from anisotropic data.

### Method
Model: W is N × N with N = 512, teacher W*, inputs x_in, x_out ~ N(0, I_N) independent, risk R = ½‖W − W*‖_F². The minibatch gradient is G = (1/B) Σ_b (x_out^b ⊗ x_in^b)⟨x_out^b ⊗ x_in^b, Δ⟩. Muon keeps M_t = βM_{t−1} + (1 − β)G_{t+1} and steps W ← W − η·polar(M_t). The polar factor is computed either exactly by SVD or with 5 Newton–Schulz steps (X ← aX + bXXᵀX + c(XXᵀ)²X from X0 = M/‖M‖_F, (a, b, c) = (3.4445, −4.7750, 2.0315)). SignSGD steps W ← W − η·sign(G), with no momentum. The effective batch is B_eff = B(1 + β)/(1 − β). All arithmetic is in float64.

Under the risk recursion R(t+1) = R(t) − 2ηd√R(t) + η²v, both methods with optimally scheduled learning rate contract by about exp(−2d²/v) per step. The 'Muon speedup' is the ratio of Muon's 2d²/v to SignSGD's 2B/(πN²), i.e. how many SignSGD steps one Muon step is worth. In the simulations (App. B), each run starts from a Gaussian Δ0 with R(0) = 6.25 and uses a constant step. The recursion is fitted by least squares in log R to the seed-averaged risk, giving 1 − rate = a²/(4b) = 2d²/v, which does not depend on η. The grid is B_eff/N = 2^k, k = −4…4, β ∈ {0, 0.5, 0.9}, exact polar and NS-5, two seeds per point. The SignSGD ratio is put on the same B scale through N_B ≈ √B(1 − 1/B + 5/B²).

### Claim
On isotropic matrix least squares with N = 512, the measured Muon speedup over SignSGD stays between about 0.5 and 1.46 at every batch size and momentum. Without momentum (β = 0, exact polar) it is about 1.0 at small batch, falls to about 0.71 at B = N (SignSGD faster), and rises to about 1.1 at B = 16N. With β = 0.9 and the exact polar factor it rises from about 0.63 at B_eff/N = 1/8 to about 1.42 at B_eff/N = 16.

### Claim Source
Figure 6, page 7 (simulation details in Appendix B, pages 21-22)

### Metric
Muon speedup = (2d²/v)_Muon / (2B/(πN²))_SignSGD, the ratio of per-step contraction exponents under tuned learning rates; >1 means Muon is faster. Markers are simulations (2 seeds, no error bars shown); curves are theory. Values below are read off the plot and are approximate.

### Comparison
Stochastic Muon (exact polar factor or 5 Newton–Schulz steps, β ∈ {0, 0.5, 0.9}) vs. stochastic SignSGD on the same isotropic N = 512 matrix regression across B_eff/N from 1/16 to 16

### Falsification Criterion
Re-running the N = 512 isotropic simulation, the measured speedup exceeds about 2 at some batch size, or for β = 0 with the exact polar factor there is no dip clearly below 1 (e.g. the value at B = N is above about 0.85), or at B_eff/N = 16 with β = 0.9 the speedup is not clearly above 1 (e.g. below about 1.25).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=686x541 at 0x1CBD1E9F170>

### Image Kind
figure

### Caption
Figure 6: Muon speedup (12); above 1, Muon is faster. Colors as in Fig. 4. Curves: zero ridge; markers: simulations at N = 512, exact polar (open) and NS-5 (filled); grey: ridge theory at the calibrated NS-5 ridge (App. C).

### Arxiv Url
https://arxiv.org/abs/2605.09552

### Openreview Url
https://openreview.net/forum?id=iXZjCLrCHW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.09552

###  Split
train

---

## Paper 384
### Arxiv Id
2605.09584

### Title
CLR-voyance : Reinforcing Open-Ended Reasoning for Inpatient Clinical Decision Support with Outcome-Aware Rubrics

### Authors
['Aishik Nagar', 'Arun-Kumar Kaliya-Perumal', 'Yu-Hsuan Han', 'Andrew Sheng-Han Huang', 'Kristen Kee', 'Yushi Cao', 'Yiming Chen', 'Hongchao Jiang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Clinical LLM benchmarks mostly use exam-style multiple-choice questions or give the model the whole hospital record, so the answer leaks into the input. Inpatient decisions are made with only partial information: the clinician sees the admission so far and has to choose the next action. The paper turns MIMIC-IV admissions into a past/future split (CLR-POMDP). It uses what the care team actually did afterwards to write per-case grading rubrics, and then uses those rubrics both to evaluate models and as a reward for reinforcement learning on open-ended clinical reasoning.

### Method
Each MIMIC-IV admission (ED, hosp, ICU, notes modules; admissions with readmission or death within two years excluded) is serialised as a chronological JSON event timeline and split at k ~ N(n/2, n/6). The policy sees only the past (with ICD events removed), at a 65,536-token context. An oracle LLM (Qwen3-32B, the 'Grounded Judge') sees past and future and, for each of four action spaces (Diagnosis, Treatment, Procedural, Uncertainty), writes a query answerable from the past, a reference answer backed by future events, and a per-case rubric. Each rubric criterion is pass/fail, tagged with one of five axes (Accuracy, Completeness, ContextAwareness, CommunicationQuality, InstructionFollowing) and weighted in [-10, +10]. A separate judge call marks each criterion, and the reward is the sum of the weights of satisfied criteria divided by the sum of positive weights, clipped to [0, 1].

Qwen3-8B is trained with GRPO (TRL, vLLM rollouts, G=4 or 8, KL to a frozen reference) on r_rub plus format and tag rewards, starting from the base checkpoint. The GRPO task vector (theta_grpo - theta_base) is then merged back into the base with DELLA-Linear (density 0.15, epsilon 0.02, weight 1.0). Every configuration is evaluated on the held-out 7,927-admission test split (four queries each) with one sample at temperature 0.2 (max 4,096 new tokens), scored by the same Grounded Judge and micro-aggregated over criteria.

### Claim
On the held-out CLR-POMDP test split, Qwen3-8B trained with rubric-reward GRPO and then DELLA-Linear-merged with its base reaches an aggregate rubric score of 84.95%, versus 77.99% for GRPO alone and 75.32% for the Qwen3-8B base. The gain is concentrated on Accuracy (80.77 vs. 69.21 vs. 66.57) and Completeness (80.98 vs. 67.92 vs. 58.72).

### Claim Source
Table 5, page 26 (Appendix B.12); aggregate also in Figure 2 / Section 4, pages 5-6

### Metric
Grounded-Judge rubric score (%), positive-weight-normalised and micro-aggregated over criteria; higher is better. No error bars or seed variation are reported (Appendix B.11 says bootstrapped CIs are reported, but none appear). The only significance test is a paired Wilcoxon test against GPT-5 (p < 1e-300).

### Comparison
Qwen3-8B GRPO + DELLA-Linear merge vs. Qwen3-8B GRPO (no merge) vs. Qwen3-8B base (and SFT on oracle references, 52.36%), all scored by the same judge on the same test split

### Falsification Criterion
On a CLR-POMDP test split rebuilt with the paper's recipe and scored by the same Qwen3-32B Grounded Judge, the GRPO + DELLA-Linear model fails to beat both the base and the GRPO-only model by several points on the aggregate (e.g. less than about 3 pp above GRPO-only), or the Accuracy/Completeness gains over the base disappear.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x450 at 0x1CBD1E9F290>

### Image Kind
table

### Caption
Table 5: Per-axis CLR-POMDP scores (%) for each training configuration on the Qwen3-8B and MedGemma-4B families. Bold marks the best score per family per axis. SFT and GRPO are independent ablations off Base; the merge rows are initialised from the corresponding GRPO row.

### Arxiv Url
https://arxiv.org/abs/2605.09584

### Openreview Url
https://openreview.net/forum?id=gFCYsqy2Py

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.09584

###  Split
train

---

## Paper 385
### Arxiv Id
2605.09640

### Title
Overcoming Catastrophic Forgetting in Visual Continual Learning with Reinforcement Fine-Tuning

### Authors
['Meng Lou', 'Hanzhong Guo', 'Linwei Chen', 'Yizhou Yu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Continual learning asks a model to learn a stream of tasks without access to earlier training data and without forgetting what it learned before. Recent work suggests reinforcement fine-tuning (RFT, e.g. GRPO) forgets less than supervised fine-tuning (SFT), but this had not been tested in hard visual settings such as rehearsal-free class-incremental learning, where each task adds new classes and the model is evaluated on all classes seen so far. The paper finds that GRPO still forgets substantially in this setting and proposes a reward-shaping fix.

### Method
A multimodal LLM (Qwen2-VL-2B for classification) is trained task by task with GRPO, answering a closed-set prompt that lists every class name seen so far, with task reward R_task = R_acc + R_fmt (binary exact-match accuracy on the class name in the <answer> span plus a binary reward for the <think></think><answer></answer> format; Appendix B.2). RaPO changes GRPO in two ways. (1) Retention Reward: at task t, a frozen copy of the policy from the end of task t-1 serves as anchor. For each rollout, the length-normalized mean per-token log-ratio log pi_t - log pi_{t-1} is computed, clamped at 0 (D_drift), detached, and mapped to R_ret = exp(-alpha * D_drift). The total reward R_task + lambda * R_ret is used before the group-relative advantage, so among equally correct rollouts, the ones closer to the previous-task policy get larger advantages. It is active from task 2 on. (2) Cross-Task Advantage Normalization (CTAN): the per-batch reward std in the advantage denominator is replaced by an EMA sigma_hat <- beta*sigma_hat + (1-beta)*sigma_batch that persists across task boundaries; the numerator still subtracts the group mean.

Defaults: n = 8 rollouts, alpha = 20, lambda = 0.5, beta = 0.999; the standard GRPO KL loss is kept. Class-incremental ImageNet-R: 200 classes split into 10 tasks of 20 classes, 5 labeled images per class per task, 2 epochs per task, no replay. Metrics are Last Accuracy A (accuracy on all 200 classes after the final task) and Forgetting F (average drop from each earlier task's best accuracy to its final accuracy). Results are averaged over three random class orders. Baselines (sequential SFT, L2, EWC, LwF, and sequential GRPO) use the same model, data and epochs.

### Claim
On 5-shot rehearsal-free class-incremental ImageNet-R with 10 tasks and Qwen2-VL-2B, RaPO reaches last accuracy 85.92 ± 1.82 and forgetting 4.69 ± 1.71, vs. 74.67 ± 1.27 and 20.02 ± 4.91 for vanilla sequential GRPO, the strongest baseline.

### Claim Source
Table 1, page 7 (same numbers repeated in Table 5, page 15)

### Metric
Last Accuracy A (%, higher is better) and Forgetting F (%, lower is better); ± is the spread over three random class orders (presumably std; the paper does not say explicitly)

### Comparison
RaPO (GRPO + Retention Reward + CTAN) vs. sequential GRPO, SFT, L2, EWC and LwF, all with Qwen2-VL-2B, the same 5-shot splits and 2 epochs per task

### Falsification Criterion
Under the same protocol, RaPO's last accuracy on ImageNet-R 10-task is not clearly above sequential GRPO (gap within about 2 points, i.e. roughly one std), or RaPO's forgetting is not clearly lower than GRPO's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1013x730 at 0x1CBD1E9F2F0>

### Image Kind
table

### Caption
Table 1: A comparison of different methods on class-incremental image classification.

### Arxiv Url
https://arxiv.org/abs/2605.09640

### Openreview Url
https://openreview.net/forum?id=XQ0Bir2SLj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.09640

###  Split
train

---

## Paper 386
### Arxiv Id
2605.09782

### Title
Near-Linear Time Generalized Sinkhorn Algorithms for Bounded Genus Graphs

### Authors
['Krzysztof M Choromanski', 'Derek Long', 'Ananya Parashar', 'Dwaipayan Saha']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Entropic optimal transport (Sinkhorn) between distributions on a graph or mesh with geodesic (shortest-path) costs needs repeated multiplications by the n x n kernel K = exp(-D/ε), where D is the all-pairs shortest-path matrix. Building and multiplying by this dense kernel costs quadratic time and memory, which limits geodesic OT on meshes and road networks to a few thousand nodes. Existing fast Sinkhorn variants (Greenkhorn, Screenkhorn, sparse truncation, Nyström / random-feature low-rank kernels, heat-kernel approximations) avoid the dense kernel but change the cost they optimize, so their OT values can differ substantially from the true geodesic Sinkhorn value.

### Method
GenusSink replaces the dense kernel-vector product with a divide-and-conquer structure called a separation graph field integrator (S-GFI). Each tree node stores a small balanced separator S splitting the graph into A and B, Dijkstra distances from A and from B to S, and the S x S separator distances; children are the subgraphs on A ∪ S and B ∪ S with separator-pair edges reweighted to true shortest-path distances. Because every A-B path crosses S, the A-B block of exp(-D/ε) equals exp(-min_k (d(a,k)+d(k,b))/ε), which the cross_compute routine evaluates in near-linear time by sorting on separator-difference vectors (for |S| = 1 it is a rank-1 product). Leaves of the tree hold explicit graphs and are multiplied brute force; the S-S block is subtracted once to avoid double counting. The Sinkhorn iterations themselves are standard; only the matrix-vector product is changed.

In the Figure 4 experiment (Appendix B.1) the graphs are planar sphere-topology 'pseudo-genus' surfaces of orders 1, 2, 3 (narrow necks that look like handles but keep the graph planar), with n ∈ {644, 2036, 4268, 7283, 11090, 15740, 19745}. Source and target are two-component Gaussian mixtures in the surface parameter coordinates, normalized over vertices. GenusSink is compared with dense full-kernel geodesic Sinkhorn (the reference), Sparse Sinkhorn, Greenkhorn, Screenkhorn, geodesic heat-kernel Sinkhorn, and two Linear Sinkhorn variants (ambient-Euclidean random features and geodesic Nyström). Metrics are |OT_full - OT_method| and total runtime (including kernel/structure construction) on an Apple M3 laptop. Separator-tree depth is small (the dumbbell experiments use depth 1; the paper says 'small values of h' in practice).

### Claim
On planar pseudo-genus surface graphs of orders 1-3 with up to ~19.7k nodes, GenusSink's Sinkhorn OT cost differs from dense geodesic Sinkhorn by only ~1e-15 to 1e-13, whereas every efficient baseline errs by ~1e-6 or more (Sparse Sinkhorn ~1e-4 to 1e-2, Greenkhorn ~1e-6 to 1e0, others ~1e-3 to 1e3), and at ~19.7k nodes GenusSink takes ~20-25 s vs. ~100 s for the dense full kernel and ~40-70 s for Sparse Sinkhorn.

### Claim Source
Figure 4, page 9 (setup in Appendix B.1, pages 15-16)

### Metric
Absolute OT-cost error |OT_full - OT_method| relative to dense geodesic Sinkhorn (lower is better, log scale) and total wall-clock runtime in seconds (lower is better, log scale); single runs per graph size, no error bars; values read off the plot and approximate

### Comparison
GenusSink vs. dense full-kernel geodesic Sinkhorn (accuracy reference and runtime baseline) and vs. Sparse Sinkhorn, Greenkhorn, Screenkhorn, Geodesic Nyström, Ambient LinearSinkhorn, and Geodesic heat kernel on the same graphs and marginals

### Falsification Criterion
A re-implementation on comparable planar surface graphs (n ≈ 10k-20k) finds GenusSink's OT cost differing from dense geodesic Sinkhorn by more than ~1e-8 (i.e. not exact to floating-point precision), or finds GenusSink's total runtime at ~20k nodes not clearly below the dense full-kernel baseline (e.g. less than 2x faster) under the same Sinkhorn tolerance.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1111x655 at 0x1CBD1E9F3E0>

### Image Kind
figure

### Caption
Figure 4: Synthetic pseudo-genus surface experiments for pseudo-genus orders 1, 2, and 3 (left to right). Top: absolute Sinkhorn-cost error relative to the dense geodesic full-kernel baseline. Bottom: total runtime for the Brute Force (full kernel) and the two most accurate efficient methods from previous studies: GenusSink and Sparse Sinkhorn. GenusSink stays numerically exact while providing significant computational gains.

### Arxiv Url
https://arxiv.org/abs/2605.09782

### Openreview Url
https://openreview.net/forum?id=5rp5KcuMO2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.09782

###  Split
train

---

## Paper 387
### Arxiv Id
2605.09879

### Title
M2A: Synergizing Mathematical and Agentic Reasoning in Large Language Models

### Authors
['JunJian Wang', 'Xin Zhou', 'Qiran Xu', 'Kun Zhan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reasoning-tuned LLMs (trained on long chain-of-thought math data) think in a single long response, while coding agents must interleave short reasoning with tool calls over many turns. Simply mixing math and agent data in SFT, or merging a reasoning model into an agent model, tends to transfer the long-reasoning style without improving agent performance: the merged model thinks longer, calls tools less, and can solve fewer tasks. The question is whether math reasoning ability can be added to a coding agent without disturbing its think-act-observe behavior.

### Method
Both source models share the base Qwen3-8B-Base. Agent-8B is SFT'd by the authors on 30k coding-agent trajectories from stepfun-ai/Step-3.5-Flash-SFT; Reasoning-8B is DeepSeek-R1-0528-Qwen3-8B. M2A is training-free: it runs the agent model over 100 calibration coding-agent trajectories (from Scale-SWE, no overlap with SWE-Bench Verified) and, for each layer, collects input hidden states within r = 5 tokens of the behavior markers <think>, </think>, <function=, </function>. The reasoning task vector ΔW_reason = W_reason - W_0 for each weight matrix is projected onto the null space of the span of these calibration features (ΔW_reason (I - QQ^T), implemented with a block-wise matrix-free solver, λ = 1e-4), so that it leaves the agent-critical directions unchanged.

Each layer gets a coefficient α_l = β · ||Δθ_agent^(l)||_F / (||Δθ_reason^(l)||_F + ε), and only layers whose agent and reasoning task vectors have cosine similarity above the mean across layers are merged: W_merge = W_agent + M_l α_l ΔŴ_reason. Baselines (Task Arithmetic, TIES, DARE, SLERP, RAIN-Merging) merge the same two source models; Task Arithmetic, TIES, DARE and SLERP each have their merge coefficient swept on SWE-Bench Verified with the best setting reported, while RAIN-Merging uses its own adaptively selected (instruction-attention guided) coefficients; multi-task SFT trains on 30k agent + 30k math trajectories. All models are evaluated on SWE-Bench Verified with the OpenHands scaffold (temperature 0.7, max 400 steps, YaRN factor 8, 262k context, git history removed), resolved rate averaged over 3 runs.

### Claim
On SWE-Bench Verified (OpenHands, Avg@3), M2A applied to Agent-8B reaches a 51.2 ± 0.6% resolved rate, versus 47.6 ± 0.9% for the best merging baseline (Task Arithmetic, same source models, tuned coefficient), 47.2 ± 0.7% for SLERP, 44.0 ± 0.9% for the unmerged Agent-8B and 41.1 ± 1.4% for multi-task SFT.

### Claim Source
Table 1, page 6

### Metric
SWE-Bench Verified resolved rate (%), higher is better; mean ± std over 3 independent evaluation runs

### Comparison
M2A-Agent-8B vs. Task Arithmetic, SLERP, TIES-Merging, DARE and RAIN-Merging (all merging Agent-8B with Reasoning-8B), the unmerged Agent-8B, and Multi-Task-8B SFT

### Falsification Criterion
Under the same evaluation protocol, M2A's mean resolved rate over 3 runs is not clearly above the best tuned Task Arithmetic or SLERP merge of the same two models (e.g. gap below ~1.5 points or within one std), or not above the unmerged Agent-8B.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x966 at 0x1CBD1E9F590>

### Image Kind
table

### Caption
Table 1: Main results on SWE-Bench Verified. Avg. reasoning length is the number of reasoning tokens per step, and Avg. Step represents the number of turns the model interacts with the environment. Results are averaged over 3 runs, subscripts denote standard deviation.

### Arxiv Url
https://arxiv.org/abs/2605.09879

### Openreview Url
https://openreview.net/forum?id=OgH3KkShw6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.09879

###  Split
train

---

## Paper 388
### Arxiv Id
2605.10019

### Title
The two clocks and the innovation window: When and how generative models learn rules

### Authors
['Binxu Wang', 'Emma Finn', 'Bingbin Liu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Generative models trained on a finite dataset are optimized toward the empirical training distribution, so with enough training they eventually reproduce training samples instead of learning the underlying data-generating rule. With natural data it is hard to tell rule learning from memorization. This paper uses synthetic binary data governed by an exact rule (group parity), where rule validity, novelty and exact memorization can all be measured, to ask when during training a model starts producing rule-valid samples and when it starts copying training samples.

### Method
Each sample is a 36-bit vector in {-1,+1}^36, split into 36/G groups of G bits, with every group having even parity. G (2, 3, 4, 6, 9, 12, 18, 36) sets rule complexity. The training set is N unique such samples (N swept from 1024 up to 65536 for DiT-mini; N ∈ {4096, 8192, 16384, 32768} for GPT-mini). DiT-mini (6 layers, 6 heads, width 384, patch size 1 on a 6x6 image, about 16.5M params) is trained as an EDM diffusion model (x0 prediction, EDM preconditioning and log-normal noise schedule) with Adam at lr 1e-4, batch 256, no weight decay, and up to 1e6 steps. GPT-mini (6 layers, width 384) is trained with next-token prediction on the same bit strings (AdamW, lr 1e-4, wd 0.01, batch 256, 1e5 steps).

At checkpoints spaced increasingly far apart, 2048 samples are generated from fixed initial noises (35-step Heun sampler for DiT, temperature-1 sampling for GPT). Sample memorization ratio is the fraction of generated samples that exactly match a training sample. τmem is the first step at which the memorization ratio reliably exceeds a threshold (0.1 in the main text; Table 4 uses an adaptive threshold of 0.1 + N/support_size). τmem is then fit as c·N^α by log-log linear regression, both pooled over all G and separately per G.

### Claim
For DiT-mini on group-parity data (D=36), memorization onset scales nearly linearly with training set size, τmem ≈ 35.3·N^1.14 (R²=0.94, n=34 runs pooled over all G), with per-G exponents between 1.05 and 1.25. τmem is roughly independent of rule complexity G. GPT-mini shows the same near-linear scaling (α=0.97, R²=0.94, n=34) at a lower prefactor (2.1 vs 35.3).

### Claim Source
Table 4 (Appendix C.3), page 27; also Figure 2D(ii) page 4 and Figure 10 page 26

### Metric
Power-law exponent α and prefactor c of τmem (training steps to memorization onset) vs N, from log-log regression; R² and number of runs n reported. No seed error bars or confidence intervals on α are reported.

### Comparison
τmem across dataset sizes N (and across rule complexities G and architectures DiT-mini vs GPT-mini), not method vs baseline

### Falsification Criterion
Retraining DiT-mini (or GPT-mini) on several N values gives a pooled exponent clearly outside roughly 0.9-1.3 (e.g. sublinear α < 0.8 or α > 1.4), or at fixed N the τmem values differ by much more than the spread implied by Table 4's per-G fits across G (e.g. τmem strongly increasing with G).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x977 at 0x1CBD1E9F6B0>

### Image Kind
table

### Caption
Table 4: Power-law scaling of memorization onset τmem with training set size N: τmem ≈ c·N^α. Fit via log-log linear regression; R² and n denote fit quality and number of data points. τmem is measured with adaptive mem. threshold = 0.1 + N/support_size.

### Arxiv Url
https://arxiv.org/abs/2605.10019

### Openreview Url
https://openreview.net/forum?id=8WJCdo8rks

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10019

###  Split
train

---

## Paper 389
### Arxiv Id
2605.10050

### Title
EchoPrune: Interpreting Redundancy as Temporal Echoes for Efficient VideoLLMs

### Authors
['Jiameng Li', 'Minye Wu', 'Jiezhang Cao', 'Aleksei Tiulpin', 'Matthew Blaschko']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video large language models turn every sampled frame into hundreds of visual tokens, so the usual default of 16-32 uniformly sampled frames is set by the LLM's token budget. With so few frames, long videos can lose the moments that answer the question. Training-free token pruning removes redundant visual tokens before the LLM. If pruning is good enough, a model can look at many more frames while keeping the same number of tokens. Existing pruners either treat video frames as independent images (attention salience, coverage) or rely on segment-and-merge heuristics, which the authors argue lose fine temporal cues and add overhead.

### Method
EchoPrune scores every projected visual token v_i^k (token i of frame k, after the vision encoder and projector, before the LLM) with a maximum-marginal-relevance score S = r - delta. Relevance r is the maximum cosine similarity between the L2-normalized visual token and any normalized text-query token. Redundancy delta = delta_corr + delta_echo, where delta_corr is the cosine similarity with the token at the same position in frame k-1. delta_echo is the inner product of the token with its reconstruction from frame k-1: a softmax(similarity/tau)-weighted average of frame k-1 tokens in a spatial neighborhood (a 3x3 neighborhood for LLaVA-OV; the full frame for the Qwen-VL models). A single global Top-K over all frames keeps the budgeted number of tokens. The first frame, which has no predecessor, keeps on average N_F/gamma tokens chosen by relevance alone. No training is involved.

For Qwen2.5VL-7B (tau = 0.5, full-frame echo matching), the token budget is fixed at what the unpruned model uses for 16 frames (F16). Every pruning method then samples gamma x 16 frames (F64, F80, F160, F320) and keeps 1/gamma of the tokens. Baselines are re-run from official repositories under the same settings: Random pruning, Query-only relevance, MI-Pruner, VisionZip, FastVID and FlashVID. Evaluation uses LMMs-Eval on VideoMME (no subtitles), EgoSchema, LongVideoBench (val), MLVU (test) and VideoMMMU. The 'Average' column is the mean of VideoMME overall, EgoSchema total, LongVideoBench, MLVU and VideoMMMU.

### Claim
On Qwen2.5VL-7B at F320 with 5% of tokens kept (the F16 token budget), EchoPrune reaches a 5-benchmark average of 55.6, versus 52.4 for both FlashVID and random pruning and 51.8-52.1 for MI-Pruner, VisionZip and FastVID. Most of the gain is on MLVU (51.4 vs. at most 47.0) and VideoMMMU (46.3 vs. at most 42.2).

### Claim Source
Table 2, page 7

### Metric
Multiple-choice accuracy (%) per benchmark and their unweighted average, higher is better; single runs, no error bars or seeds reported

### Comparison
EchoPrune vs. Random, MI-Pruner, VisionZip, FastVID and FlashVID, all at F320 frames with 5% token retention on Qwen2.5VL-7B (the same LLM-side token budget as unpruned F16)

### Falsification Criterion
Re-running Qwen2.5VL-7B at F320/5%, EchoPrune's 5-benchmark average is not more than about 1.5 points above random pruning or FlashVID, or EchoPrune does not beat random pruning by several points on MLVU and VideoMMMU.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x750 at 0x1CBD1E9F7D0>

### Image Kind
table

### Caption
Table 2: Performance on Qwen2.5VL-7B. We keep F16 token budget to compare pruning effects following [6]. EchoPrune demonstrates consistent effectiveness in average scores.

### Arxiv Url
https://arxiv.org/abs/2605.10050

### Openreview Url
https://openreview.net/forum?id=LlfSFn1ZXN

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10050

###  Split
train

---

## Paper 390
### Arxiv Id
2605.10129

### Title
Synthetic Pre-Pre-Training Improves Language Model Robustness to Noisy Pre-Training Data

### Authors
['Xu Guo', 'Runyu Peng', 'Jian Tong', 'Yunhua Zhou', 'haijun Lv', 'Zhihui Lu', 'Qipeng Guo']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM pre-training corpora always keep some noise after curation, and noisy tokens degrade final model quality. Data filtering cannot remove all of it without also dropping useful rare text. This paper asks whether the model itself can be made more tolerant of noise: a short 'pre-pre-training' (PPT) stage on synthetic sequences, run before ordinary pre-training (PT), might give the model a structural prior that makes the later noisy PT less harmful.

### Method
The PPT source is an ensemble of M=1000 fixed, randomly initialized RNN generators (hidden size 64, full 50,304-token vocabulary, temperature 1). For each 2048-token sequence one generator is picked at random. It runs h_t = A e_{x_{t-1}} + W h_{t-1} + b, logits = C h_t + d, and samples the next token. A has std 1/sqrt(V), W and C have std 1/sqrt(H), biases are zero, and W is rescaled to spectral radius 0.9. The generators are never trained. A Pythia-160M model is trained for 500 PPT steps on these sequences and then for 10K PT steps on C4 (effective batch 32, sequence length 2048, AdamW, lr 7e-4, cosine schedule with 500-step warmup, packing). PPT and PT each get their own optimizer schedule.

Noise is injected during PT at the sample level: each training sequence is replaced, with probability p, by tokens drawn uniformly from the vocabulary. The comparison conditions are identical except for the PPT stage: no PPT (baseline), Random i.i.d.-token PPT, k-Shuffle Dyck PPT (k=64), C4 PPT with a matched budget, and RNN PPT. The metric is the final validation loss on clean held-out C4, averaged over 3 seeds.

### Claim
With Pythia-160M, 500 PPT steps and 10K C4 PT steps, RNN-PPT reaches a final clean C4 validation loss of 3.681 ± 0.004 at 30% sample-level noise and 3.761 ± 0.003 at 50% noise. The strongest alternatives score 3.703 (Dyck PPT and C4 PPT) at 30% and 3.786 ± 0.007 (C4 PPT) at 50%, and the no-PPT baseline scores 3.719 and 3.818.

### Claim Source
Table 7 (Appendix C), page 16; same runs shown in Figure 2, page 5

### Metric
Final validation loss on clean held-out C4 (lower is better), mean ± std over 3 seeds

### Comparison
RNN PPT vs. no PPT (baseline), Random PPT, Dyck PPT and budget-matched C4 PPT. All share the same PT data, noise level, PT recipe and PPT step count.

### Falsification Criterion
At 30% or 50% PT noise, RNN-PPT's final C4 validation loss is not lower than that of both Dyck PPT and C4 PPT by more than about one seed std, or it fails to beat the no-PPT baseline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x277 at 0x1CBD1E9F8F0>

### Image Kind
table

### Caption
Table 7: Final C4 validation loss at 160M scale with Random-PPT and C4-PPT included. Values are mean ± standard deviation across three seeds.

### Arxiv Url
https://arxiv.org/abs/2605.10129

### Openreview Url
https://openreview.net/forum?id=9wSLJmqdd1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.10129

###  Split
train

---
