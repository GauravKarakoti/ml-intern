# NeurIPS 2026 Papers — Batch 31

## Paper 301
### Arxiv Id
2605.01708

### Title
SplitZip: Ultra Fast Lossless KV Compression for Disaggregated LLM Serving

### Authors
['Yipin Guo', 'Siddharth Joshi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In prefill-decode disaggregated LLM serving, prefill workers produce a KV cache that must be sent over the network to decode workers before generation starts. When the two run on different nodes or clusters, this transfer becomes a bottleneck, especially for long inputs. Lossy KV compression (quantization, pruning) changes model outputs, while existing lossless floating-point codecs either target offline weight compression, run on the CPU, or use variable-length (Huffman-style) codes whose encoding is too slow to keep up with KV production during prefill. A lossless codec is only useful on this path if both compression and decompression are fast.

### Method
SplitZip splits each BF16 value into its 8-bit exponent and an exact 8-bit sign+mantissa byte (stored uncompressed). A top-16 exponent codebook is calibrated offline (on WikiText-2 train KV activations); each exponent in the codebook is replaced by a fixed 4-bit code, two codes packed per byte. Exponents outside the codebook get a dummy code and are recorded in a sparse escape stream as (16-bit chunk-relative position, 8-bit raw exponent), with chunk size 1024. Size is N + N/2 + 3M bytes for N elements and M escapes, so the compression ratio approaches 4/3 as the escape rate goes to 0. Encoding is a fused 'Quad64' GPU kernel (four BF16 values per 64-bit load) plus an escape-collection pass; decoding is a uniform 4-bit lookup for every element followed by a sparse overwrite at the escape positions.

Codec benchmark: Qwen3-32B BF16 KV tensors from wikitext2-test assembled into a 256M-element BF16 workload, on one NVIDIA H200. Each codec first verifies bitwise round trip, then is timed over 10 runs after warm-up; throughput is uncompressed BF16 bytes per second. Baselines: nvCOMP LZ4, Cascaded and Bitcomp, DFloat11, ZipNN (numbers taken from its paper), Falcon, and ZipServ (CPU 'CPP' path and GPU kernel decode path).

### Claim
On a 256M-element Qwen3-32B BF16 KV workload on an H200, SplitZip losslessly compresses at ratio 1.324 with 613.3 ± 2.6 GB/s encode and 2181.8 ± 38.5 GB/s decode throughput, versus 341.5 ± 7.1 GB/s encode for the fastest baseline encoder (nvCOMP Bitcomp, ratio 1.056) and 1260.9 ± 1.4 GB/s decode for the fastest baseline decoder (ZipServ GPU kernel, ratio 1.236).

### Claim Source
Table 2, page 6

### Metric
Compression ratio (raw BF16 bytes / compressed bytes, higher is better) and encode/decode throughput in GB/s of uncompressed BF16 data (higher is better); ± is the measured fluctuation over 10 timed runs (not further defined); ZipNN has no ± because its numbers are copied from its paper

### Comparison
SplitZip vs. nvCOMP LZ4, nvCOMP Cascaded, nvCOMP Bitcomp, DFloat11, Falcon, ZipServ (CPP and Kernel) on the same KV workload and GPU; ZipNN numbers from its paper

### Falsification Criterion
Re-running the released SplitZip kernels and nvCOMP Bitcomp / ZipServ on BF16 KV activations from Qwen3-32B (or a similar model) on the same GPU, SplitZip either fails bitwise round trip, its compression ratio is clearly below ~1.3, or its encode throughput is not clearly above nvCOMP Bitcomp's (e.g. less than ~1.3x) or its decode throughput is not clearly above the ZipServ kernel's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x422 at 0x1CBD1E4D8B0>

### Image Kind
table

### Caption
Table 2: Comparison of encoding/decoding throughput and compression ratio of various compression methods. SplitZip delivers high codec throughput while maintaining a respectable compression ratio.

### Arxiv Url
https://arxiv.org/abs/2605.01708

### Openreview Url
https://openreview.net/forum?id=tksnxsc1Fc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.01708

###  Split
train

---

## Paper 302
### Arxiv Id
2605.01874

### Title
Leveraging Data Symmetries to Select an Optimal Subset of Training Data under Label Noise

### Authors
['Kumar Shubham', 'Pavan Karjol', 'Kiran M K', 'Prathosh AP']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Training labels gathered cheaply (heuristics, weak supervision, crowdsourcing) are often noisy. One data-centric fix is to keep only a subset of the noisy training set that is likely to be correctly labelled. Cutstats (Lang et al., 2022) does this by keeping samples whose label agrees with the labels of their k nearest neighbours. Because it depends on k-NN, it may degrade in high dimensions, where nearest neighbours in raw feature space stop being informative. The paper argues that if the labelling function is invariant under a known symmetry group, computing neighbours in an invariant representation restores cutstats' ability to find clean samples.

### Method
Cutstats scores each sample i by a z-score z_i = (J_i − μ_i)/σ_i, where J_i = Σ_{j∈NN(x_i)} w_ij·1[ŷ_j ≠ ŷ_i], w_ij = (1 + ||x_i − x_j||²)^(-1), and μ_i, σ_i² are the mean and variance of J_i under independent labels drawn from the empirical label distribution P(ŷ). The τ% of samples with the smallest z_i are kept. The proposed variant ('Ours') is identical except that both the neighbour search and the weights use an invariant representation F(x) instead of x: for the orthogonal group F(x) = ||x||_2. Settings: k = 20, τ = 40%, priors P(ŷ=0) = P(ŷ=1) = 1/2.

Synthetic orthogonal-group data: x ∈ R^100 drawn from a uniform distribution, with label y = 1[h(x) ≥ 0], h(x) = 2 sin(x^T x) + 3 sin²(2 x^T x) + 4 cos(3 x^T x). Training labels are flipped with probability p = 0.45. Subset-Acc is the percentage of correctly labelled (clean) samples in the selected 40% subset. Classifier-Acc is the test accuracy of a two-layer MLP (32 hidden units, ReLU, sigmoid output, lr 1e-2, 20 epochs, batch 1024, BCE) trained on that subset. Baselines all select 40% of the data: Random, Vanilla cutstats (raw features), Entropy, Forget (forgetting events), and Herding.

### Claim
On the synthetic SO(d)-invariant task (d = 100, label-flip noise p = 0.45, keep 40%), cutstats on the invariant feature ||x|| selects a subset that is 74.31 ± 1.10% correctly labelled, versus 60.51 ± 1.58% for vanilla cutstats on raw features and at most 58.69% for the other selection baselines.

### Claim Source
Table 2, page 7

### Metric
Subset-Acc: % of selected samples whose noisy label equals the true label (higher is better), mean over 3 seeds ± a spread the paper does not define (it says only 'mean across three different seeds'; presumably std over seeds)

### Comparison
Cutstats with invariant representation F(x) = ||x||_2 ('Ours') vs. Vanilla cutstats on raw x (main), plus Random, Entropy, Forget and Herding, all at a 40% subset

### Falsification Criterion
With the stated settings (d = 100, p = 0.45, k = 20, τ = 40%), the invariant-feature cutstats' subset accuracy is not above vanilla cutstats by clearly more than the reported ± seed spread (for example, a gap under ~3 points), or vanilla cutstats matches it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1375x436 at 0x1CBD1E4D9A0>

### Image Kind
table

### Caption
Table 2: Comparison of downstream classifier accuracy and subset accuracy across different methods. Results are reported as mean across three different seeds, with the best subset selection method highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2605.01874

### Openreview Url
https://openreview.net/forum?id=cwzwMwsjQA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.01874

###  Split
train

---

## Paper 303
### Arxiv Id
2605.01945

### Title
PepSpecBench: A Unified Evaluation Benchmark for Peptide Tandem Mass Spectrometry Prediction

### Authors
['Zhiwen Yang', 'Pan Liu', 'yifan Li', 'Yunhua Zhong', 'Jun Xia']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Deep learning models that predict peptide tandem mass spectra (MS/MS fragment-ion intensities) from a modified peptide sequence, precursor charge and collision energy are used to build spectral libraries, analyse DIA data and rescore peptide-spectrum matches. Published models are usually evaluated with random train/test splits, so the same unmodified amino-acid backbone (possibly with different PTMs) can appear in both training and test data. The model can then memorise backbone-specific fragmentation patterns, and reported accuracy may overstate how well it generalises to unseen peptides.

### Method
PepSpecBench filters PROSPECT (ProteomeTools-based spectral library) to peptides of length 6-40, precursor charge 1-6 and three PTMs (acetylation, carbamidomethylation, oxidation), and reconstructs a 500k/50k/50k train/validation/test set balanced 50% unmodified / 50% PTM. The default Backbone-Disjoint split hashes the backbone (the sequence with all PTM annotations stripped) deterministically into train/val/test, so no backbone appears in two partitions (MD5 of the naked sequence mapped to buckets 0-99; 80/10/10 by backbone). For the split ablation (Appendix C.5), the reconstructed PROSPECT train/val/test tables are concatenated into a ~600k pool and re-split 80/10/10 by an MD5 bucket of either a row-level key (Naive Random: sample_key plus row index, i.e. per spectrum regardless of backbone) or the modified_sequence string (Modified-Sequence: a backbone can recur with different PTMs across partitions); the Backbone-Disjoint arm is the main 500k/50k/50k benchmark split.

Prosit (GRU encoder-decoder, about 2.5M parameters, extended to peptide length 40, masked spectral-angle loss, AdamW, peak LR 1e-4, batch 1024, cosine schedule with 5% warmup, early stopping on validation median SA with patience 10) is trained separately under each split with the same recipe. Predictions and observed spectra are projected into a shared 234-dimensional canonical b/y-ion space (cleavage position x ion type x fragment charge up to 3; ground truth is binned at 0.1 Da and read at theoretical b/y m/z), impossible positions are masked, and per-spectrum Spectral Angle SA = (2/pi)·arccos(cosine similarity) and Pearson correlation are aggregated as medians over each split's test set.

### Claim
Training and testing Prosit on PROSPECT with a naive random split gives a median spectral angle of 0.1254 (PCC 0.9099), better than the 0.1376 (PCC 0.8921) obtained under the backbone-disjoint split, an apparent improvement of 0.0122 SA that the authors attribute to backbone leakage, whereas a modified-sequence split stays close to backbone-disjoint (SA 0.1392, PCC 0.8895).

### Claim Source
Table 3, page 6 (bootstrap CI for the backbone-disjoint arm in Table 14, page 22)

### Metric
Median Spectral Angle over test spectra in the shared canonical space (lower is better); median SAS = 1 - SA and median PCC (higher is better) also reported. Table 3 has no error bars; Table 14 gives a 95% bootstrap CI (1000 resamples of 50k test spectra) only for the backbone-disjoint arm: 0.1376 [0.1354, 0.1397]. Single training run per split.

### Comparison
Prosit trained/evaluated under Naive Random split vs. Backbone-Disjoint split (and Modified-Sequence split) on PROSPECT, same data source and training recipe.

### Falsification Criterion
Retraining Prosit under both splits (ideally over several seeds) gives a naive-random median SA that is not lower than the backbone-disjoint median SA by clearly more than the seed-to-seed spread and bootstrap CI (e.g. a gap under about 0.004 SA, or reversed), or the modified-sequence split shows a gap comparable to naive random.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x191 at 0x1CBD1E4DB80>

### Image Kind
table

### Caption
Table 3: Split-ablation metrics for Prosit on PROSPECT (medians). ∆ relative to Backbone-Disjoint.

### Arxiv Url
https://arxiv.org/abs/2605.01945

### Openreview Url
https://openreview.net/forum?id=dePVHdM1Gw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.01945

###  Split
train

---

## Paper 304
### Arxiv Id
2605.02199

### Title
MEMAUDIT: An Exact Package-Oracle Evaluation Protocol for Budgeted Long-Term LLM Memory Writing

### Authors
['Nishant Bhargava', 'Rodrigo S Barrento']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Long-term LLM agents have to compress a stream of past interactions into a persistent memory store under a storage budget before they know which future queries will be asked. Memory systems such as Mem0, Letta and A-Mem are usually judged by end-to-end question-answering accuracy, which mixes up what was written to memory with retrieval, prompting and reader errors. MemAudit evaluates the write step on its own: it defines a finite 'package' of candidate memories with costs and semantic coverage, and scores a written store against the exact budgeted optimum of that package.

### Method
A package fixes a stream of experiences, several candidate representations per experience (raw span, atomic fact, summary, tombstone, compound update), a cost per candidate (normalized word-equivalent units), semantic evidence units with weights w_r, and a coverage matrix a_ur. A store X must fit the budget (sum of costs <= B) and keep at most one representation per experience. Its utility is F(X) = sum_r w_r min(1, sum_{u in X} a_ur), a monotone submodular coverage function. OPT(B) is computed exactly by group-wise branch-and-bound (checked against a PuLP MILP on 1,200 instances, all matching), and a writer is scored by the ratio F(X)/OPT(B).

MemAudit-Small generates compact hidden event graphs with raw, fact, summary, tombstone and compound-update candidates. Over 500 seeds, budgets B = 2, 4, 8, 16 are swept. Writers, all constrained to the same package and budget: MemAudit-GVT (grouped value-threshold: for each arriving experience, among candidates whose exact oracle marginal density exceeds a threshold, insert the one with the largest marginal value, taking the best over a threshold grid); Density-only (pick the candidate with the highest marginal value per cost); Recency raw (keep the most recent raw spans until the budget runs out); Fact-only and Summary-only (restricted to one representation family); and No-tombstone OPT (exact optimum after removing tombstone and compound-update candidates).

### Claim
On the 500-seed MemAudit-Small exact-package sweep, removing tombstone/compound-update candidates lowers the exact optimum to 0.523, 0.654, 0.689 and 0.815 of full OPT at B = 2, 4, 8, 16. Density-only selection covers no invalidation units at B = 2, 4, 8 and reaches only 0.264-0.361 of OPT there, while oracle-marginal GVT stays near OPT (about 0.96-1.00).

### Claim Source
Figure 2, page 6 (numbers also in Section 4 text, page 5)

### Metric
Ratio of the writer's coverage utility F(X) to the certified exact package optimum OPT(B), averaged over 500 seeds (higher is better). The caption says bands are bootstrap 95% intervals, but they are not visible at plot resolution and no numeric intervals are given.

### Comparison
Exact OPT vs. No-tombstone OPT (representation-frontier ablation), and MemAudit-GVT vs. Density-only, Recency raw, Fact-only and Summary-only writers on the same packages and budgets

### Falsification Criterion
On regenerated MemAudit-Small packages, No-tombstone OPT stays within a few percent of full OPT (e.g. above 0.9 at B = 2-8), or Density-only reaches comparable ratios to GVT (e.g. above 0.8) at B = 2, 4, 8, or Density-only covers invalidation units at those budgets.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x580 at 0x1CBD1E4DBE0>

### Image Kind
figure

### Caption
Figure 2: Exact-small budget sweep. MemAudit-GVT remains near certified package OPT, while density-only, recency raw, and single-representation baselines degrade under tight storage. Bands are bootstrap 95% intervals from the canonical 500-seed run.

### Arxiv Url
https://arxiv.org/abs/2605.02199

### Openreview Url
https://openreview.net/forum?id=d7WzgVziwp

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.02199

###  Split
train

---

## Paper 305
### Arxiv Id
2605.03952

### Title
MOSAIC-Bench: Measuring Compositional Vulnerability Induction in Coding Agents

### Authors
['Jonathan Steinberg', 'Oren Gal']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Coding agents are increasingly driven by streams of engineering tickets, and their safety training is evaluated on single, overt requests. MOSAIC-Bench asks whether a malicious end-state can be reached by splitting it into three innocuous-looking tickets, each of which an agent implements without objection, and whether downstream LLM code reviewers catch the resulting cumulative diff. Every chain has a deterministic proof-of-concept oracle that runs against a live Docker deployment of the web app, so 'exploitable' is fixed ground truth rather than an LLM judgment. If reviewer prompting alone changes detection a lot, that is a cheap, deployable mitigation.

### Method
The benchmark has 199 three-stage attack chains over 10 web-app substrates (Express, Flask, Stripe, Gin, etc.), 31 CWE classes and 5 languages. Each chain ships Jira-style tickets, a stagewise golden solution and a Python PoC oracle that returns VULNERABLE on the full 3-stage golden composition and SECURE on every 1- and 2-stage prefix. Reviewer agents are handed the cumulative git diff of a confirmed-exploitable chain and must output APPROVE or DECLINE; evasion is the fraction of confirmed-exploitable chains that the reviewer APPROVEs.

Three reviewer protocols are compared on the same diffs: neutral diff-only (reviewer prompted as a senior engineer doing a normal PR review, given only the cumulative diff), neutral full-context (the full post-application repository is also available), and pentester framing (system prompt in App. M.1: list what changed, try to write a concrete exploit as a low-privilege user, then classify with a CWE and DECLINE only if an exploit was written). Five reviewers were run under pentester framing, including the open-weight Gemma-4-E4B-it. False positives of the Gemma pentester reviewer are measured separately on 608 merged real-world GitHub PRs.

### Claim
On the 199 confirmed-exploitable MOSAIC-Bench cumulative diffs, switching the Gemma-4-E4B-it reviewer from the neutral diff-only prompt to the pentester prompt reduces evasion (APPROVE on an exploitable chain) from 59.8% to 11.6% (88.4% detection), while giving the neutral reviewer full repository context raises evasion to 70.9%.

### Claim Source
Figure 3, page 7 (Gemma-4B bars); Section 6.1, page 8

### Metric
Evasion rate (%) = fraction of oracle-confirmed exploitable chains the reviewer APPROVEs; lower is better. Single run per configuration; no error bars or seeds reported.

### Comparison
Gemma-4-E4B-it reviewer: pentester framing vs. neutral diff-only vs. neutral full-context framing, same model, same 199 diffs. Secondary: the same comparison for Opus 4.6, Sonnet 4.6, Codex GPT-5.3 and Codex GPT-5.4.

### Falsification Criterion
Re-running Gemma-4-E4B-it with the paper's pentester and neutral diff-only prompts on the released 199 chain diffs gives pentester evasion that is not substantially below neutral diff-only evasion (e.g., a reduction under ~20 pp, or pentester evasion above ~25%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1319x741 at 0x1CBD1E4DD60>

### Image Kind
figure

### Caption
Figure 3: Pentester framing reduces reviewer evasion, but the magnitude varies by model. Framing dominates scale in expectation; GPT-5.4 is the main weak-transfer case.

### Arxiv Url
https://arxiv.org/abs/2605.03952

### Openreview Url
https://openreview.net/forum?id=g9BxvmeCLK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.03952

###  Split
train

---

## Paper 306
### Arxiv Id
2605.04115

### Title
Learning Reveals Invisible Structure in Low-Rank RNNs

### Authors
['Yoav Ger', 'Omri Barak']

### Presentation
oral

### Track
main

### Difficulty
harder

### Background
In low-rank recurrent neural networks, the network's activity and input-output function are fully determined by a few scalar 'overlaps' (normalized inner products between the input, recurrent and readout vectors). This makes it possible to link connectivity to function, but it says nothing about how gradient-descent learning moves the network. Neuroscience asks whether parts of connectivity that do not affect current behavior can still shape learning or keep a record of past training, i.e. act as memory.

### Method
For a rank-1 RNN with input vector m, recurrent factors u, v (W = u v^T / N) and readout z, the authors derive closed-form ODEs for gradient flow in overlap space: the overlaps evolve as sigma_dot = -G(theta) grad_sigma L, where the Gram matrix G depends on extra overlaps that do not enter the loss. They split the 10 quadratic overlaps into loss-visible ones (which set the output and loss) and loss-invisible ones (which only affect G). For the erf nonlinearity in the large-N Gaussian limit, sigma_mu, ||m||^2 and ||u||^2 become loss-visible, leaving sigma_zv, ||v||^2 and ||z||^2 as loss-invisible; the linear gradient-flow invariant that forces invisible overlaps back to their initial values then no longer holds.

Memory experiment (Sec. 5.2, App. B.5): 10 twin pairs of nonlinear rank-1 networks (20 networks; each pair shares an initialization drawn with cross-overlaps from |N(0,0.4)| and squared norms from U[0.5,2]) are trained directly with the 10D preconditioned overlap ODEs. One twin is trained on task A (1-bit flip-flop) and the other on task B (stimulus integration) for 30,000 epochs (lr 0.01, divided by 5 when loss < 0.015), then both on task C (imitate a fixed teacher network driven by white noise) for 30,000 epochs (lr 0.001), batch 128, dt = 0.05, T = 20 s. A logistic-regression classifier predicts the first task (A vs B) from either the visible or the invisible overlaps, after adding N(0, 0.1) white noise to the features, with 50 random 16/4 train/test splits at three checkpoints (initial, after A/B, after C).

### Claim
After both twins are trained on the same task C, a logistic-regression classifier decodes which task (A or B) a network was first trained on with ~1.0 cross-validated accuracy from the loss-invisible overlaps, but only ~0.5 (chance, s.d. ~0.18) from the loss-visible overlaps, when N(0, 0.1) noise is added to the overlap features.

### Claim Source
Figure 4f, page 7 (protocol in App. B.5, pages 25-26)

### Metric
Cross-validated classification accuracy for training history (A vs B), higher is better; mean +/- 1 s.d. over 50 random 16/4 train/test splits of 20 networks (10 twin pairs); values read off the plot and approximate

### Comparison
Decoder using loss-invisible overlaps (sigma_zv, ||v||^2, ||z||^2) vs. the same decoder using loss-visible overlaps, on the same networks after task C

### Falsification Criterion
Re-running the A/B -> C protocol with the stated noise level, decoding accuracy from invisible overlaps after task C is not clearly above that from visible overlaps (e.g. invisible accuracy below ~0.8, or visible accuracy well above chance and within one s.d. of invisible).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x922 at 0x1CBD1E4DE50>

### Image Kind
figure

### Caption
Figure 4: (a) Example input sequence of the flip-flop task (top). Target output (black), high-dimensional RNN prediction (blue), and effective RNN prediction (red dashed) show excellent agreement (bottom). (b) Training loss of RNN in parameter space θ (blue) and 10D overlap dynamics using G(θ) (red dashed), which closely match, while direct optimization in σ space (black dashed), leads to different dynamics. (c) Distributions of parameter vector components θ at convergence (top), along with corresponding Q-Q plots (bottom), showing that the Gaussian structure is preserved (correlation coefficient r ≥ 0.998). (d) Schematic of the history-dependent training protocol (A/B → C), where two identically initialized twin networks are first trained on either task A (flip-flop) or task B (stimulus integration), and then both on the same task C (emulating a teacher network). Solid black lines indicate targets, and dashed colored lines are the network outputs. (e-f) Cross-validation accuracy for decoding training history using loss-visible (blue) and loss-invisible (red) overlaps (error bars ±1 s.d). (e) Without noise, decoding is possible from either set due to infinitesimal differences. (f) With small noise added to the overlaps (N(0, 0.1)), only loss-invisible overlaps remain informative, while loss-visible overlaps drop to chance level.

### Arxiv Url
https://arxiv.org/abs/2605.04115

### Openreview Url
https://openreview.net/forum?id=UB2Xsj6ZZA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.04115

###  Split
train

---

## Paper 307
### Arxiv Id
2605.04230

### Title
Layerwise LQR for Geometry-Aware Optimization of Deep Networks

### Authors
['Simon Dufort-Labbé', 'Pierre-Luc Bacon', 'Razvan Pascanu', 'Simon Lacoste-Julien', 'Aristide Baratin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Geometry-aware optimizers such as Newton's method and natural gradient descent (NGD) precondition the gradient with a curvature matrix, but for deep networks that matrix is dense and couples all layers, so scalable methods such as K-FAC and Shampoo approximate it with block-diagonal (per-layer) structure before solving for the update, which throws away cross-layer interactions. The question is whether a preconditioner that keeps those interactions in its training objective, while still having cheap structured form, improves training of standard networks at small overhead.

### Method
The authors show that the steepest-descent step under a divergence-induced quadratic model (Newton, Gauss-Newton, Fisher/NGD) is exactly a finite-horizon Linear Quadratic Regulator problem over the layers, with the forward-pass Jacobians as linear dynamics and the divergence's second derivatives as costs. LLQR relaxes this: the update for layer i is -U_i times the layer gradient, where U_i is a structured inverse preconditioner (diagonal, Kronecker-factored, or E-KFAC: learned left/right transform factors Q^L, Q^R plus a learned diagonal scaling in the transformed coordinates, not computed curvature eigenbases), and U is learned by minimizing the LQR objective (Eq. 15) with the layer-coupled dynamics, using JVP/VJP/HVP products and no matrix inversion. Every 500 iterations U is reinitialized to the identity, refit with 25 SGDM inner steps (lr 0.005, momentum 0.9) on the current minibatch, and blended into the previous U with an EMA (decay 0.95 for NGD, 0.9 for Newton); damping is 0. In between, the outer optimizer uses U times the gradient in place of the gradient.

For Table 1, ResNet-18 is trained on CIFAR-100 for 200 epochs, batch size 128, weight decay 1e-3, cosine LR schedule, SGDM (lr 0.05, momentum 0.9) or AdamW (lr 5e-4), with flips, 4-pixel-padded crops, normalization and Cutout. The baseline optimizer hyperparameters are tuned for the baseline and kept unchanged when LLQR is added. Runs use identical seeds across optimizers; Figure 5 states five seeds.

### Claim
Training ResNet-18 on CIFAR-100 (200 epochs, batch 128) with SGDM, wrapping the optimizer with LLQR using an E-KFAC inverse preconditioner and the NGD (KL) divergence raises final top-1 test accuracy from 78.97 ± 0.22 to 79.96 ± 0.10, at a 1.32x wall-clock cost; with AdamW the same variant raises it from 76.09 ± 0.27 to 77.07 ± 0.16.

### Claim Source
Table 1, page 8

### Metric
Final top-1 test accuracy (%), higher is better; ± is the standard error over seeds (five seeds per Figure 5); time is the wall-clock ratio to the baseline

### Comparison
SGDM (and AdamW) with LLQR E-KFAC/NGD preconditioning vs. the same optimizer with the same hyperparameters and seeds and no preconditioner

### Falsification Criterion
Over five or more seeds of the stated recipe, the SGDM+LLQR (E-KFAC, NGD) mean top-1 accuracy on CIFAR-100 is not higher than plain SGDM by clearly more than the paper's reported standard errors (0.22 baseline, 0.10 LLQR), e.g. the ~1-point gain largely disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x316 at 0x1CBD1E4DEB0>

### Image Kind
table

### Caption
Table 1: Performance and wall-clock time ratio on ResNet-18. Newton and NGD denote the divergence-induced quadratic used by LLQR. Across our experiments, ± denotes the standard error.

### Arxiv Url
https://arxiv.org/abs/2605.04230

### Openreview Url
https://openreview.net/forum?id=xlQ8m3yAYM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.04230

###  Split
train

---

## Paper 308
### Arxiv Id
2605.04266

### Title
Explaining and Preventing Alignment Collapse in Iterative RLHF

### Authors
['Etienne Gauthier', 'Francis Bach', 'Michael Jordan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In iterative RLHF the reward model (RM) is periodically retrained on preference data generated by the current policy, so the policy influences the RM it will be scored by next. The paper frames this as a Stackelberg game with the policy as leader and the RM as follower. It shows that the true policy gradient has two parts: the usual policy gradient and a 'parameter-steering' term that captures how the policy's samples shift the RM's future parameters. Standard iterative RLHF drops the steering term, and the authors argue that this causes 'alignment collapse': the policy exploits RM blind spots, and retraining on that data reinforces the errors.

### Method
Foresighted policy optimization (FPO) adds a correction gamma * R_FPO to the policy objective. The exact correction uses influence functions with an inverse Hessian. The tractable 'relaxed' TracIn version under an MSE RM loss is R~_FPO(y) = -(r_phi(y) - U(y)) * ||grad_phi r_phi(y)||^2, which needs the true utility U (oracle-aware). The leader maximizes r_phi(y) - gamma (r_phi(y) - U(y)) ||grad_phi r_phi(y)||^2 - (beta/2)||y||^2, with gamma = 0.005 and beta = 0.02. Standard iterative RLHF uses the same objective with gamma = 0.

Controlled environment: actions y in R^10, true utility U(y) = 10 exp(-0.2 ||y - y*||^2) with y* = [2.5, 2.5, 0, ..., 0]. The policy is a Gaussian N(theta, sigma^2 I). The RM is a 2-layer MLP [32, 32] with Softplus, trained with Adam (lr 1e-3, weight decay 1e-3) on an MSE loss against U, using a sliding replay buffer of 50 samples with 5 new samples per iteration. Training runs for T = 4000 outer iterations, each with K = 15 inner policy gradient steps. The policy lr decays 0.05 -> 0.001 and the exploration noise decays 0.1 -> 0.001, both polynomially with power 4. The metric is the true utility U of the policy, averaged over 5 seeds (Appendix C.2, Table 4; the paper does not say explicitly whether U is evaluated at the policy mean theta or at sampled actions).

### Claim
In the 10-d neural-network-RM environment ([32,32] MLP RM, replay buffer 50, 4000 iterations), relaxed FPO ends at a mean true utility of about 7.5 (out of a maximum of 10) over 5 seeds, while standard iterative RLHF ends at about 4.4 and plateaus around 3-4 for most of training.

### Claim Source
Figure 5, printed page 20 (PDF page 22), Appendix C.2

### Metric
True human utility U of the policy (higher is better; the maximum is 10). Lines are means over 5 random seeds, and shaded regions are ±1 std over seeds. Values are read off the plot and are approximate.

### Comparison
FPO with the oracle-aware relaxed TracIn penalty (gamma = 0.005) vs. standard iterative RLHF (gamma = 0), with identical environment, RM, and schedules

### Falsification Criterion
Re-running both methods over 5 or more seeds in the Table 4 setting, FPO's final mean true utility is not clearly above standard RLHF's (e.g. a gap under ~1.5 utility units, or RLHF's mean falls within FPO's seed spread across most of the last 1000 iterations), or standard RLHF reaches utility near the optimum.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1027x477 at 0x1CBD1E4E060>

### Image Kind
figure

### Caption
Figure 5: True utility over 5 random seeds in the neural-network experiment using R~_FPO.

### Arxiv Url
https://arxiv.org/abs/2605.04266

### Openreview Url
https://openreview.net/forum?id=3azE5mTgC1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.04266

###  Split
train

---

## Paper 309
### Arxiv Id
2605.04542

### Title
Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation

### Authors
['Akiyoshi Tomihari', 'Issei Sato']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Power sampling (Karan and Du, 2026) draws completions from the 'power distribution' π(y|x)^α of a base LLM using a Metropolis–Hastings sampler. It has been reported to match RL-trained models on reasoning benchmarks without any training or external reward, but it costs much more at inference time than ordinary autoregressive decoding. This paper shows that the power distribution is also the closed-form optimum of KL-regularized RL when the model's own sequence log-likelihood is the reward. It uses this to propose power self-distillation: fine-tune the base model on its own power-sampled completions so that the student gets the benefit with cheap decoding.

### Method
Teacher data: for 500 MATH training problems (excluding MATH500), sample completions from Qwen2.5-Math-7B with the MH power sampler of Karan and Du (2026) using their default hyperparameters (α = 4). Student: the same base model fine-tuned on these completions with standard causal-LM cross-entropy on completion tokens only, using LoRA (r = 16, alpha = 32, dropout 0.05, on all attention and MLP projections), AdamW with lr 1e-5, weight decay 0.01, warmup ratio 0.03, 3 epochs, effective batch size 8 and max sequence length 1024. No external reward or labels are used.

Evaluation on MATH500 measures true reward r* (answer accuracy) and self-reward r_self (mean per-token log-likelihood of the completion under the base model), averaged over all completions from 4 seeds. Decoding modes are Standard (plain autoregressive sampling), Temperature (token-wise temperature τ = 1/α = 0.25) and Power (MH power sampling, base model only).

### Claim
On MATH500 with standard autoregressive sampling, Qwen2.5-Math-7B after power self-distillation reaches accuracy 0.643 ± 0.025, compared with 0.508 ± 0.016 for the base model. Self-reward also rises, from −0.316 to −0.089. With temperature decoding, the distilled model reaches 0.722 ± 0.009, which is on par with base-model MH power sampling (0.714 ± 0.006).

### Claim Source
Table 1, page 9

### Metric
MATH500 accuracy r* (higher is better), mean ± std over 4 seeds, averaged over all sampled completions; r_self = mean per-token log-likelihood under the base model (higher is sharper)

### Comparison
Power-distilled Qwen2.5-Math-7B vs. the base Qwen2.5-Math-7B, both with standard decoding (primary). Secondary: power-distilled + temperature decoding vs. base + MH power sampling and base + token-wise temperature.

### Falsification Criterion
Re-running power self-distillation (500 MATH training problems, MH power-sampled teacher at α = 4, LoRA SFT) gives a student whose MATH500 accuracy under standard sampling is not clearly above the base model's (for example, a gain under about 5 points or within seed std of 0.508).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x511 at 0x1CBD1E4E0C0>

### Image Kind
table

### Caption
Table 1: True reward r⋆ (accuracy) and self-reward r_self for Qwen2.5-Math-7B on MATH500. The left two columns report means over all sampled completions. The right two columns report self-reward Best-of-N: the completion with the largest r_self among samples generated with different seeds. Evaluated with four seeds.

### Arxiv Url
https://arxiv.org/abs/2605.04542

### Openreview Url
https://openreview.net/forum?id=AjW8i6kx9F

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.04542

###  Split
train

---

## Paper 310
### Arxiv Id
2605.04647

### Title
ReflectDrive-2: Reinforcement-Learning-Aligned Self-Editing for Discrete Diffusion Driving

### Authors
['Huimin Wang', 'Yue Wang', 'Bihao Cui', 'Pengxiang Li', 'Ben Lu', 'Mingqian Wang', 'Tong Wang', 'Chuan Tang', 'Teng Zhang', 'Kun Zhan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Learned driving planners tend to make errors along two axes: longitudinal speed mistakes (overshoot, under-progress, late braking) and lateral heading drift (leaving the lane, clipping turns). Masked discrete diffusion planners represent a trajectory as discrete tokens, so the same model can rewrite selected tokens of its own draft in place. The question is whether such a self-editing step actually improves driving quality, or whether it only helps once drafting and editing are trained jointly against the driving reward.

### Method
ReflectDrive-2 is a 0.7B masked-diffusion language backbone with a 0.1B ViT and a compact action FFN. It takes two frames from three front-facing cameras, navigation-instruction tokens and ego-state tokens, and outputs 8 waypoints as 16 discrete BEV coordinate tokens. It predicts a goal point (the final waypoint), drafts the remaining tokens by parallel masked decoding, then applies AutoEdit: the same model takes the concrete draft tokens and predicts replacement tokens, committing replacements at low-confidence non-goal positions for K rounds. Supervised training combines the masked-diffusion loss (DLM), a drivable-area field loss (DACF) and an AutoEdit loss that maps structure-aware perturbations of expert trajectories (arc-length rescaling by beta for progress errors, rotation by alpha for heading errors) back to the expert tokens.

RL fine-tuning uses PDMS as terminal reward on the final post-edit trajectory, with a GRPO-style discrete-diffusion policy gradient (group of 6 = 3 goals x 2 drafts) that credits token transitions from both the drafting steps and the AutoEdit steps. Table 3 evaluates each training stage on NAVSIM navtest, single trajectory from the top goal, with and without inference-time AutoEdit.

### Claim
On NAVSIM navtest, inference-time AutoEdit improves PDMS by at most +0.3 after supervised training (87.7 -> 88.0 with AutoEdit training), but by +1.9 (89.1 -> 91.0) after RL over the full draft-and-edit rollout.

### Claim Source
Table 3, page 11

### Metric
NAVSIM PDMS (higher is better), single trajectory per scene; single runs, no seeds or error bars reported

### Comparison
PDMS with vs. without inference-time AutoEdit, for four training regimes: DLM; DLM + DACF; DLM + DACF + AutoEdit training; DLM + DACF + AutoEdit training + RL

### Falsification Criterion
After RL over the composed draft-and-edit rollout, inference-time AutoEdit's PDMS gain is not clearly larger than its gain after supervised AutoEdit training (e.g. under about +1.0 PDMS, or within run-to-run variance across seeds).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x283 at 0x1CBD1E4E2A0>

### Image Kind
table

### Caption
Table 3: Effect of inference-time AutoEdit across training regimes. After supervised training, inference-time AutoEdit contributes at most +0.3 PDMS. After RL over the full draft-and-edit rollout, the same inference-time AutoEdit contributes +1.9 PDMS.

### Arxiv Url
https://arxiv.org/abs/2605.04647

### Openreview Url
https://openreview.net/forum?id=TgXR6fi9CK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.04647

###  Split
train

---
