# NeurIPS 2026 Papers — Batch 34

## Paper 331
### Arxiv Id
2605.06304

### Title
A multi-scale information geometry reveals the structure of mutual information in neural populations

### Authors
['Simone Azeglio', 'Steeve Laquitaine', 'Ulisse Ferrari', 'Matthew Chalk']

### Presentation
oral

### Track
main

### Difficulty
standard

### Background
Representational geometries define distances between stimuli according to how well a neural population tells them apart. They are used to compare brain areas, brains with networks, and representations over learning, but different ways of building them lead to different conclusions. The Fisher information metric is the standard noise-aware choice, but it is purely local. For high-dimensional stimuli such as images, it also depends on gradients of a fitted encoding model in directions the data barely constrain, so its structure may reflect the model more than the neurons.

### Method
The paper derives a 'multi-scale Fisher' metric G(x) = integral over t of the Gaussian-smoothed Fisher information of the stimulus diffused to scale t. Half of its expected trace equals the mutual information I(R;X). G(x) is estimated with a response-conditioned diffusion model (68M-parameter UNet trained on 100k grayscale 64x64 TinyImageNet images, conditioned on the 50-dimensional responses predicted by an encoder plus Gaussian noise with sigma = 0.22, with classifier-free-guidance dropout). Tweedie's identity turns the diffused Fisher into differences of noise predictions under two sampled responses (Algorithm 1: 24 timesteps x 200 Monte Carlo samples per image). An SVD then gives the top-50 eigenvectors. The baseline is the ordinary Fisher J(x) = Jf^T Jf / sigma^2, computed from the encoder Jacobian.

Encoders are fitted to the 50 most reliable multi-unit channels each from V1 and V4 in the Papale et al. TVSD macaque dataset (THINGS images). Each encoder has a frozen ImageNet backbone (InceptionV3 truncated at Conv2d_4a_3x3, or ResNet-50 at layer1.0) and a per-neuron Gaussian spatial-attention readout, with test r of about 0.70-0.78 for both. One diffusion model is trained per (area, encoder) pair. For the first 200 TinyImageNet validation images, subspace alignment A_k = (1/k)||V_A^T V_B||_F^2 between the top-k eigenvectors is computed. It compares the same area across architectures (Inc vs Res, V1 and V4) with the same architecture across areas (V1 vs V4, Inception and ResNet), separately for G(x) and J(x).

### Claim
For the multi-scale metric G(x), top-k eigenvector subspaces from Inception and ResNet encoders fitted to the same area align far better (about 0.79-0.81 at k = 10) than one architecture fitted to V1 vs V4 (about 0.43-0.44). For the Fisher information J(x) the ordering reverses (same area across architectures about 0.10-0.11 vs same architecture across areas about 0.24-0.32). At k = 10, both orderings hold in each of the 200 test images (Wilcoxon p < 0.001).

### Claim Source
Figure 4D-E, page 9 (Bures-Wasserstein check in Figure 9, page 28)

### Metric
Subspace alignment A_k in [0,1] (mean squared cosine of the principal angles between top-k eigenvector subspaces), averaged over 200 test images, higher = more similar; shading = s.e.m. across images (very narrow); per-image Wilcoxon signed-rank tests at k = 10. No variability across encoder or diffusion-model training seeds is reported.

### Comparison
Cross-architecture/same-area alignment (Inc vs Res in V1; Inc vs Res in V4) vs. same-architecture/cross-area alignment (V1 vs V4 with Inception; V1 vs V4 with ResNet), for G(x) vs. for the Fisher baseline J(x)

### Falsification Criterion
With independently trained Inception and ResNet encoders and diffusion models, G(x) cross-architecture alignment at k = 10 is not clearly above its cross-area alignment (for example, the gap is under about 0.1 or holds in only a minority of images), or the Fisher J(x) ordering does not reverse.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1250x844 at 0x1CBD1E4F9B0>

### Image Kind
figure

### Caption
Figure 4: Robustness across encoding model architectures. (A) Predictive performance for Inception, ResNet, and ON-OFF models, for V1 and V4 (boxplots of test correlation across the 50 neurons of each area). (B) Leading eigenvectors of the multi-scale Fisher G(x) for an example image (Fig. 3D), for each model architecture fitted to V1 (top) and V4 (bottom). (C) Same as B, for the Fisher information J(x). (D-E) Subspace alignment of the top k eigenvectors of G(x) (D) and J(x) (E), comparing models fitted to the same area (solid) versus the same model fitted to different areas (dashed), averaged across images (shading, s.e.m.).

### Arxiv Url
https://arxiv.org/abs/2605.06304

### Openreview Url
https://openreview.net/forum?id=B1fQuBGYFx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06304

###  Split
train

---

## Paper 332
### Arxiv Id
2605.06308

### Title
Measuring Black-Box Confidence via Reasoning Trajectories: Geometry, Coverage, and Verbalization

### Authors
['Marc Boubnovski Martell', 'Josefa Stoisser', 'Kaspar Märtens', 'Jialin Yu', 'Robert Kitchen', 'Philip Torr', 'Jesper Ferkinghoff-Borg']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Chain-of-thought reasoners are often used through text-only APIs that expose no logits or hidden states, so confidence in an answer must be estimated from the generated text. The standard black-box approach is self-consistency: sample K reasoning chains and use the share of votes for the most common answer as confidence. This costs K full generations and gives a coarse k/K score. The paper asks whether the shape of a single reasoning trace in embedding space, specifically how close its late part comes to each candidate answer, carries a usable correctness signal.

### Method
Blinded multiple-choice protocol: the reasoner (Gemini 3.1 Pro or Claude Sonnet 4.6) sees only the question stem, not the options, and K=4 chains of thought are sampled at T=0.7. Each chain is split into sliding windows of 30 words with stride 15, and each window is embedded with gemini-embedding-001 (3072-d). Each option text is embedded as an anchor. For each option j, D_j is the cosine distance from the penultimate window to the anchor, averaged over the K samples. The pick is argmin_j D_j and the label is whether the pick is gold. Geo is a one-parameter softmax over -D (exp(beta*D_pick)/sum_j exp(beta*D_j)), with beta fit by maximum likelihood on the training fold.

Auxiliary features from the same K=4 samples: Str (string consensus of condensed answers produced by a zero-shot condensation call to the same model), Sem (mean pairwise cosine between condensed-answer embeddings), Vol (mean cosine step between consecutive windows), and Ens (cross-model agreement of the modal condensed answer). Composite is a balanced-class logistic regression on the standardized (Geo, Str, Sem, Vol, Ens) features, and No-Geo refits the same regression without Geo. All parameters are refit in stratified 5-fold CV, and the reported number is mean held-out selective-prediction AUC for predicting whether the pick is correct.

### Claim
On MedQA-USMLE in the blinded option-anchor protocol, the single geometric feature Geo reaches selective-prediction AUC 0.821 (Gemini 3.1 Pro) and 0.753 (Claude Sonnet 4.6), while the matched No-Geo logistic on four agreement features reaches only 0.577 and 0.519; the full Composite reaches 0.826 and 0.752, so removing Geo costs Delta(Geo) = Composite - No-Geo = +0.249 and +0.234 AUC.

### Claim Source
Table 1, page 5

### Metric
Selective-prediction AUC (the paper's 'discriminative AUC') for predicting whether the geometric argmin pick is correct (higher is better), mean over stratified 5-fold CV folds; Delta(Geo) = Composite AUC - No-Geo AUC. No error bars or CIs are reported for this table.

### Comparison
Geo alone and Composite (Geo + Str/Sem/Vol/Ens) vs. No-Geo (Str/Sem/Vol/Ens logistic), same K=4 samples, same folds, on MedQA (N=1272 Gemini / 1271 Sonnet retained) and GPQA Diamond (N=117/187).

### Falsification Criterion
On MedQA with either reasoner, the Composite minus No-Geo AUC gap falls below about +0.10, or Geo alone does not exceed the No-Geo AUC, under the same blinded K=4 protocol and 5-fold CV.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x283 at 0x1CBD1E4FB60>

### Image Kind
table

### Caption
Table 1: Selective-prediction AUC in the blinded option-anchor protocol. Geo is the fitted softmax probability of the picked option; Str/Sem/Vol/Ens are auxiliary agreement features; Composite is a logistic fusion and No-Geo removes Geo. Geo is en-par or better than Composite in all four settings.

### Arxiv Url
https://arxiv.org/abs/2605.06308

### Openreview Url
https://openreview.net/forum?id=2C9F7Q7NWK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06308

###  Split
train

---

## Paper 333
### Arxiv Id
2605.06315

### Title
End-to-End Identifiable and Consistent Recurrent Switching Dynamical Systems

### Authors
['Carles Balsells Rodas', 'Zhengrui Xiang', 'Francisco Sumba Toral', 'Yingzhen Li']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Switching dynamical systems model time series whose dynamics change between a finite number of discrete regimes, with continuous latent states and discrete switches. For the learned latents and regimes to be interpretable, the model has to be identifiable: the data distribution should fix the latent structure up to harmless ambiguities such as permutation and scaling. Existing identifiable switching models either restrict the emission map (for example to piecewise-linear) or the dynamics (for example to stationary linear), and are usually fitted with variational autoencoders. The ELBO's approximation gap can stop these models from recovering the true latents even when the theory says they are identifiable.

### Method
ΩSDS models observations as an invertible normalizing flow of (latent state z_t, exogenous noise ε_t). The latent z_{1:T} follows a recurrent Markov switching model: regime-dependent Gaussian autoregressive transitions N(m_k(z_{t-1}), diag(σ_k^2)) and switch probabilities Q(z_{t-1}). Because the flow is invertible, the exact log-likelihood is log|det J_{f^{-1}}| + log p(z_{1:T}) + log p(ε), with log p(z_{1:T}) computed by forward-backward over switches. All parameters are trained by gradient ascent on this exact likelihood, with no variational posterior. For synthetic data the flow is a 4-block TarFlow (64 hidden dims, 2 transformer layers, 4 heads) whose permutations are replaced by LU mixing layers, and the transitions are 2-layer MLPs with 32 hidden units. Q is detached for the first 10 epochs. Training uses Adam (lr 5e-3, then 5e-4 after epoch 100) for 1000 epochs at batch size 64.

Synthetic data follow the iSDS setup: 10,000 train and 1,000 test sequences of length T=100. The switch process is non-recurrent and Markov, with 90% self-transition. Transitions are sparse locally connected 2-layer MLPs with cosine activations, scales are regime-dependent with σ_k ~ U(0.001, 0.5) (resampled when variance ratios are too similar), and observations come from a random 2-layer LeakyReLU network. K = 3, 3, 4, 5 for m = 3, 5, 10, 20. In the noiseless case n = m. Baselines are iSDS, NCTRL, CtrlNS, TDRL and iVAE (iVAE is given ground-truth regimes), each run with its public code and default config, 3 training seeds per dataset, keeping the best validation ELBO. Latent recovery is measured by mean correlation coefficient (MCC) to the true latents.

### Claim
On noiseless synthetic data (n = m), ΩSDS recovers the latents with MCC around 0.92 at m = 10 and 0.93 at m = 20 (median over 5 dataset seeds). Every VAE-based baseline stays at or below about 0.73 at m = 10 (best: iSDS, median ~0.68) and about 0.63 at m = 20 (best: CtrlNS, median ~0.63), and none of the baseline boxes overlap ΩSDS's.

### Claim Source
Figure 3 (middle panel), page 8

### Metric
Mean correlation coefficient (MCC) between learned and true latents, up to permutation (higher is better). Box plots over 5 dataset seeds. Values are read off the plot and are approximate. No numeric table or CI is reported.

### Comparison
ΩSDS (exact flow likelihood) vs. iSDS, NCTRL, CtrlNS, TDRL and iVAE (VAE/ELBO-trained) on the same synthetic datasets, noiseless setting, m = 10 and m = 20

### Falsification Criterion
At m = 10 or m = 20 in the noiseless setting, ΩSDS's median MCC over 5 dataset seeds is not clearly above the best baseline: it falls within the baseline's seed spread, or below about 0.8.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x466 at 0x1CBD1E4FC80>

### Image Kind
figure

### Caption
Figure 3: Synthetic data results under increasing dimensionality. Left: Regime F1 score (ΩSDS and iSDS achieve near perfect recovery). Middle and right: MCC of noiseless and noise-augmented settings. Higher is better for both F1 and MCC. Reported results use 5 different dataset seeds.

### Arxiv Url
https://arxiv.org/abs/2605.06315

### Openreview Url
https://openreview.net/forum?id=xbOBrgiqzA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06315

###  Split
train

---

## Paper 334
### Arxiv Id
2605.06320

### Title
Improving the Efficiency of Language Agent Teams with Adaptive Task Graphs

### Authors
['Elizabeth Mieczkowski', 'Alexander Ku', 'Tiwalayo Eisape', 'Dilip Arumugam', 'John Matters', 'Katie Collins', 'Ilia Sucholutsky', 'Tom Griffiths']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs are increasingly run as teams of agents, but team designs tend to sit at two extremes: fixed pipelines or leader-assigned roles decided before execution (e.g. MetaGPT, Leader-Worker), or fully decentralized peers. Rigid structures cannot adapt when the right decomposition only becomes clear during the work, while unstructured teams overwrite each other's files, duplicate effort and send excess messages. These coordination failures translate directly into wasted tokens and wall-clock time, which is the main cost of running agent teams.

### Method
LATTE gives a team of one Lead and four Workers (all the same model, temperature 0.7, max 4,096 output tokens per call, 40-round limit) a shared directed acyclic task graph whose nodes are subtasks with an owner and a status. Agents change the graph only through explicit operators: Workers can DISCOVER new subtasks, CLAIM ready (frontier) subtasks and COMPLETE their own; the Lead can ASSIGN, RELEASE stragglers (heartbeat after 4 idle rounds), CLOSE and VERIFY. Each round, only Workers with a frontier task or new context are dispatched, Workers see only their subtask and its direct predecessors, and the Lead sees the graph rather than full traces.

Baselines with the same 5-agent headcount and round budget: a Leader-Worker hierarchy coordinating by broadcast messages, a decentralized team of 5 peers, a static-graph ablation (the Lead plans the full graph upfront, after which it is frozen), and MetaGPT v0.1. Three newly built tasks are used: exploratory data analysis of a synthetic 400-row HR dataset with three planted properties, debugging 8 planted bugs in a signal-processing library, and extending a text-processing library with six modules, each scored by a test suite. Each condition is run 10 times with Claude Sonnet 4-6 and with GPT-5.2 (300 trials in total). Tokens are total team tokens per successful trial.

### Claim
Pooled over three tasks and two base models (Claude Sonnet 4-6, GPT-5.2), LATTE teams use 148 ± 14K tokens per successful trial versus 379 ± 51K for Leader-Worker, 419 ± 47K for decentralized, 297 ± 40K for the static-graph ablation and 397 ± 59K for MetaGPT, while reaching equal or higher aggregate accuracy (80 ± 4% vs. 70 ± 5%, 74 ± 4%, 58 ± 5%, 34 ± 7%).

### Claim Source
Table 2, page 7 (also Figure 2, page 6)

### Metric
Total team tokens (thousands) per successful trial, lower is better; task accuracy (% of test-suite checks / successful runs), higher is better; ± is standard error of the mean over trials (10 per task and model)

### Comparison
LATTE vs. Leader-Worker, Decentralized, Static task graph, and MetaGPT, all with 5 agents, the same base model, and a 40-round budget

### Falsification Criterion
Under the same setup, LATTE's aggregate tokens per successful trial are not clearly lower (non-overlapping SEM intervals) than those of the Leader-Worker and decentralized teams, or LATTE's aggregate accuracy falls clearly below theirs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1077x416 at 0x1CBD1E4FCE0>

### Image Kind
table

### Caption
Table 2: Accuracy, token usage, and wall-clock time across successful trials per task (± SEM).

### Arxiv Url
https://arxiv.org/abs/2605.06320

### Openreview Url
https://openreview.net/forum?id=sjSjyEGmnu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06320

###  Split
train

---

## Paper 335
### Arxiv Id
2605.06466

### Title
Diversity Curves for Graph Representation Learning

### Authors
['Katharina Limbeck', 'Nadja Häusermann', 'Martin Carrasco', 'Guy Wolf', 'Bastian Rieck']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Unsupervised graph-level representations (graph kernels, spectral embeddings such as NetLSD, random-walk embeddings, persistent-homology vectorisations) are often sensitive to the number of nodes. Graphs drawn from the same random-graph model but at different sizes can then end up far apart in embedding space, which hurts clustering and visualisation. The paper proposes a size-aware representation that compares graphs at matched cardinalities by coarsening them.

### Method
Each graph is coarsened by iterative random edge contraction, and small graphs are upsampled by adding a copy of a node that is connected to the original node's neighbours and to the original node itself (nodes are chosen in random order so that no node is copied more than once more than any other). This yields graphs at every cardinality i in I = {1, ..., 29}. At each cardinality the structural diversity (spread) is computed with shortest-path distances: Div(G) = sum_x 1 / sum_y exp(-d(x,y)). The diversity curve is the vector of mean spread over 3 random contraction sequences at each i, so it lies in R^29. Graphs are compared by the L2 distance between curves.

Data (Appendix D.2.1): for each n in {10,...,29}, 3 graphs each from ER (p=0.75), random partition (3 equal communities, p_in=0.9, p_out=0.1), random geometric (r=0.25 in the unit square) and SBM (4 equal communities, p_in=0.8, p_out=0.05), giving 240 graphs. The silhouette score with the true model labels is computed on the representation distances and averaged over 100 resamples of 50% of the graphs. Vector baselines (NetLSD, FEATHER, SpectralZoo, TopER, PH Vietoris-Rips) use Euclidean distance. Graph kernels use -K + max K as the distance.

### Claim
On 240 synthetic graphs (10-29 nodes) from four random-graph models (ER, RP, SBM, RG), shortest-path diversity curves reach a silhouette score of 0.42 ± 0.03 for the true model labels, compared with 0.28 ± 0.04 for the best baseline (shortest-path graph kernel) and 0.11 or less for NetLSD, FEATHER, SpectralZoo, TopER, PH Vietoris-Rips and the WL optimal-assignment kernel.

### Claim Source
Table 1, page 7 (full version with more baselines in Table S.1, page 30)

### Metric
Silhouette score (higher is better) of the L2 / kernel-derived distances with the true generating-model labels; ± is the std over 100 random resamples of 50% of the graphs (one generated dataset, not seeds)

### Comparison
Diversity curves vs. Kernel WL Optimal Assignment, Kernel Shortest Path, TopER, NetLSD, FEATHER, SpectralZoo, PH Vietoris-Rips, all on the same 240 graphs

### Falsification Criterion
On a regenerated dataset with the stated parameters, the diversity-curve silhouette score is not above the best baseline's (in particular the shortest-path kernel's) by more than the resample std, or it falls below 0.35.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=694x388 at 0x1CBD1E4FDD0>

### Image Kind
table

### Caption
Table 1: Performance (mean ± std) of unsupervised methods at distinguishing graphs from four different distributions.

### Arxiv Url
https://arxiv.org/abs/2605.06466

### Openreview Url
https://openreview.net/forum?id=CrzgnsQq7F

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06466

###  Split
train

---

## Paper 336
### Arxiv Id
2605.06472

### Title
Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management

### Authors
['Haoyu Zheng', 'Fangcheng Fu', 'Jia Wu', 'Binhang Yuan', 'Yongqiang Zhang', 'Hao Wang', 'Yuanyuan Zhu', 'Xiao Yan', 'Jiawei Jiang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multi-agent LLM workflows (e.g. planner, coder, tester agents built with LangChain, AutoGen or CrewAI) send many requests that share long prefixes: system prompts, tool descriptions and the history built up by earlier agents. Serving engines such as SGLang reuse the KV-cache of shared prefixes, but GPU memory is limited, so the eviction policy decides how much of this reuse is actually realized. The default LRU policy ignores workflow structure. The prior workflow-aware method KVFlow assumes a fixed, known agent call graph, which does not hold when workflows contain runtime-dependent retry or refinement loops.

### Method
PBKV is built on SGLang with HiCache (a two-tier GPU/host-memory radix-tree KV-cache). It has three parts. (1) Lifecycle-aware eviction: each cache node is tagged with the workflows that accessed it, and once all of those workflows have terminated the node is 'retired' and evicted first. (2) Score-driven eviction of active cache: a ~350K-parameter predictor (GraphSAGE over an agent transition graph estimated from 1K offline traces, attention over the agent prefix, and the last prefill hidden state of the LLM) outputs probability distributions over the next K = 3 agents for each active workflow. Each cache node gets Score(c) = sum over k of γ^(k-1) times the survival probability times A_w(c)·P_w^(k), summed over active workflows (γ = 0.7), and the lowest-scoring active nodes are evicted only after all retired cache is gone (hierarchical eviction). (3) Conservative prefetching from host to GPU, ranked by one-step value, uses only free or retired GPU space and runs only on pure-decode batches.

Evaluation: an 8x A6000 (48 GB) server, Qwen3-14B and Qwen3-32B (TP=2). The baseline is LRU on SGLang+HiCache (HICACHE_RATIO=1). Ablations are PBKV-LAE (lifecycle-aware eviction only) and PBKV-HE (adds hierarchical score-driven eviction, no prefetching). The dynamic workloads are HoVer fact verification with LangChain (iterative refinement loops, concurrency limit 72) and SWE-bench with AutoGen (retry loops, concurrency 24). FinanceBench with CrewAI (concurrency 48) is a static workflow used to compare against KVFlow. Metrics are end-to-end workflow latency, per-agent TTFT and token-level GPU KV-cache hit rate, given as mean ± std over 10 runs.

### Claim
On the dynamic HoVer + LangChain workload served with Qwen3-14B at concurrency 72, full PBKV raises the GPU KV-cache hit rate from 28.79 ± 1.04% (LRU) to 68.29 ± 2.32% and cuts mean end-to-end workflow latency from 139.59 ± 3.13 s to 76.15 ± 5.95 s; lifecycle-aware eviction alone (PBKV-LAE) already reaches 41.18 ± 3.17%.

### Claim Source
Table 2 (Appendix A), page 13; same means in Table 1, page 7

### Metric
Token-level GPU KV-cache hit rate (%, higher is better) and end-to-end workflow latency (s, lower is better); ± is the standard deviation over 10 runs

### Comparison
Full PBKV vs. SGLang+HiCache LRU (default policy) under the same model, workload, concurrency and memory; PBKV-LAE and PBKV-HE as ablations

### Falsification Criterion
Under HoVer + LangChain with Qwen3-14B and enough concurrency to cause eviction pressure, the PBKV hit rate is not clearly above LRU's (e.g. less than 1.5x LRU, or the gap is within a few std), or PBKV's mean workflow latency is not clearly lower than LRU's (e.g. under a 1.3x speedup).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x855 at 0x1CBD1E4FF80>

### Image Kind
table

### Caption
Table 2: Full results with standard deviations across multi-agent workloads. Each cell reports mean ± standard deviation over multiple runs. The static workload (FinanceBench+CrewAI) is included for comparison with KVFlow, which assumes a predefined static call graph. Concurrency limits are 72 for HoVer+LangChain, 24 for SWE-bench+AutoGen, and 48 for FinanceBench+CrewAI.

### Arxiv Url
https://arxiv.org/abs/2605.06472

### Openreview Url
https://openreview.net/forum?id=cY4gQCRJvN

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06472

###  Split
train

---

## Paper 337
### Arxiv Id
2605.06479

### Title
Risk-Controlled Post-Processing of Decision Policies

### Authors
['Sunay Joshi', 'Tao Wang', 'Hamed Hassani', 'Edgar Dobriban']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Deployed decision rules (legacy policies, clinical workflows, approved models) are often hard to change, but they may violate a safety or reliability requirement such as 'the probability of a high-loss action must be at most ε'. The paper asks for the least intrusive fix: a post-processor that keeps the baseline action as often as possible while enforcing a chance constraint P(ℓ(π(X), Y) ≥ c) ≤ ε on a user-chosen loss. The population optimum switches from the baseline to a fallback action only on contexts where switching most reduces the conditional violation risk, and the practical question is whether a calibrated, finite-sample version of this rule keeps much more of the baseline than naive alternatives at the same risk.

### Method
Given a fitted conditional label distribution f̂(x), the plug-in conditional violation risk is ĝ(a, x) = Σ_y 1{ℓ(a, y) ≥ c} f̂_y(x); the fitted fallback is π̂*(x) = argmin_a ĝ(a, x) (ties to π0) and the score is Δ̂(x) = ĝ(π0(x), x) − ĝ(π̂*(x), x). The post-processed policy uses π0 when Δ̂(x) < τ and π̂* otherwise. Algorithm 1 picks τ̂ on a held-out calibration set as the largest threshold (on the grid of calibration scores plus 0 and ⊤ = 'never switch') whose bumped empirical risk (Σ_i 1{ℓ(π̂(X_i; τ), Y_i) ≥ c} + 1)/(n + 1) is ≤ ε. The random-mixing baseline plays π0 with probability p and π̂* with probability 1 − p, independent of X, with p set on the same calibration split as the largest value satisfying p r̂0 + (1 − p) r̂* ≤ ε, where r̂0, r̂* are the empirical violation risks of π0 and π̂*.

Setup for the claim (Section 5.1): COVID-19 Radiography Database, labels {Normal, Pneumonia, COVID-19, Lung Opacity}, actions {No Action, Antibiotics, Quarantine, Additional Testing}, loss matrix Λ (rows = actions, columns = labels) = [[0,10,10,9],[8,0,7,6],[8,7,0,6],[6,3,2,0]], from Kiyani et al. (2025). Data are split 70/10/10/10 into training, baseline conformal calibration, threshold calibration and test. An ImageNet-pretrained Inception-V3 is fine-tuned on the training split and gives f̂. The baseline π0 = RAC(0.01) is the Risk-Averse Calibration rule: a conformal prediction set at miscoverage 0.01 followed by the max-min action argmax_a min_{y ∈ C(x)} u(a, y). With ε = 0.1 and c ∈ {4, 3, 2} there is no exact-safe action, so the fitted plug-in fallback π̂* is used. Metrics on the test split: violation risk, switch rate (fraction of test points where π(x) ≠ π0(x)) and mean realized loss; averages over 20 random seeds.

### Claim
On the COVID-19 radiograph decision task with π0 = RAC(0.01) and ε = 0.1, both the post-processed policy and random mixing reach test violation risk 0.10, but post-processing switches away from π0 much less often (0.09 ± 0.01 vs. 0.22 ± 0.01 at c = 4; 0.11 ± 0.01 vs. 0.22 ± 0.01 at c = 3) and has lower mean realized loss (0.81 vs. 1.07 at c = 4; 0.74 vs. 0.95 at c = 3).

### Claim Source
Table 2, page 11

### Metric
Switch rate relative to π0 (lower is better, i.e. more agreement with the baseline) and mean realized loss (lower is better), at matched test violation risk (target ε = 0.1); ± is standard error over 20 random seeds

### Comparison
Algorithm 1 (score-thresholded switching to the plug-in fallback π̂*) vs. score-blind random mixing of π0 and π̂*, both calibrated on the same threshold-calibration split and evaluated on the same test split

### Falsification Criterion
With the same setup (RAC(0.01) baseline, ε = 0.1, c = 4 or 3, plug-in fallback, 20 seeds), either the post-processed policy's test violation risk is clearly above 0.1 (e.g. ≥ 0.12) while random mixing stays at 0.1, or its switch rate is not clearly below random mixing's (e.g. the gap is under 0.05 or within a few standard errors).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x450 at 0x1CBD1E9C0B0>

### Image Kind
table

### Caption
Table 2: Our algorithm versus the random-mixing baseline of (4) at ε = 0.1. Entries are mean ± standard error over 20 random seeds.

### Arxiv Url
https://arxiv.org/abs/2605.06479

### Openreview Url
https://openreview.net/forum?id=BRnQhDXD2y

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06479

###  Split
train

---

## Paper 338
### Arxiv Id
2605.06520

### Title
Optimizing Social Utility in Sequential Experiments

### Authors
['Ander Artola Velasco', 'Stratis Tsirtsis', 'Manuel Rodriguez']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Regulators approve products such as drugs only after randomized controlled trials provide statistical evidence of efficacy, but trials are expensive. Developers who are unsure their product works may never start, which loses products with high social value; antibiotics are a standard example of this market failure. The paper models approval as a principal-agent (Stackelberg) game: the regulator commits to subsidizing a fraction of trial costs on approval, and the developer then decides how to run a sequence of trials, with the aim of choosing the subsidy that maximizes social utility.

### Method
The developer (agent) holds a Beta(α0, β0) belief about the product's efficacy θ*. At each of up to T+1 steps it either opts out or runs a trial of size n ≤ nmax at cost c(n) = c0 + c1·n, observing X ~ Bin(n, θ*). The regulator (principal) multiplies e-values E(X, n) = exp(X − n·log(1 + θb(e − 1))) into a test process and approves once it reaches 1/κ, which keeps the false-positive rate ≤ κ at any time. On approval the agent gets ρA plus a fraction ε of its total cost, and society gets ρS minus the subsidy paid. The agent's optimal policy for a given ε is found exactly by value iteration on a belief MDP over (α, β, cost). Social utility is piecewise linear and convex in ε, so Algorithm 1 (divide-and-conquer over the policy partition) finds the optimal subsidy ε*.

Antibiotic case study (Section 6, Appendix G Tables 2-3): θ* = 0.65, θb = 0.5, κ = 0.05, T = 3 (up to four trials), nmax = 200, uniform prior (1,1) known to the principal, εmax = 0.9, ρA = $240M, c0 = $48.9M, c1 = $0.066M, with ρS varied. The baselines are non-sequential protocols in which the agent may run at most one trial with nmax = 800, (i) without subsidy and (ii) with the optimal subsidy. True social utilities under θ* are estimated from 100,000-200,000 Monte Carlo rollouts, with 95% bootstrap CIs (1000 resamples).

### Claim
In the antibiotic setting (θ* = 0.65, T = 3, nmax = 200), the sequential protocol with its optimal subsidy achieves more than 35% higher true social utility than a non-sequential single-trial protocol (nmax = 800) that is also optimally subsidized, at every tested ρS/ρA ratio from ~1 to ~42 (gain ≈ 35-51%), with 95% CIs of about ±1 percentage point.

### Claim Source
Figure 1(b), page 9; text in Section 6, page 10

### Metric
Percentage increase in true social utility U^S (Eq. 7, Monte Carlo under θ* = 0.65) of the sequential protocol over the non-sequential baseline, higher is better; error bars are 95% bootstrap CIs over rollouts (no seeds)

### Comparison
Sequential subsidized protocol at ε* from Algorithm 1 vs. non-sequential single-trial protocol (nmax = 800) with its own optimal subsidy; also vs. non-sequential without subsidy

### Falsification Criterion
A re-implementation with the stated parameters finds the gain over the optimally subsidized non-sequential protocol at or below 35% (beyond the ~1-point CI) at some tested ρS/ρA, or finds ε* ≠ 0.108 for ρS = $2000M.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1319x800 at 0x1CBD1E9C110>

### Image Kind
figure

### Caption
Figure 1: Subsidizing antibiotic development. The figure shows the results of the approval process for an antibiotic with true (unknown) efficacy θ* = 0.65. Panel (a) shows the result of running Algorithm 1 to compute the optimal subsidy for the principal ε* = 0.108 when the social benefit of approval is ρS = $2000 M. The dashed vertical lines correspond to the intervals of the partition P where the agent's optimal policy is constant (Proposition 8), and the colors indicate the probability that the agent opts out by selecting n = 0 during the approval process (before the drug is approved). Panel (b) shows, as a function of the social-to-agent approval benefit ratio, the optimal subsidy, together with the percentage increase in social utility of the sequential approval protocol relative to a non-sequential approval protocol in which the agent is restricted to a single trial with nmax = 800. The error bars represent 95% bootstrapped confidence intervals.

### Arxiv Url
https://arxiv.org/abs/2605.06520

### Openreview Url
https://openreview.net/forum?id=nrvMKHyUXB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06520

###  Split
train

---

## Paper 339
### Arxiv Id
2605.06583

### Title
Improved techniques for fine-tuning flow models via adjoint matching: a deterministic control pipeline

### Authors
['Zhengyi Guo', 'Jiayuan Sheng', 'David Yao', 'Wenpin Tang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Reward fine-tuning of diffusion and flow-matching image generators (e.g. to raise human-preference scores such as HPSv2) can be cast as optimal control: learn a perturbation of the pretrained velocity field that maximizes terminal reward minus a control-cost regularizer. Adjoint matching solves this by integrating an adjoint ODE backward along each trajectory and regressing the control toward a target built from the adjoint. It works well but is expensive for large models, because the backward adjoint must be integrated over the whole sampling trajectory.

### Method
The authors use deterministic (ODE) dynamics X' = v_base + u, with running cost f(||u||) and terminal cost -r(X_1). They derive a 'lean' adjoint a~ that satisfies a~' = -a~^T grad v_base with a~(1) = -grad r(X_1), and the closed-form optimal control u* = -(f')^{-1}(||a~||) a~/||a~||. For polynomial regularization f(x) = x^p/(p*lambda), this gives u* = -lambda^{1/(p-1)} ||a~||^{(2-p)/(p-1)} a~. The fine-tuned velocity v_theta is trained by regressing v_theta - v_base onto u*(a~_t) along trajectories sampled from the current model, with stop-gradients on X_t and a~_t (Algorithm 1).

Truncated adjoint matching integrates the adjoint and applies the matching loss only on the last n_truncate sampling steps, motivated by toy analyses showing that control intensity peaks late in the denoising trajectory. Experiments fine-tune SiT-XL/2 (class-conditional ImageNet, 50 sampling steps, classes turned into text prompts) with HPSv2 as the reward and evaluate HPSv2, ImageReward, CLIPScore and PickScore, comparing full (50-step) vs. truncated (10-15 step) adjoints, SDE vs. ODE dynamics, regularization order p in {2, 4, 6}, and the DRaFT and ReFL baselines.

### Claim
On SiT-XL/2 fine-tuned with HPSv2 reward, truncating deterministic adjoint matching to the last 10 of 50 steps (2nd-order regularization) beats full-trajectory adjoint matching on all four reward metrics (HPSv2 0.316 vs. 0.290, ImageReward 0.450 vs. 0.185, CLIPScore 0.266 vs. 0.243, PickScore 0.204 vs. 0.199) while cutting time per iteration from 83.8 s to 47.3 s; with 4th/6th-order regularization, truncated ODE-AM also exceeds DRaFT-1 and ReFL-10 on HPSv2 (0.328/0.329 vs. 0.296/0.297).

### Claim Source
Table 2, page 9

### Metric
mean reward score over generated images (± is spread across samples); seconds per fine-tuning iteration

### Comparison
ODE-AM n_truncate=10 vs. ODE-AM 50 (Full), same regularization and budget; secondary: vs. DRaFT-1, ReFL-10

### Falsification Criterion
Full-trajectory adjoint matching matches or beats the 10-step truncated variant on HPSv2 under the same number of fine-tuning iterations, or truncation gives no wall-clock saving.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1244x533 at 0x1CBD1E9C200>

### Image Kind
table

### Caption
Comparison on reward metrics with SiT-XL/2. Best values are shown in bold, second-best are underlined.

### Arxiv Url
https://arxiv.org/abs/2605.06583

### Openreview Url
https://openreview.net/forum?id=9ye0wbdavj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06583

###  Split
train

---

## Paper 340
### Arxiv Id
2605.06614

### Title
SkillOS: Learning Skill Curation for Self-Evolving Agents

### Authors
['Siru Ouyang', 'Jun Yan', 'Yanfei Chen', 'Rujun Han', 'Zifeng Wang', 'Bhavana Dalvi Mishra', 'Rui Meng', 'Chun-Liang Li', 'Yizhu Jiao', 'Kaiwen Zha', 'Maohao Shen', 'Vishy Tirumalashetty', 'George Lee', 'Jiawei Han', 'Tomas Pfister', 'Chen-Yu Lee']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM agents deployed on a stream of tasks usually solve each task from scratch and do not learn from earlier interactions. One way to let them improve over time is to keep a library of reusable 'skills' (Markdown files describing workflows, constraints and heuristics) distilled from past trajectories. The quality of that library depends on how skills are curated: which are inserted, revised or deleted. Existing approaches rely on hand-written skills or fixed prompting heuristics that never receive feedback on whether the curated skills actually help the agent later.

### Method
SkillOS splits the agent into a frozen executor and a trainable skill curator. For each task, the executor retrieves the top-5 skills from an external SkillRepo with BM25 and solves the task (ReAct for WebShop). The curator, Qwen3-8B, then reads the trajectory, the executor's self-judged correctness, and the retrieved skills, and emits function calls (insert_skill, update_skill, delete_skill) that edit the repo.

The curator is trained with GRPO (lr 1e-6, batch 32, group size 8, 50 steps for WebShop; the main text says the KL term is discarded, though Appendix Table 4 lists a KL loss coefficient of 0.001) on groups of 10 related training tasks: each group starts with an empty repo, the tasks are run in sequence, and the reward is the executor's mean success on tasks 2..|G| plus weighted terms for valid function calls (1.0), a Qwen3-32B judge's score of skill quality (0.1), and repo compactness (0.05). The executor during training is Qwen3-8B. At test time the trained curator is paired with Qwen3-8B, Qwen3-32B or Gemini-2.5-Pro executors on the WebShop test set. Baselines run in the same streaming setup: No Memory, ReasoningBank, MemP, SkillOS-base (same Qwen3-8B curator before RL), and SkillOS-gemini (Gemini-2.5-Pro as an untrained curator).

### Claim
On WebShop with a frozen Qwen3-8B executor, the RL-trained Qwen3-8B skill curator reaches a success rate of 16.5 ± 0.7, versus 13.6 ± 0.8 for the same curator before RL training (SkillOS-base), 13.2 ± 0.9 with Gemini-2.5-Pro as curator, and 12.0 ± 0.5 for the best external memory baseline (MemP).

### Claim Source
Table 2, page 8

### Metric
WebShop success rate (%, higher is better), mean ± std over 3 runs; average score and steps also reported

### Comparison
SkillOS (RL-trained Qwen3-8B curator) vs. SkillOS-base (untrained Qwen3-8B curator), SkillOS-gemini (Gemini-2.5-Pro curator), MemP, ReasoningBank and No Memory, all with the same frozen Qwen3-8B executor

### Falsification Criterion
With a Qwen3-8B executor on WebShop, the RL-trained curator's success rate is within run-to-run std of SkillOS-base or MemP (e.g. a gap under about 1.5 points), or below them.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1352x1008 at 0x1CBD1E9C3E0>

### Image Kind
table

### Caption
Table 2 | Experiment results on WebShop and single-turn reasoning tasks for 3 different frozen executors. For WebShop, the averaged score, success rate (SR ↑), and the number of steps (Steps ↓) are reported. For reasoning tasks, accuracy (Acc. ↑) is reported on three datasets.

### Arxiv Url
https://arxiv.org/abs/2605.06614

### Openreview Url
https://openreview.net/forum?id=ace71RDhko

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.06614

###  Split
train

---
