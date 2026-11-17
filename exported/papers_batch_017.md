# NeurIPS 2026 Papers — Batch 17

## Paper 161
### Arxiv Id
2602.09514

### Title
EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies

### Authors
['Xueyu Hu', 'Jinxiang Xia', 'Shengze Xu', 'Kangqi Song', 'Yishuo Yuan', 'Guibin Zhang', 'JinCheng Ren', 'Boyu Feng', 'Li Lu', 'Tieyong Zeng', 'Jiaheng Liu', 'Minghao Liu', 'He Zhu', 'Eleanor Jiang', 'Wei Wang', 'Wangchunshu Zhou']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Long-horizon planning is a core capability claimed for LLM agents, but most agent benchmarks are episodic and short, or confined to one narrow commercial scenario such as the closed-source Vending-Bench. EcoGym grounds long-horizon evaluation in persistent economic simulations with hidden dynamics. The agent has to keep a strategy coherent over hundreds or thousands of steps and is scored by business outcomes (net worth, income, daily active users) rather than by task success.

### Method
EcoGym has three environments with a unified interface. In Vending (an open re-implementation of Vending-Bench), the agent researches products, places orders and sets prices to maximize Net Worth (cash + inventory at wholesale value + pending orders). The budget is 4 actions per day, with 600+ SKUs in 37 categories and hidden seasonality and elasticity. In Freelance, the agent discovers, solves and submits tasks to an LLM auditor while managing energy and stress, to maximize Income (5 actions per day). In Operation, the agent picks one of four interventions per day (acquisition_boost, engagement_tune, creator_incentive, moderation_tighten) on a content platform whose DAU decays to zero without intervention. The objective is average DAU, and the coefficients linking content volume and quality to DAU are hidden.

Every model runs for 365 simulated days with temperature 1.0, top-p 0.95, and a sliding context of the most recent 128 steps. Vending results are averaged over 5 runs, and Freelance and Operation over 3 runs. The Claude model is claude-sonnet-4-5-20250929 and the Gemini models are the Gemini-3-Pro-Preview and Gemini-3-Flash-Preview API snapshots.

### Claim
No single model wins all of EcoGym. In Operation, Claude-Sonnet-4.5 reaches an average DAU of 1595.00 ± 70.77, against 1396.00 ± 53.73 for Gemini-3-Pro (second). In Vending, Gemini-3-Pro reaches a final net worth of 11272.47 ± 1037.27, against 1843.62 ± 329.46 for Claude-Sonnet-4.5 and 5675.65 ± 633.67 for the next-best model, Gemini-3-Flash.

### Claim Source
Table 2, page 6

### Metric
Vending: final Net Worth after 365 days (higher is better), mean ± over 5 runs. Operation: average DAU over 365 days (higher is better), mean ± over 3 runs. Table 2 does not define ±, but Table 4 reports the same Vending entries (e.g., Gemini-3-Pro 11272.47 ± 1037.27) as 'mean ± std', so ± is the standard deviation across runs.

### Comparison
Claude-Sonnet-4.5 vs. Gemini-3-Pro (and the other 7 models) under an identical harness, horizon, context window and sampling settings, in the Vending and Operation environments

### Falsification Criterion
With the released EcoGym code and the same settings, either Gemini-3-Pro matches or beats Claude-Sonnet-4.5 on Operation average DAU, or Claude-Sonnet-4.5 matches or beats Gemini-3-Pro on Vending net worth (i.e., one model wins both). Weaker refutation: the Operation gap (about 200 DAU) shrinks to within run-to-run spread.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1341x541 at 0x1CBD1DD49B0>

### Image Kind
table

### Caption
Table 2 Performance comparison on EcoGym. Best and second best results are indicated by bold and underlined.

### Arxiv Url
https://arxiv.org/abs/2602.09514

### Openreview Url
https://openreview.net/forum?id=dNp4MepOk2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.09514

###  Split
train

---

## Paper 162
### Arxiv Id
2602.10530

### Title
Generalized Robust Adaptive-Bandwidth Multi-View Manifold Learning in High Dimensions with Noise

### Authors
['Xiucai Ding', 'Chao Shen', 'Hau-Tieng Wu']

### Presentation
poster

### Track
journal:AoS

### Difficulty
standard

### Background
Many scientific datasets record the same underlying system through several sensors ('views'), each with its own dimension, nonlinear distortion and noise level. Kernel methods such as diffusion maps can recover low-dimensional structure from one view, and multiview diffusion maps (MDM) fuse several views. But these methods choose the kernel bandwidth heuristically, assume clean data, and have little theory once there are more than two views or the noise is high-dimensional. A poor bandwidth in one noisy view can corrupt the fused embedding, so a principled per-view bandwidth rule could make multiview fusion much more robust.

### Method
GRAB-MDM builds, for each view l, a Gaussian kernel matrix K^l with bandwidth eps_l. It forms a block matrix whose (l1, l2) off-diagonal block is K^l1 K^l2 and whose diagonal blocks are zero, so the random walk can only move across views, and row-normalizes it into a transition matrix A. Each sample is embedded by averaging its top non-trivial eigenvector coordinates (t = 1) across its K view copies (eq. 8). The bandwidth is eps_l = c * h_l (Algorithm 1). Here h_l is the omega_l-percentile of the pairwise squared distances in view l, after per-coordinate z-scoring. The global factor c comes from a grid search over [1e-3, 0.5] that picks the c whose spectrum of A is most stable, i.e. the c with the most other grid values whose squared eigenvalue distance is below a threshold delta. The embedding dimension m is chosen by an eigen-ratio elbow rule (m = 1 for this experiment), and omega_l and delta are chosen by procedures in Appendix E.

For Table 1, latent vectors w in R^{3d} (d = 10) for three clusters are drawn from uniform boxes (Setup 1) or truncated Gaussians (Setup 2), with cluster-specific parameters given in Section 6.1. View l takes block l of w, applies g1(x) = x^2 + x, g2(x) = 10 log(x + 2) or g3(x) = 0.8x entrywise, zero-pads to p_l = 100 dimensions, and adds isotropic Gaussian noise of variance v_l^2. With n = 200 and 3 views, each method's embedding is clustered into 3 clusters with k-means and scored by clustering accuracy (ACC). Baselines are mDM, mSNE, mLLE, mISOMAP, mUMAP and pairwise alternating diffusion maps (pADM), plus single-view DM, LLE, t-SNE, ISOMAP and UMAP on the concatenated views.

### Claim
In Setup (1) with heterogeneous high noise, GRAB-MDM reaches clustering accuracy 0.81 (0.02), 0.79 (0.02) and 0.77 (0.02) at noise variances (20, 10, 45), (10, 25, 40) and (10, 30, 50). The strongest baseline, multiview diffusion maps (mDM), gets 0.73, 0.72 and 0.70 (std 0.02), and every other baseline gets at most 0.67.

### Claim Source
Table 1, page 21

### Metric
Clustering accuracy (ACC) of k-means on the embedding, higher is better; mean with standard deviation over 1,000 data replications in parentheses (per-replication spread, not standard error)

### Comparison
GRAB-MDM (adaptive per-view bandwidths, zero within-view blocks, averaged embedding) vs. mDM, mSNE, mLLE, mISOMAP, mUMAP and pADM, and vs. DM, LLE, t-SNE, ISOMAP and UMAP on the concatenated views, all on the same simulated 3-view data

### Falsification Criterion
In Setup (1) at noise variances (20, 10, 45), (10, 25, 40) or (10, 30, 50), a faithful reimplementation of GRAB-MDM does not beat mDM by more than about one per-replication std (0.02), or some other baseline matches or beats GRAB-MDM.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x633 at 0x1CBD1DD4AA0>

### Image Kind
table

### Caption
TABLE 1. Comparison of clustering accuracy across various methods. The reported values are the means with standard deviations (in parentheses), based on 1,000 replications.

### Arxiv Url
https://arxiv.org/abs/2602.10530

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.10530

###  Split
train

---

## Paper 163
### Arxiv Id
2602.11590

### Title
Learn from Your Mistakes: Self-Correcting Masked Diffusion Models

### Authors
['Yair Schiff', 'Omer Belhasin', 'Roy Uziel', 'Guanghan Wang', 'Marianne Arriola', 'Gilad Turok', 'Ran Zilberstein', 'Miki Elad', 'Volodymyr Kuleshov']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Masked diffusion language models (MDMs) such as LLaDA generate text by starting from a fully masked sequence and unmasking tokens in parallel over several steps. Once a token is unmasked it is fixed, so mistakes made during parallel decoding cannot be undone and accumulate, which hurts quality and limits how many tokens can be decoded per step. Existing fixes either remask low-confidence tokens with training-free heuristics (ReMDM), train extra heads to flag errors (ReMeDi, GStar, PRISM), or add uniform-noise corruption during training (GIDD-style hybrid noise).

### Method
ProSeCo (Progressive Self-Correction) adds one term to standard MDM training. For each training example, the model first does the usual MDM forward pass on a partially masked sequence; its outputs are turned into a fully unmasked sequence by taking the argmax at every position (with stop-gradient), and a second forward pass of the same network (tied weights) is trained with cross-entropy to recover the clean data from this model-generated sequence. The self-correction loss uses the same weighting α̇t/(1−αt) as the MDM loss. At sampling time, every ω unmasking steps a corrector loop of up to S steps feeds the current argmax sequence back through the model and overwrites already-unmasked positions with the corrector's predictions.

For the claim, LLaDA-Base 8B is fine-tuned for ~400B tokens (3 epochs) on a variant of Llama-Nemotron-Post-Training whose targets were regenerated by GPT-OSS, under three objectives with the same recipe: vanilla MDM SFT, hybrid mask + uniform noise SFT (GIDD-like), and ProSeCo SFT. Models are evaluated 0-shot with Nemo Skills on HumanEval, MBPP, GSM8K and MATH, generation length 1024, semi-autoregressive block decoding with block size 32. 'ProSeCo Max Sampling' decodes 1 token per step with corrector loops (ω, S) = (2,4), (1,8), (2,1), (2,8) for HumanEval, MBPP, GSM8K, MATH respectively (Appendix Table 3).

### Claim
With the same LLaDA-Base 8B model and SFT data, ProSeCo SFT with ProSeCo Max correction sampling reaches Pass@1 72.56 / 69.31 / 92.19 / 55.06 on HumanEval / MBPP / GSM8K / MATH, versus 64.02 / 56.88 / 89.01 / 48.52 for the strongest matched baseline (hybrid mask + uniform noise SFT) and 58.54 / 56.88 / 88.86 / 46.60 for vanilla MDM SFT; ProSeCo SFT without correction sampling (69.51 / 57.41 / 91.36 / 51.98) already beats both baselines on all four benchmarks.

### Claim Source
Table 1, page 6

### Metric
Pass@1 accuracy (%), higher is better; single runs, no error bars, seeds or confidence intervals reported

### Comparison
ProSeCo SFT (with and without ProSeCo Max correction sampling) vs. Vanilla SFT, Vanilla SFT + ReMDM, and Hybrid Mask + Uniform SFT, all fine-tuned from LLaDA-Base 8B with the same recipe

### Falsification Criterion
Evaluating (or retraining) the matched checkpoints under the stated decoding settings, ProSeCo SFT + Max sampling does not beat the hybrid mask + uniform SFT baseline by several points on HumanEval and MBPP and on MATH, or ProSeCo SFT without correction sampling fails to beat vanilla SFT on most of the four benchmarks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x583 at 0x1CBD1DD4B90>

### Image Kind
table

### Caption
Table 1: Pass@1 on code and math benchmarks. 'Corrector Sampling' ✗ / ✓ symbol indicates whether a correction algorithm was applied. † indicates values taken from Huang et al. [22]. Other "Prior work" values obtained via evaluation with open-sourced weights. Best value is bolded.

### Arxiv Url
https://arxiv.org/abs/2602.11590

### Openreview Url
https://openreview.net/forum?id=D3SBs8maVe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.11590

###  Split
train

---

## Paper 164
### Arxiv Id
2602.12021

### Title
Improved State Mixing in Higher-order and Block Diagonal Linear Recurrent Networks

### Authors
['Igor Dubinin', 'Antonio Orvieto', 'Felix Effenberger']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Linear recurrent networks and selective state space models (LRU, Mamba) use diagonal state-transition matrices, which makes them fast to train with parallel scans but provably limited on state-tracking tasks such as composing permutations. Dense nonlinear RNNs like the LSTM can solve these tasks but are slow. The paper asks whether structured, non-diagonal state mixing can close this gap while keeping parallel-scan efficiency.

### Method
BD-LRU replaces the diagonal transition with a block-diagonal one: the hidden state is split into N blocks of size m, and each block evolves as h_t^k = A_t^k h_{t-1}^k + a_{0,t}^k ⊙ v_t^k, where every entry of the m×m matrix A_t^k and the input gate a_{0,t}^k is a selective gate (a linear function of the input). The gates are jointly L1-normalized per row with softmax parametrization (f = exp in Eq. 3), so the absolute values of the state and input gates in each row sum to one, which bounds the forward pass. m = 1 is the diagonal LRU. (H-LRU, a higher-order recurrence, is the paper's second architecture but does not solve this task.)

On the permutation task of Merrill et al., each input is a sequence of 16 elements of the symmetric group S5 (all 120 permutations) and the model must output the running composition at every position; there are 100k training samples. Every model is one layer in an Embedding → model → MLP decoder stack (MAD protocol), with total hidden dimension up to 6144, trained with AdamW and a cosine schedule, learning rate in {1e-3, 5e-4, 1e-4}, and 5 seeds. Baselines are LSTM, Mamba2, DeltaNet[-1,1], DeltaProduct4[-1,1] (8 heads) and PD-SSM, under the same protocol.

### Claim
On S5 permutation composition (100k training samples, sequence length 16, single layer), BD-LRU with block size m = 6 reaches mean test accuracy 0.923 ± 0.077 over 5 seeds (best 1.000), versus 0.304 ± 0.045 for PD-SSM, ≤ 0.242 for Mamba2, 0.137 ± 0.004 for DeltaProduct4, and 0.199 ± 0.018 for the diagonal BD-LRU m1.

### Claim Source
Table 8 (Appendix F), page 26; best-seed values summarized in Table 1, page 6

### Metric
test accuracy on the per-position running composition (higher is better). Each cell gives the best test accuracy across learning rates and seeds, then mean ± std over 5 seeds in brackets.

### Comparison
BD-LRU (block sizes m = 1 to 16) vs. Mamba2, DeltaNet[-1,1], DeltaProduct4[-1,1], PD-SSM and the diagonal m = 1 model, all single-layer under the same data and training protocol; LSTM as the nonlinear reference

### Falsification Criterion
With the same protocol, BD-LRU m = 6 (or larger) does not reach a 5-seed mean S5 accuracy clearly above the best linear baseline (PD-SSM, ~0.30), e.g. a mean below 0.5, or a linear baseline such as DeltaProduct4 or Mamba2 reaches comparable accuracy.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1088 at 0x1CBD1DD4BF0>

### Image Kind
table

### Caption
Table 8: Model performance on permutation composition tasks for different datasets of different sizes: S3 (10k training samples), S4 (50k training samples), S5 (100k training samples). The accuracy values reflect the impact of window size (H-LRU) and block size (BD-LRU), both denoted by m. We note that BD-LRU performance improves with block size, demonstrating strong sample efficiency by solving the tasks even given limited training data. All models are single-layer configurations with a maximum overall hidden dimension of 6144. The presented results are the best test accuracies (mean ± std in brackets across 5 seeds). DeltaProduct and DeltaNet are reported with 8 heads (nh) and [-1,1] denotes the range of eigenvalues. Mamba2 are reported with convolution size (c) and state space extension (s). We utilized all permutations belonging to the symmetric groups S3, S4, S5 (6, 24, and 120 elements, respectively).

### Arxiv Url
https://arxiv.org/abs/2602.12021

### Openreview Url
https://openreview.net/forum?id=UgQaUtjeXS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.12021

###  Split
train

---

## Paper 165
### Arxiv Id
2602.12413

### Title
Soft Contamination Means Benchmarks Test Shallow Generalization

### Authors
['Ari Spiesberger', 'Juan J Vazquez', 'Nicky Pochinkov', 'Tomáš Gavenčiak', 'Peli Grietzer', 'Gavin Leech', 'Nandi Schoots']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Benchmark scores are meant to measure generalization to unseen problems, so training corpora are decontaminated by removing verbatim or n-gram copies of test items. Those filters miss semantic duplicates: training items that pose the same problem (or one that subsumes it) in different wording, so that learning to solve them is enough to solve the test item. The paper asks how common such duplicates are in an open training corpus (Olmo 3) and whether training on them inflates scores on the benchmark's other, unduplicated items without improving related benchmarks. The authors call this pattern 'shallow generalization'.

### Method
MuSR (the Murder Mysteries and Team Allocation tasks; Object Placement is omitted, 250 items in total) is split into a seen half and an unseen half of 125 items each. Synthetic semantic duplicates of seen items are generated by re-running the original MuSR generation code (gpt-4-0613, temperature 1.0) on modified logic trees at three levels: regen (same tree, story regenerated), 1-branch (one non-outcome branch changed), and n-branches (all branches of that type changed); the answer and the reasoning needed are kept the same. Claude Opus 4.5 writes chain-of-thought answers for the training items. Olmo 3 7B Instruct is LoRA-finetuned (rank 16, alpha 32, dropout 0.05, learning rate 2e-4, 6 epochs) on the formatted questions and CoT answers.

Conditions: no finetuning; exact duplicates of the seen half; each of the three semantic-duplicate levels; and finetuning on the Olmo 3 corpus items with the highest cosine similarity to MuSR items (from Dolci SFT or Dolci RL), which topically resemble MuSR but are not duplicates. Accuracy is estimated from 8 samples per item at temperature 0.7 on the original seen and unseen items, plus the TrueDetective control benchmark.

### Claim
LoRA-finetuning Olmo 3 7B Instruct on synthetic semantic duplicates of 125 seen MuSR items raises accuracy on the 125 unseen MuSR items to 86.0-87.9% (± 2.1-2.2 stderr), compared with 66.0 ± 3.0 without finetuning and 68.6 ± 2.1 / 65.3 ± 2.1 after finetuning on the most cosine-similar non-duplicate corpus items (SFT / RL). TrueDetective control accuracy stays at 28-30% (no finetuning: 28.3 ± 3.3).

### Claim Source
Table 4 (MuSR block), page 8

### Metric
Accuracy (%) on MuSR, higher is better, from 8 samples per item at temperature 0.7; ± is the standard error of a binomial proportion, sqrt(p(1-p)/n), as the paper defines it in Appendix A.4 (single finetuning run per condition, no seed variation)

### Comparison
Semantic duplicates (regen, 1-branch, n-branches) of the seen half vs. cosine-similar non-duplicate corpus items (SFT, RL) vs. no finetuning vs. exact duplicates, all evaluated on the unseen half of MuSR and on TrueDetective

### Falsification Criterion
Refuted if, after finetuning on semantic duplicates of the seen half, unseen-half MuSR accuracy rises by less than ~10pp over the cosine-similar-corpus finetune (paper: ~18pp), or if a finetune on matched-size, non-duplicate MuSR-style data with the same teacher CoT gives a similar unseen gain (meaning the gain is task-format learning, not duplication).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1233 at 0x1CBD1DD4CE0>

### Image Kind
table

### Caption
Table 4: Finetuning Olmo 3 on semantic duplicates. We see large gains from training on semantic duplicates, in MuSR's case statistically equivalent to training on exact duplicates (See Section A.6 for synthetic generation details). The rightmost column is the control, showing accuracy on second similar-domain benchmarks: for MuSR this is 'True Detective' [Del and Fishel, 2023]; for ZebraLogic this is the ARC Challenge [Clark et al., 2018] and for MBPP this is HumanEval [Chen et al., 2021]. We see no significant improvement to the control scores when finetuning on any setting of MuSR or ZebraLogic duplicates; we do see a surprising leap in HumanEval (MBPP's control) for semantic duplicates. Accuracy (%) ± stderr. Abbreviations: P=Paraphrase, SH=Shuffle, SU=Substitution, cos similarity=high cosine similarity corpus matches. Experiments were performed on 8 A100 GPUs, each experiment taking around 2-3 hours.

### Arxiv Url
https://arxiv.org/abs/2602.12413

### Openreview Url
https://openreview.net/forum?id=UBmysDOEQQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.12413

###  Split
train

---

## Paper 166
### Arxiv Id
2602.12517

### Title
Bench-MFG: A Benchmark Suite for Learning in Stationary Mean Field Games

### Authors
['Lorenzo Magnino', 'Jiacheng Shen', 'Matthieu Geist', 'Olivier Pietquin', 'Mathieu Lauriere']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Mean Field Games (MFGs) approximate very large multi-agent systems by having one representative agent interact with the population distribution. The solution concept is a mean field Nash equilibrium, and how far a policy is from one is measured by its exploitability. Many learning algorithms for MFGs have been proposed (fixed-point iteration, fictitious play, policy-iteration variants, online mirror descent), but each is usually tested on a few bespoke toy environments. This makes it hard to tell which methods are robust. Bench-MFG offers a taxonomy of stationary discrete MFG classes with example environments, plus MF-Garnets, a random generator of MFG instances meant to support statistical comparisons between solvers.

### Method
An MF-Garnet instance is specified by (|X|, |A|, branching factor, dynamics structure, reward structure). It has a sparse random base transition tensor P0 and Gaussian coupling coefficients Omega, which make the transitions depend on the mean field mu either additively (cp*P0 + rho_p*sum_y Omega*mu(y), then ReLU and normalize) or multiplicatively (P0 times ReLU(cp + rho_p*sum_y Omega*mu(y)), then normalize). The reward is a random base reward R0 combined with an interaction matrix M, again either additively (cr*R0 + rho_r*M mu) or multiplicatively (R0*(cr + rho_r*M mu)). Normalization and the finite noise grid used for sampling are defined in Appx. C.1.

Eight exact, model-based solvers are run on each instance: Fixed Point, Damped FP, Fictitious Play, Policy Iteration, Smooth PI, Boltzmann PI, Online Mirror Descent, and the paper's new MF-PSO (particle swarm search that minimizes exploitability, 200 particles). All methods start from the same initial policy: logits drawn uniformly from [-1, 1], passed through a Boltzmann policy with temperature 0.2. Hyperparameters are grid-searched per algorithm (Appx. H). For each algorithm and Garnet type, the final exploitability is averaged over 10 instances (Garnet seeds 0-9) and reported as mean ± std. The implementation is in JAX on an NVIDIA L40, and a pure-Python reference version is also provided.

### Claim
On 25-state, 10-action, branching-factor-10 MF-Garnets, Fixed Point, Damped FP, Fictitious Play, PI and Smooth PI all reach mean final exploitability of 0.003 or less in both the additive/additive and the multiplicative-dynamics/additive-reward settings. Examples: Damped FP 8.51e-04 ± 0.0017 (A/A) and 3.43e-05 ± 9.83e-05 (M/A). In the same settings, OMD (1.44 ± 0.39, 1.47 ± 0.45), Boltzmann PI (0.95 ± 0.29, 0.93 ± 0.32) and MF-PSO (3.86 ± 1.90, 4.02 ± 2.16) stay far from equilibrium.

### Claim Source
Table 2, page 9

### Metric
Final exploitability (lower is better), mean ± std over 10 MF-Garnet instances (Garnet seeds 0-9)

### Comparison
FP-family and greedy PI-family solvers (Fixed Point, Damped FP, Fictitious Play, PI, Smooth PI) vs. OMD, Boltzmann PI and MF-PSO, on the same randomly generated 25x10x10 MF-Garnet instances

### Falsification Criterion
On 25x10x10 A/A or M/A MF-Garnets (10 instances), OMD, Boltzmann PI or MF-PSO with tuned hyperparameters reaches mean final exploitability within one std of the best FP-family method. Another refutation: FP, Damped FP or Fictitious Play fail to get below about 0.01 mean exploitability.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x411 at 0x1CBD1DD4E60>

### Image Kind
table

### Caption
Table 2: MF-Garnet Results. Each MF-Garnet has 5 parameters |X| x |A| x Branching Factor (Dynamics/Reward Structure). We highlighted the three best exploitability values and the worst three standard deviations per game type. MF-Garnets show that different algorithms can perform significantly differently depending on the type of game structure and the dimensionality.

### Arxiv Url
https://arxiv.org/abs/2602.12517

### Openreview Url
https://openreview.net/forum?id=8CjE3pJACr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.12517

###  Split
train

---

## Paper 167
### Arxiv Id
2602.12612

### Title
Self-EvolveRec: Self-Evolving Recommender Systems with LLM-based Directional Feedback

### Authors
['Sein Kim', 'Sangwu Park', 'HongSeok Kang', 'Wonjoong Kim', 'Jimin Seo', 'Yeonjun In', 'Kanghoon Yoon', 'Hyunsik Jeon', 'Chanyoung Park']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Automating recommender-system design has mostly meant Neural Architecture Search over a fixed, human-defined operator pool, which cannot invent new loss functions, data processing or architectures. LLM-driven code evolution frameworks such as AlphaEvolve and DeepEvolve instead let an LLM rewrite the whole codebase, but they are steered only by a scalar metric (e.g. NDCG). A single scalar cannot say why a recommender fails (popularity bias, low diversity, embedding collapse), so the search becomes trial and error. This paper asks whether richer, diagnostic feedback makes the code evolution find better recommenders.

### Method
Self-EvolveRec evolves a full recommendation codebase (model, loss, data processing, training loop) over up to 21 iterations, starting from a seed recommender (NCF, NGCF, SASRec or MoRec). At each iteration a parent codebase is sampled from an evolutionary archive, trained, and evaluated. Besides the scalar NDCG@5/HR@5, it gets two kinds of 'directional feedback'. (1) A User Simulator (GPT-5-mini) role-plays 20 sampled users, each with a persona built from their history and Activity/Conformity/Diversity traits. It critiques their top-k recommendation lists in natural language, and the critiques are summarized. (2) A Model Diagnosis Tool runs code probes on the trained model, starting with embedding collapse (mean pairwise cosine similarity of item embeddings) and ranking margin, and an LLM turns the results into a diagnosis report. A planner (GPT-5-mini) turns both reports into research queries, retrieves 3 arXiv papers, and writes a development report. The coding agent (GPT-5) then edits the codebase.

The Diagnosis Tool itself also evolves (Diagnosis Tool - Model Co-Evolution): after each code change an LLM analyses the new codebase and the simulator's critiques and writes new diagnostic metrics (e.g. a top-k diversity metric). Baselines AlphaEvolve (via OpenEvolve) and DeepEvolve (AlphaEvolve plus RAG) use the same seed, the same GPT-5 coder, and the same 21-iteration cap, but receive only the scalar metric. All recommenders use embedding dimension 50, batch size 128, lr 0.001, and up to 300 epochs. Evaluation is leave-last-out with each test item ranked against 99 random negatives; NDCG@5 and HR@5 are computed on real held-out interactions with no LLM involved.

### Claim
Starting from a SASRec seed on Amazon CDs, the codebase evolved by Self-EvolveRec reaches NDCG@5 0.3865 / HR@5 0.5274. That is above DeepEvolve (0.3610 / 0.4870), AlphaEvolve (0.3528 / 0.4623) and the seed SASRec (0.3559 / 0.4676), all under the same seed, LLMs and 21-iteration budget. The same ordering holds on Electronics (0.2600 vs. 0.2508 DeepEvolve vs. 0.2063 AlphaEvolve NDCG@5).

### Claim Source
Table 1, page 6

### Metric
NDCG@5 and HR@5 on the leave-last-out test item ranked among 100 candidates (1 positive + 99 random negatives), higher is better. Single run per cell; no standard deviations, seeds or confidence intervals are reported.

### Comparison
Self-EvolveRec vs. AlphaEvolve and DeepEvolve (scalar-metric-only LLM code evolution), each initialized from the same SASRec seed codebase with GPT-5 as coder and 21 max iterations; the seed SASRec and NAS baselines (AutoFIS, NASRec, AutoLossGen, DNS-Rec) are also listed.

### Falsification Criterion
Running the released Self-EvolveRec and DeepEvolve pipelines from the SASRec seed on CDs (ideally several runs each) gives Self-EvolveRec a test NDCG@5 that is not higher than DeepEvolve's, or the 0.025 NDCG@5 gap falls within the run-to-run spread of either method.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1422x311 at 0x1CBD1DD4F20>

### Image Kind
table

### Caption
Table 1: Overall model performance (A: AlphaEvolve, D: DeepEvolve).

### Arxiv Url
https://arxiv.org/abs/2602.12612

### Openreview Url
https://openreview.net/forum?id=OBBrMRbMXq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.12612

###  Split
train

---

## Paper 168
### Arxiv Id
2602.13466

### Title
Language Model Memory and Memory Models for Language

### Authors
['Benjamin L Badger']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
The last-token, last-layer embedding of a language model is often treated as a 'memory' of the input, both in retrieval (single-vector embeddings) and in memory models that replace token sequences with embeddings to cut KV-cache size and time to first token. How much input information such an embedding actually holds is rarely measured. If causally trained embeddings hold little information about their input, they cannot support arbitrary lookup of input content, which would explain why memory models and single-embedding retrievers underperform full-context transformers.

### Method
An encoder model (masked mixer, d_m = 1024, or transformer, d_m = 512; n_l = 8; n_ctx = 512) is first trained on FineWeb-edu with one objective: autoencoding (regenerate the input from the last-token embedding), causal next-token prediction, or causal then InfoNCE retrieval; an untrained encoder is also tested. The encoder is then frozen (except that its token-embedding layer is replaced by a trainable transformation), and a fresh decoder (usually of the same size and architecture as the encoder) is trained to regenerate the full 512-token input from only the encoder's last-hidden-layer, last-token embedding. That embedding is 'unrolled' into n_ctx decoder inputs by a trainable linear projection over a sliding window of the embedding (after Morris et al., 2023). The Table 1 caption states that all models were trained for 200k steps.

Information retention is reported on held-out FineWeb-edu as (i) the decoder's cross-entropy loss, (ii) an entropy ratio H_r = 1 - H(p,q)/H(uniform,q) (= 1 - loss/9.03 for the 8k tokenizer), and (iii) token accuracy, the percentage of non-pad input tokens the decoder reproduces exactly. Training uses AdamW with a 500-step warmup, peak LR 2e-4 (transformers) or 5e-4 (mixers), linear decay, and global batch 128.

### Claim
With n_ctx = 512 on FineWeb-edu, a decoder trained to invert a frozen autoencoder-trained encoder's single embedding recovers 76.96% of input tokens (mixer) and 33.5% (transformer), whereas the same procedure on equally sized causal-LM encoders recovers only 5.48% (mixer) and 5.01% (transformer), barely above untrained encoders (4.67%).

### Claim Source
Table 1, page 6

### Metric
Token accuracy (% of non-pad input tokens exactly regenerated, higher is better) on held-out data; also entropy ratio H_r and decoder cross-entropy loss. No ± reported (single runs).

### Comparison
Frozen autoencoder-trained encoder vs. frozen causal-LM-trained encoder (and causal->retrieval, untrained), same architecture, size, data, and inversion-decoder training, for both masked mixers and transformers

### Falsification Criterion
Under matched architecture, data, and inversion-decoder budget, the causal-trained encoder's embedding allows token recovery comparable to the autoencoder's (e.g. the autoencoder's advantage shrinks to a few percentage points), or the autoencoder's embedding does not allow substantially more than ~5% token recovery.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1325x580 at 0x1CBD1DD4F80>

### Image Kind
table

### Caption
Table 1: Information Retention (all models n_ctx = 512, n_l = 8 mixers d_m = 1024 and transformers d_m = 512, trained for 200k steps). 'Causal -> Retrieval' signifies a model first pretrained for causal modeling, then trained for retrieval via InfoNCE. Validation models were trained as autoencoders once, rather than trained followed by a freeze on the encoders and re-trained.

### Arxiv Url
https://arxiv.org/abs/2602.13466

### Openreview Url
https://openreview.net/forum?id=SCvNm4wa7n

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.13466

###  Split
train

---

## Paper 169
### Arxiv Id
2602.13483

### Title
Finding Interpretable Prompt-Specific Circuits in Language Models

### Authors
['Gabriel Franco', 'Lucas M Tassis', 'Azalea Rohr', 'Mark Crovella']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Circuit tracing in mechanistic interpretability tries to find the small set of model components and the information passed between them that explains a model's behaviour on a prompt. Patching-based methods need many forward passes and counterfactual prompts. Attention-causal communication (ACC, Franco & Crovella, NeurIPS 2025) instead traces, from a single forward pass, which upstream components write into low-dimensional subspaces of an attention head's QK matrix that cause the head to attend to a given token pair. ACC traces are noisy, though: they contain many components and high-dimensional signals, which makes them hard to read and possibly includes spurious parts.

### Method
For an attention head (l, a) attending to destination/source tokens (d, s), with QK matrix Omega = W_Q W_K^T = sum_k sigma_k u_k v_k^T, ACC++ decomposes the destination residual into upstream component outputs (embeddings, earlier heads, MLPs) and forms one rank-1 candidate signal per (component, singular direction) pair, u_k u_k^T o_m (source side analogous with v_k). Candidates are scored by Integrated Gradients on the post-softmax attention weight A_ds, then greedily removed (highest first, recomputing attention) until A_ds falls below tau(d) = k/d (the paper states k = 2.5 for IOI; Appendix D gives 1.5 <= k <= 2.5 as the range and does not state k separately for GP/GT). The removed candidates are the signals (edges). The circuit is built by seeding at components with a direct effect on the correct-answer logit direction and recursing upstream over every attention firing in the trace. Bias and RoPE are folded into the token vectors so each head has a single Omega.

The baseline is the original ACC solver (Relative Attention, RA) from [1], which picks subspaces and components separately and uses a linear surrogate on pre-softmax scores. Both are run under the exact experimental setup of [1] (same datasets and protocol, Appendix E) on IOI, Gender Pronoun (GP) and Greater-Than (GT) for GPT-2 Small, Pythia-160M and Gemma-2 2B, and the number of nodes and edges per traced circuit is compared. Appendix E (Figure 23) checks that ACC++ circuits keep comparable precision/recall/F1 against canonical reference circuits.

### Claim
Under the same tracing setup, ACC++ circuits for IOI in GPT-2 Small have 85 ± 1 nodes and 154 ± 3 edges versus 205 ± 2 nodes and 639 ± 9 edges for ACC, and across all 8 task/model settings ACC++ circuits are smaller (about 1.8x to 15x fewer nodes and 2x to over 100x fewer edges; the paper summarizes this as 2x to 10x smaller), while keeping precision/recall against reference circuits comparable to ACC.

### Claim Source
Table 1, page 5 (supporting: Figures 18, 19, 23 in Appendix E, pages 27-28)

### Metric
Mean number of nodes and edges per traced circuit (lower = more compact); ± is standard error across prompts. Circuit quality is precision/recall/F1 against canonical reference circuits (Figure 23, no error bars).

### Comparison
ACC++ vs. the original ACC solver (Relative Attention) of Franco & Crovella 2025 on the same prompts, for IOI/GP/GT on GPT-2 Small, Pythia-160M and Gemma-2 2B.

### Falsification Criterion
A reimplementation of ACC++ under the setup of [1] gives GPT-2 Small IOI circuits that are not substantially smaller than ACC's (e.g. node ratio below 1.5x, or edges within a few standard errors), or the smaller ACC++ circuits lose clearly more precision/recall/F1 against the reference IOI circuit than ACC does.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=619x388 at 0x1CBD1DD5070>

### Image Kind
table

### Caption
Table 1: Comparison of ACC and ACC++ graph sizes across tasks and models. Entries are mean ± std. error.

### Arxiv Url
https://arxiv.org/abs/2602.13483

### Openreview Url
https://openreview.net/forum?id=FHfc57fnQe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.13483

###  Split
train

---

## Paper 170
### Arxiv Id
2602.13906

### Title
How Accurately Can a Gaussian Approximate Stochastic Approximation Iterates?

### Authors
['Shaan U Haque', 'Zedong Wang', 'Zixuan Zhang', 'Siva Theja Maguluri']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Stochastic approximation (SA), x_{k+1} = x_k + α_k (F(x_k) + M_k), underlies SGD and many reinforcement-learning algorithms. Classical results show the rescaled iterate (x_k − x*)/√α_k converges in distribution to a Gaussian, but say nothing about how close it is at finite k. This paper bounds the Wasserstein-1 distance between the rescaled iterate and a Gaussian at each time k, and argues that a time-varying Gaussian with a recursively defined covariance Σ_k is a better finite-time approximation than the classical asymptotic Gaussian.

### Method
With step sizes α_k = α/(k+K)^ξ, the paper proves d_W(y_k, Σ_k^{1/2} Z) = Õ((k+K)^{-ξ/2}) for the time-varying covariance Σ_k defined by a recursion (Eq. 4.4), while the distance to the asymptotic Gaussian (covariance solving the Lyapunov equation) decays only as (k+K)^{-min(ξ/2, 1−ξ)}, with matching lower bounds (Proposition 4.5) when the noise has non-zero third moment. So the negative log-log slope m is ξ/2 for the time-varying Gaussian and min(ξ/2, 1−ξ) for the asymptotic one, which differ for ξ > 2/3.

Simulation (Appendix B.1-B.2): scalar linear SA x_{k+1} = (1 − α_k A) x_k + α_k M_k with A = 2, α_k = 1/(k+1000)^ξ, additive centered Exponential(1) noise, N = 2×10^8 independent paths, k_max = 100,000. The exact 1D W1 distance between the empirical y_k = x_k/√α_k and N target Gaussian samples (sorted-sample L1) is recorded every 50 iterations, and m̂ is the negative slope of a linear regression of log W1 on log(k+K), for ξ ∈ {0.1, ..., 1.0}.

### Claim
For scalar linear SA with centered exponential noise, the estimated W1 decay slope to the time-varying Gaussian tracks ξ/2 (about 0.39 at ξ = 0.8, 0.40 at ξ = 0.9), while the slope to the asymptotic Gaussian follows min(ξ/2, 1−ξ) and drops (about 0.24 at ξ = 0.8, 0.10 at ξ = 0.9).

### Claim Source
Figure 3, page 10

### Metric
m̂ = negative slope of log W1 distance vs. log(k+K) from linear regression (higher means faster convergence); single run, no error bars or confidence intervals reported; values read off the plot and approximate

### Comparison
Empirical slope to the time-varying Gaussian N(0, Σ_k) vs. empirical slope to the asymptotic Gaussian N(0, Σ), each against its theoretical rate, across ξ from 0.1 to 1

### Falsification Criterion
Re-running the simulation, m̂ for the time-varying Gaussian at ξ = 0.8-0.9 is not clearly above m̂ for the asymptotic Gaussian (e.g. gap under ~0.1), or either empirical slope deviates from its theoretical curve by more than ~0.1 for ξ ≤ 0.8.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=875x580 at 0x1CBD1DD5220>

### Image Kind
figure

### Caption
Figure 3: m̂ (estimated negative slope of log-log plot) as a function of step-size parameter ξ

### Arxiv Url
https://arxiv.org/abs/2602.13906

### Openreview Url
https://openreview.net/forum?id=DE5fL6A9eH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.13906

###  Split
train

---
