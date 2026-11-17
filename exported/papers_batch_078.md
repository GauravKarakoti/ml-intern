# NeurIPS 2026 Papers — Batch 78

## Paper 771
### Arxiv Id
2609.15126

### Title
MoME: Mixture-of-Memory Embeddings for Context-Aware Sparse Lookup

### Authors
['Muchen Li', 'Leonid Sigal', 'Renjie Liao']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Conditional-memory methods add large token-indexed embedding tables to a transformer. Each token looks up a few rows, so capacity grows with little extra compute. Examples are Value Embedding (a per-token table added to the attention value stream), STEM, Per-Layer Embedding, and Engram/Bigram (n-gram hashed tables). In all of these the row that gets read is a fixed function of the token (or n-gram) identity. The same surface token (e.g. 'bank' or 'python') therefore always retrieves the same memory, whatever its meaning in context. The paper asks whether making the lookup context-dependent gives better language modelling for the same memory budget and FLOPs.

### Method
MoME replaces each token-indexed row of a value-embedding style table with M memory slots, E_mem in R^{N x M x d_value}. In a memory-augmented block, the row is chosen by the token (f(x_t) = token id by default, so N = V). A per-head linear router on the hidden state h_t entering the block produces M slot logits. The router takes the top-K slots (K = 2), weights them with a sigmoid normalised over the selected slots, and sums them into one memory vector per value head. That vector is added to the attention value v_{t,i} through a per-head gate 2*sigmoid(W_gamma h_t + b_gamma). All heads in a layer share one table but route independently. Memory blocks sit on alternating layers.

In the scaling sweep, the backbone is nanochat d12 (12 layers, d_model 768, 6 heads of dim 128, 32k BPE vocabulary). Every run is trained on FineWeb-Edu to a target of 3e18 training FLOPs (about 3.3B tokens), with 524,288-token batches, 2048-token context, and Muon plus AdamW (memory table AdamW lr 0.2, wd 0.001). The memory budget is swept over 3 to 24 'blocks' of about 25.2M parameters each (75.5M to 604M). Bigram (modded-nanogpt style: a hash of the previous and current token indexes a shared d_model table added to the residual stream through hidden-state-conditioned gates) gets the same parameter count at each budget. MoME scales the slot count M at each budget. Validation bits-per-byte is measured on 20,971,520 held-out FineWeb-Edu tokens, averaged over seeds 42, 43 and 44.

### Claim
On the nanochat d12 backbone at 3e18 training FLOPs, MoME reaches lower validation bpb than an equal-memory Bigram table at every budget, and the gap grows with memory. At 302M memory parameters it scores 0.8569 ± 0.0002 vs. 0.8606 ± 0.0012, and at 604M it scores 0.8533 ± 0.0003 vs. 0.8571 ± 0.0010 (the no-memory base is 0.8785).

### Claim Source
Table 17, page 22 (Appendix A.9.1); same data plotted in Figure 2, page 8

### Metric
Validation bits-per-byte on FineWeb-Edu (lower is better); mean ± std over 3 seeds (42, 43, 44). Train bpb and CORE are also reported, but CORE differences are mostly within std.

### Comparison
MoME (K=2, slot count M scaled with budget) vs. Bigram (hash table size scaled with budget), with matched memory parameters at each of 8 budgets, the same backbone, data and training FLOPs

### Falsification Criterion
Retraining nanochat d12 at 3e18 FLOPs with 302M (or 604M) memory parameters, MoME's mean validation bpb is not lower than Bigram's by more than the seed std (e.g. the gap is under about 0.0015 bpb), or Bigram matches or beats MoME.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x761 at 0x1CBE0055520>

### Image Kind
table

### Caption
Table 17: Memory-size scaling sweep on the 12-layer nanochat backbone trained at 3e18 FLOPs (~3.3B tokens), with block counts {3, 6, 9, 12, 15, 18, 21, 24}. Blocks is the memory expansion factor; each block adds ≈ 25.2M parameters to the memory table. Values are 3-seed means ± std. The Base-model row is the no-memory baseline imported from Table 2. Bigram and MoME share the same memory budget at each block count, so the rows are directly comparable. Figure 2 plots the val bpb column vs. memory.

### Arxiv Url
https://arxiv.org/abs/2609.15126

### Openreview Url
https://openreview.net/forum?id=9mjuvwVddL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.15126

###  Split
train

---

## Paper 772
### Arxiv Id
2609.15182

### Title
VisInteract: Towards Dynamic Interactive Text-to-Visualization under Imperfect Queries

### Authors
['Wenxin XU', 'Jinwei Lu', 'Hwanhee Kim', 'Chen J Zhang', 'Xiao-Yong Wei', 'Haoyang LI', 'Yuanfeng SONG']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Text-to-Visualization systems turn a natural-language request and a database into a chart. Real requests are often ambiguous, incomplete or factually wrong (for example, a year missing from the database, or a chart type that does not fit the data), but existing benchmarks and methods assume a well-specified query and produce one chart in a single pass. Recovering what the user actually wants requires asking clarifying questions and reacting to feedback on draft charts, and existing benchmarks do not measure this ability.

### Method
VisInteract-Bench has 1,098 samples built from the 11 BIRD Mini-Dev databases. Each sample pairs an imperfect query (1-3 of 14 injected ambiguity, incompleteness or factual-error templates) with a hidden set of natural-language key features and a validated ground-truth Altair chart. A simulated User Agent answers ask_user_text questions (it sees only the key-feature types the question touches) and, through ask_user_vis, compares a rendered chart with the ground-truth chart and returns a 1-10 satisfaction score plus a critique. A Code Judge and a Chart Judge (Qwen3.5-plus) decide for each key feature whether the submission satisfies it. Merge Task Score is the fraction of samples in which every key feature passes both judges.

Vis-MCTS runs MCTS over tool calls (execute_sql, execute_altair, ask_user_text, finish). It has 10 rollouts, depth up to 20, progressive widening (C_pw=2, alpha=0.5, child cap K_max), UCT with c=2 and temperature 0.8. Clarification answers and visual critiques are shared across rollouts. The terminal ask_user_vis score is split by an LLM into data, design and intent scores (weights 0.4/0.4/0.2) and backpropagated only to SQL, Altair and question nodes respectively. The method returns the terminal chart with the highest user score. The main baseline, Best-of-N (ReAct), runs 10 independent ReAct chains with the same tools, successor constraints, depth cap, temperature 0.8 and User Agent, and returns the chain whose terminal chart gets the highest ask_user_vis score.

### Claim
On VisInteract-Bench (1,098 samples) with Qwen3.5-flash as the backbone, Vis-MCTS reaches a Merge Task Score of 51.46% vs. 38.06% for Best-of-N (ReAct) under the same 10-rollout budget (+13.40). With Gemini-3.1-flash-lite-preview the scores are 57.19% vs. 40.92% (+16.27).

### Claim Source
Table 2, page 7

### Metric
Merge Task Score (%), higher is better: the share of samples where all key features pass both the Code Judge and the Chart Judge (Qwen3.5-plus). Each number is the mean of three independent evaluation runs. The table has no per-cell error bars; the text says only that the mean std is about 0.86.

### Comparison
Vis-MCTS vs. Best-of-N (ReAct) with N=10 (strongest baseline), plus ReAct, MultiVis-Agent, Self-Correction LLM and nvAgent, all on the same backbone and the same simulated User Agent

### Falsification Criterion
On the full benchmark with Qwen3.5-flash, Vis-MCTS's Merge Task Score is not clearly higher than Best-of-N (ReAct) with N=10: for example, the gap is under about 3 points (a few times the reported std of about 0.86), or Best-of-N matches or beats Vis-MCTS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x600 at 0x1CBE00556A0>

### Image Kind
table

### Caption
Table 2: Main results on VisInteract-Bench. † Non-interactive methods. ‡ Interactive methods. Within each backbone, the best result is highlighted in blue and the second-best in light blue.

### Arxiv Url
https://arxiv.org/abs/2609.15182

### Openreview Url
https://openreview.net/forum?id=taklyDq3WJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.15182

###  Split
train

---

## Paper 773
### Arxiv Id
2609.17042

### Title
Learning Options for Compositional Motor Control with Adapter Banks

### Authors
['Sreejan Kumar', 'Marcelo G Mattar', 'Lea Duncker']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Skilled motor control seems to rely on a finite set of reusable primitives that can be recombined into new movements. Neuroscience theory (Logiaco et al. 2021) proposes that such primitives could be low-rank perturbations of a shared cortical recurrent network, selected through thalamocortical loops. That theory does not say how such a system would be learned. The paper asks whether a recurrent controller with a bank of selectable adapters can be learned end-to-end from demonstrations of closed-loop arm control. It also asks whether the learned primitives can be resequenced into movements the network never saw, better than a standard multitask RNN that is conditioned on a rule input.

### Method
The setting is closed-loop control of a two-link, six-muscle arm (motornet RigidTendonArm26 with Hill muscles), following Lazzari and Saxena (2025). The teacher is a multitask RNN that receives a one-hot rule input over 10 tasks (5 half and 5 compound movements: reach, clockwise and counter-clockwise circles, figure-8, inverted figure-8), together with go cue, speed, target and proprioceptive feedback. The student (CABRA) has a shared LSTM core (H=256) and a bank of K=10 full-rank residual adapters, Delta_k(h) = W_out tanh(W_in h). Codes 0-4 are reserved for extension and codes 5-9 for retraction. A CompILE-style encoder reads the teacher's demonstrations, segments each one into 2 parts and picks one code per segment with Gumbel-softmax. The decoder rolls out the arm in closed loop, with the selected adapter perturbing the hidden state. The student is trained only on the 5 compound trajectories and never sees the rule input. Training uses hand-trajectory L1 to the teacher, KL terms, and auxiliary DIAYN and muscle-excitation losses, with Adam at lr 1e-4 for 30k iterations.

Transfer test: both trained networks are frozen. For each one, only a T x 10 matrix of logits is optimized. A temperature-0.5 softmax turns it into per-timestep weights over the 10 rule inputs (teacher) or the 10 adapter codes (student). The optimizer is Adam at lr 0.1 for 350 steps, minimizing hand L1 to a synthetic 'two-petal' target: reach extension, then circle retraction, then circle extension, then reach retraction. These pairings did not appear in either network's training data. Optimizer, initialization, target and evaluation are identical for the two networks.

### Claim
When a soft 10-way policy over the task interface of a frozen network is optimized for 350 steps to produce the novel two-petal trajectory, the adapter-bank student reaches a final hand L1 of about 0.005, while the rule-input-conditioned teacher plateaus at about 0.04 (roughly 8x worse).

### Claim Source
Figure 6 (panel B), page 8

### Metric
Hand-trajectory L1 error to the target (m, lower is better) at the end of transfer optimization. Single run, no error bars.

### Comparison
Frozen CABRA student with an optimized soft policy over adapter codes vs. frozen multitask teacher RNN with an optimized soft policy over rule inputs. Optimizer, target, initialization and step budget are identical.

### Falsification Criterion
After retraining both networks as described, the student's final transfer L1 on the two-petal target is not clearly lower than the teacher's (for example, less than 2x lower), or the gap disappears across independent training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x944 at 0x1CBE0055790>

### Image Kind
figure

### Caption
Figure 6: Out-of-distribution compositional transfer. (A) The two-petal target trajectory, composed of four movement segments stitched together in a novel combination. (B) Hand L1 during transfer optimization, in which both networks are frozen and a 10-dimensional soft policy over the network's task interface is optimized for 350 steps via gradient descent. Final teacher L1 ≈ 0.04; final student L1 ≈ 0.005. (C) Final teacher (top) and student (bottom) hand trajectories under the optimized policies. Open circle marks the home position; star marks the reach target. (D) Final policies. Top: teacher rule-input weights over time. Bottom: student adapter-code weights.

### Arxiv Url
https://arxiv.org/abs/2609.17042

### Openreview Url
https://openreview.net/forum?id=qPRbaqMTnX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.17042

###  Split
train

---

## Paper 774
### Arxiv Id
2609.17376

### Title
Large Language Models Develop Belief State Geometry In-Context

### Authors
['Daniel Balcells', 'Andrew Jun Lee', 'Chirag Rastogi', 'Paul Riechers', 'Adam Shai', 'Xavier Poncini']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs can predict sequences from processes they never saw in training (in-context learning), but it is unclear what internal representation supports this. Computational mechanics predicts that an optimal predictor of data from a hidden Markov model (HMM) must track the belief state, the posterior over the HMM's hidden states given the token history, and toy transformers trained on HMM data are known to encode this belief state linearly. The paper asks whether off-the-shelf LLMs, prompted only with HMM-generated tokens, form the same representation. A key alternative is that the model represents only the next-token distribution (NTP), which for many HMMs carries strictly less information than the belief state.

### Method
Token sequences of length 20,000 are sampled from 3-state, 2-symbol HMMs (e.g. Wing(α=0.98, x=0.4), Strata(α=0.97, t0=0.38, t1=0.54); transition matrices in Appendix C.1, Eqs. 9–10, stationary initial distribution). The two symbols are written as the letters F and Q separated by spaces ("F Q F ...") so that each HMM symbol is one LLM token. Qwen3.5-9B is run on each sequence, and residual-stream activations after each layer's MLP (before the next LayerNorm) are recorded. The ground-truth belief state η at each position is computed by Bayesian filtering (Eq. 3) and the ground-truth NTP by ηM (Eq. 5).

Probes use positions t ≥ 15,000 (the last 5,000 tokens, after in-context prediction has converged). For each sequence and layer, an ordinary-least-squares linear regression from activations to belief states is fit on a random 20% of positions (1,000) and scored by R² on the held-out 80% (4,000), then averaged over 10 sequences. The comparison baseline is a linear regression from the ground-truth NTP (or log-NTP) vector to the belief state on the same sequence and split. This baseline needs no LLM, and it bounds how much belief information a pure NTP representation could linearly carry. Activations exceeding it means they hold belief information beyond the NTP.

### Claim
For Qwen3.5-9B prompted with Wing(α=0.98, x=0.4) data, held-out R² of linearly decoding the belief state from residual activations is ≈0.99 at layers ≳6, versus ≈0.88 from ground-truth NTP or log-NTP. For Strata(α=0.97, t0=0.38, t1=0.54) it is ≈0.96–0.97 at layers ≳2, versus ≈0.89 (log-NTP) and ≈0.80 (NTP).

### Claim Source
Figure 5 (bottom row), page 9; all parametrizations and LLMs in Appendix L

### Metric
Held-out R² of a linear regression onto the 3-dim belief state (higher is better), averaged over 10 sequences. Error bands are 95% CIs across the 10 sequences and are visually negligible.

### Comparison
Activations → beliefs probe R² (per layer) vs. ground-truth NTP → beliefs and log-NTP → beliefs regression R² on the same sequences and train/test split

### Falsification Criterion
For Wing or Strata with these parameters, activations → beliefs R² does not exceed max(NTP → beliefs, log-NTP → beliefs) R² by more than the across-sequence 95% CI at any middle or late layer of Qwen3.5-9B, or the margin is far below the ~0.08–0.10 R² read off the figure.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x805 at 0x1CBE00557F0>

### Image Kind
figure

### Caption
Figure 5: Activations capture more than only short-suffix beliefs and next-token (log) probabilities (NTP/log-NTP). Top: We decode the full HMM's belief from only the last k tokens, using activations from true-HMM, 1-HMM, and 0-HMM sequences. Bottom: Activations decode belief states better than the ground-truth NTP or log-NTP can. Mess3 is omitted, since its emission matrix is invertible. Error bands are 95% confidence intervals across 10 sequences.

### Arxiv Url
https://arxiv.org/abs/2609.17376

### Openreview Url
https://openreview.net/forum?id=XrED7AYb8U

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.17376

###  Split
train

---

## Paper 775
### Arxiv Id
2609.18127

### Title
Learning Fractional-Order Dynamics from a Single Trajectory

### Authors
['Xiaole Zhang', 'Ziyi Zhang', 'zehao zhao', 'Stephen Tu', 'Guannan Qu', 'Yorie Nakahira', 'Paul Bogdan']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Many signals (EEG, heart rate, network traffic, finance) show long-range dependence: correlations decay as a power law instead of exponentially, so Markovian state-space models fit them poorly. Discrete-time fractional-order linear time-invariant (FOLTI) systems model this with the Grünwald–Letnikov difference operator, which weights the whole past trajectory with power-law coefficients set by an unknown fractional order α. Identifying α and the system matrix A jointly from a single trajectory is a nonlinear problem with strongly dependent data, and existing methods either estimate α with a separate proxy (wavelets) or truncate the memory to an augmented Markov state.

### Method
The model is Δ^α x_{s+1} = A x_s + η_s with η_s ~ N(0, σ² I), where (Δ^α x)_s = Σ_{j=0}^{s} Ψ(α, j) x_{s−j} and Ψ(α, j) = diag(ψ(α_i, j)), ψ(α_i, j) = Γ(j − α_i)/(Γ(−α_i)Γ(j+1)); each coordinate i has its own order α_i ∈ (0, 1). FO-GS (Algorithm 1) works row by row: for each coordinate i and each candidate α on a uniform grid over a search interval, it computes the fractional-difference row Δ^{α} X_t^{(i)} over the full history, fits the i-th row of A by ordinary least squares on X_t = [x_0, ..., x_{t−1}] (eq. 7), and evaluates the profiled squared-residual loss (eq. 8). It keeps the α with the smallest loss and the corresponding OLS row.

Synthetic setup (Appendix A.1): 2-dimensional systems, α_i,⋆ ~ U[0.1, 0.5] independently, A⋆ with eigenvalues ~ U[−0.5, 0.5], initial state ~ N(0, 4.0²). FO-GS searches [0.05, 0.55] with 20 grid points per coordinate and ridge 1e−6. Baselines: FO-BS (Chatterjee & Pequito 2022: binary search on α with tolerance 1e−2 over [0.05, 0.55], then OLS on a truncated lifted state with memory p = 40, ridge 1e−6) and FO-WT (Flandrin: Haar-wavelet estimate of α, min level 2, linear detrending, then OLS with ridge 1e−6). MSE of α and of A is averaged over 5 random systems × 20 Monte Carlo rollouts. In the noise sweep, t = 200 and σ ∈ {0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40}.

### Claim
On synthetic 2-D FOLTI systems with a single trajectory of length t = 200, FO-GS has roughly half the MSE of the better baseline (FO-BS or FO-WT) for both α and A at every noise level σ from 0.05 to 0.4, with non-overlapping 95% CIs: e.g. at σ = 0.1, α-MSE ≈ 0.015 vs. ≈ 0.033 (FO-BS) and A-MSE ≈ 0.010 vs. ≈ 0.021 (FO-WT); at σ = 0.4, α-MSE ≈ 0.025 vs. ≈ 0.050 and A-MSE ≈ 0.017 vs. ≈ 0.027.

### Claim Source
Figure 2 (middle column, 'noise scale' panels), page 9; setup in Appendix A.1, page 14

### Metric
Mean squared error of the estimated fractional order α and of the estimated system matrix A (lower is better), averaged over 5 random systems × 20 rollouts; shaded bands are 95% confidence intervals. Values below are read off the plot and are approximate.

### Comparison
FO-GS vs. FO-BS (binary search + truncated lifted-state OLS) and FO-WT (wavelet α estimate + OLS) on the same synthetic systems and trajectories

### Falsification Criterion
Re-running the Appendix A.1 noise sweep (t = 200), FO-GS's mean MSE for α or for A is not clearly below the better of FO-BS and FO-WT (e.g. less than ~1.5× lower, or overlapping 95% CIs) at σ ≥ 0.05.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1269x688 at 0x1CBE00558E0>

### Image Kind
figure

### Caption
Figure 2: Comparison of the MSE on synthetic FOLTI system identification. Shaded regions indicate 95% confidence intervals (CI). Columns: varying trajectory horizon t (σ = 0.1), varying noise scale σ (t = 200), varying number of grid points M (σ = 0.01, t = 100); top row MSE of α, bottom row MSE of A.

### Arxiv Url
https://arxiv.org/abs/2609.18127

### Openreview Url
https://openreview.net/forum?id=tmXiqgJPDD

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.18127

###  Split
train

---

## Paper 776
### Arxiv Id
2609.19465

### Title
Compositional Reasoning in Language Models under Reinforcement Learning Post-Training

### Authors
['Yu He', 'Yingxi Li', 'Yifei Wang', 'Ellen Vitercik']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
RL post-training with verifiable rewards is now a standard way to improve LLM reasoning. One tempting data-design choice is to train on small, individual skills, because rewards and verifiers are easy to write for them, and hope the model learns to compose those skills at test time. The paper asks whether that works. It models a reasoning task as a dependency graph of skill invocations and defines three levels of compositionality: single-skill chains (one skill repeated), multi-skill chains (different skills interleaved), and branch-merge graphs (non-linear dependencies). It then tests transfer in both directions on data-structure tasks from DSR-Bench, which have exact, programmatically checkable answers.

### Method
Tasks come from five data-structure domains (array, BST, counting Bloom filter, hashmap, min-heap) plus segment-tree construction. An atomic task is one skill invocation on a given state (e.g. one insert into a given array). A compound task is a chain of invocations whose final state must be returned: Level I stacks inserts only; Level II interleaves inserts (p = 0.7) and deletes (p = 0.3); Level III is segment-tree construction (SplitInterval, MakeLeaf, MergeSummaries, AssembleNode) with a pre-order output. Problem length is the initial structure size and, for compound tasks, also the number of operations. All data is generated synthetically, with values either integers in 0-100 or English-alphabet strings depending on the domain, and deterministic tie-breaking so each prompt has one correct answer.

Starting from Qwen3-4B-Instruct, RL-Atomic is trained with GRPO only on atomic tasks and RL-Compound only on compound tasks, both at problem lengths 5-10, with a binary reward (the extracted \boxed{} answer matches ground truth after normalization). Training uses verl + vLLM, 30 steps, batch 128 prompts, 5 rollouts per prompt, lr 5e-6, KL coef 0.001, entropy coef 0.001, max response 4096 tokens (8192 / 16384 for lengths 11-20 / 21-30). Both models and the untrained Base are evaluated on held-out atomic and compound tasks at lengths 5-30 (accuracy = exact match of the final state), averaged over 3 runs.

### Claim
With Qwen3-4B-Instruct trained at lengths 5-10, RL-Compound beats RL-Atomic on compound tasks at test length 10 at every level (Level I ~0.41 vs ~0.22, Level II ~0.44 vs ~0.25, Level III ~0.53 vs ~0.00), while on atomic tasks the two stay within ~0.03 of each other at length 10 for Levels I and II and both stay at 0.95 or higher for Level III.

### Claim Source
Figure 3, page 5

### Metric
Exact-match accuracy of the final data-structure state, higher is better; mean over 3 runs with std shown as a shaded band. Values below are read off the plot and are approximate.

### Comparison
RL-Compound (GRPO on compound tasks) vs. RL-Atomic (GRPO on atomic tasks), same base model and same number of training steps, with the untrained Base model as reference; evaluated on both atomic and compound tasks.

### Falsification Criterion
Re-running GRPO on Qwen3-4B-Instruct with matched settings, RL-Atomic's compound-task accuracy at length 10 comes within about one std of RL-Compound's (e.g. a gap under ~0.08 on Level I or II), or RL-Compound's atomic-task accuracy falls clearly below RL-Atomic's (by more than ~0.05 at lengths 10-15).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x722 at 0x1CBE0055A90>

### Image Kind
figure

### Caption
Figure 3: Evaluation on three compositionality types with Qwen3-4B-Instruct, averaged across three runs with the standard deviation shown as a shaded region. Rows evaluate atomic (decomposed skill) and compound (composed task) tasks. RL-Atomic trains on atomic tasks, while RL-Compound trains on compound tasks. Models are trained on small problem lengths (5-10) and evaluated on larger ones (up to 30). Results show a consistent decomposed-to-composed asymmetry.

### Arxiv Url
https://arxiv.org/abs/2609.19465

### Openreview Url
https://openreview.net/forum?id=4ElMzrtekX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.19465

###  Split
train

---

## Paper 777
### Arxiv Id
2609.19622

### Title
Geometric Gain Graph: Zero-Token Graph Construction for Multi-Hop RAG

### Authors
['Zeliang Li', 'Xiaofen Xing', 'Wenyu Tao', 'Kailing Guo', 'Xiangmin Xu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multi-hop question answering needs a retriever to find several documents that are each relevant to the question but carry different information. Dense retrievers tend to return near-duplicates of the query (a 'similarity trap'), while graph-based RAG systems such as LightRAG and HippoRAG2 build entity graphs with many LLM calls during indexing (millions of tokens) and either drift off-topic or remain bound to surface similarity. The paper asks whether a graph built only from document embeddings, with no LLM tokens spent on indexing, can retrieve better multi-hop evidence.

### Method
G3RAG builds a document-only graph from passage embeddings (NV-Embed-v2 or Qwen3-8B-embed). For two passages with cosine similarity x, the edge weight is g_ij = x * sqrt(1 - x^2) (cos θ · sin θ), kept only for x in [0.1, 0.7]. A hub penalty multiplies each edge into node j by exp(-β ρ_j), where ρ_j is j's mean cosine similarity to all nodes (β = 0.7 on MuSiQue, 0.1 elsewhere). Rows are normalized into a transition matrix T.

At query time, dense retrieval returns k = 10 candidates; an LLM filter (Llama-3.3-70B) keeps s = 2 seed passages. A uniform vector over the seeds is multiplied once by T (one diffusion step, no PageRank iterations), and the seeds plus top diffused nodes form n = 5 passages given to Llama-3.3-70B with HippoRAG2's QA prompt. HippoRAG2 uses the same embedder, generator, prompts, k = 10, n = 5 and its own s = 5. Evaluation uses 1,000 sampled questions per dataset from HippoRAG's curated MuSiQue, 2WikiMultiHopQA and HotpotQA with HippoRAG2's passage corpora.

### Claim
On MuSiQue (1,000 questions, NV-Embed-v2 embeddings, Llama-3.3-70B reader, 5 retrieved passages), G3RAG reaches answer F1 52.28 vs. 47.60 for HippoRAG2, a +4.68 point gain with paired-bootstrap 95% CI [2.35, 7.02] (p = 0.00018).

### Claim Source
Table 6 (Appendix C.1), page 16; same F1 values in Table 1, page 7

### Metric
QA token-level F1 (higher is better) on 1,000 questions; single run. The CI is a paired bootstrap over questions, not over seeds; no seed variance is reported

### Comparison
G3RAG vs. HippoRAG2 (strongest graph baseline) with identical embedder, generator, prompts and final 5-document budget

### Falsification Criterion
With the same setup on MuSiQue, G3RAG's F1 does not exceed HippoRAG2's, or the paired-bootstrap 95% CI of the difference includes 0.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x244 at 0x1CBE0055AF0>

### Image Kind
table

### Caption
Table 6: Statistical significance of F1 differences using Nv-embed-v2. ∆ denotes G3RAG minus HippoRAG2 in F1 points. Confidence intervals are for ∆, and significance is assessed at p < 0.05.

### Arxiv Url
https://arxiv.org/abs/2609.19622

### Openreview Url
https://openreview.net/forum?id=ZbE8MH6DMy

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.19622

###  Split
train

---

## Paper 778
### Arxiv Id
2609.24089

### Title
FlashBoB: I/O-Efficient Exact Backward-over-Backward for Softmax Attention

### Authors
['Anthony Givans', 'Michael Crawshaw', 'Mingrui Liu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Some training methods differentiate through a gradient computation: Hessian-vector products for second-order optimizers such as Sophia-H, test-time training, gradient-written memory and meta-learning. When the model contains softmax attention, this requires the derivative of the attention backward pass itself (backward-over-backward, BoB). FlashAttention makes the forward and first backward passes I/O-efficient, but has no double backward, so exact attention BoB falls back to PyTorch autograd, which materializes N x N tensors and runs out of memory at modest sequence lengths. Hand-written HVP kernels (from GradMem) and FlashBack reduce but do not remove this cost.

### Method
Given upstream matrices U_Q, U_K, U_V for the first-backward outputs (dQ, dK, dV), BoB computes the gradients of Phi = <dQ,U_Q> + <dK,U_K> + <dV,U_V> with respect to Q, K, V and dO. FlashBoB shows that the softmax double backward introduces only two row-wise scalars (alpha, E) that enter all outputs affinely, so the row-side outputs can be accumulated without knowing the scalars first and corrected at the end of each row block.

This gives an exact two-pass Triton kernel in the FlashAttention execution model: Pass 1 holds a query-row block in SRAM, streams key/value blocks, recomputes probability tiles from the saved log-normalizer L, and writes (alpha, E) plus the row-owned outputs d~(Q) and d~(dO); Pass 2 holds a key/value block, streams row blocks, reads (alpha, E) and writes d~(K), d~(V) once per block. No N x N tensor is written to HBM and no global atomic adds are used. In the benchmark, PyTorch SDPA computes the forward and first backward and only the attention double backward is replaced.

### Claim
On an isolated causal attention layer (batch 4, 12 heads, d = 64, BF16 inputs with FP32 reductions, one A100 80GB), FlashBoB computes exact attention BoB faster than PyTorch autograd (MATH, which fits only up to N = 4,096) and the GradMem HVP-M / HVP-S kernels at every N from 256 to 8,192 (e.g. 25.80 ms vs. 89.14 ms for HVP-S at N = 4,096; 95.11 ms vs. 356.84 ms at N = 8,192, 3.75x), with far lower peak memory (1,702 vs. 55,971 MiB at N = 8,192), and keeps running at N >= 16,384 where all three baselines run out of memory.

### Claim Source
Table 1 (left panel), page 8; extended sweep to N = 262,144 in Table 10 (Appendix K), page 31

### Metric
wall-clock time per BoB call in ms (lower is better; median of 100 CUDA-synchronized timed iterations after 25 warmup iterations) and peak memory via torch.cuda.max_memory_allocated in MiB (lower is better). No ± reported; single-run medians.

### Comparison
FlashBoB vs. MATH (PyTorch autograd double backward), HVP-M and HVP-S (GradMem-derived hand-written HVP kernels), same shapes and hardware

### Falsification Criterion
At d = 64 on an A100 80GB, FlashBoB is not at least ~2x faster than the faster of HVP-M/HVP-S at N = 4,096 or 8,192, or its outputs disagree with the autograd reference beyond BF16/FP32 reduction-order error, or FlashBoB also runs out of memory at N = 16,384 while a baseline does not.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x505 at 0x1CBE0055BE0>

### Image Kind
table

### Caption
Table 1: Isolated attention-layer BoB scaling at d = 64 (NVIDIA A100 80GB) and d = 128 (NVIDIA B300), with batch 4, 12 heads, causal mask, and BF16 inputs with FP32 reductions. Peak memory reports the lowest-memory baseline that fits (HVP-M) versus FlashBoB; full four-method memory tables through N=262,144 are in Appendix K. OOM denotes out of memory; best values are bold.

### Arxiv Url
https://arxiv.org/abs/2609.24089

### Openreview Url
https://openreview.net/forum?id=jDTHY0c03X

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.24089

###  Split
train

---

## Paper 779
### Arxiv Id
2609.24209

### Title
Displacement Geometry Captures Platonic Shared Reality Across Models and Modalities

### Authors
['Chenming Shang', 'Yujin Tang', 'Jun Jie Ou Yang', 'Ruize Xu', 'Adam Breuer', 'Nikhil Singh']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
The Platonic Representation Hypothesis (PRH) says independently trained models converge on a shared statistical model of reality. Both the supporting evidence (mutual-kNN overlap) and the counter-evidence (alignment degrading at scale) define 'shared reality' through sample proximities. This paper asks a different question: after aligning two models' representation spaces, does the vector from sample i to sample j point in the same direction in both? If it does, models could share relational geometry even when the aligned positions of individual samples differ.

### Method
For each model, take hidden states after a transformer block (mean-pooled over tokens for LLMs, CLS or global average pooling for ViTs), reduce them to a common dimension with PCA (500 by default; 20 and 100 also reported) and whiten them (covariance^-1/2). For each model pair, fit a single orthogonal Procrustes rotation (rotation/reflection only, no scaling) on 10,000 matched Flickr30k image-caption items, then evaluate on 10,000 disjoint held-out items. PCA, whitening and the rotation are fit only on the alignment split. After alignment, each model's mean (passed through its own PCA and whitening) is added back.

Two cosine metrics are computed on the held-out items: Pointwise = cos(a_i, b_i), averaged over individual items, and Cross-Model = cos(a_i - a_j, b_i - b_j), averaged over 10,000 random unordered pairs. The mean shift cancels in Cross-Model but not in Pointwise. The model set has 44 encoders: 25 ViTs (supervised, CLIP, DINO, MAE, SigLIP, I-JEPA; base/large/huge) and 19 LLMs (Llama, Gemma, Mistral, OLMo, Bloomz). Results are grouped into vision-vision (V-V), language-language (L-L) and vision-language (V-L) pairs. Randomly initialized models serve as a null and give Cross-Model near zero.

### Claim
At the sample level (Flickr30k, PCA-500, rigid Procrustes alignment), Cross-Model displacement similarity exceeds Pointwise similarity in all three modality groups: V-V 0.45 ± 0.07 vs. 0.31 ± 0.13, L-L 0.73 ± 0.07 vs. 0.36 ± 0.08, V-L 0.31 ± 0.02 vs. 0.19 ± 0.04. The paired median differences are 0.231 ± 0.008 (V-V), 0.387 ± 0.007 (L-L) and 0.146 ± 0.002 (V-L), all with p < 0.0001.

### Claim Source
Table 6 (Appendix C), page 17; paired tests in Table 5 (Appendix B), page 17; summarized in Figure 2a (page 5) and Section 4.3 (page 6)

### Metric
Mean cosine similarity on held-out items or pairs, higher means more agreement. In Table 6, the paper does not define ± (caption and text are silent); it may be a spread over model pairs, but the paper does not say so. In Table 5, ± is the bootstrap SE of the median paired difference (Cross-Model - Pointwise) across model pairs, with Wilcoxon signed-rank p-values (Benjamini-Hochberg adjusted).

### Comparison
Cross-Model (displacement direction) similarity vs. Pointwise (aligned position) similarity, computed with the same Procrustes rotation on the same model pairs and held-out data; randomly initialized networks as a null for Cross-Model

### Falsification Criterion
With the paper's protocol on Flickr30k (PCA-500, whitening, orthogonal Procrustes fit on 10k items and evaluated on 10k disjoint items), the paired Cross-Model - Pointwise difference is not clearly positive (e.g. median D < 0.1 for L-L or ≤ 0 for V-L) over a representative set of model pairs. A weaker refutation: Cross-Model for trained pairs is not clearly above the random-init null.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x222 at 0x1CBE0055D90>

### Image Kind
table

### Caption
Table 6: Comparison: Pointwise vs. Cross-Model similarity across different PCA dimensions.

### Arxiv Url
https://arxiv.org/abs/2609.24209

### Openreview Url
https://openreview.net/forum?id=RhzOixWu51

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.24209

###  Split
train

---

## Paper 780
### Arxiv Id
2609.25655

### Title
From Experts to Sub-experts: Fine-grained Parameter-Efficient Fine-Tuning for MoE LLMs

### Authors
['Zhentao Tan', 'Chang Liu', 'Yao Liu', 'Yue Wu', 'Jieping Ye']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Parameter-efficient fine-tuning (PEFT) of Mixture-of-Experts (MoE) LLMs usually works either on fixed weight matrices (LoRA) or on whole experts: Expert-Specialized Fine-Tuning (ESFT) updates only the experts the router uses most on the target data. The paper argues that whole experts are still too coarse, because inside an activated expert only a small fraction of the intermediate (FFN) channels respond strongly to a given task. Updating whole experts therefore spends trainable parameters on channels that do little for the task.

### Method
NSFT (Neural Sub-expert Fine-Tuning) splits each GLU expert along its intermediate dimension into groups of G consecutive channels (sub-experts; default G = 16 on OLMoE). On the target training data it accumulates each channel's SiLU gate activation over the tokens routed to that expert, normalizes these values within the expert, and multiplies by the expert's routing frequency in that layer. Channel scores are summed per group, groups in a layer are ranked, and the smallest set whose cumulative score reaches τ = 0.2 is made trainable (the same threshold ESFT uses to select whole experts). All other parameters stay frozen.

Because only part of each expert is updated, NSFT multiplies the learning rate per expert by min(d_expert / K, 5), where K is the number of selected channels. It also multiplies gradients per group by a clipped, entropy-tempered ratio of the group's activation energy to the mean energy of the selected groups, and refreshes these coefficients online every 5 steps with EMA 0.9 (dynamic gradient scaling). Training recipe for all methods: 2 epochs, global batch 8, AdamW (β2 = 0.95), peak LR 3e-5 with linear decay to 3e-6, packed sequences of length 8192, bf16, seed 1234. ESFT and LoRA use weight decay 0.1, NSFT uses 0. LoRA is rank 32 or 64 (α = 64 for r32) on the MLP projections.

### Claim
On OLMoE fine-tuned separately on each domain at τ = 0.2, NSFT beats expert-level ESFT while training fewer parameters: SciRiFF 44.38 / 42.05 vs. 40.15 / 38.08 (4k / 8k), RAG-Instruct 70.36 vs. 64.47, TableQA 24.13 vs. 19.47. The in-domain average across six domains is 46.62 vs. 43.42 for ESFT and 43.38 for LoRA-r64, and the general-benchmark average is about the same as ESFT's (45.96 vs. 46.24).

### Claim Source
Table 1, page 6

### Metric
In-domain score on each domain's evaluation set after fine-tuning on that domain (higher is better), plus the mean of GPQA, MMLU-Redux, C-Eval and IFEval ('General Avg.'). Single run with seed 1234; no error bars or seed variance reported.

### Comparison
NSFT-OLMoE (τ = 0.2, G = 16, learning-rate scaling + dynamic gradient scaling) vs. ESFT-OLMoE (τ = 0.2) and LoRA-r32/r64. All use the same data, epochs, batch size and learning-rate schedule. Base model and Full FT are shown for reference.

### Falsification Criterion
Re-running ESFT and NSFT on OLMoE with the stated recipe (ideally over 2-3 seeds), NSFT does not exceed ESFT by at least ~2 points on SciRiFF (4k or 8k) and RAG-Instruct, or the gap is within the seed-to-seed spread, or NSFT's general-benchmark average falls more than ~1 point below ESFT's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x425 at 0x1CBE0055F10>

### Image Kind
table

### Caption
Table 1: In-domain fine-tuning results on OLMoE under threshold τ = 0.2. Each domain column reports the result after fine-tuning on the corresponding domain dataset, while Train. denotes the percentage of trainable parameters. Avg. and General Avg. denote the average in-domain performance and the average general-benchmark performance, respectively.

### Arxiv Url
https://arxiv.org/abs/2609.25655

### Openreview Url
https://openreview.net/forum?id=760IPZeujm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.25655

###  Split
train

---
