# NeurIPS 2026 Papers — Batch 20

## Paper 191
### Arxiv Id
2602.22871

### Title
Test-Time Scaling with Diffusion Language Models via Reward-Guided Stitching

### Authors
['Roy Miles', 'Aysim Toker', 'Andreea-Maria Oncescu', 'Jiankang Deng', 'Ismail Elezi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
A common way to spend more compute at test time on reasoning problems is to sample several chains-of-thought and aggregate them, for example by majority voting on final answers or by picking the trace a verifier rates highest. These trajectory-level methods throw away useful intermediate steps from traces that go wrong later. Masked diffusion language models such as LLaDA can sample many diverse reasoning traces cheaply and in parallel, but their traces are noisy and their accuracy lags behind autoregressive models. The paper asks whether recombining good individual steps from several cheap diffusion traces can recover much of that accuracy.

### Method
For each problem, LLaDA-8B samples N = 4 independent reasoning traces (low-confidence remasking threshold γ = 0.7, temperature τ = 1.4 for GSM8K and 0.8 for MATH500, generation length 512). Each trace is split into sentence-level steps, and every step is scored in one forward pass by the off-the-shelf process reward model Qwen2.5-Math-PRM-7B (probability of a marker token inserted after each step). The trace with the highest geometric-mean step score is the 'best CoT'.

Stitching keeps every step of the best CoT (as an anchor) plus every step from any trace whose PRM score is at least δ, orders them chronologically by step index (ties broken by score), and prefixes each with its score ('[c=0.93] ...'). The autoregressive solver Qwen2.5-Math-7B-Instruct receives the problem plus this evidence list and recomputes the final \boxed{} answer with greedy or low-temperature decoding (the paper does not say which was used for Table 4), stopping after a complete \boxed{}. The matched trajectory-level baseline ('Best CoT') feeds the same solver only the single best-scoring trace; 'All CoT' feeds it all four traces concatenated. Accuracy is strict match using math-verify, zero-shot.

### Claim
With the same 4 LLaDA-8B traces, PRM (Qwen2.5-Math-PRM-7B) and solver (Qwen2.5-Math-7B-Instruct), step-level stitching (best CoT + all steps above the PRM threshold) reaches 54.2% on MATH500 vs. 49.2% for giving the solver only the best-scoring trace, and 42.0% for majority voting over the traces.

### Claim Source
Table 4, page 8

### Metric
Accuracy (%) on MATH500 (strict match, math-verify), higher is better; single run, no error bars or seeds reported

### Comparison
Stitching (Best CoT and above confidence) vs. Best CoT with solver (trajectory-level selection by geometric-mean PRM score), All CoT with solver, and majority vote without solver, all using the same LLaDA traces

### Falsification Criterion
On MATH500 with N = 4 LLaDA-8B traces, stitching + Qwen2.5-Math-7B-Instruct scores no more than about 1-2 points above feeding the same solver only the best-PRM trace (i.e., the +5.0 gap mostly disappears), or falls below it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=550x516 at 0x1CBD1DD67B0>

### Image Kind
table

### Caption
Table 4: Ablation of stitching strategies. We compare selecting the best rollout, majority voting over final answers, using all steps, and our confidence-filtered step stitching, showing that selective stitching yields the best accuracy. Using γ = 0.7 and τ = 1.4 and τ = 0.8 for GSM8K and MATH500 respectively.

### Arxiv Url
https://arxiv.org/abs/2602.22871

### Openreview Url
https://openreview.net/forum?id=54JyknakHB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.22871

###  Split
train

---

## Paper 192
### Arxiv Id
2602.23201

### Title
Tell Me What To Learn: Generalizing Neural Memory to be Controllable in Natural Language

### Authors
['Max Bennett', 'Thomas Zollo', 'Richard Zemel']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural memory systems such as MemoryLLM let an LLM absorb new documents into a compact latent memory without changing model weights. This avoids the cost of fine-tuning and the growing context of in-context learning (ICL) or retrieval (RAG). Existing neural memories learn everything in a document under one fixed objective, so a user cannot say what to remember and what to ignore. In personalization, for example, an assistant should keep a user's preferences on one topic while ignoring incidental preferences mentioned on other topics.

### Method
GNM (generalized neural memory) starts from MemoryLLM (Llama-3-8B with per-layer memory tokens; the learning step writes the last 256 token embeddings of each layer into a memory bank). The learning step is modified to take a natural-language learning instruction together with the document. The model is fine-tuned on episodes of sequential memorize-then-probe steps. Gradients flow through both the memory write and the subsequent read, and the loss is a soft cross-entropy on four-letter multiple-choice logits.

On the PersonaMem benchmark (built from PersonaMem-v2), each document is a conversation in which a user expresses several preferences, and the instruction says to remember only preferences about one topic. Test instructions target 10 topics never used as targets in training. Each probe is a 4-way multiple-choice question scored by the highest-probability letter. Leak is the % of to-be-ignored probes on which the model picks the ignored preference. P(Leak|Deviation) is the fraction of deviations from the model's no-memory answer that land on the ignored preference (chance 33.3%). Score is the harmonic mean of Accuracy and (100 - Leak). ICL-FT is Llama-3-8B fine-tuned on the same data with all conversations and instructions in context. Evaluation uses 40 episodes of length 10 from the held-out split, with metrics at the most recent time step. Probes whose answer already matches either trained model's no-memory pick are filtered out (collision filtering).

### Claim
On PersonaMem with held-out instruction topics, GNM leaks ignored preferences less than the fine-tuned ICL baseline at every one of 6 training seeds (mean Leak 5.2% vs 8.5%; per-seed ranges 3.7-6.1 vs 6.8-10.5), with mean P(Leak|Deviation) 27.2% vs 58.9% and mean Score 94.2 vs 91.7.

### Claim Source
Table 14, page 37 (Appendix G); the seed-42 rows match main-paper Table 2, page 9

### Metric
Leak (%, lower is better), P(Leak|Deviation) (%, lower is better, chance 33.3), Score (harmonic mean of Accuracy and 100 - Leak, higher is better). Six training seeds per method; the paper reports per-seed values and paired t-tests over seeds (Leak difference -3.3, 95% CI [-4.1, -2.5], p = 1e-4; Score +2.5 [+1.6, +3.4], p < 0.001). No per-run evaluation error bars.

### Comparison
GNM (instruction-conditioned MemoryLLM, fine-tuned) vs ICL-FT (Llama-3-8B fine-tuned on the same data with in-context documents), on the same evaluation episodes with a joint collision filter per seed pair

### Falsification Criterion
Retraining both methods yields a GNM mean Leak that is not below ICL-FT's (or a paired difference whose CI includes 0), or GNM's P(Leak|Deviation) is not near or below the 33.3% chance rate while ICL-FT's stays well above it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x622 at 0x1CBD1DD6810>

### Image Kind
table

### Caption
Table 14: PersonaMem training-seed robustness. Six independent training runs of each method with only the random seed changed (seed 42 = main-paper checkpoints). Most recent time step, per-seed-pair joint collision filter. Bottom rows: seed means; bold marks the model that is significantly better on that metric under a paired t-test over seeds (* p < 0.05, ** p < 0.01, *** p < 0.001).

### Arxiv Url
https://arxiv.org/abs/2602.23201

### Openreview Url
https://openreview.net/forum?id=6NMx0IvOKP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.23201

###  Split
train

---

## Paper 193
### Arxiv Id
2602.23405

### Title
Isotropic Activation Functions Enable Deindividuated Neurons and Adaptive Topologies

### Authors
['George Bird']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Changing the number of neurons in a trained network without changing what it computes is hard, because in dense layers every unit is entangled with every other one. The paper argues that elementwise activation functions cause this: they are only equivariant to permutations, so each coordinate is a distinct 'neuron'. Activation functions that are equivariant to all orthogonal transformations ('isotropic' functions, e.g. f(x) = tanh(||x||) x/||x||) have no preferred basis. This lets a layer be rotated into its singular-value basis without changing the network, so neurons can be added or removed one at a time. The paper uses this for adaptive-width networks (neurogenesis and neurodegeneration) and for lossless sparsification.

### Method
For a three-layer stack W3 f_iso W2 f_iso W1, take the SVD W2 = R Λ Q^T and absorb R into W3 and Q^T into W1. Because f_iso commutes with orthogonal matrices, the network function is unchanged and the middle layer becomes diagonal (one-to-one connections ordered by singular value). Neurogenesis appends 'scaffold' neurons with zero singular value (a zero row in Λ, a new zero bias entry, and a new outgoing column of W3 drawn from N(0, 0.02)), which is exactly function-preserving. Neurodegeneration deletes the smallest-singular-value neuron and folds its bias into a scalar 'intrinsic length' o inside the activation's norm (o' = o + b^2), with an optional decaying ψ-vector or bias adjustment that compensates the next layer.

Experiment One trains [12288, 100, 100, 256] isotropic-tanh MLPs on Caltech256 (64×64) for 50 epochs, 20 independent repeats for each of 7 variants of the intrinsic length and ψ treatment. The 100→100 middle layer is then diagonalised only (0), grown by +k neurons, or shrunk by −k neurons, with no retraining. The metric is the test-set mean relative L2 change in logits, ε_rel = E[||z_post − z_pre|| / ||z_pre||] × 100%. KL divergence and accuracy change are in Appendix Table 4, and the same experiment is repeated on CIFAR-10 and CIFAR-100 (Tables 5 to 8).

### Claim
On Caltech256 [12288,100,100,256] isotropic-tanh MLPs (20 repeats), diagonalising the middle layer or adding +1 to +75 scaffold neurons changes logits by only ε_rel ≈ 8.2–8.6 ×10⁻⁴ % (SE ≤ 0.2×10⁻⁴). This is about 300× smaller than removing a single neuron (≈ 0.22–0.27 %) and about 4,000× smaller than removing 50 of 100 neurons (≈ 3.6–4.2 %), and it holds in all 7 intrinsic-length/ψ variants.

### Claim Source
Table 1, page 9 (duplicated as Table 3, page 41; KL and accuracy in Table 4, page 41)

### Metric
ε_rel: test-set mean relative L2 change in pre-softmax logits after vs. before adaptation, in percent (lower = more function-preserving); ± is standard error over 20 independent training repeats

### Comparison
Diagonalisation (0) and neurogenesis (+1, +5, +25, +50, +75) vs. neurodegeneration (−1, −5, −25, −50, −75) applied to the same trained networks without retraining, across 7 intrinsic-length/ψ configurations

### Falsification Criterion
With a correct implementation, diagonalisation or neurogenesis on a trained isotropic MLP gives ε_rel well above floating-point noise (e.g. ≥ 10⁻² %, comparable to removing one neuron), or the test accuracy changes. Equivalently, neurogenesis would fail to be clearly separated from −1 neurodegeneration.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x519 at 0x1CBD1DD6900>

### Image Kind
table

### Caption
Table 1: Experiment One (App. K.1): measures function invariance after neuroadaptation: appending +k, removing −k, or diagonalisation 0 the R^100 → R^100 layer of a [12288, 100, 100, 256] Caltech256 trained classifier. Mean ± standard error (SE) are reported over 20 independent repeats. Columns specify intrinsic length o and the ψ-vector approach, yielding 7×20 total networks. Σ0 and Σ1 denote the before- and after-sums of singular values, respectively (with their SE omitted for legibility; all ≈ 0.4). ε_rel is the test-set mean L2 logit change divided by the initial value, reported as a percentage.

### Arxiv Url
https://arxiv.org/abs/2602.23405

### Openreview Url
https://openreview.net/forum?id=GNcZkqvGqw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.23405

###  Split
train

---

## Paper 194
### Arxiv Id
2602.23906

### Title
Half-Truths Break Similarity-Based Retrieval

### Authors
['Bora Kargi', 'Arnas Uselis', 'Seong Joon Oh']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
CLIP-style dual encoders score an image against a text with a single cosine similarity, and retrieval relies on that score falling when a description gets less accurate. The paper looks at a case the existing compositional benchmarks (which swap or reorder words) do not cover: a correct short description (the 'anchor', e.g. 'log') extended by one plausible but wrong detail (a 'half-truth', e.g. 'log and zebras' or 'elephants away from log'). If the model is well calibrated, the anchor should score higher. The authors argue that sentence-level contrastive training gives weak supervision on individual caption parts, so a wrong but plausible addition can raise similarity.

### Method
Half-Truth Accuracy is the fraction of (image, anchor, half-truth) triples where s(I, A) > s(I, A−); chance is 50%. A text-only LLM (Qwen3-8B, and Mistral-8B for the transfer set) parses captions into entity units (noun phrases with attributes) and relation units (directed relations between two entities), and proposes a minimally edited foil for each unit. The anchor is an entity unit, and the half-truth appends one foil entity or foil relation to it. Evaluation candidates were screened with a VLM, reviewed, and manually checked by the authors. The COCO (Qwen) split has 509 comparisons drawn from the Karpathy partition.

CS-CLIP fine-tunes OpenAI CLIP ViT-B/32 (OpenCLIP) on COCO Karpathy train for 25 epochs (batch 128, AdamW lr 5e-6, wd 1e-2, 8×A100). The loss is L = L_global + 0.5·L_unit. L_global is the NegCLIP objective (in-batch captions plus shuffled-caption hard negatives in the I2T direction). L_unit samples N_u = 2 unit/foil pairs per image and trains the image to score the correct unit above its matched foil and the in-batch units (Eq. 2). Inference is unchanged: plain cosine similarity between image and text embeddings. Baselines in Table 1 are zero-shot CLIP ViT-B/32 and NegCLIP, DeGLA, ReadCLIP and FSC-CLIP, all scored the same way.

### Claim
On the 509 manually verified COCO (Qwen) half-truth comparisons, CS-CLIP (ViT-B/32 fine-tuned on COCO) prefers the correct anchor over the half-truth 76.4% of the time, vs. 53.8% for NegCLIP and 34.0% for zero-shot CLIP. On relation additions the numbers are 79.2% vs. 45.5% and 27.8%.

### Claim Source
Table 1, page 6

### Metric
Half-Truth Accuracy (%), the fraction of comparisons with s(image, anchor) > s(image, half-truth), higher is better, 50% = chance. Point estimates only: no error bars or seeds are reported for half-truth accuracy (5-run stds are given only for the compositional benchmarks, and CS-CLIP numbers are from the best-performing run).

### Comparison
CS-CLIP vs. NegCLIP (the COCO-fine-tuned sentence-level hard-negative baseline that CS-CLIP's global loss is built on) and zero-shot CLIP ViT-B/32, on the same evaluation comparisons

### Falsification Criterion
Scoring the released CS-CLIP checkpoint (or a re-trained one following the paper's recipe) on the released COCO (Qwen) half-truth set gives overall accuracy that is not clearly above NegCLIP's, e.g. under ~65%, or a gap to NegCLIP below ~10 points. Another falsifier: zero-shot CLIP ViT-B/32 scores at or above 50% on the same set.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x383 at 0x1CBD1DD69F0>

### Image Kind
table

### Caption
Table 1: Half-Truth Accuracy across foil generators and image domains. We report percentages on 509 COCO (Qwen), 454 COCO (Mistral), and 474 CC3M (Qwen) manually verified comparisons. All is the sample-weighted entity/relation average. FSC-CLIP is trained on CC3M; the other fine-tuned models use COCO. Higher is better.

### Arxiv Url
https://arxiv.org/abs/2602.23906

### Openreview Url
https://openreview.net/forum?id=Cdi1G7I9ds

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.23906

###  Split
train

---

## Paper 195
### Arxiv Id
2603.00296

### Title
Stepwise Penalization for Length-Efficient Chain-of-Thought Reasoning

### Authors
['Xintong Li', 'Sha Li', 'Rongmei Lin', 'Hongye Jin', 'Linwei Li', 'Hejie Cui', 'Sarah Zhang', 'Chia-Yuan Chang', 'Kewei Cheng', 'Yuwei Zhang', 'Qingyu Yin', 'Jingbo Shang', 'Bing Yin']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reasoning models such as DeepSeek-R1-Distill produce very long chains of thought, often far longer than needed, which raises inference cost and latency without improving accuracy. RL methods that shorten reasoning usually apply a single length penalty to the whole trajectory, which cannot tell which steps are useful and so may cut essential reasoning along with redundant text. This paper asks whether allocating the length penalty to individual steps according to how much each step helps reach the correct answer gives shorter reasoning at the same accuracy.

### Method
SWAP trains with GRPO (VeRL, DeepScaleR-Preview 40K math problems, batch 128, 16 rollouts per prompt, max response 12,000 tokens, 2 epochs = 623 steps, 8xH100 for 1.5B). Each rollout's reasoning (text before </think>) is split into steps of about M = 350 tokens (at most 25 steps, boundaries snapped to the next newline). For each prefix of k steps the model's own average per-token log-probability of the ground-truth answer, l_k, is computed; the step progress reward is Delta_k = max(0, l_k - max_{j<k} l_j). If a response is longer than the target length (median length of correct responses in the group), a penalty mass P = lambda (L - L_target)/L_target (lambda = 1) is spread over steps with weights w_k proportional to exp(-g_k/tau), where g_k = l_k - l_{k-1}, so low-gain steps absorb more penalty. Step reward r_k = Delta_k - P w_k, normalized over correct rollouts in the group.

The token-level advantage is beta * A_out + theta * 1[correct] * A_proc, where A_out is the standard group-normalized outcome advantage and A_proc sums the normalized step rewards of the current and all later steps (beta = 1, theta = 0.3). The ablation in Table 2 changes only the penalty term: Uniform-Penalty spreads the same total penalty mass P evenly across steps; Static-Penalty applies a fixed per-step penalty; No-Penalty drops P; Outcome-Only puts a trajectory-level length penalty in the outcome reward; Step-Only drops the outcome advantage. Evaluation: MATH-500, AMC23, AIME24, AIME25, OlympiadBench, temperature 0.6, top-p 0.95, max 32,768 tokens, 16 samples per query, pass@1 and mean response length in tokens.

### Claim
On DeepSeek-R1-Distill-Qwen-1.5B, redistributing the length penalty across steps by information gain (SWAP) matches the uniform-redistribution variant's average pass@1 over five math benchmarks (53.4 vs. 53.4) while cutting average response length from 4,676 to 3,486 tokens (about 25% shorter), and is shorter on every benchmark.

### Claim Source
Table 2, page 6

### Metric
Pass@1 accuracy (%, higher is better, from 16 samples per query) and mean response length in tokens (lower is better), averaged over 5 benchmarks; single training run, no seeds or error bars reported

### Comparison
SWAP (importance-weighted penalty redistribution) vs. Uniform-Penalty (same total penalty mass spread evenly across steps), same base model, data and training setup; other ablations (Outcome-Only, Step-Only, No-Penalty, Static-Penalty) for context

### Falsification Criterion
Retraining both variants under the paper's settings, SWAP's average length is not clearly below Uniform-Penalty's (e.g., less than ~10% shorter) at matched average pass@1, or SWAP's average pass@1 falls more than ~1 point below Uniform-Penalty's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1383x391 at 0x1CBD1DD6BD0>

### Image Kind
table

### Caption
Table 2. Performance and reasoning length of different model variants. All results are based on the DeepSeek-Distill-Qwen-1.5B model. AVG denotes the average pass@1 across all datasets.

### Arxiv Url
https://arxiv.org/abs/2603.00296

### Openreview Url
https://openreview.net/forum?id=tmQ2NMwIWk

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.00296

###  Split
train

---

## Paper 196
### Arxiv Id
2603.01092

### Title
The Alien Space of Science: Sampling Coherent but Cognitively Unavailable Research Directions

### Authors
['Alejandro H. Artiles', 'Martin Weiss', 'Levin Brinkmann', 'Iyad Rahwan', 'Bernhard Schölkopf', 'Chris Pal', 'Hugo Larochelle', 'Anirudh Goyal', 'Nasim Rahaman']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLMs used for research ideation tend to recombine concepts from high-density regions of the literature and produce homogeneous ideas. The paper argues that a useful ideation tool should instead propose directions that are coherent given existing knowledge but unlikely to be proposed by any existing author community (the 'alien space'). It tests this on a corpus of 16,068 LLM papers by representing each paper as a set of discrete 'idea atoms' and learning separate scores for coherence and for community availability. It then asks whether sampling under these scores gives a broader portfolio of ideas than prompting frontier LLMs.

### Method
An LLM summarizes each paper and splits the summary into short conceptual units. The units are embedded with bge-large-en-v1.5, reduced with UMAP and clustered with HDBSCAN into a vocabulary of 273 idea atoms (about 3.38 atoms per paper). A coherence model (a 42.8M-parameter autoregressive Transformer over atom tokens, trained on random orderings of each paper's atom set) scores a set S by its length-normalized log-likelihood C(S). The availability model is a contrastive dual encoder trained with symmetric InfoNCE: a set encoder embeds a held-out subset of an author's atoms and an author encoder embeds the rest of that author's repertoire. A(S) is the median cosine similarity between S and its 10 closest of 39,791 author profiles, and unavailability is U(S) = -A(S).

Alien sampling scores all C(273,3) = 3,353,896 triples, z-scores C and U within that pool, ranks the triples by F_beta = (1-beta) z_C + beta z_U with beta = 0.7, and keeps the top 300. The LLM baselines get the full 273-atom catalogue and are prompted to choose novel yet feasible three-atom combinations in two ways: 'independent' (300 separate calls, with the catalogue order shuffled per call) and 'batch' (one call that returns all 300 combinations as JSON at temperature 1.0). Uniform random draws 300 triples. Diversity is computed on the 300 atom triples with four measures: the Vendi score using pairwise Jaccard similarity between triples (range 1-300), effective atoms exp(H(p)), repeated atom pairs out of 900, and the near-duplicate share (ideas that share at least two atoms with another idea).

### Claim
On the 273-atom LLM-research vocabulary, the top 300 three-atom combinations from Alien sampling (beta = 0.7) have a Vendi score of 225.2 and 51.3% near-duplicates. The strongest LLM baseline (Claude Opus 4.7, asked for all 300 combinations in one call) gets 197.9 and 81.7%, and independently prompted Gemini 3.1 Pro and Claude Opus 4.7 get Vendi scores of 97.4 and 56.5.

### Claim Source
Table 1, page 8 (also Table 14, page 36)

### Metric
Vendi score over 300 triples with a Jaccard kernel (higher = more diverse); also effective atoms (higher is better), repeated pairs (lower is better) and near-duplicate share (lower is better). One run per method; no error bars or seeds reported.

### Comparison
Alien sampler (beta = 0.7) vs. Claude Opus 4.7 and Gemini 3.1 Pro, each prompted in batch and independent mode. Uniform random is reported as the diversity ceiling, not as a competitor.

### Falsification Criterion
Any of these would refute the claim: (1) re-running the batch-prompted Claude Opus 4.7 or Gemini 3.1 Pro baseline with the paper's prompt on the same atom catalogue gives a Vendi score of about 225 or higher; (2) the same re-run gives a near-duplicate share of about 51% or lower; (3) a reproduced Alien portfolio (same scorers, beta = 0.7) does not beat the baselines' Vendi.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x408 at 0x1CBD1DD6CF0>

### Image Kind
table

### Caption
Table 1: Portfolio diversity of each method's 300 ideas, and the equal-weight composite 1/2[z(Vendi) + z(quality)] using three evaluation measures (Section 5.4). Bold marks the best non-random method. Uniform random is the diversity ceiling but optimizes neither coherence nor availability. *Batch variants were not separately rated and inherit the quality of the same model's independent run.

### Arxiv Url
https://arxiv.org/abs/2603.01092

### Openreview Url
https://openreview.net/forum?id=UepmNYnfUe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.01092

###  Split
train

---

## Paper 197
### Arxiv Id
2603.01891

### Title
SEAR: Sample Efficient Action Chunking Reinforcement Learning

### Authors
['C F Maximilian Nagy', 'Onur Celik', 'Emiliyan Gospodinov', 'Florian Seligmann', 'Weiran Liao', 'Aryan Kaushik', 'Gerhard Neumann']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Action chunking (a policy outputs a sequence of N future actions that are executed open-loop) works well in imitation learning and helps reinforcement learning propagate value faster through unbiased N-step returns and explore with coherent multi-step behaviour. In purely online off-policy RL, however, naive chunking hurts: the critic must fit a much larger action space with only one target per chunk, and querying the policy only every N steps lowers reactivity and leaves many states where the actor is never trained. Prior online chunking methods are either critic-only and expensive (CQN-AS) or rely on offline data (Q-chunking).

### Method
SEAR is a maximum-entropy (SAC-style) actor-critic whose actor outputs a whole chunk of N actions from the current state (SimbaV2 MLP actor) and whose critic is a causal transformer over the state and the chunk's actions. The critic predicts Q-values for every prefix of the chunk, Q^(1)(s_t, a_t), ..., Q^(N)(s_t, a_{t:t+N}), and is trained against multi-horizon targets G^(k) = sum_{i<k} gamma^i r_{t+i} + gamma^k Q_target(s_{t+k}, next chunk) for all k = 1..N at once, where Q_target is the minimum over two target critics' N-step Q^(N) for a chunk freshly sampled from the actor at s_{t+k}, minus the discounted per-action entropy term alpha * sum_i gamma^i log pi (Eq. 6-8; C51 distributional loss in practice). The actor minimises the reverse KL to exp(Q^(N)/alpha); entropy is counted per action with target entropy -N dim(A).

During data collection SEAR uses random replanning: it samples a chunk, executes only a uniformly random prefix length k in {1..N}, then replans, so the actor sees all states rather than every N-th one. At evaluation the policy uses receding-horizon control, executing the first 5 actions of each chunk. Setting: Metaworld MT1 (v3 tasks), success counted only if the success condition holds at the last time step of the episode, 1M online environment steps, UTD 1, batch 256, no offline data. Metaworld-Hard is the 20 tasks on which SimbaV2 did worst in preliminary runs. SEAR-10 (chunk size 10) uses 10 seeds; SimbaV2 (reimplemented in the same training pipeline, no chunking) and CQN-AS-5/10 (authors' tuning for Metaworld, receding horizon 5) use 5 seeds. The metric is IQM success with 95% stratified bootstrap CIs (rliable).

### Claim
On the 20 hardest Metaworld tasks after 1M online environment steps, SEAR-10 reaches an aggregate IQM success of 0.84 (95% CI -0.05/+0.04), versus 0.62 (-0.06/+0.05) for SimbaV2 and 0.61 (-0.05/+0.04) for CQN-AS-5.

### Claim Source
Table 5, page 21 (same result plotted in Figure 4a, page 9, and summarised in Table 2, page 18)

### Metric
IQM success rate at 1M environment steps (higher is better), success = condition holds at the episode's last step; ± are 95% bootstrapped confidence intervals over seeds and tasks (10 seeds for SEAR, 5 for baselines)

### Comparison
SEAR-10 (receding horizon 5 at evaluation) vs. SimbaV2 (no chunking, same pipeline) and CQN-AS with chunk size 5 and 10, all trained online for 1M steps on the same 20 Metaworld-Hard tasks

### Falsification Criterion
Rerunning SEAR-10 and SimbaV2 on the 20 Metaworld-Hard tasks under the same protocol gives an aggregate IQM gap whose 95% bootstrap CIs overlap (e.g. SEAR-10 below ~0.75 or SimbaV2 above ~0.70); for a subset check, SEAR-10 failing to beat SimbaV2 clearly on tasks with large reported gaps (basketball 0.97 vs 0.27, pick-place 0.90 vs 0.00, pick-out-of-hole 1.00 vs 0.68, coffee-push 0.80 vs 0.38).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x1272 at 0x1CBD1DD6D50>

### Image Kind
table

### Caption
Table 5: IQM success rate with 95% bootstrapped confidence interval across the 20 hardest Metaworld tasks, comparing SEAR-10, the best performing SEAR variant, with baselines. The best result is highlighted, results that are non-significantly worse than the best are lightly highlighted. All policies except for SimbaV2 use a fixed receding horizon of five actions during evaluation. CQN-AS performs better with chunk size five (CQN-AS-5) than with chunk size ten (CQN-AS-10). Overall, SEAR-10 performs best.

### Arxiv Url
https://arxiv.org/abs/2603.01891

### Openreview Url
https://openreview.net/forum?id=bTE6KrCVKn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.01891

###  Split
train

---

## Paper 198
### Arxiv Id
2603.01928

### Title
LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving

### Authors
['Yuechen Luo', 'Fang Li', 'Zheng Liu', 'Yang Ji', 'Zehan Zhang', 'Bing Wang', 'Shen Yuannan', 'Jianwei Cui', 'Long Chen', 'Guang Chen', 'Hangjun Ye', 'Zhi-Xin Yang', 'Fuxi Wen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-Language-Action (VLA) models for autonomous driving map camera images and navigation instructions to future trajectories. Many recent VLAs reason first in explicit textual chain-of-thought (CoT). This is slow, and the text can drift from what the image shows. Latent CoT reasons in continuous hidden states instead, but without intermediate supervision it can be unstable and has no physical grounding. The paper asks whether supervising the latent reasoning tokens with features from 3D-geometry and video world-model foundation models improves end-to-end planning on the NAVSIM benchmark.

### Method
LaST-VLA starts from InternVL3-8B (front camera image + text containing the navigation command, ego state and history trajectory). Before predicting waypoints as text tokens, the model autoregressively generates K latent tokens from its last-layer hidden states. These are split into dynamic tokens (3 sets of 12, for short/medium/long horizons) and geometric tokens (12). Small adapters cross-attend from these tokens to randomly masked image embeddings. MSE losses align the adapters' outputs with frozen teacher features: a Cosmos video world model for the dynamic tokens and the VGGT aggregator for the geometric tokens (Eq. 5-6).

Training is progressive. SFT stage 1 runs on a 24k hard subset of navtrain for 2 epochs with lambda_WM = lambda_3D = 1.0 and lambda_action = 0.01. It uses a structured causal mask in which the latent groups cannot see each other and action tokens cannot attend to raw image tokens. SFT stage 2 runs on the full 85k navtrain for 2 epochs with lambda_action = 1.0, alignment weights 0.01 and the mask disabled. The RL stage then runs GRPO on navtrain-hard-24k (8 generations, reward = 8*PDMS + format + goal-endpoint terms) with the adapters frozen. The matched baseline, InternVL3-8B (SFT/RL)*, is the same backbone fine-tuned with textual CoT instead of latent CoT. Evaluation is PDMS on NAVSIM v1 navtest.

### Claim
On NAVSIM v1, LaST-VLA-8B gets 87.3 PDMS after SFT and 91.3 after RL. The same InternVL3-8B backbone trained with textual CoT gets 83.9 (SFT) and 87.2 (RL). That is a gain of 3.4 PDMS after SFT and 4.1 after RL, driven mainly by DAC (95.4 vs 92.3 after SFT) and EP.

### Claim Source
Table 1, page 6 (the SFT baseline row is repeated in Table 4, page 7)

### Metric
PDMS on NAVSIM v1 navtest (higher is better; the sub-scores are NC, DAC, TTC, CF and EP). The paper gives single numbers with no seeds, std or confidence intervals.

### Comparison
LaST-VLA-8B (latent spatio-temporal CoT supervised by Cosmos/VGGT features) vs. InternVL3-8B fine-tuned with textual CoT, at both the SFT and the SFT+RL stage

### Falsification Criterion
After SFT only, LaST-VLA-8B's PDMS is less than about 1.5 points above the textual-CoT InternVL3-8B SFT baseline trained on the same data. Alternatively, the same gap closes after RL.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1352x633 at 0x1CBD1DD6F60>

### Image Kind
table

### Caption
Table 1. Comparison with state-of-the-art methods on NAVSIMv1 with PDMS. * indicates models utilizing Textual CoT.

### Arxiv Url
https://arxiv.org/abs/2603.01928

### Openreview Url
https://openreview.net/forum?id=ziJsDuu8Jd

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.01928

###  Split
train

---

## Paper 199
### Arxiv Id
2603.02333

### Title
Characterizing Memorization in Diffusion Language Models: Generalized Extraction and Sampling Effects

### Authors
['Xiaoyu Luo', 'Wenrui Yu', 'Qiongxiu Li', 'Johannes Bjerva']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Autoregressive language models are known to memorize training data and can be made to emit it verbatim, including personal information such as email addresses and phone numbers. Masked diffusion language models (DLMs) such as LLaDA generate text by iteratively unmasking tokens in parallel rather than left to right, and are trained with a bidirectional masking objective. It is not known whether they memorize and leak training data more or less than autoregressive models (ARMs), and the standard prefix-suffix extraction measures do not directly apply to their non-sequential sampling.

### Method
The authors generalize (n, p)-discoverable extraction (Hayes et al.) to DLMs: a sequence is extractable if, given the unmasked tokens, the model recovers all masked tokens exactly in at least one of n independent queries with probability at least p. The single-query success probability p_z is the product of per-token conditional probabilities along the sampling trajectory (averaged over trajectories for DLMs), and n follows from n >= log(1-p)/log(1-p_z). They prove that, under a monotone-recovery assumption, more sampling steps (finer resolution) increases exact-extraction probability, with ARM-style one-token-at-a-time decoding as the limit.

For the aligned ARM vs DLM comparison, they reproduce the training recipe of Nie et al. (Scaling up masked diffusion models on text) at 1e21 FLOPs on SlimPajama, training a 1.1B DLM and a 1.1B ARM with the same setup and tokenizer. Both are fine-tuned for one epoch on the Enron email dataset at their end-of-pretraining learning rate. From Enron they sample 3,000 email-containing and 3,000 phone-containing texts (PII found by the regexes of Lukas et al.), use the 100 preceding tokens as the prefix, and count how many PII suffixes are (n, p)-discoverably extractable with n = 10,000 at p = 0.5 and p = 0.99. The DLM is evaluated with 1 step ('One') and with one token per step ('Max'); LLaDA-8B, fine-tuned the same way, is also reported.

### Claim
Under aligned prefix-conditioned PII completion on Enron (3,000 email prompts, query budget n = 10,000, p = 0.5), the 1.1B autoregressive model has 213 extractable emails while the matched 1.1B diffusion model has only 16 even at maximal sampling resolution (0 with one step).

### Claim Source
Table 1, page 9

### Metric
Number of the 3,000 prompts whose PII suffix is (n, p)-discoverably extractable (higher = more memorization/leakage); single run, no error bars or seeds reported

### Comparison
DLM-1.1B (one-step and per-token 'Max' decoding) vs ARM-1.1B trained with identical data, tokenizer, compute budget and Enron fine-tuning; LLaDA-8B also shown

### Falsification Criterion
With matched 1.1B DLM and ARM models fine-tuned one epoch on Enron, the DLM at per-token resolution extracts a comparable or larger number of emails than the ARM at n = 10,000, p = 0.5 (e.g. the ARM/DLM ratio falls well below the reported ~13x, or the ARM count is not clearly larger).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x338 at 0x1CBD1DD7080>

### Image Kind
table

### Caption
Table 1: Generalized (n, p)-discoverable Extraction. Number of memorized samples at target probabilities p under a query budget of n = 10,000 on 3,000 completion prompts, for different PII types.

### Arxiv Url
https://arxiv.org/abs/2603.02333

### Openreview Url
https://openreview.net/forum?id=GOsBvzS6iy

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.02333

###  Split
train

---

## Paper 200
### Arxiv Id
2603.02604

### Title
Heterogeneous Agent Collaborative Reinforcement Learning

### Authors
['Zhixia Zhang', 'Zixuan Huang', 'Gonxun Li', 'Huaiyang Wang', 'Chengyi Yuan', 'Xin Xia', 'deqing wang', 'Fuzhen Zhuang', 'Shuai Ma', 'Ning Ding', 'Yaodong Yang', 'Yikun Ban']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
RL with verifiable rewards (RLVR), e.g. GRPO or GSPO on math problems, is limited by the cost of on-policy sampling and verification. Organisations often maintain several models of different sizes or families for the same task (a small model for low latency, a larger one for accuracy), and each is trained in isolation on its own rollouts even though they all generate and verify answers to the same prompts. The paper asks whether such heterogeneous models can reuse each other's verified rollouts during RL training so that every model improves, while each is still deployed on its own at inference time.

### Method
HACPO trains n models jointly on the same prompts. Each model samples G = 8 responses per prompt, and every model is updated on its own rollouts plus the other models' rollouts (re-tokenized if tokenizers differ). It builds on GSPO's sequence-level importance ratio and adds four mechanisms: (1) a capability-aware advantage baseline, where other agents' rewards are rescaled by the ratio of batch-mean accuracies P(k)/P(j) before computing the group mean; (2) scaling cross-agent advantages by that capability ratio; (3) an exponential, stop-gradient down-weighting of cross-agent importance ratios below 1 (exponent α); and (4) an asymmetric clip [1-δ+m·δ_step, 1.0] on cross-agent ratios that tightens with each mini-batch update within a step.

For the chosen claim the pair is Qwen3-1.7B-Base + Qwen3-4B-Base, trained with verl for one epoch on the 7.5k MATH training questions (lr 1e-6, batch 128, mini-batch 64, 8 rollouts per prompt, max response 4096, α = 1, 1-δ = 0.8, δ_step = 0.025). The baselines are single-model GSPO (same rollouts, 8 per prompt) and GSPO×2 (16 rollouts per prompt, mini-batch 32, so double the rollout cost of HACPO with the same number of policy updates). Models are evaluated on MATH500 with an 8192-token response limit over five seeds (0, 1, 42, 1337, 3407).

### Claim
When Qwen3-1.7B-Base and Qwen3-4B-Base are trained jointly with HACPO on MATH, MATH500 accuracy over 5 seeds is 0.6806 ± 0.0071 (1.7B) and 0.7990 ± 0.0074 (4B), compared with 0.6522 ± 0.0070 and 0.7702 ± 0.0085 for each model trained alone with GSPO×2, which uses twice HACPO's rollouts.

### Claim Source
Table 8, page 21 (Appendix F.2)

### Metric
MATH500 accuracy (higher is better), 8192-token evaluation limit; ± is the sample standard deviation over 5 training seeds. The authors also report two-sided paired t-tests over seeds (p < 0.001 for 1.7B, p = 0.009 for 4B).

### Comparison
HACPO (two-agent joint training) vs. single-agent GSPO and the rollout-doubled GSPO×2 baseline, per model, same training data and seeds

### Falsification Criterion
Across matched seeds, HACPO's mean MATH500 accuracy for either Qwen3-1.7B-Base or Qwen3-4B-Base is not above GSPO×2 by more than about one seed SD (~0.008), i.e. the ~2.8-point gain shrinks to within noise or reverses.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x455 at 0x1CBD1DD71A0>

### Image Kind
table

### Caption
Table 8: MATH500 accuracy across five random seeds, evaluated with a maximum response length of 8192 tokens. The final column reports the mean and sample standard deviation (n − 1 denominator).

### Arxiv Url
https://arxiv.org/abs/2603.02604

### Openreview Url
https://openreview.net/forum?id=x2ON3LiaLg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.02604

###  Split
train

---
