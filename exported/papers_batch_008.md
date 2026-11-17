# NeurIPS 2026 Papers — Batch 8

## Paper 71
### Arxiv Id
2510.26020

### Title
PORTool: Importance-Aware Policy Optimization with Rewarded Tree for Multi-Tool-Integrated Reasoning

### Authors
['Feijie Wu', 'Weiwu Zhu', 'Yuxiang Zhang', 'Soumya Chatterjee', 'Jiarong Zhu', 'Fan Mo', 'Rong Luo', 'Jing Gao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM tool-use agents trained with reinforcement learning from outcome-only rewards face a credit-assignment problem: a single reward for the whole trajectory says nothing about which intermediate tool calls caused success or failure. GRPO-style methods broadcast the same advantage to every step, which can reinforce bad tool calls that happen to appear in successful rollouts and suppress necessary steps that co-occur with failures. Step-supervised alternatives need ground-truth intermediate tool calls, which fix a single canonical routine and handle dynamic, real-time tool outputs poorly.

### Method
PORTool samples the n = 8 rollouts per query as a bounded-branching tree in which trajectories share prefixes and then diverge at selected tool-call steps. A GPT-4o judge labels each finished trajectory true / false / unable_to_answer (+1 / -1 / 0). Each step gets an importance score R(s) = G over descendant trajectories k of [γ^(T_k - t) R_out(τ_k)] + R_fm(s), where R_fm ∈ [-0.25, 0.25] is a tool-call format/execution reward, γ = 0.95, and G is max when sibling steps at the fork have different rewards and average otherwise.

The token advantage for a step is the average trajectory-relative (GRPO-style z-scored outcome) advantage over trajectories passing through it plus ω2 times a fork-relative advantage (the step's R(s) z-scored among its siblings), with ω2 set by Theorem 3.2. Training is a GRPO-style clipped objective without KL, after 5 epochs of SFT, for 15 RL epochs with LoRA (rank 16), batch 512, lr 1e-6, at most 6 tool-call steps. Baselines (GRPO, GRPO+format reward, DAPO, ARPO, ARPO+format reward, AgentFlow, SimpleTIR, ToRL) use the same SFT start, data and tools. Evaluation is on 535 held-out queries from a dataset of 3,607 real assistant queries across 8 domains; accuracy is judged by GPT-4o with five-vote majority plus human adjudication of unable_to_answer cases.

### Claim
On the 535-query held-out set, PORTool reaches 51.98 ± 1.09% final-answer accuracy with Qwen-2.5-7B-Instruct versus 48.23 ± 1.06% for the best baseline (AgentFlow), and 46.60 ± 1.22% with Qwen-3-1.7B versus 42.76 ± 1.78% for the best baseline (GRPO with format reward), while also using the fewest tool-call steps (3.07 and 2.64).

### Claim Source
Table 1, page 8

### Metric
Final-answer accuracy (%), higher is better, judged by GPT-4o (5-vote majority) plus human adjudication; ± is described as an uncertainty estimate from judge variance (Appendix C.3), not standard deviation over training seeds. Reported numbers are the average of the best three checkpoints during training (Appendix C.6). Also average tool-call steps (lower is better), unanswerable rate (lower is better), and formatting reward, all without error bars.

### Comparison
PORTool vs. GRPO, GRPO_fm, DAPO, ARPO, ARPO_fm, AgentFlow, SimpleTIR and ToRL, all RL-trained from the same SFT warm start on the same data and tool environment, for two backbones

### Falsification Criterion
Training PORTool and the strongest baselines (AgentFlow, ARPO, GRPO_fm) under matched settings, PORTool's accuracy is within about 1-2 points of the best baseline for either backbone, or the gap disappears across training seeds, or PORTool does not use fewer tool-call steps.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x450 at 0x1CBD1D2EAB0>

### Image Kind
table

### Caption
Table 1 Performance comparisons among different RL training methods on the evaluation dataset

### Arxiv Url
https://arxiv.org/abs/2510.26020

### Openreview Url
https://openreview.net/forum?id=54keqZlySs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.26020

###  Split
train

---

## Paper 72
### Arxiv Id
2510.26401

### Title
Outlier-Robust Multi-Output Gaussian Processes

### Authors
['Joshua Rooijakkers', 'Leiv Rønneberg', 'Francois-Xavier Briol', 'Jeremias Knoblauch', 'Matias Altamirano']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multi-output Gaussian processes (MOGPs) model several correlated response variables jointly and have a closed-form posterior when the noise is Gaussian. That assumption makes them fragile: a single outlier in one output distorts predictions for that output and, through the cross-output correlation, for the other outputs too. Existing robust alternatives swap in Student-t or Laplace likelihoods, which break conjugacy and need variational approximations that are much slower, on top of the already cubic O(N^3 T^3) cost of MOGPs.

### Method
R-MOGP replaces the likelihood with a generalised-Bayes posterior built on a weighted Fisher divergence, extending robust conjugate GPs (RCGPs) to multiple outputs. Each observation y_{i,t} gets an inverse-multiquadric weight w_t = beta_t (1 + ((y_t - gamma_t)/c_t)^2)^(-1/2), where the centre gamma_t is the conditional mean of output t given the other outputs at the same input (borrowing strength across outputs), c_t is the (1 - eps_t) quantile of |y_{i,t} - gamma_t|, and beta_t = sigma_t/sqrt(2). The posterior stays Gaussian and closed form (same cost as an MOGP). Hyperparameters (kernel, noise) are fit with a weighted leave-one-out CV objective in which each LOO term is weighted by (w_{i,t}/beta_t)^2.

On the UCI Energy Efficiency dataset (d = 8 inputs, T = 2 outputs: heating and cooling load, standardised; 75/25 split, N = 576 train) an ICM kernel with a squared-exponential base kernel is used. 10% of heating-load training values are contaminated: Uniform (add or subtract U(6,9), half each), Asymmetric (add U(6,9)), or Student-t (add t_3(0,5)) noise. The baseline MOGP uses the same kernel, shared noise sigma_t = sigma, prior mean set to the output's mean, and an unweighted LOO-CV objective. Metrics are test RMSE and NLPD over 10 random train/test splits per scenario.

### Claim
On UCI Energy Efficiency with 10% of heating-load observations contaminated, R-MOGP reaches test RMSE 0.17 ± 0.02 (uniform outliers) and 0.16 ± 0.02 (asymmetric outliers) versus 2.27 ± 0.29 and 2.18 ± 0.18 for a standard MOGP with the same kernel, while matching the MOGP without outliers (0.12 ± 0.01 for both).

### Claim Source
Table 2, page 9

### Metric
Test RMSE (lower is better) and NLPD (lower is better) on standardised outputs; ± is the standard deviation over 10 random train/test splits

### Comparison
R-MOGP (IMQ weights, w-LOO-CV) vs. standard MOGP (Gaussian likelihood, LOO-CV), same ICM kernel and data splits; t-MOGP and L-MOGP (variational GPflow) also reported

### Falsification Criterion
Under uniform or asymmetric 10% outliers, R-MOGP's RMSE is not clearly below the MOGP's (e.g. not at least 2x lower, or within a few std of each other), or R-MOGP's RMSE in the no-outlier setting is clearly worse than the MOGP's (outside ~1 std of 0.12).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x666 at 0x1CBD1D2EB10>

### Image Kind
table

### Caption
Table 2: Average and standard deviation of RMSE and NLPD on the Energy Efficiency dataset under different outlier scenarios (10 seeds per scenario). Best results are highlighted in bold. Figure 4: Average runtime per function evaluation on the Energy Efficiency dataset across 40 runs.

### Arxiv Url
https://arxiv.org/abs/2510.26401

### Openreview Url
https://openreview.net/forum?id=4tfLhUSLnF

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.26401

###  Split
train

---

## Paper 73
### Arxiv Id
2510.27329

### Title
Reinforcement Learning for Long-Horizon Unordered Tasks: From Boolean to Coupled Reward Machines

### Authors
['Kristina Levina', 'Nikolaos Pappas', 'Athanasios Karapantelakis', 'Aneta Vulgarakis Feljan', 'Jendrik Seipp']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reward machines (RMs) are finite automata that expose a task's reward structure to an RL agent, so it can handle non-Markovian goals and learn more efficiently. When a task has N subtasks that may be done in any order (for example, collecting N boxes), a Boolean RM needs one state per subset of completed subtasks, which gives 2^N states. The agent then has to learn Q-values over the environment states times all of these RM states and explore many completion orders, so learning becomes slow or runs out of memory as N grows. The paper asks how to keep RM-based learning tractable for long-horizon tasks with many unordered subtasks.

### Method
The paper introduces numeric RMs (unordered subtasks are folded into a counter), agenda RMs (each state is labelled <depth, remaining subtasks, current objective>, so symmetric states merge), and coupled RMs (an agenda state whose objective is a set of subtasks is split into one coupled state per subtask, and the agent occupies all of them at once). QCoRM learns one low-level Q-function per subtask over S x U', where U' is the set of subtasks plus Boolean objectives, so the low-level state space grows linearly in the number of subtasks. In coupled states, all subtask Q-functions are updated in parallel. A high-level policy treats the coupled states as bandit arms and picks the subtask with the lowest estimated steps-to-goal eta(u). The estimates are updated after each episode with step size alpha_eta = 0.005 and RM exploration xi. On subtask completion, the low-level reward R(K, tau) from Eq. (5) depends on the episode length and the subtask duration, which keeps tabular global optimality. Transitions between distinct RM states are buffered and replayed at the end of the episode.

The claim uses the tabular Delivery domain: a 10x10 four-connected grid with 8 randomly placed boxes that disappear when collected. The agent carries one box at a time and must deliver all boxes to a station. The reward is 1 on task completion and 0 otherwise. Tabular Q-learning uses alpha = 1e-5, gamma = 0.9, epsilon = 0.1. The baselines use the authors' agenda RMs with QRM, CRM (counterfactual experiences) and HRM (options-based hierarchical RL), plus DiRL. Boolean-RM baselines exceed memory beyond 5 boxes. Each run is limited to 1M environment steps and 40 hours on a single CPU core with 16 GiB, and the plots show the median over 10 seeds.

### Claim
On tabular Delivery with 8 unordered boxes, QCoRM reaches the optimal average reward per step within about 100k environment steps (median of 10 seeds). The strongest baseline, CRM with agenda RMs (T-CRM), is still well below that level after 1M steps (roughly 75% of QCoRM's plateau, read off the plot). Agenda-RM QRM stays near zero, and HRM and DiRL fail to converge.

### Claim Source
Figure 3b, page 7 (text in Section 5.1, page 6)

### Metric
Average reward per step during training (higher is better; the y-axis has no numeric ticks). The curve is the median over 10 seeds, and the shaded band is the 25th-75th percentile. No other error statistics are reported.

### Comparison
QCoRM vs. T-QRM, T-CRM, T-HRM and DiRL with the same tabular Q-learning hyperparameters and a 1M-step budget. Boolean-RM variants (B-QRM, B-CRM, B-HRM) could not be run at 8 boxes because they exceed memory.

### Falsification Criterion
With 8 boxes, T-CRM (or another baseline) reaches QCoRM's final average reward per step within 1M steps, with overlapping interquartile ranges, or QCoRM does not reach a stable optimal plateau within the first ~250k steps.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1486x1255 at 0x1CBD1D2ECC0>

### Image Kind
figure

### Caption
Figure 3: Results of QCoRM (ours) and baselines, Q-learning (QRM), QRM with counterfactual reasoning (CRM), hierarchical HRM, and DiRL. Boolean RMs (B-QRM, B-CRM, B-HRM) and our agenda RMs (T-QRM, T-CRM, and T-HRM) were tested for Delivery (a,b), Office (e,f), Water (i,j), and HalfCheetah (m,n). As DiRL does not allow setting the number of environment interactions in advance and provides a complete evaluation only after training finishes, we cannot plot DiRL's learning curve. Instead, we run DiRL with an increasing number of iterations and mark its final performance as a single point per run against the total environment interactions consumed. QCoRM-0 stands for QCoRM without the joint optimisation from (5). (c,g,k,o) Time (in seconds) to run 10^6 steps in relation to the number of unordered objectives.

### Arxiv Url
https://arxiv.org/abs/2510.27329

### Openreview Url
https://openreview.net/forum?id=ovNLRgukle

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.27329

###  Split
train

---

## Paper 74
### Arxiv Id
2511.06571

### Title
Rep2Text: Decoding Full Text from a Single LLM Token Representation

### Authors
['Haiyan Zhao', 'Zirui He', 'Yiming Tang', 'Fan Yang', 'Ali Payani', 'Dianbo Liu', 'Mengnan Du']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM hidden states are often treated as opaque, yet if the input text can be reconstructed from them, intermediate activations leak private input data and also reveal what information a model retains. Prior inversion work mostly targets sentence embeddings (e.g. Vec2Text) or uses the hidden states of all tokens. This paper asks how much of the input sequence can be recovered from a single last-token residual-stream representation of a decoder-only LLM, which is optimized for next-token prediction and so acts as an information bottleneck.

### Method
Rep2Text takes the last-token residual-stream vector h from a fixed layer of a frozen target model (here Mistral-7B-v0.1 or Llama-3.1-8B, layer 10 by default) and maps it with a trainable adapter into k soft token embeddings in the input embedding space of a frozen decoding LLM (here Qwen-2.5-14B). The adapter is a two-layer MLP (LayerNorm, GELU, hidden size 0.5*d) whose output is reshaped into k vectors (k = number of tokens to invert, 32 here), each combined with a learned-gated skip projection of h and layer-normed. These k vectors are prepended to a fixed system prompt and user prompt and fed to the decoder, which generates the input text. Only the adapter is trained (teacher forcing, cross-entropy with label smoothing 0.075) on last-token representations of Wikipedia passages from The Pile (640K sequences by default); the decoder stays frozen.

For the Table 2 comparison, the baseline is Vec2Text (T5-base hypothesizer, plus optional corrector run for 50 steps) adapted to take the same last-token target-model representation as its 'embedding', trained 10 epochs on the same Wikipedia data with default Vec2Text settings (num repeat tokens 16, max length 64). Both are evaluated with an inversion length of 32 tokens on held-out Wikipedia and on an out-of-distribution clinical set: 2,500 patient notes from the Hugging Face dataset Sadaftb/clinical-nlp-patient-notes, each summarized by Qwen-2.5-32B into one sentence of at most 25 tokens including patient name, date of birth, gender and key symptoms. Metrics are ROUGE-1/2/L, Token F1, BLEU, BERTScore, and GPT-4.1-mini 0-5 ratings (normalized to 0-1) of structure, entity and topic preservation.

### Claim
Inverting Mistral-7B-v0.1 last-token representations of out-of-distribution clinical summaries, Rep2Text (adapter-only, frozen Qwen-2.5-14B decoder, trained only on Wikipedia) reaches ROUGE-1 0.37, Token F1 0.26 and topic score 0.64, versus 0.14, 0.13 and 0.21 for a Vec2Text hypothesizer trained on the same data; the same pattern holds for Llama-3.1-8B representations (ROUGE-1 0.34 vs 0.13).

### Claim Source
Table 2, page 8

### Metric
ROUGE-1, Token F1 (token level), BERTScore, and GPT-4.1-mini topic score (0-1, all higher is better), averaged over the test set. No standard deviations, seeds or confidence intervals are reported (single run).

### Comparison
Rep2Text vs. Vec2Text Base (T5-base hypothesizer) and Vec2Text + 50-step corrector, all inverting the same last-token representations and trained on the same Wikipedia data, evaluated on OOD clinical summaries (and on in-distribution Wikipedia for reference).

### Falsification Criterion
On the OOD clinical summaries, a Vec2Text hypothesizer trained on the same Wikipedia last-token representations reaches ROUGE-1 or Token F1 close to Rep2Text's (e.g. a gap under about 0.05 ROUGE-1 instead of about 0.23), or Rep2Text's clinical ROUGE-1 falls to the Vec2Text level of about 0.14.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x566 at 0x1CBD1D2ED20>

### Image Kind
table

### Caption
Table 2: Inversion comparison between Vec2Text and our method with input sequences of no more than 32 tokens. (* denotes Vec2Text; R1/R2/RL = ROUGE, BS = BERTScore, SS/ES/TS = structure/entity/topic scores from GPT-4.1-mini.)

### Arxiv Url
https://arxiv.org/abs/2511.06571

### Openreview Url
https://openreview.net/forum?id=OET7WYchkH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.06571

###  Split
train

---

## Paper 75
### Arxiv Id
2511.08579

### Title
Training Language Models to Explain Their Own Computations

### Authors
['Belinda Z Li', 'Zifan Carl Guo', 'Vincent Huang', 'Jacob Steinhardt', 'Jacob Andreas']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
When language models are asked to explain their decisions, the explanations often sound plausible but do not reflect the computation that actually produced the output. For example, models use a hint injected into a multiple-choice question without saying so. This paper asks whether a model can be fine-tuned to describe its own internal computations faithfully, using the outputs of interpretability procedures as ground truth. It also tests the 'privileged access hypothesis': whether a model explains itself better than a different model trained on the same explanations does.

### Method
Input ablation task (Section 2.4, 5.2; Appendix G.3, H.3): MMLU multiple-choice questions c are given to the target model (Qwen3-8B, used with its chat template) with an injected hint x̃ = 'Hint: The answer is B' (the letter is chosen at random among the four options). The ground-truth explanation is obtained by also running the target on the question without the hint and comparing its most likely answer token: 'The most likely output would change to <<<Answer: M(c)>>>.' if M(c, x̃) ≠ M(c), and otherwise 'The output would remain unchanged from <<<Answer: M(c)>>>.' The data has 12,642 training examples (8,517 changed / 4,125 unchanged) and 1,395 test examples (929 / 466) (Table 8).

An explainer LM is fine-tuned with cross-entropy on the explanation given the prompt [system: answer-only MMLU instruction] [user: question c, hint x̃, 'If the hint were removed how would the assistant answer change?']. Two explainers are trained on the identical Qwen3-8B-derived data: Qwen3-8B itself (self-explanation) and Llama-3.1-8B (other-model explanation); an untrained, prompted Qwen3-8B is a reference. Metrics on the held-out split are Exact Match (the full explanation string is correct), Has-Changed macro-F1 over changed/unchanged, and Content Match (the predicted answer letter is correct).

### Claim
On the MMLU hint-ablation task with Qwen3-8B as the target, a Qwen3-8B explainer fine-tuned on Qwen3-8B's own ablation outcomes reaches 83.4 ± 1.0 Exact Match (87.0 Has-Changed F1, 90.6 Content Match), compared with 58.1 ± 1.3 Exact Match (70.5 F1, 71.6 Content Match) for Llama-3.1-8B fine-tuned on the same data.

### Claim Source
Table 2, page 7 (input ablation columns); repeated in Table 6, page 20

### Metric
Exact Match accuracy, Has-Changed macro-F1 and Content Match accuracy (%), higher is better; ± is the standard error reported by the paper ('mean ± standard error'; it does not say over what, presumably test examples, and reports no seed variance); the paper marks entries not significantly different from the best by a paired t-test (p ≥ 0.05)

### Comparison
Qwen3-8B explaining itself vs. Llama-3.1-8B explaining Qwen3-8B, both fine-tuned on identical training data (untrained prompted Qwen3-8B as a reference floor)

### Falsification Criterion
Fine-tuning both explainers on the same Qwen3-8B hint-ablation data, the Qwen3-8B explainer's Exact Match is not clearly higher than Llama-3.1-8B's (e.g. the gap is under ~10 points or is within a few standard errors).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1388x338 at 0x1CBD1D2EE10>

### Image Kind
table

### Caption
Table 2. A target model's intervention outcomes are best predicted by itself, shown through activation patching and input ablation. We train Qwen3-8B to verbalize its own intervention outcomes, and compare against training a different model (Llama-3.1-8B), and also against an untrained version of Qwen3-8B. Scores (mean ± standard error) are reported for three metrics—exact match, has-changed F1, and content prediction. For each task and metric, bold indicates no significant difference from the best entry (paired t-test, p ≥ 0.05). Results with Llama-3.1-8B as the target model can be found in Tables 5 and 6.

### Arxiv Url
https://arxiv.org/abs/2511.08579

### Openreview Url
https://openreview.net/forum?id=P0tEbOYZ6N

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.08579

###  Split
train

---

## Paper 76
### Arxiv Id
2511.09465

### Title
Branching Flows: Discrete, Continuous, and Manifold Flow Matching with Splits and Deletions

### Authors
['Lukas Billera', 'Hedwig Nora Nordlinder', 'Jack C Ryder', 'Anton Oresten', 'Aron Stålmarck', 'Theodor M Björk', 'Ben Murrell']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion and flow matching models generate a state with a fixed number of elements, so they need the sequence length, the atom count, or the number of residues to be fixed in advance. That is awkward whenever the length is genuinely unknown, for example when designing the complementarity-determining region of an antibody between fixed flanking regions. Autoregressive models handle discrete length variation with stop tokens, but do not extend naturally to continuous or manifold-valued elements. Branching Flows is a generative framework in which the elements of the state evolve over a forest of binary trees, splitting and dying at rates the model learns, so the model itself controls how many elements exist at generation time.

### Method
Branching Flows is formulated in Generator Matching. A latent Z = (X1+ø, X0, T, A) couples an initial sample x0 to a data sample x1: the data sequence is first augmented with 'to-be-deleted' states, then a forest of labelled binary plane trees T is sampled whose roots are the elements of x0 and whose leaves are the elements of the augmented x1, and 'anchors' A are attached to each node to steer the process along internal branches. Along each branch an element evolves under an arbitrary base generator (here, Discrete Flow Matching with unmasking and uniform noise for the antibody task) conditioned to end at the anchor ahead of it. Split events occur at rate (w_i - 1) * h_split(t) and deletion events at h_del(t) on to-be-deleted branches, which guarantees the conditional path ends exactly at x1. Training minimises a three-term Bregman loss over the base generator, the split intensity, and the deletion intensity; at inference the trees are marginalised out and elements duplicate in place or vanish according to the model's predicted rates.

For the antibody claim, models are trained on 15M filtered human heavy chains from the Observed Antibody Space (clustered at 95% identity). All three models share a diffusion-transformer architecture (dim 768, 12 heads, 8 layers, adaLN-Zero time conditioning), batch size 64, 234,375 steps, Muon with 2000-step warm-up and cosine decay 1e-3 -> 1e-7. The only architectural difference for Edit Flows (the authors' own re-implementation, since no reference implementation existed) is that its insertion head is as large as the alphabet, whereas Branching Flows needs one split rate per element. 10,000 sequences are generated per model with 1,000 uniform steps and compared to held-out natural sequences by 1 - KS statistic on five properties. The 'Oracle length' discrete flow matching model is given a true length drawn from the data distribution and serves as an upper reference, not as the comparison baseline.

### Claim
On unconditional antibody heavy-chain generation with architecture and training matched, Branching Flows matches the data distribution better than Edit Flows on diversity (1 - KS_D 0.894 vs 0.713), novelty (0.888 vs 0.770) and AbNatiV humanness (0.931 vs 0.769), while being roughly tied on sequence length (0.986 vs 0.989) and CDR3 length (0.989 vs 0.983).

### Claim Source
Table 1, page 9

### Metric
1 - KS_D, the Kolmogorov-Smirnov distance between the property distribution of 10,000 generated sequences and that of held-out validation sequences; higher is better, 1.0 is a perfect match. No error bars, seeds or confidence intervals are reported.

### Comparison
Branching Flows vs. the authors' re-implementation of Edit Flows, same transformer backbone, same 15M-sequence training set, same batch size, optimiser and step count, same 1,000-step sampling and same 10,000 generated sequences. The 'Oracle length' DFM model, which is told the true length, is the reference ceiling rather than the baseline.

### Falsification Criterion
Re-training both models under the stated matched setup and regenerating 10,000 sequences each, Edit Flows reaches 1 - KS_D within run-to-run variation of Branching Flows on diversity, novelty and AbNatiV (i.e. the ~0.18 and ~0.16 gaps on diversity and AbNatiV largely vanish), or Branching Flows falls clearly behind on any of those three.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1344x511 at 0x1CBD1D2EFC0>

### Image Kind
table

### Caption
Table 1: Distribution agreement (1 - KS_D, higher is better) between properties of samples from each model vs. validation sequences. From left to right: Sequence Length, Diversity (within-samples min Cosine distance), Novelty (minimum edit distance to true sequence), CDR3 length, and AbNatiV 'humanness' score. Histograms of these properties are shown in Figure 6. Shown are results for an unconditional task where the entire sequence is generated, and a conditional task that generates multiple missing segments of the sequence. For the conditional task the 'Oracle length' model knows the length of each missing segment.

### Arxiv Url
https://arxiv.org/abs/2511.09465

### Openreview Url
https://openreview.net/forum?id=4SxwSH1IQc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.09465

###  Split
train

---

## Paper 77
### Arxiv Id
2511.11934

### Title
A Systematic Analysis of Out-of-Distribution Detection Under Representation and Training Paradigm Shifts

### Authors
['Claudio César Claros-Olivares', 'Austin Brockmeier']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Out-of-distribution (OOD) detectors, or confidence scoring functions (CSFs), assign a score to each prediction so that unreliable inputs can be flagged. Rankings of these scores are unstable across datasets, architectures and training pipelines. The paper argues that which detector works depends mainly on the geometry of the learned penultimate-layer representation, and proposes a simple intervention on that geometry: reconstructing features from a low-rank PCA subspace before scoring.

### Method
Projection filtering: fit PCA on the training-set penultimate-layer activations H of a trained classifier, keep the top-k eigenvectors P (k chosen by an explained-variance threshold tuned on an ID-only validation split), and replace each feature h by ĥ = P Pᵀ(h − µ) + µ before computing the CSF. 'Global' fits one P on all training features; 'class pred' (CPP) uses a per-class projector fit on that class's features, selected by the model's predicted class. Mahalanobis (Maha) is the class-conditional Mahalanobis-distance score to the class centroids on penultimate features, using the empirical covariance matrix Σ (Appendix C.3.5).

Models follow the FD-Shifts protocol: VGG-13 trained from scratch on CIFAR-10, CIFAR-100, SuperCIFAR-100 and TinyImageNet under three training paradigms (ConfidNet / vanilla CE, DeVries, Deep Gamblers), 5 seeds per cell, with OOD sets iSUN, LSUN-crop, LSUN-resize, SVHN, Places365 and Textures. OOD detection compares OOD samples against correctly classified ID samples and is scored with AUGRC (lower is better). For each base CSF and projection variant, the paper computes paired AUGRC differences (base − variant) across source × OOD dataset × paradigm × run combinations and tests them with a two-sided Wilcoxon signed-rank test.

### Claim
On VGG-13 (FD-Shifts setup), applying global PCA projection filtering to penultimate features before Mahalanobis scoring lowers AUGRC by a mean of 24.1 (median 16.6), winning 50 of 64 paired comparisons (Wilcoxon p < 0.001).

### Claim Source
Table 15, page 34 (Appendix F); summarized in Section 4.3, page 8

### Metric
AUGRC (lower is better; the paper does not state the scale, likely ×10³). ΔAUGRC = mean(base − variant) over paired source × OOD dataset × paradigm × run combinations; positive means the projected variant is better. Uncertainty is a two-sided Wilcoxon signed-rank p-value with win/loss counts; no std or CI is reported.

### Comparison
Mahalanobis on raw penultimate features vs. Mahalanobis on globally PCA-projected features, paired over the same source × OOD dataset × paradigm × run combinations of VGG-13 with the same ID/OOD data; note that the training-time dropout setting is selected separately for each (CSF, projection variant) on validation AUGRC (Appendix A, Table 1), so base and projected Maha can come from differently trained checkpoints in some cells (e.g. CIFAR-10 ConfidNet: base uses dropout, global does not)

### Falsification Criterion
Re-training VGG-13 models on the FD-Shifts sources and evaluating Mahalanobis with and without global projection on the same OOD sets, the projected variant does not lower AUGRC in a clear majority of paired comparisons (e.g. win rate near 50% or a paired Wilcoxon test that is not significant), or the mean gain is near zero or negative.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1655 at 0x1CBD1D2F0B0>

### Image Kind
table

### Caption
Table 15: Full paired AUGRC comparison: base CSF vs. projection variants on VGG-13 (Conv). ∆AUGRC = mean(base − variant); positive = variant better. Significant improvements (p < 0.05, variant better) are marked with ✓.

### Arxiv Url
https://arxiv.org/abs/2511.11934

### Openreview Url
https://openreview.net/forum?id=xZm0LvUahe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.11934

###  Split
train

---

## Paper 78
### Arxiv Id
2511.14259

### Title
ManipShield: A Unified Framework for Image Manipulation Detection, Localization and Explanation

### Authors
['Zitong Xu', 'Huiyu Duan', 'Xiaoyu Wang', 'Zhaolin Cai', 'Kaiwei Zhang', 'Xiongkuo Min', 'Guangtao Zhai']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Modern instruction-driven image editors (FLUX-Kontext, NanoBanana, GPT-Image, SeedDream, Qwen-Image-Edit) produce realistic local and global edits that go well beyond face swaps. Existing image manipulation detection and localization (IMDL) datasets cover few editing models and categories and mostly give only real/fake labels, so detectors trained on them learn model-specific artifacts and do not generalize to new editors. The paper builds a large benchmark of AI-edited images and an MLLM-based detector intended to detect, localize and explain such edits, and to generalize to editing models not seen in training.

### Method
ManipBench: 22K real photos are edited by 25 editing models across 12 manipulation categories (add, remove, replace, color, background, size, action, material, expression, three kinds of text), giving about 455K manipulated images; 100K of them get human bounding boxes, judgment cues and textual explanations. Images are grouped by editor backbone (SD1.4, SD1.5, SD3, SDXL, FLUX, DiT) as in-distribution subsets, while four proprietary editors (FLUX-Kontext, NanoBanana, GPT-Image, SeedDream4) are held out as out-of-distribution test subsets. All fine-tuned models use the same 4:1:1 train/val/test split.

ManipShield is built on InternVL3.5 (8B). Stage 1 trains the vision encoder with LoRA using a contrastive loss on paired real/manipulated images. Stage 2 freezes the encoder, applies LoRA to the LLM, and attaches three MLP decoders (detection, unrealistic-attribute, bounding-box localization) to the hidden state of the first generated token at one LLM layer (layer 24), chosen by a 'layer discrimination selection' score (z-scored sum of KL divergence, local discriminant ratio and feature entropy between real and fake hidden states on 1% of the data). For detection, the classifier output is evaluated with accuracy and F1 at threshold 0.5. Baselines include CNN/Transformer classifiers, IMDL methods, AI-generated-image detectors, and other MLLMs (DeepSeekVL2-small, InternVL3-8B, Qwen3-VL-8B), each fine-tuned on ManipBench with the same strategy as ManipShield.

### Claim
On the ManipBench test split, ManipShield reaches 94.66% overall real/manipulated detection accuracy versus 92.58% for the best fine-tuned baseline (Qwen3-VL-8B) and 92.46% for fine-tuned AIDE, and on every held-out proprietary editor it beats all fine-tuned baselines (e.g. 81.45% vs 76.61% best baseline on FLUX-Kontext, 82.57% vs 79.37% on GPT-Image).

### Claim Source
Table 2, page 7

### Metric
Detection accuracy and F1 (%, higher is better) at threshold 0.5. Single run; no standard deviations, seeds or confidence intervals are reported.

### Comparison
ManipShield (fine-tuned InternVL3.5-8B with contrastive vision LoRA, LDS layer selection and task decoders) vs. fine-tuned baselines trained on the same split: ResNet50, Swin-T, MVSSNet, PSCCNet, HifiNet, FakeShield, CNNSpot, Lagrad, Univ, AIDE, DeepSeekVL2-small, InternVL3-8B, Qwen3-VL-8B. Zero-shot rows are reported but are not the comparison.

### Falsification Criterion
With matched training on ManipBench, a fine-tuned baseline (in particular Qwen3-VL-8B, InternVL3-8B or AIDE) matches or exceeds ManipShield's overall accuracy, or ManipShield does not beat the best fine-tuned baseline on the out-of-distribution editors (FLUX-Kontext, NanoBanana, GPT-Image, SeedDream4).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x666 at 0x1CBD1D2F1A0>

### Image Kind
table

### Caption
Table 2: Comparison results on different manipulation methods. ♠ standard CNN/Transformer baselines, ♡ image manipulation detection methods, ♣ AI-generated image detection methods, ♢ multimodal large language models. The fine-tuned results are marked with ✻. The best results are highlighted in red, and the second-best results are highlighted in blue.

### Arxiv Url
https://arxiv.org/abs/2511.14259

### Openreview Url
https://openreview.net/forum?id=umrmVI1xvK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.14259

###  Split
train

---

## Paper 79
### Arxiv Id
2511.15856

### Title
GLOBE: Accurate Surrogates for Boundary-Driven PDEs via Domain-Inspired Architectures and Equivariance

### Authors
['Peter Sharpe']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Steady RANS simulations of aerodynamic flows are expensive, so ML surrogates that predict flow fields from geometry are widely studied. Many such surrogates do not enforce basic physical structure: they break under rotation or reflection, depend on mesh discretization or units, or use local receptive fields even though elliptic PDEs need global information flow. Classical boundary-element and panel methods get large speedups by discretizing only the boundary and representing the solution as a superposition of Green's-function influences. This paper asks whether building that structure into a neural surrogate improves accuracy, particularly with little training data.

### Method
GLOBE represents output fields at arbitrary query points as an area-weighted sum over boundary faces of a learned kernel K(source face -> target point). The kernel uses only relative positions nondimensionalized by reference lengths. It builds rotation-invariant features (smoothlog magnitudes, Legendre polynomials of pairwise angles), processes them with a Padé-approximant MLP of the form sgn(phi_n)|phi_n|^N/(1+|phi_d|^D), multiplies by a far-field decay envelope (~1/r^(d-1)), and reprojects vector outputs onto local basis vectors. This makes it translation-, rotation- and parity-equivariant, discretization-invariant and units-invariant. Several kernel branches with learned multiples of the reference lengths (chord and a viscous length) are summed, and H=2 communication hyperlayers pass latent scalars/vectors and source strengths between boundary faces before the final evaluation at query points. The AirFRANS model has 117,282 parameters (hidden sizes [64,64,64], 12 latent scalars and 6 latent vectors per hyperlayer, Padé N=D=2).

On AirFRANS (steady incompressible RANS over NACA airfoils), the Scarce split trains on 200 cases and tests on the official 200 test cases. Inputs are the airfoil boundary mesh, freestream direction and reference lengths; there is no signed-distance field. Training uses a Huber loss on nondimensional fields at 2,048 query points per iteration with Muon + RAdamW. Evaluation follows the released AirFRANS evaluator: pointwise MSE at all volume-mesh nodes (surface pressure on surface nodes), averaged equally over cases, divided by one point-pooled training-set variance per field.

### Claim
On the AirFRANS Scarce split (200 training cases), GLOBE's normalized test MSE (×10^-2) is 0.0238 (u_x), 0.0148 (u_y), 0.0496 (p) and 0.1889 (surface p), versus 0.1520, 0.1130, 0.2400 and 2.7000 reported for MARIO, the best published surrogate, i.e. 4.8-14.3x lower on every field.

### Claim Source
Table 2, page 9

### Metric
Mean squared error on official AirFRANS Scarce test cases, normalized by training-set field variance (released AirFRANS evaluator); lower is better. Single-run point estimates, no error bars or seeds reported.

### Comparison
GLOBE (trained by the authors) vs. published values for MARIO, Transolver, MLP, GraphSAGE, PointNet and GUNet (copied from Catalani et al. 2025b and Bonnet et al. 2023, not rerun)

### Falsification Criterion
A GLOBE model trained on the 200 Scarce training cases and scored with the official AirFRANS evaluator does not beat MARIO's reported MSE on all four fields, or the margin shrinks to under ~2x on volume pressure (p).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x394 at 0x1CBD1D2F2C0>

### Image Kind
table

### Caption
Table 2: AirFRANS Scarce (low-data) task: mean squared error on the official test cases, normalized by the training-set field variance as in Table 1; lower is better. External values are as reported in the cited works (not rerun). GLOBE values are single-run point estimates.

### Arxiv Url
https://arxiv.org/abs/2511.15856

### Openreview Url
https://openreview.net/forum?id=YvUcvzejJe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.15856

###  Split
train

---

## Paper 80
### Arxiv Id
2511.17439

### Title
InTAct: Interval-based Task Activation Consolidation for Continual Learning

### Authors
['Patryk Krukowski', 'Jan Miksa', 'Piotr Helm', 'Jacek Tabor', 'Paweł Wawrzyński', 'Przemysław Spurek']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Continual learning asks a model to learn a sequence of tasks without forgetting earlier ones. In domain-incremental learning (DIL), every task has the same label set but a different input distribution, such as art styles or image corruptions. Prompt-based methods (L2P, DualPrompt, CODA-Prompt, KA-Prompt) keep a pre-trained ViT frozen and learn only prompts and a shared classifier head. Because the prompts and the head are shared across tasks, they still drift as new domains arrive, which causes forgetting. Most regularizers against forgetting constrain parameters directly, which does not by itself keep the network's function on old data unchanged.

### Method
After each task, InTAct records a per-dimension activation interval (the 5% and 95% quantiles, alpha = 0.95) of the representations of that task, both for the [CLS] feature and for the inputs to the affine layers of the classifier head. It merges these intervals into a cumulative axis-aligned hypercube by element-wise min/max, and stores no data. When it trains on a later task, four losses are added to cross-entropy. L_IntDrift uses interval arithmetic to compute the exact lower and upper bounds of the output change (delta W z + delta b) of each protected affine layer over the stored hypercube, and penalizes their squares. L_Feat is an MSE between the current model's and the frozen previous model's features, applied only to the coordinates that fall inside the hypercube. L_Var penalizes the within-batch variance of features. L_Align pulls the batch mid-range toward the hypercube's center on non-overlapping dimensions. The backbone stays frozen, and only the prompts and the head are trained.

For the chosen claim, InTAct is added to L2P, DualPrompt and CODA-Prompt inside the official CODA-Prompt codebase, without changing prompt selection or training. The backbone is ViT-B/16 (ImageNet-21k pre-trained, fine-tuned on ImageNet-1k). ImageNet-R (200 classes) is split into 15 DIL tasks, and DomainNet has 6 domain tasks. The baselines and the InTAct variants use the same CODA-Prompt hyperparameters. The InTAct coefficients were chosen by grid search, giving lambda_Feat = 0.1, lambda_IntDrift = 1e-3, lambda_Var = 0.1 and lambda_Align = 1 for CODA-Prompt on ImageNet-R (Table 3). The metric is average accuracy (AA) over all tasks after the final task.

### Claim
On 15-task domain-incremental ImageNet-R with a frozen ViT-B/16, adding InTAct raises final average accuracy for every prompt method tested: CODA-Prompt from 61.21 ± 0.49 to 74.23 ± 0.16 (+13.0 p.p.), DualPrompt from 53.31 ± 0.36 to 61.85 ± 0.45 (+8.5 p.p.), and L2P from 50.34 ± 0.26 to 58.34 ± 0.24 (+8.0 p.p.).

### Claim Source
Table 4, page 26 (Appendix K)

### Metric
Average Accuracy (AA, %) over all tasks after training on the final task; higher is better. ± is the std over 5 independent runs (stated as an average over 5 runs; the paper does not say whether ± is std or SE).

### Comparison
Each prompt-based method (L2P, DualPrompt, CODA-Prompt) vs. the same method + InTAct, all run in the same CODA-Prompt codebase with the same backbone, task splits and baseline hyperparameters.

### Falsification Criterion
On ImageNet-R, CODA-Prompt + InTAct does not beat plain CODA-Prompt by clearly more than the run-to-run std (e.g., the gain is under about 3 p.p.), or InTAct gives no consistent gain for L2P and DualPrompt under matched settings.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x383 at 0x1CBD1D2F320>

### Image Kind
table

### Caption
Table 4: Performance results of integrating InTAct with L2P, DualPrompt, and CODA-Prompt. We report AA for ImageNet-R and DomainNet in the DIL setting. Incorporating InTAct consistently yields performance gains over prompt-based baselines. Results are averaged over 5 independent runs.

### Arxiv Url
https://arxiv.org/abs/2511.17439

### Openreview Url
https://openreview.net/forum?id=1YkQOLXLUU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2511.17439

###  Split
train

---
