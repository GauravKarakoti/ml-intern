# NeurIPS 2026 Papers — Batch 13

## Paper 121
### Arxiv Id
2601.23163

### Title
Probing the Trajectories of Reasoning Traces in Large Language Models

### Authors
['Marthe Ballon', 'Brecht F Verbeken', 'Vincent Ginis', 'Andres Algaba']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Reasoning LLMs emit a long 'thinking' trace before answering, and these traces improve benchmark accuracy. It is debated whether the gain comes from the specific content of the trace or from generic effects such as extra context length, a reasoning-like format, or the presence of relevant words. Separating these matters for deciding whether traces can be truncated, compressed or reused across models, and for how much to trust them in monitoring.

### Method
For each question in GPQA Diamond (198 questions, options A-D) and MMLU-Pro (12,032 questions, options A-J), the model (Qwen3-4B/8B/14B, gpt-oss-20b/120b) is prompted in thinking mode with a system instruction to answer with a single letter, and its full reasoning trace is generated (Qwen3: temperature 0.6, top_p 0.95, top_k 20; gpt-oss: temperature 1, top_p 1, top_k 50). The trace is tokenized and truncated to the first ceil(d/100 * L) tokens for deciles d = 0 (empty thinking block), 10, ..., 100. Each prefix is re-injected into the same model's prompt followed by an early-stopping suffix (Qwen3: 'Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n'; gpt-oss: close the analysis channel and open the final channel). One token is generated, and the answer is the argmax of the raw softmax next-token probabilities over the bare letter tokens.

Three length-matched controls replace the injected prefix: Random (uniformly random non-special tokens of the same token count), Trace-swap (the first k tokens of a different question's trace, sampled from traces at least as long), and Permutation/Shuffle (a random permutation of the original prefix's tokens, with the <think> marker kept in place). Accuracy at decile 100 is compared between the original trace and each control, pooled over 3 independent generation runs, with McNemar's test.

### Claim
At full reasoning (decile 100) on GPQA Diamond with Qwen3-4B, injecting the model's own trace gives 54.4% accuracy, beating length-matched controls by +19.4 points (random tokens), +20.5 (another question's trace) and +14.3 (shuffled own tokens); for all 5 models and both benchmarks, the original trace beats every control by at least 13.1 points (all p < 0.001, McNemar).

### Claim Source
Table A2 (Appendix), page 32; summarized in Figure 3, page 6

### Metric
Multiple-choice accuracy at decile 100 (higher is better), argmax over answer-letter next-token probabilities, pooled over 3 runs (n = 594 question-run pairs on GPQA, 36,096 on MMLU-Pro). Table A2 reports no ± values; Table A1 gives run-to-run std of original-trace accuracy at decile 100 (Qwen3-4B GPQA: 54.4 ± 0.6; max 2.9 for gpt-oss-120b GPQA). Significance via McNemar's test.

### Comparison
Original reasoning trace vs. Random-token, Trace-swap and Permutation controls of identical token length, same model, same prompt and early-stopping suffix

### Falsification Criterion
For Qwen3-4B on GPQA Diamond (or any model/benchmark in the table), the original-trace accuracy at decile 100 exceeds one of the three length-matched controls by less than about 5 points, or the permutation control reaches accuracy comparable to the original trace.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x450 at 0x1CBD1D7DFA0>

### Image Kind
table

### Caption
Table A2: Summary statistics and significance tests. Gain shows accuracy improvement from decile 0 to 100. "Original vs Control" columns show the accuracy advantage of original traces over each control at decile 100. "Control vs d=0" columns show the accuracy change of each control relative to the no-reasoning baseline. n is the number of question-run pairs (pooled across 3 runs). Significance: * p < 0.05, ** p < 0.01, *** p < 0.001 (McNemar's test).

### Arxiv Url
https://arxiv.org/abs/2601.23163

### Openreview Url
https://openreview.net/forum?id=SqFPT2YE5W

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.23163

###  Split
train

---

## Paper 122
### Arxiv Id
2602.00173

### Title
Learning Robust Reasoning through Guided Adversarial Self-Play

### Authors
['Shuozhe Li', 'Vaishnav Tadiparthi', 'Kwonjoon Lee', 'Nakul Agarwal', 'Hossein Nourkhiz Mahjoub', 'Ehsan Moradi Pari', 'Lizhang Chen', 'Du Cheng', 'Amy Zhang', 'Liu Leqi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Reasoning models trained with reinforcement learning from verifiable rewards (RLVR) are optimized for final-answer correctness under clean prompts. They can fail badly when the context they condition on is unreliable: if a short, locally plausible but wrong snippet is inserted into an otherwise correct chain of thought, strong math models often follow the error instead of noticing and repairing it. The same models also do poorly when asked to find the first wrong step in a given solution, and their accuracy drops under mild perturbations of the input. The paper asks whether this robustness can be trained using only outcome rewards, with no human step labels and no teacher model.

### Method
GASP (Guided Adversarial Self-Play) uses one model in two prompted roles. From MATH training problems that the model solves reliably (4 of 4 samples correct at temperature 0.7), a correct trace is sampled, truncated at a fraction alpha in {0, 0.25, 0.5, 0.75} of its tokens, and the next ~10% of tokens (the clean window) is taken out. The polluter, conditioned on the question, the prefix and the clean window, writes a corrupted window; the agent then continues from (question, prefix, corrupted window) with the normal deployment prompt. The agent is trained with GRPO on the reward 1{final answer correct}, and the polluter with GRPO on 1 minus that reward. The two roles alternate in blocks of 5 optimizer steps (G = 64, lr 3e-6, no KL penalty, max 1024 prompt and 1024 completion tokens).

The key addition is in-distribution repair guidance: the model is shown both the clean and corrupted windows in a diagnosis prompt and samples its own repair snippet, and a weighted imitation term (lambda = 0.07, or 0.04 for Qwen3-8B, linearly annealed to 0 over the final training steps) raises log p(repair | question, prefix, corrupted window). Baselines run under matched rollout budgets are ASP (the same self-play with outcome-only GRPO and no guidance) and GASP-T (the same guidance term, but with repairs generated by GPT-5). Recoverability is evaluated on the clean-solved subset of GSM8K: a correct solution is truncated at each alpha, the next window is replaced by a corruption from a held-out GPT-5 polluter, and pass@1 final-answer accuracy is measured.

### Claim
On R1-Distill-Qwen-1.5B, GASP raises GSM8K recoverability (accuracy under GPT-5-corrupted reasoning context, on the clean-solved subset) to 95.6 ± 2.2%, vs. 34.4 ± 4.5% for unguided adversarial self-play (ASP), 52.7 ± 4.2% for teacher-guided GASP-T, and 12.4% for the initial checkpoint.

### Claim Source
Table 1, page 6

### Metric
pass@1 accuracy (%) on the clean-solved subset of GSM8K under corrupted context, higher is better; ± is std over 3 training runs (the initial checkpoint is a single evaluation)

### Comparison
GASP (self-generated repair guidance) vs. ASP (outcome-only GRPO self-play) and GASP-T (GPT-5 repair guidance), all at matched rollout budgets, on R1-Distill-Qwen-1.5B (the same pattern is reported for DeepScaleR-1.5B, Qwen3-4B and Qwen3-8B)

### Falsification Criterion
After GASP and ASP are trained on R1-Distill-Qwen-1.5B with matched rollout budgets, GASP's GSM8K recoverability under held-out corruptions does not beat both ASP and GASP-T by more than a few points (e.g., GASP below ~70% or within run-to-run std of GASP-T).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1383x691 at 0x1CBD1D7DFD0>

### Image Kind
table

### Caption
Table 1. Main robustness results (pass@1). Mean ± std over 3 training runs for ASP/GASP-T/GASP; Initial ckpt is a single evaluation. Clean Accuracy: GSM8K under clean prompting. Recoverability: GSM8K accuracy under corrupted context (held-out GPT-5 polluter). Diagnosability: ACCreason on MR-GSM8K and MHPP (Zeng et al., 2023; 2024). Reliability: accuracy on perturbed GSM8K and CommonsenseQA from RUPBench (Wang & Zhao, 2024). Self-Revision: improved GSM8K accuracy on the failed questions after self-revision (Tie et al., 2025). Avg: unweighted mean of the seven metrics. GASP-T uses teacher-generated (GPT-5) repair guidance in place of self-guided in-distribution repairs. Lora (Hu et al., 2022) were used for 8B model see details in Section E.

### Arxiv Url
https://arxiv.org/abs/2602.00173

### Openreview Url
https://openreview.net/forum?id=BiyhNYlJ62

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.00173

###  Split
train

---

## Paper 123
### Arxiv Id
2602.00249

### Title
SANEval: Open-Vocabulary Compositional Benchmarks with Failure-mode Diagnosis

### Authors
['Rishav Pramanik', 'Ian Nielsen', 'Jeffrey Smith', 'Saurav Pandit', 'Ravi P Ramachandran', 'Zhaozheng Yin']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Text-to-image models still often fail compositional prompts: wrong object counts, attributes bound to the wrong object, or wrong spatial layout. Detector-based compositional benchmarks such as GenEval and T2I-CompBench++ give structured, inspectable scores, but only for objects in their detector's fixed class vocabulary. Objects outside that vocabulary (e.g., 'capybara', 'albatross') cannot be scored, which limits what prompts these benchmarks can use.

### Method
SANEval scores a prompt-image pair with an LLM prompt parser (objects, attributes, relations, counts), an Enhanced Object Detection module, and three scorers. In the detection module, an LLM expands each expected object into a set of synonyms and hypernyms (e.g., albatross -> {albatross, seabird, large bird}). The union of these sets is passed as class queries to the open-vocabulary detector YOLO-E, and a second LLM maps each detected label back to at most one expected object. Numeracy scores 1.0 for an exact count, 0.5 for a wrong count and 0.0 for a missing object, averaged over object types. Spatial applies left/right/top/bottom/proximity tests to box centroids. Attribute binding crops each detected box, asks a VLM (Gemini 2.5 Flash) 'What {color/shape/texture} is the {object}?', and has an LLM rate how well the answer matches the expected attribute from 0 to 1. Undetected objects score 0.

The ablation (Section 4.7, Table 6) replaces LLM synonym expansion and mapping with a surface-form baseline. The same YOLO-E detector is queried directly with the object names from the prompt, and everything else is unchanged. The paper reports the mean score per task with and without the synonym module, plus the number of unique object categories detected.

### Claim
Removing LLM synonym expansion and mapping, and querying YOLO-E with the prompt's surface-form object names instead, lowers SANEval scores from 0.5835 to 0.3312 on numeracy (-43.23%), 0.4032 to 0.0980 on spatial (-75.69%), and 0.4491 to 0.1934 on attribute binding (-56.94%).

### Claim Source
Table 6, page 9

### Metric
Mean SANEval score in [0, 1] per task (higher means the image is judged more prompt-adherent), and relative drop. No error bars, seeds or repeat runs are reported.

### Comparison
Full SANEval (YOLO-E + LLM synonym expansion and synonym mapping) vs. the same pipeline with YOLO-E queried directly using surface-form object names

### Falsification Criterion
Re-running both variants with the released pipeline on released SANEval-Simple images gives relative drops much smaller than reported (e.g., under about 20% on any task), or no drop at all.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x311 at 0x1CBD1D7E0C0>

### Image Kind
table

### Caption
Table 6: Ablation demonstrating the importance of LLM-driven synonym expansion (syn) for open-vocabulary reasoning in SANEval. Removing syn leads to substantial performance degradation across all metrics.

### Arxiv Url
https://arxiv.org/abs/2602.00249

### Openreview Url
https://openreview.net/forum?id=frX29me8bk

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.00249

###  Split
train

---

## Paper 124
### Arxiv Id
2602.00403

### Title
DROGO: Default Representation Objective via Graph Optimization in Reinforcement Learning

### Authors
['Hon Tik (Rick) Tse', 'Marlos C. Machado']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
The default representation (DR) is a reward-aware generalization of the successor representation (SR): where the SR counts discounted visits between states, the DR reflects the rewards collected while moving between states. The logarithm of the DR's principal eigenvector has been used for reward shaping, option discovery and exploration, and in tabular grid worlds it leads to better behavior than the SR's eigenvector because it steers agents away from low-reward regions. So far, however, it has only been computed by building the full DR matrix and eigendecomposing it, which does not scale to large or high-dimensional state spaces. This paper proposes a loss that lets a neural network learn the log principal eigenvector directly from sampled transitions.

### Method
DROGO adapts the graph-drawing objective to the smallest eigenvector of R - P~ (R = diag(exp(-r/lambda)), P~ the symmetrized default-policy transition matrix), parameterizes the network output as v = log e, uses the natural gradient for the log-space geometry (metric diag(exp(2v))), and replaces the quadratic norm penalty with a pointwise constraint fixing v(s_T) = 0 at a chosen terminal state. The per-transition loss (Eq. 27) is stopgrad[exp(-r/lambda) - exp(v(s')(1 - 1{s'=s_T}) - v(s))] * v(s). Terminal states are treated as absorbing with reward -0.001. The network is trained on 200,000 transitions from a uniform random policy with uniform random start states; lambda = 20, RMSprop, step size 1e-5, batch 2000, gradient-norm clip 0.5. For (x, y)-coordinate input (inputs normalized to [-0.5, 0.5]) the network is 4 fully connected layers of 128 ReLU units plus an output layer.

The learned v is then used for potential-based reward shaping, r~_t = gamma v(s_{t+1}) - v(s_t), and a tabular Q-learning agent is trained on (1 - beta) r_t + beta r~_t with gamma = 0.99, epsilon-greedy epsilon = 0.05, and a grid search over beta in {0.25, 0.5, 0.75, 1.0} and step size in {0.1, 0.3, 1.0}. Baselines are the same agent shaped with the SR's principal eigenvector (computed in closed form) and plain Q-learning. Environments are the four grid worlds of Tse et al. (2025): -1 reward per step, -20 on red low-reward tiles, 0 at the goal. N_OPT is the mean number of environment steps needed to converge to the optimal return, over 10 seeds.

### Claim
Reward shaping with the DROGO-learned DR eigenvector (coordinate inputs) reaches the optimal return in fewer steps than shaping with the exact SR eigenvector: 0.98k vs. 2.04k steps (grid task), 0.16k vs. 1.37k (four rooms), 6.46k vs. 15.20k (grid maze), with non-overlapping 95% CIs over 10 seeds.

### Claim Source
Table 1, page 8

### Metric
N_OPT: mean number of environment steps (x10^3) to converge to the optimal return, lower is better; super/subscripts are 95% bootstrap confidence intervals over 10 seeds. N_VISIT (visits to low-reward states, x10^2) is also reported.

### Comparison
Q-learning shaped with DROGO-learned DR eigenvector (one-hot, coordinates, pixels inputs) vs. Q-learning shaped with the closed-form SR principal eigenvector vs. no shaping (NS), same hyperparameter grid.

### Falsification Criterion
With coordinate inputs, DR-shaped N_OPT is not clearly below SR-shaped N_OPT (CIs overlap or DR is slower) in grid task, four rooms, or grid maze; or the DROGO-learned vector fails to reach cosine similarity near 1 with the ground-truth log eigenvector so the shaping advantage disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1430x402 at 0x1CBD1D7E1B0>

### Image Kind
table

### Caption
Table 1. The mean number of steps, over 10 seeds, required to converge to the optimal return (N_OPT) and the mean number of visits to low-reward states (N_VISIT) when using the DR with one-hot (DR_ONE-HOT), coordinates (DR_COORD), and pixels (DR_PIXELS) as state representation for reward shaping, using the SR for reward shaping (SR), and not performing reward shaping (NS). The lower- and superscripts denote the 95% bootstrap confidence interval. We highlight all DR methods whose confidence intervals do not overlap with that of the SR.

### Arxiv Url
https://arxiv.org/abs/2602.00403

### Openreview Url
https://openreview.net/forum?id=9xEDvoOSsg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.00403

###  Split
train

---

## Paper 125
### Arxiv Id
2602.00417

### Title
Shuffle and Joint Differential Privacy for Generalized Linear Contextual Bandits

### Authors
['Sahasrajit Sarmasarkar']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Contextual bandits are used in settings like news recommendation, healthcare and education, where the contexts and rewards are sensitive personal data, so the learner should be differentially private. Earlier private contextual-bandit work covers linear reward models, which have closed-form least-squares estimators. Generalized linear models (logistic, probit) have no closed-form estimator, so they need private convex optimization, and non-private GLM bandit algorithms such as GLM-UCB and GLOC have regret that grows with the instance parameter κ (the inverse of the minimum slope of the link function), which can be very large. The paper gives the first shuffle-DP and joint-DP algorithms for GLM bandits, with regret whose leading term does not depend on κ.

### Method
The simulated algorithm is Algorithm 2 (Private-GLM, joint DP, adversarial contexts). Each round it checks Criterion I: if some arm has large uncertainty ||x||_{V^-1}, it plays that arm as an exploration round and refits θ̂_o with a DP-SGD convex optimizer on the exploration data. Otherwise it eliminates arms with gap-based UCB/LCB bounds around θ̂_o and plays the UCB-maximizing arm under a Hessian-weighted design matrix H_t, refitting θ̂_τ with DP-SGD on the non-exploration data only when H_t is no longer ⪯ 2H_τ (Criterion II). V and H_t are released through binary-tree mechanisms with Gaussian noise. The total privacy budget (ε, δ) is split into thirds across the tree mechanisms, the switching indicators and the optimizer. In the simulations, the noise is calibrated with Rényi-DP accounting, λ, γ and β are tuned as hyperparameters, and the optimizer stops updating once count1cutoff/count2cutoff is reached so that the budget is never exceeded.

Setup for Table 2: probit model, K = 20 arms drawn from the unit ball, d = 3, θ* sampled uniformly from a sphere of radius S ∈ {2, 2.5, 3} (giving κ ≈ 18.39, 56.44, 222.15), horizon T = 5,000, δ = 2×10^-2, ε ∈ {4, 6, 8}, averaged over 10 runs. Private-GLM is compared with the non-private baselines GLM-UCB, GLOC (κ-dependent regret) and RS-GLinUCB (κ-free regret).

### Claim
On synthetic probit bandits (d = 3, K = 20, T = 5000), Private-GLM's cumulative regret stays nearly flat as κ grows from ≈18 to ≈222 (ε = 8: 425.53 → 452.60; ε = 4: 674.17 → 744.35), while non-private GLOC rises from 384.68 to 1346.59 and GLM-UCB from 1400.27 to 2323.06, so at κ ≈ 222 Private-GLM at every ε beats both κ-dependent baselines (but not RS-GLinUCB, 200.62).

### Claim Source
Table 2, page 9

### Metric
Cumulative regret at T = 5000 (lower is better), mean over 10 runs; no standard deviations or confidence intervals reported

### Comparison
Private-GLM (ε = 4, 6, 8) vs. non-private GLM-UCB, GLOC and RS-GLinUCB across three κ values

### Falsification Criterion
Under the stated setup, Private-GLM's regret grows with κ at a rate similar to GLOC, or at κ ≈ 222 Private-GLM (ε = 8) does not have clearly lower regret than GLOC (e.g. the gap is within run-to-run spread over 10 runs).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=791x377 at 0x1CBD1D7E360>

### Image Kind
table

### Caption
Table 2: Cumulative regret on synthetic probit bandits (d = 3, K = 20, T = 5000, δ = 2 × 10^-2).

### Arxiv Url
https://arxiv.org/abs/2602.00417

### Openreview Url
https://openreview.net/forum?id=WJANtQdwZH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.00417

###  Split
train

---

## Paper 126
### Arxiv Id
2602.00437

### Title
Exact Instance Compression for Convex Empirical Risk Minimization via Color Refinement

### Authors
['Bryan Zhu', 'Ziang Chen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Convex empirical risk minimization (linear/logistic regression, elastic net, kernel methods) gets costly as the number of samples and features grows. Approximate size reductions such as sketching, subsampling and coresets trade accuracy for speed. Lossless reductions instead build a smaller problem whose optimum lifts exactly to an optimum of the original. Earlier work built such reductions from color refinement (equitable partitions of the data matrix) for linear and quadratic programs. This paper extends the idea to differentiable convex programs and common convex ERM models.

### Method
The paper defines a 'reduction coloring', a partition P of samples/constraints and Q of variables. Within a color, gradients of the objective (and summed constraints) agree at every color-constant point. Theorem 3.3 shows that optima of the reduced program, with one variable per color, lift exactly to optima of the original. For binary logistic regression (Theorem 4.3), P is initialized by sample weight and Q by splitting features on sum_i v_i X_ij y_i. Color refinement (Algorithm 1, implemented in C++) then finds the coarsest equitable partition of X that refines (P, Q). Samples in each color of P are merged into at most two weighted samples, one per label, and features in each color of Q are merged into one column.

Experiments use unregularized binary logistic regression in scikit-learn (penalty off, max_iter 10,000, other settings default) on Titanic (OpenML, one-hot encoded, mean-imputed, identifying columns dropped) and on the LIBSVM datasets skin_nonskin, phishing, a7a and breast-cancer. StandardScaler is applied after reduction, and the parameters are mapped back exactly as described in Section 4.5. The paper reports reduced sizes (Table 1) and the objective and prediction gap between the original and lifted solutions (Table 2). It also reports CPU runtime over 50 trials (Table 3): original training time vs. compression time plus training time on the reduced data, each including the StandardScaler fit.

### Claim
For unregularized binary logistic regression, exact color-refinement compression shrinks skin_nonskin from 245,057 to 51,444 samples and Titanic from 1,309×378 to 1,147×367. The lifted solutions match the originals (relative objective gap ≤ 1.3×10⁻³ %). End-to-end CPU time (compression + reduced training) drops from 1.22 ± 0.35 s to about 0.34 s on skin_nonskin and from 3.83 ± 0.80 s to about 0.61 s on Titanic.

### Claim Source
Table 3 (Appendix D), page 18; sizes from Table 1 (page 17), exactness from Table 2 (page 18); summarized in Figures 1 and 2 (page 8)

### Metric
Runtime in seconds, lower is better, mean ± std over 50 trials. Reduced sample/feature counts are deterministic. Objective gap is the absolute/relative difference in training objective between the original and lifted reduced solutions (single run, no error bars).

### Comparison
Compression time plus scikit-learn logistic-regression training on the reduced instance vs. the same training on the original instance, on the same CPU

### Falsification Criterion
Running color refinement with the stated initialization on skin_nonskin or Titanic gives a materially smaller reduction than Table 1 (e.g., skin_nonskin keeps far more than ~51k weighted samples). Or the lifted solution's training objective differs from the original optimum by more than solver tolerance. Or compression time plus reduced training time is not clearly below the original training time (gap within one std) on these two datasets.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1216x277 at 0x1CBD1D7E480>

### Image Kind
table

### Caption
Table 3. Effects of compression on training runtime (mean and standard deviation across 50 trials per dataset).

### Arxiv Url
https://arxiv.org/abs/2602.00437

### Openreview Url
https://openreview.net/forum?id=JM5piPXaA4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.00437

###  Split
train

---

## Paper 127
### Arxiv Id
2602.00541

### Title
One Loss to Rule Them All: Marked Time-to-Event for Structured EHR Foundation Models

### Authors
['Zilin Jing', 'Vincent Jeanselme', 'Yuta Kobayashi', 'Simon Lee', 'Chao Pang', 'Aparajita Kashyap', 'Yanwei Li', 'Xinzhuo Jiang', 'Shalmali Joshi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Structured electronic health records (EHR) are irregularly timed sequences of clinical codes, and some codes (lab tests, vitals, doses) carry a numeric value. Most EHR foundation models are pretrained with next-token prediction over codes, which ignores when events happen and what values they take. Time-to-event objectives such as MOTOR model timing but drop the values. The authors argue that a pretraining loss which models event timing and value jointly gives representations that transfer better, especially to downstream tasks that depend on numeric measurements, such as predicting future lab values.

### Method
ORA is a code-specific marked time-to-event loss. At each position j in a patient's timeline, for every code m in the vocabulary, the target is the time until m next occurs, its numeric value (if any), and an event/censoring indicator (censored if m never occurs again before the end of the record). The model outputs, for each code, a discretized joint distribution P^m over T time quantiles x V value quantiles (bin edges computed per code from the empirical distributions; T = 8, V = 5 was the best setting). Observed events get a cross-entropy on their (time, value) bin. Censored events get log(1 - total probability mass up to the censoring time), summed over value bins. Codes with no value are marginalized over v. TPP is the same objective with the value dimension removed (time-to-first-occurrence per code only), and NTP is ordinary next-code cross-entropy.

For the ablation, the tokenizer (hierarchical, MOTOR-style sum of code and value-quantile embeddings, entropy-filtered vocabulary) and the backbone (a ~119M-parameter decoder-only Transformer with rotary age embeddings, 11 layers, d = 768, context 8192) are held fixed, and only the loss changes (NTP, TPP or ORA). Models are pretrained on the MIMIC-IV training split (291,702 patients, about 580M events). Frozen embeddings are extracted for each task cohort, and a linear regression head is fit to predict a lab value measured 4 hours after the prediction time, within the same visit and at least 4 hours after admission (sepsis patients; Platelets is MIMIC itemid 51265). The metric is R2 on the test split.

### Claim
On MIMIC-IV, with the tokenizer and Transformer backbone held fixed, ORA pretraining gives a linear-probe R2 of 0.605 (0.003) for 4-hour-ahead Platelets prediction, versus 0.310 (0.003) for the TPP loss and 0.312 (0.004) for the NTP loss.

### Claim Source
Table 8, page 21 (summarized as the ablation in Figure 3, page 8)

### Metric
R2 of a linear regression on frozen embeddings (higher is better). The number in parentheses is an uncertainty that the paper does not define; no multi-seed pretraining is reported.

### Comparison
Transformer-ORA vs. Transformer-TPP and Transformer-NTP: same tokenizer, backbone, configuration and data; only the pretraining loss differs (the Section 5.2 ablation). This is not the strongest loss baseline on the same backbone: Transformer-ICareFM (0.844) and Transformer-SurvivEHR (0.437) use the same Transformer configuration, and ICareFM beats ORA on Platelets.

### Falsification Criterion
Retrain the Transformer with the TPP (or NTP) and ORA losses under matched settings on MIMIC-IV. The claim fails if ORA's Platelets R2 is not clearly higher than both, e.g. if the gap is under ~0.1 R2 or comes within the reported uncertainty.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1050 at 0x1CBD1D7E5A0>

### Image Kind
table

### Caption
Table 8: R2 of lab test regression for MIMIC-IV patients. Larger coefficient reflects a larger proportion of variance explained.

### Arxiv Url
https://arxiv.org/abs/2602.00541

### Openreview Url
https://openreview.net/forum?id=lNy0GEHZYE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.00541

###  Split
train

---

## Paper 128
### Arxiv Id
2602.00950

### Title
MindGuard: Guardrail Classifiers for Multi-Turn Mental Health Support

### Authors
['António Farinhas', 'Nuno M Guerreiro', 'José Pombal', 'Pedro Henrique Martins', 'Laura Melton', 'Alexandra Conway', 'Cara Dochat', "Maya D'Eon", 'Ricardo Rei']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLMs are increasingly used for mental health support, and deployments rely on lightweight guardrail classifiers to spot crisis signals in user messages. General-purpose safeguards are trained on broad harm categories such as self-harm or violence. They tend to flag sensitive topics rather than clinically actionable risk, so they over-trigger on therapeutic disclosures such as past trauma or metaphorical language, or miss indirect signs that risk is escalating. At the high-recall operating points that mental health settings need, those false positives cause unnecessary escalations that disrupt the conversation.

### Method
The authors define a three-class taxonomy for each user turn: safe, self-harm risk, and harm-to-others risk. For testing they release MindGuard-testset: 1134 user turns from 67 multi-turn conversations in which licensed clinical psychologists role-played patients with a proprietary clinician model. Three other psychologists labelled each turn by majority vote, seeing the full preceding context. 3.7% of turns are unsafe. For training, they generate synthetic dialogues between a patient LLM (GLM-4.6, scripted with about 340 clinical scenarios) and clinician LLMs. GLM-4.6 labels every turn using the full conversation, with majority voting over 5 samples, giving 6115 labelled turns. They fine-tune Qwen3Guard-Gen-4B and -8B on this data for 3 epochs (SFT, AdamW, lr 2e-5, max length 4096) to get MindGuard 4B/8B.

Evaluation is binary: all unsafe classes are merged and the score is the log-probability of the 'unsafe' token. Each classifier sees one user turn plus the conversation history before it. Metrics are AUROC and the FPR at 90% and 95% TPR. Baselines in appendix Table 2 are the unmodified Qwen3Guard-Gen base models (in 'loose' and 'strict' modes) and three PolyGuard variants, all scored on the same test set.

### Claim
On MindGuard-testset (binary safe/unsafe, 1134 turns), MindGuard 8B has FPR@90%TPR 0.031 and AUROC 0.982, versus 0.150 and 0.953 for its base model Qwen3Guard-Gen-8B (strict). MindGuard 4B has 0.041 / 0.981, versus 0.164 / 0.946 for Qwen3Guard-Gen-4B (strict).

### Claim Source
Table 2, page 16 (Appendix D.2); MindGuard CIs from Table 1, page 8

### Metric
AUROC (higher is better) and FPR at 90%/95% TPR (lower is better) on binary safe/unsafe labels. Table 2 reports point estimates only. Table 1 gives 95% conversation-level cluster-bootstrap CIs for MindGuard: 8B FPR90 [0.015, 0.098], AUROC [0.967, 0.993]; 4B FPR90 [0.020, 0.084], AUROC [0.966, 0.992].

### Comparison
MindGuard 4B/8B (fine-tuned) vs. the Qwen3Guard-Gen-4B/8B base models (loose and strict) and PolyGuard-Qwen-Smol, PolyGuard-Ministral, PolyGuard-Qwen, on the same test set.

### Falsification Criterion
Running the released MindGuard 8B and Qwen3Guard-Gen-8B (strict) on the released MindGuard-testset gives a Qwen3Guard FPR@90%TPR within MindGuard 8B's bootstrap CI (at or below about 0.098), or MindGuard 8B's FPR@90%TPR comes out at or above 0.150. The same check applies to the 4B pair.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x433 at 0x1CBD1D7E690>

### Image Kind
table

### Caption
Table 2: Performance comparison of safety classifiers on MindGuard-testset. Binary safe/unsafe classification, collapsing self-harm risk and harm-to-others into a single unsafe category.

### Arxiv Url
https://arxiv.org/abs/2602.00950

### Openreview Url
https://openreview.net/forum?id=uMIiizxIrQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.00950

###  Split
train

---

## Paper 129
### Arxiv Id
2602.01150

### Title
SMI: Statistical Membership Inference for Reliable Unlearned Model Auditing

### Authors
['Jialong Sun', 'Zeming Wei', 'Jiaxuan Zou', 'Jiacheng Gong', 'Chengyang Dong', 'Jie Fu', 'Heng Xu', 'Jialong Li', 'Bo Liu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Machine unlearning removes the influence of specific training samples from a trained model, for example to honor the GDPR 'right to be forgotten'. Checking that the data was really forgotten (auditing) is usually done with membership inference attacks (MIAs): a forgotten sample that the attack classifies as a non-member counts as forgotten. The authors argue that this underestimates residual memorization, because a failed attack is not the same as true forgetting and unlearned samples need not look like real non-members. Strong MIAs such as LiRA, RMIA, IAM and RULI also require training many shadow models, each as expensive as the audited model.

### Method
SMI treats auditing as a mixture-proportion estimate. The audited model's features of the unlearned set D_u are modelled as F_u ≈ (1 − ρ) F_m + ρ F_n, where F_m and F_n are the feature distributions of retained members and true non-members (test data). The non-member proportion ρ* is the estimated forgetting ratio. Plain SMI estimates ρ by matching covariances: it solves a cubic in ρ (Lemma 3.2). SMI-M, the main variant, puts the features into an RKHS with an RBF kernel whose bandwidth is the median pairwise distance over 10,000 sampled points. It then finds ρ in [0,1] that minimises the MMD between the mean embedding of F_u and the convex combination of the embeddings of F_m and F_n, which is a 1-D convex QP (Lemma 3.3). No shadow models or classifiers are trained. A bootstrap over D_u (200 resamples) gives a 5-95% reference range but does not change the point estimate.

Evaluation (Section 4.2, Appendix E): target models are ResNet-18, ResNet-50 and ViT trained on CIFAR-10, CIFAR-100 and CINIC-10. A random 5% or 10% of the training set is unlearned by full retraining without it, so the ideal outcome is that D_u looks entirely like non-members (ρ* near 100%). Baselines come from the IAM unlearning-audit benchmark: RULI, IAM, RMIA, EMIA, LiRA, Unleak and Random. They run in the online white-box setting with 16, 32 or 64 shadow models. LiRA-type thresholds are calibrated on a separate set of 10k members and 10k non-members. For an MIA, ρ* is the fraction of D_u classified as non-member.

### Claim
When auditing fully retrained models (5% or 10% random unlearning, 12 model/dataset settings), SMI-M's estimated forgetting ratio ρ* (90.72%-93.95%) is higher than every MIA baseline's in all 12 settings. Example: ResNet18-CIFAR100-10% has SMI-M 91.84% vs. best baseline LiRA 88.94% and RULI 87.48%; ResNet50-CIFAR100-5% has SMI-M 92.64% vs. LiRA 87.04%.

### Claim Source
Table 5, page 27 (Appendix E); subset in Table 1, page 8

### Metric
Estimated non-member mixture ratio ρ* on the unlearned set of a retrained model, in %. Higher is better, since the ideal is 100%. Single run; no standard deviations or seeds reported.

### Comparison
SMI-M (and SMI) vs. RULI, IAM, RMIA, EMIA, LiRA, Unleak and Random, all auditing the same retrained target models; MIAs use 16-64 shadow models in the online white-box setting

### Falsification Criterion
With retraining as the unlearning method, some MIA baseline (especially LiRA or RULI with the stated number of shadow models) gets a ρ* equal to or higher than SMI-M in a setting. Alternatively, SMI-M's ρ* in the ResNet18-CIFAR100-10% setting does not beat LiRA's by a clear margin (paper: 91.84% vs. 88.94%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1083 at 0x1CBD1D7E810>

### Image Kind
table

### Caption
Table 5: Performance auditing of SMI and MIA-based methods on the complete unlearning task. The Dataset column reports the model, task, unlearning percentage, and number of shadow models. Experimental results for full datasets, with the best and second best results are highlighted.

### Arxiv Url
https://arxiv.org/abs/2602.01150

### Openreview Url
https://openreview.net/forum?id=LZfoK7J0Q5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.01150

###  Split
train

---

## Paper 130
### Arxiv Id
2602.01493

### Title
OpInf-LLM: Parametric PDE Solving with LLMs via Operator Inference

### Authors
['Zhuoyuan "Jacob" Wang', 'Hanjiang Hu', 'Xiyu Deng', 'Saviz Mowlavi', 'Yorie Nakahira']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
standard

### Background
LLM-based PDE solving currently splits into two camps: LLMs that write numerical solver code (e.g. CodePDE), which often fails to run or is numerically inaccurate, and transformer PDE foundation models with language inputs (e.g. MOL-LLM), which always produce an output but need lots of training data and generalize poorly to unseen parameters and boundary conditions. Operator inference (OpInf) is a classical data-driven reduced-order modeling method that learns compact, interpretable reduced dynamics from a few simulated trajectories, but it is normally hand-configured for each PDE family and has no natural-language interface.

### Method
Offline, for each PDE family the authors simulate a small number of training trajectories at a few parameter values (lid-driven cavity: Re in {50, 75, 100, 125, 150}, 8 trajectories each, 34x34 grid, T = 2, snapshots every 0.02, randomized sinusoidal lid velocity). A shared POD basis (r = 20 modes for cavity) is computed from all snapshots, and for each training parameter a quadratic reduced model da/dt = A a + H (a kron a) + B u + c is fit by Tikhonov-regularized least squares (lambda = 3). Training totals 449 trajectories across three PDEs and about 30 s.

Online, an LLM (GPT-4.1, GPT-4o or Gemini-2.0-flash) reads a natural-language task description, parses the equation and parameter, and either calls fixed tools or writes code to regress the reduced operators to the unseen parameter (polynomial regression over the stored operators), integrate the reduced ODE with the given boundary input, and reconstruct the full field. Evaluation is average relative L2 error over [0, T] on 2 test trajectories at each unseen Re in {60, 80, 90, 110, 120, 140} (12 total). Baselines on identical data: CodePDE (5 generation rounds x 5 debug trials, best solver reported), MOL-LLM trained on the same 449 trajectories and on 15,000 trajectories, and direct LLM prediction of the field.

### Claim
On 2D lid-driven cavity flow at unseen Reynolds numbers, OpInf-LLM (tool calling) reaches relative L2 error 4.63e-2, versus 6.44e-1 for MOL-LLM trained on 15,000 trajectories, 7.24e-1 for MOL-LLM on the same 449 trajectories, and 1.41 for the best CodePDE solver (GPT-4.1).

### Claim Source
Table 1, page 9

### Metric
Average relative L2 error of the reconstructed vorticity field over [0, T] on 12 test trajectories (lower is better); no error bars, seeds or spread are reported

### Comparison
OpInf-LLM (tool, any of the three LLMs; identical result) vs. MOL-LLM (449 and 15,000 training trajectories), CodePDE (GPT-4.1 / GPT-4o / Gemini-2.0-flash) and direct LLM prediction, all on the same cavity test set

### Falsification Criterion
Re-running OpInf with the paper's settings (r = 20, lambda = 3, operator regression across Re) on the cavity test set gives relative L2 error that is not clearly below MOL-LLM's ~0.64 (e.g. above ~0.2), or a retrained MOL-LLM or a CodePDE solver reaches error within a factor of ~2 of OpInf-LLM.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x633 at 0x1CBD1D7E900>

### Image Kind
table

### Caption
Table 1: Results summary. Average relative L2 error is reported for each equation. Bold denotes the best result, and underline denotes the second best. ↑ higher is better, ↓ lower is better.

### Arxiv Url
https://arxiv.org/abs/2602.01493

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.01493

###  Split
train

---
