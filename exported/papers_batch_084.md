# NeurIPS 2026 Papers — Batch 84

## Paper 831
### Arxiv Id
2610.02330

### Title
Choosing Before Acting: Comparative Value Estimation for Long-Horizon Tool-Use Agents

### Authors
['Yu Li', 'Zheng Zhang', 'Xin Liu', 'shengtian yang', 'Guangfeng Cai', 'Lei Feng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM agents that solve tasks through long sequences of tool calls are hard to train with reinforcement learning, because a final success/failure reward says little about which intermediate tool choice caused the outcome. Step-level rewards help, but getting them usually needs human labels, unstable LLM judgments, or costly extra rollouts in a stateful environment. Logged trajectories also only show the tool that was actually called, never the value of alternatives at the same decision point. The paper asks whether an agent can learn to estimate, before acting, how likely each candidate next tool call is to lead to final task success, and use that estimate to pick tools and to shape RL rewards.

### Method
CITA trains a Comparative Inference Model (CIM) that takes a tool-use context s (query, previous calls and outputs) and a candidate next call a, and outputs a value V(s,a) in [0,1] (estimated probability of final success) and a confidence c(s,a). It uses the LLM backbone as a text encoder, followed by an 8-layer transformer head (hidden 768). It is trained on pairs (s, a_f, a_c, v_f, v_c) from three sources: (1) logged trajectories, where two different next tools observed under the same context get their empirical downstream success rates as labels; (2) a Bayesian simulator over the tool-transition graph, with Beta-sampled node success and edge reliability probabilities, where two continuation paths from a fork are scored by the product of these probabilities; and (3) an LLM that imagines continuations for a factual and an alternative tool and judges success, repeated M times. The loss is BCE on each value, a squared-error loss on the value gap, a consistency term and a confidence-calibration term, trained progressively and with a phase-aware source mixture.

The policy (Qwen2.5-7B or Llama3.1-8B, first SFT'd with LoRA on successful episodes) is then trained with GRPO (group size 6, LoRA rank 64). At each step the policy samples K = 3 candidate tool calls and the frozen CIM executes the one with the highest V*c. The reward is 0.4 x a task-level matching reward + 0.6 x the confidence-weighted mean of CIM values over the executed steps. The same CIM-guided selection is used at inference. Tool F1 compares the generated tool set with the reference trajectory; Task Success Rate (TSR) is judged by GPT-4o from the full trajectory with a fixed prompt.

### Claim
On TOUCAN with a Qwen2.5-7B backbone, CITA reaches 54.23 ± 2.22 TSR and 59.67 ± 1.88 Tool F1, versus 32.68 TSR and 42.74 Tool F1 for the strongest of 11 baselines (ReAct), a gap of about 21.5 TSR and 17 Tool F1 points; CITA is also best on all six benchmark-backbone settings (e.g. Toolathlon/Qwen TSR 47.82 vs. 32.74 for WebDreamer).

### Claim Source
Table 1, page 8 (95% CIs for CITA from Table 8, Appendix J, page 26)

### Metric
Task Success Rate (%, GPT-4o judge) and Tool F1 (%) against reference trajectories, higher is better; ± is an 'estimated 95% confidence interval' reported only for CITA (Table 8); baselines have no error bars; single held-out split (seed 42)

### Comparison
CITA vs. ReAct, ToolChain*, ToolLLM, ToolRL, StepTool, IPR, AWPO, AgentPRM, DyMo, WebDreamer and WKM on the same backbone, held-out split, tool simulator and judge prompt

### Falsification Criterion
Re-running on TOUCAN with Qwen2.5-7B under the same split and judge, CITA's TSR does not exceed the best re-run baseline (at minimum ReAct and a GRPO/ToolRL-style RL baseline on the same SFT model) by more than ~5 points, or Tool F1 by more than ~5 points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x622 at 0x1CBE0099760>

### Image Kind
table

### Caption
Table 1: Main results on three benchmarks. We report Tool F1 (%) and Task Success Rate (TSR, %) with Qwen2.5-7B and Llama3.1-8B as backbone models. The best results are highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2610.02330

### Openreview Url
https://openreview.net/forum?id=TYXZvbmRax

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.02330

###  Split
train

---

## Paper 832
### Arxiv Id
2610.02344

### Title
Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures

### Authors
['José Lucas De Melo Costa', 'Seong Woo Ahn', 'Fabrice Popineau', 'Arpad Rimmel', 'Bich-Liên DOAN']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Joint-Embedding Predictive Architectures (JEPAs) such as I-JEPA learn representations by predicting the embedding of a masked target view from a context view. Because the all-constant solution also minimises the prediction loss, JEPAs can collapse to low-rank embeddings, and the usual safeguards (asymmetric predictor, stop-gradient, EMA teacher) are mostly heuristic. The paper linearises the JEPA gradient flow around the collapsed fixed point and finds that each mode escapes collapse when a ratio µ = γ/σ of a 'drive' term (view alignment) to a 'decay' term (predictor-induced contraction) exceeds 1. A large or poorly initialised predictor increases decay, so the theory suggests starting the predictor near the identity.

### Method
ResidualPred replaces the standard I-JEPA transformer predictor with an identity-biased version: each predictor attention block adds a fixed diagonal logit bias β_init · I (β_init = 10, unchanged across all experiments) before the softmax, Attention(Q,K,V) = Softmax(QK^T/√d + β_init · I) V, so that at initialisation every token attends almost only to itself and the predictor acts close to the identity in token space. Nothing else changes: same loss, optimiser, EMA teacher, masking and encoder; there is no added loss term or per-step cost, and the predictor is trained jointly as usual.

Image protocol (Appendix I.4): I-JEPA with a ViT-Small/4 encoder on CIFAR-10 and CIFAR-100 (64 tokens) and ViT-Small/8 on STL-10 (144 tokens), context retention p_m1 = 0.85, AdamW, 100-epoch cosine schedule, otherwise following the I-JEPA training recipe of Assran et al. (2023). Representations are evaluated with a linear probe on the frozen encoder; seeds: 3 on CIFAR-10 and STL-10, 5 on CIFAR-100.

### Claim
In I-JEPA pretraining for 100 epochs, replacing the standard predictor with ResidualPred raises linear-probe accuracy from 64.55 ± 1.71 to 68.61 ± 0.59 on CIFAR-10 (ViT-S/4, 3 seeds), from 36.83 ± 1.49 to 40.85 ± 0.66 on CIFAR-100 (ViT-S/4, 5 seeds), and from 71.25 ± 1.14 to 75.31 ± 0.78 on STL-10 (ViT-S/8, 3 seeds).

### Claim Source
Table 4 (image columns), page 9; per-seed values in Tables 19 and 20 (Appendix I.4), pages 46-47

### Metric
Linear-probe top-1 test accuracy (%) at epoch 100, higher is better; ± is the standard deviation over seeds (3 seeds for CIFAR-10 and STL-10, 5 for CIFAR-100)

### Comparison
I-JEPA with ResidualPred predictor vs. I-JEPA with the standard transformer predictor, same encoder, data, masking, optimiser, schedule and seeds (matched initial µ and effective rank at epoch 0)

### Falsification Criterion
Re-running I-JEPA with ViT-S/4 on CIFAR-100 (or CIFAR-10) for 100 epochs with ≥3 seeds per arm, ResidualPred's mean linear-probe accuracy is not higher than the standard predictor's by more than the larger of the two seed stds (e.g. a gain under ~1.5 points on CIFAR-100), or the per-seed ranges overlap substantially.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x266 at 0x1CBE00997C0>

### Image Kind
table

### Caption
Table 4: ResidualPred across tabular and image datasets. Linear-probe accuracy (%). More ImageNet results: Appendix I.5, Figure 6c.

### Arxiv Url
https://arxiv.org/abs/2610.02344

### Openreview Url
https://openreview.net/forum?id=VofFK184SY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.02344

###  Split
train

---

## Paper 833
### Arxiv Id
2610.02554

### Title
Test-time Multi-agent Coordination by Decomposed Value Gradient Flow

### Authors
['Dongsu Lee', 'Haoran Xu', 'Amy Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Offline multi-agent RL learns coordinated policies for several agents from a fixed dataset, without collecting new data. Expressive generative policies (diffusion or flow matching) can represent the many coordination modes in such data, but they do not know which modes have high value. Policies trained to maximize a learned Q-function, held back by a fixed regularization coefficient, tend to collapse onto a single mode. When several agents drift at once, this can produce joint actions that never appear in the data and break coordination. The paper asks whether value maximization can be moved from training time to test time, so that the behavioral prior keeps all its modes and samples are only pushed toward high value at deployment.

### Method
SCOUT trains two separate components on the offline data. The first is a per-agent flow-matching behavioral prior (velocity field v_{w_i}(t, o_i, x_t), sampled with 10 Euler steps). The second is a decomposed critic {Q_i(o_i, a_i)}, trained by TD learning on the additive (VDN) target Q_tot = sum_i Q_i, where the next-state actions are produced by the same refinement procedure with L_train steps (particles aggregated by mean for the target, Table 4). No actor is trained to maximize Q.

At test time, each agent independently draws P = 10 action particles from its flow prior. It refines them for L_test steps of a Stein-variational-gradient update: a kernel-smoothed gradient of Q_i plus an RBF repulsion term (adaptive median bandwidth), with step size ε = 0.02, clipping, and temperature α = 1.0. It then executes the particle with the highest Q_i. Setting L_test = 0 reduces to best-of-P sampling from the prior. L_train and L_test are chosen per dataset from a small grid on a held-out split of the offline data (Table 5: Hopper-Medium uses L_train = 2, L_test = 3; Hopper-Medium-Replay uses L_train = 3, L_test = 0). Main baseline: MAC-Flow, which uses the same flow-matching backbone but distills a joint flow into one-step per-agent policies with training-time Q-maximization.

### Claim
On MA-MuJoCo Hopper (3 agents) with the Medium dataset, SCOUT reaches a normalized score of 67.6 ± 8.8, versus 25.8 ± 6.1 for MAC-Flow and 37.0 ± 10.9 for MADiff-D. On Hopper Medium-Replay it reaches 53.0 ± 9.2, versus 29.6 ± 10.9 and 23.4 ± 13.9.

### Claim Source
Table 2, page 9

### Metric
Normalized episode return (higher is better); mean ± two standard deviations over 8 random seeds (per the checklist)

### Comparison
SCOUT vs. MAC-Flow and MADiff-D, both run by the authors with their official implementations on the same MA-MuJoCo datasets (from OMIGA [6]). The other baselines in the table are copied from [10].

### Falsification Criterion
With 8 seeds on Hopper-Medium, SCOUT's mean score is not clearly above both MAC-Flow and MADiff-D (for example, the gap to MAC-Flow is smaller than the combined two-std error bars, or SCOUT lands near 25-37). The same test applies to Hopper-Medium-Replay.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x472 at 0x1CBE00998B0>

### Image Kind
table

### Caption
Table 2: Performance evaluation for MA-MuJoCo. We present a performance comparison across 3 tasks and 12 datasets. The superscript † denotes reported scores from [10]. Dataset abbreviations denote the data quality: E (Expert), M (Medium), M-R (Medium-Replay), and M-E (Medium-Expert).

### Arxiv Url
https://arxiv.org/abs/2610.02554

### Openreview Url
https://openreview.net/forum?id=HRgPovhTAK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.02554

###  Split
train

---

## Paper 834
### Arxiv Id
2610.02795

### Title
Efficient Memory Crystallization for Graph Learning under Non-Stationary Distribution Shifts

### Authors
['Yue Hou', 'Ruomei Liu', 'Yingke Su', 'Wu Junran', 'Ke Xu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
GNNs deployed in practice see test graphs whose distribution drifts continually (new regions of a social network, new time steps of a citation or transaction graph). Continual test-time adaptation updates a pre-trained GNN on each unlabeled target graph in turn without source data, and has to avoid forgetting earlier domains. The most recent graph-specific method, GCAL, replays memory graphs produced by a separately trained generative model (a VGAE), which is costly in time and GPU memory and scales poorly as domains accumulate.

### Method
EMC replaces the generator with a training-free, closed-form memory. For each incoming target graph, node features are propagated K hops (H = Â^K X); nodes are grouped by predicted class into sub-classes, and confidence-weighted aggregation gives compact memory embeddings H' (memory size set to 1% of the graph's nodes). The memory graph structure A' is built by cosine-similarity thresholding of H', and memory features are solved in closed form as X' = (QᵀQ + αL')⁻¹QᵀH' with Q = Â'^K (Dirichlet-energy-regularized reconstruction).

Memory representations evolve across domains by a fixed convex combination with the previous step's memory. The GNN is updated on each target graph by minimizing entropy on the current graph plus β times the KL divergence between current and stored predictions on all past memories. Evaluation follows the GCAL benchmark: pre-train on source domains, adapt sequentially over the remaining domains (Twitch-Explicit, Facebook-100, Elliptic, OGB-Arxiv), and report Average Performance (AP over all domains after the last step), forgetting, wall-clock runtime and peak GPU memory, all on one Tesla V100 32GB.

### Claim
With a GCN backbone, EMC completes continual test-time adaptation far faster and with far less GPU memory than GCAL on all four benchmarks (runtime 74.6 vs. 217.5 s on Twitch, 18.8 vs. 1675.2 s on Facebook, 22.8 vs. 707.2 s on Elliptic, 25.0 vs. 1362.8 s on Arxiv; GPU 855 vs. 11160, 3006 vs. 17108, 189 vs. 5534, 299 vs. 22342 MiB) while matching or exceeding GCAL's AP (55.95 vs. 55.65, 53.10 vs. 52.72, 56.76 vs. 56.57, 19.32 vs. 14.15).

### Claim Source
Table 1, page 7

### Metric
Runtime (s, lower is better) and peak GPU memory (MiB, lower is better), reported without error bars; AP (%, higher is better; ROC-AUC on Twitch, accuracy on Facebook/Arxiv, F1 on Elliptic) as mean ± std over 5 runs

### Comparison
EMC vs. GCAL (and LEBED) under the same continual test-time adaptation protocol, same pre-trained backbone, same hardware

### Falsification Criterion
Running both methods on the same hardware, EMC's runtime or peak GPU memory is not several-fold lower than GCAL's on these datasets, or EMC's AP falls clearly below GCAL's (by more than the run-to-run std).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1322x747 at 0x1CBE0099A90>

### Image Kind
table

### Caption
Table 1: Performance comparison (%, mean ± standard deviation for five runs) on different backbones with comprehensive metrics, Runtime (s) and GPU Memory Usage (MiB). We compare EMC with the most recent 2 baselines from two categories of domain adaptation methods. '↑' indicates higher is better, and '↓' indicates lower is better. 'OOM' implies Out-Of-Memory. The best results are highlighted with bold and the runner-ups are underlined.

### Arxiv Url
https://arxiv.org/abs/2610.02795

### Openreview Url
https://openreview.net/forum?id=nG6LsRFiOk

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.02795

###  Split
train

---

## Paper 835
### Arxiv Id
2610.02902

### Title
LUMOS: Tracing Parametric Knowledge from Training Data to Behavioral Outputs in LLMs

### Authors
['Seoyeon Ye', 'Gayoung Kim', 'Jiyoung Hong', 'Soo Kyung Kim', 'Hyunsoo Cho']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Studies of what an LLM 'knows' usually look only at outputs or internal states and do not check what the model actually saw during training. So they cannot tell memorization from generalization, or missing knowledge from failed retrieval. OLMo 2 publishes its full pretraining corpus, so for each fact you can count how often the model was exposed to it and then relate that count to accuracy, consistency, self-verification and internal probing signals.

### Method
For the factual domain, the authors sample chunks of DCLM, the Wikipedia part of Dolma 1.7, and peS2o. They extract entities (DBpedia for web, OpenAlex Concepts for academic) and count exact-string occurrences across the entire OLMo 2 pretraining mix with an Aho–Corasick automaton. Head entities are the high-frequency entities that account for the top third of the frequency mass. Tail entities are sampled from entities that occur exactly once in the corpus, matched in number to the head group. For each selected chunk, Qwen 2.5 32B generates an entity-grounded 4-option MCQ (CRAFT framework), and a cross-encoder filters the chunks for factual density.

OLMo 2-Instruct 7B, 13B and 32B answer each MCQ with a fixed prompt that asks for a single letter (zero-shot or with 5 fixed examples). Each question gets K = 11 generations: 1 greedy and 10 at temperature 1.0. Accuracy is the mean fraction of the 11 answers that are correct, averaged over questions. Decisional Consistency (DC) is the mean fraction of answers that agree with the most common answer.

### Claim
Under zero-shot MCQ prompting, OLMo 2-Instruct is much more accurate on questions about head (high-frequency) entities than on questions about tail entities that appear exactly once in pretraining: 86.54% vs. 53.64% at 7B, 87.73% vs. 60.92% at 13B, and 92.20% vs. 68.23% at 32B. The gap remains 21–26 points with 5-shot prompting. Tail accuracy still stays well above the 25% chance level.

### Claim Source
Table 3, page 7 (CoT version in Table 9, Appendix D.2, page 21)

### Metric
MCQ accuracy (%), higher is better: the mean over questions of the fraction of 11 generations (1 greedy + 10 at T=1.0) that are correct. Numbers in parentheses are relative ranks across conditions, not errors. No ± reported.

### Comparison
Head-entity questions vs. tail-entity questions (same pipeline, same models and prompts), OLMo 2-Instruct 7B/13B/32B, zero-shot and 5-shot

### Falsification Criterion
Regenerating head/tail MCQs from the OLMo 2 corpus with the same frequency definitions and evaluating OLMo 2-Instruct 7B zero-shot gives a head-minus-tail accuracy gap below ~10 points, or a gap within the bootstrap 95% CI over questions; or tail accuracy is not clearly above 25%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x577 at 0x1CBE0099B80>

### Image Kind
table

### Caption
Table 3: Head vs. Tail evaluation (with Gap) under standard prompting (zero-shot and few-shot).

### Arxiv Url
https://arxiv.org/abs/2610.02902

### Openreview Url
https://openreview.net/forum?id=7FpODsvd1D

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.02902

###  Split
train

---

## Paper 836
### Arxiv Id
2610.03558

### Title
Cephalonauts One: A deep fMRI dataset for decoding naturalistic speech in the human brain

### Authors
['Antoine Collas', 'Louis Jalouzot', 'Géraud Ilinca', 'Corentin Caris', 'Romain Valabregue', 'Ahmed Hassayoune', 'David Gonçalves', 'Madeleine Hueber', 'Thaddée Delebarre', 'Savatovsky Julien', 'Clara Fonteneau', 'Charles Maussion', 'Bertrand Thirion', 'Alexis Thual']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Decoding perceived speech from non-invasive fMRI benefits from subject-specific decoders, and earlier work suggests that decoding accuracy grows mainly with the amount of data recorded per subject. Existing speech fMRI datasets are broad but shallow: Narratives and Le Petit Prince offer about 2 hours per subject, and LeBel et al. offer up to 16 hours for 3 subjects. Cephalonauts One records 30 hours of whole-brain 3T fMRI (TR 520 ms) for each of 3 French-speaking subjects listening to the podcast Les Pieds sur Terre. It is released with aligned text and audio embeddings and a held-out-session retrieval benchmark, and the paper uses it to test whether decoding keeps improving up to 30 hours per subject.

### Method
Each subject has 24 sessions of five 15-minute runs. fMRI is preprocessed with DeepPrep and projected onto fsaverage5 (20,484 vertices); each vertex time series is detrended, z-scored and smoothed with a 4-TR moving average. Stimulus events are placed every 4 TRs (2.08 s). Each event's target is the concatenation of a Qwen3-Embedding-8B embedding of the preceding 20 transcript words (4096-d) and an LCO-Embedding-Omni-7B embedding of the preceding 10 s of audio (3584-d). Each event is paired with the fMRI frame recorded 2.5 s later.

The decoder is a one-hidden-layer MLP (hidden 4096, GELU, dropout 0.5) trained with a CLIP contrastive loss (temperature 0.02) using AdamW (lr 3e-4, wd 3e-4, batch 2048, up to 100 epochs). It uses early stopping on validation Median Relative Rank with patience 5. There are 5 folds: sessions 19-23 each serve as the test session once, the next session in that set is used for validation, and training draws from the remaining 22 sessions. Training size is varied from about 1 h to about 27 h. At test time the predicted embedding must retrieve the true segment among the ~2,000 segments of the held-out session by cosine similarity. The paper reports Median Relative Rank (MRR, chance 0.5), Top-10@2000 (chance ~0.5%) and mean cosine similarity.

### Claim
For each of the 3 subjects, increasing within-subject training data from ~1 h to ~27 h improves held-out-session retrieval: Top-10@2000 rises from about 3.8-6.4% to 22.3-27.3%, Median Relative Rank falls from about 0.11-0.19 to 0.022-0.034, and cosine similarity rises from about 0.075-0.090 to 0.144-0.155. The curves are roughly linear on log-log axes with no clear saturation.

### Claim Source
Figure 3, page 8 (numeric ranges from Section 4.2 text, page 8)

### Metric
Median Relative Rank (lower is better), Top-10@2000 retrieval accuracy in % (higher is better) and mean cosine similarity between predicted and true embeddings (higher is better); error bands are one empirical standard deviation across 5 folds with different held-out test sessions

### Comparison
Same baseline MLP decoder and same held-out test sessions, trained on increasing amounts of subject-specific data (~1.25 h to ~27.5 h), for each of 3 subjects

### Falsification Criterion
Retraining the baseline decoder on the released fsaverage5 data with the concatenated text+audio target, Top-10@2000 at the largest training size is not clearly above the smallest size (e.g. under ~15% for any subject, or the fold-std bands overlap), or performance plateaus between ~12 h and ~27 h (no improvement beyond fold std on any of the three metrics).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x600 at 0x1CBE0099C40>

### Image Kind
figure

### Caption
Figure 3: Speech decoding performance versus training-set size. Test performance is shown versus training hours for each subject, using Median Relative Rank, Top-10@2000, and Cosine Similarity. Lower is better for Median Relative Rank; higher is better for the other metrics. Error bars show one empirical standard deviation across five folds with distinct held-out test sessions. Performance improves with additional subject-specific data, with no clear saturation. Chance level is 0.5 for Median Relative Rank and ~0.5% for Top-10@2000.

### Arxiv Url
https://arxiv.org/abs/2610.03558

### Openreview Url
https://openreview.net/forum?id=jqqDfxmqO5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.03558

###  Split
train

---

## Paper 837
### Arxiv Id
2610.03717

### Title
Less Decoder is More Encoder: Geometric Representation Learning from Novel View Synthesis

### Authors
['Keerthi Kaashyap', 'Dennis Anthony', 'Akshay Krishnan', 'Nhi Nguyen', 'Jeremy Collins', 'James Hays', 'Shreyas Kousik', 'Animesh Garg']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Feed-forward novel view synthesis (NVS) models learn to render unseen views of a scene from a few posed images, which in principle requires 3D reasoning and needs only posed images rather than dense 3D labels. In practice their internal representations transfer poorly to geometric tasks such as correspondence or pose estimation. The authors argue this happens because expressive decoders absorb the spatial reasoning and pixel-space targets push the encoder toward low-level image statistics. If NVS pretraining can be fixed, it would give a self-supervised route to geometric features that today come mostly from 3D-supervised models such as VGGT.

### Method
SNAP takes N reference images (256x256; up to N = 6 during training), turns each into patch features with a frozen DINOv3 ViT-B (layer 11), projects them and processes them jointly with a 16-layer multi-view transformer using full cross-view self-attention and 2D RoPE, with no camera poses given. The output scene tokens Z are the representation. During pretraining, a pose-conditioned decoder (8 blocks alternating PRoPE cross-attention to Z with self-attention among target queries restricted by a BlockNN mask, set to RF = 1, i.e. a per-patch residual MLP) predicts the frozen DINOv3 feature map of a target view from its camera. The loss is L1 on l2-normalised features plus an L1 penalty on spatial finite differences. Training uses RealEstate10K, DL3DV and Co3Dv2 (~117k sequences), 40k steps, batch 256, AdamW, EMA weights for evaluation.

For the claim, features are evaluated without any trained head: each source keypoint's feature is compared with the full target-view feature map and the predicted match is the soft-argmax of the similarity map (temperature 0.02). PCK is reported at thresholds 0.1, 0.2 and 0.3 (normalized image distance), aggregated over multiple random seeds (~2 million pairs in total). Baselines are the frozen DINOv3 ViT-B teacher features and V-JEPA 2.1 ViT-L features under the same protocol. Hypersim is not in SNAP's pretraining data.

### Claim
With training-free soft-argmax matching on frozen features, SNAP reaches PCK@0.1 of 55.35 ± 0.98 on held-out Hypersim, vs. 29.29 ± 0.73 for its frozen DINOv3 ViT-B teacher and 21.45 ± 0.52 for V-JEPA 2.1-L (RealEstate10K: 78.21 vs. 45.83 and 35.85; DL3DV: 58.74 vs. 28.00 and 24.55).

### Claim Source
Table 8, page 19 (appendix D.2); same SNAP/DINOv3 numbers in Table 4, page 17

### Metric
PCK (%) at normalized distance thresholds 0.1/0.2/0.3, higher is better; ± is a confidence interval as reported by the paper ('Values are mean ± CI'); the confidence level and what it is computed over are not specified (results are aggregated over multiple random seeds, ~2 million evaluated pairs in total)

### Comparison
SNAP (ViT-B, DINOv3-based) vs. frozen DINOv3 ViT-B teacher and V-JEPA 2.1 ViT-L, same frozen-feature global soft-argmax protocol (τ = 0.02)

### Falsification Criterion
Under the same protocol on Hypersim (held out), SNAP's PCK@0.1 is not clearly above DINOv3's (e.g. the gap is under ~10 points or the CIs overlap), or V-JEPA 2.1-L matches or exceeds SNAP at PCK@0.1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x263 at 0x1CBE0099C70>

### Image Kind
table

### Caption
Table 8: Point correspondence compared with V-JEPA 2.1. PCK (%) at thresholds 0.1, 0.2 and 0.3 for DINOv3 [15] (ViT-B), SNAP (ViT-B), and V-JEPA 2.1-L [58], using global soft-argmax matching (τ = 0.02). Values are mean ± CI. Hypersim is held out from SNAP's training. Best results are highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2610.03717

### Openreview Url
https://openreview.net/forum?id=PvARuIywdQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.03717

###  Split
train

---

## Paper 838
### Arxiv Id
2610.03799

### Title
StepCAD: Mesh-to-CAD Code Generation via LLM Policy and Geometry-Guided Search

### Authors
['Ghadi Nehme', 'Faez Ahmed']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Mesh-to-CAD reconstruction tries to recover an executable, editable parametric CAD program (here CadQuery Python code) that reproduces a given 3D mesh. This matters for reverse engineering scanned parts, topology-optimized designs and AI-generated meshes. Recent learning-based methods (CAD-Recode, Cadrille, CADEvolve) predict the whole program in one autoregressive pass from a point cloud. Errors in the program structure or in continuous parameters such as extrusion depths and radii are then never corrected, and accuracy drops sharply on complex shapes.

### Method
StepCAD has two stages: a state-conditioned LLM policy (Qwen2.5-Coder-1.5B with Point-MAE geometry tokens, trained on the authors' ARCADE-1.5M dataset) proposes a seed CadQuery program, and a geometry-aware beam search then refines it. The search is training-free and uses only the target mesh and an executable seed program. It visits operations in execution order (beam width K = 2). At each operation it applies four local edits, executes every candidate in CadQuery and keeps the top-K by volumetric IoU against the target mesh. The edits are: (1) continuous refinement, i.e. Gaussian-process Bayesian optimization (6 random initial samples, then 10 iterations of 4 candidates each) of the operation's scalar parameters within +/- min(max(0.2|v|, 0.005), 0.3); (2) sketch modification, which slices the target mesh with the operation's workplane (trimesh.section), simplifies the largest closed loop with Ramer-Douglas-Peucker and refits circles or line/arc sketches; (3) complement cut, which computes the overshoot S(p) minus the mesh with manifold3d, clusters its planar faces and appends the best cut-extrude found by grid search over depths, for up to two rounds; (4) operation skipping, which deletes the operation if that raises IoU. Refinement takes about 66 s per sample.

For the chosen claim, the authors run the search on top of programs produced by the public CAD-Recode checkpoint, without any retraining, on a 1,200-sample subset of CADBench. CADBench pools DeepCAD, Fusion 360, ABC Easy/Medium/Hard, MCB (Mechanical) and Objaverse (Organic). They compare IoU before and after search.

### Claim
Applying StepCAD's training-free, IoU-guided program search to CAD-Recode's output programs on the same 1,200 CADBench samples raises mean IoU from 0.597 to 0.745 (+0.148). The share of samples with IoU >= 0.90 rises from 29.2% to 45.8%.

### Claim Source
Table 10, page 35 (Appendix K.2)

### Metric
Mean volumetric IoU between the executed CAD program and the target mesh (higher is better), plus the percentage of samples above IoU thresholds 0.80/0.90/0.95. Single run; no standard deviations, confidence intervals or seeds are reported.

### Comparison
CAD-Recode public checkpoint output (seed programs) vs. the same programs after StepCAD geometry-aware beam search, on the same 1,200-sample CADBench subset

### Falsification Criterion
Running the described search (beam width 2, the four local edits, IoU ranking) on CAD-Recode outputs for a CADBench sample of comparable size yields a mean IoU gain well below the reported +0.148, for example under +0.07, or leaves the share of samples with IoU >= 0.90 roughly unchanged.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x252 at 0x1CBE0099D60>

### Image Kind
table

### Caption
Table 10: Search applied to CAD-Recode programs on the same 1,200-sample CADBench subset, without retraining.

### Arxiv Url
https://arxiv.org/abs/2610.03799

### Openreview Url
https://openreview.net/forum?id=oLvC2AljNY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.03799

###  Split
train

---

## Paper 839
### Arxiv Id
2610.03939

### Title
TreeWalker: Partial Evaluation for Grouped Tree-Ensemble Inference

### Authors
['Durmus Karatay', 'Richard Newman']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Many applications score a gradient-boosted tree ensemble on groups of rows that share most feature values: discrete-time survival models expand each patient into G time steps, ranking models score every item in a search session, and what-if (scenario) analyses perturb a few inputs of one row. Standard tree inference walks every tree once per row, so the identical constant-feature prefix of each walk is repeated G times. Fast-inference systems such as compiled trees (lleaves, tl2cgen) or QuickScorer cut per-node or per-walk cost but do not exploit this shared structure across the rows of a group.

### Method
TreeWalker applies partial evaluation to grouped inference: features constant across the group are static and the varying features are dynamic. For each tree it walks once per group with a row bitmask. At constant splits it advances in O(1) for all rows. At varying splits it partitions the bitmask into left/right masks, skips empty sides (unsplit shortcut) and recurses. At leaves it adds the leaf value to every active row. The default evaluator precomputes all varying-feature predicate masks once per group (sort plus sweep against deduplicated thresholds); the 'trace' evaluator instead evaluates each varying predicate per active row. It reads standard LightGBM/XGBoost models and leaves training unchanged. The baseline is 'TreeWalker (full walk)': the same 16-byte-node data layout and binary, but each row walks every tree independently, which isolates the algorithmic effect from data-layout effects.

Scenario-analysis benchmark (Appendix F): UCI Default of Credit Card Clients (30,000 rows, 23 numeric features). One LightGBM model (T=500 trees, max depth L=8, num_leaves=255, binary objective, seed 42) is trained, and 2,000 test rows are drawn as base rows. Each base row expands into G variants (variant 0 unperturbed) that multiply k selected features (from credit limit, bill amounts, payment amounts, ordered by gain importance) by log-uniform factors in [0.5, 2] while all other features stay bit-identical. The sweep is k in {1,2,4,8} and G in {4,16,64,128}. Latency is single-threaded, pinned to one core, as the median of per-block medians in a blocked paired protocol. Speedup = full-walk latency / TreeWalker latency. The table also reports the trace-evaluator work ratio W/(G*T*L) and its Corollary 1 prediction (dv+1)/L.

### Claim
On the credit-card scenario-analysis benchmark (LightGBM, T=500, L=8), TreeWalker is faster than the same-layout row-independent full walk in all 16 (k, G) cells on both Intel and Arm. At G=128 the speedup is 15.15x/12.82x/10.32x/8.12x on Intel (9.21x/8.38x/7.37x/6.22x on Arm) for k=1/2/4/8, and speedup rises monotonically with G for every k.

### Claim Source
Table 10 (Appendix F), page 23; G=128 rows also in Table 3, page 9

### Metric
Algorithmic speedup = full-walk latency / TreeWalker latency (higher is better), latency = median of per-block medians in us per scenario set. The table shows no ± values. The paper reports paired-bootstrap 95% intervals with a median half-width of 0.87% (Intel) / 0.98% (Arm) and about 2% at the 95th percentile across the grid. The trace work ratio W/(G*T*L) is a deterministic counter (identical across machines).

### Comparison
TreeWalker (default precompute evaluator) vs. TreeWalker (full walk), the same data layout and binary evaluating rows independently, on the same model, groups, and core

### Falsification Criterion
With the same model and scenario generation, TreeWalker's speedup over a row-independent walk of the same layout is below about 2x at G=128 for any k, fails to rise with G, or TreeWalker is slower than the full walk at G>=16. Separately, the measured trace work ratio at G=128 deviates from (dv+1)/L by much more than the reported 1.7-3.7%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x677 at 0x1CBE0099E50>

### Image Kind
table

### Caption
Table 10: Full scenario-analysis sweep. Speedup is algorithmic speedup over the same-layout full walk. Work ratios are W/(G·T·L) under the trace and default (precompute) evaluators; the trace prediction under this baseline is (dv + 1)/L with L = 8.

### Arxiv Url
https://arxiv.org/abs/2610.03939

### Openreview Url
https://openreview.net/forum?id=gSYbuGjI0V

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.03939

###  Split
train

---

## Paper 840
### Arxiv Id
2610.04157

### Title
Mitigating Over-squashing without Rewiring: A Sheaf Effective Resistance Perspective

### Authors
['André Ribeiro Guimarães', 'Germano Barcelos', 'Amauri Souza', 'Diego Mesquita', 'Ana Luiza Tenorio']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Message-passing graph neural networks compress information from exponentially many nodes into fixed-size vectors (over-squashing), which hurts tasks with long-range dependencies. Over-squashing is usually treated as a property of the graph topology: effective resistance between two nodes bounds how sensitive one node's output is to the other's input, and rewiring methods add or remove edges to reduce it. This paper argues that the bottleneck can instead be reduced by changing the cellular sheaf (learned restriction maps) attached to a fixed graph. It defines a sheaf effective resistance and proves that it bounds the Jacobian sensitivity for flat vector bundles.

### Method
FlatNSD is Neural Sheaf Diffusion restricted to flat vector bundles, written as a message-passing network: each node v gets one learned orthogonal d×d restriction map F_v (built from Householder reflections), and a layer computes h_v^(t+1) = φ_t(h_v^(t), Σ_{u∈N_v} Â_uv ψ_t(h_u^(t))), with ψ_t(h_u) = −F_u h_u up to weight matrices, Â the normalized adjacency, and F_v^T applied in the update. The restriction maps are produced by a small GNN (GCN, GIN or SAGE, giving FlatNSD_GCN / _GIN / _SAGE) on the original graph. The graph is never rewired.

For graph classification on the TUDatasets Enzymes, IMDB, Mutag and Proteins, the authors follow the protocol of Nguyen et al. [2023] and Liang et al. [2025]: GNN-specific hyperparameters are frozen, and only rewiring-related hyperparameters (for the baselines) or sheaf-related hyperparameters (for FlatNSD: stalk dimension d ∈ {2,...,5}, restriction-map GNN type, 1-5 GNN layers) are tuned by grid search. Graph-classification settings (Table 4): 4 layers, 64 hidden channels, dropout 0, learning rate 0.001. Baselines are GCN, GIN and SAGE without rewiring and with SDRF, FOSR, BORF, DR, GTR, LASER and GOKU. The metric is test accuracy.

### Claim
On Enzymes graph classification, FlatNSD_GIN reaches 47.4 ± 1.3% accuracy (FlatNSD_GCN 45.1 ± 1.2, FlatNSD_SAGE 43.8 ± 1.5), above every GCN/GIN/SAGE baseline with or without the seven rewiring methods, the best of which is GIN+LASER at 35.3 ± 1.3% (GIN without rewiring: 33.5 ± 1.3%).

### Claim Source
Figure 4 (a table), page 9

### Metric
Test accuracy (%), higher is better. The paper does not define ±; the protocol it follows (Nguyen et al. 2023) reports 95% confidence intervals over repeated random trials, but this paper does not say so.

### Comparison
FlatNSD (restriction maps learned by GCN, GIN or SAGE) vs. GCN, GIN, SAGE each with no rewiring and with SDRF, FOSR, BORF, DR, GTR, LASER, GOKU, on the same datasets and protocol

### Falsification Criterion
Under the Nguyen et al. (2023) graph-classification protocol on Enzymes, the best FlatNSD variant's mean accuracy is not clearly above the best rewiring baseline (e.g. it is under ~40%, or within the reported ± of GIN+LASER / GIN+NONE), or the gap shrinks to a few points once the baselines get a matching tuning budget.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=677x930 at 0x1CBE0099FD0>

### Image Kind
table

### Caption
Figure 4: Performance of FlatNSD and GCN, GIN, and SAGE with different rewiring methods for both node and graph classification tasks. The method with the highest accuracy is highlighted in bold. DR requires graphs to have at least 3 nodes, but some graphs from Enzymes have only 2.

### Arxiv Url
https://arxiv.org/abs/2610.04157

### Openreview Url
https://openreview.net/forum?id=jCWFiEFBxj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.04157

###  Split
train

---
