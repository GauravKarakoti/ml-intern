# NeurIPS 2026 Papers — Batch 59

## Paper 581
### Arxiv Id
2605.30462

### Title
idSCD: Identifying Training Datasets through Semantic Correlation Descriptors

### Authors
['Ionuț Hodoroagă', 'Andrada Gobeajă', 'Marius Leordeanu', 'Elena Burceanu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Auditors increasingly need to know whether a particular dataset was part of a model's training mixture, for licensing, privacy, benchmark contamination and accountability. Existing membership-inference methods work from model outputs (loss, confidence, likelihood ratios) or influence scores, which can fail when different datasets produce similar output behaviour. The paper asks whether a dataset can instead be recognized from the spurious keyword-class correlations it leaves inside a trained classifier.

### Method
For each group of datasets mapped to a shared label set, Pythia-14M is fine-tuned (causal LM for 3 epochs, then sequence classification for 3 epochs, lr 2e-5) on each single dataset (m_i), on all datasets (m_all), and on all-but-one (m_-i). Keywords (up to 5,000 uni/bi/trigrams per model) are extracted with YAKE and pooled into a shared vocabulary. For each model, every keyword is embedded with the model's last-token hidden state, and its cosine similarity to each class vector of the classification head (minus the minimum over classes, the BEE score) fills a keyword-by-class matrix; keywords missing for that model are zero-filled. The flattened matrix is the Semantic Correlation Descriptor (SCD).

The membership score for target dataset D_i in an inspected model is the Pearson correlation between the inspected model's SCD and D_i's standalone SCD (from m_i). Members are m_all, non-members are m_-i; each target contributes one dataset-level observation plus one per class (restricting to that class), and ROC-AUC is computed over these. Baselines RMIA-offline, Attack-P, LiRA-offline (black-box) and SIF (white-box self-influence) use the same protocol, with each model's per-sample membership-score vector in place of the SCD. The medical group is PubMed 200k RCT (12% stratified subsample, 5 rhetorical-role classes) split into 5 topic clusters by TF-IDF + MiniBatch K-Means over whole abstracts.

### Claim
On the medical dataset group (PubMed 200k RCT split into 5 topic clusters, Pythia-14M classifiers), idSCD reaches a dataset-membership ROC-AUC of 0.951 (0.955 ± 0.021 over 5 seeds), whereas RMIA-offline, Attack-P, LiRA-offline and SIF reach only 0.582, 0.566, 0.578 and 0.594 under the same member/non-member protocol.

### Claim Source
Figure 3a, page 9 (multi-seed idSCD result: Table 6, Appendix A.4, page 18)

### Metric
ROC-AUC for separating member (full-mixture model) from non-member (leave-one-dataset-out model) observations, higher is better; baselines single run; idSCD ± is std over 5 seeds (0, 1, 2, 3, 42)

### Comparison
idSCD (Pearson correlation between SCDs) vs. RMIA-offline, Attack-P, LiRA-offline and SIF, each scored by Pearson correlation between per-sample membership-score vectors, on the same trained models

### Falsification Criterion
Re-running the medical-group pipeline, idSCD's ROC-AUC is not clearly above all four baselines (e.g. the gap to the best baseline falls below ~0.1 AUC or within the seed std), or the baselines reach AUC comparable to idSCD under the same protocol.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1111x505 at 0x1CBD1F98890>

### Image Kind
figure

### Caption
Figure 3: SOTA comparison of ROC curves for dataset membership inference. (a-c) show performance on each dataset group, while (d) summarizes the mean and standard deviation (std) across groups. We compare against black-box baselines RMIA, Attack-P, and LiRA, and white-box SIF baseline. We achieve the top performance on the medical and emotion groups, are competitive on NLI, and obtain the highest average performance with lowest std. In contrast, the baselines fluctuate more across groups, suggesting they are more sensitive to non-semantic dataset-specific artifacts.

### Arxiv Url
https://arxiv.org/abs/2605.30462

### Openreview Url
https://openreview.net/forum?id=D59otSencJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.30462

###  Split
train

---

## Paper 582
### Arxiv Id
2605.30861

### Title
Distilling LLM Feedback for Lean Theorem Proving

### Authors
['Gaëtan Narozniak', 'Gérard Biau', 'Remi Munos', 'Ahmad Rammal', 'Pierre Marion']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Post-training LLMs for formal theorem proving usually combines supervised fine-tuning on expert proofs with GRPO reinforcement learning against a verifier such as the Lean compiler. GRPO gives only a sparse, trajectory-level reward, offers no signal when every sample fails, and tends to collapse output diversity onto modes the model already had. Self-distillation methods instead train the model to match, token by token, its own distribution when it is given privileged information in its prompt. This gives an on-policy, dense training signal. This paper uses natural-language feedback from a stronger LLM on the model's own failed attempt as that privileged information.

### Method
Feedback Distillation: the student Qwen3-8B samples one tool-using Lean 4 proof attempt y per LeanWorkbook statement x (up to 8,192 tokens; tools: write a Lean file, compile it, regex-search Mathlib). Claude Opus 4.6 reads x, the full attempt including tool outputs, and the final compiler output, and writes 1-3 'Do X / Don't do X' directives F(y) (prompt in Appendix A.3). The teacher is the same architecture with EMA weights (every 5 steps, mu <- 0.9 mu + 0.1 theta) and re-scores the student's tokens with F(y) in its prompt. The student is trained with the per-token cross-entropy to the teacher's top-25 next-token distribution (equivalent to forward KL), computed only on model-generated tokens. Hyperparameters: lr 1e-5, 128 prompts × 1 sample per step.

Baseline GRPO uses the same model, data, tools and lengths: lr 1e-7, 128 prompts × 5 samples, KL coefficient 0.001, binary reward from the Kimina Lean Server. 'GRPO over FD' takes FD checkpoints at steps 100/200/300/400 and continues with the same GRPO recipe. Training uses 10,000 LeanWorkbook statements. Evaluation uses the 244-problem MiniF2F test split (pass@1) and a 256-statement LeanWorkbook test set. Policy entropy is also tracked. Base Qwen3-8B scores about 2% on MiniF2F in this setup.

### Claim
On Qwen3-8B trained on LeanWorkbook, GRPO initialized from a Feedback Distillation checkpoint reaches about 31% pass@1 on the MiniF2F test set (FD step 300 + ~200 GRPO steps), versus about 23% for GRPO alone after ~520 steps. Throughout training, Feedback Distillation also keeps policy entropy around 0.42-0.45, versus about 0.23-0.28 for GRPO.

### Claim Source
Figure 2, page 5 (numbers 23% vs. 31% also stated in the Contributions, page 3)

### Metric
MiniF2F test pass@1 accuracy (higher is better) and policy entropy, both vs. training step. For GRPO and Claude FD, curves are means over two seeds with shaded bands of ±1 std. The GRPO-over-FD curves show no bands and appear to be single runs.

### Comparison
GRPO over Claude Feedback Distillation (checkpoints at steps 100-400) vs. GRPO from the base model vs. Claude Feedback Distillation alone, all Qwen3-8B with identical data, tools and evaluation

### Falsification Criterion
With matched data and steps, GRPO from an FD checkpoint does not beat GRPO alone on MiniF2F pass@1 by clearly more than the seed spread (e.g. the gap is under ~3 points or reverses), or FD's policy entropy is not clearly above GRPO's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x1022 at 0x1CBD1F98A40>

### Image Kind
figure

### Caption
Figure 2: Overview on Qwen3-8B. LeanWorkbook test accuracy, train accuracy, policy entropy, and MiniF2F test accuracy for Claude Feedback Distillation, GRPO, and GRPO initialized from Feedback Distillation checkpoints at 100, 200, 300 and 400 steps. Curves are means over two seeds for GRPO and Claude Feedback Distillation, and shaded bands span ±1 standard deviation. GRPO over Feedback Distillation reaches the highest accuracy, suggesting that Feedback Distillation provides a good initialization for GRPO.

### Arxiv Url
https://arxiv.org/abs/2605.30861

### Openreview Url
https://openreview.net/forum?id=FnkxYxDDDG

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.30861

###  Split
train

---

## Paper 583
### Arxiv Id
2605.30865

### Title
GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring

### Authors
['Zechen Li', 'Keerthana Natarajan', 'Weizhi Zhang', 'Simon Lee', 'Yuwei Zhang', 'Max Xu', 'Menglian Zhou', 'Zeinab Esmaeilpour', 'Flora Salim', 'Mark Malhotra', 'Lindsey Sunden', 'Shwetak Patel', 'Yuzhe Yang', 'Ahmed Metwally']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Continuous glucose monitors (CGMs) record glucose every 5 or 15 minutes for days or weeks, and these traces are used to predict metabolic phenotypes such as diabetes risk, insulin resistance and beta-cell dysfunction. Clinical labels are expensive and cohorts are small (tens of subjects), so self-supervised CGM foundation models that produce frozen embeddings usable with a simple linear classifier are attractive. Existing time-series and CGM foundation models usually encode a glucose trace as a single interpolated sequence and model slow trends and short excursions only implicitly.

### Method
GlucoFM aligns each 24-hour CGM window to a 288-point 5-minute grid with an observation mask (no interpolation). A learnable causal, mask-aware Gaussian filter (bandwidth 2 to 12 grid steps, initialized at 6) splits the signal into a slow 'state' stream and a residual 'event' stream. Each is tokenized into 24 one-hour patches with mask-aware features (waveform, trend difference and patch mean/std for state; residual waveform and rate-of-change values plus their mean/std for event), fused into 128-d tokens with circular time-of-day features, and encoded by a 3-layer Transformer (4 heads, FFN 256; 0.72M trainable parameters). Pretraining uses two JEPA-style latent losses with an EMA target encoder: masked contextual prediction (50-60% of patches masked, SmoothL1 in latent space) and next-patch state/event transition prediction, each with weight 1.0, plus CGM-aware augmentations (baseline wander, compression drops, decimation to 15-min, dropout blocks). It is pretrained for 120 epochs on 109,066 hours from 477 subjects (Wear-CGM, ShanghaiT2DM, Stanford, BIG IDEAs, Colas).

Evaluation is frozen linear probing: embeddings of non-overlapping 24-hour windows (mean-pooled over patches) are fed to an L2 logistic regression (scikit-learn, lbfgs, max_iter 1000) on 14 task-dataset pairs across four downstream cohorts (CGMacros, ShanghaiT2DM, Stanford, Hall), using 10 repeats of 5-fold subject-grouped cross-validation with identical splits for all methods. CGM-JEPA is retrained by the authors on the same pretraining corpus with its official configuration (linear interpolation, 3-layer Transformer, hidden 96, mask ratio 0.25, 101 epochs). Per repeat/fold the 14 scores are macro-averaged, and the paired GlucoFM minus comparator differences (n = 50) are tested with the Nadeau-Bengio corrected repeated-CV t-test, with Holm adjustment.

### Claim
Under frozen linear probing with 10x5-fold subject-grouped CV over 14 CGM phenotype task-dataset pairs, GlucoFM achieves a task-averaged PR-AUC of 58.8 vs. 54.7 for CGM-JEPA pretrained on the same corpus, a paired gain of +4.11 points (Nadeau-Bengio 95% CI [2.40, 5.81], Holm p < 0.001); ROC-AUC is 66.7 vs. 62.4 (+4.34, CI [2.26, 6.41]).

### Claim Source
Table 10, page 30 (summary of Table 3, page 8; per-task mean ± std in Table 9, page 29)

### Metric
Task-averaged PR-AUC (higher is better), macro-averaged over 14 task-dataset evaluations; Δ is GlucoFM minus comparator in percentage points with a Nadeau-Bengio corrected 95% CI over 50 paired repeat/fold differences. Per-task ± in Table 9 is std across repeated folds.

### Comparison
GlucoFM vs. CGM-JEPA (strongest same-corpus retrained CGM baseline in PR-AUC) under identical frozen-encoder logistic-regression probing and identical subject splits; CGMformer (external checkpoint) also reported.

### Falsification Criterion
With both encoders pretrained on the same corpus and probed on the same splits, the task-averaged PR-AUC gain of GlucoFM over CGM-JEPA is not positive, or its corrected 95% CI includes zero.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1347x438 at 0x1CBD1F98B90>

### Image Kind
table

### Caption
Table 10 | Paired task-averaged linear-probing comparisons. Differences are GlucoFM minus the comparator in percentage points. CIs and p-values use the Nadeau–Bengio correction; Holm adjustment is applied across the six model–metric comparisons.

### Arxiv Url
https://arxiv.org/abs/2605.30865

### Openreview Url
https://openreview.net/forum?id=SxWZ7KJ3KP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.30865

###  Split
train

---

## Paper 584
### Arxiv Id
2605.31061

### Title
STEP: Learning STructured Embeddings for Progressive Time Series

### Authors
['Lucas Thil', 'Jesse Read', 'Rim Kaddah', 'Guillaume Doquet']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Prognostics and health management tries to estimate how far a machine (for example a turbofan engine) has degraded and how many cycles remain before failure (remaining useful life, RUL) from noisy multi-sensor time series. Supervised deep RUL regressors are accurate but their latent spaces are hard to inspect, and they need RUL-style targets. Hand-crafted health indicators are transparent but rigid. The question is whether a self-supervised representation, trained without a RUL regression target, can encode degradation state well enough that a simple head on frozen features predicts RUL competitively, especially on the multi-operating-condition C-MAPSS subsets where operating regime masks degradation.

### Method
STEP trains an encoder (input projection, 4-layer 8-head transformer with d_model=32, average pooling, MLP to a latent z) plus a small MLP decoder on sliding windows (w=10) of min-max normalized sensors (per-regime z-score first on FD002/FD004; setting columns not given to the encoder). The loss is L = 1.0*L_recon + 1.0*L_trip + lambda3*L_proto. L_trip is a cosine triplet loss (margin 1.0): positives come from the same unit within 20 cycles of the anchor; negatives are random windows from a different coarse remaining-life band (>125, 75-125, 30-75, <=30 cycles). L_proto pulls the first 8 and last 8 windows of each training unit toward the fixed basis vectors e1 and e2; lambda3 starts at 0.1 and decays by 0.95 per epoch to a floor of 0.05. Training: AdamW, lr 1e-3 with cosine decay, weight decay 0.01, batch 256, 100 epochs, no early stopping. No RUL regression target is used.

The encoder is then frozen and a RUL head is fit on its features (standardized z, compass angle theta and radius r, and a progression score): either a transformer head (Adam, lr 1e-3, batch 32, 20 epochs) or ordinary least squares (LR). Baselines use the same backbone, windows, features and heads but a different training objective: reconstruction only (AE) or SoftCLT (its own augmentation-based soft contrastive objective). Evaluation is RUL RMSE on the standard C-MAPSS test units, mean +/- std over 5 seeds.

### Claim
On C-MAPSS FD002, the same frozen backbone trained with the STEP objective gives RUL RMSE 11.57 +/- 0.34 (transformer head, z=32) and 11.44 +/- 0.04 (linear head, z=32), versus 19.73 +/- 1.25 (transformer head) and 16.85 +/- 0.53 (linear head) for SoftCLT at z=32, and 18.13 +/- 0.21 for the reconstruction-only AE at z=32 (transformer head; Table 1 reports no linear-head AE row).

### Claim Source
Table 1, page 7

### Metric
RUL RMSE on the C-MAPSS FD002 test set (lower is better), mean +/- std over 5 seeds

### Comparison
STEP vs. SoftCLT and reconstruction-only AE, same transformer backbone, windows, features and RUL heads (transformer or linear), z=32

### Falsification Criterion
With matched backbone, features and heads on FD002, the STEP-trained encoder does not beat the best SoftCLT or AE configuration by more than a few RMSE points (e.g. STEP above ~14 RMSE, or the gap to the best baseline is within the seed std).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x919 at 0x1CBD1F98BF0>

### Image Kind
table

### Caption
Table 1: RUL RMSE on C-MAPSS (lower is better). HI marks methods that also provide health indicators. I-GLIDE derives them from data deemed healthy, whereas STEP maps the full trajectory from start to end of life. Top: published results as reported by their authors, typically single or best runs. Bottom: the same backbone trained with different objectives, frozen, with a transformer (Tr.) or linear (LR.) head, mean ± std over 5 seeds. Bold marks the best mean per subset. SoftCLT rows use the same backbone, features and heads as STEP, scored through a latent-to-head bridge that reproduces the published Tr.STEP values to within 0.4 RMSE. PHM08 scores and all SoftCLT latent sizes are in Appendix Tables 9 and 13.

### Arxiv Url
https://arxiv.org/abs/2605.31061

### Openreview Url
https://openreview.net/forum?id=8oUdUwcYqg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.31061

###  Split
train

---

## Paper 585
### Arxiv Id
2605.31433

### Title
SCOPE: Self-Play via Co-Evolving Policies for Open-Ended Tasks

### Authors
['Wai-Chung Kwan', 'Aryo Gema', 'Joshua O Leang', 'Pasquale Minervini']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Self-play has let language models improve without human data, but existing methods need answers that can be checked by a rule (string match, numerical equality, code execution). Open-ended tasks such as deep research, long-form QA, planning and writing have no single correct answer. Rubric-based RL can train on them, but current approaches rely on curated prompts, frontier-model rubrics or frontier-model judges. The paper asks whether a model can improve on open-ended tasks through self-play alone, with its own frozen copy writing the rubrics and grading the answers.

### Method
SCOPE initialises three roles from one instruction-tuned base model M0. The Challenger reads a Wikipedia document (and can search) and writes an open-ended task (long-form QA, summarisation, planning or writing). The Solver answers the task through up to several retrieval calls without seeing the source document. The Judge is a frozen M0. It applies quality gates (the task is grounded in the document and names identifiable entities), writes task-specific rubrics from the source document, and grades Solver answers as the fraction of rubric criteria met. Each iteration first trains the Challenger with GRPO, rewarding tasks on which the previous Solver's mean rubric score is near 0.5. It then trains the Solver with GRPO on Challenger tasks whose mean score falls in [0.2, 0.8]. The Solver reward is the rubric score times a cosine length penalty, plus format and search bonuses. Training runs 3 iterations of 20 GRPO steps per role (lr 1e-6, group size 8, KL 1e-3, verl on 6 H100s).

The baseline GRPO_data trains the same base model with GRPO on DR Tulu's ~9K curated open-ended prompts (SearchArena/OpenScholar plus RaR prompts with frontier-model rubrics), graded by the same base-model Judge. Both are evaluated on eight open-ended benchmarks (DRB-RACE, ResearchRubrics, ResearchQA, SQA-CS-V2, ResearchPlanGen, HealthBench, WildBench, Arena-Hard creative writing; benchmarks with more than 1,000 items are subsampled to 1,000). Evaluation allows up to 5 search turns, uses a 24,576-token context, and scores answers with gpt-5.4-mini as judge.

### Claim
With no curated prompts, SCOPE after 3 self-play iterations matches GRPO trained on ~9K curated prompts on the eight-benchmark open-ended average: 34.8 vs. 33.4 (Qwen2.5-7B-Instruct), 43.1 vs. 41.5 (Qwen3-8B) and 38.5 vs. 39.0 (OLMo-3-7B-Instruct), up from base scores of 24.4, 37.7 and 30.7.

### Claim Source
Table 2, page 6

### Metric
Average score over eight open-ended benchmarks graded by gpt-5.4-mini (higher is better); single run, no seeds, standard deviations or confidence intervals reported

### Comparison
SCOPE iter3 (self-generated tasks and rubrics) vs. GRPO_data (same base model, same base-model judge, ~9K curated prompts), with the untrained base model for reference, on Qwen2.5-7B-Instruct, Qwen3-8B and OLMo-3-7B-Instruct

### Falsification Criterion
Under the paper's evaluation protocol, SCOPE iter3 falls clearly below GRPO_data on the open-ended average (e.g. by more than ~2 points, larger than any gap the paper reports) on the tested backbone, or SCOPE's gain over the base model largely disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x658 at 0x1CBD1F98DA0>

### Image Kind
table

### Caption
Table 2: Open-ended benchmark results. Average scores improve monotonically across iterations for all three models. Though fully data-free, SCOPE is comparable to GRPO_data overall while improving creative writing where GRPO_data regresses. SCOPE gains +5.4 to +10.4 points by iter-3, with the largest improvements on Deep Research and Scholarly QA. Best score in bold.

### Arxiv Url
https://arxiv.org/abs/2605.31433

### Openreview Url
https://openreview.net/forum?id=zNtmWDi0vX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.31433

###  Split
train

---

## Paper 586
### Arxiv Id
2605.31494

### Title
Consolidating Rewarded Perturbations for LLM Post-Training

### Authors
['Zheyu Zhang', 'Shuo Yang', 'Gjergji Kasneci']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
RandOpt (Gan and Isola, 2026) showed that post-training can be done in weight space without gradients: sample thousands of Gaussian perturbations of a pretrained LLM, score each on a small support set, and majority-vote the top-K perturbed models at inference. With K=50 this matches PPO and GRPO at equal training compute, but it costs 50 forward passes per test example and does not extend cleanly to free-form outputs. Keeping only the single best perturbation (K=1) is cheap at inference but gives much smaller gains. The open question is whether the rewarded population can be folded into one set of weights that keeps a large part of the ensemble's gain.

### Method
For each model-task pair, CoRP samples N=500 Gaussian perturbations Δ_i = σ_i ξ_i of the base weights θ0 (σ drawn uniformly from {5e-4, 1e-3, 2e-3}) and scores each by task reward on support data. The first 200 training examples are split into folds A (75), B (75) and P (50). Using rewards on A only, CoRP keeps the top-q reward quantile, forms reward-tilted softmax weights exp(β r_i) and a provisional direction m(1) (reward-weighted mean). It then reweights each elite perturbation by exp(β r_i + γ_a z(a_i) − γ_d z(d_i)), where a_i is cosine alignment with m(1) and d_i the squared norm of the component orthogonal to m(1) (z = standardisation over the elite set, γ_a = γ_d = 1), and sets θ̂ = θ0 + η Δ̄/‖Δ̄‖ · ‖Δ‖ (Eq. 10). No gradient passes through the LLM.

Candidates over a grid of q ∈ {0.5, 0.7, 0.9}, β ∈ {0.5,...,50} are ranked on A by a fixes-minus-2×regressions score and must pass a held-out gate on B (positive score and positive lower confidence bound on accuracy change); the step multiplier α ∈ {0.5,...,16} is then picked on P. CoRP abstains (returns θ0) if nothing passes. After an accepted update it iterates with local, covariance-shaped perturbations around the new center under the same gate. The baseline RandOpt K=1 uses N=5000 perturbations and deploys the single highest-reward one; evaluation follows the RandOpt protocol on the original test set.

### Claim
On Countdown with Qwen2.5-1.5B-Instruct, the single CoRP-consolidated model (N=500 perturbations) reaches 26.2 ± 0.7% test accuracy, versus 9.1 ± 0.3% for RandOpt K=1 (best single perturbation out of N=5000) and 6.7% for the base model, both at one forward pass per test example.

### Claim Source
Table 1, page 6

### Metric
Test-set accuracy (%) under strict evaluation, higher is better; ± is std over 3 independent runs, each resampling the perturbation population and re-running the full selection procedure

### Comparison
CoRP (one consolidated update, N=500) vs. RandOpt K=1 (best single perturbation, N=5000), same model, task, prompts, reward and evaluation scripts; base model, PPO, GRPO and RandOpt K=50 shown for reference

### Falsification Criterion
With the same model, task and protocol, CoRP's Countdown test accuracy does not exceed RandOpt K=1 by a clear margin (e.g. the gap shrinks below ~5 points or within run-to-run std), or CoRP abstains or regresses to near the 6.7% base accuracy across runs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x1072 at 0x1CBD1F98E00>

### Image Kind
table

### Caption
Table 1: Comparison to post-training baselines. We report test-set accuracy, except for MBPP where we report pass@1. Blue marks the overall best result when it is achieved by optimization-based methods. Green marks the best perturbation-based method.

### Arxiv Url
https://arxiv.org/abs/2605.31494

### Openreview Url
https://openreview.net/forum?id=L9ncjOTwgM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.31494

###  Split
train

---

## Paper 587
### Arxiv Id
2605.31572

### Title
nuReasoning: A Reasoning-Centric Dataset and Benchmark for Long-Tail Autonomous Driving

### Authors
['Zhiyu Huang', 'Johnson Liu', 'Rui Song', 'Zewei Zhou', 'Ruining Yang', 'Yun Zhang', 'Tianhui Cai', 'Hanyin Zhang', 'Mingxuan Gao', 'Valeria Xu', 'Jiali Chen', 'Yishan Shen', 'Yiluan Guo', 'Tony Qi', 'Jiaqi Ma']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
End-to-end driving models are mostly trained to imitate expert trajectories, which may not generalize to rare long-tail scenarios (work zones, emergency vehicles, animals on the road) that need scene understanding and reasoning. Vision-language-action (VLA) models promise reasoning, but existing driving datasets either evaluate question answering without planning, or contain routine driving with little reasoning supervision. nuReasoning is a 20K-clip (about 105 hours) real-world long-tail dataset from Motional fleet logs with multi-camera images, LiDAR, HD maps, object boxes, and human-verified spatial, decision, and counterfactual reasoning annotations. Its benchmark evaluates both VLM question answering and trajectory planning, so it can test whether reasoning supervision improves driving itself.

### Method
nuVLA is a Qwen3-VL-2B-Instruct backbone (fine-tuned with LoRA, rank 32) plus a flow-matching Diffusion Transformer action expert (12 layers, hidden 512). Inputs are 8 surround camera views at t=0 and t=-1 s (448x448) and a prompt with the mission command. The action expert cross-attends to the prompt-side last-layer VLM hidden states and also gets ego dynamics and ego history; it predicts a 5 s, 10-waypoint ego trajectory. Training jointly minimizes the language loss on reasoning-target text and the flow-matching action loss (lambda = 1), for 10 epochs, effective batch 64, lr 5e-5 (VLM) and 1e-4 (action expert). Reasoning generation is disabled at inference, so reasoning supervision only shapes the backbone features.

The controlled variants share architecture, training clip pool, planning targets, optimizer and inference, and differ only in which reasoning text supervises the VLM: none (planning only), spatial (S), decision (D), counterfactual (CF), and combinations. Planning is scored open-loop on the 1K-clip private test split with the nuReasoning Planning Score, NPS = s_NC * s_DA * (0.3 s_EP + 0.2 s_Comf + 0.5 s_HL), from no-at-fault collision, drivable-area compliance, ego progress, comfort, and human-likeness, on a 0-100 scale.

### Claim
On the nuReasoning test set, nuVLA trained with spatial + decision + counterfactual reasoning supervision reaches NPS 72.86 ± 0.07 versus 64.52 ± 0.31 for the identical planning-only nuVLA (+8.34), and every reasoning-supervised variant (S 70.18, D 71.51, S+D 71.19, D+CF 72.33) also beats planning-only by more than 5 points.

### Claim Source
Table S8 (Appendix F.4), page 32; single-seed version in Table 4, page 9

### Metric
nuReasoning Planning Score (NPS, 0-100, higher is better), open-loop over a 5 s horizon; mean ± std over 3 training seeds

### Comparison
nuVLA with reasoning supervision (S, D, D+CF, S+D, S+D+CF) vs. the same nuVLA with planning supervision only, same architecture, data pool and training protocol

### Falsification Criterion
Retrained under the same protocol, the S+D+CF nuVLA's NPS does not exceed the planning-only nuVLA by clearly more than the seed std (e.g. the gap shrinks to around 1-2 NPS or reverses).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x294 at 0x1CBD1F98FB0>

### Image Kind
table

### Caption
Table S8: nuVLA planning ablation across three random seeds (mean ± standard deviation). All variants receive planning supervision; Comf denotes comfort.

### Arxiv Url
https://arxiv.org/abs/2605.31572

### Openreview Url
https://openreview.net/forum?id=WDTaPI01Fw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.31572

###  Split
train

---

## Paper 588
### Arxiv Id
2606.00066

### Title
DUET: Unified Dual-Space Emotion Control for Diffusion and Flow-Matching Driven Text-to-Speech

### Authors
['Xu Zhang', 'Longbing Cao', 'zhangkai wu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion and flow-matching text-to-speech (TTS) models produce natural speech but usually have no explicit emotion control. Emotional TTS systems typically get it by retraining on large emotion-labelled corpora with a fixed set of emotions. A training-free way to make a frozen, pretrained TTS model speak in a target emotion would avoid that retraining and could be reused across backbones. The paper reports that emotion is linearly decodable from the hidden states of such frozen models and nearly orthogonal to speaker identity, and builds a plug-in emotion controller on top of that finding.

### Method
DUET works at inference time on a frozen backbone. (1) Probing: linear probes trained on mean-pooled hidden states at each denoiser layer pick the most emotion-discriminative layer l*. For text-only backbones such as GradTTS, the probe is trained on hidden states captured while generating, labelled by emotion2vec. (2) Hidden-state steering: the steering direction d_e is the normalized class-centroid difference (target emotion minus neutral) plus β times the top-k right singular vectors of the probe weights with the centroid direction projected out. At every denoising step, h* = h + λ·(d_e/||d_e||)·||h|| is applied per frame at layer l*.

(3) Mel-space guidance: at each step, the clean-mel estimate x̂0 is moved against the normalized gradient of an emotion2vec cross-entropy loss, backpropagated through a differentiable Vocos vocoder. The step is scaled by η·w(t)·||x̂0||, where w(t) is a cosine bump centred on t_peak, and is capped by a trust region γ||x̂0||. The sampler then continues from the refined estimate. Evaluation uses the ESD, CREMA-D and IEMOCAP test splits with the targets angry, happy and sad. Accuracy is the share of utterances classified as the target emotion, averaged over two SER models (HuBERT-large and WavLM-large, each fine-tuned per dataset) that are not used inside DUET, and over three runs.

### Claim
On the ESD test set (target emotions angry/happy/sad), frozen GradTTS with DUET reaches 75.5% average emotion accuracy, measured by two held-out SER models, versus 46.8% for the strongest supervised emotional TTS baseline (Qwen3-TTS) and 41.3% for CosyVoice2. All are scored on the same test set by the same SER models.

### Claim Source
Table 1, page 6

### Metric
Emotion accuracy (%, higher is better): fraction of generated utterances classified as the target emotion, macro-averaged over HuBERT-large and WavLM-large SER models; Avg is the mean over angry/happy/sad. Values are means over three runs; no ± is reported.

### Comparison
DUET plugged into frozen GradTTS (no retraining) vs. 10 emotion-supervised TTS systems (Qwen3-TTS, CosyVoice2, EmoVoice, Chatterbox, ChatTTS, IndexTTS2, OpenAudio, EmoSphere++, EmotiVoice, EmoKnob) on the same ESD test sentences and evaluators

### Falsification Criterion
Using the same SER evaluation on ESD, GradTTS+DUET's average accuracy over angry/happy/sad does not clearly exceed Qwen3-TTS's (e.g. the gap is under ~10 points or reverses), or the gain is largely already present in unsteered GradTTS output.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1322x747 at 0x1CBD1F990D0>

### Image Kind
table

### Caption
Table 1: Comparison of emotion accuracy between DUET plugged into different frozen backbones without retraining and 10 emotional TTS baselines, all trained with emotion supervision on emotional corpora. We report per-class accuracy on angry, happy, and sad, the three emotions common to all datasets, enabling consistent comparison while exposing per-class imbalance. The average accuracy (Avg) summarizes overall performance for ranking. All values are mean accuracy (%, ↑) across two independent SER models. Red: exceeds the best baseline in that column. †: uses a reference speech with neutral emotion at inference.

### Arxiv Url
https://arxiv.org/abs/2606.00066

### Openreview Url
https://openreview.net/forum?id=H6xBJ7xXPy

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.00066

###  Split
train

---

## Paper 589
### Arxiv Id
2606.00384

### Title
VESTA: Visual Exploration with Statistical Tool Agents

### Authors
['William Rudman', 'Abhishek Rajan Divekar', 'Kanishk Jain', 'Sebastian Joseph', 'Stella Offner', 'Matt Lease', 'Kyle Mahowald', 'Greg Durrett', 'Junyi Jessy Li']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Fitting a quantitative model to data (choosing a distribution family or a Gaussian-process kernel and its parameters) is a central and still largely manual step in scientific workflows. Recent LLM agents automate 'Box's loop' of proposing, fitting and critiquing probabilistic programs, but they struggle on harder, non-standard or domain-specific data. VESTA lets a vision-language model write and reuse diagnostic plotting/statistics tools while it refines PyMC models, and the paper introduces the DAWN benchmark (synthetic distribution-fitting and time-series tasks in Easy, Hard and Astro splits) to evaluate it.

### Method
VESTA is a loop over N = 5 iterations with p = 3 proposals per step. A VLM first looks at a line plot of the time series and proposes 3 PyMC models; each is fitted with MCMC and the best by AIC is kept. In each later iteration a tool manager either selects a tool from a per-run registry or writes a new Python diagnostic tool (registry starts with only 'generate_new_tool'; new tools persist within the run), the tool is run on the data and current model, and a VLM critic sees the tool output (usually a multi-panel plot) plus a running summary and proposes 3 revised PyMC models; the best by AIC is kept. The critic can stop early with a COMPLETE token. 'VESTA-Dynamic' is this dynamic-tool variant; 'VESTA-None' has no tools and 'VESTA-Expert' uses a fixed expert toolkit. The same LLM is used in every role (GPT-5.4-mini with low reasoning effort, Claude Sonnet 4.6 with 1024 thinking tokens, or Kimi K2.5).

Baseline Box-LM (Li et al. 2024) is Box's loop with an LLM: it proposes PyMC models, scores them by ELPD-LOO and an LLM critic summarizes fits into hypotheses for the next round, also with N = 5. The Astro time-series split has 50 synthetic chirp signals y(t) = A(t) sin(2π(f0 t + ½βt²)) + noise, 600 points each, with f0 ~ U(0.3, 2.5), β ~ U(0.2, 1.0), A ~ U(0.7, 1.8), σ ~ U(0.07, 0.15); 10 of the 50 have an exponentially decaying amplitude. The metric is ELPD-LOO of the final PyMC model computed with ArviZ on a sliding-window 25% subsample of the series; significance is a one-sided z-test on ΔELPD with SE = sqrt(SE_VESTA² + SE_baseline²), Holm-corrected over 54 tests.

### Claim
On the DAWN Astro (gravitational-wave chirp) time-series split, VESTA-Dynamic achieves higher ELPD-LOO than Box-LM by 133 nats with GPT-5.4-mini, 111 nats with Claude Sonnet 4.6 and 126 nats with Kimi K2.5, each significant at Holm-corrected p < 0.001.

### Claim Source
Table 6, page 19 (Appendix D.3); means also in Table 8, page 20 and Figure 4 (bottom), page 8

### Metric
ΔELPD-LOO = ELPD_VESTA − ELPD_Box-LM in nats (higher favours VESTA). No seeds/repeats; significance from a one-sided z-test using ArviZ LOO standard errors, Holm-corrected over 54 comparisons. Figure 4 error bars are ±1 SE of the mean over problems.

### Comparison
VESTA-Dynamic (VLM with self-written, reusable diagnostic tools) vs. Box-LM, same LLM backbone, same 50 Astro chirp series, N = 5 iterations each

### Falsification Criterion
Re-running both systems with the same backbone on the 50 Astro chirp series (or a freshly generated set from the stated parameter ranges), VESTA-Dynamic's ELPD-LOO advantage over Box-LM is not significant (one-sided z-test, p ≥ 0.05) or is much smaller than ~100 nats.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x438 at 0x1CBD1F99130>

### Image Kind
table

### Caption
Table 6: Time-series modelling: ∆ELPD = ELPD_Vesta − ELPD_baseline, in nats (positive favours VESTA). Stars are Holm-corrected p-values from the one-sided z-test: * p < 0.05, ** p < 0.01, *** p < 0.001. Significant wins in bold.

### Arxiv Url
https://arxiv.org/abs/2606.00384

### Openreview Url
https://openreview.net/forum?id=akBqLVEMrj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.00384

###  Split
train

---

## Paper 590
### Arxiv Id
2606.00537

### Title
PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking

### Authors
['Junnan Nie', 'Jiayi Li', 'Jiachen Zhang', 'Junyi Lao', 'Chenghao Liu', 'Tianle Zhang', 'Songfang Huang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Vision-language-action and diffusion robot policies often predict a chunk of future actions (here 50 steps) per query, but at deployment someone still has to choose how many of those actions to execute before re-observing and querying the policy again (the execution horizon). This is usually fixed to a constant H. A short H reacts quickly but breaks up coherent motions; a long H keeps motions smooth but runs open-loop on stale observations. The paper shows that success varies non-monotonically with H and that the best H differs between tasks, so no single fixed horizon is a reliable default.

### Method
PACE is a training-free rule that picks the execution horizon from each predicted chunk. For each arm, it computes the joint-space speed profile of the chunk (v_j = f_s ||q_{j+1} - q_j||_2, f_s = 50 Hz, arm joints only, gripper excluded) and smooths it with a Savitzky–Golay filter (window 11, order 3). It finds local minima at least 10 steps apart. A valley r is accepted if its contrast min(m(r) - v_1, m(r) - v_r) is at least a task threshold δ_T, where m(r) is the maximum smoothed speed up to r. δ_T is the 5th percentile of segment contrasts computed the same way on the task's 50 training demonstrations, with no evaluation rollouts or success labels. The robot executes up to the earliest accepted valley across both arms, or the full H_max = 50 actions if no valley is accepted, then re-queries the policy.

Evaluation: 50 RoboTwin2.0 bimanual tasks (demo_clean). For each task, π0.5 is fine-tuned on 50 demonstrations with prediction horizon L = 50 (30k steps, AdamW, batch 32). All execution schemes use the same checkpoint. The baselines are fixed H ∈ {5, 25, 50}, AutoHorizon (attention-based horizon), and a bimanual joint-space adaptation of AAC (action entropy over 20 sampled chunks). Each task-method pair is run with evaluation seeds 0, 1 and 2, three batches of 100 episodes each (900 episodes). The overall score is the equal-weight mean success over the 50 tasks.

### Claim
On all 50 RoboTwin2.0 tasks with the same task-specific π0.5 checkpoints, PACE reaches a 64.20% (seed SD 0.88) mean success rate, versus 57.80% (SD 1.49) for the best fixed horizon H = 25, 59.07% (SD 0.56) for AAC and 59.03% (SD 0.53) for AutoHorizon.

### Claim Source
Table 7, page 15 (Appendix B.1.2); summarized in Table 1, page 5, and Table 3, page 7

### Metric
Task success rate (%), higher is better, equal-weight mean over 50 tasks; ± is the sample SD of the three seed-level overall success rates (same checkpoint across seeds, so evaluation variability only). The paper also reports paired-bootstrap 95% CIs on the gain: +6.40 [+4.21, +8.86] vs. H = 25, +5.13 [+3.22, +7.10] vs. AAC, +5.18 [+3.62, +6.78] vs. AutoHorizon.

### Comparison
PACE vs. fixed execution horizons H = 5, 25, 50, AutoHorizon and AAC, all using the same π0.5 checkpoint per task and differing only in the test-time execution rule

### Falsification Criterion
With the released checkpoints and the same protocol, PACE's 50-task mean success is not clearly above the best of fixed H = 25, AAC and AutoHorizon, e.g. the gain over the best baseline falls below about 2 points or within seed SD. On a smaller subset of tasks, PACE fails to beat the best of fixed H = 5/25/50 on average.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1688 at 0x1CBD1F99220>

### Image Kind
table

### Caption
Table 7: Results on all 50 RoboTwin2.0 tasks. Success rates (%). Bold marks the highest mean in each row. The final rows report the mean and sample SD of the three seed-level overall success rates.

### Arxiv Url
https://arxiv.org/abs/2606.00537

### Openreview Url
https://openreview.net/forum?id=mjYg599A94

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.00537

###  Split
train

---
