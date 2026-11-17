# NeurIPS 2026 Papers — Batch 12

## Paper 111
### Arxiv Id
2601.18842

### Title
GUIGuard-Bench: Toward a General Evaluation for Privacy-Preserving GUI Agents

### Authors
['Yanxi Wang', 'Zhiling Zhang', 'Wenbo Zhou', 'Weiming Zhang', 'Jie Zhang', 'Qiannan Zhu', 'Yu Shi', 'Shuxin Zheng', 'Jiyan He']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
GUI agents send screenshots to remote vision-language models for planning, and those screenshots often contain names, accounts, messages, locations and other private data. Existing visual-privacy datasets use natural photos, and GUI-agent benchmarks measure grounding or task success without privacy labels. Before a local module can mask private content, it has to find it on the screen. GUIGuard-Bench asks how well current VLMs can find and label private regions in real GUI-agent trajectories.

### Method
The benchmark has 241 real GUI-agent trajectories (4,080 screenshots) from Android and PC. Each private region is annotated with a bounding box, its extracted text, a risk level (low/medium/high), one of six semantic privacy categories, and whether it is necessary for the task. 121 trajectories (2,002 screenshots) are public; the other 120 are private and evaluated only by the authors on request. Eight VLMs (Gemini 3 Pro, Claude Sonnet 4.5, GPT-5.1, Grok 4, Qwen3-VL-235B-A22B-Thinking, Doubao-Seed-1.6-Vision, GLM-4.5V, DeepSeek-VL2) each get the screenshot plus a single privacy prompt (Appendix L.1) that defines the taxonomy and output format, and they return privacy regions with text, box and labels.

Three metrics are computed. Binary privacy detection: whether the model correctly says if the screenshot contains any private content. Privacy recall: the fraction of ground-truth privacy elements matched, where a match needs both relaxed text matching (at least 90% character coverage in either direction) and box IoU >= 0.6. Full match: an element counts only if it is matched and its risk, category and task-necessity labels are all correct. Figure 5 reports each metric averaged over the eight models, separately for Android and PC.

### Claim
Averaged over eight VLMs on GUIGuard-Bench, privacy recognition falls sharply from screenshot-level binary detection to element-level recall to strict full match: 89.0% -> 52.9% -> 8.8% on Android and 63.3% -> 13.5% -> 0.6% on PC.

### Claim Source
Figure 5, page 7 (per-model values in Figure 10, page 30)

### Metric
Accuracy / recall in % (higher is better), averaged over 8 models; no error bars, seeds or confidence intervals reported

### Comparison
Binary privacy detection vs. element-level privacy recall vs. strict full-match accuracy, on Android vs. PC screenshots

### Falsification Criterion
With the released prompt and matching rules on the public split, a comparable set of VLMs gets average element recall within about 10 points of binary detection, or full-match accuracy above about 25% on Android, or PC is not clearly below Android on all three metrics.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=572x477 at 0x1CBD1D7D550>

### Image Kind
figure

### Caption
Figure 5: Average privacy-recognition performance on Android and PC, comparing binary privacy detection, privacy recall rate, and strict full-match accuracy.

### Arxiv Url
https://arxiv.org/abs/2601.18842

### Openreview Url
https://openreview.net/forum?id=FnL0OI4r5R

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.18842

###  Split
train

---

## Paper 112
### Arxiv Id
2601.19595

### Title
Intersectional Fairness via Mixed-Integer Optimization

### Authors
['Jiří Němeček', 'Mark Kozdoba', 'Illia Kryvoviaz', 'Tomáš Pevný', 'Jakub Marecek']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Fairness rules such as the EU AI Act require detecting and mitigating bias without saying which definition to use. Most fairness metrics look at one protected attribute at a time, which can hide discrimination against intersections such as 'young women of a given race'. Statistical Parity Subgroup Fairness (SPSF, Kearns et al. 2018) measures the worst subgroup violation, weighted by subgroup size, but finding the most violating subgroup is computationally hard. The standard tool, GerryFair, uses a heuristic auditor, so it can miss the worst subgroup and wrongly certify a classifier as fair.

### Method
The detection task is posed as a mixed-integer linear program (Pyomo model, solved with Gurobi). A subgroup is either a conjunction of binarized protected attribute-value pairs (S_A) or a linear threshold function c^T x >= t over the protected attributes normalized to [0, 1] (S_L, the same class GerryFair uses), with binary membership variables per sample (formulations (3) and (7) in Appendix B). The objective maximizes either SPSF (formulation (5)) or Subgroup Discrepancy between the positively and negatively classified samples (formulation (4)). Theorem 1 shows the two have the same maximizer, so MSD and SPSF find the same subgroup. Linear-subgroup MIO runs are warm-started from the GerryFair solution (when numerically stable) or from a logistic regression.

Setup: five folktables tasks (ACS Income, Public Coverage, Mobility, Employment, Travel Time; 2018 1-year survey, California). Bias is measured in the data itself, i.e. the 'classifier' is the true label h(x_i) = y_i. Each configuration uses 50,000 randomly subsampled points, repeated on 5 random subsamples; the MIO time limit is 10,000 s on a 16-core Xeon Gold 6146 / EPYC 7543. The metric is the SPSF value of the subgroup each method finds; higher means the auditor found more bias.

### Claim
When searching over linear-threshold subgroups for the most SPSF-violating subgroup in the folktables data (50,000-point subsamples), MIO with the SPSF objective finds larger violations than GerryFair: about 0.091 vs. 0.083 on ACS Income, 0.144 vs. 0.135 on ACS Employment and 0.0285 vs. 0.0255 on ACS Travel Time, margins well above the standard deviations across subsamples.

### Claim Source
Figure 2, page 7

### Metric
Discovered SPSF violation P(S)·|P(h=1) − P(h=1|S)| of the found subgroup, higher is better (a stronger auditor). Bars are means over 5 random subsamples, and error bars are standard deviations. Values are read off the plot and are approximate.

### Comparison
MIO (SPSF objective, also SD objective) over linear subgroups S_L vs. GerryFair (SPSF auditor, linear subgroups) on the same subsamples; conjunction-subgroup MIO (SD and SPSF objectives, proven optimal) shown as reference

### Falsification Criterion
On ACS Income, Employment or Travel Time, re-running the detection with the same subsamples (true labels as predictions, 50,000 points, 5 subsamples) gives a GerryFair SPSF violation within one standard deviation of, or above, the MIO linear-subgroup SPSF violation. A second check: MIO with the SD and SPSF objectives over conjunction subgroups returns different SPSF values, which would contradict the equivalence theorem.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x444 at 0x1CBD1D7D5B0>

### Image Kind
figure

### Caption
Figure 2: Mean fairness violation (and standard deviations). In detection, finding the subgroup with more unfairness is better. The bars with slanted lines represent the optimal solutions found over conjunction subgroups (S_A), which are a subset of linear subgroups (S_L), explaining the difference to the other setups. The blue bar with slanted lines to the left corresponds to MSD, and the orange bar to the right corresponds to GerryFair; the rest is our work.

### Arxiv Url
https://arxiv.org/abs/2601.19595

### Openreview Url
https://openreview.net/forum?id=CvEVWYfVb5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.19595

###  Split
train

---

## Paper 113
### Arxiv Id
2601.19831

### Title
Neural Neural Scaling Laws

### Authors
['Michael Hu', 'Jane Pan', 'Ayush Rajesh Jhaveri', 'Nicholas Lourie', 'Kyunghyun Cho']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Scaling laws are used to forecast how a language model will perform before training finishes. Average validation loss follows smooth power laws, but accuracy on individual downstream tasks does not: some tasks improve steadily, some plateau, and some get worse with scale. The usual method maps average validation loss to task accuracy with a fitted logistic curve. This assumes one parametric shape fits every task, and averaging the loss throws away information about how loss is spread across tokens. Better downstream forecasts would help practitioners pick training configurations early and save compute.

### Method
NeuNeu is a 19.5M-parameter network that treats downstream scaling prediction as time-series extrapolation. Its inputs are (a) a vector of 256,000 token-level validation probabilities p = exp(-loss) from the current checkpoint, computed on shard 141 of the WebOrganizer corpus with whitespace tokenization, and (b) the sequence of observed downstream accuracies, each paired with a compute gap. A 4-layer Conv1D encoder turns the probabilities into one embedding. A 6-layer bidirectional transformer reads [CLS; loss embedding; (accuracy, gap) tokens], where the last gap is the query horizon, and the CLS output predicts 5 quantiles trained with pinball loss. The median is the point prediction. Training data are seed-0 DataDecide runs (90M–1B parameters, 24 pretraining corpora excluding C4; 144 runs × 66 tasks), augmented by randomly dropping checkpoints (p = 0.4).

Evaluation uses held-out runs: DataDecide DCLM seed 2, DataDecide C4 runs, Pythia 70M–12B, and OLMo-Hybrid-7B. Neural predictors and LC-PFN see the first 20% of each trajectory's accuracies and are scored by mean absolute error (MAE) on the remaining 80%. Baselines: a logistic loss-to-accuracy law fitted per task (given the ground-truth average loss at each target checkpoint), BNSL (also given the ground-truth loss), LC-PFN (pretrained, not retrained), and two neural ablations: NoLoss (accuracies only) and Average (average validation probability instead of token-level probabilities).

### Claim
Averaged over all held-out evaluation settings and 66 downstream tasks, NeuNeu forecasts the last 80% of accuracy trajectories with 1.99% MAE, compared with 3.56% for per-task logistic scaling laws (even though the logistic laws get the ground-truth average loss), 3.70% for LC-PFN and 3.94% for BNSL. It also beats its own accuracy-only ablation NoLoss (2.11%) with non-overlapping ±2σ error bars.

### Claim Source
Figure 3a, page 6

### Metric
Mean absolute error of predicted accuracy, in percentage points (lower is better). Neural models (NoLoss, Average, NeuNeu) show ±2σ error bars over 5 training seeds; the bar values are not given as numbers. Logistic and BNSL are deterministic fits, and LC-PFN uses one released checkpoint, so those three have no error bars.

### Comparison
NeuNeu vs. Logistic scaling law (main baseline), LC-PFN, BNSL, and the neural ablations NoLoss and Average. All predictors are trained or fitted on the same DataDecide training trajectories and evaluated on the same held-out runs.

### Falsification Criterion
Retraining NeuNeu with the released code and data gives an overall-average MAE that is not clearly below the logistic scaling law (e.g. above about 3%, i.e. less than a ~15% reduction), or not below NoLoss beyond seed variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x436 at 0x1CBD1D7D6A0>

### Image Kind
figure

### Caption
Figure 3: Generalization results for downstream task accuracy prediction. (a) NeuNeu significantly outperforms all other scaling laws at generalizing to new random seeds, pretraining data, and unseen transformer and non-transformer architectures. The gray dashed line denotes mean absolute error (MAE) of always predicting the average accuracy from the training set for each task.

### Arxiv Url
https://arxiv.org/abs/2601.19831

### Openreview Url
https://openreview.net/forum?id=FmoL6zqWpY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.19831

###  Split
train

---

## Paper 114
### Arxiv Id
2601.20251

### Title
Efficient Evaluation of LLM Performance with Statistical Guarantees

### Authors
['Skyler Wu', 'Yash Nair', 'Emmanuel Candes']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Evaluating many LLMs on large benchmark suites is expensive, and practitioners often score a model on a random subset of questions. The authors treat a benchmark as a fixed finite population and ask how to choose a limited number of questions adaptively so that the confidence interval for the model's accuracy on the whole bank is as narrow as possible while keeping valid (asymptotic) frequentist coverage. Organizations usually have historical per-question results for earlier models, which can show which questions are informative; the question is how to use that history without giving up coverage guarantees.

### Method
Factorized Active Querying (FAQ) fits a logistic latent-factor model sigma(u_i^T v_j) to the historical model-by-question 0/1 matrix (AdamW, factor dimension k and weight decay chosen by cross-validation with the 1-SE rule). For a new model, question factors v_j are frozen and the model factor u starts from the mean/covariance of historical model factors, then gets an online Laplace update after each observed label. At each round t, a question is sampled with replacement from a hybrid policy q_t that mixes an oracle-variance-reduction score p_j(1-p_j) with an active-learning score (approximate posterior-variance reduction of the accuracy), with tempering and tau-uniform mixing (Eqs. 3-4). Pro-Active Inference (PAI) estimates accuracy as the average of phi_t = mean_j p_hat_j + (z_It - p_hat_It)/(N_q q_t(I_t)) and forms a Wald CI from a martingale-CLT variance estimate (Eq. 9). FAQ hyperparameters (rho, gamma, beta0, tau) are tuned on historical validation models only.

Data: per-question outcomes for 4.4K Open LLM Leaderboard models on two suites, MMLU-Pro (12,032 questions) and BBH+GPQA+IFEval+MATH+MuSR (9,574 questions). Models are sorted by release date; the first 2.2K are history H (fully observed for this claim) and the next 2.2K are test models. Baselines are design-based AIPW estimators in the benchmark's native order with Bernoulli labelling (uniform), Neyman-style pi proportional to sqrt(p(1-p)), or the Zrnic-Candes pi proportional to min(p, 1-p), using historical per-question mean accuracy as the predictor; the best baseline configuration is chosen post hoc on the test models for each budget. Budgets are 10 evenly spaced values from 2.5% to 25% of the bank. The metric is effective sample size ESS = (sigma_uniform^2 / sigma_method^2) * n_b, plus empirical coverage of 95% CIs, averaged over 2.2K test models x 100 seeds.

### Claim
With fully observed historical data, FAQ's ESS multiplier over uniform sampling is 3.57-5.07 on MMLU-Pro and 3.05-4.26 on BBH+GPQA+IFEval+MATH+MuSR across all 10 budgets, versus at most 2.12 and 2.27 for the best post-hoc-selected baseline, while empirical coverage of FAQ's 95% CIs stays within about 1 point of 95%.

### Claim Source
Figure 2, page 8

### Metric
Effective sample size multiplier relative to uniform sampling (higher is better) and empirical coverage of nominal 95% CIs, averaged over 2.2K test models and 100 seeds; standard errors are reported but are negligible at the plot scale

### Comparison
FAQ vs. the best of the AIPW baselines (Bernoulli/uniform, Neyman, Zrnic-Candes active inference, with or without the historical-mean predictor) selected post hoc per budget, and plain uniform sampling, on the same test models and budgets

### Falsification Criterion
Re-running on the released data with fully observed history, FAQ's ESS multiplier over uniform at most budgets is not clearly above the best baseline's (e.g. below 1.5x the baseline's multiplier), or FAQ's empirical coverage falls clearly below 95% (e.g. under 93%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x813 at 0x1CBD1D7D790>

### Image Kind
figure

### Caption
Figure 2: Evaluating 2.2K LLMs on MMLU-Pro and BBH+GPQA+IFEval+MATH+MuSR with fully-observed historical data. (Top Row) Effective sample size (ESS) vs. budget for FAQ, the strongest baseline per budget (selected post-hoc, favoring baselines), and uniform sampling. Numbers annotate the ESS multiplier relative to uniform sampling. For example, on MMLU-Pro at budget 1500, an ESS multiplier of 5.01 means FAQ matches uniform sampling's CI width at budget 7515 (a 5.01x gain). (Bottom Row) Empirical coverage of the corresponding 95% normal-approximation CIs, averaged over 2.2K test models and 100 seeds. Standard errors are shown, but negligible on the plot scale. Higher ESS and ESS-multiplier values indicate better performance.

### Arxiv Url
https://arxiv.org/abs/2601.20251

### Openreview Url
https://openreview.net/forum?id=kmsvWSZXrM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.20251

###  Split
train

---

## Paper 115
### Arxiv Id
2601.20634

### Title
A Scalable Multi-Task Model for Virtual Sensors

### Authors
['Leon Götz', 'Lars Frederik Peiss', 'Erik Sauer', 'Andreas U Sass', 'Thorsten Bagdonat', 'Stephan Günnemann', 'Leo Schwinn']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Virtual sensors use machine learning to predict a signal (e.g. a temperature or current) from other measured signals, replacing expensive or impractical physical sensors. Current practice trains one application-specific model per virtual sensor with expert-chosen inputs, which does not scale to sensor networks with hundreds of targets and thousands of candidate inputs. Time series foundation models share knowledge across tasks but only forecast signals whose past is in their input, so they cannot produce a new signal, and they are expensive to run. The paper proposes a single multi-task transformer that predicts many virtual sensors, learns which inputs each one needs, and uses that to run cheaply.

### Method
The base model is a causal decoder-only transformer (4 layers, 4 heads, d = 512, patch length 32) over per-signal patch tokens with sin-cos time embeddings and learned variate embeddings for both input signals and virtual sensors. To predict virtual sensor j, a zero 'prototype' token plus its variate embedding v'_j is inserted, and the model forecasts the next 32 steps autoregressively (6 cycles at evaluation), using ground-truth inputs and its own previous predictions for the virtual sensor. Each virtual sensor has a trainable relevance vector r'_j over all M+N signals; the outer product r'_j r'_j^T, duplicated across time, is added as a bias to the attention scores in every layer, so relevance is learned from attention gradients. Training uses teacher forcing, MSE on virtual-sensor outputs only, and a random subset of N_train = 4 of the 16 virtual sensors per iteration.

At inference, relevance vectors are thresholded (r'_thres) so irrelevant signals are masked out completely, which removes their tokens from the sequence (structured sparsity). With sensor selection, only the requested virtual sensors' prototype tokens and the union of their input sets are fed in. On Traffic (862 road-occupancy series, hourly), 16 virtual sensors are chosen randomly (variate IDs 74, 88, 113, 173, 280, 311, 312, 352, 355, 478, 539, 646, 650, 715, 775, 776) and the rest are inputs. Baselines in Table 1: 16 individual LSTMs, 16 individual transformers with the same backbone, and a unified model with progressively added mechanisms. Time and dynamic CUDA peak memory are measured on one Nvidia A6000.

### Claim
On Traffic with 16 virtual sensors, the unified model with sparse learned input sets and sensor selection reaches MSE 0.282, matching 16 individual transformers (0.285) and the dense unified model with variate embeddings (0.275), while cutting inference time from 16.76 ms to 0.87 ms (about 19x) and dynamic peak memory from 0.90 GB to 0.0352 GB (about 26x).

### Claim Source
Table 1, page 6

### Metric
Test MSE on normalized virtual-sensor signals (lower is better), inference time per prediction and dynamic CUDA peak memory (lower is better). Single training seed (2025); no ± in the table. Appendix B Table 7 gives a bootstrapped 95% CI on Traffic MSE of [0.256, 0.289] around 0.272 (the relevance-vector model); timing std is stated as < 2%.

### Comparison
Full unified model (variate embeddings + signal relevance + N_train = 4 + sparse input sets + sensor selection) vs. the same unified model without sparsification/sensor selection, the unified model with variate embeddings only, and 16 individual transformers / LSTMs, all on Traffic

### Falsification Criterion
With the same 16 Traffic virtual sensors, applying the learned sparse input sets and sensor selection either raises MSE beyond the bootstrap CI of the dense unified model (e.g. above ~0.30), or yields less than ~5x reduction in inference time or peak memory relative to the dense unified model on the same GPU.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x452 at 0x1CBD1D7D880>

### Image Kind
table

### Caption
Table 1: Comparison of a simple unified model predicting all 16 virtual sensors, where we subsequently introduce our proposed mechanisms, with 16 individual models predicting a single virtual sensor each. We list MSE, inference time, dynamic CUDA peak memory, and the number of trainable parameters for Traffic and CAN bus datasets.

### Arxiv Url
https://arxiv.org/abs/2601.20634

### Openreview Url
https://openreview.net/forum?id=mxCxGqU9Yz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.20634

###  Split
train

---

## Paper 116
### Arxiv Id
2601.21619

### Title
On the Overscaling Curse of Parallel Thinking: System Efficacy Contradicts Sample Efficiency

### Authors
['Yiming Wang', 'Zhuosheng Zhang', 'Rui Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Parallel thinking (self-consistency) samples N reasoning paths from an LLM and aggregates them, for example by majority vote. In standard evaluation a single global budget N is picked to maximise dataset accuracy. The paper argues that most individual problems reach their best expected accuracy at a much smaller N, so a global budget wastes most of the compute on most samples (the 'overscaling curse'). Existing efficient methods (Adaptive-Consistency, ESC, DSC, DeepConf) adapt the budget during decoding by sampling in small batches and stopping early, which breaks hardware parallelism. The open question is whether deciding the per-sample budget before decoding gives real savings in latency and memory without losing accuracy.

### Method
For each prompt x, the sample-optimal budget N*_x is the smallest N in [1, 128] that maximises the expected majority-vote accuracy A_x(N). A_x(N) is estimated by drawing 256 reference outputs per prompt and subsampling N of them without replacement, repeated up to 1e5 times (Eq. 1-2). LanBo (Latent Budget Predictor) trains one small predictor per decoder layer. Each predictor is a one-hidden-layer MLP (hidden size d/8, ReLU, sigmoid output) that maps the last-token hidden state of the prompt at layer l to N*_x/128, trained with MSE. The training data are 5,000 prompts (2,500 from DeepMath-103K across 10 difficulty levels and 2,500 from WebInstruct-verified across about 10 domains), plus a disjoint validation set of the same size. Hyperparameters: AdamW, lr 1e-3, weight decay 1e-4, batch 128, 300 epochs. At inference the layer predictions are combined with inverse-validation-MSE weights (Eq. 7), and one predictor per model is used for all evaluation datasets.

In the PreAda pipeline, the model encodes x, the predictors output a budget N-hat_x, and N-hat_x samples are then decoded fully in parallel with vLLM and majority-voted. Sampling uses top-k 20, top-p 0.95, temperature 0.6. The baseline STD. is majority voting with the system-optimal global budget N*_D. The decoding-time baselines are AC (max 40), ESC (window 8 / max 64 on MATH500, window 5 / max 40 otherwise), DSC (w=4, k=32, max 40) and online DeepConf (N_init 16, tau 0.95, max 512). Metrics are peak memory per sample and total wall-clock latency (LanBo's predictor training time included), both as ratios to STD., plus accuracy. All results are averaged over 32 runs on A100-80G GPUs.

### Claim
With Qwen2.5-7B and majority voting, LanBo's total latency relative to standard parallel decoding is 0.39-0.74 on all seven datasets (e.g. 0.48 on MATH500, 0.51 on GPQA). Every decoding-time baseline (AC, ESC, DSC, DeepConf) is at 0.96 or above on every dataset. LanBo's accuracy stays within 1.2 points of standard decoding (MATH500 77.49 vs. 78.17; GPQA 38.32 vs. 39.49).

### Claim Source
Table 14, page 37 (Appendix G.1); accuracy std in Table 17, page 38; the Qwen3-4B version is Table 3, page 9

### Metric
delta_T = total latency / STD. latency (lower is better); delta_M = mean peak memory per sample / STD. (lower is better); accuracy (%) of majority vote. All values are means over 32 runs. Std is reported only for accuracy (Table 17, e.g. MATH500 STD. 0.32, LanBo 0.31). No error bars are given for latency or memory.

### Comparison
LanBo (pre-decoding budget prediction) vs. standard parallel decoding with the system-optimal global budget and vs. four decoding-time adaptive methods (AC, ESC, DSC, online DeepConf), same model, sampling settings and hardware.

### Falsification Criterion
Refuted if, with Qwen2.5-7B on any of these datasets (e.g. MATH500 or GPQA), some decoding-time baseline (AC, ESC, DSC, DeepConf) has a latency ratio equal to or lower than LanBo's, or LanBo's latency ratio is not clearly below 1. Also refuted if LanBo's accuracy falls more than about 2 points below standard global-budget majority voting.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x241 at 0x1CBD1D7DA30>

### Image Kind
table

### Caption
Table 14: Empirical Validation of Our LanBo for Efficient Parallel Decoding. This table shows Qwen2.5-7B results. (Shared caption: under each system, real-world efficiency (memory delta_M and latency delta_T, both ratios relative to STD.) and accuracy (Acc.); STD. is standard parallel decoding; each result averaged over 32 runs.)

### Arxiv Url
https://arxiv.org/abs/2601.21619

### Openreview Url
https://openreview.net/forum?id=yLcpYgtJ0Z

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.21619

###  Split
train

---

## Paper 117
### Arxiv Id
2601.21821

### Title
MMFineReason: Closing the Multimodal Reasoning Gap via Open Data-Centric Methods

### Authors
['Honglin Lin', 'Zheng Liu', 'Yun Zhu', 'Chonghan Qin', 'Juekai Lin', 'Xiaoran Shang', 'Conghui He', 'Bin CUI', 'Wentao Zhang', 'Lijun Wu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Open-source vision-language models trail proprietary ones on multimodal reasoning (math diagrams, science figures, visual puzzles), and the authors argue that the main cause is data: open multimodal datasets cover few hard STEM and puzzle domains and lack consistent long chain-of-thought (CoT) annotations. In text-only LLMs, distilling long CoT traces from a strong reasoning teacher into a smaller model has closed much of this gap. The question is whether the same data-centric recipe works for multimodal models, and whether a curated, distilled dataset beats existing open multimodal reasoning datasets of similar or larger size.

### Method
The authors aggregate open multimodal reasoning sources (FineVision subsets, MMR1, BMMR, Euclid30K, GameQA-140K, ViRL39K, VisualWebInstruct, LLaVA-CoT and others), clean and translate the questions, and distill long CoT answers with Qwen3-VL-235B-A22B-Thinking in a <think>...</think><answer>...</answer> format. They drop traces that break the template or are shorter than 100 words, discard or re-generate (with a different seed) repetitive traces (any 50-gram repeated 3 or more times), and discard traces whose final answer disagrees with the ground truth. The result is MMFineReason-1.8M (1,770,926 samples, 5.1B solution tokens). They also release difficulty-filtered subsets: 123K (Qwen3-VL-4B-Thinking pass rate 0 over 4 samples) and 586K (pass rate not equal to 1).

Qwen3-VL-8B-Instruct is fine-tuned with LLaMA-Factory (AdamW, lr 1e-5, cosine schedule, 3 epochs, global batch 32, packing to 32,768 tokens, max image 768x768), then trained with GSPO RL (VeRL) for 300 steps on a 40K subset uniformly sampled from MMFineReason-1.8M and held out from SFT (16 rollouts, batch 256). For the baselines, the authors fine-tune the same Qwen3-VL-8B-Instruct themselves on the MMR1 and HoneyBee SFT datasets. All models are evaluated in VLMEvalKit on 14 benchmarks with greedy decoding, max image 2048x2048, up to 32,768 output tokens, and CompassVerifier as an LLM judge. The headline metric is the unweighted average accuracy.

### Claim
Fine-tuning Qwen3-VL-8B-Instruct on MMFineReason (MFR-8B) gives an average of 75.7 over 14 multimodal benchmarks, versus 67.4 for the same base fine-tuned on MMR1 and 65.1 for HoneyBee, a gap of at least 8.3 points; on MathVision the scores are 67.1 vs. 48.4 and 37.4.

### Claim Source
Table 3, page 13

### Metric
Accuracy (%) per benchmark (higher is better), judged by CompassVerifier, and the unweighted average over 14 benchmarks; greedy decoding, single run, no error bars reported

### Comparison
MFR-8B (Qwen3-VL-8B-Instruct + MMFineReason SFT + GSPO RL) vs. Qwen3-VL-8B-Instruct fine-tuned by the authors on MMR1 and on HoneyBee SFT data (same base, same evaluation)

### Falsification Criterion
When Qwen3-VL-8B-Instruct is fine-tuned on the released MMFineReason-1.8M data (SFT only, reported as 75.0 avg in Table 4) and on MMR1 and HoneyBee with the same recipe, MMFineReason does not win by a clear margin (e.g., the 14-benchmark average gap falls below ~3 points), or its MathVision score is not substantially higher.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1255x638 at 0x1CBD1D7DB80>

### Image Kind
table

### Caption
Table 3: Comparison of MMFineReason (MFR) models with state-of-the-art models on various multimodal benchmarks.

### Arxiv Url
https://arxiv.org/abs/2601.21821

### Openreview Url
https://openreview.net/forum?id=Z3ctdgrbBf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.21821

###  Split
train

---

## Paper 118
### Arxiv Id
2601.21951

### Title
Diffusion Path Samplers via Sequential Monte Carlo

### Authors
['James Matthew Young', 'Paula Cordero-Encinar', 'Sebastian Reich', 'Andrew Duncan', 'O. Deniz Akyildiz']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Sampling from a distribution known only up to a normalising constant underlies Bayesian inference and statistical physics. Annealing-based samplers (AIS, SMC) usually move along a geometric path from a simple base distribution to the target, but this path can distort mode weights and mix poorly. The diffusion path used by diffusion models is better behaved. Following it, however, requires the score of each intermediate marginal, which is intractable. Existing Monte Carlo score estimators (RDMC, SLIPS) rerun MCMC chains at every time step, which is a sequential bottleneck.

### Method
DPSMC simulates a discretised diffusion SDE (OU time-reversal, stochastic-interpolant, or diffusion-annealed Langevin dynamics) along the diffusion path. At each step it estimates the score ∇log µ_t(x) as a weighted average over auxiliary variables Y drawn from the posterior ϱ_{t,x}(y) ∝ N(x; √λ_t y, (1-λ_t)σ²I) π(y). These auxiliary variables are not resampled from scratch at each step. They are carried forward by one SMC sampler: MALA moves with adaptive step size, reverse-kernel incremental weights, and stratified resampling when ESS < 0.5N. The score uses a control-variate test function that mixes the denoising and target score identities with an estimated optimal matrix weight (the MCVSI identity with a matrix schedule, Prop. 3). The base Gaussian variance is σ² = R²d + τ² for the OU variant (as for AIS/SMC) and σ² = E_π[||X||²]/d for DALD and SI. The OU variant starts at a searched λ_0 > 0 with 64 Langevin-within-Langevin initialisation steps.

Target: a Bayesian logistic regression posterior with prior N(w; 0, I) N(b; 0, 2.5²) on Ionosphere (d = 35) and Sonar (d = 61), split 70/10/20 into train/validation/test. Hyperparameters are tuned on validation log-likelihood. Each sampler produces 4096 samples per seed over 10 seeds. Metric: predictive log-likelihood on the test set. All samplers use K = 1024 steps and at most 1.32e5 energy evaluations per sample (RDMC gets about 2x). Baselines are AIS and SMC on the geometric path (128 MALA steps per iteration), RDMC, SLIPS, and parallel tempering (PT).

### Claim
On Bayesian logistic regression with a matched energy-evaluation budget, DPSMC (OU) achieves test predictive log-likelihood -83.73 ± 0.16 on Ionosphere and -108.23 ± 0.07 on Sonar. The best baselines are AIS/SMC at -87.79 ± 0.10 (Ionosphere) and SLIPS at -110.88 ± 0.06 (Sonar), so DPSMC leads by about 4.1 and 2.7 nats respectively.

### Claim Source
Table 1, page 9

### Metric
Test-set predictive log-likelihood (higher is better), mean ± standard error over 10 seeds of 4096 samples each

### Comparison
DPSMC (OU) and DPSMC (DALD) vs. AIS, SMC, RDMC, SLIPS and parallel tempering under the same discretisation (K = 1024) and per-sample energy-evaluation budget

### Falsification Criterion
Using the paper's dataset splits, prior and budget, DPSMC (OU or DALD) does not exceed the best of AIS/SMC/SLIPS by more than a few standard errors on Ionosphere and Sonar test log-likelihood. Equivalently, the gap shrinks from about 2.5-4 nats to within roughly 0.5 nats.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x544 at 0x1CBD1D7DBE0>

### Image Kind
table

### Caption
Table 1: Performance of algorithms on toy targets and Bayesian logistic regression datasets across 10 seeds. Best result is in bold, and second-best is underlined. The second column indicates the number of batched energy evaluations—a metric for measuring runtimes in the regime where hardware capacity exceeds batch size requirements. DPSMC is overall performant while highly parallelisable.

### Arxiv Url
https://arxiv.org/abs/2601.21951

### Openreview Url
https://openreview.net/forum?id=VEHUg2tjj5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.21951

###  Split
train

---

## Paper 119
### Arxiv Id
2601.22947

### Title
Reconsidering Positional Supervision in Masked Diffusion Language Model Training

### Authors
['Mengyu Ye', 'Keito Kudo', 'Ryosuke Takahashi', 'Jun Suzuki']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Masked diffusion language models (MDLMs) such as LLaDA generate text by unmasking many positions in parallel over several denoising steps, and they are trained with a position-wise cross-entropy loss: each masked position must predict exactly the gold token at that position. Non-autoregressive translation, which uses the same parallel-decoder plus position-wise CE setup, has been argued to be sensitive to small positional shifts, and alignment-flexible objectives such as CTC help there. The paper asks whether MDLMs share this sensitivity and whether a CTC-style training objective improves MDLM supervised fine-tuning for open-ended generation.

### Method
Starting from LLaDA-8B-Instruct, the authors fine-tune three LoRA models (rank 128, alpha 32, adapters on q/k/v projections, token embedding and FFN output projection; AdamW, lr 2e-4, 3 epochs, about 36k steps, seed 42) on Magpie-Pro-300K-Filtered restricted to responses of 512 to 1024 tokens (about 291k examples). CE-Only uses the standard MDLM masked cross-entropy SFT loss. Jitter uses the same CE loss on <SLACK>-augmented responses: a special <SLACK> token is inserted at uniformly random response positions, at a ratio s = s_max(1 - t) with s_max = 0.5 that depends on the masking time t. CE + CTC-S uses the same augmented data with loss L = L_CE + 0.1 * L_CTC-S. Here L_CTC-S is a CTC loss in which <SLACK> plays the role of the blank and the collapse map only removes <SLACK> tokens (adjacent duplicates are not merged), computed against the original slack-free response. <SLACK> tokens are removed from outputs after decoding.

All models decode with response length 1024, 512 diffusion steps and LLaDA's low-confidence remasking. They are evaluated on Arena-Hard v2.0 (win rate against the CE-Only model rather than o3), MT-Bench, WildBench and Creative Writing Bench v3, using LLM judges. Significance comes from a paired bootstrap over instance-level score differences (10,000 resamples, 95% CI); the full CIs are in Appendix Table 7.

### Claim
On LLaDA-8B-Instruct SFT, CE + CTC-S scores 4.35 on MT-Bench vs. 3.61 for the Jitter model and 3.44 for CE-Only (paired-bootstrap 95% CI of the difference vs. Jitter: [0.41, 1.08]), and it is also significantly best on Arena-Hard (55.1 vs. 48.4/50.0), Creative Writing v3 (27.7 vs. 25.1/24.6) and WildBench (-4.23 vs. -4.46/-4.53).

### Claim Source
Table 1, page 7 (pairwise CIs in Table 7, page 21)

### Metric
MT-Bench score (higher is better, LLM-judged); also Arena-Hard win rate vs. CE-Only, Creative-Writing-Bench v3 score and WildBench score (higher is better). Arena-Hard ± is the official bootstrapped 95% CI. Significance uses paired-bootstrap 95% CIs over benchmark instances. No variance over training seeds: each model is trained once.

### Comparison
CE + CTC-S vs. Jitter (same <SLACK>-augmented data, CE loss only) and vs. CE-Only (same data, standard CE), all LoRA-fine-tuned from LLaDA-8B-Instruct with identical settings; LLaDA-8B-Instruct itself is shown for reference.

### Falsification Criterion
A reproduction with the same data, LoRA settings and decoding config in which CE + CTC-S does not beat Jitter on MT-Bench (paired-bootstrap CI of the difference includes zero or is negative), or in which the gain disappears when the Jitter/CE-Only baselines are retrained with a different seed.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x388 at 0x1CBD1D7DD90>

### Image Kind
table

### Caption
Table 1: Performance comparison on open-ended text generation benchmarks. For Arena-Hard, we report bootstrapped 95% confidence intervals following the official setting. † and ‡ indicate that CE + CTC-S is significantly better than the CE-Only model and the Jitter model, respectively (paired bootstrap, p < 0.05). Bold indicates the best score in each column.

### Arxiv Url
https://arxiv.org/abs/2601.22947

### Openreview Url
https://openreview.net/forum?id=SoXwBAJ8w9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.22947

###  Split
train

---

## Paper 120
### Arxiv Id
2601.23114

### Title
To See Far, Look Close: Evolutionary Forecasting for Long-term Time Series

### Authors
['Jiaming Ma', 'Siyuan Mu', 'Ruilin Tang', 'Haofeng Ma', 'Qihe Huang', 'Zhengyang Zhou', 'Pengkun Wang', 'Binwu Wang', 'Yang Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In long-term time series forecasting (LTSF), the standard 'Direct Forecasting' (DF) protocol trains a separate model for each evaluation horizon H (96, 192, 336, 720), with the model's output length L set equal to H, because truncating a long-horizon model's output to a shorter horizon is known to work worse. This means retraining for every horizon. Autoregressive rollout of a short-horizon model is usually avoided because of feared error accumulation. The paper asks whether a model trained on a short output horizon and rolled out iteratively can match or beat the horizon-matched DF model.

### Method
Evolutionary Forecasting (EF) trains an ordinary LTSF model with output length L exactly as in DF (MSE loss on the first L future steps, ground-truth inputs only; no scheduled sampling or rollout loss). At test time, to reach horizon H > L, the model is applied K = ceil(H/L) times: each step's input is the last T values of [history, predictions so far], and the predicted blocks are concatenated and truncated to H. When L >= H the output is simply truncated. DF is the special case L = H.

Experiments use the Time-Series-Library codebase with each model's official hyperparameters, Adam, MSE loss, up to 100 epochs with early stopping (patience 10) on validation loss, and standard chronological splits (6:2:2 for ETTh1). Table 2 fixes the input length T = 720 and reports test MSE/MAE for every (L, H) pair in {96, 192, 336, 720}^2 for eight models on ETTh1 and Weather.

### Claim
On ETTh1 with input length T = 720 and evaluation horizon H = 720, a model trained with output horizon L = 96 and rolled out 8 times achieves lower test MSE than the same model trained directly with L = 720: PatchTST 0.455 vs. 0.521 (12.7% lower) and iTransformer 0.476 vs. 0.553 (13.9% lower).

### Claim Source
Table 2, page 6 (full grids for other T and datasets in Tables 4 and 5, Appendix D.1)

### Metric
Test MSE on normalized data (lower is better), MAE also reported; single run per configuration, no ± or seed variation reported

### Comparison
EF (train L = 96, iterative rollout to H = 720) vs. DF (train L = H = 720), same architecture, same T = 720, same data split and training protocol

### Falsification Criterion
Retraining PatchTST and iTransformer on ETTh1 (T = 720) over several seeds, the L = 96 rollout's H = 720 test MSE is not lower than the L = 720 DF model's MSE, or the gap is within seed-to-seed spread.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1383x1372 at 0x1CBD1D7DEB0>

### Image Kind
table

### Caption
Table 2. Performance landscape of ETTh1 and Weather datasets on the (L, H) horizon space. Results under the conventional DF paradigm (L = H) are highlighted in Orange Background. The best performance for a fixed H is denoted in Bold. Δ is the improvement (%) from the best results in to DF's results. The positive improvements are in Blue.

### Arxiv Url
https://arxiv.org/abs/2601.23114

### Openreview Url
https://openreview.net/forum?id=PFfOPbcZCE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.23114

###  Split
train

---
