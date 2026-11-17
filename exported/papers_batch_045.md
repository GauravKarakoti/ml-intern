# NeurIPS 2026 Papers — Batch 45

## Paper 441
### Arxiv Id
2605.14350

### Title
Distributionally Robust Multi-Task Reinforcement Learning via Adaptive Task Sampling

### Authors
['Nicholas Corrado', 'Wenyuan Huang', 'Josiah Hanna']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multi-task reinforcement learning trains one policy to solve several tasks at once. In practice agents learn easy tasks quickly and hard tasks slowly. Prior work mostly blames conflicting task gradients and proposes gradient manipulation or special architectures. This paper argues that a separate cause is imbalanced data allocation: standard training gives every task the same number of environment interactions, which is too much for easy tasks and too little for hard ones. Curriculum methods that start with easy tasks can make this worse when tasks do not transfer to one another.

### Method
DRATS (Distributionally Robust Adaptive Task Sampling) frames multi-task RL as reaching a reference return on every task and minimizes the worst-case return gap g_i = max(J_i^ref - J_i, 0) through a KL-regularized minimax objective over the task-sampling distribution q. In each iteration the rollout buffer is filled by sampling tasks from q; Monte Carlo returns per task give normalized gaps g_i = (J_i^ref - J_i)/(J_i^ref - J_i^rand); q is updated by exponentiated-gradient (mirror) ascent on E_q[g] - (1/eta) KL(q || uniform), then projected so every task keeps probability at least epsilon; the policy is updated with PPO. In MuJoCo6, J_i^ref is the maximum observed return on task i.

MuJoCo6 is a 6-task benchmark (Swimmer, Hopper, HalfCheetah, Walker2d, Ant, Humanoid, all v4) with a one-hot task ID appended to the state, a multi-head MLP (256,256,256) with separate actor and critic, per-task observation/value normalization and per-task advantage normalization for all methods, built on CleanRL PPO (lr 1e-4, batch 48000 x 4 envs, 16 epochs, 32 minibatches, entropy 0.01), 100M total timesteps. Baselines use the same mirror-ascent update and minimum probability epsilon = 1/(4k): Uniform; Learning Progress (priority |J_t - J_{t-1}|; Appendix G text says results are reported for eta = 12, Table 2 lists eta = 8); Learning Potential (PLR-style GAE L1 value loss, eta = 8); Hard First (SMT, K = 3, thresholds in Table 3). DRATS uses eta = 4; all mirror-ascent methods use step size alpha = 0.5 eta. The metric is the per-task min-max normalized return averaged over the 6 tasks.

### Claim
On the 6-task MuJoCo6 benchmark after 100M timesteps of PPO, DRATS reaches a mean normalized aggregate return of about 0.66, above Learning Potential (~0.57), Hard First (~0.53), Uniform (~0.46) and Learning Progress (~0.46), with non-overlapping 95% bootstrap CIs over 20 seeds; the gain comes mainly from DRATS being the only method to solve Ant.

### Claim Source
Figure 1a, page 7

### Metric
Mean normalized return aggregated over the 6 tasks (per-task (J - J_min)/(J_max - J_min)), higher is better; shaded regions are 95% bootstrap confidence intervals over 20 seeds; values below are read off the plot and approximate

### Comparison
DRATS vs. Uniform, Learning Progress, Learning Potential (PLR-style) and Hard First (SMT) task sampling, all with the same PPO hyperparameters, network and per-task normalization

### Falsification Criterion
Re-running MuJoCo6 for 100M timesteps with multiple seeds, DRATS's final aggregate normalized return is not clearly above Learning Potential's (e.g. the gap is under ~0.04 or the 95% CIs overlap), or DRATS does not make substantially more progress on Ant than the baselines.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x472 at 0x1CBD1EDEF00>

### Image Kind
figure

### Caption
Figure 1: Mean normalized return aggregated over tasks in each benchmark. Shaded regions denote 95% bootstrap confidence intervals. Panels: (a) MuJoCo (20 seeds), (b) MT10 (20 seeds), (c) MT50 (10 seeds).

### Arxiv Url
https://arxiv.org/abs/2605.14350

### Openreview Url
https://openreview.net/forum?id=QAK203jC3u

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14350

###  Split
train

---

## Paper 442
### Arxiv Id
2605.14364

### Title
MoRe: Modular Representations for Principled Continual Representation Learning on Sequential Data

### Authors
['Jiaqi Sun', 'Boyang Sun', 'Rasmy M. H.', 'Xiangchen Song', 'Kun Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Continual representation learning asks how an encoder can absorb new data batches that each show only part of the underlying process without overwriting what it learned earlier (catastrophic forgetting). Most continual-learning methods decide what to keep and what to update with heuristics such as regularizers, replay or task-specific parameter isolation. The paper argues that if a representation splits into identifiable modules, ordered from fundamental to specific by time-delayed dependencies in sequential data, then reuse and expansion decisions can follow from the data itself.

### Method
Data follow a latent process in which layers of latent factors have within-layer dependencies and only time-delayed cross-layer effects from fundamental to specific layers, mixed into observations by an invertible map. In the synthetic adaptation study, data1 has two active factors (z1, z2) seen through a random linear mixing into 8 observed dimensions, and data2 follows one of seven transition scenarios (C1 no shift; C2 add z3, z4; C3 replace with z3, z4; C4*/C5* keep z1 or z2 and add z3, z4; C6/C7 keep one factor). A linear encoder is first fit on data1.

Adaptation to data2 (linear instantiation, Appendix C) projects the new data into the old coordinate basis, scores each old module for self-consistency (autocorrelation and absence of leakage into other modules' transition residuals), adds new coordinates from the top singular vectors of the reconstruction residual orthogonal to the old basis, and trains Hard Concrete gates on old and new modules, a learnable alignment matrix T (initialized to identity and regularized toward it) applied to the frozen old encoder, a new encoder and new transition blocks. The loss is the change-of-variables likelihood plus alignment, L0 gate and L1 transition penalties (lr 5e-3, 2,000 epochs, T = 50,000 time steps, noise scale 0.1). Forgetting is old-factor MCC before adaptation minus after.

### Claim
In the synthetic linear transition scenarios C1-C6, full MoRe keeps forgetting (drop in old-factor MCC) within about -0.04 to +0.05, whereas MoRe without the alignment matrix T forgets about 0.12-0.17 in every scenario (paper: '~0.15 across all cases'), and plain fine-tuning forgets about 0.18 on the selective scenario C4* versus about 0.02 for MoRe.

### Claim Source
Figure 3(a) right panel ('Stability'), page 8; scenario definitions in Table 4 (Appendix E.3), page 23

### Metric
forgetting = MCC_old(before) - MCC_old(after adaptation), lower is better, negative means backward transfer; error bars shown but not defined (seed count for the final runs not stated; 3 seeds were used for hyperparameter search)

### Comparison
MoRe vs. MoRe without T (ablation) vs. fine-tuning the data1 encoder on data2

### Falsification Criterion
With T removed, forgetting is not consistently higher than full MoRe's by clearly more than the seed spread across C1-C6, or full MoRe's forgetting exceeds about 0.1 in any scenario, or fine-tuning does not forget substantially more than MoRe on C4*.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1097x375 at 0x1CBD1EDF020>

### Image Kind
figure

### Caption
Figure 3: Plasticity, stability compared with baselines and gate decision accuracy

### Arxiv Url
https://arxiv.org/abs/2605.14364

### Openreview Url
https://openreview.net/forum?id=mXmO7UBPWK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14364

###  Split
train

---

## Paper 443
### Arxiv Id
2605.14494

### Title
Learning Scenario Reduction for Two-Stage Robust Optimization with Discrete Uncertainty

### Authors
['TIANJUE LIN', 'Jianan Zhou', 'Jieyi Bi', 'Yaoxin Wu', 'Wen Song', 'Zhiguang Cao', 'Jie Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Two-stage robust optimization (2RO) picks a first-stage decision that minimizes cost under the worst case of a set of scenarios, after a recourse decision is made once the scenario is revealed. When the uncertainty set is a finite list of scenarios and the decisions are integers, the exact deterministic-equivalent MILP grows linearly with the number of scenarios and quickly becomes expensive. Scenario reduction solves the problem on a small subset of k scenarios instead. Existing reduction methods mostly look only at the scenario values (clustering, cost sums, geometric covering) and ignore the feasible region and recourse structure, so the scenarios they keep may not be the ones that drive the robust objective.

### Method
PRISE is a greedy lookahead oracle: starting from an empty set, at each step it solves the reduced 2RO MILP with each remaining candidate scenario added and keeps the scenario that most increases the reduced objective V(R). This costs O(K·|Ξ|) MILP solves per instance. NeurPRISE imitates it: each scenario's MILP is encoded as a constraint-variable bipartite graph by a GNN and mean-pooled; a Transformer encoder mixes the scenario embeddings; a multi-head decoder scores each scenario against the mean instance embedding. Training uses a KL loss between the softmax of the logits and a temperature softmax of log(1+gain) targets from PRISE (gain is 0 for unselected scenarios). At test time the top-k scored scenarios are kept and the reduced 2RO MILP is solved exactly with Gurobi.

Evaluation uses Selection (SEL-20-50: 20 items, 50 scenarios, select exactly ⌊n/2⌋=10 items split between a binary first stage and a binary recourse stage; first-stage and per-scenario second-stage item costs drawn uniformly from {1,...,100}), with 2,500 generated instances split 80/10/10 (250 test instances). The metric is regret: the full-scenario cost of the reduced problem's optimal first-stage decision relative to the exact full-scenario optimum, in percent. Baselines, all run on the same instances: Random, K-means, MaxSum (top-k scenarios by cost sum), SOR (optimal scenario reduction of Goerigk and Khosravi), GK-RF (random-forest scenario-relevance classifier trained on CCG labels) and Neur2RO (k-agnostic).

### Claim
On SEL-20-50 (250 test instances), NeurPRISE reaches mean regret 0.79% at k=4 and 0.42% at k=6 (5-seed means 0.83±0.07 and 0.52±0.06), versus 1.74% and 1.16% for the best non-oracle baseline GK-RF and 2.47% and 1.96% for MaxSum.

### Claim Source
Table 1, page 7 (seed variance: Table 13, page 22)

### Metric
Mean regret (%) over the test instances, lower is better. Table 1 is a single training seed (42) with no error bars; Table 13 gives NeurPRISE mean ± std over 5 training seeds. No variance is reported for the baselines.

### Comparison
NeurPRISE vs. GK-RF, MaxSum, SOR, K-means, Random (and the PRISE oracle as a reference) at reduction budgets k=4 and k=6 on small Selection instances

### Falsification Criterion
With a retrained NeurPRISE on SEL-20-50, regret at k=4 or k=6 is not clearly below GK-RF's (e.g., NeurPRISE ≥ ~1.5% at k=4 or ≥ ~1.0% at k=6), or a re-run GK-RF/MaxSum matches NeurPRISE within the NeurPRISE seed std.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x769 at 0x1CBD1EDF080>

### Image Kind
table

### Caption
Table 1: Performance comparison on small-scale instances (250 test instances). A dash (-) denotes a k-agnostic method with identical results across budgets.

### Arxiv Url
https://arxiv.org/abs/2605.14494

### Openreview Url
https://openreview.net/forum?id=z2LE8XaW7F

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14494

###  Split
train

---

## Paper 444
### Arxiv Id
2605.14607

### Title
ViMU: Benchmarking Video Metaphorical Understanding

### Authors
['Qi Li', 'Xinchao Wang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Most video understanding benchmarks test literal perception: objects, actions, and temporal relations. Many online videos (memes, short clips) carry a second layer of meaning (irony, mockery, innuendo, political or identity signals) that depends on editing, audio, on-screen text and cultural context. ViMU asks whether multimodal LLMs can recover this subtext without the question hinting at what to look for, and whether strength on general video understanding carries over to this kind of interpretation.

### Method
ViMU has 588 videos from YouTube, Bilibili and TikTok with 2,352 questions over four tasks: open-ended interpretation (OE, scored 0-9 by an LLM judge with a rubric of core intent, implicit signal, target, and hallucination and literal-only penalties, rescaled to %), and three multi-select multiple-choice tasks with five options each: evidence grounding (EG: audio tone, editing pattern, frames, transcript, visible text), rhetoric mechanism identification (RM: five macro categories grouping 14 fine-grained mechanisms), and social value signal identification (SV: five macro categories). Annotations were produced by GPT-5.4 from uniformly sampled frames plus ASR transcripts, iteratively refined (up to K=3 rounds), and reviewed by 5 human experts.

Sixteen MLLMs are evaluated zero-shot (API models via OpenRouter) with uniformly sampled frames plus the ASR transcript, using the prompts in Appendix A.1/G. Main-table RM and SV use the unguided prompt. Multiple-choice scoring is strict: any wrong option selected gives 0, otherwise the score is |P ∩ G|/|G|. Scores are averaged over questions and reported as percentages.

### Claim
On ViMU, GPT-5.2 has the highest open-ended interpretation score (73.15 vs 65.27 for o4-mini) but on rhetoric mechanism identification scores only 16.55, about half of o4-mini's 33.21 (and below Grok-4.1-Fast at 34.91), so general interpretation ability does not carry over to identifying rhetorical mechanisms.

### Claim Source
Table 1, page 7

### Metric
Percentage score (higher is better). OE: LLM-judge rubric score rescaled to %. RM: strict set-based score (0 if any wrong option is selected, else fraction of gold options selected), averaged over 588 questions. Single run; no error bars or seeds reported.

### Comparison
GPT-5.2 vs o4-mini (both OpenAI, same prompts and frame sampling) on OE and RM; Grok-4.1-Fast and Gemini-3-Flash-Preview as further RM reference points.

### Falsification Criterion
Re-running GPT-5.2 and o4-mini on ViMU RM with the paper's unguided prompt and scoring rule gives a gap smaller than ~5 points or reversed, or GPT-5.2 no longer beats o4-mini on OE.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x811 at 0x1CBD1EDF230>

### Image Kind
table

### Caption
Table 1: Main results on ViMU across open-ended interpretation (OE), evidence grounding (EG), rhetoric mechanisms identification (RM), and social value signal identification (SV). All values are percentage scores (%). SSU-Avg denotes the average of the two structured subtext understanding tasks, RM and SV. All-Avg denotes the average across all four tasks. Green shades mark the top-3 models in each metric column, and purple shades mark the bottom-3 models.

### Arxiv Url
https://arxiv.org/abs/2605.14607

### Openreview Url
https://openreview.net/forum?id=y9AFeAdA6a

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14607

###  Split
train

---

## Paper 445
### Arxiv Id
2605.14847

### Title
SR-Prominence: A Crowdsourced Protocol and Dataset Suite for Perceptually-Weighted Super-Resolution Artifact Evaluation

### Authors
['Ivan Molodetskikh', 'Kirill Malyshev', 'Mark Mirgaleev', 'Nikita Zagainov', 'Evgeney Bogatyrev', 'Dmitriy Vatolin']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Modern GAN- and diffusion-based super-resolution (SR) models produce sharp images but also introduce local artifacts (hallucinated textures, garbled text, distorted patterns). Existing SR artifact datasets and detectors (DeSRA, LDL, PAL4VST) treat artifacts as binary masks, although some defects are obvious to viewers and others are almost invisible. The paper proposes 'artifact prominence', the fraction of crowd viewers who judge a highlighted region to contain a noticeable artifact. It releases SR-Prominence, 3,935 masks across DeSRA, Open Images, Urban100 and Urban100-HR, each annotated by 30 crowd workers, and uses it to audit which detectors and image-quality metrics actually track what viewers notice.

### Method
Each artifact mask comes with an LR input, a 4x SR output, the HR reference (where one exists) and a prominence value in [0, 1]. Prominence is the share of the 30 crowd workers (after quality-control filtering) who said the highlighted region contains distorted objects or textures. Masks in the Open Images and Urban100 components were proposed automatically by thresholding detector heatmaps, and before annotation they were morphologically preprocessed (open 25x25, dilate 64x64 circular, close 25x25).

Threshold-free score (Section 5.2): run a detector or metric on every SR output to get a spatial heatmap (full-reference metrics compare against the original HR image; SSIM gives a per-pixel map, DISTS is computed block-wise on 16x16 blocks; binary detectors give their binary mask). For each annotated mask, erode it back to undo the preprocessing dilation, then compute (median heatmap inside the mask) minus (median heatmap outside the mask). The score is the Spearman correlation between this contrast and the crowdsourced prominence over all masks in a dataset component. The comparison includes full-reference metrics (SSIM, DISTS, LPIPS, ERQA), SR artifact detectors (DeSRA, LDL), no-reference artifact segmenters (PAL4VST, PAL4Inpaint) and no-reference IQA models (TOPIQ, PaQ-2-PiQ).

### Claim
With the original HR image as reference, full-reference SSIM and DISTS heatmaps correlate with crowdsourced artifact prominence far better than no-reference methods: on Prominence-OpenImages SRCC is 0.312 (SSIM) and 0.415 (DISTS) vs. at most 0.136 for PAL4VST, PAL4Inpaint, TOPIQ and PaQ-2-PiQ; on Prominence-Urban100 it is 0.305 and 0.236 vs. at most 0.156.

### Claim Source
Table 5, page 9

### Metric
Spearman rank correlation (higher is better) between the per-mask contrast (median heatmap inside the eroded mask minus median outside) and the crowdsourced prominence, over all masks in a component; no error bars or CIs reported for individual correlations

### Comparison
Full-reference SSIM and DISTS (original HR reference) vs. no-reference methods PAL4VST, PAL4Inpaint (binary masks), TOPIQ and PaQ-2-PiQ, on the Open Images and Urban100 components

### Falsification Criterion
Recomputing the score on the released data with the original HR reference, SSIM or DISTS fails to exceed the best no-reference method (PAL4VST/PAL4Inpaint/TOPIQ/PaQ-2-PiQ) by a clear margin (e.g. at least 0.1 SRCC) on Open Images or Urban100, or the no-reference IQA models show clearly positive correlations comparable to SSIM/DISTS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x438 at 0x1CBD1EDF320>

### Image Kind
table

### Caption
Table 5: Threshold-free prominence score described in Section 5.2. RLFN columns use the pseudo-GT protocol from Section 5.3.

### Arxiv Url
https://arxiv.org/abs/2605.14847

### Openreview Url
https://openreview.net/forum?id=GJzL4oNx1s

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14847

###  Split
train

---

## Paper 446
### Arxiv Id
2605.14854

### Title
FactorizedHMR: A Hybrid Framework for Video Human Mesh Recovery

### Authors
['Patrick Kwon', 'Chen Chen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Human Mesh Recovery (HMR) estimates 3D body pose, shape and motion (here SMPL-X parameters) from video. Under occlusion, truncation or weak depth cues, several 3D bodies can explain the same image. Deterministic regressors tend to average these possibilities into implausible poses. Fully generative models handle ambiguity but also add stochastic variation to well-constrained quantities such as the torso and root. The paper argues that ambiguity is concentrated in distal limbs, while the torso and root are well constrained, so the two should be modelled differently.

### Method
FactorizedHMR has two stages, each a 12-layer transformer (8 heads, hidden size 512, rotary embeddings) that takes bounding-box features, camera-ray-embedded 2D keypoints, image features and relative camera-motion features. Stage 1 is a deterministic regressor (GVHMR-style) that predicts only a structural anchor: the 8 torso joint rotations (hips, spine, shoulders), body shape, and camera-space root orientation and translation. Stage 2 is a masked conditional flow-matching model. The anchor coordinates stay fixed and only the 13 non-torso joint rotations (plus auxiliary 3D joint positions) and the world-motion variables (gravity-view orientation, root velocity) are generated. Training adds geometry-aware losses, a joint-bone consistency loss, and a projection loss on non-torso joints. Sampling uses feature-aware classifier-free guidance (scale 1.5) and a 50-step Euler ODE sampler.

Both stages are trained from scratch on AMASS, BEDLAM, H36M, 3DPW and 340 synthetic Uni3C-generated videos. For the claim, Appendix A.4 / Table 7 compares matched variants on 3DPW that differ only in whether torso and non-torso variables are predicted deterministically or probabilistically, and whether the model is a single stage with a part-aware loss.

### Claim
On 3DPW, the factorized model (deterministic torso / probabilistic non-torso) reaches MPJPE 56.2, PA-MPJPE 36.9, PVE 68.3 mm. The best matched alternative, a deterministic single-stage model with part-aware loss, gets 58.4 / 37.8 / 70.6, and fully probabilistic prediction gets 68.9 / 45.5 / 81.0.

### Claim Source
Table 7, page 15 (Appendix A.4)

### Metric
MPJPE, PA-MPJPE, PVE in mm on 3DPW (lower is better); single numbers, no seeds or error bars reported

### Comparison
Deterministic torso / probabilistic non-torso (Ours) vs. fully deterministic, deterministic single-stage with part-aware loss, fully probabilistic, and probabilistic single-stage with part-aware loss, all trained under the authors' matched setup

### Falsification Criterion
A retrained deterministic single-stage model with part-aware loss (or fully deterministic two-stage model) matches or beats the factorized model on 3DPW MPJPE and PVE, or the gap falls within seed-to-seed variation across several training runs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x358 at 0x1CBD1EDF410>

### Image Kind
table

### Caption
Table 7: Controlled factorization diagnostic on 3DPW. Fully deterministic prediction does not model ambiguity in non-torso variables, while fully probabilistic prediction destabilizes the torso/root variables. Part-aware single-stage losses improve over naive same-paradigm settings, but do not match the proposed deterministic torso/root and probabilistic non-torso factorization.

### Arxiv Url
https://arxiv.org/abs/2605.14854

### Openreview Url
https://openreview.net/forum?id=7ERjBgSwbw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14854

###  Split
train

---

## Paper 447
### Arxiv Id
2605.14978

### Title
Performance-Driven Policy Optimization for Speculative Decoding with Adaptive Windowing

### Authors
['Jie Jiang', 'Xing Sun', 'RuoTian Chen', 'Jianan Su', 'Kaixin Shen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Speculative decoding speeds up LLM inference: a small draft model proposes a window of tokens and the large target model verifies them in parallel. The speedup depends on the accepted prefix length, which ends at the first rejected token. Drafters such as EAGLE-3 are trained with token-level supervised objectives, but the quantity that matters at inference time is window-level and depends on the prefix: one early mismatch throws away the rest of the window. The authors argue that more token-level training of an already-trained drafter gives little further gain, and that optimizing window-level acceptance directly with reinforcement learning does better.

### Method
PPOW fine-tunes an EAGLE-family feature-based drafter with a GRPO/PPO-style clipped group-relative policy objective over speculative windows of K = 10 tokens. For each selected training prefix, the drafter samples G = 8 windows, the frozen target verifies each one by rejection sampling to get an accepted length k, and each window gets the scalar reward k/(k*gamma + 1), where gamma is the drafter/target ratio of non-embedding parameters. When k = 0, an auxiliary reward eta = 1.0 is added if the window's cumulative target log-likelihood is within epsilon of the target's greedy window. Rewards are normalized within the group, and every token in a window shares the window's advantage. A KL penalty (beta = 0.03) is taken to the frozen target model's distribution, not to a reference drafter. Adaptive Divergence-Aware Windowing (ADAW) samples training windows in proportion to the window average of (1 - H(P_t)/log|V|) * KL(P_t || Q_t), on a hard-window curriculum of 0.2 / 0.4 / 0.6 (ADAW starts after about 44k steps). Learning rate is 5e-6, rollout temperature is 1.0, training data is ShareGPT + UltraChat-200k, and precision is bf16.

For the chosen claim, both PPOW and continued supervised training (CST, the same token-level cross-entropy objective EAGLE-3 uses) start from the official EAGLE-3 checkpoint for LLaMA-3.1-8B-Instruct and train for matched numbers of update steps (30k / 60k / 90k). CST is run at learning rates 5e-5 and 5e-6; PPOW is reported at its best learning rate, 5e-6. The evaluation metric is average acceptance length tau on GSM8K, using tree decoding (depth 10, top-k 3) and rejection-sampling verification. The temperature is not stated for this table; Table 1's temperature-0 GSM8K EAGLE-3 value (6.12) matches the starting point in Figure 3.

### Claim
On GSM8K with LLaMA-3.1-8B-Instruct, starting from the same EAGLE-3 drafter checkpoint and training for 90k steps, PPOW reaches an average acceptance length of 6.49, while continued supervised training reaches 6.06 at lr 5e-6 and 5.52 at lr 5e-5. The starting checkpoint is at about 6.12.

### Claim Source
Table 2 and Figure 3, page 8

### Metric
Average acceptance length tau (accepted drafted tokens per verification step; higher is better). Single runs: no seeds, std or confidence intervals are reported.

### Comparison
PPOW (lr 5e-6) vs. EAGLE-3 + continued supervised training (lr 5e-5 and 5e-6), same initial checkpoint, matched training steps

### Falsification Criterion
With matched steps from the same EAGLE-3 checkpoint, PPOW's GSM8K acceptance length at 90k steps is no more than about 0.1 above the better CST run, or does not rise above the starting checkpoint's tau (about 6.12).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x972 at 0x1CBD1EDF530>

### Image Kind
table

### Caption
Figure 3: PPOW versus CST under matched training steps. On GSM8K with LLaMA-3.1-8B, CST with learning rate 5e-6 fluctuates around the original checkpoint's average acceptance length, while PPOW steadily improves throughout training. Table 2: Average acceptance length (τ) under continued training on GSM8K with LLaMA-3.1-8B. Continued supervised training yields limited gains across both learning rates, while PPOW improves more steadily.

### Arxiv Url
https://arxiv.org/abs/2605.14978

### Openreview Url
https://openreview.net/forum?id=jv3dCrUrFw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.14978

###  Split
train

---

## Paper 448
### Arxiv Id
2605.15010

### Title
3D Skew Normal Splatting

### Authors
['Xiangru Wu', 'Ke Fan', 'Yanwei Fu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
3D Gaussian Splatting (3DGS) represents a scene as many 3D Gaussian primitives that are projected and alpha-blended to render novel views in real time. With a finite number of primitives, the symmetric Gaussian shape needs several overlapping kernels to approximate sharp edges and one-sided surfaces. Earlier alternative kernels either stay radially symmetric (GES, Student's t in SSS) or use a hard-truncated Half-Gaussian (3D-HGS), which is discontinuous. This paper asks whether a smooth asymmetric kernel improves reconstruction quality.

### Method
Skew-Normal Splatting (SNS) replaces each Gaussian with an unnormalized Azzalini Skew-Normal kernel G3(x - mu; Omega) * Phi(alpha^T omega^-1 (x - mu)), where Omega = R S S^T R^T and the slant is reparameterized as alpha = omega R S^-1 k, so the learnable skew vector k lives in the primitive's canonical frame and the skewness depends only on ||k||. The kernel projects to 2D in closed form (Eqs. 5-6), and the tile bounding box is shifted to the true spatial mean (Eq. 8). Following SSS, opacities are signed in [-1, 1] and positions are updated with SGHMC; other parameters use Adam.

Two optimization tricks: k is split into a bounded magnitude m_k = 8 / (1 + exp(-x/6)) and a unit direction d_k; and after a warm-up phase, (R, S) and (m_k, d_k) are updated in alternating blocks (block coordinate descent, Algorithm 1). Training runs 30,000 iterations on an RTX A6000 per scene. Evaluation is test-view PSNR on 7 Mip-NeRF 360 scenes, 2 Tanks & Temples scenes (Train, Truck) and 2 Deep Blending scenes (Playroom, DrJohnson), compared against 3DGS, GES, 3D-HGS and SSS kernels.

### Claim
SNS gets higher test PSNR than the Student's-t kernel baseline SSS on every one of the 11 scenes, e.g. Room 33.02 vs 32.57, Counter 30.27 vs 29.87, Kitchen 32.81 vs 32.43, Train 23.61 vs 23.32 and Playroom 30.71 vs 30.47 dB, and SSS in turn beats 3D-HGS, GES and 3DGS on every scene.

### Claim Source
Table 2, page 9

### Metric
Test-view PSNR in dB per scene (higher is better); single numbers with no seeds, std or confidence intervals reported

### Comparison
SNS vs. SSS, 3D-HGS, GES and 3DGS kernels on the same 11 scenes

### Falsification Criterion
Training SNS and SSS on the same scenes with the same iteration budget, SNS does not beat SSS on most scenes, or its mean gain on the scenes with the largest reported margins (Room, Counter, Kitchen, Train) is below run-to-run seed variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x350 at 0x1CBD1EDF680>

### Image Kind
table

### Caption
Table 2: Per-scene PSNR comparison of various reconstruction kernels. We provide a detailed PSNR evaluation of the methods using different base kernels across the Mip-NeRF 360, Deep Blending, and Tanks&Temples datasets. The best and second-best results are highlighted in dark red and light red, respectively.

### Arxiv Url
https://arxiv.org/abs/2605.15010

### Openreview Url
https://openreview.net/forum?id=QZ4uureDLB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.15010

###  Split
train

---

## Paper 449
### Arxiv Id
2605.15018

### Title
Generalized Priority-Aware Shapley Value

### Authors
['Kiljae Lee', 'Ziqi Liu', 'Weijing Tang', 'Yuan Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Shapley-type values are used to credit training data, features, data providers or models in ML. Priority-aware variants (precedence, weighted and priority-aware Shapley values, PASV) let pairwise and individual priority information shape the credit, for example to defend against copiers, but they require the pairwise priorities to form a binary directed acyclic graph. Many real priority signals are weighted and cyclic, such as aggregated human preferences in Chatbot Arena, where Condorcet cycles are common. The paper proposes GPASV, a random order value defined on any weighted directed priority graph, and the practical question is whether it can be computed accurately at scale.

### Method
GPASV is a random order value: player i's value is the expected marginal contribution U(prefix ∪ {i}) − U(prefix) when permutations π are drawn from a distribution p^(λ,ω). Pairwise priorities ω_ij ≥ 0 (any directed weighted graph, cycles allowed) and individual soft priorities λ_i > 0 enter a stage-wise form: at each stage t, player k in the prefix S_t is chosen with probability proportional to λ_k exp(−β V_ω(k; S_t)), where V_ω(k; S_t) = Σ_{j∈S_t} ω_kj, and each stage is rescaled by Σ_k exp(−β V_ω(k; S_t)) (eq. 5). Permutations are sampled with an adjacent-swap Metropolis–Hastings chain (local acceptance ratio, Proposition 1) started from a stage-wise greedy initialization (Algorithm 2), with burn-in ⌈n^2.5⌉ and thinning 1000.

The claim compares three estimators of the value vector under the same number of distinct utility evaluations K_eval: (i) the direct permutation Monte Carlo average; (ii) a linear surrogate U(S) ≈ U(∅) + Σ_{i∈S} a_i, and (iii) a quadratic surrogate that adds a random 10% of the pairwise terms b_ij. Each surrogate is fit by weighted least squares on K_train = min(⌊0.2 K_eval⌋, 200,000) subsets drawn from a proposal built from 100,000 utility-free permutations, and is then bias-corrected with a residual term on the remaining K_eval − K_train subsets (eq. 39). Benchmarks are sum-of-unanimity games with exact GPASV values: Scenario 1 is a line DAG 1 → … → n with contiguous-interval coalitions T_j (d = n² terms, c_j ~ Unif(0.5, 1.5)); Scenario 2 is a DAG of blocks of 16 players, each block an internal directed cycle, with block-completion coalitions. Case 2 (shown in Figure 4) uses λ_i ≡ 1 and strong priority (multiplicative edge weight 0.3 in Scenario 1; Unif(0, 0.5) in Scenario 2). The error is ARE = ||ψ̂ − ψ*||₂ / ||ψ*||₂.

### Claim
At matched utility-evaluation budgets in Case 2 with n = 1024, linear and quadratic surrogate-assisted GPASV estimators reach final ARE of about 0.016 vs. about 0.024 for direct Monte Carlo on Scenario 1 (line DAG), and about 0.17 vs. about 0.28 on Scenario 2 (DAG of cyclic blocks), with non-overlapping box plots.

### Claim Source
Figure 4, page 7 (full grid of Cases 1–4 in Figure 12, page 36)

### Metric
Absolute relative error ARE = ||ψ̂ − ψ*||₂ / ||ψ*||₂ against the closed-form GPASV values, at convergence; lower is better. Box plots over independent MH repetitions on a fixed instance (10 repetitions in the G.2 protocol). Values below are read off the plot and are approximate.

### Comparison
Direct permutation Monte Carlo estimator vs. linear- and quadratic-surrogate-assisted estimators, given the same number of distinct utility evaluations, on the same synthetic instances

### Falsification Criterion
Re-running Case 2 at n = 1024 (or n = 512) with matched distinct-utility budgets, the surrogate estimators' ARE is not clearly below direct Monte Carlo's (e.g. the repetition distributions overlap, or the gap in Scenario 2 is under ~0.05).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=683x388 at 0x1CBD1EDF7A0>

### Image Kind
figure

### Caption
Figure 4: Surrogate-assisted methods (case 2). Full results are in Appendix G.2.

### Arxiv Url
https://arxiv.org/abs/2605.15018

### Openreview Url
https://openreview.net/forum?id=VPwZ5z3kGM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.15018

###  Split
train

---

## Paper 450
### Arxiv Id
2605.15199

### Title
EntityBench: Towards Entity-Consistent Long-Range Multi-Shot Video Generation

### Authors
['Ruozhen He', 'Meng Wei', 'Ziyan Yang', 'Vicente Ordonez']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multi-shot video generators chain several shots into one narrative, and the same characters, objects and locations have to look the same in every shot where they recur, sometimes dozens of shots apart. Existing benchmarks mostly score single shots or use small, ad-hoc prompt sets without per-shot entity annotations, so it is hard to tell where methods lose entity identity. EntityBench supplies 140 episodes (2,491 shots) built from real narrative media with explicit per-shot entity schedules, plus a 51-metric evaluation suite. The paper also proposes EntityMem, a training-free per-entity memory system built on top of StoryMem, as a baseline.

### Method
EntityMem extends StoryMem (a keyframe-then-animate multi-shot video method with a keyframe memory) without any extra training. Before any video is generated, Gemini-based agents build a per-entity memory bank: a Flux text-to-image model generates N candidate portraits per character (and panoramas for locations, references for some objects) on a chroma-key background, SAM segments them, an agent picks the best one, and a verification agent re-checks it (retrying with a different background color on failure). A layout agent then composes keyframes from these references for each shot, and the StoryMem video backbone is conditioned on the labeled per-character portraits, the keyframe composites, and a text prompt with the stored entity descriptions injected. Continuation shots also get the previous shot's last frame as the first frame.

The claim uses Pillar 2 of the EntityBench evaluation. For every scheduled character in a shot, GroundingDINO localizes it from its registry description in sampled frames, a canonical crop is chosen by a CLIP-similarity x sharpness x area score, and a CLIP text-image gate (tau = 0.20) labels it present, weak or absent. Every present or weak crop is sent to gemini-2.5-pro with the character's description, and the judge returns an overall fidelity score in [0, 1] plus face/hair/clothing/build sub-scores (Appendix B.3.3). face_fidelity is the per-shot mean over scored characters, then averaged over the shots in an episode (Eqs. 16-17); absent characters get no score. Table 4 calls it a fidelity-gate-corrected mean, but Appendix F.2 says that for Pillar 2 fidelity the gate does not hard-reject instances, so coverage is 1 and the corrected mean equals the raw mean. Effect sizes are computed per episode on episodes where both methods produce a score (n = 139).

### Claim
On EntityBench, EntityMem achieves intra-shot character face_fidelity of 0.740 vs. 0.452 for StoryMem (its own backbone, the strongest baseline on this metric), a paired per-episode difference of +0.262 with pooled Cohen's d = +2.33 (dz = +2.06, n = 139 episodes); HoloCine (0.349) and CineTrans (0.327) score lower still.

### Claim Source
Table 4, page 7 (effect size from Table 17, page 46)

### Metric
face_fidelity (gemini-2.5-pro-judged match of a character's canonical crop to its text description, on [0, 1], higher is better; reported as a fidelity-gate-corrected mean, which for this metric equals the raw mean because coverage = 1 per Appendix F.2). No seeds, standard deviations or confidence intervals; the only uncertainty-related statistics are the paper's episode-level Cohen's d (pooled) and paired dz.

### Comparison
EntityMem vs. StoryMem, HoloCine and CineTrans on all 140 EntityBench episodes; the effect size is EntityMem vs. StoryMem only

### Falsification Criterion
Re-running EntityMem and StoryMem on EntityBench with the same evaluation pipeline gives a face_fidelity gap well below the reported +0.26 to +0.29 (e.g. under 0.1), or a paired episode-level Cohen's d below about 0.8.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x661 at 0x1CBD1EDF8C0>

### Image Kind
table

### Caption
Table 4: Main results on EntityBench. Reported as fidelity-gate-corrected means (§3.2). Bold marks the best score per row; † marks wins by EntityMem with Cohen's d > 0.5 vs the next-best baseline (Table 5). Pillars 1 and 2 evaluate within-shot quality and prompt alignment; Pillar 3 evaluates cross-shot consistency. For VBench (Pillar 1), imaging_quality is on [0, 100]; all other metrics are on [0, 1]. Full 51-metric results in Appendix F.1.

### Arxiv Url
https://arxiv.org/abs/2605.15199

### Openreview Url
https://openreview.net/forum?id=MXMtuuTopS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.15199

###  Split
train

---
