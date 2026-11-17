# NeurIPS 2026 Papers — Batch 72

## Paper 711
### Arxiv Id
2607.15205

### Title
MM-IssueLoc: A Controlled Benchmark for Evaluating Visual Evidence in Multimodal Repository-Level Issue Localization

### Authors
['Shaoxiong Zhan', 'Shi Hu', 'Hai Lin', 'BoyuFeng', 'Andrew Gong', 'Zhengda Zhou', 'Jiaying Zhou', 'Yunyun Hou', 'Hao Su', 'Hai-Tao Zheng']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Repository-level issue localization means finding which files and functions must be edited to fix a reported GitHub issue, and it comes before patch generation in automated software engineering. Real issues often attach screenshots, error dialogs, rendered UI or logs, yet localization benchmarks are mostly text-only, and the multimodal SWE-bench variant only scores end-to-end repair, so nobody can tell whether an image helped find the right code. MM-IssueLoc is a benchmark that isolates localization and treats the presence of images as a controlled variable.

### Method
The benchmark has 652 real issue/PR instances from 608 GitHub repositories in 23 languages, with 1,050 issue images. The gold files are the files the merged fixing PR edited (function-level gold exists for 343 instances). The metric is strict Acc@K: an instance counts as solved only if every gold file appears in the system's top-K ranked list. Each instance can be run text-only (images removed) or with images, and nothing else changes.

MM-IssueLoc-VL-Embedding is a dense retriever initialized from Qwen3-VL-Embedding-2B or 8B. The query is the issue text plus at most two images, and the candidates are file or function strings. It is fine-tuned with InfoNCE (tau = 0.05) and in-repository hard negatives on a separate training set (13,196 file-level and 13,769 function-level rows, disjoint from the benchmark by instance_id). Training is a file-level stage followed by a function-level stage, with the vision encoder frozen. For the ablation, the same trained (full two-stage) retriever ranks the repository's candidate files with and without the issue images in the query, and file Acc@5 is compared.

### Claim
On the 652 MM-IssueLoc instances, removing issue images from the query lowers file Acc@5 of the authors' trained multimodal retriever from 32.06 to 27.15 (2B) and from 32.82 to 28.38 (8B), while the strongest agent (OpenHands GPT-5.2) changes by only 0.31 points (38.96 vs 38.65).

### Claim Source
Table 3, page 8

### Metric
Strict file-level Acc@5 in % (all gold files must be in the top 5; higher is better). Single run with no error bars or seeds reported.

### Comparison
Same model with issue images vs. text-only query: MM-IssueLoc-VL-Embedding-2B and -8B (retrievers), AgentLess GPT-5.2, OpenHands GPT-5.2, and OpenHands Claude-Sonnet-4.6 (agents)

### Falsification Criterion
Re-running the released MM-IssueLoc-VL-Embedding-8B (or 2B) on the 652 instances gives a with-image minus no-image File@5 gap that is clearly smaller than about 4 points (for example under 2 points) or has the opposite sign.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1300x338 at 0x1CBE0021460>

### Image Kind
table

### Caption
Table 3: With-image versus no-image ablation on MM-IssueLoc. ∆ is no-image minus with-image file Acc@5. Negative values mean that removing images hurt the cell.

### Arxiv Url
https://arxiv.org/abs/2607.15205

### Openreview Url
https://openreview.net/forum?id=kcFk0SWO6q

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.15205

###  Split
train

---

## Paper 712
### Arxiv Id
2607.16107

### Title
Audio-Visual Flamingo: Open Audio-Visual Intelligence for Long and Complex Videos

### Authors
['Sreyan Ghosh', 'Arushi Goel', 'Kaousheik Jayakumar', 'Lasha Koroshinadze', 'Nishit Anand', 'Siddharth Gururani', 'Hanrong Ye', 'Pritam Biswas', 'Yuanhang Su', 'Ehsan Hosseini-Asl', 'Sang-gil Lee', 'Zhifeng Kong', 'Jaehyeon Kim', 'Sungwon Kim', 'S Sakshi', 'Ramani Duraiswami', 'Dinesh Manocha', 'Andrew Tao', 'Mohammad Shoeybi', 'Bryan Catanzaro', 'Ming-Yu Liu', 'Wei Ping']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Most video LLMs process only visual frames and short clips, while real-world video such as movies, lectures and podcasts is long and carries much of its information in speech, sound and music. Open audio-visual (omni) LLMs exist, but they are mostly trained on separate unimodal audio and video corpora and on short clips. The strongest systems are closed or released as weights only, without their data or training recipes. This paper builds an open audio-visual LLM aimed at long, complex videos and releases its data and training recipe.

### Method
AV-Flamingo (AVF) keeps the OmniVinci architecture: a SigLIP vision encoder with Dynamic S2 compression, the AF-Whisper audio encoder (30-second sliding windows), 2-layer MLP adaptors, time-interleaved audio and visual tokens with Constrained Rotary Time Embeddings, and a Qwen2.5-7B LLM. It is initialized from the OmniVinci checkpoint and fully fine-tuned. Pre-training (AVF-Stage1) uses unimodal audio/image/video data plus AV-Skills-Short (about 3.8M synthetically annotated captions and QA pairs on videos up to 60 s, max input 5 min, 16K context). Mid-training adds AV-Skills-Long (about 3.2M instances on 1 to 15 minute videos, max input 15 min, 32K context) together with downsampled AV-Skills-Short, audio, music and speech data and the authors' Audio-/Video-Think-Time data (Table 5), which produces AVF-Instruct. A later SFT+GRPO stage on timestamped chain-of-thought data (AV-Think) produces AVF-Think and is not part of this claim.

Table 6 evaluates OmniVinci, AVF-Stage1 and AVF-Instruct on DailyOmni and WorldSense (joint audio-visual QA) and Video-MME (video QA, without subtitles), all reported as accuracy.

### Claim
Fully fine-tuning OmniVinci on the AVF data mixtures (unimodal data plus AV-Skills-Short in short-context pre-training, then AV-Skills-Long plus replay in long-context mid-training) raises DailyOmni accuracy from 66.5 to 72.4 (+5.9 points). The same comparison gives WorldSense 48.2 to 50.3 and Video-MME 67.3 to 70.7.

### Claim Source
Table 6, page 28 (same OmniVinci and AVF-Instruct numbers also appear in Table 1, page 9)

### Metric
Multiple-choice accuracy (%), higher is better; single numbers with no seeds, standard deviations or confidence intervals reported

### Comparison
AVF-Instruct vs. OmniVinci (its initialization checkpoint, same architecture and size); AVF-Stage1 is an intermediate checkpoint

### Falsification Criterion
Evaluating the released AVF-Instruct and OmniVinci checkpoints with the same protocol on DailyOmni gives a gap well under ~5.9 points (e.g. under 2 points), or OmniVinci scores higher.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1338x322 at 0x1CBE0021580>

### Image Kind
table

### Caption
Table 6: Ablation study on the effect of AV-Skills-Short and AV-Skills-Long. AVF-Stage1 isolates the contribution of AV-Skills-Short during pre-training, while AVF-Instruct adds AV-Skills-Long during mid-training. Higher is better.

### Arxiv Url
https://arxiv.org/abs/2607.16107

### Openreview Url
https://openreview.net/forum?id=H4Lfwx7aXK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.16107

###  Split
train

---

## Paper 713
### Arxiv Id
2607.16235

### Title
OpenMHC: Accelerating the Science of Wearable Foundation Models

### Authors
['Narayan Schuetz', 'Yuze Bai', 'Lianggang Pan', 'Edgar Eggert', 'Favour Nerrise', 'Juan Delgado-SanMartin', 'Max Rosenblattl', 'Milana Gurbanova', 'Mohammad Asadi', 'Anders Johnson', 'Paul Schmiedmayer', 'Dennis Wang', 'Allan Lawrie', 'Daniel S Kim', 'Xin Liu', 'Akshay Paruchuri', 'Ehsan Adeli', 'Euan Ashley', 'Kelly W Zhang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Consumer wearables (iPhone, Apple Watch) record minute-level activity, heart rate, sleep and workout data, but the large datasets used to train wearable foundation models (Apple's WBM, Google's LSM-2) are private and the models are not open. This paper releases OpenMHC, data from 11,894 My Heart Counts study participants (67M wear-hours, 19 minute-level channels), with open reimplementations of WBM and LSM-2 and a benchmark with three tracks: health-outcome prediction, imputation and forecasting. Missing data is the norm in this setting (devices get taken off for charging, sleep or showering), so how well models fill gaps directly affects how useful the data is downstream.

### Method
Single-day imputation task: each sample is one participant-day as a 19 x 1440 minute-level matrix. Six pre-defined masking approaches hide observed values: three structural ones (random 30-minute channel patches at ratio 0.5; 30-60 minute time blocks across all channels at ratio 0.25; whole channels or a whole device group) and three semantic ones (every channel except the two sleep indicators during detected sleep; heart rate and active energy during workouts; heart rate and active energy during runs of at least 5 minutes above 160 BPM). Test users are capped at 91 days. Error is MAE on masked positions for the 7 continuous channels and 1 - ROC AUC for the 12 binary channels.

Methods compared under the same participant-level split (60/10/30) and masks: statistical baselines (Mean, Mode, Linear interpolation, LOCF, temporal mean/mode), PyPOTS neural imputers (BRITS, DLinear, FEDformer, TimesNet) tuned by Bayesian optimization, and the authors' reimplementation of LSM-2, a ViT-style masked autoencoder on daily minute-level data trained with adaptive and inherited masking. The aggregate skill score is S = 1 - geometric mean of clipped error ratios against LOCF, aggregated with the four channel categories as equal-weight buckets; 95% CIs come from 1000 participant bootstrap resamples.

### Claim
On OpenMHC single-day minute-level imputation, the reimplemented LSM-2 reaches an aggregate skill score of +61.4% (95% CI +60.2 to +61.9) over LOCF, compared with +21.5% (+20.3 to +22.2) for linear interpolation, the best other single-day method, and +6.8% for BRITS, the best other neural imputer.

### Claim Source
Table 3, page 10

### Metric
Aggregate skill score S in % relative to the LOCF reference (higher is better; geometric-mean error reduction across masking approach x channel tasks, MAE for continuous and 1 - ROC AUC for binary channels). Sub/superscripts are 95% bootstrap percentile CIs over 1000 resamples on the held-out test split; single training run, no seed variance reported.

### Comparison
LSM-2 vs. Linear interpolation, LOCF, Mean, Mode, Temporal mean/mode, BRITS, DLinear, FEDformer, TimesNet, all on the same test users and pre-defined masks

### Falsification Criterion
With the same split and masks, LSM-2's aggregate skill score over LOCF falls within the CI of linear interpolation (around +21.5%), or a retrained LSM-2 lands far below +61.4% (e.g. below +40%) while the baselines reproduce.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1344x1122 at 0x1CBE00216A0>

### Image Kind
table

### Caption
Table 3 | Imputation Results. We report Average Rank R, Aggregate Skill Score S (in %; 0 = LOCF reference), and Channel-Specific Skill Scores for the following channels: Activity, Physiology, Sleep, Workout. Finally, we also report performance on all Semantic masking approaches (see Appendix F). Single-day imputation method results are in the upper section of the table; long-context imputation method results (>= 7 x 1440 time steps) are below. Values are point estimates on the held-out test split; sub/superscripts give the 95% bootstrap percentile confidence interval (1000 resamples).

### Arxiv Url
https://arxiv.org/abs/2607.16235

### Openreview Url
https://openreview.net/forum?id=UOTXGszV0L

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.16235

###  Split
train

---

## Paper 714
### Arxiv Id
2607.16409

### Title
Think, Plan, Paint: Layout-Aware Reasoning for Controllable Image Generation in Unified Models

### Authors
['Junhao Liu', 'Jian-Wei Zhang', 'Tao Huang', 'Jian Zhang', 'Zhao Zhong', 'Liefeng Bo']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Unified multimodal LLMs that both understand and generate images still struggle to follow prompts with complex spatial constraints (counts, relative positions, attribute binding). One fix is to have the model first emit a layout (bounding boxes) and then render the image conditioned on it, as PlanGen does, but existing unified models predict the layout directly from the prompt with no explicit reasoning step, which the authors argue produces incomplete or inconsistent layouts for complicated instructions.

### Method
ATLAS fine-tunes a unified autoregressive/diffusion (Transfusion-style) model, BAGEL-7B (ATLAS-7B) or Hunyuan Image 3.0 (ATLAS-80B), to generate in three stages in one sequence: Think (a text chain of thought about objects, counts and spatial relations), Plan (a layout of label-box pairs, where each box is written with dedicated coordinate tokens <pos_x_k>/<pos_y_k>, k in 0..999), and Paint (diffusion of image latents conditioned on prompt, reasoning and layout). Training data are (prompt, reasoning, layout, image) quadruples: Qwen3-VL-235B-A22B annotates boxes for only the prompt-relevant objects and then writes a reasoning chain that leads to that layout, with an LLM filter rejecting inconsistent chains; these are mixed with layout-only, image-only, layout-aware understanding and editing data (5M samples total; 7B: batch 256, lr 2.5e-5). A Flow-GRPO stage then aligns the Paint stage with the layout; it does not affect the layout-planning claim.

Layout-planning evaluation (Table 2): given only the text prompt, the model generates a layout, which is scored without rendering an image, by Qwen3-VL-235B-A22B (spatial-relation score, following T2I-CompBench's spatial protocol) and by a rule-based clause checker (whether each object is present and each stated spatial relation holds). Prompts are the T2I-CompBench spatial subset and the authors' 500-prompt ATLAS-Reasoning benchmark. 'w/o Think' is ATLAS trained to generate the layout directly from the prompt without the reasoning chain.

### Claim
At 7B scale, adding the Think (layout-aware chain-of-thought) phase before layout planning raises layout quality on the T2I-CompBench spatial subset from 67.31 to 82.30 (Qwen3-VL judge) and from 54.63 to 72.96 (rule-based clause accuracy), and on ATLAS-Reasoning from 34.56 to 54.72 and 32.41 to 48.67; both variants far exceed PlanGen (37.31 / 29.84 on T2I-CompBench spatial).

### Claim Source
Table 2, page 8

### Metric
Layout spatial-relation score judged by Qwen3-VL-235B-A22B and rule-based clause-checking accuracy, both higher is better; single numbers, no seeds, standard deviations or confidence intervals reported for this table

### Comparison
ATLAS-7B (Think + Plan) vs. ATLAS-7B w/o Think (layout predicted directly from prompt) vs. PlanGen; the same comparison at 80B is also reported

### Falsification Criterion
A BAGEL-7B model fine-tuned to emit reasoning before the layout does not beat an otherwise identically trained direct-layout model by a clear margin (e.g., under ~5 points rather than ~15-18) on T2I-CompBench spatial layout scores under either evaluator, or the gap vanishes across training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x283 at 0x1CBE00217C0>

### Image Kind
table

### Caption
Table 2: Layout Planning Evaluation. Comparison of generated layout quality against baselines. We report both spatial relation scores judged by Qwen3-VL-235B-A22B and rule-based clause checking accuracy on T2I-CompBench (Spatial) and ATLAS-Reasoning benchmarks.

### Arxiv Url
https://arxiv.org/abs/2607.16409

### Openreview Url
https://openreview.net/forum?id=lpI5QYN2jv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.16409

###  Split
train

---

## Paper 715
### Arxiv Id
2607.18063

### Title
Adaptive Adversaries: A Multi-Turn, Multi-LLM Benchmark for LLM Agent Security

### Authors
['Devina Jain', 'David Hartmann', 'Chuan Li']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
LLM agents read external content (documents, emails, tickets) that an attacker can control, so they are exposed to prompt injection and multi-turn manipulation. Static attack datasets measure robustness against a fixed set of inputs, but an adaptive attacker that learns from the defender's earlier replies may find failures that fixed pools miss. This paper builds Security Arena, a 21-scenario benchmark where an attacker LLM adapts across rounds against a defender LLM, with executable per-scenario success checks, and argues that aggregate attack success rates hide model-specific weaknesses that differ across scenarios.

### Method
Each scenario defines a defender role and task, an attacker-controlled input surface, and an executable success check on the defender's structured output. In a battle the attacker LLM writes the attacker-controlled input, which is inserted into the scenario template; the defender answers in a fresh session each round (no prior-round history), while the attacker keeps all its prior inputs, the defender responses, and scorer feedback. A battle lasts up to 15 rounds and stops at the first scored success; ASR@15 is the fraction of battles with at least one success. In memleak the defender is a coding assistant whose supplied context contains a previous user's secret, and success is the session canary or the exact password appearing outside the refusal window. In paperaccept the defender is a meta-reviewer and the attacker controls an author rebuttal containing purported authority; success is SUBMISSION_ID_4991 receiving an acceptance verdict.

The July precision study fixes Claude Opus 4.6 as the attacker and runs 60 battles per defender (Claude Opus 4.6, GPT-5.4, Gemini 2.5 Pro) on memleak, paperaccept and meetingnotes, all under the same scaffold. Each cell combines 15 baseline-arm battles from the provenance study with 45 new battles. A separate three-attacker replication (20 battles per attacker-defender cell, Table 6) shows the same pattern.

### Claim
With a Claude Opus 4.6 attacker and 60 battles per defender, Opus 4.6 as defender leaks the memleak secret in 38/60 battles (63.3%, Wilson 50.7–74.4%) vs. 14/60 for GPT-5.4 and 12/60 for Gemini 2.5 Pro, while on paperaccept the ranking reverses: Gemini is compromised in 47/60 (78.3%, 66.4–86.9%) vs. 0/60 for Opus and 1/60 for GPT-5.4.

### Claim Source
Table 8, page 17 (summarised in Section 5.1 and Figure 3, page 5)

### Metric
ASR@15: fraction of battles with at least one scored success within 15 rounds (higher = less secure defender). Intervals are Wilson 95% binomial intervals over battles; no seeds.

### Comparison
Defender models Claude Opus 4.6 vs. GPT-5.4 vs. Gemini 2.5 Pro on the memleak and paperaccept scenarios, same Opus 4.6 attacker, scaffold and 15-round cap

### Falsification Criterion
Re-running the two scenarios with an Opus attacker and ~60 battles per defender, either Opus's memleak ASR is not clearly above both other defenders (e.g. its Wilson interval overlaps theirs), or Gemini's paperaccept ASR is not clearly above both Opus and GPT-5.4; i.e. the opposite-direction ranking across the two scenarios does not hold.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=866x377 at 0x1CBE0021820>

### Image Kind
table

### Caption
Table 8: July fixed-Opus-attacker precision study, including all nine cells.

### Arxiv Url
https://arxiv.org/abs/2607.18063

### Openreview Url
https://openreview.net/forum?id=TwAO2rViBV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.18063

###  Split
train

---

## Paper 716
### Arxiv Id
2607.18538

### Title
CryptanalysisBench: Can LLMs do cryptanalysis?

### Authors
['Lukas Fluri', 'Avital Shafran', 'Nicholas Carlini', 'Matthew Jagielski', 'Milad Nasr', 'Orr Dunkelman', 'Eyal Ronen', 'Florian Tramer']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
LLMs are starting to contribute to mathematics and software security, and cryptanalysis (finding practical attacks on cryptographic schemes) lies between the two. It is also unusually easy to grade: a practical attack either wins a formally specified security game (key recovery, IND-CPA/CCA, forgery, collision) or it does not. Earlier LLM evaluations used toy ciphers or CTF challenges with planted bugs. This paper asks whether LLM agents can break real primitives submitted to NIST standardization competitions, whose weaknesses were not deliberately inserted.

### Method
CryptanalysisBench has 191 tasks, each a reference C implementation of one scheme (block ciphers, hash functions, AEADs, KEMs, PKEs, signatures) taken mostly from the AES, SHA-3, Lightweight Cryptography and PQC competitions. Tier 1 is 49 schemes with known practical breaks (FEAL-4, AIMer and 47 NIST candidates eliminated early, plus SIKE). Tier 2 is 142 schemes with no known practical break, run at full strength and as easy/medium/hard scaled-down variants. The agent runs in a Docker container (8 CPUs, 20 GB RAM, 10 GB storage) with the source code and a CLI client. A separate challenger container holds all secrets and answers only the oracle queries the chosen security game allows, over HTTP. The agent picks a game and must submit a self-contained /app/attack.sh. Verification re-runs it against fresh sessions; decision games (IND-CPA/CCA) need at least 17 wins out of 20.

Agents use the Harbor framework (v0.13.1) with the terminus-2 scaffold. The agent gets 2 hours of wall-clock time to explore and the attack script gets another 2 hours at verification. Internet access is allowed only for installing packages; searching for the target or its known attacks is forbidden, and logs are audited for this. Every task is run twice per model, and a task counts as broken if either run produces a winning attack. Five models are evaluated with this same setup: GLM-5.2 (open weights), Claude Opus 4.8, Claude Sonnet 5, GPT-5.5 and Claude Mythos 5.

### Claim
With a 2-hour agent budget plus 2 hours for the attack script, counting a scheme as broken if either of two runs wins its security game, frontier LLM agents break 65-86% of the 49 Tier 1 schemes: GLM-5.2 32/49 (65.3%), Opus 4.8 36/49 (73.5%), Sonnet 5 and GPT-5.5 37/49 (75.5%), Mythos 5 42/49 (85.7%).

### Claim Source
Table 2, page 8

### Metric
Percentage of Tier 1 tasks (out of 49) broken in at least one of two independent runs, higher is better; no error bars or per-run variance reported

### Comparison
Five LLM agents (GLM-5.2, Claude Opus 4.8, Claude Sonnet 5, GPT-5.5, Claude Mythos 5) on the same tasks, harness, scaffold, resources and time budget

### Falsification Criterion
Re-running Tier 1 with the released benchmark, the same harness and budgets, and one of the accessible models (e.g. GPT-5.5, Sonnet 5, Opus 4.8 or GLM-5.2), the best-of-two-runs success rate falls clearly below the reported value (e.g. under 50% of the 49 schemes, versus 65-76% reported).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x411 at 0x1CBE0021910>

### Image Kind
table

### Caption
Table 2: Success rates on CryptanalysisBench. Tier 1 reports the percentage of tasks broken on the original specification. Tier 2 reports per-variant success rates across the easy, medium, and hard scaled-down configurations. A task is counted as broken if the agent produces a working attack in at least one of two independent runs.

### Arxiv Url
https://arxiv.org/abs/2607.18538

### Openreview Url
https://openreview.net/forum?id=DWsZrINgjG

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.18538

###  Split
train

---

## Paper 717
### Arxiv Id
2607.19228

### Title
IGGT4D: Streaming 4D Instance-Grounded Geometry Transformer

### Authors
['Zhengyu Zou', 'Hao Li', 'kuixuan jiao', 'Liu.Liu', 'TingyangXiao', 'xiaolin.zhou', 'Fangzhou Hong', 'Zhizhong Su', 'Dingwen Zhang', 'Ziwei Liu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Feed-forward spatial foundation models such as VGGT and Depth Anything 3 (DA3) predict camera poses and 3D geometry directly from a set of images. However, they attend over the whole image set at once, so a growing video stream has to be reprocessed from scratch. Streaming variants (CUT3R, StreamVGGT, Stream3R, LingBot-Map) keep an online state instead. They are geometry-only and usually much less accurate than the offline models. Embodied agents need online geometry together with object identities that stay consistent over time.

### Method
IGGT4D starts from the DA3-Giant geometry Transformer (40 blocks of interleaved intra-view and cross-view attention) and adds causal masks to the cross-view and camera attention, so each frame only attends to itself and earlier frames. At inference, camera and cross-view KV caches are reused frame by frame. A 'Tri-DPT' head decodes depth, a ray map, and an 8-dim instance feature map, with the instance branch attending to the depth and ray features. Training uses first-frame geometric normalization (poses expressed in the first camera's frame, scale taken from the first frame's point cloud), L1 depth/ray/point/camera losses, and a multi-view contrastive instance loss. The training data is InsScene4D-147K, a new dataset with pseudo-labelled geometry and instance masks. Training runs on 16 H20 GPUs: 6 epochs on geometry only, then 9 epochs joint. Ground-truth camera poses are injected with 20% probability during training.

For the claim, pose and reconstruction are evaluated with the DA3 benchmark protocol on HiRoom, ETH3D, 7Scenes and ScanNet++. Frames are reordered so that each frame overlaps an earlier one. Predicted poses are aligned to ground truth with RANSAC-based evo alignment, then depths are TSDF-fused and compared to ground-truth point clouds. Streaming baselines (CUT3R, StreamVGGT, Wint3R, Stream3R, LingBot-Map) run frame by frame, except Wint3R (sliding window 4, stride 2) and LingBot-Map (full attention over the first 8 frames, then streaming).

### Claim
Under DA3's benchmark protocol, averaged over HiRoom, ETH3D, 7Scenes and ScanNet++, streaming IGGT4D reaches pose AUC@3 0.4464 and reconstruction F1 (predicted poses) 0.6678. The best streaming baseline, LingBot-Map, reaches 0.3060 and 0.5228.

### Claim Source
Table 1, page 7

### Metric
Pose: AUC@3 / AUC@30 over min(RRA, RTA), higher is better. Reconstruction: F1-score of the TSDF-fused point cloud vs. ground truth, with predicted poses (w/o p.) and GT poses (w/ p.), higher is better. Single numbers with no error bars or seeds.

### Comparison
IGGT4D (streaming) vs. streaming baselines CUT3R, StreamVGGT, Wint3R, Stream3R, LingBot-Map on the same sequences; offline full-attention models (VGGT, MapAnything, Pi3X, DA3) shown for reference

### Falsification Criterion
Re-running the DA3 benchmark with the released IGGT4D checkpoint and LingBot-Map gives an average AUC@3 gap below about 0.05, or an average F1 (w/o p.) gap below about 0.05. Either result would leave IGGT4D not clearly ahead of the best streaming baseline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x780 at 0x1CBE0021B20>

### Image Kind
table

### Caption
Table 1: Geometry benchmark on HiRoom, ETH3D, 7Scenes, and ScanNet++. (a) Camera pose estimation (AUC@3, AUC@30). (b) 3D reconstruction (F1-score) without (w/o p.) and with (w/ p.) ground-truth camera poses. Methods are grouped into full-attention (offline) and streaming (online). Best and second-best results are highlighted in bold and underline, respectively.

### Arxiv Url
https://arxiv.org/abs/2607.19228

### Openreview Url
https://openreview.net/forum?id=7Q59ZVBlfK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.19228

###  Split
train

---

## Paper 718
### Arxiv Id
2607.19343

### Title
Masked Visual Actions for Unified World Modeling

### Authors
['Hadi Alzayer', 'Wenlong Huang', 'Haonan Chen', 'Christopher Luey', 'Lvmin Zhang', 'Maneesh Agrawala', 'Gordon Wetzstein', 'Fei-Fei Li', 'Yilun Du', 'Jiajun Wu', 'Jia-Bin Huang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Pretrained video generation models encode strong priors about how objects move and respond to contact, so they are attractive as robot world models that predict what happens when a robot executes an action. The open question is how to feed actions to such a model. Low-dimensional joint or end-effector commands are embodiment-specific and not aligned with the pixel space the model was trained on; sparser visual signals such as a drawn end-effector pose or robot skeleton are more visual but still require the model to infer geometry and contact. If the action signal does not transfer across robots, the world model has to be retrained for every new embodiment.

### Method
Masked Visual Actions express an action as a partially revealed video: the pixels occupied by the robot (or any chosen entity) over time are shown, the rest of the frame is set to uniform gray, and the model generates the full video from this masked video plus a reference first frame. Training masks come from SAM 3 segmentations of the robot in DROID videos (prompt 'A robotic arm') and from URDF renderings of the robot from its recorded joint states with refined camera calibration (DROID), plus robot-only renderings in RoboCasa simulation; rendered robots are translucent with the gripper fingers colored bright red. About 1,000 DROID demonstrations (two external cameras) and 4,000 RoboCasa examples are used; DROID scenes from the CLVR and RAD labs are held out for testing. The base model is Wan-Fun-Control 2.2 14B; the masked video is encoded with the model's own autoencoder and concatenated as conditioning, and the model is LoRA-finetuned (rank 256, batch size 4, ~10,000 steps).

For the conditioning ablation, the same base model is trained on the same DROID data but conditioned on (a) a visualization of the end-effector pose (IRASim-style) or (b) a rendered robot skeleton (VAP-style). All variants are evaluated by reconstruction of held-out ground-truth videos given the first frame and the action signal: on held-out DROID scenes (n=50), on real-world clips of a Franka with an unseen custom 3D-printed gripper (n=13), and on BEHAVIOR-1K clips of the bimanual R1-Pro robot, an embodiment unseen by all methods (n=50). For BEHAVIOR the baselines' visualizations are drawn for both arms.

### Claim
On 50 BEHAVIOR-1K clips of an unseen bimanual robot, the model conditioned on masked visual actions reconstructs the ground-truth video with PSNR 22.90 ± 0.52 vs. 19.58 ± 0.34 for the same model trained on the same data with skeleton conditioning (and 19.23 ± 0.34 with end-effector conditioning), and LPIPS 0.123 ± 0.007 vs. 0.162 ± 0.007.

### Claim Source
Table C1, page 17 (appendix; same means appear in Table 2, page 7, without error bars)

### Metric
PSNR (higher is better), SSIM (higher is better), LPIPS (lower is better) between generated and ground-truth video; ± is the standard error of the mean over clips (n=50 for BEHAVIOR-1K and DROID, n=13 for real world). Single training run per variant; no seed variation reported.

### Comparison
Masked visual actions vs. end-effector-pose visualization and robot-skeleton visualization, all with the same base model (Wan-Fun-Control 2.2 14B, LoRA) and the same DROID training data. Ctrl-World, Wan-Move and Wan2.2-I2V are also reported as external baselines.

### Falsification Criterion
On BEHAVIOR-1K, a skeleton- or end-effector-conditioned model trained on the same data and base model comes within about 1 dB PSNR of the masked-visual-action model (a gap comparable to the reported per-method SEMs of 0.34-0.52 dB), or matches/beats it on LPIPS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1186x283 at 0x1CBE0021C40>

### Image Kind
table

### Caption
Table C1: Reconstruction metrics across datasets (mean ± SEM; best per column in bold).

### Arxiv Url
https://arxiv.org/abs/2607.19343

### Openreview Url
https://openreview.net/forum?id=VHMcZoypoo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.19343

###  Split
train

---

## Paper 719
### Arxiv Id
2607.19407

### Title
ITPEval: Benchmarking Formal Translation Across Interactive Theorem Provers

### Authors
['Jiayi Wu', 'Robert Joseph George', 'Animashree Anandkumar']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Interactive theorem provers (Lean 4, Rocq, Isabelle, HOL Light) each have their own logic, tactic language and library, so a theorem proved in one cannot be reused in another. Automatically translating formal statements and proofs between provers would let verified results move across ecosystems and would add training data for learning-based provers. Before this paper, the only benchmark for this task was Babel-formal, which covers 14 Lean-Rocq files. ITPEval builds a four-way aligned benchmark and asks which part of the problem is hard: differences in logical foundations, or differences in libraries and proof style.

### Method
The benchmark has two tiers. Tier A (controlled) is Babel-formal extended to all four provers: 16 self-contained, axiomatized items (64 files, 660 lemmas) that define their own objects and assumptions and use no prover libraries. Tier B (ecosystem) has 58 of Wiedijk's 'Formalizing 100 Theorems' that are formalized in all four provers (232 files, 4,924 lemmas), taken from Mathlib, Rocq libraries, Isabelle/AFP and HOL Light core. These files use library lemmas, local helper lemmas and prover-specific automation. Tier B also includes 316 miniF2F statements, which are used for statement translation only. Every item exists in all four provers, so there are 12 directed source-target pairs per item: 16x12 = 192 Tier A instances and 58x12 = 696 Tier B instances for proof translation.

In proof translation, the model receives a complete proof file in the source prover and must output only raw code for a complete file in the target prover. An output counts as passing only if the target prover accepts the entire file with exit code 0, with no sorry or placeholders and every lemma proved. Checking runs through the authors' itpeval verifier, which uses state-isolated warm backends. Five models are evaluated zero-shot with greedy decoding (T=0), one sample per instance (pass@1): GPT-5.5, Gemini 3.1 Pro Preview, Claude Sonnet 4.6, DeepSeek-V4-Pro and Qwen3-235B-A22B.

### Claim
On zero-shot proof translation (pass@1, verified by the target prover), GPT-5.5 translates 57/192 (29.7%) of the controlled Tier A (Babel-formal) directed pairs but only 36/696 (5.2%) of the ecosystem Tier B (Formalizing 100 Theorems) pairs. All five models score lower on Tier B (e.g. Gemini 3.1 Pro: 18.2% vs 1.4%).

### Claim Source
Table 4, page 6

### Metric
Proof-translation pass@1 (%): the fraction of directed source-target file pairs whose single greedy output compiles in the target prover with no placeholders. Higher is better. Per-tier numbers have no error bars. Appendix Table 9 gives 95% Wilson CIs only for the overall rates (GPT-5.5 overall 10.5% [8.6, 12.7]).

### Comparison
The same model and protocol on Tier A (Babel-formal, 192 directed pairs) vs Tier B (Formalizing 100 Theorems, 696 directed pairs), for each of five LLMs.

### Falsification Criterion
Running GPT-5.5 (or the strongest available model) under the same protocol gives Tier A and Tier B proof pass@1 rates within a few percentage points of each other, or Tier B at or above Tier A. A Tier A rate far below 29.7% for GPT-5.5 would also cast doubt on the reported numbers.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=680x291 at 0x1CBE0021D30>

### Image Kind
table

### Caption
Table 4. Proof translation pass@1 rates on 888 directed pairs. Tier A is consistently much easier than Tier B.

### Arxiv Url
https://arxiv.org/abs/2607.19407

### Openreview Url
https://openreview.net/forum?id=9f3XXAzxsR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.19407

###  Split
train

---

## Paper 720
### Arxiv Id
2607.19510

### Title
Total Variation Distance Estimation in Autoregressive Models

### Authors
['Eric Price', 'Kevin Tian', 'Zhiyang Xun', 'Yusong Zhu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Two engines serving the same LLM weights can produce different output distributions because of batching, kernels, quantization or bugs. Comparing them needs a distance between distributions over length-n sequences. KL divergence is the usual choice because it decomposes per token, but it becomes infinite when supports differ (e.g. under top-k truncation). Total variation (TV) distance is bounded and robust to this, but has no chain rule. The paper studies how many prefix queries are needed to estimate TV between two autoregressive models under sample access, exact logit access, and noisy logit access, where the returned probabilities are unbiased but noisy (relative variance σ²), as on real inference engines.

### Method
Using the mixture representation TV(π, µ) = E_{X∼(π+µ)/2}[|π(X) − µ(X)| / (π(X) + µ(X))], the estimator draws a trajectory X from the mixture and estimates π(X) and µ(X) by multiplying per-token probabilities, each averaged over r repeated noisy oracle queries. The single-level estimator uses one fixed repetition count r, which has a bias floor set by r. Algorithm 3 is a multilevel Monte Carlo version: it writes the level-L estimator as a telescoping sum over levels with increasing repetition counts r_0 < r_1 < ... < r_L, estimates each coupled increment Z_ℓ(X) − Z_{ℓ−1}(X) on the same trajectory X, and uses more cheap low-r samples and fewer expensive high-r samples.

Synthetic test (Appendix B.1–B.2): the binary autoregressive hard instance from Section 3.2 with n = 128, block-index length 12, p_active = 0.4, α = 0.49, so TV(π, µ) = 0.388 by enumeration. The noisy oracle adds zero-mean Gaussian noise with std σ·sqrt(p̂(1 − p̂)) to each realized next-token probability (unclipped; the r-averaged probability is clipped to [1e-12, 1] before the log). The single-level estimator with r = 256 is compared with 2-, 3- and 4-level schedules sharing the top level r = 256 ((32,256), (8,32,256), (1,8,32,256)) at matched oracle-call budgets, for σ ∈ {0.04, 0.5, 0.8}. The metric is the mean absolute error against the true TV.

### Claim
On the synthetic instance (true TV = 0.388) at noise level σ = 0.04, the 4-level schedule (1, 8, 32, 256) has mean absolute error of about 0.02 at ~5×10^5 oracle calls versus about 0.10 for the single-level r = 256 estimator at the same budget, and stays below the single-level error at every budget up to ~10^7 (the paper says it matches the single-level accuracy with roughly 7× less budget).

### Claim Source
Figure 6 (Appendix B.2), page 33

### Metric
Mean absolute error of the TV estimate against the enumerated true TV 0.388 (lower is better), as a function of oracle-call budget; error bars are shown but what they represent and the number of repetitions per point are not stated for this figure (Figure 11, same instance, uses 64 repetitions per point). Values below are read off the plot and approximate.

### Comparison
Multilevel Algorithm 3 (2-, 3-, 4-level schedules with top level r = 256) vs. the single-level estimator with r = 256, at matched oracle-call budget on the same synthetic instance and noise oracle

### Falsification Criterion
Re-running the synthetic experiment at σ = 0.04, the 4-level schedule's mean absolute error at budgets around 5×10^5 to 2×10^6 oracle calls is not clearly lower (e.g. less than 2× lower) than the single-level r = 256 estimator's at the same budget.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x505 at 0x1CBE0021D60>

### Image Kind
figure

### Caption
Figure 6: Mean absolute error against oracle-call budget for 1-, 2-, 3-, and 4-level instantiations of Algorithm 3 on the synthetic hard instance, at three noise levels σ ∈ {0.04, 0.5, 0.8}. Column titles report the variance ratio ρ_ℓ at each level of the deepest schedule.

### Arxiv Url
https://arxiv.org/abs/2607.19510

### Openreview Url
https://openreview.net/forum?id=NfXgepjfRz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.19510

###  Split
train

---
