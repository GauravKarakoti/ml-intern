# NeurIPS 2026 Papers — Batch 25

## Paper 241
### Arxiv Id
2603.25687

### Title
On Neural Scaling Laws for Weather Emulation through Continual Training

### Authors
['Shashank Subramanian', 'Alexander Kiefer', 'Arnur Nigmetov', 'Amir Gholami', 'Dmitriy Morozov', 'Michael Mahoney']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Data-driven weather emulators now match or beat numerical weather prediction, and their training budgets are growing quickly, yet there is little systematic work on how their accuracy scales with model size, data and compute. Chinchilla-style scaling studies are expensive because a cosine learning-rate schedule has to be retrained from scratch for every target budget. A constant learning rate with a short final cooldown (from LLM work) would let one run be checkpointed and cooled down at many budgets, but only if it performs at least as well as cosine. This paper tests that for weather emulation and then uses it to build IsoFLOP scaling curves.

### Method
The model is a minimal Swin Transformer (no hierarchy or relative position bias, pre-RMSNorm, QK-norm, coordinate positional encoding, patch size 4, window 9x18) that maps the ERA5 state at time t to t+6h. Data are 71 ERA5 variables at 0.25 degree (721x1440 grid), training years 1979-2016, validation 2017. Loss is plain one-step MSE on per-variable normalized fields. Optimizer is AdamW (weight decay 1E-4, grad clip 1), global batch size 16, 500 warmup iterations, float16 mixed precision.

For Table A2, a 115M-parameter Swin is trained with (a) a half-cosine decay schedule run from scratch to exactly 12K, 18K or 24K total iterations, and (b) a constant LR schedule that is cooled down to zero with a 1-sqrt shape over the final 5% of iterations, reaching the same 12K, 18K and 24K totals. Peak LR is swept independently for each schedule over {1E-4, 5E-4, 1E-3}. The reported number is the one-step validation MSE at the end of each run.

### Claim
For a 115M Swin trained on 0.25-degree ERA5 with one-step MSE, constant LR plus a 5% cooldown reaches lower validation loss than a cosine schedule at every matched budget and peak LR tested, e.g. at 24K iterations 0.0075 vs 0.0081 (LR 5E-4) and 0.0071 vs 0.0074 (LR 1E-3).

### Claim Source
Table A2, page 17 (also Figure 3a, page 7)

### Metric
One-step validation MSE on normalized variables (year 2017), lower is better; single runs, no error bars or seeds reported

### Comparison
Constant+cooldown (5% final iterations, 1-sqrt decay) vs. cosine decay trained from scratch to the same total iterations, at peak LRs 1E-4, 5E-4, 1E-3 and budgets 12K, 18K, 24K iterations

### Falsification Criterion
With matched budget and each schedule at its best peak LR, cosine reaches equal or lower validation loss than constant+cooldown, or the gap at the best LR is within the run-to-run spread across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x388 at 0x1CBD1E0D9A0>

### Image Kind
table

### Caption
Table A2: Independent LR sweeps for the 115M Swin. Validation loss at matched total iteration budgets (including cooldown); lower is better. Both schedules use global batch size 16. Constant+cooldown uses the final 5% of iterations for cooldown.

### Arxiv Url
https://arxiv.org/abs/2603.25687

### Openreview Url
https://openreview.net/forum?id=u9jpPYohUA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.25687

###  Split
train

---

## Paper 242
### Arxiv Id
2603.27650

### Title
V-CAST: Video Curvature-Aware Spatio-Temporal Pruning for Efficient Video Large Language Models

### Authors
['Xinying Lin', 'Xuyang Liu', 'Yiyu Wang', 'Teng Ma', 'Jiasheng Li', 'Zichen Wen', 'Wenqi Ren']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video large language models turn every sampled frame into hundreds of visual tokens, so long-video inference is dominated by the cost of the prefill stage over a very long context. Training-free token compression keeps only a fraction of visual tokens before they enter the LLM. Existing video-specific methods either split the video into segments, give every frame the same budget, or allocate budget by global frame uniqueness, and some merge tokens, which in models with 3D MRoPE (such as Qwen3-VL) moves merged tokens off their original (t, h, w) positions. This paper argues that a pruning rule that allocates budget to frames where the video's semantics change direction, and keeps tokens at their original positions, preserves more accuracy at the same budget.

### Method
V-CAST is applied to the projected visual tokens before the LLM. For each frame t it averages the P tokens into a mean vector, normalizes it to the unit sphere, and computes a curvature κ_t = 1 − cos(x̂_t − x̂_{t−1}, x̂_{t+1} − x̂_t) (boundary frames clamped). The global budget B = ⌊rTP⌋ is split over frames with p_t ∝ exp(κ_t / τ), τ = 0.7, rounded to integer budgets b_t by largest remainder and clipped to [k_min, P] (Algorithm 1, Appendix D; the main text says [0, P]).

Within each frame, tokens are scored by s_{t,i} = (1 − cos(x_{t,i}, x̄_t)) + min-max-normalized ‖x_{t,i}‖₂, and the top-b_t tokens are kept in their original order and original MRoPE coordinates (pruning, no merging). Evaluation uses LMMs-Eval on MVBench, LongVideoBench, MLVU and VideoMME with Qwen3-VL-8B-Instruct; 'Average' is the mean of MVBench, LongVideoBench, MLVU and VideoMME Overall. Baselines VisionZip, VidCom², FastVID, HoliTom and FlashVID were re-implemented by the authors under the same settings.

### Claim
On Qwen3-VL-8B-Instruct with 64 input frames, V-CAST gets the best average accuracy over MVBench, LongVideoBench, MLVU and VideoMME: 65.0 at 25% token retention (vs. 64.0 for VidCom², the best baseline) and 63.6 at 15% retention (vs. 62.1 for FastVID and 61.2 for VidCom²); the uncompressed model scores 67.0.

### Claim Source
Table 2, page 7

### Metric
Multiple-choice accuracy (%) averaged over four benchmarks, higher is better; single run per setting, no error bars or seeds reported

### Comparison
V-CAST vs. VisionZip, VidCom², FastVID, HoliTom (and FlashVID, which runs out of memory at 64 frames) at the same retention ratio and frame count on the same backbone

### Falsification Criterion
Re-running the 64-frame setting on Qwen3-VL-8B-Instruct, V-CAST's 4-benchmark average is not higher than the best of VidCom² and FastVID at both R = 25% and R = 15% (e.g. V-CAST ties or loses to VidCom² at 25%, or its lead over FastVID at 15% falls below ~0.5 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1038 at 0x1CBD1E0DAF0>

### Image Kind
table

### Caption
Table 2: Performance comparison with other baselines on Qwen3-VL-8B-Instruct across benchmarks under multiple settings. “Average” shows the mean performance across benchmarks.

### Arxiv Url
https://arxiv.org/abs/2603.27650

### Openreview Url
https://openreview.net/forum?id=4ZHrSIJv8q

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.27650

###  Split
train

---

## Paper 243
### Arxiv Id
2603.28130

### Title
MDPBench: A Benchmark for Multilingual Document Parsing in Real-World Scenarios

### Authors
['Zhang Li', 'Zhibo Lin', 'Qiang Liu', 'Ziyang Zhang', 'Shuo Zhang', 'Zidun Guo', 'Jiajun Song', 'Jiarui Zhang', 'Xiang Bai', 'Yuliang Liu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Document parsing turns page images into structured text (Markdown with formulas and tables in reading order) and supplies much of the pre-training data for LLMs. Existing benchmarks such as OmniDocBench and olmOCR-Bench mostly use clean digital-born pages in Chinese and English. So it is unclear how parsers handle low-resource or non-Latin-script languages, or documents photographed with a phone under real-world conditions such as folds, shadows, glare and odd angles.

### Method
MDPBench has 850 digital-born pages in 17 languages (academic papers, exam papers, newspapers, comics, handwritten notes, etc.). Each page was printed or shown on a screen and photographed three times (two indoor, one outdoor) under varied deformation, lighting, camera angle and background, giving 3,400 images in total. The split is 2,720 public and 680 private images. Ground truth (layout, reading order, text, LaTeX formulas, HTML tables) is produced on the digital-born pages: layout from the better of dots.ocr and PaddleOCR-VL, element content from the consensus of PaddleOCR-VL, dots.ocr and Qwen3-VL (Gemini-3-pro when their agreement is below 0.7), followed by manual correction and independent verification, in an OmniDocBench-compatible format. The paper describes no separate annotation of the photographed images, which implies they are scored against their source page's ground truth.

Scoring follows OmniDocBench preprocessing and element matching but aggregates at page level. Each page's score is the average of its element metrics: 1 - normalized edit distance for text and reading order, CDM for formulas, TEDS for tables. The benchmark score is the mean over pages. Headers, footers, page numbers and footnotes are ignored. Models get no hint about the language or whether the image is a photo. Table 2 reports the overall score, separate Digital-born and Photographed scores, per-language scores, and the private-split score.

### Claim
On MDPBench, every evaluated parser scores lower on photographed documents than on the digital-born originals. For the strongest open specialized models the gap is large: PaddleOCR-VL-1.5 drops from 87.4 to 75.2, dots.mocr from 90.5 to 77.2 and dots.ocr from 88.8 to 72.3, while Gemini-3-pro drops only from 90.4 to 85.1.

### Claim Source
Table 2, page 6

### Metric
MDPBench page-level score (0-100, higher is better; mean over pages of the per-page average of text 1-NED, formula CDM and table TEDS). Single run, no error bars or seeds reported.

### Comparison
Same model evaluated on the Digital-born subset vs. the Photographed subset, which shows the same source pages after printing or screen display and photographing

### Falsification Criterion
Running PaddleOCR-VL-1.5 (or dots.ocr / dots.mocr) on the public MDPBench split with the official evaluation code gives a Digital-born minus Photographed gap of less than about 5 points, or a photographed score at or above the digital score.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=983x616 at 0x1CBD1E0DBE0>

### Image Kind
table

### Caption
Table 2: Performance of general VLMs, specialized VLMs, and pipeline tools on MDPBench.

### Arxiv Url
https://arxiv.org/abs/2603.28130

### Openreview Url
https://openreview.net/forum?id=8AH1qOXLfG

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.28130

###  Split
train

---

## Paper 244
### Arxiv Id
2603.28407

### Title
MiroEval: Benchmarking Multimodal Deep Research Agents in Process and Outcome

### Authors
['Fangda Ye', 'Yuxin Hu', 'Pengxiang Zhu', 'Yibo Li', 'Ziqi Jin', 'Yao Xiao', 'Yibo Wang', 'Lei Wang', 'Zhen Zhang', 'Lu Wang', 'Yue Deng', 'Bin Wang', 'Yifan Zhang', 'Liangcai Su', 'Xinyu Wang', 'He ZHAO', 'CHEN WEI', 'Qiang Ren', 'Bryan Hooi', 'Bo An', 'Shuicheng Yan', 'Lidong Bing']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Deep research systems (OpenAI Deep Research, Gemini Deep Research, etc.) plan multi-step web investigations and write long, cited reports. Most benchmarks for them score only the final report against fixed rubrics, rarely include multimodal inputs such as images, PDFs or spreadsheets, and use synthetic queries that go stale. MiroEval is a 100-task benchmark (70 text-only, 30 multimodal) built from rewritten real user query patterns plus trend-grounded generated queries. It scores systems on report synthesis quality, agentic factuality checking, and the quality of the research process itself.

### Method
Each system's report and research-process trace on each task is scored on three dimensions. Synthesis: an LLM judge (GPT-5.1) builds task-specific dimensions, criteria and weights (adding a Grounding dimension and key facts extracted from attachments for multimodal tasks) and scores the report 0-10 per criterion, combined as a weighted sum. Factuality: the report is split into atomic statements, and an agent (GPT-5-mini on MiroFlow) checks each against web search and the task's attachments, labelling it RIGHT / WRONG / CONFLICT / UNKNOWN; the score is the per-task right ratio. Process: GPT-5.2 converts the trace into structured units and scores five intrinsic dimensions (breadth, depth, refinement, critical thinking, efficiency) plus process-report alignment (P→R, R→P, contradiction handling), combined as α·S_intrinsic + (1−α)·S_align. Overall is the average of the three dimensions, scaled to 0-100.

Reports were collected in March 2026 from each product's official interface. For the multimodal setting (30 tasks), the authors re-ran the full GPT judge pipeline two more times on four systems (OpenAI Deep Research, Gemini-3.1-Pro Deep Research, MiroThinker-1.7, MiroThinker-H1) and report all three runs with their mean and std (Table 12). The system outputs were fixed, so only the judge was re-run.

### Claim
On the 30 multimodal MiroEval tasks, MiroThinker-H1 scores an Overall of 74.1 ± 0.3 over three judge runs, above MiroThinker-1.7 (72.0 ± 0.3), OpenAI Deep Research (69.6 ± 0.6) and Gemini-3.1-Pro Deep Research (67.3 ± 0.6), and this ranking is the same in every run.

### Claim Source
Table 12, page 30 (single-run values for all systems in Table 3, page 12)

### Metric
MiroEval Overall score (0-100, higher is better), the average of Synthesis, Factuality and Process. ± is the std over 3 independent runs of the GPT judge pipeline on the same fixed system outputs; it does not cover variation in the systems' own generations.

### Comparison
MiroThinker-H1 vs. MiroThinker-1.7, OpenAI Deep Research and Gemini-3.1-Pro Deep Research, all scored on the same 30 multimodal tasks with the same judges

### Falsification Criterion
When the four systems' multimodal reports are scored with the MiroEval pipeline (released or freshly collected), MiroThinker-H1's Overall does not beat OpenAI Deep Research's by more than about 2 points, or the order H1 > 1.7 > OpenAI > Gemini changes.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1422x444 at 0x1CBD1E0DD60>

### Image Kind
table

### Caption
Table 12: Intra-judge stability on MultiModal (30 tasks). Three independent runs with the same GPT judge configuration. Each dimension reports scores from Run 1 / Run 2 / Run 3, followed by the mean and standard deviation.

### Arxiv Url
https://arxiv.org/abs/2603.28407

### Openreview Url
https://openreview.net/forum?id=iGWauw47NW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.28407

###  Split
train

---

## Paper 245
### Arxiv Id
2603.28730

### Title
SOLE-R1: Video-Language Reasoning as the Sole Reward for On-Robot Reinforcement Learning

### Authors
['Philip Schroeder', 'Thomas Weng', 'Karl Schmeckpeper', 'Eric Rosen', 'Stephen Hart', 'Ondrej Biza']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
A robot that could learn new manipulation skills from scratch with no hand-written reward, demonstrations or success detector would make robot RL far cheaper to set up. A natural idea is to ask a vision-language model to watch the robot and score task progress, and use that score as the reward. In practice, online RL actively searches for states where the reward model is wrong, so strong general VLMs such as GPT-5 and Gemini tend to be 'reward hacked': the policy finds camera views or poses that the model mistakes for success. Specialized video progress models (Robometer, RoboReward, ReWiND, etc.) are trained mostly on expert videos and also struggle off-distribution.

### Method
SOLE-R1 is Qwen3-VL-8B-Instruct fine-tuned to read a goal sentence plus a short window of video frames (first frame, recent frames, previous prediction) and output a per-timestep chain of thought followed by an integer progress value in [-100, 100]. Training uses SFT on about 4M reasoning traces (general spatial and multi-frame reasoning, embodied reasoning, and 1.2M synthesized progress traces from RoboCasa simulation with injected random-action failures and from Open X-Embodiment videos with temporal reversals), followed by GRPO with a reward for matching ground-truth progress.

For the claim, each reward model's predicted progress p_t is clipped and scaled into the reward r_t, which is the only learning signal. A DrQv2 (or SAC for Meta-World and real robot) agent starts from a random policy, observes wrist and external RGB plus proprioception, and is trained online with no ground-truth reward, demonstrations or task-specific tuning. Success is measured with the simulator's ground-truth success condition (any-timestep success, N = 20 evaluation episodes), averaged over 3 seeds in simulation. Baselines use the same RL setup with GPT-5, Gemini-3-Pro / Gemini Robotics-ER 1.5 (best of), Robometer, RoboReward, ReWiND and the best of TOPReward/LRM/VLAC/LIV as the reward model.

### Claim
Used as the sole reward for zero-shot online RL from a random policy, SOLE-R1 reaches at least 50% success on 24 of 40 manipulation tasks versus 7 for GPT-5 and 5 for the best Gemini model, e.g. RoboSuite Lift about 95% vs about 6% (GPT-5) and ManiSkill PickCube-v1 about 74% vs about 33% (GPT-5).

### Claim Source
Figure 3, page 7 (counts in Section 5.3 text, page 7)

### Metric
Ground-truth task success rate (%) of the final policy, higher is better; bars are mean over 3 seeds with error bars = standard error across seeds (real-world tasks: single seed, no error bar). Summary metric: number of tasks with success >= 50%.

### Comparison
SOLE-R1 reward vs. GPT-5, best of Gemini-3-Pro & Gemini Robotics-ER 1.5, Robometer, RoboReward, ReWiND, and best of TOPReward/LRM/VLAC/LIV, all plugged into the same online RL agent and hyperparameters.

### Falsification Criterion
With the released SOLE-R1 checkpoint and the paper's RL setup, SOLE-R1-rewarded policies fail to reach clearly higher success than GPT-5-rewarded ones on tasks where the figure shows a large gap (e.g. RoboSuite Lift, ManiSkill PickCube-v1, Meta-World faucet-open), i.e. the gap closes to within the seed standard error, or SOLE-R1 reaches >= 50% on far fewer than 24 of the 40 tasks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x638 at 0x1CBD1E0DE80>

### Image Kind
figure

### Caption
Figure 3: Zero-shot success rate of online RL across 40 tasks. We plot the mean and standard error across three random seeds (real-world experiments use a single seed, shown as a single value). In all experiments, the robot begins with a random policy and learns entirely through interaction with the task, guided only by the predicted rewards.

### Arxiv Url
https://arxiv.org/abs/2603.28730

### Openreview Url
https://openreview.net/forum?id=HvikTXllja

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.28730

###  Split
train

---

## Paper 246
### Arxiv Id
2603.28733

### Title
See it to Place it: Evolving Macro Placements with Vision Language Models

### Authors
['Ikechukwu Uchendu', 'Swati Goel', 'Karly Hou', 'Ebrahim Songhori', 'Kuang-Huei Lee', 'Wenjie (Joe) Jiang', 'Vijay Janapa Reddi', 'Vincent Zhuang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Macro placement in chip floorplanning arranges large blocks (macros) on a 2D canvas so that wiring is short; quality is commonly measured by half-perimeter wirelength (HPWL). Analytical placers such as DREAMPlace solve this as a differentiable wirelength-plus-density optimization and are the strongest current baseline, while learning-based placers (e.g. ChiPFormer) generalize poorly to unseen chips. The paper asks whether an off-the-shelf vision-language model, which can look at prior placements and their scores, can supply useful spatial guidance to an existing placer under a fixed budget of placement attempts, without any fine-tuning.

### Method
VeoPlace wraps an existing placer in an evolutionary loop. Each iteration runs 8 unguided placer rollouts, then sends the VLM (Gemini 3.6 Flash in the main result) a structured prompt containing an image of the canvas, macro sizes/colors, and C=25 prior placements with their gHPWL scores selected by a 'Top Stratified' strategy (cluster placements, favor high-scoring ones within a promising cluster). The VLM returns a rectangular target region for each of up to 256 macros (largest/most-connected first), and 8 guided rollouts are run. With a budget of 2,000 rollouts this is 125 VLM calls. The best placement in the history buffer is returned.

For the analytical placer, each VLM box is converted to an anchor at its bottom-left corner and a quadratic penalty lambda_A * sum ||x_i - x_hat_i||^2 is added to DREAMPlace's wirelength + density objective (lambda_A = 0.01 for all designs; lambda_A = 0 recovers plain DREAMPlace). Invalid or overlapping boxes are dropped. All placements are legalized and scored by global HPWL after standard-cell placement, on a 512x512 grid.

### Claim
On all 8 ICCAD 2015 Superblue benchmarks, VeoPlace-guided DREAMPlace 4.3.0 (VP+DP) attains lower best-of-2,000-rollouts gHPWL than DREAMPlace 4.3.0 alone under the same rollout budget, with reductions from 0.5% (superblue16) to 4.4% (superblue10).

### Claim Source
Table 3, page 8

### Metric
best gHPWL observed over 2,000 rollouts (x1e7, lower is better), mean +/- standard error over 5 seeds

### Comparison
VP+DP vs. DP 4.3.0 (matched budget, legalization and evaluation). Other columns are published numbers from prior work and are not part of the core claim.

### Falsification Criterion
VP+DP mean gHPWL is not lower than DP 4.3.0 on one or more of the 8 benchmarks, or the gap is within seed noise.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x325 at 0x1CBD1E0DEE0>

### Image Kind
table

### Caption
VeoPlace-guided DREAMPlace (VP+DP) vs. DREAMPlace 4.3.0 (DP) and Superblue baselines reported by Xue et al. All columns report gHPWL (x1e7, lower is better). VP+DP uses Gemini 3.6 Flash and one global anchor weight lambda_A=0.01 on all designs. VP+DP/DP report mean +/- standard error of the best gHPWL observed across five seeds with 2,000 rollouts. Percentages compare VP+DP to matched DP 4.3.0.

### Arxiv Url
https://arxiv.org/abs/2603.28733

### Openreview Url
https://openreview.net/forum?id=IKB3YFHXxH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.28733

###  Split
train

---

## Paper 247
### Arxiv Id
2603.28767

### Title
Gen-Searcher: Reinforcing Agentic Search for Image Generation

### Authors
['Kaituo Feng', 'Manyuan Zhang', 'Shuang Chen', 'Yunlong lin', 'Kaixuan Fan', 'Yilei Jiang', 'Hongyu Li', 'Dian Zheng', 'Chenyang Wang', 'Xiangyu Yue']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Text-to-image models only know what was in their pretraining data, so they often fail on prompts that need specific or recent real-world facts, such as a particular landmark, a public figure, a game character, or a numeric fact that must be written correctly in the image. Retrieval-augmented generators rely on static databases and one-shot similarity retrieval, and prompt-based web-search workflows are hand-designed and untrained. The paper asks whether a multimodal LLM agent trained with SFT and agentic RL to do multi-hop text and image web search can write better grounded prompts and pick better reference images for a frozen image generator.

### Method
Gen-Searcher is Qwen3-VL-8B-Instruct equipped with three tools: search (web text search returning URLs and snippets), image_search (web image search from a text query), and browse (a webpage summary produced by Qwen3-VL-30B-A3B-Instruct). Given a knowledge-intensive prompt, the agent searches over multiple turns (during RL training capped at 10 turns and 5 returned images per turn; at inference temperature 0.6, top-p 0.9, 64K max context) and outputs a grounded generation prompt plus selected reference images, which are passed to a frozen generator (Qwen-Image for text-only input, Qwen-Image-Edit when reference images are given). If the agent fails to produce an answer, the original prompt is used. The agent is trained with SFT on Gen-Searcher-SFT-10k (trajectories from Gemini 3 Pro) and then GRPO on Gen-Searcher-RL-6k with reward R = 0.5 * K-Score(image) + 0.5 * text reward (GPT-4.1 scores, on a five-level scale, whether the grounded prompt contains enough correct information); rollout images during RL are generated by a fixed Qwen-Image-Edit-2509.

Evaluation is on KnowGen, 630 human-verified held-out prompts in two subsets (Science & Knowledge, Pop Culture & News), with ground-truth images from Nano Banana Pro. GPT-4.1 compares the generated image with the prompt and the GT image and scores faithfulness, visual correctness, text accuracy and aesthetics in {0, 0.5, 1}; K-Score = 0.1 F + 0.4 VC + 0.4 TA + 0.1 A (text accuracy is dropped when no text is required), averaged over the two subsets and reported on a 0-100 scale. The 'workflow' baseline in Table 3 uses the same untrained Qwen3-VL-8B-Instruct as the search agent in a manually designed prompt-based search workflow with the same generator.

### Claim
On KnowGen with Qwen-Image as the generator, the trained Gen-Searcher-8B agent achieves an overall K-Score of 31.52, versus 22.91 for an untrained Qwen3-VL-8B-Instruct prompt-based search workflow and 14.98 for Qwen-Image alone (SFT-only agent: 28.15).

### Claim Source
Table 3, page 11

### Metric
KnowGen overall K-Score (0-100, higher is better; GPT-4.1 judge, mean of the two subset scores). Single run, no seeds, standard deviations or confidence intervals reported.

### Comparison
Qwen-Image + Gen-Searcher (SFT + dual-reward RL) vs. Qwen-Image + untrained prompt-based search workflow with the same Qwen3-VL-8B agent; also SFT-only and single-reward RL variants and no-search Qwen-Image

### Falsification Criterion
Re-evaluating the released Gen-Searcher-8B and the untrained Qwen3-VL-8B workflow with Qwen-Image on KnowGen gives a K-Score gap much smaller than ~8.6 points (e.g. under 3 points) or within run-to-run variation from repeated generation/judging, or Gen-Searcher does not beat the workflow.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=811x455 at 0x1CBD1E0DFD0>

### Image Kind
table

### Caption
Table 3: Ablation Study.

### Arxiv Url
https://arxiv.org/abs/2603.28767

### Openreview Url
https://openreview.net/forum?id=M0ZcmOLHIp

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.28767

###  Split
train

---

## Paper 248
### Arxiv Id
2603.29501

### Title
Target-Aligned Reinforcement Learning

### Authors
['Leonard S. Pleiss', 'James Harrison', 'Maximilian Schiffer']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Value-based deep RL algorithms such as DQN and SAC regress the online Q-network onto bootstrapped targets computed by a target network, a lagged copy of the online network. Lagging the targets stabilizes training but makes them stale: slower target updates (large hard-update interval K or small Polyak coefficient tau) give more stability but less recent learning signals. The usual practice is to tune K or tau globally, which trades one property against the other for all transitions at once.

### Method
TARL compares two TD errors for each sampled transition: the standard offline error from the target network, delta_bar = r + gamma * max_a Q(s', a; theta_bar) - Q(s, a; theta), and the online error delta computed the same way but with the online parameters theta for the next state. The alignment score A is 1 if delta and delta_bar have the same sign and |delta| >= |delta_bar| (the online network fully supports the offline step); otherwise A = |delta| / (|delta| + |delta - delta_bar| + 1e-8). The regression target is unchanged: selected transitions are still regressed onto the offline target.

Alignment-based oversampling: at each update, sample m + b transitions uniformly from the replay buffer, compute A for each, and train on the m with the highest A. In the main experiments b = m (sample 64, keep 32). On MinAtar (Asterix, Breakout, Freeway, Space Invaders), DQN uses learning rate 2.5e-4, buffer 1e5, batch 32, learning starts 5,000, gamma 0.99, target update interval 1,000, Adam, 2M timesteps, 5 seeds. Baselines are vanilla DQN and DQN with batch size 64 (same forward passes as TA-DQN). The metric is nAUC: the mean over 100 evaluations (5 episodes each) of max(0, (R_t - R_min)/(R_max - R_min)), with R_min the random-agent return and R_max the best return across all runs in Table 6.

### Claim
On four MinAtar games with DQN (2M steps, 5 seeds, batch 32), target-aligned oversampling (sample 64, keep the 32 most aligned) raises mean nAUC from 0.292 (DQN) and 0.340 (DQN with batch 64) to 0.420, and TA-DQN beats both baselines in every game (e.g. Asterix 0.272 vs. 0.090 and 0.096).

### Claim Source
Table 6 (top block), page 16; curves in Figure 5 (page 9) and Figure 10 (page 18)

### Metric
Normalized area under the learning curve (nAUC, in [0, 1], higher is better), computed from median-over-5-seeds evaluation returns min-max normalized per game across all runs in Table 6; no ± or seed spread is reported

### Comparison
TA-DQN (b = m) vs. vanilla DQN (batch 32) and DQN (2m) (batch 64, matched forward passes), identical hyperparameters otherwise

### Falsification Criterion
Using the stated hyperparameters and 5 seeds, TA-DQN's mean nAUC across the four games is not above both DQN and DQN (2m) by a margin clearly larger than the seed-to-seed spread, or TA-DQN fails to beat DQN (2m) in at least two of the four games.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x825 at 0x1CBD1E0E180>

### Image Kind
table

### Caption
Table 6: Normalized area under the learning curve for all ablations in Figure 5. Evaluation returns are min-max normalized per game across all runs in this table to enable comparability within each column.

### Arxiv Url
https://arxiv.org/abs/2603.29501

### Openreview Url
https://openreview.net/forum?id=geGOtycFCT

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.29501

###  Split
train

---

## Paper 249
### Arxiv Id
2603.29654

### Title
Concept frustration: Aligning human concepts and machine representations

### Authors
['Christopher R. S. Banerji', 'Enrico Parisini', 'Christopher J Soelistyo', 'Ahab Isaac', 'Alessandro Barp']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Concept bottleneck models (CBMs) predict an outcome through a small set of human-defined concepts, which makes them interpretable but hurts them when the concept set (the ontology) misses task-relevant information. To fix an ontology you first need a way to detect that it is incomplete. Prior work compared supervised CBM concept directions with unsupervised sparse-autoencoder (SAE) features in Euclidean space. This paper defines 'concept frustration', where an unobserved concept induces relations between known concepts that contradict their own correlation structure (like a frustrated triangle in a spin system), and argues that it can only be detected in a task-aligned geometry.

### Method
On an activation space A, three models are trained: a one-hidden-layer ReLU black-box classifier p(y|a) (width 128), an SAE with dictionary D (rows = unsupervised directions), and a jointly trained linear CBM ĉ = Qa with a linear sigmoid task head (concept-loss weight 1). The task-aligned metric F̄_A is the average of the closed-form Fisher information p(a)(1−p(a)) g(a)g(a)^T (g = gradient of the black-box logit wrt a) over training activations with p(a) in (0.2, 0.8). Cosine similarities in this metric give S (CBM concept vs SAE atom) and Z (CBM concept vs CBM concept). A triplet (q_r, q_l, d_j) is frustrated if sign(Z_rl) ≠ sign(S_rj S_lj); pairwise frustration is the largest |S_rj S_lj| over frustrating j (0 if none), and the global frustration γ^{F_A} is its mean over all known-concept pairs. γ^E is the same with plain Euclidean cosine similarities.

Synthetic data: concepts χ = (χ_k, χ_u) ~ N(0, B(α)) with k = 50 concepts, k_known ∈ {10, 20, 30, 40}; B_kk fixed, cross-covariance M(α) where each unknown concept mediates one known pair (i, j) with entries b_ij|α| and −sign(α)|b_ij||α|, and B_uu = B_temp + M^T B_kk^{-1} M, so Cov(χ_k) is identical across α. α = −1 reinforces the known-known correlation signs (consistent), α = 0 makes known and unknown independent, α = +1 opposes them (frustrated). Activations a = Φχ + ε (r = 64, Φ ~ N(0,1), σ_a = 0.3); task y = 1{(1−ω)ψ*_k·χ_k + ωψ*_u·χ_u + η > 0}, σ_y = 1.5, ω ∈ {0, 0.25, 0.5, 0.75, 1}. That is 60 regimes x 10 seeds = 600 datasets, n = 8000 each, 75:25 train/test split. Model and training hyperparameters (BB width 128, CBM concept-loss weight 1, Adam, batch 512, BB and CBM lr 1e-3 for 30 epochs, SAE lr 2e-3 for 60 epochs) are stated only for the treasure-hunter task (Methods 4.3) and are presumably reused here; Section 4.6 does not restate them. Regimes are compared with paired Wilcoxon signed-rank tests and Hodges-Lehmann median shifts.

### Claim
Across 600 matched synthetic datasets, the task-aligned global frustration γ^{F_A} is higher in the frustrated regime (α = +1, mean 3.67e-2, 95% CI [3.31, 4.04]e-2) than in the consistent (α = −1, 2.76e-2 [2.51, 3.02]e-2) and independent (α = 0, 1.60e-2 [1.48, 1.71]e-2) regimes (paired Wilcoxon p < 1e-4), while Euclidean γ^E barely changes (7.99e-3 vs 7.43e-3 vs 7.62e-3).

### Claim Source
Supplementary Table S2, page 29 (main-text Figure 5A, page 14)

### Metric
Global frustration γ (mean pairwise frustration, in [0, 1]); higher means more detected frustration. Values are means over the 200 datasets per α with 95% confidence intervals; paired comparisons are Hodges-Lehmann median differences with 95% CI and paired Wilcoxon signed-rank p-values over matched datasets.

### Comparison
γ^{F_A} at α = +1 vs α = −1 and vs α = 0 on matched datasets (same regime parameters and seed); contrasted with the Euclidean analogue γ^E computed from the same models

### Falsification Criterion
Re-running the synthetic experiment, γ^{F_A} at α = +1 is not clearly above α = −1 (paired median difference CI includes 0, or the α = +1 and α = −1 mean CIs overlap substantially), or γ^E separates α = +1 from α = −1 by a relative margin comparable to γ^{F_A} (~33%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1283x1636 at 0x1CBD1E0E1E0>

### Image Kind
table

### Caption
Supplementary Table S2: Summary statistics across concept regimes defined by α. The upper block reports regime means with 95% confidence intervals together with the paired comparison between the frustrated (α = 1) and consistent (α = −1) settings. The lower block reports paired Hodges–Lehmann median shift estimates with 95% confidence intervals and paired Wilcoxon signed-rank p-values for comparisons against the independent baseline (α = 0).

### Arxiv Url
https://arxiv.org/abs/2603.29654

### Openreview Url
https://openreview.net/forum?id=sq7mf1Xca5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.29654

###  Split
train

---

## Paper 250
### Arxiv Id
2604.00004

### Title
LinearARD: Linear-Memory Attention Distillation for RoPE Restoration

### Authors
['Ning Yang', 'Hengyu Zhong', 'Wentao Wang', 'Baoliang Tian', 'Yuan Zhou', 'Haijun Zhang', 'Jun Wang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Extending an LLM's context window by rescaling its Rotary Position Embeddings (e.g. Position Interpolation, PI) lets it read longer inputs but badly hurts short-context accuracy, because the rescaled rotations distort the attention patterns learned in pretraining. The usual fix, continued pre-training (CPT) on long text, needs hundreds of millions of tokens. Restoration distillation (e.g. LongReD) instead trains the rescaled model to match the original model's hidden states on short inputs. This paper argues that matching attention-level structure directly is a more data-efficient way to restore the model, and builds a memory-efficient kernel to make dense attention-level distillation feasible.

### Method
The teacher is the frozen base model with native RoPE; the student is the same model with PI-scaled RoPE (LLaMA2-7B: 4K to 32K, 8x). Stage 1 (ARD) runs both on short sequences (4K for LLaMA2, from PG19) and minimizes the forward KL between teacher and student row-wise softmax distributions of the final layer's Q/Q, K/K and V/V self-relation matrices (softmax(XX^T/sqrt(d) + causal mask) for X in {Q, K, V}), with equal weights. Only the Q/K/V projections are trained, via LoRA (r = 1024, alpha = 2048), AdamW at LR 2e-5 with cosine decay. A tiled Triton-style kernel stores only per-row log-sum-exp values and recomputes logits in the backward pass, so the n x n matrices are never materialized.

Stage 2 merges the adapter and runs a short CPT at 32K on SlimPajama. For the 4.25M budget on LLaMA2-7B, Stage 1 is 144 steps x 2 GPUs x 2 seqs x 4K = 2.36M tokens and Stage 2 is 16 steps x 4 seqs x 32K = 2.10M tokens. Baselines at the same 4.25M-token budget are direct CPT under PI (8 steps x 17 seqs x 32K) and LongReD (hidden-state restoration distillation). Short-context performance is the mean of 8 lm-evaluation-harness tasks (MMLU 5-shot, MathQA 4-shot, BoolQ 3-shot, ARC-C 25-shot, LAMBADA, OBQA, PIQA, SIQA 0-shot); long-context performance is RULER (12 tasks) averaged over 8K, 16K and 32K.

### Claim
On LLaMA2-7B extended from 4K to 32K with PI (8x), using a 4.25M-token training budget, LinearARD reaches a short-text average of 50.93 (93.1% of the native 54.69) and RULER 63.0, versus 41.44 / 0.035 for LongReD and 41.03 / 0.040 for CPT at the same budget.

### Claim Source
Table 1, page 9 (per-length RULER in Tables 11-12, token accounting in Table 6, Appendix B)

### Metric
Mean accuracy (%) over 8 short-text benchmarks (higher is better) and RULER average over 8K/16K/32K (higher is better); single runs, no error bars or seeds reported

### Comparison
LinearARD (ARD + 2M-token CPT) vs. direct CPT and LongReD, all PI 8x on LLaMA2-7B with a matched 4.25M-token budget; native 4K model and untrained PI model as reference points

### Falsification Criterion
With a 4.25M-token budget on LLaMA2-7B under PI 8x, LinearARD's 8-task short-text average is not at least ~5 points above a reasonably tuned CPT or LongReD run at the same budget, or its RULER average is not far above theirs (e.g. a properly run budget-matched CPT scores well above zero on RULER and comes close to LinearARD).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x900 at 0x1CBD1E0E2D0>

### Image Kind
table

### Caption
Table 1: Main results on short-text benchmarks and long-context robustness. Short-text accuracy in percent is reported across eight benchmarks and their mean, Avg. CW: context window; PE: RoPE scaling; Rec.: recovery relative to native; RULER: average over 8K, 16K, and 32K, with per-length breakdowns in App. G. Token budgets use units of 2^20 tokens across all stages, detailed in App. B. Bold marks the best trained result per backbone and budget group. LAMB.: LAMBADA; OBQA: OpenBookQA; ARC-C: ARC-Challenge.

### Arxiv Url
https://arxiv.org/abs/2604.00004

### Openreview Url
https://openreview.net/forum?id=yE1HoBJPO6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.00004

###  Split
train

---
