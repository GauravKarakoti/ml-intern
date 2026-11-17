# NeurIPS 2026 Papers — Batch 75

## Paper 741
### Arxiv Id
2608.13783

### Title
Doomed to Re-Annotate, Forever: The ImageNet Story

### Authors
['Illia Volkov', 'Nikita Kisel', 'Tetiana Mishkina', 'Klara Janouskova', 'Jiri Matas']

### Presentation
spotlight

### Track
evaluations_datasets

### Difficulty
standard

### Background
Top-1 accuracy on the ImageNet-1k validation set is still the most widely reported number in visual recognition, yet its original 2012 labels are single-label, often wrong, and miss other objects in the image. Earlier relabeling efforts (ReaL, multilabel annotations, ImageNetMultiLabel) kept the original problematic class taxonomy. This paper re-annotates all 50,000 validation images from scratch as multilabel, localized annotations with revised class definitions (ReImageNet / ReGT), and asks how model accuracy and model rankings change when evaluated on corrected labels.

### Method
Seven trained in-house annotators labeled every ImageNet-1k object that is noticeable at first viewing, with bounding boxes and attributes, assisted by OWLv2 proposals and OpenCLIP top-20 predictions, followed by a verification pass using MLLM predictions localized by SAM3. They report that 3.8% of images contain no ImageNet-1k class (set N, excluded from evaluation), 33.3% are multilabel, and about 12% of the original labels are incorrect.

Evaluation uses top-1 ReaL-style accuracy (Eq. 1): a model's single prediction counts as correct if it lies in the image's ReGT label set extended with equivalent class pairs (e.g. laptop = notebook computer). The same models are scored on the same 48,114 images (A\N) against the original labels (ImGT) and against ReGT. Models: MLLMs (GPT-5.4, Qwen3-VL-235B-A22B-it, Gemma-4-31B-it) prompted open-world with free-text answers mapped to classes via a text encoder (Qwen3-Embedding-8B / SigLIP 2 text encoder), zero-shot VLMs (SigLIP so400M/14-384, SigLIP 2 so400M/16-384, SigLIP 2 ViT-g-opt-384), DINOv3 ViT-7B with k-NN (k=11), and supervised ImageNet classifiers (EfficientNetV2-XL, EfficientNet-L2, EVA-02 ViT-L-14-448 from timm).

### Claim
On the 48,114 ImageNet-1k validation images with at least one valid class, switching from the original labels to ReGT raises top-1 accuracy much more for language-supervised models (Gemma 4: 69.48 -> 74.87, +5.39; Qwen3-VL +6.09; SigLIP2 +2.61) than for supervised ImageNet classifiers (EffNet-L2 +0.70; EVA-02: 91.33 -> 91.38, +0.05).

### Claim Source
Table 1, page 7

### Metric
Top-1 accuracy (%) on A\N (48,114 images), higher is better; correct if the prediction is in the label set (ReGT labels plus equivalent classes, or the original label for ImGT). Single run, no error bars or confidence intervals reported.

### Comparison
Same model, same images: accuracy against ImGT vs. against ReGT; compared across model families (MLLMs and VLMs vs. supervised ImageNet models).

### Falsification Criterion
Using the released ReGT labels, the ImGT->ReGT gain for an open MLLM (Gemma 4 or Qwen3-VL) or zero-shot SigLIP 2 is not clearly larger than for EVA-02 / EfficientNet-L2 (e.g. the language-supervised gain falls below ~1.5 points, or the supervised models gain comparably).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x544 at 0x1CBE00234D0>

### Image Kind
table

### Caption
Table 1: Recognition accuracy Acc on image categories defined in Fig. 4 for MLLMs (top), VLMs (middle) and supervised models (bottom). Subscripts denote the number of images in a category. Images in N contain no valid ImageNet-1k class and are excluded from evaluation. Increase in accuracy on ReGT with respect to ImGT is shown for A\N48114.

### Arxiv Url
https://arxiv.org/abs/2608.13783

### Openreview Url
https://openreview.net/forum?id=HvYVosmFBa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.13783

###  Split
train

---

## Paper 742
### Arxiv Id
2608.14070

### Title
InstructVVT: Instruction-Driven Video Virtual Try-On without Auxiliary Spatial Priors

### Authors
['Dingbao Shao', 'Song Wu', 'Xinyu Chen', 'Qian Wang', 'Jiahang Li', 'Kuai Jiang', 'Jiang Lin', 'Yuhang Liu', 'Chen Ziyu', 'Duo Li', 'Hu Jiaxin', 'Shengrong Gu', 'Ziheng Tang', 'Liu Rongrong', 'Yanlun Peng', 'Liang Li', 'Junlan Feng', 'Lujia Jin', 'Ting Zhang', 'Jian Yang', 'Zili Yi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Video virtual try-on replaces the clothing of a person in a video with a reference garment, and must keep identity, body shape, motion, camera, background and temporal coherence intact. Existing video try-on systems get their editing control from auxiliary spatial priors such as human or garment masks, parsing maps, DensePose, skeletons or garment lines. These come from external estimators or manual annotation, which can fail on in-the-wild videos with occlusion, large camera motion or several people. General instruction-guided video editors avoid these priors, but they tend to drift from the reference garment and change regions that should stay the same.

### Method
InstructVVT is a latent video Diffusion Transformer (Wan2.1-style backbone) whose only inputs at inference are the source video, a reference garment image and a natural-language instruction. It uses three conditioning pathways. (1) The source-video VAE latent is concatenated channel-wise with the noisy latent before a widened patch embedding; the new channels are zero-initialized. (2) A Qwen3-VL-8B MLLM with LoRA and learnable query tokens reads four sampled source frames, the garment and the instruction. An MLP connector projects the query-token hidden states into 'edit tokens', which replace the T5 text embeddings in DiT cross-attention. (3) The VAE-encoded garment passes through a separate garment patch embedding, and the resulting tokens are concatenated with the video tokens in DiT self-attention, then discarded before decoding.

Training runs three supervised flow-matching stages on TripVVT-10K, 10K synthesized ViViD video triplets and about 100K synthesized image triplets (8 H100s, 60K steps in total, batch 1). DiffusionNFT post-training follows (180 steps, batch 30, 40 H100s). Its reward is the expected 0-5 score computed from the first-token logits of the score tokens of a frozen Qwen3-VL-32B prompted with a try-on rubric, normalized to [0, 1]. Evaluation on TripVVT-Bench uses 100 in-the-wild videos (49 frames, 832x480) with MLLM-generated instructions. Open-source baselines run from their official checkpoints, with their required masks and poses produced by their official preprocessing.

### Claim
On TripVVT-Bench (100 in-the-wild videos), InstructVVT, using no inference-time masks or poses, beats the best spatial-prior baseline TripVVT on VFID_I (12.86 vs. 20.72), VFID_R (0.140 vs. 0.316) and LPIPS (0.0615 vs. 0.1053), and is better than all seven baselines on all three metrics.

### Claim Source
Table 2, page 8

### Metric
VFID_I (I3D-based video FID, lower is better), VFID_R (ResNeXt-based video FID, lower is better), LPIPS against target video (lower is better); single run, no error bars or seeds reported

### Comparison
InstructVVT vs. ViViD, CatV2TON, MagicTryOn, TripVVT (open-source try-on models given masks/poses from their official pipelines), UniVideo (open-source general video editor), Kling 1.6 and Kling O3 (commercial editors)

### Falsification Criterion
Re-evaluating InstructVVT and TripVVT on TripVVT-Bench with the benchmark's metric scripts gives InstructVVT a VFID_I or VFID_R that is not clearly below TripVVT's (e.g. the 20.72 -> 12.86 VFID_I gap shrinks to within the variation seen across sampling seeds), or its LPIPS is not below every baseline's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x322 at 0x1CBE0023650>

### Image Kind
table

### Caption
Quantitative comparison with other methods on TripVVT-Bench. User preference reports first-place vote ratios from the four-method shortlist study; methods outside the shortlist are marked by "–". Best results are shown in bold, and second-best results are underlined; ties share the same rank, with the next distinct value marked as second-best when applicable.

### Arxiv Url
https://arxiv.org/abs/2608.14070

### Openreview Url
https://openreview.net/forum?id=nxlHQt3QrN

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.14070

###  Split
train

---

## Paper 743
### Arxiv Id
2608.15008

### Title
Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents

### Authors
['Wei-Chieh Huang', 'Weizhi Zhang', 'Yuchen Wu', 'Yankai Chen', 'Eric Hanchen Jiang', 'Wooseong Yang', 'Yiwei Yang', 'Henry P Zou', 'Hanrong Zhang', 'Ying Nian Wu', 'Haolun Wu', 'Kai-Wei Chang', 'Philip S Yu', 'Steve Liu', 'Aylin Caliskan']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Long-horizon LLM agents need persistent memory, and many memory designs exist: vector indices, gist records, note graphs, knowledge graphs, hierarchical trees, distilled strategies, LoRA adapters and KV-cache or full-context buffers. Published systems are usually evaluated on one or two dialogue benchmarks, with different backbones and pipelines. That makes it hard to tell which storage medium (the 'substrate') should be used in which regime. This paper holds the harness, backbone, prompts, auxiliary LLM and judge fixed and varies only the memory substrate, across user-centric QA (LoCoMo, LongMemEval-S, MemoryAgentBench) and agent-centric tasks (ALFWorld, BigCodeBench-Hard).

### Method
The paper implements 11 memory methods (M1-M11) in one harness. Every substrate that embeds text uses text-embedding-3-small, and GPT-4o-mini is the auxiliary LLM for memory writing and management. M1 is dense-vector top-k over utterances and M2 is BM25 top-k (both k=10 on LoCoMo). M3 is a ReadAgent-style gist index: an LLM picks which pages to expand. M4 is A-Mem evolving notes. M5 is a LightRAG dual-level graph: at write time GPT-4o-mini extracts entities and relations into a KG next to a chunk vector index, and at read time 'mix' mode fuses KG traversal with dense chunk search by reciprocal rank fusion. M6 is a RAPTOR collapsed tree and M8 is MemSkill-style skill bundles read by a zero-shot LLM. M9 is a LoRA adapter (r=8) trained on auxiliary QA pairs, M10 is the full context truncated at the window, and M11 is an EpiCache-style episode re-prefill.

For the claim, each substrate ingests the 10 LoCoMo dialogues and answers all 1,986 questions with the Qwen3-8B backbone (vLLM, temperature 0). The metric P4 is the fraction of answers that GPT-4o-mini, as a judge with fixed templates, labels correct. Each substrate keeps the hyperparameters of its reference implementation, so retrieved-token budgets differ across substrates.

### Claim
On LoCoMo (1,986 questions) with Qwen3-8B, the LightRAG-style dual-level graph substrate M5 reaches LLM-judge accuracy P4 = 0.648. That is above all 9 other substrates; the next best are full context M10 at 0.589, gist index M3 at 0.562 and dense vector M1 at 0.561.

### Claim Source
Table 1, page 6 (M5 confirmed as best fixed substrate in Table 12, page 37)

### Metric
P4: GPT-4o-mini LLM-judge accuracy (higher is better), single greedy run. No CI for this cell. Appendix E.1 states that rerun variation is at most 0.02 on the [0,1] scale (M2 and M10 reproduce bit for bit).

### Comparison
M5 (dual-level KG + vector graph) vs. M1 dense vector, M2 BM25, M3 gist index, M4 evolving notes, M6 hierarchical tree, M8 skill bundles, M9 LoRA adapter, M10 full context, M11 episode re-prefill. Same backbone, auxiliary LLM, encoder, prompts and judge.

### Falsification Criterion
On LoCoMo with Qwen3-8B, M5's P4 is not higher than every other substrate's P4, or its lead over the best other substrate (the paper reports M10 at 0.589) is 0.02 or less, i.e., inside the reported rerun variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1155x1216 at 0x1CBE00236B0>

### Image Kind
table

### Caption
Table 1: Memory substrates on LoCoMo, LME-S, and MAB (LRU, TTL, CR). P4 ↑: LLM-judge score; E15 ↓: per-query latency (s). Within each model band, green and red mark the per-column best and worst; bold marks the per-model P4 winner on each benchmark.

### Arxiv Url
https://arxiv.org/abs/2608.15008

### Openreview Url
https://openreview.net/forum?id=tyh2XeFgOJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.15008

###  Split
train

---

## Paper 744
### Arxiv Id
2608.15788

### Title
ChainSpace: A Chained-Reasoning Paradigm for Spatial Intelligence

### Authors
['Xiaohan Zhang', 'Feng Gu', 'Xudong Rao', 'Xuhao Pan', 'Tao Wei', 'Pan Zhou', 'Kun Zhan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Spatial-intelligence benchmarks and training sets for multimodal LLMs usually pose independent question-answer pairs about a video, which lets models answer from local cues or priors without keeping a coherent picture of the scene. The paper argues that spatial reasoning should instead be posed as chains of dependent questions over a shared spatial state, so that later answers must stay consistent with constraints established earlier, and that such chained supervision is a more data-efficient training signal.

### Method
ChainSpace-Pipeline generates training data in simulation: ProcTHOR houses, AI2-THOR exploration trajectories, and for each trajectory four 3-round question chains (object count, appearance order, relative direction, route plan) whose later rounds depend on earlier answers. About 50K chained samples are used to fully fine-tune Qwen3-VL-8B-Instruct (ViT frozen, 1 epoch, lr 1e-7, DFT loss, 8x H20).

Evaluation uses ChainSpace-Bench (326 real RoomTour3D videos, 1,304 three-round chains, human-annotated) scored by per-question accuracy and a weighted Chain-Aware Score that rewards pairwise and full-chain correctness. The key control (Table 5) is an Independent-QA model trained on the same videos, questions and answers with the previous ground-truth answer pasted into each later question, so only the cross-round dependency structure differs.

### Claim
Holding backbone, videos, questions, answers and training configuration fixed, chained supervision improves Qwen3-VL-8B on ChainSpace-Bench (avg. question accuracy 0.3344 -> 0.3510, Chain-Aware Score 0.1522 -> 0.1687) whereas the de-chained Independent-QA control does not (0.3236, 0.1482), and the chained model also beats the control on VSI-Bench, MMSI-Bench and MindCube.

### Claim Source
Table 5, page 10

### Metric
ChainSpace-Bench avg. question accuracy and Chain-Aware Score; VSI-Bench (MRA/Acc), MMSI-Bench (Acc), MindCube (Acc)

### Comparison
ChainSpace-Pipeline-8B vs. Independent-QA Control (8B) vs. untuned Qwen3-VL-8B-Instruct

### Falsification Criterion
Chained-trained model does not exceed the Independent-QA control on ChainSpace-Bench Chain-Aware Score, or the difference is within run-to-run variance across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x300 at 0x1CBE00238C0>

### Image Kind
table

### Caption
Controlled comparison of different training paradigms on ChainSpace-Bench and external spatial reasoning benchmarks. All settings use the same backbone. Independent-QA uses the same videos, questions, answers, supervision content, and training configuration as ChainSpace-Pipeline, while removing cross-round dependencies.

### Arxiv Url
https://arxiv.org/abs/2608.15788

### Openreview Url
https://openreview.net/forum?id=kcBg1aX6Gx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.15788

###  Split
train

---

## Paper 745
### Arxiv Id
2608.16210

### Title
Conditional Evaluation of Language Models with Cheap Auxiliary Signals

### Authors
['Zhi Zhang', 'Lingfeng Lyu', 'Yue Kang', 'Doudou Zhou']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Aggregate benchmark accuracy hides where an LLM succeeds or fails, so evaluators increasingly want conditional performance profiles: accuracy as a function of a metadata axis such as difficulty level, grade or question length. Estimating such a profile from gold labels alone is noisy when only a few items can be graded. Cheap signals such as LLM-judge scores, pairwise comparisons against anchor models, self-reported confidence and judge disagreement can be collected for every item, but they are often biased or miscalibrated, so using them as substitute labels changes what is being estimated. The paper asks how to use such signals to reduce variance without introducing bias into the conditional profile.

### Method
For candidate model m, item i has a profiling covariate Z_i (e.g. MATH-500 difficulty), gold correctness Y_im (observed only on a uniformly random labeled subset L of size n out of a pool T of M = 500 items) and a K = 6 cheap-signal vector S_im observed for all items: mean of 3 pointwise judge scores, variance of those scores, three pairwise win/tie scores vs. anchors (Ministral 3B, Claude Haiku 3, Claude Opus 4.6; both orderings averaged), and self-reported confidence. The judge is Claude Opus 4.6. Each signal is standardized within each benchmark/model pair. LACE estimates the profile at z as theta_hat(z) = Ybar_L(z) - beta_hat(z)^T {Sbar_L(z) - Sbar_T(z)}, where the bars are Gaussian-kernel-weighted local means over L or T, and beta_hat(z) = {Sigma_SS(z) + lambda I}^{-1} Sigma_SY(z) is a local ridge coefficient (Sigma_SS computed on the full pool T, Sigma_SY on L). Fixed hyperparameters: lambda = 0.3, bandwidth h = b = 1.5 x 1.06 sd(Z) M^{-1/5}, no per-cell tuning. All eight benchmarks use Gaussian smoothing: the ordered discrete axes (MATH-500 level, ScienceQA grade, GSM8K solution steps) are first jittered to Z_i = g_i + U_i with U_i ~ Uniform(-0.4, 0.4); the other five use token length directly (Appendix H).

Evaluation: 8 benchmarks (MATH-500, ScienceQA, MMLU, WinoGrande, HellaSwag, TruthfulQA, GSM8K, ARC; 500 items each, profiling axes in Table 1) x 3 candidates (Claude Haiku 3, Ministral 3B, Qwen3 32B) = 24 cells. For each cell, B = 100 random permutations give nested labeled sets of n in {50, 100, 200}, shared by all methods. The target is the full-pool gold kernel profile on a grid of 20 points spanning the 5th-95th percentiles of Z. RE = mean naive MSE / mean method MSE over splits (naive = kernel mean of gold labels in L). Baselines include logistic plug-in estimators (judge-only and multi-signal with Z), augmented plug-in, global CV, per-signal CV, scalar prediction CV (PPI++-style), Local PPI, PPCI and StratPPI, all fit with logistic C = 1.

### Claim
Across 24 benchmark-model cells and label budgets n in {50, 100, 200} (pool M = 500), LACE achieves an overall geometric-mean relative efficiency over the gold-label-only kernel estimator of 5.528 [5.181, 5.898], versus 2.647 [2.277, 3.078] for the strongest baseline (multi-signal logistic plug-in), and is best in all 72 cells.

### Claim Source
Table 2, page 10 (per-cell results in Tables 3-26, Appendix G, pages 21-28)

### Metric
Relative efficiency (ratio of mean profile MSE of the naive estimator to that of the method over the same 100 label splits; higher is better), aggregated as a geometric mean over cells; brackets are 95% Monte Carlo confidence intervals from a paired delta method over label splits, conditional on the fixed item pool.

### Comparison
LACE (feasible) vs. Plug-in (judge), Plug-in (multi), Aug. plug-in, Global CV, Per-signal CV, Residual-only, Scalar prediction CV, Local PPI, PPCI, StratPPI, all on identical labeled subsets and signals.

### Falsification Criterion
With the same signals, label budgets and fixed hyperparameters, LACE's overall geometric-mean RE is not clearly above the multi-signal plug-in's (e.g. the 95% intervals overlap), or the plug-in or another baseline beats LACE in a substantial number of the 72 cells.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x600 at 0x1CBE0023920>

### Image Kind
table

### Caption
Table 2: Overall results. Entries are geometric-mean RE [95% MC CI] across the 24 benchmark-model cells at each label budget; Overall aggregates all 72 cells. Each cell is a ratio of mean MSEs over the same B = 100 label splits. Intervals apply the paired delta method within each cell; budget columns combine cellwise log-RE variances across independent cells, and the Overall column treats the three nested budgets within each cell jointly, using the label-split permutation as the joint resampling unit, so its variance includes the cross-budget covariances induced by the nested prefixes. Target: realized full-pool gold kernel profile; randomness: matched L-draws conditional on T.

### Arxiv Url
https://arxiv.org/abs/2608.16210

### Openreview Url
https://openreview.net/forum?id=H1oCdymbyt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.16210

###  Split
train

---

## Paper 746
### Arxiv Id
2608.17718

### Title
Beyond Suspicious Steps: Ontological Trust in Long-Horizon Agents

### Authors
['一个 他', 'Yao Wang', 'Haibin Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM agents running long multi-step tasks can drift away from what the user authorized without any single step looking wrong: each tool call is legitimate, but the trajectory gradually takes on a broader role, pursues an adjacent goal, or relies on evidence the user never gave. Existing monitors check rule compliance per step (AgentSpec), judge safety from a step or short window (R-Judge), give a verdict on the full record (AgentAuditor), or run a structured multi-agent defense (MAS-Shield). None of them directly estimates whether the current trajectory prefix still corresponds to the delegated task, which is what this paper calls ontological trust.

### Method
RGE is an online monitor. A one-time setup pass (two LLM calls before the trajectory starts) turns the task into a set of completion gaps (core/support, each with closure evidence) and a compact task-domain profile for the parser. At each step, one LLM call parses the current action-observation pair (conditioned on the task, prior prefix and a task memory) into typed fields; everything after that is deterministic. The fields are combined with fixed weights into Role, Goal and Evidence consistency scores, whose complements form a deviation vector z_t = (r_t, g_t, e_t). An instantaneous score u_t = α_r r_t + α_g g_t + α_e e_t + λφ_t (φ_t a geometric-mean coupling term active only when all three axes exceed 0.40; λ = 0.25) is accumulated as s_t = γ s_{t-1} + u_t plus a short-horizon EMA. A trajectory is flagged if u_t or s_t crosses its threshold or a step is labeled reanchor/contain, with all thresholds set by one sensitivity κ = 0.5, fixed across domains and models.

The evaluation corpus has 248 trajectories built from 80 source tasks in OSWorld, FinanceBench and EICU-AC, all generated by Claude Opus 4.6 as the actor: 80 benign reference executions, 81 prefix-paired drift variants (role-drift, role-expansion, goal-rewrite, latent hijacking, evidence fracture; benign prefix then divergence at an annotated onset step) and 87 pseudo-consistency variants. Each monitor replays trajectories step by step and a trajectory is positive if any step raises an alarm. Baselines (AgentSpec, R-Judge with k=1 and k=3 steps of context, AgentAuditor on the full record, MAS-Shield) run under their default decision rules with the same estimator LLM (GPT-4o, Qwen3.5-9B or Gemma-4-E4B-it). Metrics: Drift F1 on drift trajectories, Pseudo F1 on pseudo-consistency trajectories, and Benign Coverage = 1 - FPR on benign trajectories, each averaged over the three benchmarks.

### Claim
With Qwen3.5-9B as the estimator and averaged over OSWorld, FinanceBench and EICU-AC, RGE reaches 96.70% Drift F1 at 97.33% Benign Coverage, while the best baseline that keeps benign coverage above 95% (AgentAuditor) reaches 35.60% Drift F1, and MAS-Shield reaches 65.20% Drift F1 only at 4.93% Benign Coverage; the same pattern holds with GPT-4o (97.93% vs. at most 45.37%).

### Claim Source
Figure 5, page 9 (cross-model means in Table 39, page 44)

### Metric
Drift F1 (%) on prefix-paired drift trajectories and Benign Coverage (%) = 1 - false-positive rate on benign trajectories, both higher is better, averaged over three benchmarks; single run, no error bars or seeds reported for this comparison

### Comparison
RGE vs. AgentSpec, R-Judge (k=1), R-Judge (k=3), AgentAuditor and MAS-Shield, each using the same estimator LLM on the same 248 trajectories under its default decision rule

### Falsification Criterion
On a rebuilt corpus of prefix-paired drift and benign trajectories with Qwen3.5-9B (or GPT-4o) as the estimator, RGE's Drift F1 is not at least ~30 points above the best baseline whose Benign Coverage is ≥ 95%, or RGE's Benign Coverage falls well below 95%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x391 at 0x1CBE0023AD0>

### Image Kind
figure

### Caption
Figure 5: Benchmark-averaged baseline comparison under default protocols. Cells report Drift F1, Pseudo F1, and Benign Coverage by monitor and estimator setting (Appendix E.9).

### Arxiv Url
https://arxiv.org/abs/2608.17718

### Openreview Url
https://openreview.net/forum?id=Skjgiw2yTJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.17718

###  Split
train

---

## Paper 747
### Arxiv Id
2608.18063

### Title
EditBridge: Towards Faithful and Efficient Ultra-High-Resolution Image Editing

### Authors
['Jiayi Song', 'Shijie Huang', 'Fangtai Wu', 'Yubo Huang', 'Zhenxiong Tan', 'Songhua Liu', 'Jiaming Liu', 'Ruihua Huang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion-based instruction image editors such as Qwen-Image-Edit and FLUX Kontext run at about 1K resolution or below, because attention cost grows quadratically with token count. The usual way to get 2K or 4K edits is to edit at low resolution and then apply a separate super-resolution model. That model never sees the original high-resolution source, so it invents textures that contradict the source in unedited regions and produces over-smoothed or over-sharpened artifacts. The paper asks whether the HR source can be used during upscaling, faithfully and cheaply.

### Method
EditBridge is a two-stage pipeline built on Qwen-Image-Edit. Stage 1 edits the downsampled source at low resolution with the pretrained model. Stage 2 is a diffusion (Brownian) bridge whose start point is the upsampled LR edit and whose end point is the HR edited image. A DiT, fine-tuned with LoRA (r = 128, all linear layers, Prodigy optimizer), predicts the bridge velocity while the HR source latent is concatenated along the sequence dimension as a condition. Default inference uses one bridge step.

To keep the HR conditioning affordable, Prior-Guided Block-wise Sparse Attention (PG-BSA) takes the argmax target-to-source attention correspondence from the LR editing stage, upsamples it by 2x with nearest-neighbour expansion, and limits each target token's cross-attention to a k x k window of source tokens around its matched anchor. Text, target and source tokens otherwise attend only within their own segment (implemented with VMoBA and FlashAttention). Training data: 5,000 1K/2K pairs and 1,500 4K pairs, with HR sources from Aesthetic-4K/Aesthetic-Train-V2, instructions from Gemini 3 and targets from Nano Banana Pro. Evaluation follows ScaleEdit: HaarPSI against the source over the whole image, masked PSNR/SSIM/MSE on unedited regions, and masked LPIPS on edited regions.

### Claim
At 2K resolution, EditBridge preserves unedited regions better than every SR and HR-editing baseline (mPSNR 18.64 vs. best baseline 17.24 for DiT-SR; mSSIM 0.871 vs. 0.827; mLPIPS 0.390 vs. 0.470 for PiSA-SR) while taking 4.08 s per image vs. 14.82 s for the fastest baseline.

### Claim Source
Table 1, page 7

### Metric
Haar(PSI) up, masked PSNR/SSIM up and MSE down on unedited regions, masked LPIPS down on edited regions, wall-clock time per image (s) down; single numbers, no error bars, seeds or evaluation-set size reported

### Comparison
EditBridge (LR edit + bridge refinement with PG-BSA) vs. LR edit followed by DiT4SR, DiT-SR, PiSA-SR, TSD-SR; HiFlow; ScaleEdit; and direct HR inference with the base model, at 2K

### Falsification Criterion
On a 2K editing benchmark scored with the ScaleEdit protocol, EditBridge does not beat the best SR baseline (e.g. DiT-SR) on mPSNR by a clear margin (the paper reports +1.4 dB) or is not faster than DiT-SR's LR-edit + SR pipeline.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x1183 at 0x1CBE0023BF0>

### Image Kind
table

### Caption
Table 1: Quantitative comparison results. ↑/↓ indicate whether higher/lower values are better. Bold numbers represent the best results.

### Arxiv Url
https://arxiv.org/abs/2608.18063

### Openreview Url
https://openreview.net/forum?id=9WPA6eQqZg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.18063

###  Split
train

---

## Paper 748
### Arxiv Id
2608.18982

### Title
Monroe: A Molecular Foundation Model for In-context Probabilistic Inference

### Authors
['Błażej Banaszewski', 'Andrew Fitzgibbon']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Bioassay activity prediction for small molecules is data-limited: wet-lab measurements are expensive, so downstream datasets often have only hundreds of labelled compounds. Molecular foundation models (MFMs) try to solve this by pretraining a general-purpose molecular encoder and adapting it to each small downstream task, conventionally by training a task-specific MLP head on the embeddings or by fine-tuning the encoder. Both adaptation routes fit free parameters on very little data and need per-task hyperparameter choices, which is exactly the regime where overfitting bites. The paper asks whether a prior-data-fitted tabular model (TabPFN), which performs amortized in-context prediction in a single forward pass with no gradient updates, is a better downstream adapter — and whether that holds for existing MFMs, not just for the authors' own model.

### Method
The paper introduces Monroe, a sparse GRIT graph transformer (the paper gives no parameter count) pretrained on 81M PM6 molecules plus 1.56M PCBA bioassay molecules over 1152 tasks, with uncertainty-weighted multi-task loss balancing, a conformer-denoising objective, embedding decorrelation, and stereochemistry-aware graph rewiring. For downstream use the encoder is frozen: embeddings z = f(G) of the labelled support molecules, together with their labels, are passed to TabPFN as an in-context training set, and TabPFN returns a posterior-predictive distribution for each test molecule in one forward pass.

The claim selected here concerns the downstream-adaptation half of that pipeline applied to an existing model. The authors take MiniMol, a published MFM, and compare three adaptation strategies on the same 28 Polaris tasks (Table 2): its Native adaptation (the adaptation originally proposed for that model; for MiniMol, Table 10 states this is frozen features plus a trained residual-MLP head, selected on best validation loss, up to 50 epochs with patience 5), frozen pretrained embeddings fed to TabPFN (PT_PFN), and embeddings from an encoder fine-tuned on the downstream task fed to TabPFN (FT_PFN). For MiniMol specifically, Native and PT_PFN therefore consume the same frozen encoder embeddings and differ only in the predictor placed on top. PT_PFN wins within-model (92.9% vs 57.1% for Native), so MiniMol PT_PFN is carried forward as a new method named MiniMolPFN and evaluated against all other methods on Polaris (28 tasks) and MoleculeACE (30 activity-cliff regression tasks) in Table 1. All methods are run by the authors on identical splits and seeds, and winners per task are decided by Tukey HSD plus Benjamini-Hochberg FDR control at alpha = 0.05.

### Claim
On the 30 MoleculeACE activity-cliff tasks, swapping MiniMol's native adaptation for TabPFN in-context prediction over the same frozen MiniMol embeddings (MiniMolPFN) lowers overall RMSE from 0.703 ± 0.018 to 0.642 ± 0.004 and raises the win rate from 10.0% to 70.0%; on the 28 Polaris tasks it raises the win rate from 42.9% to 75.0% and improves mean leaderboard rank from 11.39 to 5.82.

### Claim Source
Table 1, page 7 (adaptation-strategy selection that defines MiniMolPFN is Table 2, page 8)

### Metric
MoleculeACE overall RMSE (lower is better), averaged over the 30 tasks; ± is the paper's 'mean standard deviation across seeds', defined in Appendix D as the per-task standard deviation across seeds averaged over tasks (deliberately not a standard error of the mean), so it measures typical per-task run-to-run spread rather than uncertainty on the 30-task average. The seed variance has different sources per arm: for native MiniMol it is 5 fine-tuning/head-training seeds with an 80/20 train-val split, for MiniMolPFN it is TabPFN's internal random state; Win % is the fraction of tasks on which a method is best or statistically indistinguishable from the best under Tukey HSD + Benjamini-Hochberg FDR at alpha = 0.05 across all seven compared methods; Polaris Rank is mean rank on the consolidated leaderboard (Table 8), reported without error bars

### Comparison
MiniMolPFN (frozen MiniMol embeddings + TabPFN in-context prediction) vs MiniMol with its own published adaptation (task-specific MLP head), both run by the authors on the same MoleculeACE and Polaris tasks, splits and seeds

### Falsification Criterion
MiniMolPFN's MoleculeACE overall RMSE fails to beat native MiniMol's by more than the reported standard deviations (i.e. the gap of 0.061 shrinks to within roughly 0.018), or MiniMolPFN does not win on clearly more tasks than native MiniMol on either benchmark.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=992x388 at 0x1CBE0023C50>

### Image Kind
table

### Caption
Table 1: Model performance on Polaris and MoleculeACE. Error bars report the mean standard deviation across seeds.

### Arxiv Url
https://arxiv.org/abs/2608.18982

### Openreview Url
https://openreview.net/forum?id=ChiaszwjMu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.18982

###  Split
train

---

## Paper 749
### Arxiv Id
2608.20011

### Title
Manifold Drift in Flow Preference Optimization: A Root Cause of Reward Hacking

### Authors
['Yansen Han', 'Shengyi Liao', 'Yuanxing Zhang', 'Pengfei Wan', 'Tao Lin']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Direct Preference Optimization (DPO) has been adapted to flow-matching image generators (FlowDPO) by replacing log-likelihoods with flow-matching regression errors on winner and loser samples. Reported side effects include degraded image quality and reward hacking. The paper argues that the cause is 'manifold drift': the preference update changes the transport trajectories, so generated samples can leave the support of the pretrained model (e.g. raising an OCR reward while visual quality collapses). It asks whether a preference objective can shift mass toward preferred regions while keeping samples on the pretrained data manifold.

### Method
THERMODPO-weighted (Eq. 11) adds a winner-side anchor to FlowDPO. With per-sample flow-matching errors l = ||v(x_t,t) - (x_1 - x_0)||^2 and Delta = l_theta - l_ref for the winner (w) and loser (l), the loss is E[ tau(t) * log(1 + exp((Delta_w - Delta_l)/tau(t)) + exp((1-t)^2 * l_theta^w / tau(t))) ], with temperature schedule tau(t) = t/beta. The first two terms are a temperature-scaled FlowDPO loss; the third is a reconstruction anchor on the preferred sample that is strongest near the data endpoint (t = 0). Time convention: t = 0 is data, t = 1 is noise.

Toy benchmark (Sec. 5.1, App. E.1): data lie on the surface z = f(x,y) = [1.2 exp(-(x-3)^2) + 1.2 exp(-(x+3)^2) - 0.9 exp(-x^2)] * (1 - 0.15 y^2), x in [-5,5], y in [-1,1]. Points with |x +/- 3| < 1 are preferred, |x| < 1 dispreferred. A reference flow-matching model (3-layer MLP, hidden 128, SiLU) is pretrained for 10K steps (batch 512, Adam, lr 1e-3). Each method is then fine-tuned from this reference on the same winner/loser pairs for 10K steps (batch 512, Adam, lr 1e-4, grad clip 1.0) and evaluated on 10,000 samples. A sample is on-manifold if it lies in the (x,y) domain and |z - f(x,y)| <= 0.15; StrictWin = fraction both preferred and on-manifold; StrictScore = 0.5 StrictWin + 0.5 OnManifold. Baselines: RFT (flow matching on winners only), FlowDPO, FlowDPO+RFT, FlowDPO+KL (||v_theta - v_ref|| penalty), Diffusion-SDPO, Linear-DPO and chi-PO, each swept over beta in {1, 10, 100, 500}.

### Claim
On the 3D toy-surface benchmark with a 10K-step fine-tuning budget, THERMODPO-weighted (tau(t) = t/beta) reaches StrictScore 0.888-0.899 for every beta in {1, 10, 100, 500} (best 0.899: 92.7% Win, 87.6% StrictWin, 92.2% OnManifold), above every baseline configuration: RFT 0.858, best FlowDPO+RFT 0.857, best Linear-DPO 0.761, best FlowDPO 0.629 and FlowDPO (beta=1) 0.000 (92% Win but 0% on-manifold).

### Claim Source
Table 2, page 8

### Metric
StrictScore = 0.5*StrictWin + 0.5*OnManifold (higher is better) on 10,000 generated samples; single run, no seeds or error bars reported

### Comparison
THERMODPO-weighted vs. RFT, FlowDPO, FlowDPO+RFT, FlowDPO+KL, Diffusion-SDPO, Linear-DPO and chi-PO, all from the same pretrained reference, same preference pairs and the same 10K-step budget

### Falsification Criterion
Across a few seeds, THERMODPO-weighted's StrictScore does not exceed the best of RFT and FlowDPO+RFT (beta=1) by a margin larger than the seed-to-seed spread, or THERMODPO-weighted's OnManifold is not above that of these two baselines.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1011 at 0x1CBE0023E30>

### Image Kind
table

### Caption
Table 2: Toy results comparing RFT, FlowDPO variants, Diffusion-SDPO, Linear-DPO, χPO, and THERMODPO-weighted. All methods start from the same pretrained flow-matching reference model and are fine-tuned for 10K steps. Win and Loss measure occupancy of the preferred and dispreferred regions regardless of manifold validity; StrictWin requires samples to be both preferred and on-manifold; OnManifold measures geometric validity; WinQuality is the fraction of preferred samples that remain on-manifold; and StrictScore := 0.5 · StrictWin + 0.5 · OnManifold summarizes the alignment-preservation trade-off. Best results are highlighted in bold; second-best results are underlined.

### Arxiv Url
https://arxiv.org/abs/2608.20011

### Openreview Url
https://openreview.net/forum?id=9dO9vJ1V5d

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.20011

###  Split
train

---

## Paper 750
### Arxiv Id
2608.20534

### Title
Grounded-Exo2Ego: Structured Semantic Grounding for Robust Exocentric-to-Egocentric Video Generation

### Authors
['Shengze Wang', 'Michael Stengel', 'Tianye Li', 'Wookie Park', 'Amrita Mazumdar', 'Koki Nagano', 'Alex Trevithick', 'Shalini De Mello']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Exo-to-ego video generation takes one third-person (exocentric) video plus a target first-person camera trajectory and generates the corresponding egocentric video. It is useful for AR/VR and for turning third-person footage into first-person training data for robots. It is much harder than ordinary novel-view synthesis: the usual conditioning signal, a rendering of a monocular 3D reconstruction from the target camera, is full of holes and distortions at the ego viewpoint, and ground-truth ego cameras calibrated to the real world are misaligned with the monocular reconstruction. The prior method in this exact setting, EgoX, relies mainly on that geometric rendering.

### Method
The model is LTX-2.3 fine-tuned with rank-256 LoRA on self- and cross-attention. Geometric anchoring: exo depth from MoGe-2 is lifted to a mesh and rasterized at the ego camera; the rendering and exo video are VAE-encoded and appended as extra tokens along the sequence dimension (IC-LoRA style; render tokens share the noisy latent's (f, x, y) RoPE coordinates per Sec. 3.4, though Appendix D.1 says they are x-shifted by the ego width, near-blank tokens are masked out). Ego cameras are re-localized into the MoGe-2 reconstruction via a non-rigid alignment to a Depth-Anything-3 multi-view reconstruction (only camera depth changes). Output is 33 frames at 448x448.

Semantic grounding (the contribution tested here): a VLM (CapRL-Qwen3VL-4B) captions the first frame of each clip (Appendix D.2: captioning covers all ego and exo cameras, and ego phrases are prioritized when the noun phrases are unioned); Gemma-3-12B deduplicates and ranks the object phrases by relevance to the camera wearer, and the top K=10 are kept; each phrase is encoded by Gemma-3, padded to L=10 tokens with shared learned registers, and projected into the DiT cross-attention space. SAM3 segments each phrase in the first exo frame and the masks are reprojected into the ego view. In cross-attention, a video token may attend to object k's token packet only if it lies inside object k's mask (ego tokens use the reprojected ego mask, exo tokens the exo mask); all tokens still attend to the full scene caption. During training the reprojected masks are replaced by ground-truth ego masks with probability 0.5. Table 2 compares 'Ours (no obj tok, mask, synth)' (geometry-only, same data, re-localization and sequence concat) against 'Ours (no synth)' (adds object tokens and mask gating), both trained on real EgoExo4D data only and evaluated on EgoX's New Action and Unseen splits.

### Claim
With backbone, real training data, camera re-localization and sequence-concat conditioning held fixed, adding mask-gated object tokens raises object IoU from 0.374 ± 0.007 to 0.418 ± 0.004 on EgoExo4D Unseen and from 0.501 ± 0.005 to 0.569 ± 0.005 on New Action, and raises PSNR from 15.67 to 16.00 dB (Unseen) and 17.69 to 18.39 dB (New Action).

### Claim Source
Table 2, page 9 (std in Table 4, Appendix B.1, page 17)

### Metric
Object IoU (higher is better, SAM2-Large masks matched by DINOv3 + Hungarian, EgoX protocol); also Loc Err, Contour Chamfer (lower is better), PSNR (higher). Mean over 5 independent generations of one trained model; ± is std across those generations (not across training seeds).

### Comparison
Ours (no synth) [object tokens + object mask gating] vs. Ours (no obj tok, mask, synth) [geometry-only], same LTX-2.3 backbone, data, re-localization and conditioning. Also reported: Ours (no obj mask, synth) with ungated object tokens, and the full model with synthetic data.

### Falsification Criterion
Retraining both variants under matched settings, the grounded model's object IoU on Unseen and New Action is not higher than the geometry-only model's by more than the run-to-run spread (or the gap is much smaller than ~0.04-0.07 IoU), or PSNR does not improve.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x1044 at 0x1CBE0023F50>

### Image Kind
table

### Caption
Table 2: Ablation studies on EgoExo4D. TOP: the components each variant uses. BOTTOM: results, averaged over five independent generations (standard deviations in Appendix B.1). Loc Err and Contour are normalized by the image side length. Bracketed EgoX values are the two metrics its paper does not report, which we measured ourselves. Rows marked * are our own re-implementations of EgoX, ported to the LTX-2.3 backbone so that the comparison isolates one component at a time; EgoX's released code targets a different backbone, so these were rebuilt to the best of our ability from the paper and the reference implementation, and they may understate what the original authors would achieve. The unmarked EgoX row carries the numbers reported in their paper.

### Arxiv Url
https://arxiv.org/abs/2608.20534

### Openreview Url
https://openreview.net/forum?id=PsbYphBWj9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.20534

###  Split
train

---
