# NeurIPS 2026 Papers — Batch 73

## Paper 721
### Arxiv Id
2607.19689

### Title
Optimal Recalibration of an Online Predictor

### Authors
['Lunjia Hu', 'Kevin Tian', 'Chutong Yang']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
A classifier trained to minimize loss often outputs poorly calibrated probabilities, and in an online stream with distribution shift its miscalibration can grow. Recalibration post-processes a given 'hint' forecast sequence online so that the new predictions are calibrated while losing little under a proper loss such as the Brier score. Calibeating asks for more: beat the hint's loss down to its refinement score (the loss of the hindsight per-value label average). Prior online methods achieved good calibration and calibeating rates only separately or with a worse epsilon dependence.

### Method
The recalibration algorithm treats calibration and loss preservation as two simultaneous Blackwell approachability objectives (an 'imbalanced' extension of prior work), achieving (epsilon, epsilon^2)-recalibration in T ~ epsilon^-3 rounds. For simultaneous calibration and calibeating, the calibeating algorithm of Foster and Hart (FH23) is run first and its output is fed as the hint to an independent instance of the recalibration algorithm (C+R).

Experiment (Section 9.1): a 40-layer DenseNet-BC with a single sigmoid output is trained on CIFAR-10 cats vs. dogs (10k train, 1k validation; 89.6% test accuracy). The 2,000 test images are reshuffled and replayed for 100 passes (T = 200,000). From step 100,000 onward each label is flipped independently with probability 0.2, while the network's per-image predictions stay fixed. Four online forecasters are compared on the same stream: Hint (raw sigmoid output), Calibeating (FH23), Recalibration (Theorem 5), and C+R. Metrics are cumulative over the full stream: Brier score, K1 (ECE-style l1 calibration error), K2^2, and 0-1 accuracy at threshold 0.5; 20 random seeds (label flips and data order).

### Claim
On the CIFAR cats-vs-dogs stream with label flips (p = 0.2) after step 100,000 (T = 200,000, 20 seeds), calibeating followed by recalibration (C+R) achieves both a lower Brier score than calibeating alone (0.13314 ± 4.5e-4 vs. 0.13865 ± 5.4e-4) and a much lower K1 calibration error (0.01319 ± 4.5e-4 vs. 0.05771 ± 5.1e-4), with K1 close to recalibration alone (0.01188) and accuracy unchanged (82.41% vs. 82.43%).

### Claim Source
Table 3, PDF page 42 (printed page 40), Section 9.1

### Metric
Cumulative Brier score (lower is better), K1 calibration error (lower is better), K2^2 (lower is better), accuracy (higher is better); mean ± spread over 20 random seeds (the paper does not say whether ± is std or standard error)

### Comparison
C+R vs. Calibeating (FH23) alone, plus Recalibration alone and the raw Hint, on the same stream

### Falsification Criterion
With the same stream setup, C+R's Brier score is not below Calibeating's, or C+R's K1 is not clearly below Calibeating's (e.g. not under about half of it), beyond the seed spread.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x394 at 0x1CBE0021EE0>

### Image Kind
table

### Caption
Table 3: CIFAR-2 cats vs. dogs classification with partial concept drift (flip probability β = 0.2 after step 100,000 with T = 200,000 for 20 random seeds). Cumulative metrics over the full stream. Note that “Hint” and “Calibeating” are deterministic, and the randomness comes from random flipping and data order.

### Arxiv Url
https://arxiv.org/abs/2607.19689

### Openreview Url
https://openreview.net/forum?id=IZBCEtLXFZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.19689

###  Split
train

---

## Paper 722
### Arxiv Id
2607.20048

### Title
Importance-Aware OBS Pruning for Diffusion Models

### Authors
['Ba-Thinh Lam', 'Srijan Das', 'Hieu Minh Le']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Text-to-image diffusion models have billions of parameters and run many denoising steps, so they are expensive to deploy. OBS-Diff adapts Optimal Brain Surgeon (OBS) second-order pruning to diffusion models in a one-shot, training-free way. Its layer-wise reconstruction objective treats every spatial location of the image equally, so at high sparsity it can keep the background intact while damaging the prompt's main subject. This paper asks whether weighting the pruning objective toward perceptually important image regions preserves generation quality better at the same sparsity.

### Method
The method keeps the OBS-Diff pipeline (layer-wise OBS with Cholesky-based inverse-Hessian updates, timestep weights α_t following OBS-Diff's logarithmically decreasing schedule) and changes only the Hessian. For each calibration sample and timestep, a spatial importance map is computed as the classifier-free-guidance delta |ε(x_t,t,c) − ε(x_t,t,∅)|, averaged over latent channels and min-max normalized per sample and timestep, then scaled by λ (A_t = λ M_t). Layer input activations are multiplied token-wise by A_t, and the Hessian H = 2 Σ_t α_t E[X'X'^T] is accumulated from these importance-filtered activations. Saliency is w_q^2 / (2 [H^{-1}]_qq) as in standard OBS. For structured pruning, the same aggregation strategy as OBS-Diff is used.

Setup: PixArt-Σ; calibration on 1,000 GCC3M (Conceptual Captions) samples, batch size 2, 10 inference steps, CFG scale 4.5 during pruning; λ = 1.0; evaluation images generated with 25 steps, CFG 7.0, from 1,000 MS-COCO 2017 val prompts. Metrics are CLIP Score, ImageReward and MUSIQ.

### Claim
For structured pruning of PixArt-Σ, importance-aware (CFG-mask) OBS beats OBS-Diff on ImageReward at every reported sparsity: 0.79 vs. 0.74 at 20%, 0.54 vs. 0.38 at 30%, and 0.30 vs. -0.04 at 40%. It also beats OBS-Diff on MUSIQ at every sparsity (68.64 vs. 65.17 at 40%).

### Claim Source
Table 5, page 9

### Metric
ImageReward (higher is better; primary), MUSIQ and CLIP Score (higher is better). Single run, no ± or seeds reported.

### Comparison
Ours (CFG importance mask) vs. OBS-Diff, same model, calibration data, sparsity and evaluation prompts; dense model as reference

### Falsification Criterion
With structured pruning at 30% or 40% sparsity, the CFG-weighted Hessian gives ImageReward no higher than OBS-Diff's (or within the run-to-run variation from different calibration/generation seeds), e.g. the 40% gap of 0.34 shrinks to near zero.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x372 at 0x1CBE0021FD0>

### Image Kind
table

### Caption
Table 5: Quantitative comparison between OBS-Diff and Ours (CFG) on PixArt-Σ using 1000 samples from GCC3M for structured pruning.

### Arxiv Url
https://arxiv.org/abs/2607.20048

### Openreview Url
https://openreview.net/forum?id=T8T0WvMWpg

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.20048

###  Split
train

---

## Paper 723
### Arxiv Id
2607.21604

### Title
AgentKVShift: Efficient KV Cache Reuse for Agentic Memory Systems

### Authors
['Nilesh Prasad Pandey', 'Jason Kong', 'Lanxiang Hu', 'Quanling Zhao', 'Yujie Zhao', 'Onat Gungor', 'Hao Zhang', 'Tajana S Rosing']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Memory-augmented LLM agents store past interactions as structured memory units (notes with LLM-written summaries, keywords and tags, or graph nodes) and retrieve a few of them for each query. Every retrieved unit must be encoded into key-value (KV) states during prefill, and this dominates latency. Prefix caching does not help because the set and order of retrieved memories change per query. Selective-recompute methods built for RAG, such as CacheBlend and ProphetKV, reuse cached KV states for most tokens and recompute only a small fraction r. The authors argue that these methods lose much of their accuracy on metadata-rich agentic memories.

### Method
Each memory chunk's KV states are cached once and reused under a new context. AgentKVShift computes, for each retrieved chunk, the per-token L2 divergence between fresh and reused K, and separately V, at the first layer (as in CacheBlend). It then selects separate top-b probe sets for K and V (b = ceil(r*n)), with per-token weights w_j = min(divergence_j, 1); probe sets and weights are fixed at layer 1 and reused at all layers. At every layer the union of the K and V probe tokens is recomputed fresh, and the chunk-level offset mu_hat is estimated as the mean of (fresh - reused) over the probes, separately for K and V. Every non-probe token is corrected as K_reuse + w_j * mu_hat (and the same for V), while probe tokens keep their fresh states. The method needs no training. The motivation is that an SVD of the reuse residual shows it is dominated by a shared per-chunk offset.

The claim is evaluated on LoCoMo (10 long multi-session conversations with QA). Memories are built with A-Mem (note-based) and LiCoMemory (graph-based) using each system's default ingestion and top-k=10 retrieval. The models are Qwen2.5-3B-Instruct, Qwen3-4B-Instruct-2507 and Mistral-7B-Instruct-v0.3. All KV-reuse methods use check layer 1 and recompute ratio r=0.1. Answers are scored by token-level F1, ROUGE-1 and BLEU-1 against the gold answers. Full recompute (no KV reuse) is reported as the upper bound.

### Claim
On LoCoMo with A-Mem memories and Qwen2.5-3B-Instruct at recompute ratio r=0.1, AgentKVShift reaches 0.319 F1 (full recompute 0.339), versus 0.178 for CacheBlend and 0.125 for ProphetKV; AgentKVShift is best among KV-reuse methods in all 6 model x memory-system settings of Table 1.

### Claim Source
Table 1, page 6

### Metric
Token-level F1 against gold answers (higher is better); ROUGE-1 and BLEU-1 also reported. Single numbers with no seeds, std or confidence intervals reported.

### Comparison
AgentKVShift vs. CacheBlend and ProphetKV at the same recompute ratio r=0.1, same model, memory system and retrieval; full recompute as the reference upper bound

### Falsification Criterion
With Qwen2.5-3B-Instruct on LoCoMo/A-Mem at r=0.1, AgentKVShift's F1 is not clearly above CacheBlend's (e.g. the gap is under ~0.05 F1 instead of ~0.14), or AgentKVShift falls far below full recompute (e.g. a relative drop over 20% instead of ~6%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x466 at 0x1CBE0022030>

### Image Kind
table

### Caption
Table 1: F1, ROUGE and BLEU-1 scores on LoCoMo using recompute ratio, r=0.1. Best KV-reuse result is bold,

### Arxiv Url
https://arxiv.org/abs/2607.21604

### Openreview Url
https://openreview.net/forum?id=5uRXWGrFvm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.21604

###  Split
train

---

## Paper 724
### Arxiv Id
2607.21609

### Title
HierFlow: Hierarchical Coupled Dual-Space Search for Automatic Agentic Workflow Generation

### Authors
['Dong Li', 'Yanchi Liu', 'Xujiang Zhao', 'Wei Cheng', 'Zhengzhang Chen', 'Xintao Wu', 'Zhong Chen', 'Chen Zhao', 'Haifeng Chen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Agentic workflows organise how an LLM decomposes a problem, calls tools and checks intermediate results. Automatic workflow generation searches over such workflows, but existing methods either search offline for one workflow per dataset (ADAS, AFlow), train a workflow designer (MaAS, DyFlow), or refine at test time in a single representation such as a task graph (Flow). The paper asks whether a training-free, per-query search that couples a task-decomposition graph with executable code for each subtask produces better workflows than these approaches.

### Method
For each query, an LLM initiator proposes K = 3 candidate task decompositions (DAGs of subtasks); the best by an LLM-plus-structural score is executed layer by layer. For each subtask, a small MCTS-style search over executable code sub-workflows (depth 3, branching 3, budget 5 expansions) starts from a direct input-output attempt; candidates must pass a sandboxed executability check with mock inputs and are scored by an LLM evaluator. If a subtask fails or its scores vary too much, the upper level revises the DAG (refinement budget 20) and resumes from the earliest unfinished subtask.

A gate decides whether to run the code search for a subtask: search is triggered when (log remaining search space) x (predictive entropy of the evaluator's rationale) exceeds tau = 4. All LLM calls use gpt-4o-mini; results average 3 independent runs. Benchmarks use a 1:4 train/test split (HotpotQA: 1,000 sampled examples, 800 test; MATH: 486 test; MBPP: 341 test; GSM8K: 1,055 test; HumanEval: 131 test), and training-free methods are evaluated on the test split only.

### Claim
With gpt-4o-mini as the only LLM, HierFlow outperforms Flow (the training-free, query-level baseline) by 4-6 points on three benchmarks: MATH accuracy 53.70 ± 0.91 vs. 48.15 ± 1.13, HotpotQA F1 71.75 ± 0.58 vs. 67.63 ± 0.73, and MBPP pass@1 82.40 ± 0.77 vs. 77.71 ± 0.89.

### Claim Source
Table 2, page 9 (cost comparison with Flow on MATH in Table 6, page 23)

### Metric
MATH accuracy, HotpotQA F1, MBPP pass@1 (higher is better), mean ± std over 3 independent runs

### Comparison
HierFlow vs. Flow, both training-free and query-level with gpt-4o-mini; also vs. Vanilla, CoT, SC@5 and the offline/trained methods ADAS, AutoFlow, AFlow, MaAS, DyFlow

### Falsification Criterion
On the same test splits with gpt-4o-mini, HierFlow's mean over 3 runs is not above Flow's by more than the run-to-run std on MATH, HotpotQA or MBPP, or HierFlow does not beat self-consistency with five CoT paths (SC@5: 49.18 MATH, 68.50 HotpotQA, 73.61 MBPP) by a clear margin.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x530 at 0x1CBE00221E0>

### Image Kind
table

### Caption
Table 2: Overall performance of manual and automatic workflow generation methods across different scenarios. The lower-right subscript reports the standard deviation. The best results are highlighted in bold, and the runner-up results are underlined.

### Arxiv Url
https://arxiv.org/abs/2607.21609

### Openreview Url
https://openreview.net/forum?id=oFWYxd9QWu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.21609

###  Split
train

---

## Paper 725
### Arxiv Id
2607.21615

### Title
FrED: External Data Influence Estimation via Domain Knowledge Graph Grounding

### Authors
['Theodoros Aivalis', 'Iraklis A Klampanos', 'Antonis Troumpoukis', 'Joemon M Jose']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Training data attribution asks which training examples are responsible for a given model output, which matters for copyright and accountability in generative models. The strongest attribution methods (TRAK, D-TRAK, DAS) need gradients from the model, which is infeasible for closed or very large models. Black-box alternatives score training images by embedding similarity to the output (e.g. CLIP cosine), but these score poorly on the Linear Datamodeling Score (LDS), a counterfactual benchmark that checks whether summed attribution scores predict how the model's loss changes when it is retrained on random halves of the data.

### Method
FrED scores each training image X_j for a target image C without touching the model. A latent score S_lat,j combines a likelihood term, the ViT-g-14 (OpenCLIP, LAION-2B) similarity p(c|x_j) raised to the 10th power, with a distinctiveness prior p(x_j) that down-weights training images in dense regions of the embedding space. A domain score comes from an art-history knowledge graph (painting and artist metadata from WikiArt, Wikipedia and DBpedia, embedded with Node2Vec); generated images, which have no metadata, are projected into the graph space by a CLIP-style contrastive alignment between ViT-g-14 image embeddings and Node2Vec embeddings. The final weight is alpha_j = S_lat,j x (1 + W / (k + R_dom,j)), where R_dom,j is the sample's integer rank under the domain score (an asymmetric, RRF-style boost).

Evaluation follows the D-TRAK ArtBench protocol: a 256x256 Stable Diffusion model fine-tuned with LoRA (r=128) on ArtBench-2 or ArtBench-5, the same 1,000 generated targets plus validation images, and LDS computed as the Spearman correlation between summed attribution scores and the actual diffusion loss across 64 random 50% training subsets (3 seeds each), averaged over targets. The authors reuse D-TRAK's pre-generated images and model weights. Table 7 ablates the formulation, starting from plain ViT-g-14 cosine similarity p(c|x_j).

### Claim
On ArtBench-2 validation images, FrED reaches LDS 29.10 ± 0.65% versus 12.30 ± 1.00% for plain ViT-g-14 similarity with the same encoder (ArtBench-5 validation: 28.90 ± 0.35% vs 9.30 ± 0.75%).

### Claim Source
Table 7, page 22 (Appendix F); FrED's numbers also appear in Table 1, page 7

### Metric
Linear Datamodeling Score in % (Spearman correlation, higher is better). ± is described in Appendix D.4 as a 95% bootstrap confidence interval (64 resamples) over the evaluation set.

### Comparison
Full FrED (Asymmetric Rank Boost) vs. the un-sharpened visual baseline p(c|x_j) (ViT-g-14 cosine similarity), with sharpened, prior-weighted, domain-only and linear-hybrid variants as intermediate ablations; all on the same targets and LDS ground truth.

### Falsification Criterion
Under the D-TRAK ArtBench-2 LDS protocol, FrED's validation LDS is not clearly above ViT-g-14 cosine similarity (e.g. below ~20% against a ~12% baseline), or the gap shrinks to within the reported intervals.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x727 at 0x1CBE0022300>

### Image Kind
table

### Caption
Table 7: Ablation study of our proposed attribution framework. LDS scores are reported. Our results show that raising the similarity score to a power (p5 and p10) significantly improves accuracy by rewarding the most relevant images and driving unimportant scores toward zero. Furthermore, our Asymmetric Rank Boost outperforms standard fusion by using the Domain's ranking to guide the visual comparison, ensuring the final attribution is both visually and semantically correct.

### Arxiv Url
https://arxiv.org/abs/2607.21615

### Openreview Url
https://openreview.net/forum?id=LzYzD8LNiK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.21615

###  Split
train

---

## Paper 726
### Arxiv Id
2607.22711

### Title
CORVUS: Context Optimization and Reduction Via Underlying Synchronization for LLM Coding Agents

### Authors
['Mingwei Zheng', 'David OBrien', 'Siwei Cui', 'Pardis Pashakhanloo', 'RAJDEEP MUKHERJEE', 'Myeongsoo Kim', 'Sachit Kuhar']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM coding agents keep an append-only trajectory of reasoning, tool calls and tool outputs. When an agent reads a file, the full contents are stored as a fixed snapshot in the history. Files then change because of the agent's own edits, so the history fills up with duplicate and outdated copies. Agents re-read files (26% of Claude Sonnet 4's file reads on SWE-PolyBench_Verified were re-reads) and sometimes edit against stale text, and both effects inflate token cost and the number of reasoning cycles. Existing context-management methods (sliding windows, summarization, observation masking) shrink the trajectory only after the redundant content has already been added.

### Method
The baseline is a 'Minimum Viable Agent' built on the Strands Agents framework with the tools common to 14 production and research coding agents: read_file, fs_write (write/edit, e.g. str_replace), list_directory and execute_bash. CORVUS changes only file reading. It replaces read_file with sync_file(f), which returns just the marker 'sync: f' and adds f to a synced file set. Before every reasoning cycle, a context-sync step reads the current contents of every file in the set from the repository and appends them as a 'synced context' block at the end of the prompt (prompt = system message + tool schemas + message history + synced context). So at most one current copy of each synced file is ever in the prompt. All other tools, prompts and settings are identical between the two agents.

Both agents run on all 382 SWE-PolyBench_Verified instances (Python, Java, JavaScript, TypeScript) and on 191 sampled SWE-Bench Pro instances with above-average patch size, with Claude Sonnet 3.7, Sonnet 4, Sonnet 4.5 and Qwen3-Coder-480B-A35B via AWS Bedrock, all at temperature 0. The metrics are input and output tokens summed over all reasoning cycles of a task, averaged over instances, plus the resulting dollar cost. Pass@1 is reported as a guardrail.

### Claim
On SWE-PolyBench_Verified with Claude Sonnet 4.5, CORVUS reduces average accumulated input tokens per task from 1,673,332 (append-only baseline) to 829,579 (-50.4%) and cost from $5.27 to $2.62 per instance, with comparable pass@1 (Table 5 'overall pass rate', benchmark scope not stated: 28.10% baseline vs. 29.49% CORVUS).

### Claim Source
Table 3, page 8

### Metric
Average total input tokens summed across all reasoning cycles per task (lower is better), averaged over the 382 instances; single run at temperature 0, no error bars or seeds reported

### Comparison
CORVUS (sync_file + per-cycle context sync) vs. the identical Minimum Viable Agent baseline that embeds read_file outputs in the trajectory, same model, tools, prompts and instances

### Falsification Criterion
Re-running both agents on SWE-PolyBench_Verified (or a random subset of it) with Claude Sonnet 4.5 at temperature 0, CORVUS's average input tokens per task are not substantially lower than the baseline's (e.g. a reduction under ~20%), or the reduction comes with a clear drop in pass@1 (more than a few points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x488 at 0x1CBE0022360>

### Image Kind
table

### Caption
Table 3: Token cost comparison between Baseline and CORVUS on two benchmarks.

### Arxiv Url
https://arxiv.org/abs/2607.22711

### Openreview Url
https://openreview.net/forum?id=sxZjrxwU2k

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.22711

###  Split
train

---

## Paper 727
### Arxiv Id
2607.27924

### Title
ODEWorld: A Continuous Predictive Architecture via Physical-Time Flow

### Authors
['Dongxiu Liu', 'Haoyi Niu', 'Peng Cheng', 'Yuan Gao', 'Xirui Kang', 'Sangli Teng', 'Koushil Sreenath', 'Xianyuan Zhan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Latent world models predict the future in a compact representation space rather than in pixels, which makes them cheaper than video diffusion models and useful for robot planning. Existing latent world models, including JEPA-style models, work in discrete time steps and can suffer representation collapse, because the encoder and the latent predictor are trained jointly through an indirect consistency loss. The paper asks whether modelling the latent dynamics as a continuous-time ODE in physical time gives better long-horizon video prediction and planning representations.

### Method
ODEWorld encodes 256x256 frames with a frozen DINOv2 encoder (16x16x768 features), with a separately trained RAE-style image decoder (L1 + LPIPS + GAN losses) mapping DINO features back to pixels. A cross-attention dynamics encoder f_dyn(s_t; s_0) maps the current DINO features, conditioned on the initial frame s_0, to a single 768-d latent token z_t; a cross-attention decoder g_dyn(z_t; s_0) reconstructs s_t. A 3-layer MLP velocity field v_theta(z_t, tau; z_0, c) takes the concatenation of z_t, z_0 and the goal condition c (goal image) as input, with the rescaled physical time tau injected via FiLM layers, and is trained so that it matches the target latent velocity obtained by a Jacobian-vector product of f_dyn with the feature-space velocity ds/dt (estimated by a 5-tap Savitzky-Golay filter, kernel [-2,-1,0,1,2]/10), under stop-gradient. The loss is reconstruction + velocity MSE with equal weights 1.

At inference, z_0 = f_dyn(s_0; s_0) is integrated forward with RK4, and each predicted z_tau is decoded via g_dyn and the DINO image decoder. Video prediction is evaluated on LIBERO (all 130 tasks, 6,500 demonstrations, re-rendered at 256x256) for 16-frame and 64-frame fragments with PSNR and LPIPS against ground truth. Baselines, trained by the authors on the same data: LDP (SD-VAE latent planner, open-loop autoregressive rollout, goal-image conditioning added) and V-JEPA 2 (ViT-L/16 checkpoint fine-tuned on LIBERO agentview video with CLIP language conditioning, plus a separately trained convolutional pixel decoder).

### Claim
On LIBERO video prediction, ODEWorld reaches PSNR 20.53 / LPIPS 0.109 on 16-frame fragments and 19.46 / 0.134 on 64-frame fragments, versus 17.60 / 0.157 and 16.47 / 0.166 for the strongest baseline, V-JEPA 2 (about +3 dB PSNR at both horizons).

### Claim Source
Table 1, page 10

### Metric
PSNR (higher is better) and LPIPS (lower is better) of predicted frames vs. ground truth; latency in seconds on one A100 also reported. Single numbers, no error bars, no seeds or number of evaluation clips reported.

### Comparison
ODEWorld vs. V-JEPA 2 and LDP, all trained by the authors on LIBERO and evaluated on 16- and 64-frame fragments

### Falsification Criterion
A re-trained ODEWorld fails to beat a comparably trained V-JEPA 2 (or LDP) on PSNR and LPIPS at both 16 and 64 frames on LIBERO, or the PSNR gap over V-JEPA 2 shrinks to well under 1 dB.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1130x294 at 0x1CBE0022510>

### Image Kind
table

### Caption
Table 1 Comparison on video prediction quality and latency.

### Arxiv Url
https://arxiv.org/abs/2607.27924

### Openreview Url
https://openreview.net/forum?id=plec5728e3

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.27924

###  Split
train

---

## Paper 728
### Arxiv Id
2607.29621

### Title
CENDRe: Concept Extraction with Natural Domain Representations

### Authors
['Antonia Holzapfel', 'Andres Posada Moreno', 'Sebastian Trimpe']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Concept extraction (CE) explains a trained network globally by clustering its latent activations into recurring patterns ('concepts'), localizing each concept in the input, and scoring how much it matters for each class. For time-series CNNs, existing CE methods (ECLAD-ts, MultiVISION) work only in the time domain, need the number of concepts K to be fixed by hand, and localize concepts with heuristics (upsampled activation maps or full receptive-field patches) that may not match the regions the model uses. Faithful localization matters because the concept importance scores are computed from those masks.

### Method
CENDRe builds per-timestep latent descriptors (LADs) by linearly upsampling activation maps of selected probe layers of a trained 1D CNN to a common length and concatenating them. It runs mini-batch k-means on all LADs to get J = 50 micro-centroids, then clusters the micro-centroids into K concepts, either by cosine-distance agglomerative clustering with K chosen to maximize the mean silhouette score (CENDRe_silhouette, default) or by HDBSCAN (CENDRe_HDBSCAN); CENDRe_kMeans instead runs k-means on LADs with a fixed K. Each concept is localized by the ReLU of the input gradient of a contrastive presence score (Eq. 3: inverse-distance similarity to the assigned micro-centroid minus mean similarity to micro-centroids of other concepts), averaged over the timesteps assigned to that concept (time mask = ReLU of the gradient of this sample-level presence w.r.t. the input); inserting an rFFT 'virtual inspection layer' (phi^-1 o phi, no learnable parameters) gives the frequency mask ReLU(Re(x_f ⊙ ∇_{x_f} presence)). A class-wise importance I_{c,k,ch} is the inner product of the concept mask with the noise-tunnel-smoothed gradient of the class logit, averaged over samples and normalized, then reduced to a class-agnostic I_{k,ch} (Eq. 5).

Evaluation: binary synthetic datasets (SyntheticLocal: shapes such as square, circle, triangle injected into a noisy sinusoid, 9 variants) with ground-truth primitive masks. InceptionTime10, ResNet1D-18 and DenseNet1D-121 are trained with AdamW (lr 1e-4, wd 1e-7, early stopping) over seeds 0-10. Each CE method runs on 256 samples. Alignment is the Relevance Mass Accuracy of the normalized concept mask inside the primitive mask. Soft Importance Correctness sIC = sum_{k,ch} max_p A_{p,k,ch} |I_{k,ch}| / sum_{k,ch} |I_{k,ch}| (Eq. 7). Fixed-K methods (ECLAD-ts, MultiVISION, CENDRe_kMeans) are swept over K in {2,4,6,8,10} and reported at the K with the best sRC; the automatic CENDRe variants run once.

### Claim
On the 9 SyntheticLocal datasets (33 runs each: 3 CNN architectures x 11 seeds), CENDRe's automatic variants achieve higher soft importance correctness than prior CE methods: family mean sIC 0.858 ± 0.107 (HDBSCAN) and 0.792 ± 0.110 (silhouette) vs. 0.722 ± 0.105 for MultiVISION and 0.556 ± 0.262 for ECLAD-ts, with CENDRe_HDBSCAN best on all 9 datasets.

### Claim Source
Table 6, page 21 (Appendix D.1.3); summarized in Figure 2, page 8; significance tests in Figure 9, page 23

### Metric
Soft Importance Correctness (sIC, in [0,1], higher is better). ± is std over the 33 runs per dataset (3 architectures x 11 seeds); the family Mean row pools all 9 datasets x 3 architectures x 11 seeds (297 runs per method). Brackets are the paper's 95% Student-t CI for the mean. The paper also reports paired two-sided Wilcoxon signed-rank tests, Holm-corrected, per architecture over 99 matched pairs (9 datasets x 11 seeds).

### Comparison
CENDRe_HDBSCAN and CENDRe_silhouette (automatic K, J = 50 micro-clusters) vs. ECLAD-ts and MultiVISION (K swept over {2,4,6,8,10}, best-sRC K reported), on the same trained models and data. CENDRe_kMeans (0.658) is an internal variant.

### Falsification Criterion
On SyntheticLocal, CENDRe_HDBSCAN's mean sIC is not above MultiVISION's and ECLAD-ts's by more than the run-to-run std (e.g. 95% CIs overlap), or CENDRe_silhouette's mean sIC is not clearly above ECLAD-ts's (gap of ~0.24 shrinks to within CI).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x388 at 0x1CBE0022570>

### Image Kind
table

### Caption
Table 6: Distributional summary (mean ± std, 95% CI) of sIC across CE methods and datasets.

### Arxiv Url
https://arxiv.org/abs/2607.29621

### Openreview Url
https://openreview.net/forum?id=ht3dAp9x7G

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.29621

###  Split
train

---

## Paper 729
### Arxiv Id
2608.00967

### Title
TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents

### Authors
['Jingyu Sun', 'Yuyang Xue', 'Mingyang Li', 'Zhengtao Yao', 'Jiachen Li', 'Yang Cui', 'Wenhao Cai', 'Haozhe Liu', 'Fangying Wang', 'Magdalene K Montgomery', 'Syed M Baker', 'Hongpeng Zhou']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM dialogue agents that run over many sessions cannot keep the whole history in context, so they rely on external memory. Most memory systems (Mem0, A-MEM, LangMem) store flat records that are overwritten or retrieved independently. This makes it hard to answer multi-hop or update-sensitive questions that need evidence scattered across sessions, and hard to trace which source utterances support an answer.

### Method
TrajWiki converts each dialogue exchange into an immutable episodic snapshot of extracted claims linked to the source messages. It appends each snapshot to the most compatible memory trajectory or starts a new one, recording claim-level ADD/REVISE/DEPRECATE edits. The trajectories are then compiled by an LLM into a persistent 'Memory Wiki' of index, entity, topic and inventory pages, each linking to trajectories. At query time the query is routed to the top t = 15 wiki pages, the union of their linked trajectories forms the candidate set, the top k = 15 trajectories are selected by relevance plus coverage minus redundancy, and these are expanded into source-linked snapshots for evidence-grounded answer synthesis. Embeddings use Qwen3-Embedding-8B; the backbone here is GPT-4o-mini.

In the Table 10 follow-up, the memory stores are frozen and answer generation is rerun on 200 LoCoMo multi-hop queries with GPT-4o-mini, identical answer instructions and a common 32K input-plus-output cap. 'No Wiki Routing' bypasses query-time wiki routing and ranks trajectories directly from the same frozen trajectory store. A method-blinded Claude Sonnet 4.6 judge labels each answer CORRECT, PARTIAL or wrong. JudgeScore = 100 (N_correct + 0.5 N_partial) / N. The 95% CIs on the differences come from 10,000 paired query-bootstrap draws.

### Claim
On 200 LoCoMo multi-hop queries with GPT-4o-mini and frozen memory stores, full TrajWiki scores 42.0 JudgeScore versus 31.3 when Memory Wiki routing is bypassed (difference -10.8, 95% paired-bootstrap CI [-16.0, -5.5]), while also using fewer generation input tokens (19.3K vs 30.9K).

### Claim Source
Table 10, page 23 (Appendix B)

### Metric
JudgeScore = 100 (correct + 0.5 partial) / N from a method-blinded Claude Sonnet 4.6 judge, higher is better; brackets are 95% CIs from 10,000 paired query-bootstrap draws (query-sampling uncertainty only, not variation across repeated stochastic generation runs). Strict accuracy and gold-reference coverage are also reported.

### Comparison
Full TrajWiki vs. No Wiki Routing (direct trajectory ranking over the same frozen store); also Latest Snapshot Only and Wiki Summaries Only

### Falsification Criterion
Rerunning the matched comparison (same frozen memory store, GPT-4o-mini, 32K cap, blinded judge) gives a Full minus No-Wiki-Routing JudgeScore difference whose paired-bootstrap 95% CI includes zero, or a gap that disappears across repeated generation runs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x405 at 0x1CBE0022720>

### Image Kind
table

### Caption
Answer-level ablations on 200 LoCoMo multi-hop queries. The full and ablated settings use frozen memory stores and a common 32K input-plus-output cap. Score differences are relative to Full TrajWiki, with 95% confidence intervals from 10,000 paired query-bootstrap draws. Strict accuracy and gold-reference coverage are percentages; input tokens are mean generation inputs, not full-pipeline deployment costs. Source-reference coverage is not reported for the summaries-only condition (N/A).

### Arxiv Url
https://arxiv.org/abs/2608.00967

### Openreview Url
https://openreview.net/forum?id=26nRwIZFcb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.00967

###  Split
train

---

## Paper 730
### Arxiv Id
2608.03648

### Title
Group Perspective Matters: Regulating Debate Relationships Can Mitigate Blind Conformity in Multi-Agent Debate

### Authors
['Hao Wu', 'Shoucheng Song', 'Chang Yao', 'Huaiyu Wan', 'Youfang Lin', 'Kai Lv']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multi-Agent Debate (MAD) has several LLMs answer a question, read each other's answers, and revise over several rounds. A known failure is blind conformity: a correct minority agent switches to the incorrect majority answer. Existing fixes filter which peer messages are passed on using self-reported confidence (CortexDebate) or perplexity (MAD-M2), but these signals are poorly correlated with correctness. The paper instead regulates who listens to whom, and how each agent samples, based on group-level agreement signals.

### Method
Three copies of the same frozen LLM (Qwen3-8B), each with a distinct persona prompt, debate for 3 rounds. After each round, every pair of agents gets an evidence score: the mean of the cosine similarities (rescaled to [0,1]) between BGE-M3 embeddings of their summarized conclusions and of their reasoning. Subjective Logic turns each agent's row of evidence into belief masses toward each peer plus an uncertainty mass (base weight = number of agents).

A Selection RL-Agent maps the concatenated beliefs, uncertainties and one-hot IDs to independent Bernoulli probabilities, which decide whether agent i sees peer j's response in the next round. A Behavior RL-Agent takes each agent's evidence (fused with its selected peers' evidence via Dempster's combination rule) and outputs that agent's temperature and top-p in [0,1] for the next round. Both small policies are trained jointly with HAPPO using a shared terminal reward of +1 for a correct final answer. The LLM itself is not fine-tuned. For math, training uses the GSM8K training set; evaluation is on GSM8K (ID) and AIME24, GSM-Hard, MATH-500 (OOD), all baselines using the same personas.

### Claim
With Qwen3-8B (3 agents, 3 rounds) and policies trained only on GSM8K, DEAR reaches 73.5% accuracy on out-of-distribution GSM-Hard vs. 61.8% for the best multi-agent baseline (DMAD) and 60.3% for CoT-SC (16 samples), and 85.0% on MATH-500 vs. 78.8% for DMAD, while using fewer tokens per task (6.2K vs. 23.4K on GSM-Hard).

### Claim Source
Table 1, page 7 (GPT-4o-mini replication in Table 3, page 15)

### Metric
Accuracy (%) on a 400-example random subset of each benchmark, higher is better; average tokens per task (K), lower is better. Single run; no error bars or seeds reported.

### Comparison
DEAR vs. CoT, CoT-SC, Majority Voting, MAD, DMAD, CortexDebate, MAD-M2(O), ECON, all with Qwen3-8B and identical personas

### Falsification Criterion
On the same 400-example GSM-Hard subset (or a comparable random subset), a re-trained DEAR does not exceed the best of DMAD/MAD/MAD-M2(O) with the same personas by more than ~5 accuracy points, or on MATH-500 does not exceed DMAD at all.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x825 at 0x1CBE00228A0>

### Image Kind
table

### Caption
Table 1: Performance comparison on Qwen3-8B. We highlight the optimal and suboptimal results. Acc. (%) denotes accuracy, and T. (K) represents the average tokens per task.

### Arxiv Url
https://arxiv.org/abs/2608.03648

### Openreview Url
https://openreview.net/forum?id=BqTbDi43uU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.03648

###  Split
train

---
