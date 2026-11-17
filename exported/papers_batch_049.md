# NeurIPS 2026 Papers — Batch 49

## Paper 481
### Arxiv Id
2605.18645

### Title
Articulation in Prime: Primitive-Based Articulated Object Understanding from a Single Casual Video

### Authors
['Arslan Artykov', 'Tom Ravaud', 'Nicolás Violante', 'Vincent Lepetit']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
An articulated object, such as a laptop, drawer or fan, is made of rigid parts connected by revolute (rotating) or prismatic (sliding) joints. Recovering its part segmentation and joint parameters from a single casually captured video would make it easy to build digital twins for robotics and simulation. Existing single-video methods depend on long-term point tracks or wide-baseline matches, which break under strong camera motion and occlusion. Learning-based methods, on the other hand, generalize poorly beyond the object categories they were trained on.

### Method
The input is a sequence of depth maps and camera poses (on synthetic data these are ground truth; on real video they come from ViPE, with SAM2 object masks), back-projected to per-frame partial point clouds in world coordinates (T = 25 frames, N = 4096 points per frame). The object is represented by up to Q = 10 convex superquadric primitives, which are softly assigned to up to P = 8 parts. Half of the candidate parts carry a revolute joint and half a prismatic joint, each parameterized as a screw/twist vector with a per-frame motion amount. Points are assigned to primitives through a small MLP on the 3D coordinates combined with learned per-primitive features. Unused parts and primitives are pruned through existence probabilities, so the number of parts and the joint types are discovered automatically.

Everything is optimized jointly with Adam (10k steps, lr 5e-3). The losses are a visibility-aware two-way reconstruction loss (only the primitive surface points visible to the camera are counted, with soft occlusion computed by Nvdiffrast z-buffering), an L1 scene-flow loss against GMSF scene flow, and sparsity, existence, smoothness and entropy regularizers. Five seeds are run per object, and the run with the lowest final loss is kept. On AiP-synth (16 PartNet-Mobility objects rendered with SAPIEN along circular or ping-pong camera trajectories with heavy occlusion), the method is compared with Video2Articulation, ReArt and Articulate-Anything, which the authors ran themselves. The metrics are part mIoU, joint-axis angle error, pivot point-to-line distance, motion-state L1 error and joint-type accuracy.

### Claim
On the AiP-synth benchmark, for revolute joints, the primitive-fitting method achieves a joint-axis error of 0.52 ± 1.38° and a part mIoU of 0.85 ± 0.20. The best baseline, Video2Articulation, gets 51.20 ± 34.99° and 0.48 ± 0.31, and joint-type accuracy is 100% vs. at most 33.3% for the baselines.

### Claim Source
Table 1, page 6

### Metric
Joint-axis angle error in degrees (lower is better), part mIoU (higher is better), pivot position error in cm, motion-state L1 error, and joint-type accuracy in %. ± appears to be the standard deviation across objects/sequences in the benchmark, not across seeds. No seed variance is reported, and the method keeps the best of 5 seeds by final loss.

### Comparison
The method (Ours) vs. Video2Articulation, ReArt and Articulate-Anything, all run on the same AiP-synth sequences, split into revolute and prismatic joints.

### Falsification Criterion
Re-running the method on AiP-synth-style sequences (PartNet-Mobility objects rendered with circular or ping-pong camera trajectories) gives a mean revolute axis error comparable to Video2Articulation's (tens of degrees), or a revolute mIoU not clearly above 0.48. Equivalently, the best baseline run under the same inputs comes within the reported spread of the method.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x311 at 0x1CBD1F21A30>

### Image Kind
table

### Caption
Table 1: Quantitative results on the AiP-synth dataset. 'N/A' means the method does not predict the metric. 'F' means the method fails on the category. Best results are in bold.

### Arxiv Url
https://arxiv.org/abs/2605.18645

### Openreview Url
https://openreview.net/forum?id=E1IZTqQCz0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.18645

###  Split
train

---

## Paper 482
### Arxiv Id
2605.18674

### Title
Efficient Lookahead Encoding and Abstracted Width for Learning General Policies in Classical Planning

### Authors
['Michael Aichmüller', 'Simon Ståhlberg', 'Martin Funkquist', 'Hector Geffner']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Generalized planning aims to learn a single policy that solves every instance of a classical planning domain (Blocksworld, Rovers, etc.), including instances far larger than those seen in training. Relational graph neural networks (R-GNNs) trained with Q-learning can learn such policies, but their expressivity is limited (roughly C2 logic). Prior work (Aichmüller and Geffner, 2025) let the policy choose among states reachable by an IW(1) width-based lookahead search ('jumps') rather than primitive actions, which simplifies the problem. That approach encoded each successor state separately, which is expensive in memory and compute, and IW(1) itself becomes slow on the very large instances of the IPC 2023 Learning Track (e.g., 488-block Blocksworld).

### Method
The paper makes two changes. (1) Aggregated-Delta (AD) encoding: instead of running the R-GNN on the current state s and each successor s' separately (the 'External' encoding), the whole lookahead tree is encoded as one relational graph. The current state is encoded fully (with goal-true/goal-false atoms); each successor s' gets its own state object node connected only to the atoms it adds and deletes relative to s, plus tree-edge atoms between parent/child successors and depth nodes with ordering atoms. One forward pass gives Q(s, s') = MLP(f(o_s'), sum over objects f(o)) for every successor. An auxiliary pairwise ranking loss over depth-node scores enforces depth order. (2) Abstracted IW(1) (AIW): during the novelty check, each ground atom P(o1..on) is abstracted n ways by replacing all but one argument with its type; the atom is novel if any abstracted form is novel. Atoms that appear in the goal are not abstracted. This makes the number of novel atoms linear in the number of objects.

All learned policies (AIW-AD, IW-AD, AIW-Ext, IW-Ext, Flat-AA) use the same R-GNN (embedding size 32, smooth-max aggregation, Mish MLPs) and the same deep Q-learning with lifted hindsight relabeling, reward -1 per transition, Boltzmann exploration, 5 seeds per method and domain, 12 h limit on one A10/L40S GPU. The best of 5 checkpoints (selected by validation coverage) is tested greedily, with no backtracking, on the 90 test instances per IPC 2023 domain (30 easy / 30 medium / 30 hard), with a 1000-choice limit and 60 min timeout for IW-policies (15 min for flat). LAMA gets 1 h and 90 GB per instance. Distincter and GOOSE numbers are copied from their papers.

### Claim
On the IPC 2023 Learning Track test set (10 domains x 90 instances), the greedy AIW-AD policy solves 668/900 instances (74%), versus 463/900 (51%) for the direct baseline IW-Ext, 529 for IW-AD, 457 for AIW-Ext, 519 for the flat Flat-AA policy, and 586 for the LAMA planner run under the authors' setup.

### Claim Source
Table 1, page 7

### Metric
Coverage = number of test instances solved (higher is better), out of 90 per domain and 900 total. No error bars; for each learned method the best of 5 checkpoints from 5 training seeds (selected on validation coverage) is reported.

### Comparison
AIW-AD vs. IW-Ext (prior IW-policy method with External encoding, retrained with the same pipeline), vs. the single-change ablations IW-AD and AIW-Ext, vs. Flat-AA (primitive-action policy), and vs. LAMA (classical planner, 1 h / 90 GB). Distincter and GOOSE are copied from their papers and are not matched comparisons.

### Falsification Criterion
Retraining with the described setup, AIW-AD's total coverage does not exceed IW-Ext's by a wide margin (e.g., gap under ~50 instances), or it does not exceed LAMA's coverage. For a single-domain check, AIW-AD fails to solve clearly more hard Blocksworld (30/30 vs. 0/30) or hard Spanner (30/30 vs. 1/30) instances than IW-Ext.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1133 at 0x1CBD1F21BE0>

### Image Kind
table

### Caption
Table 1: IPC 2023 benchmark coverage results for AIW with AD encoding (highlighted in bold) against ablations and baselines. Methods marked * perform exponential search at test time. Numbers in parentheses are percentages of row totals.

### Arxiv Url
https://arxiv.org/abs/2605.18674

### Openreview Url
https://openreview.net/forum?id=kR1PKyczWe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.18674

###  Split
train

---

## Paper 483
### Arxiv Id
2605.18736

### Title
Spectral Progressive Diffusion for Efficient Image and Video Generation

### Authors
['Howard Xiao', 'Brian Chao', 'Lior Yariv', 'Gordon Wetzstein']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion transformers spend most of their compute on self-attention over all image tokens at every denoising step, so cost grows quickly with resolution. Diffusion models are known to generate content roughly from low to high frequency: early, noisy steps only resolve coarse structure, while high-frequency detail is still buried in noise. In principle, the early steps could therefore run at lower resolution without losing anything. Existing progressive-resolution methods either need architectural changes and training from scratch, or rely on hand-tuned upsampling heuristics. The question here is whether pretrained flow-matching image and video models can be sped up substantially by growing resolution along a single denoising trajectory while keeping quality.

### Method
Generation starts at a reduced resolution (for S = 2 on 1024^2 Z-Image: 64^2 latent, then 128^2 latent). At a transition time t_i the current state is transformed with an orthonormal DCT, its coefficients are placed in the low-frequency slots of a larger spectrum, the new high-frequency slots are filled with t_i * N(0,1) noise, and the result is inverse-DCT'd to the higher resolution (spectral noise expansion). The state is then rescaled and the timestep re-indexed (Eqs. 5-6) so that the higher noise level matches the pretrained model's schedule, and the ODE continues. Transition times come from the measured latent power spectrum: t_i is the time when the highest frequency representable at scale s_i stops being noise-dominated, controlled by a single tolerance delta (0.01 by default).

Fine-tuning variant (Sec. 4.3, App. D.2): a rank-32 LoRA on Z-Image is trained for 2000 iterations (batch 8, lr 1e-4, DiffSynth Studio defaults) with stage-specific straight-line velocity targets. These run from the expanded, timestep-aligned state at the start of each resolution stage to the standard flow-matching state at the next transition time, using a shared noise sample. Training data is 5K synthetic images from 50-step full-resolution Z-Image on MS-COCO prompts disjoint from the evaluation prompts. Evaluation follows the RALU protocol: ImageReward, CLIP-IQA and NIQE on 5,000 MS-COCO validation prompts, plus T2I-CompBench and GenEval. Speedups are wall-clock relative to 50-step Z-Image on one H100.

### Claim
On Z-Image at 1024^2, Spectral Progressive Diffusion with LoRA fine-tuning (delta = 0.01, S = 2) at 678.77 TFLOPs (7.81x speedup) reaches ImageReward 0.918, versus 0.763 for the 7-step full-resolution Z-Image baseline at 701.92 TFLOPs (5.97x); in the 10-step tier it gets 0.923 vs. 0.851 at 962.95 vs. 997.68 TFLOPs.

### Claim Source
Table 6, page 27 (Appendix D.2); a subset appears in Table 2, page 6

### Metric
ImageReward (higher is better) averaged over 5,000 MS-COCO validation prompts; CLIP-IQA, NIQE, T2I-CompBench, GenEval as secondary. No error bars, standard deviations or seed variation are reported.

### Comparison
Ours (LoRA, delta=0.01, S=2) and Ours (training-free, S=2) vs. Z-Image run with fewer denoising steps at full resolution (10 and 7 steps), at matched FLOPs within each speedup tier

### Falsification Criterion
At equal or lower FLOPs than 7-step full-resolution Z-Image, the LoRA-fine-tuned progressive sampler does not beat the 7-step baseline's ImageReward on the 5K MS-COCO prompts by a clear margin (e.g., the gap is below about 0.05, or within the spread across generation seeds), or it loses on GenEval and T2I-CompBench as well.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x538 at 0x1CBD1F21D00>

### Image Kind
table

### Caption
Table 6: Quantitative comparisons on latent-space image generation with fine-tuning. We evaluate Z-Image at 1024^2 resolution and group methods into wall-clock speedup tiers. Speedup is calculated relative to the 50-step Z-Image baseline wall-clock runtime on a single H100 GPU. T and S denote temporal and spatial acceleration methods, respectively. All metrics are evaluated using the same protocol as Table 1.

### Arxiv Url
https://arxiv.org/abs/2605.18736

### Openreview Url
https://openreview.net/forum?id=ddRju4BSEw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.18736

###  Split
train

---

## Paper 484
### Arxiv Id
2605.18740

### Title
Vision-OPD: Learning to See Fine Details for Multimodal LLMs via On-Policy Self-Distillation

### Authors
['Qianhao Yuan', 'Jie Lou', 'XingYu Li', 'Hongyu Lin', 'Le Sun', 'Xianpei Han', 'Yaojie Lu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multimodal LLMs often get fine-grained visual questions wrong when the answer depends on a small region of a large image. The authors show that the same model answers these questions 18 to 22 points more accurately on ZoomBench when it is given an evidence-centered crop instead of the full image. 'Thinking-with-Images' agents close part of this gap by cropping and zooming at inference time, but each crop costs extra encoding and model calls. The paper asks whether this zooming benefit can instead be trained into a single full-image forward pass.

### Method
Training data: 6.2K synthetic triplets (full image x with the target region outlined by a red box, a 2x-resized crop x' of that region, and a question q about the region). Qwen3.5-397B writes q from the crop, and the spatial instruction 'Only focus on the objects inside the red bounding box' is appended. Vision-OPD needs no answers. For the baselines, Qwen3.5-397B also produces majority-vote answer labels, and a question is kept only when more than 75% of its sampled answers agree.

Vision-OPD uses one MLLM (Qwen3.5-4B or 9B, non-thinking mode) as both student and teacher. The student sees (x, q) and samples an on-policy response of up to 1024 tokens. Along that response, the loss is the token-level JSD (beta = 0.5) between the student's next-token distribution and the teacher's distribution, where the teacher sees (x', q). The divergence is computed over the student's top-100 logits plus a tail-probability term. Gradients flow only through the student. The teacher is an EMA of the student (alpha = 0.05). Training runs for 1 epoch. The baselines use the same data and backbone: SFT on the self-teacher's successful crop-conditioned generations, GRPO and DAPO with binary rewards against the labels, and OPSD (on-policy self-distillation that uses ground-truth labels).

### Claim
With the same 6.2K training samples and backbone, Vision-OPD beats the best of SFT, GRPO, DAPO and OPSD on V* Bench and ZoomBench: Qwen3.5-4B reaches 92.15 vs. 85.34 (V*) and 59.76 vs. 55.74 (ZoomBench), and Qwen3.5-9B reaches 94.76 vs. 89.53 (V*) and 65.80 vs. 58.46 (ZoomBench).

### Claim Source
Table 2, page 7

### Metric
Accuracy (%) on each benchmark, higher is better; single runs, with no seeds, standard deviations or confidence intervals reported

### Comparison
Vision-OPD vs. SFT on self-teacher, GRPO, DAPO and OPSD (and the untrained Vanilla model), all trained on the same data from the same Qwen3.5-4B or 9B checkpoint

### Falsification Criterion
After retraining at the 4B scale, Vision-OPD fails to beat the best of SFT, GRPO, DAPO and OPSD on V* Bench or ZoomBench, or its margin falls within the run-to-run spread across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x566 at 0x1CBD1F21E50>

### Image Kind
table

### Caption
Table 2: Comparison with SFT, RLVR methods and OPSD. Vision-OPD consistently outperforms all baselines while maintaining strong performance on holdout tasks.

### Arxiv Url
https://arxiv.org/abs/2605.18740

### Openreview Url
https://openreview.net/forum?id=bUVKljerUo

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.18740

###  Split
train

---

## Paper 485
### Arxiv Id
2605.18753

### Title
DashAttention: Differentiable and Adaptive Sparse Hierarchical Attention

### Authors
['Yuxiang Huang', 'Nuno Gonçalves', 'Federico Alvetreti', 'Lei Li', 'Xu Han', 'Edoardo Ponti', 'André Martins', 'Marcos Treviso']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Hierarchical trainable sparse attention methods such as NSA and InfLLMv2 make long-context LLMs cheaper by summarizing the KV cache into chunks, picking the top-k chunks per query with coarse scores, and then running exact softmax attention only on the selected tokens. The fixed top-k budget ignores that different queries, heads and layers need different amounts of context, and the hard selection cuts the gradient path between the routing stage and the fine attention stage. These methods only pay off if the sparse kernels are actually faster than dense FlashAttention at realistic context lengths, and top-k selection plus index materialization adds overhead that can eat into the savings.

### Method
DashAttention has three stages. Stage 0 summarizes each chunk of B = 64 keys with a local softmax attention driven by a learned per-KV-head query (initialized at zero, so it starts as mean pooling). Stage 1 scores the query against the chunk summaries and applies alpha-entmax (alpha = 1.5) instead of top-k, giving a sparse, query-dependent set of chunks; with GQA the entmax probabilities are averaged over each group's query heads, and the support is stored as a bit-packed int32 mask plus a per-chunk log-prior bias d. Stage 2 is a masked FlashAttention-style kernel that walks the bit-packed mask in one fused pass and adds d to the logits before the online softmax. All three stages are fused Triton kernels.

For the efficiency benchmark (Sec. 5.2, App. B.2) the authors time the attention kernels alone on one NVIDIA GH200 (CUDA 13.2, PyTorch 2.10.0, Triton 3.6.0, bf16, torch.compile, Triton do_bench), with 32 query heads, 2 KV heads, head dim 128, chunk size 64. They sweep context N in {16K, 32K, 64K, 96K} and chunk sparsity s in {75%, 87.5%, 93.75%}; top-k baselines use k = (1 - s) * N / 64, and DashAttention's Stage 2 mask is replaced by a random bit-packed mask at the target sparsity. Prefill uses batch size 1, decoding batch size 24. Speedup is reported relative to dense FlashAttention-3; NSA uses an open-source Triton implementation and InfLLMv2 its official kernel.

### Claim
At 75% chunk sparsity in prefill (batch 1, 32 query / 2 KV heads, d = 128, chunk 64, GH200), DashAttention's kernels run 1.34x, 1.39x, 1.55x and 1.63x faster than FlashAttention-3 at 16K, 32K, 64K and 96K tokens, while InfLLMv2 reaches only 0.96-1.04x and NSA 0.71-0.82x; DashAttention is also fastest in every decoding cell (e.g. 3.36x vs 3.10x for InfLLMv2 at 96K, 93.75% sparsity).

### Claim Source
Table 5, page 9

### Metric
Wall-clock speedup over dense FlashAttention-3 (higher is better), measured with Triton do_bench; no error bars or run-to-run variance reported

### Comparison
DashAttention vs. InfLLMv2 (official kernel) and NSA (open-source Triton implementation), each normalized to FlashAttention-3, at matched chunk size and matched chunk sparsity

### Falsification Criterion
On a comparable Hopper GPU with the same configuration, DashAttention's prefill kernel at 75% sparsity is not faster than both FlashAttention-3 and InfLLMv2 at 16K-96K (e.g. speedup over FA3 below about 1.2x or within ~10% of InfLLMv2), or InfLLMv2 matches or beats DashAttention in decoding.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x308 at 0x1CBD1F21FA0>

### Image Kind
table

### Caption
Table 5: Wall-clock speedup over full attention with FlashAttention (higher is better). Columns are chunk sparsity s, the fraction of chunks not routed to Stage 2; the corresponding top-k is (1-s)·N/64. Iv2 denotes InfLLMv2 and DA denotes DashAttention. Best results in bold.

### Arxiv Url
https://arxiv.org/abs/2605.18753

### Openreview Url
https://openreview.net/forum?id=axGCEGSg4a

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.18753

###  Split
train

---

## Paper 486
### Arxiv Id
2605.18810

### Title
D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting

### Authors
['Tianyu Wu', 'Yu Yao', 'Zhenting Qi', 'Han Zheng', 'Chengxi Zhang', 'Zhuohan Wang', 'Haoran Ma', 'Zichun Liao', 'Hima Lakkaraju', 'Ju Li', 'Yilun Du']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Speculative decoding speeds up LLM inference by letting a small draft model propose tokens that the large target model verifies in one forward pass. Verification is prefix-based, so a wrong draft token rejects everything after it. Parallel block drafters such as DFlash predict all B tokens of a block in a single forward pass, and they are trained with cross-entropy weighted by a fixed exponential decay over block positions. A fixed schedule cannot follow which positions actually limit acceptance as the drafter improves. The number of draft tokens accepted per block (emitted length) is the main factor behind the wall-clock speedup.

### Method
D-PACE keeps the DFlash drafter architecture and inference unchanged and replaces only the training loss. Let q_i be the draft's probability of the target-selected token at block position i. The expected accepted length is approximated by the surrogate S = sum_k prod_{i<=k} q_i. Differentiating S gives per-position weights w_j = (prod_{i<=j} q_i) * f_j, where f_j = 1 + sum_{m>j} prod_{i=j+1..m} q_i. To keep the weights from vanishing, each q_i is smoothed only inside the weight, as q~_i = (1-alpha) q_i + alpha with alpha = 0.5. This gives w̄_j = sum_{m>=j} prod_{i<=m} q~_i, which is detached from the gradient. The loss is sum_j w̄_j * (-log q_j), with an unsmoothed cross-entropy term.

Main setting: target Qwen3-4B (thinking mode off), 3-layer DFlash drafter, block size B=16, trained on the DFlash authors' Qwen3-4B-Instruct-100K dataset (Nemotron-Post-Training-v2 + CodeAlpaca prompts with target-generated responses) in SpecForge. Training uses AdamW at lr 6e-4, effective batch 4, sequence length 2048, 512 anchor positions and 6 epochs on one H200. The baseline is the same training with DFlash's decayed CE, exp(-(j-1)/7). Evaluation uses DFlash's benchmark code on GSM8K, MATH-500, HumanEval, MBPP, MT-Bench and Alpaca. It reports average emitted length tau and wall-clock speedup SR over autoregressive decoding, measured on an L40S.

### Claim
For a 3-layer DFlash drafter of Qwen3-4B (B=16, epoch 6, greedy T=0), training with D-PACE instead of DFlash's decayed cross-entropy raises the six-benchmark average emitted length from 4.10 to 4.52 (+10.2%) and the average speedup from 2.93x to 3.20x, and tau improves on all six benchmarks (e.g. MATH-500 5.44 -> 6.12).

### Claim Source
Table 1, page 6

### Metric
Average emitted length tau (accepted tokens per verification step, higher is better) and wall-clock speedup SR over autoregressive decoding (higher is better). Single run per setting, with no seeds, std or confidence intervals reported.

### Comparison
D-PACE loss vs. DFlash decayed-CE loss (also vs. Top-3 prefix mask and Accept-rate), with the same drafter architecture, data, hyperparameters and number of epochs

### Falsification Criterion
Retrained under matched conditions, the D-PACE drafter's six-benchmark average tau is not clearly above the decayed-CE baseline (e.g. less than about 3% higher), or D-PACE fails to beat the baseline on most of the six benchmarks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x855 at 0x1CBD1F220F0>

### Image Kind
table

### Caption
Table 1: Main result. Decoding speedup (SR) and average emitted length (τ) on six benchmarks at two draft depths (3L, 5L) and two temperatures (T=0, 1) for DFlash drafts of Qwen3-4B at epoch 6. "Top-3 prefix mask" is the hard-mask baseline adapted from GRIFFIN [10]. "Accept-rate" directly optimizes the accepted-length surrogate in Eq. 4; see Sec. 4.1 and App. B.

### Arxiv Url
https://arxiv.org/abs/2605.18810

### Openreview Url
https://openreview.net/forum?id=QrjZX92zUN

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.18810

###  Split
train

---

## Paper 487
### Arxiv Id
2605.18817

### Title
Multi-Token Residual Prediction

### Authors
['Yufeng Xu', 'Zishuo Bao', 'Qian Wang', 'Zeshen Zhang', 'Haoqi Zhang', 'Bowen Peng', 'Ang Li', 'Rahul Chalamala', 'Yucheng Lu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion language models (DLMs) generate text by repeatedly denoising a masked sequence, revealing several tokens per backbone forward pass. Revealing more tokens per step raises throughput but lowers quality, because tokens revealed together are decoded without seeing each other. In threshold-based (dynamic) decoding, every masked position whose top-1 confidence exceeds a threshold tau is revealed at once. Low thresholds are fast but commit many premature tokens and accuracy drops sharply. A cheap way to catch those premature reveals would make aggressive thresholds usable.

### Method
MRP (Multi-token Residual Prediction) is a small 3-layer transformer attached to a frozen block-diffusion backbone (SDAR-Chat 1.7B/4B/8B, block size 16). It takes the backbone's hidden states and the token embeddings of the sequence after the new tokens are revealed, and predicts the residual delta between the backbone logits at the current step and at the next denoising step. Corrected logits are l + delta, computed with the backbone's frozen LM head. It is trained by forward KL between softmax(l_{t-1}) (a second backbone pass on the sequence with ground-truth tokens revealed) and softmax(l_t + delta_t), restricted to still-masked positions, on SFTDatasetV3 for one epoch (AdamW, lr 1e-3, K=2 unrolled MRP steps).

Remasking mode (Algorithm 4): at each step the backbone reveals the set R of masked positions with confidence above tau. One MRP forward then predicts the next-step logits l + delta, and any position in R whose corrected confidence falls below the same tau is masked again. Both methods use the WINO max-accept cap m = min(max(floor(0.7 n), 5), L). The baseline is plain threshold-based dynamic decoding at the same tau. Evaluation follows the SDAR protocol: greedy decoding, max 4096 generated tokens, GSM8K and MATH500 (0-shot CoT), HumanEval and MBPP (0-shot), in SGLang on one H100.

### Claim
With threshold-based dynamic decoding at tau = 0.5 on SDAR-Chat backbones, MRP Remask raises accuracy over plain dynamic decoding by at least 11 points on every benchmark and scale, e.g. on SDAR-1.7B GSM8K from 41.6% to 59.1% (+17.5) and on SDAR-8B HumanEval from 32.3% to 54.9% (+22.6).

### Claim Source
Table 3, page 9

### Metric
Task accuracy (%), higher is better. Greedy decoding, single run; no error bars, seeds or confidence intervals are reported.

### Comparison
MRP Remask vs. plain threshold-based dynamic decoding at matched threshold tau (same backbone, same max-accept cap, same benchmark), for tau in {0.5,...,0.9} and SDAR 1.7B/4B/8B.

### Falsification Criterion
At tau = 0.5, MRP Remask improves accuracy over plain dynamic decoding by less than about 5 points (or not at all) on SDAR-1.7B GSM8K or on any of the four benchmarks at a given scale, with the paper's released MRP weights and decoding settings.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1416x833 at 0x1CBD1F22240>

### Image Kind
table

### Caption
Table 3: MRP remasking improves the accuracy of low-threshold dynamic decoding. For each SDAR backbone (1.7B/4B/8B) and unmasking threshold tau, we report task accuracy (%, ↑) for plain threshold-based Dynamic decoding (Dyn.; our baseline) and for MRP Remask (Remask; our approach), which reuses the MRP-corrected confidence to remask over-eager reveals with the same tau for both the reveal and the remask (no extra tuning). Next to each Remask value we report its accuracy change over Dynamic at matched tau (green: gain, red: loss).

### Arxiv Url
https://arxiv.org/abs/2605.18817

### Openreview Url
https://openreview.net/forum?id=GneHMvQsU0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.18817

###  Split
train

---

## Paper 488
### Arxiv Id
2605.18822

### Title
Hybrid-LoRA: Bridging Full Fine-Tuning and Low-Rank Adaptation for Post-Training

### Authors
['Chengqian Zhang', 'Wei Zhu', 'Kyumin Lee']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reinforcement learning with verifiable rewards (GRPO, GSPO) is now a standard way to post-train LLMs for reasoning, but doing it with full fine-tuning (FFT) is memory- and compute-hungry. LoRA is far cheaper but usually leaves a gap to FFT on hard reasoning tasks. Prior LoRA variants (AdaLoRA, AutoLoRA, LoRA-Drop) reallocate rank within the low-rank space. This paper instead asks which individual linear modules should be fully fine-tuned and which can be left to LoRA, under a fixed budget of fully fine-tuned parameters.

### Method
Hybrid-LoRA has two stages. In the probing stage, SVD-style LoRA (rank 16, x A E B with a diagonal coefficient vector e, as in AdaLoRA) is attached to all seven linear module types (q, k, v, o, gate, up, down) in every layer, and only LoRA is trained for 500 warm-up steps. Then, for each validation batch, the module set is randomly split into two halves; two backward passes are run, each with one half disabled, and each module's batch score is s = (1/r)·||e ⊙ ∇_e L_val||_1 from the pass where it was active. Over batches, the Hybrid-Score is H = mean(s)·std(s). Modules are sorted by H ascending and the lowest-scoring ones are assigned to full fine-tuning until they reach 10% of the candidate-module parameters; all others get LoRA.

In the final stage the model is reinitialised from the pretrained checkpoint and post-trained with GRPO (or GSPO) on Mixture-of-Thoughts, with lr 1e-6 for FFT modules and 2.5e-5 for LoRA modules, group size 4, clip 0.2, KL 0.01, temperature 1.0, keeping the checkpoint with lowest validation loss (evaluated every 50 steps). The baselines AdaLoRA, AutoLoRA and LoRA-Drop use the same hybrid setup but pick the bottom 10% of modules by their own criterion (allocated rank, learned architecture weight alpha, LoRA output contribution) for FFT, keeping the number of tunable parameters comparable (105-106M on Qwen2.5-1.5B).

### Claim
On Qwen2.5-1.5B-Instruct post-trained with GRPO under a matched ~105M tunable-parameter budget, Hybrid-LoRA beats the best of AdaLoRA/AutoLoRA/LoRA-Drop module selection on all six benchmarks, e.g. Math-500 pass@1 80.2 vs 77.4, AIME-24 pass@4 38.0 vs 34.7, GPQA 37.3 vs 35.1, and comes within 2.0 points of full fine-tuning on every benchmark.

### Claim Source
Table 1, page 8

### Metric
Math-500 pass@1, AIME-24/25 pass@4, LeetCodeDataset pass@4, MMLU-Pro and GPQA accuracy (all %, higher is better). Single run per cell; no seeds, standard deviations or confidence intervals reported.

### Comparison
Hybrid-LoRA vs. AdaLoRA-, AutoLoRA- and LoRA-Drop-based module selection (same 10% FFT budget, rest LoRA), all with GRPO on Qwen2.5-1.5B-Instruct; GRPO full fine-tuning as reference.

### Falsification Criterion
Under matched GRPO training on Qwen2.5-1.5B-Instruct, the best baseline selection criterion matches or beats Hybrid-LoRA on Math-500 (within about 1 point) or on most of the six benchmarks, or the gain disappears across repeated seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x758 at 0x1CBD1F22390>

### Image Kind
table

### Caption
Table 1: Overall reasoning benchmark performance. Full-FT (ref.) is the full-parameter reference.

### Arxiv Url
https://arxiv.org/abs/2605.18822

### Openreview Url
https://openreview.net/forum?id=DFA11q5IQD

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.18822

###  Split
train

---

## Paper 489
### Arxiv Id
2605.18859

### Title
TwinRouterBench: Fast Static and Live Dynamic Evaluation for Realistic Agentic LLM Routing

### Authors
['Pei Yang', 'Wanyi Chen', 'Tongyun Yang', 'Pengbin Feng', 'Jiarong Xing', 'Wentao Guo', 'Yuhang Yao', 'Yuhang Han', 'Hanchen Li', 'Xu Wang', 'Jie Xiao', 'Anjie Yang', 'Lynn Ai', 'Eric Yang', 'TIANYU SHI']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
LLM routers send each request to the cheapest model that can handle it. In agentic applications such as coding agents, one user task triggers many LLM calls, so routing each call separately could save much more than routing a whole query. Existing router benchmarks (RouterBench, LLMRouterBench, RouterArena) only score one-shot prompts. They never show the router the intermediate prefix of an agent trajectory (history, tool outputs, shell logs, partial edits), and they never check whether a cheaper model at step i breaks the task later. TwinRouterBench provides step-level routing labels with an offline scorer, plus a live SWE-bench track that measures real task resolution and real API spend.

### Method
Static track: 970 router-visible prefixes from 520 successful strong-model trajectories (SWE-bench, BFCL, mtRAG, QMSum, PinchBench). Each prefix is labelled with the cheapest of four tiers (low, mid, mid_high, high; 11-model pool) found by a greedy sequential downgrade search. A step's downgrade is accepted if, with all earlier steps locked at their verified tiers and later steps at the strong tier, at least one of three pool models in that tier still lets the full trajectory pass without needing more LLM-call steps. The trained router ('UncommonRoute (trained)') encodes the latest user request with a frozen BAAI/bge-small-en-v1.5 embedding, concatenates routing metadata (message count, tool-call presence, tool-message count, request length, code/question indicators), and fits an L2-regularized multinomial logistic regression on a training split of the static labels (C chosen by 5-fold CV, plus a separate calibration split).

Dynamic track: 100 locked SWE-bench Verified instances (18 Astropy, 82 Django), disjoint from the static SWE split and not a random sample. They are run end to end with mini-swe-agent v2.2.8. At every LLM call the policy picks a concrete model from the locked pool. Scoring uses the official SWE-bench resolution predicate and realized OpenRouter API cost (input, cache_read, cache_write and output buckets). The leaderboard bill adds a flat $0.60 penalty per unresolved instance. Policies compared: unrouted Claude Opus 4.6, the rule-based UncommonRoute, an SR-KNN semantic router, and the trained UncommonRoute.

### Claim
On the locked 100-instance SWE-bench Verified list with mini-swe-agent, the logistic router trained on the static-track labels resolves 75/100 instances for $25.66 total realized API cost, versus 74/100 for $54.73 with unrouted Claude Opus 4.6 (53.1% lower cost). Its leaderboard bill is $40.66 vs. $70.33.

### Claim Source
Table 3, page 11

### Metric
Resolved instances out of 100 (official SWE-bench predicate, higher is better) and total realized API cost in USD (lower is better). Leaderboard bill = API cost + $0.60 per unresolved instance. Single run per policy, no error bars or seeds reported.

### Comparison
UncommonRoute (trained on static labels) vs. Opus 4.6 with no routing (also vs. SR-KNN router and rule-based UncommonRoute) on the same 100 instances and harness

### Falsification Criterion
Re-running both policies on the same 100 instances, the trained router either resolves clearly fewer instances than unrouted Opus 4.6 (e.g. 5+ fewer) or its realized API cost is not substantially lower (e.g. less than ~30% saving), so that its leaderboard bill is not clearly below Opus's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x394 at 0x1CBD1F224E0>

### Image Kind
table

### Caption
Table 3. Dynamic-track results on the locked 100-case leaderboard list (18 Astropy and 82 Django), not a random sample of SWE-bench Verified. API cost is the realized routed API spend; Penalty cost is $0.60× the number of unresolved instances, where γ=0.60 is the per-case price of a hypothetical perfect solver (§5.2); Leaderboard bill (sort key, lower is better) is API cost + Penalty cost. The penalty applies uniformly to every policy. The unrouted Opus 4.6 baseline is separated below the routing policies, mirroring the cost-envelope row in Table 2.

### Arxiv Url
https://arxiv.org/abs/2605.18859

### Openreview Url
https://openreview.net/forum?id=tku19umKQq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.18859

###  Split
train

---

## Paper 490
### Arxiv Id
2605.19063

### Title
Mapping Uncharted Symmetries: Machine Discovery in Combinatorics

### Authors
['Eugenio Cainelli', 'Lorenzo Luccioli', 'Alessandro Iraci', "Michele D'Adderio", 'Giovanni Paolini']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In q,t-combinatorics, one seeks pairs of simple statistics on a set of combinatorial objects whose joint distribution reproduces a given bivariate polynomial, here the q,t-Narayana polynomials N_{n,k}(q,t). Often one statistic is known and a partner is missing, and finding one is hard. The authors frame this as 'Simple Learning Under Rigid Proportions' (SLURP): find a simple function on a domain split into bags so that the outputs within each bag exactly match a prescribed distribution. They ask whether ML can propose such statistics, which mathematicians can then prove correct.

### Method
Skip-pairing benchmark: noncrossing partitions in NC(14,3) (2366 partitions) are grouped into 144 bags by (m, skip), where skip is a fixed statistic (Eq. 2) and m is the largest element in a non-singleton block. Within each bag, the number of partitions with stat = v must equal the corresponding coefficient of the incremental polynomial N_{m,3}(q,t) - N_{m-1,3}(q,t). The goal is a statistic satisfying all bag constraints exactly.

MapSeek-Functional: a Transformer encoder (8 layers, 4 heads, hidden size 128, FF size 256), with the partition's block-adjacency matrix used as an attention mask in alternating layers, outputs a score matrix S whose sum is the predicted statistic. Training alternates two steps. Projection: within each bag, sort partitions by model output and assign pseudo-labels matching the required multiplicities, greedily enforcing h-homogeneity (adding 1 to every element of each non-singleton block raises the statistic by h). Update: one epoch of BCE training toward the top-v entries of S (Adam, lr 1e-4, batch size 32). A held-out validation split goes through projection but not gradient updates. A run succeeds only if all constraints are met exactly within 1000 iterations. Table 1 sweeps the validation split for h = 2, with 50 runs per setting, and counts runs whose predictions match the mag statistic (Eq. 3) exactly on all 2366 partitions.

### Claim
On the refined N_{14,3} skip-pairing dataset with h = 2 homogeneity, MapSeek-Functional converges exactly to the mag statistic in at least one of 50 runs at every validation split (0-10%). The success rate falls from 49/50 at 0% validation to 18/50 at 5% and 2/50 at 10%, and the two successful runs at 10% disagree with mag on only 0.06% of partitions (median).

### Claim Source
Table 1, page 8

### Metric
Number of successful runs (exact constraint satisfaction) out of 50; number of runs that match mag exactly; median disagreement rates. These are counts over 50 random runs, with no error bars or CIs reported.

### Comparison
MapSeek-Functional (h = 2) across validation split sizes 0%, 1%, 2%, 5% and 10%; the target is the closed-form mag statistic. No external baseline is in this table.

### Falsification Criterion
With the described setup (50 runs, h = 2, 1000 iterations), either no run converges to a statistic that equals mag exactly on all 2366 partitions, or success counts do not decline sharply as the validation split grows (e.g. well over 2/50 at 10% or fewer than about 40/50 at 0%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x352 at 0x1CBD1F22600>

### Image Kind
table

### Caption
Table 1: Ablation on validation set size in MapSeek-Functional (refined N_{14,3} skip-pairing dataset, h = 2, with 50 runs per setting).

### Arxiv Url
https://arxiv.org/abs/2605.19063

### Openreview Url
https://openreview.net/forum?id=AA9eN8iG05

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19063

###  Split
train

---
