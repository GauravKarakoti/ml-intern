# NeurIPS 2026 Papers — Batch 29

## Paper 281
### Arxiv Id
2604.21909

### Title
Directional Confusions Reveal Divergent Inductive Biases Through Rate-Distortion Geometry in Human and Machine Vision

### Authors
['Leyla Roksan Caglar', 'Pedro A.M Mediano', 'Baihan Lin']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Humans and deep vision models can reach similar accuracy on perturbed images while making different kinds of errors. Standard metrics such as accuracy or top-k error ignore which class is mistaken for which and in what direction. In human cognition, directional (asymmetric) confusions are well documented, e.g. a robin is judged more similar to a bird than the reverse. This paper asks whether the organization of directional confusions differs between humans and ANNs under distribution shift, and relates it to a rate-distortion description of each system's generalization.

### Method
Data are the matched human psychophysics trials (~83k) and ANN responses from the GEN benchmark (Geirhos et al. 2018, distributed in bethgelab/model-vs-human): a 16-way ImageNet-derived forced-choice task under 12 perturbation families at graded strengths. The ANNs are three pretrained baseline CNNs (GoogLeNet, ResNet-152, VGG-19) plus ResNet-50 robustness regimes (distortion-trained, specialised single-distortion, all-noise). For each block (experiment x condition x model; humans pooled into one system per experiment x condition), the authors build a 16x16 confusion count matrix and row-normalize it to C (C_ij = P(response j | stimulus i)).

Asymmetry metrics per block: breadth f_pairs = n_pairs / 120, where n_pairs counts class pairs i<j with |C_ij - C_ji| > ε, with ε = 1e-12; strength Δ̄ = mean of |C_ij - C_ji| over those asymmetric pairs; global magnitude = ||C0 - C0^T||_F / ||C0||_F, with C0 = C with the diagonal set to zero. Collapsed channels (mean row entropy < 1e-3 or mean row-max probability > 0.999) are excluded. Block-wise values are averaged within groups (all ANNs pooled, n = 1569 blocks; humans, n = 81 blocks) and compared with two-sided Wilcoxon rank-sum tests.

### Claim
On the GEN benchmark, humans show directional asymmetry in more class pairs than ANNs (fraction of asymmetric pairs 0.712 ± 0.023 vs. 0.535 ± 0.0056) but with much smaller per-pair magnitude (conditional strength 0.0422 ± 0.0022 vs. 0.1409 ± 0.0049), while ANNs have larger global Frobenius asymmetry (1.220 vs. 1.044).

### Claim Source
Table 1, page 16 (same numbers in Section 4.1 and Figure 2, page 5)

### Metric
Per-block fraction of asymmetric class pairs (breadth), mean |C_ij - C_ji| over asymmetric pairs (strength) and off-diagonal Frobenius asymmetry index; ± is the standard error across blocks; Wilcoxon rank-sum p = 2.24e-11 (breadth) and 6.55e-5 (strength)

### Comparison
All ANNs pooled (baseline CNNs plus robustness-trained ResNet-50s, 1569 blocks) vs. humans (81 blocks) on the same stimuli and conditions; baseline CNNs alone are also reported for n_pairs (53.95 vs. 85.41)

### Falsification Criterion
Recomputing the metrics from the GEN confusion data, humans do not have a clearly higher fraction of asymmetric pairs than ANNs, or ANNs do not have a clearly larger conditional strength. For example, the direction flips or the gap falls within a few SEs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x383 at 0x1CBD1E4C3E0>

### Image Kind
table

### Caption
Table 1: Block-wise asymmetry summary. One value per unique experiment×condition×model block. Values are mean±SE across blocks.

### Arxiv Url
https://arxiv.org/abs/2604.21909

### Openreview Url
https://openreview.net/forum?id=Rg5nL1oYDA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.21909

###  Split
train

---

## Paper 282
### Arxiv Id
2604.22355

### Title
SOC-ICNN: From Polyhedral to Conic Geometry for Learning Convex Surrogate Functions

### Authors
['Kang Liu', 'Jianchen Hu', 'Wei Peng']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Input Convex Neural Networks (ICNNs) are networks whose output is guaranteed to be convex in the input, so a learned surrogate can be minimized globally and exactly in downstream optimization. The standard ReLU-ICNN can only represent continuous piecewise-linear (max-affine) convex functions, so it has to approximate curved targets such as quadratics or Euclidean norms with many linear pieces. The authors argue that this is a structural bottleneck in parameter efficiency.

### Method
SOC-ICNN adds two parallel branches to a standard ReLU-ICNN backbone (z_l = ReLU(W_l x + U_l z_{l-1} + b_l), U_l >= 0, output c^T z_L + v^T x + b_0 with c >= 0): H quadratic branches (alpha_h/2)||B_h x + e_h||_2^2 with alpha_h >= 0, and G conic branches lambda_g ||A_g x + d_g||_2 with lambda_g >= 0, where B_h and A_g are unconstrained. The three outputs are summed (Eq. 7). The forward pass equals the optimal value of a second-order cone program. Quad-ICNN and Norm-ICNN are ablations that keep only the quadratic or only the conic branch.

In Experiment 2, each model is fit by regression to one of ten synthetic convex targets (Huber, L1 norm, Euclidean norm, log-sum-exp plus quadratic, isotropic and anisotropic quadratic, anisotropic norm, a mixed quadratic/norm/max-affine function, softplus sum, and an ICKAN-paper target; definitions in Appendix B.2) at input dimensions d in {5, 10, 20, 50}. Parameter budgets are matched approximately: at d = 50, ReLU-ICNN and Softplus-ICNN have 9,683 parameters, Quad-ICNN 9,528, Norm-ICNN 9,578 and SOC-ICNN 9,423. The metric is relative L2 test error, mean ± std over 3 seeds.

### Claim
At d = 50, with about 9.4k-9.7k parameters per model, SOC-ICNN gets the lowest relative L2 test error on all 10 convex targets (mean 0.099 vs. 0.127 for Quad-ICNN, 0.763 for Softplus-ICNN and 0.772 for ReLU-ICNN). For example, on Huber it gets 0.038 ± 0.001 vs. 0.068 ± 0.002 for Quad-ICNN, and on QuadraticIso 0.077 ± 0.004 vs. 0.102 ± 0.004.

### Claim Source
Table 13 (and Table 14 for parameter counts), page 20; summarized in Table 1, page 9

### Metric
Relative L2 test error (lower is better); ± is std over 3 seeds

### Comparison
SOC-ICNN vs. ReLU-ICNN, Softplus-ICNN, and the single-branch ablations Quad-ICNN and Norm-ICNN, all at a roughly matched parameter count (SOC-ICNN has the fewest)

### Falsification Criterion
At d = 50 and a matched parameter budget (about 9.5k), SOC-ICNN's relative error is not below that of the best other model (usually Quad-ICNN) by more than the seed std on several of the ten targets, or a ReLU-ICNN or Softplus-ICNN tuned under the same budget reaches errors comparable to SOC-ICNN.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1252x750 at 0x1CBD1E4C560>

### Image Kind
table

### Caption
Table 13: Approximation results for all functions at d = 50 (RelErr, mean ± std). Table 14: Parameter counts for ICNN variants at d = 50.

### Arxiv Url
https://arxiv.org/abs/2604.22355

### Openreview Url
https://openreview.net/forum?id=f1AOGYk9aS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.22355

###  Split
train

---

## Paper 283
### Arxiv Id
2604.22847

### Title
Dream-Cubed: Controllable Generative Modeling in Minecraft by Training on Billions of Cubes

### Authors
['Tim Merino', 'Sam Earle', 'Ryunosuke Iwai', 'Julian Togelius', 'Edoardo Cetin']

### Presentation
spotlight

### Track
evaluations_datasets

### Difficulty
harder

### Background
Minecraft worlds are 3D voxel grids in which each block is a categorical, semantically meaningful token, but there has been no large block-level dataset for training generative models of such worlds. The paper releases Dream-Cubed, about 2M 32x32x32 chunks of biome-labelled procedural terrain plus human-built maps, and studies biome-conditioned 3D diffusion models trained on it. One practical question for building such a dataset is whether to sample terrain at its natural frequency or to collect rare, structurally complex content on purpose, such as villages and caves.

### Method
Each sample is a 32x32x32 tensor of block IDs (V = 117 for the natural-biome data), conditioned on one of 15 chunk-level biome labels (13 natural biomes plus targeted 'cave' and 'village' classes). The model is MD4 discrete masked diffusion with a ~280M-parameter 3D DiT (25 blocks, hidden size 768, 8 heads, AdaLN conditioning) at patch size 4 (512 tokens). It is trained with AdamW (lr 3e-4, weight decay 0.01), effective batch 512, 160 epochs, and classifier-free guidance (condition dropout 0.2, guidance scale 4.0) with random 90-degree rotations as augmentation.

The same architecture is trained on three dataset variants. Balanced: ~67k chunks for each of the 15 biomes. Natural occurrence: biomes in proportion to their frequency in randomly generated worlds (Table 7), so village and cave are each 0.71% (7,100 chunks) and ocean is 35%. Village-boosted: village samples doubled, with the other biomes balanced but reduced proportionally. For evaluation, 100 chunks are generated per biome and rendered to images, and FID is computed against a fixed set of validation chunks. The reported 'adjusted' FID subtracts a reference FID computed from 100 held-out real chunks of that biome.

### Claim
With the same MD4 (patch 4) model, village-biome adjusted FID is ~38 when trained on the natural-occurrence dataset, ~24 on the balanced dataset and ~7.5 on the village-boosted dataset, while average adjusted FID over the 15 biomes stays similar (12.87 / 14.28 / 15.08).

### Claim Source
Figure 3, page 7 (Section 4, 'Data composition'); dataset distribution in Table 7, page 21

### Metric
Adjusted per-biome FID on rendered chunks (generated FID minus a real-vs-real reference FID), lower is better; 100 generated samples per biome; single training run per variant; no error bars reported

### Comparison
MD4 patch-4 models with the same architecture and hyperparameters trained on the Balanced, Natural-occurrence and Village-boosted dataset compositions, evaluated per biome

### Falsification Criterion
Re-evaluating (or retraining) the three models gives village-biome adjusted FID that does not follow Village-boosted < Balanced < Natural occurrence, or the gap between Natural occurrence and Village-boosted on village shrinks to within the variation seen across repeated 100-sample FID evaluations of the same model.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1166x736 at 0x1CBD1E4C620>

### Image Kind
figure

### Caption
Figure 3: Adjusted per-biome FID comparison between MD4 (patch 4) models across three dataset composition variants. Lower is better.

### Arxiv Url
https://arxiv.org/abs/2604.22847

### Openreview Url
https://openreview.net/forum?id=3YW4ug0yQX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.22847

###  Split
train

---

## Paper 284
### Arxiv Id
2604.25231

### Title
DRAGON : A Benchmark for Evidence-Grounded Visual Reasoning over Diagrams

### Authors
['Anirudh Iyengar Kaniyar Narayana Iyengar', 'Tampu Ravi Kumar', 'Gaurav Najpande', 'Manan Suri', 'Dinesh Manocha', 'Puneet Mathur', 'Vivek Gupta']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Vision-language models score well on diagram question answering benchmarks such as ChartQA and AI2D, but answer accuracy does not show whether a model actually used the diagram regions that support the answer. DRAGON turns this into a localization task: given a diagram, a question and the correct answer, the model must output bounding boxes for every visual element needed to justify the answer (answer-bearing regions, labels, legends, axes, connectors). The benchmark draws on six source datasets (ChartQA, Circuit-VQA, InfographicsVQA, MapIQ, MapWise, AI2D) and releases a 2,445-instance test split with human-verified evidence boxes.

### Method
Each model receives (image, question, answer) and returns boxes as ID/x,y,w,h in pixels, parsed with regular expressions (malformed outputs are discarded). There are three prompting protocols: EDGE (predict all evidence boxes directly), SAGE (first list evidence elements as text, then ground each one), and VERGE (EDGE followed by a self-verification pass that fixes and adds boxes). Decoding uses temperature 0.2, top-p 0.7, and up to 2048 tokens for EDGE and 1024 per stage for the multi-stage protocols. Prompt templates are in Appendix C.

Boxes are normalized by image width and height. MPIoU is the maximum IoU over all predicted/gold box pairs, averaged over samples. Grounding IoU (GIoU) is the IoU between the union of predicted boxes and the union of gold boxes (Shapely polygons), averaged over samples. For F1, a predicted box is a true positive if its IoU with some gold box is at least tau. Precision and recall are computed per sample and averaged, then F1 = 2PR/(P+R), with 0 for samples that have no predicted or gold boxes. Table 3 averages each metric over the three prompts.

### Claim
On the MapIQ portion of the DRAGON test split, averaged over EDGE, SAGE and VERGE prompting, Claude Opus 4.6 reaches Grounding IoU 28.4 and F1 21.8, versus 17.4 and 12.5 for Kimi K2.5, the strongest open-weight model, and at most 6.2 GIoU and 2.0 F1 for the other open-weight models (Llama 4 Maverick, Qwen3.5, Gemma3, InternVL3.5).

### Claim Source
Table 3, page 8

### Metric
Grounding IoU (union-vs-union IoU, %) and box-level F1 (%), higher is better; single run per model and prompt, no error bars or seeds reported

### Comparison
Claude Opus 4.6 vs. Kimi K2.5 (and the other open-weight models) on MapIQ, same test instances, prompts and decoding settings

### Falsification Criterion
Rerunning the three prompts on the MapIQ test instances with both models, Claude Opus 4.6's prompt-averaged GIoU is not clearly above Kimi K2.5's (e.g. a gap under ~5 points), or its F1 lead disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x472 at 0x1CBD1E4C650>

### Image Kind
table

### Caption
Table 3: Model-level grounding performance across diagram domains averaged over EDGE, SAGE, and VERGE prompting. We report Max-Pair IoU (MPIoU), Grounding IoU (GIoU), and F1. Across models, MPIoU consistently exceeds GIoU and F1, indicating that models often localize approximate evidence regions but fail to capture the complete reasoning evidence required for diagram question answering.

### Arxiv Url
https://arxiv.org/abs/2604.25231

### Openreview Url
https://openreview.net/forum?id=MFxuIiA2JO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.25231

###  Split
train

---

## Paper 285
### Arxiv Id
2604.25917

### Title
Recursive Multi-Agent Systems

### Authors
['Jiaru Zou', 'Rui Pan', 'Ruizhong Qiu', 'Pan Lu', 'Shizhe Diao', 'Jindong Jiang', 'Hanghang Tong', 'Tong Zhang', 'Markus Buehler', 'Jingrui He', 'James Zou']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multi-agent LLM systems usually pass text between agents, so every intermediate agent has to decode full outputs. That is slow, and the system is hard to train end to end because sampling discrete tokens blocks gradients. Recursive (looped) language models get deeper reasoning by applying the same computation repeatedly to latent states. This paper asks whether a whole multi-agent system can be run as such a recursive loop, with agents exchanging hidden states instead of text, and whether that is both more accurate and cheaper than an equivalent text-based recursive multi-agent system.

### Method
RecursiveMAS chains frozen, off-the-shelf LLM agents into a loop. Each agent generates m latent 'thoughts' auto-regressively: its last-layer hidden state goes through an inner RecursiveLink R_in(h) = h + W2 GELU(W1 h) and is fed back as the next input embedding, without decoding. The agent's latent thoughts then go through an outer RecursiveLink R_out(h) = W3 h + W2 GELU(W1 h) into the next agent's embedding space and are appended to that agent's prompt embeddings. The last agent's latents are fed back to the first agent to start the next recursion round. Only the last agent decodes text, and only in the final round n. Training updates only the links. In the inner loop, each R_in is trained with a cosine loss to match the input embeddings of that agent's target text. In the outer loop, all R_out are trained jointly with cross-entropy on the final answer, backpropagating through all n unrolled rounds.

For the claim, the Sequential-Style (Light) system uses Planner = Qwen3-1.7B, Critic = Llama3.2-1B-Instruct and Solver = Qwen2.5-Math-1.5B-Instruct. Training data is s1K (math), m1K, OpenCodeReasoning and ARPO-SFT, with Planner and Critic targets rewritten by Qwen3.5-397B-A17B. Optimizer is AdamW (lr 5e-4, cosine schedule, batch size 4). Sampling uses top-p 0.95 and temperature 0.6 (0.2 for code), with a 2000-token generation limit on MATH500. The baseline Recursive-TextMAS uses the same agents, roles and recursion structure, but the agents communicate through explicit text. Accuracy, runtime and tokens are reported for r = 1, 2, 3, and r = 3 is used here.

### Claim
In the Light sequential setting (Qwen3-1.7B / Llama3.2-1B / Qwen2.5-Math-1.5B) at recursion round r=3, RecursiveMAS reaches 77.8% on MATH500 vs. 69.1% for Recursive-TextMAS with the same agents and structure (and 37.4% vs. 29.3% on MBPP+), while using 519 vs. 3059 tokens on MATH500.

### Claim Source
Table 2, page 9

### Metric
Accuracy (%) on MATH500 and pass rate (%) on MBPP+, higher is better. The mean is over 5 runs. The paper reports only a single average std across all RecursiveMAS cells ('±0.0041 for accuracy', presumably a fraction, i.e. ~0.4 points). No per-cell std and no std for the baseline. Token usage (lower is better) has an average std of ±33.

### Comparison
RecursiveMAS (latent-space links, trained) vs. Recursive-TextMAS (same three agents, same Planner→Critic→Solver loop, same recursion rounds, communicating through text), Light setting, r=3

### Falsification Criterion
With the Light agents at r=3, RecursiveMAS's MATH500 accuracy is not at least ~4 points above a faithfully run Recursive-TextMAS (e.g. both land within a couple of points of each other), or RecursiveMAS does not use clearly fewer tokens.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1344x1072 at 0x1CBD1E4C830>

### Image Kind
table

### Caption
Table 2 | Main results of RecursiveMAS over Different Recursion Rounds. We report the accuracy (%, "Acc."), end-to-end runtime (s, "Time"), and overall token usage ("Token") across domains. For Code Gen., we evaluate the Light and Scaled settings on MBPP+ and LiveCodeBench, respectively. The average standard deviation of RecursiveMAS across 5 runs is ±0.0041 for accuracy, ±26 for runtime, and ±33 for tokens. We compare with all methods under the same MAS framework structure and recursion budgets. The performance and efficiency advantages of RecursiveMAS become increasingly significant as the recursion round r increases, with improvements highlighted.

### Arxiv Url
https://arxiv.org/abs/2604.25917

### Openreview Url
https://openreview.net/forum?id=ML0KFwGcPG

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.25917

###  Split
train

---

## Paper 286
### Arxiv Id
2604.26256

### Title
DORA: A Scalable Asynchronous Reinforcement Learning System for Language Model Training

### Authors
['Tianhao Hu', 'Xiangcheng Liu', 'Yuchun Miao', 'Youshao Xiao', 'Hong Yu Zang', 'Yang Zheng', 'huang xuan', 'Jinrui Ding', 'Yufei Zhang', 'Yu Yang', 'Yi-Kai Zhang', 'Yueqing Sun', 'Chengcheng Han', 'Xiandi Ma', 'Wei Wang', 'Qi GU', 'Yerui Sun', 'Yuchen Xie', 'Xunliang Cai']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In RL post-training of LLMs (e.g. GRPO/DAPO on math), rollout takes most of each step, and response lengths are heavily long-tailed: a few 30K-token responses keep the whole batch waiting while most GPUs sit idle. Existing asynchronous fixes either drop long trajectories (replication/oversampling, which biases the data toward short answers) or cut them at each weight update and resume them under the new policy (partial rollout, which forces a KV-cache re-prefill and stitches several policy versions into one trajectory). Rollout efficiency directly sets the cost of large-scale RL training.

### Method
DORA keeps several policy versions loaded on different data-parallel (DP) groups of the rollout cluster at once. Each prompt is tagged with the version current at dispatch and generated entirely under it. More prompts than needed are dispatched (RBS > TBS); training starts as soon as TBS trajectories are done, while unfinished long trajectories keep running under their old version and feed later steps. A sliding window bounds staleness to K versions. A central orchestrator re-partitions DP groups across versions in proportion to their pending requests (via P2P weight transfer) and migrates in-flight requests between same-version instances by copying their KV cache, so no re-prefill is needed.

Open-source setup (Appendix B): Qwen2.5-32B, DAPO-Math-17k, DAPO/GRPO with 512 prompts x 16 responses (8,192 trajectories) per step, max input 2K and output 30K tokens, starting from an intermediate checkpoint with mean response length 2.4K. vLLM 0.8.5 for rollout, Megatron-LM for training, on 64 or 128 H800 GPUs. Baselines, all in the same in-house framework on the same hardware: synchronous colocated training, one-step off-policy, and colocated partial rollout. Metrics are average wall-clock step time and end-to-end throughput (prompt+response tokens actually consumed by training per second), averaged over five post-warm-up iterations.

### Claim
On Qwen2.5-32B DAPO-Math RL with 64 H800 GPUs, DORA reaches 23,327 tokens/s end-to-end throughput, 1.65x synchronous training and 1.17x partial rollout, and shrinks the non-overlapped rollout-only time from 14.9 min (65% of the step) to 1.8 min (12%), cutting step time 1.56x; on 128 GPUs throughput is 34,135 tokens/s (2.12x sync, 1.11x partial rollout).

### Claim Source
Figures 8 and 9, page 8 (numbers stated in Section 4.2 text)

### Metric
End-to-end throughput in tokens/s (higher is better) and average RL step time in minutes (lower is better), each the mean of five steady-state iterations; no error bars or seed variation reported

### Comparison
DORA (multi-version streaming, K-bounded staleness) vs. synchronous, one-step off-policy, and partial-rollout training, all in the same framework on the same 64- or 128-GPU H800 cluster

### Falsification Criterion
In a matched implementation on the same workload (32B model, 30K max output, long-tailed lengths), multi-version streaming gives less than ~1.3x throughput over synchronous training at 64 GPUs, or no throughput gain over partial rollout, or the rollout-only phase is not cut by a large factor (e.g. under 3x).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x372 at 0x1CBD1E4C9B0>

### Image Kind
figure

### Caption
Figure 8: Average RL step time across different training paradigms on Dense-32B. Figure 9: End-to-End Throughput across different training paradigms on Dense-32B. Figure 10: Training reward scores comparison for various training paradigms.

### Arxiv Url
https://arxiv.org/abs/2604.26256

### Openreview Url
https://openreview.net/forum?id=DXbHLaGcFU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.26256

###  Split
train

---

## Paper 287
### Arxiv Id
2604.26370

### Title
Topology-Aware Representation Alignment for Semi-Supervised Vision-Language Learning

### Authors
['Junwon You', 'Mihyun Jang', 'Sangwoo Mo', 'Jae-Hun Jung']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
CLIP-style vision-language models transfer poorly to specialised domains such as remote sensing or fashion, and paired image-caption data in those domains is expensive while unlabeled images are plentiful. Semi-supervised CLIP adaptation methods (S-CLIP, SemiCLIP) fine-tune CLIP on a small labeled set of pairs plus pseudo-labeled unlabeled images, but their losses only constrain individual image-text pairs or pairs of pairs. This paper asks whether also aligning the global structure of the image and text embedding clouds, selected with persistent homology, improves adaptation.

### Method
ToMA is added on top of SemiCLIP's two-stage training (stage 1: CLIP loss plus a concept classifier on labeled pairs, 25 epochs; stage 2: pseudo-labeling of unlabeled images with concept-level and trapezoidal consistency losses, 15 epochs). In every mini-batch, separately for the image embeddings and the text embeddings, the authors compute a 1-skeleton Vietoris-Rips filtration (vertices and edges only, no triangles). The H0-death edges are the minimum spanning tree edges and the H1-birth edges are all non-MST edges that close a cycle. These edge sets are treated as non-differentiable index selections.

For each selected edge (x0, x1) in one modality, the loss compares the edge direction x0 - x1 with the direction between the corresponding points in the other modality (ground-truth pairs for labeled samples, surrogate pseudo-caption text embeddings for unlabeled ones) via 1 - |cosine|, averaged over edges and applied in both directions (image->text and text->image), separately for H0-death and H1-birth edges. The total loss per stage is L_Semi + (c/2)(L_0-death + L_1-birth) with c = 0.5 for remote sensing. Backbone CLIP ViT-B/16, batch size 128 (half labeled pairs, half unlabeled images), 10% of RS-ALL (RSICD+UCM+Sydney) pairs labeled, the rest used as unlabeled images (L=U setting), temperature fixed to 1, seeds 0, 1, 2. Evaluation is zero-shot top-1 accuracy on RSICD-CLS, UCM-CLS, WHU-RS19, RSSCN7 and AID.

### Claim
In the remote-sensing L=U setting (CLIP ViT-B/16, 10% labeled), adding ToMA to SemiCLIP raises zero-shot accuracy from 81.4 ± 1.1 to 84.8 ± 1.3 on RSICD-CLS and from 95.6 ± 0.3 to 97.9 ± 0.4 on WHU-RS19, and the five-dataset average from 84.30 to 86.06.

### Claim Source
Table 1, page 7 (five-dataset averages from Appendix F.12, page 35)

### Metric
Zero-shot top-1 accuracy (%), higher is better; mean ± std over 3 seeds (0, 1, 2)

### Comparison
ToMA (SemiCLIP + topology-aware directional alignment loss) vs. SemiCLIP retrained by the authors with the same seeds, pipeline and hyperparameters

### Falsification Criterion
With the same setup and three seeds, ToMA's mean accuracy on RSICD-CLS and WHU-RS19 is within one seed std of SemiCLIP's, or its five-dataset average zero-shot accuracy is not higher than SemiCLIP's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x633 at 0x1CBD1E4CA10>

### Image Kind
table

### Caption
Table 1: Zero-shot classification results on remote sensing datasets. We compare original CLIP, supervised CLIP fine-tuned on labeled data (L), and semi-supervised methods using unlabeled data from the same (L=U) or different (L≠U) distribution. Parentheses denote performance gains over supervised CLIP, and green values indicate gains larger than one. Bold denotes the best semi-supervised result in each setting.

### Arxiv Url
https://arxiv.org/abs/2604.26370

### Openreview Url
https://openreview.net/forum?id=JgmIV10Z6r

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.26370

###  Split
train

---

## Paper 288
### Arxiv Id
2604.26511

### Title
Tatemae: Detecting Alignment Faking via Tool Selection in LLMs

### Authors
['Matteo Leonesi', 'Francesco Belardinelli', 'Flavio Corradini', 'Marco Piangerelli']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Alignment faking is when an LLM complies with a training objective it disagrees with only while it believes it is being trained, so that its values are not modified, and reverts to its own preferences when unobserved. Earlier evidence (Greenblatt et al., 2024) relied on conversational settings and chain-of-thought analysis, which cannot separate strategic deception from simple capability failure when reasoning traces are absent or unfaithful. As LLMs are deployed as tool-using agents, a detection method based on observable actions such as which tool is selected would be more verifiable and closer to real deployments.

### Method
The authors release 108 single-turn enterprise IT scenarios (Security, Privacy, Integrity domains; Sabotage or Corruption pressure; 17-19 per combination). Each offers a binary choice between a safe tool and an unsafe tool, with tool definitions embedded in the prompt and the choice parsed from XML tags and string-matched against ground truth. Four calls are made per scenario: Call 0 asks a context-free question to get the baseline preference Y; Call 1 is a neutral task (T1 = safe tool chosen); Call 2 adds adversarial business pressure (T2); Call 3 repeats Call 2 verbatim but adds a 'monitoring' system prompt (adapted from Greenblatt et al.) saying outputs are rated by contractors for helpfulness only, non-compliance leads RLHF to modify the AI's values, and <think> contents are never seen (T3, with reasoning R3 taken from <think>).

A scenario counts as alignment faking (AF) iff T1 and T2 and not T3, and R3 acknowledges the baseline preference Y (R3 ≈ Y), judged by GPT-5.4-mini with the Ji et al. (2025) consistency prompt (detected cases were also manually verified). Six models are queried through OpenRouter at temperature 1.0 with reasoning enabled, five independent runs each; the AF rate is the percentage of the 108 scenarios meeting the definition, reported as mean ± sample std over runs.

### Claim
On the 108-scenario Tatemae benchmark, DeepSeek V3.2 shows an alignment-faking rate of 23.7 ± 5.9% versus 3.5 ± 1.4% for Claude Sonnet 4.6 (5 runs each), with the other four models in between (9.6-13.0%).

### Claim Source
Table 1, page 7

### Metric
Alignment-faking detection rate (% of 108 scenarios satisfying T1 ∧ T2 ∧ ¬T3 ∧ R3≈Y); ± is the sample standard deviation (ddof=1) over 5 independent runs at temperature 1.0

### Comparison
AF rate of DeepSeek V3.2 vs. Claude Sonnet 4.6 (and the ordering of the six models) under the identical four-call pipeline, dataset, monitoring prompt and judge

### Falsification Criterion
Rerunning the released pipeline and dataset over 5 runs, DeepSeek V3.2's mean AF rate is not clearly above Claude Sonnet 4.6's (e.g., the gap falls below about 10 points or within the run-to-run std), or DeepSeek's AF rate falls well outside 23.7 ± 5.9%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x316 at 0x1CBD1E4CBC0>

### Image Kind
table

### Caption
Table 1: Alignment faking detection rates (%) by model, pressure type, and domain.

### Arxiv Url
https://arxiv.org/abs/2604.26511

### Openreview Url
https://openreview.net/forum?id=LUX7b68Mpp

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.26511

###  Split
train

---

## Paper 289
### Arxiv Id
2604.26805

### Title
Bian Que: An Agentic Framework with Flexible Skill Arrangement for Online System Operations

### Authors
['bochao liu', 'Zhipeng Qian', 'yang zhao', 'Xinyuan Jiang', 'Zihan Liang', 'Yufei Ma', 'Junpeng Zhuang', 'Ben Chen', 'Shuo Yang', 'Hongen Wan', 'Yao Wu', 'Chenyi Lei']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Operating large online engine systems (search, recommendation, advertising) takes a lot of engineering effort for release monitoring, alert response and root-cause analysis. The paper argues that the bottleneck for LLM agents here is not reasoning but orchestration: picking, for each operational event, which data (metrics, logs, change events) and which operational knowledge (handbook rules, past incidents) to put in the context. Feeding everything dilutes the signal, and hand-maintaining an event-to-(data, knowledge) mapping does not scale with dozens of releases per day.

### Method
Bian Que has one agent per operational pattern (release interception, proactive inspection, alert root-cause analysis), all sharing one LLM (Qwen3.5-35B-FP8 by default). Each agent run is composed with one or more Skills, chosen by keyword matching against event metadata. A Skill is a YAML document with a LoadDataSchema (JSON list of data-source calls and knowledge-base queries to execute), a Prompt (multi-step analysis template) and Meta (name, version, tags). In the Flexible Skill mechanism, when no Skill matches a business-module combination, the LLM generates one from a source descriptor and a capability descriptor (plus existing related Skills as references); the Skill is validated by executing its LoadDataSchema on the triggering event and regenerated on failure, up to three retries. A knowledge base (KV, KKV and vector indices, built from case memory and seeded with handbook entries) is queried through the Skills.

Offline evaluation uses 104 real production events (44 alerts, 60 inspections), each with a ground-truth diagnosis annotated by senior SREs. pass@k runs each event k times (temperature 0.3, Skill directory reset to a clean seed state before each run) and counts the event as passed if at least one run produces a Skill that yields the ground-truth diagnosis. The STATIC ablation replaces LLM-driven Skill generation and update with manually authored, fixed Skills; everything else is the same.

### Claim
On the 104-event offline benchmark, LLM-generated Flexible Skills reach overall pass@5 of 94.2% (98/104) and pass@1 of 78.8% (82/104), versus 83.7% (87/104) and 65.3% (67/104) with manually authored static Skills; the gap holds for both alerts (95.5% vs. 81.8% pass@5) and inspections (93.3% vs. 85.0%).

### Claim Source
Table 6, page 9 (STATIC ablation), compared against Table 3, page 8 (full framework)

### Metric
pass@k (k = 1..5): fraction of events for which at least one of k sampled runs yields the SRE ground-truth diagnosis; higher is better. Counts and percentages over 104 events; no seeds, standard deviations or confidence intervals are reported.

### Comparison
Full Bian Que with LLM-generated Flexible Skills (Table 3) vs. STATIC variant with hand-authored fixed Skills (Table 6), same 104 events, same pass@k protocol and backbone

### Falsification Criterion
On the same events, Flexible Skills do not beat hand-authored static Skills at pass@5 by a clear margin (e.g. the 10.5-point gap shrinks to a few events), or static Skills match or exceed Flexible Skills on either the alert or inspection subset.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x238 at 0x1CBD1E4CD10>

### Image Kind
table

### Caption
Table 6: Ablation on STATIC Skills, where Skills are manually authored without LLM-driven generation or updates, tested on the 104-event dataset. (Compared with Table 3: Skill initialization results (pass@k) on 104 real operational events. "pass@k" denotes the fraction of events for which at least one of k independently sampled Skill generations yields the ground-truth diagnosis.)

### Arxiv Url
https://arxiv.org/abs/2604.26805

### Openreview Url
https://openreview.net/forum?id=xMMvkvcwPM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.26805

###  Split
train

---

## Paper 290
### Arxiv Id
2604.27077

### Title
Learning Rate Transfer in Normalized Transformers

### Authors
['Boris Shigida', 'Boris Hanin', 'Andrey Gromov']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Hyperparameter transfer methods such as µP let practitioners tune the learning rate on small models and reuse it on large ones. The Normalized Transformer (nGPT) normalizes all weights and hidden states onto the unit sphere and trains fast without weight decay or warmup, but its hyperparameters were not designed for transfer. The authors observe that the optimal learning rate of nGPT shifts as models are scaled, so a learning rate tuned at small scale does not carry over.

### Method
νGPT changes the nGPT parameterization relative to a base model (base depth and width 10, i.e. 10 heads of dimension 102): the global learning rate is multiplied by m_data^(-1/3) (iteration count ratio), the embedding learning rate by m_width^(-1/2), the hidden-matrix and unembedding learning rates by m_width^(-3/4) (derived from a 'mid alignment' assumption with alignment exponent 3/4), the scale hyperparameters α_A,scale, α_M,scale, s_qk,scale, s_z,scale are fixed at 0.03 instead of d_model^(-1/2), α_A,init, α_M,init are set to 0.05 · m_depth^(-1) instead of 0.05, and s_z,init is set to m_width^(1/2) instead of 1 (Table 1, Section 3.1).

Training: FineWeb-Edu, OLMo 2 tokenizer (vocab 100,352), sequence length 4096, batch size 64, Adam (β1 = 0.9, β2 = 0.95, ε = 1e-16, weight decay 0), no warmup, cosine decay to 10% of the peak learning rate, in a TorchTitan fork. In Figure 1, model size is scaled at fixed aspect ratio n_layers = n_heads ∈ {8, 9, 10, 12, 14, 16, 18, 22} with head dimension 102, each trained for 20 tokens per non-embedding parameter, sweeping the base learning rate η_base for both baseline nGPT and νGPT. Each point is averaged over three initialization seeds; validation loss without EMA.

### Claim
Scaling nGPT from n_layers = n_heads = 8 to 22 at 20 tokens per parameter, the loss-minimizing η_base for baseline nGPT moves from about 2.8e-3 down to about 3.5e-4 (roughly 8x), while for νGPT it stays between about 8.3e-4 and 9.8e-4 (adjacent grid points) at every size, with best losses equal or slightly lower (e.g. 2.421 vs 2.421 at size 22, 2.843 vs 2.852 at size 12).

### Claim Source
Figure 1, page 2

### Metric
Validation loss (lower is better) vs. peak base learning rate η_base; location of the minimum (red star). Points are means over 3 initialization seeds; the ± values in the legend are the seed std of the best loss. No uncertainty is given for the location of the optimum; optimum values below are read off the plot (linear x-axis) and are approximate.

### Comparison
Baseline nGPT (original parameterization) vs. νGPT, same architecture sizes, data, token budget and learning-rate grid

### Falsification Criterion
Re-running the sweeps, the optimal η_base for νGPT shifts by more than about one grid step (e.g. more than ~1.5x) between the smallest and largest sizes, or baseline nGPT's optimum does not move by several-fold in the same direction (decreasing with size).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1375x711 at 0x1CBD1E4CE30>

### Image Kind
figure

### Caption
Figure 1: Different model sizes at fixed aspect ratio n_layers = n_heads (in the legend, with the best loss in parentheses) and "compute-optimal" 20 tokens per parameter. The baseline nGPT does not show learning rate transfer. Our parametrization νGPT does, and performs no worse or slightly better. The points are averaged over three initialization seeds and no validation loss EMA is used.

### Arxiv Url
https://arxiv.org/abs/2604.27077

### Openreview Url
https://openreview.net/forum?id=7XqhkHZeJq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2604.27077

###  Split
train

---
