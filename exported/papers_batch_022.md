# NeurIPS 2026 Papers — Batch 22

## Paper 211
### Arxiv Id
2603.09229

### Title
Flash-KMeans: Fast and Memory-Efficient Exact K-Means

### Authors
['Shuo Yang', 'Haocheng Xi', 'Yilong Zhao', 'Muyang Li', 'Xiaoze Fan', 'Jintao Zhang', 'Han Cai', 'Yujun Lin', 'Xiuyu Li', 'Kurt Keutzer', 'Song Han', 'Chenfeng Xu', 'Ion Stoica']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
k-means is increasingly called inside training and inference pipelines (sparse attention routing, KV-cache compression, token permutation in video diffusion transformers), so per-call GPU latency matters. Standard GPU implementations of Lloyd's algorithm compute the full N x K distance matrix, write it to HBM and read it back for the argmin, and then update centroids with per-token atomic adds. The paper argues these memory and contention costs, not FLOPs, dominate runtime on modern GPUs.

### Method
Flash-kmeans keeps exact Lloyd k-means but rewrites both stages. FlashAssign fuses distance computation with an online argmin: each point tile keeps a running (min distance, index) pair in registers while centroid tiles are streamed from HBM with double-buffered asynchronous prefetch, so the N x K distance matrix is never materialized (IO drops from O(NK) to O(Nd + Kd)). Distances use the expansion ||x||^2 + ||c||^2 - 2 x^T c. Sort-inverse update argsorts the assignment vector and reduces contiguous cluster segments on chip, issuing atomics only at segment boundaries.

The claim comes from the kernel-level benchmark (Figure 4, left): latency of the assignment stage alone, FlashAssign vs. the standard assignment of Algorithm 1 (Kernel 1 writes the full distance matrix D to HBM, Kernel 2 reads it back and takes the row-wise argmin), on an NVIDIA H200 with CUDA 12.8, feature dimension D = 128, for six (B, N, K) shapes.

### Claim
On an NVIDIA H200 with d = 128, FlashAssign computes exact k-means assignments 17.5-21.2x faster than the standard materialize-distance-matrix-then-argmin implementation across six shapes, e.g. 122.5 ms -> 5.8 ms (21.2x) at B = 1, N = 1M, K = 8192.

### Claim Source
Figure 4 (left), page 10; numbers also in Section 5.2 text, page 8

### Metric
Assignment-stage kernel latency in ms (lower is better) and the speedup ratio printed on the bars; single values with no error bars or stated number of repetitions

### Comparison
FlashAssign (fused distance + online argmin) vs. standard assignment (distance kernel writing the N x K matrix to HBM, then a separate argmin kernel), same GPU and shapes

### Falsification Criterion
On an H200 (or a comparable Hopper GPU), with a reasonable standard baseline (e.g. a PyTorch/cuBLAS matmul-based distance plus torch.argmin), FlashAssign's speedup at B = 1, N = 1M, K = 8192, d = 128 is well below ~10x, or its assignments differ from the exact argmin.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1366x591 at 0x1CBD1DD7DD0>

### Image Kind
figure

### Caption
Figure 4 Kernel-level latency breakdown. Latency comparison of our custom kernels versus standard implementations across diverse extreme workloads (D = 128). Left: FlashAssign completely removes HBM distance materialization, scaling up to a 21.2x speedup. Right: Sort-Inverse Update replaces per-token scatter atomic adds with sorted localized merges, eliminating atomic contention and achieving up to a 6.3x speedup.

### Arxiv Url
https://arxiv.org/abs/2603.09229

### Openreview Url
https://openreview.net/forum?id=WVswOFOoe5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.09229

###  Split
train

---

## Paper 212
### Arxiv Id
2603.09715

### Title
Does the Question Really Matter? Training-Free Data Selection for Vision-Language SFT

### Authors
['Peng Sun', 'Yi Yang', 'Huawen Shen', 'Yi Ban', 'Tianfan Fu', 'Yanbo Wang', 'Yuqiang Li']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Visual instruction tuning (VIT) datasets for vision-language models contain many samples that can be answered from language patterns or common sense without looking at the image, plus noisy or misaligned question-answer pairs. Such samples give weak cross-modal supervision. Data selection methods try to pick a small, high-value subset, but most existing ones (COINCIDE, XMAS, EL2N, D2 Pruning) need a trained proxy model or clustering pipeline and score difficulty or diversity rather than whether the question is actually needed. This paper asks whether a frozen VLM's yes/no judgement of answer validity, with and without the question, can select better SFT data with no training.

### Method
Conditional Verdict Shift (CVS) uses a frozen Qwen2.5-VL-7B-Instruct evaluator (run with vLLM) and prompts it to answer Yes/No on whether an answer is valid. For each sample (image I, question Q, answer A) it computes CVS_YES = log P(YES | I, Q, A) / P(YES | I, A) and CVS_NO = log P(NO | I, Q, A) / P(NO | I, A), taking the raw output token probabilities without renormalising over {YES, NO}. The prompt templates are in Appendix C, Figure 5. Samples are kept only if CVS_YES > 0 and CVS_NO < 0 (59.29% of Vision-Flan survives). From this filtered pool, the samples with the LOWEST positive CVS_YES (the 'Low' strategy, i.e. hard positives near the decision boundary) are selected until the budget (5/10/15% of the full dataset) is reached.

The selected subset is used to fine-tune pre-trained LLaVA-1.5-7B with the official LLaVA-1.5 LoRA hyperparameters. The data pool is the full Vision-Flan (186K samples, 187 tasks). The model is evaluated on 12 benchmarks (GQA, VizWiz, TextVQA, ScienceQA-IMG, MME, MMBench-CN/EN, AI2D, ChartQA, DocVQA, InfoVQA, MMStar, OCRBench), and the score is Average Relative Performance (ARP), the mean of per-benchmark subset score / full-data score x 100. Baselines (Random, XMAS, COINCIDE, D2 Pruning, EL2N, SemDeDup, CLIP-Score, SCALSELECT, PRISM) select subsets of the same size and use the same fine-tuning recipe.

### Claim
On Vision-Flan with LLaVA-1.5-7B LoRA fine-tuning, CVS-selected subsets reach ARP 103.45 at a 10% budget and 104.85 at 15%, beating random selection (95.30 / 93.82), the best of 9 selection baselines (D2 Pruning 100.49 at 10%, SemDeDup 100.35 at 15%) and full-data training (100).

### Claim Source
Table 7(b) and 7(c), page 20 (same numbers plotted in Figure 2a, page 6)

### Metric
Average Relative Performance (ARP) over 12 benchmarks, relative to full-data fine-tuning = 100; higher is better. Single run per cell; the paper reports no seeds, standard deviations or confidence intervals.

### Comparison
CVS (Low strategy, Qwen2.5-VL-7B evaluator) vs. Random, XMAS, COINCIDE, D2 Pruning, EL2N, SemDeDup, CLIP-Score, SCALSELECT, PRISM and full-data training, all with the same target model and fine-tuning recipe at 10% and 15% budgets

### Falsification Criterion
With the same pipeline at 10% or 15% of Vision-Flan, the CVS subset gives ARP no higher than the random subset or the strongest baseline (D2 Pruning / SemDeDup), or no higher than full-data training (ARP <= 100). If several random seeds are run, a CVS-vs-random gap that falls within the seed-to-seed spread also refutes it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x1019 at 0x1CBD1DD7F50>

### Image Kind
table

### Caption
Table 7: Main experimental results on Vision-Flan. We compare different data selection methods on Vision-Flan using 5%, 10%, and 15% data subsets. The best result among subset-selection methods in each column is highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2603.09715

### Openreview Url
https://openreview.net/forum?id=kcBOe422p2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.09715

###  Split
train

---

## Paper 213
### Arxiv Id
2603.10055

### Title
Training Language Models via Neural Cellular Automata

### Authors
['Dan Lee', 'Seungwook Han', 'Akarsh Kumar', 'Pulkit Agrawal']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM pre-training on natural language faces a limited supply of high-quality text, inherited human biases, and a mixing of world knowledge with reasoning. Prior work has tried a short 'pre-pre-training' phase on synthetic data (random strings from RNNs, formal languages like Dyck, simple algorithmic tasks) before ordinary language pre-training, but these have generally not beaten language data at a matched token budget. This paper asks whether trajectories of randomly sampled neural cellular automata (NCA), which are cheap to generate, have controllable complexity, and show Zipf-like token statistics, can serve as a useful non-linguistic pre-pre-training signal.

### Method
NCA data: 2D discrete cellular automata on a 12x12 periodic grid with n = 10 states. Each trajectory uses a freshly sampled random transition network (a 3x3 convolution with 4 channels, then a cell-wise MLP with hidden size 16 and ReLU, producing 10 logits per cell, sampled with softmax at temperature 1e-3) and a uniform random initial grid. Only rules whose serialized rollouts have gzip compression ratio > 50% are kept. Grids are tokenized as non-overlapping 2x2 patches (10^4 patch tokens), each timestep is wrapped in <grid> ... </grid>, and timesteps are concatenated into sequences of up to 1024 tokens.

Pipeline: a Llama-style transformer is first trained with next-token prediction on 164M NCA tokens (batch 16, LR 1e-4, cosine with 10% warmup, no weight decay). All weights except the embedding layers are then transferred (embeddings are re-initialized for the text vocabulary) and the model is pre-trained for one epoch on OpenWebText (9B tokens; batch 512, seq 1024, LR 5e-4, weight decay 1e-4, cosine with 10% warmup), with all parameters updated. Baselines use the identical pre-training stage and differ only in stage 1: no pre-pre-training (scratch), pre-pre-training on C4 natural-language text with a matched token budget, or pre-pre-training on k-Dyck (k = 128). Learning rate and weight decay (and batch size, per Appendix B) are grid-searched per method. The metric is final validation perplexity on held-out OpenWebText, at 400M, 600M and 1.6B parameters.

### Claim
With a 400M-parameter model pre-trained on OpenWebText, pre-pre-training on 164M NCA tokens gives a final validation perplexity of about 16.4, versus about 18.0 for both no pre-pre-training and matched-budget C4 pre-pre-training (roughly 8.5% lower), and about 17.3 for Dyck pre-pre-training; NCA also has the lowest perplexity at 600M (~15.7 vs ~17.0 scratch) and 1.6B (~13.8 vs ~14.65 scratch).

### Claim Source
Figure 3, page 6

### Metric
Final validation perplexity on held-out OpenWebText (lower is better). Error bars are over multiple training seeds (Appendix B: 4 seeds for NCA, scratch and C4; at least 2 for other runs); the paper does not say whether the bars are std or SE. Values are read off the bar chart.

### Comparison
NCA pre-pre-training vs. no pre-pre-training (scratch), C4 pre-pre-training at matched token budget, and Dyck pre-pre-training, all with identical downstream OpenWebText pre-training, at 400M / 600M / 1.6B parameters

### Falsification Criterion
At 400M parameters, NCA-pre-pre-trained models do not reach lower final OpenWebText validation perplexity than both the scratch and the matched-budget C4 pre-pre-trained models by clearly more than the seed-to-seed spread (e.g. the gap is under ~0.3 perplexity or under ~2%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=700x616 at 0x1CBD1E0C0B0>

### Image Kind
figure

### Caption
Figure 3. NCA pre-pre-training improves language model training performance across model sizes (Section 5.1). We report the final validation perplexity after pre-training on OpenWebText across (400M, 600M, and 1.6B parameter models). At 164M tokens, C4 pre-pre-training likely acquires shallow syntactic patterns that interfere with downstream learning rather than transferable structure. We investigate this further in Figure 4.

### Arxiv Url
https://arxiv.org/abs/2603.10055

### Openreview Url
https://openreview.net/forum?id=3ryTlHkGEr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.10055

###  Split
train

---

## Paper 214
### Arxiv Id
2603.11679

### Title
LLMs can construct powerful representations and streamline sample-efficient supervised learning

### Authors
['Ilker Demirel', 'Lawrence Shi', 'Zeshan Hussain', 'David Sontag']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Supervised learning on heterogeneous records such as electronic health records (EHR) is often limited by how the inputs are represented. One recent approach serializes each patient's longitudinal record into long Markdown text and trains a linear head on text embeddings of it. These naive serializations are long (about 6k tokens on average) and noisy, and the predictive signal is scattered across visits. With very few labels, neither these serializations nor count features nor a domain foundation model gives strong downstream classifiers. The paper asks whether an LLM can first rewrite the serialized input into a better task-specific representation, so that pretrained knowledge acts as a prior and makes learning sample-efficient.

### Method
Each patient record is first turned into the naive text serialization of Hegselmann et al. (NaiveText, clipped at 8,192 tokens). For Local-Rubric, GPT5-Mini is prompted separately for each patient with the task query and the NaiveText record. It writes a task-conditioned summary with fixed sections: patient snapshot, main risk factors, protective factors, what's unknown and can swing the risk, and weighing and aggregating the evidence. The summary includes the LLM's interpretation of the evidence. The paper also proposes global rubrics (one rubric per task, synthesized by an LLM from 40 k-means medoid patients and then applied to every input), but those are not the chosen claim.

For every textual method, including NaiveText, the text is wrapped in a unified task-conditioned prompt template and embedded with frozen Qwen3-Embedding-8B. An L2-regularized, class-balanced logistic regression is then fit, with C tuned on the validation split by negative log-likelihood over np.logspace(-6,-1,13). Baselines are Count-GBM (LightGBM on time-windowed code counts), CLMBR-T (logistic regression on embeddings from a clinical foundation model pretrained on 2.57M patients), NaiveText with the same embedding and classifier stack, and zero-shot chain-of-thought with Qwen3-8B and GPT5-Mini (10 samples, P = fraction of Yes answers). The setting is n=10: label-balanced training sets with 10 examples per class for each of the 15 EHRSHOT binary tasks. All methods share the same subsampled splits (Appendix B, Table 1), and AUROC is macro-averaged over the tasks.

### Claim
With n=10 training examples per class, Local-Rubric (GPT5-Mini summaries + Qwen3-Embedding-8B + logistic regression) achieves 0.701 (95% CI 0.687–0.715) AUROC averaged over 15 EHRSHOT tasks. The best baseline, zero-shot GPT5-Mini chain-of-thought, reaches 0.644 (0.635–0.653). The trained baselines are NaiveText 0.609, CLMBR-T 0.597 and Count-GBM 0.594.

### Claim Source
Table 2(a), Appendix E.1, page 18 (also Figure 5, page 7)

### Metric
AUROC (higher is better), macro-averaged over 15 binary tasks; subscripts are 95% CIs bootstrapped over the test set. The paper reports no seeds and no repeated draws of the n=10 training subsample.

### Comparison
Local-Rubric vs. NaiveText (same embedding model and classifier, raw serialization), CLMBR-T, Count-GBM (all at n=10), and zero-shot CoT with GPT5-Mini and Qwen3-8B (n=0)

### Falsification Criterion
At n=10, Local-Rubric's overall AUROC does not exceed that of the strongest baseline (zero-shot GPT5-Mini, about 0.644) by clearly more than the bootstrap CI widths. Alternatively, its margin over NaiveText under the same embedding and classifier stack falls to within about 0.02 AUROC, or disappears when averaged over several random draws of the 10+10 training examples.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x850 at 0x1CBD1E0C110>

### Image Kind
table

### Caption
Table 2: AUROC and AUPRC across all methods for n = 10 and n = All. Green: best in entire column. Blue: best within a method across backbones. Oper.: Operational Outcomes, New Dx: Assignment of New Diagnosis, Labs: Anticipating Lab Results, CXR: Chest X-ray Findings

### Arxiv Url
https://arxiv.org/abs/2603.11679

### Openreview Url
https://openreview.net/forum?id=OQzUaEnhcP

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.11679

###  Split
train

---

## Paper 215
### Arxiv Id
2603.11749

### Title
Truth as a Compression Artifact in Language Model Training

### Authors
['Konstantin Krestnikov']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Training corpora contain contradictory answers to the same question, yet language models often prefer the correct one. It is unclear whether the training objective itself favours correct answers over incorrect ones at equal frequency, or whether this depends on the structure of the errors. Prior work measures preference with pairwise accuracy (correct vs. one sampled error), but if errors come in many forms a model that just matches training frequencies wins that comparison without preferring anything. The paper trains small transformers from scratch on synthetic math corpora with controlled contradictions and measures preference with a statistic whose frequency-matching null is exactly 0.5.

### Method
A generator writes 5,000 unique math problems (multi-step arithmetic, factoring, equation solving, differentiation) as step-by-step derivations, verified with SymPy. In the 'denoising' corpus each problem appears exactly twice: once correct and once corrupted. In the equal random condition the corruption is one random error drawn from the generator's error family (a plausible but wrong computation in one step); in the equal coherent condition it is one systematic false rule applied consistently to every problem of a type (e.g. a(b+c) = ab + c). Character-level tokenizer (~57 symbols). GPT-2-like decoder-only transformers (pre-norm, GELU) at 3.5M, 12M, 26M and 86M (12 layers, d_model 768, 12 heads) are trained from scratch with AdamW (wd 0.01), lr 3e-4, cosine with warmup, sequence length 256, batch 32, 5000 steps; 4 seeds per cell.

Evaluation is on training problems. For each problem, every completion the error generator can produce is enumerated (mean 12.0 false strings per problem, range 4-35, for random errors; 1 for coherent). Each completion is scored by its summed (not length-normalized) log-probability given the shared prompt, and the aggregate share is P(correct) / (P(correct) + sum_i P(false_i)). Because each problem occurs once correct and once false and all other strings occur zero times, a frequency-matching model scores exactly 0.500. Pair accuracy (correct vs. the single realized error under mean NLL) is reported alongside on the same checkpoints.

### Claim
At 86M parameters on the denoising corpus, the correct completion holds 59.0% ± 0.8% of the aggregate probability mass against the full random-error family (null 50%), versus 48.8% ± 0.4% against a coherent false rule (49.3% ± 0.4% length-matched); at 3.5M-26M the random-error share is at or below the null (18.6%, 31.6%, 44.1%).

### Claim Source
Table 1, page 4

### Metric
Aggregate share (%) of probability mass on the correct completion over the enumerated false support, higher means stronger preference for correct; null is 50. ± is population SD across 4 seeds.

### Comparison
Random-error-trained vs. coherent-error-trained 86M models (same architecture, training budget, problem types, 1:1 frequency), each measured against the 50% frequency-matching null; secondarily, aggregate share vs. pairwise measures on the same checkpoints (77.6% realized share, 87.4% pair accuracy).

### Falsification Criterion
At 86M the random-error aggregate share is not above 50% by more than the seed SD (e.g. all seeds' shares within ~1 point of 50 or below it), or it is not clearly above the coherent-condition share; or the coherent share is clearly above 50 (preference also against a coherent rule).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x416 at 0x1CBD1E0C200>

### Image Kind
table

### Caption
Table 1: Denoising corpus, measured on training problems where the null is exact (4 seeds, mean ± SD, %). The columns differ only in how much of the false side is summed: the generator's full support (a mean of 12.0 false modes per problem, range 4-35; n=2569), the single error the corpus contains (n=2620), or, for pair accuracy, that same single error under mean NLL. The coherent condition has one false mode, so full and realized coincide (n=2437).

### Arxiv Url
https://arxiv.org/abs/2603.11749

### Openreview Url
https://openreview.net/forum?id=bmm89qsE0w

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.11749

###  Split
train

---

## Paper 216
### Arxiv Id
2603.12645

### Title
LightMoE: Reducing Mixture-of-Experts Redundancy through Expert Replacing

### Authors
['Jiawei Hao', 'Zhiwei Hao', 'Jianyuan Guo', 'Li Shen', 'Yong Luo', 'Han Hu', 'Dan Zeng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Mixture-of-Experts LLMs such as OLMoE activate only a few experts per token, but every expert has to stay in memory, so deployment is limited by memory. Existing ways to compress experts either prune them, which permanently removes their knowledge, or merge them, which reduces expert diversity and sometimes needs expensive retraining. This paper proposes 'expert replacing': swap the less important experts for parameter-efficient modules and recover performance with low-cost fine-tuning on the downstream task.

### Method
For each MoE layer of OLMoE-1B-7B-SFT (64 experts per layer), LightMoE scores each expert by its normalized cumulative gate value over about 2^17 training tokens. It then selects the lowest-scoring experts whose cumulative score just exceeds a layer-specific threshold. The threshold is a base threshold p̂ scaled by exp(-0.3(norm_j - 1)), where norm_j is layer j's router output norm divided by the mean across layers, and clipped to [0.8p̂, 1.2p̂]. p̂ is binary-searched to hit the target compression ratio. The selected experts are grouped around the top-M 'dominant' experts by routing-logit cosine similarity (group size 3). Each group is replaced by one shared base, the gate-score-weighted average of its experts, and each replaced expert gets its own rank-16 LoRA term: W = W_share + B A.

During fine-tuning (AdamW, lr 1e-4, batch 32, 2000 steps for Math), each replaced expert is computed as β·W_orig + (1−β)·W_share + B A. β decays linearly from 1 to 0 by step εT, where ε is grid-searched over {0.1, ..., 0.5}, and the original experts are discarded afterwards. All baselines use the same number of trainable parameters (0.45B; their LoRA rank is raised to match): MC-SMoE with LoRA fine-tuning, HC-SMoE, MoBE, and the 'Replace (w/o shared)' / 'Replace (w. shared)' baselines, which directly replace the selected experts with LoRA adapters (without, or with a single, shared base) and no annealing. For Math, models are trained on MetaMathQA and evaluated on GSM8K accuracy.

### Claim
At 50% expert compression of OLMoE-1B-7B-SFT fine-tuned on MetaMathQA with 0.45B trainable parameters, LightMoE reaches 56.1 on GSM8K, versus 51.4 for the best matched baseline (Replace w. shared), 50.1 for MC-SMoE, 49.5 for Replace (w/o shared), 26.2 for HC-SMoE and 18.7 for MoBE.

### Claim Source
Table 1, PDF page 8 (printed page 7)

### Metric
GSM8K accuracy (%), higher is better. Single run per cell; the paper reports no error bars, seeds or confidence intervals.

### Comparison
LightMoE vs. MC-SMoE (LoRA-recovered), HC-SMoE, MoBE, Replace (w/o shared) and Replace (w. shared), all at 50% compression with 0.45B trainable parameters and the same training budget; LoRA on the uncompressed model (59.8) is shown as an upper reference.

### Falsification Criterion
Under the same setup (OLMoE-1B-7B-SFT, 50% expert compression, 0.45B trainable parameters, 2000 steps on MetaMathQA), LightMoE's GSM8K accuracy is not clearly above (for example by less than about 2 points) the best of MC-SMoE and the two direct-Replace baselines, or the ranking reverses across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1388x927 at 0x1CBD1E0C410>

### Image Kind
table

### Caption
Table 1. Main performance comparison across methods and tasks at different compression ratios. '*' indicates the full method as described in the original paper. "# Params" is the number of trainable parameters. Best results are shown in bold and second-best results are underlined. Our method LightMoE consistently achieves good performance among all tasks under different compression settings.

### Arxiv Url
https://arxiv.org/abs/2603.12645

### Openreview Url
https://openreview.net/forum?id=2khLPBzsDi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.12645

###  Split
train

---

## Paper 217
### Arxiv Id
2603.13224

### Title
Visual-ERM: Reward Modeling for Visual Equivalence

### Authors
['Ziyu Liu', 'Shengyuan Ding', 'Xinyu Fang', 'Xuanlang Dai', 'Penghui Yang', 'Jiaqi Wang', 'Kai Chen', 'Dahua Lin', 'Yuhang Zang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-to-code tasks turn a structured image (a chart, a table, an SVG graphic) into code or markup that renders back to an image. Reinforcement learning could improve such models beyond supervised fine-tuning, but it needs a reward that measures whether the rendered output actually matches the input. Text-based rewards (edit distance, TEDS) never look at the rendered image, and vision-encoder similarities such as DINO tolerate small layout or value changes that alter the meaning of a chart or table, so policies can hack them. A reward model that can spot fine-grained differences between a reference image and a rendered prediction is the missing piece, and whether a small model can do this better than a large general-purpose LVLM is a direct test of that idea.

### Method
Visual-ERM is Qwen3-VL-8B-Instruct fine-tuned (3 epochs, lr 1e-5, batch 32) as a generative reward model on about 340K (reference image, rendered prediction) pairs across charts (104K), tables (125K) and SVGs (111K). Predictions come from injected errors (GPT-5-mini, Qwen3-VL-235B) and natural Qwen3-VL-8B outputs; GPT-5-mini labels each pair with a structured list of discrepancies (category, severity, location, description). Given an image pair, Visual-ERM outputs that JSON list; for RL the summed severities are normalized by the batch maximum and turned into r_verm = clip(1 - S, 0, 1), which is added to a render-success reward (Eqs. 3-5). Only the discrepancy-list output matters for the VC-RewardBench claim.

VC-RewardBench has 1,335 image pairs (595 chart, 298 table, 442 SVG) annotated by GPT-5-mini, Gemini-2.5-Pro and Gemini-3-Pro and then consolidated by human reviewers. Each model under test outputs a discrepancy list for each pair. An LLM judge (GPT-5-mini for Table 5, since Table 10's GPT-5-mini row reproduces Table 5's Visual-ERM numbers), using the prompt in Appendix C.3 (Fig. 12), matches predicted to ground-truth discrepancies to count TP/FP/FN, giving F1_hard (strict match) and F1_soft (lenient match). S_c is the Pearson correlation between predicted and ground-truth summed severities. Appendix C.2 gives Visual-ERM's task-specific inference prompts; the paper does not say explicitly which prompts the baseline models received.

### Claim
On VC-RewardBench, the 8B Visual-ERM reaches an average F1_hard of 42.1 and F1_soft of 44.7, versus 29.5 and 32.4 for Qwen3-VL-235B-Instruct, and beats the 235B model on F1_hard in every domain (chart 39.9 vs 28.0, table 56.4 vs 35.7, SVG 28.3 vs 19.4).

### Claim Source
Table 5, page 8

### Metric
F1_hard and F1_soft of discrepancy detection (higher is better), computed with GPT-5-mini as the matching judge; single run, no error bars. Table 10 shows Visual-ERM's average F1_hard varies 40.8-43.0 across four judge models.

### Comparison
Visual-ERM (Qwen3-VL-8B-Instruct fine-tuned as reward model) vs. Qwen3-VL-235B-Instruct (and its own base Qwen3-VL-8B-Instruct, plus proprietary GPT-4o, GPT-5.2, Gemini-2.5-Pro, Gemini-3-Flash) on the same benchmark and judge protocol

### Falsification Criterion
With the released Visual-ERM checkpoint and VC-RewardBench, Visual-ERM's average F1_hard is not at least about 5 points above Qwen3-VL-235B-Instruct's under the same prompts and judge, or the 235B model matches or beats Visual-ERM on F1_hard in any of the three domains.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1330x494 at 0x1CBC761D5E0>

### Image Kind
table

### Caption
Table 5: Evaluation Results on VC-RewardBench. We evaluate a range of proprietary and open-source models on Visual-ERM-Bench. F1_h denotes F1_hard, the strict-match F1 score; F1_s denotes F1_soft, the soft-match F1 score; and S_c denotes the correlation score, measuring the overall agreement between the predicted scores and the ground-truth labels.

### Arxiv Url
https://arxiv.org/abs/2603.13224

### Openreview Url
https://openreview.net/forum?id=eAUzimU47c

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.13224

###  Split
train

---

## Paper 218
### Arxiv Id
2603.13285

### Title
Brittlebench: Quantifying LLM robustness via prompt sensitivity

### Authors
['Angelika Romanou', 'Mark Ibrahim', 'Candace Ross', 'Kerem Oktar', 'Chantal Shaib', 'Samuel J Bell', 'Anaelia Ovalle', 'Antoine Bosselut', 'Jesse Dodge', 'Koustuv Sinha', 'Adina Williams']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLMs are usually compared on clean, fixed-format benchmarks such as MMLU or ARC, often by margins of a point or two. Real user prompts contain typos, odd spacing and rewordings that do not change what the question asks. If such surface changes move accuracy by several points, single-format benchmark scores overstate model reliability and leaderboard orderings can be artifacts of prompt formatting.

### Method
Brittlebench is a wrapper around lm-evaluation-harness that applies semantics-preserving perturbations to benchmark inputs and re-runs the standard task. The chosen perturbation is 'Typos': AugLy's simulate_typos() applied once to each prompt with aug_word_p = 0.5, aug_char_p = 0.5, aug_word_min = 1, aug_word_max = 1000 (Table 3), with math expressions protected. The authors checked semantic preservation with a GPT-5 judge (99.8% of 2,400 sampled word-level perturbations keep the gold answer) and expert annotators.

Models (Qwen3-4B/8B/32B, Llama3.1-8B/70B, Llama3.3-70B instruct, Claude Opus 4.5 at temperature 0, GPT-5 with minimal reasoning) answer six multiple-choice benchmarks (MMLU, ARC, TruthfulQA, MathQA, GPQA, LogiQA) using their lm-eval-harness templates plus a fixed system instruction that allows free-form reasoning and requires the final option inside <answer>...</answer> tags (max 32,768 tokens); only the tagged option is scored. Accuracy is averaged over the six benchmarks, once on the clean inputs and once on the typo-perturbed inputs, with a single inference run each.

### Claim
In the 0-shot setting, applying AugLy typos (default settings) lowers mean accuracy over six MCQ benchmarks for every model tested: by 7.08-9.32 points for the six open-weight models (e.g. Qwen3-4B 75.71 -> 66.44, Qwen3-8B 78.50 -> 70.00, Llama3.3-70B 66.41 -> 58.92) and by 4.28 (Claude Opus 4.5) and 9.32 (GPT-5) points for the commercial models.

### Claim Source
Table 5, page 21 (aggregate in Table 2, page 6; 95% bootstrap CIs in Table 10, page 24)

### Metric
Accuracy (%) averaged over MMLU, ARC, TruthfulQA, MathQA, GPQA, LogiQA; Drop = clean minus perturbed accuracy, higher means more brittle. Single run per condition, no seed std. Table 10 gives 95% bootstrap CIs (resampling the six benchmarks) only for the word-level group's largest drop (not per perturbation); for the 0-shot Qwen and Llama3.x-70B models that largest drop is the typo drop (for Llama3.1-8B it is sequence spaces, 9.42, not typos, 9.32), e.g. Qwen3-4B 9.27 [5.00, 17.47], Qwen3-8B 8.50 [3.47, 17.54], Llama3.3-70B 7.49 [5.40, 15.18].

### Comparison
Same model, same benchmark items, same prompt template: clean inputs vs. inputs with AugLy typos applied once

### Falsification Criterion
Re-running Qwen3-4B or Qwen3-8B (0-shot) on the six benchmarks with and without the default typo perturbation, the mean accuracy drop is under about 3 points, or the drop is not consistently positive across the benchmarks.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1366x661 at 0x1CBC72BF8F0>

### Image Kind
table

### Caption
Table 5 Average performance (%) across all used benchmarks on Brittlebench for Word Manipulation Perturbations. Each number is the average accuracy score on the 6 benchmarks used (MMLU, ARC, TruthfulQA, MathQA, GPQA, LogiQA) based on their harness-eval implementations for different few-shot settings.

### Arxiv Url
https://arxiv.org/abs/2603.13285

### Openreview Url
https://openreview.net/forum?id=ZRbmggXS7S

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.13285

###  Split
train

---

## Paper 219
### Arxiv Id
2603.13652

### Title
Causal Attribution via Activation Patching

### Authors
['Amirmohammad Izadi', 'Mohammadali Banayeeanzade', 'Alireza Mirrokni', 'Hosein Hasani', 'Mobin Bagherian', 'Faridoun Mehri', 'Mahdieh Baghshah']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Attribution maps for Vision Transformers try to show which image patches drive a prediction. Gradient and relevance-propagation methods rely on local approximations. Attention-based methods use attention weights as indirect proxies. Perturbation methods edit the input pixels, which creates out-of-distribution inputs and misses redundancy between patches. As a result, it is still hard to get attributions that are both faithful to the model's decision and spatially well localized. The paper argues that intervening directly on a ViT's internal patch representations gives a more faithful causal measure of each patch's contribution.

### Method
CAAP (Causal Attribution via Activation Patching) uses the input image as the source context and a blank image (white by default) as the target context. For each patch p_i, the selection S(p_i) is the patch plus its 3×3 neighbourhood (the 'Radius-1 Box'). The source image's patch-token residual-stream activations at S(p_i) are copied into the blank image's forward pass at every layer from the first up to l_e = ceil(2L/3). All other tokens keep the blank-image activations. The CLS token, and the patched tokens after l_e, are then propagated to the output. The attribution A(p_i) is the target-class score of this patched forward pass. All patches are computed in parallel in one pass by giving each patch its own CLS token with an attention mask; the paper says this is exact, not an approximation.

Faithfulness is measured with the RISE protocol. For Deletion AUC, the top-ranked pixels are progressively replaced with a constant and the target-class score is tracked (lower is better). For Insertion AUC, the top-ranked pixels are progressively revealed starting from a blurred image (higher is better). Ins−Del is Insertion minus Deletion. The evaluation uses a fixed random subset of 500 ImageNet-1K validation images, the same for all methods. The ImageNet classifiers are ViT-L/16, CLIP-L/14, DINOv2-L/14 and DeiT3-L/16. The baselines are RISE, Grad-CAM, Attention Rollout, Transformer Attribution, ViT-CX, TAM, IxG+, Libra IxG+, MDA and MUTEX.

### Claim
On a 500-image ImageNet validation subset with CLIP-L/14, CAAP reaches Insertion−Deletion 41.52 ± 1.02 versus 30.97 ± 1.08 for the best baseline (Libra IxG+), and Deletion AUC 34.35 ± 0.99 versus 44.27 ± 1.16 for the best baseline (Libra IxG+).

### Claim Source
Table 1, page 7

### Metric
Insertion−Deletion (higher is better) and Deletion AUC (lower is better), in %, under the RISE insertion/deletion protocol. The paper does not define ±; it reports a single evaluation over 500 images per dataset (Appendix F) with no seeds, so ± is an undefined per-image spread statistic, not a seed std.

### Comparison
CAAP vs. RISE, Grad-CAM, Rollout, T-Attr, ViT-CX, TAM, IxG+, Libra IxG+, MDA, MUTEX on the same images and backbone (CLIP-L/14)

### Falsification Criterion
With CLIP-L/14 on a random ImageNet validation subset of a few hundred images, CAAP's Insertion−Deletion is not clearly above Libra IxG+ (margin within the reported ± of about 1–2 points), or its Deletion AUC is not lower than every baseline's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x400 at 0x1CBC7125D30>

### Image Kind
table

### Caption
Table 1: Faithfulness quantitative results on ImageNet for ViT-L/16, CLIP-L/14, DINOv2-L/14, and DeiT3-L/16. Deletion (↓), Insertion (↑), and Ins−Del (↑) are reported. Best is bold, second best is underlined in each column.

### Arxiv Url
https://arxiv.org/abs/2603.13652

### Openreview Url
https://openreview.net/forum?id=8SdGwDmfly

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.13652

###  Split
train

---

## Paper 220
### Arxiv Id
2603.13864

### Title
Backdoor Attacks under Lossy Compression: From Failure to Reactivation and Adaptation

### Authors
['Qian Li', 'Yunuo Chen', 'Yuntian Chen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Data-poisoning backdoor attacks hide a trigger in a fraction of training images so that a model trained on them predicts an attacker-chosen label whenever the trigger is present. Many 'invisible' triggers are subtle, mostly high-frequency perturbations. In practice datasets are stored and transmitted as lossy-compressed files (JPEG, BPG, learned codecs), and compression tends to remove exactly such high-frequency detail. So attacks that work on raw RGB images may stop working once the poisoned data passes through a compression pipeline. The paper measures this failure and proposes using region-of-interest (ROI) bit allocation in the encoder to keep trigger information alive through a standard decoder.

### Method
All images (CIFAR-10, GTSRB, 8-class CelebA, resized to 64x64) are compressed and decompressed with Mbt-2018, a learned image codec that the authors extend with encoder-side ROI support (Spatial Feature Transform layers take a pixel-level mask that sets bitrate allocation weights; the decoder is unchanged). Baseline attacks (FTrojan, WaNet, BppAttack) poison images in RGB with their default settings and poisoning rates (5%, 10%, 20% respectively), and then all images are compressed with a uniform ROI mask (standard compression). The victim trains a classifier (ResNet18 or MobileNetV2; Adam, lr 0.01, decayed 10x every 100 epochs) on the decompressed images, in an all-to-one attack setting.

Universal Attack Reactivation (UAR, the 'ReA' columns) changes only the encoding: each poisoned image x_p is compressed with a frequency mask M_freq = Norm(mean over RGB channels of |IFFT(h_t(FFT(x_p)))|), where h_t keeps frequencies above threshold t, so trigger-carrying high-frequency regions get more bits. To avoid the mask itself becoming a shortcut, each benign image is compressed with the mask of a randomly chosen poisoned image. Metrics are Benign Accuracy (BA) on decompressed clean test images and Attack Success Rate (ASR) on decompressed triggered test images.

### Claim
With Mbt-2018 compression on CIFAR-10 and ResNet18, FTrojan's ASR falls to 12.53% under standard compression, while the same attack with UAR's frequency ROI masks reaches 94.91% ASR, and BA changes only from 92.21% to 91.32%.

### Claim Source
Table 1, page 7

### Metric
Attack Success Rate (ASR, %, higher = stronger attack) and Benign Accuracy (BA, %, higher is better) on decompressed test images; single numbers, no seeds or error bars reported

### Comparison
FTrojan with UAR ROI-mask encoding (FTrojan_ReA) vs. FTrojan with standard uniform-mask encoding, same codec (Mbt-2018), poisoning rate (5%), backbone and training; the same pattern is reported for WaNet and BppAttack, on GTSRB and CelebA, and with MobileNetV2 (and PreAct-ResNet18/SENet in Table 12)

### Falsification Criterion
On CIFAR-10/ResNet18 with an ROI-enabled Mbt-2018 at the same codec quality setting for both arms, FTrojan_ReA reaches no more than about 50% ASR, or its gain over standard-compressed FTrojan falls well short of the reported ~80 points, or BA drops by more than a few points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x427 at 0x1CBD1E0C080>

### Image Kind
table

### Caption
Table 1: Comparison of methods across multiple datasets; additional results are in the Appendix A.

### Arxiv Url
https://arxiv.org/abs/2603.13864

### Openreview Url
https://openreview.net/forum?id=8Zds0GA3mw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2603.13864

###  Split
train

---
