# NeurIPS 2026 Papers — Batch 96

## Paper 951
### Arxiv Id
2610.40130

### Title
Escaping Path Mirages in Offline Goal-Conditioned Reinforcement Learning

### Authors
['Seungyul Han', 'Junhyeon Bae', 'Jaebak Hwang', 'Gwanwoo Choi', 'Minung Kim']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Offline goal-conditioned RL learns a policy that reaches any user-given goal state from a fixed dataset of trajectories, without further interaction. In long-horizon mazes with stochastic dynamics, value estimates compound errors, and rare lucky trajectories (for example, a random teleport that happens to land near the goal) make some routes look reliable when they mostly fail. The authors call this failure mode 'path mirage' and argue that methods which treat all dataset connectivity as equally trustworthy, such as HIQL or graph-based subgoal methods, keep routing through these risky branch points.

### Method
Branch-aware Graph Planning (BGP) is built on top of HIQL. A small decoder-only Transformer with Gaussian outputs is trained to autoregressively predict (action, next state) pairs. Each dataset state is scored by the discounted sum of predictive entropies over n = 5 steps. The top-α percentile of high-uncertainty states are clustered with K-means++ in a representation space (PCA for state observations) into N clusters. Every state is then assigned to its nearest center, and the dataset state closest to each center becomes a landmark. A pre-graph over landmarks uses edge weights -V(v, w) from the learned HIQL value. The distance d(s, g) is the shortest-path sum on this pre-graph, which avoids relying on one long-horizon value estimate.

For a given goal g, the planning edge cost is e_g(v_i, v_j) = E[d(s_k, g) - d(s_i, g)] with s_i drawn from cluster i and s_k drawn from every cluster reachable downstream of v_j. The cost becomes infinite if any downstream branch cannot reach g. Dijkstra on this goal-conditioned graph yields waypoints, which the HIQL policy follows in sequence. The value function and policy are trained with 'segmented learning': goals and transitions are sampled only within windows of M = 3 consecutive cluster segments of a trajectory. Training runs for 1M steps on state-based tasks, and results are averaged over 5 seeds. For pointmaze-teleport the hyperparameters are α = 1 and N = 100.

### Claim
On OGBench pointmaze-teleport-navigate, BGP reaches a 99 ± 2% success rate, compared with 45 ± 3% for the best baseline (CRL) and 18 ± 4% for its own backbone HIQL. On pointmaze-teleport-stitch it reaches 98 ± 2%, compared with 44 ± 2% (CRL) and 34 ± 4% (HIQL).

### Claim Source
Table 1, page 7

### Metric
Goal-reaching success rate (%) under OGBench's evaluation protocol (the paper gives no further detail on evaluation goals), higher is better; ± is standard deviation over 5 seeds

### Comparison
BGP (HIQL backbone + branch-aware graph planning + segmented learning) vs. HIQL, GCIQL, QRL, CRL, TMD, CGCIVL and GAS on the same OGBench datasets

### Falsification Criterion
A rerun of BGP on pointmaze-teleport-navigate or -stitch (5 seeds, 1M steps, α = 1, N = 100, M = 3) gives a mean success rate below about 60%, or a HIQL/CRL rerun with OGBench's official code comes within a few seed standard deviations of BGP.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x833 at 0x1CBE011D940>

### Image Kind
table

### Caption
Table 1: Performance comparison on OGBench. We report the average success rate (%) with standard deviation (±) over 5 seeds. The best results in each row are highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2610.40130

### Openreview Url
https://openreview.net/forum?id=b9QDpSzHr4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.40130

###  Split
train

---

## Paper 952
### Arxiv Id
2610.41396

### Title
ProSearch: Benchmarking Multi-Constraint Protocol Retrieval in Experimental Science

### Authors
['Wenliang Liang', 'Zhiyuan Ning', 'Haolin Chen', 'Yuanchun Zhou', 'Wenjuan Cui', 'Yi Du']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Experimental design and protocol reproduction in AI-for-science need a retriever that finds method paragraphs satisfying several interdependent experimental conditions at once (e.g. a given cell line, cultured at 37 °C, not in DMEM). A paragraph often describes several experimental configurations, so a paragraph can mention every requested value and still not contain a single configuration that satisfies all of them. Existing scientific retrieval benchmarks test topical relevance, QA or claim verification, not this joint multi-constraint binding over unstructured methods text.

### Method
ProSearch has 1,515 natural-language queries over six domains (Cell Culture, Immunotechnology, Electrochemistry, Organic Synthesis, Inorganic Materials, Polymer Materials), each with 3-5 explicit constraints (field, operator, value), including numeric and negation constraints. Each domain has its own corpus of method-section paragraphs (30k-93k paragraphs per domain) from 2020-2025 open-access papers. Queries were generated from GPT-5.2-extracted protocol records using expert-defined field templates. Relevance labels come from GPT-5.4 judging candidate paragraphs (exact-support and near-miss candidates mined from the records): a paragraph is relevant only if one experimental configuration in it satisfies all constraints. Expert audits agree with these labels 89.1% of the time.

For the reranking experiment, Qwen3-Embedding-8B (with the instruction 'Given a question, retrieve paragraphs that answer the question') retrieves the top-100 paragraphs per query. Six rerankers then reorder the same 100 candidates: BGE-Reranker-v2-m3 (0.6B, pointwise), Rank-R1-7B (setwise), Rank1-7B (pointwise reasoning), DIVER-GroupRank-7B (groupwise), ReasonRank-8B (listwise reasoning) and Qwen3-Reranker-8B (pointwise). The metric is nDCG@10 per domain, averaged over the six domains.

### Claim
Reranking the top-100 Qwen3-Embedding-8B candidates with Qwen3-Reranker-8B raises average nDCG@10 on ProSearch from 0.290 to 0.474, and every one of six rerankers improves on the first stage (the weakest, BGE-Reranker-v2-m3, reaches 0.396), with gains in all six domains.

### Claim Source
Table 8, page 8

### Metric
nDCG@10 (higher is better), per domain and averaged across the six domains; single deterministic run, no error bars or significance tests reported

### Comparison
Qwen3-Embedding-8B first-stage ranking vs. the same top-100 candidate lists reordered by six rerankers (BGE-Reranker-v2-m3, Rank-R1, Rank1, DIVER-GroupRank-7B, ReasonRank-8B, Qwen3-Reranker-8B)

### Falsification Criterion
Re-running Qwen3-Embedding-8B and Qwen3-Reranker-8B on the released data with the released qrels gives an average nDCG@10 gain from reranking well below ~0.18 (e.g. under 0.10), or the first-stage average differs substantially from 0.290 (e.g. by more than 0.03); or BGE-Reranker-v2-m3 fails to improve on the first stage.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x480 at 0x1CBE011DA30>

### Image Kind
table

### Caption
Table 8: The performance of reranking models on ProSearch. We report nDCG@10 after reranking the top-100 candidate lists retrieved by Qwen3-Embedding-8B. Avg. denotes the average score across the six domains. The best score on each dataset is shown in bold and the second best is underlined.

### Arxiv Url
https://arxiv.org/abs/2610.41396

### Openreview Url
https://openreview.net/forum?id=Sw4QjE6Bv2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.41396

###  Split
train

---

## Paper 953
### Arxiv Id
2610.41536

### Title
DAPS: Dependency-Aware Premise Selection for LLM Theorem Proving

### Authors
['Zixuan Chen', 'Wenyuan Jiang', 'Junling Wang', 'Mrinmaya Sachan', 'Yinya Huang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM provers for Lean 4 work better when they are given the right premises (lemmas, definitions, instances) from libraries such as Mathlib4, which has hundreds of thousands of declarations. Existing neural premise selectors rank candidates by text similarity to the goal. The paper argues that this favours popular foundational lemmas, ranks each premise in isolation, and degrades when queries come from a different distribution (competition problems, informal statements), and that a declaration's position in the dependency graph is the missing signal.

### Method
The authors extract a typed dependency graph from mathlib-4.22.0 (275k declaration and file nodes, 6.5M typed edges such as USES_CLASS, USES_INSTANCE, DEPENDS_ON). A query's positive premises are the declarations its verified proof depends on. DAPS embeds the query and each candidate and ranks by cosine similarity. A candidate's embedding is built from a frozen, contrastively warmed-up MGTE text encoder applied to the candidate and to up to n neighbours sampled from its 2-hop dependency subgraph (sample m neighbours, score them with a learnable FFN, keep the top n). The text encoder reads only the statement for queries, and name, category, signature, docstring, statement and proof for premises. For the candidate and each neighbour, a two-layer MLP fuses the frozen text feature with a type embedding, a hop-distance embedding (0/1/2) and a positional encoding over the sampled subgraph. An in-/out-degree embedding and a residual one-hot type embedding of the candidate are then added outside the MLP.

Training uses a group-level contrastive loss: for each query, every gold premise in a positive set gets its own log-term, all sharing one softmax denominator with the other positives and with negatives drawn from temporally preceding declarations, uniformly from the graph, and from other queries in the batch. Mathlib4-Heldout holds out whole source files from training (1,000 queries). ReProver, LeanHammer and Qwen3-Embedding-8B are retrained on the same Mathlib dependency data with their published recipes; MePo is used as released. Retrieval is scored by Recall@16 = |top-16 ∩ gold| / |gold| per query, averaged over queries.

### Claim
On Mathlib4-Heldout (1,000 queries from held-out Mathlib files), DAPS reaches Recall@16 of 78.74 ± 0.19, versus 67.33 ± 0.00 for LeanHammer retrained on the same dependency data, the strongest baseline (+11.41 points); at K=32 it is 89.25 ± 0.17 vs. 77.84.

### Claim Source
Table 16 (Appendix H.1), page 24; means also in Table 3, page 8

### Metric
Recall@16 in % (higher is better), mean ± std over three runs with different global seeds; baselines are deterministic at inference so their std is 0.00

### Comparison
DAPS (Mathlib-only model) vs. LeanHammer, ReProver, Qwen3-Embedding-8B (all retrained on the same Mathlib dependency data) and MePo (as released)

### Falsification Criterion
A reproduced DAPS trained on the Mathlib dependency graph fails to beat a matched retrained LeanHammer on Mathlib4-Heldout Recall@16 by a clear margin (e.g. less than ~5 points, or within the run-to-run std).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x291 at 0x1CBE011DB20>

### Image Kind
table

### Caption
Table 16: Full retrieval results on Mathlib4-Heldout, reported as mean ± standard deviation over three runs. F1 denotes macro-F1. Best results are in bold.

### Arxiv Url
https://arxiv.org/abs/2610.41536

### Openreview Url
https://openreview.net/forum?id=uudLzL0d8u

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.41536

###  Split
train

---

## Paper 954
### Arxiv Id
2610.41751

### Title
Latent-Lens: Visual Perception in Small Language Models Through Latent Communication

### Authors
['Mo Shahdloo', 'Faegheh Sardari', 'Mathew Salvaris']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Small language models (SLMs) deployed on-device often cannot fit a full vision-language model (VLM), so one modular option is to pair a small VLM with a text-only SLM. Such multi-agent systems usually pass information between the models as text: the VLM writes an answer or description and the SLM reads it. Text is a lossy channel for spatial layout, counts and fine-grained attributes, and an SLM has little capacity to recover what the text dropped. The paper asks whether a frozen VLM can instead pass its hidden states directly to a separately pretrained, frozen text-only SLM through a small learned codec.

### Method
The frozen VLM (SmolVLM-256M, 30 layers, 576-dim) processes the image and question. Its 30 layers are split into B = 3 equal bands (L0-9, L10-19, L20-29), and each band is summarised as the mean over its layers of the last-token hidden state. A shared 2-layer MLP (576 -> 896, GELU, 896 -> 896; ~1.3M params) projects the three band vectors into the embedding space of the frozen SLM (Qwen2.5-0.5B, 896-dim). The three vectors are prepended as soft prefix tokens to the SLM's text embeddings (attended to, but excluded from the loss), and rank-4 LoRA on the q and v projections of all 24 SLM attention layers (~0.3M params) teaches the SLM to use them. The MLP and the LoRA are trained jointly with next-token cross-entropy (AdamW, lr 2e-4, cosine schedule, weight decay 1e-4, grad clip 1.0, effective batch 16, 5 epochs).

The matched text baseline ('Text communication + LoRA') has the VLM generate a short answer to the question ('Answer with a single word or short phrase'), inserts that text into the SLM prompt ('A vision model looked at the image and responded: ...'), and trains the same rank-4 q/v LoRA on the SLM. CLEVR uses 5,000 examples from MMInstruction/Clevr_CoGenT_ValA with a 4,000/1,000 train/test split. Free-form answers are scored by normalised matching: lowercase, strip articles and punctuation, map number words to digits, and accept an exact match or a match where every word of the shorter answer appears in the longer one.

### Claim
With frozen SmolVLM-256M and Qwen2.5-0.5B, Latent-Lens (1.6M trained params) reaches 81.0 ± 7.9% free-form accuracy on CLEVR versus 58.3 ± 5.7% for text communication with the same rank-4 LoRA, a 22.7pp gain.

### Claim Source
Table 1, page 6

### Metric
Free-form VQA accuracy (%) on a 1,000-example CLEVR test split, normalised string match, higher is better; ± is the sample std over three training runs

### Comparison
Latent-Lens (3-band latent prefix + rank-4 Q/V LoRA) vs. Text communication + LoRA (VLM short-answer text in the SLM prompt + the same rank-4 Q/V LoRA), same frozen VLM/SLM pair, data and training setup

### Falsification Criterion
Over three or more runs on the same CLEVR split, Latent-Lens's mean accuracy does not exceed Text communication + LoRA by more than the larger of the two run-to-run standard deviations (about 8pp).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x405 at 0x1CBE011DC10>

### Image Kind
table

### Caption
Table 1: Main results on CLEVR, GQA (accuracy) and Flickr8k (BLEU-4). Source column lists the paper introducing each baseline. Trained conditions report mean ± sample standard deviation over three runs; frozen conditions are deterministic point estimates.

### Arxiv Url
https://arxiv.org/abs/2610.41751

### Openreview Url
https://openreview.net/forum?id=6ZXF2Ri4AQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.41751

###  Split
train

---

## Paper 955
### Arxiv Id
2610.42146

### Title
Hierarchical World Models with Implicit Dynamics

### Authors
['Gaoyue Zhou', 'Yvonne Wu', 'Zichen Cui', 'Nicolas Ballas', 'Mahmoud Assran', 'Lerrel Pinto', 'Yann LeCun']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Planning with a learned world model lets an agent reach goals it never saw in training without learning a policy, but search cost grows with the planning horizon and prediction errors pile up over long rollouts. So flat world-model planners such as DINO-WM work for goals tens of steps away but fail on tasks that need hundreds of steps. Earlier hierarchical world models add task-specific value functions, rewards, pre-trained skills or macro-actions to keep the high-level planner from exploiting model errors. The paper asks whether a hierarchy can be built from reward-free offline data alone and still plan long-horizon tasks to arbitrary goals.

### Method
ID-WM has two learned models trained on reward-free offline trajectories. The high-level model is a conditional DDPM that, given the current latent state s_t, generates a state reachable within Delta steps (Delta = 5, i.e. 25 environment steps with frameskip). At inference, DDIM sampling makes the generated subgoal a deterministic function of the initial noise vector z, so z is treated as an implicit high-level action. The low-level model is a deterministic transformer world model following DINO-WM that predicts the next state from a history of states and actions.

Planning is MPC with CEM at both levels. The high-level CEM optimizes H_hi = 5 noise vectors to minimize the distance of the last generated subgoal to the goal, plus a hinge penalty on |z| above tau = 2 to keep z within the Gaussian support. For each subgoal, the low-level CEM searches an action sequence (horizon 5) whose predicted end state is closest to the subgoal; the actions are executed and the planner replans (up to 15 replans, 2000-step limit). The single-level baseline (SL-WM) runs CEM directly on the low-level world model with horizon 25 and the same samples (300), elites (30) and replans (15).

### Claim
On state-based PushT with random initial and goal states (no data augmentation, 50 start-goal pairs), ID-WM reaches success rate 0.77 ± 0.01, against 0.21 ± 0.04 for the single-level world model planner (SL-WM) with the same CEM budget and 0.21 ± 0.01 for the best other baseline (GCBC); final T-block coverage is 0.58 ± 0.01 vs. at most 0.31 ± 0.01.

### Claim Source
Table 1, page 8 (CEM-budget and wall-clock-matched SL-WM in Table 8, page 21)

### Metric
success rate (agent and T-block both reach the goal; higher is better) and final T-block coverage of the goal (higher is better), each over 50 sampled start-goal pairs; ± is std over three seeds

### Comparison
ID-WM vs. HIQL, GCBC, Diffuser, Hierarchical Diffuser and single-level world-model MPC (SL-WM), all trained on the same offline PushT dataset; SL-WM uses the same CEM samples/elites/replans with flat horizon 25 versus ID-WM's 5 per level

### Falsification Criterion
On PushT (Random Goal), ID-WM's success rate is not clearly above SL-WM's and GCBC's (e.g. the gap shrinks to within a few seed stds, or ID-WM falls below about 0.4 while the baselines stay near 0.2).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x522 at 0x1CBE011DD00>

### Image Kind
table

### Caption
Table 1: Performance comparison across environments. We report success rate (SR) and, for PushT, final coverage (Cov), as mean ± std over three seeds. PushT is evaluated with a fixed goal (Fix) and random goals (Rand.). Best results per row are in bold.

### Arxiv Url
https://arxiv.org/abs/2610.42146

### Openreview Url
https://openreview.net/forum?id=53he7g9wCc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.42146

###  Split
train

---

## Paper 956
### Arxiv Id
2611.00055

### Title
From Clips to Streams: A Unified Framework for Streaming Sign Language Translation

### Authors
['Hoang Quan Dang', 'Xin Shen', 'Yanbin Liu', 'Xin Yu', 'Ling Chen']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Sign language translation (SLT) systems are almost always trained and evaluated on pre-segmented clips where each sentence's start and end are given. Real use involves continuous, untrimmed video in which the system must find where each sentence begins and ends (including rejecting non-signing intervals and handling co-articulated transitions) and translate it. The obvious approach is a cascade: segment first, then translate each segment with a separately trained translator. This paper defines a 'Streaming SLT' task that requires both outputs and argues that training segmentation and translation jointly works better than such a cascade.

### Method
StreamSLST takes 15-second windows of 2D pose (77 COCO-WholeBody keypoints in five groups, normalized as in CoSign) and encodes them with group-wise ST-GCNs, then a 1D Deformable Transformer encoder-decoder with N = 30 learnable sentence queries. Each refined query feeds a segmentation head (center/width plus a foreground logit), a global sentence-count head, and a translation head: the query is concatenated with encoder features gathered at the query's predicted center (averaged over pyramid levels), linearly fused, and used to condition a 3-layer decoder initialized from (vocabulary-trimmed) mBART-large-cc25. Training uses Hungarian matching and loss weights (cls, giou, count, trans) = (2, 4, 2, 2), after a Stage-1 tri-modal contrastive pretraining (two masked pose views + window text) of the ST-GCN for 64 epochs. Training windows are sampled randomly so each contains at least one complete 1-20 s sentence; evaluation uses fixed-stride windows (stride 0.9W).

The cascaded baseline (Multi-Stage) uses the same intervals predicted by StreamSLST's segmentation head, but translates each interval with a separately trained GFSLT-VLP model whose RGB encoder is replaced by the same pose backbone; it is trained on fixed-length windows with the concatenated window subtitles as targets, and each localized segment is padded to window length by repeating the last frame. Because both systems share the intervals, F1 is identical and translation is scored on identical prediction-reference pairs (all pairs at tIoU >= 0.3, 0.5, 0.7, 0.9, pooled per stream, averaged over streams and thresholds). Streaming-Phoenix-2014T is built by concatenating 2-K same-signer Phoenix-2014T clips (resampled to 12.5 fps, rest frames trimmed) with cubic-Hermite pose bridges whose lengths follow BOBSL inter-subtitle gaps.

### Claim
On Streaming-Phoenix-2014T, with identical predicted intervals (avg. F1 55.95), the jointly trained StreamSLST reaches threshold-averaged BLEU-4 8.16, BLEURT 31.87, CIDEr 7.89 and METEOR 17.30, versus 5.86, 17.46, 2.79 and 15.05 for the matched localize-then-translate cascade.

### Claim Source
Table 2, page 9

### Metric
Translation metrics on matched prediction-reference pairs, averaged over tIoU thresholds {0.3, 0.5, 0.7, 0.9}; higher is better. No ± reported: single run, no seeds or confidence intervals.

### Comparison
StreamSLST [mBART] (joint segmentation+translation) vs. Multi-Stage (Cascaded): same StreamSLST segment predictions, translated by a separately trained pose-input GFSLT-VLP trained on windowed targets

### Falsification Criterion
Retraining both systems on Streaming-Phoenix-2014T (ideally over several seeds) and evaluating on the same intervals, StreamSLST's threshold-averaged BLEU-4 and BLEURT are not clearly above the cascade's (e.g. BLEU-4 gap under ~1 point or BLEURT gap under ~5 points, or the gaps fall within seed variation).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1222x708 at 0x1CBE011DEE0>

### Image Kind
table

### Caption
Table 2: Localization and Translation performance on the synthetic test set of Streaming-Phoenix-2014T (left) and Streaming-CSL-Daily (right). Gray rows follow Table 1 and list published systems on the original Phoenix-2014T and CSL-Daily.

### Arxiv Url
https://arxiv.org/abs/2611.00055

### Openreview Url
https://openreview.net/forum?id=8cWsEeaaN5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.00055

###  Split
train

---

## Paper 957
### Arxiv Id
2611.00586

### Title
Dataset Mismatch Matters in Group Relative Policy Optimization for Reinforcement Learning from Verifiable Rewards

### Authors
['Zhen-Yu Zhang', 'Jiandong Zhang', 'Huaxiu Yao', 'Gang Niu', 'Masashi Sugiyama']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
GRPO-style reinforcement learning from verifiable rewards wastes many rollouts on prompts whose sampled responses are all correct or all wrong, giving zero group-normalized advantage. Selective-rollout methods (DAPO dynamic sampling, GRESO, AR3PO) cut this cost using only training-set statistics. But the training prompt pool usually differs from the benchmarks the model is evaluated on, so source-side rollout decisions may not help target performance. The paper asks whether a small amount of target-side feedback (gradients computed by the target owner on a held-out split, without sharing target prompts) can steer which source prompts get rolled out, improving both target accuracy and rollout efficiency.

### Method
L2RR (learning-to-reweight rollout) keeps a sampling distribution q over the source prompts, initialised uniform. Each step it samples a batch from q, does a standard token-level GRPO update (no KL, group size up to G=8), then updates q with an exponentiated-gradient step. The gradient for each sampled prompt combines (a) a target term: minus the learning rate times the inner product between the target-validation gradient at the look-ahead parameters and the prompt's GRPO gradient minus the batch-mean gradient, and (b) a rollout-waste term lambda*(1 - p_e^z), where z counts the prompt's recent consecutive zero-advantage rollouts (lambda=0.25, p_e=0.5). Per-prompt group sizes are also reallocated (between G_min=4 and G=8) under a budget that shrinks for persistently degenerate prompts.

Main experiment: Qwen2.5-Math-1.5B, DeepSeek-R1-Distill-Qwen-1.5B and Qwen2.5-Math-7B trained for 1000 steps (verl + vLLM, batch 256 prompts, lr 1e-6) on DAPO+MATH (DM) or a 30k OpenR1-Math subset (OR1). Targets are six math benchmarks (Math500, AIME24, AMC, Gaokao, Minerva, OlympiadBench), each split into fixed 10% validation / 90% test. L2RR uses the validation split for sampler feedback; all methods (DAPO, GRESO, AR3PO, L2RR) use it for checkpoint selection (every 50 steps, best macro-average validation accuracy). Test accuracy is avg@4 at temperature 1.0, top-p 0.7, mean +/- std over five training seeds.

### Claim
Training Qwen2.5-Math-1.5B on DAPO+MATH, L2RR reaches 50.3 +/- 1.3% average test accuracy over six math benchmarks with 3.0M rollouts, versus 48.9 +/- 1.5% for AR3PO (2.5M rollouts), 47.8 +/- 1.6% for GRESO (3.3M) and 47.7 +/- 1.5% for DAPO (7.6M).

### Claim Source
Table 1, page 7

### Metric
Average accuracy (%) over the 90% test splits of six math benchmarks (higher is better), avg@4; +/- is std over five training seeds. Cumulative source rollouts (millions) also reported.

### Comparison
L2RR vs. DAPO (dynamic sampling), GRESO and AR3PO, same shared GRPO settings and same validation-based checkpoint selection; the claim focuses on the Qwen2.5-Math-1.5B / DM row, with the other five model-source rows as secondary checks.

### Falsification Criterion
Over five seeds, L2RR's six-benchmark average is not higher than AR3PO's (or GRESO's) by more than the seed std, or L2RR needs substantially more rollouts than DAPO's 7.6M to reach its accuracy.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x922 at 0x1CBE011E000>

### Image Kind
table

### Caption
Table 1: Performance (%) comparison across six math reasoning benchmarks. We train three models on source datasets DAPO+MATH (DM) and the Open R1 subset (OR1) and test on six benchmarks. # Rollout denotes cumulative source responses, in millions. RO ratio is the DAPO count divided by the method count. Accuracies are mean ± standard deviation over five training seeds.

### Arxiv Url
https://arxiv.org/abs/2611.00586

### Openreview Url
https://openreview.net/forum?id=cqgCrzAcDZ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.00586

###  Split
train

---

## Paper 958
### Arxiv Id
2611.00718

### Title
STEER: Route-Aware Adaptive Reasoning for Autonomous Driving

### Authors
['YANGANG ZOU', 'Pei Liu', 'Nan Song', 'Bozhou Zhang', 'Mingyu Guo', 'Jun Ma', 'Jiankang Deng', 'Xiatian Zhu', 'Li Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-language-action (VLA) models for end-to-end driving can emit a chain-of-thought before predicting a trajectory, but reasoning on every scene adds latency and can even lower planning quality ('overthinking'). Adaptive-reasoning methods choose per scene between a reasoning route and a direct answer; the prior explicit-routing approach (AdaThinkDrive) supervises this choice with scene-difficulty labels, which are costly and subjective. STEER asks whether the route choice can be learned from simulator rewards alone, without any difficulty labels.

### Method
STEER fine-tunes Qwen2.5-VL-8B (front camera image plus ego history in, 8 text waypoints out). The first generated token chooses the route: '<think> ... </think><answer>trajectory</answer>' (reasoning) or '<answer>trajectory</answer>' (direct). After driving-centric pretraining, a route-balanced SFT stage trains on both route targets for every prompt, with per-route length normalization and a term pushing the first-token route distribution toward uniform, so both routes stay available (about 49/51 reason/direct probability).

RL then uses GRPO with 16 rollouts per prompt and a PDMS-based reward on NAVSIM navtrain, plus two changes. (i) Routing uncertainty-aware rollout: from the binary entropy H of the first-token route probabilities, prompts with H > 0.5 get 8 forced-reasoning + 8 forced-direct rollouts, prompts with 0.25 <= H <= 0.5 get 4 + 4 + 8 on-policy, otherwise all 16 are on-policy (forced modes also need minority-route probability >= 0.05). (ii) Cross-route advantage: at the routing token only, a reasoning rollout gets advantage r_i minus the mean reward of the direct rollouts for that prompt (and vice versa), added with weight 0.05 on top of the usual GRPO content advantage applied to all tokens. The baseline 'vanilla GRPO' (Table 4 ID 1) uses the same backbone, initialization (route-balanced SFT), data, reward, split, 16-rollout budget and optimization settings, without (i) and (ii). Routing metrics are computed against the oracle route, i.e. whichever of the two routes gets the higher PDMS for that prompt.

### Claim
On NAVSIM v1 navtest, STEER's route-aware RL reaches 91.18 ± 0.25 PDMS and 81.09 ± 0.34% oracle-route accuracy, versus 89.45 ± 0.31 PDMS and 69.33 ± 0.68% for vanilla GRPO run from the same SFT checkpoint with the same data, reward and 16-rollout budget, while using fewer response tokens (315 vs. 363).

### Claim Source
Table 12, page 20 (Appendix G.1); same runs as Table 4 IDs 1 and 4, page 9

### Metric
PDMS (NAVSIM v1 closed-loop Predictive Driver Model Score, higher is better) and RouteAcc (% of prompts where the chosen route matches the oracle route, higher is better); also AUC, AvgRegret, average response tokens. ± is std over three evaluation seeds of one fixed trained checkpoint; training-seed variance is not reported.

### Comparison
STEER (uncertainty-aware rollout + cross-route advantage) vs. vanilla GRPO, both starting from the same route-balanced SFT model with identical RL data, reward, rollout budget and hyperparameters

### Falsification Criterion
Retraining both arms under matched conditions gives a STEER PDMS gain over vanilla GRPO that is within the reported evaluation stds (0.31 and 0.25 PDMS) or reversed, or STEER's RouteAcc is not clearly above vanilla GRPO's (gap well below the reported ~12 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x225 at 0x1CBE011E180>

### Image Kind
table

### Caption
Table 12: Matched comparison with vanilla GRPO. Mean ± standard deviation over three evaluation seeds for IDs 1 and 4 of Table 4.

### Arxiv Url
https://arxiv.org/abs/2611.00718

### Openreview Url
https://openreview.net/forum?id=h3f4C9NmLn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.00718

###  Split
train

---

## Paper 959
### Arxiv Id
2611.00871

### Title
ShiftRAG: Bypassing the Textual Bottleneck via Decoupled Learning and Continuous Soft Tokens

### Authors
['Youmin Ko', 'Jihong Jeong', 'Hyunjoon Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Retrieval-augmented generation for multi-hop question answering needs a retriever that separates the few supporting passages from many similar distractors. Decoder-only LLMs turned into text encoders (LLM2Vec, NV-Embed) are strong retrievers, but deep-layer token representations of decoder-only models tend to collapse into a low-dimensional subspace ('rank collapse'), which the authors argue blurs the fine distinctions needed to tell evidence from distractors. The paper proposes a single-backbone RAG system whose retrieval mode is trained with objectives meant to counter this.

### Method
ShiftRAG uses one LLM (Gemma2-9B by default) with two separately trained LoRA adapters. The encoder-mode adapter (r = 16) uses bidirectional attention and mean-pooled embeddings, trained on the E5 retrieval data following LLM2Vec: 1,000 steps of masked next-token prediction warm-up, then 2,000 steps of contrastive training (3,000 total; global batch 16). The contrastive score is a layer-wise gap: for question q and document d, s(q,d) = max over 5 sampled lower layers l of [cos(e_q^L, e_d^L) - cos(e_q^L, e_d^l)], used in an InfoNCE loss with temperature 0.05 over positives and hard negatives (LGC loss). A soft-orthogonality loss (weight 1e-3) penalizes the squared Frobenius distance between the token-level cosine Gram matrix and the identity in the last 4 layers. At inference the final-layer cosine similarity is used for retrieval.

Retrieval is evaluated on the RaLa test configuration: 1,000 questions each for HotpotQA, 2WikiMultihopQA and MuSiQue with document pools of 6-12K passages, scored by Recall@K (K = 2, 5, 10). The decoder mode (soft knowledge tokens and generator LoRA) is not needed for this claim.

### Claim
With Gemma2-9B as backbone, ShiftRAG's encoder mode retrieves better than an LLM2Vec encoder fine-tuned on the same backbone on all three multi-hop benchmarks, e.g. HotpotQA R@2 0.6598 vs. 0.6130, 2WikiMultihopQA R@5 0.7109 vs. 0.6451 and MuSiQue R@2 0.4186 vs. 0.3598, and also beats NV-Embed-v2 (0.6318, 0.6632, 0.3781).

### Claim Source
Table 1, page 7 (full baseline list in Table 10, page 20; loss ablation in Table 3, page 8)

### Metric
Recall@K (higher is better) on 1,000 test questions per dataset; mean of 5 seeds, with only a 'maximum standard deviation ±0.05' stated for the whole table

### Comparison
ShiftRAG encoder mode (LGC + SOA losses) vs. LLM2Vec on the same Gemma2-9B backbone, NV-Embed-v2, OneGen and GritLM

### Falsification Criterion
A Gemma2-9B encoder trained with the ShiftRAG recipe does not exceed an LLM2Vec (plain InfoNCE) Gemma2-9B encoder on R@2 for HotpotQA and MuSiQue by more than the seed-to-seed std, or the ordering reverses on any of the three datasets.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x302 at 0x1CBE011E2A0>

### Image Kind
table

### Caption
Table 1: Retrieval performance. The best and second-best performances are presented in bold and underlined, respectively. LLM2Vec, OneGen, and ShiftRAG use Gemma2-9B as the backbone.

### Arxiv Url
https://arxiv.org/abs/2611.00871

### Openreview Url
https://openreview.net/forum?id=hTSuoFjBpl

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.00871

###  Split
train

---

## Paper 960
### Arxiv Id
2611.01317

### Title
AgentCBO: Causal Belief Routing for Bayesian Optimization under Unknown Graphs

### Authors
['Qiyu Wei', 'Xin Zhang', 'Richard Allmendinger', 'Mauricio A Álvarez']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Causal Bayesian optimization (CBO) chooses which variables to intervene on, and at what values, to minimize a target. It uses a causal graph to restrict the exploration sets (subsets of manipulable variables) and to build do-calculus priors for per-set Gaussian-process surrogates. In practice the graph is rarely known. Existing unknown-graph methods (CEO, GACBO, CBO-U) spend sample budget learning structure that may not matter to the optimizer, and hidden confounders make observational structure learning unreliable.

### Method
AgentCBO keeps a single committed graph that routes a standard CBO loop (CEI acquisition, cost = |S|, epsilon-greedy observe/intervene schedule). Every 5 outer-loop steps a graph-update stack is re-run on the current observational data. A Language-Prior agent (Qwen3.5-35B-A3B served with vLLM, temperature 0.5) elicits pairwise causal beliefs and combines them with the PC algorithm to give a point DAG, a frozen backbone and a set of uncertain residual edge pairs. In the Calib variant, a Calibration agent may edit only residual pairs, and an edit is accepted only if it lowers a statistical structure score (holdout SEM NLL + CI-consistency penalty + sparsity). The Full variant adds a bounded Residual Repair agent (at most 5 edits). A deterministic commit gate (confidence threshold, the target must keep a manipulable ancestor, nSHD on the ancestor subgraph) decides whether the candidate replaces the current graph. On a commit, exploration sets and do-priors are rebuilt and archived interventional data are re-injected.

CompleteGraph (Appendix B.1) is a 7-variable SEM {F, A, B, C, D, E, Y} with two latent confounders U1, U2, manipulable variables {B, D, E}, and target Y to be minimized. Each run starts from 100 observational samples and has a budget of 50 outer-loop steps. The metric is the best Y reached, over 20 seeds.

### Claim
On the CompleteGraph hidden-confounder benchmark (n_obs = 100, T = 50, 20 seeds), AgentCBO-Calib reaches a best objective of -3.57 ± 0.07, versus -1.43 ± 0.55 for CEO, -1.23 ± 0.12 for GACBO, -0.57 ± 0.16 for CBO-U, -2.50 ± 1.21 for AgentCBO-Prior, and -2.48 ± 1.14 for known-graph CBO.

### Claim Source
Table 2, page 9

### Metric
Best objective Y* reached within 50 outer-loop steps (minimization; lower is better), mean ± std over 20 seeds

### Comparison
AgentCBO-Calib (and Full, which gives the same number) vs. unknown-graph CBO baselines (CEO, GACBO, CBO-U), proposal-only AgentCBO-Prior, and the known-graph CBO reference, all on CompleteGraph with the same budget

### Falsification Criterion
Over 20 seeds on CompleteGraph, AgentCBO-Calib's mean best Y* is not clearly below CEO's and GACBO's (for example, it is above -2.5 or within one seed std of the best unknown-graph baseline), or it fails to beat AgentCBO-Prior's mean.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x427 at 0x1CBE011E300>

### Image Kind
table

### Caption
Table 2: Main result matrix. Mean ± standard deviation of best objective Y* reached within 50 outer-loop steps, aggregated across 20 seeds per benchmark–algorithm pair. All benchmarks are minimization tasks. Bold marks the best displayed mean among methods other than the known-graph CBO reference baseline; ties at the displayed precision are bolded together.

### Arxiv Url
https://arxiv.org/abs/2611.01317

### Openreview Url
https://openreview.net/forum?id=5qGuryamh7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.01317

###  Split
train

---
