# NeurIPS 2026 Papers — Batch 102

## Paper 1011
### Arxiv Id
2611.10610

### Title
Efficient LLM Adaptation with Forward-Only Passes

### Authors
['Baichuan Huang', 'Ananth Balashankar', 'Amir Aminifar']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LASER (Sharma et al., 2024) showed that replacing one feed-forward weight matrix of an LLM with a low-rank SVD approximation (keeping only the top singular components) can raise downstream accuracy on some tasks with no training. Finding which matrix and which rank to reduce takes an exhaustive sweep over every layer, both feed-forward matrices and 9 rank fractions, each evaluated on a validation set. LASER-Grad (Sreeram et al., 2025) narrows the search with singular-value gradients but needs backward passes and about twice the memory. This paper proposes ranking matrices using only forward-pass statistics, so the adaptation could run inside an inference server.

### Method
For each feed-forward weight W (W_in and W_out in each of GPT-J's 28 layers), write W = Σ σ_i u_i v_iᵀ so the layer output Y is the sum of rank-1 activations Y^(i) = σ_i (X v_i) ⊗ u_iᵀ. Angle concentration AC(·) is the mean pairwise cosine similarity between the token rows of a matrix (Eq. 2). For the last m SVD components (smallest singular values; m = 50 for GPT-J, m = 20 for Bios Gender and Bios Profession), compute Δ_i = AC(Y^(i)) − AC(Y), and score W by its dispersion −Σ min(Δ_i, 0), averaged over D_subset (100 validation samples). Matrices are ranked by this score and the top j = 10 are kept.

Ours (hierarchical): each of the top-10 matrices is evaluated with 9 retained-rank fractions k ∈ {0.5, 1, 5, 10, 20, 40, 60, 80, 90}% on D_subset, the top-10 (matrix, k) pairs are re-evaluated on D_std (20% of the dataset), and the best one is the final candidate. Accuracy is reported on the remaining 80% of the data. LASER (std) instead evaluates all 28 × 2 × 9 candidates on D_std. 'Speedup' is the ratio of counted forward-pass evaluations in the search (Eq. 7 vs. LASER's L × 2 × 9 × D_std), excluding the test stage, and Mem is an analytic peak-memory estimate (Table 1, Appendix E).

### Claim
On GPT-J-6B, the forward-only search (ours, hierarchical) finds single-matrix rank reductions with accuracy competitive with LASER's exhaustive search and the gradient-based LASER-Grad: average gain over direct inference across 8 datasets of +11.3 points vs. +8.24 for LASER (std) and +10.1 for LASER-Grad (std) (e.g. Bios Gender 70.9 → 97.5 for both ours and LASER, FEVER 50.2 → 58.4 vs. 56.2; but lower than LASER on Bios Profession, 79.1 vs. 82.1), while needing about 36.7× fewer counted search evaluations than LASER (std).

### Claim Source
Table 2, page 5

### Metric
Classification/QA accuracy (%) on the 80% test split, higher is better; single deterministic run, no error bars. Speedup is an analytic ratio of search evaluations relative to LASER (std); Mem is an analytic peak-memory estimate.

### Comparison
Ours (hierarchical) vs. LASER (std) exhaustive search and LASER-Grad (std), and the unmodified GPT-J baseline, on CounterFact, HotPotQA, FEVER, Bios Gender, Bios Profession, TruthfulQA, BigBench Epistemic Reasoning and BigBench WikidataQA

### Falsification Criterion
Re-running the angle-concentration ranking on GPT-J, the top-10 matrices do not contain a candidate that gets close to LASER's exhaustive best (e.g. on Bios Gender the selected rank reduction stays well below 97.5%, or on FEVER below ~56%), or the average accuracy gain of the forward-only result falls clearly below LASER (std)'s +8.24 points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x572 at 0x1CBE0161790>

### Image Kind
table

### Caption
Table 2: GPT-J evaluation with reported accuracy (Acc, %), Speedup, and peak memory (Mem) in Gigabyte (GB). Our approach achieves the best average improvement in Acc and the best average Speedup. Moreover, our approach shows comparable Mem to Baseline and LASER [Sharma et al., 2024], and 1.9× lower Mem to LASER-Grad [Sreeram et al., 2025] due to our forward-only passes.

### Arxiv Url
https://arxiv.org/abs/2611.10610

### Openreview Url
https://openreview.net/forum?id=ux9eaZ3bxm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10610

###  Split
train

---

## Paper 1012
### Arxiv Id
2611.10626

### Title
EndoSCOP-V: A Multi-Turn Video Understanding Evaluation Framework for Multimodal Models in Endoscopy Reporting and Clinical Reasoning

### Authors
['Abhishek Tyagi', 'TANMAY JAIN', 'Vilas Biradar', 'Krithi K Koduri', 'Misba h Masoodi', 'Swetha Rapolu', 'HARDIK RUGHWANI', 'Rachana Kotha', 'Anjan K kaipa', 'Anudeep Katrevula', 'Rakesh Garlapati', 'ANIRUDDHA P SINGH', 'Rajendra Patel', 'Abhay Tyagi', 'SUNDEEP LAKHTAKIA', 'MOHAN RAMCHANDANI', 'RAKESH KALAPALA', 'NAGESHWAR REDDY']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Gastrointestinal endoscopy reports are built from a chain of dependent judgments made over video: whether a disease is present, where it is, what it looks like, how severe it is, and what intervention it needs. Existing multimodal endoscopy benchmarks are mostly single images, single turns and single pathologies, so they do not measure whether large multimodal models (LMMs) can do this multi-step structured reporting on real procedure video. EndoSCOP-V provides 1,307 real EGD and colonoscopy clips (mean ~174 s, mostly 1080p) from one hospital, with multi-turn questions derived deterministically from clinician-filled structured EHR reports covering 54 WEO MST 3.0 diseases.

### Method
Each case becomes a multi-turn dialogue of multiple-choice, binary or multi-select questions (20,274 in total; 9 tasks, 30 sub-tasks) instantiated from 1,033 clinician-reviewed templates and the clinician-filled EHR report. Evaluation uses 'oracle forcing' with Markovian context pruning: each turn is posed with the gold answer to its parent question (or the disease name) given as a prefix, so every turn is graded independently of the model's own earlier errors. Phase 1 (disease identification) has no prefixes; later phases reveal the disease.

All models get a fixed system prompt ('an expert gastroenterologist and endoscopist reviewing a {procedure_type} video'), uniformly sampled frames with frame numbers overlaid (100 frames for Qwen and MedGemma models, 16 for Hulu-Med and ColonR1), and never the clinician keyframe; they must answer in a JSON schema with a regex fallback, and unparseable answers score 0. The primary metric is strict exact-match accuracy; 'NDR' excludes the 3,213 format-trivial Disease-Rejection (DI-R) yes/no items.

### Claim
On the full 20,274-question EndoSCOP-V benchmark, the generalist Qwen3.6-27B reaches 59.8% strict overall / 53.4% strict NDR accuracy, above the strongest medical-tuned models Hulu-Med-32B (55.0% / 46.9%) and MedGemma-27B (51.6% / 43.0%), with the paper's stated 95% CIs under ±1 pp on Set-A overall accuracy; all remain far below the 77.9% clinician panel (measured on a different question subset, Set B).

### Claim Source
Table 3, page 8

### Metric
Strict exact-match accuracy (%) on all questions (Strict Overall) and excluding the 3,213 DI-R items (Strict NDR), higher is better. Table cells carry no ±; the caption states 95% CIs are under ±1 pp on Set-A overall accuracy (±2.1 pp Set B, ±~10 pp Set C) without saying how they are computed, and gives no separate CI for NDR. No seeds or repeated runs are reported.

### Comparison
Qwen3.6-27B (generalist, 100 frames) vs. Hulu-Med-32B (medical-tuned, 16 frames) and MedGemma-27B (medical-tuned, 100 frames) on the same questions and protocol

### Falsification Criterion
Re-running the released evaluation pipeline on the full benchmark, Qwen3.6-27B's strict overall accuracy is not more than ~2 pp above Hulu-Med-32B's and MedGemma-27B's (or its strict NDR not more than ~2 pp above theirs), or Qwen3.6-27B's score differs from 59.8% by more than ~2 pp.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x766 at 0x1CBE0161880>

### Image Kind
table

### Caption
Table 3: Accuracy (%). Best per column in bold. † ColonR1 is scored on its eligibility-filtered subset (9,897 questions across 668 cases from the 28 disease classes it was trained for). 95% CIs are under ±1 pp on Set-A overall accuracy, ±2.1 pp on Set B and ±∼10 pp on Set-C cells.

### Arxiv Url
https://arxiv.org/abs/2611.10626

### Openreview Url
https://openreview.net/forum?id=yeEUbJaub1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10626

###  Split
train

---

## Paper 1013
### Arxiv Id
2611.10657

### Title
MMGraph-Agent: Agentic Multimodal RAG via Cache-Inspired Multimodal Knowledge HyperGraphs

### Authors
['Haoran Luo', 'Ziyue Zhu', 'Shangyang Wu', 'Linhao Luo', 'Yikai Guo', 'Qika Lin', 'Fangzhi Xu', 'Jiapu Wang', 'Xiaobao Wu', 'Yifan Zhu', 'Anh Tuan Luu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multimodal retrieval-augmented generation (RAG) answers questions by retrieving evidence from documents that mix text, images, tables and charts, or from the web. Graph-based organizers such as GraphRAG or RAG-Anything use paid LLM calls to extract entities and relations, which is expensive. Agentic RL retrievers such as Search-R1 and MMSearch-R1 run several retrieval rounds, and the growing context can overflow the model's window. Offline private corpora and the live web are usually handled by separate systems. The paper asks whether a cheap hypergraph index plus a bounded-context RL agent can beat these baselines on multimodal QA.

### Method
MMGraph-Agent builds a multimodal knowledge hypergraph with no LLM calls. A rule-based parser splits documents into spaCy sentences and image units. spaCy NER extracts entities from each sentence, and all entities in one sentence form an n-ary hyperedge that carries the sentence as its payload. Entities, hyperedges and images are embedded with a frozen CLIP-ViT-L/14 encoder (D=768) into flat FAISS inner-product indices. At query time a two-tier cache is used: L2 holds the full hypergraph, and a per-trajectory L1 cache accumulates retrieved evidence and serves the Top-C (C=5) items. Each evidence block is truncated to 1,200 words and condensed into a digest of about 300 words, and the prompt is capped at 5,000 tokens.

The policy is Qwen2.5-VL-3B. It emits <text_search>, <search><img></search> (Google Lens) or <answer> actions and is trained with GRPO (G=8, eps=0.2, KL 1e-3, lr 2e-6, 75 steps) on 600 in-domain examples with web search disabled. The reward is token-level F1 times a concave call-count bonus, minus a format penalty. Baselines (Qwen2.5-VL-3B backbone, labelled Qwen2.5-3B in the table, or GPT-4.1-mini): NaiveGen (no retrieval), StdMMRAG (flat CLIP top-5 retrieval over 300-token chunks and images of the same corpus), SFT and GRPO on the same 600 examples (no retrieval), RAG-Anything (GPT-4o-built graph over the corpus, GPT-4.1-mini answerer) and MMSearch-R1 (GRPO web-search agent; in Knowledge-Only it answers via web search because it has no offline hypergraph). Retrieval-based methods share the CLIP embedder and rollout prompt. The metric is token-level F1 on a 640-item evaluation pool (16-32 items per dataset), averaged over three sampled runs at temperature 1.0.

### Claim
In the Knowledge-Only regime, MMGraph-Agent-3B beats the best of 8 matched baselines on DocBench (33.05 ± 4.4 vs. 22.39 ± 1.4 F1, MMSearch-R1), MMLongBench-Doc (20.64 ± 2.3 vs. 11.08 ± 1.1, MMSearch-R1) and NQ (24.42 ± 2.9 vs. 10.99 ± 1.1, RAG-Anything with GPT-4.1-mini).

### Claim Source
Table 3, page 6

### Metric
Token-level F1 (%) against the gold answer, higher is better; ± is the std over three sampled evaluation runs (temperature 1.0) on the same fixed 16-32 items per dataset, not over training seeds

### Comparison
MMGraph-Agent-3B (Qwen2.5-VL-3B, GRPO-trained, retrieving from the per-dataset hypergraph) vs. NaiveGen, StdMMRAG, SFT, GRPO, RAG-Anything and MMSearch-R1 on the same evaluation items; StdMMRAG and RAG-Anything index the same corpus, MMSearch-R1 answers Knowledge-Only questions via web search, and NaiveGen/SFT/GRPO retrieve nothing

### Falsification Criterion
On DocBench, MMLongBench-Doc or NQ, the reproduced MMGraph-Agent-3B F1 is within the run-to-run std of the strongest baseline (MMSearch-R1 or RAG-Anything), or below it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x788 at 0x1CBE0161970>

### Image Kind
table

### Caption
Table 3: Main results on 23 multimodal QA datasets in Knowledge-Only, WebSearch-Only, and Knowledge+WebSearch. Token-level F1 (%) with std. over three runs; bold marks the best per row, † flags out-of-distribution (OOD) rows, and green is the gain over the second-best baseline.

### Arxiv Url
https://arxiv.org/abs/2611.10657

### Openreview Url
https://openreview.net/forum?id=0Lgq7QzSCm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10657

###  Split
train

---

## Paper 1014
### Arxiv Id
2611.10683

### Title
TransMem: Transition-Aware Retrieval for Evolving Personal Memory

### Authors
['Shigeng Chen', 'Linhao Luo', 'Changlong Shi', 'Zhangchi Qiu', 'Shirui Pan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Personal assistants that remember users over long periods must handle preferences that change: a user who once liked quick solo workouts may later prefer group hikes. Retrieval-augmented and structured-memory systems (RAG, Zep, A-Mem, Mem0, LightMem) can surface relevant facts, but they return isolated snippets. Stale and current preferences can then appear side by side, and the model has to infer which one superseded the other. The question is whether storing the preference update itself as a retrievable unit improves question answering over long, topic-interleaved user histories.

### Method
Construction (offline, per user): each message is routed by embedding similarity to a topic summary (macro gate, tau_macro = 0.65) and by entity overlap with that topic (micro gate, tau_micro = 0.25). Messages that are topically similar but have low entity overlap ('EVOLVE') go into a buffer. Once the buffer holds kappa = 5 messages, an LLM shift detector compares it with the top-10 retrieved historical facts and outputs shift events (old state, new state, type, rationale, valid time). Each event's old and new states are grounded to existing entity nodes (cosine >= 0.5 with BGE-M3 embeddings) and stored as a directed intra- or inter-topic transition edge carrying the record text. All messages are also ingested as normal facts in a Graphiti-based graph.

Retrieval (online): take the top-k normal facts by query similarity as factual anchors (k = 110 for Qwen3.5-27B at 128k). Then run a beam search (B = 3, at most 6 hops) over transition edges adjacent to the anchors' endpoints. Each candidate is scored by cosine against a trajectory state that starts at the query embedding and is updated as C <- gamma*C + (1-gamma)*E(edge), with gamma = 0.6 for 27B. A candidate is accepted if its score is >= 0.40 and has dropped by no more than 0.10 from the previous hop. The context is the factual anchors plus the accepted transition records, and the same backbone (Qwen3.5-27B) does both construction and answering. Baselines (NaiveRAG, RF-Mem, Zep, A-Mem, Mem0 graph variant, LightMem) are reproduced from open-source releases with the same backbone.

### Claim
On PersonaMem in the 128k-token regime (55 user cases, 2,161 quality-filtered four-option questions) with Qwen3.5-27B as the backbone, TransMem reaches 64.69% overall accuracy, ahead of every reproduced memory baseline. The best baseline, A-Mem, scores 61.64% (+3.05 pp), followed by Mem0 at 60.85% and Zep at 60.30%.

### Claim Source
Table 2, page 6

### Metric
Overall multiple-choice accuracy (%), question-weighted across 7 categories, higher is better; single run, no error bars or seeds reported

### Comparison
TransMem vs. ZeroMem, NaiveRAG, RF-Mem, Zep, A-Mem, Mem0, LightMem, all with Qwen3.5-27B for memory construction and answering, on the same filtered PersonaMem-128k evaluation set

### Falsification Criterion
A reproduction on PersonaMem-128k with Qwen3.5-27B in which TransMem's overall accuracy does not exceed A-Mem's (or that of another reproduced baseline), or exceeds it by well under the reported 3 pp, would count against the claim.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x588 at 0x1CBE0161A90>

### Image Kind
table

### Caption
Table 2: PersonaMem results in the 128k context regime. Best results in bold; second-best underlined.

### Arxiv Url
https://arxiv.org/abs/2611.10683

### Openreview Url
https://openreview.net/forum?id=q1I1T0tsdw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10683

###  Split
train

---

## Paper 1015
### Arxiv Id
2611.10694

### Title
Perception, Not Reasoning, Limits Visual Theory of Mind

### Authors
['Mohamed Rayan Barhdadi', 'Syed Talal Wasim', 'Jürgen Gall', 'Erchin Serpedin', 'HASAN KURBAN']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Vision-language models pass text-based false-belief (Sally-Anne style) probes at near-human levels but lose 20 or more percentage points when the same story is shown as images. The usual reading is that VLMs lack belief-reasoning machinery. This paper argues the gap is mainly perceptual: models fail to extract structured scene state (who is where, who was present when an object moved) from pixels, and given that state as text alongside the image, their reasoning is largely intact.

### Method
Abstract 2D stimuli are multi-panel images (200x200 px per panel, 4-6 panels, no embedded text) of geometric 'characters' and objects, generated with PIL from 10 false-belief templates (Sally-Anne search/belief, reality-belief, knowledge access, unexpected contents, two rooms, perspective divergence, second-order belief) with 50 seeded variants each, 500 probes. Each probe is asked under several conditions with the question held fixed: A = image only; Bp = image plus a programmatically generated panel-by-panel narration of entities, positions and observable cross-frame events that never states that an agent did not observe something; Bf = Bp plus explicit visibility/absence statements (for the second-order template it also states the resulting first-order belief); C = text narration only. Controls on Bp: B_identity (per-panel entity lists only), B_static (+ per-panel positions, no events), and length-matched corruptions D_mismatch (another variant's Bp scaffold), D_noise (30% of names replaced), D_shuffled (panel sentences reordered).

Seven VLMs (GPT-4o, Gemini 2.5 Pro, Claude Sonnet 4, Qwen2.5-VL-72B, Llama 4 Maverick, GPT-4.1-mini, Ministral-8B) are queried via OpenRouter with temperature 0, max 200 output tokens, single turn. Answers are graded deterministically (lowercase, prefix/alias match, no partial credit). Accuracy is reported as the 7-model mean over 500 probes; condition comparisons use McNemar's test on the 3,500 matched (model, probe) pairs with Bonferroni correction.

### Claim
On the 500 abstract-panel false-belief probes, adding the correct perceptual-grade scaffold Bp raises 7-model mean accuracy from 73.9% (image only) to 88.8% (+14.9 pp), whereas a length-matched scaffold taken from another probe variant (D_mismatch) gives only 74.7% (+0.8 pp, not significant) and noise/shuffle corruptions give at most 80.6%.

### Claim Source
Table 6, page 9 (per-model A/Bp/Bf/C in Table 3, page 7; per-model corruption results in Table S9, page 27)

### Metric
Accuracy (%) on 500 Stage 3 probes, averaged over 7 models, higher is better; no ± reported in the table; significance by McNemar on 3,500 paired (model, probe) observations (Bp vs A p ≈ 4e-63; D_mismatch vs A p = .38; D_noise and D_shuffled p < 1e-8)

### Comparison
Image + perceptual-grade scaffold (Bp) vs. image only (A) vs. image + length-matched corrupted scaffolds (D_mismatch, D_noise, D_shuffled), same models and probes

### Falsification Criterion
Re-running Stage 3 with the released generator, the Bp gain over A is small (e.g. under ~7 pp in the 7-model mean, or absent for most models), or a length-matched corrupted scaffold (especially D_mismatch) recovers a similar share of the gain as the correct Bp scaffold.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=561x469 at 0x1CBE0161B80>

### Image Kind
table

### Caption
Table 6: Scaffold-content ladder and corruption controls on Stage 3 (7 models × 500 probes). No rung below Bf states a belief. † Six models; ∆ vs. their A (77.2).

### Arxiv Url
https://arxiv.org/abs/2611.10694

### Openreview Url
https://openreview.net/forum?id=wcIvtqkhgL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10694

###  Split
train

---

## Paper 1016
### Arxiv Id
2611.10720

### Title
Locating and Repairing Domain Shift in VLM Trajectory Planning

### Authors
['Zhihong Cui', 'Hengyu Liu', 'Michael A. Riegler', 'Guandong Xu', 'Amir Taherkordi', 'Tor Skeie']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Vision-language models (VLMs) fine-tuned as end-to-end driving planners get much worse when deployed in a city they were not trained on: a planner trained in Boston and run in Singapore has a much larger trajectory error. Standard unsupervised domain adaptation applies one objective uniformly across all layers (feature alignment such as MMD or DANN, or LoRA everywhere). Locate-then-edit methods such as ROME change a single site. The paper argues that cross-city shift is instead structured by modality (image vs. text tokens) and by layer, and that adaptation should be applied only where the shift is causally located.

### Method
Each VLM (LFM2-VL-1.6B, Qwen2-VL-2B, PaliGemma2-3B) is first LoRA fine-tuned on the source city (nuScenes Boston-Seaport) to predict 6 future waypoints (3 s at 2 Hz) from three consecutive front-camera frames, with the numerical ego-state text removed so the model actually uses the images. The Causal Importance Score (CIS) is computed by activation patching on N=100 scene-matched source/target pairs (matched on ego speed, following distance and lead velocity). For each layer l and modality m, the target's modality-m hidden-state rows at layer l are overwritten with the source's, and CIS is the mean per-waypoint L2 displacement of the predicted trajectory. Thresholding the image and text CIS curves at their elbows splits the layers into an align zone (high image CIS), a tune zone (high text CIS) and a freeze zone. On nuScenes these are {0,1}/{2-9}/{10-15} for LFM2-VL, {0-3}/{4-10}/{11-27} for Qwen2-VL and {0-24}/none/{25} for PaliGemma2.

CIS-Guided Selective Repair (CISR) then trains for 1 epoch with loss L_task + 0.5 * L_MMD. Layers in the align zone get attention-only rank-16 LoRA driven by a multi-scale RBF MMD between source and unlabelled-target mean-pooled image-token features. Layers in the tune zone get rank-16 LoRA on all projections, driven by the source trajectory loss. Layers in the freeze zone get no adapter. The ablation 'DPA-partition' keeps the same CISR operators but derives the zones from domain-probing accuracy (a per-layer domain-classification probe) instead of CIS; 'w/o CIS' uses a random partition. The metric is the cross-domain gap Delta_ADE = ADE(target Singapore) - ADE(source Boston).

### Claim
On nuScenes Boston-Seaport to Singapore, CISR with the CIS-derived layer partition gets a cross-city gap Delta_ADE of 2.3687 / 2.6287 / 2.4521 m on LFM2-VL / Qwen2-VL / PaliGemma2. With the same operators on a DPA-probing partition the gap is 2.6742 / 2.8643 / 2.7234 m (0.24-0.31 m worse), and with a random partition it is 2.7259 / 2.9851 / 2.8523 m.

### Claim Source
Table 4, page 10

### Metric
Delta_ADE in metres (target ADE minus source ADE; lower is better). Table 4 gives no error bars. The paper says all numbers are averaged over five seeds, and Table 9 reports a five-seed std of about ±0.024 m for Delta_ADE in a related setting (LFM2, zero-shot on AV2).

### Comparison
MoLaRx (CIS partition + CISR operators) vs. the same CISR operators on a DPA-derived partition and on a random partition, with identical VLM, data and training budget

### Falsification Criterion
On LFM2-VL (the cheapest model), the DPA-derived or random partition gets a Delta_ADE within about 0.05 m (2 seed stds) of the CIS partition, or lower than it, when averaged over seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=572x338 at 0x1CBE0161C70>

### Image Kind
table

### Caption
Table 4: Ablation Delta_ADE (lower is better, m) on nuScenes.

### Arxiv Url
https://arxiv.org/abs/2611.10720

### Openreview Url
https://openreview.net/forum?id=0YmshH9KfL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10720

###  Split
train

---

## Paper 1017
### Arxiv Id
2611.10838

### Title
Learning Biological Hierarchies in Single-Cell Foundation Models

### Authors
['Xiangyu Guo', 'Ricardo Henao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Single-cell foundation models (Geneformer, scGPT, scCello, SCimilarity, CellPLM) learn cell embeddings from large scRNA-seq corpora. Cell types are organized in the Cell Ontology, a hierarchy of 'is a subtype of' relations, but most models ignore it or use it only for local contrastive pairs. An embedding whose geometry matches the ontology hierarchy would be easier to interpret and could help with fine-grained or unseen cell types. Standard clustering metrics (scIB) reward tight, well-mixed clusters but do not check whether distances between cell types follow their biological relationships.

### Method
scOntoFM is a 6-layer, 256-dimensional Geneformer-style BERT encoder trained on about 27.5M human 10x cells from 234 CZ CELLxGENE datasets (566 cell types). Its input is a rank-value-encoded sequence of up to 2,000 gene tokens, and the cell embedding is the [CLS] output. The loss is MLM plus two ontology terms built from the normalized Lowest Common Ancestor (LCA) distance between cell types in the Cell Ontology graph. The first is a triplet loss on offline-sampled triplets: positives come preferably from other datasets with the same type, and negatives come from the 50 closest non-lineage types. Its margin is epsilon + (1 - LCA distance) + anchor depth. The second is a rank-order alignment loss, 1 minus the mean row-wise soft-rank Spearman correlation between in-batch embedding cosine distances and LCA distances. Both loss weights are 1.

Evaluation is zero-shot: frozen embeddings on nine held-out datasets (HIHA blood, heart, pancreas, lung, liver, breast TNBC, kidney, adipose, bone marrow). scGraph-LCA computes a trimmed-mean (alpha = 0.2) centroid per cell type, takes Euclidean distances between centroids, and correlates each row of that matrix with the matching row of the ontology LCA distance matrix. Results are reported as Spearman, Kendall's tau and Pearson. Baselines are the public checkpoints of Geneformer-V1-10M, scGPT whole-human, scCello-zeroshot, CellPLM 20230926_85M and SCimilarity v1.1, all evaluated the same way.

### Claim
In zero-shot embedding on nine held-out tissue datasets, scOntoFM's mean scGraph-LCA (Spearman) is 0.6112, higher than SCimilarity (0.5611), scCello (0.4656), CellPLM (0.4547), Geneformer (0.4490) and scGPT (0.4143), and higher than SCimilarity on 7 of the 9 datasets.

### Claim Source
Table 18, page 39 (Appendix; summarized in Figure 3 right, page 8)

### Metric
scGraph-LCA Spearman correlation between the cell-type-centroid embedding distance matrix and the Cell Ontology LCA distance matrix (higher is better), averaged over 9 datasets; Kendall's tau and Pearson variants also reported. No error bars or seeds (single deterministic evaluation of each pretrained checkpoint).

### Comparison
scOntoFM vs. Geneformer, scGPT, scCello, CellPLM and SCimilarity pretrained checkpoints, same datasets and same metric code

### Falsification Criterion
With the released scOntoFM checkpoint and the public baseline checkpoints, the recomputed mean scGraph-LCA (Spearman) over the nine datasets is not higher than SCimilarity's, or the gap to SCimilarity falls to roughly zero (e.g. below 0.02).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x255 at 0x1CBE0161D90>

### Image Kind
table

### Caption
Table 18: Dataset-wise comparison of zero-shot clustering scGraph-LCA metric under Spearman, Kendall's tau, and Pearson correlation. Best result per dataset and per metric is shown in bold.

### Arxiv Url
https://arxiv.org/abs/2611.10838

### Openreview Url
https://openreview.net/forum?id=bbkLH5srxD

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10838

###  Split
train

---

## Paper 1018
### Arxiv Id
2611.10840

### Title
Simple Test-Time Refinement for Plot-to-Code Generation via Visual-Code Diagnostics

### Authors
['Peiming Guo', 'Jinpeng Huang', 'Yangbin Sun', 'GaoXiong Cao', 'Ensheng Shi', 'Yuchi Ma', 'Yu Zhang', 'Meishan Zhang', 'Baotian Hu', 'Min zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Plot-to-code generation asks a multimodal LLM to write a Matplotlib program that reproduces a given chart image. One-pass generation often gets data, styling or layout wrong, and the usual test-time fixes (best-of-N sampling, self-debugging, multi-agent critique) either regenerate the whole program or give coarse feedback that does not say what is wrong or where in the code. The paper asks whether a small, trained verifier that names the error type and points at the faulty code lines can drive cheaper and more effective iterative repair.

### Method
The verifier is Qwen3-VL-2B-Instruct. It takes the reference chart, the rendered chart and the generated code, and outputs an error category (data error, local style error, global style error; compiler errors are caught by execution) plus the code with TODO comments inserted near the suspected lines. Training data come from 1,000 correct chart-code pairs in Chart2Code-160K: GPT-4o mutates each program three times (one per error type), pairs of variants are rendered, and a line-level Levenshtein alignment marks the edited regions, giving 12,000 examples. The verifier is trained with SFT (6,000 samples, 2 epochs) and then GRPO (5,000 samples, 3 epochs) with reward = Jaccard(predicted, gold error types) + Jaccard(predicted, gold (line, action, span) tuples).

At test time the generator writes code, it is rendered, the verifier diagnoses it, and the generator writes a localized patch that is merged back; this repeats N = 5 times. Baselines with the same generator are vanilla one-pass, Best-of-N, Self-debug, a multi-agent (METAL-style) refinement with all agents using the generator's backbone, and the same refinement loop driven by untrained Qwen3-VL-2B or Qwen3-VL-32B verifiers. Metrics follow ChartMimic: execution rate E, F1 scores for text, layout, type and color, their average L, and a GPT-4o high-level score H.

### Claim
With Qwen3-VL-8B-Instruct as the generator on ChartMimic, refinement guided by the RL-trained 2B verifier reaches L = 73.4 (E = 90.0), above the untrained Qwen3-VL-32B verifier (70.9), multi-agent refinement (70.3), Self-debug (67.6), Best-of-N (66.9) and one-pass generation (66.2).

### Claim Source
Table 1, page 6

### Metric
L = average of text, layout, type and color F1 scores between generated and reference charts (higher is better), in percent; E = execution success rate. Single runs, no error bars or seeds reported.

### Comparison
Ours-RL-2B verifier-guided refinement vs. Vanilla, Best-of-N, Self-debug, Multi-agent, and refinement with untrained Qwen3-VL-2B / Qwen3-VL-32B verifiers, all with the same Qwen3-VL-8B-Instruct generator and 5 refinement iterations

### Falsification Criterion
On ChartMimic with Qwen3-VL-8B-Instruct as generator, the RL-trained 2B verifier's L score fails to exceed the untrained Qwen3-VL-32B verifier and the multi-agent baseline by more than ~1 point, or does not beat Self-debug and Best-of-N.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x922 at 0x1CBE0161EB0>

### Image Kind
table

### Caption
Table 1: Main results of plot-to-code generation across different generators, visual-code diagnostic verifiers, and test-time scaling methods. Vanilla represents one-pass generation.

### Arxiv Url
https://arxiv.org/abs/2611.10840

### Openreview Url
https://openreview.net/forum?id=rywd4Tm9jn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10840

###  Split
train

---

## Paper 1019
### Arxiv Id
2611.10858

### Title
Beyond Bit Matching: Orthogonal Watermarks for Collusion-Resistant Image Fingerprinting

### Authors
['Zhakshylyk Nurlanov', 'Tobias Weißberg', 'Florian Bernard']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multi-user image fingerprinting gives each recipient of an image a copy marked with a user-specific watermark, so a leaked copy can be traced back to its owner. A simple and strong attack is averaging collusion: several recipients average their differently marked copies, which weakens each individual mark. Most neural watermarks decode a discrete bit string, and averaging pushes the decoded bits toward ambiguity, so no single colluder's ID can be recovered cleanly. Classical spread-spectrum watermarks use continuous correlation scores that survive averaging better, but they break under geometric edits such as rotation or cropping.

### Method
VectorMark maps each user's 100-bit key to a near-orthogonal unit vector in D = 1024 dimensions (random binary linear code, mapped to +/-1, then a fixed random rotation). A U-Net encoder (~3M parameters) embeds this vector as a JND-masked additive residual, and a U-Net extractor (~3M parameters) recovers a 1024-d vector. The extractor output is centered by subtracting the mean extraction on held-out unwatermarked images and then normalized. Detection returns every registered key whose cosine similarity with the extracted direction exceeds a threshold set analytically from the shifted-Beta null of random cosines (tau ~= 0.148 for per-key FPR 1e-6 at D = 1024). Training on MS-COCO 2014 train (256x256 crops, 280k steps, 1x H200 for ~25 h) uses image MSE, a cosine loss and a codeword hinge loss, plus, in a curriculum of phases, a collusion loss that makes the average of K marked images behave like embedding the normalized average key.

Evaluation uses 1,000 MS-COCO 2014 validation images, with the residual upscaled to 512x512. For a K-user averaging attack, K differently keyed copies of the same image are averaged pixelwise; a trial counts as a success only if all K colluders are detected (strict all-colluder TPR) at per-key FPR = 1e-6. Baselines use official checkpoints: continuous spread-spectrum methods (SS-DCT, SS-DFT, SS-FM) are scored by cosine/correlation with a validated or fitted null threshold, and binary-payload methods (VINE, TrustMark, StegaStamp, MaskWM, MBRS, HiDDeN, RivaGAN, DWT-DCT, DWT-DCT-SVD) by bit agreement with a binomial-null threshold.

### Claim
On 1,000 MS-COCO val images at per-key FPR 1e-6, VectorMark's strict all-colluder TPR under K-user averaging is 1.00 at K=5 and 0.996 at K=10, versus at most 0.945 (K=5) and 0.171 (K=10) for any baseline (SS-DFT), while keeping 0.985 single-key TPR under geometric transforms, where every baseline is at or below 0.491.

### Claim Source
Table 1, page 6

### Metric
Strict all-colluder TPR (fraction of trials where all K colluders exceed the per-key FPR = 1e-6 threshold; higher is better) under pixelwise averaging; single-key TPR macro-averaged over 30 geometric transforms. No error bars or seeds reported (single training seed 42, single evaluation seed).

### Comparison
VectorMark vs. 3 continuous spread-spectrum baselines (SS-DCT, SS-DFT, SS-FM) and 9 binary-payload neural/classical watermarks (VINE, TrustMark, StegaStamp, MaskWM, MBRS, HiDDeN, RivaGAN, DWT-DCT, DWT-DCT-SVD), all evaluated on the same images, resolution and FPR.

### Falsification Criterion
With the released VectorMark model, strict all-colluder TPR at K=10 under averaging on MS-COCO val falls well below ~0.95 (e.g. under 0.8), or a baseline such as SS-DFT reaches comparable K=10 TPR, or VectorMark's geometric single-key TPR falls to the level of the best baseline (~0.5).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x655 at 0x1CBE0161F10>

### Image Kind
table

### Caption
Table 1: MS-COCO detection and collusion attribution. We compare VectorMark with continuous-key and binary-key baselines at per-key FPR = 10^-6. Robustness columns report single-key TPR on clean, photometric, and geometric transformations. Collusion columns report strict all-colluder TPR under K-user averaging attacks. VectorMark is the only evaluated method that combines high geometric robustness with near-perfect strict all-colluder attribution up to K = 10.

### Arxiv Url
https://arxiv.org/abs/2611.10858

### Openreview Url
https://openreview.net/forum?id=wwfGrsZBIz

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10858

###  Split
train

---

## Paper 1020
### Arxiv Id
2611.10860

### Title
Structurally Separated DAG Learning with Multi-Scale Normalized Closure

### Authors
['Shuai Feng', 'Hao Yan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Continuous DAG learning methods such as NOTEARS and DAGMA learn a weighted adjacency matrix by gradient descent and enforce acyclicity through one scalar penalty (a trace exponential, a polynomial, or a log-determinant). These penalties sum weighted closed walks, so the signal from a long cycle shrinks with its length, and short or large-magnitude cycles dominate the gradient. The paper argues that exposing per-pair, length-normalized reachability scores and penalizing cycles node by node gives a stronger and more even push against cycles, and that this improves structure recovery on denser graphs.

### Method
The linear model factorizes the adjacency as A = (β tanh(M) ⊙ σ(Z/τg)) with zero diagonal, i.e. a bounded signed-magnitude part times a structural gate G in (0,1). The objective is the DAGMA objective on A (least-squares score, ℓ1 penalty, log-det barrier h_s(A) = d log s − log det(sI − A⊙A)) plus a cycle loss on G. That loss runs a soft max-plus 'repeated squaring' scan on log G for K = ⌈log2 d⌉ rounds (U(k+1) = U(k) ∨ U(k)⊗U(k), log-sum-exp at temperature τc = 0.1), so U(K)_vv scores the strongest closed walk through v. Each diagonal entry is divided by the length budget 2^K, and the loss is L_cyc = (1/d) Σ_v softplus(U(K)_vv / 2^K). No pairwise cues are used in the benchmark.

Data: Erdős–Rényi DAGs with d = 100 nodes and s0 = ER·d edges, 5 independent datasets per setting, n = 10,000 samples, edge weights from Unif([−1.5,−0.5] ∪ [0.5,1.5]), Gaussian noise σ = 0.6, and no standardization. SMNC uses Adam (lr 5e-3), β = 5, 5 stages with s = 1.0, 0.9, 0.8, 0.7, 0.6, μ_init = 10, μ_cycle = 0.1 (×0.1 per stage, cycle term every second step), λ1 = 1e-2 and 10k or 20k inner steps per stage, with the magnitude threshold at 0.1 (some datasets use other values, see Appendix D.2). DAGMA (the authors' DagmaLinear) uses its default λ1 = 0.03, lr 3e-4 and threshold 0.3, but 90k total steps instead of its default 180k. The metric is directed edgewise SHD (dSHD; a reversed edge counts as 2) on the thresholded (RAW) output.

### Claim
On cue-free linear Gaussian ER-6 graphs with d = 100 (n = 10,000, 5 datasets), bounded WG + SMNC reaches RAW dSHD 20.80 ± 15.01 vs. 88.20 ± 47.33 for DAGMA (F1-dir 0.98 vs. 0.93); at ER = 2 the two are tied (2.20 vs. 2.00).

### Claim Source
Table 1, page 9 (full baseline set in Table 7, page 28)

### Metric
Directed edgewise SHD on the thresholded learned adjacency (lower is better), plus directed F1; ± is the sample standard deviation over 5 independently generated datasets

### Comparison
Bounded WG + SMNC (linear) vs. DAGMA on the same 5 synthetic datasets per setting; DAGMA run with its default hyperparameters at a reduced iteration budget

### Falsification Criterion
On linear Gaussian ER-6, d = 100 data generated as described, SMNC's mean RAW dSHD is not lower than DAGMA's by more than DAGMA's std over 5+ datasets (e.g. DAGMA run at its full default budget reaches mean dSHD below ~40, or SMNC's mean exceeds ~60).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x311 at 0x1CBE01620F0>

### Image Kind
table

### Caption
Table 1: Cue-free RAW results at d = 100. Each cell reports mean ± sample standard deviation over 5 datasets.

### Arxiv Url
https://arxiv.org/abs/2611.10860

### Openreview Url
https://openreview.net/forum?id=fdrWS3wvpv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10860

###  Split
train

---
