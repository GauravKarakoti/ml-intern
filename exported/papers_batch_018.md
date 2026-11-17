# NeurIPS 2026 Papers — Batch 18

## Paper 171
### Arxiv Id
2602.14917

### Title
BFS-PO: Best-First Search for Large Reasoning Models

### Authors
['Fiorenzo Parascandolo', 'Wenhui Tan', 'Enver Sangineto', 'Xiaoyi Yu', 'Ruihua Song', 'Rita Cucchiara']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Large reasoning models trained with RL algorithms such as GRPO and DAPO tend to produce very long chains of thought ('overthinking'), which raises inference cost. Common fixes, such as SFT on compressed CoTs, budget forcing, or length penalties, usually shorten the outputs but lose accuracy relative to the base model. The paper asks whether changing how RL explores the solution space, rather than the reward, can shorten reasoning without hurting accuracy.

### Method
BFS-PO replaces DAPO's G independent samples per question with a small search tree. After an initial group of samples, it selects the shortest correct completion, finds the token in it with the highest predictive entropy (not used before as a backtracking point), and samples a new group of completions conditioned on the question plus that prefix. This is repeated K = 3 times, so N = (K+1)·G_B completions are generated per question, matching DAPO's G_D = 32. Leaf rewards are DAPO's correctness reward plus the soft overlong penalty. Internal-node rewards average their children, and token-level advantages are normalized by the mean/std of leaf rewards. The DAPO clipped objective is used (eps_l = 0.2, eps_h = 0.28). Inference is ordinary single-chain sampling.

In the in-domain (ID) protocol from TokenSkip, models are trained on the GSM8K train split and tested on the GSM8K test split with greedy decoding and a 512-token budget. Training uses TRL with LoRA (r = 8, alpha = 16), AdamW lr 1e-6, and a generation batch of 2048. For the 3B models, both BFS-PO and DAPO get a 24-hour budget on 4 A100s, and the checkpoint with the highest AES is selected. Metrics are average output length in tokens (including the answer), accuracy, and AES (a combined length/accuracy score relative to zero-shot).

### Claim
On GSM8K (in-domain protocol, greedy decoding, 512-token budget), BFS-PO fine-tuning of Llama3.2-3B-Instruct gives an average output length of 151 tokens vs. 200 for DAPO under the same budget (-25%) with equal accuracy (85.8 vs. 85.6). The same direction holds on all 5 base models (5-model average 173 vs. 225 tokens, accuracy 89.9 vs. 90.0).

### Claim Source
Table 2, page 8 (Llama3.2-3B numbers repeated in Table 1 ablation, page 8)

### Metric
Average output length in tokens (lower is better) and accuracy % (higher is better) on the GSM8K test set; AES (higher is better). Single training run, deterministic greedy evaluation; no error bars reported.

### Comparison
BFS-PO (K=3) vs. DAPO (the authors' reproduction, same length penalty, hyperparameters and training-time budget) on the same base model; TreeRL also reproduced by the authors; other rows are copied from TokenSkip/Extra-CoT papers.

### Falsification Criterion
With a matched DAPO run on Llama3.2-3B-Instruct (or Qwen2.5-3B-Instruct), BFS-PO's GSM8K average length is not clearly shorter than DAPO's (e.g. less than ~10% reduction), or its accuracy falls more than ~1-2 points below DAPO's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x361 at 0x1CBD1DD5340>

### Image Kind
table

### Caption
Table 2: Model comparison with in-domain experiments on GSM8K.

### Arxiv Url
https://arxiv.org/abs/2602.14917

### Openreview Url
https://openreview.net/forum?id=N9mGtBfKJb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.14917

###  Split
train

---

## Paper 172
### Arxiv Id
2602.15189

### Title
ScrapeGraphAI-100k: Dataset for Schema-Constrained LLM Generation

### Authors
['William Brach', 'Francesco Zuppichini', 'Lorenzo Padoan', 'Marco Vinciguerra']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Many LLM uses, such as tool calls, structured extraction and knowledge-base construction, need output that conforms to a given JSON schema. Public datasets for this task are small, synthetic, or text-only, and rarely pair real web content with the prompts and schemas practitioners actually use. ScrapeGraphAI-100k fills this gap with 93,695 real extraction events drawn from opt-in ScrapeGraphAI library telemetry. Each event pairs Markdown page content with a prompt, a JSON schema, the LLM response, a jsonschema-rs validity label and schema-complexity metadata.

### Method
For the case study, the authors filter the corpus to schema ≤10k chars, content ≤50k chars and response ≤10k chars, then regenerate target outputs with GPT-5-nano. The released fine-tuning subset (scrapegraph-100k-finetuning) has a fixed 25,244/2,808 train/test split. Qwen3-1.7B is fine-tuned with QLoRA (4-bit, LoRA rank 16 on all attention and MLP linear layers, lr 1e-4, cosine schedule, 2 epochs, one A100 80GB) using completion-only loss, so gradients flow only through the assistant's JSON output.

All models are evaluated with vLLM greedy decoding using one fixed prompt ('Extract data from the content according to the JSON schema. Schema: {schema} Content: {content} Return ONLY valid JSON matching the schema.'), with no constrained decoding, JSON mode or few-shot examples. The test split is 2,714 examples after dropping those over the 8,192-token context. Metrics: valid-JSON rate; schema-compliance rate; key precision, recall and F1 over flattened dot-notation key paths with [*] wildcards for arrays; mean missing and extra keys per sample; a type-aware value score; and overall BLEU on the serialized JSON. All are scored against the GPT-5-nano targets.

### Claim
On the 2,714-example test split of the ScrapeGraphAI-100k fine-tuning subset, Qwen3-1.7B fine-tuned with QLoRA on GPT-5-nano targets raises schema compliance from 0.7954 to 0.9167 and key F1 from 0.7343 to 0.8866 over untuned Qwen3-1.7B. On key F1 it lands within 0.005 of Qwen3-30B-A3B (0.8915), but it still trails that model on schema compliance (0.9167 vs. 0.9363).

### Claim Source
Table 2, page 9

### Metric
Schema-compliance rate and key F1 (higher is better), scored against GPT-5-nano reference outputs; single run, no ± reported

### Comparison
Fine-tuned Qwen3-1.7B ('Ours') vs. untuned Qwen3-1.7B, Qwen3-4B and Qwen3-30B-A3B, all with the same prompt and greedy decoding

### Falsification Criterion
Retraining the student under the stated recipe and evaluating on the 2,714-example test split gives a schema-compliance gain over base Qwen3-1.7B of well under 0.12 (e.g. below 0.05), or a key F1 more than about 0.03 below 30B-A3B's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x550 at 0x1CBD1DD53A0>

### Image Kind
table

### Caption
Table 2: Extraction accuracy on the fine-tuning subset test split (N=2,714 after context-length filtering). Best results per metric in bold. ↓ indicates lower is better.

### Arxiv Url
https://arxiv.org/abs/2602.15189

### Openreview Url
https://openreview.net/forum?id=zRZaS5IdaH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.15189

###  Split
train

---

## Paper 173
### Arxiv Id
2602.15200

### Title
COMPOT: Calibration-Optimized Matrix Procrustes Orthogonalization for Transformers Compression

### Authors
['Denis Makhov', 'Dmitriy Shopkhoev', 'Magauiya Zhussip', 'Ammar Ali', 'Baher Mohammad', 'Stamatios Lefkimmiatis']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Post-training compression of LLMs by matrix factorization usually means truncated SVD (often activation-aware, e.g. SVD-LLM). That puts every column of a weight matrix in one shared low-rank subspace. Sparse dictionary learning (e.g. CoSpaDi) instead writes the weight as a dictionary times a column-sparse coefficient matrix, which gives a union-of-subspaces model, but it relies on slow iterative K-SVD/OMP updates. COMPOT asks whether constraining the dictionary to be orthogonal keeps the flexibility of sparse coding while making each update closed-form, and whether that improves the accuracy-compression trade-off without any fine-tuning.

### Method
For each linear projection W (Q/K/V/O and gate/up/down; embeddings and lm_head untouched), COMPOT collects calibration activations X (256 FineWeb sequences of length 1024), forms the Gram matrix G = X^T X = L L^T (Cholesky), and factorizes the whitened weight L^T W ≈ D S. D is an orthogonal (complete/undercomplete, k ≤ m) dictionary and S has at most s nonzeros per column. Alternating minimization starts from the top-k left singular vectors and runs 20 iterations of two steps: sparse coding by hard-thresholding D^T (L^T W) to the s largest entries per column, and a dictionary update by orthogonal Procrustes (SVD of (L^T W) S^T = P Λ Q^T, D ← P Q^T). The stored factors are A = L^{-T} D and S (nonzeros plus a bitmask), with k/s = 2. The compression ratio is CR = 1 − (16mk + 16sn + kn)/(16mn).

In the static setting (COMPOT†), every projection gets the same CR, with no dynamic allocation. Baselines are SVD-LLM (truncation-aware whitening SVD) and CoSpaDi (calibration-guided K-SVD dictionary learning), both compressed to the same CR. Evaluation uses lm-evaluation-harness 0.4.8 zero-shot (normalized accuracy where available) on PIQA, HellaSwag, LAMBADA-OpenAI, ARC-e, ARC-c, SciQ, RACE and MMLU, plus WikiText and LAMBADA perplexity.

### Claim
On Llama3.2-1B at a uniform compression ratio of 0.2, static COMPOT† reaches 48.5 average zero-shot accuracy over 8 tasks, vs. 42.7 for CoSpaDi and 37.6 for SVD-LLM (uncompressed: 57.6), and has lower WikiText perplexity (25 vs. 64 vs. 170).

### Claim Source
Table 12, page 21 (Appendix A.3)

### Metric
Average zero-shot accuracy (%) over PIQA, HellaSwag, LAMBADA, ARC-e, ARC-c, SciQ, RACE, MMLU, higher is better; WikiText perplexity, lower is better. Table 12 is a single run with no error bars. Table 24 (dynamic COMPOT, same model and CR) reports a std of 0.3 for average accuracy over 5 calibration-sampling seeds.

### Comparison
COMPOT† (static CR, orthogonal dictionary + hard-thresholding) vs. CoSpaDi (K-SVD dictionary learning) and SVD-LLM, all at CR 0.2 on Llama3.2-1B with the same calibration and evaluation

### Falsification Criterion
Re-running all three methods on Llama3.2-1B at CR 0.2 with matched calibration, COMPOT†'s average accuracy is not clearly above CoSpaDi's (e.g. the gap is under ~2 points, or CoSpaDi wins), or COMPOT†'s WikiText perplexity is not lower than CoSpaDi's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x444 at 0x1CBD1DD5490>

### Image Kind
table

### Caption
Table 12: Performance comparison under static (COMPOT†) and dynamic (COMPOT) vs state-of-the-art SVD-based SVD-LLM and dictionary-learning CoSpaDi on Llama3.2-1B at different compression levels on different benchmarks. Best results are shown in bold.

### Arxiv Url
https://arxiv.org/abs/2602.15200

### Openreview Url
https://openreview.net/forum?id=eOWznbUyhS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.15200

###  Split
train

---

## Paper 174
### Arxiv Id
2602.15273

### Title
Stability Regimes for Framing-Sensitive Fine-Tuning in Language Models

### Authors
['Victor De Lima', 'Jiqun Liu', 'Grace H Yang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM agents are increasingly used to simulate how people react to (mis)information, and such simulators are usually built by fine-tuning a base model into personas. Fine-tuning often changes behavior globally (bias drift, degenerate heuristics, changed baseline accuracy), which confounds any experiment that wants to study one specific bias. The paper asks whether supervised fine-tuning can be tuned to shift only a narrow decision tendency, here accepting false claims written in a particular rhetorical framing, while keeping overall accuracy and confidence unchanged, and whether such small per-decision shifts matter once decisions influence what the agent sees next.

### Method
FrameRef rewrites FEVER/FEVEROUS claims into five framings (Authoritative, Consensus, Emotional, Sensationalist, Prestige) with Llama-3.1-8B-Instruct and filters them with a DeepSeek-R1-Distill-Llama-8B verifier. Personas are LoRA adapters on Llama-3.1-8B-Instruct trained with SFT on 15k framed claims to output SUPPORTS or REFUTES (loss only on label tokens). For a persona with target framing f*, the loss on examples whose framing is f* and whose label is REFUTES is multiplied by α = 0.3; all other examples have weight 1. The baseline persona is trained identically with α = 1. Three independently trained models per condition.

Sequential exposure task on a framing-balanced eval set (test+dev, 22,005 claims, 132,030 framed instances): at each step the agent labels one claim. With feedback, if the agent says SUPPORTS the next claim is sampled by softmax over the top k = 5 most cosine-similar unseen claims (all-MiniLM-L12-v2, window w = 3), restricted to refuted claims if the accepted claim was false; if it says REFUTES the next claim is uniform random. Without feedback every claim is uniform random. Label probabilities are summed token log-probs of the full label. Cumulative score over T = 100 steps: linear (r_t = +P(a_t|s_t) if correct, −P(a_t|s_t) if wrong) and log (r_t = log P(true label)). 100 trajectories per model, 300 per condition.

### Claim
With Llama-3.1-8B-Instruct and feedback-driven exposure, the Authoritative-attenuated persona (α = 0.3, 15k samples) scores a mean cumulative log score of -147.91 (95% CI -151.51 to -144.53) vs. -128.77 (-131.59 to -125.99) for the α = 1 baseline, and linear 2.69 (1.13 to 4.26) vs. 7.38 (5.99 to 8.78); without feedback the gap shrinks to -115.07 vs. -110.55 (log) and reverses to 17.47 vs. 16.04 (linear).

### Claim Source
Table E.5, page 21 (same means in Table 7, page 9)

### Metric
Cumulative score over T = 100 steps, higher (closer to 0 for log) is better; mean over 300 trajectories (3 models x 100 each); Table E.5 also reports an SD and 95% CI bounds (CI95 low/high) but does not state how they were computed or over what units

### Comparison
Authoritative-target persona (α = 0.3) vs. baseline persona fine-tuned with α = 1, each in the feedback and no-feedback simulators; other target framings (Consensus, Prestige, Sensationalist) also reported

### Falsification Criterion
Under feedback, the Authoritative persona's mean log cumulative score is not clearly below the α = 1 baseline (CIs overlap or gap under ~5), or the gap without feedback is as large as with feedback (i.e. the degradation is not specific to the feedback setting).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x677 at 0x1CBD1DD5580>

### Image Kind
table

### Caption
Table E.5: Llama-8B cumulative score results with and without feedback statistical details (3-model averages; 100 trajectories each).

### Arxiv Url
https://arxiv.org/abs/2602.15273

### Openreview Url
https://openreview.net/forum?id=mt2diEh4OH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.15273

###  Split
train

---

## Paper 175
### Arxiv Id
2602.15766

### Title
TAC: Timestamped Audio Captioning

### Authors
['Sonal Kumar', 'Prem Seetharaman', 'Ke Chen', 'Oriol Nieto', 'Jiaqi Su', 'Zhepei Wang', 'Rithesh Kumar', 'Dinesh Manocha', 'Nicholas J. Bryan', 'Zeyu Jin', 'Justin Salamon']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Large audio-language models usually learn from clip-level captions, where one sentence describes a 10-30 s clip. As a result they struggle to say when each sound happens in scenes where sounds overlap, and they often describe sounds that are not in the audio. Timestamped dense captioning asks a model to list every sound event with a start time and an end time. That combines sound event detection with open-vocabulary captioning, and the output is a structured text record that can be reused for downstream reasoning.

### Method
TAC fine-tunes Qwen2-Audio with LoRA (rank 128, alpha 256, 5k iterations, global batch size 32, 8x A100). The backbone first gets continued pretraining on licensed single-source audio paired with captions. The training data mixes four streams: synthetic mixtures from a template-driven Dynamic Acoustic Mixer (about 150K clips, 1.2K hours, with ground-truth timestamps computed from RMS activity), SED data, the TACOS training set, and diarization corpora. Each training prompt randomly sets the caption style (keywords, brief or detailed), the merge threshold, the activity threshold and the time resolution, and the target text is changed to match those settings. Timestamps are atomic special tokens, and the loss upweights them (lambda_time = 5.0). At inference the defaults are brief style, merge 0.25 s, activity 0.05 and resolution 0.10 s, chosen on a separate development set.

Evaluation uses the TACOS test set. Predicted events are matched one-to-one and greedily to ground-truth events. A pair can match only if GPT-OSS-120B at temperature 0 rates its semantic similarity at least 0.5 and the two events overlap in time or one contains the other. On the matched events, the paper computes Event-based F1 (an onset must fall within ±1.0 s of the ground-truth onset) and Segment-based F1 (100 ms segments). Hal% is the share of predicted events whose FLAM audio-text confidence is below 0.25. Each baseline was run zero-shot and few-shot (with in-context examples of the output format), and the better of the two is reported.

### Claim
On the TACOS test set, TAC reaches Event-F1 0.50, Segment-F1 0.71 and a hallucination rate of 4.9%. The baselines score Event-F1 0.42, Segment-F1 0.64 and Hal% 6.1 (Gemini 3 Pro); Event-F1 0.37, Segment-F1 0.66 and Hal% 7.3 (Qwen3-Omni); and Event-F1 0.27, Segment-F1 0.55 and Hal% 11.6 (Audio Flamingo 3).

### Claim Source
Table 1(a), page 7

### Metric
Event-based F1 with a ±1.0 s onset collar after LLM-judge semantic matching (higher is better). Segment F1 at 100 ms and Hal% (FLAM confidence < 0.25, lower is better) are secondary. All values are single runs; ± is not reported.

### Comparison
TAC (Qwen2-Audio + LoRA, default inference settings) vs. Gemini 3 Pro, Qwen3-Omni-30B-A3B-Instruct and Audio Flamingo 3, each prompted zero-shot or few-shot (best of the two), on the TACOS test set with the same matching and metrics

### Falsification Criterion
Under the paper's matching protocol, a TAC model trained as described (or the released checkpoint, if one appears) does not beat Gemini 3 Pro on TACOS Event-F1, or its lead is under about 0.03. Re-evaluating Gemini 3 Pro with this protocol giving an Event-F1 of 0.50 or more would also refute the claim.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x722 at 0x1CBD1DD5760>

### Image Kind
table

### Caption
Table 1: Comprehensive Evaluation. (a) Training ablations and baselines. (b) Post-hoc controllability analysis on the TACOS test set; the bold default was fixed on a separate development set before evaluation and was not selected using this sweep.

### Arxiv Url
https://arxiv.org/abs/2602.15766

### Openreview Url
https://openreview.net/forum?id=vn02SDACyt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.15766

###  Split
train

---

## Paper 176
### Arxiv Id
2602.16681

### Title
VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection

### Authors
['Yingyuan Yang', 'Tian Lan', 'Yifei Gao', 'Yimeng Lu', 'Xuming An', 'Wenjun He', 'Meng Wang', 'Chenghao Liu', 'Chen Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Zero-shot time-series anomaly detection asks a single pretrained model to flag anomalous timestamps on unseen datasets without any target-domain training. Existing zero-shot detectors are either 1D time-series foundation models (TimeRCD, DADA, Chronos, MOMENT), which localize point anomalies well but see only a local window, or vision/VLM-based detectors that render the series as an image, which capture long-range context but localize poorly and are slow. The paper asks whether fusing a 1D temporal encoder with a 2D visual encoder, aligned on a shared timeline, gives better zero-shot detection than either alone.

### Method
VETime converts each univariate series into an RGB image (R = raw series, G = trend, B = remainder from a DLinear-style decomposition, each min-max scaled), folds it into a 2D grid using an autocorrelation-estimated period, and resizes it to 224x224 (linear interpolation along time, copy-padding along the period axis). A frozen MAE ViT-Base encoder extracts visual features, which Patch-level Temporal Alignment maps back onto the 1D patch timeline (unfold, interpolate, average-pool over periods, plus learnable positional encoding and self-attention). In parallel, the instance-normalized, patched series (patch size 16) goes through an 8-layer transformer time-series encoder initialized from TimeRCD's pretrained weights, whose base weights are frozen and which is adapted with LoRA (r = 8, alpha = 16). The temporal and aligned visual features pass through dual cross-attention (each modality queries the other, plus residual FFN) to give Z_TS and Z_V; during training, intra-/inter-window contrastive losses around labelled anomaly context windows act on these, and the anomaly-enhanced feature is F_A = FFN([Z_TS; Z_V]) (no windows at inference). A task-adaptive router (weights from F_A) fuses the temporal, visual and anomaly-enhanced features into separate anomaly-classification (BCE) and reconstruction (MSE) heads, with an entropy load-balancing loss (lambda_aw = 0.1, lambda_e = 0.2, tau = 0.1). The anomaly score at inference is the classification head's per-timestamp probability only (no reconstruction error).

Training uses only a 0.5-billion-point synthetic corpus generated from mathematical equations following TimeRCD (Lan et al., 2025), with batch size 32, AdamW at lr 5e-4, up to 25 epochs with early stopping on a synthetic validation split. Evaluation is zero-shot on the 11 univariate TSB-AD datasets. For Table 9, TimeRCD and DADA are retrained on the same synthetic dataset and all three methods are run with 5 seeds; the per-timestamp anomaly score is evaluated with VUS-PR (threshold-free) and Affiliation-F1.

### Claim
When VETime, TimeRCD and DADA are all trained on the same synthetic corpus (5 seeds), VETime has higher zero-shot VUS-PR on NAB (32.84 ± 0.21 vs. best baseline 24.46 ± 0.79), WSD (33.16 ± 0.65 vs. 30.38 ± 1.05) and YAHOO (87.92 ± 1.06 vs. 84.23 ± 0.75).

### Claim Source
Table 9 (Appendix C.2), page 20

### Metric
VUS-PR (%) on TSB-AD univariate datasets, higher is better, mean ± std over 5 independent training runs (random seeds)

### Comparison
VETime vs. TimeRCD and DADA, all retrained on the same 0.5B-point synthetic dataset and evaluated zero-shot

### Falsification Criterion
With all three models trained on the same synthetic data, VETime's mean VUS-PR on NAB, WSD or YAHOO is not above the best of TimeRCD/DADA by more than the combined seed std (e.g. NAB margin under ~2 points, WSD under ~1.5, YAHOO under ~1.5).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x300 at 0x1CBD1DD57C0>

### Image Kind
table

### Caption
Table 9: Performance comparison of supervised baselines re-trained on the same synthetic dataset (mean ± standard deviation over 5 runs). Best result is in red, second-best is in blue.

### Arxiv Url
https://arxiv.org/abs/2602.16681

### Openreview Url
https://openreview.net/forum?id=n1oSBaAtl6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.16681

###  Split
train

---

## Paper 177
### Arxiv Id
2602.16942

### Title
SourceBench: Can AI Answers Reference Quality Web Sources?

### Authors
['Hexi Jin', 'Xurui Liu', 'Yuheng Li', 'Simran Malik', 'Yiying Zhang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Search-augmented LLMs and AI search tools answer questions by citing web pages, and users rely on those citations to check answers. Existing benchmarks score the answer text (HotpotQA, HLE) or retrieval relevance (RAGAS, RAGBench), not whether the cited sources themselves are relevant, accurate, neutral, current, accountable and readable. If a system cites low-quality pages, the answer inherits their flaws.

### Method
SourceBench has 100 queries, 20 each sampled from VA-COS NLQ (shopping), HotpotQA (multi-hop reasoning), Pinocchios (factuality), DebateQA (argumentative) and Quora Question Pairs (social Q&A). For each of 12 systems (GPT-5, GPT-4o, Gemini-3-Pro, Gemini-3-Flash, Gemini-2.5-Flash, Grok-4.1-Fast in non-reasoning mode, Claude-Sonnet-4.5, Perplexity-Sonar-Pro, and the Exa, Tavily and Gensee search APIs, plus Google Search API top-5), the URLs cited in the final answer (or returned by the search API) are collected and the full page text is scraped; 3996 sources in total.

Each source is scored 1-5 on eight rubrics: content relevance (CR), factual accuracy (FA), objectivity/neutrality (NE), freshness (FR), ownership accountability (OA), author accountability (AA), domain authority (DA) and layout clarity (LC). Scoring is done by a few-shot Qwen-Plus judge with three separate prompts (content, metadata, layout; full prompts in Appendix B), calibrated on 45 pages labelled by two graduate students (per-rubric MAE 0.37-0.91 vs. human average, Table 3). Scores are averaged over all sources and queries per system; the 'Weighted' score gives the three content rubrics weight 1.5 and the five meta rubrics weight 1, rescaled so the maximum is 100.

### Claim
On SourceBench's 100 queries, sources cited by GPT-5 get the highest weighted quality score (89.08/100), ahead of Grok-4.1-Fast (83.38), Gensee (81.80), GPT-4o (81.52) and Claude-Sonnet-4.5 (81.28), and GPT-5 ranks first on six of eight rubrics (FA 4.77, NE 4.55, OA 4.79, AA 4.43, DA 4.74, LC 4.02); Tavily ranks last (78.27).

### Claim Source
Table 4, page 6

### Metric
Weighted SourceBench score (0-100, higher is better; content rubrics weighted 1.5x), plus per-rubric mean scores on a 1-5 scale as judged by a few-shot Qwen-Plus evaluator. No ± reported; single run, no seeds or confidence intervals.

### Comparison
GPT-5's cited sources vs. those of 7 other search-enabled LLMs, 3 AI search APIs (Gensee, Exa, Tavily) and Google Search top-5, all on the same 100 queries and scored by the same evaluator

### Falsification Criterion
Re-collecting sources for the same queries and scoring them with the paper's rubric prompts, GPT-5 does not have the highest weighted score, or its lead over the second-best system shrinks to within the spread observed across repeated collection/judging runs (e.g. under ~2 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1377x483 at 0x1CBD1DD58B0>

### Image Kind
table

### Caption
Table 4. Overall Evaluation Results. Weighted gives the first three columns a 1.5 weight and scales the max to 100. Avg shows the average score of the eight metrics. Evaluating systems are first grouped by type and then ordered by their weighted overall score.

### Arxiv Url
https://arxiv.org/abs/2602.16942

### Openreview Url
https://openreview.net/forum?id=eBqknS5lFX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.16942

###  Split
train

---

## Paper 178
### Arxiv Id
2602.17682

### Title
Duality Models: An Embarrassingly Simple One-step Generation Paradigm

### Authors
['PENG SUN', 'Xinyi Shang', 'Zhenglin Cheng', 'deyuan liu', 'Tao Lin', 'Zhiqiang Shen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Consistency-style one-step generators such as Shortcut models and MeanFlow train a single network conditioned on a target time r: when r = t it regresses the local flow-matching velocity (stable), and when r = 0 it learns the global flow-map used for one-step sampling (unstable). Because each training sample is used for only one of these two objectives, these methods spend most of the batch (e.g. 75% in MeanFlow) on the velocity objective to keep training stable, which leaves the flow-map that is actually used at inference under-trained. Making one-step training more data-efficient matters because these models aim to replace 50-250-step diffusion sampling.

### Method
DuMo ('one input, dual output') keeps the DiT backbone and adds a second output projection head (about 3M extra parameters on a 675M DiT). For every noisy input x_t = t*z + (1-t)*x, one head predicts the velocity v (target z - x, plain flow-matching L2 loss) and the other predicts the flow-map u with a consistency loss whose target is v_t - t * du/dt, computed with a stop-gradient copy and a JVP-free central finite-difference estimate of the time derivative. The total loss is beta * L_v + (1 - beta) * L_u, so every sample supervises both heads. Training-time classifier-free guidance enhances the velocity target (v_t <- v_t + zeta * (sg(v) - v_uncond)), times are sampled from Beta(theta1, theta2), and plain unweighted L2 is used throughout.

The baseline MeanFlow is a single-branch model that, for each sample, uses the velocity loss with probability rho and the flow-map loss otherwise. In Figure 4a both are trained on ImageNet-1K 256x256 in SD-VAE latent space with a DiT-B/2 backbone for 10K iterations at learning rate 2e-4 (AdamW, betas (0.9, 0.95), global batch 512), and evaluated by one-step (1 NFE) FID-50K. The x-axis 'velocity ratio' is beta (loss weight) for DuMo and rho (sample fraction) for MeanFlow, swept from 0.1 to about 0.99.

### Claim
On ImageNet 256x256 with a DiT-B/2 trained for 10K iterations, DuMo's best one-step FID-50K over the velocity-ratio sweep is 63.86 vs. 76.04 for the best MeanFlow setting, and DuMo is about 10-14 FID better at every ratio from 0.3 to 0.8 (e.g. ~78 vs. ~92 at 0.5); at 0.1-0.2 the two are within ~4 FID and above ~0.95 DuMo collapses (FID ~98-126).

### Claim Source
Figure 4a, page 8 (best-FID values 63.86 and 76.04 stated in Sec. 4.4 text, page 7)

### Metric
FID-50K of 1-NFE samples, lower is better; single run per point, no error bars or seeds reported; per-point values are read off the plot and approximate

### Comparison
Dual-head DuMo vs. single-branch MeanFlow, same DiT-B/2 backbone, data, iterations and learning rate, at each value of the velocity ratio (beta for DuMo, rho for MeanFlow)

### Falsification Criterion
Re-running both methods (DiT-B/2, 10K iterations, ImageNet 256 SD-VAE latents, 1-NFE FID-50K), DuMo's best FID over beta in {0.7, 0.8, 0.85, 0.9} is not at least ~5 FID lower than MeanFlow's best over rho in the same range, or DuMo is not better than MeanFlow at beta = rho = 0.5.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1422x538 at 0x1CBD1DD5A60>

### Image Kind
figure

### Caption
Figure 4. Ablation studies of DuMo on ImageNet-1K 256x256. We investigate key design factors of DuMo for one-step generation, benchmarking against the single-branch baseline, MeanFlow. Unless noted otherwise, experiments in (a) and (c) employ a DiT-B/2 backbone trained for 10K iterations with a learning rate of 2e-4, adhering to the optimization protocol in Sec. 4.1. Panels: (a) Performance vs. velocity ratio (beta). (b) Training speed vs. model size. (c) Performance sensitivity to (theta1, theta2).

### Arxiv Url
https://arxiv.org/abs/2602.17682

### Openreview Url
https://openreview.net/forum?id=udpOHslgqs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.17682

###  Split
train

---

## Paper 179
### Arxiv Id
2602.18958

### Title
Structure-Adaptive Estimation of Heterogeneous Treatment Effects with Kernel Methods

### Authors
['Seok-Jin Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Estimating the conditional average treatment effect (CATE) from observational data is hard when the baseline outcome functions are complex and when overlap is weak, meaning the propensity score gets close to 0 or 1. Doubly robust and R-learner style methods depend on estimating the propensity score, and inverse-propensity weighting becomes unstable under weak overlap. The CATE itself is often much simpler (smoother, sparse or low-dimensional) than the nuisance outcome functions. The paper asks whether a kernel method can reach error rates set by the simpler CATE class without estimating the propensity score.

### Method
Algorithm 1 ('Ours') fits each treatment arm's outcome function with undersmoothed kernel ridge regression (KRR) in a nuisance RKHS F. It then forms switch-imputed pseudo-outcomes: m_i = y_i - f0_hat(x_i) for treated units and m_i = f1_hat(x_i) - y_i for control units. Finally it runs a second KRR of m_i on x_i in a simpler target kernel space H. No propensity score is estimated. In the experiments, the raw nuisance ridge is fixed at 0.01. The target kernel and ridge are chosen by Algorithm 2: candidates are fit on one split, nuisances are refit on a second split, candidates are scored against switch-imputed proxies on a third split, and predictions are averaged over the three cyclic fits.

Multivariate synthetic setup (Appendix C.2): X ~ Unif([-1,1]^d), f0(x) = (2/d) sum_{j=1}^d sin(x_j), h(x) = (0.3/p) sum_{j=1}^p x_j^2, A ~ Bernoulli(clip(sin(5||x||_2), kappa, 1-kappa)), Y = f0(X) + A h(X) + N(0, sigma^2), with defaults sigma = 1 and kappa = 0.1. The nuisance kernel is Matern nu = 1.5. Ours selects among Matern 1.5, Matern 2.5 and RBF target kernels, each on all coordinates or on x_{1:4}. Baselines are plug-in KRR (T-learner, 3-fold CV), the DR-learner (Kennedy 2023), oracle-propensity DR and the R-learner (Nie and Wager 2021). DR, oracle DR and R use Matern 2.5 target kernels with cross-fitting and receive the true support in sparse settings. Estimated propensities are clipped to [0.01, 0.99]. The metric is MISE on 3,000 held-out uniform test points.

### Claim
In the four multivariate sample-size settings ((d,p) = (10,10) and (10,4), n = 1000 and 2000, sigma = 1, kappa = 0.1, 100 replications), the two-stage switch-imputation KRR estimator has the lowest CATE MISE every time. For example, at (10,10), n = 1000 it gets 0.0099 (SE 0.0008), against 0.0127 (0.0012) for the R-learner, 0.0184 (0.0049) for DR, 0.0201 (0.0031) for oracle DR and 0.0478 (0.0018) for plug-in KRR.

### Claim Source
Table 2, page 18 (Appendix C.2)

### Metric
Mean integrated squared error of the CATE estimate over 3,000 test points (lower is better); the value in parentheses is the Monte Carlo standard error of the mean over replications (100 for the sample-size rows, 30 for the sweeps)

### Comparison
Ours (Algorithm 1 + Algorithm 2 selection) vs. plug-in KRR, DR-learner, oracle-propensity DR-learner and R-learner, on the same datasets and test points

### Falsification Criterion
In the sample-size rows, the R-learner or DR-learner matches or beats Ours in mean MISE, or the gap between Ours and the best baseline falls within about one combined standard error (e.g. (10,10), n = 1000: R <= ~0.0113 with Ours ~0.0099).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1194 at 0x1CBD1DD5B50>

### Image Kind
table

### Caption
Table 2: Multivariate synthetic results. Entries are mean MISE (SE), with the smallest mean in bold. Unless varied, sigma = 1 and kappa = 0.1; the sigma = 1 row also supplies the kappa = 0.1 reference. p = d is dense and p = 4 is sparse. Sample-size rows use fixed kernel lengths; other rows use median-calibrated lengths. The sigma = 1 row at (d, p) = (20, 4) also gives the default representation library.

### Arxiv Url
https://arxiv.org/abs/2602.18958

### Openreview Url
https://openreview.net/forum?id=B6if6B55a9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.18958

###  Split
train

---

## Paper 180
### Arxiv Id
2602.18998

### Title
Evaluating Test-Time Scaling of General LLM Agents

### Authors
['Xiaochuan Li', 'Tianshi Ming', 'Pranav Setlur', 'Abhijay S Paladugu', 'Andy Tang', 'Hao Kang', 'Shuai Shao', 'Rong Jin', 'Chenyan Xiong']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLM agents are usually benchmarked in domain-specific setups where the environment exposes only the tools for one task type (e.g., a terminal for SWE-Bench, a browser for web navigation). Real deployments do not tell the agent the task category in advance, so the agent must pick tools from a large mixed pool. The paper asks how much agent performance depends on this domain-specific scaffolding and then uses the unified setting to study sequential and parallel test-time scaling.

### Method
General AgentBench samples long-horizon tasks from seven benchmarks in four domains: BrowseComp (124) and WebVoyager (65) for search, SWE-Bench Verified (50) and Terminal-Bench (80) for coding, MathHay (75) for reasoning, Tau2-Bench (50) and MCP-Bench (52) for tool calling. Each benchmark environment is wrapped as an MCP server, and a single Host exposes all tools (301 tools across 35 servers) to the agent as one registry, routing each call to the right server. All servers run simultaneously, so the agent can call irrelevant tools from other domains, and each task is scored with the benchmark's original evaluator (binary reward, except MCP-Bench, which is continuous in 0-1).

For each of ten models the authors report the score under the Baseline (B) setting, i.e., the benchmark's own domain-specific configuration with only its own tools, and under the General (G) setting, i.e., the same tasks with the unified tool pool, as mean ± std over 3 runs, plus the relative change. Models are called through Amazon Bedrock and the Hugging Face Inference API.

### Claim
Moving from each benchmark's domain-specific setting to the unified General AgentBench tool pool lowers GPT-OSS-120B's average score from 36.6 to 26.1 (-28.7% relative), including Tau2-Bench 63.0 ± 5.12 -> 26.0 ± 1.32 and Terminal-Bench 18.1 ± 1.26 -> 6.3 ± 0.35; all ten evaluated models drop on average (relative drops 7.0% to 31.2%).

### Claim Source
Table 2, page 4

### Metric
Per-benchmark task success rate in % (MCP-Bench: mean continuous score), higher is better; ± is std over n=3 runs. The Avg column has no std.

### Comparison
Same model and task subset under the Baseline (domain-specific tools only) vs. the General (unified 301-tool MCP registry) setting

### Falsification Criterion
Running GPT-OSS-120B on the same task subsets, the General-setting score on Tau2-Bench or Terminal-Bench is within a few run-to-run standard deviations of the Baseline score, or its 7-benchmark average drops by much less than the reported ~10 points; more broadly, a sizeable share of the ten models shows no average degradation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x966 at 0x1CBD1DD5C40>

### Image Kind
table

### Caption
Table 2: Per-benchmark decomposition of General AgentBench. For each model we report performance (mean ± std over n=3 runs) on every constituent benchmark, grouped by domain; the first row is the Baseline (B) setting, the second row is the General (G) setting, and the third row shows the relative change (∆%) from B to G: red ▼ denotes degradation, green ▲ denotes improvement. Bold marks the best and underline the second-best score.

### Arxiv Url
https://arxiv.org/abs/2602.18998

### Openreview Url
https://openreview.net/forum?id=EDfvwinqmW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2602.18998

###  Split
train

---
