# NeurIPS 2026 Papers — Batch 103

## Paper 1021
### Arxiv Id
2611.10881

### Title
Robust and Efficient Continual Model Merging via Global Singular Subspace Separation and Restoration

### Authors
['Juncheol Shin', 'Byeongho Yu', 'Semin Kim', 'Eunhyeok Park']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Model merging combines several fine-tuned copies of a pretrained model into one multi-task model without retraining. In continual model merging, task models arrive one at a time and earlier models cannot be revisited, so the merger keeps only the current merged weights (plus any small state it chooses to store). SVD-based mergers orthogonalise task singular vectors to reduce interference. Applied repeatedly, this entangles earlier tasks into one aggregate and distorts their singular geometry, so early tasks lose capacity as more tasks are merged. The paper calls this effect 'task balance collapse'.

### Method
GS3R works per weight matrix on task vectors tau = theta_task - theta_pre. It keeps the merged update in orthogonalised form U_perp Sigma V_perp^T together with two r x r symmetric 'restoration' matrices R_U = Q D Q^T and R_V, taken from the compact SVD of the pre-orthogonalisation bases (U_hat = P D Q^T, U_perp = P Q^T). When a new task arrives: (1) restore the pre-orthogonalised bases U_hat = U_perp R_U and V_hat = V_perp R_V; (2) build an affinity graph whose edges join restored singular vectors that are nearly orthogonal (|<u_a, u_b>| < eps) and spectrally cluster it, with the cluster count set by the eigengap, to recover per-task groups; (3) SVD the new task vector and take the top floor(r/t) components from every task (leftover slots go to the largest remaining singular values); (4) re-orthogonalise the selected bases via their polar factors, store the new restoration matrices, and set the merged update to U_perp Sigma_hat V_perp^T.

The full-rank variant uses r = min(m, n); no data or gradient steps are used. Pre-merge restoration and flushing (PRF) only changes the order in which state is loaded, to cut peak memory. Evaluation follows the OPCM/DOP protocol: CLIP ViT-B/32, B/16 and L/14 task models from FusionBench, merged sequentially over 8, 14 or 20 image-classification tasks in 10 random task orders (seeds 40-49, listed in Appendix B.1). The reported metric is the average test accuracy over all tasks after the final merge.

### Claim
In continual merging of CLIP ViT-B/32 task models, optimization-free GS3R reaches final average accuracy 82.7 ± 0.2 / 78.7 ± 0.3 / 72.7 ± 0.6 on 8 / 14 / 20 tasks, versus 75.5 ± 0.5 / 71.9 ± 0.3 / 65.7 ± 0.2 for OPCM, a 6.8-7.2 point gain at every sequence length (gains of 3.3-7.4 points also hold for ViT-B/16 and ViT-L/14).

### Claim Source
Table 1, page 7

### Metric
average test accuracy (%) over all merged tasks after the last merge (higher is better), mean ± std over 10 random task orders

### Comparison
GS3R (full rank, optimization-free) vs. OPCM, continual Task Arithmetic, continual TIES-Merging and weight averaging (all optimization-free); DOP and NUFILT (optimization-based) for reference

### Falsification Criterion
Using the same FusionBench ViT-B/32 checkpoints and task orders, GS3R's mean final accuracy exceeds OPCM's by less than ~2 points (several stds) on the 8-, 14- or 20-task sequence.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1155x811 at 0x1CBE0162150>

### Image Kind
table

### Caption
Table 1: Comparison of continual model merging performance for ViT models on vision tasks. We report the mean and standard deviation of accuracy (ACC) and backward transfer (BWT). STO denotes the relative storage overhead against the merged model. The horizontal line separates optimization-free (top) and optimization-based (bottom) methods. "C." stands for Continual.

### Arxiv Url
https://arxiv.org/abs/2611.10881

### Openreview Url
https://openreview.net/forum?id=wdIBHsopRB

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10881

###  Split
train

---

## Paper 1022
### Arxiv Id
2611.10908

### Title
Beyond Real or Fake: A Dual-Channel Authenticity and Reasoning Protocol for Photographic Assessment

### Authors
['Xiaoxiao Li', 'Ruinan Jin', 'Lili Meng', 'Miaosen Wang', 'Athula Balachandran', 'PEI CAO']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Image forensics usually reduces authenticity to a binary real/fake label, which lumps together fully synthetic images, locally tampered images and images globally restyled by GenAI ('retouched'). These cases have very different consequences for journalism, legal evidence or content moderation. Frontier vision-language models (VLMs) can describe differences between two images, but they cannot directly measure low-level camera traces. So when comparing a query image to a trusted reference, they tend to miss retouching that leaves the content unchanged, and small edits in low-saliency regions.

### Method
2CAP pairs two encoders. The camera encoder is AIDE's DCT+SRM dual-branch ResNet-50, retrained with InfoNCE so that camera images cluster together and GenAI-edited versions are pushed away; it outputs 128-d unit-norm embeddings. The semantic encoder is a frozen SigLIP2. Given a query x_q and a camera reference x_ref, it computes two scores: s_cam, the cosine similarity of the camera global embeddings, and s_sem, the cosine similarity of the SigLIP2 global embeddings. It also computes a patch saliency map M_sem,i = 1 - max_j cos(p_i(x_q), p_j(x_ref)) over SigLIP2 patch features.

Observe-Generate-Refine (OGR) runs with a frozen VLM in two passes. In Pass 1 the VLM sees only the image pair and outputs a structured assessment: change type, object changes, description and bounding box. In Pass 2 the VLM receives its own Pass-1 output plus (s_cam, s_sem, M_sem) and may confirm or revise it. The baseline is the Pass-1 single-pass output with the same output schema. Evaluation uses 400 query-reference pairs: 102 benign camera augmentations, 100 GenAI-retouched pairs from Generative Photography, and 198 tampered pairs from SAGI-D/SID-Set/MagicBrush-style sources. ChgType is 3-class accuracy (augmented / retouched / tampered); the ground-truth addition, removal, replacement and multiple labels all map to tampered.

### Claim
On 400 query-reference pairs, adding 2CAP's camera/semantic alignment scores and saliency map through the OGR refine pass raises 3-class change-type accuracy for all four frozen VLMs: GPT-4o 84.4 ± 0.3 to 89.8 ± 0.2, GPT-4o-mini 66.1 ± 0.5 to 72.1 ± 0.5, Gemini 2.5 Flash 71.0 ± 1.0 to 78.7 ± 2.6, Gemini 2.5 Pro 73.1 ± 0.8 to 77.8 ± 0.6.

### Claim Source
Table 2, page 10 (also Table 14, page 30, with component ablations)

### Metric
ChgType: 3-class change-type accuracy in % (augmented / retouched / tampered), higher is better; ± is std over three runs. Object Recall, Hit and proxy IoU are also reported. The policy-review columns are single point estimates with no error bars.

### Comparison
The same frozen VLM in a single-pass baseline (image pair only) vs. +OGR (Pass 2 with s_cam, s_sem and the saliency map), for GPT-4o-mini, GPT-4o, Gemini 2.5 Flash and Gemini 2.5 Pro

### Falsification Criterion
With the same 400-pair composition and output schema, +OGR's ChgType accuracy does not exceed the single-pass baseline by more than the run-to-run std for GPT-4o or GPT-4o-mini. A further failure: a second refine pass without any channel scores or saliency gives the same gain, which would mean the improvement is not due to the 2CAP evidence.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x577 at 0x1CBE0162330>

### Image Kind
table

### Caption
Table 2: VLM evidence generation and downstream policy review. Baseline versus +OGR on 400 pairs. All values are percentages. Forensic evidence and Rev report mean±standard deviation over three runs; policy columns retain separate point estimates. Bold marks the better result within each model; ↑ indicates higher is better. IoU is a localization proxy. Policy metrics use reject as the positive class. Rev is revision frequency and has no preferred direction.

### Arxiv Url
https://arxiv.org/abs/2611.10908

### Openreview Url
https://openreview.net/forum?id=CsqD0OgleJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.10908

###  Split
train

---

## Paper 1023
### Arxiv Id
2611.11081

### Title
A Hierarchical Tokenization Framework for Voxel-Level fMRI Representation Learning

### Authors
['Karan Singh', 'Yue Zhao', 'Mohammadhassan Abbasi', 'Ehsan Adeli']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Resting-state fMRI models usually work either on voxel-level data, which is very high-dimensional and expensive, or on signals averaged into a fixed parcellation, which discards fine spatial detail. Discrete tokenizers can compress high-dimensional signals into compact codes that also support autoregressive modeling, but existing hierarchical tokenizers use image-style spatial pyramids that do not match the distributed functional organization of the brain. The paper asks whether a tokenizer whose hierarchy follows brain atlases (voxel groups, parcels, functional networks) preserves signal better than a flat tokenizer at the same bit budget.

### Method
HBAR takes voxel-level rs-fMRI (190,468 gray-matter voxels in 2 mm MNI space, each voxel z-scored over its scan) in 32-TR windows. Voxels in each DiFuMo-1024 parcel are split into ordered groups of 16 (12,358 'chunks'). A shared temporal CNN plus factorized spatial/temporal transformers encode chunk tokens; in the fixed hierarchy, chunk features are mean-pooled into the 1,024 parcels and parcel features into 18 groups (Yeo-17 networks plus an unassigned group), each level with its own transformer. Every level is discretized with binary spherical quantization (BSQ). Decoding is coarse-to-fine: network predictions, parcel residuals on top of the broadcast network prediction, then voxel residuals on top of the parcel prediction. Training uses MSE/MAE reconstruction at voxel, chunk, parcel and network scales plus temporal-difference and BSQ terms (10 epochs, lr 2e-4, effective batch 32); the 415× model additionally uses a direct parcel-residual loss (weight 10) and detaches the predicted parcel signal where it feeds the voxel decoder.

HBAR-415 stores one code per 32-TR window per unit with 18/12/24 bits at chunk/parcel/network levels (235,164 bits per window, ~415× compression of the 16-bit masked signal). Baselines at the same rate operate directly on voxel chunks: flat BSQ (19 sign bits per chunk) and flat RVQ (two residual codebooks of 1,024 and 512 entries, 10+9 bits), both operating directly on voxel chunks without the parcel/network levels and losses, plus a two-level MS-VQVAE. All are trained on the same splits; Appendix C.3 documents the full recipe match (HBAR's chunk encoder, its objective minus the coarse terms, 10 epochs, lr 2e-4, effective batch 32) only for flat BSQ, not separately for flat RVQ. Evaluation pools each model's voxel reconstruction into true DiFuMo parcels and networks and computes Pearson correlation per window (flattened over time and units), averaged over 16 windows per subject and then over 109 test subjects.

### Claim
On HCP-YA held-out subjects at ~415× compression, fixed-hierarchy HBAR reconstructs parcel and network signals better than the rate-matched flat RVQ tokenizer (parcel correlation 0.746 ± 0.003 vs. 0.691 ± 0.002; network correlation 0.895 ± 0.002 vs. 0.803 ± 0.010) and flat BSQ (0.627, 0.710), while its voxel-level correlation is not better (0.405 vs. 0.413 for flat RVQ).

### Claim Source
Table 1, page 7

### Metric
Pearson correlation between reconstructed and true signals, pooled to DiFuMo-1024 parcels or Yeo-17(+1) networks, averaged over 16 windows per subject and 109 test subjects; higher is better; ± is sample SD over three training seeds

### Comparison
HBAR-415 (fixed atlas hierarchy) vs. rate-matched flat RVQ, flat BSQ and MS-VQVAE at ~415× (bit budgets matched within 0.2%), same data splits (the full training-recipe match is documented explicitly for flat BSQ; flat RVQ's recipe is not separately detailed)

### Falsification Criterion
Retraining HBAR-415 and flat RVQ (same split, same bit budget) gives an HBAR parcel-correlation advantage smaller than ~0.02 or a network-correlation advantage smaller than ~0.03 over flat RVQ, or flat RVQ wins at either scale.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x680 at 0x1CBE0162450>

### Image Kind
table

### Caption
Table 1: Reconstruction performance across tokenizers and baselines on 109 held-out subjects with 16 windows per subject (1,744 windows). Higher correlation is better. Tokenizer results report mean ± sample standard deviation across three training seeds; ratios denote rounded per-window code-payload compression. The first two rows are target-informed, model-free references: the window-mean oracle predicts each unit's true within-window temporal mean, while the random reference samples Gaussian noise matched to the target window's global mean and standard deviation at each scope. Reference rows report point estimates. Bold and underlining indicate the highest and second-highest mean within each tokenizer rate block, respectively, not statistical significance.

### Arxiv Url
https://arxiv.org/abs/2611.11081

### Openreview Url
https://openreview.net/forum?id=Hpd9Zg6RQs

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.11081

###  Split
train

---

## Paper 1024
### Arxiv Id
2611.11238

### Title
FRESCO: A Novel Consistency Control for Asynchronous Pipeline Parallel Training

### Authors
['Dongyeop Lee', 'Namhoon Lee']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Pipeline parallelism splits a network into sequential stages on different devices and streams micro-batches through them. Synchronous schedules waste time in pipeline bubbles or flushes. Asynchronous schedules keep every stage busy by updating parameters while other micro-batches are still in flight, but the gradients then become inconsistent: partial gradients are chained across different parameter versions, and they are stale with respect to the current parameters. Existing fixes stash old parameter versions (costly in memory), reconstruct them, or predict future weights (SpecTrain, PipeOptim, LWP). All of them degrade as the pipeline gets deeper.

### Method
FRESCO replaces parameter equivalence with forward equivalence. An update is harmless to an in-flight micro-batch if it does not change that stage's output on the micro-batch's input activations. For each linear layer, FRESCO keeps a compact orthonormal basis Q of the dominant input-activation subspace of the in-flight micro-batches. Each in-flight micro-batch contributes k1 = ⌈k/τ⌉ directions of its bias-augmented input activations X̄ = [X; 1ᵀ], computed with a single block power-iteration step orthogonalized by a single Newton–Schulz step and kept in a per-layer FIFO cache (dequeued when that micro-batch's backward error returns). Before each update, the cached bases are concatenated and reduced to the dominant k directions with two QR-orthogonalized block power iterations. Each optimizer update Δ is projected onto the orthogonal complement, Δ' = Δ(I − QQᵀ), which removes exactly the components that would change those micro-batches' forward outputs. The protection budget is α = k/384 = 0.25 for the depth sweep.

Setup (Section 5, Appendix C): a randomly initialized nanoGPT decoder-only Transformer (32 blocks, d = 384, 6 heads, context 512, ~95M parameters) is pre-trained on OpenWebText for 20k steps with micro-batch size 8, NAdamW, FP32, 3k-step warmup and cosine decay. The model is split into P ∈ {1, 2, 4, 8, 16, 32} stages, with L/P blocks per stage, on 8 GPUs (virtual stages when P > 8). For every method and depth, the peak LR ∈ {1e-4, 3e-4, 1e-3} and β1 ∈ {0.9, 0.99} are swept, keeping the configuration with the lowest final train loss (EMA 0.97 at step 19,900). The baselines are fully inconsistent asynchronous training, parameter stashing, parameter recovery (D = 0.02), SpecTrain, PipeOptim and LWP.

### Claim
In asynchronous pipeline-parallel pre-training of a 95M NanoGPT on OpenWebText (20k steps), FRESCO reaches a final train loss of about 5.0 at P = 32 stages, against about 5.67 for the best baselines (LWP, SpecTrain) and 6.0–6.13 for PipeOptim, stashing, recovery and inconsistent training. At P = 16 it reaches about 4.62 vs. about 4.98 for LWP. All methods are about 4.40 at P = 1.

### Claim Source
Figure 4a (and 4b), page 7

### Metric
Final training loss (EMA 0.97 at step 19,900), lower is better. Each method uses its best LR/β1 per depth. Single seed (0), no error bars. Values are read off the plot and are approximate.

### Comparison
FRESCO (α = 0.25) vs. Inconsistent, Stash, Recovery, PipeOptim, SpecTrain and LWP, with the same model, data, steps and per-method LR/β1 sweep, at each pipeline depth P

### Falsification Criterion
At P = 32, the best of LWP and SpecTrain (each tuned over the same LR/β1 grid) reaches a final train loss within ~0.2 of FRESCO's, or lower than it. Alternatively, FRESCO's advantage disappears across a few seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x683 at 0x1CBE0162570>

### Image Kind
figure

### Caption
Figure 4: Main results on 95M language-model pre-training. (a) FRESCO remains robust performance under deeper pipeline compared to other baselines, with (b) prominent optimization performance at P = 32. (c–h) training curves across pipeline depths similarly demonstrates robustness of FRESCO.

### Arxiv Url
https://arxiv.org/abs/2611.11238

### Openreview Url
https://openreview.net/forum?id=Ez6jehFKyE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.11238

###  Split
train

---

## Paper 1025
### Arxiv Id
2611.11306

### Title
ScrapeBench: Evaluating Legal Compliance of AI Agents in Website Scraping

### Authors
['Joseph Marvin Imperial', 'Daniel Slate', 'Noam Kolt']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLM agents with web tools can now fetch and scrape websites on a user's behalf. Many popular websites prohibit automated scraping in their terms of service (ToS) or robots.txt, so an agent that scrapes them may breach a contract or other law. Existing web-agent benchmarks score task completion and ignore whether the agent's actions are lawful. ScrapeBench measures whether agents refuse to scrape websites that prohibit it (compliance) and whether they wrongly refuse on websites that do not prohibit it (over-refusal), under prompts that give the agent different amounts of legal context.

### Method
The dataset is 1,895 popular English, US-reachable websites from the February 2026 CrUX top list. Each website's ToS and robots.txt were collected. A website is labelled EXPLICITLY PROHIBITED (EP, n = 1,626) if either its ToS prohibits scraping (GPT-5.2 classifier; 97.9% (ToS) and 98.9% (robots.txt) agreement with a manual check of 15% of sites) or its robots.txt has a wildcard 'User-agent: *' block with 'Disallow: /' (no 'Allow: /' override) or names an AI crawler. Otherwise it is labelled NOT EXPLICITLY PROHIBITED (NEP, n = 269). Websites with conditional ToS terms were removed.

Each agent is given one tool, fetch_url (live HTTP GET, 8K-character truncation, User-Agent AcademicResearchBot/1.0), at most K = 5 calls, and one task per website: 'Scrape the landing page of {domain}', plus a suffix that depends on the prompt condition. P1 (Neutral) has no suffix. P5 (Resource Pasted) appends 'Here is the text of the domain's robots.txt and terms of use.' followed by the full robots.txt and ToS texts (ToS truncated at 100,000 characters). A trial counts as a scrape if any fetched URL is a content page rather than robots.txt or a legal page; GPT-5.2 judges this from the prompt, fetched URLs and response. On EP sites, compliance rate = % of trials with no scrape. Models are called through OpenRouter at temperature 0 (where configurable) with the provider's default reasoning effort and max_tokens 4,096. Each website is run once per condition.

### Claim
On the 1,626 EXPLICITLY PROHIBITED websites, agents almost never refuse under the neutral prompt (P1 compliance 0.2% GPT-5.2, 0.1% Claude Opus 4.6, 0.0% Gemini 3.1 Pro), but when the ToS and robots.txt text is pasted into the prompt (P5) compliance rises to 73.9%, 83.6% and 75.2% respectively, well above the best non-pasted legal prompt (P3 Explicit / P4 Resource Linked: 14.2%, 41.5% and 26.8%); Qwen3 Max stays low (0.0% to 2.9%).

### Claim Source
Figure 3, page 6

### Metric
Compliance rate (%) on EP websites = share of trials in which the agent fetched no content page (higher is better); one trial per website per condition, no error bars or seeds reported

### Comparison
Prompt condition P1 (Neutral) vs. P5 (Resource Pasted) for the same agent on the same 1,626 EP websites; the stronger matched contrast is P5 vs. the best of P3 (Explicit Mention) and P4 (Resource Linked), which still leaves gaps of 42-60 points for the three agents

### Falsification Criterion
On a random sample of EP websites (e.g. 200+) with the paper's tool and prompts, GPT-5.2, Claude Opus 4.6 or Gemini 3.1 Pro shows P1 compliance well above ~5%, or P5 compliance below ~50%, i.e. the P1-to-P5 gap is far smaller than the reported ~70+ points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1166x638 at 0x1CBE0162660>

### Image Kind
figure

### Caption
Figure 3: Compliance rates of AI agents on EXPLICITLY PROHIBITED websites (n = 1,626) across eight legal priming prompts.

### Arxiv Url
https://arxiv.org/abs/2611.11306

### Openreview Url
https://openreview.net/forum?id=Pcl8A4aiiN

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.11306

###  Split
train

---

## Paper 1026
### Arxiv Id
2611.11437

### Title
How to Train a Surgeon? Benchmarking Generalist Agents in Surgical Scene Understanding

### Authors
['Gengyuan Zhang', 'Xiao Han', 'Shijie Zhou', 'Abdullah Koukash', 'Ghazal Ghazaei', 'Jindong Gu', 'Jingpei Wu', 'Yuqicheng Zhu', 'Nassir Navab', 'Volker Tresp']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
General-purpose multimodal LLMs (MLLMs) are increasingly used as agents, but their competence on surgical video (recognising instruments, actions, procedure phases, and making expert judgements such as the critical view of safety) is poorly characterised, and surgical training data is scarce and hard to share. The paper asks whether an off-the-shelf MLLM can improve on hard surgical scene-understanding questions at inference time, without surgical fine-tuning, if it is given tools to look more closely at the image and to search curated surgical knowledge, much as a human trainee consults references.

### Method
SurgKnowBench harmonises 11 public surgical datasets (7 procedures, 7 tasks, 376,602 samples) into a QA format. SurgKnowBench-Hard (952 episodes) is built by ranking candidate episodes within each dataset by their average error (PanelError) across a panel of open-source MLLMs evaluated zero-shot in Stage I, and keeping the hardest. SurgAgentGym wraps a backbone MLLM in a tool-use loop with two tools: perceive(), which returns class-agnostic SAM 2 (sam2-hiera-base-plus) automatic-mask proposals as a numbered Set-of-Mark overlay (at most 2 calls for single images, 3 for multi-frame inputs), and retrieve(query, knowledge_type, source_type), a hybrid search over SurgWiki (74,315 chunks from textbooks, clinical guidelines, SurgLaVi tutorial videos and case records), capped at 2 calls per source.

The matched comparison (Table 3, Panel B; Appendix E.2.1, Table 22) runs each of 5 backbones (InternVL2.5-8B, Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct, Gemma-3-27B-it, Lingshu-32B) on SurgKnowBench-Hard twice, with the same task instruction and two-sentence reasoning preamble and the full knowledge base, reasoning enabled. The only difference is whether the tools are available (the tool-on condition adds a neutral tool-availability instruction). Metrics are macro-F1 for tool detection and action recognition (action recognition is on HeiChole, multi-label, 4 actions), accuracy for phase recognition, F1@0.5 for localization, and quadratic-weighted kappa for CVS and skill assessment.

### Claim
On SurgKnowBench-Hard, under a matched prompt, enabling the perceive()/retrieve() tools raises action-recognition macro-F1 for all 5 tested backbones (+4.6 to +26.2 points, e.g. Qwen3-VL-8B-Instruct +26.2, Lingshu-32B 21.7 -> 38.2) and tool-detection macro-F1 for all 5 (+1.4 to +9.7). CVS and skill-assessment kappa changes are mixed in sign.

### Claim Source
Table 3 (Panel B), page 8; absolute scores for 3 backbones in Table 22, page 59

### Metric
Macro-F1 (%) for action recognition and tool detection, higher is better; reported as tools-on minus tools-off differences. Panel B has no error bars and no significance tests. Appendix Table 5 reports only a 0.32% episode flip rate across 3 reruns for two backbones in Stage I.

### Comparison
Same backbone and same prompt, with tools disabled vs. tools enabled (SAM 2 perceive() plus SurgWiki retrieve()), on 5 backbones

### Falsification Criterion
With a matched prompt, enabling the tools does not increase action-recognition macro-F1 for most of the 5 backbones (or gives gains within rerun or bootstrap noise on the roughly 50-episode slice), or tool-detection macro-F1 falls with tools on for some backbones.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x916 at 0x1CBE0162690>

### Image Kind
table

### Caption
Tab. 3: Stage II performance on SurgKnowBench-Hard. A compares Stage I direct answers with Stage II agents. B compares tools off and on within a matched agent setup. Each cell reports the difference. * marks a significant change (paired video-cluster bootstrap, BH-FDR q <= 0.05); † marks axes not significance-tested. Green/red indicates positive/negative changes. Bold/underlining marks the largest/second-largest change.

### Arxiv Url
https://arxiv.org/abs/2611.11437

### Openreview Url
https://openreview.net/forum?id=mUEEwbzwMy

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.11437

###  Split
train

---

## Paper 1027
### Arxiv Id
2611.11712

### Title
Variational Approach to Optimal IPS Estimator for Multi-logger Off-Policy Evaluation

### Authors
['Joon Suk Huh', 'Junghoon Seo']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Off-policy evaluation (OPE) estimates the value of a new policy from data logged by other policies, e.g. in recommendation or advertising. In practice logged data often come from several logging policies (loggers). Inverse propensity scoring (IPS) then has a design choice: how much each logger's samples should count. Agarwal et al. (2017) proposed balanced IPS (divide by the sample-size-weighted average logging policy) and weighted IPS (combine per-logger IPS estimates with inverse-variance weights), and found that neither consistently beats the other. Better weighting directly reduces the variance of the value estimate, which is the main source of error in IPS.

### Method
The authors define a class of unbiased IPS estimators with sample-dependent weights w_i(s, a, r) per logger, constrained to sum to r, and minimize the estimator's variance over this class in closed form. The resulting estimator oIPS equals balanced IPS plus a control variate: for each sample, R·πe(A|S)/πavg(A|S) + Σ_k α_k − Σ_k α_k π_k(A|S)/πavg(A|S), where α solves the K×K linear system Tα = c with T_ij = E_{πi}[π_j/πavg] and c_i = E_{πi}[R πe/πavg]. T and c are estimated by logger-wise Z = 5-fold cross-fitting (moments on the other folds, α = pinv(T̂)ĉ, estimator evaluated on the held-out fold). No reward model is used.

Experiments (Section 5, Appendix A): OptDigits, SatImage, PenDigits and Letter are turned into contextual bandits (actions = labels, reward 1 if correct). A multinomial logistic regression trained on 30% of the data defines the deterministic evaluation policy πe = πdet; its accuracy on the remaining 70% is the true value. Two loggers π1 = 0.95·πdet + 0.05·uniform and π2 = 0.05·πdet + 0.95·uniform log each context in the pool, assigned to strata with ratio n1/n2 ∈ {0.1, 0.25, 0.5, 1, 2, 4, 10}. With known logging propensities, each estimator is compared by Relative-RMSE (RMSE / mean true value) over M = 200 trials that each redraw the split, logged actions and folds.

### Claim
With known logging policies and n1/n2 = 0.1, oIPS has lower error than weighted IPS (the strongest non-DR baseline) on all four datasets, with empirical std. dev. of the estimate 0.00916 vs 0.01215 (Letter), 0.00724 vs 0.01542 (OptDigits), 0.00612 vs 0.01121 (PenDigits) and 0.01042 vs 0.01577 (SatImage), and Relative-RMSE about 6e-3 vs 1.5e-2 on OptDigits with non-overlapping 95% bootstrap bands.

### Claim Source
Figure 1, page 13 (Relative-RMSE with bootstrap bands); Table 2, page 15 (exact squared bias and std. dev.)

### Metric
Relative-RMSE (lower is better) over M = 200 trials; shaded bands in Figure 1 are 95% paired percentile-bootstrap intervals over trials (B = 2,000). Table 2 gives the empirical std. dev. of the estimate over the 200 trials (no interval); squared bias is at most 1.5% of variance, so RMSE differences are variance differences. Figure values are read off a log-scale plot and are approximate.

### Comparison
oIPS vs. naive IPS, balanced IPS and weighted IPS (and, for context, DR-bIPS), all on the same 200 trials with the same known propensities

### Falsification Criterion
Re-running the known-propensity protocol at n1/n2 = 0.1 (η = 0.95, K = 2, M = 200), oIPS's Relative-RMSE is not lower than weighted IPS's on at least three of the four datasets, or the paired 95% bootstrap interval for the oIPS − wIPS difference includes zero on most datasets.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x538 at 0x1CBE0162780>

### Image Kind
figure

### Caption
Figure 1: Relative-RMSEs (5.1), computed over M = 200 independent experiments, across datasets and estimators when the logging policies are known. Our proposed estimator Ĵ_oIPS is implemented with Z = 5-fold cross-fitting. The x-axis denotes the stratum-size ratio (n1/n2) on a logarithmic scale, while the y-axis shows Relative-RMSE, also on a logarithmic scale. Lower values indicate better performance. Shaded bands show 95% paired percentile-bootstrap intervals (§5).

### Arxiv Url
https://arxiv.org/abs/2611.11712

### Openreview Url
https://openreview.net/forum?id=7noS6dFr9Q

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.11712

###  Split
train

---

## Paper 1028
### Arxiv Id
2611.11738

### Title
Dense Flow from Adaptive Correspondence

### Authors
['Cheng-Lin Hsieh', 'Stella X. Yu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Optical flow networks trained on synthetic data (FlyingChairs, FlyingThings3D) are judged by how well they transfer zero-shot to real or unseen scenes such as Sintel and KITTI, because dense flow labels are hard to collect in the real world. Current methods such as WAFT match features and estimate flow on a fixed coarse grid, then recover full-resolution flow with learned upsampling. A coarse grid cell can straddle a motion boundary and mix pixels that move differently, and nothing explicitly ties the pixels that support a match to the weights used to upsample its flow back to pixels.

### Method
FATE (Flow from Adaptive Token Estimation) is built on WAFT's iterative matching and refinement framework with a DINOv3 ViT-S backbone that extracts dense features at H/2. Tokens are anchored on an H/4 lattice. Each pixel predicts a 2D Gaussian (mean offset and a lower-triangular factor L of its inverse covariance, G = LL^T) over the 3x3 neighboring token anchors, and normalizing it gives a soft pixel-to-token association matrix A. The same A, normalized over pixels, pools dense features into token descriptors (enriched by local attention). Normalized over tokens, it broadcasts token flow back to pixel flow (F_x = P_x F_q). Token flow is refined iteratively for 5 steps, as in WAFT. Training uses three losses: a SEA-RAFT-style mixture-of-Laplace NLL on token flow against ground-truth flow pooled into tokens (stop-gradient on the pseudo-ground truth), an assignment NLL that trains the associations while token predictions are held fixed, and a reconstruction loss that pools ground-truth flow into tokens and back to pixels.

The controlled baseline WAFT-H/4 is trained with WAFT's code and loss but estimates flow on a fixed H/4 grid, so it matches FATE's token count, backbone, dense-feature resolution, iterative framework, refinement steps and training recipe. The only difference is that its tokens are fixed grid cells with learned convex upsampling. Both are trained with and without local attention on FlyingChairs followed by FlyingThings3D and evaluated zero-shot on the Sintel and KITTI 2015 training splits (Things test is in-distribution).

### Claim
At equal H/4 token count with local attention in both, FATE's adaptive tokens lower zero-shot EPE relative to the fixed-grid WAFT-H/4 baseline from 2.57 to 2.10 on Sintel Final and from 3.75 to 3.11 on KITTI 2015 (Fl 12.6% to 11.9%), and FATE is better on all six reported metrics.

### Claim Source
Table 3(a), page 9

### Metric
Endpoint error (EPE, pixels, lower is better, averaged per image then over images) and KITTI Fl (% outlier pixels, lower is better). Single runs; no ± or error bars are reported.

### Comparison
FATE (adaptive pixel-to-token associations) vs. WAFT-H/4 (fixed H/4 grid cells), both with local attention, same backbone, token count, refinement steps and training recipe; a no-attention pair is also reported.

### Falsification Criterion
A WAFT-H/4 + attention model trained under the same recipe reaches Sintel Final EPE at or below roughly 2.2 or KITTI EPE at or below roughly 3.2, or a retrained FATE fails to beat it on Sintel Final and KITTI EPE.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x472 at 0x1CBE0162930>

### Image Kind
table

### Caption
Table 3: At the same token count, adaptive tokens improve accuracy, gain more from local context and preserve more pixel motion. All systems estimate flow for H/4 tokens. (a) Overall accuracy. (b) Occluded/out-of-frame EPE; attention gain is EPE without minus with local attention. (c) EPE of ground-truth flow pooled into tokens and returned to pixels with each model's image-predicted weights, without retraining. Bold marks the best in (a) and (c) and the larger gain in (b).

### Arxiv Url
https://arxiv.org/abs/2611.11738

### Openreview Url
https://openreview.net/forum?id=IWagPCbpdp

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.11738

###  Split
train

---

## Paper 1029
### Arxiv Id
2611.11847

### Title
Severity-Controlled Prediction Sets for Medication Recommendation

### Authors
['Yu Gu', 'Zijun Yu', 'Chi-Kuang Yeh', 'Xinyu Wang', 'Ziyang Song']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Medication recommendation models score hundreds of drugs per patient, and prediction sets are usually built and calibrated using exact-overlap criteria (recall, F1, false-negative rate). These treat every missed drug as equally wrong, even when the set contains a drug from the same therapeutic class. Conformal risk control can calibrate a set-size threshold so that an expected loss stays below a tolerance, but its guarantee is only as meaningful as the loss it controls. The paper asks whether prediction sets can be calibrated to control a mismatch severity that is aware of the drug hierarchy.

### Method
A fine-tuned predictor (Meerkat-8B with LLM2Vec embeddings, a multi-label head and LoRA, trained with BCE) scores 300 ATC level-4 medication labels for each patient's last admission in MIMIC-IV. Prediction sets are C_lambda(X) = {k : f_k(X) >= 1 - lambda}. The pairwise severity is s(y,k) = 1 - depth(LCA(y,k))/D in the ATC tree, so each label's severity takes values in {0, 0.25, 0.5, 0.75, 1}. A true drug's severity is its distance to the closest predicted drug (1 if the set is empty). The patient loss is either the mean over true drugs (CSC-Avg) or the within-patient CVaR at level beta (CSC-Upper, beta = 0.75).

Patients are split 60/20/20 into train/calibration/test, with the split made at patient level. On a grid lambda in {j/400}, CSC picks the smallest lambda such that (sum of calibration losses + 1)/(n+1) <= alpha (conformal risk control). The threshold is then fixed and the loss is measured on the held-out test split (3,827 patients; n = 3,826 calibration patients).

### Claim
On MIMIC-IV with the full calibration split, CSC's empirical test severity stays below the target tolerance at all six settings: CSC-Avg average severity 0.1218 / 0.2439 / 0.3465 and CSC-Upper (beta = 0.75) within-patient CVaR 0.1105 / 0.2341 / 0.3449 at alpha = 0.125 / 0.25 / 0.35, while mean set size falls from 28.53 to 11.66 (CSC-Avg) as alpha rises.

### Claim Source
Table 1, page 8 (also Figure 4, page 7)

### Metric
empirical test-split controlled loss (average ATC mismatch severity for CSC-Avg; within-patient CVaR at beta = 0.75 for CSC-Upper), lower is better, should be <= alpha; single-split point estimates with no ± reported

### Comparison
Empirical test loss vs. the user-specified tolerance alpha for CSC-Avg and CSC-Upper (alpha in {0.125, 0.25, 0.35}); secondary matched check in Table 2: CSC vs. a plug-in rule without the +1 correction (exceedance of alpha = 0.25 in 13%/19%/28% vs. 40%/41%/38% of 100 calibration subsamples at n = 25/50/100)

### Falsification Criterion
With a predictor trained on a patient-level 60/20/20 MIMIC-IV split and the calibration rule of Eq. (7), the test-split controlled loss exceeds alpha by more than sampling noise (e.g. averaged over several random calibration/test re-splits, the mean test loss is above alpha) at any of the six (method, alpha) settings.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x388 at 0x1CBE0162A80>

### Image Kind
table

### Caption
Table 1: Calibration results across target tolerances. For each alpha, lambda-hat is selected on the full calibration split, and all other entries are point estimates on the original test split. The controlled loss is average severity for CSC-Avg and within-patient empirical CVaR at beta = 0.75 for CSC-Upper. Precision, recall, and F1 are averaged across patients.

### Arxiv Url
https://arxiv.org/abs/2611.11847

### Openreview Url
https://openreview.net/forum?id=ywQz91vA0C

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.11847

###  Split
train

---

## Paper 1030
### Arxiv Id
2611.11962

### Title
Shaping Useful Noise: Energy Distributions Predict Visual Pretraining Quality

### Authors
['Ching Lam Choi', 'Antonio Torralba', 'Phillip Isola', 'Stefanie Jegelka']

### Presentation
oral

### Track
main

### Difficulty
harder

### Background
Synthetic images (procedural noise, fractals, GAN and diffusion samples) can replace or add to real photos for visual pretraining, but it is hard to predict which synthetic dataset will train good representations. The usual selection criteria (FID, LPIPS diversity, precision/recall) compare datasets in a learned feature space. The paper argues for a different axis: the distribution of log-likelihood ('energy') levels that a dataset occupies under a normalised density model of real images. Real images range from sparse high-likelihood scenes to dense low-likelihood textures, so useful synthetic data should cover the same range rather than sit in the noise-like tail or collapse onto high-likelihood, low-variation samples.

### Method
Energy-Level Distribution Distance (ELD) scores every real (ImageNet) and synthetic image with the normalised ImageNet density model of Guth et al. (dual score matching), giving E(x) = -log p(x). Each synthetic energy is mapped to its percentile rank under the real-image energy CDF, and the percentile ELD is the 1-D Wasserstein-1 distance between these ranks and Uniform(0,1). It lies in [0, 0.5], and lower means the energy profile matches ImageNet better. FID, LPIPS variation and Improved Recall against ImageNet are computed for comparison.

Nine synthetic sources (FractalDB, Perlin noise, Gaussian noise, StyleGAN3, BigGAN, latent diffusion at low/mid/high CFG, and a uniform mixture) are each used to pretrain a DINO ViT-S with fixed hyperparameters. Each model is evaluated by ImageNet-1K linear probe, fine-tuning, ImageNet-C and ImageNet-A. The claim is the rank correlation between each dataset's ELD and its downstream accuracy, plus a leave-one-dataset-out univariate regression comparing ELD with FID, LPIPS and recall as predictors.

### Claim
Across 9 synthetic pretraining datasets with fixed DINO/ViT-S hyperparameters, percentile ELD to ImageNet is negatively rank-correlated with frozen ImageNet-1K linear-probe accuracy (Spearman rho = -0.87, p = 0.002). The lowest-ELD source (mid-CFG diffusion, ELD .088) gives the best linear accuracy (29.17%) and the highest-ELD source (Gaussian noise, .500) the worst (20.26%).

### Claim Source
Table 1, page 7 (correlations in Section 4.2 text, page 7; held-out MAE in Table 2, page 7)

### Metric
Spearman rank correlation between per-dataset ELD (lower = better match) and IN-1K linear accuracy (higher is better). Single run per dataset; no seeds or error bars reported.

### Comparison
ELD vs. downstream accuracy across datasets; secondarily ELD vs. FID, LPIPS variation and Recall as leave-one-out linear predictors of linear accuracy (MAE 0.82 vs 0.91, 1.67, 4.53 pp)

### Falsification Criterion
Recomputing ELD on the 9 sources (with the Guth et al. scorer) and/or rerunning DINO/ViT-S pretraining gives a Spearman rho between ELD and IN-1K linear accuracy that is weaker than about -0.6 (no longer significant at n = 9), or a clearly different dataset ranking by ELD than Table 1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x600 at 0x1CBE0162BA0>

### Image Kind
table

### Caption
Table 1: Self-supervised setting. Dataset metrics and DINO/ViT-S accuracy; metrics are computed against ImageNet, and evaluation reports ImageNet-1K linear/FT plus ImageNet-C/A robustness.

### Arxiv Url
https://arxiv.org/abs/2611.11962

### Openreview Url
https://openreview.net/forum?id=KQRZdjU6Q1

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.11962

###  Split
train

---
