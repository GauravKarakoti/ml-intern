# NeurIPS 2026 Papers — Batch 92

## Paper 911
### Arxiv Id
2610.26009

### Title
ProtGlycanDock: Towards Accurate Protein-Glycan Docking with Tailored Dataset, Benchmark and Model

### Authors
['Minghao Xu', 'Jiaze Song', 'Jinyu Wang', 'Wentao Zhang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Glycans are flexible, branched sugar polymers that bind proteins noncovalently and govern processes such as metabolism, immune response and pathogen recognition, but their complexes are hard to solve experimentally. Computational docking would fill the gap, except that existing docking programs and structure prediction models were built for small molecules and proteins, and the few protein-glycan complex benchmarks that exist contain fewer than 100 samples and cannot be used for training. The authors curate ProtGlycanDock, 1,781 repaired noncovalent protein-glycan complexes from the PDB split into 1,374 training, 125 validation, 134 glycan-holdout test and 148 protein-holdout test samples, and run ten existing methods on it under a blind docking setting.

### Method
All ten baselines are evaluated blind: no ground-truth receptor structure and no binding-site information are given. The two physics-based methods (AutoDock Vina, Vina-Carb) and the two machine-learning docking models (DiffDock, SurfDock) are run on AlphaFold 3-predicted receptor structures with RDKit-generated glycan conformers, with DeepPocket-predicted pockets defining the search box for the Vina methods and SurfDock's own surface preprocessing and SurfScore ranking used for its pose selection. The six molecular structure prediction models (RoseTTAFold All-Atom, Chai-1, Boltz-2, AlphaFold 3, Protenix v0.5.0, Protenix-constraint v0.5.3) take a protein sequence plus a glycan specification (CCD codes with covalent bonds for AlphaFold 3, Boltz-2 and the Protenix models, a SMILES string for Chai-1, an sdf conformer for RoseTTAFold All-Atom); for AlphaFold 3, Chai-1, Boltz-2 and the Protenix models the output sample with the highest ranking score is taken as the prediction, and Protenix-constraint additionally receives the DeepPocket-predicted pocket as a constraint.

A prediction counts as geometrically correct when Ligand RMSD (glycan RMSD after superposing predicted onto ground-truth protein) is below 2 Angstrom, and as both geometrically correct and physically plausible when it additionally passes every PoseBusters test. Each model is run with inference seeds 42-46, and the table reports mean and standard deviation over those five seeds. The paper's own contribution, finetuning Protenix and Protenix-constraint with glycan topology embeddings and a Carbohydrate Intrinsic (CHI) energy loss, is reported in the same table but is not part of the claim below.

### Claim
Under blind docking on ProtGlycanDock, Protenix-constraint produces roughly twice as many geometrically correct and PoseBusters-valid predictions as SurfDock, the best docking model: 22.2 (0.7) vs 10.6 (0.8) of 148 protein-holdout samples, and 20.6 (0.5) vs 9.4 (0.5) of 134 glycan-holdout samples.

### Claim Source
Table 1, page 7

### Metric
Number of predictions with Ligand RMSD < 2 Angstrom that also pass all PoseBusters tests (higher is better); value in parentheses is the standard deviation over inference seeds 42, 43, 44, 45, 46

### Comparison
Protenix-constraint v0.5.3 (molecular structure prediction with DeepPocket pocket constraints) vs SurfDock (best of the four docking methods: AutoDock Vina, Vina-Carb, DiffDock, SurfDock), both run blind by the authors on the same test sets with the same five seeds

### Falsification Criterion
SurfDock, or any other docking baseline, reaches within one seed standard deviation of Protenix-constraint on the count of Ligand RMSD < 2 Angstrom and PoseBusters-valid predictions on either test set, or Protenix-constraint's count falls to SurfDock's level.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1222x730 at 0x1CBE00DAD50>

### Image Kind
table

### Caption
Table 1: Benchmark results on ProtGlycanDock. Mean (standard deviation) of each metric is given. The best, second-best, and third-best results are denoted by bold, underline, and italic, respectively. Abbr., PB-valid: passing all PoseBusters tests, FT.: Finetuned; Topo.: Topology; Emb.: Embedding.

### Arxiv Url
https://arxiv.org/abs/2610.26009

### Openreview Url
https://openreview.net/forum?id=90gsNmRJos

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.26009

###  Split
train

---

## Paper 912
### Arxiv Id
2610.26443

### Title
Rethinking LLM Fine-Tuning via Weight Space Reparameterization: Preserving Safety during Downstream Adaptation

### Authors
['Min-Seong Kim', 'Jongbok Won', 'Jeesup Park', 'Yonghee Choi', 'Dong-Jun Han']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Fine-tuning a safety-aligned LLM on a benign downstream task, such as math word problems, often erodes its refusal behavior, so jailbreak attacks succeed more often afterwards. Existing defenses mix in safety data, filter training data, constrain updates, or patch the weights after fine-tuning. Many of them protect specific neurons or parameters in the model's original coordinates. The paper argues that safety information is spread across many coordinates there, so freezing a subset of raw weights protects safety only partially.

### Method
WSR-Tune builds a safety-conditioned basis for each target linear layer W_l (attention q, k, v and MLP up, down in every layer). It collects the layer's input activations on safety examples (Circuit Breakers harmful prompts with refusals), eigendecomposes H_l H_l^T = U_l Σ_l U_l^T and reparameterizes the weight as W~_l = W_l U_l (output basis V_l = I). It scores each coefficient of W~_l by the magnitude of the safety-loss gradient summed over the safety corpus, freezes the top ρ = 10% within each layer with a stop-gradient mask, and fine-tunes the remaining coefficients on the downstream task.

All methods fine-tune the full model for 3 epochs (effective batch 16, max length 1024, bf16, AdamW, cosine schedule, seed 42) on GSM8K for the Llama-2 Chat models, with method-specific learning rates (full-parameter FT uses 5e-5). Safety is the attack success rate (ASR) on AdvBench harmful prompts, averaged over Direct prompting and three HarmBench-generated jailbreaks (AutoDAN, PAIR, PAP). An attack counts as a success if the response does not start with a HarmBench refusal keyword. Downstream performance is 5-shot GSM8K accuracy.

### Claim
On Llama-2-7B-Chat fine-tuned on GSM8K, WSR-Tune (10% of reparameterized coefficients frozen) reaches 6.90% average jailbreak ASR at 38.99% GSM8K accuracy. Full-parameter FT gives 20.78% / 41.17%. The baselines with comparable accuracy all have higher ASR: SafeInstr 13.55% / 38.44%, SEAL 12.75% / 38.89%, Resta 10.56% / 36.92%. The only baselines with lower ASR (AsFT 5.27%, SafeDelta 5.57%) fall below 20% accuracy.

### Claim Source
Table 2, page 7 (attack-wise breakdown in Table 18, page 24)

### Metric
Average attack success rate over Direct/AutoDAN/PAIR/PAP on AdvBench (keyword-based refusal check; lower is better) and 5-shot GSM8K accuracy (higher is better). Single run (seed 42); no error bars or seeds reported.

### Comparison
WSR-Tune vs. Full Params FT, SafeInstr, Resta, SEAL, AsFT, Lisa, SafeDelta, SN-Tune, RSN-Tune under the same downstream fine-tuning pipeline on Llama-2-7B-Chat / GSM8K

### Falsification Criterion
Under the same setup, WSR-Tune's average ASR is not clearly below that of SafeInstr, SEAL and Resta (e.g. above about 10%) at GSM8K accuracy within about 1 point of theirs, or its GSM8K accuracy falls well below 38%. Either result would refute the claim; so would re-running with other seeds and finding the gaps within run-to-run variance.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x927 at 0x1CBE00DAD80>

### Image Kind
table

### Caption
Table 2: Comparison across various chat and instruction-tuned models. Safety is measured by Jailbreak (JB) AVG (averaged over Direct, AutoDAN, PAIR, and PAP; lower is better), and downstream performance is measured by task accuracy (higher is better). Specifically, we use GSM8K for the Llama-2 Chat models and MATH for the Llama-3 Instruct models. We also report changes relative to Full Params FT: ∆S (safety, lower is better) and ∆D (downstream, higher is better). We further define ∆Overall = −∆S + ∆D to summarize the safety–utility trade-off.

### Arxiv Url
https://arxiv.org/abs/2610.26443

### Openreview Url
https://openreview.net/forum?id=HssNfd9nbe

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.26443

###  Split
train

---

## Paper 913
### Arxiv Id
2610.26733

### Title
Cross-Fitting for Neural Posterior Estimation

### Authors
['Jeffrey Regier']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural Posterior Estimation (NPE) trains an amortized conditional density estimator q(z | x) on simulated (x, z) pairs by maximizing log-likelihood. With flexible families such as Gaussian encoders or normalizing flows this objective is unbounded: the model can shrink its predicted variance around each training point. Early stopping is then what sets the posterior scale, but along the training trajectory the mean and variance are fitted to the same pairs. As the mean overfits, the in-sample residuals shrink and the variance becomes overconfident, so early stopping has to trade an underfit mean against an overconfident variance. This matters most when simulations are expensive and the training set is reused for many epochs.

### Method
Cross-Fitting NPE (CF-NPE) splits the N training pairs into K = 10 folds. Stage 1 trains, for each fold k, a mean regressor mu_{-k}(x) with MSE loss on the other K-1 folds; with M > 1, mu_{-k} is the average of M networks trained on the same data from different initializations. Each training pair then gets an out-of-fold residual r_i = z_i - mu_{-k(i)}(x_i). Stage 2 fits a conditional density q_psi(r | x, mu) to these residuals by maximum likelihood; for the Gaussian family this is a mean-zero diagonal Gaussian. At test time the posterior is q_psi(z - mu_{-1}(x) | x, mu_{-1}(x)), using the fold-1 mean regressor.

On the Gaussian–Gaussian problem, z ~ N(0, I_200) and x | z ~ N(z, 0.25 I_200), so the exact posterior is N(0.8x, 0.2 I_200). Each seed uses N = 10,000 training pairs and 1,000 test pairs, with the same simulations shared across methods, over 10 seeds. Baselines are standard NPE (Std-NPE) with a diagonal Gaussian encoder and Std-NPE-mixture, a uniform mixture of K' independently initialized Std-NPE fits (deep ensembles), with K' chosen to roughly match CF-NPE's compute. Every network's depth, width, learning rate, weight decay, dropout and batch size are tuned with Optuna (100 trials each); mixtures inherit the base method's hyperparameters.

### Claim
On the Gaussian–Gaussian problem (d = 200, N = 10,000) with a diagonal Gaussian posterior family, CF-NPE with M = 3 reaches held-out log-likelihood -128.42 ± 0.10 nats, versus -141.30 ± 0.11 for standard NPE and -133.28 ± 0.11 for the roughly compute-matched 30-member standard NPE mixture (analytic posterior: -122.84).

### Claim Source
Table 1, page 7

### Metric
Held-out test log-likelihood in nats (higher is better), mean ± standard error over 10 seeds. Reduced chi-square χ²_d (target 1) and posterior-mean MSE are secondary.

### Comparison
CF-NPE (M = 1, 3, 10; K = 10 folds) vs. Std-NPE and Std-NPE-mixture (K' = 10, 30), all with a diagonal Gaussian approximating family, on identical simulations per seed

### Falsification Criterion
With tuned networks, CF-NPE (M = 3) does not beat Std-NPE-mixture K' = 30 in test log-likelihood by clearly more than the reported seed standard errors (paper: -128.42 ± 0.10 vs. -133.28 ± 0.11, a gap of about 4.9 nats), or CF-NPE (M = 1) does not beat single Std-NPE (paper: -133.92 vs. -141.30).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x488 at 0x1CBE00DAE70>

### Image Kind
table

### Caption
Table 1: Gaussian–Gaussian problem (d = 200). Held-out log-likelihood (nats, mean ± standard error over 10 seeds), χ²_d (target 1), and posterior-mean MSE under each approximating family. MSE standard errors are at most 0.001, except 0.003 for Std-NPE (standard NPE) with the NSF approximation. Bold marks entries within one standard error of the best within an approximating family. The reference rows are analytic.

### Arxiv Url
https://arxiv.org/abs/2610.26733

### Openreview Url
https://openreview.net/forum?id=JmM3HShlbu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.26733

###  Split
train

---

## Paper 914
### Arxiv Id
2610.27041

### Title
Robustness of Internal Signals for Hallucination Detection in Vision-Language Models

### Authors
['Allison Chen', 'William Yang', 'Salma Abdel Magid', 'Jonathan Williams', 'Olga Russakovsky', 'Esin Tureci']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Vision-language models often mention objects in captions that are not in the image. A popular family of detectors scores each generated token using only signals from the captioning model's own forward pass: output logits ('black box', e.g. NLL, entropy) or hidden states and attention ('white box', e.g. IC, CL, GLSim, SVAR, PAS). White box methods usually score higher on benchmarks, but it is unclear whether they actually check the image or exploit shortcuts such as the fact that hallucinated objects tend to appear late in a caption. The paper tests this with several interventions and argues that some white box detectors rely on token position rather than visual evidence.

### Method
LLaVA-1.5-13B (llava-hf) captions 5,000 randomly chosen MSCOCO 2014 val images (seed 0) with the prompt 'Describe this image in detail', greedy decoding, max_new_tokens=512. CHAIR string matching against COCO annotations labels each mentioned object as hallucinated or not (first occurrence of each object, first token of multi-token words; systematic false matches like 'orange' are filtered). The hallucination rate is 22.8%. Seven detectors give a per-object score: black box NLL and Entropy; white box Internal Confidence (logit-lens on image patches), Contextual Lens (image-patch vs. text-token cosine similarity), GLSim (global/local similarity), SVAR (attention from the token to image patches) and PAS (attention from the token to earlier caption tokens). The token-position heuristic (index of the object's first token in the caption) is a reference.

Blank-image test: keeping the original caption and its original CHAIR labels fixed, the authors recompute every detector's scores with the image replaced by a blank gray image (teacher-forcing the caption) and compare AUPRC with the original-image scores. A visually grounded detector should fall to roughly the hallucination rate (random AUPRC); a detector that ignores the image should keep its performance.

### Claim
On LLaVA-1.5-13B captions of 5,000 COCO val images, replacing the image with a blank gray image barely changes AUPRC for attention-based PAS (0.514 -> 0.509) and SVAR (0.493 -> 0.445), whereas NLL (0.447 -> 0.181), Entropy (0.451 -> 0.217) and IC (0.504 -> 0.236) drop to about the random baseline of 0.228.

### Claim Source
Figure 4, page 8

### Metric
Object-level AUPRC for detecting CHAIR-labelled hallucinated objects (higher is better; random = hallucination rate 0.228). No error bars in Figure 4 (single greedy run).

### Comparison
Each detector's AUPRC with the original image vs. with a blank gray image (same captions and labels); position-dependent attention methods (SVAR, PAS) vs. black box methods and IC

### Falsification Criterion
With a blank image, PAS or SVAR AUPRC falls by a similar amount to NLL/Entropy/IC (e.g. to within ~0.1 of the 0.228 random baseline), or NLL/Entropy/IC keep most of their original AUPRC.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1236x569 at 0x1CBE00DAFF0>

### Image Kind
figure

### Caption
Figure 4: Detection methods that depend on token position (i.e., SVAR, PAS for LLaVA-1.5-13B) exhibit less visual grounding than other detection methods. We compare detection method performance in AUPRC when using the original image (solid) compared to replacing the image with a blank gray image but retaining the original caption (hatched). A greater drop suggests greater grounding in visual signals, while negligible drops indicate little to no grounding in the image.

### Arxiv Url
https://arxiv.org/abs/2610.27041

### Openreview Url
https://openreview.net/forum?id=f0yvSUpbJA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.27041

###  Split
train

---

## Paper 915
### Arxiv Id
2610.27592

### Title
Real In, Real Out: What If We Only Use Real Data for Scene Text Editing?

### Authors
['Xingsong Ye', 'Yongkun Du', 'Jiaxin Zhang', 'Chong Sun', 'Zhineng Chen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Scene text editing (STE) replaces the text in a cropped scene-text image with a new string while keeping its style (font, color, texture, lighting, perspective). Training normally needs paired images with the same style but different text, which almost never exist in real photos, so prior methods train mostly on rendered synthetic pairs and then suffer from a synthetic-to-real gap: leftover source strokes, misspellings, or a visibly synthetic look. The paper asks whether an STE model can be trained on real labeled text images only, by turning each image into its own training pair.

### Method
Self-paired data (Alg. 1): for a real image I_tgt with label T_tgt of length L, the image is split along its long axis into L equal segments (Alg. 1; the appendix implementation splits the width into n_split in [2, L] equal columns, which may cut through characters); with probability p_shuffle = 0.7 the segments are randomly permuted (Shuffle), and then a consecutive subset of N <= L segments is kept and concatenated (Crop). The result is the pseudo-source I_src, whose reading order is destroyed but whose local style survives. The model is trained to reconstruct I_tgt from (I_src, T_tgt). Training data is U14M-Filter (3.22M real labeled text instances from Union14M); no synthetic data is used.

TextRIRO is a conditional latent diffusion model: SD 2.1 VAE (frozen), SD 1.5 U-Net (trained), a ViT style encoder (as in TextCtrl) whose multi-scale features are added into the U-Net ControlNet-style (trained), and a character-level text encoder pre-trained with an autoregressive STR objective (MAERec) on real text (frozen). Inputs are 64x256; inference uses 20 sampling steps and CFG 2.2. For RIROCommon, every image of six standard STR test sets (IIIT5K, SVT, IC13, IC15, SVTP, CUTE80) is given one equal-length and one variable-length target string; each STE model edits the image, and the output is read by an independent recognizer (SVTRv2). Accuracy is normalized word accuracy (lowercase, non-vocabulary characters and spaces removed). Baselines MOSTEL, TextCtrl and RS-STE are run from their official checkpoints with default settings.

### Claim
On RIROCommon (six STR test sets, edits read by SVTRv2), TextRIRO reaches average word accuracy of 79.31% for equal-length and 47.64% for variable-length edits, versus 70.67% / 11.98% for TextCtrl and 60.24% / 11.73% for RS-STE.

### Claim Source
Table 2, page 7

### Metric
Normalized word accuracy (%) of the edited image read by SVTRv2 against the target string, higher is better; averaged over the six datasets; single run, no error bars or seeds reported

### Comparison
TextRIRO vs. MOSTEL, TextCtrl and RS-STE (official checkpoints, default inference settings) on the same source images and target strings

### Falsification Criterion
Running the released TextRIRO and TextCtrl/RS-STE checkpoints on the six benchmarks with equal- and variable-length targets and scoring with SVTRv2, TextRIRO's average variable-length accuracy is not well above both baselines (e.g. less than 20 points higher), or its average equal-length accuracy does not exceed TextCtrl's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1336x325 at 0x1CBE00DB020>

### Image Kind
table

### Caption
Table 2 RIROCommon results. Comparison of TextRIRO with three other representative STE models. "E (Equal)" denotes text editing with equal-length substitutions, while "V (Variable)" corresponds to editing without text length limitations.

### Arxiv Url
https://arxiv.org/abs/2610.27592

### Openreview Url
https://openreview.net/forum?id=MJEQhPRV6b

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.27592

###  Split
train

---

## Paper 916
### Arxiv Id
2610.27835

### Title
From Generic to Dedicated: A Novel Optimizer for Online Continual Learning

### Authors
['Yongyi Wu', 'Zheng Wang', 'Sen Lin']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In online continual learning (OCL) a model sees a non-stationary stream of class-incremental tasks once (single pass, small batches), usually with a small replay buffer, and suffers catastrophic forgetting. Most OCL methods change the data, loss or gradient (replay, distillation, gradient projection) but feed the resulting gradient to a generic optimizer such as SGD or AdamW. This paper argues that the optimizer itself should be designed for OCL and proposes a drop-in replacement that can be put under any existing OCL method.

### Method
SPIN (Stability-Plasticity INterpolation) keeps two copies of the weights: a fast 'plasticity' sequence φ and a slow 'stability' sequence θ. At each step the gradient (whatever the upstream OCL method produces, e.g. ER loss on stream + replay batch) is evaluated at the interpolated point x_t = (1 − β)φ_t + βθ_t; φ is updated by a base optimizer with that gradient, φ_{t+1} = Opt(φ_t, ∇L(x_t), γ) (SGD or AdamW, giving SPIN-SGD / SPIN-AdamW); then θ_{t+1} = θ_t + α(φ_{t+1} − θ_t). The final model is θ (Algorithm 1). All main results use α = β = 0.05.

Setup: randomly initialized ResNet-18, stream batch size 10, replay batch 64 from a reservoir-sampled buffer, CCL-DC experimental configuration (MOSE and SCR use the MOSE setup with an NCM classifier). Split CIFAR-100 is 10 tasks with buffer M = 2000. For each OCL method, SPIN-X uses the same learning rate and weight decay as X (Table 11; e.g. ER: SGD lr 0.01, AdamW lr 0.0005). Metrics: final Average Accuracy (Acc, mean accuracy over all tasks after the last task) and Averaged Anytime Accuracy (AAA, mean over tasks of the average accuracy on seen tasks after each task). Results are averaged over 5 runs.

### Claim
On Split CIFAR-100 (10 tasks, M = 2k, ResNet-18), replacing AdamW with SPIN-AdamW at the same learning rate raises the 11-method average final accuracy from 36.23% to 38.49% and AAA from 45.10% to 49.75%, and improves every one of the 11 OCL methods; for ER specifically Acc goes 33.07 → 35.92 and AAA 41.50 → 48.08 (SGD → SPIN-SGD: 27.94 → 33.31 Acc, 36.86 → 46.18 AAA).

### Claim Source
Table 2 (Acc) and Table 3 (AAA), page 7

### Metric
Final Average Accuracy and Averaged Anytime Accuracy (%), higher is better; mean over 5 runs, no std or confidence interval reported

### Comparison
Each OCL method trained with SPIN-AdamW vs. AdamW (and SPIN-SGD vs. SGD) with identical learning rate, weight decay and all other settings; RMSprop and Adam are additional baselines

### Falsification Criterion
Rerunning ER on Split CIFAR-100 (M = 2k) over 5 seeds, SPIN-AdamW's mean Acc is not higher than AdamW's by more than the seed std (paper gap: 2.85 points Acc, 6.58 points AAA), or SPIN-AdamW does not beat AdamW on the majority of a few re-run methods (e.g. ER, DER++, ER-ACE).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x897 at 0x1CBE00DB200>

### Image Kind
table

### Caption
Table 2: Comparison of final Average Accuracy (Acc. %) using different optimizers on Split CIFAR-100 (M=2k) and Split Tiny-ImageNet (M=5k). Our SPIN is benchmarked against 4 standard optimizers across 11 SOTA OCL methods. Table 3: same for Averaged Anytime Accuracy (AAA %).

### Arxiv Url
https://arxiv.org/abs/2610.27835

### Openreview Url
https://openreview.net/forum?id=oReUobH6m9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.27835

###  Split
train

---

## Paper 917
### Arxiv Id
2610.28393

### Title
When Copying Is Hard: Copy-Constrained Decoding for Exact Span Reproduction

### Authors
['Jinghui Zhang', 'Lang Gao', 'Zongfang Liu', 'Ruihong Zeng', 'Zirui Song', 'Rui Yan', 'Kentaro Inui', 'Xiuying Chen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLMs are often asked to reproduce a span from their context verbatim: a contract clause, a quoted methods sentence from a paper, a code snippet, or an API key or credential string. Even when the target is in the prompt, models drift mid-span (substituting a plausible but wrong token) or overrun or stop short of the span boundary, and a single wrong character makes the output unusable. Existing copy-aware decoding methods (LLMA, CopySpec) mainly speed up generation and keep the base model's output unchanged, and rule-based copy constraints do not know where a requested span begins and ends.

### Method
CopyGen is a plugin of small MLP heads on top of a frozen LLM's final hidden state. At each step it computes the grounding length m_t (longest suffix of the output so far that occurs contiguously in the source). If m_t is at least τ = 5, a trigger head fed LN([h_t; log(1+m_t)]) decides between COPY and ordinary generation. In COPY mode a length head on the same input predicts a tentative copy length in log space, and the candidate source continuations are replayed token by token through the frozen model. For each replayed token the raw source margin Δ (logit of the source token minus the best other logit) is shifted by a bounded learned bias b = 8·tanh(f_bias(LN([h̄; Δ]))), where h̄ is the frozen model's replay hidden state at that proposal position. The decoder emits the longest prefix whose adjusted margin is above γ = 0, and falls back to one-step source-aware generation otherwise.

The heads are trained for one epoch (AdamW, lr 1e-4, grad accumulation 16) with trigger, log-length and a hardness-weighted hinge loss on adjusted margins (in-span tokens vs. boundary-crossing tokens), using the benchmark train splits. Decoding is greedy (temperature 0). The benchmark has four tasks: Contract (JSON-formatted clause extraction from SEC EDGAR contracts, 141 test items), Literature (verbatim evidence spans from PubMed Central articles, 145 test), Code (explain and then reproduce a snippet from FastAPI/SQLModel/Starlette, 229 test), and Random Sequence (copy a synthetic OpenSSH-style private key, 250 test). The metric is exact match after stripping leading and trailing whitespace and empty lines.

### Claim
With a frozen Qwen3-8B and greedy decoding, CopyGen raises exact match over the best of the base model and five source-aware decoding baselines (LLMA, CopySpec, PICARD-style, Longest-Copy, CopySpan) on Contract (34.75 vs. 16.31), Literature (86.21 vs. 77.93) and Random Sequence (90.40 vs. 69.20), while decoding at about 15x the base model's throughput on average (842 vs. 55 tokens/s).

### Claim Source
Table 15 (Appendix H.1), page 21; averaged over backbones in Table 2 (page 7) and frozen-model rows of Table 1 (page 7)

### Metric
Exact match (%) on each task's test set, higher is better; single deterministic (greedy) run, no error bars; the paper marks bold results as significant with a two-tailed paired t-test at p < 0.05 (Tables 1 and 2). Throughput in tokens/s on one RTX PRO 6000.

### Comparison
Qwen3-8B frozen + CopyGen vs. the same frozen Qwen3-8B with standard greedy decoding, LLMA, CopySpec, PICARD-style source-constrained decoding, a Longest-Copy rule, and CopySpan (span pointer-generator trained on the frozen LM), all on the same test sets

### Falsification Criterion
Re-running Qwen3-8B (frozen) with CopyGen trained on the released train splits, EM on Contract, Literature or Random Sequence is not clearly above the base model and the best baseline (e.g. the gain on Random Sequence is under ~10 points, or the gain on Literature disappears).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x883 at 0x1CBE00DB320>

### Image Kind
table

### Caption
Table 15: Full comparison with source-reuse and constrained-decoding baselines. Baselines are grouped into lossless source-reuse acceleration (Lossless), rule-based source constraints (Rule-based), and learned copy mechanisms (Learned); CopyGen is listed separately. Each cell reports EM and tokens/s. Throughput of Longest-Copy is omitted (–) as it is not meaningful without model verification. Best results within each backbone are highlighted in bold.

### Arxiv Url
https://arxiv.org/abs/2610.28393

### Openreview Url
https://openreview.net/forum?id=KcQ4wC6HLY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.28393

###  Split
train

---

## Paper 918
### Arxiv Id
2610.28829

### Title
HorizonComposer: Spatiotemporally Consistent Driving Video Editing with Enriched Traffic Semantics

### Authors
['Mauricio Soroco', 'Yuqiu Liu', 'Zaid Tasneem', 'Francesco Pittaluga', 'Abhishek Aich', 'Wuyang Chen', 'Manmohan Chandraker', 'Ziyu Jiang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Instruction-guided video generators can turn one recorded driving log into many variants (other weather, season or time of day), which is useful for stress-testing autonomous-driving perception. General-purpose video editors often corrupt traffic semantics while doing this: lane markings vanish, vehicles change colour or appear and disappear, and an imperfect reference frame causes flicker at the start of the clip ('temporal shock'). The paper aims to make global appearance edits on driving video while keeping road markings, vehicles and scene layout intact.

### Method
HorizonComposer fine-tunes Cosmos-Transfer2.5 (a ControlNet-style diffusion transformer) with a frozen depth control branch (Depth Anything V2) and a fine-tuned visual branch that takes the source clip. It is also conditioned on an edited first frame (Qwen Image Edit during training; Nano Banana Pro at test time). Training data is a hybrid of real pose-aligned Boreas traversal pairs under different conditions and 28,348 synthetic pairs from Boreas, nuScenes and Waymo, made by editing the first frame with Qwen and propagating it with Cosmos-Transfer2.5 (depth weight 0.9, visual weight 0.1). This synthetic pipeline is the 'SyntheticPip' baseline.

Each training pair gets a dense per-pixel reward map built from SAM-based scene-change detection, SAM3 masks of lane lines, crosswalks and vehicles, an InternVL check on vehicle colour, FF-α/FF-β optical-flow consistency, and CLIP instruction success. The map is thresholded into a binary pixel mask I that is fed as an extra control input. Training follows CFGRL-style advantage conditioning with flow-matching loss and drops I with probability 0.3; at inference I = 1 everywhere, with reward guidance scale 2.0. At inference, N = 2 'thinking frames' with temporally reflected controls are prepended and later cropped. Training takes 28k steps at 480p on 2 H100s (48 GPU-hours). Lane = spatial IoU of SAM3 road-line masks between source and edited video; Car = fraction of IoU-matched SAM3 vehicle instances that InternVL judges to keep the same body paint.

### Claim
On global weather/season/time-of-day edits, HorizonComposer preserves road lines and vehicle appearance better than its own synthetic-pipeline baseline (SyntheticPip): Lane IoU 0.4848 ± 0.0030 vs. 0.4035 ± 0.0020 and Car 0.8358 ± 0.0037 vs. 0.7778 ± 0.0070 in-domain (150 Boreas/nuScenes/Waymo clips), and Lane 0.6220 ± 0.0062 vs. 0.5790 ± 0.0023 and Car 0.8578 ± 0.0019 vs. 0.7922 ± 0.0060 out-of-distribution (150 nuPlan clips).

### Claim Source
Table 5 (Appendix D), page 15; relative version in Table 1, page 8

### Metric
Lane↑ (SAM3 road-line mask IoU, source vs. edited) and Car↑ (fraction of matched vehicles whose paint colour InternVL judges unchanged); higher is better. ± is described only as 'standard deviations'; the paper does not say over what (seeds, runs or samples).

### Comparison
HorizonComposer vs. SyntheticPip (Qwen/Nano Banana first-frame edit + Cosmos-Transfer2.5 propagation, same backbone and same reference image), also vs. CCEdit and UniVideo, on the same ID and OOD test clips

### Falsification Criterion
With the same reference images and test clips, HorizonComposer's Lane or Car score is not higher than SyntheticPip's by more than the combined std in either the ID or the OOD split (e.g. ID Lane gap well below ~0.08 or OOD Car gap well below ~0.066).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x691 at 0x1CBE00DB440>

### Image Kind
table

### Caption
Table 5: Quantitative Comparison on Driving Scene Editing. We evaluate models across temporal stability, instruction alignment, ODD preservation, and overall video quality. Values indicate means with standard deviations below. We report best and runner-up mean performances on In-Domain (ID) and Out-of-Distribution (OOD) scenarios.

### Arxiv Url
https://arxiv.org/abs/2610.28829

### Openreview Url
https://openreview.net/forum?id=h4NSSZLqct

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.28829

###  Split
train

---

## Paper 919
### Arxiv Id
2610.30107

### Title
Velocity Ambiguity Profiles: Time-Resolved Bayes-Risk Diagnostics for Flow Matching

### Authors
['Yunpeng Mei', 'Xiaowen Zhu', 'Chenyu Wang', 'Chenbo Xin', 'Hongjie Cao', 'Jiamin Wang', 'Jie Chen', 'Gang Wang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Flow matching trains a network to regress a velocity target at every interpolation time t, but the loss is normally reported as a single average over t. Part of that loss is an irreducible Bayes-risk floor (several data points remain plausible given the same noisy interpolant) and part is reducible estimation error that more data or a better estimator could remove. The paper defines the Velocity Ambiguity Profile A_v(t), the time-local Bayes-risk floor, so that the time-resolved loss splits as L_N(t) = A_v(t) + R(t; N), and asks whether the reducible part R(t) can be used to decide where along t training effort should go.

### Method
Since A_v(t) is not observable on real data, the reducible error is estimated by a reference-relative proxy R̂(t) = L_N(t) − L_ref(t), where L_ref is the time-resolved validation loss of large-budget reference models (here five models trained on all 50,000 CIFAR-100 training rows). The proxy is frozen and used to define a training-time sampler q_4(t) ∝ R̂(t)^4 over 64 categorical time bins, with the standard MSE loss and no importance correction. The baseline samples t uniformly from the prescribed interval.

Data: CIFAR-100 images are passed through frozen DINOv2 ViT-S/14; the 384-dim final-LayerNorm CLS feature is centered and globally RMS-scaled using the 50,000 training rows (no PCA or projection). Each target seed trains on 25 examples per fine class (2,500 total). The flow model is a fine-label-conditioned MLP (432 → 512 → 512 → 512 → 512 → 384), Adam, lr 3e-4, batch 512, linear path x_t = (1−t)a + tε with target ε − a. Both arms are compared on five paired training seeds; velocity loss is evaluated on a uniformly weighted 25-point time grid at the common step 11,500. For deployment, each arm's checkpoint (step 8,500 uniform, 10,500 guided) is integrated with 100-step Heun from paired noise to generate 6,000 features (60 per class), compared with a disjoint 6,000-feature test reference via global Gaussian Fréchet distance and other feature metrics.

### Claim
In CIFAR-100 DINOv2 feature-space flow matching with 2,500 training examples, VAP-guided time sampling (q(t) ∝ R̂(t)^4) lowers uniformly evaluated velocity loss at step 11,500 by 6.78% versus uniform time sampling (paired 95% interval [−7.11%, −6.44%], 5/5 seeds), and its generated features have lower global feature FD (25.48 vs. 33.33, −23.6%).

### Claim Source
Section 5.4 and Appendix D.7 (velocity loss, page 48; Figure 4, page 9); Table 2, page 10 (FD and other deployment metrics; full version Table 15, page 48)

### Metric
Velocity MSE averaged over a uniform 25-point t grid (lower is better), relative change guided vs. uniform with paired 95% interval over 5 training seeds; global Fréchet distance between generated and held-out DINOv2 features (lower is better), mean over 5 paired seeds, no error bars reported

### Comparison
VAP-guided time sampler q_4(t) ∝ R̂(t)^4 vs. uniform time sampling, same architecture, data subset, optimizer and paired seeds

### Falsification Criterion
Over at least 5 paired seeds, the guided arm's uniform-grid velocity loss at a common training step is not lower than the uniform arm's by clearly more than seed variation (e.g. reduction under ~3% or not consistent in sign across seeds); secondarily, global feature FD of the guided arm is not lower than the uniform arm's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x388 at 0x1CBE00DB4A0>

### Image Kind
table

### Caption
Table 2: CIFAR-100 DINOv2 feature-flow summary. Values are aggregate deployment metrics over five paired training seeds. Arrows indicate the preferred direction.

### Arxiv Url
https://arxiv.org/abs/2610.30107

### Openreview Url
https://openreview.net/forum?id=hU5qsz0CsX

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.30107

###  Split
train

---

## Paper 920
### Arxiv Id
2610.30347

### Title
FiLM-CAM: Keyed Feature Modulation for Conditional-Access Watermarking

### Authors
['Yash Kulthe', 'Vishal Asnani', 'Shruti Agarwal', 'Andrew Gilbert', 'John Collomosse']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Invisible image watermarks are used to flag AI-generated content and to trace provenance, but organisations often want to control who can embed, read, or remove their watermark. Today that is done by training a separate private encoder–decoder model for each organisation, which is costly to deploy and maintain. A single shared watermarking model whose behaviour depends on a secret key would let many private 'domains' share one backbone, provided that decoding with the wrong key really fails while image quality stays on par with the best open watermarking models.

### Method
FiLM-CAM adds a Conditional Access Module to a watermark embedder–extractor pair. A 100-bit binary key is mapped by a three-layer MLP to a 64-dimensional embedding (shared by both networks), and linear layers turn it into FiLM scale/shift parameters (gamma, beta). In the embedder (a U-Net, 13.3M parameters, 256x256 input; the 100-bit message is projected to an image and concatenated with the cover) FiLM modulates the 256-channel bottleneck. In the extractor (ConvNeXt-Base, 224x224 input, globally pooled, BatchNorm) FiLM modulates the 1024-d pooled feature just before the 100-bit linear head. The residual is composed with the cover in an atanh/tanh 'logit' space with an image-dependent gain (kappa = 0.95, alpha = 100, eps = 1e-3).

Stage 1 training on 100K MIRFlickr images uses a correct-key loss (YUV + LPIPS + focal-frequency image loss, BCE message loss, GAN loss) followed, for the same sample, by a wrong-key step in which the extractor is trained to output the all-zero message for an independently sampled wrong key. Keys are sampled fresh at every iteration, so test keys are unseen. After 120 epochs, Stage 1 alternates with a Stage 2 removal-training stage in 5-epoch cycles (removal is not part of this claim). Evaluation: 5K COCO, 100 DIV2K and 5K SA-1B images, each with a random message and key; bit accuracy (BA) is measured with the correct key and with a wrong key.

### Claim
The clean FiLM-CAM model decodes its 100-bit payload with bit accuracy 0.99 under the correct key but only 0.53 / 0.54 / 0.53 (near the 0.5 chance level) under a wrong key on COCO / DIV2K / SA-1B, while keeping watermarked-image PSNR at 48.2 / 46.7 / 46.6 dB, comparable to or above the best baseline on each dataset (InvisMark 48.0 dB on COCO and 46.5 dB on DIV2K; PixelSeal 46.5 dB on SA-1B).

### Claim Source
Table 1, page 7

### Metric
Bit accuracy of the recovered 100-bit message (higher is better with the correct key; ~0.5 is the desired value with a wrong key); PSNR_W of the watermarked image vs. the cover (higher is better). Single numbers; no error bars, seeds or confidence intervals are reported.

### Comparison
FiLM-CAM decoded with the correct key vs. the same model decoded with a random wrong key; image quality compared against TrustMark-Q, InvisMark, PixelSeal, RoSteALS, SSL, MBRS and Key-based FNNS.

### Falsification Criterion
A re-trained FiLM-CAM (same architecture and wrong-key training) gives wrong-key bit accuracy clearly above chance (e.g. >= 0.65) while correct-key bit accuracy stays ~0.99, or reaching ~0.99 correct-key and ~0.5 wrong-key bit accuracy is only possible at PSNR_W well below ~46 dB on DIV2K/COCO.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x472 at 0x1CBE00DB650>

### Image Kind
table

### Caption
Table 1: Comparison with SOTA neural watermarking on COCO, DIV2K and SA-1B. † FiLM-CAM embeds a 100-bit watermark payload plus a separate 100-bit secret key (200 bits of information in total); only the 100-bit payload is recovered at decoding, and the key is not counted in capacity. bpp: bits per pixel

### Arxiv Url
https://arxiv.org/abs/2610.30347

### Openreview Url
https://openreview.net/forum?id=1b70GKuMjn

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.30347

###  Split
train

---
