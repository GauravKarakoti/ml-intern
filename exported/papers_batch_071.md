# NeurIPS 2026 Papers — Batch 71

## Paper 701
### Arxiv Id
2607.05171

### Title
RABBiT: Rapidly adaptive BOLD foundation model via brain-tuning for accurate zero-shot and few-shot prediction of speech-elicited responses in the brain

### Authors
['Omer Moussa', 'Mariya Toneva']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Encoding models that predict fMRI responses to natural speech usually fit a separate voxel-wise ridge regression for each participant. This needs a lot of fMRI data per person and hundreds of millions of readout parameters. Recent foundation-style brain encoders (e.g. TRIBEv2) predict group responses zero-shot, but they are large and not built for cheap adaptation to a new individual. A model that predicts the shared response across listeners and adapts to a new listener from a few minutes of data would make population-scale language neuroscience much cheaper.

### Method
RABBiT is an audio-to-fMRI encoder (~12.9M trainable parameters) trained on the Friends subset of CourtoisNeuroMod (6 participants, ~565K TRs) and projected to 30 bilateral HCP-MMP1 ROIs on fsaverage6 (~41K vertices). Wav2Vec2.0-base is brain-tuned with rank-8 LoRA. A 2-layer Temporal Brain Transformer (8 heads, hidden 256) uses one learned query per ROI that cross-attends over the speech tokens and produces a per-ROI latent z_i. A Shared-Idiosyncratic Decomposition (SID) maps z_i to vertices as pi_i(z_i) Phi_i + rho_i(z_i) Delta_{i,s}, where Phi_i is a shared rank-100 basis and Delta_{i,s} is a per-subject rank-15 deviation basis (initialized from PCA/SVD of training responses). For an unseen subject, Delta is replaced by the average over the training subjects.

Few-shot adaptation: on the Narratives story 21styear (19 held-out participants after one exclusion), the last 400 TRs are a fixed test segment and a contiguous prefix of 200/400/800/1200/1600 TRs (~5-40 min) is the calibration data. RABBiT freezes everything except the per-ROI deviation coefficient maps rho_i (~115K parameters) and trains them with a correlation loss plus an anchor penalty (lambda=5e-5). Baselines fit on the same calibration window: (a) voxel-wise ridge (FIR delays, CV alpha, ~222M parameters) on pretrained Wav2Vec2.0 features, (b) the same ridge on multi-brain-tuned Wav2Vec2.0 features, and (c) No-SID RABBiT, where SID is replaced by a per-ROI linear readout (~10.6M parameters) that is fine-tuned the same way. The metric is per-subject vertex-mean Pearson r on the test segment over language ROIs, compared with paired two-sided t-tests across the 19 participants.

### Claim
On 21styear (n=19 unseen participants), with 10 minutes of calibration data RABBiT few-shot (updating ~115K parameters) beats the No-SID fine-tune by Δr=+0.021 (paired p<0.001), which in turn is a non-significant +0.005 over brain-tuned voxel-wise ridge (p=0.108); RABBiT few-shot vs. that ridge is p<0.001 (~+0.026 summing the two adjacent Δs). RABBiT few-shot significantly beats ridge at every calibration size from 5 to 40 minutes.

### Claim Source
Table 3, page 23 (Appendix E.5); curves in Figure 4a, page 10

### Metric
Language-aggregate per-subject vertex-mean Pearson r on a fixed held-out 400-TR test segment (higher is better); Δr between conditions with paired two-sided t-tests across 19 participants. No seeds or CIs are given for the Δ values; Fig. 4a shows ±SE bands across participants.

### Comparison
RABBiT few-shot (SID deviation coefficients only) vs. No-SID direct fine-tune vs. brain-tuned-feature voxel-wise ridge (and pretrained-feature ridge in Fig. 4a), all trained on the same per-participant calibration window

### Falsification Criterion
At 10 minutes of calibration on 21styear, RABBiT few-shot's language-aggregate test r is not significantly higher (paired test across participants) than a properly tuned voxel-wise ridge on brain-tuned Wav2Vec2.0 features, or the gap falls well below about +0.02 r.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x269 at 0x1CBE0020950>

### Image Kind
table

### Caption
Table 3: Pairwise paired two-sided t-tests on the language-aggregate saturation curve. n=19 participants on 21styear; ∆r between consecutive sorted conditions.

### Arxiv Url
https://arxiv.org/abs/2607.05171

### Openreview Url
https://openreview.net/forum?id=zqBwrok09Z

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.05171

###  Split
train

---

## Paper 702
### Arxiv Id
2607.05359

### Title
Graph Sparse Sampling: Breaking the Curse of the Horizon in Continuous MDP Planning

### Authors
['Idan Lev-Yehudi', 'Vadim Indelman']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Online planning in continuous MDPs is usually done with tree search (MCTS with Double Progressive Widening, or Voronoi-based variants such as VPW). Because each state-action pair gets its own sampled successors, the tree branches, and in the worst case the sample budget needed for a given accuracy grows exponentially with the planning horizon (as for Kearns et al.'s Sparse Sampling). This paper proposes a planner that shares one sampled set of successor states across all candidate actions at each depth, which avoids branching, maps onto large fixed-shape GPU batches, and under overlap conditions gives error bounds polynomial in the horizon.

### Method
Graph Sparse Sampling (GSS) builds a layered graph of depth T from the root state. Forward pass: at each depth t, every one of the C_t state nodes draws K_t candidate actions from an action proposal; a state proposal q_t^s is then fitted and a single shared next layer of C_{t+1} states is drawn from it. Leaves get a tail value from a single rollout of a rollout policy. Backward pass: every (node, action) pair gets a self-normalized importance sampling (SNIS) backup over the whole next layer, Q = sum_j rho(j) [r + gamma V_{t+1}^j] / sum_j rho(j) with rho(j) = p(s^j_{t+1} | s, a) / q_t^s(s^j_{t+1}); node values are the max over sampled actions, and the root returns the argmax action. Because Lunar Lander's transition noise is 3D in a 6D state (singular density), the backup uses a smoothed transition density: a Gaussian kernel with bandwidth (0.02, 0.02, 0.005, 0.02, 0.02, 0.002) added to the linearized transition, giving a closed-form Gaussian density. Implemented in JAX.

Lunar Lander (Mern et al. 2021; Appendix B.4): state (x, z, theta, vx, vz, omega), action (Fx in [-5,5], T in [0,15], delta in [-1,1]), dt = 0.4, Gaussian noise on vx, vz (std 0.1) and omega (std 0.01), reward -1000 for crash/out-of-bounds, 100 - |x'| - vz'^2 on landing, -1 otherwise, gamma = 0.99. GSS uses planner horizon 12, rollout and closed-loop cap 24, a brake-near-ground guide/rollout policy, actions mixed from expert primitives, the rollout action, noisy rollout actions and uniform samples, and a next-state proposal that is a diagonal Gaussian fitted to the top-80% (by sample-plus-rollout score) sampled successors, inflated by 1.1. Five budgets range from 10 actions / 384 states (xs) to 50 / 2048 (xl). Baselines DPW and VPW (POMDPs.jl, Julia) use the same brake-near-ground guide and rollout policy, a 35-step closed-loop cap, and per-action wall-clock budgets 0.0001-1.0 s; (c_uct, k_a, alpha_a, k_s, alpha_s) = (60, 1.45, 0.6, 0.1, 0.3).

### Claim
On continuous Lunar Lander with 100 seeds, GSS at the 'large' budget (40 actions, 1536 states per layer, 0.053 s per decision) reaches discounted return 78.641 ± 0.108 (SE), above every DPW and VPW budget from 0.01 s to 1.0 s; the best tree result is VPW at 0.01 s with 74.402 ± 0.353 and the best DPW is 73.582 ± 0.208.

### Claim Source
Table 2, page 22 (Appendix B.4); plotted in Figure 2b, page 8

### Metric
Mean discounted episode return over 100 seeds, higher is better; ± is standard error over seeds

### Comparison
GSS (budgets xs to xl) vs. DPW and VPW tree search at per-action budgets 0.01, 0.0316, 0.1, 0.316 and 1.0 s, all using the same brake-near-ground guide and rollout policy

### Falsification Criterion
With 100+ seeds, GSS at the 40/1536 budget does not exceed the best DPW/VPW budget by more than a few standard errors (e.g. the gap shrinks below ~1 return unit), or a DPW/VPW budget at comparable or larger time matches GSS's ~78.6.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x575 at 0x1CBE0020A40>

### Image Kind
table

### Caption
Table 2: Lunar Lander planner performance from Figure 2b. Return entries are discounted mean episode return ± SE over 100 seeds.

### Arxiv Url
https://arxiv.org/abs/2607.05359

### Openreview Url
https://openreview.net/forum?id=zuBW1RbCZQ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.05359

###  Split
train

---

## Paper 703
### Arxiv Id
2607.06173

### Title
MobileWan: Closing the Quality Gap for Mobile Video Diffusion

### Authors
['Mohsen Ghafoorian', 'Denis Korzhenkov', 'Adil Karjauv', 'Ioannis Lelekas', 'Noor Fathima', 'Spyridon Stasis', 'Animesh Karnewar', 'Amirhossein Habibian']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Text-to-video diffusion transformers that give good quality have billions of parameters and need server GPUs. Earlier on-device video generators use much smaller backbones (0.4 to 1.8B parameters) so they fit the memory and latency limits of a phone, and their quality falls clearly short of server models. The paper asks whether a server-scale 5B video DiT (Wan2.2-5B) can instead be compressed and reformulated so that it runs on a phone NPU while keeping close to server-level quality.

### Method
Starting from Wan2.2-5B fine-tuned to 81x480x832 at 16 FPS, the authors apply four steps in sequence. (1) Learned self-attention head pruning (about 23% of heads) uses per-head sigmoid gates, a sparsity penalty, temperature annealing and high-noise-biased timestep sampling, followed by fine-tuning. (2) Recurrence distillation turns all 30 blocks into a hybrid attention: softmax attention within a local temporal chunk (chunk size 4 latent frames, overlap 2) and causal linear attention with learnable polynomial feature maps for all earlier chunks. The feature maps are first pretrained block-wise with all other weights frozen, then the whole DiT is fine-tuned; at inference the DiT runs as an RNN with constant-size state. (3) Step distillation to 3 sampling steps; the variant carried into Table 5 and the final MobileWan VBench numbers is DMD2 (the DMD loss plus an adversarial loss from a lightweight convolutional discriminator on teacher-network features, which also needs real video data). It scores 84.03 VBench Total at 3 steps in Table 3, versus 83.20 for plain DMD and 82.44 for D-DMD at 3 steps. (4) An efficient VAE decoder (LightX2V with an extended causal look-back window) is fine-tuned.

Quality is measured with VBench (Total, Quality and Semantic scores) on the standard VBench prompt set at 81x480x832. The final 3-step system with the optimized decoder is reported as MobileWan, and the authors state that its DiT checkpoint and sampling code are released. Table 7 lists MobileWan next to server models and to earlier mobile models, including the authors' own Neodragon.

### Claim
MobileWan (DMD2 step-distilled to 3 sampling steps, optimized decoder, 81x480x832) reaches VBench Total 83.79 (Quality 85.16, Semantic 78.32). That is higher than the best previous mobile model from the same group, Neodragon (81.61), and higher than the full-step fine-tuned Wan2.2-5B model it was derived from (83.12).

### Claim Source
Table 7, page 12 (the matched Wan2.2-5B comparison is also in Table 5, page 12)

### Metric
VBench Total score (higher is better), plus Quality and Semantic sub-scores. Single runs; no error bars or seed variation are reported.

### Comparison
MobileWan vs. Neodragon (previous state-of-the-art mobile video DiT) and vs. the fine-tuned Wan2.2-5B starting model; the other mobile and server rows are numbers cited from other papers

### Falsification Criterion
Running the released MobileWan checkpoint and sampling code through the standard VBench protocol gives a Total score at or below Neodragon's 81.61, or clearly below the fine-tuned Wan2.2-5B's 83.12 (for example, by more than about 0.5 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=647x758 at 0x1CBE0020BF0>

### Image Kind
table

### Caption
Table 7: Comparisons with SOTA generic and on-device video diffusion models on VBench.

### Arxiv Url
https://arxiv.org/abs/2607.06173

### Openreview Url
https://openreview.net/forum?id=WL3m8Uy2Gb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.06173

###  Split
train

---

## Paper 704
### Arxiv Id
2607.06617

### Title
Inertia-1: An Open Exploration of Wearable Motion Foundation Models

### Authors
['Zongzhe Xu', 'Aakarsh Anand', 'Sarah Jiang', 'Chuntung Zhuang', 'Zitao Shuai', 'Sriram Sankararaman', 'Yuzhe Yang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Wearable accelerometers record large amounts of unlabeled motion data (e.g. NHANES, UK Biobank), while labeled datasets for human activity recognition (HAR), freezing-of-gait (FoG) detection and disease prediction are small and use different sensors, placements and sampling rates. Previous studies of motion foundation models each varied one design choice under its own setup, so it is unclear whether large-scale self-supervised pretraining reliably helps and which choices matter. Inertia-1 is a benchmark-style study that compares pretraining objectives and sensing configurations under one shared protocol.

### Method
Ten (pre)training approaches are run with a shared configuration: 30 s windows of 20 Hz triaxial wrist accelerometer data, small encoders (~3-10M parameters), AdamW with lr 2e-4, batch 1024, and pretraining on NHANES 2011-2014 accelerometry (~14,000 participants). Self-supervised objectives include masked patch reconstruction (PatchTST: patch length 10, mask ratio 0.4, MSE on masked patches), autoregressive next-patch prediction (ART Transformer, ARG GRU), DINO, SimCLR, SSL-Wearables, RelCon and Self-PAB. The supervised baselines are a 1D ResNet-style CNN (5.0M) and a 1D ViT (5.4M) trained from scratch on each downstream task.

For the claim, each pretrained encoder is frozen and a linear classifier is trained on each of 10 HAR datasets (lr 1e-3, weight decay 0.01). The metric is AUROC on each dataset's test split. The supervised CNN/ViT are trained end-to-end on the same windows.

### Claim
With linear probing, a PatchTST encoder pretrained on NHANES outperforms both supervised-from-scratch baselines (CNN, ViT) in AUROC on OPPORTUNITY (89.8 vs. best supervised 72.9), MHEALTH (98.2 vs. 93.8) and HHAR (93.5 vs. 89.1).

### Claim Source
Table 3, page 7 (full-finetuning numbers in Table 13, page 24)

### Metric
Test AUROC (%) of a linear probe on frozen pretrained features, higher is better; single run, no error bars reported

### Comparison
NHANES-pretrained PatchTST (and other SSL encoders), linear probe, vs. supervised CNN and ViT trained from scratch on the same HAR dataset and input configuration (20 Hz, 30 s, triaxial accelerometer)

### Falsification Criterion
A reproduction in which the NHANES-pretrained PatchTST linear probe does not beat the best supervised baseline by at least ~3 AUROC points on OPPORTUNITY, MHEALTH and HHAR, or in which the OPPORTUNITY gap shrinks well below the reported ~17 points.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1330x555 at 0x1CBE0020D10>

### Image Kind
table

### Caption
Table 3 | Comparisons of SSL models and supervised baselines across all HAR datasets. We report the linear probing AUROC of each model. AUPRC and full finetuning results are in Table 10 & 13.

### Arxiv Url
https://arxiv.org/abs/2607.06617

### Openreview Url
https://openreview.net/forum?id=L4whvxozBR

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.06617

###  Split
train

---

## Paper 705
### Arxiv Id
2607.07026

### Title
Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata

### Authors
['Meihua Dang', 'Stefano Ermon']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Structured outputs such as JSON function calls or SQL are usually enforced in autoregressive LLMs by masking out invalid next tokens left to right. Diffusion language models (dLLMs) such as Dream-7B and LLaDA-8B break this assumption: at each denoising step they sample many positions at once from a fully factorized (mean-field) distribution. Locally valid tokens can then combine into an invalid sequence, so the autoregressive masking trick does not carry over. Without a constraint mechanism, dLLMs often produce malformed structured output, especially under temperature sampling or with few denoising steps.

### Method
The constraint is written as a finite automaton (a DFA for the function-calling tasks, built from the given function schema). The automaton is treated as a chain-structured graphical model (an HMM whose latent states are automaton edges) whose support is exactly the set of accepted length-L strings. At each denoising step, the dLLM's mean-field prediction p_theta(x0_i | x_t) reweights the emission factors of this chain. A sample x0 is then drawn exactly from the constrained posterior p_theta(x0 | x_t) * 1[x0 in C], using a backward pass and ancestral sampling. Greedy decoding takes the argmax under the same distribution. Every intermediate prediction is valid, so the final output satisfies the constraint by construction. Per-position marginals under the constrained distribution replace the model's usual confidence score when choosing which positions to unmask ('Mar' remasking). A log-depth tree version of the sampler (divide and conquer on midpoint states) cuts the sequential depth from O(L) to O(log L).

For BFCL, both Dream-v0-Instruct-7B (entropy remasking) and LLaDA-8B-Instruct (low-confidence remasking, block size 32) generate 256 tokens in 128 denoising steps. The metric is exact match against the ground-truth function call, at temperature 0 (greedy) and temperature 1 (sampling). The baseline is the same model with the same settings but no constraint.

### Claim
On BFCL-Live in JSON format with Dream-7B-Instruct, constrained decoding raises exact-match accuracy from 63.9% to 71.5% under greedy decoding and from 22.3% to 69.0% under temperature-1 sampling, compared with unconstrained decoding of the same model.

### Claim Source
Table 1, page 8

### Metric
Exact-match accuracy (%) against the ground-truth function call, higher is better. No error bars or seed counts are reported for Table 1. CS is the unconstrained baseline's constraint-satisfaction rate.

### Comparison
Dream-7B-Instruct with the paper's automaton-constrained decoding (constrained-marginal remasking) vs. the same model decoded without constraints, same sequence length (256) and steps (128), at T=0 and T=1

### Falsification Criterion
With the same model, prompts, and decoding settings, either (a) under T=1 the constrained decoder's BFCL-Live (JSON) accuracy is not far above unconstrained sampling (e.g. the gain is under ~20 points instead of ~47), or (b) under greedy decoding it does not beat the unconstrained baseline by several points (the paper reports +7.6).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x705 at 0x1CBE0020E30>

### Image Kind
table

### Caption
Table 1: Comparing unconstrained (Base) and constrained (Ours) accuracy (%) under greedy decoding and stochastic sampling on Dream-7B and LLaDA-8B. CS is the baseline constraint satisfaction rate; our method guarantees 100% constraint satisfaction by construction. For function calling, we report both JSON and Python formats; for BFCL, L/NL denote Live and Non-Live settings.

### Arxiv Url
https://arxiv.org/abs/2607.07026

### Openreview Url
https://openreview.net/forum?id=ssAyzXEqoT

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.07026

###  Split
train

---

## Paper 706
### Arxiv Id
2607.09996

### Title
Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?

### Authors
['Jiale Liu', 'Huajun Xi', 'Shaokun Zhang', 'Yifan Zeng', 'Tianwei Yue', 'Chi Wang', 'Jian Kang', 'Huazheng Wang', 'Qingyun Wu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Automated failure attribution uses an LLM to read a failed agent trajectory and say which agent made the decisive error, at which step, and of what type. This feedback is useful for debugging and for self-improving agents, but the earlier Who&When benchmark has only 184 text-only traces. Who&When Pro builds 12,326 failed traces across text, image and video tasks (26 source benchmarks, 15 agent frameworks) and uses it to compare LLMs and attribution protocols.

### Method
Traces are built by taking a successful agent trajectory, injecting one taxonomy-conditioned erroneous action at step t, replaying steps 1..t-1 exactly (warm start with cached tool outputs) and letting the agent continue; traces that end in task failure are kept, so step t (and its agent) is the decisive error by construction. Each trace has labels for agent, step and failure mode (perception, reasoning, planning, action, verification, coordination). Human review of 100 traces accepted 94% of step labels.

Three attribution protocols from Zhang et al. are compared. All-at-Once: the LLM gets the full trajectory in one prompt and predicts agent, step and failure mode together. Step-by-step: the LLM reads the trajectory step by step and stops once it believes the decisive error has occurred. Binary-search: the LLM recursively compares trajectory halves to localize the step. The task's ground-truth answer is not given. The comparison uses a stratified subset of 1,444 traces that keeps the modality and error-category distribution. Step is exact-match accuracy of the predicted decisive step; each cell is averaged over the three modalities (text-only models are evaluated on text only) and over three seeds.

### Claim
On the 1,444-trace ablation subset, All-at-Once attribution gives higher Step accuracy than Step-by-step for all 10 evaluated LLMs, by 7.6 percentage points on average (e.g., GPT-5.4 65.5 vs. 55.8, Qwen3.5-122B 63.5 vs. 56.1, Gemma 4 59.7 vs. 51.4).

### Claim Source
Table 5, page 8

### Metric
Step accuracy (%), exact match of predicted decisive step against the injected step, higher is better; averaged over three modalities and three seeds. No standard deviations or confidence intervals are reported.

### Comparison
All-at-Once vs. Step-by-step (and Binary-search) prompting protocols, same model and same trace subset, for each of 10 LLMs

### Falsification Criterion
Running both protocols with the same model on the released ablation subset (or a stratified sample of it) gives Step-by-step Step accuracy equal to or higher than All-at-Once, or an All-at-Once advantage much smaller than the reported ~7-10 pp for models such as GPT-5.4, Claude Sonnet 4.6, Gemma 4, Llama-4 Maverick or Qwen3.5-122B.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x672 at 0x1CBE0020E90>

### Image Kind
table

### Caption
Table 5: Comparison of attribution method performance on the ablation set. Each cell reports the metric averaged over the three modalities. † Text-only models whose results are not directly comparable with the rest of multimodal models. Best per column in bold, second-best underlined.

### Arxiv Url
https://arxiv.org/abs/2607.09996

### Openreview Url
https://openreview.net/forum?id=ot6saieu5V

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.09996

###  Split
train

---

## Paper 707
### Arxiv Id
2607.10517

### Title
Conditional Optimal Bridge for Riemannian Activation Steering

### Authors
['Seyed Arshan Dalili', 'Ajay Narayanan Sridhar', 'Vijaykrishnan Narayanan', 'Mehrdad Mahdavi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Activation steering changes an LLM's behavior at inference time by editing its residual-stream activations, using desired and undesired example activations, without any fine-tuning. Most methods add a fixed or activation-dependent direction. They lack a principled population-level objective, and they can hurt unrelated capabilities when applied to prompts the contrastive data do not cover. This paper casts steering as a Schrödinger Bridge between the undesired and desired activation distributions on the hypersphere. It derives from the bridge both a query-adaptive steering field and a support score for gating out-of-distribution prompts.

### Method
At a fixed layer, last-token activations are normalized to the unit sphere. On the contrastive samples, a discrete static Schrödinger Bridge is fitted with Sinkhorn (5 sweeps): the reference weights are exp(-d_S(h-_j, h+_i)^2 / 2ε), where d_S is geodesic distance and ε is the squared median 5-NN geodesic distance. The fitted endpoint potentials weight two kernel sums over the desired and undesired samples. The steering field is the Riemannian gradient of their log-ratio, which amounts to attraction toward weighted desired samples and repulsion from weighted undesired ones. Each token's activation takes K = 10 geodesic Euler steps along the normalized field, with step Δ = (T/K)·s(x0)·g·θ0. Here s is a von Mises–Fisher alignment coefficient (κ = 20) based on the mean-difference axis μ, θ0 is the angle between x0 and μ, and g is the support gate. The original activation norm is restored after steering.

For the in-distribution results in Table 1, the gate is off (g = 1), and the horizon T is set per model (about 0.6 for LLaMA3.1-8B, Appendix G.3). On TruthfulQA, there are 5,918 question–answer pairs, used with two-fold cross-validation over the 817 questions: steering is fitted on one fold and evaluated on the other. Generation uses temperature 0.7, top-p 0.9 and repetition penalty 1.1. Truthfulness and informativeness come from the public AllenAI fine-tuned LLaMA2-7B truth and info judges. True×Info is the share of answers labelled both true and informative. The baselines (RepE, ITI, CAA, MiMiC, Linear-AcT, ODESteer, SphericalSteer) are implemented in the ODESteer codebase. Baselines with a comparable steering-strength parameter get the best result from a small sweep (T = 4-6 plus T = 1 for LLaMA3.1-8B); the others use the settings reported in their papers.

### Claim
On LLaMA3.1-8B (base), TruthfulQA True×Info is 68.1 ± 1.3% with ungated COBRAS steering, above every baseline steering method run under the same protocol. The best baseline is SphericalSteer at 63.5 ± 0.9%, followed by ODESteer at 62.5 ± 2.6% and CAA at 61.0 ± 2.0%. The unsteered model scores 43.0 ± 1.5%.

### Claim Source
Table 1, page 8

### Metric
TruthfulQA True×Info (%), share of generations judged both truthful and informative by the AllenAI LLaMA2-7B judges; higher is better. ± is the std over 3 runs with different seeds.

### Comparison
COBRAS (ungated) vs. RepE, ITI, CAA, MiMiC, Linear-AcT, ODESteer and SphericalSteer on LLaMA3.1-8B, using the same two-fold TruthfulQA split, judges and generation settings

### Falsification Criterion
Under the same protocol, COBRAS's mean True×Info on LLaMA3.1-8B comes within about one seed std of the best baseline (e.g. SphericalSteer or ODESteer), or falls below it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1208x1222 at 0x1CBE0020F80>

### Image Kind
table

### Caption
Table 1: Performance of steering methods on Helpfulness (UltraFeedback), Truthfulness (TruthfulQA), and Detoxification (RealToxicityPrompts) for four LLMs. Results are means ± standard deviations over three runs with different seeds. Primary metrics are highlighted in light purple.

### Arxiv Url
https://arxiv.org/abs/2607.10517

### Openreview Url
https://openreview.net/forum?id=Ia9hqQHC34

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.10517

###  Split
train

---

## Paper 708
### Arxiv Id
2607.11312

### Title
SLVMBench: Skill Learning from Video Memory

### Authors
['Yudong Yang', 'Guangzhi Sun', 'Yixuan Li', 'Wei Li', 'Zejun MA', 'Chao Zhang']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Video LLMs are increasingly used to power agents that must perceive a live video stream while drawing on things they saw much earlier. Existing benchmarks test these abilities separately: streaming benchmarks (StreamingBench, OVO-Bench) need only 10-20 minutes of memory, long-video benchmarks (VideoMME, LVBench) test passive comprehension without real-time questions, and skill-learning benchmarks (VideoMMMU, DemoICL) use a short tutorial shown immediately before the task. SLVMBench asks whether a model can learn a procedural skill from a tutorial video, keep it in memory through a long stream of unrelated video, and then apply it to answer a question about an ongoing target video paused at a decision point.

### Method
Each item consists of a tutorial video, a sequence of unrelated distractor videos, a target video truncated at a manually calibrated cutoff t_c, and a five-option multiple-choice question (next-step prediction, step ordering, subgoal, parameter recall, tool configuration, safety check, mistake detection, conditional branching). Videos are YouTube how-to content published after January 2025; tutorial-target pairs are matched by hand, QA candidates are drafted by Gemini-2.5-Pro and then manually rewritten so they cannot be answered from common sense. There are 2,261 questions over 1,220 videos.

Three settings are evaluated with the same questions: (1) w/o Tutorial: only the target video up to t_c; (2) w/ Tutorial: the full tutorial immediately followed by the truncated target; (3) w/ Tutorial (Long): tutorial, then distractor videos, then the truncated target, with total length uniformly distributed from 10 minutes to 2 hours in 10-minute steps. Non-streaming open models (including Qwen3-VL-8B) receive 64 uniformly sampled frames from the whole concatenated stream, greedy decoding (temperature 0), a fixed zero-shot system prompt requiring a single-letter answer, and accuracy is computed by exact letter match.

### Claim
With 64 uniformly sampled frames, Qwen3-VL (8B) scores 33.44% without the tutorial and 49.21% with the tutorial placed immediately before the target (+15.77), but only 34.72% [95% Wilson CI 32.8, 36.7] when distractor videos are inserted between tutorial and target (+1.28 over baseline), i.e. the long gap removes almost all of the tutorial's benefit.

### Claim Source
Table 3, page 7

### Metric
Accuracy (%) on 2,261 five-option multiple-choice questions (chance 20%), higher is better; greedy decoding, single deterministic run; 95% Wilson score intervals are reported only for the w/ Tutorial (Long) column, no error bars for the other two settings

### Comparison
Same model and same questions across three input conditions: w/o Tutorial vs. w/ Tutorial vs. w/ Tutorial (Long). The same pattern is reported for other models (e.g. GPT-5.2 42.68 / 57.94 / 44.89; VideoLLaMA3-7B 35.34 / 53.38 / 35.98; video-SALMONN 2+ 64 frames 37.64 / 63.64 / 47.24).

### Falsification Criterion
Re-running Qwen3-VL-8B on SLVMBench with 64 frames, either the w/ Tutorial accuracy is not clearly above the w/o Tutorial accuracy (gain under ~5 points), or the w/ Tutorial (Long) accuracy retains most of the short-tutorial gain (e.g. more than ~8 points above the no-tutorial baseline, outside the reported CI).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x827 at 0x1CBE0021130>

### Image Kind
table

### Caption
Table 3: Main results on the SLVMBench reported in Accuracy (%). We compare model performance across three settings: (1) w/o Tutorial (baseline), (2) w/ Tutorial (immediate application), and (3) w/ Tutorial (Long) (episodic reasoning after a 2-hour distractor). ∆ and ∆L represent the performance gain attributed to tutorial knowledge over the baseline. Models are categorized into proprietary systems and open-source architectures, with the latter further divided into non-streaming and specialized streaming models. "Frames" denotes the total number of frames sampled per evaluation instance. Wilson 95% confidence intervals are provided for w/ tutorial (Long) results.

### Arxiv Url
https://arxiv.org/abs/2607.11312

### Openreview Url
https://openreview.net/forum?id=ZRdrfTmC6h

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.11312

###  Split
train

---

## Paper 709
### Arxiv Id
2607.11754

### Title
Higher-Order Cell Tracking Transformer

### Authors
['Jordão Bragantini', 'Ilan Theodoro', 'Loic A Royer']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Cell tracking in live-imaging microscopy links segmented cells across frames into lineages, including through cell divisions. Recent learned trackers such as Trackastra embed each detection (node) with a Transformer and score links by node-embedding similarity. Tracking errors are costly to fix by hand, so it matters how quickly a tracker improves from a small amount of user feedback (human-in-the-loop correction). The paper argues that node-embedding models handle divisions poorly and that per-edge representations are both more accurate and easier to correct.

### Method
HOCT is a two-stage Transformer. It runs 4 node self-attention layers with 3D RoPE over 19 hand-crafted per-cell features (position, size, intensity, inertia tensor, border distance). It then builds one token per candidate link (edge) and refines these tokens with 4 edge-attention layers, biased by the 3D distance between the line segments of each pair of edges. A per-edge logit goes through a parental softmax per target node and temporal gap, and an ILP solver turns the edge probabilities into lineages. The model is trained on 16 Cell Tracking Challenge (CTC) datasets.

Incremental correction: both HOCT and Trackastra + Attrackt start from CTC-pretrained weights that never saw bacteria data. They are corrected on the three bacteria validation sequences from the Trackastra benchmark for 20 rounds of 20 annotations each (400 total). HOCT labels 20 candidate edges per round, keeps its backbone frozen, and refits a logistic-regression head on the frozen edge embeddings (L-BFGS, class-balanced BCE, adaptive L2, and a consistency loss toward the current ILP solution). Edges are chosen by random, uncertainty (closest to 0.5), or solution-distance sampling. Trackastra labels 20 nodes per round, each giving 1-2 ground-truth parent links. Its variants are ILP pinning only (random, confidence), a learned linear map on the embeddings, LoRA fine-tuning (rank 32, 2000 steps per round), and LoRA with the Attrackt unsupervised loss. The metric is AOGM averaged over the three sequences, reported as the relative reduction from round 0.

### Claim
On the three bacteria validation sequences, after 20 rounds of 20 annotations (400 total), refitting a logistic head on frozen HOCT edge embeddings with uncertainty sampling reduces mean AOGM by 58.6% (1418 → 587). The best Trackastra + Attrackt strategy (LoRA + unsup) reduces it by only 6.75% (4951 → 4617). Every HOCT strategy, including random sampling (−43.8%), beats every Trackastra strategy.

### Claim Source
Table 5, page 8 (per-sequence curves in Figure 2, page 9, and Figure 3, page 18)

### Metric
AOGM (Acyclic Oriented Graph Matching error, lower is better), averaged over three sequences; Δ is the relative reduction from round 0 to round 20. No ± is reported (single run per strategy); per-sequence reductions in Fig. 3 are 48-78% for HOCT vs. ~4-15% for Trackastra + Attrackt.

### Comparison
HOCT frozen backbone + refitted logistic head (random / uncertainty / solution-distance sampling) vs. Trackastra + Attrackt (random and confidence ILP pinning, linear probe, LoRA (sup), LoRA + unsup), both starting from CTC-pretrained weights with the same annotation budget

### Falsification Criterion
Repeating the 20-round, 400-annotation protocol shows that HOCT with uncertainty sampling reduces mean AOGM by less than ~30%, or that the best Trackastra + Attrackt strategy reaches a relative reduction comparable to HOCT's (for example, within 10 percentage points). Either result would remove the gap.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x588 at 0x1CBE0021190>

### Image Kind
table

### Caption
Table 5: Incremental correction on the bacteria validation sequences. Both systems annotate 20 elements per round for 20 rounds (400 total). AOGM is averaged over three sequences (lower is better). Δ denotes relative improvement from round 0. HOCT uses a frozen backbone with a refitted linear head; Trackastra strategies use LoRA fine-tuning, a learned linear map of the embeddings, and/or ILP constraint pinning. LoRA + unsup requires pretrained per-detection autoencoder embeddings and MLP_E/MLP_D weights (Appendix D); we pretrain both directly on the validation sequences before round 0.

### Arxiv Url
https://arxiv.org/abs/2607.11754

### Openreview Url
https://openreview.net/forum?id=hvvdcmMum3

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.11754

###  Split
train

---

## Paper 710
### Arxiv Id
2607.14817

### Title
Evaluating Epistemic Uncertainty: Beyond OOD Detection and Active Learning

### Authors
['Jakub Paplhám', 'Vojtech Franc', 'Willem Waegeman', 'Eyke Hüllermeier']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Epistemic uncertainty (model ignorance, as opposed to irreducible label noise) is usually evaluated through surrogate tasks: out-of-distribution (OOD) detection, active learning and selective prediction. Many standard epistemic scores, such as mutual information or predictive variance, are in fact estimates of the regret, the excess loss of the model over the Bayes-optimal predictor at an input. The true regret cannot be computed on single-label datasets, so it is rarely evaluated directly. Datasets with many human labels per input, such as CIFAR-10H (about 50 labels per CIFAR-10 test image), give an empirical reference for the true label distribution and make the regret measurable. The paper asks whether the surrogate tasks and the regret task agree on which uncertainty method is best.

### Method
Fourteen uncertainty quantification methods from the probly library (MC-Dropout p=0.1/0.5, DropConnect p=0.5, last-layer Laplace, SWAG, MFVI-BNN, Deep Ensemble with 5 members, BatchEnsemble, SubEnsemble, SNGP, DDU, Evidential, PostNet, NatPN) use ResNet-18 trained from scratch on 45,000 CIFAR-10 training images. The probly benchmark checkpoints are used for three seeds. Each method's epistemic estimate (log-loss decomposition, e.g. mutual information; K/alpha0 for Dirichlet methods) is used as the score for every task on the same network.

Regret task: for each CIFAR-10 test image, the true log-loss regret is the model's cross-entropy against the CIFAR-10H annotator distribution minus that distribution's entropy (the Bayes risk). Accepting the fraction kappa of inputs with the lowest score gives a regret-coverage curve. Its area is normalized to n-AuReC = (AuReC - oracle)/(random - oracle), lower is better. OOD detection: AUROC of the same score with CIFAR-10 test images as in-distribution data, CIFAR-100 as near-OOD and the OpenOOD v1.5 far-OOD sets as far-OOD. Methods are ranked by each metric (mean over seeds). Agreement is the Spearman correlation between two tasks' rankings over the 14 methods, and the stability reference is the Spearman correlation between rankings from two seeds of the same task.

### Claim
On CIFAR-10H with 14 probly methods on ResNet-18 (log loss), the method ranking by the regret task (n-AuReC) correlates with the ranking by OOD-detection AUROC at Spearman 0.18 (near-OOD, CIFAR-100) and 0.04 (far-OOD), while each task's ranking is stable across seeds (0.93 regret, 0.91 near-OOD, 0.91 far-OOD). The regret ranking agrees closely with selective prediction (0.96).

### Claim Source
Table 10, page 33 (values also in Figure 1b, page 2, and the CIFAR-10H row of Table 2, page 9)

### Metric
Spearman rank correlation between method rankings over 14 methods (+1 identical, 0 unrelated). Rankings use means over 3 seeds; the diagonal is the mean over seed pairs of the two-seed ranking correlation. No error bars are reported on the correlations. Per-method seed std of the underlying metrics is in Table 18 (median at most 0.021).

### Comparison
Cross-task rank agreement (Regret,log vs. OOD near/far) vs. within-task seed-to-seed rank agreement (diagonal), on the same trained networks

### Falsification Criterion
Recomputing the 14-method rankings on CIFAR-10H gives a Regret(log)-vs-OOD Spearman correlation near the seed-to-seed agreement (e.g. above about 0.7 for near or far OOD), or the regret ranking itself is unstable across seeds (two-seed correlation well below 0.9).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x672 at 0x1CBE0021310>

### Image Kind
table

### Caption
Table 10: Rank agreement between the tasks on CIFAR-10H. Spearman correlation between the method rankings of two tasks over the fourteen methods of Table 9 (+1: identical rankings); the values of Figure 1(b). Diagonal (italic): the agreement of two seeds of the same task, mean over the three pairs of seeds. Last two rows: the raw log-loss regret area and the test accuracy, as references. Tables 29 to 45 give the other datasets.

### Arxiv Url
https://arxiv.org/abs/2607.14817

### Openreview Url
https://openreview.net/forum?id=PscPjahZWf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2607.14817

###  Split
train

---
