# NeurIPS 2026 Papers — Batch 105

## Paper 1041
### Arxiv Id
2611.13452

### Title
SLIC: Reinforcement Fine-Tuning Small LMs for Multi-Turn Analog Circuit Optimization

### Authors
['Yan Xu', 'Zhengqi Gao', 'Ching-Yun Ko', 'Zhang-Wei Hong', 'Wenjie Lu', 'Tao Yu', 'Xin Zhang', 'Duane Boning', 'Ruonan Han']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Analog integrated-circuit sizing is a manual, iterative process: a designer adjusts transistor sizes, runs a SPICE simulation, and repeats until gain, power, bandwidth and phase margin all meet target. LLM agents could automate this loop, but foundry process design kits are proprietary, so sending them to hosted LLM APIs is usually not allowed. The paper asks whether a small (4B) model that can run locally can be trained with reinforcement learning from simulator feedback to do closed-loop, multi-turn circuit optimization.

### Method
Qwen3.5-4B is first fine-tuned (SFT) on filtered multi-turn trajectories from DeepSeek-V4.1-Flash, relabelled in hindsight with their best-observed performance as the goal. It is then trained with multi-turn GRPO in an ngspice environment using the open 65 nm PTM CMOS models. The prompt contains an XML circuit description, target specifications, simulator feedback (performance and per-transistor operating region) and a list of admissible parameters. The policy outputs reasoning plus discretized relative updates (increase or decrease a parameter by a percentage). Rewards are domain-gated, so non-positive gain or more than 6 dB of peaking suppresses other credit. Successful designs score in [1, 1.5] with a bonus for specification slack, and validity and performance advantages are normalized separately.

Reward-Guided Rollout Steering (RGRS): at each turn G candidate responses are sampled from the same history and simulated. All of them contribute to a group-relative (per-turn) update, and one valid candidate is chosen to continue the trajectory (SLIC-Random picks it uniformly among eligible candidates). Training uses an 8-turn horizon. The baseline Tree MT-GRPO is the branching multi-turn GRPO of MT-GRPO with SLIC's reward and slack bonus: 4-turn horizon, branching factor 3, 3+9+27+27 = 66 candidate actions per task, compared with 64 for a SLIC-Random rollout, and the same tasks per step and other settings. Evaluation is 4-spec Pass@1 (all four specifications met within 5% tolerance under the validity gates) within 8 interaction turns on 840 in-distribution tasks from 35 amplifier topologies.

### Claim
On 840 in-distribution analog amplifier tasks (PTM 65 nm, ngspice), the 4B SLIC-Random policy reaches 87.1 ± 0.7% four-specification Pass@1 within 8 turns. Tree MT-GRPO, trained with the same reward and an approximately matched simulation budget, reaches 81.2 ± 1.3%, and the gap is largest on complex topologies (82.5 ± 1.0 vs. 68.4 ± 1.4).

### Claim Source
Table 1, page 7

### Metric
Cumulative 4-spec Pass@1 (%) within 8 turns, higher is better; ± is std over three evaluation runs of a single trained checkpoint (no training-seed variance reported).

### Comparison
SLIC-Random (multi-turn GRPO with RGRS, Qwen3.5-4B) vs. Tree MT-GRPO (same backbone, SFT init, reward and slack bonus, ~matched candidate-evaluation budget); also vs. single-turn GRPO, Bayesian optimization (TuRBO), SFT, and DeepSeek-V4.1-Flash THINK.

### Falsification Criterion
With matched SFT initialization, reward and simulation budget, retrained SLIC-Random does not exceed Tree MT-GRPO on in-distribution Turn-8 total Pass@1 by more than the run-to-run spread, or the complex-topology gap (about 14 points) largely disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x611 at 0x1CBE01637A0>

### Image Kind
table

### Caption
Table 1: In-distribution evaluation at the PTM 65 nm technology node over 840 tasks with breakdowns by topology complexity. GPT-6-Astra is evaluated once on the full evaluation set. Bayesian Optimization uses 96 and 192 simulator calls per topology to match SLIC's total simulation budget. Bold and underline denote the best and second-best mean results in each column respectively.

### Arxiv Url
https://arxiv.org/abs/2611.13452

### Openreview Url
https://openreview.net/forum?id=NwEmt4o0zc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.13452

###  Split
train

---

## Paper 1042
### Arxiv Id
2611.13627

### Title
Curriculum proof repair with learned counterexamples

### Authors
['Yuechun Sun', 'Jun Yang', 'Kexin Pei']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LMs are increasingly used to write proof annotations (loop invariants, assertions) for program verifiers such as Verus, a verifier for Rust. The usual loop is propose, verify and revise, but Verus error messages only name the failed obligation (e.g. 'invariant not satisfied before loop'), not the program state that breaks it. This makes LM repair a matter of trial and error. Concrete counterexamples are more informative, but prior LM methods produce them through costly iterative refinement and validation.

### Method
TopoVerus fine-tunes QwQ-32B so that, given a failed Verus proof and the verifier error, it emits in one response a structured counterexample ([State], [Execution Trace], [Violation]), a repair rationale and the full repaired program. SFT uses 461 repair trajectories from 249 programs, with reasoning written by a teacher model (Sonnet 4.6) that sees the reference proof (CTX-Init). Then comes GRPO on the same 249 programs, which do not overlap with the test set. The reward is gated by a Lynette safety check (only ghost/proof code may change) and a format gate. CTX-Binary uses only the binary Verus pass reward.

CTX-Dep (the full TopoVerus) adds a Topological Graph Reward. Offline, the canonical invariants of each training program's reference proof are tested for inductiveness over subsets to build a dependency graph, which is condensed into a DAG of SCCs. The reward is coverage (fraction of canonical invariants matched by substring or token-Jaccard >= 0.6) times edge satisfaction (fraction of inter-SCC dependency edges whose prerequisite invariant appears earlier in the output). At evaluation, models run 3 independent repair chains of up to 10 verifier-feedback iterations. Safe-Pass@k counts a problem as solved if a Lynette-safe, Verus-accepted proof is found in k chains.

### Claim
Over the 471 Verus problems in seven benchmarks, TopoVerus (CTX-Dep, QwQ-32B) reaches 61.6% / 72.2% micro-averaged Safe-Pass@1 / @3, vs. 55.9% / 65.9% for Sonnet-4.5 and 53.7% / 67.9% for the binary-reward RL ablation (CTX-Binary). The largest suite gain is on ObfsBench (266 problems): 69.9% Safe-Pass@1 vs. 62.0% (Sonnet-4.5) and 58.6% (CTX-Binary).

### Claim Source
Table 1, page 7 (per-suite); micro/macro averages in Table 4, Appendix C.1, page 18

### Metric
Safe-Pass@1 and Safe-Pass@3 (%), higher is better: a Verus-verified repair where Lynette confirms that only proof code changed, within 3 chains x up to 10 repair iterations. No error bars, and a single training run per variant.

### Comparison
CTX-Dep (GRPO with the Topological Graph Reward) vs. CTX-Binary (same SFT init and GRPO, binary verifier reward only) and vs. the strongest prompted cloud baseline Sonnet-4.5 with iterative verifier-feedback repair

### Falsification Criterion
Evaluating the released TopoVerus-32B under the paper's protocol does not beat Sonnet-4.5 on micro-averaged Safe-Pass@1 over the 471 problems, or the advantage on ObfsBench Safe-Pass@1 shrinks to within a few points. For the ablation: a retrained CTX-Binary matches CTX-Dep's overall Safe-Pass@1 within a few points, or re-running the evaluation/RL with different seeds produces gaps of the same size.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x588 at 0x1CBE01638C0>

### Image Kind
table

### Caption
Table 1: Overall verification repair safe pass rates. Each cell reports Safe-Pass@k (%) across seven benchmarks. Cloud LLMs use iterative repair with verifier feedback; our models use 3 chains x 10 iterations. A solution is safe if Lynette confirms only ghost (proof) code changed.

### Arxiv Url
https://arxiv.org/abs/2611.13627

### Openreview Url
https://openreview.net/forum?id=0Np4tgb57w

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.13627

###  Split
train

---

## Paper 1043
### Arxiv Id
2611.13647

### Title
CP-MLPs: A Tensor-Rank Theory of Tied and Untied MLP Blocks

### Authors
['Md Rifat Arefin', 'Farzaneh Heidari', 'Irina Rish', 'Guillaume Rabusseau']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Transformer feed-forward blocks differ in their gate (ReLU, SiLU, identity) and in whether the same projection is used both to detect a feature and to carry its value. Tied blocks such as ReLU^2 and tied SwiGLU share one direction for both roles; untied blocks such as bilinear, ReGLU and SwiGLU use two separate projections. It is unclear how much of the reported benefit of GLU-style blocks comes from untying these roles rather than from the gate itself. This paper asks when untying reduces the number of hidden channels (width) needed to represent a given polynomial interaction.

### Method
Each channel computes c_a * g(u_a^T x) * (v_a^T x). At degree two with an identity gate, a tied channel (v = u) contributes a signed square c(u^T x)^2, and an untied channel contributes c(u^T x)(v^T x), which is a difference of two squares. Theorem 4.6 proves that the minimum width to represent the quadratic form x^T M x is n+(M) + n-(M) for tied channels and max{n+(M), n-(M)} for untied channels, where n+ and n- count positive and negative eigenvalues. Untying therefore saves min{n+, n-} channels on indefinite targets and nothing on definite ones.

Experiment (Section 5.1, Appendix D): target y(x) = x^T Q x with Q = diag(1^{n+}, -1^{n-}, 0), d = 8, inputs x ~ N(0, I_8), N = 256 samples, six signatures (n+, n-) in {(1,0), (3,0), (1,1), (2,2), (3,1), (3,3)}. Models are scalar-output tied polynomial atoms sum_a c_a (u_a^T x)^2 and untied atoms sum_a c_a (u_a^T x)(v_a^T x), with no bias. The loss is MSE minimised with scipy L-BFGS-B (3000 iterations, ftol 1e-22, gtol 1e-15), 8 restarts with theta0 ~ N(0, 0.25), 3 seeds, best-of-restarts per seed and median across seeds. A configuration 'fits' if MSE < 1e-8 and 'fails' if MSE > 1e-1. Each model is evaluated at the predicted width m* and at m* - 1.

### Claim
On quadratic targets x^T Q x (d = 8) with signature (n+, n-), the smallest width reaching MSE < 1e-8 is exactly n+ + n- for tied atoms and max{n+, n-} for untied atoms across all six tested signatures. Examples are (3,3): tied 6 vs. untied 3; (2,2): 4 vs. 2; (1,1): 2 vs. 1. At m* - 1 the median MSE stays near 1 (the target-variance scale), and at m* it falls to about 1e-15 to 1e-9.

### Claim Source
Figure 2, page 8 (setup in Section 5.1 and Appendix D.2-D.5, Table 2 on page 21)

### Metric
Minimum width reaching median MSE < 1e-8 (lower is better), and median best-of-8-restart MSE over 3 seeds at widths m* - 1 and m*. The figure shows no error bars; the threshold separation spans about 9 or more orders of magnitude.

### Comparison
Tied bilinear (squared) atoms vs. untied bilinear detector-value atoms, under the same data, optimizer and restarts, swept over target signature and width.

### Falsification Criterion
Refuted if, for some indefinite signature, untied atoms cannot reach MSE < 1e-8 at width max{n+, n-} despite reasonable restarts, or if tied atoms reach MSE < 1e-8 at a width below n+ + n-. The second outcome would contradict the theorem and would suggest a leak or bug.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x480 at 0x1CBE01639E0>

### Image Kind
figure

### Caption
Figure 2: Quadratic targets with (n+, n-) positive and negative directions. Left: required widths match the predictions n+ + n- (tied) and max{n+, n-} (untied). Right: loss stays near the target variance below the predicted width and reaches machine precision at the predicted width.

### Arxiv Url
https://arxiv.org/abs/2611.13647

### Openreview Url
https://openreview.net/forum?id=Z0avyF5HD7

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.13647

###  Split
train

---

## Paper 1044
### Arxiv Id
2611.13675

### Title
OpticalRAG: Pixel-Space Compression for Token-Efficient Retrieval-Augmented Generation

### Authors
['Senhao Liu', 'Yuheng Zhang', 'Chunyu Wei', 'Yueguo Chen', 'Xinran Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Retrieval-augmented generation feeds retrieved document text into an LLM's context, which costs many tokens on long documents. Textual compressors (prompt pruning, extractive summarization) lose detail at aggressive ratios. Single-embedding injection methods such as xRAG compress a document into one vector and lose fine-grained content. Optical compression encoders such as DeepSeek-OCR show that a rendered page of text can be encoded into about 100 visual tokens with little loss. This suggests document context could be passed to an LLM in pixel space at a far smaller token budget.

### Method
OpticalRAG splits each long document into 24,000-character chunks and renders them as 640x640 page images (DejaVu Sans Mono, 15 px font). Each page goes through the frozen DeepSeek-OCR DeepEncoder (SAM-ViT-B + CLIP-L), giving 100 visual tokens of dimension 1024 per page, and every token is stored in a per-document FAISS inner-product index. The multiple-choice prompt is run through frozen Qwen2.5-7B-Instruct. Its last-layer hidden states are projected by a learned W_q (3584->1024) and max-pooled, and the result retrieves the top-256 visual tokens.

A query-conditioned cross-attention compressor reduces the 256 retrieved tokens to M=16 prefix tokens: depthwise-conv downsampling to 64 tokens, 2 cross-attention layers with 16 learned queries biased by the query vector, and a 2-layer MLP bridge into the LLM's embedding space. Only the compressor and bridge (about 30.7M parameters) are trained, first on text reconstruction (3,800 Wikipedia/C4 passages) and then on reading comprehension (11,400 SQuAD v2/DROP/CoQA examples). At test time, the 16-token prefix is prepended to the prompt and the answer is the argmax next-token logit over A/B/C/D. All baselines use the same Qwen2.5-7B-Instruct backbone. The closed-book baseline sees only the question and options. Standard RAG feeds the top-5 BM25-ranked 1,200-character chunks as text.

### Claim
On LongBench-v2 (all 503 four-way multiple-choice questions) with frozen Qwen2.5-7B-Instruct, OpticalRAG with 16 injected tokens reaches an Overall score of 35.79. This beats the closed-book backbone (30.62, +5.17) and every text-compression baseline run by the authors: Selective Context 32.40 (about 5,512 context tokens), RECOMP 32.01 (about 6,954), Standard RAG 31.41 (about 1,623), LLMLingua-2 28.23 and xRAG 26.24.

### Claim Source
Table 1, page 8

### Metric
LongBench-v2 official Overall accuracy (%; higher is better). Len is the average number of context tokens given to the LLM (excluding question and options). CAP is an author-defined score multiplied by ((12001)/(Len+1))^0.05 when the score is at least the closed-book score. No error bars: single training run and deterministic evaluation.

### Comparison
OpticalRAG (16 visual-prefix tokens) vs. closed-book Qwen2.5-7B-Instruct, Standard RAG (BM25 top-5 chunks), Selective Context, LLMLingua-2, xRAG and RECOMP, all with the same backbone and multiple-choice prompt

### Falsification Criterion
With the released checkpoint (or a retrained compressor), OpticalRAG's LongBench-v2 Overall score does not exceed the closed-book backbone by a statistically meaningful margin (e.g., a paired McNemar or bootstrap test over the 503 items is not significant), or it fails to beat the best text baseline (Selective Context, about 32.4). A retrain with a different seed that lands near 31-32 would also refute the claim.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x461 at 0x1CBE0163B00>

### Image Kind
table

### Caption
Table 1: Main results on LongBench-v2, Bamboo, and LooGLE-v2.

### Arxiv Url
https://arxiv.org/abs/2611.13675

### Openreview Url
https://openreview.net/forum?id=UloVevL5nW

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.13675

###  Split
train

---

## Paper 1045
### Arxiv Id
2611.13742

### Title
Plug-and-Play ADMM for Inverse Problems with Flow Matching Denoiser

### Authors
['Dibyanshu Kumar', 'Magda Gregorova']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Plug-and-Play (PnP) methods solve linear inverse problems such as inpainting, deblurring and super-resolution by alternating a data-consistency step with a pretrained denoiser that acts as an implicit prior. Recent work (PnP-Flow, Martin et al. 2025) uses a flow matching model as the denoiser inside forward-backward splitting (PnP-FBS). It re-projects each iterate onto the flow's interpolation path with fresh Gaussian noise at every step, and it depends on a hand-tuned time-dependent step size. The authors argue that this repeated noise injection over-smooths reconstructions and that the lack of explicit consensus between the data term and the prior makes the method fragile.

### Method
PnP-ADMM replaces FBS with ADMM: an x-update solves the quadratic data-consistency problem argmin_x (1/2σ²)||Ax − y||² + (ρ/2)||x − (z − u)||² with conjugate gradient (max 10 iterations, tol 1e-5); the consensus input ẑ = x + u is projected onto the flow path, z̃ = (1 − t_k)ε_k + t_k ẑ; the denoiser is a one-step Euler flow map z = z̃ + (1 − t_k) v_θ(z̃, t_k); and the scaled dual u is updated by u ← u + x − z. The penalty ρ is fixed (500 for AFHQ-Cat, 1000 for CelebA) across all tasks, with t_k = k/N. Initialization: x_0 ~ N(0, I), z_0 = x_0, u_0 = 0, ε_0 = x_0; the method returns the final z.

Trajectory correction: ε_k is not a fresh Gaussian sample but a normalized time-weighted mix ε_{k+1} = (t_k ε_P + (1 − t_k) ε_R) / sqrt(t_k² + (1 − t_k)²), where ε_R ~ N(0, I) and ε_P = (z̃ − t_k z)/(1 − t_k) is the latent implied by the current denoiser output. All methods use the pretrained flow matching models of Martin et al. (2025) on CelebA 128×128 and AFHQ-Cat 256×256, evaluated on 100 random test images each. Random inpainting masks 70% of pixels uniformly at random, with measurement noise σ = 0.01. Each baseline uses its default hyperparameters, kept fixed across tasks.

### Claim
On random inpainting (70% of pixels missing, σ = 0.01), PnP-ADMM reaches PSNR 31.06 dB / SSIM 0.86 / LPIPS 0.04 on AFHQ-Cat and 30.80 dB / 0.89 / 0.03 on CelebA, and it is best on all six metrics among the five methods; the strongest baselines reach 29.53 dB / 0.83 / 0.10 on AFHQ-Cat (Flow Priors) and 29.99 dB / 0.86 / 0.05 on CelebA (D-Flow), while PnP-FBS with the same pretrained flow models reaches 25.23 / 0.69 / 0.37 and 23.57 / 0.72 / 0.19.

### Claim Source
Table 1, page 7

### Metric
PSNR (dB, higher better), SSIM (higher better), LPIPS (lower better), averaged over 100 randomly selected test images per dataset; no error bars or seeds reported

### Comparison
PnP-ADMM (ours) vs. PnP-FBS (Martin et al. 2025), OT-ODE, D-Flow and Flow Priors, all with the same pretrained flow matching models

### Falsification Criterion
Re-running random inpainting on 100 test images with the released pretrained models, PnP-ADMM fails to beat the strongest baseline (Flow Priors on AFHQ-Cat, D-Flow on CelebA) on PSNR, or a baseline matches or beats it on SSIM/LPIPS; a PSNR advantage over PnP-FBS below about 2 dB on either dataset would also refute the predecessor comparison.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x494 at 0x1CBE0163C20>

### Image Kind
table

### Caption
Table 1: Quantitative results on AFHQ-Cat and CelebA across various inverse tasks, averaged over 100 randomly selected test images per dataset. Best results are bold, second-best are shown in blue.

### Arxiv Url
https://arxiv.org/abs/2611.13742

### Openreview Url
https://openreview.net/forum?id=M3Ecn7ndl6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.13742

###  Split
train

---

## Paper 1046
### Arxiv Id
2611.14407

### Title
Causal Concept Explanations for Deep Neural Models

### Authors
['Josh Rountree', 'Pulkit Verma', 'Oswin So', 'Chuchu Fan', 'Julie A Shah']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Concept-based explanations route a model's decision through human-interpretable concepts (e.g. 'left turn', 'has yellow belly'), but a concept can be predicted accurately while having little causal influence on the output, so the explanation looks right but misleads. This matters for troubleshooting and certifying learned policies in safety-relevant settings. The paper proposes to train concept models so that the output is causally driven by the concepts that are actually present, and to measure this with interventional mediation analysis.

### Method
CCW-Net wraps a frozen backbone f: a concept encoder (MLP) maps the backbone latent Z to J concept vectors M_j, each passed through a squash nonlinearity so its length encodes presence (trained by a concept classification loss on the length), and a bias-free attention head maps M to the output, so a zero concept vector contributes nothing. Training uses task MSE + concept loss, plus (after a warmup) four causal alignment losses (necessity, sufficiency, independence, presence) whose counterfactual concept vectors come from a per-concept conditional normalizing flow. On CarRacing the concept dimension in Table 2 is D = 1, J = 3 mutually exclusive concepts (Straight, Left, Right), 15,102 recorded samples (latents, actions, labels) from the CW-Net release; training is 10 warmup + 40 alignment epochs, batch size 32, Adam lr 1e-3, all alignment weights 0.1, beta = 1. The baseline CW-Net (Kenny et al., 2026) uses the authors' architecture with scalar concepts and no alignment.

Evaluation (Sec. 5.4, App. F) does not use the flow or any training loss: for pairs of test sets A and B whose labels differ by swapping the active concept for a mutually exclusive one, each test input is matched to inputs in A and B by Gaussian-kernel matching on z-scored features (tau = 0.25, radius 1.5, 96 matches), hybrid concept vectors are built by taking each concept group from the A or B match, and each group's effect is its Shapley-averaged change in head output. rho_j is concept j's share of the summed effect norms; 'All Active' (rho_active) is the share carried by concepts labelled present, averaged over label combinations weighted by test counts. A faithful model has rho_active near 100%; spreading effect uniformly over 3 concepts gives about 33%.

### Claim
On CarRacing-v1 (released CW-Net latents, J = 3 concepts), CCW-Net routes 89.8 ± 2.5% of the output effect through the active concept, versus 33.1 ± 1.6% for CW-Net, at comparable concept accuracy (92.6 ± 0.4% vs. 90.0 ± 1.3%).

### Claim Source
Table 2, page 9 (overall values in Sec. 5.5.2, page 8-9)

### Metric
rho_active, fraction (%) of the interventional indirect effect carried by concepts labelled active (higher is better); mean over ten seeds with two-sided 95% Student-t intervals

### Comparison
CCW-Net (D = 1, with causal alignment losses) vs. CW-Net (Kenny et al., 2026) on the same recorded latents and labels; CCW-Net without alignment losses is also reported

### Falsification Criterion
Retraining both models on the released CarRacing latents and applying the paper's matching estimator, CCW-Net's overall rho_active is not clearly above CW-Net's (e.g. the gap is under ~20 points or the 95% intervals over seeds overlap), or CW-Net's rho_active is well above the ~33% uniform level.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x766 at 0x1CBE0163C80>

### Image Kind
table

### Caption
Table 2: CarRacing: fraction of the effect each concept carries (Eq. 7), per concept label combination, estimated as in Sec. 5.4. Active concepts are in bold. All Active and All Inactive are rho_active and rho_inactive. Each block's header gives the model's test action MSE (tMSE), concept accuracy on the Straight/Left/Right concept set (%), and DCI disentanglement / completeness / informativeness. Means over ten seeds with two-sided 95% Student-t intervals. CCW-Net shows superior causal effect routing through active concepts compared to prior art.

### Arxiv Url
https://arxiv.org/abs/2611.14407

### Openreview Url
https://openreview.net/forum?id=lrgD8sYBzf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2611.14407

###  Split
train

---
