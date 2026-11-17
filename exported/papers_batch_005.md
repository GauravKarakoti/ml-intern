# NeurIPS 2026 Papers — Batch 5

## Paper 41
### Arxiv Id
2509.23765

### Title
Knowledge-Level Consistency Reinforcement Learning: Dual-Fact Alignment for Long-Form Factuality

### Authors
['Junliang Li', 'Yucheng Wang', 'Yan Chen', 'Yu Ran', 'Ruiqing Zhang', 'Jing Liu', 'Hua Wu', 'Haifeng Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLMs hallucinate in long-form answers, and RLHF preference rewards do not account for what the model actually knows. Earlier factuality-alignment methods score responses with retrieval-based checkers such as FActScore. These checkers are too slow for online RL, and because they reward precision alone, models learn to say less (over-conservatism). The paper treats long-form factuality as matching the facts the policy expresses to the base model's own verified parametric knowledge. The goal is to raise recall of facts the base model knows while keeping claims inside that boundary, using rewards that need no retrieval at training time.

### Method
Offline, the base model (Qwen2.5-14B) is sampled 8 times per training query (ELI5, LongFact-Gen and LongWiki-Gen; about 13K queries). Atomic claims are extracted, and each is verified against a local Wikipedia index (Wiki20250716, top-10 retrieval) by Qwen2.5-72B-Instruct. SUPPORT claims, after deduplication and importance filtering, form a per-query factual checklist. SUPPORT and REFUTE claims are used to train a lightweight truthfulness reward model that outputs P(true) for each claim. During online RL, a checklist verifier labels each checklist item as consistent, contradictory or missing for a response. This gives a Fact Recall reward (consistent / all items) and a Fact Precision reward (consistent / (consistent + contradictory)). The Truthfulness reward is the mean P(true) over the response's claims. The final reward is kappa*R_recall + gamma*R_precision + mu*R_truth + 0.1*R_general + length penalty + format reward, with (kappa, gamma, mu) = (1/4, 1/4, 1/2).

KLCF-zero applies GRPO (VeRL, 8 rollouts, lr 1e-6, 2 epochs, max response length 4096, think/answer format) directly to the Qwen2.5-14B base model. The matched baseline GRPO&FActScore is trained from the same base model with a retrieval-based FActScore reward in place of the KLC rewards. Evaluation covers FActScore (500 bios, Qwen2.5-72B-Instruct extraction and verification against the local Wiki index), HalluLens-LongWiki (250), LongFact-Objects (250, VeriScore pipeline) and Factory-Hard (250, VeriScore). Metrics are FActScore, Recall@K, Precision, F1@K and win rate.

### Claim
Starting from the Qwen2.5-14B base model, GRPO with the KLC rewards (KLCF-zero) beats GRPO with a FActScore reward on FActScore (61.2% vs. 54.8%) and on LongFact-Objects F1@64 (0.733 vs. 0.663, recall@64 0.776 vs. 0.634), without losing precision (0.704 vs. 0.690).

### Claim Source
Table 1, page 8

### Metric
FActScore (% supported atomic facts, higher is better) and VeriScore-style Recall@64 / Precision / F1@64 on LongFact-Objects (higher is better). These are single-run point estimates, averaged over test prompts. No seeds, std or confidence intervals are reported.

### Comparison
Qwen2.5-14B + GRPO with KLC rewards (KLCF-zero) vs. Qwen2.5-14B + GRPO with FActScore reward, both trained from the same base model. Base (10-shot), CoVe and Self-Eval-P(True) are also listed.

### Falsification Criterion
Using the paper's evaluation pipeline, KLCF-zero's FActScore lead over GRPO&FActScore shrinks below about 2 points, its LongFact F1@64 lead shrinks below about 0.02, or KLCF-zero's LongFact precision falls clearly below the FActScore-reward model. Any of these would refute the claim. So would retraining with a different seed showing that gaps of this size fall within run-to-run variation.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1155x550 at 0x1CBD1D2C9E0>

### Image Kind
table

### Caption
Table 1: Results on Qwen2.5-14B. SFT denotes the DeepSeek-R1-Distill-Qwen-14B. R@32 and Prec are Recall@32 and Precision. Best scores are bolded.

### Arxiv Url
https://arxiv.org/abs/2509.23765

### Openreview Url
https://openreview.net/forum?id=OsM0q9Qc8R

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2509.23765

###  Split
train

---

## Paper 42
### Arxiv Id
2509.25783

### Title
Sharpness of Minima in Deep Matrix Factorization

### Authors
['Anıl Kamber', 'Rahul Parhi']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
For gradient descent with step size η, a minimum is linearly (dynamically) stable only if the largest eigenvalue of the loss Hessian there, λmax, is at most 2/η. So λmax ('sharpness') decides which minima GD can settle in, and it is central to work on implicit bias, flat minima and edge-of-stability. For deep matrix factorization (and deep linear networks), closed forms for λmax were known only for special minimizers (flat or balanced ones), not for an arbitrary global minimizer.

### Method
The loss is L(w) = ||M − W_L ··· W_1||_F^2 with all layer widths at least min(d_0, d_L). Theorem 3.1 states that at any global minimizer w* (M = W_L* ··· W_1*), λmax(∇²L(w*)) = 2 σmax( Σ_{i=1}^{L} (B_i^T B_i) ⊗ (A_i A_i^T) ), where A_k = W_L* ··· W_{k+1}* and B_k = W_{k-1}* ··· W_1* (empty products are the identity). Special cases: depth-2 M = L R^T gives λmax = 2(σmax(L)^2 + σmax(R)^2) (Corollary 3.3), and for scalar factorization λmax = 2 Σ_i σmax(A_i)^2 σmax(B_i)^2 (Corollary 3.2).

Experiment (Section 6, Figure 1): sample Gaussian factors W_1, W_2 ∈ R^{20×20} and W_3 ∈ R^{10×20} (entries N(0,1), no rescaling; seed numpy.random.default_rng(12)) and set M = W_3 W_2 W_1, so w* is an exact global minimizer. Compute λmax from Theorem 3.1, start full-batch GD at w* + r·v_1 with r = 1e-12, where v_1 is the top Hessian eigenvector, and run 2000 iterations in float64 with η = (2/λmax)×{1.0, 1.01, 1.02}. Track the normalized loss L(w_t)/||M||_F^2 and the normalized distance ||w_t − w*||^2/||w*||^2. Appendix E.2 repeats this for depth 2 (Fig. 2), 20-layer and 4-layer scalar factorization (Figs. 3–4, which include η = 0.97–0.99 × 2/λmax), and a 25×20 depth-2 case (Fig. 5).

### Claim
For a depth-3 Gaussian factorization of a 10×20 matrix, with GD started 1e-12 from the minimizer along the top Hessian eigenvector, GD with η = 2/λmax (λmax from Theorem 3.1) stays at the minimizer for 2000 iterations. With η = 1.01×2/λmax and 1.02×2/λmax, GD escapes after about 1250 and 650 iterations: the loss spikes to about 3e-4 and 1.3e-3 of ||M||_F^2, and the iterates settle at normalized squared distances of about 0.5e-5 and 2.05e-5 from w*.

### Claim Source
Figure 1, page 10 (also Figures 2–5, pages 22–23)

### Metric
Normalized squared distance ||w_t − w*||_2^2/||w*||_2^2 after T = 2000 iterations, plus the normalized training loss L(w_t)/||M||_F^2. Escape means the final distance is far above the initial ~1e-24 scale. One random instance; no ± is reported.

### Comparison
GD at step sizes just below/at 2/λmax vs. just above 2/λmax, where λmax is the paper's closed form (Theorem 3.1). The implicit check is that the closed form equals the true top Hessian eigenvalue, so the stability threshold lands exactly at η = 2/λmax.

### Falsification Criterion
Refuted if the closed-form λmax differs from the top eigenvalue of the numerically computed Hessian at w* (beyond floating-point error) for random minimizers, or if GD at η = 2/λmax × 1.01 (started along v_1 at r = 1e-12) does not leave w* while η ≤ 2/λmax does, i.e., the observed stability threshold is not at 2/λmax.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x586 at 0x1CBD1D2CA40>

### Image Kind
figure

### Caption
Figure 1: The setting is a depth-3 matrix factorization of a random 10 × 20 matrix with Gaussian factors W3 ∈ R^{10×20} and W1, W2 ∈ R^{20×20}. v1 and vN are the eigenvectors of ∇²L(w*) that correspond to its maximum and minimum eigenvalues respectively. λmax is computed via the closed-form expression in Theorem 3.1. GD runs with different step sizes are initialized within 10^−12 of the minimizer w* along v1. The contour plot in (c) projects the parameter space onto span{v1, vN} (Appendix E.1); darker (brighter) regions indicate higher (lower) loss. See Appendix E.2 for details.

### Arxiv Url
https://arxiv.org/abs/2509.25783

### Openreview Url
https://openreview.net/forum?id=tin36Zr1Ue

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2509.25783

###  Split
train

---

## Paper 43
### Arxiv Id
2510.00225

### Title
TGPO: Temporal Grounded Policy Optimization for Signal Temporal Logic Tasks

### Authors
['Yue Meng', 'Fei Chen', 'Chuchu Fan']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Signal Temporal Logic (STL) specifies robot tasks with timed reach, stay and avoid requirements (e.g. 'reach A within [0,50], stay in C during [60,80], always avoid obstacles'). Solving STL with model-free RL is hard because satisfaction depends on the whole trajectory (non-Markovian) and the natural reward, the STL robustness score at the end of the episode, is very sparse. Prior RL methods either augment the state with history or flags and only handle shallow STL fragments, or use the terminal robustness score directly.

### Method
TGPO flattens an STL formula into subgoals (Reach(mu, tau) or Inv(mu, W)) and invariant avoid constraints whose times depend on a few integer time variables (e.g. the instant tau in F[a,b]). Given a concrete assignment of the time variables, the subgoals become an ordered sequence. The state is augmented with the time index, the progress index (which subgoal is next), a reach-and-stay certificate flag and per-constraint satisfaction flags, and PPO is trained with reward R = 0.5*R_dist + 20*R_progress + 20*R_success - 3*R_inv (distance to current subgoal, subgoal completion, full-task success, invariant violation), plus the robustness score at the final step. Policy and critic are conditioned on the time-variable assignment.

TGPO* samples time-variable assignments each epoch from a mix of uniform sampling (40%), Metropolis-Hastings over exp(critic value) (50%) and an elite buffer of the best-robustness assignments (10%); at test time it picks one assignment by critic value and rolls out once. The ablation in Table 1b keeps everything else fixed and removes reward terms (keeping only the STL robustness, then adding invariance, progress, distance terms) or removes state augmentation (no flags; no flags and no time index). Evaluation: the Linear environment (2D single integrator, dt = 0.2, T = 100), 10 STL tasks (5 two-layer, 5 multi-layer, listed in Appendix A.7.1), 512 parallel envs, 1000 epochs, 512 test initial states, success rate averaged over states and the 10 STLs.

### Claim
In the Linear environment (10 STL tasks, T = 100), full TGPO* reaches 88.99 ± 9.60% test success, while the same method trained only on the STL robustness reward reaches 11.73 ± 2.67% and the method without state augmentation (no time index, no flags) reaches 11.43 ± 3.48%; adding the distance reward term alone lifts success from 49.80 ± 7.72% (STL+Inv+Prog) to 84.59 ± 7.88% (STL+Inv+Dist).

### Claim Source
Table 1b, page 8

### Metric
Test STL task success rate (%) over 512 initial states and 10 STL tasks, higher is better; ± is std over 7 random seeds

### Comparison
TGPO* with full augmented state and full dense reward vs. the same pipeline with (i) robustness-only reward, (ii) partial reward terms, (iii) no flags, (iv) no flags and no time index

### Falsification Criterion
Re-running the Linear-environment ablation with several seeds, full TGPO* success is not clearly above the robustness-only-reward variant and the no-augmentation variant (e.g. the gap is under ~30 points or within one seed std), or adding the distance term to STL+Inv does not raise success by well over one std.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1111x411 at 0x1CBD1D2CB30>

### Image Kind
table

### Caption
Table 1: Ablation studies for TGPO on the linear dynamics environment. (a) Different time variables sampling strategies. (b) Different state augmentation and rewards.

### Arxiv Url
https://arxiv.org/abs/2510.00225

### Openreview Url
https://openreview.net/forum?id=uhy1JdsQsE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.00225

###  Split
train

---

## Paper 44
### Arxiv Id
2510.01137

### Title
Re-examining Low Rank adaptation for private LLM fine-tuning

### Authors
['Ali Dadsetan', 'Frank Rudzicz']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
DP-SGD makes fine-tuning differentially private by clipping per-example gradients and adding isotropic Gaussian noise, and this noise slows convergence. Fewer training steps at a fixed noise level also means less privacy budget spent. Gradients of transformer linear layers are close to low-rank, so their singular values decay quickly. DP noise inflates these singular values and destroys the fast decay. Random matrix theory gives estimators that partially recover a low-rank matrix from a noisy observation. Because these estimators only post-process the already-privatized gradient, they leave the privacy guarantee unchanged.

### Method
At each DP-SGD step, after the noisy averaged gradient is formed, the gradient of every linear layer (here the LoRA factors) is treated as a noisy low-rank matrix with known noise std sigma = sigma_DP * C / |B|. The layer gradient is denoised with the Shabalin-Nobel optimal singular-value shrinkage estimator (Eqs. 8-9), which keeps the singular directions above the noise edge sigma(sqrt(m)+sqrt(n)) and shrinks their singular values. A layer is denoised only if its largest singular value exceeds kappa * sigma(sqrt(n)+sqrt(m)) with kappa = 1.02. Otherwise its noisy gradient is kept. Each denoised layer is rescaled to the norm of its noisy gradient. Non-linear-layer gradients are left unchanged. The result is passed to the optimizer.

GLUE setup (Appendix H): RoBERTa-base/large with LoRA r=16, alpha=16 on query, key, value, intermediate.dense and output.dense. Logical batch size 2000, lr 5e-4, clipping C=10, weight decay 0.01, 400 steps, target epsilon 6.7 with delta 1e-5 (1e-6 for MNLI/QQP), PRV accountant (Gopi et al.). The baseline is the same DP-LoRA run without denoising. Validation accuracy is evaluated every 50 steps, and each configuration is run 5 times.

### Claim
On QNLI with RoBERTa-base under DP-LoRA (epsilon = 6.7 over 400 steps), adding the spectral denoiser raises validation accuracy from 50.3 ± 2.3 to 78.2 ± 1.3 at step 200 and from 80.7 ± 0.9 to 84.4 ± 0.3 at step 400.

### Claim Source
Table 1, page 8

### Metric
Validation accuracy (%), higher is better; mean over 5 runs ± half-width of the 95% t-confidence interval of the mean

### Comparison
DP-LoRA + per-layer RMT singular-value denoising vs. standard DP-LoRA, same hyperparameters, noise multiplier and privacy budget

### Falsification Criterion
Over 5 matched runs on QNLI with RoBERTa-base, the denoised run's mean accuracy at step 400 is not above the DP-LoRA mean, or the 95% CIs overlap. At step 200, the denoised run fails to beat DP-LoRA by a margin outside the CIs.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x547 at 0x1CBD1D2CC20>

### Image Kind
table

### Caption
Table 1: Comparison of our SVD denoising method with standard DP-LoRA on GLUE classification tasks. We report mean accuracy across runs ± the half-width of the 95% confidence interval, computed from the standard error over runs (Appendix H). Step speedup and ∆ϵ (privacy budget saved) represent the percentage of iterations and the absolute privacy budget saved by reaching the baseline's accuracy at a given step milestone. Speedup is calculated via linear interpolation.

### Arxiv Url
https://arxiv.org/abs/2510.01137

### Openreview Url
https://openreview.net/forum?id=Phmae0oHes

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.01137

###  Split
train

---

## Paper 45
### Arxiv Id
2510.02425

### Title
Words That Make Language Models Perceive

### Authors
['Sophie L. Wang', 'Phillip Isola', 'Brian Cheung']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Text-only LLMs have never seen images or heard sounds, yet earlier work (the Platonic Representation Hypothesis) found that their embeddings of captions have a neighbourhood structure partly similar to that of vision encoders run on the paired images. That work measured alignment from single forward passes, so alignment was treated as a fixed property of the model. This paper asks whether alignment with a sensory encoder can be raised at inference time by prompting the LLM to 'see' or 'hear' the caption and letting it generate, which bears on whether LLMs encode perceptually grounded structure that context can bring out.

### Method
Each caption c is wrapped in a prompt template: no cue 'Imagine: {caption}.', SEE cue 'Imagine what it would look like to see {caption}.', or HEAR cue 'Imagine what it would sound like to hear {caption}.'. A frozen Qwen3-32B generates a 128-token continuation. The generative representation z_g is the hidden state averaged over all layers and over all tokens of the generated continuation. The single-pass embedding z_e averages hidden states over all layers and the prompt+caption tokens without generating.

For a dataset of n paired items, a cosine-similarity kernel is built from the LLM's caption representations and from a frozen sensory encoder's representation of the paired image (DINOv2-Base ViT-B/14) or audio (BEATs-Iter3). Alignment is mutual-kNN: the average fraction of shared top-k neighbours between the two kernels. The vision comparison uses WiT (1024 Wikipedia image-caption pairs, as in Huh et al. 2024); the audio comparison uses AudioCaps 2.0 (975 pairs). Error bars are ±1 bootstrap standard error (B = 1000, resampling paired rows).

### Claim
With Qwen3-32B generative representations (128 tokens) on WiT, the SEE-cue prompt raises mutual-kNN alignment with DINOv2 from about 0.137 (no cue) to about 0.155, while the HEAR cue leaves it at about 0.136; with single-pass embeddings, the SEE cue does not help (about 0.113 vs 0.122 for no cue).

### Claim Source
Figure 3a, page 4

### Metric
Mutual-kNN alignment between LLM caption kernel and DINOv2 image kernel (higher is better); error bars and shaded band are ±1 bootstrap standard error over resampled paired rows (B = 1000), about ±0.005. Values are read off the plot and approximate. No seed variation over generations is reported.

### Comparison
SEE cue vs. no-cue (and HEAR cue) prompt for Qwen3-32B generative representations z_g, same captions, same encoder; secondary contrast with single-pass embeddings z_e

### Falsification Criterion
On WiT with Qwen3-32B 128-token generations, SEE-cue z_g alignment with DINOv2 is not higher than no-cue z_g alignment by more than about 2 bootstrap SEs (e.g. gain < 0.01), or the HEAR cue matches or beats the SEE cue on DINOv2.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1288x591 at 0x1CBD1D2CD10>

### Image Kind
figure

### Caption
Figure 3: Sensory cues induce a generative text-only LLM representation that has higher alignment with the corresponding encoder. The star denotes matching cue-modality in generative representation. (a) Sensory cued alignment using single-pass embedding (z_e) and generative (z_g) representations. (b) Prompt templates used in generative representations.

### Arxiv Url
https://arxiv.org/abs/2510.02425

### Openreview Url
https://openreview.net/forum?id=6R1lPBxpMO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.02425

###  Split
train

---

## Paper 46
### Arxiv Id
2510.03016

### Title
DELTA: Robustly Training Label-Conditional Diffusion Models with Weak Annotations

### Authors
['Dong-Dong Wu', 'Jiacheng Cui', 'Wei Wang', 'Zhiqiang Shen', 'Masashi Sugiyama']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Label-conditional diffusion models are trained on (image, class label) pairs and assume the labels are clean. In practice labels are often noisy (wrong), ambiguous (a candidate set that contains the true class), or missing for most of the data. Training a conditional diffusion model directly on such weak annotations produces samples that do not match their class, collapse to a few modes per class, or degrade in quality. Earlier robust methods each handle only one kind of weak label and need extra information such as a known noise transition matrix or confidence scores.

### Method
DELTA treats the true label as a latent variable and trains with an EM-style objective. In the generative term, the network's conditional score outputs for all classes are mixed with weights equal to the estimated posterior p(y | x_t, z) given the weak annotation z, and this mixture is regressed onto the standard denoising score-matching target (posterior-weighted score matching). The posterior is computed by the diffusion model itself (an EMA copy) as a diffusion classifier: Bayes' rule over class-conditional ELBOs, evaluated only on a short window of noise levels centred at the median of the EDM log-normal weight (log sigma = -1.2, window length 6.4) to make it cheap enough to run during training. For ambiguous labels the posterior is renormalized over the candidate set. A classification term (posterior-weighted cross-entropy) refines the model's posterior.

Vanilla is the internal ablation: the same joint objective and training setup, but the generative term trains directly on the weak pairs (x, z) without posterior reweighting. Both use EDM with a DDPM++ U-Net (about 55.7M parameters), trained from scratch for 200k iterations with Adam (lr 1e-3) and batch size 64 on CIFAR-10. In the 'Random' ambiguous setting each non-target label is added to the candidate set with probability 0.5. Samples are generated per class and scored with the DLSM evaluation code: FID, IS, Density and Coverage on the pooled samples, plus class-wise CW-FID, CW-Density and CW-Coverage averaged over classes.

### Claim
On CIFAR-10 with random ambiguous labels (each wrong class added to the candidate set with probability 0.5), DELTA reaches CW-FID 10.65 and FID 2.26, versus 27.18 and 7.76 for the Vanilla ablation trained identically without posterior-weighted score matching (clean-label upper bound: 9.83 and 2.05).

### Claim Source
Table 1, page 6

### Metric
Class-wise FID (CW-FID, intra-class FID averaged over the 10 classes) and unconditional FID, lower is better; single runs, no error bars reported

### Comparison
DELTA vs. Vanilla (same architecture, data, weak labels and 200k-iteration budget; only the generative term differs), with a model trained on clean labels as reference

### Falsification Criterion
Training both models on CIFAR-10 with random ambiguous labels (q = 0.5) under the same budget, DELTA's CW-FID is not clearly below Vanilla's (e.g. less than about 1.5x lower, or the gap is within the spread of a few seeds), or DELTA's FID is not clearly below Vanilla's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1150x469 at 0x1CBD1D2CE00>

### Image Kind
table

### Caption
Table 1: Generative results under various weak annotations. The gray-shaded 'Clean' column represents the best performance trained on the fully clean dataset. 'uncond'/'cond' denote unconditional/conditional metrics. Bold numbers indicate better performance.

### Arxiv Url
https://arxiv.org/abs/2510.03016

### Openreview Url
https://openreview.net/forum?id=1fJGfUpQRC

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.03016

###  Split
train

---

## Paper 47
### Arxiv Id
2510.03224

### Title
Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles

### Authors
['DONG LAO', 'Yuxiang Zhang', 'Haniyeh E Oskouie', 'Yangchao Wu', 'Alex Wong', 'Stefano Soatto']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Neural network classifiers and dense predictors can be pushed to wrong outputs by small, imperceptible adversarial input perturbations. Most defenses either retrain the model (adversarial training) or filter/smooth inputs or features with a fixed scheme, which loses information and can be bypassed by adaptive attackers. A defense that works purely at test time, needs no retraining, and plugs into existing architectures would be broadly useful, but test-time defenses for classification often look strong only because the attack does not account for the defense.

### Method
Stochastic resonance (SR) applies a set of small integer-pixel translations g_{u,v} with |u| <= d, |v| <= d (N = (2d+1)^2 shifted copies) to the input image, runs each copy through the network up to a chosen layer, shifts each resulting feature map back by the inverse translation (A_g), and averages the aligned feature maps; the rest of the network then runs on the averaged features. Nothing is trained. For CIFAR-10 classification the ensembling is done at the bottleneck, right before the final linear layer, using translations implemented with torchvision's transforms.functional.affine.

The defense is added at test time to publicly released adversarially trained checkpoints (AT/Madry ResNet-18, TRADES WideResNet-34, MART ResNet-18) inside the FSR codebase and its evaluation protocol. Attacks are FGSM, PGD-20, PGD-100, C&W (all l_inf, eps = 8/255), a per-example worst-case 'Ensemble' over these attacks, and AutoAttack. The default 'Ours' row is described only as non-adaptive (the paper does not spell out how those attacks are generated); in the 'Worst-Case' adaptive setting the attacker has the weights and backpropagates through every SR forward pass. Baselines are other feature-level defenses (FD, CAS, CIFS, FSR) and the test-time output-ensembling method TTE, all on the AT ResNet-18.

### Claim
On CIFAR-10 with the AT ResNet-18 checkpoint, adding test-time stochastic resonance raises PGD-20 (eps=8/255) robust accuracy from 48.22% to 56.08% against a non-adaptive attacker and to 53.58% against a fully adaptive attacker that differentiates through all SR passes, while clean accuracy stays at 84.93% vs 85.02%; non-adaptively it also beats the best baseline, TTE (53.00%).

### Claim Source
Table 1, page 5

### Metric
Top-1 accuracy (%) on the CIFAR-10 test set under l_inf attacks with eps = 8/255, higher is better; single run, no error bars or seeds reported

### Comparison
AT ResNet-18 + SR (non-adaptive and worst-case adaptive attack) vs. the same AT ResNet-18 without defense, and vs. AT + FD / CAS / CIFS / FSR / TTE

### Falsification Criterion
Under an adaptive PGD-20 attack (eps=8/255) that backpropagates through the full SR ensemble (e.g. full white-box gradients, or EOT/BPDA if gradients are obfuscated), the SR-defended AT ResNet-18 scores no more than about 2 points above the undefended AT model's 48.22%, or its clean accuracy drops by more than about 1 point.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1161x516 at 0x1CBD1D2CFB0>

### Image Kind
table

### Caption
Table 1: Defense against adversarial attacks on CIFAR-10. Unlike baselines, we perform defense purely at test-time, and achieve state-of-the-art robustness under different attacks. Even in an adaptive setting (worst-case) where the attacker is fully aware of how defense is applied, the effectiveness of adversarial attacks is still notably reduced, while the computational cost for executing such attacks is significantly increased.

### Arxiv Url
https://arxiv.org/abs/2510.03224

### Openreview Url
https://openreview.net/forum?id=RNQOTYbTSv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.03224

###  Split
train

---

## Paper 48
### Arxiv Id
2510.03352

### Title
Inference-Time Search Using Side Information for Diffusion-Based Image Reconstruction

### Authors
['Mahdi Farahbakhsh', 'Vishnu Teja Kunde', 'Dileep Kalathil', 'Krishna Narayanan', 'JF Chamberland']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Diffusion models are widely used as priors for inverse problems such as inpainting, super-resolution and deblurring. When the measurement is badly degraded, many reconstructions fit it equally well, and posterior sampling rarely recovers the true image. Side information, such as another photo of the same person, a text description or a second MRI contrast, could narrow the solution space. Existing diffusion solvers ignore it, and training a conditional model for each kind of side information needs paired data and retraining.

### Method
The paper treats the posterior given side information s as the unconditional diffusion prior tilted by exp(r(x0; s)/τ), where r is an off-the-shelf reward that scores how consistent a reconstruction is with s. The reward is never differentiated. Instead, N particles of a standard solver (DPS, DAPS or MPGD) are run in parallel, and the reward is evaluated on each particle's Tweedie estimate x̂0|t. Particles are resampled greedily within groups: the best particle in each group is kept and copied. Greedy Search (GS) resamples all N particles every B steps. Recursive Fork-Join Search (RFJS) resamples groups of size N/2^j on a hierarchical schedule (all N every B steps, halves every B/2 steps, and so on), which keeps diversity between groups.

For the chosen claim, the target is a CelebA-HQ face and the side information is a different random image of the same identity. The prior is the FFHQ-pretrained diffusion model used by DPS, the base solver is DAPS (200 steps), and the task is box inpainting with a 96×96 box. The reward is the negative AdaFace identity distance (faces detected by MTCNN) between the reconstruction and the side image. RFJS uses N = 8 and B = 4. Baselines are plain DAPS, Best-of-N (N = 8, final selection by the same side-information reward), GS, and reward-gradient guidance (RGG, scale 13). The evaluation metric is FaceSimilarity: the AdaFace embedding distance between the reconstruction and the ground-truth image, which the method never sees.

### Claim
On CelebA-HQ 96×96 box inpainting with DAPS as the base solver and a reference image of the same identity as side information, RFJS (N=8, B=4) reaches a FaceSimilarity distance to ground truth of 0.423 ± 0.10, against 0.739 ± 0.18 for plain DAPS and 0.611 ± 0.14 for Best-of-8 with the same reward. PSNR, LPIPS and SSIM do not get worse (28.72 vs 28.29 dB PSNR).

### Claim Source
Table 6, page 23 (Appendix C.3)

### Metric
FaceSimilarity (AdaFace identity-embedding distance between reconstruction and ground truth, lower is better); PSNR, LPIPS and SSIM are secondary. ± is the per-image standard deviation across the test images (not seeds); the number of test images is not stated.

### Comparison
DAPS + RFJS vs. plain DAPS (primary), and vs. DAPS + Best-of-N, Greedy Search and reward-gradient guidance with the same AdaFace reward

### Falsification Criterion
With the stated setup (DAPS, 96×96 box inpainting, N=8, B=4, AdaFace reward on a different image of the same identity), mean FaceSimilarity for RFJS is not lower than plain DAPS by clearly more than the per-image std (e.g. the gap is under about 0.15, versus the reported 0.316), or RFJS does not beat Best-of-8 with the same reward.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x283 at 0x1CBD1D2D010>

### Image Kind
table

### Caption
Table 6: Comparison of metrics for various inverse problems using DAPS as the base sampler. For each metric, the best result is shown in bold, and the second best is underlined. We observe that our RFJ Search-based algorithm has the best or the second-best performance in all the tasks.

### Arxiv Url
https://arxiv.org/abs/2510.03352

### Openreview Url
https://openreview.net/forum?id=ySeae740Om

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.03352

###  Split
train

---

## Paper 49
### Arxiv Id
2510.03614

### Title
Neural Bayesian Filtering

### Authors
['Christopher Solinas', 'Radovan Haluška', 'David Sychrovský', 'Finbarr Timbers', 'Nolan Bard', 'Michael Buro', 'Martin Schmid', 'Nathan Sturtevant', 'Michael Bowling']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Bayesian filtering tracks the posterior over a hidden state as noisy observations arrive. Gaussian filters such as the ensemble Kalman filter (EnKF) scale to high dimensions but cannot represent non-Gaussian or multimodal beliefs. Particle filters can represent any distribution, but in high dimensions their weights collapse onto a few particles, and repeated resampling makes the particle set lose diversity (impoverishment). A filter that represents complex beliefs and still works at moderately high state dimension would be useful for data assimilation and tracking.

### Method
Neural Bayesian Filtering (NBF) represents the belief as an embedding θ from a Generative Distribution Embedding: a Set Transformer encoder (three rounds of Induced Set Attention Blocks with pooling) maps a weighted particle set to θ, and a conditional flow-matching generator samples states given θ. Each filter step draws n fresh particles from the generator, propagates each one through the known transition (bootstrap proposal), weights it by the known observation likelihood, and encodes the weighted set into the next embedding. Particles are never resampled. On Lorenz-96 the per-particle 'weight' given to the encoder is the vector of standardized residuals (y_j − x'_j)/σ_obs at the observed sites, clipped to [−20, 20], with zeros at unobserved sites. Encoder and generator are trained jointly on the particle sets that NBF produces during its own rollouts, with the flow-matching loss on the single realized true state as the target (100k AdamW steps, batch 256; 4096 rollout particles at K = 40).

Lorenz-96 setup: a ring of K ∈ {20, 40} sites, RK4 with dt = 0.01, observation window 0.4 time units, process noise std 0.25 per window, every second site observed with Gaussian noise. Training draws the forcing F from [5,7] ∪ [9,11] and σ_obs from [0.5, 1.1]. Evaluation uses the held-out F = 8 with σ_obs = 1, 20-step episodes, scores averaged after a 5-step spin-up over 500 episodes. Baselines: a stochastic EnKF (100 members, inflation 1.05, Gaspari–Cohn localization radius 4), a bootstrap PF, and a regularized PF (PF-Reg, Liu–West shrinkage jitter), each with up to 262,144 particles. Metrics: RMSE of the posterior mean, NLL of the true state (NBF via flow-matching density, EnKF via Gaussian density), and CRPS.

### Claim
On Lorenz-96 with K = 40 at the held-out forcing F = 8 (σ_obs = 1), NBF with 1024 particles reaches RMSE 1.060 and NLL 53.6. The localized EnKF(100) reaches RMSE 1.506 and NLL 63.1, and the regularized particle filter with 131,072 particles reaches RMSE 4.332 (SEMs ≤ 0.03 RMSE, ≤ 0.2 nats NLL).

### Claim Source
Table 1, page 7 (full budgets in Table 12, page 24)

### Metric
RMSE of the posterior mean against the true state (lower is better), plus NLL of the true state in nats (lower is better) and CRPS. Scores are averaged over steps after a 5-step spin-up and over 500 episodes. ± is the SEM: for NBF it is over 3 independently trained models, and for the classical filters it is over episodes. The table gives only the upper bounds SEM ≤ 0.2 nats on NLL and ≤ 0.03 on RMSE and CRPS.

### Comparison
NBF(1024) and NBF(4096) vs. EnKF(100) and PF-Reg(131072), with identical dynamics, observation model, initial belief and evaluation seeds. Appendix Table 12 adds bootstrap PF, PF-OP (locally optimal proposal) and PF-RM (resample-move) with up to 262,144 particles. The best of these at K = 40 reaches RMSE 3.952.

### Falsification Criterion
The claim is refuted if, at K = 40, F = 8, σ_obs = 1, a reproduced NBF does not reach a clearly lower RMSE than a localized EnKF(100) under the same settings (for example, NBF RMSE ≥ about 1.4, or within a few SEMs of the EnKF), or if its NLL is not below the EnKF's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x288 at 0x1CBD1D2D100>

### Image Kind
table

### Caption
Table 1: Lorenz-96 at the held-out F = 8. ms is wall-clock per filter step on one L40S GPU. SEMs are at most 0.2 nats on NLL and 0.03 on RMSE and CRPS.

### Arxiv Url
https://arxiv.org/abs/2510.03614

### Openreview Url
https://openreview.net/forum?id=D4Tzo5hpy3

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.03614

###  Split
train

---

## Paper 50
### Arxiv Id
2510.05197

### Title
Efficient Prediction of Pass@k Scaling in Large Language Models

### Authors
['Joshua Kazdan', 'Colin Sullivan', 'Rylan Schaeffer', 'Youssef Allouah', 'Kyssen Yu', 'Noam Levi', 'Sanmi Koyejo']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Repeated sampling raises both what LLMs can do (solving hard math and code problems) and the harm they can cause (jailbreaks succeed eventually). Forecasting pass@k, the chance that at least one of k attempts succeeds, at large k is useful for capability and safety evaluation, but measuring it directly takes at least k samples per problem. Common approaches fit a power law to low-k estimates with log-log linear regression, or fit a discretized scaled-beta distribution to per-problem success rates (Schaeffer et al., 2025). The paper argues that both are statistically flawed when data is limited.

### Method
The proposed estimator models each problem's single-attempt success probability pass_i@1 as drawn from a Beta(α, β) distribution, so that the observed success count s_i out of b_i attempts follows a beta-binomial. α and β are fit by maximum likelihood on the (s_i, b_i) counts (Eq. 15-16), and pass@k is predicted as E_{p~Beta(α,β)}[1 - (1-p)^k] (Eq. 17). Sampling is dynamic (Algorithm 1-2): each new sample goes to the problem with the fewest successes so far, with ties broken by fewest attempts, and then uniformly at random. This concentrates the budget on hard problems, and it works because the beta-binomial likelihood allows a different b_i for each problem.

Baselines: (1) log-log linear regression of -log(pass@k) on log k, using unbiased pass@k estimates for k up to b and clipping predictions at 1; (2) the discretized-beta fit of Schaeffer et al. (log-spaced bins, multinomial likelihood), extended to predict pass@k via Eq. 14. Both baselines use uniform sampling: shuffle each problem's samples and take the first B/m. The data is the existing 10,000 samples per problem from Brown et al. (2024) (MATH, Pythia models) and Hughes et al. (2024), roughly 100-200 problems per dataset (Appendix F says 128). Ground truth is pass@k computed from all 10,000 samples. Predictions are made for log-spaced k from 100 to 10,000 and scored by squared error against ground truth; Figure 9 plots MSE against the total budget B from 10^2 to 10^4 (Appendix E says these plots are 'for fixed k', without naming the k).

### Claim
On MATH with Pythia models (160M-12B) and a total budget of 10^4 samples, the Dynamic + Beta-Binomial estimator reaches pass@k prediction MSE of about 2e-3 to 2e-2. Both log-log regression and the discretized-beta estimator stay at about 8e-2 or higher (roughly 0.08-0.3) on all six models, a gap of about 4x to 40x.

### Claim Source
Figure 9 (MATH panel), page 23

### Metric
Mean squared error between predicted and ground-truth pass@k (computed from all 10,000 samples); lower is better; log-scale y-axis. Appendix E describes these MSE-vs-budget plots as 'for fixed k', but the k used in Figure 9 is not stated (Section 5.1 predicts log-spaced k from 100 to 10,000). The shaded bands are not defined in the caption; Figure 1 states that its error bars are bootstrapped 95% CIs, and the bands here are presumably the same. No exact numbers are reported.

### Comparison
Dynamic sampling + beta-binomial MLE vs. log-log linear regression (uniform sampling, clipped at 1) vs. discretized scaled-beta fit of Schaeffer et al. (uniform sampling), all given the same total sample budget B drawn from the same 10,000-sample pool

### Falsification Criterion
At B = 10^4 on MATH/Pythia, the beta-binomial estimator's MSE is not clearly lower (e.g. less than about 3x lower) than the better of the two baselines on most of the six models, or the MSE does not drop steeply with budget as shown.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=916x661 at 0x1CBD1D2D1F0>

### Image Kind
figure

### Caption
Figure 9: MSE scaling with increasing budget. As expected, more samples generally leads to a reduction in MSE across all approaches. For some models our approach reaches MSE more than 10x lower than its counterparts.

### Arxiv Url
https://arxiv.org/abs/2510.05197

### Openreview Url
https://openreview.net/forum?id=kSIarHMFfh

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2510.05197

###  Split
train

---
