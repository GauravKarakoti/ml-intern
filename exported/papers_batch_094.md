# NeurIPS 2026 Papers — Batch 94

## Paper 931
### Arxiv Id
2610.34137

### Title
Self-Evolution Reasoner: Continuous Optimization via Policy-Intrinsic Exploration and Exploitation

### Authors
['Wenhang Shi', 'Yiren Chen', 'Zhe Zhao', 'Jinhao Dong', 'WEI LU', 'Xiaoyong Du']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Reinforcement learning with verifiable rewards (RLVR, e.g. GRPO) and on-policy context distillation (OPCD) let an LLM improve its reasoning from its own sampled solutions. Both need the policy to sample at least one correct solution per problem before they get any learning signal. On hard tasks where the model almost never solves a problem, training stalls. Adding expert solutions from a stronger model gets around this, but those solutions are off-policy, and the student cannot fully absorb reasoning from a distribution that differs from its own.

### Method
SEPO (Self-Evolution Policy Optimization) uses the ground-truth label as a hint so that the model produces its own correct reasoning. For each problem, the student samples G = 8 unhinted rollouts. An EMA copy of the student (the teacher, EMA rate 0.05) is given the problem plus 'Correct answer: y*; reason as you naturally would without this hint' and samples H = 4 candidate reasoning traces. Only traces whose final answer passes the verifier are kept. The teacher, conditioned on a retained trace as a 'reference solution', then scores each student rollout token by token. The student minimizes the Jensen-Shannon divergence to this teacher over the student's top-100 tokens plus one tail bucket, with importance-ratio clipping at 2.0. Problems with no retained trace give no loss.

Baselines share the global batch (32 prompts), G = 8 and the EMA teacher. They are an enhanced off-policy GRPO (asymmetric clipping, off-policy correction), OPCD (Self) whose teacher context is one of the student's own correct rollouts, OPCD (Expert) whose context is a DeepSeek-V3.2 solution, and OPCD (Label) whose teacher sees only the label with no guided-deduction prompt. All methods train Qwen3-8B (non-thinking mode) with verl and FSDP2 on 8 H20 GPUs at lr 1e-5. The metric is test avg@16 (accuracy averaged over 16 samples), averaged over 3 seeds. Arrow Maze is a SynLogic task on which Qwen3-8B's initial pass@16 is exactly zero.

### Claim
On SynLogic Arrow Maze with Qwen3-8B (initial pass@16 = 0), SEPO raises test avg@16 to about 12.5 after 16 hours of training. Under matched conditions, GRPO and OPCD (Self) stay at about 0, OPCD (Label) at about 1 and OPCD (Expert) at about 4.

### Claim Source
Figure 2(b), page 7

### Metric
Test accuracy avg@16 (%, higher is better) vs. training wall-clock time. Curves are the mean over 3 runs; shaded regions are std across the 3 runs (no numeric std given for this figure).

### Comparison
SEPO vs. GRPO (off-policy), OPCD (Self), OPCD (Expert, DeepSeek-V3.2 contexts) and OPCD (Label), all trained on Qwen3-8B for 16 h with the same batch size, rollouts per prompt and EMA teacher.

### Falsification Criterion
Under the same budget, SEPO fails to get clearly above 0 on Arrow Maze (e.g. it stays below ~5 avg@16 after 16 h). Or a baseline (in particular OPCD (Expert) or OPCD (Label)) reaches a final accuracy within the run-to-run spread of SEPO's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x461 at 0x1CBE011C2C0>

### Image Kind
figure

### Caption
Figure 2: Training process on (a) Chemistry and (b) Arrow Maze tasks using Qwen3-8B. Shaded regions show the standard deviation across 3 runs. SEPO consistently maintains top performance throughout training, achieving effective improvements even on Arrow Maze where baselines fail.

### Arxiv Url
https://arxiv.org/abs/2610.34137

### Openreview Url
https://openreview.net/forum?id=vAhTbJQW5J

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.34137

###  Split
train

---

## Paper 932
### Arxiv Id
2610.34462

### Title
End-to-End Neural Modeling of EM Response and Design Performance for Free-Form RFIC Passives

### Authors
['Yuhao Mao', 'Chenhao Chu', 'Martin Vechev', 'Hua Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Passive matching networks in RF integrated-circuit power amplifiers are designed by repeatedly running finite-difference electromagnetic (EM) simulation, which can take up to 20 minutes per layout over the full frequency band. Neural surrogates exist, but most handle only templated layouts and predict only the EM response (S-parameters). The downstream design performance (input impedance, passive efficiency, max gain) is then computed by a circuit solver that is very sensitive to small EM-response errors. The paper targets free-form pixelated layouts and predicts both the EM response and the design performance under varying frequency and circuit context.

### Method
Each layout is a binary 2x18x18 mask (two metal layers). A frequency-conditioned neural simulator (conv stem, layer norm, four residual blocks, with per-channel and per-position FiLM-style scale/shift predicted from a Fourier encoding of frequency) maps (mask, f) to a feature u. Two linear heads produce the explicit EM response S_hat (20 complex S-parameter entries, 40 reals) and a complementary response Z_comp. A circuit-conditioned neural solver (an MLP) takes (S_hat, Z_comp) plus Fourier-encoded capacitor values C1 and C2 and predicts design performance (complex Z_in, passive efficiency, max gain). Everything is trained end-to-end with normalized MSE on both the EM targets and the design targets (L_pred = L_EM + L_design), over 501 frequencies (10-60 GHz) and 200 sampled circuit contexts per layout. The paper also proposes an optional dependence regularizer lambda_corr * L_corr that penalizes the covariance between S_hat and Z_comp (stop-gradient on W_S and Cov(u), so it only affects Z_comp).

The ablation in Figure 9 trains the 21M-parameter input-matching model with and without Z_comp, so in the ablated model the solver sees only S_hat. The with-Z_comp model is the unregularized one (lambda_corr = 0): its per-target averages are identical to the lambda_corr = 0 run in Figure 18 (App. B.4), and it is trained and tested on the full (mixed) distribution. Data: 61,515 layouts (contour-seeded and random-path-seeded), split 7:1:2. Training uses AdamW (lr 1e-4, wd 1e-2, cosine to 1e-6) for 500 epochs, and the reported checkpoint has the best validation loss. The metric is test R^2 per target, averaged over output dimensions and frequency.

### Claim
For the 21M input-matching model on the full test distribution, adding the complementary response Z_comp raises frequency-averaged R^2 on every target, most clearly on |S| (0.9976 vs. 0.9884, with the ablated model dropping to about 0.95 near 60 GHz), and also on max gain (0.8971 vs. 0.8887) and |Z_in| (0.9878 vs. 0.9846).

### Claim Source
Figure 9, page 9

### Metric
test R^2 per target (higher is better), averaged over output dimensions and the 501 frequencies; single training run per model, no error bars

### Comparison
21M model with Z_comp vs. the same model and training setup without Z_comp (solver sees only the explicit EM response)

### Falsification Criterion
A retrained model without Z_comp reaches an average |S| R^2 within about 0.002 of the model with Z_comp (no high-frequency collapse), or the gap disappears across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x577 at 0x1CBE011C3E0>

### Image Kind
figure

### Caption
Figure 9: Effect of the complementary response for the 21M input matching model.

### Arxiv Url
https://arxiv.org/abs/2610.34462

### Openreview Url
https://openreview.net/forum?id=1jB1kt5Wfx

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.34462

###  Split
train

---

## Paper 933
### Arxiv Id
2610.34828

### Title
Transporting Quantiles to Codebook: Scalable Vector Quantization without Codebook Collapse

### Authors
['Yuwei Zeng', 'Zekun Shi']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
VQ-VAE tokenizers map continuous encoder outputs to the nearest vector in a learned codebook so that autoregressive or masked generative models can work on discrete tokens. A well-known failure is codebook collapse: as the codebook grows, only a small fraction of codes is ever selected, so a larger vocabulary adds little capacity. Existing fixes either add auxiliary entropy losses, replace learned codebooks with fixed grids (lookup-free quantization, LFQ), or use optimal-transport assignment (OptVQ), each with trade-offs between utilization and quantization accuracy.

### Method
FlowVQ defines a fixed prior codebook C0 in a Gaussian source space by mapping K Sobol points in [0,1]^d through the inverse Gaussian CDF, so each code covers roughly equal probability mass. A small flow-matching velocity field (4-layer MLP, hidden size 256, ~0.2M parameters) is trained jointly with the autoencoder to transport N(0, I) to the current encoder latent distribution. Every 1000 steps the codebook C1 used for nearest-neighbour quantization is recomputed as the ODE pushforward of C0 through the flow, so codes follow the latent density. The explicit codebook loss is dropped; the encoder still gets the commitment loss and the straight-through estimator.

Self-correction pushes N·K (N = 50) dense Sobol prior samples through the flow, assigns them to the nearest transported code, and moves each code toward its cluster centroid for a few k-means-style iterations. An optional online correction re-adds the standard codebook loss on real latents. On CIFAR-10 (32x32, downsampling f = 4 to an 8x8 token grid) all methods share the same VQ-GAN-style encoder/decoder (hidden 128, multipliers [1,2,4], perceptual + discriminator losses), batch size 128, AdamW at lr 1e-4, and 325K steps for |C| = 16384; the baselines use an auxiliary entropy loss by default, while FlowVQ does not.

### Claim
On CIFAR-10 with identical encoder/decoder and training, FlowVQ uses 100% of the codebook at |C| = 10240 and 16384 (entropy 13.28 and 13.97 bits), while VQ-GAN collapses to 2.7% and 2.8% utilization (entropy 8.07 and 8.57). At |C| = 16384, d = 14, FlowVQ also reaches a lower rFID than every baseline: 1.40 vs. 1.65 for VQ-GAN, 1.72 for OptVQ and 2.03 for LFQ.

### Claim Source
Table 1, page 5

### Metric
Codebook utilization (% of codes used on the evaluation set, higher is better) and code-usage entropy in bits (max log2|C|); reconstruction FID on CIFAR-10 (rFID, lower is better). Single runs, no ± reported.

### Comparison
FlowVQ (no entropy loss) vs. VQ-GAN, LFQ and OptVQ (each with auxiliary entropy loss) under the same architecture, latent dimension and codebook size

### Falsification Criterion
Retraining both models on CIFAR-10 at |C| = 16384, d = 14 with the shared architecture: FlowVQ utilization falls well below 100% (e.g. under 90%), or VQ-GAN utilization is not collapsed (e.g. above 50%), or FlowVQ's rFID is not lower than VQ-GAN's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x580 at 0x1CBE011C440>

### Image Kind
table

### Caption
Table 1: Evaluation of image quality and codebook utilization on CIFAR-10. By default, all baselines optimize the auxiliary entropy loss while FlowVQ does not if not specified. As the entropy maximization is tightly coupled in the OptVQ optimization process, we did not explore removing it.

### Arxiv Url
https://arxiv.org/abs/2610.34828

### Openreview Url
https://openreview.net/forum?id=bYAJ4GjECY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.34828

###  Split
train

---

## Paper 934
### Arxiv Id
2610.34876

### Title
CoDeRNet: Selective Cross-Task Routing under Heterogeneous Supervision for Change Detection and Captioning

### Authors
['Eunki Cho', 'Hyeon Bae Kim', 'Seong Tae Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Change Detection & Captioning (CDC) takes a pair of remote-sensing images of the same place at two times and asks one model both to segment the changed pixels and to write a sentence describing the change. Detection gets dense pixel-level supervision while captioning gets only sentence-level supervision, so the two branches learn representations of different reliability. Earlier unified CDC models (MCINet, CTMTNet) share features or train the two heads jointly. This paper argues that information should instead be passed between the two branches selectively, only where the receiving branch needs help and the sending branch is reliable.

### Method
CoDeRNet uses a weight-shared ImageNet-1K ConvNeXt-Base encoder on both images. At each scale it builds a change feature by a 1x1 convolution over [F_t0, F_t1, |F_t1 - F_t0|, F_t1 - F_t0], then projects it into separate detection and captioning branch features. The detection head is an FPN decoder trained with cross-entropy + Dice loss. The captioning head is a Transformer decoder over global, region-pooled (pool size 2) and local tokens, trained with token cross-entropy. The two losses are each divided by their own detached magnitude and summed.

Confidence-Decomposed Routing (CoDeR) moves features between branches. For target feature F_t and source feature F_s at the same scale, C_t = sigmoid(conv1x1(F_t)), C_s = sigmoid(conv1x1(F_s)), M = (1 - C_t) * C_s, and F_t' = F_t + M * g(F_s), where g is a light adapter. It is applied in both directions with separate parameters: caption to detection at 1/8 scale, detection to caption at 1/16 scale. The key ablation (Table 3(a)) compares this full model with the same jointly trained model with CoDeR removed, and with single-task models. Training: Adam with lr 1e-4 halved every 50 epochs, effective batch 64, 100 epochs on LEVIR-MCI, flips and 90-degree rotations with direction words in captions remapped, greedy decoding with max caption length 41. A run takes about 12 hours on one RTX 4090.

### Claim
On the LEVIR-MCI test set, adding bidirectional CoDeR routing to the otherwise identical jointly trained detection+captioning model raises captioning CIDEr-D from 136.18 to 141.79 and BLEU-4 from 64.41 to 66.27, while change-detection mIoU stays essentially unchanged (87.67 to 87.79); the CoDeR model also beats the strongest no-routing captioning baseline in the table, the captioning-only model (CIDEr-D 137.41, BLEU-4 63.18).

### Claim Source
Table 3(a), page 8

### Metric
CIDEr-D and BLEU-4 (higher is better) for captioning, plus METEOR and ROUGE-L; mIoU (higher is better) over building/road/no-change for detection. Single run per setting; no standard deviations or seeds are reported.

### Comparison
Joint Seg+Cap training with CoDeR vs. the same joint training without CoDeR (and single-task Seg-only / Cap-only models), all with the same ConvNeXt-B backbone, branch interfaces, decoders and training recipe. Note that for captioning the Cap-only model (CIDEr-D 137.41) is a stronger no-routing baseline than joint training without CoDeR (136.18), so the margin over the best no-routing baseline is about 4.4 CIDEr-D, not 5.6.

### Falsification Criterion
Retraining both variants (ideally over several seeds) gives a CIDEr-D gain from CoDeR that is near zero or within the seed-to-seed spread of either variant, or the with-CoDeR model does not exceed the without-CoDeR model on BLEU-4 and CIDEr-D.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x294 at 0x1CBE011C5F0>

### Image Kind
table

### Caption
Table 3: Ablation studies on LEVIR-MCI [25]. (a) Effect of joint training and explicit interaction, comparing single-task training, joint training without CoDeR, and joint training with CoDeR. (b) Effect of CoDeR directionality, comparing two single-direction settings with the bidirectional design. Bold indicates the best result in each column.

### Arxiv Url
https://arxiv.org/abs/2610.34876

### Openreview Url
https://openreview.net/forum?id=qs10J0MYjM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.34876

###  Split
train

---

## Paper 935
### Arxiv Id
2610.35652

### Title
Active Learning of Conditional Generative Models via the Transport Neural Tangent Kernel

### Authors
['Jayoung Ryu', 'Kyunghyun Cho', 'Romain Lopez']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In many scientific experiments the measured output for one input (a drug, a cell type, a weather station) is a whole distribution of samples, not a single number, and new measurements are expensive. Pool-based active learning picks which inputs to measure next, but existing methods for regression assume scalar or vector outputs and in effect only target the conditional mean. The paper shows that the 2-Wasserstein test risk of a conditional generative model splits into a mean term and a shape term, so mean-based acquisition ignores errors in the shape of the predicted distribution.

### Method
The transport Neural Tangent Kernel (tNTK) is k(x, x') = ∫ Tr[D_θ T_θ(x)(y)ᵀ D_θ T_θ(x')(y)] dν(y): the inner product of parameter Jacobians of the transport map T_θ(x), which pushes a base measure ν onto the predicted conditional distribution, integrated over ν. In 1D with a monotone map this becomes k(x, x') = ∫₀¹ ∇_θ F_θ⁻¹(x; τ)ᵀ ∇_θ F_θ⁻¹(x'; τ) dτ, computed over the predicted quantile function. The tNTK is used as a GP covariance, and inputs are chosen greedily to minimize the average GP posterior variance (λ-regularized) over the pool plus the training set (Algorithm 1, the BAIT-style rule of Holzmüller et al.). As elsewhere in the experiments, the kernel uses last-layer parameters.

For conditional quantile prediction (Section 5.2, Appendix D.4), an MLP takes station (longitude, latitude, elevation) and outputs 32 non-crossing quantiles at τ_k = (2k-1)/64 (a base quantile plus softplus increments). It is trained with the squared W2 loss with early stopping, and the hyperparameters are chosen by CV and listed in Table S1. Dew Point uses 1000 randomly selected NOAA GSOD stations (2023-2025) with at least 512 daily measurements. Baselines use the same acquisition rule with the last-layer NTK of a network of the same size trained to predict the mean (NTK), the mean and variance (NTK mean-var), or the quartiles (NTK quartile). BALSA-EMD and random sampling are also compared. The metric is the change in test W2² risk from iteration 0, averaged over T = 5 AL rounds and K = 5 folds per seed.

### Claim
On the NOAA Dew Point conditional quantile task with B0 = 10 initial stations and B = 1 added per round, tNTK acquisition reduces Wasserstein test risk by −212.74 ± 11.73 (×10⁻³), compared with −159.24 ± 10.32 for the best NTK baseline (mean-var) and −76.55 ± 10.15 for random. With B0 + B = 5 + 5, tNTK reaches −442.25 ± 22.34, compared with −375.47 ± 22.57 for the best baseline (NTK quartile).

### Claim Source
Table 1, page 8

### Metric
Change in Wasserstein (W2²) test risk from iteration 0, in units of 10⁻³ (lower/more negative is better). For each seed it is averaged over T = 5 AL iterations and K = 5 folds; ± is the standard error across N = 10 seeds.

### Comparison
tNTK vs. NTK (mean), NTK (mean-var), NTK (quartile), BALSA-EMD and Random, all using the same quantile network and the same greedy total-posterior-variance acquisition rule (except Random and BALSA-EMD)

### Falsification Criterion
On Dew Point at 10+1 (or 5+5), the best NTK-variant baseline comes within about one standard error of tNTK's mean risk reduction, or beats it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x744 at 0x1CBE011C650>

### Image Kind
table

### Caption
Table 1: Change in Wasserstein test risk from iteration 0 (lower is better). For each seed, we average over T = 5 iterations and K = 5 folds; we then report mean ± standard error across N = 10 seeds, in units of 10⁻³. Column headers indicate B0 + B, the initial training set size and the number of conditions added per AL round. Best mean per column shown in bold.

### Arxiv Url
https://arxiv.org/abs/2610.35652

### Openreview Url
https://openreview.net/forum?id=WioQm89GJJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.35652

###  Split
train

---

## Paper 936
### Arxiv Id
2610.35733

### Title
Multi-Objective Reinforcement Learning Using Routed Ensembles and Trajectory Attribution

### Authors
['Zhenshuo Zhang', 'Ruoxuan Xiong', 'Hongyang Zhang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In multi-objective RL an agent receives a vector of rewards (e.g. speed vs. energy, helpfulness vs. safety) and should perform well for any preference weighting of them. The optimal policy can change sharply with the weighting, so learning a single preference-conditioned policy, or sharing all trajectories across preferences, can cause negative transfer when objectives conflict. Approximating the Pareto front with few policies and little data is the core difficulty, and standard benchmarks measure it with the hypervolume (HV) and the number of distinct Pareto points found (cardinality).

### Method
Routed ensemble policy learning (Algorithm 1) keeps N basis policies (N = 3 for MO-Gymnasium, Table 7). In each iteration a preference w is sampled and B trajectories are collected, each from a uniformly chosen basis policy. Each basis policy j is scored on each trajectory by its estimated scalarized return <w, sum_h sum_a r(s_h, a) pi_j(s_h, a)>, each trajectory is routed to the highest-scoring policy, and each basis policy is then updated only on its routed trajectories with the base learner F. Routing is a drop-in module on top of a published base learner, which for discrete MO-Gymnasium tasks is Pareto Q-Learning (PQL).

Baselines are PQL, MPMOQL and Envelope Q-learning with hyperparameters from their official implementations, plus a 'uniform assignment' ablation that assigns trajectories to the N basis policies at random instead of by score. All methods are trained for 10^4 time steps on the discrete benchmarks (Deep-Sea-Treasure, Fruit-Tree) and evaluated by hypervolume (HV) and cardinality of the resulting front.

### Claim
On discrete MO-Gymnasium tasks with a 10^4-step budget, routed ensembles on top of PQL (Algorithm 1, N = 3) reach a higher hypervolume than every baseline: Deep-Sea-Treasure HV 1.10 ± 0.00 (×10^3) vs. Envelope 0.79 ± 0.00, PQL 0.76 ± 0.30 and uniform assignment 0.62 ± 0.20; Fruit-Tree HV 9.30 ± 0.00 (×10^3) vs. uniform assignment 8.29 ± 0.38 and PQL 6.69 ± 0.95, with all 10 Deep-Sea-Treasure Pareto points recovered (cardinality 10 vs. at most 8.3).

### Claim Source
Table 1 (bottom block), page 10

### Metric
Hypervolume (×10^3, higher is better) and cardinality (×10, higher is better) of the learned Pareto front; ± is reported but not defined (seed count not stated)

### Comparison
Algorithm 1 (routed ensemble over PQL) vs. PQL, MPMOQL, Envelope, and uniform (random) assignment of trajectories to the same number of basis policies, under the same 10^4-step budget

### Falsification Criterion
With matched budgets over several seeds, Algorithm 1's HV is not above the best baseline (Envelope/PQL on Deep-Sea-Treasure, uniform assignment on Fruit-Tree) by more than the seed std, or uniform assignment matches routing on Fruit-Tree.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x505 at 0x1CBE011C800>

### Image Kind
table

### Caption
Table 1: Comparison of our approach with several baseline methods. We report the average success rate on Meta-World, HV and UT on MuJoCo, as well as HV and Cardinality on Grid-World.

### Arxiv Url
https://arxiv.org/abs/2610.35733

### Openreview Url
https://openreview.net/forum?id=Gu5Cac1bXm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.35733

###  Split
train

---

## Paper 937
### Arxiv Id
2610.35842

### Title
MedVTok: A General-Purpose Medical Visual Tokenizer

### Authors
['Chenglong Ma', 'Yuanfeng Ji', 'Junzhi Ning', 'Jiyao Liu', 'Yujie Wei', 'Shaohao Rui', 'Chaoyang Zhang', 'Wenjie Li', 'Wenhao Tang', 'Cheng Tang', 'Wei Li', 'Shujian Gao', 'Yujie Zhang', 'Ying Chen', 'Zilong Li', 'Zongyuan Ge', 'Diping Song', 'Jin Ye', 'Ming Hu', 'Junjun He', 'Hongming Shan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multimodal medical AI systems need a visual front end that turns images into tokens a downstream model can consume. Existing medical visual tokenizers are usually tied to one modality or one dimensionality (2D images vs. 3D CT/MRI volumes), so multimodal systems end up with fragmented representations. A tokenizer that maps many modalities and both 2D and 3D inputs into one token space, while keeping both pixel-level fidelity and clinical semantics, would serve as a reusable interface across tasks.

### Method
MedVTok is a transformer autoencoder (27-block encoder and decoder, d = 1152, encoder initialized from SigLIP2) with dimension-agnostic 4x16x16 patchification and RoPE over patch coordinates, trained with reconstruction (pixel, LPIPS, adversarial), KL, a slice differential regularization on 3D volumes, and Multi-Expert Representation Alignment (MERA). In MERA, a mean-pooled global representation of the tokens is contrastively aligned to features from a panel of frozen modality-specific expert encoders (projected into a shared space), and also back-projected into each expert's own space with a cosine loss. Training uses 28.8M 2D images and 70K volumes over 9 modalities in two 100K-step stages.

For the claim, every tokenizer is frozen. A global feature is taken from the CLS token (or equivalent global representation; tokenizers without one have all features concatenated), L2-normalized, and used for k-NN classification with cosine similarity and softmax-weighted voting (temperature 0.07). k is swept over {10, 20, 100, 200} on the validation set and the best accuracy is reported. Images are at 256x256 where possible. There are 9 benchmarks, one per modality: JSIEC (CFP), ChestCTScan (CT), HAM10K (dermoscopy), PolypDiag (endoscopy), BRISC (MRI), OCTDL (OCT), LungHist700 (pathology), BUSBRA (ultrasound), Kermany (X-ray). Retrieval Recall@1 uses the same features, with the train split as the gallery.

### Claim
With frozen features and k-NN classification averaged over 9 single-modality medical benchmarks, MedVTok reaches 80.23% accuracy, above the best semantic encoder MedImageInsight (76.21%) and the prior unified medical tokenizer MedITok (73.55%), with the largest gains on CFP/JSIEC (90.25 vs. 81.07 best other) and OCT/OCTDL (94.00 vs. 90.79).

### Claim Source
Table 2, page 7

### Metric
k-NN top-1 accuracy (%), higher is better, best over k in {10, 20, 100, 200} chosen on validation; Recall@1 (%) also reported. No error bars or seeds reported.

### Comparison
MedVTok vs. general tokenizers (SDVAE, TokenFlow, MingTok, UniTok, AToken), medical semantic encoders (BiomedCLIP, MedSigLIP, MedImageInsight) and medical tokenizers (PUMIT, MedVAE, MedITok), all frozen under the same k-NN protocol

### Falsification Criterion
Under the same frozen-feature k-NN protocol, MedVTok's 9-benchmark average accuracy is not above MedImageInsight's (76.21%) and MedSigLIP's (74.12%), or its lead on JSIEC and OCTDL disappears.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x727 at 0x1CBE011C9B0>

### Image Kind
table

### Caption
Table 2: Image classification and retrieval evaluation [Accuracy (%)↑, Recall@1 (%)↑]. *: semantic encoder.

### Arxiv Url
https://arxiv.org/abs/2610.35842

### Openreview Url
https://openreview.net/forum?id=VGTDLvJS3w

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.35842

###  Split
train

---

## Paper 938
### Arxiv Id
2610.36146

### Title
From Structural Feedback to Prompt Policies: Learning Faithful Text-to-Image Prompt Editors

### Authors
['Wentao Ye', 'Yali Ye', 'Zhiqing Xiao', 'Ru Peng', 'Xinpeng Ti', 'Liyao Li', 'Zhanming Shen', 'Peng Lu', 'Jie Zhang', 'Haobo Wang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Automatic prompt optimizers for text-to-image models rewrite a user's prompt to get nicer images, but stylistic rewriting can silently drop objects, change attributes or break relations ('a tiger with a gold crown') while global text–image similarity such as CLIP score stays high. Prior structure-aware methods (OPT2I, VisualPrompter) diagnose missing scene-graph elements at test time and ask an LLM to revise the prompt iteratively. This paper asks whether that structural feedback can instead train a reusable editing policy that preserves the requested objects and relations in a single pass.

### Method
StruPO parses the input prompt into a scene graph (object phrases with attributes, plus relation triplets) and calibrates it with one rendered image: GLIP-T grounding and BLIP-base relation verification filter ambiguous auxiliary elements (style/camera phrases), while core elements are always kept. A frozen CLIP ViT-L/14 text encoder plus a two-layer GCN (hidden 768) encode prompt tokens and graph elements; a BART-base editor outputs deletion, reordering and insertion actions applied to the input tokens. The editor is first supervised-fine-tuned on 144K Lexica-derived input/target pairs (56K updates), then trained with GRPO on 24K prompts (6K updates, N=4 rollouts, M=3 SD v1.5 images per rollout averaged before group normalization). The reward is 0.6 x the mean over constraints of clipped-log-transformed GLIP object and BLIP relation confidences + 1 x LAION improved-aesthetic score + 5 x CLIP similarity; only the GCN and editor are trained.

Evaluation uses Stable Diffusion v1.5 on a disjoint 2K-prompt Lexica test set, three images per prompt with matched seeds. Object recall (OR) and relation recall (RR) use thresholded GLIP/BLIP grounding on held-out images; SGR = (OR+RR)/2. The GPT-4o-SG-Iter baseline renders an image, gets a structural critique (missing objects, wrong attributes, broken relations), and has GPT-4o rewrite the prompt, for three rounds. The whole generation/evaluation pipeline is repeated with three independent seed lists.

### Claim
On the 2K-prompt Lexica test set with Stable Diffusion v1.5, StruPO reaches relation recall 69.51 ± 0.29 vs. 66.55 ± 0.32 for the three-round GPT-4o structural-feedback loop (GPT-4o-SG-Iter) and 61.20 ± 0.25 for Promptist, with SGR 80.67 ± 0.19 vs. 78.82 ± 0.20, while matching its aesthetic gain (AES∆ 0.63 vs. 0.61).

### Claim Source
Table 23, page 34 (Appendix G.7); Table 1 (page 7) reports slightly different single-run StruPO Lexica numbers (RR 69.64, SGR 80.74)

### Metric
Relation recall RR (%, higher is better) from thresholded BLIP relation verification on generated images; also OR, SGR, AES∆ and Gemini-VQA. ± is std over three independent matched seed lists for image generation/evaluation (not over training runs). Table 21 separately reports StruPO RR 69.64 ± 0.31 over three training seeds.

### Comparison
StruPO (single-pass learned editor) vs. GPT-4o-SG-Iter (3 rounds of render, structural critique, GPT-4o rewrite), Promptist, VisualPrompter and a style-template baseline, all with matched prompts, sampler, seeds and three-image averaging.

### Falsification Criterion
A retrained StruPO editor evaluated under the same protocol fails to beat GPT-4o-SG-Iter on Lexica RR by more than about 1 point (the combined seed spread), or its RR falls to the level of Promptist (~61%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x297 at 0x1CBE011CB60>

### Image Kind
table

### Caption
Table 23: Full 2K-prompt Lexica comparison over three independent matched seed lists (mean ± standard deviation).

### Arxiv Url
https://arxiv.org/abs/2610.36146

### Openreview Url
https://openreview.net/forum?id=DikML74WUt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.36146

###  Split
train

---

## Paper 939
### Arxiv Id
2610.36864

### Title
Intrinsic Information Theoretic Analysis of ReLU Nets

### Authors
['Johan Mylius-Kroken', 'Elisabeth Wetzer', 'Ali Ramezani-Kebrya', 'Robert Jenssen', 'Kristoffer Wickstrøm']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Information-bottleneck style analyses of neural networks need estimates of the mutual information I(Y; T) between labels and hidden representations, but in high dimensions the usual estimators (binning, kernel density, k-nearest neighbours, variational bounds) depend on hyperparameters whose bias often dominates the signal. ReLU networks partition the input space into convex linear regions, each identified by a binary activation pattern, so every input carries a discrete region label. The paper asks whether this built-in discretisation can give an information estimate without any external bin width, bandwidth or cluster count.

### Method
The paper decomposes I(Y; T) = I(Y; Pi) + I(Y; T | Pi) - I(Y; Pi | T), where Pi is the activation-pattern (region) label of a layer. The routing information I(Y; Pi) is estimated by a plug-in estimator: pass each held-out sample through the trained network, take the concatenated binary activation pattern of layers 1..l as its region id, build the count table of (label, region) pairs over data-supported regions, and compute the empirical discrete MI in bits (Eq. 4). Occupancy rho = |regions| / N is reported to flag saturation (rho near 1 means nearly every sample has its own region and the estimate approaches H(Y)).

Calibration (Study 1): fully-connected ReLU MLPs trained 150 epochs with SGD (lr 1e-3, momentum 0.9, batch 32, cross-entropy, He init, no regularisation), 5 seeds each, on Composite (synthetic 7-class 2D mixture, 2,000 held-out points), WBC (UCI breast cancer, 114 held-out points; depths 3/5, widths 5/9/25) and MNIST FC (PCA-10 rescaled to [-1,1], 10,000 test images; [3,3,3], [5,5,5], [7,7,7]); 75 networks in total. At the last hidden layer and last epoch, the routing estimate is compared with three baselines on the same held-out representations: uniform binning (K = 8 bins per unit on [-c, c], Miller-Madow corrected), k-means with K = |Y| clusters (Miller-Madow corrected), and the mixed continuous-discrete KSG estimator (k = 3, clipped at 0).

### Claim
Across 75 trained ReLU MLPs (Composite, WBC, MNIST PCA-10; last hidden layer, held-out data), the hyperparameter-free routing estimate I^(Y; Omega_D) correlates with Miller-Madow binning (K = 8) at Pearson r = 0.911 and with k-means (K = |Y|) at r = 0.922 (KSG k = 3: r = 0.892), and never exceeds H(Y).

### Claim Source
Figure 2, page 7; per-dataset-group correlations in Table 6 (Appendix G.4), page 30

### Metric
Pearson r between the routing estimate and each baseline estimate, one point per network (higher = better agreement); no error bars or confidence intervals on r are reported

### Comparison
Plug-in routing estimator vs. binning (K = 8, Miller-Madow), k-means (K = |Y|, Miller-Madow) and KSG (k = 3), all applied to the same networks and held-out points

### Falsification Criterion
On retrained networks under the same protocol, the pooled Pearson r between the routing estimate and binning (K = 8, MM) or k-means (K = |Y|, MM) falls clearly below ~0.9 (e.g. below 0.8), or the routing estimate exceeds H(Y) for some network.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x652 at 0x1CBE011CC80>

### Image Kind
figure

### Caption
Figure 2: Pointwise calibration of I^(Y; Omega_D) against three MI baselines: binning and k-means with the Miller-Madow correction, and the k-nearest-neighbour estimator KSG (last epoch, last hidden layer, held-out points). There is one marker per network (architecture and seed) on Composite (blue), WBC (orange), and MNIST FC (green). Pearson r pooled across all three datasets: r = 0.911 (binning, K = 8), r = 0.922 (k-means, K = |Y|), r = 0.892 (KSG, k = 3). WBC networks with KSG near zero: App. G.5.

### Arxiv Url
https://arxiv.org/abs/2610.36864

### Openreview Url
https://openreview.net/forum?id=4dnKZPefBt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.36864

###  Split
train

---

## Paper 940
### Arxiv Id
2610.37906

### Title
Beyond Low-Pass Dynamics: Frequency-Selective Spiking Reservoirs with Resonant Neurons

### Authors
['Aurora Micheli', 'Claudio Gallicchio', 'Nergis Tomen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Liquid state machines (spiking reservoir computers) pair a fixed, randomly connected spiking recurrent network with a trained linear readout, which avoids backpropagation through time and allows event-driven, low-energy inference. Almost all of them use leaky integrate-and-fire (LIF) neurons, which act as low-pass filters: they encode how much input arrives but not at which temporal frequencies. Harmonic resonate-and-fire (HRF) neurons follow damped-oscillator dynamics and respond preferentially to inputs near their resonance frequency. The paper asks whether a reservoir made of HRF neurons with heterogeneous resonance frequencies produces better representations and higher classification accuracy than an otherwise identical LIF reservoir.

### Method
HRF-Res has two populations of N neurons, simulated with Euler steps of size Δt: a LIF encoder that receives the input through a fixed matrix U (plus bias b) and HRF feedback through W (rescaled to spectral radius ρ), and an HRF reservoir driven by LIF spikes through V. Each HRF neuron has a velocity x and position y with x_{t+1} = x_t + Δt(V s^LIF_t − γ⊙y_t − ε⊙x_t), y_{t+1} = y_t + Δt x_t, and spikes when y exceeds a refractory threshold (y is not reset). Per-neuron stiffness γ_i and damping ε_i are drawn uniformly around searched centres, giving heterogeneous resonance frequencies √γ_i. All weights are fixed; only a scikit-learn logistic-regression readout (L-BFGS, ℓ2 strength C) on the final HRF position state y_T is trained.

The baseline LIF-Res is identical except that the HRF population is replaced by LIF neurons with soft reset and per-neuron membrane time constants and thresholds drawn from log-uniform distributions. Each model gets its own random hyperparameter search under the same protocol (one seed per configuration, stratified 10% validation split of the training set; LIF-Res uses 100 trials, 80 for SHD, and the paper does not state the HRF-Res trial count), and the best configuration is re-run on the standard train/test split with 5 seeds that set all fixed weights (the same seeds for both models). On sMNIST (pixel-by-pixel, T = 784) both use N = 800; selected configurations are listed in Appendix Tables 5 and 6.

### Claim
With matched architecture, reservoir size (N = 800) and final-state logistic-regression readout, an HRF reservoir reaches 93.64 ± 0.25% test accuracy on sequential MNIST versus 67.00 ± 1.04% for an independently tuned LIF reservoir; on SHD (N = 3,000) the gap is 83.48 ± 0.44% vs. 72.95 ± 0.53%.

### Claim Source
Table 1, page 8

### Metric
Test classification accuracy (%), higher is better; ± is std over 5 seeds controlling the fixed reservoir weights (readout refitted per seed). Energy (J, model-based SOP estimate) is also reported.

### Comparison
HRF-Res vs. LIF-Res (HRF reservoir neurons replaced by heterogeneous LIF neurons, all else identical, hyperparameters re-tuned per dataset with the same search protocol)

### Falsification Criterion
Re-running sMNIST with N = 800 and the final-state readout, an independently and comparably tuned LIF-Res comes within a few points of HRF-Res (e.g. a gap under 10 points), or HRF-Res fails to reach about 90% accuracy with the reported configuration.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x491 at 0x1CBE011CCE0>

### Image Kind
table

### Caption
Table 1: HRF-Res vs. LIF-Res. Both architectures are otherwise identical; hyperparameters for LIF-Res are independently re-tuned per dataset. Results are mean ± std over 5 seeds with final reservoir state readout. HRF-Res outperforms or matches LIF-Res on all four datasets, with accuracy gains up to +26.6% and lower energy consumption on most datasets. See Appendix A.5 for LIF-Res architecture details and Appendix A.4 for the evaluation protocol.

### Arxiv Url
https://arxiv.org/abs/2610.37906

### Openreview Url
https://openreview.net/forum?id=w4gGQ1ybW6

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2610.37906

###  Split
train

---
