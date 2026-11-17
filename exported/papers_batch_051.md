# NeurIPS 2026 Papers — Batch 51

## Paper 501
### Arxiv Id
2605.19781

### Title
From SGD to Muon: Adaptive Optimization via Schatten-p Norms

### Authors
['Thomas Massena', 'Corentin Friedrich', 'Mathieu Serrurier']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Muon updates each weight matrix with the orthogonalized (polar factor) momentum, which treats all singular values equally. SGD with momentum keeps the raw spectrum. Both are linear-minimization-oracle (LMO) steps under a Schatten-p norm ball: Muon is p = infinity and SGDM is p = 2. Current optimizers fix this geometry by design, although the best geometry may differ across layers and over training. The paper asks whether the geometry can be chosen per layer, cheaply and automatically, from first-order statistics.

### Method
SMuon replaces Muon's update U V^T with the Schatten-(p+1) LMO update U Σ^{1/p} V^T of the momentum matrix M = U Σ V^T, so p = 1 gives SGDM and p → ∞ gives Muon. For each matrix layer, p* is chosen in closed form from a single-step random-feature-regression model: p* = argmax_p (Σ_i C_ii σ_i^{1/p})^2 / Σ_i σ_i^{2/p} B_ii, where σ_i are the momentum singular values, C_ii = (U^T G V)_ii (G is the raw gradient) and B_ii = ||A^T V e_i||^2 (A is the layer's input activations). p* is searched over [1.02, 50]. It is recomputed at a fixed interval, using an EMA over C, σ and B. The fractional update is computed from a Newton-Schulz polar factor P plus a truncated binomial Taylor series, which avoids an SVD. SMuon (Adam) adds a p-dependent elementwise second-moment preconditioner, D^{-1/(2(p+1))}, on both sides of the LMO, which recovers Adam at p = 1 and Muon as p → ∞.

For the claim (Appendix D.2), an MLP-Mixer (timm mixer_s16_224) is trained on ImageNette at batch sizes 128 and 512, with step budgets of about 1460 and 1440 optimizer updates. For each optimizer and batch size, the learning rate is chosen from six candidates. The selected configuration is then run with four matched seeds (same initialization and data order), and final validation accuracy is reported. In the vision setup, non-matrix parameters use an auxiliary AdamW, Muon/SMuon momentum is 0.95 and weight decay is 0.05.

### Claim
On MLP-Mixer-S/16 trained on ImageNette, plain SMuon (adaptive layer-wise Schatten-p) reaches higher final validation accuracy than Muon at both batch sizes: 78.14 ± 0.53 vs. 77.12 ± 0.24 at batch 128, and 78.60 ± 0.48 vs. 77.53 ± 0.23 at batch 512, a gain of about 1.0 points each.

### Claim Source
Table 4 (Appendix D.2), page 22

### Metric
Final ImageNette validation accuracy (%), higher is better; ± is the standard deviation over four matched seeds

### Comparison
SMuon (and SMuon (Adam)) vs. Muon, each with its own learning rate chosen from six candidates, under the same model, data, step budget and seeds

### Falsification Criterion
With matched seeds and per-optimizer learning-rate tuning, SMuon's mean final validation accuracy is not above Muon's by more than about one seed std (~0.5 points) at batch size 128 or at batch size 512.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x205 at 0x1CBD1F23170>

### Image Kind
table

### Caption
Table 4: Final ImageNette validation accuracy (%) across batch sizes. Values are mean ± standard deviation over four matched seeds.

### Arxiv Url
https://arxiv.org/abs/2605.19781

### Openreview Url
https://openreview.net/forum?id=uQkr5twCZH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19781

###  Split
train

---

## Paper 502
### Arxiv Id
2605.19786

### Title
Fast 4D Mesh Generation by Spatio-Temporal Attention Chains

### Authors
['Dvir Samuel', 'Yuval Atzmon', 'Gal Chechik', 'Yoni Kasten']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Generating an animated, topology-consistent 4D mesh from a monocular video is useful for dynamic 3D understanding, simulation and graphics, but current video-to-4D pipelines are slow (minutes per 16-frame clip), need extra learned networks, and drift on longer clips. Faster training-free methods that reuse what a pretrained generator already computes would make 4D generation much cheaper to run and scale.

### Method
The method builds on the frozen ActionMesh backbone (TripoSG image-to-3D for an anchor mesh and latent, plus a flow-matching temporal denoiser over 16-frame windows). Instead of ActionMesh's learned Stage II network that predicts per-frame deformations, the authors read the backbone's attention maps and chain them: anchor vertex -> anchor latent tokens (VAE decoder cross-attention) -> frame-f tokens (temporal self-attention) -> frame-f surface points (decoder attention). Scores from the chain give landmark trajectories on ~1000 farthest-point-sampled anchor points, which are confidence-weighted, Gaussian-smoothed, and propagated to the full mesh with geodesic rigid skinning, so the anchor topology is preserved.

The pipeline uses only 4 Stage I denoising steps (ActionMesh uses ~30) and no trained Stage II. Evaluation is on ActionBench (16-frame clips with ground-truth 4D meshes): end-to-end time, per-frame Chamfer distance CD-3D, full 4D Chamfer CD-4D, motion Chamfer CD-M and normal consistency, all after ICP alignment to ground truth, on an H100. Baseline numbers for the other methods are taken from the ActionMesh paper.

### Claim
On ActionBench (16-frame clips, ICP-aligned, H100), the method generates a 4D mesh in 9 s versus 120 s for ActionMesh (~13x faster; Table 3 breakdown ~9 s vs ~110 s) while matching or beating it on CD-3D (0.048 vs 0.053) and CD-4D (0.077 vs 0.081); it is slightly worse on CD-M (0.163 vs 0.148).

### Claim Source
Table 1 (left), page 8; time breakdown in Table 3, page 20

### Metric
End-to-end seconds per 16-frame clip (lower is better); Chamfer distances CD-3D, CD-4D, CD-M (lower is better). No +/- reported.

### Comparison
Ours (frozen ActionMesh backbone, attention-chain correspondence, 4 denoising steps, no Stage II) vs. ActionMesh (30 steps + learned Stage II) on ActionBench.

### Falsification Criterion
Re-running both on ActionBench on the same GPU gives a speedup well below ~10x, or the attention-chain method has clearly worse CD-3D/CD-4D than ActionMesh (differences beyond the ~0.005 reported margins, e.g. CD-4D above ~0.09).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x408 at 0x1CBD1F23260>

### Image Kind
table

### Caption
Table 1: Left: ActionBench results. Our training-free approach is the fastest and achieves SoTA CD-3D, CD-4D, and Normal Consistency. Right: Consistent4D rendering results. With camera pose estimation (Ours + CPE), our method achieves the best LPIPS, CLIP, and DreamSim among 4D mesh generation methods.

### Arxiv Url
https://arxiv.org/abs/2605.19786

### Openreview Url
https://openreview.net/forum?id=bwPja6GtAE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19786

###  Split
train

---

## Paper 503
### Arxiv Id
2605.19889

### Title
GLUT: 3D Gaussian Lookup Table for Continuous Color Transformation

### Authors
['Danna Xue', 'David Serrano-Lozano', 'Shaolin Su', 'Javier Vazquez-Corral']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
3D lookup tables (LUTs) map input RGB colors to output colors and are used everywhere in camera pipelines and film color grading. A grid LUT stores an output color at every vertex of a regular RGB grid (e.g. 33^3 or 64^3) and interpolates between them, so accuracy is tied to grid resolution and memory. Neural implicit LUTs such as NILUT replace the grid with a small MLP, which is compact and continuous but tends to smooth out sharp color transitions and cannot be edited locally. This paper proposes representing a LUT with a small set of explicit 3D Gaussians in RGB space, each carrying a local affine color transform.

### Method
A GLUT with N Gaussians has, per Gaussian, a mean in RGB space, a Cholesky-parameterized covariance (6 params), an opacity, and a local affine transform (3x3 matrix M_i plus bias b_i), plus one global affine transform (G, g); total 22N + 12 parameters (716 for N = 32). For input color x, each Gaussian's density times opacity is normalized across Gaussians to give weights w_i(x); the output is sum_i w_i(x)(M_i x + b_i) + (G x + g), clamped to [0,1]. Means are initialized on a regular grid, covariances isotropic with sigma = 0.15, opacities 1, transforms identity. The loss is L1 reconstruction + 10 x a chroma-weighted CIELab hue cosine loss + 0.001 x a binary-entropy sparsity term on opacities. Training uses Adam, lr 1e-3 with cosine annealing, 20 epochs, batch 1024, and curriculum hard-sample mining (fraction of highest-L1-error samples raised from 10% to 40% between epochs 5 and 20).

Data: each .cube LUT is densely evaluated; a uniform 128^3 subset of the 8-bit RGB cube is used for training and the remaining colors for evaluation, arranged as Hald images. Table 1 uses the 75 LUTs with 64^3 resolution (one GLUT / NILUT fit per LUT, metrics presumably averaged over LUTs). The baseline NILUT (two hidden layers of 64 or 128 units) uses the official configuration with extended training (10K iterations). Evaluation is PSNR, Delta E2000 and Delta E76 on held-out Hald colors, plus applying the fitted LUT to 100 MIT-Adobe FiveK images (#4501-#4600) and comparing to the image produced by the original .cube LUT.

### Claim
On the 75-LUT (64^3) Hald set, single-LUT GLUT-32 (716 parameters) reaches 45.47 dB PSNR and Delta E00 0.41 on held-out colors, versus 38.84 dB and 0.86 for NILUT (128x2, 33,923 parameters); on 100 MIT5K images it gets 45.92 dB vs. 40.84 dB.

### Claim Source
Table 1, page 7

### Metric
PSNR (dB, higher better) and CIE Delta E2000 / Delta E76 (lower better) on held-out Hald-image colors; PSNR, SSIM, LPIPS, Delta E on natural images. No ± reported (no seeds or per-LUT spread).

### Comparison
GLUT-16/32/64 vs. NILUT (64x2) and NILUT (128x2), all fit by the authors per LUT on the same 75 LUTs and same train/test color split

### Falsification Criterion
Retraining both methods on the same 64^3 LUTs and split, GLUT-32's mean Hald PSNR advantage over NILUT (128x2) falls below ~2 dB or reverses, or its mean Delta E00 is not lower than NILUT (128x2)'s.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x230 at 0x1CBD1F23350>

### Image Kind
table

### Caption
Table 1: Quantitative comparison of single-LUT modeling on Hald images and natural images.

### Arxiv Url
https://arxiv.org/abs/2605.19889

### Openreview Url
https://openreview.net/forum?id=H76r1dCvUV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19889

###  Split
train

---

## Paper 504
### Arxiv Id
2605.19952

### Title
Rethinking How to Remember: Beyond Atomic Facts in Lifelong LLM Agent Memory

### Authors
['Jingwei Sun', 'Jianing Zhu', 'Jiangchao Yao', 'Tongliang Liu', 'Bo Han']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM agents in long multi-session conversations cannot fit the whole history in context, so they rely on a memory module that stores, retrieves and injects past information. Most current systems (Mem0, A-Mem, MemoryOS, LightMem, SimpleMem) use a hand-written prompt to compress dialogue into atomic facts, then retrieve and reason only over those facts. The authors argue that this drops details from the original dialogue, gives shallow reasoning when an answer needs several scattered facts, and is brittle because one fixed extraction prompt does not suit every dialogue style. LoCoMo is a standard benchmark for this setting: very long two-person conversations followed by single-hop, multi-hop, temporal and open-domain questions.

### Method
TriMem keeps three granularities of memory. The dialogue is split into overlapping windows (size 40, stride 38). An LLM extracts structured facts from each window (lossless restatement, absolute time, persons, location, keywords, entities), and each fact also stores an identifier pointing back to its raw source dialogue. Facts are grouped by person and merged into per-person profiles (identity, personality, career, interests, and so on). At question time the agent first writes a search query (required information and keywords). It retrieves the top 25 facts by Qwen3-embedding-0.6B similarity, then follows their identifiers to pull in the raw dialogue segments and the relevant profiles, and answers from this combined context (about 1.2-1.4k tokens).

The extraction and profile prompts are refined with TextGrad for 4 rounds on LoCoMo dialogues 0 and 1, using Qwen3-8B as the agent and Claude Opus 4.6 for the failure analysis. The resulting prompts are then fixed and reused for all other dialogues, backbones and benchmarks. Baselines (Naive RAG, Mem0, MemoryOS, A-Mem, LightMem, SimpleMem, xMemory, and the full-context LoCoMo setting) are run with their original hyperparameters on the same backbone. Answers are scored with token-level F1 and BLEU against the LoCoMo reference answers, per question category and averaged.

### Claim
On LoCoMo with Qwen3-8B as the backbone, TriMem reaches an average F1 of 49.65, compared with 43.51 for the best baseline (xMemory) and 36.25 for SimpleMem, and it has the best F1 in all four question categories.

### Claim Source
Table 2, page 7

### Metric
Token-level F1 against reference answers, averaged over MultiHop, Temporal, OpenDomain and SingleHop questions (higher is better); BLEU also reported. Single run, no error bars.

### Comparison
TriMem vs. full-context LoCoMo, Naive RAG, Mem0, MemoryOS, A-Mem, LightMem, SimpleMem and xMemory, all using Qwen3-8B as the agent/reader model

### Falsification Criterion
Using Qwen3-8B on LoCoMo, ideally excluding dialogues 0 and 1, TriMem's average F1 is not clearly above xMemory's (e.g. a margin under about 2 F1, or within the spread seen across repeated runs), or SimpleMem/xMemory rerun under the same pipeline match TriMem.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x536 at 0x1CBD1F23530>

### Image Kind
table

### Caption
Table 2: Performance on the LoCoMo benchmark with Efficient Models. TriMem still achieves superior performance-efficiency balance with representative efficient models.

### Arxiv Url
https://arxiv.org/abs/2605.19952

### Openreview Url
https://openreview.net/forum?id=h9Je8c91Qi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19952

###  Split
train

---

## Paper 505
### Arxiv Id
2605.19969

### Title
Your Neighbors Know: Leveraging Local Neighborhoods for Backdoor Detection in Decentralized Learning

### Authors
['Sayan Biswas', 'Antoine Boutet', 'Davide Frey', 'Romaric Gaudel', 'Rachid Guerraoui', 'Maxime Jacovella', 'Anne-marie Kermarrec', 'Dimitri Lerévérend', 'Francois Taiani', 'Martijn De Vos']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In decentralized learning (DL), nodes train a model together without a central server by repeatedly training locally and averaging models with their graph neighbors. A malicious node can inject a backdoor (the model predicts an attacker-chosen label whenever a small trigger patch is present) that then spreads through the network via ordinary model averaging. Backdoor defenses from federated learning rely on a server that sees all updates, which DL lacks, and local per-node detection is confused by non-IID data: an honest neighbor whose data is dominated by one class looks like it is pushing a backdoor toward that class.

### Method
ARGUS runs on top of D-PSGD. Each honest node, for each received neighbor model, reverse-engineers a candidate trigger per target label using input gradients on a tiny local validation set (one sample per class), refines it with 5 projected gradient steps, and flags the update if the trigger's attack success on that validation set exceeds γ = 0.5 (local detection, adapted from DeTrigger). A flagged update is then sent to collaborative verification: the node asks the sender's other neighbors for their own recovered triggers and rejects the update only if at least κ = 1 of them returns a trigger whose SSIM (on top-k energy maps) with its own is at least ξ = 0.42, a threshold calibrated offline from a Gaussian random-field null model. A per-neighbor trust state machine (k1 = 2, k2 = 1, k3 = 3) ejects persistent offenders; accepted models are averaged with re-scaled weights.

The ablation LOCAL DEF. is the same system but rejects every update flagged by local detection, without collaborative verification (equivalently ξ = 0). Setup: CIFAR-10, ResNet-8, 16 nodes on a 3-regular graph, m = 2 attacker nodes that poison 30% of their data with a 3x3 bottom-right trigger (target label 7), ignore incoming updates, shield each other and frame honest nodes with random triggers during verification; 160 rounds of 5 local SGD batches of 64 (lr 0.01); Dirichlet label skew α ∈ {∞, 0.5, 0.25}. Metrics are averaged over honest nodes: clean test accuracy (CA), attack success rate (ASR) and the fraction of all peer updates rejected.

### Claim
On CIFAR-10 with 16 nodes and 2 attackers under non-IID data, adding collaborative verification to local trigger detection cuts the update rejection rate from about 82% to about 14% (α = 0.25) and from about 74% to about 12% (α = 0.5), and raises clean accuracy from about 35% to 45.6% (α = 0.25) and from about 44.5% to 53.3% (α = 0.5), while ASR stays below 7%.

### Claim Source
Figure 5, page 10 (ARGUS numbers also in Table 1, page 9)

### Metric
Rejection rate of all peer updates (lower is better), clean test accuracy CA (higher is better) and ASR (lower is better), averaged over honest nodes; error bars are std over 3 seeds. Values other than ASR labels and Table 1 numbers are read off the bar plot and approximate.

### Comparison
ARGUS (local detection + collaborative verification) vs. LOCAL DEF. (local detection only, reject every flagged update), with NO DEFENSE and ORACLE (rejects exactly the attackers' updates) as reference points, same data, topology, attack and seeds

### Falsification Criterion
At α = 0.25 or α = 0.5, ARGUS's clean accuracy is not clearly higher than LOCAL DEF.'s (gap under ~4 points or within seed std), or its rejection rate is not far below LOCAL DEF.'s (e.g. ARGUS above 30% or LOCAL DEF. below 50%), or ARGUS's ASR exceeds ~15%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x405 at 0x1CBD1F23590>

### Image Kind
figure

### Caption
Figure 5: Local detection alone is unsatisfactory. The CA (left, ↑ is better), rejection rate (middle, ↓ is better) and ASR (right, ↓ is better) for CIFAR-10 with m = 2 attackers out of n = 16 nodes, and for varying heterogeneity levels. We consider different baseline settings and report std over 3 seeds.

### Arxiv Url
https://arxiv.org/abs/2605.19969

### Openreview Url
https://openreview.net/forum?id=JN1THG4T7h

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.19969

###  Split
train

---

## Paper 506
### Arxiv Id
2605.20069

### Title
Smooth Partial Lotteries for Stable Randomized Selection

### Authors
['Alexander Goldberg', 'Giulia Fanti', 'Nihar Shah']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Funding agencies and conferences increasingly use partial lotteries: candidates above a high score threshold are accepted, those below a low threshold are rejected, and those in between get equal random chances. Such threshold designs are unstable, because a one-point change in a single review can move a candidate across a tier boundary and change their selection probability by a large amount. The paper asks for 'smooth' lotteries, where the L1 change in marginal selection probabilities is at most L times the L1 change in review scores, and studies how much utility (regret relative to deterministic top-k) such smoothness costs.

### Method
The Clipped Linear Lottery maps each candidate's utility u_i (the mean normalized review score) to a selection probability p_i = clip_[0,1](w * u_i + b), with slope w = L / (2 D_u) (D_u = 1/r for the mean of r reviews) and intercept b chosen so the probabilities sum to the budget k; equivalently, p is the Euclidean projection of w*u onto the capped simplex. The paper proves this is L-smooth and has worst-case regret within a factor (1 - k/n) of optimal for L-smooth rules. The comparison is top-k softmax (Gumbel-top-k, sampling k without replacement) with temperature tau = 2 D_u / (e L), which the paper proves is also L-smooth, so both rules have the same guaranteed smoothness.

Regret is OPT(X) - p(X)^T u(X), normalized by k (Regret / k). For the Clipped Linear Lottery it is computed exactly; for softmax it is estimated with 10,000 Monte Carlo samples. Datasets: synthetic Beta reviews (n = 200, r = 5, each review i.i.d. Beta(2, 2) on [0, 1], discretized to 10 levels), ICLR 2025 accepted papers (n = 3,710, scores 1-10), NeurIPS 2024 accepted papers (n = 4,034, scores 1-10) and Swiss NSF grant data (n = 353, scores 1-6). Scores are normalized to [0, 1]. Acceptance rate k/n = 10%, swept over a grid of L in roughly [0.1, 1.0].

### Claim
At acceptance rate 10% and matched smoothness L, the Clipped Linear Lottery has lower regret/k than top-k softmax at every L on all four datasets; e.g. at L = 1.0 about 0.05 vs. 0.12 on Beta and Swiss NSF, 0.07 vs. 0.12 on ICLR, and 0.07 vs. 0.105 on NeurIPS.

### Claim Source
Figure 4, page 16

### Metric
Regret / k (utility loss relative to deterministic top-k, divided by budget k), lower is better; no error bars (Clipped Linear Lottery exact, softmax from 10,000 Monte Carlo samples); values below read off the plot and approximate

### Comparison
Clipped Linear Lottery vs. top-k softmax (temperature set to give the same smoothness guarantee L) on the same review data and budget

### Falsification Criterion
With both rules calibrated to the same L (w = L/(2 D_u), tau = 2 D_u/(e L)), softmax achieves regret/k equal to or below the Clipped Linear Lottery at some L in [0.1, 1] on any of the datasets, or the gap at L = 1.0 on the Beta(2,2) synthetic data is much smaller than ~0.07.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1319x536 at 0x1CBD1F23680>

### Image Kind
figure

### Caption
Figure 4: Regret vs. smoothness L at acceptance rate 10%. Down and to the left indicates a better tradeoff. The Clipped Linear Lottery achieves lower regret than softmax at every smoothness level across all datasets.

### Arxiv Url
https://arxiv.org/abs/2605.20069

### Openreview Url
https://openreview.net/forum?id=zciTC98AYH

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.20069

###  Split
train

---

## Paper 507
### Arxiv Id
2605.20164

### Title
Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR

### Authors
['Utkarsh Tyagi', 'Xingang Guo', 'MohammadHossein Rezaei', 'Daniel George', 'Anas Mahmoud', 'Jackson Lee', 'Bing Liu', 'Yunzhong He']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Rubric-based rewards extend RL with verifiable rewards to open-ended tasks: an LLM judge checks each prompt-specific criterion, and the verdicts are combined into one scalar reward for GRPO, usually as a static weighted sum using human-assigned weights. Under GRPO's group-relative advantage, a criterion that every rollout passes, or that no rollout passes, adds the same constant to every reward and contributes no learning signal. The authors argue that static weights mix up how important a criterion is for the final answer with how useful it is as a training signal right now, so much of the reward weight goes to criteria the current policy cannot learn from.

### Method
POW3R changes only how per-criterion binary judge verdicts s_j are combined before GRPO standardization. The category-balanced baseline R_cat (Eq. 3) normalizes the human weights w_j within each rubric category and averages over the populated categories. POW3R keeps a per-prompt, per-criterion factor alpha_j (initialized to 1). After each epoch it computes the criterion's pass-rate variance v_j over the G=16 rollouts and sets g_j = sqrt(v_j + eps). It divides g_j by the weight-averaged g of the criterion's category, blends the result toward 1 with lambda=0.5, clips it to [0.67, 1.5], and EMA-updates alpha_j with beta_ema=0.2. The reward R_dyn (Eq. 8) is R_cat with w_j replaced by w_j*alpha_j and renormalized within each category, so category mass stays uniform.

On HealthBench English, signed criteria are converted to positive 'avoids X' criteria for training only. Policies (Qwen3-4B-Instruct-2507, Qwen3-8B, Gemma 3 4B-IT) are trained with GRPO (G=16, T=1.0, lr 3e-7, KL beta 0.1, up to 664 steps, one 8xH100 node), using GPT-5.4-nano (medium reasoning, with explanation) as the training judge. Five settings share everything except the reward: base, binary, static scalar sum, category-balanced R_cat, and POW3R R_dyn. Evaluation runs the official HealthBench scorer on the 500-task hard subset, with GPT-5.4-mini as the held-out grader.

### Claim
On the HealthBench English hard test split, GRPO with the POW3R reward gives a higher overall HealthBench score than the category-balanced and static-scalar rubric rewards for all three base policies: Qwen3-4B 32.7 vs 30.5 vs 29.6, Qwen3-8B 31.5 vs 30.7 vs 29.9, and Gemma3-4B 28.1 vs 27.1 vs 25.4.

### Claim Source
Table 3, page 8

### Metric
HealthBench overall score (%) from the official scoring script on the 500-task hard subset, higher is better. The text says each trained setting averages three completed runs, but no std, CI or ± is reported.

### Comparison
POW3R dynamic reward vs. category-balanced static reward (strongest matched baseline) and static weighted sum, under the same GRPO recipe, rubrics and judges; base model and binary reward also shown

### Falsification Criterion
Under the same recipe, POW3R's HealthBench overall score is not above the category-balanced reward for a given base policy (especially Qwen3-4B, where the reported gap is 2.2 pp), or the gap falls within the run-to-run spread across seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=636x663 at 0x1CBD1F23830>

### Image Kind
table

### Caption
Table 3. HealthBench English test split. Entries are percentages except ∆, which is already in pp. Best cells within each base-policy block are shaded.

### Arxiv Url
https://arxiv.org/abs/2605.20164

### Openreview Url
https://openreview.net/forum?id=2itEcLBhzr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.20164

###  Split
train

---

## Paper 508
### Arxiv Id
2605.20223

### Title
Why Latent Actions Fail, and How to Prevent It

### Authors
['Jung Min Lee', 'Taehyun Cho', 'Li Zhao', 'Jungwoo Lee']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Latent action models (LAMs) learn pseudo-actions from unlabeled video by compressing frame-to-frame change with an inverse dynamics model (IDM) and a forward dynamics model (FDM) trained to reconstruct the next frame. In in-the-wild video, frames also change because of exogenous factors (background, camera, other agents), and latent actions can end up encoding those instead of the agent's action. Several fixes exist (a little action or optical-flow supervision, multi-view or cross-condition reconstruction, pretrained vision encoders), but why they work had not been analysed in one framework. This paper models the data as an Exogenous Block MDP, proves that the reconstruction objective leaks the future exogenous state into the latent action, and shows that exogenous-swap reconstruction and robust-target prediction push latent actions to be consistent across exogenous states.

### Method
Linear LAM simulation (Section 4, Appendix C, Table 1): the endogenous state evolves as s_{t+1} = s_t + a_t with a_t ~ N(0, I), d_s = d_a = 8. There are n_xi exogenous states; at each step the exogenous state switches with probability p_switch to one of the other n_xi - 1 states, chosen uniformly. Observations are o = H_xi s with H_xi = H_0 + alpha R_xi (d_o = 128), where H_0 is a fixed random matrix and R_xi is one of n_xi random matrices. The LAM is linear: z = C o + D o' (d_z = 8 or 16), o_hat' = A o + B z, trained with the reconstruction loss L_LAM = E||o' - o_hat'||^2 (8k training trajectories, batch 128, 20k steps, lr 1e-3).

The X-exo variant adds lambda * L_X-exo, where L_X-exo = E||o' - FDM(o, z_tilde)||^2 with z_tilde = IDM(o_tilde, o_tilde'), i.e. the latent action is inferred from the same endogenous transition (s, s') rendered under a different exogenous state xi_tilde, and must reconstruct the original o'. Quality is measured by freezing the LAM, fitting a linear probe a_hat = M z + b by MSE, and reporting the probe's normalized MSE on validation data. Figure 5a plots Delta NMSE = NMSE(L_LAM + lambda L_X-exo) - NMSE(L_LAM) against p_switch for d_z in {8, 16} and lambda in {0.5, 1}, mean and std over 4 seeds.

### Claim
In the linear LAM simulation, adding exogenous-swap reconstruction lowers action-probe NMSE relative to the plain reconstruction LAM, and the gain grows with exogenous switching: with d_z = 8 the Delta NMSE is about -0.10 at p_switch = 0.15, -0.19 at 0.3 and -0.37 at 0.6 (about -0.08 and -0.17 at p_switch = 0.3 and 0.6 for d_z = 16), with std bands of only a few hundredths over 4 seeds.

### Claim Source
Figure 5a (left panel, X-exo), page 8

### Metric
Delta action-validation NMSE of a linear probe from latent action to ground-truth action, (L_LAM + lambda L_X-exo) minus L_LAM; more negative is better. Shaded bands are std over 4 random seeds. Values read off the plot and approximate.

### Comparison
Linear LAM trained with L_LAM + lambda L_X-exo vs. the same linear LAM trained with L_LAM only, same data, across p_switch in [0, 0.6], d_z in {8, 16}, lambda in {0.5, 1}

### Falsification Criterion
Re-running the simulation with matched seeds, Delta NMSE at p_switch >= 0.3 is not clearly negative (e.g. above -0.05 for d_z = 8, or inside the seed std), or it does not become more negative as p_switch increases from 0 to 0.6.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1250x444 at 0x1CBD1F23950>

### Image Kind
figure

### Caption
Figure 5: Effect of L_X-exo and L_xi-robust. (a) Delta action-validation NMSE relative to L_LAM (negative values indicate improvement) for three auxiliary training objectives: (left) X-exo, (mid) Action-pred, and (right) q-pred. (b) Normalized variance of latent action across exogenous states for different latent action dimensions d_z (lower is better), measuring how consistent the latent actions are. Shaded regions in (a) and error bars in (b) show the standard deviation across 4 random seeds.

### Arxiv Url
https://arxiv.org/abs/2605.20223

### Openreview Url
https://openreview.net/forum?id=LWmFD8ITV8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.20223

###  Split
train

---

## Paper 509
### Arxiv Id
2605.20479

### Title
Oracle Supervision Transfers for Hyperparameter Prediction in Model-Based Image Denoising

### Authors
['Jianmin Liao', 'Lixin Shen', 'Yuesheng Xu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Model-based denoisers such as TV/TGV variational solvers, NLM, CBM3D and diffusion-based DiffPIR only work well when their hyperparameters (e.g. the regularization weight) are tuned per image. Learned predictors can map a noisy image to near-oracle hyperparameters, but they are trained on oracle labels from a per-image grid search against the clean image, and this labelling has to be repeated for every denoiser/noise configuration. The paper asks whether oracle labels collected on some configurations can be reused for new ones, so that new configurations need few or no labels of their own.

### Method
HyperDn is one predictor conditioned on the configuration. A truncated ConvNeXtV2-base encoder (stem and stages 0-1, ImageNet-pretrained) embeds the degraded image, together with log H and log W. Embeddings of the data-term ID, the prior ID and a multi-hot noise-type code are concatenated with it, and a 2-layer MLP gives a feature h. A 'denoiser-calibrated slot readout' predicts a padded hyperparameter vector (up to 3 slots: λ, γ, δ, in log10 or linear encoding). It uses role and scale embeddings shared across denoisers plus a per-denoiser scale and offset. Training minimizes MSE to the oracle labels over the active slots only. Oracle labels come from a per-image hierarchical grid search that maximizes PSNR against the clean image.

For the mixed-noise test, a fresh HyperDn is trained on two single-noise STL10 96x96 source sets: Huber-TV with black-and-white impulse noise plus Huber-TV with Gaussian noise for the first target, and Huber-TGV with RGB impulse noise plus Huber-TGV with Gaussian noise for the second. It is trained for 80 epochs at batch size 256. It is then evaluated with no target labels on 1,000 STL10 test images corrupted by impulse noise followed by Gaussian noise (σ ~ U(5/255, 30/255)), with the mixture's noise code given. The baselines use the same two source sets. Afkham-mean averages the hyperparameters predicted by two per-configuration Afkham-style CNNs, each trained on one source set. Mean-opt averages the mean oracle hyperparameter vectors of the two source sets. The reported metric is the PSNR of the Huber-TV or Huber-TGV reconstruction that uses the predicted hyperparameters.

### Claim
Zero-shot on 1,000 STL10 96x96 test images with unseen bw-impulse + Gaussian noise (Huber-TV), HyperDn trained only on the two single-noise sources reaches 24.31 ± 0.07 dB PSNR (oracle 24.52), versus 18.95 for Mean-opt and 17.44 ± 0.92 for Afkham-mean. For rgb-impulse + Gaussian (Huber-TGV) it reaches 25.00 ± 0.06 dB (oracle 25.09), versus 19.68 ± 0.86 for Afkham-mean and 17.91 for Mean-opt.

### Claim Source
Table 2, page 8

### Metric
Mean test PSNR in dB (higher is better). ± is the population std over 5 training seeds of each seed's mean PSNR over the test images. Mean-opt and Oracle are deterministic (no ±).

### Comparison
HyperDn (one predictor pooled over both single-noise sources) vs. Afkham-mean (average of two per-source Afkham CNN predictions) and Mean-opt (average of the per-source mean oracle hyperparameters); all three use the same source labels and no mixture labels. The finite-candidate oracle is given for reference.

### Falsification Criterion
With a matched setup, HyperDn's mean PSNR on either mixed-noise target is not clearly above (by more than a few seed stds) the better of Afkham-mean and Mean-opt, or HyperDn's gap to the oracle is more than about 1 dB rather than the reported 0.21 / 0.09 dB.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x213 at 0x1CBD1F239B0>

### Image Kind
table

### Caption
Table 2: Zero-shot transfer to mixed-noise targets with known categorical composition codes but no observation metadata. PSNR (dB) ↑; Mean-opt and Oracle are deterministic.

### Arxiv Url
https://arxiv.org/abs/2605.20479

### Openreview Url
https://openreview.net/forum?id=vXGWG7Z20k

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.20479

###  Split
train

---

## Paper 510
### Arxiv Id
2605.20485

### Title
ZEBRA: Zero-shot Budgeted Resource Allocation for LLM Orchestration

### Authors
['May Hamri', 'Inbal Talgam-Cohen']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
LLM agents and multi-agent pipelines increasingly run under a fixed monetary budget, and the open question is how to spend that budget well rather than only staying under it. In a pipeline made of several phases (planning, decomposition, implementation, refinement), the orchestrator must decide up front how much of the total budget each phase may spend. The obvious zero-shot approach is to ask an LLM to split the budget directly, but LLMs are known to be weak at knapsack-style optimization. This paper asks whether eliciting per-phase utility curves from the LLM and solving the allocation with a classical optimizer does better.

### Method
The pipeline is a LangGraph graph allocate -> plan -> decompose -> implement -> refine. Plan, decompose and implement use gpt-4o-mini; refine (review->revise loop, up to 3 iterations, best candidate kept) and the controller use gpt-4o. Each phase runs under a hard per-phase USD cap. For ZEBRA, the gpt-4o controller estimates, for each phase, a quality ceiling a_i and two token operating points (tokens to reach ~50% and ~90% of potential quality); these give a saturating-exponential curve f_i(x) = a_i(1 - exp(-b_i x)) with b_i converted to inverse-USD via per-phase pricing. The mult_offset variant maximizes prod_i (1 - a_i exp(-b_i x_i)) subject to sum x_i <= B, solved via the log transform and bisection on the Lagrange multiplier (water-filling). The LLM-direct baseline uses the same controller model and prompt scaffold but outputs the per-phase split directly.

Benchmark: 150 APPS interview-level tasks (50 easy / 50 medium / 50 hard by unconstrained mean score), screened for cost stability (CV of cost < 0.35 over 30 unconstrained runs). The per-task budget is B = alpha x mean unconstrained cost. Each (task, alpha, strategy) cell is run 15 times; the score is the fraction of APPS test cases passed. NB retention is the strategy's mean score divided by the no-budget mean score on the same tasks; significance is a two-sided paired Wilcoxon test on per-task mean scores, BH-adjusted over 18 tests.

### Claim
On 150 APPS interview tasks at a budget of alpha = 0.5 of the unconstrained cost, ZEBRA mult_offset allocation reaches mean score 0.5397 (94.4% of the no-budget score) versus 0.5038 (88.1%) for LLM-direct allocation at essentially the same realized cost ($0.0110 vs. $0.0109 per task); paired Wilcoxon on per-task means gives +0.0359, W/L/T 79/34/37, BH-adjusted p = 4.7e-6.

### Claim Source
Table 1, page 7 (paired tests in Table 5, page 18)

### Metric
Mean per-task score (fraction of APPS test cases passed, averaged over 15 runs per task, then over tasks; higher is better) and NB retention (ratio to the no-budget mean 0.5717). No ± reported; significance from a two-sided paired Wilcoxon signed-rank test over 150 per-task means, BH-adjusted.

### Comparison
zebra-mult_offset (and zebra-additive) vs. LLM-direct allocation, same pipeline, models, prompts and per-task budget; no_budget run as the ceiling.

### Falsification Criterion
Under the same protocol (150 tasks, alpha = 0.5, 15 runs per cell), ZEBRA mult_offset fails to beat LLM-direct on mean per-task score with paired Wilcoxon p < 0.01, or the mean gap shrinks well below the reported +0.036 (e.g. under +0.01), or ZEBRA's gain comes with clearly higher realized spend.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x638 at 0x1CBD1F23AA0>

### Image Kind
table

### Caption
Table 1: Main results on 150 APPS interview-level tasks (15 runs per cell). Mean and median are taken over per-task mean scores; success rate is the task-averaged fraction of runs with score > 0.5; NB retention is computed as a ratio of means, s/s_NB (the strategy's mean score on the task set divided by the no-budget mean score on the same set). The two ZEBRA variants differ in the allocation objective (sum vs. product). Significance markers on NB retention come from a paired Wilcoxon signed-rank test on per-task mean score against LLM-direct, with p-values BH-adjusted within the 18-test APPS main family (Appendix D.4, Table 5; * p_BH < 0.05, ** p_BH < 0.01, *** p_BH < 0.001). Bold marks the best ZEBRA variant per column within each alpha block. Both ZEBRA variants outperform LLM-direct at both budget levels on every aggregate metric.

### Arxiv Url
https://arxiv.org/abs/2605.20485

### Openreview Url
https://openreview.net/forum?id=qEZBENgI4V

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.20485

###  Split
train

---
