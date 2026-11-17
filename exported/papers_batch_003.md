# NeurIPS 2026 Papers — Batch 3

## Paper 21
### Arxiv Id
2505.24791

### Title
Accelerating Inference of Discrete Autoregressive Normalizing Flows by Selective Jacobi Decoding

### Authors
['Jiaru Zhang', 'Juanwu Lu', 'Xiaoyu Wu', 'Ziran Wang', 'Ruqi Zhang']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
standard

### Background
Autoregressive normalizing flows such as TarFlow reach state-of-the-art likelihoods and image quality by splitting an image into a sequence of patches and transforming each one conditioned on all previous ones with a causal transformer. Training is parallel, but sampling requires inverting every flow block, and the inverse is strictly sequential: each patch must wait for all earlier patches. For a 256x256 model with 1024 patches and 8 blocks, this makes generation slow. Jacobi decoding, which updates all positions in parallel from the previous iterate until a fixed point is reached, has been tried for language models and autoregressive image models with modest gains. This paper asks whether it works better for the deterministic, continuous inverse of a normalizing flow.

### Method
Inverting one autoregressive flow block is treated as solving a triangular system of L nonlinear equations. Jacobi decoding (Algorithm 1) starts from z^0 = 0 and, in each iteration, recomputes every patch z_{k,l} in parallel from the previous iterate's prefix z^{t-1}_{k,<l} and the block input z_{k+1}, stopping when the max-norm change between iterates is below tau = 0.5. It converges exactly in at most L iterations, and in practice in about 4-7 iterations for most blocks (Table A3). No retraining or architecture change is needed.

Selective Jacobi Decoding (SJD, 'Ours') keeps standard sequential decoding with a KV cache for the first inverted block (the one that starts from Gaussian noise, where dependencies are strongest) and uses Jacobi iteration for all remaining blocks. Baselines are standard sequential (KV-cached) inference and uniform Jacobi decoding (UJD, Jacobi on all blocks). Time is the average seconds per batch of 256 over 10 runs on two L40S GPUs. FID is computed against the real dataset using as many generated samples as the dataset has images. CLIP-IQA and BRISQUE are also reported. AFHQ uses the released TarFlow 256x256 checkpoint (patch size 8, L = 1024, 8 blocks).

### Claim
On AFHQ 256x256 with the released TarFlow checkpoint, selective Jacobi decoding generates a batch of 256 in 41.21 s vs. 186.28 s for sequential inference (4.5x faster) and 219.24 s for uniform Jacobi decoding, with FID 15.44 vs. 15.42 (sequential) and 15.44 (UJD).

### Claim Source
Table 1, page 8

### Metric
Wall-clock time per batch in seconds (lower is better; mean over 10 batches, two L40S GPUs) and FID (lower is better). For AFHQ no error bars are reported (single run); for CIFAR-10/100 the ± is the maximum deviation over three runs.

### Comparison
Selective Jacobi Decoding vs. standard sequential inference with KV cache and uniform Jacobi decoding (all blocks), same checkpoint, tau = 0.5, zero initialization

### Falsification Criterion
On the released AFHQ checkpoint, SJD gives less than about a 2x wall-clock speedup over a properly KV-cached sequential sampler at the same batch size and hardware, or its FID rises by more than about 0.5 over sequential sampling, or UJD turns out to be as fast as SJD.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1333x488 at 0x1CBC7D4F3E0>

### Image Kind
table

### Caption
Table 1: Comparison of sequential inference, uniform Jacobi decoding, and our approach. The subscript indicates the maximum deviation in three runs.

### Arxiv Url
https://arxiv.org/abs/2505.24791

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2505.24791

###  Split
train

---

## Paper 22
### Arxiv Id
2506.01197

### Title
Incorporating Hierarchical Semantics in Sparse Autoencoder Architectures

### Authors
['Mark Muchane', 'Sean M Richardson', 'Kiho Park', 'Victor Veitch']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Sparse autoencoders (SAEs) decompose language-model activations into a dictionary of sparse, ideally interpretable features. Larger dictionaries reconstruct activations better, but they tend to split one concept into many narrow features and to absorb features into one another, which hurts interpretability. Standard SAEs treat the dictionary as a flat set, even though human concepts are often hierarchical (dog -> corgi, greyhound). Building that hierarchy into the architecture might improve reconstruction without giving up interpretability, at little extra compute.

### Method
The Hierarchical SAE (H-SAE) is a top-level TopK SAE (encoder E, decoder D, LeakyReLU then TopK with k = 32, no bias, unit-normalized inputs) in which every top-level atom j has its own expert: a trainable down-projection to an s-dimensional subspace, a small low-level SAE with m_low sublatents that keeps only its top-1 sublatent, and a trainable up-projection back to the input space. An expert runs only when its top-level atom is among the active top k. The reconstruction is the sum of the top-level decoder output and the outputs of the active experts. The loss is ||x - x_hat||^2 + 0.1 ||x - Dz||^2 (top-level-only reconstruction), plus a 0.1-weighted bi-orthogonality penalty on the top-level encoder/decoder (||ED - diag(ED)||_F / (m_top^2 - m_top)) and a 0.001 L1 penalty on the pre-TopK top- and low-level latent values (the paper describes it as acting on latents outside the top k); the regularizers warm up from 0 over the first 1,000 steps. With 16 sublatents per expert the subspace dimension is 4; with 64 it is 8.

Training data is 1B residual-stream vectors from layer 20 of Gemma 2-2B, taken from the first 256 tokens of multilingual Wikipedia articles and normalized to unit norm. The baseline is a TopK SAE (Gao et al.) with the same k = 32, trained on the same data for the same 4 epochs, using a dead-latent auxiliary loss (coefficient 1/30). Both are trained with Adam, learning rate 5e-4, 1,000-step warmup, cosine decay, and batch size 32,512. Widths of 8k, 16k and 32k top-level latents are compared using 1 - explained variance (normalized L2 reconstruction error) and 1 - SAEBench CE loss score (downstream Gemma loss when the reconstruction is spliced in).

### Claim
On layer-20 Gemma 2-2B residual activations with k = 32, the H-SAE has lower 1 - explained variance than a standard TopK SAE of the same top-level width at 8k, 16k and 32k latents (e.g. 32k: about 0.29 with 16 sublatents and 0.26 with 64, vs. 0.33 for the SAE), and the 8k x 64 H-SAE (about 0.327) matches the 32k standard SAE (about 0.33).

### Claim Source
Figure 3, page 7

### Metric
1 - explained variance and 1 - SAEBench CE loss score (both lower is better); single runs, no error bars or seeds reported

### Comparison
H-SAE with 16 and 64 sublatents per expert vs. standard TopK SAE, at 8k/16k/32k top-level latents, same data, k and training schedule

### Falsification Criterion
With matched width, k, data and training, the H-SAE's 1 - explained variance (or 1 - CE loss score) is not lower than the TopK SAE's at most widths, or the gap at a given width is much smaller than reported (e.g. under 0.01 FVU), or the 8k x 64 H-SAE is clearly worse than the 32k TopK SAE.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1477x766 at 0x1CBC7D4F4D0>

### Image Kind
figure

### Caption
Figure 3: H-SAEs have better reconstruction performance as measured by explained variance and the downstream CE loss of a Gemma 2-2B using SAE-reconstructed activation vectors. (a) 1 - CE Loss score across model sizes with 16 and 64 sublatents per expert (SAEBench CE loss score; lower is better). (b) 1 - Explained Variance across model sizes with 16 and 64 sublatents per expert (lower is better).

### Arxiv Url
https://arxiv.org/abs/2506.01197

### Openreview Url
https://openreview.net/forum?id=bxzKrp5LXO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2506.01197

###  Split
train

---

## Paper 23
### Arxiv Id
2506.02546

### Title
To trust or not to trust: Attention-based Trust Management for LLM Multi-Agent Systems

### Authors
['Pengfei He', 'Zhenwei Dai', 'Xianfeng Tang', 'Yue XING', 'Hui Liu', 'Jingying Zeng', 'Qiankun Peng', 'Shrivats Agrawal', 'Samarth Varshney', 'Suhang Wang', 'Jiliang Tang', 'Qi He']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM multi-agent systems pass messages between agents, and each agent treats incoming messages as trusted context. Compromised agents, intercepted channels, or injected misinformation can therefore corrupt the whole system. Existing defenses usually target a single kind of harm, such as factual errors, and rely on prompting an LLM judge or on external verifiers. Both are slow, and prompted judges can be inconsistent. The paper asks whether the model's own attention patterns over an incoming message can be used to decide cheaply whether the message is trustworthy.

### Method
The authors define six trust dimensions (factual accuracy, logical consistency, relevance, bias, clarity, language quality) and build a Trust Violation dataset (>20k samples). In each sample, a message M, paired with a context C (benign agent profile plus a math, code, or QA task), violates exactly one dimension or none. Factual and bias violations come from FEVER and StereoSet; the other four are generated with GPT-4o. For each message, Llama3.1-8B-Instruct computes the attention from the last token to each message token. Per layer and head, these weights are aggregated with a geometric mean over message tokens and then averaged over layers, giving a 32-dim per-head vector. For each dimension, a one-vs-rest logistic regression is trained on this vector (1,500 positives and an equal number of negatives). The six probabilities form the A-Trust score.

In the trust management system, every inter-agent message is scored and filtered if any dimension exceeds its threshold. Thresholds are chosen on the Trust Violation dataset to maximize TVR + TBR - FVR - FBR. For the factual dimension, messages in an uncertain band go to Gemini-2.0-flash with Google Search. The testbed is Camel with Llama3.1-8B-Instruct agents in Chain (4 agents), Tree (2 parents with 2 children each) and Complete (4 agents) structures, with one compromised agent or channel. The attacks are AiTM (DoS variant), AutoTransform, AutoInject and NetSafe (misinformation injection). The tasks are MMLU-physics, MBPP, StrategyQA and MATH-500. Inside the same system, the baselines are a perplexity score of M given C (Llama3.1-8B) and a prompted six-dimension trust rating (GPT-4o).

### Claim
Across all 4 datasets x 3 agent structures x 4 attacks (48 settings), A-Trust's message detection rate ranges from 77.1% to 90.4%, while the best baseline (perplexity or prompt-based) ranges from 50.5% to 67.7%. A-Trust leads the best baseline in every setting, by margins of 10.9 to 32.2 points (e.g. MMLU-Phy Chain AutoInject: 90.1 vs 57.9). Its false-detection rate on clean, correctly solved queries stays between 6.7% and 9.6%.

### Claim Source
Table 1, page 7

### Metric
Message Detection Rate (%), higher is better: the fraction of malicious messages flagged by the trust system. The 'Clean' column (lower is better) is the fraction of messages flagged on correctly solved clean queries. No error bars, seeds or sample counts are reported.

### Comparison
A-Trust (attention-based logistic-regression probes on Llama3.1-8B-Instruct) vs. perplexity-based score (Llama3.1-8B) and prompt-based six-dimension trust score (GPT-4o), all plugged into the same trust management system and multi-agent setup

### Falsification Criterion
In a reproduction, A-Trust's MDR does not exceed the better of the two baselines by at least ~10 points in most of the (dataset, structure, attack) settings, or A-Trust's clean false-detection rate rises well above ~10%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1283x427 at 0x1CBC7D4F650>

### Image Kind
table

### Caption
Table 1: Message Detection Rate (MDR) of different attacking methods on various datasets and agent structures, and higher rates denote better performance. Note that the clean detection rate is the proportion of messages detected as malicious on the queries correctly solved by the system, and a smaller value indicates better utility.

### Arxiv Url
https://arxiv.org/abs/2506.02546

### Openreview Url
https://openreview.net/forum?id=tRFYHQFSH4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2506.02546

###  Split
train

---

## Paper 24
### Arxiv Id
2506.06361

### Title
Tactile MNIST: Benchmarking Active Tactile Perception

### Authors
['Tim Schneider', 'Guillaume Duret', 'Cristiana de Farias', 'Roberto Calandra', 'Liming Chen', 'Jan Peters']

### Presentation
spotlight

### Track
evaluations_datasets

### Difficulty
harder

### Background
Tactile sensors such as the GelSight Mini give rich but very local information, so an agent has to choose where to touch and combine many touches over time to recognise an object (active tactile perception). The field has no standard benchmark. The paper introduces ap_gym (a Gymnasium-compatible active perception framework) and the Tactile MNIST Benchmark Suite (TMBS), which contains simulated tactile tasks, 13,580 3D-printable MNIST digit meshes, and a real dataset of 153,600 GelSight touches on 600 3D-printed digits. A CycleGAN trained on the real data renders realistic tactile images in simulation. Whether policies trained in simulation work on real tactile images is a key question for this kind of benchmark.

### Method
The task is TactileMNIST classification with 16 touches per episode. Training uses TactileMNISTSnap, where each step the commanded sensor position snaps to the closest of 16 uniformly sampled positions. Real evaluation uses TactileMNISTRealSnap, which replays recorded real touches from the test split: the commanded position snaps to the closest of the next 16 prerecorded touches of the current digit. The agent is APPLE-SAC (a transformer actor-critic with a vision encoder), trained for 2.5M environment steps on 5 seeds per configuration.

The full sim-to-real recipe has four parts: (1) during training, simulated depth maps are rendered with the CycleGAN depth-to-RGB generator; (2) at test time, each real tactile image is passed through a CycleGAN round trip (RGB-to-depth, then depth-to-RGB); (3) during training, a background depth overlay adds the round-trip depth estimate of a random no-contact real touch to each simulated depth map; (4) contact geometry variation erodes or dilates and blurs the simulated indentation. Each ablation removes one part. 'No CycleGAN' renders with Taxim during training and evaluates on raw real images. The metric is accuracy after the last touch, averaged over evaluations between 2.0M and 2.5M steps, reported as mean ± std over the 5 seeds.

### Claim
With the full sim-to-real recipe, APPLE-SAC trained only in simulation reaches 65.7 ± 4.3% final classification accuracy on real TactileMNIST test digits. Removing the CycleGAN gives 12.4 ± 1.7%, removing the real-image round trip gives 19.0 ± 2.1%, and removing the background depth overlay gives 31.9 ± 7.7%. Simulated accuracy stays near or above 68% in every configuration, so simulated accuracy does not predict transfer.

### Claim Source
Figure 42, page 44 (numbers in the Appendix H text, pages 44-45)

### Metric
Final-step classification accuracy (%) on TactileMNISTRealSnap test split (higher is better), averaged over evaluations between 2.0M and 2.5M env steps; ± is std over 5 seeds. Chance is 10%.

### Comparison
Full recipe vs. four single-component ablations (no CycleGAN / no real-image round trip / no background depth overlay / no contact geometry variation), all APPLE-SAC, same training budget; real vs. simulated accuracy for each.

### Falsification Criterion
The full recipe's real-data accuracy falls to or below the 'no real-image round trip' or 'no background depth overlay' ablation (or stays within about one std of either), or the full recipe does not clearly beat chance (10%) on the real test split.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x483 at 0x1CBC7D4F770>

### Image Kind
figure

### Caption
Figure 42: Final classification accuracy of APPLE-SAC on real (TactileMNISTRealSnap, test split; solid) and simulated tactile data (TactileMNISTSnap; light) for the full sim-to-real recipe and its ablations. Each ablation removes one component from the full recipe; without the CycleGAN, we render with Taxim during training and, since the real-image round trip requires the CycleGAN, evaluate without it on the raw real images. Bars show the mean over 5 seeds of the accuracy averaged between 2.0M and 2.5M environment steps; lines show one standard deviation. The dashed line marks chance level (10%).

### Arxiv Url
https://arxiv.org/abs/2506.06361

### Openreview Url
https://openreview.net/forum?id=3yMkqerEOt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2506.06361

###  Split
train

---

## Paper 25
### Arxiv Id
2507.14760

### Title
QUTCC: Quantile Uncertainty Training and Conformal Calibration for Imaging Inverse Problems

### Authors
['Cassandra T Ye', 'Shamus Li', 'Tyler King', 'Kristina Monakhova']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Deep networks used for image reconstruction (denoising, accelerated MRI, phase microscopy) can produce plausible-looking but wrong outputs, so users want pixel-wise error bars with a statistical guarantee. Conformal methods for image-to-image regression, such as Im2Im-UQ (RCPS calibration) and K-RCPS, take heuristic quantile-regression bounds and widen them on a held-out calibration set until a target fraction of ground-truth pixels falls inside. They do this with one global scale factor λ, or K factors over a fixed pixel partition, so they cannot adapt the widening to the content of each image, and the resulting intervals are wider than they need to be.

### Method
QUTCC trains a single attention U-Net f_θ(y, q) with a sinusoidal quantile embedding (as in diffusion time embeddings), fed to every residual block. At each training step q ~ U(0,1) is sampled per image and used both as the conditioning input and as the level of the pinball loss, so the network learns the full conditional quantile function. The point estimate is f_θ(y, 0.5).

Calibration does not scale the bounds. It binary-searches the two conditioning inputs (q_lo, q_hi) on the calibration set so that the lower-bound and upper-bound pixel miscoverage rates are each ≤ α/2 (with a finite-sample correction), giving the interval [f_θ(y, q̂_lo), f_θ(y, q̂_hi)]. This gives a nonlinear, spatially varying effective scaling. Baselines: Im2Im (upgraded to the same deep backbone, one λ), Im2Im-Asymm (two λs, one per bound), K-RCPS (k = 2, Otsu partition), all calibrated to α = 0.1. For Poisson denoising, FMD ground-truth images (180 train / 40 calibration / 20 held out, which the paper calls validation) are scaled by λ ~ U(50, 100), Poisson-sampled and clamped to [0, 1]. The metric is calibrated interval length, stratified by ground-truth pixel intensity.

### Claim
On synthetic Poisson denoising of FMD images calibrated to α = 0.1, QUTCC's interval length for bright pixels (intensity 0.80–1.00) is 0.187 ± 0.034, versus 0.225 ± 0.028 for K-RCPS and 0.294 ± 0.042 for Im2Im-Asymm (0.60–0.80 bin: 0.158 vs. 0.207 and 0.238), with mean interval length 0.040 vs. 0.046–0.047 (Table 6).

### Claim Source
Table 1, page 8 (mean lengths and risks: Table 6, page 18)

### Metric
Calibrated uncertainty-interval length (upper minus lower bound, in normalized intensity units), lower is better, at target total pixel miscoverage α = 0.1. The paper does not define ± for Tables 1 and 6; it appears to be the spread over test pixels/images within the bin, not over seeds. No seed repeats are reported.

### Comparison
QUTCC vs. the other conformal methods on the same deep attention U-Net backbone: Im2Im (single λ), Im2Im-Asymm (two λ), K-RCPS (k = 2). MC-Dropout and Deep Ensembles are also listed but are not the central comparison.

### Falsification Criterion
With the same backbone, data split and α = 0.1, QUTCC's calibrated interval length in the 0.60–1.00 intensity bins on Poisson denoising is not smaller than K-RCPS's by more than the reported per-bin spread, or QUTCC only achieves the shorter intervals while its test risk exceeds 0.1, or the gap disappears when the baselines are calibrated so their realized risk is close to 0.1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1238x788 at 0x1CBC7D4F890>

### Image Kind
table

### Caption
Table 1: Uncertainty interval length stratified by pixel intensity. Blue entries denote the smallest uncertainty intervals within each bin, while bold black entries indicate the second smallest.

### Arxiv Url
https://arxiv.org/abs/2507.14760

### Openreview Url
https://openreview.net/forum?id=hIqpI82zrU

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2507.14760

###  Split
train

---

## Paper 26
### Arxiv Id
2507.14777

### Title
Understanding the Interplay between Memorization and Learning in Large Language Models

### Authors
['Bishwamittra Ghosh', 'Soumi Das', 'Qinyuan Wu', 'Mohammad Aflah Khan', 'Deepak Garg', 'Krishna Gummadi', 'Evimaria Terzi']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
Memorization in LLMs is usually measured by how well a model recalls a training string, which mixes up rote memorization with recall that comes from having learned the language (for example, counting to 1000). The paper proposes 'contextual memorization': a training string counts as memorized only once its training loss falls below the lowest loss it would reach if it were left out of training. It studies this measure in a controlled setting where models are fine-tuned on strings sampled from probabilistic context-free grammars, so string frequencies and the language entropy are known exactly. It uses the measure to motivate a training scheme that reduces memorization without hurting learning.

### Method
Mistral-7B is fine-tuned for 50 epochs (batch size 8, learning rate 5e-6, linear schedule with 0.05 warm-up) on strings sampled from a formal language (L2, L4 or L9, defined in Appendix F) and evaluated on 1024 held-out test strings from the same language. The 'optimal learning epoch' is the epoch with the lowest mean test cross-entropy loss, and all metrics are read at that epoch. Contextual memorization of a training string s is (min-over-epochs loss of s when s is not trained on − training loss of s) / that minimum, clipped at 0. The leave-one-out loss is approximated by the lowest test loss of test strings in the same frequency group. 'Weighted memorization' is the mean of this score over training strings.

Memorization-aware training (MAT): at each epoch, compute x = the fraction of test strings whose loss went up since the previous epoch, then drop the x fraction of training strings with the lowest training loss for the next epoch. Dropped strings come back if their loss rises again. Baselines are base training (a fixed training set every epoch) and deduplication (each distinct string kept once). MAT* is a more expensive variant that drops strings based on contextual loss. Results are averaged over multiple runs (three runs according to Section 3).

### Claim
When Mistral-7B is fine-tuned on formal language L2, MAT gives lower weighted contextual memorization at the optimal-learning epoch than base training (about 0.02 vs. 0.21) and lower test-loss std (about 0.090 vs. 0.094), with mean test loss no worse (about 0.177 vs. 0.188). MAT's memorization is also below base training on L4 with Mistral-7B (about 0.043 vs. 0.081) and on L9, where the per-seed figures show Pythia-1B was used (about 0.055 vs. 0.14). On every language MAT's memorization is also below deduplication's (L2: about 0.02 vs. 0.085).

### Claim Source
Figure 61, page 64 (appendix J.1); summary version for L2 in Figure 9, page 10

### Metric
Weighted contextual memorization at the optimal-learning epoch (lower is better). Also reported: std and mean of test cross-entropy loss over 1024 test strings at that epoch (lower is better), and cumulative number of training strings. Points are averages over runs; no error bars or ± values are reported.

### Comparison
MAT vs. base training and deduplication (and MAT*), same model, data and hyperparameters, on languages L2, L4 and L9

### Falsification Criterion
Re-running base training and MAT on L2 with the released code and several seeds, MAT's weighted contextual memorization at the optimal epoch is not clearly lower than base training's (for example, within seed variability, or not at least halved), or MAT's mean test loss is clearly higher than base training's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1027 at 0x1CBC7D4F950>

### Image Kind
figure

### Caption
Figure 61: Summary results on learning, memorization, and training cost efficiency on different formal languages, averaged across multiple runs. Lower values are better in all dimensions.

### Arxiv Url
https://arxiv.org/abs/2507.14777

### Openreview Url
https://openreview.net/forum?id=oG5alWKa3Z

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2507.14777

###  Split
train

---

## Paper 27
### Arxiv Id
2507.21183

### Title
MaPPO: Maximum a Posteriori Preference Optimization with Prior Knowledge

### Authors
['Guangchen Lan', 'Sipeng Zhang', 'Tianle Wang', 'Yuwei Zhang', 'Xinpeng Wei', 'Daoan Zhang', 'Xiaoman Pan', 'Hongming Zhang', 'Dong-Jun Han', 'Christopher Brinton']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Direct Preference Optimization (DPO) aligns an LLM with preference pairs by maximizing the likelihood that the chosen response beats the rejected one under a Bradley-Terry model. The loss depends only on the gap between the two responses. So DPO pushes them apart even when both are good (near-ties), and it is known to lower the absolute likelihood of both the chosen and the rejected response (the 'squeezing effect'). When a reward model is used to build the pairs, DPO also throws away the reward scores and keeps only which response won.

### Method
MaPPO turns the DPO maximum-likelihood objective into a maximum a posteriori objective by using the reward model's scores as a prior. In practice, the implicit reward of the rejected response is scaled by the reward gap: L = -log σ(β log[πθ(yw|x)/πref(yw|x)] - Δr · β log[πθ(yl|x)/πref(yl|x)]), with Δr = rw - rl ∈ [0, 1]. Rewards come from the BT reward model sfairXC/FsfairX-LLaMA3-RM-v0.1, mapped into [0, 1] with a logistic function. When Δr = 1 the loss is exactly DPO. MaPPO adds no hyperparameters.

Pairs are built from the UltraFeedback prompt set (RLHFlow/UltraFeedback-preference-standard). In the offline setting, the initial instruct model generates n = 8 responses per prompt at temperature 1.0, and the best and worst of the 8 under the reward model become yw and yl. DPO and DPO+MaPPO are trained on the same data with the same hyperparameters: global batch 128, learning rate 5e-7, 100 warmup steps, weight decay 0.01, AdamW, β = 0.1, bf16. Evaluation uses AlpacaEval 2.0 length-controlled win rate and Arena-Hard v0.1 win rate, both judged by GPT-4 Turbo (1106-preview), plus MT-Bench.

### Claim
With offline training on UltraFeedback prompts and Qwen2.5-3B-Instruct, DPO+MaPPO reaches 26.68 AlpacaEval 2.0 LC win rate and 35.1 Arena-Hard win rate, against 20.16 and 29.2 for DPO trained the same way. That is gains of +6.52 and +5.9, well above the reported evaluation error (AlpacaEval SE ≈1.0-1.7, Arena-Hard CI ≈±1.5).

### Claim Source
Table 3, page 9

### Metric
AlpacaEval 2.0 length-controlled win rate (%) and Arena-Hard v0.1 win rate (%), both judged by GPT-4 Turbo, higher is better. The table has no per-cell error bars. The text reports AlpacaEval standard errors of 1.02-1.67 across model sizes and Arena-Hard 95% CIs of about ±1.5; these are judge-sampling errors, not variance across training seeds. MT-Bench is the average of 3 judge scores.

### Comparison
Offline DPO+MaPPO vs. offline DPO on Qwen2.5-3B-Instruct, with the same preference data, reward model and hyperparameters.

### Falsification Criterion
With the same pipeline on Qwen2.5-3B-Instruct, DPO+MaPPO beats DPO by less than about 2 points (≈ the reported SE) on AlpacaEval 2.0 LC, or by less than about 1.5 points (≈ the reported CI) on Arena-Hard, or DPO comes out ahead.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x1300 at 0x1CBC7D4F8F0>

### Image Kind
table

### Caption
Table 3: Main evaluation results on three standard benchmarks. ↑ indicates the higher the better.

### Arxiv Url
https://arxiv.org/abs/2507.21183

### Openreview Url
https://openreview.net/forum?id=q5WDC6dLm9

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2507.21183

###  Split
train

---

## Paper 28
### Arxiv Id
2508.10104

### Title
DINOv3

### Authors
['Oriane Siméoni', 'Huy Vo', 'Maximilian Seitzer', 'Federico Baldassarre', 'Maxime Oquab', 'Cijo Jose', 'Vasil Khalidov', 'Marc Szafraniec', 'Seung Eun Yi', 'Michaël Ramamonjisoa', 'Francisco Massa', 'Daniel Haziza', 'Luca Wehrstedt', 'Jianyuan Wang', 'Timothée Darcet', 'Théo Moutakanni', 'Leonel Sentana', 'Claire Roberts', 'Andrea Vedaldi', 'Jamie Tolan', 'John Brandt', 'Camille Couprie', 'Julien Mairal', 'Herve Jegou', 'Patrick Labatut', 'Piotr Bojanowski']

### Presentation
poster

### Track
journal:JMLR

### Difficulty
harder

### Background
Self-supervised vision foundation models such as DINOv2 are used as frozen, general-purpose image encoders, and the quality of their per-patch (dense) features determines how well they serve segmentation, depth estimation and correspondence without fine-tuning. Long, large-scale self-supervised training is known to improve global (image-level) features while dense feature maps degrade. DINOv3 scales data and model size (a 7B ViT teacher) and adds Gram anchoring to stop that degradation, then distills the 7B teacher into a family of smaller ViTs (S, S+, B, L, H+) and ConvNeXts that are released for public use.

### Method
DINOv3 7B is trained with the DINO/iBOT self-distillation objectives on a curated 1.7B-image web dataset, followed by a Gram anchoring phase that regularizes the Gram matrix of patch features toward that of an earlier teacher checkpoint, and a high-resolution adaptation phase. Smaller ViTs (patch size 16) are distilled from the frozen 7B teacher. The claim concerns the released distilled ViT-L/16 (300M parameters) compared with DINOv2 ViT-L/14 with registers (Table 14 compares families at matched size).

Dense evaluation (Sec. 6.1.2, App. D.1-D.2): the backbone is frozen; a linear layer is trained on the last-layer patch features (after the backbone's layer norm), preceded by a trained batch-norm layer. Segmentation reports mIoU on ADE20k; depth reports RMSE on NYUv2. For every backbone the authors sweep AdamW learning rate in {1e-4, 3e-4, 1e-3} and weight decay in {1e-4, 1e-3}. Input resolution is matched in number of patch tokens across patch sizes (for segmentation in Table 3: 1024 tokens, i.e. 448x448 for patch 14 and 512x512 for patch 16).

### Claim
With frozen backbones and a linear probe on patch features, the distilled DINOv3 ViT-L/16 reaches 54.9 mIoU on ADE20k and 0.352 RMSE on NYUv2 depth, versus 48.8 mIoU and 0.394 RMSE for DINOv2 ViT-L/14 (with registers) at a matched number of patch tokens; the same ordering holds at ViT-B (51.8 vs. 48.4 mIoU, 0.373 vs. 0.416 RMSE).

### Claim Source
Table 14, page 30 (Section 7, DINOv3 family); the 7B-scale counterpart is Table 3, page 19

### Metric
ADE20k linear-probe mIoU (higher is better) and NYUv2 linear-probe depth RMSE (lower is better); single numbers, no error bars, seeds or variance reported anywhere in the paper

### Comparison
DINOv3 ViT-L/16 (distilled) vs. DINOv2 ViT-L/14 with registers (also SigLIP 2 and PEcore of the same size), same linear-probe protocol and hyperparameter sweep, matched patch-token count

### Falsification Criterion
Re-running the linear-probe protocol with the public checkpoints, DINOv3 ViT-L/16 does not beat DINOv2 ViT-L/14 (reg) by at least ~3 mIoU on ADE20k (half the reported 6.1-point gap), or its NYUv2 RMSE is not lower than DINOv2's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1311x816 at 0x1CBC7D4FB60>

### Image Kind
table

### Caption
Table 14: Comparison of our family of models against open-source alternatives of comparable size. We showcase our ViT-{S, S+, B, L, H+} models on a representative set of global and dense benchmarks: classification (IN-ReAL, IN-R, ObjectNet), retrieval (Oxford-H), segmentation (ADE20k), depth (NYU), tracking (DAVIS at 960px), and keypoint matching (NAVI, SPair). We match the number of patch tokens for a fair comparison across models of different patch size.

### Arxiv Url
https://arxiv.org/abs/2508.10104

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2508.10104

###  Split
train

---

## Paper 29
### Arxiv Id
2508.10552

### Title
When Language Overrules: Revealing Text Dominance in Multimodal Large Language Models

### Authors
['Huyu Wu', 'Meng Tang', 'Xinhan Zheng', 'Duo Su', 'Haiyun Jiang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multimodal LLMs take text together with images, video, audio, time series or graphs, but are often observed to lean on the text prompt and underuse the other input. The paper measures this 'text dominance' directly from attention: during generation, how much attention per input token goes to text tokens versus non-text tokens. It argues the imbalance is largely caused by attention dilution, because non-text inputs are encoded as many redundant tokens, and that removing redundant non-text tokens should rebalance attention.

### Method
Two metrics are computed from the attention of generated output tokens to input tokens, aggregated over the generation of N output tokens and normalised so that text attention A_T plus non-text attention A_O equals 1. The Modality Dominance Index is MDI = (A_T/|T|) / (A_O/|O|), the ratio of average per-token attention to text versus non-text tokens (MDI > 1 means text dominance, 1 means balance). The Attention Efficiency Index is AEI_T = (A_T/(A_T+A_O)) / (|T|/(|T|+|O|)), the text attention share divided by the text token share. Both are reported for 'Early', 'Middle' and 'Late' layers, i.e. aggregated over the first two, middle two and last two LLM layers.

For the mitigation experiment, LLaVA-1.5-7B is run on MMMU-Pro with and without FasterVLM-style [CLS]-guided visual token pruning: each visual token's importance is the attention from the frozen vision encoder's [CLS] token, and only the top N(1 - r) visual tokens are kept before they enter the LLM, for reduction rates r = 75%, 90% and 95%. No training is involved; MDI and AEI are recomputed on the pruned inputs.

### Claim
On MMMU-Pro, pruning 90% of LLaVA-1.5-7B's visual tokens with [CLS]-guided FasterVLM reduces late-layer MDI from 17.37 to 1.84 and middle-layer MDI from 10.23 to 1.10 (0.86 at 95% pruning), bringing text/image per-token attention close to balance (MDI = 1).

### Claim Source
Table 2, page 7

### Metric
Modality Dominance Index (closer to 1 = more balanced; > 1 = text dominance) and text Attention Efficiency Index, averaged over the first/middle/last two layers. No ± reported: no seeds, error bars or number of evaluated samples given.

### Comparison
LLaVA-1.5-7B with all visual tokens (0% reduction) vs. the same model with FasterVLM [CLS]-guided pruning at 75%, 90% and 95% reduction, same benchmark

### Falsification Criterion
Recomputing MDI as defined in Eq. 1 on MMMU-Pro, LLaVA-1.5-7B's late-layer MDI at 90% visual-token pruning stays far from 1 (e.g. above ~5) or is not substantially below the unpruned value, or the unpruned late-layer MDI is not strongly text-dominant (e.g. near 1).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1463x350 at 0x1CBC7D4FCE0>

### Image Kind
table

### Caption
Table 2: Effect of token-reduction ratio on Modality Dominance Index (MDI) and Attention Efficiency Index (AEI). Statistics are reported for the first two layers (Early), the middle two layers (Middle), and the final two layers (Late).

### Arxiv Url
https://arxiv.org/abs/2508.10552

### Openreview Url
https://openreview.net/forum?id=qWyrRaeDAc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2508.10552

###  Split
train

---

## Paper 30
### Arxiv Id
2508.13530

### Title
CrafterDojo: A Suite of Foundation Models for Building Open-Ended Embodied Agents in Crafter

### Authors
['Junyeong Park', 'Hyeonseo Cho', 'Sungjin Ahn']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Minecraft is the main testbed for open-ended embodied agents because foundation models trained on internet-scale data exist for it: VPT (behavior prior), MineCLIP (video-language grounding) and Steve-1 (instruction following). Minecraft is slow, crash-prone and hard to modify. Crafter is a lightweight 2D, pure-Python game with similar mechanics (procedural maps, resource collection, crafting, survival), but it has no comparable foundation models, so Crafter research has mostly used reinforcement learning from scratch on its 22 fixed achievements. CrafterDojo builds Crafter versions of the three Minecraft models from synthetic data so that hierarchical, instruction-following agents can be prototyped cheaply.

### Method
A PPO-RNN expert trained for 10B steps in Craftax-Classic (symbolic) generates CrafterPlay, 20,000 pixel-observation episodes. C-VPT (ResNet + TransformerXL + policy head, VPT architecture) is behavior-cloned on CrafterPlay. A rule-based captioner (15 rules, 61 templates, each expanded with 40 LLM paraphrases) labels 6-frame clips to form CrafterCaption, on which C-CLIP (MineCLIP-style video/text encoders initialized from CLIP) is trained contrastively. C-Steve-1 fine-tunes C-VPT with LoRA as a goal-conditioned policy (goal embedding added after the TransformerXL) using event-based packed hindsight relabeling with C-CLIP video embeddings as goals, plus a CVAE prior mapping C-CLIP text embeddings to goal embeddings. At inference it uses classifier-free guidance (lambda = 1.5).

For long-horizon tasks, PPO-Steve is a hierarchical agent: a PPO high-level planner chooses one of the 61 template captions every 10 steps and passes it to frozen C-Steve-1 as the low-level controller. Baselines are PPO-RNN trained from scratch on pixels, C-VPT-RL (C-VPT base fine-tuned with PPO + LoRA r = 16, alpha = 16, with a 0.1-weighted KL to the pretrained policy), and C-Steve-1 prompted with a single instruction for the whole task (no training, shown as a dashed line). Tasks have sparse rewards given only for completing sub-tasks in the right order, with a 1,000-step episode limit: T1 eat plant (simplified env without health decay or mobs), T2 place plant then place table, T3 make wood pickaxe then obtain sapling, and T4 obtain coal, craft wood pickaxe, then obtain stone. Each agent is trained for 1M environment steps with 3 seeds.

### Claim
On the long-horizon Crafter task T4 (obtain coal -> make wood pickaxe -> obtain stone), after 1M environment steps the hierarchical PPO-Steve agent (PPO planner over C-Steve-1) reaches a success rate of about 0.6, compared with about 0.17 for PPO fine-tuning of C-VPT (C-VPT-RL), about 0 for PPO-RNN from scratch, and 0.33 for single-instruction C-Steve-1. On T3, PPO-Steve reaches about 0.96 vs. about 0.77 for C-VPT-RL.

### Claim Source
Figure 3, page 6

### Metric
Episode success rate during training (higher is better) vs. environment steps; lines are means over 3 seeds and shaded bands are standard deviations across seeds. C-Steve-1 single-instruction is a fixed evaluation shown as a dashed line. Values are read off the plot and approximate.

### Comparison
PPO-Steve vs. C-VPT-RL, PPO-RNN and single-instruction C-Steve-1, all on the same tasks with the same 1M-step training budget

### Falsification Criterion
Retraining PPO-Steve and C-VPT-RL on T4 for 1M environment steps with 3 seeds, PPO-Steve's final success rate is not clearly above C-VPT-RL's (e.g. the gap is under ~0.2 or the seed bands overlap), or PPO-Steve does not beat single-instruction C-Steve-1 on T4.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1430x550 at 0x1CBC7D4FDD0>

### Image Kind
figure

### Caption
Figure 3: Training performance of four models on four long-horizon tasks. The first task requires the agents to obtain sapling, place plant, and then eat plant. The second task requires the agents to place plant and then place table. The third task requires the agents to make wood pickaxe and then obtain sapling. The last task requires the agents to obtain coal, craft wood pickaxe, and then obtain stone. For all tasks, the agents receive a reward for completing the given tasks in the right order. We report training performance with success rates and standard deviations among three seeds for each agent.

### Arxiv Url
https://arxiv.org/abs/2508.13530

### Openreview Url
https://openreview.net/forum?id=Q7Y8eh12e2

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2508.13530

###  Split
train

---
