# NeurIPS 2026 Papers — Batch 79

## Paper 781
### Arxiv Id
2609.25963

### Title
GeoPair: Geometry-Preserving Cross-Layer Factorization for Training-Free Transformer Compression

### Authors
['Baher Mohammad', 'Ammar Ali', 'Stamatios Lefkimmiatis']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Post-training compression of large language models by matrix factorization replaces each weight matrix with a cheaper structured approximation, using a small calibration set so that the approximation preserves layer outputs rather than raw weights. Most methods factorize each layer on its own. Sharing one dictionary (basis) across several layers could save more parameters, but each layer has its own activation statistics and hence its own whitening transform, which makes direct sharing awkward. The prior cross-layer method, Basis Sharing, averages the covariances of adjacent layers into one global whitening and only pairs neighbouring layers, which the authors argue distorts each layer's geometry.

### Method
GeoPair pairs weight matrices that share an input dimension (across layers and projection types) and approximates each pair as W1 ≈ D C1, W2 ≈ D C2 with a shared dictionary D. It minimizes the sum of each layer's calibration-whitened error, ||L_i W_i − L_i D C_i||_F^2, where L_i is the Cholesky factor of that layer's own regularized Gram matrix X_i^T X_i + ηI. Optimization alternates between a coefficient update and a closed-form dictionary update obtained by solving a two-term generalized Sylvester equation via simultaneous diagonalization; D is initialized from the SVD of [W1 W2]. Coefficients are made column-sparse with Hard Thresholding Pursuit (2 HTP iterations, 10 conjugate-gradient iterations, KS ratio 2.5). Pairs are chosen by maximum-weight matching (Edmonds' Blossom) on a whitened, shift-minimized normalized Frobenius distance between weight matrices.

Calibration uses 256 FineWeb samples, with no fine-tuning after compression. Models are evaluated zero-shot on PIQA, HellaSwag, LAMBADA (OpenAI), ARC-e, ARC-c, SciQ, RACE and MMLU (average accuracy) and on WikiText and LAMBADA perplexity. In Table 6, Llama2 7B is compressed at compression ratios 0.2, 0.3 and 0.4 and compared with Basis Sharing, CoSpaDi (grouped) and a dense GeoPair variant (GeoPair*, no sparsification, Basis-Sharing grouping).

### Claim
On Llama2 7B at compression ratio 0.4 with no fine-tuning, full GeoPair reaches 55.8% average zero-shot accuracy over 8 benchmarks and WikiText perplexity 15.64, versus 47.8% and 25 for CoSpaDi (grouped) and 42.9% and 39.6 for Basis Sharing.

### Claim Source
Table 6, page 19 (Appendix C.2)

### Metric
Average zero-shot accuracy over PIQA, HellaSwag, LAMBADA, ARC-e, ARC-c, SciQ, RACE, MMLU (higher is better), plus WikiText and LAMBADA perplexity (lower is better). Single run per cell, no error bars in the table; Appendix C.1 reports a seed std of 0.19 accuracy points (N=5) for GeoPair on Llama3.2 1B at CR=0.4.

### Comparison
GeoPair (sparse coefficients + optimal grouping) vs. CoSpaDi (grouped), Basis Sharing and GeoPair* (dense), all on Llama2 7B at the same compression ratio and without post-compression fine-tuning

### Falsification Criterion
Re-running both methods on Llama2 7B at CR=0.4 with matched calibration data and parameter count, GeoPair's average accuracy exceeds CoSpaDi's by less than about 2 points, or its WikiText perplexity is not lower than CoSpaDi's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x483 at 0x1CBE0055F70>

### Image Kind
table

### Caption
Table 6: Performance comparison of different compression methods. We denote GeoPair* as our method with dense factorization (no sparsification) using basis-sharing grouping, and GeoPair as our full pipeline with both sparsification and optimal grouping.

### Arxiv Url
https://arxiv.org/abs/2609.25963

### Openreview Url
https://openreview.net/forum?id=aT3fx6NjSJ

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.25963

###  Split
train

---

## Paper 782
### Arxiv Id
2609.28684

### Title
M-plicits: Neural Implicit Surfaces via Nested Multiscale Residuals

### Authors
['Vinícius Da Silva', 'Isabelle R de Melo', 'Matheus Levy de Lima Bessa', 'Guilherme Schardong', 'Luiz Schirmer', 'Andre Araujo', 'Nuno Gonçalves', 'HELIO C LOPES', 'Alberto Raposo', 'Luiz Velho', 'Tiago Novello']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Surfaces can be reconstructed from oriented point clouds as the zero-level set of a neural signed distance function (SDF). Single large sinusoidal MLPs (SIREN) are slow to query, which hurts sphere tracing and marching cubes. Grid-based encodings such as Instant-NGP are fast but tend to fit measurement noise into the surface, and earlier multiscale methods (BACON, IDF) can produce artifacts or off-surface blobs. The paper asks whether a coarse-to-fine residual SDF can be fast to render and also robust to noisy input points.

### Method
M-plicits represents the SDF as a sum of three SIRENs: f1 (coarse, (128,2), omega0 = 30) trained over the whole domain, then residuals r1 ((256,2), omega0 = 45) and r2 ((400,2), omega0 = 100) with f2 = f1 + r1 and f3 = f2 + r2. Each residual is trained only inside a narrow band {|f_i| < delta_i} around the previous level's zero set, where delta_i = (1 + eps) * max_j |f_i(x_j)| over the input points. Each level uses a data loss (f(x_j) = 0 and gradient aligned with the input normal N_j) plus an Eikonal loss over its band. Eikonal samples come from dithering around the input points with rejection outside the band, and extra data samples are taken along the normals (f(x_j + t N_j) = t). The coarse SIREN acts as a low-pass prior, so noise is not fitted.

For the noise test, the vertices of Stanford and Thingi32 meshes are displaced along the ground-truth normal by up to 1% of the bounding box. Each method fits the noisy oriented point cloud. The zero-level set is extracted with marching cubes at 512^3, 500K points are sampled on the mesh, and L2 Chamfer distance and IoU are computed with PyTorch3D; the evaluation protocol says this is done "against the input point cloud" (Sec. 4), without saying whether the clean or the noisy cloud is used for Table 3. Baselines are iNGP (coarse and fine), IDF and BACON (8th-layer output).

### Claim
On Stanford + Thingi32 with 1% vertex noise along the normals, M-plicits (fine) reaches mean Chamfer distance 3.36e-5 vs. 2.80e-4 for iNGP fine (about 8x lower) and 1.68e-3 for BACON, and mean IoU 0.582 vs. 0.322 for IDF (the best baseline on IoU) and 0.309 for iNGP fine.

### Claim Source
Table 3, page 9 (per-mesh comparisons in Figures S22-S25, pages 18-20)

### Metric
L2 Chamfer distance (lower is better) and IoU (higher is better), mean and median over the dataset's meshes. Single run, no seeds or error bars reported.

### Comparison
M-plicits coarse/medium/fine vs. iNGP coarse, iNGP fine, IDF, BACON, all fit to the same noisy point clouds

### Falsification Criterion
On the 1%-noise Stanford + Thingi32 set, iNGP fine's mean Chamfer distance comes within a factor of ~2 of M-plicits fine, or iNGP fine matches or beats M-plicits fine on a majority of meshes, or M-plicits fine's mean IoU is not clearly above that of iNGP fine and IDF.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=516x272 at 0x1CBE0056060>

### Image Kind
table

### Caption
Table 3: Quantitative robustness to noise. CD (↓) and IoU (↑) for Stanford and Thingi32 under vertex noise. Bold, italic, underlined = best, second, third.

### Arxiv Url
https://arxiv.org/abs/2609.28684

### Openreview Url
https://openreview.net/forum?id=mE2QFHxNEV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.28684

###  Split
train

---

## Paper 783
### Arxiv Id
2609.30478

### Title
The Shape of Events: Edge-Based Inductive Biases via Cross-Domain Distillation

### Authors
['Shunsuke Yasuki', 'Masato Taki', 'Soshun Kihara']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
ImageNet-trained CNNs are known to prefer local high-frequency texture over global object shape, and this texture bias is linked to fragility under color shifts, noise and other distribution shifts. Event cameras record only per-pixel brightness changes, so event data mostly carries edges and contours, but the event domain lacks diagnostic benchmarks for measuring what inductive bias such data gives a model. The paper distills an event-trained classifier into an RGB ImageNet classifier so that the standard RGB diagnostics (cue-conflict shape bias, hue rotation, ImageNet-C, band-limited noise, linear-probe transfer) can be used to characterize that bias.

### Method
The teacher is the public DiST ResNet-34 trained on N-ImageNet (ImageNet re-recorded with an event camera from a monitor; 48.43% top-1), kept frozen. The student is an RGB ResNet-34 trained from scratch on ImageNet-1k with standard logit distillation: L = (1 - alpha) CE(y, p_s(x_strong)) + alpha T^2 KL(p_t(x_event) || p_s(x_weak)), where x_event is the instance-paired N-ImageNet sample, x_strong is the RGB image under a strong pipeline (RandomResizedCrop, flip, RandAugment, RandomErasing) and x_weak is a Resize/CenterCrop view. ED_Student uses alpha = 0.2 and T = 3.0. The baseline is the same ResNet-34 trained with alpha = 0 (cross-entropy only).

Both models use AdamW, lr 2e-3, weight decay 0.05, batch 512, 120 epochs with 5-epoch warmup then cosine, seed 1, and DDP on 8x A100. Shape bias is measured with the bethgelab/model-vs-human cue-conflict benchmark (Geirhos et al.) under the 16-class restricted-argmax protocol: the fraction of shape decisions among trials where the model picks either the shape or the texture class.

### Claim
On ImageNet-1k with a ResNet-34 trained under an identical recipe, adding event-teacher distillation (ED_Student, alpha = 0.2) raises cue-conflict shape bias from 0.212 (baseline) to 0.375, also well above the matched non-event distillation control Canny_Distilled (0.270; same α = 0.2, T = 3.0 recipe with an RGB Canny-edge teacher), while clean top-1 drops from 73.9% to 69.7%; ED_Student also scores higher than the baseline on ImageNet-Sketch (28.1 vs. 23.7, but Canny_Distilled reaches 27.9) and under band-limited noise at 0.95π (57.5 vs. 44.3; Canny_Distilled 35.6).

### Claim Source
Table 13 (Appendix A.10), page 24; cue-conflict values also in Appendix C.1 / Figure 11a (page 29) and Figure 2b (page 5)

### Metric
cue-conflict shape bias (fraction of shape decisions, 16-class restricted-argmax protocol, higher = more shape-biased); secondary: ImageNet-Sketch top-1 (%) and top-1 under band-limited noise at 0.95π (%), higher is better. Single run per model; no seeds, standard deviations or confidence intervals are reported.

### Comparison
ED_Student (ResNet-34 distilled from the frozen DiST N-ImageNet teacher, alpha = 0.2) vs. baseline ResNet-34 (alpha = 0), same optimizer, schedule, augmentation and seed; and vs. Canny_Distilled, the strongest matched distillation control (identical ED_Student distillation recipe, teacher is a ResNet-34 trained on Canny edge maps of ImageNet), which isolates the event modality from distillation per se. The table also lists ED_SoftLabelOnly and other non-event alternatives (Adversarial Training, Noise Training, SIN) for context.

### Falsification Criterion
A retrained ED_Student/baseline pair under the stated recipe gives a cue-conflict shape-bias gap well below the reported +0.16 (e.g. under +0.05, or within the seed-to-seed spread of the baseline), or a retrained Canny_Distilled control under the same distillation recipe matches ED_Student's cue-conflict shape bias, or ED_Student does not exceed the baseline on ImageNet-Sketch top-1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x466 at 0x1CBE0056210>

### Image Kind
table

### Caption
Table 13: Comparison on the axes of Figure 1. LP mean: linear-probe accuracy averaged over the 19 tasks of Table 1; the linear probe is run for the five models compared in that table plus Canny_Distilled. Hue Avg.: top-1 averaged over ten hue-rotation angles including 0°. Grayscale: top-1 on the grayscale validation split. Cue-conflict: shape bias under the 16-class restricted-argmax protocol. Sketch: ImageNet-Sketch top-1. Bandpass: top-1 under band-limited noise centered at 0.95π (higher is better). Adv. AUC: area under the PGD accuracy curve over ϵ ∈ {0, 0.25, 0.5, 1}/255, scaled by 100. Bold marks the best value in each column.

### Arxiv Url
https://arxiv.org/abs/2609.30478

### Openreview Url
https://openreview.net/forum?id=vfKGFX4uRY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.30478

###  Split
train

---

## Paper 784
### Arxiv Id
2609.30667

### Title
StarWM: Self-Supervised Trained Attention Routing for Robust World Models

### Authors
['Zeqiang Zhang', 'Fabian Wurzberger', 'Maximilian Otte', 'Daniel Schmid', 'Sebastian Gottwald', 'Arne P Raulf', 'Daniel A Braun']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Reconstruction-based world models such as DreamerV3 learn latent dynamics by reconstructing every pixel, so their representation capacity is spent in proportion to pixel area rather than relevance; with distracting video backgrounds the latent fills up with background content and policies degrade. Reconstruction-free alternatives avoid this bias but lose pixel-level grounding. The paper targets visual control from images when the background is a distracting video.

### Method
StarWM modifies only the encoder and decoder of DreamerV3. A cross-attention module with N learnable queries attends over the encoder's spatial feature map (keys = features + 2D sinusoidal positions; values = features + normalized coordinates). The attended tokens become the RSSM input (the 'dynamics stream'). The attention parameters are trained only by self-supervised dynamics objectives, namely inverse dynamics (predict the action from consecutive attention-pooled features) and temporal contrastive learning, while stop-gradients prevent reconstruction and RSSM losses from moving the attention.

A dual-stream decoder paints the dynamics-stream features back onto the attended locations (spatial broadcast) and fills the rest from a residual stream: a Gaussian-bottlenecked VAE path over the full encoder output that absorbs background for the reconstruction loss but is never fed to the RSSM and is dropped during imagination. Policy learning is DreamerV3's actor-critic in imagination, unchanged.

### Claim
On DeepMind Control with random-frame video backgrounds (VHR, 1M env steps), default reward-free StarWM obtains a higher final return than all four baselines (DreamerV3, DenoisedMDP, Iso-Dream++, R2-Dreamer) by margins far beyond seed std on 4 tasks: Walker Walk 851 ± 51 vs. best baseline 517 ± 68, Walker Run 435 ± 73 vs. 191 ± 3, Cheetah Run 469 ± 44 vs. 213 ± 45, Cartpole 563 ± 50 vs. 144 ± 3.

### Claim Source
Table 6 (Appendix D.2.1), page 25; summarized in Figure 5 and Figure 1 (right) in the main text

### Metric
episode return at end of training, mean +/- std over 3 seeds

### Comparison
StarWM (default, reward-free routing) vs. DreamerV3, DenoisedMDP, Iso-Dream++, R2-Dreamer under VHR, with identical resolution and training budget

### Falsification Criterion
Under VHR, StarWM's mean return does not exceed the best baseline by more than the seed std on Walker Walk, Walker Run, Cheetah Run or Cartpole.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x627 at 0x1CBE0056270>

### Image Kind
table

### Caption
DMC evaluation returns (mean +/- standard deviation over 3 seeds, at the end of training). VH: sequential video (3M steps). VHR: random video (1M steps). Best per (task, setting) in bold.

### Arxiv Url
https://arxiv.org/abs/2609.30667

### Openreview Url
https://openreview.net/forum?id=v2NzTOEOfM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.30667

###  Split
train

---

## Paper 785
### Arxiv Id
2609.30819

### Title
Learning Provable Neural Network Observer for Uncertain Dynamical Systems

### Authors
['Zhangyi Wang', 'Jiaxu Liu', 'Chen Song', 'Chao Xu', 'Shengze Cai']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Controllers for uncertain dynamical systems, such as drones near the ground or underwater vehicles in turbulent flow, often depend on an observer that estimates the state and the unknown disturbance online. Neural network observers can capture nonlinear disturbances better than classical ones such as extended state observers (ESO). Prior work (Chen et al. 2023) certified their Lyapunov stability with a Linear Matrix Inequality (LMI) on the network weights. Enforcing that LMI throughout training produces large semidefinite programs that are slow or intractable for wide or deep networks.

### Method
The observer augments a known linear model (A, B, C, B_omega) with a neural network pi_theta (tanh residual network) driven by the scaled output error. It produces a state estimate x_hat1 and a lumped-disturbance estimate x_hat2 (Eq. 2). Training has two stages. Stage I (point-guided Lyapunov pre-training) samples error states eta_i from a truncated normal on a compact domain and minimizes the mean of ReLU(F_V(eta_i, theta) + xi) + gamma||theta||^2. F_V is the quadratic-Lyapunov decrease bound of Eq. 6 with V = eta^T P eta, decay rate rho and disturbance-derivative bound M_w. Stage II starts from the Stage I weights and minimizes phi(lambda_max(H(theta))) + beta||theta||^2 until the LMI H(theta) < 0 of Lemma 2 holds, which gives a global stability certificate. Both stages use Adam.

For the Quad-UAV experiment, a 12-state quadrotor with a ground-effect force f_G = g2 R(z) / (h + g1)^2 * T_cmd (g1 = 0.1 +/- 0.01, g2 = 1.0 +/- 0.25 perturbed) is controlled by a fixed PID controller. The observer's disturbance estimate f_a_hat is subtracted from the thrust command (T'_cmd = T_cmd - f_a_hat). Hyperparameters are pre-training 100k epochs at lr 0.01, fine-tuning 15k epochs at lr 0.01, epsilon = 0.01, P = diag(1,1,1,0.1 x9, 1,1,1,0.1 x9), rho = 0.1, M_w = 0.5, xi = 10, beta = 0.01 and phi(lambda) = 1e5 * lambda for lambda > 0. The baseline Neural Lander learns a feedforward ground-effect compensator from 40,000 collected data points, using the hyperparameters of Shi et al. 2019. The metric is vertical trajectory tracking error in landing and take-off.

### Claim
On the simulated Quad-UAV with ground effect, PID + the LMI-certified neural network observer has a vertical tracking error of 0.1471 ± 0.0602 m in landing and 0.0002 ± 0.0000 m in take-off. PID + Neural Lander has 0.5732 ± 0.1188 m and 0.2444 ± 0.0297 m, and plain PID has 2.2006 ± 0.1456 m and 0.1255 ± 0.0266 m.

### Claim Source
Table 3, page 8 (trajectories in Figure 3, page 9; observer-level RMSE in Table 6, Appendix F.1, page 20)

### Metric
Vertical trajectory tracking error in metres (lower is better), mean ± spread over runs with perturbed ground-effect parameters. Table 3 itself does not define ± or state the number of runs. Figure 3, which plots the same landing and take-off runs, labels its shading as mean ± SD, so ± is most likely SD. Table 6 (observer-level RMSE) uses ten seeds per scenario.

### Comparison
PID + neural network observer (two-stage trained, LMI-certified) vs. PID + Neural Lander (data-driven feedforward compensator, retrained per task) vs. Basic PID, on the same quadrotor, PID gains and ground-effect model

### Falsification Criterion
The observer's landing tracking error is not lower than Neural Lander's by more than their combined SD (e.g. observer mean ≥ ~0.4 m), or in take-off the observer does not beat both Basic PID (0.1255 m) and Neural Lander (0.2444 m) by a clear margin.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x297 at 0x1CBE0056420>

### Image Kind
table

### Caption
Table 3: Comparative analysis of tracking errors and data requirements for Quad-UAV control. Here, "per task" means that once the environment or disturbance changes, new data must be collected and the model must be retrained. The label "once" means that the same trained parameters can be reused across changes in the environment as long as the underlying system is unchanged.

### Arxiv Url
https://arxiv.org/abs/2609.30819

### Openreview Url
https://openreview.net/forum?id=yy5SiFn9vr

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.30819

###  Split
train

---

## Paper 786
### Arxiv Id
2609.30943

### Title
LogicTree-RAG: Logic Tree-guided Retrieval-Augmented Generation for Long-form Patent Drafting

### Authors
['Jiaqi Zhu', 'Naili Xing', 'Pan Hexiang', 'Haotian Gao', 'Jianwei Yin', 'Xiaokui Xiao', 'Beng Chin Ooi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Drafting a patent from an invention means turning a technical disclosure into a long, legally formatted document (claims, background, summary, detailed description) that is complete and faithful to the invention. LLMs struggle to sustain long outputs with consistent global structure. Earlier full-patent generators such as COPGEN (Pap2Pat) or AutoPatent rely on outlines or draft information taken from the reference patent, which is not available in practice. The paper frames the task as generating a whole patent from a pre-publication research paper with no such priors.

### Method
LogicTree-RAG first splits the source paper into semantically coherent chunks: adjacent paragraphs are merged while their embedding cosine similarity is at least tau_s = 0.8 and the chunk stays under 512 tokens. The chunks are indexed in a Milvus vector store. The backbone LLM writes a draft technical description from the chunks. This draft becomes the root of a 'logic tree', and the LLM then decomposes it into first-level child nodes. Nodes are expanded breadth-first. For each node, up to 100 candidate chunks are retrieved using the node's content as the query. They are reranked by a discriminative relevance score (similarity to the node minus the maximum similarity to the node's siblings), and the top 5 are kept. A global novelty test skips a node whose evidence is already covered elsewhere in the tree, outside the parent's branch. Otherwise the node is expanded into child nodes generated from the evidence, and refined: the LLM finds under-specified terms and completes them with retrieved evidence if they are domain concepts that appear in the paper, and from its own knowledge otherwise. Construction stops when the tree reaches 64 nodes, and tree depth is capped at 3.

The patent is then written by traversing the tree. Background and Summary are generated from a BFS traversal. For the Detailed Description, the LLM clusters the tree into subtrees and expands each one by DFS. The backbone is Qwen3-80B with temperature 0.3, top-p 1.0 and at most 8,192 tokens per call. In the agentic baselines (Appendix G.2), semantic chunking, node-aware retrieval and evidence-guided generation are exposed as callable tools to the same backbone, and the logic-tree orchestration is replaced by generic ReAct or Plan-then-Execute planning. Evaluation uses the 500-pair Pap2Pat test set: Coverage is SCALE NLI entailment of reference-patent sentences by the generated patent; F_Pat is SCALE entailment of generated sentences by the reference patent; F_Src is the same with the reference patent plus the source paper as premise. ROUGE-L, StyloMetrix style, repetition rate and DiscoScore coherence are also reported.

### Claim
On the 500-pair Pap2Pat test set with a Qwen3-80B backbone, LogicTree-RAG's logic-tree orchestration produces patents with higher coverage (43.79 vs. 42.02), patent-grounded factuality (F_Pat 58.92 vs. 56.35) and source-grounded factuality (F_Src 66.34 vs. 64.96) than a Plan-then-Execute agent given the same chunking, retrieval and generation tools. It also beats a ReAct agent with the same tools (40.28 / 55.98 / 64.85).

### Claim Source
Table 5, page 27 (Appendix G.2)

### Metric
SCALE NLI-based Coverage, F_Pat and F_Src (0-100, higher is better), averaged over the 500 test pairs; the paper reports no seeds, standard deviations or confidence intervals

### Comparison
LogicTree-RAG (Qwen3-80B) vs. ReAct and Plan-then-Execute agents with the same Qwen3-80B backbone and the same tools, where only the logic-tree orchestration is replaced. Table 1 (page 7) gives single-call and COPGEN baselines for context.

### Falsification Criterion
On the Pap2Pat test set, the same-tool Plan-then-Execute or ReAct agent matches or exceeds LogicTree-RAG on coverage, F_Pat or F_Src, or the gaps are within run-to-run variation across repeated generations.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x233 at 0x1CBE0056540>

### Image Kind
table

### Caption
Table 5: Performance comparison of LogicTree-RAG against agentic baselines for patent drafting.

### Arxiv Url
https://arxiv.org/abs/2609.30943

### Openreview Url
https://openreview.net/forum?id=M9Gxp6XTlc

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.30943

###  Split
train

---

## Paper 787
### Arxiv Id
2609.31363

### Title
Brenier Meets Adversarial Training: Optimal Transport Geometry for Robust Learning

### Authors
['alireza abdollahpour', 'Ehsan Sharifian', 'Buse Şen', 'Marco Cuturi', 'Daniel Kuhn']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Penalty-based Wasserstein distributionally robust optimization (DRO) trains a model against an adversary that may move each training sample anywhere but pays lambda times the squared transport distance. For neural-network losses with a realistic (small) lambda, the adversary's per-sample maximization is nonconvex, and standard adversarial training solves it by independent per-sample gradient ascent (particle ascent, PA). The paper shows that the optimal adversarial transport map must be cyclically monotone (as in Brenier's theorem), that PA violates this in two or more dimensions and so wastes transport cost, and proposes two adversaries that enforce the property. The question is whether a better-structured adversary actually gives more robust models under distribution shift.

### Method
MPA (multi-start particle ascent) runs R rounds of K parallel gradient-ascent steps on the adversarial samples of a batch. Before each round and once at the end, it reassigns each empirical sample to whichever adversarial sample in the batch pool gives the highest value of f(theta, z) - lambda * ||z - z_hat||^2. This makes the batch map assignment-stationary and therefore cyclically monotone. ICNN-DRO instead parameterizes the adversarial map as T_omega = grad psi_omega, where psi_omega is an input-convex neural network (softplus activations, exponentiated positive weights, a PSD quadratic term only in the final layer, initialized near the identity). The map is cyclically monotone by construction. Training alternates K ascent steps on omega with one descent step on the model parameters theta, evaluated at z_i = T_omega(z_hat_i).

Robust control setup (Sec. 6.3, App. F.3): CartPole with uncertain pole mass and half-length z = (m_p, l) in [0.05, 0.2] x [0.25, 0.75], with training anchors sampled uniformly. The distance is width-normalized and lambda = 1. The loss is the negative expected return, and the adversary differentiates it through the unrolled dynamics using a straight-through estimator for actions and a smooth survival function for termination (beta = 20, tau = 1). The policy is trained with PPO (MLP actor and critic, SGD with Nesterov momentum 0.9) for 100 epochs. Each iteration uses B = 64 nominal anchors plus one adversarial counterpart each, so 128 environments. MPA uses R = 3 rounds of K = 15 steps. Every method is evaluated by 1,000 deterministic rollouts with horizon H = 1,000 on the original physics and on six shifted variants: Light, Long and Soft Gravity (easier), and Heavy, Short and Strong Gravity (harder, outside the training box).

### Claim
On robust CartPole with lambda = 1, ICNN-DRO has a higher mean episode length than every baseline on all 7 physics variants, including the strongest baseline WFR (Original 829.3 ± 6.6 vs 435.0 ± 6.8; Heavy 725.2 ± 7.7 vs 337.5 ± 4.1; Short 561.7 ± 6.4 vs 276.2 ± 2.0; Strong Gravity 472.5 ± 7.6 vs 287.3 ± 2.8). Also, MPA beats standard particle ascent PA on all 7 variants (e.g., Original 570.3 ± 8.4 vs 342.4 ± 5.4).

### Claim Source
Table 2, panel (c) lambda = 1.0 (Appendix F.3), page 37; same numbers as Figure 3 in the main text (page 10)

### Metric
Mean episode length (higher is better, capped at 1,000) over 1,000 deterministic rollouts; ± is the standard error over rollouts of one trained policy, not over training seeds.

### Comparison
ICNN-DRO and MPA (proposed) vs ERM, PA, RO, WFR, SDRO and NN-DRO (an MLP map trained the same way as ICNN-DRO and matched in depth and width, but not constrained to be cyclically monotone). All use the same PPO training, lambda and evaluation protocol.

### Falsification Criterion
Retraining with the paper's setup at lambda = 1, ICNN-DRO's mean episode length is not higher than WFR's (and NN-DRO's) by clearly more than a few standard errors on the original physics and on the Heavy, Short and Strong Gravity variants. Or MPA does not clearly beat PA on the original physics.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1211x1116 at 0x1CBE00565A0>

### Image Kind
table

### Caption
Table 2: Mean episode length ± standard error over 1,000 deterministic rollouts across different λ. Panel (a) reports λ = 0.1; panel (b) reports λ = 0.5 and panel (c) reports λ = 1. The leftmost column corresponds to the original training configuration, the middle group to easier physics variants (Light, Long, Soft Gravity), and the right group to harder variants (Heavy, Short, Strong Gravity). Bold entries indicate the best result per column.

### Arxiv Url
https://arxiv.org/abs/2609.31363

### Openreview Url
https://openreview.net/forum?id=QzN8ycFg2x

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.31363

###  Split
train

---

## Paper 788
### Arxiv Id
2609.31458

### Title
Nonparametric In-Context Learning under Growing Geometric Complexity: Minimax Optimality and Local Geometry-Adaptivity of Transformers

### Authors
['Jaehee Seo', 'Jisu Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Nonparametric in-context learning treats a transformer as an estimator: given a prompt of (X_i, Y_i) pairs and a query X_{n+1}, it predicts f at the query without updating its parameters. Existing theory covers Euclidean domains or a single manifold. Real data such as images and embeddings look more like unions of manifolds with different intrinsic dimensions, smoothness and sampling masses. The paper asks whether transformers can still reach the minimax rate under this kind of unknown, heterogeneous geometry. It also asks whether, in practice, a trained transformer can match an estimator that is told the local geometry.

### Method
Synthetic task (Appendix C): ambient dimension D = 64, context size n = 40,000, and K = 12 ellipsoidal sphere components, one for each (intrinsic dimension d, Hölder smoothness alpha) in {2,4,6,8} x {0.75,1.5,3}, with unequal mixture masses (0.02 to 0.20), density tilts, and shrinking uniform-ball covariate noise. Each task draws a random ridge-plus-bump function per component. Responses carry uniform noise with variance 0.01. The test target is the noiseless latent value f(X*_{n+1}) on 2,000 fixed test prompts.

Learned model: a 'softmax workspace' transformer with 286,401 parameters (width 64, 4 blocks, 4 heads, 32 learned workspace tokens that cross-attend to all 40,000 context tokens, tanh readout). It is trained from scratch with AdamW (lr 3e-4, cosine schedule, effective batch 25), one pass over Gamma pretraining prompts, for Gamma in {100k, 200k, 500k, 1M}, with seed 0. Baseline: LP-CV, a local-polynomial estimator given oracle information about the query's component (d_k, alpha_k, mixture mass and true tangent basis), with its bandwidth multiplier tuned per (d, alpha) stratum on 1,200 separate validation prompts.

### Claim
On the 12-component heterogeneous manifold-mixture task (D=64, n=40,000), the trained softmax workspace transformer at Gamma = 1,000,000 pretraining prompts reaches latent-target test MSE 0.505e-3 [0.472, 0.540], below the geometry-informed oracle LP-CV at 0.690e-3 [0.645, 0.739]: a paired risk ratio of 0.733 [0.686, 0.782]. At Gamma = 500,000 the ratio is 0.780 [0.727, 0.837].

### Claim Source
Table 1 (Appendix C.5), page 19

### Metric
Mean squared error against the latent target f(X*), in units of 1e-3; lower is better. Brackets are 95% percentile-bootstrap intervals over the 2,000 test prompts (paired for the ratio). These intervals do not cover training-seed or bandwidth-selection variance; only one training seed was run.

### Comparison
Softmax workspace transformer (trained at Gamma = 100k/200k/500k/1M) vs. LP-CV local-polynomial estimator with oracle dimension, smoothness, mixture mass and tangent basis, on the same 2,000 test prompts

### Falsification Criterion
A re-trained transformer at Gamma = 1M (or 500k), using the specified architecture and data generator, does not have a transformer/LP-CV MSE ratio below 1 on the shared test prompts. Equivalently, its paired bootstrap interval includes or exceeds 1. The claim is also falsified if retraining with other seeds puts the ratio at or above 1.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x438 at 0x1CBE0056750>

### Image Kind
table

### Caption
Table 1: Latent-target test MSE in units of 10^-3 and risk relative to geometry-informed LP-CV on the same 2,000 prompts. Brackets give 95% percentile-bootstrap intervals; risk-ratio intervals use paired resampling. LP-CV has MSE 0.690 [0.645, 0.739] in the same units at every budget.

### Arxiv Url
https://arxiv.org/abs/2609.31458

### Openreview Url
https://openreview.net/forum?id=0re6u4E4X8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.31458

###  Split
train

---

## Paper 789
### Arxiv Id
2609.31780

### Title
Panoptic Scene Program Diffusion Transformer

### Authors
['Chika Maduabuchi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Modern text-to-image diffusion models produce realistic images but still fail on compositional prompts: they get counts wrong, attach attributes to the wrong object, swap subject and object in relations, and drop details in long prompts. Existing fixes either inject fixed structure (boxes, layouts, scene graphs) as an external condition, or steer a pretrained model at inference time. The paper asks whether making an explicit, instance-indexed scene representation part of the generative state itself improves compositional faithfulness.

### Method
PSP-DiT models the joint distribution p(z, s | y) of an image latent z (from a representation autoencoder, RAE) and a 'panoptic scene program' latent s, given a prompt y. The program has one token per object instance (up to 16), relation edge (up to 32), cardinality group (up to 8) and scene-context slot (8). A frozen parser turns the prompt into an initial program, and the program latent is initialized as noise around that prior. A coupled DiT runs within-stream self-attention for image tokens and program tokens, followed by bidirectional cross-attention between the streams, so both latents are denoised jointly over 50 sampling steps. Heads predict per-instance ownership maps over the latent grid and coarse depth ordering.

Training adds program-denoising, ownership/depth grounding, instance-to-region alignment and cycle-consistency losses (a frozen recognizer parses the predicted image back into a program) to the image denoising loss. Weights are lambda_prog=1, lambda_pan=1, lambda_align=0.25, lambda_cycle=0.5, lambda_D=0.1. The matched baseline Ours-FlatText uses the same RAE, backbone, image-caption data, optimizer (AdamW, lr 1e-4, cosine), 1.2M steps at 512px for the 1B model and the same 50-step sampler, but conditions only on flat text tokens and has no program stream. Evaluation uses GenEval 2 (Rewritten prompts, 4 fixed seeds, 4 images per prompt, no best-of-N), SANEval-Simple, PSG-Score and DetailMaster Avg.

### Claim
At 1B backbone size and 512px, under matched data, training budget and 50-step sampling, PSP-DiT beats the flat-text baseline Ours-FlatText on all four compositional benchmarks: GenEval 2 (Rewritten) 38.2 vs. 32.8, SANEval-Simple 73.6 vs. 65.9, PSG-Score 0.73 vs. 0.65, DetailMaster Avg. 72.4 vs. 66.8; the gain also holds at 0.5B/512px (GenEval 2 33.6 vs. 28.9, SANEval 68.4 vs. 61.7, DetailMaster 67.9 vs. 63.2).

### Claim Source
Table 1, panels (a) and (d), page 7

### Metric
GenEval 2 Rewritten prompt-level correctness x100, SANEval-Simple averaged score x100, PSG-Score in [0,1], DetailMaster mean of 8 task accuracies; all higher is better. No ± reported (single training run per model; the paper calls these deterministic benchmark scores).

### Comparison
PSP-DiT vs. Ours-FlatText (same backbone, RAE, training data, optimization schedule and inference recipe, without the scene-program latent), at 0.5B, 1B and 3B backbone sizes

### Falsification Criterion
A matched re-implementation (same backbone, data and step budget for both arms) in which PSP-DiT's GenEval 2 gain over the flat-text baseline is under about 2 points, or in which it fails to improve SANEval-Simple and DetailMaster, or in which the gap is within the spread across training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x811 at 0x1CBE0056870>

### Image Kind
table

### Caption
Table 1: Main quantitative evidence. Panel (a) reports the main compositional benchmark comparison; panel (b) checks image quality and prompt alignment; panel (c) breaks down gains by compositional skill; panel (d) tests scaling and resolution robustness; and panel (e) reports efficiency for the matched 1B setting. GE2 denotes GenEval 2 on the Rewritten prompt set reported on a x100 scale, SANE denotes SANEval-Simple on a x100 scale, DM denotes DetailMaster Avg., IR denotes ImageReward, and Pref. denotes human preference win rate. All panels use the unified evaluation pipeline described in Section 4.1. Human preference denotes model-specific win rates against the sampled opponent pool; values are not complementary head-to-head percentages.

### Arxiv Url
https://arxiv.org/abs/2609.31780

### Openreview Url
https://openreview.net/forum?id=fagdsZ9hps

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.31780

###  Split
train

---

## Paper 790
### Arxiv Id
2609.31823

### Title
SynDORBench: Evaluating LVLM Perceptual Robustness Under Physically Constrained Visibility Conditions

### Authors
['Jeremy S G Yee', 'Daniel Zhengkui Wang', 'Zhiyuan Zhang', 'Avinash Anand', 'Timothy Liu', 'Benedict Chan', 'Aik B Ng', 'Simon See']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
harder

### Background
LVLM benchmarks such as MMBench, MMMU and SEED-Bench mostly use well-lit, high-resolution images, so they say little about how far away, or in how little light, a model can still see a person. Fixed-camera practice uses the DORI standard (BS EN 62676-4), which sets the minimum pixel density (px/m) a human needs to detect, observe, recognize or identify a person. The paper builds a synthetic benchmark calibrated to those pixel densities to measure where LVLM perception breaks down and how it compares with a conventional object detector.

### Method
Images are rendered in Blender with a simulated 1080p, 1/2.8" sensor, 2.8 mm lens, f/1.4 camera. Using the pinhole model, the midpoints between DORI zones (187.5, 93.8, 43.8 px/m) give camera distances of 5.4 m, 10.8 m and 23.0 m. A single SMPL-X human (SMPLitex textures, 8 BABEL-derived action poses) is placed in one of three outdoor scenes (desert, field, wharf), with 8 azimuths x 4 elevations, four lighting conditions (morning, noon, evening, midnight) and a night-vision ISP variant of low-light renders. For night and night-vision images, presence labels are replaced by 'discernibility' labels predicted by an RF+XGBoost ensemble trained on 2,000 human annotations, so a rendered but invisible person counts as absent. The benchmark has 54,864 QA pairs.

For human-presence classification (HPC), each LVLM gets the prompt "Respond only with 1 or 0. Respond with 1 if a person is visible in the image, and 0 if not. Is there a person visible in the image?". Sixteen open LVLMs (<=8B), GPT-4o-mini and YOLO11x are evaluated zero-shot. Accuracy and macro-F1 are reported per distance, averaged over the other factors (lighting, viewpoint, scene, pose).

### Claim
On SynDORBench human-presence classification at the 23.0 m DORI distance (43.8 px/m), zero-shot LVLMs beat YOLO11x by large margins: gemma-3n-E2B-it 88.87% accuracy / 72.12 macro-F1 and Qwen2.5-VL-7B-Instruct 80.24% / 64.99, vs. YOLO11x 50.29% / 42.98.

### Claim Source
Table 3, page 9 (lighting-stratified breakdown in Table 7 and Figure 3, Appendix A.5.2, pages 18-19)

### Metric
Accuracy (%) and macro-F1 (%) on binary presence classification, higher is better; single evaluation run, no error bars or seeds reported

### Comparison
Zero-shot LVLMs (best: gemma-3n-E2B-it; widely used: Qwen2.5-VL-7B-Instruct) vs. the YOLO11x detector on the same 23.0 m images, averaged over lighting, viewpoint, scene and pose

### Falsification Criterion
On the 23.0 m split, YOLO11x reaches accuracy within ~10 points of gemma-3n-E2B-it or Qwen2.5-VL-7B-Instruct, or macro-F1 within ~10 points, i.e. the >30-point accuracy gap does not reappear.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x708 at 0x1CBE00568D0>

### Image Kind
table

### Caption
Table 3: Performance degradation across DORI-calibrated distances for presence classification, with accuracy (Acc) and macro-F1 (F1) reported. Best scores are in bold.

### Arxiv Url
https://arxiv.org/abs/2609.31823

### Openreview Url
https://openreview.net/forum?id=eJbJ4kjbfA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.31823

###  Split
train

---
