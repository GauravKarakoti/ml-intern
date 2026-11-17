# NeurIPS 2026 Papers — Batch 62

## Paper 611
### Arxiv Id
2606.07239

### Title
Generative Molecular Morphing for Flexible-Size Design via Unbalanced Optimal Transport

### Authors
['Malte Franke', 'Stefan P. Schmid', 'Žarko Ivković', 'Kjell Jorner', 'Andreas Krause']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Diffusion and flow-based generative models for 3D molecules fix the number of atoms before generation begins: the atom count is drawn from the training-set empirical distribution and then held constant along the trajectory. Because many molecular properties (lipophilicity, drug-likeness, molecular weight) are tightly coupled to molecular size, fixing the size first prevents the model from learning the joint distribution of size and property, and makes it impossible to target property values whose natural molecule sizes were never seen in training. It also blocks tasks where the starting structure is given, such as growing a molecule out of a fixed scaffold.

### Method
Morph models molecule generation as a jump-flow process on geometric graphs: continuous 3D positions evolve under a flow-matching ODE while a continuous-time Markov chain performs discrete jumps that insert nodes, delete nodes, and substitute atom and bond types. The state space is the disjoint union over atom counts n up to n_max, quotiented by SE(3) x S_n, so the number of nodes can both grow and shrink during sampling. Training uses Conditional Generator Matching: a network regresses the conditional velocity and the conditional jump rates along paths between paired endpoints (g0, g1).

To define those paths when the prior graph and the data graph have different sizes, the authors align them with unbalanced optimal transport. Edge-edit costs are set to zero and the node matching is lifted to an (n0+n1)x(n0+n1) assignment problem with slack rows/columns priced by w_del and w_ins, solved exactly with the Hungarian algorithm and then rotationally aligned with Kabsch. The resulting assignment partitions nodes into matched (Gaussian interpolation of positions, scheduled type substitution), inserted (sampled insertion time, position drawn around the target with shrinking variance, new node and its edges sampled from a per-node Gaussian mixture model), and deleted (sampled deletion time, attributes frozen at the prior until removal). For the claim below, a size- and property-conditioned model is trained on QM9 with RDKit-computed logP as the conditioning value; the prior atom count n0 is drawn uniformly rather than from the data, so the sampler must itself move to the atom count appropriate for the requested logP.

### Claim
A logP-conditioned Morph trained on QM9 hits the requested logP with MAE at most 0.292 and validity at least 0.949 for targets in the well-supported range logP in {-1, 0, 1, 2, 3} (e.g. logP=0: MAE 0.257, validity 0.968), while degrading at the distribution edges: logP=-4 gives MAE 1.495 at validity 0.825 and logP=4 gives MAE 0.659 at validity 0.788.

### Claim Source
Table 8, page 19 (appendix B.4); the corresponding joint plots are Figure 4, page 8

### Metric
MAE between the RDKit-computed logP of generated molecules and the conditioning value (lower is better), plus RDKit-sanitization validity, uniqueness, novelty and atom/molecule stability. 10k samples per conditioning value. The paper never defines the +/- in Table 8: it appears only on mu_logP, the caption and text say nothing about seeds for this experiment, and its magnitude is consistent with the per-sample spread of logP over the 10k generated molecules rather than a seed std. MAE and validity themselves are single numbers with no error bars and no stated seed count.

### Comparison
Morph conditioned on each logP target vs. the requested target value, across well-supported targets (-1 to 3) and low-support/out-of-distribution targets (-4 and 4). No competing generative model is run: the paper argues fixed-size models cannot perform this task because their atom count is drawn from the training distribution in advance.

### Falsification Criterion
Retraining Morph as described and sampling 10k molecules per logP target yields in-distribution MAE substantially above ~0.3 (say above 0.5) or validity below ~0.9 for targets in {-1, 0, 1, 2, 3}; or the reported edge degradation does not appear, i.e. logP=-4 reaches an MAE comparable to the in-distribution targets rather than ~1.5.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x391 at 0x1CBD1F9A900>

### Image Kind
table

### Caption
Table 8: Generative-model quality and property targeting metrics for property conditioning on logP based on 10k samples per conditioning.

### Arxiv Url
https://arxiv.org/abs/2606.07239

### Openreview Url
https://openreview.net/forum?id=rwMvFzZS3v

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.07239

###  Split
train

---

## Paper 612
### Arxiv Id
2606.07514

### Title
UniSHARP: Universal Sharp Monocular View Synthesis

### Authors
['Meixi Song', 'Dizhe Zhang', 'Ruiyang Zhang', 'Bo Du', 'Ming-Hsuan Yang', 'Lu Qi']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Feedforward monocular 3D Gaussian Splatting methods such as SHARP and Flash3D predict a renderable Gaussian scene from a single image in under a second, but they are trained on narrow-FoV perspective photos and assume a pinhole camera, so they cannot take wide-FoV, fisheye or 360-degree equirectangular panoramas directly. Workarounds such as splitting a panorama into cubemap faces produce seams. Many real capture devices (robots, AR/VR, 360 cameras) use these non-pinhole lenses, so a single model that does single-image novel view synthesis for any camera type would be useful.

### Method
UniSHARP replaces SHARP's image-plane Gaussian parameterization with a ray-distance one inspired by UniK3D: every pixel has a predicted unit ray r_p and radial distance d_p, and Gaussians are placed at d_p r_p. A UniK3D ViT-L encoder (pretrained) predicts rays and two radial-distance layers; two layers of 'Geometry Anchored Gaussians' are initialized on the native-resolution ray grid (visible surface plus a second layer for disocclusions), and a Gaussian decoder fusing 2D semantic and 3D ray-based features predicts 14-channel residuals (offsets, inverse distance, scale, rotation, color, opacity). For panoramas, the second layer is randomly dropped during training with a latitude-dependent probability. Loss = L1 color + opacity BCE + perceptual loss + source/rendered-target inverse-depth L1 + TV, floater-suppression and multi-scale Sobel depth regularizers. One model is trained on a mixture of perspective (RealEstate10K, DL3DV, WildRGB-D), wide-FoV (OmniRooms-Wide), fisheye (ScanNet++) and panoramic (HM3D, OmniRooms) data, with UniK3D pseudo-depth where ground-truth depth is missing; Adam, 10^6 iterations, 8 H20 GPUs.

Evaluation uses a single-source, multi-target protocol: the first frame of each predefined evaluation group is the source and subsequent valid frames are targets, with pairs filtered to source-target overlap > 60%, camera distance < 0.5 m and index gap < 10. PSNR, SSIM (RGB, 11x11 Gaussian window) and LPIPS (AlexNet) are computed on valid pixels, averaged over targets then sequences. For panoramas (equirectangular), the baselines PanoDreamer (optimization-based single-image-to-360 with diffusion + 3DGS) and Matrix3D (diffusion-based) are run with official checkpoints and defaults on the same source-target pairs. Replica is out-of-domain (not in training); HM3D's evaluation split is held out from HM3D training data.

### Claim
On single-image panoramic novel view synthesis, UniSHARP beats the strongest baseline Matrix3D on HM3D (PSNR 29.244 vs 23.398, LPIPS 0.065 vs 0.114) and on the out-of-domain Replica dataset (PSNR 30.182 vs 25.379, LPIPS 0.038 vs 0.069), evaluated on the same source-target pairs.

### Claim Source
Table 3, page 8

### Metric
PSNR (dB, higher is better), SSIM (higher is better), LPIPS-Alex (lower is better), averaged over target views then sequences; single numbers, no seeds or error bars reported

### Comparison
UniSHARP vs. PanoDreamer and Matrix3D on HM3D, OmniRooms and Replica equirectangular panoramas

### Falsification Criterion
With the same evaluation protocol (overlap > 60%, distance < 0.5 m, index gap < 10, first frame as source), UniSHARP's PSNR advantage over Matrix3D on HM3D or Replica shrinks to below about 1 dB, or Matrix3D matches or beats UniSHARP on LPIPS.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x263 at 0x1CBD1F9AA80>

### Image Kind
table

### Caption
Table 3: Quantitative comparison on panoramic novel view synthesis. Results are reported on real and simulated ERP datasets using PSNR↑, SSIM↑, and LPIPS↓; best results are shown in red.

### Arxiv Url
https://arxiv.org/abs/2606.07514

### Openreview Url
https://openreview.net/forum?id=xulkH6QbPb

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.07514

###  Split
train

---

## Paper 613
### Arxiv Id
2606.07890

### Title
Partially Performative Prediction

### Authors
['Jaewook Lee', 'Tijana Zrnic']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Performative prediction studies settings where deploying a predictive model changes the data distribution it will later be evaluated on, as when credit applicants change their features in response to a scoring rule. Classical treatments make this shift purely endogenous: the population depends only on the deployed model. Real distributions also drift for exogenous reasons the learner does not control. This paper models the data at round t as a mixture D_t(theta) = (1 - alpha_t) D(theta) + alpha_t P_t of a performative component and a time-varying exogenous component P_t. It asks how retraining algorithms behave when the target (the performatively stable point theta_t^PS) moves over time.

### Method
The authors define performative stability regret, the sum over t of PR_t(theta_t) - PR_t(theta_t^PS), and bound it for repeated risk minimization (RRM), repeated gradient descent and greedy/lazy SGD. The bounds have the form O(1 + sum_t Delta_t^PS), where the path length Delta_t^PS is driven by alpha_t * W1(P_t, P_{t+1}). The prediction is that when P_t drifts randomly, faster-decaying alpha_t gives smaller regret. When P_t is fixed, the path length is zero, and a larger alpha_t only weakens performativity and so should give smaller regret.

Experiment (Section 6, Appendix G.1): credit default data (actionable-recourse version, 17 standardized features). The loss is regularized logistic loss with lambda = 1 over the unit l2 ball. Features follow a Gaussian N(m, Sigma) fitted to 1500 signed points, and strategic response gives D(theta) = N(A theta + m, Sigma) with A = 0.1 * diag(p_mod), where the last 11 coordinates are modifiable. The exogenous component is P_t = N(m_t, Sigma), with m_t either drawn i.i.d. from the unit ball each round ('random') or drawn once and held fixed ('stationary'). The schedules compared are alpha_t = 1 and alpha_t = t^-b for b in {0.25, 0.5, 1, 2}. T = 2000 for RRM and 1000 for lazy SGD (r = 1, averaged over 10 runs). theta_t^PS is computed by a bilevel fixed-point iteration (20 outer steps, 60 inner steps of size 0.2, 512 MC samples), and risks are evaluated with 16384 common random samples.

### Claim
In the credit-scoring simulation with a randomly drifting exogenous component, RRM's stability regret is ordered by how fast alpha_t decays. At T = 2000 (log T of about 7.6), log Reg_T^PS is roughly 5.7 for alpha_t = 1 (near-linear growth), 2.8 for t^-0.25, 0.7 for t^-0.5 and about -0.15 for t^-1 (flat). With a stationary exogenous component the order reverses: alpha_t = 1 gives the lowest regret (log Reg of about -0.58) and t^-2 the highest (about -0.475).

### Claim Source
Figure 1, page 11 (per-algorithm versions in Figures 2-3, page 38)

### Metric
log of cumulative performative stability regret Reg_T^PS (lower is better), plotted against log T. No error bars are shown. RRM is deterministic given the sampled m_t, and the lazy SGD curves are means over 10 runs with no spread reported.

### Comparison
RRM (and lazy SGD) under the alpha_t schedules 1, t^-0.25, t^-0.5, t^-1 and t^-2, with random vs. stationary exogenous P_t

### Falsification Criterion
With random P_t, RRM regret is not monotonically smaller for faster-decaying alpha_t (e.g. alpha_t = t^-1 does not end well below t^-0.5, or alpha_t = 1 does not grow roughly linearly in T). Or, with stationary P_t, alpha_t = 1 does not give the lowest RRM regret.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1388x911 at 0x1CBD1F9ABA0>

### Image Kind
figure

### Caption
Figure 1: Performative stability regret of A_RRM (left) and A_SGD-lazy with r = 1 (right) in the credit scoring experiment, for varying alpha_t. We consider a randomly varying (top) and a stationary (bottom) exogenous component P_t.

### Arxiv Url
https://arxiv.org/abs/2606.07890

### Openreview Url
https://openreview.net/forum?id=OJ3tHPcSRq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.07890

###  Split
train

---

## Paper 614
### Arxiv Id
2606.08340

### Title
Benchmarking Open-Ended Multi-Agent Coordination in Language Agents

### Authors
['Kale-ab Tessera', 'Andras Szecsenyi', 'Cameron Barker', 'Alexander Rutherford', 'Davide Paglieri', 'Aidan Scannell', 'Henry Gouk', 'Elliot Crowley', 'Tim Rocktäschel', 'Amos Storkey']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
LLM agents are increasingly expected to work alongside other agents over long horizons, but most agent benchmarks test single agents, short interactions, or rigidly structured multi-agent tasks. ALEM is a JAX benchmark built on Craftax-Coop dynamics (a procedurally generated survival/crafting world). Each episode it samples coordination tasks (synchronous joint actions, timed handovers), soft role specialisation and an explicit communication channel, and a single scalar alpha sets coordination difficulty. With the benchmark, the authors ask whether zero-shot LLM teams can coordinate and which harness components (communication, scratchpad memory, reasoning) make coordination possible.

### Method
Homogeneous teams of LLM agents (the prompts describe 3-agent tasks) play ALEM on the Hard setting (alpha = 0.9) through a text interface. At every step, each agent gets the game rules, a text rendering of its local observation, the last eight observations and actions, teammate messages, its private scratchpad, the visible coordination constraints, and the legal actions. It must return a structured response with exactly one action, plus optional reasoning, a broadcast message and a scratchpad update. Rewards are normalised per category: Base% (ordinary achievements and health) and Coord.% (27 coordination achievements), each a percentage of the maximum achievable reward, averaged over agents.

In the ablation, the default harness (communication, scratchpad memory and reasoning all on) is compared with the same harness with the broadcast communication channel removed. Everything else stays the same: Gemma-4-31B-it served with vLLM, reasoning enabled, Hard difficulty, 20 seeds. Results are cross-seed means with 95% stratified bootstrap CIs (rliable). The same ablation was also run on Gemini-3.1-Pro-High (10 seeds, API).

### Claim
On ALEM Hard (alpha = 0.9), removing inter-agent communication from Gemma-4-31B-it teams cuts coordination reward from 8.8% (95% CI 6.9-10.9) to 3.8% (CI roughly 2.5-5.2) of the maximum, with non-overlapping CIs, while Base% does not fall (7.3% -> 8.3%).

### Claim Source
Figure 5(b), page 8 (baseline CI from Table 1, page 6)

### Metric
Coord.%: coordination reward as a % of the maximum achievable (higher is better). Error bars are 95% stratified bootstrap CIs over 20 seeds. Base% is reported alongside.

### Comparison
Gemma-4-31B-it, default harness (communication + memory + reasoning) vs. the same harness without communication, both on Hard. Secondary: the same ablation on Gemini-3.1-Pro-High (17.5 -> 5.3 Coord.%).

### Falsification Criterion
Over 20 seeds on Hard with Gemma-4-31B-it, the no-communication Coord.% has a 95% CI that overlaps the full-harness CI, or the drop is much smaller than the reported ~5 points (e.g. under 2 points).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1116x677 at 0x1CBD1F9AC90>

### Image Kind
figure

### Caption
Figure 5: Harness and team-composition ablations on Hard. Left: we ablate communication, scratchpad memory, and reasoning for Gemini-3.1-Pro-High and Gemma-4-31B-it. Bars show Coord.% and Base%, each normalised by the maximum achievable reward in that category, with 95% bootstrap confidence intervals. Right: we compare heterogeneous teams against their constituent homogeneous baselines. Bars show mean Total% with 95% stratified bootstrap confidence intervals; the dashed line marks the average homogeneous-team baseline, and the text annotation reports the difference relative to that baseline.

### Arxiv Url
https://arxiv.org/abs/2606.08340

### Openreview Url
https://openreview.net/forum?id=GjoyYpGTqL

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.08340

###  Split
train

---

## Paper 615
### Arxiv Id
2606.08493

### Title
Querying Counterfactuals on Tissue Graphs with Supervised Disentanglement

### Authors
['Abdul Moeed', 'Stefan Schrod', 'Martin Rohbeck', 'Marc J Bonder', 'Pavlo Lutsik', 'Oliver Stegle', 'Daniel Dimitrov']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Single-cell perturbation models (scGen, CPA, optimal-transport and flow-matching methods) predict how cells respond to a stimulus that is applied uniformly and treat cells as independent. In tissue, a cell's expression also depends on its spatial neighbors, so a natural question is what a cell would express if its neighbors were different or changed their own expression. Spatial transcriptomics makes this measurable, and recent spatially-informed methods (MintFlow, Concert, SpatialProp) each address one specific kind of neighborhood intervention. This paper formalizes 'tissue graph counterfactuals' as edge perturbations (rewiring a cell's neighbors) and node perturbations (changing neighbors' expression) and proposes a model for both.

### Method
Cellina is a VAE with a negative-binomial decoder p(x | z, s) over two latents: an intrinsic z from an MLP encoder on the cell's own counts, and a spatial s from an MLP encoder on the Gaussian-kernel-weighted, degree-normalized average of neighbors' log-normalized expression (no self term). Supervised disentanglement anchors z to cell type with a classifier loss and adversarially removes spatial-domain information from z with a discriminator trained in alternating steps. Cellina-GAT replaces the fixed neighbor aggregator with a multi-layer GATv2 over the cell's local subgraph (no self-loops) and adds a contrastive loss on s that uses spatial neighbors as positives and cells from other domains as negatives.

Perturb-FISH task (node perturbation): human melanoma xenograft from Binan et al. (2025) with in situ CRISPR knockouts of NF-kB-pathway genes in cancer cells; 154,111 cells, 154 genes kept, 9 knockouts with measurable effects. During training, T cells whose neighbors include perturbed cancer cells are held out. At inference, 6,000 control T cells are sampled, the expression of their neighbors is set to the per-gene mean of a given KO cancer population, and the predicted T-cell expression is compared with the held-out T cells that actually neighbor that KO. Because most of the response is a shared shift common to all KOs, the average perturbation shift is subtracted from both predicted and observed log fold-changes ('KO-specific' score). The main metric is Pearson r between predicted and observed KO-specific log fold-changes of the top DE genes, averaged over the 9 KOs, repeated over 5 seeds.

### Claim
On the in vivo Perturb-FISH melanoma xenograft, predicting how control T cells respond when their neighbors take on a knockout cancer profile, Cellina-GAT reaches a KO-specific Pearson r of 0.40 ± 0.07 and Cellina 0.33 ± 0.08, versus 0.16 ± 0.06 for SpatialProp and 0.06 ± 0.06 for a mean-shift baseline.

### Claim Source
Table 3, page 8 (extended in Table A6, page 35)

### Metric
Pearson r between predicted and observed KO-specific log fold-changes (average perturbation shift removed), higher is better; mean over 9 KOs, ± is std over 5 random seeds. Signed precision, E-distance and RMSE of logFC also reported.

### Comparison
Cellina and Cellina-GAT vs. SpatialProp (spatial GNN for neighbor perturbation) and a mean-shift baseline, all under the same node-perturbation protocol

### Falsification Criterion
Re-running the Perturb-FISH node-perturbation evaluation over 5 seeds, Cellina-GAT's (or Cellina's) mean KO-specific Pearson is not clearly above SpatialProp's, e.g. the gap is below about 0.1 or within one seed std.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x291 at 0x1CBD1F9ACC0>

### Image Kind
table

### Caption
Table 3: Node perturbation performance for the Perturb-FISH in vivo CRISPR KO dataset. KO-specific effect; mean over 9 KOs, ± std over 5 seeds. A Cellina variant (gray) is best on Pearson, Signed Precision and RMSE_LFC. Spatial competitors in orange.

### Arxiv Url
https://arxiv.org/abs/2606.08493

### Openreview Url
https://openreview.net/forum?id=YYY27OR76u

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.08493

###  Split
train

---

## Paper 616
### Arxiv Id
2606.09150

### Title
Ultra Flash: Scaling Real-Time Streaming Video Generation to High Resolutions

### Authors
['Luxury Lu', 'Jie Huang', 'Zihao Fan', 'Xiaoxiao Ma', 'Yuming Li', 'Siming Fu', 'Jun-hao Zhuang', 'Zeyue Xue', 'Haoran Li', 'haoyang huang', 'Nan Duan']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Autoregressive (causal, chunk-wise) video diffusion models such as Self Forcing and CausVid can stream text-to-video in real time on one GPU, but only at about 480P. Generating high-resolution video directly is too expensive. The usual fix is a cascade: generate at low resolution, then run a super-resolution (SR) model. When the low-resolution latents are upscaled by plain interpolation before the SR model, the result has aliasing and temporal incoherence, so the SR stage has to add a lot of noise to cover it up. That makes SR training and few-step distillation harder. This paper aims to make the cascade streamable at 1K and 2K resolution.

### Method
Ultra Flash cascades a low-resolution streaming generator (Self Forcing, 480P latents), a causal streaming latent upsampler, a generative SR model and a high-resolution decoder. The SR model is Wan2.1-T2V-1.3B with its input projection widened from c to 2c channels, and the new weights are zero-initialized. The upsampled LR latent is concatenated with the noise latent along the channel dimension. The model is trained with flow matching on LR-HR pairs made by an AIGC-oriented degradation pipeline, using condition noise injection and condition dropout. Inference uses multi-step ODE sampling with CFG.

The latent upsampler is a 'causal memory network': an input 3x3 conv followed by three stages. Each stage has N_b CausalMemBlocks (the current frame's features are concatenated with the previous frame's features, passed through three 3x3 convs with ReLU, plus a 1x1 skip), then PixelShuffle spatial upsampling and a channel-transition conv. For 1K output it upsamples 2x spatially in latent space. It is trained with MSE plus an optical-flow-warped temporal consistency loss (eWarp). Table 5 swaps this upsampler for bilinear or bicubic latent interpolation in front of the same multi-step SR model at 960x1664 and measures the quality of the SR output with CLIP-IQA+, MUSIQ and NIQE.

### Claim
At 960x1664 output, feeding the multi-step generative SR model latents from the 8-block causal memory upsampler instead of bicubic latent interpolation raises CLIP-IQA+ from 0.625 to 0.671 and MUSIQ from 69.1 to 72.4, and lowers NIQE from 4.65 to 4.18, while adding 8 ms of latency.

### Claim Source
Table 5, page 9

### Metric
CLIP-IQA+ (higher is better), MUSIQ (higher is better), NIQE (lower is better) on the SR output; no error bars, seeds or number of evaluation videos are reported

### Comparison
Causal memory upsampler (4 and 8 blocks) vs. bilinear and bicubic latent interpolation, with the same downstream multi-step SR model

### Falsification Criterion
With the same SR model and prompts, swapping bicubic latent interpolation for the trained causal memory upsampler gives no consistent improvement in CLIP-IQA+, MUSIQ and NIQE (e.g. a CLIP-IQA+ gain well under ~0.04 or a MUSIQ gain under ~3 points, or gains within the spread across prompts/seeds).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x247 at 0x1CBD1F9AE70>

### Image Kind
table

### Caption
Table 5: Ablation: upsampling strategy. Impact on downstream SR quality and latency overhead.

### Arxiv Url
https://arxiv.org/abs/2606.09150

### Openreview Url
https://openreview.net/forum?id=Mb3tl1Magj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.09150

###  Split
train

---

## Paper 617
### Arxiv Id
2606.09323

### Title
TRL-Bench: Standardizing Cross-Paradigm Representation-Level Evaluation of Tabular Encoders

### Authors
['Wei Pang', 'Xiangru Jian', 'Hehan Li', 'Zhixuan Yu', 'Jingxi Xue', 'Jinyang Li', 'Zhengyuan Dong', 'Xinjian Zhao', 'Hao Xu', 'Chao Zhang', 'Reynold Cheng', 'M. Tamer Özsu', 'Tianshu Yu']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Tabular encoders (generic text models run on serialized tables, table-pretrained transformers, column-centric models, self-supervised learners trained per table, and meta-pretrained priors such as TabPFN/TabICL) are usually evaluated inside their own end-to-end pipelines, with different predictors, fine-tuning budgets and task setups. That makes it unclear whether the representations themselves differ. TRL-Bench freezes each encoder, exports its row, column or table embeddings, and evaluates them with the same lightweight downstream heads, so models from different training paradigms can be compared directly.

### Method
TRL-RBench (row level) has two task types. Row prediction: 50 OpenML tables (from TabArena, OpenML-CC18, OpenML-CTR23) with 123 hand-curated target columns (77 classification, 46 regression). Each encoder sees only the non-target columns and produces one row embedding, which is reused to predict every target. Record linkage: 16 entity-matching datasets rewritten as labelled row pairs: 8 clean DeepMatcher (DM-C), 4 dirty DeepMatcher (DM-D) and 4 WDC Products sizes. The two row embeddings are concatenated and fed to a probe, with the original pair-disjoint splits.

Every supervised probe is trained twice on the frozen embeddings, once as a linear head and once as a one-hidden-layer MLP (hidden 256) with Adam, and the canonical score is the average of the two. Metrics: AUROC and macro-F1 averaged over classification targets; SGM_0.01 of nRMSE over regression targets (lower is better); binary F1 of the match class averaged over linkage datasets. Results are 5-seed means. Models include BERT, GTE, TABBIE, TUTA (transfer-based), TabICL, TabPFN (prior-based) and eight target-table learners (VIME, SCARF, DAE, TabBinning, SAINT, SubTab, TabTransformer, TransTab).

### Claim
Under identical frozen-embedding probes, TabICL row embeddings give the best row prediction of all 14 encoders (AUROC 0.816 ± .001 vs. next best 0.794; regression SGM 0.505 ± .001 vs. next best 0.556 ± .003), yet on clean record linkage (DM-C) TabICL reaches only F1 0.316 ± .011 against BERT's 0.418 ± .004.

### Claim Source
Table 3, page 8

### Metric
Row prediction: AUROC (higher better) averaged over 77 classification targets and SGM_0.01(nRMSE) (lower better) over 46 regression targets; clean linkage: binary match-class F1 (higher better) averaged over 8 DeepMatcher clean datasets. Each score is the average of a linear and an MLP probe; ± is the spread over 5 seeds (the paper does not say whether it is std or SE; probe-seed variation only, not variation across datasets).

### Comparison
TabICL vs. BERT (and the other 12 encoders: GTE, TABBIE, TUTA, TabPFN, VIME, SCARF, DAE, TabBinning, SAINT, SubTab, TabTransformer, TransTab) under the same probe protocol, on row prediction and on clean record linkage.

### Falsification Criterion
Refuted if, with the same protocol, TabICL's classification AUROC or regression SGM is not best among the encoders (e.g. BERT or VIME within seed spread of it), or if TabICL's DM-C linkage F1 matches or exceeds BERT's (gap of 0.10 F1 shrinking to within the seed spread).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x616 at 0x1CBD1F9AED0>

### Image Kind
table

### Caption
Table 3: Row-level results across four evaluation categories. Row prediction averages over 77 classification and 46 regression targets (TabTransformer: 63 targets due to categorical-feature requirement). SGM is SGM_0.01(nRMSE). Linkage columns report binary F1 (match class) on DM-C, DM-D, and WDC. See Appendix H for the convention. Rank columns aggregate ranks over individual targets (classification, regression) or datasets (linkage). Formula of metrics in Appendix H.

### Arxiv Url
https://arxiv.org/abs/2606.09323

### Openreview Url
https://openreview.net/forum?id=TkwRxfihFM

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.09323

###  Split
train

---

## Paper 618
### Arxiv Id
2606.09853

### Title
SynIB: Informational Bottleneck for Maximizing Synergy in Multimodal Learning

### Authors
['Konstantinos Kontras', 'Teodora Popordanoska', 'Thomas Strypsteen', 'Christos Chatzichristos', 'Matthew Blaschko', 'Maarten De Vos', 'Paul Liang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Multimodal models are meant to exploit synergy, meaning label information that is only available from the joint use of several modalities (for example an XOR of one bit from each modality). In practice, standard cross-entropy training of fusion models tends to rely on unimodal or redundant cues and does poorly on examples that need cross-modal reasoning. Existing fixes either change the architecture or rebalance how much each modality contributes. Neither targets synergy directly in the training objective.

### Method
SynIB adds a confidence penalty to the usual cross-entropy loss of a fusion model: L = CE(q(y|x1,x2), y) + λ Σ_i KL(q(·|x̃_i, x_¬i) || r), where r is a uniform reference (Bernoulli(0.5) for binary tasks) and x̃_i is modality i with some coordinates replaced by noise via x̃ = (1−M)⊙x + M⊙ε. Only the fusion logit is regularized. The model is pushed to be uncertain whenever one modality is corrupted, so it cannot stay confident by using one modality alone. The mask M is either random (each coordinate corrupted independently with probability π=0.5 on PID-XOR), learned (an inner loop of 20 Adam steps finds the smallest mask that breaks a unimodal head, and SynIB corrupts its complement), or an oracle that corrupts exactly the synergistic blocks.

PID-Controlled XOR (App. F.2): two 32-d modalities, each split into unique (6), redundant (6), synergistic (6) and noise (14) blocks. Each sample's binary label is carried by a single source drawn from the mixture (pU1, pU2, pR, pS) = (0.45, 0, 0.45, 0.10). For synergistic samples, bits b1 = b and b2 = b⊕y are sign-encoded through random projections into each modality's synergy block, so neither modality alone predicts y. 1800 training samples, 200 validation, 4000 test. Encoders are 2-layer MLPs (32→1024→1024), with unimodal heads (weight λ_uni = 1.0) and an MLP fusion head (2048→128→128→1). Training runs for 30 epochs over 3 seeds. Vanilla fusion is the same network trained without the KL term; App. A.1 gives λ = 10 for the learned-mask run.

### Claim
On PID-Controlled XOR with mixture (pU1, pU2, pR, pS) = (0.45, 0, 0.45, 0.10), vanilla fusion reaches only 0.50 test accuracy on synergistic examples (chance), while SynIB with learned masking reaches 0.89 (random masking 0.87, oracle 0.91), with U1 and R accuracy unchanged at 0.99.

### Claim Source
Figure 8, page 9 (also Figure 10 right, page 19, and Figure 9, page 14)

### Metric
Test accuracy restricted to synergistic-source examples (higher is better; chance = 0.50). Values are means over 3 seeds; the curves show mean ± standard error, but the annotated final test accuracies carry no numeric error.

### Comparison
SynIB (learned / random / oracle mask) vs. vanilla fusion (same architecture, cross-entropy only)

### Falsification Criterion
Retrained on this data and configuration, SynIB with learned (or random) masking fails to beat vanilla fusion's synergy-slice test accuracy by a clear margin (e.g., stays below about 0.70), or vanilla fusion itself reaches well above chance on the synergy slice.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1194x716 at 0x1CBD1F9AFC0>

### Image Kind
figure

### Caption
Figure 8: PID-XOR training dynamics across all four methods. Per-source training (solid) and validation (dashed) accuracy across 30 epochs, mean ± standard error over three seeds. Sources are colored by type: unique-to-modality-1 (U1, blue), redundant (R, green), and synergistic (S, red). Final synergy test accuracies (annotated per panel): 0.50 vanilla, 0.91 oracle, 0.87 random, 0.89 learned. PID mixture (pU1, pU2, pR, pS) = (0.45, 0, 0.45, 0.10). Vanilla fusion (left) fits U1 and R on both splits, but synergy validation stalls at chance while training accuracy climbs, the signature of memorization on the scarce synergistic examples. The three SynIB variants (M*, MRandom, MLearned) close this gap, lifting synergy validation accuracy without degrading U1 or R.

### Arxiv Url
https://arxiv.org/abs/2606.09853

### Openreview Url
https://openreview.net/forum?id=ed96r05m3R

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.09853

###  Split
train

---

## Paper 619
### Arxiv Id
2606.10078

### Title
Mult-DPO: Multinomial Direct Preference Optimization for Recommender Systems

### Authors
['Yaochen Zhu', 'Harald Steck', 'James McInerney', 'Aditya Sinha', 'Yinhan He', 'Nathan Kallus', 'Jundong Li']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM-based recommenders are often aligned to user preferences with DPO, which assumes one preferred and one dispreferred response per context. Recommendation feedback is set-wise instead: for a user context there are several positive items (liked, clicked) and many negative items (unobserved or rejected), and every positive should outrank every negative with no order within either set. Extending DPO to this setting through the Plackett-Luce model requires marginalizing over all orderings of the positives, which is exponential in the number of positives. Existing workarounds either use one positive per context (S-DPO, DMPO) or sum independent pairwise losses (LiPO-BT), which drops the joint set-wise structure.

### Method
Mult-DPO replaces the marginalized Plackett-Luce likelihood with a multinomial surrogate: the probability that k independent draws from the categorical distribution over candidates (weights w(e|x) = exp(reward)) hit each positive exactly once and no negative. With the DPO reparameterization w(e|x) ∝ (πθ(e|x)/πref(e|x))^β, the loss is L = -β Σ_{e∈positives} log(πθ(e|x)/πref(e|x)) + k log Σ_{e∈all candidates} (πθ(e|x)/πref(e|x))^β, i.e. each positive is contrasted against the same total candidate weight. The authors prove it upper-bounds the exact marginalized PL-DPO loss, with a gap of at most (k-1) log(1 + A/B), where A and B are the total positive and negative weights.

Experiments fine-tune Qwen2.5-0.5B-Instruct and Qwen2.5-3B-Instruct from the same SFT initialization and reference policy on Goodreads, MovieLens-10M (rating-5 items as positives, randomly sampled unrated items as negatives) and Reddit-V2 conversational recommendation (recommendations from different Reddit users on the same conversation pooled as multiple positives). All methods use AdamW with learning rate 1e-6; β is chosen per method on a validation set with 200 sampled candidates (β=0.005 is reported as optimal for Goodreads). Test NDCG@5/15/20 is computed against the full item catalog. Baselines: BigRec and D3 (SFT), vanilla DPO, DMPO, S-DPO, LiPO (BT).

### Claim
On Goodreads with the Qwen2.5-0.5B-Instruct backbone, Mult-DPO reaches full-catalog test NDCG@5/15/20 of 0.0947/0.1292/0.1406, above the strongest baseline LiPO (BT) at 0.0862/0.1198/0.1294 and above every SFT and DPO-style baseline (e.g. S-DPO 0.0762/0.1105/0.1192).

### Claim Source
Table 1, page 8

### Metric
NDCG@5, @15, @20 over the full item catalog (higher is better). Single run per method; the caption gives a standard error of 0.0020-0.0035 (presumably over test contexts), not a seed spread.

### Comparison
Mult-DPO vs. LiPO (BT), S-DPO, DMPO, vanilla DPO, BigRec and D3, all from the same Qwen2.5-0.5B-Instruct backbone and training protocol, each with its own validation-selected β

### Falsification Criterion
With matched backbone, data, negatives and per-method tuned β, LiPO (BT) or S-DPO matches or exceeds Mult-DPO on Goodreads NDCG@5/15/20, or Mult-DPO's lead over the best baseline shrinks to within about one standard error (~0.003).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x766 at 0x1CBD1F9B170>

### Image Kind
table

### Caption
Table 1: Comparison between Mult-DPO and DPO-style baselines on the test sets of Goodreads, MovieLens-10M, and Reddit-V2. Evaluation is conducted with the entire catalog as the candidates. Most results are significant as standard error is between 0.0020-0.0035 for N@5, N@15 and N@20.

### Arxiv Url
https://arxiv.org/abs/2606.10078

### Openreview Url
https://openreview.net/forum?id=pPtVAJIWRY

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.10078

###  Split
train

---

## Paper 620
### Arxiv Id
2606.10406

### Title
FOGO: Forgetting-aware Orthogonalization Optimizer

### Authors
['Toan Nguyen', 'Yang Liu', 'Trung Le', 'Celso de Melo', 'Flora Salim']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural networks trained by gradient descent tend to overwrite what they learned earlier when the data distribution shifts. This is catastrophic forgetting in continual learning, and the authors argue a milder version also happens inside ordinary training when dominant mini-batch gradients suppress rare directions. Most anti-forgetting methods work at the level of data (replay buffers) or loss (regularizers like EWC). This paper asks whether an optimizer can reduce forgetting by itself, building on orthogonalized-momentum optimizers like Muon.

### Method
FOGO starts from Muon's Newton–Schulz orthogonalized momentum, keeping a slow and a fast momentum stream. Each row of the orthogonalized updates is projected to a low dimension d with a fixed Rademacher random matrix, and the two streams are fused there by SLERP. A spherical codebook of centroids (an online EMA of k-means-style statistics) stores recurring update directions. Each step, components of the projected update that conflict with centroids (cosine < -ϵ_st) are removed and over-aligned components are slightly deflated (short-term filtering). At task boundaries, important centroids are frozen, and later updates have their components along those frozen directions removed with importance weights (long-term protection). The corrected projected update is lifted back to parameter space by a closed-form proximal least-squares step, then rescaled and applied with weight decay.

For the claim: PACS Domain-IL, 7 classes, 4 domains (Photo, Art Painting, Cartoon, Sketch) presented sequentially, 80/20 train/test split, 224×224 images. The model is an ImageNet-pretrained ResNet-18 with frozen BN statistics, trained 15 epochs per domain at lr 5e-5, batch 32, grad clip 1.0. It is combined with ER (buffer 100, replay batch 32, α=1.0), and only the optimizer is changed (Adam, Muon, CBP, FIRE, FOGO). FOGO hyperparameters are in Appendix D.2.1: codebook 64 / proj dim 128 for backbone stages, 32 / 64 for the head, up to 21 frozen centroids per stage, µs=0.95, µf=0.35, ξ=0.3, ϵ_st=0.15, ϵ_lt=0.10, γ_lt=0.6 (0.4 head), λ_prox=1.0, update scale 0.1. Metrics are averaged over 3 random domain orders × 2 seeds.

### Claim
On PACS domain-incremental learning with ER replay (ImageNet-pretrained ResNet-18), replacing Muon with FOGO lowers Average Forgetting from 7.56 ± 0.90% to 4.21 ± 0.85% (Adam: 9.81 ± 1.62%) without lowering Average Performance (90.24 vs 89.20%).

### Claim Source
Table 1, page 8

### Metric
Average Forgetting AF (%), lower is better; ± is std over 6 runs (3 random domain orders × 2 seeds). AP (%) is also reported, higher is better.

### Comparison
ER + FOGO vs ER + Muon (strongest baseline), ER + Adam, ER + CBP, ER + FIRE, all with the same ER buffer and training schedule

### Falsification Criterion
Under the same setup, ER + FOGO's AF is not clearly below ER + Muon's (e.g. the gap is under ~1 point or within one std across domain orders/seeds), or FOGO gets its lower AF only by dropping AP well below ER + Muon.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x488 at 0x1CBD1F9B1D0>

### Image Kind
table

### Caption
Table 1: Domain-incremental learning on PACS. Results averaged over three domain orders and two seeds. AP: Average Performance; AF: Average Forgetting. Best in bold, second-best underlined. Time in minutes.

### Arxiv Url
https://arxiv.org/abs/2606.10406

### Openreview Url
https://openreview.net/forum?id=QBkoiaQrV0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.10406

###  Split
train

---
