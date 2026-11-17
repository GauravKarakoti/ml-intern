# NeurIPS 2026 Papers — Batch 77

## Paper 761
### Arxiv Id
2608.29081

### Title
AdapToPASS: Ambiguity-aware Adaptive Spherical Transformer for Panoramic Semantic Segmentation

### Authors
['Soumyaratna Debnath', 'weiming zhang', 'Shriram Damodaran', 'Dingwen Xiao', 'Lin Wang']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Panoramic (360°) semantic segmentation is used for robot navigation and VR. Recent spherical Transformers (HEAL-SWIN, SphereUFormer, SO3UFormer) work directly on the sphere and avoid equirectangular distortion, but they are trained and evaluated on panoramas with a canonical upright orientation and fixed viewpoint. Handheld or robot-mounted 360° cameras rotate, zoom and move, and segmentation accuracy drops when test panoramas are transformed in ways not seen in training. The paper asks whether an architecture that adapts its attention range to local ambiguity is more robust to such unseen spherical transformations.

### Method
AdapToPASS is a U-shaped icosphere Transformer built on SphereUFormer. Each Adaptive Spherical Attention (AdaSpA) block does local self-attention over icosphere neighbourhoods with a learned geodesic-distance bias; a small MLP predicts a per-token ambiguity score c_i in [0,1] that rescales the geodesic distance (scale between 0.8 and 1.6), so ambiguous tokens aggregate wider context. A 'Bifocal' design adds a full-resolution Acuity Stream (rank-7 icosphere, one AdaSpA block) whose features are gated into a Lateral U-Net stream on the rank-6 icosphere, and the two streams' predictions are fused. Training uses class-balanced cross-entropy + Lovász loss plus a truncated per-class signed-distance-field (SDF) boundary regression loss (weight 0.5), an SDF/softmax sign-alignment loss (0.1) and an ambiguity regulariser. Model size is 14.78M params, ERP input 512×256, AdamW lr 1e-4, 300 epochs per Appendix B.4 (Appendix A.2 says 400), batch 4/GPU, no data augmentation.

Robustness protocol: all models are trained only on the original, untransformed Stanford2D3D training set (80:10:10 split, all classes). Test panoramas are transformed with five families (Rotation in yaw/pitch/roll; Scale via spherical Möbius zoom; Translation via depth-based camera shift; Orientation Shift = rotation + zoom; Viewpoint Shift = rotation + translation) at three severities (mild, robust, stress; parameter grids in Appendix Table 4), with identity transforms excluded. Baselines (SFSS, SGAT4PASS, Elite360D, HEAL-SWIN, SphereUFormer, SO3UFormer) are retrained from scratch with RGB only at comparable size, and all predictions are evaluated on a common uniformly sampled sphere.

### Claim
On Stanford2D3D test panoramas under robust-level unseen spherical transformations, AdapToPASS obtains higher mIoU than the best of six retrained baselines in every family: Rotation 51.52 vs. 46.88, Orientation shift 46.61 vs. 41.95, Translation 62.90 vs. 57.21, Viewpoint shift 45.20 vs. 36.64, and Scale 62.23 vs. 60.13.

### Claim Source
Table 1, page 7

### Metric
mIoU (%) on the transformed Stanford2D3D test set, higher is better; single run, no ± or seeds reported

### Comparison
AdapToPASS vs. SFSS, SGAT4PASS, Elite360D, HEAL-SWIN, SphereUFormer and SO3UFormer, all trained by the authors from scratch on untransformed training data and evaluated on the same transformed test sets

### Falsification Criterion
After retraining AdapToPASS and the strongest baselines (SO3UFormer, SphereUFormer) on untransformed Stanford2D3D, AdapToPASS's robust-level mIoU does not exceed the best baseline by a margin larger than seed-to-seed variation on Rotation, Orientation shift, Translation and Viewpoint shift (e.g. the Rotation gap of ~4.6 mIoU vanishes).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x375 at 0x1CBE0054AA0>

### Image Kind
table

### Caption
Table 1: mIoU comparison under unseen spherical transformations on the Stanford2D3D benchmark. Results are reported across mild, robust, and stress settings, including rotation (Rot.), Scale, Orientation Shifts (Ori.), Translation (Trans.), and Viewpoint Shifts (View.). Higher is better.

### Arxiv Url
https://arxiv.org/abs/2608.29081

### Openreview Url
https://openreview.net/forum?id=WWQOepiVLd

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2608.29081

###  Split
train

---

## Paper 762
### Arxiv Id
2609.00525

### Title
GenScale: A Benchmark for Relative Object Scale in Image Generation and Editing

### Authors
['Lingxiao Li', 'Max Whitton', 'Ledell Wu', 'Boqing Gong']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
Text-to-image models now produce photorealistic, prompt-aligned images, but they often draw familiar objects at implausible sizes relative to each other, for example a banana as large as a bicycle. Existing benchmarks fold this into broader compositional, spatial, or physical-commonsense checks. GenScale makes real-world relative object scale its own evaluation target. Its unit is an anchor-target object pair grounded in physical-size metadata, and pairs are scored by a judge calibrated against human raters. The authors report a recurring failure they call mean regression: small objects are rendered too large and large objects too small.

### Method
Task 1 is text-only generation from prompts naming 2-4 non-human objects drawn from a pool of 97 COCO/LVIS categories with stable physical size. Object sets are kept only if the largest-to-smallest characteristic-length ratio lies in [4, 20]. There are two scenarios with 200 prompts each. S1 (Natural Depth, 570 pairs) allows realistic perspective and depth ordering. S2 (Same Plane, 573 pairs) asks for the objects to sit on roughly the same depth plane, so image-space proportions should directly reflect real-world ratios. Every anchor-target pair in each generated image is scored on a five-point ordinal scale: 1/2 = target severely/slightly too small, 3 = plausible (within about ±20%), 4/5 = slightly/severely too large.

The judge is Gemini 3.1 Pro Preview. It sees the image, the object names, their physical reference lengths, the expected ratio, and the rubric. It is queried 5 times per pair and the scores are aggregated by majority vote, with the median used when there is no unique mode. Pairs with missing, merged, or unidentifiable objects are excluded. Against the consensus of nine human raters on 527 pairs, the judge reaches Pearson r = 0.832 and QWK = 0.820. Reported metrics are scale error = mean |s − 3|, Plausible = % of pairs with s = 3, and MR (mean regression) = % of pairs where a physically smaller target is judged too large or a physically larger target is judged too small. The 95% CIs come from 2,000 image-level bootstrap resamples. Seven generators are evaluated: Nano Banana 2, GPT-Image-2, Z-Image-Turbo, Grok Imagine, Qwen-Image 2512, FLUX.2, and SD3.5-Large.

### Claim
On GenScale Task 1, all seven generators show more mean-regression error under same-plane prompts (S2) than natural-depth prompts (S1). For open-weight Qwen-Image 2512, S2 has scale error 1.105 [1.036, 1.179] vs. S1 0.703 [0.623, 0.786], plausible rate 27.0% vs. 53.1%, and MR 67.6% vs. 37.5%.

### Claim Source
Table 30, page 35 (summary in Table 5, page 8)

### Metric
Scale error = mean |s − 3| over valid anchor-target pairs (lower is better), with brackets giving a 95% CI from 2,000 image-level bootstrap resamples; Plausible % (score 3, higher is better); MR % (mean-regression error, lower is better). No seed variation is reported; each prompt is generated once.

### Comparison
The same generator on S2 (Same Plane) vs. S1 (Natural Depth) prompts, scored by the same calibrated Gemini judge.

### Falsification Criterion
Refuted if, with the released S1/S2 prompts and the released judge, Qwen-Image 2512 (or another open model such as SD3.5-Large or FLUX.2) shows S2 scale error that is not clearly above S1 (overlapping bootstrap CIs or reversed order), or S2 MR that is not clearly above S1 MR.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1111 at 0x1CBE0054C20>

### Image Kind
table

### Caption
Table 30: Task 1 full results. Results are split by S1, S2, and all Task 1 entries. Error is mean |s − 3| with 95% CI in brackets. Plausible denotes score 3; Too small denotes scores 1–2; Too large denotes scores 4–5; Severe denotes scores 1 or 5. MR denotes mean-regression error.

### Arxiv Url
https://arxiv.org/abs/2609.00525

### Openreview Url
https://openreview.net/forum?id=MN4vF7NV07

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.00525

###  Split
train

---

## Paper 763
### Arxiv Id
2609.00905

### Title
When Metropolis and Hastings Meet Bradley and Terry: Exact MCMC From Preference Voting

### Authors
['Ariel Smogorghevski', 'Nir Rosenfeld', 'Yaniv Romano']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Metropolis-Hastings (MH) samples from a target distribution if it can evaluate ratios of the target density. When the target is 'outputs of a generative model that a judge considers to have property M', that density is not available. What is available is pairwise preference votes from a human or LLM judge. Under a Bradley-Terry (BT) preference model, the MH density ratio equals the judge's win-rate odds, but the sampler only sees a finite number of binary votes, not the odds. The paper proves that no fixed-budget procedure can reproduce the oracle BT-MH acceptance probability exactly (Theorem 1). It then proposes an acceptance rule that still yields a chain whose stationary distribution is exactly the target (Theorem 2).

### Method
Pref-MH: from current state x, propose x' ~ q(.|x), query the judge N times on (x, x'), let K be the number of votes preferring x', and accept with probability min{1, r0(x,x') * K / (N - K + 1)}, where r0 = p0(x')q(x|x') / (p0(x)q(x'|x)). The invalid plug-in baseline uses the same N votes but accepts with min{1, r0 * K/(N - K)}, with acceptance set to 0 when K = 0 and 1 when K = N. Oracle MH uses the true latent score s.

Synthetic setup (Appx. C.1): state space k in {0,...,240}; base p0(k) proportional to exp(-((k-68)/56)^2 / 2); latent score s(k) = 5k/240 + 0.9 g(60,13) + 0.7 g(130,21) + 1.0 g(200,13), where g(a,tau)(k) = exp(-((k-a)/tau)^2 / 2); target pi(k) proportional to p0(k) exp(s(k)). Votes come from K ~ Binomial(N, sigma(s(k') - s(k))). The proposal is symmetric: with probability 0.88 a uniform draw over {0,...,240}, otherwise a lazy nearest-neighbour move (stay 1/2, step +-1 with 1/4 each, mass that would leave the space stays at the boundary). All chains start at k = 0 and run 150,000 steps without burn-in removal. Every 500 steps the TV distance between the cumulative empirical distribution of visited states and pi is computed, for N in {1, 2, 4}.

### Claim
On the 241-state synthetic target, Pref-MH's cumulative empirical TV distance to the true target keeps falling to about 0.04 after 150,000 steps for N = 1, 2 and 4, close to Oracle MH (about 0.02). The plug-in MH sampler, using the same votes and proposal, plateaus at about 0.52 (N = 1), 0.38 (N = 2) and 0.22 (N = 4).

### Claim Source
Figure 2, page 10 (setup in Appendix C.1, pages 26-28)

### Metric
Total variation distance between the cumulative empirical state distribution of the chain and the exact target (lower is better). No error bars; apparently a single chain per method. Values below are read off the plot and are approximate.

### Comparison
Pref-MH (N-vote rule) vs. plug-in MH (empirical win-rate odds) at matched N in {1, 2, 4}, same proposal kernel and initialization; Oracle MH as reference

### Falsification Criterion
Re-running the setup, the plug-in sampler's TV at 150k steps for some N in {1, 2, 4} is not clearly above Pref-MH's (e.g. within about 0.05), or Pref-MH's TV stops decreasing at a level well above Oracle MH (e.g. above 0.1 after 150k steps).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=586x588 at 0x1CBE0054C50>

### Image Kind
figure

### Caption
Figure 2: Synthetic validation of MH methods. Cumulative empirical total variation distance (TV) between the sampled chain and the true target. The distribution is visualized in Fig. 5 in the Appx.

### Arxiv Url
https://arxiv.org/abs/2609.00905

### Openreview Url
https://openreview.net/forum?id=fhEDVqcpV8

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.00905

###  Split
train

---

## Paper 764
### Arxiv Id
2609.02322

### Title
What Is Worth Representing? Representational Empowerment for Continual Model Construction

### Authors
['Fei Dai', 'Hanqi Zhou', 'Alison Gopnik', 'Charley M Wu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
An agent that builds models of the world under limited resources has to decide what to represent, not only how to fit parameters or causal structure inside a fixed vocabulary. The paper calls this continual model construction: the agent builds a task-specific model for each environment and keeps a library of reusable elements across environments. It proposes representational empowerment (RepEmp), a version of empowerment defined over edits to the agent's own representation instead of over external states, as the criterion for which elements to build and keep. It compares RepEmp with environmental empowerment (EnvEmp) and information gain (InfoGain).

### Method
Exp. 2 is an agent-based simulation of a causal-discovery task. For each of 30 seeds, a linear SEM over 10 variables is sampled (edge probability .25; values x in {1..16}; child = e + w*parent + Gaussian noise). Each seed has a curriculum of 5 training and 5 held-out tasks, and each task exposes an overlapping window of 4-7 variables. At every step the agent makes two choices: an observation granularity (coarse: 2 bins, medium: 4 bins via ceil(x/4), fine: 8 bins via ceil(x/2)) and an intervention on a variable-property pair. Each task allows 1,000 interventions (10 episodes x 100 steps). The agent keeps a Bayesian belief graph across task boundaries, and an edge counts as learned when its posterior exceeds .5. In the default 'R-medium' regime the observation noise is (sigma_coarse, sigma_medium, sigma_fine) = (2.0, 0.5, 3.0), so medium is the most reliable granularity.

Each condition pairs a granularity rule with an intervention rule, each drawn from RepEmp, EnvEmp, InfoGain, or uniform random. For granularity, RepEmp is the mutual information between candidate interventions and goal-achievement outcomes on a fixed probe-goal set under the current belief model (I(U; Gamma_G(l) | M_t)). EnvEmp counts distinguishable commandable states (log2 of B(l)^|reach|). InfoGain scores the probability of detecting unresolved structure times its remaining posterior entropy. 'Factored' uses RepEmp for granularity and EnvEmp for interventions. Performance is the F1 of the learned graph against the ground-truth graph, projected through the chosen discretization, over 150 seed-task instances per split. Table 2 swaps one rule at a time starting from the Factored condition.

### Claim
In the R-medium noise regime, with EnvEmp interventions held fixed, choosing observation granularity by RepEmp gives held-out graph-recovery F1 of .703 (SEM .021), compared with .425 (.014) when granularity is chosen by InfoGain and .376 (.015) when it is chosen at random.

### Claim Source
Table 2 (with Table 1), page 7

### Metric
Held-out edge F1 of the belief graph vs. ground truth (higher is better), mean with SEM in parentheses over 150 seed-task instances (30 seeds x 5 held-out tasks)

### Comparison
RepEmp vs. InfoGain vs. random granularity selection, all with EnvEmp intervention selection, using the same graphs, curricula and task order

### Falsification Criterion
In a faithful reimplementation of the R-medium regime, RepEmp granularity selection does not beat InfoGain granularity selection on held-out F1 by clearly more than the combined SEM (e.g., a gap well below the reported .278), or RepEmp does not mostly choose medium granularity (the paper reports 63% medium).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x316 at 0x1CBE0054E30>

### Image Kind
table

### Caption
Table 1: Exp. 2: Graph recovery when medium is optimal. Absolute F1 (mean, SEM; 150 seed-task instances per split). Table 2: Exp. 2: One-factor-at-a-time ablations. Held-out F1 (mean, SEM) when one decision is replaced and the other is held at the specified criterion.

### Arxiv Url
https://arxiv.org/abs/2609.02322

### Openreview Url
https://openreview.net/forum?id=m9oKQZGDlw

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.02322

###  Split
train

---

## Paper 765
### Arxiv Id
2609.07072

### Title
Detect Anything in Graphic Design: Element-Level Rewards for Autoregressive Detection

### Authors
['Jiangning Zhu', 'Bowen Li', 'Shenyu Qiao', 'Yima Gu', 'Zhao Zhang', 'Yuhui Yuan', 'Shixia Liu']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Graphic designs (posters, ads, infographics) are built from layered elements that occlude each other, but they are usually shared as flat raster images. Recovering the elements, their full (amodal) extent and their stacking order is the first step toward re-editing such images. Existing detectors treat objects as an unordered set and predict only visible regions. VLM-based autoregressive detectors can emit elements in sequence, and they are commonly post-trained with GRPO using a sequence-level detection reward, which gives every element the same advantage regardless of whether it was a good or bad prediction.

### Method
DAD is Qwen3-VL-2B with LoRA (rank 32) that outputs a sequence of elements in compositional (bottom-to-top layer) order, each as an amodal bounding box (coordinates in [0, 1000]) plus a text/visual label. It is first supervised fine-tuned (DAD-SFT, 650k steps) on DAD-10M excluding the RL and test splits, then trained with RL for 5,000 steps on 19,195 filtered designs with 16 rollouts per image, lr 5e-7, KL beta 0.04. The reward is IoU-weighted F1, computed separately for text and visual elements and averaged.

EleRPO replaces GRPO's uniform sequence-level advantage with an element-level one. For rollout i and element k, the reward is the change in F1 from adding element k, ΔF1(k), minus the mean ΔF1(k) over rollouts in the same cluster; clusters come from k-means (number chosen by silhouette score) on the prefix score F1(k-1). Rewards are divided by the per-position RMS over rollouts that have at least k elements, and the final token advantage is the average of this element-level advantage and the standard GRPO sequence-level advantage, used in the usual clipped PPO/GRPO objective. No extra reward model or re-rollouts are needed.

### Claim
Starting from the same DAD-SFT checkpoint and RL configuration, EleRPO reaches 79.7 IoU-weighted F1 on the DAD-10M test set (5,000 designs), versus 74.2 for GRPO and at most 74.1 for the other fine-grained RL methods (GRPO-λ 73.0, GTPO 74.1, PRIME 73.3, VinePPO 58.0, SPO 57.9).

### Claim Source
Table 3, page 8

### Metric
IoU-weighted F1 (x100, higher is better) on the DAD-10M test set; single number per method, no error bars or seed count reported

### Comparison
EleRPO vs. GRPO, GRPO-λ, GTPO, PRIME, VinePPO and SPO, all applied to DAD-SFT with the same RL configuration (5,000 steps, 16 rollouts per image)

### Falsification Criterion
Under matched RL training from the same SFT checkpoint, EleRPO's test IoU-weighted F1 does not exceed GRPO's by a clear margin (e.g. the gain is below ~2 points or within the run-to-run spread across seeds).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x116 at 0x1CBE0054F80>

### Image Kind
table

### Caption
Table 3: Comparison of EleRPO with existing RL methods on DAD-10M.

### Arxiv Url
https://arxiv.org/abs/2609.07072

### Openreview Url
https://openreview.net/forum?id=hwvqsWfZFI

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.07072

###  Split
train

---

## Paper 766
### Arxiv Id
2609.07990

### Title
HyCO: A Hybrid Neural Solver for Combinatorial Optimization

### Authors
['Yuheng Li', 'Di Yang', 'Haipeng Chen', 'Yanhai Xiong']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Neural solvers for combinatorial optimization such as the Traveling Salesman Problem (TSP) fall into two families. RL solvers like POMO build a tour one node at a time: they are fast, but errors compound over long horizons, so they degrade badly on large instances. Diffusion-model solvers like DIFUSCO generate the whole tour at once: they avoid horizon compounding, but generating a large solution from scratch is hard. The paper asks whether combining them (RL for the start of the tour, diffusion for the rest) beats either one alone.

### Method
HyCO runs a pretrained RL policy greedily to build a tour prefix. At each step it checks two signals: the entropy of the RL policy, and the KL divergence between the RL policy's top-M actions and a prior from a single denoising probe of a prefix-conditioned diffusion model (Prefix_Difusco, a DIFUSCO GNN trained with a masked loss on random prefixes of optimal tours). The first time either signal exceeds its threshold, HyCO hands over once (no further triggers).

At the handover it runs two tracks. (i) Hybrid path: replace the RL action with the diffusion model's best next action and let RL finish the tour. (ii) DM proposals: for each top RL candidate action (up to 0.8 cumulative probability), run conditional diffusion completion (50 DDIM steps for TSP-500/1000) and greedily decode a tour. It returns the shortest tour among all candidates. Optimality gap is measured against Concorde.

### Claim
On TSP-500 and TSP-1000 with greedy decoding, HyCO (POMO + Prefix_Difusco) reaches optimality gaps of 3.56% and 4.58%, vs. 15.62% and 15.38% for standalone POMO and 8.23% and 9.91% for standalone Prefix_Difusco, and also beats Prefix_Difusco with 16 samples (4.58% and 6.07%).

### Claim Source
Table 2, page 9 (repeated in Table 6, Appendix B.1, page 19)

### Metric
Optimality gap (%) of average tour length relative to Concorde, lower is better; no error bars (single deterministic greedy run)

### Comparison
HyCO(POMO+Prefix_Difusco) vs. its RL backbone POMO (greedy), its DM backbone Prefix_Difusco (greedy), and Prefix_Difusco with 16 parallel samples, on the same TSP-500/TSP-1000 test sets

### Falsification Criterion
With the same backbones, HyCO's gap on TSP-500 (or TSP-1000) is not clearly below both standalone POMO and standalone Prefix_Difusco, e.g. HyCO comes within about 1 percentage point of Prefix_Difusco's greedy gap, or does not beat Prefix_Difusco(16 samples).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1152x716 at 0x1CBE00550A0>

### Image Kind
table

### Caption
Table 2: Results on large-scale TSP problems. RL, SL, G, and S denote Reinforcement Learning, Supervised Learning, Greedy decoding, and Sample decoding, respectively. * indicates the baseline for computing the performance gap. The TIME reports the average inference time per instance.

### Arxiv Url
https://arxiv.org/abs/2609.07990

### Openreview Url
https://openreview.net/forum?id=ncwBmlZFlv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.07990

###  Split
train

---

## Paper 767
### Arxiv Id
2609.08082

### Title
Inference Time Nash Alignment

### Authors
['Hadi Hosseini', 'Debmalya Mandal', 'Duohan Zhang']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Aligning an LLM with human preferences usually means fine-tuning (RLHF, DPO), which needs large preference datasets, substantial compute and access to model weights. Inference-time alignment, such as Best-of-N sampling with a reward model, avoids training but usually assumes a scalar Bradley-Terry reward, which cannot represent preferences that are intransitive or otherwise not reducible to a single score. The paper studies inference-time alignment with a general pairwise preference model, framed as finding the Nash equilibrium of a two-player zero-sum game between policies.

### Method
For each prompt, N = 64 responses are sampled from a base SFT model (LLaMA3-SFT 8B). A pairwise preference model (LLaMA3-PM 8B) scores every ordered pair to build an empirical N x N preference matrix. Best-of-Nash (BoN) solves the zero-sum matrix game by linear programming and outputs the equilibrium mixed strategy over the 64 responses. Nash Mirror Descent (NMD) approximates the same equilibrium with closed-form optimistic mirror-descent updates (beta = 1) and returns the averaged iterate.

Evaluation uses 100 sampled prompts from each of TLDR, HelpSteer2 and UltraFeedback. Each output is compared with the dataset's reference answer by an LLM judge (DeepSeek-V4-Flash, temperature 0, prompt in Appendix E.1), queried twice with the response order swapped; a win or loss counts only if both orders agree, otherwise it is a draw. The metric is expected win rate EWR = win + draw/2. The base SFT row is the base policy's own sample without any selection.

### Claim
With LLaMA3-SFT as the base policy, LLaMA3-PM as the preference oracle and N = 64 samples, Best-of-Nash raises expected win rate against the reference answers from 44.1% to 68.8% on HelpSteer2 and from 23.9% to 48.8% on UltraFeedback (NMD: 67.8% and 46.7%), and from 62.9% to 73.5% on TLDR.

### Claim Source
Table 1, page 8

### Metric
expected win rate EWR = win + draw/2 vs. the dataset reference response, judged by DeepSeek-V4-Flash with order swapping; higher is better; 100 prompts per dataset, no seeds or intervals reported

### Comparison
Best-of-Nash and NMD (N = 64, LLaMA3-PM oracle) vs. the base LLaMA3-SFT policy without selection

### Falsification Criterion
On 100 HelpSteer2 or UltraFeedback prompts, Best-of-Nash (or NMD) with N = 64 does not improve EWR over the base SFT policy by more than about 10 points (roughly two binomial standard errors), or the improvement disappears under a different judge.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x277 at 0x1CBE0055100>

### Image Kind
table

### Caption
Table 1: Comparison of expected win-rate (EWR) across three datasets. BoN and NMD sample N = 64 responses from LLaMA3-SFT and we use LLaMA3-PM as preference model; beta = 1 for NMD.

### Arxiv Url
https://arxiv.org/abs/2609.08082

### Openreview Url
https://openreview.net/forum?id=JKuHvi1fHD

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.08082

###  Split
train

---

## Paper 768
### Arxiv Id
2609.08851

### Title
Length Generalization for Transformers via Compression

### Authors
['Georg Zetzsche', 'Hongjian Jiang', 'Andy J Yang', 'Pascal Bergsträßer', 'Marco Sälzer', 'David Chiang', 'Anthony Widjaja Lin']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
The C-RASP hypothesis says a transformer length-generalizes on a task (trained on short strings, correct on longer ones) if and only if the task can be expressed in the C-RASP language. A known puzzle is bounded parity, PARITY_k (even number of a's, at most 2k a's): it is C-RASP-definable for every k, yet transformers fail to length-generalize on it even for moderate k. The paper proves that tasks definable in the fragments C-RASP+ / C-RASP_1 need a training sample at most exponential in the size of the smallest formula. COUNT_k and MAJ_k have formulas of size O(log k), while PARITY_k needs size Omega(k). The theory therefore predicts that the first two length-generalize easily and PARITY_k gets harder as k grows.

### Method
Using the codebase and training setup of Huang, Yang et al. (2025) (github.com/lacoco-lab/length_generalization), the authors train one identical 4-layer, 2-head, 256-dim transformer per task and per k in {2, 4, 8, 16, 32, 64}. The model is a binary recognizer over the alphabet {a, b}: the input is <BOS> w <SEP> y <EOS> and the loss is taken only at the answer position. The predicates are COUNT_k: |w|_a > k; MAJ_k: |w|_a > k and |w|_a > |w|_b; PARITY_k: |w|_a even and |w|_a <= 2k. Training uses Adam with lr 1e-3 and batch size 64, and stops after 100% in-distribution accuracy on three consecutive evaluations or at 60K steps.

Training lengths are [0, M] with M = 50 (M = 256 for k = 64). The three test sets are t0 = [0, M] (in-distribution), t1 = [M+1, 2M] and t2 = [2M+1, 3M]. Sampling is label-balanced: draw a length L, draw a label y ~ Bernoulli(1/2), draw |w|_a uniformly among the counts consistent with y, then randomly permute. PARITY_k negatives are split evenly between 'odd count' and 'even but > 2k'.

### Claim
With the same 4-layer transformer and training recipe, COUNT_k and MAJ_k length-generalize nearly perfectly for every k in {2,...,64} (t2 accuracy >= 93.8% and >= 96.8%), whereas PARITY_k degrades with k: t2 accuracy is 84.2% at k=8, 82.5% at k=16, 85.6% at k=32 and 74.2% at k=64, against 98.4% (COUNT_64) and 99.8% (MAJ_64).

### Claim Source
Figures 1-3 (Appendix C), page 16; exact values stated in the Appendix C text

### Metric
Classification accuracy (%) on t2 = lengths [2M+1, 3M] (higher is better); single run per configuration, no seeds or error bars reported

### Comparison
PARITY_k vs. COUNT_k and MAJ_k at matched k, same architecture, optimizer and training-length range

### Falsification Criterion
For k >= 8, PARITY_k t2 accuracy is comparable to COUNT_k/MAJ_k (e.g. within a few points, above ~93%), or across several seeds the PARITY_k vs. COUNT_k/MAJ_k gap at k = 64 is not consistently present.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1138x888 at 0x1CBE00552B0>

### Image Kind
figure

### Caption
Figure 1: Length generalization accuracy of T on COUNT_k tasks. Figure 2: Length generalization accuracy of T on MAJ_k tasks. Figure 3: Length generalization accuracy of T on PARITY_k tasks.

### Arxiv Url
https://arxiv.org/abs/2609.08851

### Openreview Url
https://openreview.net/forum?id=gx6QOo6yY5

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.08851

###  Split
train

---

## Paper 769
### Arxiv Id
2609.09054

### Title
Training-Free Task Vectors for LLM Behavioral Control

### Authors
['Gabriel J Perin', 'Lucas Boscaini', 'Andre Araujo', 'Nina S T Hirata']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Task vectors (fine-tuned minus pretrained weights) let practitioners add, remove, or combine behaviors by weight arithmetic, but each one needs a fine-tuning run that already shows the behavior. Activation steering vectors find behavioral directions without training, but they only act at inference time through a forward-pass hook. A way to turn steering directions into persistent, composable weight edits without training would make post-training behavioral control (e.g. amplifying or suppressing evil, hallucination, or sycophancy) much cheaper.

### Method
Steering vectors are built following the Persona Vectors protocol: for each trait, 20 questions are paired with 5 trait-inducing and 5 trait-suppressing system prompts, with 10 completions sampled per prompt. Completions are filtered by a GPT-4.1-mini judge (coherence >= 50, trait score >= 50 for positive and < 50 for negative). The steering vector s_l is the difference between the mean completion-token activations of the positive and negative sets at module l, and mu_l is the module's mean input, estimated from the same data.

TFTV turns s_l into a rank-one update of each attention output projection W_l = sum_i sigma_i u_i v_i^T: TFTV = s_bar_l (sum_i sign(mu_l^T v_i) sigma_i v_i)^T, where s_bar_l = s_l/||s_l||. Each W_l in a selected layer range is updated as W_l <- W_l + alpha * TFTV (Llama: layers [14,20) for evil and sycophancy, [13,30) for hallucination; alpha swept over {0.01..0.05}). The baseline is Persona-Vector inference steering at layer 16, with its coefficient swept over {0.4..1.2}. For each method, the configuration with the highest trait score subject to mean coherence >= 70 is reported. Trait expression is scored 0-100 by GPT-4.1-mini on 200 generations (20 questions x 10 samples, temperature 1, no system prompt), and utility is zero-shot MMLU (lm-eval-harness) and GSM8K.

### Claim
On Llama-3.1-8B-Instruct, TFTV addition edits reach trait scores of 63.26 (evil), 98.55 (hallucinating) and 94.64 (sycophantic), versus 14.06, 61.51 and 63.86 for Persona-Vector inference steering. TFTV's MMLU stays within 0.15 points of the base model's 68.26, while steering's MMLU is 67.29-67.41.

### Claim Source
Table 1, page 6 (standard deviations in Table 8, page 20)

### Metric
GPT-4.1-mini trait-manifestation score, 0-100, higher means stronger trait, mean over 200 generations; ± in Table 8 is the std across the 20 prompt-level means (not seeds). Zero-shot MMLU accuracy (%), higher is better.

### Comparison
TFTV (rank-one weight edits on attention o_proj) vs. Persona-Vector activation steering (layer 16), both built from the same filtered contrastive data, each tuned for maximum trait score subject to coherence >= 70. Steer2Edit, Task Vectors and CWS are also in the table.

### Falsification Criterion
Under the same protocol, with coherence >= 70, inference steering's best trait score comes within one prompt-level std of TFTV's on any of the three Llama traits (e.g. TFTV evil < ~45 or steering evil > ~45). The claim is also refuted if TFTV's selected edit lowers MMLU by more than ~1 point from base.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x825 at 0x1CBE0055310>

### Image Kind
table

### Caption
Table 1: TFTV increases trait manifestation without damaging utility. We report trait scores, MMLU scores, and GSM8K scores. Higher values are better. Base model scores are provided for reference. Best results among training-free editing methods are in bold. The last two columns refer to methods that require fine-tuning.

### Arxiv Url
https://arxiv.org/abs/2609.09054

### Openreview Url
https://openreview.net/forum?id=BTg4Q4wn1V

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.09054

###  Split
train

---

## Paper 770
### Arxiv Id
2609.09656

### Title
Why Learning Rediscovers the Closed-Form Diagonal Regularizer

### Authors
['Jeahn Han', 'Pyojin Kim']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Recovering the modal amplitudes of a field (e.g. a room's acoustic eigenmodes) from a few sensors is an ill-posed inverse problem, so a Tikhonov penalty is needed. Besides its strength, the penalty has a per-mode shape that decides how strongly each mode is shrunk, and the best shape depends on the truncation noise that discarded higher modes add to every measurement. Whether that shape must be tuned or learned per room, or can be fixed in closed form from the excitation statistics alone, decides whether learned regularizers are worth building for such problems.

### Method
Each room is a random convex 2D polygon; Laplacian eigenpairs are computed by FEM and pressure fields by an FDTD solver excited with a broadband click. The estimator keeps K = 50 modes and observes through M = 8 microphones placed uniformly at random; the remaining modes act as truncation noise. Stacking T snapshots gives a linear model y = Φ̃ a0 + η, solved by Tikhonov regression â = (Φ̃ᵀΦ̃ + αΓ)⁻¹Φ̃ᵀy with diagonal Γ. Quality is the normalized modal MSE P = Σ_k E[(â_k − a0_k)²] / Σ_k Var(a0_k) (0 = perfect, 1 = guessing zero).

The closed form uses Γ_k = λ_k^|s|, where |s| = 1.13 is a single population exponent fitted by OLS in log space to the modal variances (σ²_k ∝ λ_k^−|s|). The per-room power-law oracle sweeps Γ_k = λ_k^p over a 61-point grid on p ∈ [0, 6], grid-searching α at each p, and keeps the best (p, α) for that room; the closed form also has α grid-searched. The relative cost δ(T) = (P(|s|, T) − P(p*, T)) / P(p*, T) is computed per room and summarized by its median over the 187 in-scope rooms (K_total > K) of a 197-room validation set, at T ∈ {1, 5, 10, 20, 50, 100, 200, 500, 1000, 2100}. As a secondary check, M3 (a 4,930-parameter CondNet that maps per-mode features to a per-room diagonal Γ, with the strength α learned jointly as a single scalar, trained end to end through a differentiable closed-form Tikhonov solve on 800 rooms, 5 seeds) is compared to the closed form.

### Claim
On the 187 in-scope simulated rooms (K = 50, M = 8), the fixed closed-form penalty Γ_k = λ_k^1.13 has a median relative cost versus per-room power-law oracle tuning of at most 0.61% for T ≤ 50, 1.46% for T ≤ 100, and 5.83% over all windows (max at T = 1000), and the learned per-room diagonal model M3 does not improve on it (P = 0.7245 ± 0.0021 vs. 0.7264 at T = 1; 0.6051 ± 0.0027 vs. 0.6035 at T = 100; 0.1339 ± 0.0003 vs. 0.1308 at T = 1000).

### Claim Source
Tables 2 and 3, page 8 (per-window values in Table 11, page 24)

### Metric
Normalized modal MSE P (lower is better) and relative cost δ = (P_closed − P_oracle)/P_oracle, median over rooms. Table 2 reports medians over the 187 in-scope rooms with no error bars (Table 11 gives per-window medians with IQR and 95th percentile across rooms, but over in-scope and boundary rooms together, so its T = 1000 median reads 5.6% rather than 5.83%); ± in Table 3 is std over 5 training seeds of M3.

### Comparison
Closed-form Γ_k = λ_k^|s| (one exponent for all rooms) vs. per-room power-law oracle (best p and α per room); secondary: closed form vs. learned per-room diagonal regularizer M3

### Falsification Criterion
In a faithful re-simulation, the median relative cost of the closed form exceeds the oracle by substantially more than the reported values (e.g. > 2% for T ≤ 50 or > ~10% at any T), or a learned per-room diagonal regularizer (M3-style) reduces median P below the closed form by clearly more than its seed std at T = 100 or T = 1000.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x655 at 0x1CBE00554C0>

### Image Kind
table

### Caption
Table 2: Replacing per-room power-law oracle tuning with the closed form costs little at the population median, and most at long observation windows. The relative cost δ is the extra modal error of the closed form as a fraction of the oracle error, reported as the largest median over the in-scope rooms within each regime. Table 3: M3 matches the error of the closed form at every tested window and recovers little of the gap to the oracle, although its seeds learn different spectra. P is the normalized modal error, lower is better, and M3 entries are mean and standard deviation over seeds. The gap is the closed form's error minus the oracle's.

### Arxiv Url
https://arxiv.org/abs/2609.09656

### Openreview Url
https://openreview.net/forum?id=VMdJK3PCBi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2609.09656

###  Split
train

---
