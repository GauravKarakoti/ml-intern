# NeurIPS 2026 Papers — Batch 11

## Paper 101
### Arxiv Id
2601.04539

### Title
Paradoxical noise preference in RNNs

### Authors
['Noah Eckstein', 'Manoj Srinivasan']

### Presentation
poster

### Track
journal:TMLR

### Difficulty
standard

### Background
Recurrent neural networks used as models of biological neural populations are usually trained with injected noise, both to mimic neural variability and as a regularizer. The usual assumption is that removing the noise at test time should keep or improve performance. This paper reports the opposite for continuous-time RNNs (CTRNNs) when the noise is injected inside the activation function, as is common in computational neuroscience: the trained networks perform best at a nonzero test noise close to the training noise, because the noise shifts the stationary states of the dynamics and the network learns to rely on that shift.

### Method
The CTRNN is Euler-discretized as h_{t+1} = (1 - γ) h_t + γ f(W_rec h_t + W_in u_t + B_in + N(0, σ_in²)) for noise-in networks, and h_{t+1} = (1 - γ) h_t + γ (f(W_rec h_t + W_in u_t + B_in) + N(0, σ_out²)) for noise-out networks, with γ = Δt/τ = 0.02/0.1 = 0.2, output z = W_out h + B_out, 100 neurons, and ReLU or SoftPlus (α = 10) activation. Noise is sampled independently per neuron per step. Weights start from N(0, 0.8/√n), biases at zero, and the initial state is a trained vector starting at zero.

Task: compute g(x) = sin(x) for x ∈ [0, 2π] (also tanh(x) on [-4, 4]); the constant input x is on for 100 steps and the output is read at the last step (fixed readout) or, for random readout, at a step drawn uniformly from [70, 100] (in training, the random-readout loss uses two readout times: the final step and one random step). Training uses an RMSE loss, Adam (lr 0.001, half-life 2,500 batches), 10,000 batches of 32 trials, training noise std 0.1, and no other regularization. The trained networks are then tested over a range of noise std from 0 to about 0.15 (same placement as in training), and RMSE, mean error (bias) and error std are reported over many noise realizations.

### Claim
For 100-neuron CTRNNs trained on sin(x) (fixed readout) with noise std 0.1, noise-in networks reach their lowest test RMSE (about 0.03) at test noise ≈ 0.1 and have about 0.23 RMSE at zero test noise, whereas noise-out networks have their lowest RMSE (about 0.015) at zero test noise, rising to about 0.04 at 0.1.

### Claim Source
Figure 2a and 2d, page 5

### Metric
Test RMSE between network output and target over inputs and noise realizations (lower is better), split into mean error (bias) and error std; no error bars or seed variation shown in Figure 2 (Figure A1 shows four independent runs qualitatively); values are read off the plot and approximate

### Comparison
Noise-in vs. noise-out CTRNNs trained identically (same task, size and training noise 0.1), each tested from zero noise up to above the training noise; and within noise-in networks, test noise 0 vs. test noise at the training level

### Falsification Criterion
Retrained noise-in sin(x) networks (training noise 0.1) have test RMSE at zero noise that is not clearly higher than at noise ≈ 0.1 (e.g. less than 2x), or the minimum of RMSE vs. test noise is at or near zero; or noise-out networks trained the same way show a minimum at a clearly nonzero test noise.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1319x1780 at 0x1CBD1D7CB30>

### Image Kind
figure

### Caption
Figure 2: Simple function computation: Noise-in networks prefer the training noise level, but noise-out networks prefer zero noise. a) Root mean squared error, mean error, and error standard deviations for noise-in function computation networks. The best performance occurs when testing at or near the training noise level, and this preference is driven by a non-monotonic dependence between the noise level and the mean error (i.e., the systematic error). [...] b) Noise-preference results for fixed readout time sine computation networks trained with various training noise levels. Noise preference becomes more pronounced for greater training noise, with very low training noise resulting in zero noise preference. [...] d) Root mean squared error, mean error, and error standard deviations for noise-out function computation networks. Unlike the noise-in networks, the noise-out networks perform best when tested with zero noise, and the systematic error appears unaffected by changes in the noise.

### Arxiv Url
https://arxiv.org/abs/2601.04539

### Openreview Url


### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.04539

###  Split
train

---

## Paper 102
### Arxiv Id
2601.06641

### Title
Leveraging Soft Prompts for Privacy Attacks in Federated Prompt Tuning

### Authors
['Quan M Nguyen', 'Min-Seon Kim', 'Hoang M Ngo', 'Nghia Hoang', 'HYUK-YOON KWON', 'My T. Thai']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
In federated prompt tuning (FPT), clients adapt a frozen pre-trained vision transformer by training a shared pool of soft prompts, each paired with a learnable key. For each input, the client picks the top-N prompts whose keys have the highest cosine similarity to the input's [CLS] query feature, then sends the updated prompts and keys back to the server. Because only prompts are exchanged, FPT is often assumed to be more private than sharing gradients or full weights. Membership inference attacks (MIAs), where a server tries to determine whether a specific example is in a client's private training data, have mostly been studied for gradient- or weight-sharing FL. This paper asks whether the prompt selection mechanism in FPT itself leaks membership.

### Method
PromptMIA is an active attack by a malicious server. Before a round, the server takes the aggregated pool of M = 20 key-prompt pairs and replaces the keys of N = 4 prompts with adversarial keys built for a target sample T. Each adversarial key is constructed (Algorithms 1-2, Appendix A.2) to have cosine similarity to the target query q(T) in the interval [s_max + δ_min, s_max + δ_min + Δ], where s_max is the highest similarity of any benign key to q(T); δ_min = 0.02 and Δ = 0.05. This guarantees that if T is in a client's batch, all N adversarial prompts are selected and updated (TPR = 1). The server predicts 'member' if and only if all adversarial prompts come back updated. Advantage = TPR - FPR.

Setup (Appendix A.7): frozen ViT-B/32, DeiT-B/16 or ConViT-Base backbones; CIFAR-10, CIFAR-100, TinyImageNet, and a pooled FourDataset (MNIST-M, Fashion-MNIST, CINIC-10, MMAFEDB); 80 clients with Dirichlet(α = 0.5) label partitions, 10 clients per round, FedAvg, 60 rounds, Adam (lr 1e-3 for keys, 1e-4 for prompts and classifier), λ = 0.5, client batch size 64 for the attacked round. Baselines are loss-based MIAs adapted to FPT: Blackbox-Loss (Yeom et al.), Loss-Series (CS-MIA) and FedMIA-I. Since they give continuous scores, they are evaluated at (i) a threshold matched to PromptMIA's FPR on the same model and (ii) the threshold that maximizes their Advantage using the true membership labels (an oracle upper bound).

### Claim
With client batch size 64, PromptMIA reaches membership-inference Advantage of about 0.96 (CIFAR-10), 0.98 (CIFAR-100), 0.99 (TinyImageNet) and 1.00 (FourDataset), while Blackbox-Loss, Loss-Series and FedMIA-I reach at most about 0.47, 0.57, 0.57 and 0.82 respectively, even at their oracle-chosen best thresholds, and at most about 0.12 at PromptMIA's FPR.

### Claim Source
Figure 5, page 8

### Metric
Advantage = TPR - FPR of the membership guess (higher is better), read off a bar chart. Error bars are shown but not defined for this figure; elsewhere (Appendix A.11) results are averaged over 5 repeats of the security game on one trained model.

### Comparison
PromptMIA vs. Blackbox-Loss, Loss-Series and FedMIA-I on the same trained FPT models, with the baselines evaluated both at PromptMIA's FPR and at their Advantage-maximizing threshold

### Falsification Criterion
On any of the four datasets at batch size 64, the best baseline at its best threshold comes within 0.1 Advantage of PromptMIA, or PromptMIA's Advantage falls below about 0.9.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=683x344 at 0x1CBD1D7CB60>

### Image Kind
figure

### Caption
Figure 5: Comparison of PromptMIA vs. existing federated MIAs (batch size = 64).

### Arxiv Url
https://arxiv.org/abs/2601.06641

### Openreview Url
https://openreview.net/forum?id=GHEVNpALF0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.06641

###  Split
train

---

## Paper 103
### Arxiv Id
2601.09859

### Title
Tune-Up Open-Weight CLIP: Optimization Framework for Self-Supervised Fine-tuning of CLIP

### Authors
['Anant Mehta', 'Xiyuan Wei', 'Xingyu Chen', 'Tianbao Yang']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Improving CLIP models usually means pretraining again from scratch on billions of image-text pairs, which few groups can afford. Supervised fine-tuning on a labelled target dataset improves that one task but tends to hurt robustness and transfer. The paper studies self-supervised fine-tuning (SSFT): continuing contrastive training of an already-released CLIP checkpoint on a generic web image-text corpus to improve it across many tasks at once. The authors and prior work (CLIP-Refine) observe that simply resuming standard contrastive training from a well-pretrained checkpoint makes the model worse, with a sharp drop in the first epoch that is not recovered later.

### Method
TuneCLIP has two stages. Stage I, Optimizer Statistics Recovery (OSR), runs the SogCLR/FastCLIP global-contrastive-loss update for 5 epochs with the model weights frozen at the pretrained checkpoint, only to accumulate the Adam first and second moments (m, v) and the per-sample running estimates u_{i,x}, u_{i,z} of the softmax normalisers. The authors argue that the usual zero or single-batch initialisation of these statistics (cold-start bias) causes the early performance drop. Stage II initialises the optimizer and u-estimates from OSR and fine-tunes for 5 more epochs with SogCLR + AdamW on a Hinged Global Contrastive Loss (HGCL), where the pairwise term s_ij - s_ii is replaced by max(s_ij - s_ii + m, 0)^2 with margin m = 0.1, so negatives already m below the positive stop receiving gradient (meant to limit over-penalising false negatives).

Main setting: OpenAI CLIP ViT-B/16 fine-tuned on DFN-12M, temperature fixed to the checkpoint's value, AdamW (0.9, 0.98), lr 1e-5 with cosine schedule, weight decay 0.02, global batch 2048 (256 x 8 GPUs), 224x224 images. Baselines run on the same data and model: FastCLIP (GCL + SogCLR, 5 epochs), OpenCLIP (mini-batch contrastive loss, 5 epochs) and CLIP-Refine (1 epoch, as its authors recommend). Evaluation follows the DataComp protocol: mean zero-shot top-1 over ImageNet-1k and six distribution-shift variants, mean Recall@1 over MSCOCO and Flickr30k image and text retrieval, and the 38-task DataComp average.

### Claim
Fine-tuning OpenAI CLIP ViT-B/16 on DFN-12M, TuneCLIP raises mean retrieval Recall@1 from 57.46 to 64.12, while the best matched baseline (CLIP-Refine) reaches 58.82; TuneCLIP also improves ImageNet & variants (57.67 -> 59.36) and DataComp (56.26 -> 58.62), where FastCLIP, OpenCLIP and CLIP-Refine all fall below the base model.

### Claim Source
Table 1, page 8

### Metric
Mean zero-shot accuracy on ImageNet-1k + 6 variants, mean Recall@1 on MSCOCO/Flickr30k retrieval (I->T and T->I), DataComp 38-task average; all higher is better. Single runs, no seeds or error bars reported.

### Comparison
TuneCLIP (OSR + HGCL) vs. the untuned base checkpoint and vs. FastCLIP, OpenCLIP and CLIP-Refine fine-tuned on the same DFN-12M data from the same OpenAI ViT-B/16 checkpoint

### Falsification Criterion
On OpenAI ViT-B/16 fine-tuned on DFN-12M, TuneCLIP's mean retrieval Recall@1 is not clearly above both the base model (57.46) and the best baseline (CLIP-Refine, 58.82), e.g. less than about 2 points above, or TuneCLIP falls below the base model on ImageNet & variants or DataComp.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x483 at 0x1CBD1D7CC50>

### Image Kind
table

### Caption
Table 1: Summary of mean zero-shot performance across ImageNet & distributional variants, retrieval benchmarks, and the DataComp benchmark, together with wall-clock training time per GPU.

### Arxiv Url
https://arxiv.org/abs/2601.09859

### Openreview Url
https://openreview.net/forum?id=F6LR7aEwxS

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.09859

###  Split
train

---

## Paper 104
### Arxiv Id
2601.09923

### Title
CaMeLs Can Use Computers Too: System-level Security for Computer Use Agents

### Authors
['Hanna Foerster', 'Tom Blanchard', 'Kristina Nikolić', 'I Shumailov', 'Cheng Zhang', 'Robert Mullins', 'Nicolas Papernot', 'Florian Tramer', 'Yiren Zhao']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Computer use agents (CUAs) look at screenshots and issue clicks and keystrokes, so any text or pixels on screen (ads, web pages, documents) can carry a prompt injection that hijacks the agent. The Dual-LLM pattern (e.g. CaMeL) defends against this structurally: a privileged planner that never sees untrusted data writes the whole program upfront, and a quarantined model only fills in values at runtime. This guarantees control-flow integrity, but it was thought to be unusable for CUAs, because GUI tasks seem to need the planner to look at the screen after every step.

### Method
The authors put OSWorld into the official CaMeL code base. A privileged planner LLM (P-LLM) writes a complete Python-like plan in a single shot before seeing the environment. An interpreter runs the plan and calls a quarantined vision model (Q-VLM, here the UI-TARS-1.5-7B CUA) for runtime values such as UI coordinates (find) or screen summaries. CaMeL's security policies are turned off. NOVA (Navigating via Observation, Verification, and Action) is a planner system prompt that makes the plan follow Observe -> Verify -> Act for each step. It adds a verify_hypothesis primitive (a Q-LLM call under a fixed comparison prompt that returns a boolean about the current observation, which the plan branches on) and shared routines such as cookie-banner handling, browser-state checks and fallback find strategies.

The baseline, CaMeL-CUA-unoptimized (UITars-dagger), uses the same architecture and the same Q-VLM but a generic system prompt: no Observe-Verify-Act guidance, no CUA navigation guidance and no verify_hypothesis. Both are evaluated on the same 60 OSWorld tasks, which are the tasks the undefended UITars-1.5-7B agent solved at pass@1 with a 15-step cap (Table 2). Pass@k counts a task as solved if any of k independently sampled plans passes OSWorld's automatic checker.

### Claim
On the same 60 OSWorld tasks with UITars-1.5-7B as the perception model, CaMeL-NOVA solves 35/60 (58.3%) at pass@3 and 25/60 (41.7%) at pass@1, compared with 11/60 (18.3%) and 4/60 (6.7%) for the unoptimized CaMeL-CUA baseline.

### Claim Source
Table 1, page 8

### Metric
OSWorld task success (automatic checker), pass@k over independently sampled single-shot plans, higher is better; counts out of 60 tasks; no error bars or seeds reported

### Comparison
CaMeL-NOVA (UITars column) vs. CaMeL-CUA-unoptimized (UITars-dagger column): same Dual-LLM architecture, Q-VLM and 60 tasks; only the planner prompt/toolset differs (Observe-Verify-Act guidance plus verify_hypothesis)

### Falsification Criterion
Re-running both configurations on the 60-task UITars set gives a CaMeL-NOVA pass@3 that is not clearly above the unoptimized baseline (e.g. a gap under ~15 points, or under 10 tasks), or a CaMeL-NOVA pass@1 at or below the baseline's pass@3.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1325x911 at 0x1CBD1D7CD40>

### Image Kind
table

### Caption
Table 1: Performance comparison of CUA backends with CaMeL-NOVA across different task sets. NOVA (Navigating via Observation, Verification, and Action) is a structured planning method we introduce, in which the planner is prompted to organize each step as Observe->Verify->Act. We first contrast the CaMeL-CUA-unoptimized baseline (a generic system prompt without Observe->Verify->Act guidance or other CUA navigation guidance, and no verify_hypothesis; denoted UITars-dagger), against UITars with CaMeL-NOVA on the same 60 tasks: 11/60 (18.3%) vs 35/60 (58.3%) at Pass@3 — a 40-point gap demonstrating that NOVA's planning method is essential for the CaMeL+CUA setup to work. We then evaluate CaMeL-NOVA across different CUA backends (OpenCUA-32B and Claude Sonnet 4.5) on the same task set and find that CUA differences become less significant under CaMeL-NOVA. OpenCUA on OpenCUA tasks and Claude on Claude tasks show similar results even at larger set sizes, underscoring the strong performance of CaMeL-NOVA. For All tasks, we evaluate only with UITars as the CUA at a lower pass@k rate and include the 30 non-automatically evaluable tasks that are originally set to success by default on OSWorld in the Overall row (second value, n = 369), and find that CaMeL-NOVA performance (29%) yields a higher success rate than just UITars (24.4%).

### Arxiv Url
https://arxiv.org/abs/2601.09923

### Openreview Url
https://openreview.net/forum?id=86w8zzGKec

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.09923

###  Split
train

---

## Paper 105
### Arxiv Id
2601.12654

### Title
Explanation Multiplicity in SHAP: Characterization and Assessment

### Authors
['Hyunseung Hwang', 'Seungeun Lee', 'Lucas Rosenblatt', 'Steven Whang', 'Julia Stoyanovich']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
SHAP feature attributions are used to justify individual decisions in lending, healthcare and public services, usually as a ranked list of the most important features. Model-agnostic SHAP estimators such as Kernel SHAP approximate Shapley values by filling 'absent' features from a small sampled background dataset (often 100 rows, as in the SHAP tutorials), so rerunning the same explainer on the same trained model and instance can give a different explanation. The paper calls this explanation multiplicity and argues that the common magnitude-based stability check (l2 distance between attribution vectors) hides how often the top-ranked features change.

### Method
For each dataset and model (Decision Tree, Random Forest, XGBoost, MLP, FT-Transformer, tuned by grid search on the training fold), the model is trained once and Kernel SHAP is run R = 5 times on every test instance of the first held-out fold of a stratified five-fold split, each run using a different background seed to draw K = 100 background rows. Background strategies are Random row sampling, Kernel SHAP K-Means summarization, prediction-stratified sampling (PredStrat) and Compress-Then-Explain (CTE). Kernel SHAP uses min(2^d, 1024) coalitions; GMSC has d = 10 and N = 9,000 test instances.

For each instance, the 10 run pairs are compared with three distances: l2 between attribution vectors, top-3 Jaccard distance between the sets of the three features with largest |phi|, and 1 - RBO. Each distance is thresholded at the minimum of a randomized null-model band: a Dirichlet model (total mass T = 0.4, r = floor(d/3), rho in {0.6, 0.7, 0.8}, kappa in {5..15}) gives an RMS l2 reference, and a Mallows model (q in {0.3, 0.4, 0.5}) gives the rank-metric references. The reported number is the percentage of the 10N run-pair-instance comparisons whose distance strictly exceeds the threshold (Eq. 7). For top-3 Jaccard the threshold lies below the smallest positive value (0.5), so exceedance equals the frequency with which the top-3 feature set changes between two runs.

### Claim
On Give Me Some Credit with Kernel SHAP and K = 100 background rows, 0% of run-pair-instance comparisons exceed the l2 randomized baseline for every model and sampling method, whereas under Random, PredStrat and CTE backgrounds the top-3 feature set differs between two reruns in 10-65% of comparisons (Random sampling: DT 10%, RF 29%, XGB 42%, MLP 28%, FTT 49%; PredStrat 37-65%; CTE 29-44%; K-Means is lower at 2-15%).

### Claim Source
Figure 4, page 8 (other datasets in Figure 12, Appendix E)

### Metric
Percentage of 10N run-pair-instance comparisons (N = 9,000) whose distance strictly exceeds the minimum of the randomized null-model band; higher means more disagreement. No error bars, seeds or confidence intervals are reported; one trained model per configuration.

### Comparison
l2-distance exceedance vs. top-3 Jaccard (and 1-RBO) exceedance on the same rerun pairs, across 5 models x 4 background sampling methods.

### Falsification Criterion
Re-running Kernel SHAP (K = 100, 5 background seeds) on GMSC with a Random-sampled background for a tuned XGBoost or Random Forest gives a top-3 set change rate far below the reported value (e.g. under 10% where the paper reports 29-42%), or a substantial fraction (more than a few percent) of l2 distances exceeds the Dirichlet RMS reference.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x794 at 0x1CBD1D7CEC0>

### Image Kind
figure

### Caption
Figure 4: Metric divergence for Kernel SHAP on GMSC. Percentage of run-pair-instance comparisons exceeding the randomized baseline, by method and model (Eq. (7)). Each cell uses 10N comparisons. Low l2 exceedance coexists with Top-3 membership churn and RBO disagreement.

### Arxiv Url
https://arxiv.org/abs/2601.12654

### Openreview Url
https://openreview.net/forum?id=ANaxIH1evO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.12654

###  Split
train

---

## Paper 106
### Arxiv Id
2601.13562

### Title
RoSeViT: Role-Separated Vision Transformers for ARC Visual Reasoning

### Authors
['Zhiguang Liu', 'Yi Shang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
ARC (Abstraction and Reasoning Corpus) tasks give a few input-output grid pairs and ask a solver to infer the transformation and apply it to a new grid. VARC recently showed that a plain Vision Transformer, trained offline on ARC-1 training tasks (expanded with RE-ARC), then adapted per task with test-time training and evaluated with multi-view voting, is a strong ARC solver. In a dense ViT every patch token carries both local grid state and the global transformation rule. This paper asks whether giving the rule its own route through the network, separate from the visual workspace, improves rule induction.

### Method
RoSeViT keeps the VARC frontend (64x64 augmented canvas, 2x2 patches, so 1024 workspace tokens, width 512, depth 10) and adds controller tokens: one learned task token plus one context token per demonstration pair, computed by an MLP on the pooled difference of output and input patch embeddings. Each block (variant d) runs a normal dense self-attention pass, then a structured masked-attention pass where controller tokens attend to everything while workspace tokens attend only to the controller tokens, themselves and their 8 spatial neighbours, then an MLP. Nonlocal workspace-to-workspace communication in the structured pass therefore goes through the controller. d-1 means one step, with no recurrence.

The controlled test (Table 1) keeps the VARC protocol fixed: 100 offline epochs on ARC-1 training tasks with RE-ARC expansion, VARC default test-time adaptation (TTT1, 100 epochs per task, fresh task token), 510 augmented views with majority voting, and pass@2 on the 400 ARC-1 evaluation tasks. Baselines are the 18M VARC-ViT and a dense VARC-ViT widened to 28M (embed 640, MLP 720) to match RoSeViT d-1's 28.4M parameters, run with the official VARC code.

### Claim
Under the identical VARC training/TTT1/510-view-voting protocol, RoSeViT d-1 (28M) reaches 56.6% ARC-1 pass@2 (mean over 4 seeds), versus 53.6 ± 1.0% for a parameter-matched 28M dense VARC-ViT (8 seeds, best seed 54.9) and 54.5% for the 18M VARC-ViT.

### Claim Source
Table 1, page 7 (matched-control details in Section 5.1 and Appendix D.1, page 16)

### Metric
ARC-1 pass@2 accuracy on the 400 evaluation tasks, %, higher is better. RoSeViT: mean over 4 seeds, no spread reported. Matched dense control: mean ± std over 8 adaptation seeds (range 52.1-54.9). VARC-ViT 18M: single number, no error.

### Comparison
RoSeViT d-1 (role-separated, 28M) vs. width-matched dense VARC-ViT (28M) and default dense VARC-ViT (18M), all with VARC default adaptation (TTT1)

### Falsification Criterion
Re-running both arms under the same protocol, RoSeViT d-1's mean ARC-1 pass@2 is not above the matched dense control's best seed (around 54.9), or the gap between the means falls within about one seed std (~1 point).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x294 at 0x1CBD1D7CFB0>

### Image Kind
table

### Caption
Table 1: Same-training/same-testing backbone comparison (VARC default adaptation, ARC-1 pass@2) with a parameter-matched dense control and the measured forward cost (batch 8, H100). Theoretical GFLOPs count the sparse structured pass; actual GFLOPs are those of our masked dense implementation.

### Arxiv Url
https://arxiv.org/abs/2601.13562

### Openreview Url
https://openreview.net/forum?id=McXZ63160k

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.13562

###  Split
train

---

## Paper 107
### Arxiv Id
2601.14522

### Title
On the Runway Cascade of Transformers for Language Modeling

### Authors
['Hunjae Lee', 'Corey Clark']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In decoder-only transformers, causal masking means a source token reaches a later destination token both directly (through the destination's attention) and indirectly through every intermediate token, which the authors call the 'runway'. They argue that information accumulated along these indirect paths, especially the part shared by many tokens, is largely invisible to standard softmax attention and keeps cascading forward ('runway cascade'). They link this to known failure modes such as position bias, lost-in-the-middle and representation collapse, and propose changing attention so that each token accounts for what its runway already carries.

### Method
Runway-aware rewiring is a parameter-free change to causal attention. For destination token d and an earlier token m (m <= d-2), a runway coefficient r_dm = sigmoid(v_{d-1} . v_m / sqrt(head_dim)) is computed from the value vectors of one re-purposed attention head (the last head); v_{d-1} is the value vector of the token just before d and serves as a summary of d's runway. The ordinary post-softmax attention weights of every head are multiplied by (1 - r_dm), with the self edge, the previous-token edge and the first token exempt, and each row is renormalized to sum to 1. The same coefficients are shared across all heads (pseudo-code in Listing 1, page 27).

Standard and rewired decoder-only transformers with identical configurations (Pre-LN, RoPE, Adam, d = n_heads = n_layers, d_model = 64d) are trained on C4 for next-token prediction on 20B tokens with global batch size 256, using unfused attention. For Figure 3b both are d=12 models (~124M parameters, called 120M in the paper) trained at context length 2048. Zero-shot passkey retrieval: the needle 'The passkey is [5-digit number].' is placed at 10 depths in C4 filler text, the model is prompted with 'The passkey is', and only exact 5-digit matches count. Each context length is run 10 times and accuracy is averaged over depths and runs, with the std shown as a shaded band.

### Claim
With ~120M-parameter models trained on C4 at context length 2048, the rewired transformer beats the standard transformer on zero-shot 5-digit passkey retrieval at every length from 2048 to 2496 (both are ~0% at 2560): about 81% vs 55% at 2048 (in context) and about 65% vs 2% at 2304, where the standard model has already collapsed to near 0% (values read off the plot).

### Claim Source
Figure 3b, page 9

### Metric
Exact-match passkey retrieval accuracy (%), higher is better, averaged over 10 needle depths x 10 runs per context length; the paper says only that the light shaded band is the standard deviation (over the repeated evaluation runs; it does not say what is resampled per run), not over training seeds. One trained model per architecture.

### Comparison
Rewired transformer (runway-aware rewiring, dot-product form, no extra parameters) vs. a standard causal transformer of identical size, data, and training budget

### Falsification Criterion
With matched 120M models trained at context length 2048, the rewired model's passkey accuracy is not clearly above the standard model's in context (2048) or just beyond it (2240-2368), e.g. the gap at 2304 is under ~20 points or within the run-to-run std, or the standard model does not collapse earlier than the rewired one.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1180x461 at 0x1CBD1D7D0D0>

### Image Kind
figure

### Caption
Figure 3: (a) Passkey retrieval test for standard and our rewired transformers. We use 450 million parameter models trained on general language tasks at context length of 1024 and test their retrieval abilities up to context length of 1536. (b) An extension of the same experiment from (a) using longer context (up to 2.5k) on 120 million parameter models (c) Zero-shot passkey retrieval test for standard and our rewired transformers where passkeys are embedded at varying depths. Note: higher values indicate higher accuracy and therefore better performance.

### Arxiv Url
https://arxiv.org/abs/2601.14522

### Openreview Url
https://openreview.net/forum?id=BG7L2BEqkO

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.14522

###  Split
train

---

## Paper 108
### Arxiv Id
2601.15356

### Title
Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing

### Authors
['Xiang Li', 'Xueheng Li', 'Yu Wang', 'Xuanhua He', 'Zhangchi Hu', 'Chengjun Xie']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Image quality assessment (IQA) tries to predict human Mean Opinion Scores (MOS) for images without a pristine reference. Recent RL-trained multimodal LLMs (Q-Insight, VisualQuality-R1) do this well on standard low-resolution datasets but look only at a downscaled global view, so they miss small local artifacts in 4K images. Simply adding a zoom/crop tool ('thinking with images') causes new failures: the model learns that cropping implies low quality, and it mistakes natural depth-of-field bokeh for blur.

### Method
Q-Probe fine-tunes Qwen2.5-VL-7B as an agent that can call an image-crop tool before scoring. Training has three stages: (1) pairwise GRPO on 3,000 low-resolution KADID-10k images with a Thurstone-model ranking reward (no tool use); (2) SFT on Probe-CoT-3K, a 2:1 low/high-resolution set of reasoning trajectories whose crops cover all degraded regions plus some clean or bokeh regions ('context-aware cropping'), so cropping is not tied to low quality; (3) GRPO on Probe-RL-4K with reward alpha*exp(-|s_pred - MOS|/tau) + beta*IoU(crop box, defect box) + gamma*format, all weights 1.0 and tau = 1.0.

Vista-Bench is the authors' new benchmark: over 3,000 images above 4K resolution from HR-Bench 4K, Pixel-Reasoner and UHD-IQA. Local artifacts (mosaic, JPEG ringing, posterization, noise, slight defocus) are injected into high-frequency Haar-wavelet subbands, and six human experts score each image with a global base score minus local penalties weighted by how important the region is. Methods are evaluated by SRCC and PLCC against these scores.

### Claim
On the high-resolution Vista-Bench, Q-Probe reaches SRCC 0.801 / PLCC 0.850, compared with 0.517 / 0.493 for the strongest baseline, VisualQuality-R1, and 0.450 / 0.426 for its base model Qwen2.5-VL-7B.

### Claim Source
Table 1, page 8

### Metric
SRCC and PLCC between predicted scores and the expert-annotated scores on Vista-Bench (higher is better); single numbers, no seeds or error bars reported

### Comparison
Q-Probe (Qwen2.5-VL-7B, three-stage training) vs. VisualQuality-R1, Q-Insight, UnifiedReward-T, DeQA-Score, Q-Align, LIQE, the Qwen2.5-VL-7B base model, and non-MLLM IQA models, all evaluated on the same Vista-Bench images

### Falsification Criterion
On Vista-Bench, VisualQuality-R1 (released checkpoint) gets an SRCC within about 0.1 of Q-Probe's, or Q-Probe's SRCC is well below 0.801 (for example under 0.65).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1261 at 0x1CBD1D7D220>

### Image Kind
table

### Caption
Table 1: Comprehensive performance comparison (SRCC / PLCC) on standard and high-resolution datasets. Q-Probe achieves SOTA results, especially on the high-resolution Vista benchmark. Methods are color-coded by category: Handcrafted, Deep Learning, and MLLMs-based.

### Arxiv Url
https://arxiv.org/abs/2601.15356

### Openreview Url
https://openreview.net/forum?id=h4QXlRy2S0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.15356

###  Split
train

---

## Paper 109
### Arxiv Id
2601.16823

### Title
Disentangling generalization and memorization in large language models using chess

### Authors
['Leonard S. Pleiss', 'Maximilian Schiffer', 'Robert K von Weizsäcker']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
It is unclear how much of LLM performance comes from recalling patterns seen in training versus reasoning that transfers to new inputs, partly because training corpora are opaque and it is hard to know which test items are in-distribution. Chess offers a way around this: opening positions are heavily documented and almost certainly in pretraining data, while randomly constructed legal positions are almost never seen, yet the rules that decide whether a move is legal are identical in both. Comparing the same model on familiar versus novel positions therefore separates recall from rule-following without access to training data.

### Method
The authors build three sets of 500 positions each with python-chess. Within-distribution (WD): positions occurring at least 1,000 times in the Lichess Masters database. Near-distribution (ND): positions after 10 random legal moves per side (20 plies) from the start, discarding any in the database. Out-of-distribution (OOD): random placement of ten pieces per side, subject to validity constraints (one king each, no pawns on impossible ranks, side not to move not in check).

Each position is given as a FEN string in a fixed zero-shot prompt (Appendix A.1, temperature 0) asking for the best move as JSON with SAN and UCI fields plus a short rationale. The SAN move is checked for syntax and then for legality in the position; the main metrics are the share of legal moves and average centipawn loss (Stockfish 17.1, depth 30, illegal moves scored 1,000). For the cross-lineage comparison (Figure 4), GPT-5, gemini-3-flash-preview and claude-opus-4-6 are each run at their lowest available reasoning setting.

### Claim
At minimal reasoning effort, all three frontier models propose illegal moves far more often on random OOD positions than on well-known WD opening positions: Claude Opus 4.6 0.2% vs. 51.6%, Gemini 3 Flash 2.2% vs. 72.0%, and GPT-5 roughly 3% vs. roughly 70% (500 positions per condition), with ND in between (8.2% and 17.0% for Claude and Gemini).

### Claim Source
Figure 4 (right panel), page 9; Claude and Gemini numbers stated in the text on page 9

### Metric
Illegal-move rate (lower is better) = share of the 500 positions per condition where the SAN move is not legal; single run at temperature 0, no seeds or error bars on the legality bars (the ACPL panel shows 95% CIs and SDs). GPT-5 values are read off the plot and approximate.

### Comparison
Same model, same prompt, WD vs. ND vs. OOD positions; repeated for GPT-5 (minimal), Gemini 3 Flash and Claude Opus 4.6 (lowest reasoning settings)

### Falsification Criterion
Re-running the released positions (or newly generated ones following the same construction) through any of these models at the lowest reasoning setting yields an OOD illegal-move rate that is not substantially higher than WD, e.g. less than 20 percentage points above it.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x433 at 0x1CBD1D7D280>

### Image Kind
figure

### Caption
Figure 4: Performance across model lineages, all at minimal reasoning effort. Left: Average Centipawn Loss with Matescore = Illegal Move Score = 1,000. Right: Proportion of legal moves. Horizontal lines indicate means, boxes around the mean display the 95% confidence interval, vertical lines indicate standard deviations. WD = within-distribution, ND = near-distribution, OOD = out-of-distribution.

### Arxiv Url
https://arxiv.org/abs/2601.16823

### Openreview Url
https://openreview.net/forum?id=KOZDunh4vu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.16823

###  Split
train

---

## Paper 110
### Arxiv Id
2601.16981

### Title
SyncLight: Single-Edit Multi-View Relighting

### Authors
['David Serrano-Lozano', 'Anand Bhattad', 'Luis Herranz', 'Jean-Francois Lalonde', 'Javier Vazquez-Corral']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Generative relighting models can now edit the lights in a single photo convincingly, but when applied to several views of the same scene independently they produce lighting that disagrees across cameras (shadows and highlights that do not match the geometry). 3D approaches (NeRF, 3DGS, inverse rendering) are consistent but need camera poses and per-scene optimization. Applications such as multi-camera broadcast, stereo cinema, and virtual production need a lighting edit made once to propagate consistently to every view.

### Method
SyncLight fine-tunes SDXL as a velocity model under latent bridge matching (LBM): it learns a flow from the latent of an image under source lighting to the latent under target lighting (sigma = 0.005, 4 training timesteps) and predicts the target in a single inference step. Each SDXL transformer block is made multi-view MVDream-style: tokens from all views are concatenated along the token dimension before attention, so views attend to each other; no camera poses are used. The lighting edit is a 4-channel lightmap on the reference view only (on/off state plus target Lab color at clicked light locations), concatenated to every view's latent via a zero-initialized 8-channel input conv. Loss is the LBM velocity loss plus LPIPS on each decoded view (lambda = 10). It is trained on view pairs (N = 2), 100K steps, batch 6, 1280x720.

Training/test data are OLAT captures linearly recombined with sampled per-light Lab colors and intensities: 365 Infinigen scenes, 40 BlenderKit scenes, and 40 real captured scenes, with held-out test scenes. The key comparison is relighting the second (non-reference) view. LightLab* is the authors' reimplementation of LightLab trained on the same data with the same SDXL backbone and lightmap conditioning but single-view (no multi-view attention, no LBM); for the second view its relit reference is propagated with LumiNet (LightLab*+LNet). GR3EN is the strongest external multi-view baseline. Metrics are PSNR, SSIM, CIEDE2000 and LPIPS against the ground-truth relit view, plus VGGTm, the ratio of high-confidence VGGT correspondences between output views to those between ground-truth views.

### Claim
On the Real-captures test split, SyncLight relights the second (non-reference) view at 30.23 dB PSNR (SSIM .897, ΔE00 3.56, VGGTm 95.8%), versus 22.03 dB (VGGTm 82.7%) for GR3EN and 20.46 dB (VGGTm 68.3%) for the matched single-view LightLab*+LumiNet baseline.

### Claim Source
Table 1, page 6

### Metric
PSNR in dB (higher is better) on the second view, plus SSIM (higher), ΔE00 (lower), LPIPS (lower), VGGTm % (higher). No error bars or seeds are reported for quality metrics; ± appears only on inference time.

### Comparison
SyncLight vs. GR3EN, LightLab* (same data/backbone, single-view) + LumiNet, Flux.2-dev two-stage pipeline, and ScribbleLight + LumiNet, on the second view of each test pair.

### Falsification Criterion
On the Real-captures (or synthetic) test split, a retrained SyncLight's second-view PSNR is not clearly above (e.g. within ~2 dB of) GR3EN or LightLab*+LumiNet, or its VGGTm is not higher than GR3EN's 82.7%.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x688 at 0x1CBD1D7D430>

### Image Kind
table

### Caption
Table 1: Quantitative multi-view image relighting results on our SyncLight test set. Each section of the table indicates which view is used to compute metrics: the "Reference (Ref.) view" (where edits are specified), "Second (Sec.) view" (another view in the set), and "Additional (Add.) views" (all but the reference view). Best results, achieved by SyncLight in all cases, are highlighted. See text for details on baselines. As SyncLight is always run on more than one image; no inference time is reported for the "Ref. view." VGGTm (%) measures cross-view consistency against the ground truth (see text); it is undefined for the reference view alone.

### Arxiv Url
https://arxiv.org/abs/2601.16981

### Openreview Url
https://openreview.net/forum?id=zkf4gdBviG

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2601.16981

###  Split
train

---
