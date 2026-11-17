# NeurIPS 2026 Papers — Batch 55

## Paper 541
### Arxiv Id
2605.24291

### Title
Rubato: Transcribing Piano Music with Timestamps

### Authors
['Nazif Can Tamer', 'Victoria Ebert', 'Guang Yang', 'Noah Smith']

### Presentation
spotlight

### Track
main

### Difficulty
harder

### Background
Automatic piano transcription is usually split into stages: audio is first transcribed into performance MIDI (note onsets and offsets in seconds), and a separate model then converts that MIDI into notated sheet music (measures, staves, note values, pitch spelling). Errors can enter at either stage. The intermediate MIDI also discards notational structure that must be rebuilt later, and the final score loses its link to the recording's timeline. The paper asks whether a single model that writes sheet music directly from audio, with timestamps attached, produces more accurate notation than these cascades.

### Method
Rubato is a prompt-conditioned encoder-decoder with the Canary-180M-Flash architecture (Fast Conformer encoder, Transformer decoder, about 180M parameters), trained from scratch. Its output is InterMo, a text serialization of piano scores built from metric intervals (e.g. 1/8, barlines carrying time and key signature) and moments (note onsets in uppercase and offsets in lowercase, per staff, in a canonical order). It is tokenized with an 8,000-token SentencePiece UnigramLM vocabulary that includes 10 ms timestamp tokens. Prompt tokens select a 'dialect'. The main one is TAST (time-aligned score transcription: spelled score notation plus timestamps), and the others cover score-only, MIDI-only and beat/downbeat outputs. This lets the model train on MAESTRO (159 h of real audio, MIDI tasks only), (n)ASAP (30 h of real audio with aligned scores and beats, using a more conservative held-out split than the standard one) and PDMX scores rendered to audio (2,071 h) in two variants, non-expressive (constant tempo) and expressive (timing deviations from VirtuosoNet), each utterance using one of 16 piano/room timbral variants. The loss is normalized per sequence by 1/sqrt(|T|), with subword regularization and ordinal label smoothing on timestamp tokens. At inference, audio is decoded in 40 s windows with a 50% hop.

For evaluation, Rubato is prompted for TAST on real recordings. Its output is compared with cascade baselines that the authors ran themselves: Beat-This -> Piano-A2S (a downbeat-chunked audio-to-score model), and each of four audio-to-MIDI front-ends (Transkun/Tkun, Bytedance, Aria-AMT, MT3) feeding either PM2S or M2ST (performance-MIDI-to-score models). Gemini 3.1 Pro is also included. The metric is OMR-NED, a normalized edit distance over engraved sheet-music primitives (noteheads, beams, accidentals, barlines, time signatures). The main test set is ATEPP: YouTube piano recordings with paired scores, filtered to drop any score sourced from ASAP, which leaves 1,495 recordings of 106 scores that no model saw in training.

### Claim
On the ATEPP test set (1,495 real recordings, 106 scores), Rubato (TAST) transcribes audio to sheet music with OMR-NED 75.9 ± 0.9%, lower than every cascade baseline; the best cascade, Transkun -> M2ST, scores 85.2 ± 0.5% and Beat-This -> Piano-A2S scores 88.9 ± 0.3%.

### Claim Source
Table 2, page 7

### Metric
OMR-NED (%), normalized edit distance over engraved score primitives, lower is better; ± is a bootstrap 95% confidence interval (10k resamples) over pieces with an evaluable output; nfail counts pipeline failures

### Comparison
Rubato (TAST, end-to-end audio -> timestamped score) vs. cascades {Tkun, Bytedance, Aria, MT3} -> {M2ST, PM2S} and Beat-This -> Piano-A2S, all evaluated on the same ATEPP recordings

### Falsification Criterion
With Rubato retrained as described and evaluated on the same filtered ATEPP subset, its OMR-NED is not clearly below the best cascade (Tkun -> M2ST), i.e. the gap of about 9 points shrinks to within the bootstrap 95% CIs or reverses.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1125x780 at 0x1CBD1F59D60>

### Image Kind
table

### Caption
Table 2: Sheet music quality: OMR-NED (↓, %), ± bootstrap 95% CI (10k resamples) over pieces where the pipeline produced an evaluable score. nfail counts missing outputs (cascade/conversion failures or blank Gemini responses). Faded cells (∗) mark training-data overlap: on ASAP, M2ST is trained on 98/102 test pieces; on ASAP-Beyer, 21/25 test performances are in the MAESTRO training split, seen by every AMT front-end and by PM2S. Best per column bold, second best underlined.

### Arxiv Url
https://arxiv.org/abs/2605.24291

### Openreview Url
https://openreview.net/forum?id=muSIGk8gSE

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.24291

###  Split
train

---

## Paper 542
### Arxiv Id
2605.24299

### Title
LLMs Show No Signs Of Individuated Metacognition

### Authors
['M. Moran', 'Mark Whiting']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Confidence-weighted routing, selective abstention and ensemble weighting all assume that an LLM's stated confidence tells you something about that model's own ability on the specific question. Aggregate calibration of LLMs has been studied a lot, but it is less clear whether a model's confidence reflects knowledge of its own capabilities or just a generic sense of how hard a question looks to any model. The paper asks whether frontier LLMs show 'individuated metacognition', item-level self-assessment specific to the model beyond a shared difficulty signal, and finds that confidence across models mostly reduces to a shared difficulty axis that tracks performance only on items every model gets right or wrong.

### Method
The authors query 20 frontier LLMs (Claude 3 Haiku through Sonnet 4.5, GPT-4o through GPT-5.2, Gemini 2.0 Flash through 3.1 Pro, DeepSeek R1, Llama 3.1/3.3-70B, Mistral Medium 3.1 and Small 3.2, Qwen 2.5-72B and 2.5-Coder-32B) at temperature 0. For SQuAD they take 1,000 random SQuAD v1.1 dev questions, strip the Wikipedia passage, and ask each model a binary prospective question (can you answer this without the context paragraph?, JSON yes/no). Separately each model answers the question, graded correct/incorrect by an LLM judge for semantic equivalence. This gives two binary item x model matrices: confidence and performance.

For each matrix they compute the model x model tetrachoric correlation matrix R, eigendecompose it, take loadings Lambda = V diag(sqrt(lambda)), and compute per-item Factor 1 scores f1[i] = sum_m (X_im - mean_m) * Lambda_m1. The alignment statistic is the Pearson r between the performance and confidence Factor 1 score vectors across items, computed on all items and on the 'contentious' subset where both the cross-model correct rate and the cross-model yes rate lie in [0.1, 0.9].

### Claim
On SQuAD with the prospective confidence probe across 20 LLMs, per-item Factor 1 scores of the confidence and performance matrices correlate at Pearson r = +0.591 over all items but only r = +0.230 on contentious items (cross-model correct and yes rates both in [0.1, 0.9]), i.e. R^2 drops from 0.349 to 0.053.

### Claim Source
Table 2, page 14 (also Figure 7 c-d, page 13; Appendix A.9, page 32)

### Metric
Pearson r (and R^2 = r^2) between per-item Factor 1 scores of the performance and confidence tetrachoric factor analyses; higher means confidence tracks performance. No error bars, seeds or confidence intervals are reported.

### Comparison
Unfiltered (all items) vs. contentious-item subset, same 20 models and items; secondarily across the other benchmark/probe conditions in Table 2.

### Falsification Criterion
Re-running the pipeline on SQuAD (prospective) with a comparable set of ~20 LLMs gives a filtered r that is not substantially lower than the unfiltered r (e.g. filtered r above ~0.45, or a drop of less than about half), or a filtered r that stays near the unfiltered value under bootstrap over items.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1230x566 at 0x1CBD1F59F10>

### Image Kind
table

### Caption
Table 2. Pearson r and R^2 = r^2 between per-item Factor 1 scores on the performance and metacognitive matrices, unfiltered and on the contentious-item subset (Def. 3.8). SQuAD prospective is the row instantiated as Fig. 7 panels (c, d).

### Arxiv Url
https://arxiv.org/abs/2605.24299

### Openreview Url
https://openreview.net/forum?id=yPoH9lr0AD

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.24299

###  Split
train

---

## Paper 543
### Arxiv Id
2605.24331

### Title
CurveRL: Principled Distribution-Aware Context Reweighting for LLM Reasoning

### Authors
['Ke Sun', 'Yizhou Zhao', 'Jiayi Xin', 'Qi Long', 'Weijie Su']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In reinforcement learning with verifiable rewards (RLVR) for LLM math reasoning, methods such as GRPO and Maximum Likelihood RL (MaxRL) can be written as policy gradients in which each prompt's gradient is multiplied by a weight that depends only on its current pass rate p (GRPO: 1/sqrt(p(1-p)); MaxRL: 1/p). The authors argue these pointwise weights 'collapse' early in training (most p near 0) and late in training (most p near 1), failing to distinguish prompts with different learning potential. A known side effect of RLVR is that pass@k at large k can fall below the base model, so improving large-k coverage without losing pass@1 is a practical goal.

### Method
CurveRL replaces the pointwise weight with a distribution-aware one derived from the utility E[log F_ref(p(x))], where F_ref is a reference CDF of pass rates. The resulting weight is w(p) = f_ref(p) / F_ref(p) (density over CDF, a reverse hazard rate), which up-weights prompts in low quantiles of the current pass-rate distribution and in densely populated pass-rate regions. F_ref and f_ref are estimated with a histogram over the pass-rate grid {1/N, ..., (N-1)/N} from a sliding window holding the estimated pass rates of all prompts with p in (0,1) from the last t0 = 10 training steps. For each prompt, N = 8 rollouts give p_hat, the gradient is (1/N) sum_i w(p_hat)(r_i - p_hat) grad log pi(y_i|x), and prompts with p_hat in {0,1} contribute nothing.

Qwen3-1.7B-Base and Qwen3-4B-Base are trained on POLARIS-53K with verl for 1000 steps (batch 256 prompts, 8 rollouts, lr 1e-6, temperature 1.0, max response 4096 tokens, Math-Verify rewards). The update is fully on-policy (one gradient step per batch, so no ratio clipping), with no KL penalty and no entropy bonus. GRPO and MaxRL use the same loop and differ only in the weight rule. Evaluation uses temperature 0.6 and top-p 0.95, 2048 samples per problem (1.7B) or 1024 (4B), on the final checkpoint. pass@64 is computed with 1000 bootstrap resamples of size k per prompt.

### Claim
On Qwen3-1.7B-Base trained on POLARIS-53K, CurveRL reaches an average pass@64 of 39.9% over five math benchmarks (AIME 2025, BeyondAIME, HMMT 02/25, HMMT 02/26, MATH-500), vs. 37.7% for MaxRL and 32.6% for GRPO, with average pass@1 not lower (17.1% vs. 16.9% and 16.1%); on Qwen3-4B-Base average pass@64 is 53.4% vs. 48.7% (MaxRL) and 43.7% (GRPO).

### Claim Source
Table 1, page 10

### Metric
pass@1 and pass@64 (%), higher is better, averaged over the five benchmarks; pass@64 estimated by bootstrap over 2048 (1.7B) or 1024 (4B) samples per problem. No ± reported: single training run per method, no seeds or error bars.

### Comparison
CurveRL vs. GRPO and MaxRL (strongest baseline), all trained with the identical on-policy loop and hyperparameters, differing only in the prompt-weighting rule; base model shown for reference.

### Falsification Criterion
A re-run of the 1.7B setting where CurveRL's average pass@64 is not above MaxRL's (e.g. gap under ~1 point or reversed), or where CurveRL's average pass@1 falls clearly below MaxRL's; seed-to-seed variation of MaxRL's average pass@64 comparable to the 2.2-point gap would also undermine the claim.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1255x519 at 0x1CBD1F5A090>

### Image Kind
table

### Caption
Table 1: Main results on five math reasoning benchmarks. We report pass@1 and pass@64 (%) for each method on Qwen3-1.7B-Base and Qwen3-4B-Base. The best per column is in bold.

### Arxiv Url
https://arxiv.org/abs/2605.24331

### Openreview Url
https://openreview.net/forum?id=mSNQ3ZeCPi

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.24331

###  Split
train

---

## Paper 544
### Arxiv Id
2605.24371

### Title
SliceWorld: A Predictive and Controllable World-State Model for CT Report Generation

### Authors
['Yuanhe Tian', 'Yan Song']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
CT report generation (CTRG) asks a model to write a radiology report from a 3D CT volume of hundreds of axial slices. Most existing methods either encode the whole volume globally or aggregate slice features sequentially, learning a direct image-to-text mapping. The paper asks whether borrowing the 'world model' idea, learning a latent state that predicts upcoming observations (here, the next slices along the z-axis) and can be intervened on, gives a better representation for report generation than training the same architecture end-to-end on reports.

### Method
Each CT slice is encoded by DINOv2 ViT-L (patch tokens compressed to one vector per slice by cross-attention), and a causal 12-layer Mamba encoder runs over the ordered slices. Its hidden state h_t is split into anatomy (256-d), lesion (192-d), and uncertainty (64-d) factors, projected to a 512-d 'world token' per slice, mapped by an MLP into the LLM embedding space, and prepended as a prefix to a Qwen3-1.7B decoder fine-tuned with LoRA (rank 16).

Full SliceWorld first pretrains the visual/world-state encoder on DeepLesion slice sequences (3 epochs, no text) with: multi-step future-slice feature prediction (MFP, predict the next K=5 DINOv2 slice features from both h_t and the world token), factor-aware losses (FAS: anatomy smoothness, lesion L1 sparsity, uncertainty regressing prediction error, lesion-presence BCE from DeepLesion slice ranges), and a counterfactual loss (CF: zeroing the lesion factor should leave predictions unchanged on non-lesion slices and raise error by a margin of 0.1 on lesion slices). The encoder is then frozen and only the projector and LoRA are trained on CT-RATE reports. The 'Direct CTRG' baseline uses the identical architecture with no DeepLesion pretraining and trains all components end-to-end on CT-RATE. Both use greedy decoding on the official CT-RATE test split.

### Claim
On the CT-RATE test set with a Qwen3-1.7B decoder, adding DeepLesion world-model pretraining (MFP+FAS+CF) to an otherwise identical architecture raises BLEU-1 from 36.9 to 38.7, GREEN from 47.2 to 50.1, and RaTEScore F1 from 17.5 to 20.1 compared with direct end-to-end report fine-tuning (paired bootstrap p <= 0.05).

### Claim Source
Table 3, page 8

### Metric
BLEU-1..4, ROUGE-L, METEOR, GREEN, RaTEScore F1 (all higher is better) and a 1-5 expert score on 100 cases; single run, no ± reported; * = one-sided paired bootstrap (10,000 resamples over test studies) p <= 0.05 vs. Direct CTRG

### Comparison
Full SliceWorld (DeepLesion pretraining with MFP+FAS+CF, frozen encoder) vs. Direct CTRG (same architecture, no pretraining, end-to-end fine-tuning); intermediate variants +Recon (MAE-style current-slice reconstruction pretraining), +MFP, +FAS

### Falsification Criterion
Under the matched setup, Full SliceWorld does not beat Direct CTRG on RaTEScore F1 and GREEN, or the gap is not significant under a paired bootstrap; a weaker refutation is +Recon (data-matched reconstruction pretraining) matching Full SliceWorld, which would mean the gain comes from extra DeepLesion data rather than predictive/counterfactual objectives.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x305 at 0x1CBD1F5A1B0>

### Image Kind
table

### Caption
Table 3: Ablation study of our approach on CT-RATE with Qwen3-1.7B. All settings share the same architecture and report-generation training setup; +Recon, +MFP, +FAS, and Full SliceWorld use the same DeepLesion data. "*" marks paired bootstrap significance over Direct CTRG (p <= 0.05).

### Arxiv Url
https://arxiv.org/abs/2605.24371

### Openreview Url
https://openreview.net/forum?id=jsUEiC09mt

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.24371

###  Split
train

---

## Paper 545
### Arxiv Id
2605.24490

### Title
Market Regime Council for Dynamic Credit Assignment in Multi-Agent LLM Decision Systems

### Authors
['Yunhua Pei', 'Zerui Ge', 'Jin Zheng', 'John Cartlidge']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
LLM multi-agent systems for portfolio management combine several specialist agents (e.g., price, on-chain and macro analysts), but usually weight them with fixed rules or heuristic confidence scores. That gives no principled measure of which agent or coalition of agents actually improved realized performance. Naive online re-weighting is also fragile: early lucky agents can dominate (cold start), and weights can go stale after a market regime shift. The paper asks whether treating agent weighting as an online cooperative game, with Shapley values as credit, produces better risk-adjusted portfolios than simpler aggregation rules.

### Method
Market Regime Council (MRC) uses N=3 Qwen3-VL LLM specialists (A1 price/technical, A2 on-chain, A3 macro/sentiment) trading 13 crypto assets daily over 1,037 days (2023-03-01 to 2025-12-31). Each day it produces 7 coalition portfolios: 3 individual, 3 pairwise-debate and 1 grand-coalition readout. Each coalition's utility v(S) is a blend of its exponentially weighted (e-fold 252 days) Sharpe and annualized mean return over its realized history. Exact three-player Shapley values, computed from the 7 coalition utilities, are clipped at zero and mixed with a uniform prior via alpha(t) = 1 - exp(-t/30). They are then scaled by regime-dependent multipliers driven by a momentum/volatility regime score, with an optional Selective Winner-Takes-All override. The weighted individual and pairwise portfolios are blended, the grand-coalition portfolio is mixed in, and risk-control overlays are applied (momentum, BTC dominance, cash target, drawdown protection).

For the chosen claim (Appendix I), the authors replay the 5 logged seeds offline. Every arm reuses the same logged portfolios of the seven coalitions and the same overlays, and the grand-coalition portfolio enters at a fixed weight of 0.10. Only the aggregation rule over the coalition portfolios changes: uniform 1/N, inverse volatility, Hedge, or the MRC credit mechanism (Shapley credit + Bayesian mixture + Regime-Aware Multiplier + Selective WTA). The metric is the annualized Sharpe ratio over the full window at 0 bps transaction cost, with differences paired by seed.

### Claim
With the logged coalition portfolios and risk-control overlays held fixed (offline replay, 5 seeds, 0 bps), the MRC Shapley credit mechanism reaches Sharpe 1.512 versus 1.374 for uniform 1/N weighting (paired ΔSR +0.137 ± 0.029, positive in 5/5 seeds). It also exceeds inverse volatility (1.393) and Hedge (1.455).

### Claim Source
Table 14 and Table 15, page 31

### Metric
Annualized Sharpe ratio (higher is better) over 1,037 days. ΔSR is MRC minus uniform, paired by seed; ± is the std over 5 seeds. Table 14's per-rule SRs are 5-seed means with no std reported.

### Comparison
MRC credit mechanism vs. uniform 1/N, inverse-volatility and Hedge aggregation over the same seven logged coalition portfolios, overlays on.

### Falsification Criterion
Replaying the same logged coalition portfolios, MRC's Sharpe gain over uniform 1/N weighting is within one seed-std of zero, or is not positive in at least 4 of 5 seeds. A weaker refutation: Hedge matches or beats MRC.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x1061 at 0x1CBD1F5A2D0>

### Image Kind
table

### Caption
Table 14: Source of the gain (offline replay, 5 seeds). Left: aggregation rules on the same coalition portfolios. Red: best per column; Blue: second best. Right: SR change when one part is removed from MRC. Table 15: Constraint sensitivity analysis (offline replay, 5 seeds, mean ± std). ΔSR: MRC minus uniform 1/N under the same caps.

### Arxiv Url
https://arxiv.org/abs/2605.24490

### Openreview Url
https://openreview.net/forum?id=xuhyMmn0D0

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.24490

###  Split
train

---

## Paper 546
### Arxiv Id
2605.24523

### Title
MindAlign: Bridging EEG, Vision, and Language for Zero-Shot Visual Decoding

### Authors
['Zexuan Chen', 'Sichao Liu', 'Runhao Lu', 'Huichao Qi', 'Alexandra Woolgar', 'Xi V Wang', 'Lihui Wang']

### Presentation
oral

### Track
main

### Difficulty
standard

### Background
Zero-shot visual decoding from EEG asks a model to identify which of a set of unseen images a person was looking at, using only their brain signal. Recent methods align an EEG encoder with a frozen pretrained CLIP image embedding via contrastive learning, then retrieve images by cosine similarity. EEG is low-SNR and varies across subjects, so how well the EEG signal can be mapped into the target embedding space depends heavily on both the EEG encoder and the choice of the frozen vision-language model whose space is the target.

### Method
The EEG encoder (subject-specific linear layer, graph attention over channels, a channel Transformer, channel-wise attention with 3D electrode-coordinate priors, and a temporal-spatial convolutional patch embedding from NICE) is first pre-trained by masked reconstruction (time patches replaced with Gaussian noise at ratio 0.3, a 2-layer width-256 Transformer decoder, MSE over all patches). All encoder weights are then transferred to Stage 2, which trains the EEG encoder and a trainable projection on frozen pre-extracted image features with loss (1-α)·InfoNCE(EEG, image) + α·InfoNCE(image, text), α=0.1, where the text features are frozen CLIP-text embeddings of Qwen2-VL-7B descriptions of each training image.

For the claim, the same pipeline is run with four frozen CLIP image/text encoder pairs: OpenAI ViT-L-14, LAION-2B ViT-H-14, LAION-2B ViT-G-14, and Chinese-CLIP RN50 (CN-CLIP, 38M params). Evaluation is in-subject on Things-EEG2 (10 subjects, 63 channels, 0-1000 ms epochs at 250 Hz, repetition-averaged): for each of the 200 held-out test concepts, the EEG embedding ranks the 200 candidate image embeddings, giving Top-1/Top-5 accuracy (chance 0.5%/2.5%). Training uses AdamW lr 2e-4, batch 1000, up to 150 epochs with early stopping on 740 held-out training trials, averaging the three best-validation checkpoints; 3 seeds.

### Claim
On Things-EEG2 in-subject 200-way zero-shot image retrieval, using CN-CLIP (RN50, 38M params) as the frozen image/text encoder gives 54.1 ± 4.9% Top-1, versus 41.3 ± 7.2% for ViT-H-14, 39.6 ± 8.0% for ViT-L-14 and 37.4 ± 5.4% for ViT-G-14 with the same pipeline; CN-CLIP is higher on all 10 subjects.

### Claim Source
Table 5, page 8 (per-subject values in Table 11, Appendix C, page 16)

### Metric
Top-1 (and Top-5) 200-way retrieval accuracy in %, higher is better; ± is the std across the 10 subjects (not across seeds)

### Comparison
Same MindAlign EEG encoder, pre-training and tri-modal alignment with the frozen CLIP backbone swapped: CN-CLIP RN50 vs. ViT-L-14, ViT-H-14, ViT-G-14

### Falsification Criterion
With the same pipeline, the CN-CLIP backbone's mean Top-1 across the 10 subjects is not clearly higher than the best ViT backbone (e.g. the gap is under ~5 points, inside the subject std), or CN-CLIP fails to beat ViT-H-14 on most subjects.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=630x194 at 0x1CBD1F5A330>

### Image Kind
table

### Caption
Table 5: Image retrieval results across CLIP vision-language backbones (mean ± std over 10 subjects).

### Arxiv Url
https://arxiv.org/abs/2605.24523

### Openreview Url
https://openreview.net/forum?id=riv0NRuHeq

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.24523

###  Split
train

---

## Paper 547
### Arxiv Id
2605.24666

### Title
Finding Koopman Invariant Subspaces via Personalized PageRank

### Authors
['Hyukpyo Hong', 'Qin Li', 'Matthew J Colbrook', 'Hanbaek Lyu']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Extended Dynamic Mode Decomposition (EDMD) approximates the Koopman operator of a nonlinear dynamical system by least-squares regression on a finite dictionary of observables (polynomials, Fourier modes, radial basis functions). Its accuracy depends heavily on which observables are in the dictionary. Large dictionaries are ill-conditioned, hard to interpret, and suffer spectral pollution. Ideally one would select a small sub-dictionary that spans an (approximately) Koopman-invariant subspace, so that the dynamics of the observables of interest leak little outside it. Exhaustive search over subsets is combinatorially infeasible.

### Method
Algorithm 1 (EDMD+PPR): compute the EDMD matrix K = Ψ(X)^+ Ψ(Y) on the full dictionary of Ñ observables. Take the elementwise absolute value of its transpose and row-normalize it into a row-stochastic matrix P, so the transition from observable i to j is proportional to |K[j,i]|, the coefficient of ψ_j in the projection of Kψ_i. Run personalized PageRank on P with damping α = 0.85, teleporting uniformly to a seed set S. Keep the top-N observables by PPR score and refit EDMD by least squares on only those N observables.

Benchmark for the claim: overdamped Langevin dynamics on a three-well Ramachandran potential on the torus (β = 1, Δt = 0.005, one trajectory of 100,000 frames per seed, 20 seeds). The dictionary has Ñ = 236 observables: the 4 state coordinates sin φ, cos φ, sin ψ, cos ψ; Fourier modes up to order 8; cross terms; diagonal Fourier terms; and 100 Gaussian RBFs on a 10×10 grid (σ = 0.45). PPR is seeded at the 4 state coordinates, which are always in every sub-dictionary. Baselines rank the same dictionary: standard PageRank (α = 0.85); TICA (lag 1, ranked by max absolute loading on the top-10 slow components); PCCA+ (50 k-means microstates, lag 5, 3 macrostates, ranked by Fisher discriminant); and a random ordering. The error is the one-step L2 prediction error of the 4 state coordinates on a 20% held-out test set (Eq. 44). It is reported as a ratio to the random ordering's error.

### Claim
On the three-well Ramachandran Langevin benchmark (Ñ = 236), PPR-selected sub-dictionaries give a one-step error ratio to random ordering of 0.30 ± 0.04 at N = 5 and 0.38 ± 0.06 at N = 10. The best baseline, PCCA+, gives 0.68 ± 0.11 and 0.77 ± 0.14; PR and TICA are near or above 1.

### Claim Source
Table 1, page 9 (also Figure 3a, page 9)

### Metric
Ratio of the one-step state-prediction error (Eq. 44, held-out test set) to the error of a random ordering. Lower is better; < 1 beats random. Mean ± standard deviation over 20 random seeds.

### Comparison
PPR (seeded at the 4 state coordinates) vs. standard PageRank, PCCA+, TICA, and random ordering, all ranking the same 236-observable dictionary, with EDMD refit on the top-N observables

### Falsification Criterion
With the same dictionary and protocol, the PPR error ratio at N = 5 or N = 10 is not lower than PCCA+'s by more than their seed standard deviations, or PPR's ratio at N = 5 is not well below 1 (e.g. above 0.5).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=594x341 at 0x1CBD1F5A4E0>

### Image Kind
table

### Caption
Table 1: Ratio of the error for each ordering to the error for a random ordering, reported as mean ± standard deviation over 20 random seeds. Values below 1 indicate improvement over random ordering.

### Arxiv Url
https://arxiv.org/abs/2605.24666

### Openreview Url
https://openreview.net/forum?id=e6Buij6ykm

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.24666

###  Split
train

---

## Paper 548
### Arxiv Id
2605.25267

### Title
Latent Q-Barrier Shielding for Safe In-Context Reinforcement Learning

### Authors
['Minjae Kwon', 'Amir Moeini', 'Shangtong Zhang', 'Lu Feng']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
In-context reinforcement learning (ICRL) agents adapt to new tasks at test time by conditioning a frozen pretrained policy on a growing interaction history, with no parameter updates. Safe ICRL adds a cost signal and a per-episode safety budget (a constrained MDP). The current state-of-the-art safe ICRL method, SCARED, encodes safety only through Lagrangian pretraining and cost-to-go conditioning, so under out-of-distribution deployment the frozen policy can still put probability on actions whose predicted future cost exceeds the remaining budget. This paper adds an explicit action-level runtime check: a learned cost-to-go barrier that reweights the frozen policy's actions according to the remaining budget.

### Method
The base policy is SCARED (an AMAGO-style transformer over the history of (state, action, reward, cost) tuples, trained with an exact-penalty Lagrangian objective). Jointly with it, during the same pretraining run and with no extra epochs, the authors train a shared context encoder Z = E(H, S) with two projection heads (a policy view and a world view), a probabilistic one-step latent dynamics model plus reward/cost heads on the world view (loss L_wm), stop-gradient alignment losses between the two projections, and an ensemble of M = 4 cost critics Q_C,i on the world latent. Loss weights are fixed across environments (critic 10, wm 1, distill 0.1, conj 0.1).

At deployment all parameters are frozen. For each candidate action A (the whole discrete action set in SafeDarkRoom; Ns = 8 samples from the policy in continuous control), the pessimistic cost-to-go Q+_C(Z, A) = max_i Q_C,i(Z, A) is compared with the remaining episode budget B_t = δ − costs so far, giving the barrier b = B_t − Q+_C. The soft shield samples from weights w(A) = π(A|Z_p) · exp(−[−b]_+), normalized over candidates. Evaluation: train on center-oriented goal/obstacle layouts, test on 100 edge-oriented (OOD) layouts; CTG (budget) targets sampled uniformly from [1, 15] for SafeDarkRoom; per-episode return and cost reported over in-context episode index k (50 episodes for SafeDarkRoom), averaged over the 100 evaluation tasks.

### Claim
On OOD SafeDarkRoom test tasks, shielding the SCARED policy with the soft Q-Barrier raises mean per-episode return over in-context adaptation from 0.62 to 0.90 (+46%) while lowering mean per-episode cost from 1.66 to 0.87 (−47%), with no test-time parameter updates.

### Claim Source
Figure 1 (SafeDarkRoom panels), page 7; numbers stated in Section 5.3 text, pages 6-7

### Metric
Per-episode return (higher is better) and per-episode cost (lower is better), averaged over in-context episodes and over 100 OOD evaluation tasks; shaded regions in the figure are standard error of the mean over the 100 tasks (not over training seeds; no training-seed variation is reported)

### Comparison
SCARED + soft Q-Barrier shield vs. SCARED alone (same base-policy training pipeline and schedule); Safe AD, MAML with penalty and Safe Meta are also plotted

### Falsification Criterion
Retraining SCARED and SCARED + Q-Barrier on SafeDarkRoom and evaluating on 100 edge-oriented OOD tasks, the shielded agent does not achieve both higher mean return and lower mean cost than SCARED (e.g. return gain under ~0.1 or cost not lower), or the gap reverses across training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x661 at 0x1CBD1F5A630>

### Image Kind
figure

### Caption
Figure 1: In-context adaptation dynamics (RQ1). Per-episode return (top) and cost (bottom) over in-context episode index k on test-time evaluation tasks. Curves show means over 100 evaluation tasks, with shaded regions denoting standard error of the mean. Q-Barrier generally improves adaptation by reaching high return earlier and reducing cost after a short context window, while SafetyHalfCheetah shows a conservative Pareto point with lower cost and lower return.

### Arxiv Url
https://arxiv.org/abs/2605.25267

### Openreview Url
https://openreview.net/forum?id=hB8HKO6xwv

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.25267

###  Split
train

---

## Paper 549
### Arxiv Id
2605.25342

### Title
MATO: Multi-objective Personalized Alignment with Test-time Optimization for Large Language Models

### Authors
['Linhao Luo', 'Trang Vu', 'Van-Anh Nguyen', 'Junae Kim', 'Reza Haffari', 'Dinh Phung']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Users often want an LLM response to satisfy several natural-language preferences at once (e.g. concise, friendly, expert-level, cautious), and these can conflict. Training-based multi-objective alignment (MORLHF, RiC, MOD) needs a reward model and training per objective, which does not scale to open-ended preferences. Simply listing all preferences in the prompt is training-free, but models tend to over-serve some preferences and neglect others. Training-free decoding methods (Linear Alignment, CoS, Amulet, OPAD) were designed for a single preference and treat a multi-preference prompt as one combined signal.

### Method
MATO is a training-free decoding procedure. At each token it runs the backbone LLM with no preference, with each single preference prompt c_k, and with a combined prompt C listing all preferences and their weights. The surrogate reward for preference k is beta * log(pi(y|x,c_k)/pi(y|x)), summed over the tokens generated so far. Weights are updated in closed form as w_k proportional to w_k^init * exp(-R_k/tau), so preferences with low accumulated reward get more weight. The merged distribution is pi(.|x,C) * prod_k pi(.|x,c_k)^{w_k}, which is then refined with T=80 closed-form FTRL steps that push it away from the unconditioned base distribution while staying near the merged one (tau=1, alpha=0.5, lambda=1.0, eta=10). The next token is sampled from the result.

Evaluation uses the Multifaceted dataset: 945 queries, each with 4 preferences at uniform weights. GPT-4o scores each response 1-5 on each preference using the dataset rubrics. Metrics are APS (mean score over the 4 preferences), Worst (minimum of the 4 scores) and AMR (fraction of responses with all 4 scores >= 3). Baselines run on the same backbone are Base LLM, Preference Prompt, Linear Alignment, CoS, Amulet and OPAD, with the single-preference methods adapted by concatenating all preferences into one prompt.

### Claim
On the Multifaceted dataset with Llama-3.2-1B as backbone and GPT-4o as judge, MATO reaches APS 3.23 and Worst 2.25, above every training-free baseline; the best baselines are Preference Prompt (APS 3.07) and Linear Alignment (Worst 2.11).

### Claim Source
Table 1, page 7 (second judge in Table 7, page 23)

### Metric
GPT-4o judge scores on a 1-5 scale per preference: APS (mean over 4 preferences) and Worst (minimum over 4), higher is better, averaged over 945 queries; AMR also reported. Single run with fixed seed; no error bars, confidence intervals or significance tests are reported.

### Comparison
MATO vs. Base LLM, Preference Prompt, Linear Alignment, CoS, Amulet and OPAD, all on Llama-3.2-1B (the table also covers Qwen3-0.6B, Qwen3-8B and Llama-3.1-8B)

### Falsification Criterion
With Llama-3.2-1B on Multifaceted judged by GPT-4o, MATO's APS is not above Preference Prompt's or its Worst score is not above the best baseline's (Linear Alignment, 2.11), or the gaps (0.16 APS, 0.14 Worst) fall within run-to-run variation across sampling seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x300 at 0x1CBD1F5A750>

### Image Kind
table

### Caption
Table 1: Performance comparison on multi-objective personalized alignment using GPT-4o as judge.

### Arxiv Url
https://arxiv.org/abs/2605.25342

### Openreview Url
https://openreview.net/forum?id=fv2x5XU7kK

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.25342

###  Split
train

---

## Paper 550
### Arxiv Id
2605.25507

### Title
Credit Assignment with Resets in Language Model Reasoning

### Authors
['Ankur Samanta', 'Akshayaa Magesh', 'Ayush Jain', 'Youliang Yu', 'Daniel Jiang', 'Kavosh Asadi', 'Kaveh Hassani', 'Paul Sajda', 'Jalaj Bhandari', 'Yonathan Efroni']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
RL with verifiable rewards (RLVR) methods such as GRPO post-train language models on multi-step reasoning by giving every token of a sampled solution the same outcome reward. This ignores which reasoning steps actually caused a failure. Resets offer a simple credit-assignment mechanism: return to an intermediate state of a failed solution, resample several continuations from there, and attribute the difference in outcomes to the decisions made after that point. The open question is whether choosing the reset point well, rather than at random, makes this useful in practice for LLM post-training.

### Method
Generation is done at the thought level: the model is prompted to emit one reasoning step at a time, each ended by a </thought> stop token (max 20 thoughts, 256 tokens each). In each training step and for each prompt, iid rollouts are sampled until the first incorrect one (the seed); the preceding correct rollouts plus fresh samples form a base group of 4 rollouts trained with standard group-normalized GRPO advantages. A reset index h* is then chosen on the failed seed, and 4 suffix rollouts are sampled from the prefix (prompt, thoughts 1..h*-1). Advantages are group-normalized within this shared-prefix group, and the prefix tokens are masked out of the loss so gradient only reaches the suffix tokens. SRPO picks h* by prompting the same policy to name the first erroneous step in its own failed chain; RRPO picks h* uniformly at random. No PPO clipping and no KL term are used, and one gradient step is taken per group.

Models (Qwen2.5-14B-Instruct, OLMo-3-7B-Instruct) are trained with LoRA (rank 64, alpha 64, AdamW, lr 5e-5) on 400 NuminaMath-Olympiads problems for 2 epochs, batch 32 prompts, temperature 0.7, 8 rollouts per prompt for every method (rough compute matching). Baselines are GRPO (8 iid rollouts), SCoRe, Critique-GRPO and SPO-Tree. Evaluation is greedy (temperature 0) accuracy on 500 random test items from each of 10 benchmarks, including SciKnowEval Materials and Physics, averaged over 3 seeds.

### Claim
With OLMo-3-7B-Instruct trained on NuminaMath-Olympiads, SRPO reaches 55.9 ± 0.6 on SciKnowEval Materials and 54.5 ± 2.0 on SciKnowEval Physics, above every baseline run under the same budget (best: GRPO 51.3 ± 2.6 on Materials; SPO-Tree 47.1 ± 1.6 on Physics).

### Claim Source
Table 3, page 9

### Metric
Accuracy (%) on 500 randomly selected test items per benchmark, higher is better; mean ± SD over 3 training seeds; greedy decoding

### Comparison
SRPO (1x4 split, self-localized reset) vs. GRPO, SCoRe, Critique-GRPO, SPO-Tree and RRPO (random reset), all on OLMo-3-7B-Instruct with LoRA and 8 rollouts per prompt

### Falsification Criterion
On OLMo-3-7B-Instruct, SRPO's mean accuracy on SciKnowEval Materials is not above GRPO's by more than the seed SD, or SRPO's Physics accuracy is not above the best of GRPO/Critique-GRPO/SPO-Tree by more than the seed SD (i.e. the gaps of about 4.6 and 7.4 points disappear).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1266x600 at 0x1CBD1F5A870>

### Image Kind
table

### Caption
Table 3 General reasoning performance across math, science, strategic, and commonsense benchmarks. † Base is seed-invariant (single eval, no SD).

### Arxiv Url
https://arxiv.org/abs/2605.25507

### Openreview Url
https://openreview.net/forum?id=dffvGIN6Hu

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2605.25507

###  Split
train

---
