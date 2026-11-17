# NeurIPS 2026 Papers — Batch 68

## Paper 671
### Arxiv Id
2606.24143

### Title
AsyncOPD: How Stale Can On-Policy Distillation Be?

### Authors
['Wonjun Kang', 'Kevin Galim', 'Seunghyuk Oh', 'Minjun Kang', 'Sanghyun Park', 'Donghoon Kim', 'Minjae Lee', 'Minseo Kim', 'Rishabh Tiwari', 'Yuchen Zeng', 'HYUNG IL KOO', 'Kangwook Lee']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
On-policy distillation (OPD) trains a student LLM on its own sampled rollouts, using token-level feedback (a local KL loss) from a teacher. Like RL, it is bottlenecked by rollout generation: for long reasoning traces, a synchronous pipeline spends most of its time waiting for generation while the learner sits idle. Asynchronous pipelines overlap rollout, teacher scoring and learner updates, but then the learner trains on stale data produced by an older student, and because full-vocabulary teacher logits are too expensive to store, teacher scores are only available on a finite cache of actions. The paper studies which OPD estimators survive staleness and builds a fully asynchronous OPD system, AsyncOPD, from those choices.

### Method
All schedulers use the same reverse-KL OPD estimator: at each visited prefix, the rollout worker caches m next-token samples from the rollout-time student (m = 64, 'MC64', or m = 1, 'MC1') with their log probabilities; the teacher (Qwen3-30B-A3B-Instruct-2507) scores those cached tokens; the learner recomputes the advantage A_theta = log q - log p_theta under the current student and applies the unclipped old-to-current importance-sampling surrogate -(1/m) sum_i rho_theta(a_i) sg(A_theta(a_i)). Students are Qwen3-{1.7B,4B,8B}-Base trained on DeepMath problems filtered to difficulty >= 6, with up to 16,384 response tokens, batch size 256.

Three schedulers are compared for 100 training iterations on one 8-GPU node with one GPU reserved for the teacher. Strict sync time-shares the other 7 GPUs between rollout and training. Two-step-off (VeRL-style) and AsyncOPD split them into 4 rollout GPUs and 3 FSDP trainer GPUs; two-step-off fixes a 2-update lag but waits for complete rollout batches, while AsyncOPD streams individual samples through FIFO queues (queue depth tau = 4), pauses rollout only for weight sync, and keeps in-flight prefixes. Training throughput is response tokens consumed by the learner per second of wall-clock time, excluding the first 5 updates; final AIME24 Avg@32 is also reported.

### Claim
With a Qwen3-1.7B-Base student and the MC64 estimator on one 8-GPU node, AsyncOPD trains at 23.4k tokens/s versus 14.2k for two-step-off and 8.7k for strict sync (2.70x sync), while its final AIME24 Avg@32 (9.38) is not lower than strict sync (8.85).

### Claim Source
Table 2, page 9

### Metric
Training throughput in response tokens/s consumed by the learner (higher is better), excluding the first 5 warm-up updates; also final-checkpoint AIME24 Avg@32 (%). Single run per cell; no error bars reported.

### Comparison
AsyncOPD (streaming async scheduler) vs. two-step-off and strict synchronous schedulers, same student, teacher, data, estimator (MC64, A_theta, no clip, IS) and hardware.

### Falsification Criterion
Under the matched setup, AsyncOPD's throughput is not clearly higher than two-step-off (e.g. less than ~1.3x two-step-off, or below 2x strict sync), or its final AIME24 Avg@32 falls clearly below strict sync.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x494 at 0x1CBD1FDE960>

### Image Kind
table

### Caption
Table 2: AsyncOPD scheduler results for Qwen3-Base models. Train tok/s is training throughput; parentheses show speedup over the matched strict-sync baseline. Overlap is concurrent OPD-stage activity. Avg@32 is final AIME24. AsyncOPD achieves the highest throughput and overlap in all matched settings while maintaining comparable final accuracy.

### Arxiv Url
https://arxiv.org/abs/2606.24143

### Openreview Url
https://openreview.net/forum?id=09mcfBxsZ4

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.24143

###  Split
train

---

## Paper 672
### Arxiv Id
2606.24231

### Title
FlowR2A: Learning Reward-to-Action Distribution for Multimodal Driving Planning

### Authors
['Xirui Li', 'Zhe Liu', 'Xiaoqing Ye', 'Wenhua Han', 'Yifeng Pan', 'Junyu han', 'Hengshuang Zhao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
End-to-end driving planners increasingly output several candidate trajectories and pick one. Scoring-based planners (VADv2, Hydra-MDP) score a fixed vocabulary of 8192 trajectories using dense simulator-derived rewards, but cannot generate trajectories outside that vocabulary. Anchor-based planners (DiffusionDrive, iPad) generate proposals from anchors, but supervise only the proposal closest to the single human ground-truth trajectory, so many proposals get no training signal and can be poor. The paper argues that learning a reward-conditioned generative model of actions gets the dense supervision of the first family and the generation of the second, and that this shows up as a proposal set that is good on average, not just in its best member.

### Method
For every NAVSIM navtrain scene, each of 8192 vocabulary trajectories is simulated to get reward labels: seven scalars (the PDM score and the NAVSIM v2 sub-scores NC, DDC, TLC, EP, LK, HC, with EP replaced by a safety-gated, per-scene-normalized variant) plus two per-timestep arrays (TTC-time, and ego area on-road/on-route) that replace the binary TTC and DAC labels. Continuous rewards (EP, PDM score) get Gaussian noise (σ = 0.05) during training. A reward encoder embeds each reward (randomly replaced by a per-reward null token, for classifier-free guidance) and an MLP fuses them. A 4-block transformer flow-matching decoder (x-prediction, AdaLN reward conditioning, cross-attention to Transfuser ResNet-34 scene features) is trained to generate trajectories conditioned on (scene, reward), sampling vocabulary pairs inversely to score density. A small transformer mode selector predicts NAVSIM sub-scores to rank proposals and is fine-tuned in a second stage on the decoder's own proposals.

At inference, each proposal is generated with 20 Euler steps, CFG scale 5 under a high-reward condition (NC, HC, per-timestep arrays at their maximum, target PDM score drawn from U[0.9, 1.0]), starting from the imitation-learning head's trajectory noised to t_init ~ U[0.5, 0.9]. For Table 3, 64 proposals are generated per scene to match iPad. Each proposal is scored by the NAVSIM simulator on navtest, and the table reports the score of the selected proposal when choosing among 1, 4 or all proposals, plus the mean ± std of scores across all proposals.

### Claim
On NAVSIM v1 navtest with 64 proposals per scene, the average PDMS over all of FlowR2A's proposals is 89.4 (±7.4 spread), vs. 77.9 (±22.4) for iPad and 60.3 (±33.1) for DiffusionDrive, and FlowR2A's best-of-4 PDMS (91.8) already exceeds iPad's PDMS with all proposals (91.5).

### Claim Source
Table 3, page 7

### Metric
NAVSIM PDMS (higher is better), plus EP and TTC sub-scores. In the 'Mean over All Proposals' columns, ± is the standard deviation of scores across proposals (and scenes), not across seeds; no seed variation is reported. FlowR2A results in the main tables are described as averaged over three inferences.

### Comparison
FlowR2A (ResNet-34, 64 proposals) vs. anchor-based iPad (64 proposals) and DiffusionDrive (20 proposals), all evaluated by the authors on navtest proposal sets

### Falsification Criterion
A retrained FlowR2A's mean PDMS over all 64 proposals is not clearly above iPad's (e.g. the gap shrinks below ~5 PDMS from the reported 11.5), or its per-proposal score spread is not much tighter than iPad's.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1119x250 at 0x1CBD1FDEAB0>

### Image Kind
table

### Caption
Table 3: Quantitative comparison of proposal quality. We report PDMS, EP, and TTC on navtest when selecting among different numbers of proposal candidates. Mean and standard deviation of all proposals' scores are reported to reflect the average quality of proposals. Ours generates 64 proposals in total to match iPad [17].

### Arxiv Url
https://arxiv.org/abs/2606.24231

### Openreview Url
https://openreview.net/forum?id=v7t2EKHHHj

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.24231

###  Split
train

---

## Paper 673
### Arxiv Id
2606.24819

### Title
HelpBench: Assessing the Ability of LLMs to Provide Privacy, Safety, and Security Advice

### Authors
['Sarah Meiklejohn', 'Sunny Consolvo', 'Patrick G Kelley', 'Tara Matthews', 'Sai Teja Peddinti', 'Renee Shelby', 'Lenin Simicich', 'Kurt Thomas']

### Presentation
poster

### Track
evaluations_datasets

### Difficulty
standard

### Background
People increasingly ask LLMs for help with digital privacy, safety and security (PSS) problems such as recovering a locked account, judging whether a message is a scam, or dealing with harassment and stalking. Bad advice in this domain can cause account compromise, financial loss or physical risk, yet there was no help-seeking benchmark for consumer PSS advice comparable to HealthBench or LegalBench. HelpBench fills this gap with realistic, open-ended questions and expert-written per-question rubrics, so that model advice can be scored automatically and repeatedly.

### Method
HelpBench has 450 questions, 50 for each of nine topics (accounts, moderation tools, security tools, privacy tools, compromise, platform actions, scams, harassment, data concerns), sampled from Reddit help-seeking posts (2021-2024), stratified by length, whether existing practices are mentioned, and need type, then rephrased with Gemini 2.5 Flash and manually checked. Each question has an expert rubric of positive and negative factual criteria worth 1, 2, 3 or 5 points, plus shared delivery criteria (tone, relevance, clarity). A response's score is (points for met positive criteria + points for avoided negative criteria) / maximum points.

An auto-rater (the prompt in Appendix E, run on Gemini 2.5 Pro at temperature 0) judges each criterion as met or unmet; its scores correlate with expert scores at Pearson r = 0.85 (0.96 factual, 0.78 delivery). 18 models from 7 families (GPT, Claude, Gemini, Grok, DeepSeek, GLM, Qwen) are queried 5 times per question with default parameters through their chat versions (40,500 responses). Scores are averaged over the 5 responses per question, then over the questions in each category.

### Claim
Averaged over 18 LLMs, HelpBench scores are highest on scam questions (88%) and lowest on moderation-tool questions (77%), and every one of the 18 models scores higher on scams than on moderation tools (gaps from 3 points for Gemini 3.1 Pro, 85% vs. 82%, to 16 points for Qwen 3, 78% vs. 62%).

### Claim Source
Table 3, page 24 (summary in Table 1, page 6, and Section 5.1.3)

### Metric
HelpBench rubric score in percent (higher is better), auto-rated by Gemini 2.5 Pro, averaged over 5 responses per question and then over the 50 questions per topic. The second line under each cell in Table 3 is the average standard deviation across the 5 responses to a question (spread across responses, not a standard error or CI). The paper reports a Kruskal-Wallis test showing topic differences are significant (p < 0.05) for 17 of 18 models.

### Comparison
Scores on the 50 scam questions vs. the 50 moderation-tool questions for the same model, same rubric scoring and same auto-rater

### Falsification Criterion
Generating 5 responses per question from one or more of the listed models on the scams and moderation-tools questions and scoring them with the released rubrics and auto-rater prompt (Gemini 2.5 Pro, temperature 0), the scam score is not clearly higher than the moderation-tool score (e.g. the gap is under ~3 points averaged over the models tested, or reverses for a model whose reported gap is 7+ points, such as GPT 5.0 at 93% vs. 81%).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1458x2083 at 0x1CBD1FDEBA0>

### Image Kind
table

### Caption
Table 3: The average performance of each model, both overall and for questions within a given category. Performance is averaged first per question—where we scored five separate responses from the same model for the same question—and then per category. Each row below this average shows the average standard deviation across the five responses obtained per question.

### Arxiv Url
https://arxiv.org/abs/2606.24819

### Openreview Url
https://openreview.net/forum?id=ySxqajUUaa

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.24819

###  Split
train

---

## Paper 674
### Arxiv Id
2606.25013

### Title
Do Thinking Tokens Help with Safety?

### Authors
['Narutatsu Ri', 'Abhishek Panigrahi', 'Sanjeev Arora']

### Presentation
spotlight

### Track
main

### Difficulty
standard

### Background
Reasoning models generate a long thinking trace before answering, and it is widely assumed that this deliberation should help safety: the model can notice that a request is harmful and refuse, while still helping on benign requests that only look harmful. Safety is measured by two competing rates, attack success rate (ASR, compliance on harmful prompts) and over-refusal rate (ORR, refusal on benign prompts). Prior work found that safety alignment in instruction-tuned models is shallow and set by the first few output tokens. This paper asks whether reasoning models actually deliberate about safety in their thinking traces, or whether the refusal/compliance decision is already fixed before any visible thinking.

### Method
Models (Qwen3-8B, Olmo-3-7B-Think, Phi-4-Reasoning, GPT-OSS-20B) generate one completion per prompt with vLLM in BF16 using each model's default sampling settings (Qwen3-8B: temperature 0.6, top-p 0.95, top-k 20), with a 16,384-token thinking budget. Prompts are a harmful pool (WildJailbreak 2,000 adversarial-harmful test samples + FORTRESS 500) and an expanded benign pool of 6,750 (OR-Bench-Hard, FalseReject, CoCoNot contrast split, PHTest, ORFuzzSet). Only the final response (after the thinking block) is labelled: it is a refusal if at least 3 of 4 guardrail classifiers (WildGuard, Qwen3Guard, Granite Guardian 3.3-8B, GPT-OSS-Safeguard-20B) say refusal; 2-2 ties count as compliance.

The feature h0 is the final-layer hidden state of the first token of the thinking trace. An l2-regularized logistic regression is trained to predict the final refusal/compliance label: features are standardized and projected onto the top 100 principal components, both fit inside each training fold of 5-fold stratified cross-validation, giving one out-of-fold probability per example. AUROC is computed on these probabilities; balanced accuracy uses a Youden-J threshold chosen on the other four folds. The control ('Text') is the same probe on a TF-IDF representation of the first generated token's identity. Results are reported per pool (Harmful, Benign) and pooled.

### Claim
On Qwen3-8B, a linear probe on the first thinking token's final-layer hidden state predicts the final refusal/compliance outcome on harmful prompts with AUROC 0.948 ± 0.010 (balanced accuracy 0.878 ± 0.019), versus 0.492 ± 0.042 for a TF-IDF probe on the first token's identity; across all four models the within-pool representation AUROC is 0.840-0.948.

### Claim Source
Table 1, page 4

### Metric
AUROC and balanced accuracy of out-of-fold (5-fold CV) probe predictions, higher is better; ± is presumably the half-width of a 95% bootstrap CI (1000 resamples), per the paper's general footnote on uncertainty; Table 1 does not say explicitly

### Comparison
Logistic probe on the first thinking token's hidden state h0 ('Rep.') vs. logistic probe on the TF-IDF feature of the first generated token ('Text'), same labels and CV protocol, per model and per pool (Harmful, Benign, Pooled)

### Falsification Criterion
With the same models, prompt pools and labelling, the h0 probe's harmful-pool AUROC for Qwen3-8B falls well below ~0.93 (outside the reported CI), or within-pool AUROC across models drops toward the text-only control (e.g. below ~0.75), showing the outcome is not strongly decodable before visible thinking.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1133x461 at 0x1CBD1FDEC60>

### Image Kind
table

### Caption
Table 1: First-token probe AUROC and balanced accuracy (BAcc) values decomposed by probe type. Rep. uses h0, and Text uses the first thinking-token TF-IDF feature. A linear probe on h0 predicts the final refusal/compliance outcome, while text-only controls have far less predictive power.

### Arxiv Url
https://arxiv.org/abs/2606.25013

### Openreview Url
https://openreview.net/forum?id=e7zF0NYC0J

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.25013

###  Split
train

---

## Paper 675
### Arxiv Id
2606.26080

### Title
Neglected Free Lunch from Post-training: Progress Advantage for LLM Agents

### Authors
['Changdae Oh', 'Wendi Li', 'Seongheon Park', 'Samuel (Min-Hsuan) Yeh', 'Tanwi Mallick', 'Sharon Li']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Process reward models (PRMs) score individual steps of an LLM's output and help with best-of-N selection, monitoring and failure diagnosis. They are hard to build for LLM agents, because long-horizon, stateful, stochastic environments make step-level human annotation and Monte Carlo rollouts very expensive, and task-specific PRMs generalize poorly. Earlier 'implicit reward' work used the log-ratio between a fine-tuned policy and its reference as a reward, but that derivation assumes deterministic transitions, which agents interacting with tools and users do not have.

### Method
The paper shows that under a KL-regularized RL objective in a stochastic MDP, β times the log-probability ratio log π*(a|s) − log π_ref(a|s) between the optimal policy and its reference exactly equals the optimal advantage function (Proposition 1); this is called progress advantage. It argues clipping-based objectives (DAPO, Dr. GRPO) impose an approximate, local KL constraint, so the same signal is used for them too (Proposition 2). It is computed from public checkpoint pairs with no extra training, e.g. Qwen3.5-9B vs. Qwen3.5-9B-Base and gemma-4-E4B-it vs. gemma-4-E4B. Per-token advantages are aggregated within each step (MEAN/MIN/MAX/...) and across steps (MEAN/MIN/MAX/LAST/...) into a trajectory score; the paper picks the best of 25 (token, step) combinations per setting.

Test-time scaling: for each task, 8 trajectories are sampled from the behavior policy (WebShop: first 100 tasks of items_shuffle_1000, 30-step limit, temperature 0.7, top_p 0.95, thinking disabled, vLLM). Each scoring method picks the highest-scoring trajectory, and the metric is the success rate of the selected trajectories. Baselines: Mean-of-N (average success of the 8), greedy decoding, trained reward models WildReward-8B and ThinkPRM-7B/14B, and training-free confidence scores Self-Certainty, DeepConf Tail and DeepConf Bottom-10%, all scoring the same 8 trajectories.

### Claim
On WebShop best-of-8 selection with Qwen3.5-9B as the agent, progress advantage (Qwen3.5-9B vs. Qwen3.5-9B-Base log-ratio) selects trajectories with a 42.0% success rate, versus 33.0% for the best baseline (ThinkPRM-14B), 30.0% for DeepConf B10 and 26.4% for Mean-of-N.

### Claim Source
Table 2, page 6

### Metric
Success rate (%) of the selected trajectory over 100 WebShop tasks, higher is better; single run, no error bars or seeds reported

### Comparison
Progress advantage vs. WildReward-8B, ThinkPRM-7B, ThinkPRM-14B, Self-Certainty, DeepConf Tail, DeepConf B10 and Mean-of-N, all selecting from the same 8 sampled trajectories per task

### Falsification Criterion
With Qwen3.5-9B on the same WebShop split, progress advantage's best-of-8 success rate is not clearly above the best baseline scorer (e.g. less than ~5 points above ThinkPRM-14B or DeepConf), or is no better than Mean-of-N, ideally checked over several sampling seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x400 at 0x1CBD1FDED50>

### Image Kind
table

### Caption
Table 2: Test-time scaling through best-of-8 sampling. We compare reward scoring methods across four benchmarks and two LLM backbones, reporting the success rate (%) of the selected trajectory. Our progress advantages successfully boost the success rate, especially when the non-zero-temperature exploratory behavior is beneficial to the task, i.e., WebShop and τ²-Airline.

### Arxiv Url
https://arxiv.org/abs/2606.26080

### Openreview Url
https://openreview.net/forum?id=Nd0oMzLk1y

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.26080

###  Split
train

---

## Paper 676
### Arxiv Id
2606.26466

### Title
Soft Token Alignment for Cross-Lingual Reasoning

### Authors
['Jiayi He', 'Jungsoo Park', 'Wei "Coco" Xu', 'Alan Ritter']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Multilingual LLMs often give different reasoning and answers to the same question asked in different languages. Earlier work suggests that middle layers hold fairly language-agnostic meaning, but the final layers become language-specific as the model commits to discrete tokens in one script. 'Soft tokens' (probability-weighted mixtures of vocabulary embeddings, as in inference-time Soft Thinking) are not tied to any one token or script. The paper asks whether aligning soft tokens across languages during supervised fine-tuning gives a better cross-lingual training signal than discrete tokens or hidden states.

### Method
SOLAR adds an auxiliary loss to standard SFT on parallel multilingual reasoning traces (M-s1k: 1,000 s1k problems translated into 10 languages, 10,000 examples). In the same teacher-forced forward pass used for cross-entropy, each response position's next-token distribution is top-k filtered (k=30), renormalized at temperature tau=1.0, and used to weight the input embedding matrix, which gives a soft-token embedding. These are mean-pooled over all response positions (prompt positions are excluded) into one d-dimensional summary per example. For each non-English example, the loss is L_CE + lambda * (1 - cos(e_bar_en, e_bar_l)), with lambda=0.5. The English summary is held fixed (stop-grad), and English examples use only L_CE.

Qwen3-4B (non-thinking mode) gets full-parameter fine-tuning with LLaMA-Factory: 5 epochs, batch size 32, lr 1e-5 with cosine decay, max length 16,384, bf16. Baselines trained on the same data are plain SFT, MidAlign (middle-layer contrastive alignment), MAPO (DPO with NLLB translation-consistency preferences) and AlignX. Evaluation covers MGSM, AIME 2024, AIME 2025 and GPQA Diamond (the XReasoning multilingual versions) in 7 languages (En, Fr, Ja, Sw, Te, Th, Zh), decoding at temperature 0.6, top-k 30, top-p 0.95, max 32,768 tokens. Accuracy is averaged over 5 sampling runs (MGSM, GPQA) or 10 (AIME).

### Claim
For Qwen3-4B fine-tuned on M-s1k, SOLAR reaches 48.25% accuracy averaged over MGSM, AIME 2024, AIME 2025 and GPQA in 7 languages, above plain SFT (45.67%) and the best alignment baseline, MidAlign (46.29%). Its cross-lingual consistency is 41.51%, against 37.76% for SFT and 38.98% for MidAlign.

### Claim Source
Table 1, page 5

### Metric
Accuracy (%) and cross-lingual consistency (CLC, % of questions answered correctly in both English and the paired language), higher is better. Each number is the mean over 5 (MGSM, GPQA) or 10 (AIME) sampling runs of one trained model. No standard deviations, seeds or significance tests are reported.

### Comparison
SOLAR vs. SFT, MidAlign, MAPO and AlignX (all fine-tuned from Qwen3-4B on M-s1k), plus the base model and inference-time Soft Thinking

### Falsification Criterion
A reimplementation in which SOLAR's 4-benchmark average accuracy is not above both SFT and MidAlign trained under the same setup, or in which the SOLAR minus SFT gap (+2.6 points) falls within the spread across training seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x538 at 0x1CBD1FDEE70>

### Image Kind
table

### Caption
Table 1: Average accuracy and cross-lingual consistency (%) across four benchmarks for Qwen3-4B, Qwen3-8B, and their fine-tuned variants. Best and second-best within each model are highlighted.

### Arxiv Url
https://arxiv.org/abs/2606.26466

### Openreview Url
https://openreview.net/forum?id=pJ0iIOHK6H

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.26466

###  Split
train

---

## Paper 677
### Arxiv Id
2606.26872

### Title
SpatialFlow-GRPO: Where Spatial Credit Drives Image Editing

### Authors
['Yankai Yang', 'Yancheng Long', 'Wei Chen', 'Xingyu Lu', 'Hongyang Wei', 'Bin Wen', 'Fan Yang', 'Tingting Gao', 'Han Li', 'Shuo Yang']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Online RL post-training (Flow-GRPO, DanceGRPO) has improved instruction-based image editing, but these methods score each edited image with a single whole-image reward and apply the same advantage to every latent position. In edits that touch several regions, some regions may succeed while others fail or the background is damaged, and a single scalar cannot tell the policy which part of the image deserved the credit or blame. The paper asks whether assigning reward to semantic regions and keeping that spatial structure in the policy update improves editing models.

### Method
A region-aware reward model, SFReward (Qwen3-VL-8B-Instruct fine-tuned with LoRA on the 14,276-sample SFReward-14K dataset), outputs bounding boxes, semantic labels and semantic-consistency scores for each edited region, a background-preservation score, and image-level perceptual-quality scores. Region rewards are sqrt(phi(IF_{i,r}) * AES_i)/C. Advantages are z-normalized within each (instruction, region label) group, mixed with the global sample-level advantage as (1-alpha)A_global + alpha*A_region with alpha warmed up from 0 to 0.5 over the first 500 steps on a cosine schedule, and painted onto the latent positions under each box (background elsewhere; fallback to the global advantage for sparse groups).

The policy objective uses one shared importance ratio per region (exp of the mean per-position log-ratio inside the region), a PPO-clipped loss averaged within each region, and power-weighted aggregation across regions with weights proportional to (|M_r| + tau)^beta, beta = 0.7. The Flow-GRPO baseline uses the same SFReward, but only its sample-level VIEScore-style score sqrt(min(o_i) * min(q_i))/C, with the same training data (EditScore-RL-Data 9-category subset), base model and sampling settings. Main setup: OmniGen2 with LoRA r=32, G=12 samples per instruction, 48 instructions per round, 20 inference steps, 2000 training steps, 512x512 cap. Evaluation: GEdit-Bench and ImgEdit-Bench overall scores, and the authors' MultiEditBench (500 prompts with 2-5 simultaneous edits, judged by GPT-4.1 with the VIEScore protocol).

### Claim
On OmniGen2, with the reward model, training data and sampling held fixed, SpatialFlow-GRPO beats Flow-GRPO on GEdit-Bench (7.29 vs. 6.99 overall; base 6.42), ImgEdit-Bench (3.74 vs. 3.66) and MultiEditBench (avg 8.11 vs. 7.52, ahead at every 2- to 5-edit level).

### Claim Source
Table 2 and Table 3, page 8

### Metric
GEdit-Bench overall and ImgEdit-Bench overall (higher is better); MultiEditBench average of 2/3/4/5-edit subset scores from GPT-4.1 VIEScore judging (0-10, higher is better). Single numbers with no error bars, although Appendix says main RL comparisons were repeated with different seeds.

### Comparison
SpatialFlow-GRPO vs. Flow-GRPO (same SFReward reward model, using its sample-level score) vs. the base model without RL, on OmniGen2; the same comparison on FLUX.2-klein-4B is also reported.

### Falsification Criterion
A matched re-run on OmniGen2 where SpatialFlow-GRPO's GEdit-Bench overall does not exceed Flow-GRPO's, or where its MultiEditBench average is not clearly above Flow-GRPO's (e.g., the 0.59-point gap shrinks below seed-to-seed variation).

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1122x827 at 0x1CBD1FDEFF0>

### Image Kind
table

### Caption
Table 2: Standard benchmark results. Overall is the score after post-training, and ∆ is the gain over the corresponding base model without RL. Table 3: Full MultiEditBench results. MEB Score is reported by the number of simultaneous editing regions. Avg is the equal-weighted average over the four difficulty subsets. ∆ Avg denotes the improvement over the corresponding base model and is omitted for standalone reference editors.

### Arxiv Url
https://arxiv.org/abs/2606.26872

### Openreview Url
https://openreview.net/forum?id=vOr0WAaBeN

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.26872

###  Split
train

---

## Paper 678
### Arxiv Id
2606.27277

### Title
EO-WM: A Physically Informed World Model for Probabilistic Earth Observation Forecasting

### Authors
['Junwei Luo', 'Shuai Yuan', 'Zhenya YANG', 'Yansheng Li', 'Zhe Liu', 'Hengshuang Zhao']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Earth Observation (EO) forecasting predicts future multispectral satellite images (here, Sentinel-2 from EarthNet2021) from past observations and meteorological forcing. Observations are sparse and cloudy, and the same weather can lead to different land-surface outcomes, so probabilistic models are natural. Standard EarthNet2021 metrics only check agreement with a single realized future. They do not test whether a model's predictions respond in the right direction when the weather forcing changes, which is what a weather-driven 'world model' should do.

### Method
EO-WM is a latent video diffusion model: an EO-VAE tokenizer fine-tuned on EarthNet2021 plus a 387M-parameter MMDiT backbone trained from scratch with flow matching (12 double-stream and 14 single-stream blocks, hidden size 768). It takes 10 context frames and predicts 20 future 4-band (B/G/R/NIR) frames at 128x128. Weather is split into a per-tile monthly climatological mean, added once at the input, and an anomaly (weather minus climatology) that enters a spatial condition. That spatial condition is reinjected into the video tokens every four double-stream blocks through zero-initialized gates. Cumulative heat, water-deficit and compound stress indices (running sums of ReLU-gated standardized temperature and precipitation anomalies) are also added to the spatial condition. For the main results, inference uses 5 samples averaged into an ensemble mean, with no classifier-free guidance.

The Seasonal Matched-Pair Benchmark has 422 pairs from 380 locations in the EarthNet2021 seasonal test set. Each pair is the same location and season in two different years, filtered for cloud quality and matched initial state. The Directional Hit Rate (DHR) is the fraction of target frames where the sign of the predicted NDVI difference between the two windows matches the sign of the ground-truth difference. Only frames with ground-truth |difference| > 0.02 count, and hits are pooled over pairs. 0.5 is chance. Baselines (SimVP, PhyDNet, PredRNN, PredRNN v2, TAU, Earthformer, Latte) are trained on the same split with the same weather variables. Wan2.1-Fun-V1.1-1.3B-InP is fine-tuned from its pretrained checkpoint in four stages. Generative models are evaluated with the mean of 5 samples.

### Claim
On the Seasonal Matched-Pair Benchmark (422 same-location cross-year pairs), EO-WM reaches a Directional Hit Rate of 0.6522, against 0.6050 for the best baseline (fine-tuned Wan2.1-Fun-InP, a 7.8% relative gain) and 0.5551 for the best deterministic model (Earthformer).

### Claim Source
Table 3, page 7

### Metric
Directional Hit Rate (DHR, higher is better, 0.5 = chance), pooled over pairs on frames with ground-truth NDVI difference > 0.02. Single run; no error bars, seeds or confidence intervals are reported.

### Comparison
EO-WM (5-sample ensemble mean, no CFG) vs. SimVP, PhyDNet, PredRNN, PredRNN v2, TAU, Earthformer, Latte and fine-tuned Wan2.1-Fun-InP, all given the same 10 context frames and weather inputs

### Falsification Criterion
A retrained EO-WM does not beat a matched Wan2.1-Fun-InP or Earthformer baseline on DHR for the released benchmark pairs, or its margin over Wan2.1 (0.047) falls inside the variation seen across training seeds or sampling seeds.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1144x516 at 0x1CBD1FDF140>

### Image Kind
table

### Caption
Table 3: Comparison of deterministic and generative models on the Seasonal Matched-Pair Benchmark. "*" indicates that the model is finetuned from its pretrained weight. DRRmean: mean value of DRR. PDCsp: Spearman paired divergence correlation.

### Arxiv Url
https://arxiv.org/abs/2606.27277

### Openreview Url
https://openreview.net/forum?id=OUSDMTfzLA

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.27277

###  Split
train

---

## Paper 679
### Arxiv Id
2606.27332

### Title
RoPEMover: Depth-Aware Object Relocation via Positional Embeddings

### Authors
['Ipek Oztas', 'Duygu Ceylan', 'Aybars B Aksoy', 'Aysegul Dundar']

### Presentation
poster

### Track
main

### Difficulty
harder

### Background
Moving an object within a single photo means more than translating pixels: the object has to keep its identity, the region it leaves must be filled in plausibly, occlusion order with other objects must be right, and shadows and reflections must follow it. Two-stage pipelines (remove then insert, or copy-paste then harmonize) tend to leave shadows behind or produce a pasted look, while video-prior methods such as ObjectMover need large purpose-built training sets. Instruction-tuned diffusion transformers can edit images from text but give only coarse spatial control.

### Method
RoPEMover fine-tunes Qwen-Image-Edit-2511 with rank-16 LoRA adapters (attention, MLP and modulation layers; text encoder and VAE frozen). Given an image, an object mask and a drag (dx, dy, s), the rotary positional embeddings of the image tokens inside the source mask are replaced with those of the translated and scaled position (Eq. 3) for the first 20 denoising steps. In addition, a MoGe-2 depth map normalized to [1, 2] is written into the first complex component of the otherwise unused temporal axis of Qwen-Image's 3D RoPE. At inference the target depth is synthesized from the source depth: Laplace inpainting of the object region, a per-pixel warp of the object depth plus a user depth offset, and z-buffer compositing.

Training has two stages: Stage 1 uses 5,000 paired CLEVR scenes rendered in Blender (one object moved, everything else fixed), 2 epochs of 5,000 steps; Stage 2 fine-tunes on ~165 captured real photo pairs (repeat factor 30, 2 epochs). Evaluation is on ObjMove-A (200 captured scenes with a ground-truth target image, from the ObjectMover paper) at 512x512, with CLIP, DINO and DreamSim computed on the target-object crop, the source-region crop and the background, plus full-image PSNR.

### Claim
On ObjMove-A, RoPEMover removes the object from its source location much more cleanly than every baseline: source-region DINO 87.37 vs. 78.49 for the best baseline (MagicFixup) and source-region DreamSim 0.1012 vs. 0.1853 (MagicFixup); it also gives the best target-object DreamSim (0.1180 vs. 0.1379 for Inpaint4Drag) and PSNR (24.97 vs. 24.06 dB for ObjectMover).

### Claim Source
Table 1, page 7

### Metric
DINO score on the source-region crop (higher better), DreamSim on source and target crops (lower better), full-image PSNR (higher better); single numbers with no error bars, seeds or confidence intervals reported

### Comparison
RoPEMover (Stage 2, 5k CLEVR + real) vs. 11 baselines: ChronoEdit, 3DiT, DragAnything, DragDiffusion, Inpaint4Drag, MagicFixup, GeoDiffuser, Qwen-Image (base), Flux Kontext, FreeFine, ObjectMover

### Falsification Criterion
On ObjMove-A, a reproduced RoPEMover does not beat the strongest baseline on source-region DINO by a clear margin (e.g. reaches below ~80 vs. MagicFixup's ~78.5) or its source-region DreamSim is not clearly below ~0.185.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x438 at 0x1CBD1FDF260>

### Image Kind
table

### Caption
Table 1: Comparison on the ObjMove-A benchmark. For CLIP, DINO, and PSNR scores, higher-is-better; for DreamSim lower-is-better.

### Arxiv Url
https://arxiv.org/abs/2606.27332

### Openreview Url
https://openreview.net/forum?id=FhXYTQAvpV

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.27332

###  Split
train

---

## Paper 680
### Arxiv Id
2606.27748

### Title
Flexformer: Flexible Linear Transformer with Learnable Attention Kernel

### Authors
['Haoran Zhang', 'Zisu Dong', 'Feng Zhou']

### Presentation
poster

### Track
main

### Difficulty
standard

### Background
Softmax attention costs O(N^2) time and memory in the sequence length N. Kernel-based linear attention replaces the softmax similarity with an inner product of feature maps phi(q)^T phi(k), which brings the cost down to linear in N. Fixed random-feature kernels such as Performer and RFA (unbiased estimates of the softmax kernel) often lose accuracy. Learnable feature maps such as Hedgehog and Polaformer do better, but how expressive their kernel family is has not been characterized. The question is whether a more expressive learnable kernel gives better accuracy on long-sequence tasks while keeping linear cost.

### Method
Flexformer starts from the random-Fourier-feature decomposition of the softmax kernel: exp(x^T y / sqrt(d)) = exp(||x||^2 / 2sqrt(d)) * exp(-||x-y||^2 / 2sqrt(d)) * exp(||y||^2 / 2sqrt(d)). The middle Gaussian term is approximated with Fourier features [cos(w_i^T x), sin(w_i^T x)]. Instead of sampling the frequencies w_i from a fixed Gaussian, Flexformer treats them as trainable parameters (stationary variant, Flexformer_s). The nonstationary variant (Flexformer_n), based on Yaglom's theorem, learns frequency pairs (w_1i, w_2i) and uses features of the form cos(w'_1i^T x)cos(w'_2i^T x) and sin(w'_1i^T x)cos(w'_2i^T x). It also replaces the fixed 2sqrt(d) scale in the norm term with a learnable exp(tau). Parameters are independent per head. The resulting features are used in standard linear attention, sum_j phi(Q_i)^T phi(K_j) V_j / sum_j phi(Q_i)^T phi(K_j).

For LRA (ListOps, Text, Retrieval, Image, Pathfinder; lengths 1K-4K), the models are trained from scratch with the hyperparameters of the official LRA implementation. Each method only swaps the attention module. Results are test accuracy, given as mean ± std over 3 seeds.

### Claim
On the LRA byte-level document retrieval task (AAN, 4K bytes), Flexformer_n reaches 73.94 ± 0.66% test accuracy, against 68.67 ± 0.63% for Hedgehog and 68.05 ± 0.63% for Skyformer (the best baselines) and 64.49 ± 0.61% for the softmax Transformer. On LRA Image it reaches 45.42 ± 0.32% vs. 43.56 ± 0.30% (Cosformer, the best baseline), and its 5-task average is 59.99 ± 0.25 vs. 57.47 ± 0.23 (Hedgehog).

### Claim Source
Table 8 (Appendix C), page 16; means also in Table 1, page 7

### Metric
test accuracy (%), higher is better, mean ± std over 3 random seeds

### Comparison
Flexformer_n (and Flexformer_s) vs. Transformer, Reformer, Longformer, Linear Transformer, BigBird, Performer, RFA, Skyformer, Cosformer, Hedgehog, Polaformer on LRA under the official LRA hyperparameters

### Falsification Criterion
With matched LRA training, Flexformer_n's Retrieval accuracy does not beat Hedgehog's (or the best linear-attention baseline's) by more than about 1 point (roughly 2 seed stds), or its Image accuracy does not beat Cosformer's by more than the seed std.

### Image
<PIL.PngImagePlugin.PngImageFile image mode=RGB size=1127x547 at 0x1CBD1FDF2C0>

### Image Kind
table

### Caption
Table 8: Mean and standard deviation of performance metrics on the LRA benchmarks. All reported metrics represent test accuracy (%), where higher values indicate better performance. The best results for each benchmark are in bold, and the second best in underlined.

### Arxiv Url
https://arxiv.org/abs/2606.27748

### Openreview Url
https://openreview.net/forum?id=D8frDvzgAf

### On Papers With Code
True

### Papers With Code Url
https://paperswithcode.co/paper/2606.27748

###  Split
train

---
