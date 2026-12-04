# PCIRU: Patient-Centric Impair–Repair Unlearning

**Patient-Centric Impair–Repair Unlearning for Privacy-Preserving Sleep Audio Classification**

PCIRU is a parameter-efficient patient-level unlearning method for sleep-audio classification. It combines E-Branchformer, low-rank adaptation, target-patient impairment, retain-set repair, gradient-conflict projection (PCGrad), and Fisher-weighted anchoring.

## Experimental highlights

| Evaluation | Result |
|---|---:|
| Patient-level mean-loss Gap, 50 recordings | **0.0866** (Original: 0.4518; FineTune: 0.4104; SCRUB: 0.4505) |
| Reduction in mean-loss Gap relative to Original | **80.8%** |
| Forget JS relative to Retrain | **0.0834** (SCRUB: 0.3139) |
| Prediction agreement with Retrain | **90.80%** (SCRUB: 45.66%) |
| Retain / Test F1 gain at impairment weight 0.5 | **+2.06 / +1.33 percentage points** |
| Gradient conflicts before / after PCGrad | **62.17% / 0.00%** |
| Trainable prediction-model parameters | **17,424 / 2,161,939 (0.8059%)** |

## Experimental setup and hyperparameters

The settings below describe the audited six-request PCIRU configuration and the E01–E06 experiments. Training settings are taken from the implementation, historical run logs and supplemental experiment configurations, rather than generic launcher defaults.

### Model architecture and feature processing

| Hyperparameter | Value |
|---|---|
| Dataset | PSG-Audio |
| Task | Binary sleep-audio classification |
| Backbone | E-Branchformer |
| Input features | 240-dimensional Fbank features |
| Encoder blocks | 6 |
| Encoder dimension | 128 |
| Attention heads | 4 |
| Feed-forward / cgMLP hidden dimension | 256 / 256 |
| cgMLP convolution kernel | 31 |
| Encoder / positional dropout | 0.1 / 0.1 |
| Attention dropout | 0.0 |
| Cache temporal stride | 1 |
| Maximum cached frames | 0 (no truncation) |
| Hardware | NVIDIA RTX 3090 |

### Original model training and full retraining

| Hyperparameter | Value |
|---|---|
| Random seed | 42 |
| Pretraining epochs | 10 |
| Meta-training epochs | 15 |
| Training / evaluation batch size | 16 / 16 |
| Pretraining optimizer | Adam |
| Pretraining learning rate | 1e-4 |
| Pretraining LR scheduler | ReduceLROnPlateau (validation loss, factor 0.5, patience 5) |
| Meta-training inner adapter optimizer | Adam, LR 1e-4 |
| Meta-training outer adapter update rate | 1e-5 |
| Meta-training body optimizer | AdamW, LR 1e-5, weight decay 1e-4 |
| Body LR scheduler | CosineAnnealingLR (T_max = 15) |
| Supervised objective | Weighted focal loss, gamma = 1, class weights (0.5, 0.5) |
| Explicit label smoothing in supervised loss calls | 0.05 |
| Gradient clipping norm (pretraining) | 1.0 |
| Meta-learning support / query sample cap per patient | 32 / 64 |
| Forget / retain support patients per episode | 1 / 1 |
| Forget / retain query patients per episode | 2 / 2 |
| CMVN | Enabled in training recipe |
| Original augmentation switch | Off |
| Original label-smoothing switch | Off; explicit 0.05 loss arguments remain active |
| Retrain augmentation / label-smoothing switches | On / On |
| Retrain augmentation parameters | Gaussian noise std 0.01; time/frequency mask ratios 0.08 / 0.08 |
| Original checkpoint used for unlearning | Historical pretraining best checkpoint |
| Retrain endpoint in E01–E06 comparisons | Meta Last |

### PCIRU unlearning configuration

| Hyperparameter | Value |
|---|---|
| Random seed | 42 |
| Optimizer | Adam |
| Learning rate | 2e-5 |
| Maximum training epochs | 150 |
| Training / evaluation batch size | 2 / 16 |
| LR schedule | Fixed learning rate |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| LoRA scaling | alpha / rank = 2 |
| LoRA injection | Q, K, V, output projections in final two encoder blocks; classifier |
| Number of LoRA linear modules | 9 |
| Trainable parameters | 17,424 |
| Predictive-model parameters | 2,161,939 |
| Trainable ratio | 0.8059% |
| Backbone, original adapters, auxiliary projection head | Frozen |
| Impairment weight | 1.0 |
| Impairment temperature | 5.0 |
| Repair cross-entropy weight | 0.5 |
| Repair distillation weight | 1.0 |
| Distillation temperature | 2.0 |
| Fisher anchor weight | 1e-4 |
| Fisher estimation | 10 retain minibatches |
| NegGrad auxiliary weight | 0 |
| Representation auxiliary loss weights | 0 / 0 (retain / forget) |
| Forget augmentation | SpecAugment: 2 time masks (max width 20), 2 frequency masks (max width 10) |
| Retain augmentation during repair | None |
| Impair-only / joint impair-repair schedule | Alternating minibatch steps (k = 1) |
| Warmup epochs / warmup k | 2 / 1 |
| Forget passes per epoch | 1 |
| Adaptive k | Disabled |
| Gradient conflict projection | Enabled, asymmetric (repair gradient preserved) |
| Gradient clipping norm | 1.0 |
| Full evaluation interval | 2 epochs |
| Retain accuracy floor | 0.80 |
| Retain floor patience | 4 consecutive evaluation events |
| Early-stop signed MIA AUC threshold | 0.52 (with retain accuracy at least 0.80) |
| In-training evaluation / MIA / confidence sample caps | 1,000 / 1,000 / 1,000 |
| Supplemental evaluation checkpoint | Last |

The historical stopping rule uses signed MIA AUC, while the supplemental privacy audit reports both direction and absolute Gap. Realized epochs can differ across requests and sensitivity variants.

### Impairment, repair and Fisher objectives

For student logits $z_s$, frozen teacher logits $z_t$, class count $C$, and uniform distribution $u_c=1/C$, define $p_T(z)=\operatorname{softmax}(z/T)$. The implemented objectives are:

$$
\mathcal L_{\mathrm{imp}}=T_f^2 D_{\mathrm{KL}}(u\parallel p_{T_f}(z_s(\widetilde{x}_f))),\qquad T_f=5.
$$

$$
\mathcal L_{\mathrm{rep}}=0.5\,\mathrm{CE}(z_s(x_r),y_r)+1.0\,T_d^2 D_{\mathrm{KL}}(p_{T_d}(z_t(x_r))\parallel p_{T_d}(z_s(x_r))),\qquad T_d=2.
$$

The diagonal Fisher approximation averages squared retain cross-entropy gradients over 10 minibatches. For each trainable anchor tensor $\theta_j$ with initial value $\theta_j^0$, the implemented regularizer is:

$$
\mathcal L_{\mathrm{anchor}}=\sum_j\operatorname{mean}\left[F_j\odot(\theta_j-\theta_j^0)^2\right].
$$

On joint steps, $g_f=\nabla_\theta(\lambda_f\mathcal L_{\mathrm{imp}}+10^{-4}\mathcal L_{\mathrm{anchor}})$ and $g_r=\nabla_\theta\mathcal L_{\mathrm{rep}}$. If their inner product is negative, PCIRU projects only the impairment-side gradient:

$$
\widehat g_f=g_f-\frac{g_f^\top g_r}{\lVert g_r\rVert_2^2+10^{-12}}g_r.
$$

Otherwise $\widehat g_f=g_f$. The joint update uses $\widehat g_f+g_r$, followed by gradient clipping and Adam. Impair-only steps use the impairment and anchor objectives without repair.

### Baseline training budgets

| Method | Updated parameters | Optimizer / LR | Maximum epochs |
|---|---|---|---:|
| Original | None for deletion | — | 0 |
| FineTune | LoRA | Adam / 2e-5 | 20 |
| NegGrad | LoRA | Adam / 2e-5 | 150 |
| Uniform-KL | LoRA | Adam / 2e-5 | 150 |
| SCRUB (historical aligned endpoint) | Full model | Adam / 5e-6 (historical launcher default) | 20 |
| BadTeacher-Full | Full model | Adam / 2e-6 | 150 |
| Retrain-Full | Full retraining | Original training-stage optimizers | 10 + 15 |
| PCIRU | LoRA | Adam / 2e-5 | 150 |

FineTune, NegGrad and Uniform-KL use retain CE, negative forget CE, and uniform-target KL (T=5), respectively. The historical aligned SCRUB configuration uses T=4, KL weight 1, retain CE weight 2, forget weight 0.05 and matched forget/retain minibatch counts; its exact LR override is not recorded in the selected run log. The supplied official-style SCRUB launcher has a different default profile. BadTeacher uses T=4, forget weight 0.1, retain KD weight 1, retain CE weight 0, and a frozen randomly initialized teacher (seed 123). These are native training budgets, not equal optimizer-step budgets.

### Weight sensitivity and diagnostic settings (E03/E04/E06)

| Variant | Impair weight | Repair CE weight | Repair KD weight | Requests |
|---|---:|---:|---:|---:|
| A | 0.25 | 0.5 | 1.0 | 6 |
| B | 0.50 | 0.5 | 1.0 | 6 |
| C | 0.75 | 0.5 | 1.0 | 3 |
| D (default) | 1.00 | 0.5 | 1.0 | 6 |
| E | 1.00 | 1.0 | 2.0 | 3 |

All variants retain the Fisher weight of 1e-4, the original stopping rule and a maximum of 150 epochs. E04 compares Full, NoPCGrad and NoFisher-L2 at seed 42, sampling joint-step gradients every 20 global steps. NoFisher-L2 uses the ordinary unweighted anchor with the same coefficient.

### Supplemental attack settings (E01/E02/E05)

| Hyperparameter | Value |
|---|---|
| Deletion requests | 6 |
| Matched recording counts | 1, 5, 10, 20, 50, maximum matched |
| Aggregations | Mean, median, maximum |
| Matching repeats | 20 |
| E01 sampling seed | 20260724 |
| Reference models | 6 (3 complementary pairs) |
| Reference-model seeds | 20261203, 20261204, 20261205 (shared within each pair) |
| Reference-model training epochs / batch size | 10 pretraining + 15 meta-training / 16 |
| Reference-model augmentation switch | Off |
| Reference-model endpoint | Meta Last |
| Attack classifier | StandardScaler + logistic regression |
| Logistic regression C / max_iter / seed | 0.1 / 1,000 / 42 |
| Validation anchor cap | 1,000 recordings |
| Attack protocols | Raw and OUT-centered |

## Experimental results (E01–E06)

The additional experiments use six fixed deletion requests from the original nine-request study. E03 and E06 use disjoint three-request subsets; E04 uses the E03 subset. Endpoint comparisons use the historical Original base and fixed final method checkpoints, with all Forget and Test examples and a deterministic 1,000-example Retain subset per request. The Cache S4 split contains 162 / 8 / 24 patient-disjoint train / validation / test patients (70,084 / 3,957 / 10,436 cached records).

**Metrics.** F1 is macro-F1. JS and TV measure predictive distance to Retrain; agreement is argmax agreement. For recording-level MIA, signed AUC retains attack direction. Patient-level Gap is the absolute deviation of target-versus-control pairwise concordance from 0.5, averaged across valid resampling rounds and requests. Smaller Gap indicates weaker two-sided distinguishability under the specified protocol; Retrain can have nonzero Gap due to patient differences. Values below are request-level macro-averages unless stated otherwise.

### E01. Patient-level privacy and predictive behavior

Target and unseen-patient recordings are matched by class composition and recording count. We evaluate 1, 5, 10, 20, 50 and the maximum matched number of recordings, with 20 resampling rounds. Scores are aggregated using mean, median or maximum.

#### Negative cross-entropy loss

| Aggregation | Recordings | Original | FineTune | SCRUB | Retrain | PCIRU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | 1 | 0.2847 | 0.2649 | 0.2847 | 0.1538 | 0.0969 |
| Mean | 5 | 0.3767 | 0.3299 | 0.4142 | 0.3007 | 0.0913 |
| Mean | 10 | 0.4118 | 0.3531 | 0.4344 | 0.3347 | 0.0979 |
| Mean | 20 | 0.4245 | 0.3677 | 0.4427 | 0.3635 | 0.0879 |
| Mean | 50 | 0.4518 | 0.4104 | 0.4505 | 0.4096 | 0.0866 |
| Mean | Maximum matched | 0.4587 | 0.4406 | 0.4469 | 0.4278 | 0.1101 |
| Median | 1 | 0.2847 | 0.2649 | 0.2847 | 0.1538 | 0.0969 |
| Median | 5 | 0.3906 | 0.3776 | 0.3806 | 0.1920 | 0.1413 |
| Median | 10 | 0.4250 | 0.4090 | 0.4080 | 0.2260 | 0.1681 |
| Median | 20 | 0.4464 | 0.4220 | 0.4370 | 0.2264 | 0.1788 |
| Median | 50 | 0.4687 | 0.4549 | 0.4569 | 0.2328 | 0.1853 |
| Median | Maximum matched | 0.4604 | 0.4608 | 0.4128 | 0.2226 | 0.2441 |
| Max | 1 | 0.2847 | 0.2649 | 0.2847 | 0.1538 | 0.0969 |
| Max | 5 | 0.3715 | 0.3434 | 0.2823 | 0.1406 | 0.2562 |
| Max | 10 | 0.3913 | 0.3557 | 0.2663 | 0.1774 | 0.2875 |
| Max | 20 | 0.3871 | 0.3613 | 0.3368 | 0.2185 | 0.3181 |
| Max | 50 | 0.3850 | 0.3718 | 0.4474 | 0.2522 | 0.3384 |
| Max | Maximum matched | 0.3604 | 0.3377 | 0.4569 | 0.2653 | 0.3965 |

#### Maximum prediction confidence

| Aggregation | Recordings | Original | FineTune | SCRUB | Retrain | PCIRU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | 1 | 0.2799 | 0.2625 | 0.3264 | 0.1267 | 0.1306 |
| Mean | 5 | 0.3906 | 0.3312 | 0.3743 | 0.2542 | 0.2542 |
| Mean | 10 | 0.4240 | 0.3448 | 0.4167 | 0.3097 | 0.2854 |
| Mean | 20 | 0.4392 | 0.3733 | 0.4301 | 0.3351 | 0.3339 |
| Mean | 50 | 0.4628 | 0.4173 | 0.4466 | 0.3814 | 0.3565 |
| Mean | Maximum matched | 0.4583 | 0.4611 | 0.4306 | 0.3819 | 0.4118 |
| Median | 1 | 0.2799 | 0.2625 | 0.3264 | 0.1267 | 0.1306 |
| Median | 5 | 0.3899 | 0.3773 | 0.4219 | 0.1538 | 0.2222 |
| Median | 10 | 0.4250 | 0.4083 | 0.4497 | 0.1920 | 0.2611 |
| Median | 20 | 0.4464 | 0.4222 | 0.4628 | 0.1983 | 0.2993 |
| Median | 50 | 0.4687 | 0.4544 | 0.4728 | 0.2025 | 0.3243 |
| Median | Maximum matched | 0.4604 | 0.4608 | 0.4788 | 0.2201 | 0.3927 |
| Max | 1 | 0.2799 | 0.2625 | 0.3264 | 0.1267 | 0.1306 |
| Max | 5 | 0.3715 | 0.3434 | 0.4444 | 0.1545 | 0.2865 |
| Max | 10 | 0.3913 | 0.3557 | 0.4642 | 0.1941 | 0.3118 |
| Max | 20 | 0.3871 | 0.3613 | 0.4694 | 0.2412 | 0.3300 |
| Max | 50 | 0.3850 | 0.3718 | 0.4797 | 0.2812 | 0.3461 |
| Max | Maximum matched | 0.3604 | 0.3377 | 0.4688 | 0.2781 | 0.3972 |

At 50 recordings, PCIRU improves the mean-loss Gap against Original, FineTune and SCRUB on all six requests. FineTune uses retain-only supervision; its low predictive distance coexists with substantial patient-level loss distinguishability.

#### Recording-level attacks: signed AUC and absolute Gap

| Metric | Original | FineTune | SCRUB | Retrain | PCIRU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loss raw AUC | 0.7971 | 0.8074 | 0.3652 | 0.5483 | 0.4047 |
| Loss raw gap | 0.2971 | 0.3074 | 0.2891 | 0.0547 | 0.0953 |
| Loss matched AUC | 0.7625 | 0.7413 | 0.3703 | 0.5966 | 0.3913 |
| Loss matched gap | 0.2625 | 0.2413 | 0.2730 | 0.0972 | 0.1087 |
| Confidence raw AUC | 0.7953 | 0.8068 | 0.8165 | 0.5276 | 0.3664 |
| Confidence raw gap | 0.2953 | 0.3068 | 0.3165 | 0.0521 | 0.1336 |
| Confidence matched AUC | 0.7569 | 0.7384 | 0.8155 | 0.5605 | 0.3432 |
| Confidence matched gap | 0.2569 | 0.2384 | 0.3155 | 0.0716 | 0.1568 |

#### Classification utility and Retrain alignment

| Metric | Original | FineTune | SCRUB | Retrain | PCIRU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retain accuracy | 0.8807 | 0.8915 | 0.8112 | 0.9340 | 0.8395 |
| Retain F1 | 0.8806 | 0.8914 | 0.8096 | 0.9340 | 0.8386 |
| Retain JS | 0.0353 | 0.0458 | 0.0670 | 0.0000 | 0.0634 |
| Retain TV | 0.1424 | 0.1169 | 0.1896 | 0.0000 | 0.2266 |
| Retain agreement | 90.50% | 90.92% | 82.52% | 100.00% | 84.75% |
| Forget accuracy | 0.9818 | 0.9796 | 0.4577 | 0.9751 | 0.9032 |
| Forget F1 | 0.9500 | 0.9388 | 0.4385 | 0.9249 | 0.6990 |
| Forget JS | 0.0082 | 0.0196 | 0.3139 | 0.0000 | 0.0834 |
| Forget TV | 0.0467 | 0.0546 | 0.5312 | 0.0000 | 0.2857 |
| Forget agreement | 98.58% | 98.44% | 45.66% | 100.00% | 90.80% |
| Test accuracy | 0.8703 | 0.8778 | 0.8091 | 0.8582 | 0.8363 |
| Test F1 | 0.8691 | 0.8771 | 0.8056 | 0.8567 | 0.8362 |
| Test JS | 0.0315 | 0.0467 | 0.0634 | 0.0000 | 0.0601 |
| Test TV | 0.1357 | 0.1225 | 0.1848 | 0.0000 | 0.2214 |
| Test agreement | 90.40% | 90.44% | 82.81% | 100.00% | 84.37% |
| Forget feature CKA to retrain | 0.8071 | 0.7954 | 0.4344 | 1.0000 | 0.6555 |

### E02. Independent reference-model attacks
Six reference models (three complementary IN/OUT pairs) are trained from scratch, each with 147 patients. The 24 attack-calibration patients are separate from the six target requests. Joint attacks combine output statistics and representation statistics.

| Attack | Shadow AUC | Paired concordance |
| --- | ---: | ---: |
| Joint | 0.9444 | 1.0000 |
| Loss + confidence | 0.9722 | 1.0000 |

| Method | Output IN score | Joint IN score | Output distance to Retrain | Joint distance to Retrain |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.1779 | 0.1828 | 0.0942 | 0.0755 |
| FineTune | 0.2147 | 0.2417 | 0.1057 | 0.1333 |
| SCRUB | 0.2549 | 0.1749 | 0.2125 | 0.1439 |
| Retrain | 0.1090 | 0.1085 | 0.0000 | 0.0000 |
| PCIRU | 0.0215 | 0.0690 | 0.1102 | 0.1536 |

IN scores are the positive-direction attack-classifier scores; distance is the mean absolute per-request score difference from Retrain.

### E03. Impairment–repair weight sensitivity (initial three requests)
A/B/C/D vary the impairment weight (0.25/0.50/0.75/1.00); E doubles the repair weight at impairment 1.00. All use the original stopping protocol.

| Metric | A (0.25) | B (0.50) | C (0.75) | D (1.00) | E (repair ×2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retain F1 | 0.8767 | 0.8640 | 0.8481 | 0.8359 | 0.8518 |
| Retain JS | 0.0412 | 0.0499 | 0.0569 | 0.0613 | 0.0561 |
| Retain TV | 0.1637 | 0.1923 | 0.2115 | 0.2233 | 0.2094 |
| Retain agreement | 88.43% | 87.70% | 85.53% | 84.03% | 86.10% |
| Forget F1 | 0.7837 | 0.7953 | 0.7615 | 0.7323 | 0.7670 |
| Forget JS | 0.0663 | 0.0753 | 0.0823 | 0.0866 | 0.0830 |
| Forget TV | 0.2367 | 0.2640 | 0.2826 | 0.2941 | 0.2845 |
| Forget agreement | 90.61% | 92.21% | 90.48% | 90.11% | 90.90% |
| Test F1 | 0.8585 | 0.8521 | 0.8447 | 0.8367 | 0.8441 |
| Test JS | 0.0422 | 0.0499 | 0.0565 | 0.0607 | 0.0558 |
| Test TV | 0.1678 | 0.1941 | 0.2127 | 0.2241 | 0.2107 |
| Test agreement | 87.46% | 87.22% | 85.66% | 84.30% | 85.73% |
| Loss raw AUC | 0.3826 | 0.3923 | 0.3951 | 0.3944 | 0.3879 |
| Loss raw gap | 0.1174 | 0.1077 | 0.1049 | 0.1056 | 0.1121 |
| Loss matched AUC | 0.3828 | 0.4017 | 0.3964 | 0.3882 | 0.3928 |
| Loss matched gap | 0.1172 | 0.0985 | 0.1036 | 0.1118 | 0.1072 |
| Confidence raw AUC | 0.3488 | 0.3545 | 0.3578 | 0.3560 | 0.3470 |
| Confidence raw gap | 0.1512 | 0.1455 | 0.1422 | 0.1440 | 0.1530 |
| Confidence matched AUC | 0.3348 | 0.3487 | 0.3464 | 0.3395 | 0.3384 |
| Confidence matched gap | 0.1652 | 0.1513 | 0.1536 | 0.1605 | 0.1616 |
| Realized epochs | 82.00 | 68.00 | 70.00 | 72.67 | 71.33 |
| Wall seconds | 475.17 | 384.71 | 393.39 | 410.43 | 406.23 |
| LoRA ratio (%) | 0.8059% | 0.8059% | 0.8059% | 0.8059% | 0.8059% |

#### Patient-level mean aggregation (E03)

#### Negative cross-entropy loss

| Aggregation | Recordings | A (0.25) | B (0.50) | C (0.75) | D (1.00) | E (repair ×2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | 1 | 0.1035 | 0.0951 | 0.0910 | 0.0938 | 0.0951 |
| Mean | 5 | 0.0889 | 0.0833 | 0.0924 | 0.0993 | 0.0917 |
| Mean | 10 | 0.1174 | 0.1104 | 0.1201 | 0.1271 | 0.1111 |
| Mean | 20 | 0.1024 | 0.0953 | 0.1081 | 0.1151 | 0.0961 |
| Mean | 50 | 0.0915 | 0.0861 | 0.0930 | 0.1058 | 0.0934 |
| Mean | Maximum matched | 0.1389 | 0.1292 | 0.1785 | 0.2062 | 0.1701 |

#### Maximum prediction confidence

| Aggregation | Recordings | A (0.25) | B (0.50) | C (0.75) | D (1.00) | E (repair ×2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | 1 | 0.1313 | 0.1215 | 0.1229 | 0.1243 | 0.1292 |
| Mean | 5 | 0.2403 | 0.2389 | 0.2521 | 0.2681 | 0.2729 |
| Mean | 10 | 0.2750 | 0.2701 | 0.2889 | 0.3069 | 0.3049 |
| Mean | 20 | 0.3320 | 0.3284 | 0.3505 | 0.3708 | 0.3750 |
| Mean | 50 | 0.3533 | 0.3663 | 0.3851 | 0.3964 | 0.4043 |
| Mean | Maximum matched | 0.4139 | 0.4229 | 0.4444 | 0.4556 | 0.4597 |

### E04. PCGrad and Fisher anchoring
Three requests are evaluated at matched per-request training horizons. NoFisher-L2 replaces Fisher weighting with ordinary L2 anchoring. Gradients are sampled every 20 global steps.

| Metric | PCIRU | No PCGrad | L2 anchor |
| --- | ---: | ---: | ---: |
| Common epoch | 69.33 | 69.33 | 69.33 |
| Global step | 11669.33 | 11669.33 | 11669.33 |
| N grad samples | 583.33 | 583.33 | 583.33 |
| Pre conflict rate | 62.17% | 61.69% | 61.85% |
| Post conflict rate | 0.00% | 61.69% | 0.05% |
| Mean pre cos | -0.1756 | -0.1657 | -0.1712 |
| Mean post cos | 0.1885 | -0.1657 | 0.1878 |
| Fisher weighted MSE | 0.000218 | 0.000213 | 0.000222 |
| L2 MSE | 0.000555 | 0.000565 | 0.000558 |
| Retain loss final | 0.0851 | 0.0860 | 0.0863 |
| Retain loss mean abs step change | 0.0011 | 0.0011 | 0.0012 |
| Retain F1 final | 0.8115 | 0.8062 | 0.8097 |
| Mia AUC final | 0.5206 | 0.5422 | 0.5284 |
| Last eval epoch | 69.33 | 69.33 | 69.33 |

#### Final endpoints

| Metric | PCIRU | No PCGrad | L2 anchor |
| --- | ---: | ---: | ---: |
| Retain F1 | 0.8359 | 0.8310 | 0.8454 |
| Retain JS | 0.0613 | 0.0625 | 0.0596 |
| Retain TV | 0.2233 | 0.2266 | 0.2192 |
| Retain agreement | 84.03% | 83.53% | 85.03% |
| Forget F1 | 0.7323 | 0.7423 | 0.7369 |
| Forget JS | 0.0866 | 0.0856 | 0.0849 |
| Forget TV | 0.2941 | 0.2919 | 0.2897 |
| Forget agreement | 90.11% | 90.43% | 89.84% |
| Test F1 | 0.8367 | 0.8329 | 0.8413 |
| Test JS | 0.0607 | 0.0618 | 0.0593 |
| Test TV | 0.2241 | 0.2270 | 0.2207 |
| Test agreement | 84.30% | 83.69% | 84.88% |
| Loss raw AUC | 0.3944 | 0.4009 | 0.3956 |
| Loss raw gap | 0.1056 | 0.0991 | 0.1044 |
| Loss matched AUC | 0.3882 | 0.3906 | 0.3915 |
| Loss matched gap | 0.1118 | 0.1094 | 0.1085 |
| Confidence raw AUC | 0.3560 | 0.3619 | 0.3586 |
| Confidence raw gap | 0.1440 | 0.1381 | 0.1414 |
| Confidence matched AUC | 0.3395 | 0.3429 | 0.3436 |
| Confidence matched gap | 0.1605 | 0.1571 | 0.1564 |
| Realized epochs | 72.67 | 77.33 | 74.00 |
| Wall seconds | 405.09 | 430.53 | 412.62 |
| LoRA ratio (%) | 0.8059% | 0.8059% | 0.8059% |

PCGrad reduces sampled gradient conflicts from 62.17% to 0% and changes mean gradient cosine from −0.1756 to +0.1885. Fisher-weighted anchoring reduces mean weighted drift relative to ordinary L2; the endpoint results are shown above.

### E05. Attack transfer and calibration
Raw and OUT-centered attack protocols are evaluated on six training-member targets and 24 unseen test patients. Both signed concordance and absolute Gap are reported. The joint attack combines loss, confidence and representation statistics.

| Protocol | Attack | Shadow AUC | Shadow paired concordance | Original AUC | Original/Retrain paired concordance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Out Centered | Joint | 0.9444 | 1.0000 | 0.6597 | 0.8333 |
| Out Centered | Loss + confidence | 0.9722 | 1.0000 | 0.7986 | 0.8333 |
| Raw | Joint | 0.8457 | 1.0000 | 0.6042 | 0.6667 |
| Raw | Loss + confidence | 0.8395 | 1.0000 | 0.6250 | 0.6667 |

#### Raw — Loss + confidence

| Method | Target IN score | Test IN score | Signed concordance | Gap | Distance to Retrain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.4351 | 0.2522 | 0.6250 | 0.4167 | 0.0901 |
| FineTune | 0.4808 | 0.2907 | 0.6458 | 0.3819 | 0.0957 |
| SCRUB | 0.3641 | 0.2610 | 0.4236 | 0.4236 | 0.3965 |
| Retrain | 0.3850 | 0.2741 | 0.5833 | 0.4167 | 0.0000 |
| PCIRU | 0.1054 | 0.1551 | 0.4167 | 0.1944 | 0.3170 |

#### Raw — Joint

| Method | Target IN score | Test IN score | Signed concordance | Gap | Distance to Retrain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.4241 | 0.2916 | 0.6042 | 0.4236 | 0.0776 |
| FineTune | 0.5080 | 0.3654 | 0.5764 | 0.3958 | 0.1305 |
| SCRUB | 0.3213 | 0.2816 | 0.3403 | 0.4514 | 0.3410 |
| Retrain | 0.3776 | 0.2858 | 0.5694 | 0.4028 | 0.0000 |
| PCIRU | 0.2035 | 0.1967 | 0.5694 | 0.2639 | 0.3021 |

#### Out Centered — Loss + confidence

| Method | Target IN score | Test IN score | Signed concordance | Gap | Distance to Retrain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.2239 | 0.1391 | 0.7986 | 0.3125 | 0.1169 |
| FineTune | 0.2712 | 0.1722 | 0.7639 | 0.3056 | 0.1202 |
| SCRUB | 0.2545 | 0.2094 | 0.4444 | 0.4306 | 0.2021 |
| Retrain | 0.1513 | 0.1696 | 0.3611 | 0.3056 | 0.0000 |
| PCIRU | 0.0391 | 0.0916 | 0.2153 | 0.3819 | 0.1359 |

#### Out Centered — Joint

| Method | Target IN score | Test IN score | Signed concordance | Gap | Distance to Retrain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.2410 | 0.1736 | 0.6597 | 0.2569 | 0.1144 |
| FineTune | 0.2885 | 0.1479 | 0.7778 | 0.2778 | 0.1372 |
| SCRUB | 0.2204 | 0.2130 | 0.4167 | 0.4028 | 0.1700 |
| Retrain | 0.1512 | 0.1504 | 0.4653 | 0.2847 | 0.0000 |
| PCIRU | 0.0740 | 0.1290 | 0.2431 | 0.4097 | 0.1795 |

### E06. Independent sensitivity validation (three additional requests)
A/B/D are fixed before the additional runs.

| Metric | A (0.25) | B (0.50) | D (1.00) |
| --- | ---: | ---: | ---: |
| Retain F1 | 0.8666 | 0.8544 | 0.8414 |
| Retain JS | 0.0479 | 0.0567 | 0.0655 |
| Retain TV | 0.1776 | 0.2046 | 0.2300 |
| Retain agreement | 88.33% | 86.73% | 85.47% |
| Forget F1 | 0.7782 | 0.7582 | 0.6658 |
| Forget JS | 0.0573 | 0.0702 | 0.0801 |
| Forget TV | 0.2094 | 0.2487 | 0.2773 |
| Forget agreement | 93.21% | 92.94% | 91.49% |
| Test F1 | 0.8613 | 0.8469 | 0.8358 |
| Test JS | 0.0420 | 0.0511 | 0.0596 |
| Test TV | 0.1663 | 0.1940 | 0.2187 |
| Test agreement | 88.26% | 86.21% | 84.44% |
| Loss raw AUC | 0.4451 | 0.4202 | 0.4150 |
| Loss raw gap | 0.0841 | 0.0798 | 0.0850 |
| Loss matched AUC | 0.4416 | 0.4116 | 0.3944 |
| Loss matched gap | 0.0786 | 0.0886 | 0.1056 |
| Confidence raw AUC | 0.4156 | 0.3852 | 0.3767 |
| Confidence raw gap | 0.1053 | 0.1148 | 0.1233 |
| Confidence matched AUC | 0.3964 | 0.3625 | 0.3469 |
| Confidence matched gap | 0.1097 | 0.1375 | 0.1531 |
| Realized epochs | 126.67 | 110.00 | 117.33 |
| Wall seconds | 613.15 | 531.41 | 565.95 |
| LoRA ratio (%) | 0.8059% | 0.8059% | 0.8059% |

#### Patient-level mean aggregation (E06)

#### Negative cross-entropy loss

| Aggregation | Recordings | A (0.25) | B (0.50) | D (1.00) |
| --- | ---: | ---: | ---: | ---: |
| Mean | 1 | 0.0993 | 0.1000 | 0.1000 |
| Mean | 5 | 0.0861 | 0.0729 | 0.0833 |
| Mean | 10 | 0.0979 | 0.0701 | 0.0687 |
| Mean | 20 | 0.1123 | 0.0790 | 0.0608 |
| Mean | 50 | 0.1332 | 0.0851 | 0.0675 |
| Mean | Maximum matched | 0.0986 | 0.0264 | 0.0139 |

#### Maximum prediction confidence

| Aggregation | Recordings | A (0.25) | B (0.50) | D (1.00) |
| --- | ---: | ---: | ---: | ---: |
| Mean | 1 | 0.1201 | 0.1319 | 0.1368 |
| Mean | 5 | 0.1868 | 0.2104 | 0.2403 |
| Mean | 10 | 0.2062 | 0.2396 | 0.2639 |
| Mean | 20 | 0.2303 | 0.2671 | 0.2970 |
| Mean | 50 | 0.2734 | 0.2928 | 0.3166 |
| Mean | Maximum matched | 0.2840 | 0.3590 | 0.3681 |

### Combined E03 + E06: six-request sensitivity
The following table combines the common configurations across the two disjoint three-request subsets.

| Metric | A (0.25) | B (0.50) | D (1.00) |
| --- | ---: | ---: | ---: |
| Retain F1 | 0.8717 | 0.8592 | 0.8386 |
| Retain JS | 0.0446 | 0.0533 | 0.0634 |
| Retain TV | 0.1706 | 0.1984 | 0.2266 |
| Retain agreement | 88.38% | 87.22% | 84.75% |
| Forget F1 | 0.7810 | 0.7768 | 0.6990 |
| Forget JS | 0.0618 | 0.0727 | 0.0834 |
| Forget TV | 0.2231 | 0.2563 | 0.2857 |
| Forget agreement | 91.91% | 92.58% | 90.80% |
| Test F1 | 0.8599 | 0.8495 | 0.8362 |
| Test JS | 0.0421 | 0.0505 | 0.0601 |
| Test TV | 0.1670 | 0.1940 | 0.2214 |
| Test agreement | 87.86% | 86.71% | 84.37% |
| Loss raw AUC | 0.4138 | 0.4062 | 0.4047 |
| Loss raw gap | 0.1007 | 0.0938 | 0.0953 |
| Loss matched AUC | 0.4122 | 0.4066 | 0.3913 |
| Loss matched gap | 0.0979 | 0.0936 | 0.1087 |
| Confidence raw AUC | 0.3822 | 0.3699 | 0.3664 |
| Confidence raw gap | 0.1283 | 0.1301 | 0.1336 |
| Confidence matched AUC | 0.3656 | 0.3556 | 0.3432 |
| Confidence matched gap | 0.1375 | 0.1444 | 0.1568 |
| Realized epochs | 104.33 | 89.00 | 95.00 |
| Wall seconds | 544.16 | 458.06 | 488.19 |
| LoRA ratio (%) | 0.8059% | 0.8059% | 0.8059% |

#### Patient-level aggregation (six requests)

#### Negative cross-entropy loss

| Aggregation | Recordings | A (0.25) | B (0.50) | D (1.00) |
| --- | ---: | ---: | ---: | ---: |
| Mean | 1 | 0.1014 | 0.0976 | 0.0969 |
| Mean | 5 | 0.0875 | 0.0781 | 0.0913 |
| Mean | 10 | 0.1076 | 0.0903 | 0.0979 |
| Mean | 20 | 0.1074 | 0.0871 | 0.0879 |
| Mean | 50 | 0.1123 | 0.0856 | 0.0866 |
| Mean | Maximum matched | 0.1187 | 0.0778 | 0.1101 |
| Median | 1 | 0.1014 | 0.0976 | 0.0969 |
| Median | 5 | 0.1365 | 0.1243 | 0.1413 |
| Median | 10 | 0.1465 | 0.1392 | 0.1681 |
| Median | 20 | 0.1530 | 0.1423 | 0.1788 |
| Median | 50 | 0.1600 | 0.1410 | 0.1853 |
| Median | Maximum matched | 0.2049 | 0.2104 | 0.2441 |
| Max | 1 | 0.1014 | 0.0976 | 0.0969 |
| Max | 5 | 0.2295 | 0.2274 | 0.2562 |
| Max | 10 | 0.2736 | 0.2681 | 0.2875 |
| Max | 20 | 0.2900 | 0.2942 | 0.3181 |
| Max | 50 | 0.3181 | 0.3184 | 0.3384 |
| Max | Maximum matched | 0.3688 | 0.3646 | 0.3965 |

#### Maximum prediction confidence

| Aggregation | Recordings | A (0.25) | B (0.50) | D (1.00) |
| --- | ---: | ---: | ---: | ---: |
| Mean | 1 | 0.1257 | 0.1267 | 0.1306 |
| Mean | 5 | 0.2135 | 0.2247 | 0.2542 |
| Mean | 10 | 0.2406 | 0.2549 | 0.2854 |
| Mean | 20 | 0.2811 | 0.2978 | 0.3339 |
| Mean | 50 | 0.3134 | 0.3295 | 0.3565 |
| Mean | Maximum matched | 0.3490 | 0.3910 | 0.4118 |
| Median | 1 | 0.1257 | 0.1267 | 0.1306 |
| Median | 5 | 0.1993 | 0.1958 | 0.2222 |
| Median | 10 | 0.2319 | 0.2365 | 0.2611 |
| Median | 20 | 0.2703 | 0.2803 | 0.2993 |
| Median | 50 | 0.2936 | 0.2949 | 0.3243 |
| Median | Maximum matched | 0.3479 | 0.3608 | 0.3927 |
| Max | 1 | 0.1257 | 0.1267 | 0.1306 |
| Max | 5 | 0.2497 | 0.2566 | 0.2865 |
| Max | 10 | 0.2795 | 0.2837 | 0.3118 |
| Max | 20 | 0.2963 | 0.3050 | 0.3300 |
| Max | 50 | 0.3216 | 0.3265 | 0.3461 |
| Max | Maximum matched | 0.3698 | 0.3660 | 0.3972 |

Reducing impairment from 1.0 to 0.5 improves Retain/Test F1 by 2.06/1.33 percentage points. Forget JS and TV decrease on all six requests; the 50-recording mean-loss Gap remains comparable (0.0866 vs 0.0856). D is the original configuration.

### Parameter and runtime efficiency

| Quantity | Value |
| --- | ---: |
| Trainable prediction-model parameters | 17,424 |
| Total prediction-model parameters | 2,161,939 |
| Trainable fraction | 0.8059% |
| PCIRU mean runtime (submitted table) | 569.62 s |
| Full retraining mean runtime (submitted table) | 4,779.95 s |
| Runtime speedup (submitted table) | 8.39× |

Runtime values use each method’s original training schedule.

### Detailed results and experimental records
The README presents the output-based and joint attacks. The [full experimental report](supplementary/EXPERIMENTS.md) and [aggregate CSVs](results/) contain the remaining exploratory attack diagnostics, signed concordance, dispersion estimates, protocol details and historical configuration audit. The historical nine-request checkpoint and split-description corrections are documented there.

## Repository contents

| File / directory | Purpose |
|---|---|
| `ebranchformer.py`, `branchformer_module/` | E-Branchformer and supporting layers |
| `train2_fixed.py` | Original-model pretraining and meta-training |
| `unlearning2_ablation_nonv2.py` | Audited PCIRU implementation (LoRA, impairment, repair, PCGrad and Fisher) |
| `unlearning2_ablation_nonv2_wo_*.py` | Historical impairment ablation implementations |
| `unlearning_compare_methods.py`, `unlearning2_with_method_epoch_timing.py` | Original, FineTune, NegGrad, Uniform-KL and comparison support |
| `retrain_full_from_train2_fixed.py` | Full retraining wrapper excluding target patient |
| `unlearning2_scrub_full_official.py`, `unlearning2_bad_teacher_full_official.py` | SCRUB and BadTeacher comparison implementations |
| `data/process_data/` | Audio/feature loading, H5 patient splitting and NumPy cache construction |
| `run_pciru.sh` | Launcher for the audited full PCIRU configuration |
| `run_*` | Selected historical baseline and ablation launchers |
| `experiments/` | Supplemental E01–E06 evaluation and training scripts |
| `scripts/prepare_manifests.py` | Local-only installation of verified patient mappings |
| `results/` | Aggregate experimental CSV files |

The original source filenames are retained because the supplemental scripts import or instrument them by name. 

## Environment

The historical supplemental scripts use Python 3.8, Linux/Bash and CUDA; the source audit recorded NVIDIA RTX 3090 hardware. Create an isolated environment, install a matching CUDA-compatible PyTorch/torchaudio pair, then install the remaining dependencies. `requirements.txt` is a dependency list, not a verified historical lockfile. The source uses older S3PRL and torchaudio interfaces; a compatible historical environment is recommended. Record your installed versions before running.

```bash
conda create -n pciru python=3.8 -y
conda activate pciru
# Install matching PyTorch and torchaudio for your CUDA runtime first.
python -m pip install -r requirements.txt
```

## Data preparation

Obtain authorized access to PSG-Audio and its annotations under the dataset's terms. Raw patient recordings, patient mappings, clinical metadata, model checkpoints and extracted patient features are supplied locally and excluded from version control. The audited Cache S4 data have 162/8/24 patient-disjoint train/validation/test patients, with 70,084/3,957/10,436 cached records. Supply the original split assignment and precomputed features locally to reproduce the reported experiment.

The source expects `data/all_data_cache_s4/` with `train_split_by_patient/<local-patient-directory>/`, `validation/` and `test/`. Each cache directory contains `X.npy`, `y.npy`, `idx.npy`, `filename.npy` (and any auxiliary cache files created by the builder). The model expects 240-dimensional input features. The historical `extract_fbank_feature.py` provides a feature-extraction entry point using authorized waveform and metadata files; it does not recreate the exact Cache S4 split automatically. Given the matching H5 split, use the supplied cache builder:

```bash
python -m data.process_data.build_patient_npz_cache \
  --src-root data/all_data_fixed --out-root data/all_data_cache_s4 \
  --temporal-stride 1 --max-frames 0
```

From the repository root, set absolute local paths where necessary:

```bash
export DATA_ROOT="$PWD/data/all_data_cache_s4"
export BASE_MODEL_PATH="$PWD/log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth"
```

## Training and unlearning

For an initial model, the following command uses the documented 10-pretraining/15-meta-epoch structure. 

```bash
mkdir -p log1
CUDA_VISIBLE_DEVICES=0 python train2_fixed.py \
  --class-num 2 --num-lays 6 --pretrain-epochs 10 --epochs 15 \
  --train-batch-size 16 --eval-batch-size 16 --cache-root "$DATA_ROOT" \
  --run-name original --log-dir log1 --run-threshold-search 0 \
  --use-cmvn 1 --use-augment 0 --use-label-smoothing 0 --seed 42
```

Choose a locally verified base checkpoint from that run, set `BASE_MODEL_PATH` accordingly, and choose the target by zero-based sorted patient-directory index. The indices below are the historical six-request audit indices; confirm your local mapping before using them.

```bash
GPU_ID=0 PATIENTS='33' bash run_pciru.sh
```

Full PCIRU uses rank-8 LoRA, maximum 150 epochs (with historical early stopping), batch size 2, learning rate 2e-5, impairment KL(Uniform || Student) at temperature 5, repair CE/KD weights 0.5/1.0, and Fisher anchor weight 1e-4. See the source for the exact schedule and loss definitions. Baseline launchers retain historical native budgets and are not equal-compute comparisons. For example, `GPU_ID=0 PATIENTS='33' bash run_multi_patient_retrain_nonv2.sh` launches the full-retrain wrapper. Other `run_*` scripts expose their settings at the top of each file; inspect them before running.

## Supplemental experiments E01–E06

These scripts evaluate the audited six-request checkpoint set. For endpoint comparisons, supply the verified original model and method-specific Last checkpoints under the paths in `manifest_template.csv`. The template contains no patient identifiers. To restore private mappings locally, use the original verified manifest, retained outside the public repository:

```bash
python scripts/prepare_manifests.py --private-manifest private/verified_manifest.csv
```

For independently retrained weights, update the local checkpoint paths and verified mapping together, then review the original endpoint and identity assertions. A private verified manifest is required for the original endpoint audit; it must never be published. E02 reference training can run without the historical endpoint manifest but needs the same local patient ordering and cache.

```bash
# E01: patient-level privacy and retrain behavior
GPU_ID=0 bash experiments/PCIRU_REBUTTAL_E01/run.sh pilot
# E02: six reference models, followed by scoring
GPU_ID=0 bash experiments/PCIRU_REBUTTAL_E02_E03/run.sh ref-train 0 1 2
GPU_ID=0 bash experiments/PCIRU_REBUTTAL_E02_E03/run.sh ref-score
# E03: impairment/repair sensitivity (three requests)
GPU_ID=0 bash experiments/PCIRU_REBUTTAL_E02_E03/run.sh sens-pilot
# E04: PCGrad and Fisher diagnostics
GPU_ID=0 bash experiments/PCIRU_REBUTTAL_E04/run.sh pilot
# E05: attack transfer; reuse the E02 reference models
GPU_ID=0 bash experiments/PCIRU_REBUTTAL_E05_E06/run.sh transfer
# E06: sensitivity validation on three additional requests
GPU_ID=0 bash experiments/PCIRU_REBUTTAL_E05_E06/run.sh sens-validate
```

The scripts save their outputs locally. Do not publish generated per-patient identifiers, raw score records, checkpoint files or training logs without a separate disclosure review.

## Release notes
Python 3.8 and Bash syntax checks and source-patch checks were completed; GPU end-to-end execution of this packaged release has not yet been tested. See [third-party notices](THIRD_PARTY_NOTICES.md) and the [supplementary experimental report](supplementary/EXPERIMENTS.md) for reproducibility details.
