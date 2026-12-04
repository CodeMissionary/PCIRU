# PCIRU: Additional Experimental Evaluation

**Patient-Centric Impair–Repair Unlearning for Privacy-Preserving Sleep Audio Classification**

This supplementary report documents additional empirical evaluations of PCIRU, including patient-level privacy audits, comparison with full retraining, independent reference-model attacks, sensitivity analysis and optimization diagnostics. The scope is approximate unlearning: the results do not establish certified deletion, exact retraining equivalence or protection against every attack.

## 1. Experimental scope and provenance

- E01, E02 and E05 use the same six deletion requests from the later complete PCIRU runs. They are a subset of the nine requests reported in the submitted manuscript, not nine new independent patients. E03 and E06 use two disjoint three-request subsets; E04 uses the first subset.
- The Cache S4 data used by these experiments contain 162 training, 8 validation and 24 test patients (70,084 / 3,957 / 10,436 cached examples). A read-only audit found zero overlap between parsed patient identities across these splits. The manuscript's 136/29/29 split refers to a different earlier data version; the historical configuration discrepancy is being reconciled.
- For additional endpoint evaluation, the Original uses the historical base checkpoint and the updated methods use fixed final (Last) checkpoints; the Retrain reference uses its Meta Last checkpoint. All Forget and Test examples and a deterministic 1,000-example Retain subset are evaluated. Therefore these values are not replacements for the original nine-request tables.
- Binary classification uses the existing cached Fbank features and six-block E-Branchformer. Original training logs show 10 pretraining epochs and 15 meta-training epochs. During pretraining, training loss fell from 0.0818 to 0.0145 between epochs 2 and 10, while validation loss increased from 0.0958 to 0.2357; this is consistent with overfitting and warrants caution when interpreting initial membership scores.
- For the six-request full PCIRU runs: rank-8 LoRA, learning rate 2e-5, training batch size 2, maximum 150 epochs, evaluation every 2 epochs, original early stopping, repair CE weight 0.5, KD weight 1.0 and anchor weight 1e-4. The original implementation uses KL(Uniform || Student) with forget temperature 5 and KD temperature 2. The manuscript's impairment formula should be corrected to match the implementation. These statements concern the audited implementation and do not establish the exact recipe for all nine historical endpoints.
- The original patient selection was risk-directed rather than random: three existing requests and six additional requests ranked using Original-model MIA, Forget, Retain and Test criteria (weights 0.50/0.25/0.15/0.10). The six-request results therefore should not be generalized to the whole patient population.

## 2. Patient-level aggregated privacy audit (E01)

For each deletion request, target and unseen-patient recordings are paired with the same class counts and recording count. We aggregate negative cross-entropy loss or maximum confidence using mean, median or maximum. At each resampling round the pairwise concordance C is the fraction of target/control comparisons with a higher target score (half credit for ties). Gap is the mean of |C − 0.5| over valid resampling rounds, followed by a macro-average across requests. Recording counts are 1, 5, 10, 20, 50 and the maximum class-matched count. We use 20 resampling rounds; infeasible patient pairs are skipped. These repeated comparisons are not independent patients. Gap measures target-versus-test distinguishability, not necessarily true training membership after deletion.

### 2.1 Mean-loss aggregation

| Recordings | Original | FineTune | SCRUB | Retrain | PCIRU |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.2847 | 0.2649 | 0.2847 | 0.1538 | 0.0969 |
| 5 | 0.3767 | 0.3299 | 0.4142 | 0.3007 | 0.0913 |
| 10 | 0.4118 | 0.3531 | 0.4344 | 0.3347 | 0.0979 |
| 20 | 0.4245 | 0.3677 | 0.4427 | 0.3635 | 0.0879 |
| 50 | 0.4518 | 0.4104 | 0.4505 | 0.4096 | 0.0866 |
| max_matched | 0.4587 | 0.4406 | 0.4469 | 0.4278 | 0.1101 |

### 2.2 Mean-confidence aggregation

| Recordings | Original | FineTune | SCRUB | Retrain | PCIRU |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.2799 | 0.2625 | 0.3264 | 0.1267 | 0.1306 |
| 5 | 0.3906 | 0.3312 | 0.3743 | 0.2542 | 0.2542 |
| 10 | 0.4240 | 0.3448 | 0.4167 | 0.3097 | 0.2854 |
| 20 | 0.4392 | 0.3733 | 0.4301 | 0.3351 | 0.3339 |
| 50 | 0.4628 | 0.4173 | 0.4466 | 0.3814 | 0.3565 |
| max_matched | 0.4583 | 0.4611 | 0.4306 | 0.3819 | 0.4118 |

At 50 recordings, PCIRU's mean-loss Gap is 0.0866 versus 0.4518/0.4104/0.4505 for Original/FineTune/SCRUB; all six requests improve against these three comparators. Confidence aggregation remains substantially more discriminative and can reverse attack direction. The Retrain Gap may be nonzero because patients differ in acoustic difficulty even without target training exposure. A lower Gap than Retrain is not evidence of superior or exact deletion.

### 2.3 Aggregation sensitivity (50 recordings)

| Signal | Aggregation | Original | FineTune | SCRUB | Retrain | PCIRU |
| --- | --- | --- | --- | --- | --- | --- |
| loss | mean | 0.4518 ± 0.0191 | 0.4104 ± 0.0278 | 0.4505 ± 0.0774 | 0.4096 ± 0.0389 | 0.0866 ± 0.0412 |
| loss | median | 0.4687 ± 0.0245 | 0.4549 ± 0.0360 | 0.4569 ± 0.0645 | 0.2328 ± 0.1205 | 0.1853 ± 0.1143 |
| loss | max | 0.3850 ± 0.0795 | 0.3718 ± 0.0588 | 0.4474 ± 0.0414 | 0.2522 ± 0.1594 | 0.3384 ± 0.1186 |
| confidence | mean | 0.4628 ± 0.0196 | 0.4173 ± 0.0390 | 0.4466 ± 0.1020 | 0.3814 ± 0.0493 | 0.3565 ± 0.1405 |
| confidence | median | 0.4687 ± 0.0245 | 0.4544 ± 0.0359 | 0.4728 ± 0.0606 | 0.2025 ± 0.1345 | 0.3243 ± 0.1391 |
| confidence | max | 0.3850 ± 0.0795 | 0.3718 ± 0.0588 | 0.4797 ± 0.0313 | 0.2812 ± 0.1582 | 0.3461 ± 0.1154 |

Values are mean ± sample SD across six requests (not across recording resamples). Complete aggregation results and exploratory request-bootstrap intervals are in `../results/E01_patient_attack_summary.csv`. With only six nonrandom requests, these intervals do not establish population-level significance.

### 2.4 Signed recording-level AUC and class matching

| Method | Raw Loss AUC | Raw Loss Gap | Matched Loss AUC | Matched Loss Gap | Matched Conf. AUC | Matched Conf. Gap |
| --- | --- | --- | --- | --- | --- | --- |
| Original | 0.7971 | 0.2971 | 0.7625 | 0.2625 | 0.7569 | 0.2569 |
| FineTune | 0.8074 | 0.3074 | 0.7413 | 0.2413 | 0.7384 | 0.2384 |
| SCRUB | 0.3652 | 0.2891 | 0.3703 | 0.2730 | 0.8155 | 0.3155 |
| Retrain | 0.5483 | 0.0547 | 0.5966 | 0.0972 | 0.5605 | 0.0716 |
| PCIRU | 0.4047 | 0.0953 | 0.3913 | 0.1087 | 0.3432 | 0.1568 |

The reported gaps average absolute deviations before the final macro-average, so they need not equal the absolute deviation of the reported mean AUC. AUC below 0.5 can indicate reversed discrimination. In particular, the matched loss Gap is 0.1087 for PCIRU and 0.0972 for Retrain; matched confidence Gap remains higher for PCIRU.

## 3. Predictive behavior relative to Retrain (E01)

All methods are evaluated on the same examples for a given request. JS and TV compare predictive distributions; agreement measures identical argmax labels. The reference is the corresponding model trained without that patient's records.

| Method | Retain F1 | Forget F1 | Test F1 | Forget JS | Forget TV | Forget agreement |
| --- | --- | --- | --- | --- | --- | --- |
| Original | 0.8806 | 0.9500 | 0.8691 | 0.0082 | 0.0467 | 0.9858 |
| FineTune | 0.8914 | 0.9388 | 0.8771 | 0.0196 | 0.0546 | 0.9844 |
| SCRUB | 0.8096 | 0.4385 | 0.8056 | 0.3139 | 0.5312 | 0.4566 |
| Retrain | 0.9340 | 0.9249 | 0.8567 | 0.0000 | 0.0000 | 1.0000 |
| PCIRU | 0.8386 | 0.6990 | 0.8362 | 0.0834 | 0.2857 | 0.9080 |

Original and retain-only FineTune are closer to Retrain than PCIRU in predictive behavior. FineTune uses retained-label supervision without an explicit target-patient impairment objective; its patient-level mean-loss Gap remains 0.4104. Original has no deletion update. Thus predictive proximity alone cannot establish removal of patient-specific training influence. Relative to SCRUB, PCIRU reduces Forget JS by about 73.4% and improves agreement by 45.14 percentage points, while retaining a lower mean-loss Gap. These are complementary empirical measurements, not a guarantee that the PCIRU model approximates the full retraining distribution.

## 4. Independent reference-model audits (E02 and E05)

Three complementary IN/OUT model pairs (six models, 147 training patients per model) were trained from scratch. They share 132 background training patients and use complementary subsets of 30 audit patients. The 24 calibration patients are separate from the six target requests. Standardized logistic regression combines class-conditional output and/or feature statistics; reference pairs are held out for attack validation. Raw descriptors and patient-specific OUT-centered descriptors are reported separately. The Joint attack includes both output and representation statistics, so its performance does not isolate the representation contribution.

### 4.1 Attack validation and transfer

| Protocol | Attack | Shadow AUC | Original IN vs unseen AUC | Original vs Retrain paired concordance |
| --- | --- | --- | --- | --- |
| out_centered | feature_only | 0.5617 | 0.3472 | 0.6667 |
| out_centered | joint | 0.9444 | 0.6597 | 0.8333 |
| out_centered | loss_confidence | 0.9722 | 0.7986 | 0.8333 |
| raw | feature_only | 0.6481 | 0.2986 | 0.6667 |
| raw | joint | 0.8457 | 0.6042 | 0.6667 |
| raw | loss_confidence | 0.8395 | 0.6250 | 0.6667 |

The calibrated output attack transfers better than the joint attack. Feature-only is exploratory: its direction is unstable and the calibrated shadow AUC is 0.5617. Below-chance target AUC is not evidence of safety. The 24 true nonmembers imply a minimum nonzero empirical FPR of 1/24 (4.17%); reliable 1% or 0.1% FPR claims cannot be made.

### 4.2 E02 target scores (OUT-centered reference audit)

| Method | Loss + confidence | Joint | Feature-only |
| --- | --- | --- | --- |
| Original | 0.1779 | 0.1828 | 0.4685 |
| FineTune | 0.2147 | 0.2417 | 0.2891 |
| SCRUB | 0.2549 | 0.1749 | 0.1501 |
| Retrain | 0.1090 | 0.1085 | 0.4390 |
| PCIRU | 0.0215 | 0.0690 | 0.7852 |

These are classifier scores, not calibrated probabilities of leakage or AUCs. The lower positive-direction scores do not establish a lower two-sided attack risk.

### 4.3 E05 bidirectional target-versus-test Gap

| Protocol | Attack | Original | FineTune | SCRUB | Retrain | PCIRU |
| --- | --- | --- | --- | --- | --- | --- |
| raw | loss_confidence | 0.4167 | 0.3819 | 0.4236 | 0.4167 | 0.1944 |
| raw | joint | 0.4236 | 0.3958 | 0.4514 | 0.4028 | 0.2639 |
| raw | feature_only | 0.2153 | 0.3958 | 0.3889 | 0.2083 | 0.3403 |
| out_centered | loss_confidence | 0.3125 | 0.3056 | 0.4306 | 0.3056 | 0.3819 |
| out_centered | joint | 0.2569 | 0.2778 | 0.4028 | 0.2847 | 0.4097 |
| out_centered | feature_only | 0.1528 | 0.3403 | 0.3819 | 0.4028 | 0.3264 |

Raw Joint Gap improves for PCIRU (0.2639 vs 0.3958 for FineTune and 0.4514 for SCRUB), but OUT-centered Joint Gap increases to 0.4097. This is evidence of attack-dependent residual distinguishability, not universal forgetting. The exploratory Feature-only score is higher for PCIRU than for Retrain (E02: 0.7852 vs 0.4390), and the feature attack has weak/unstable validation. It is therefore not used as primary evidence of successful forgetting. See the included aggregate CSVs for all scores, validation statistics and reference-score distances. Reference models differ from target models in training-set size and endpoint; transfer remains imperfect.

## 5. Impairment–repair sensitivity (E03 and E06)

E03 evaluated five configurations on three requests. E06 evaluated fixed A/B/D configurations on three additional requests. Both use the same original stopping protocol, and realized training budgets may differ. The D configuration reproduces all common numerical endpoint metrics of the six corresponding historical Last runs; this is not a bytewise checkpoint identity or a nine-request reproduction.

### 5.1 Common configurations, six requests

| Variant | n | Retain F1 | Test F1 | Forget F1 | Forget JS | Forget TV | Matched loss gap | Matched conf. gap | Patient loss 50 | Patient loss max | Patient conf. 50 | Patient conf. max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_imp025 | 6 | 0.8717 | 0.8599 | 0.7810 | 0.0618 | 0.2231 | 0.0979 | 0.1375 | 0.1123 | 0.1187 | 0.3134 | 0.3490 |
| B_imp050 | 6 | 0.8592 | 0.8495 | 0.7768 | 0.0727 | 0.2563 | 0.0936 | 0.1444 | 0.0856 | 0.0778 | 0.3295 | 0.3910 |
| D_original | 6 | 0.8386 | 0.8362 | 0.6990 | 0.0834 | 0.2857 | 0.1087 | 0.1568 | 0.0866 | 0.1101 | 0.3565 | 0.4118 |

B (impairment weight 0.5) improves Retain/Test F1 by 2.06/1.33 percentage points; JS and TV decrease for all six requests. Matched loss Gap decreases to 0.0936 and the 50-recording mean-loss Gap remains comparable (0.0856 vs 0.0866). The latter improves for only two requests and ties for one. A (0.25) yields stronger utility improvements but a worse mean-loss Gap at 50 recordings (0.1123). Thus the reduced impairment weight mitigates over-impairment empirically, not uniformly for every attack. D remains the primary method; the sensitivity runs are not substituted for the submitted results.

### 5.2 Initial five-arm experiment, three requests

| Variant | Impair | Repair multiplier | Retain F1 | Test F1 | Forget JS | Matched loss gap | Matched conf. gap | Epochs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_imp025 | 0.2500 | 1.0000 | 0.8767 | 0.8585 | 0.0663 | 0.1172 | 0.1652 | 82.0000 |
| B_imp050 | 0.5000 | 1.0000 | 0.8640 | 0.8521 | 0.0753 | 0.0985 | 0.1513 | 68.0000 |
| C_imp075 | 0.7500 | 1.0000 | 0.8481 | 0.8447 | 0.0823 | 0.1036 | 0.1536 | 70.0000 |
| D_original | 1.0000 | 1.0000 | 0.8359 | 0.8367 | 0.0866 | 0.1118 | 0.1605 | 72.6667 |
| E_repair2 | 1.0000 | 2.0000 | 0.8518 | 0.8441 | 0.0830 | 0.1072 | 0.1616 | 71.3333 |

## 6. Optimization mechanism diagnostics (E04)

Three deletion requests; fixed original D settings; joint optimization gradients sampled every 20 global steps. Comparisons use each request's common training horizon, then average across the three requests. NoFisher_L2 keeps ordinary L2 anchoring, rather than eliminating anchoring. A common initial Fisher importance is used to evaluate weighted drift.

| Variant | Conflict before (%) | Conflict after (%) | Cosine before | Cosine after | Fisher-weighted drift | Retain F1 (common horizon) |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 62.1695 | 0.0000 | -0.1756 | 0.1885 | 0.000218 | 0.8115 |
| NoPCGrad | 61.6878 | 61.6878 | -0.1657 | -0.1657 | 0.000213 | 0.8062 |
| NoFisher_L2 | 61.8517 | 0.0494 | -0.1712 | 0.1878 | 0.000222 | 0.8097 |

### Final endpoints

| Variant | Retain F1 | Test F1 | Forget JS | Matched loss gap | Matched confidence gap |
| --- | --- | --- | --- | --- | --- |
| Full | 0.8359 | 0.8367 | 0.0866 | 0.1118 | 0.1605 |
| NoPCGrad | 0.8310 | 0.8329 | 0.0856 | 0.1094 | 0.1571 |
| NoFisher_L2 | 0.8454 | 0.8413 | 0.0849 | 0.1085 | 0.1564 |

PCGrad removes observed directional conflicts, consistent with its mathematical projection rule. The actual occurrence of conflict (62.17% of sampled steps, macro-averaged) supports its role in this optimization problem. Utility gains are modest and loss fluctuations are not consistently reduced. Fisher-weighted anchoring slightly reduces average weighted drift versus L2 (about 2%), but does not consistently improve endpoint utility. We characterize both as auxiliary mechanisms rather than claim significant stability or accuracy gains.

## 7. Parameter efficiency and reporting corrections

The audited PCIRU prediction model has 2,161,939 parameters, including 17,424 trainable LoRA parameters: 0.8059%. A frozen, unused 66,432-parameter projection head is excluded from this denominator. The submitted manuscript reported 569.62 s versus 4,779.95 s for full retraining (8.39×). These historical numbers are not equal-step or equal-compute measurements; the original complete nine-request timing table has not been independently reproduced by this supplement. FineTune traverses retained data (configured for 20 epochs); PCIRU follows a different targeted update and stopping schedule. Parameter efficiency must be distinguished from runtime fairness. SCRUB is faster in the submitted table.

Historical audit notes: the July class-matched audit manifest mapped one target to another patient's checkpoint. The affected Table 2 entries require correction and re-evaluation. The six-request audits here exclude that mismatched checkpoint and use explicitly fixed later-run weights. The first three historical PCIRU endpoints and the full nine-request main table still need reconciliation. No claim is made that the original table has already been corrected. The Cache S4 split and actual impairment KL direction are documented above rather than silently conflated with the manuscript description.

## 8. Files and reproducibility status

The accompanying CSV files contain aggregate metrics extracted or recomputed from E01–E06 result archives. The sensitivity summary combines only matching variants across disjoint request subsets (A/B/D: six requests; C/E: three requests). Sample standard deviations describe request variability, not independent repeated training seeds. `../results/E01_exploratory_feature_summary.csv` is an additional paired-reference diagnostic, not an independently calibrated attack.

No patient identifiers, recording filenames, audio, model weights, absolute server paths or private review text are included. The accompanying repository includes the selected original implementation and evaluation scripts. Independent execution still requires authorized data, verified patient mappings and model checkpoints or retraining. The historical nine-request results are not fully reconciled. A fully matched-budget baseline, sequential deletion, independent multi-seed repetitions and cross-dataset generalization are not established by the present experiments.
