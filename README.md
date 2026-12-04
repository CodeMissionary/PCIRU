# PCIRU: Patient-Centric Impair–Repair Unlearning

Research implementation for **Patient-Centric Impair–Repair Unlearning for Privacy-Preserving Sleep Audio Classification**. PCIRU is an approximate patient-level unlearning method for sleep-audio classification using E-Branchformer, low-rank adaptation, target-patient impairment, retain-set repair, gradient conflict projection, and Fisher-weighted anchoring.

## Additional experimental evidence

The following are six-request supplemental evaluations on fixed final checkpoints, not replacements for the original nine-request manuscript tables.

| Method | 50-recording mean-loss Gap ↓ | Forget JS to Retrain ↓ | Agreement with Retrain ↑ |
|---|---:|---:|---:|
| Original | 0.4518 | 0.0082 | 98.58% |
| FineTune | 0.4104 | 0.0196 | 98.44% |
| SCRUB | 0.4505 | 0.3139 | 45.66% |
| Retrain | 0.4096 | — | — |
| PCIRU | 0.0866 | 0.0834 | 90.80% |

The mean-loss Gap is an absolute patient-level pairwise concordance deviation, not a conventional membership AUC. FineTune uses retain-only supervision; predictive proximity alone does not establish removal of patient-specific training influence. Reducing the impairment weight from 1.0 to 0.5 in a six-request sensitivity study increased Retain/Test F1 from 0.8386/0.8362 to 0.8592/0.8495 and reduced Forget JS from 0.0834 to 0.0727. Sampled gradient conflicts in a three-request diagnostic decreased from 62.17% to 0% after PCGrad projection.

See [supplementary experimental report](supplementary/EXPERIMENTS.md) and [aggregate result CSVs](results/) for the complete reported metrics, protocols, limitations, independent-attack diagnostics and historical configuration corrections. These results do not establish certified forgetting or universal resistance to membership inference.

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

The original source filenames are retained because the supplemental scripts import or instrument them by name. The repository is a curated source release, not a replacement reimplementation.

## Environment

The historical supplemental scripts use Python 3.8, Linux/Bash and CUDA; the source audit recorded NVIDIA RTX 3090 hardware. Create an isolated environment, install a matching CUDA-compatible PyTorch/torchaudio pair, then install the remaining dependencies. `requirements.txt` is a dependency list, not a verified historical lockfile. The source uses older S3PRL and torchaudio interfaces; a compatible historical environment is recommended. Record your installed versions before running.

```bash
conda create -n pciru python=3.8 -y
conda activate pciru
# Install matching PyTorch and torchaudio for your CUDA runtime first.
python -m pip install -r requirements.txt
```

## Data preparation

Obtain authorized access to PSG-Audio and its annotations under the dataset's terms. Raw patient recordings, patient mappings, clinical metadata, model checkpoints and extracted patient features are intentionally not included. Do not commit these files. The audited Cache S4 data have 162/8/24 patient-disjoint train/validation/test patients, with 70,084/3,957/10,436 cached records. The exact original split assignment and precomputed features must be supplied locally; arbitrary re-splitting is not equivalent.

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

For an initial model, the following command uses the documented 10-pretraining/15-meta-epoch structure. This is a launch example, not a claim of reproducing every historical training option or checkpoint. Consult the original experiment settings and supplementary report before interpreting results.

```bash
mkdir -p log1
CUDA_VISIBLE_DEVICES=0 python train2_fixed.py \
  --class-num 2 --num-lays 6 --pretrain-epochs 10 --epochs 15 \
  --train-batch-size 16 --eval-batch-size 16 --cache-root "$DATA_ROOT" \
  --run-name original --log-dir log1 --run-threshold-search 0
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

For independently retrained weights, update the local checkpoint paths and verified mapping together, then review the original endpoint and identity assertions. The existing results refer to the original fixed endpoints, not arbitrary substitutes. A private verified manifest is required for the original endpoint audit; it must never be published. E02 reference training can run without the historical endpoint manifest but needs the same local patient ordering and cache.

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

## Release validation and limitations

- Python 3.8 grammar and Bash syntax were checked for the packaged scripts; E03/E06 sensitivity and E04 instrumentation source-patch generation were also tested successfully.
- End-to-end GPU training and checkpoint loading were not rerun on the packaged repository. The precise historical package lockfile and the private patient split/checkpoint mapping are unavailable in this public release.
- The supplemental results are from six fixed deletion requests (three for the mechanism study). Some attacks and patient-specific metrics remain unfavorable; see the complete report. The historical nine-request tables still require reconciliation, including the split-description discrepancy and a misassigned checkpoint in the earlier audit.
- The source preserves third-party notices. See [third-party notices](THIRD_PARTY_NOTICES.md). The authors must approve the license for their own implementation and confirm redistribution rights before public release.
