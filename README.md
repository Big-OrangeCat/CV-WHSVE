# CV-WHSVE: PLR Drug-Use Screening Code

This repository contains code associated with the manuscript:

**Explainable Machine-Learning Framework for Non-Invasive Drug-Use Screening Based on Pupillary Light Reflex Dynamics**

This revision provides an executable, leakage-aware implementation of the
reported workflow. Real participant data, trained weights, predictions, and
generated scientific results are intentionally excluded.

## What is included

```text
src/
  cv_whsve/
    model_pool.py                       # 17 preprocessing-aware candidate pipelines
    ga_selection.py                     # GA subset selection from inner OOF probabilities
    nested_validation.py                # Nested selection, weighting, calibration and testing
    run_cv_whsve_with_shap.py           # Backward-compatible command-line entry point
    run_ablation_analysis.py           # Ablation/auxiliary model comparison script
    run_stacking_meta_comparison.py    # Stacking meta-classifier comparison script
  baselines_1d/
    train_1d_mobilenet_v3.py
    train_tsm_1d.py
    train_micro_bilstm.py
  tabular_deep/
    compare_utils.py
    compare_tabtransformer.py
    compare_tabm.py
    compare_tabr.py
    run_compare_3x.py
  run_repro_3x.py                       # Ten-seed mean and sample-SD analysis
scripts/
  generate_synthetic_data.py            # Non-clinical example-data generator
  smoke_test.py                          # Fast end-to-end executable check
  drug_category_metrics.py               # Metrics from an author-supplied category map
  shap_padding_sensitivity.py            # Controlled median-padding sensitivity analysis
  sequence_convergence.py                 # Development-only 1D learning curves
  sequence_fixed80.py                     # Evaluate the final epoch of three sequence models
  plot_sequence_convergence.py            # Aggregate curve plotting
data/
  synthetic_plr.csv                     # Simulated example only; no participant data
legacy_original_scripts/
  # selected traceable original scripts, renamed to ASCII filenames
```

## Data availability and synthetic example

The original participant-level PLR data and urine-screen labels are sensitive
human-participant data and are not included. The bundled
`data/synthetic_plr.csv` contains simulated curves solely to verify that the
code executes. It must not be used to reproduce, replace, or substantiate the
manuscript's scientific results.
Do not use the synthetic dataset for performance benchmarking, model ranking,
clinical validation, or claims about expected performance on human PLR data.

Scripts expect a CSV file specified by the environment variable:

```bash
PLR_DATA_CSV=/path/to/preprocessed_data.csv
```

If the variable is not set, scripts use the placeholder path:

```text
data/preprocessed_data.csv
```

Only the bundled synthetic example may be committed from the `data/` directory. Do not add real or derived participant data unless the corresponding ethics approval, data-use agreement, and institutional permission explicitly allow public release.

## Expected CSV format

See [DATA_SCHEMA.md](DATA_SCHEMA.md).

In brief, the code expects:

- `D1` to `D125`: one 125-frame pupil-diameter sequence per participant;
- `label`: binary urine-screen label, where `0` denotes healthy control and `1` denotes positive urine drug screen.

## Validation design

The primary implementation follows these steps:

- participant-level stratified 80:20 split;
- random state `42` for the main held-out split in the 1D baseline scripts;
- extraction of 44 predefined engineered PLR features;
- removal of three invariant acquisition descriptors (`baseline_reference`,
  `stimulus_onset_frame`, and `sequence_length`), leaving the reported 41
  signal-derived model inputs;
- fold-specific median imputation, zero-variance filtering and, where needed,
  standardisation inside each classifier pipeline;
- five-fold outer and five-fold inner stratified cross-validation on the
  training partition;
- GA selection based only on inner out-of-fold probabilities, using
  `0.6 * F1 + 0.4 * AUROC`;
- ensemble weights estimated from nested outer-fold accuracy;
- probability calibration and threshold selection using nested training OOF
  predictions, followed by one evaluation on the held-out test partition;
- repeated complete analyses over ten random seeds with mean and sample SD;
- 1D sequence baselines trained with 80 epochs, batch size 64, AdamW, learning rate `3e-4`, and weight decay `1e-4`.

The retrospective 1D convergence diagnostic is distinct from the reported
80-epoch held-out comparison. It divides only the development partition into
training and validation sets, records aggregate epoch-wise metrics, and never
uses held-out records to create or select a curve. The saved CSV contains no
participant-level observations or predictions.

The file `training_feature_filter.csv` records the feature filter fitted on the
complete training partition for reporting. During validation, separate copies
of the same preprocessing steps are fitted inside each fold.

## Installation

The revision was tested with Python 3.8.5. Create an isolated environment and install the listed dependencies:

```bash
pip install -r requirements.txt
```

Some optional tabular deep-learning baselines may require additional packages depending on the local environment.

## Quick executable check

The following command regenerates the simulated CSV and runs a small two-fold
smoke test. This is a software check, not a scientific analysis.

```bash
python -m scripts.smoke_test
```

## Scientific analysis on an authorised local CSV

PowerShell:

```powershell
$env:PLR_DATA_CSV="D:\private_data\preprocessed_data.csv"
python -m src.cv_whsve.run_cv_whsve_with_shap --out outputs\main_nested
```

Bash:

```bash
export PLR_DATA_CSV=/private_data/preprocessed_data.csv
python -m src.cv_whsve.run_cv_whsve_with_shap --out outputs/main_nested
```

Ten-seed repeated evaluation:

```bash
python -m src.run_repro_3x --data /private_data/preprocessed_data.csv --out outputs/repeated_nested
```

Use the default `full` candidate profile for manuscript analyses. The `smoke`
profile exists only to keep the synthetic software test short.

Development-only convergence diagnostic on an authorised local CSV:

```bash
python -m scripts.sequence_convergence --data /private_data/preprocessed_data.csv \
  --output outputs/sequence_learning_curves.csv --epochs 240
python -m scripts.plot_sequence_convergence \
  --metrics outputs/sequence_learning_curves.csv \
  --output outputs/supplementary_sequence_convergence.pdf
```

Running these commands on the bundled synthetic CSV verifies only software
execution; synthetic curves are not evidence of real-data learning behaviour.

## Additional analyses

The drug-category script calculates exploratory metrics from held-out predictions
and a private category file containing `row_id` and `drug_category`. For each
category, positive-screen records are compared with the held-out controls. The
participant-level category file is not distributed with this repository:

```bash
python -m scripts.drug_category_metrics \
  --predictions outputs/main_nested/test_predictions.csv \
  --categories /private_data/drug_categories.csv \
  --out outputs/main_nested/drug_category_metrics.csv
```

The SHAP sensitivity script introduces controlled missing blocks into PLR
sequences and compares median padding with linear interpolation. This simulated
analysis assesses the sensitivity of feature attributions to the two procedures;
it does not reconstruct missingness in the original recordings:

```bash
python -m scripts.shap_padding_sensitivity \
  --data /private_data/preprocessed_data.csv \
  --weights outputs/main_nested/nested_weights.csv \
  --out outputs/shap_padding_sensitivity
```

### Fixed-duration sequence models

Run the three sequence baselines from the repository root:

```bash
python -m scripts.sequence_fixed80 --data data/synthetic_plr.csv --out outputs/fixed80_demo
```

For study data, substitute a locally authorized preprocessed CSV in the same
row order as the nested analysis. Optionally add
`--reference outputs/main_nested/test_predictions.csv` to check the test row
keys and labels against the seed-42 nested split. The script fits per-time-point
normalization on the development partition, resets the random seed to 42
for each architecture and evaluates only the epoch-80 checkpoint. Accuracy
and F1 use a 0.5 cutoff. The output `fixed80_metrics.csv` contains aggregate
metrics only. Results on synthetic inputs test execution, not performance.
Numerical results may vary with hardware and software versions.

### Feature, sequence-model, and prevalence analyses

After running the ten-seed nested workflow on an authorised participant-level
dataset, the following commands assess development-set variance inflation
factors, illustrate predictive values under hypothetical prevalence scenarios,
evaluate sequence baselines with development-selected early stopping, and
summarise SHAP rank stability across the ten final nested ensembles:

```bash
python -m scripts.vif_prevalence_analysis --repository . \
  --data /private_data/preprocessed_data.csv \
  --reference outputs/repeated_nested/seed_42 \
  --out outputs/vif_prevalence

python -m scripts.sequence_early_stopping --repository . \
  --data /private_data/preprocessed_data.csv \
  --reference outputs/repeated_nested/seed_42 \
  --out outputs/sequence_early_stopping

python -m scripts.shap_repeated_splits --repository . \
  --data /private_data/preprocessed_data.csv \
  --archive outputs/repeated_nested \
  --out outputs/shap_repeated
```

These commands use local model-development outputs and do not distribute the
participant-level recordings or predictions. The hypothetical prevalence
calculations are conditional on the assumptions documented in the accompanying
manuscript and are not external clinical validation. The sequence-model
experiment is an additional analysis, separate from the earlier fixed-duration
comparison. SHAP stability is computed for the repeated nested ensembles and is
distinct from the original fixed-split explanation figure.

## Generated outputs and data handling

Scripts write analysis-specific results to the selected output directory. Some
outputs may contain participant-level predictions. The `.gitignore` excludes
common result files and output directories, but contributors should review staged
files before committing. Participant-level data, derived predictions, trained
model weights, and generated scientific results must not be published in this
repository.
