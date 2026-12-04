# Reproducibility and computational resources

## Code and data availability

The Python implementation is available in the public GitHub repository on the
`revision-precision-agriculture` branch:
<https://github.com/papegu/hybrid_improved_stacking_model/tree/revision-precision-agriculture>.
The repository contains the Python source code but intentionally does not
contain CSV or Excel data files.

No Zenodo record or DOI has been verified for this project. The local
benchmark input was `processed/complete_dataset.csv`; it contained 294 rows
and 44 columns and was not committed to the repository. The manuscript
describes ERA5-Land, MODIS, and ISRIC SoilGrids as covariate sources, but the
repository does not currently identify the exact product/version, retrieval
date, source URL, or license for each input, nor a verifiable public source
for the historical yield labels. Therefore, the processed data's permanent
availability is not established by this repository. Do not cite a Zenodo DOI
or claim that the original data are archived until a real record and the
source-data references have been verified.

The repository's data and code availability statement should distinguish
between publicly available code and data that are not included. To rerun the
pipeline, obtain the input table through its verified source and pass its path
to `--yields-csv`; no CSV or Excel file is required in the GitHub repository.

## Benchmark configuration and data footprint

The following is a single profiled CPU run of
`scripts/pipeline_tab_corrected.py` using the local input table. It is an
implementation benchmark, not a new estimate of model accuracy and not the
synthetic India experiment.

| Item | Value |
|---|---|
| Input table | 294 zone-year rows, 44 columns; 14 zones, 2000–2020 |
| Model inputs | 35 selected features |
| Sequence construction | Length 4, stride 4; 70 sequences (56 train, 14 validation) |
| Random seed | 42 |
| Device | CPU; CUDA unavailable |
| Base-model configuration | 10-epoch maximum, batch size 32, learning rate 3e-4, weight decay 5e-4, `d_model=128`, one temporal layer, dropout 0.5 |
| MLP stacking configuration | 30 epochs; default hidden-width multiplier 2 |
| PCA-LogReg stacking | 10 PCA components |
| PyTorch CPU threads in this profiling run | 4 |

## Per-model fitting time and model size

Times are wall-clock seconds for the individual estimator fit in this one run.
They exclude data loading, preprocessing, final evaluation, plotting, and
report export. Base-model timings include the in-loop validation passes used
for early stopping: TimesNet and FEDformerLite stopped after 6 epochs, while
TimeMixer used all 10 epochs. The stacking MLP used 30 epochs.

| Model | Size reported | Fit time (s) |
|---|---:|---:|
| TimesNet | 152,770 trainable parameters | 5.773 |
| FEDformerLite | 186,370 trainable parameters | 2.026 |
| TimeMixer | 71,068 trainable parameters | 3.373 |
| MLP stacking | 6,157 trainable parameters | 0.518 |
| PCA-LogReg stacking | 10 PCA components; 391 fitted PCA-component and logistic-regression coefficients/bias terms counted by the profiler | 0.010 |
| AR(3) | 4 fitted linear coefficients, including intercept | 0.002 |
| Ridge | 141 fitted linear coefficients, including intercept | 0.004 |
| Random Forest | 300 trees; maximum depth 5; minimum leaf size 2 | 0.841 |
| XGBoost | 300 trees; maximum depth 3; learning rate 0.03 | 0.284 |

Neural-network counts are trainable parameters. For PCA-LogReg, the reported
count includes the fitted PCA component matrix and logistic-regression
coefficients/intercept; it is not directly comparable to a neural-network
parameter count. Tree ensembles do not have one fixed parameter count, so
their estimator structure is reported instead.

## Hardware, software, and memory

| Item | Observed environment |
|---|---|
| Operating system | Windows 11 Professional, 64-bit |
| Processor | Intel Core i5-8365U @ 1.60 GHz |
| CPU | 4 physical cores, 8 logical processors |
| Installed memory | 15.82 GiB |
| Accelerator | No CUDA-capable GPU used |
| Python | 3.14.2 |
| PyTorch | 2.11.0+cpu |
| scikit-learn | 1.8.0 |
| NumPy / pandas / SciPy | 2.4.1 / 2.3.3 / 1.17.0 |
| XGBoost | 3.2.0 |
| Memory profiler | psutil 7.2.2; RSS sampled about every 25 ms |
| Peak sampled process memory | 0.521 GiB RSS across the model-fitting intervals |

The RSS value is for the whole Python process, including imported libraries,
data, and retained model objects; it is not an isolated memory allocation for
any one estimator. Because sampling is periodic, short-lived memory peaks may
not be captured. GPU memory use was zero. Timings and memory are machine- and
software-version-dependent and come from one run, not an average across
repeated benchmarks.

## Reproduction command

After obtaining the input table from its verified source, run from the
repository root:

```powershell
python scripts\pipeline_tab_corrected.py `
  --yields-csv processed\complete_dataset.csv `
  --out-patches outputs\compute_benchmark `
  --device cpu `
  --stacking-mode both
```

The benchmark above used four PyTorch CPU threads through
`torch.set_num_threads(4)` in the profiling process. The script's command-line
interface does not currently expose that setting, so exact timing reproduction
requires applying the same setting before calling `main()`.

## Reconciliation required before publication

The benchmark input available in the working environment has 294 rows and 44
columns, and the pipeline constructs 70 sequences with 35 model inputs. This
does not match the manuscript draft's statement of 4,116 zone-year records and
49 features. Reconcile the manuscript's sample-size description with the
specific data file and pipeline run used for the reported results before
claiming these benchmark details describe that experiment.
