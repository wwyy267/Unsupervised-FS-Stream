# Unsupervised Feature Selection on Data Streams via Contrastive Learning and Online GMM Discriminant Analysis

This repository contains the implementation for the paper **"Unsupervised feature selection on data streams via contrastive learning and online GMM discriminant analysis"**.

## Project Structure

- `main.py`: Entry point (calls `run_experiment()`)
- `experiment.py`: End-to-end experiment pipeline (data loading, feature selection, evaluation, result saving)
- `OnlineGMM.py`: `OnlineGMM` model and optimization logic
- `config.py`: Runtime configuration and argument parsing
- `data/`: Input `.mat` datasets (e.g., `coil20.mat`)


## Requirements

- Python 3.9+ (recommended)
- Packages listed in `requirements.txt`

## Installation

```bash
pip install -r requirements.txt
```

## Data Format

Each dataset `.mat` file is expected to include:

- `data`: feature matrix of shape `(n_samples, n_features)`
- `label`: label vector of shape `(n_samples,)` or `(n_samples, 1)`

Default dataset path:

- `data/coil20.mat`

## Run

```bash
python main.py
```

The script runs 5 repeated experiments and reports mean/std metrics for each `K` in `all_k`.


## Output

Results are saved as a `.mat` file to:

- `result/{dataset_name}_all_metrics.mat`

Stored keys include:

- `k_list`
- `svm_acc_mean`, `svm_acc_std`
- `knn_acc_mean`, `knn_acc_std`
- `clustering_acc_mean`, `clustering_acc_std`
- `nmi_mean`, `nmi_std`

## Key Configurations (`config.py`)

- `out_dim`: projected subspace dimension
- `nanpta1`: weight for `L21_loss`
- `nanpta2`: weight for contrastive term
- `lr`: optimizer learning rate
- `num_epochs`: inner optimization epochs per batch
- `k`: number of mixture/components/classes for `OnlineGMM`
- `epochs`: number of passes over data loader
- `batch_size`: data loader batch size
- `all_k`: feature dimensions to evaluate (supports `range(...)` or comma-separated values)
- `dataset_path`: input dataset path

## Quick Notes

- For command-line argument overrides, change `parse_args([])` in `config.py` to `parse_args()`.
- Ensure your `.mat` file uses keys `data` and `label`.
