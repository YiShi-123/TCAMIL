# TCAMIL

**Two-stage Cluster-aware Aligned Multiple Instance Learning** for KRAS mutation prediction from colorectal cancer H&E whole-slide images (WSIs).

This repository contains the morphology-aware local-to-global clustering and hierarchical MIL pipeline associated with:

> Li Z, Shi Y, Yang N, Yang J, Liu F, He J. Morphological phenotype organisation across whole-slide images for KRAS mutation prediction in colorectal cancer. *Computer Methods and Programs in Biomedicine*, 289 (2027), 109716. [DOI: 10.1016/j.cmpb.2026.109716](https://doi.org/10.1016/j.cmpb.2026.109716). Li and Shi contributed equally.

<p align="center"><img src="TCAMIL.png" alt="TCAMIL framework" width="95%"></p>

## Overview

TCAMIL uses AE_CRC morphology features for within-slide clustering and cross-slide phenotype alignment, and UNI2-h discriminative features for phenotype-guided hierarchical MIL. The global vocabulary is fitted only on training patients. A checkpoint is selected by validation AUC; the held-out and external cohorts are evaluated separately without refitting.

## Installation

Run from the repository root. The tested CPU environment uses Python 3.13 and the versions in `requirements.txt`. For GPU use, install the PyTorch build compatible with your CUDA driver.

```bash
pip install -r requirements.txt
```

For the optional tile-folder clustering workflow, install the optional dependencies with `pip install -e '.[cluster]'`. GPU PCA additionally requires a compatible RAPIDS/CuPy environment; optional WSI overlays require OpenSlide.

## Data preparation

The original experiments used 349 Gansu patients for internal cross-validation and 350 independent SurGen patients for external evaluation. KRAS wild-type is label 0, and mutant is label 1. One eligible H&E WSI was retained per patient.

Use the same 256 × 256, 20× valid tile set in both feature branches, with consistent level-0 coordinates. Provide the original AE_CRC morphology features (512 dimensions) and UNI2-h prediction features (1536 dimensions), or the exact encoders, weights and preprocessing. Original weights, clinical images, labels and study split files are not distributed in this repository. See [data format and encoder preparation](docs/DATA_FORMAT.md).

```text
data/
  gansu/
    labels.csv
    splits/splits_0.csv ... splits_9.csv
    morphology/<slide_id>/features.csv
    local/<slide_id>/features.csv
    local/<slide_id>/cluster_assignments.csv
    prediction/<slide_id>.h5
  surgen/
    labels.csv
    morphology/<slide_id>/features.csv
    local/<slide_id>/features.csv
    local/<slide_id>/cluster_assignments.csv
    prediction/<slide_id>.h5
```

### Local clustering

Skip this step if the original local features and cluster assignments are available. Otherwise, run the numerical implementation directly:

```bash
python -m TCAMIL.Cluster.local_clustering --feature_root data/gansu/morphology --output_root data/gansu/local
python -m TCAMIL.Cluster.local_clustering --feature_root data/surgen/morphology --output_root data/surgen/local
```

Local clustering uses within-slide standardization, PCA (256 dimensions, seed 42) and the original anchor-spectral kernel, with `ceil(0.25 * sqrt(N))` clusters in the normal-size branch. The small-slide fallback uses one cluster when `N <= pca_dim`. The optional complete image-folder workflow is documented in [Cluster/README.md](TCAMIL/Cluster/README.md).

Use the original split CSVs for reproduction. For a new cohort only, generate stratified rotating partitions with `python -m TCAMIL.utils.splits --label_csv data/gansu/labels.csv --output_dir data/gansu/splits`. These are not the original study partitions.

## Train and evaluate

Edit **`TCAMIL/config.py`** once: set the source and external cohort paths, output directories, fold selection and training parameters. All four root scripts read this file. By default, the experiment runs ten folds, each with eight training folds, one validation fold and one held-out test fold.

```bash
python train.py
python validate.py      # optional: training already validates each epoch
python test.py
python external_test.py
```

Each script contains its own execution logic. The shared model, numerical routines and artifact checks are imported normally; no duplicate entry-point scripts or installed command aliases are used. Optional CLI overrides remain available (`python train.py --help`). To run only fold 0, use `python train.py --k 0`, or set `all_folds=False` and `k=0` in the configuration. Set a new output directory for a new training run or external evaluation; the code refuses to overwrite an existing fold directory during those stages.

- **Training:** fit the training-only global vocabulary, map validation/test prototypes using the frozen vocabulary, train on training bags, and select `best_val_auc.pth` using validation AUC. No held-out test predictions are calculated during training.
- **Validation:** repeat saved-checkpoint evaluation on the validation split, without fitting or selecting a new checkpoint.
- **Internal test:** load the saved checkpoint and the held-out coordinate map; evaluate all valid tiles.
- **External test:** apply each of the ten frozen source models and its own frozen vocabulary to the same independent cohort. No target refit, fine-tuning or threshold optimization is performed. Report the mean across folds, not an ensemble of probabilities.

The published configuration retains 30% of tiles per phenotype during training (`sampling="paper"`, `patch_fraction=0.30`). The supplied historical implementation instead capped each phenotype at 300 tiles (`sampling="legacy_cap"`, `max_patches_per_cluster=300`). Both are retained, but are not interchangeable; confirm the original clinical-run configuration. The core training parameters and numerical routines are unchanged from v0.1.1.

## Optional phenotype and attention analysis

These are direct modules, not duplicate command wrappers. The following examples use the default directory layout.

```bash
python -m TCAMIL.analysis.crossfold_ot --run_dir runs/gansu --output_dir runs/ot
python -m TCAMIL.analysis.attention_analysis --run_dir runs/gansu --k 9 --scope all --label_csv data/gansu/labels.csv --split_dir data/gansu/splits --feature_dir data/gansu/prediction --output_dir runs/attention_fold9
```

Exact balanced OT compares independently fitted fold vocabularies using a common PCA representation and cosine costs. This centroid implementation is a documented reconstruction, not a verified rerun of the exact published Fig. 4. Fold-specific IDs cannot be pooled directly. `--scope all` gives a descriptive representative-fold analysis, including training/validation patients; use `--scope test` for held-out-only attention. Raw attention equals intra-phenotype weight times inter-phenotype weight. Display normalization and the 0.833 threshold are retained. The attention summary separates high-attention counts, contribution share, within-phenotype rate and enrichment; none is a patch-level KRAS label.

For spatial maps and representative tiles, use `python -m TCAMIL.analysis.visualize --help`. Supply the actual level-0 tile footprint, not merely the tile's resized pixel dimensions.

## Output files

| Artifact | Purpose |
| --- | --- |
| `fold-*/run_config.json` | Fold configuration, label/split and prediction feature fingerprints |
| `fold-*/alignment/global_cluster_model_train_only.pkl` | Frozen fold-specific vocabulary |
| `fold-*/alignment/coord_to_global_cluster_{train,val,test}.pkl` | Slide-scoped coordinate maps |
| `fold-*/alignment/local_cluster_to_global_*.csv` | Local-to-global labels |
| `fold-*/alignment/patch_to_global_cluster_*.csv` | Tile-level labels and coordinates |
| `fold-*/alignment/train_local_prototypes.{npy,csv}` | Original-space prototypes and metadata for post-hoc OT |
| `fold-*/best_val_auc.pth` | Validation-selected checkpoint with model configuration and alignment fingerprint |
| `fold-*/epoch_history.csv` | Training loss and validation metrics |
| `fold-*/metrics.json` | Training result (best epoch and validation metrics only) |
| `fold-*/{val,test,external}_predictions.csv` | Patient/slide predictions for the specified evaluation |
| `*_fold_metrics.csv`, `*_summary.csv` | Cross-fold results and mean/std/count |
| `patch_attention.csv`, `phenotype_attention.csv` | Fold-specific attention and enrichment analysis |

## Repository structure

```text
TCAMIL/
  train.py                     # training and per-epoch validation
  validate.py                  # optional saved-checkpoint validation
  test.py                      # held-out internal test
  external_test.py             # frozen independent external test
  TCAMIL/
    config.py                  # editable paths and experiment parameters
    Cluster/                   # local clustering and global alignment
    models/tcamil.py           # core TCAMIL architecture
    datasets/wsi_dataset.py    # WSI bags
    utils/                     # trainer, metrics, split and data checks
    analysis/                  # OT, attention, spatial visualization
  docs/                        # data format and reproducibility notes
  examples/                    # fictional input schemas
  tests/                       # synthetic CPU tests
```

Run the tests with `python -m unittest discover -s tests -v` (set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for CPU testing).

## Reproducibility and licensing

This version has been tested on synthetic CPU data. Exact clinical-cohort reproduction, GPU execution and the original encoder extraction have not been verified in this release. See [reproducibility notes](docs/REPRODUCIBILITY.md) and [release changes](docs/REORGANIZATION.md). A small compatibility module is retained only for trusted older fitted-vocabulary pickles; it is not a command entry point.

The reused clustering engineering framework is included under `TCAMIL/Cluster/`, with upstream attribution and CC BY-NC 4.0 terms preserved in `LICENSE.md` and `NOTICE.md` in that directory. The authors' own repository-wide license still requires their approval. This research implementation is not a clinically validated diagnostic device.
