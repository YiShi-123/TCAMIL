# TCAMIL

**Two-stage Cluster-aware Aligned Multiple Instance Learning** for KRAS mutation prediction from colorectal cancer H&E whole-slide images (WSIs).

This repository contains the morphology-aware local-to-global clustering and hierarchical MIL pipeline associated with:

> Li Z, Shi Y, Yang N, Yang J, Liu F, He J. Morphological phenotype organisation across whole-slide images for KRAS mutation prediction in colorectal cancer. *Computer Methods and Programs in Biomedicine*, 289 (2027), 109716. [DOI: 10.1016/j.cmpb.2026.109716](https://doi.org/10.1016/j.cmpb.2026.109716). Li and Shi contributed equally.

<p align="center"><img src="TCAMIL.png" alt="TCAMIL framework" width="95%"></p>

## Overview

TCAMIL separates morphology-oriented features (AE_CRC) from discriminative features (UNI2-h). Local morphology prototypes are discovered within each slide and aligned into a shared vocabulary fitted exclusively on training patients. A learned phenotype embedding is fused with each discriminative tile representation; two gated attention layers aggregate tiles within phenotypes and phenotypes within a slide. The model outputs a slide-level probability of KRAS mutation.

The main implementation retains the uploaded model architecture, local anchor-spectral clustering, and global landmark-spectral clustering routines. This release adds explicit data contracts, fold-specific frozen alignment, validation-selected checkpoints, independent external evaluation, and post-hoc attention export. See [reproducibility notes](docs/REPRODUCIBILITY.md) for differences between the supplied source and the published protocol. **The package has been CPU smoke-tested on synthetic data; exact clinical-cohort reproduction is not claimed.**

## Installation

A fresh Python environment is recommended. The CPU-tested package versions are listed in `requirements.txt`. For GPU use, install the PyTorch build compatible with the local NVIDIA driver using [PyTorch's installation guide](https://pytorch.org/get-started/locally/). Use Python 3.13 for the tested environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CPU-only example:
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

Optional WSI thumbnail overlays require `openslide-python` and the OpenSlide shared library. The default local PCA backend is scikit-learn; the optional cuML backend requires a compatible RAPIDS/CuPy installation. These optional environments are not included in the tested CPU dependency lock.

Run the synthetic regression/smoke tests:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```

## Data preparation

The study used 349 patients from the private Gansu cohort and 350 patients from the independent Scottish SurGen cohort. Each patient contributed one eligible H&E WSI. `label=0` denotes KRAS wild-type, and `label=1` denotes KRAS mutant. No clinical data, private labels, original fold lists or pretrained weights are distributed in this package.

1. Use the original tissue mask and tile extraction workflow (e.g. TRIDENT), with non-overlapping 256 × 256 tiles at effective 20× magnification. Both encoders must use the **same valid tile set and the same level-0 coordinate convention**. Use the exact historical AE_CRC and UNI2-h encoders, weights and input preprocessing for reproducibility; their encoder source/weights were absent from the supplied archive.
2. Produce morphology CSVs (`features.csv`, 512 features per tile) and prediction H5 files (`features` of shape `[N,1536]`, `coords` of shape `[N,2]`). The original local-clustering CSVs are also accepted. The optional [feature extraction adapter](docs/DATA_FORMAT.md) supports a trusted TorchScript encoder or a user-supplied model factory, but does not substitute a different encoder for the missing original.
3. Prepare patient labels and the original patient-level split files (`splits_0.csv` through `splits_9.csv`). See [data format](docs/DATA_FORMAT.md) for exact schemas and examples.

Expected layout:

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
    local/<slide_id>/features.csv
    local/<slide_id>/cluster_assignments.csv
    prediction/<slide_id>.h5
```

### 1. Local phenotype discovery

Skip this step if the original morphology features and local cluster assignments are already available. Otherwise:

```bash
python -m TCAMIL.Cluster.local_clustering \
  --feature_root data/gansu/morphology \
  --output_root data/gansu/local \
  --morph_dim 512 --pca_dim 256 --seed 42
```

The equivalent shorter entry point is `python -m TCAMIL.Cluster` with the same arguments. Both call the retained kernel in `TCAMIL/Cluster/Clustering.py`. The optional original tile-based workflow, with its data-loading, sampling, plotting, logging and parallel-processing modules, is described in [Cluster/README.md](TCAMIL/Cluster/README.md).

Repeat for SurGen, independently per WSI. Local clustering uses within-slide standardization, PCA and the supplied anchor-based spectral algorithm (`ceil(0.25 * sqrt(N))` clusters for the normal-size branch). The original small-slide fallback uses one cluster when `N <= pca_dim`. Local prototype means are calculated later in the original morphology feature space, not in slide-specific PCA coordinates.

### 2. Training and validation

Use the original split files to reproduce the published 8:1:1 rotation. For a new dataset only, `python -m TCAMIL.utils.splits --label_csv ... --output_dir ... --folds 10 --seed 1` creates new stratified, mutually exclusive folds. These are not the original published partitions.

```bash
python train.py \
  --all_folds --fold 10 \
  --cluster_root data/gansu/local \
  --feature_dir data/gansu/prediction \
  --label_csv data/gansu/labels.csv --split_dir data/gansu/splits \
  --output_dir runs/gansu --device auto \
  --num_clusters 14 --feature_dim 1536 --morph_dim 512 \
  --global_pca_dim 32 --p_landmarks 128 --r_neighbors 5 \
  --seed 1 --n_epochs 50 --lr 0.0005 --wd 0.0001 \
  --label_smoothing 0.05 --slide_dropout 0.3 \
  --sampling paper --patch_fraction 0.30
```

For a single fold, replace `--all_folds` with `--k 0` (or another fold index). Training fails if the output fold directory already exists rather than silently mixing experiments. The paper describes 30% phenotype-wise stochastic tile retention during training; the supplied historical source instead caps each phenotype at 300 tiles. To run the latter explicitly, replace the two sampling flags with `--sampling legacy_cap --max_patches_per_cluster 300`. The underlying MIL parameters and attention computation are unchanged. Do not describe the two settings as numerically interchangeable.

The scaler, global PCA, landmarks, spectral basis and global K-means are fitted only on training patients, then frozen to assign validation and test prototypes. The checkpoint with maximum validation AUC is selected (50 epochs, no early stopping by default). The training command writes validation results and the best checkpoint only. It fits alignment on training prototypes and prepares frozen coordinate maps for all three splits; it does not load test bags or calculate test predictions. Evaluation of the held-out test patients is a separate command. Ten-fold means and sample standard deviations are written separately; these are fold-level summaries, not probability ensembles.

Repeat validation of saved checkpoints (optional, no refit):

```bash
python validate.py --all_folds \
  --feature_dir data/gansu/prediction --label_csv data/gansu/labels.csv \
  --split_dir data/gansu/splits --output_dir runs/gansu
```

### 3. Held-out internal test

Run after training. Evaluation uses all valid tiles and the saved fold-specific alignment and checkpoint; no training or model selection occurs:

```bash
python test.py --all_folds \
  --feature_dir data/gansu/prediction --label_csv data/gansu/labels.csv \
  --split_dir data/gansu/splits --output_dir runs/gansu
```

### 4. Frozen external evaluation

```bash
python external_test.py --all_folds \
  --cluster_root data/surgen/local --feature_dir data/surgen/prediction \
  --label_csv data/surgen/labels.csv --output_dir runs/gansu \
  --external_output runs/surgen
```

Every validation-selected Gansu fold model is applied separately to the same external cohort. The source vocabulary is loaded and used only for transformation and prediction; no source/target alignment refitting, target fine-tuning, or threshold optimisation is performed. All predictions and metrics are saved for each source fold. The caller is responsible for ensuring the external patients were never used in development.

### 5. Attention and phenotype interpretation

```bash
python -m TCAMIL.analysis.attention_analysis --run_dir runs/gansu --k 9 \
  --scope all --label_csv data/gansu/labels.csv --split_dir data/gansu/splits \
  --feature_dir data/gansu/prediction --output_dir runs/attention_fold9
```

Use `--scope test` for held-out-only attention; `--scope all` describes the representative fold's full-cohort phenotype space and includes training/validation patients. The raw tile weight is the product of intra- and inter-phenotype attention. Display normalization uses the recovered historical `log1p(N*w)`, 2nd/98th percentile clipping, min-max normalization and exponent 0.15; the high-attention threshold defaults to 0.833. The exported table separately reports high-attention counts, share of all high-attention tiles, within-phenotype high-attention rate, and enrichment. These are model-attention summaries, not patch-level KRAS labels.

```bash
python -m TCAMIL.analysis.crossfold_ot --run_dir runs/gansu \
  --output_dir runs/ot --folds 10 --num_clusters 14 --pca_dim 32
```

The post-hoc OT implementation uses training-patch-weighted original-space phenotype centroids, a shared PCA representation, cosine distance, and exact balanced transport via linear programming. It selects the fold with minimum mean transport cost and writes row-normalized Top-1 correspondence plus full transport plans. This centroid implementation is explicitly documented as a release reconstruction of the analysis, not a verified rerun of the exact published Fig. 4. Top-1 mapping may be many-to-one; numeric cluster IDs from different folds cannot be pooled or treated as equal.

Optional spatial visualization:

```bash
python -m TCAMIL.analysis.visualize \
  --attention_csv runs/attention_fold9/patch_attention.csv \
  --slide_id SLIDE_001 --tile_size_level0 512 \
  --wsi /path/to/SLIDE_001.svs --patch_dir /path/to/SLIDE_001 \
  --output_dir runs/visualization
```

`512` is an example for a 256-pixel 20× tile extracted from a 40× WSI. Supply the actual tile footprint in level-0 pixels; otherwise maps will be misplaced.

The four root scripts are also available as `python -m TCAMIL.train`, `python -m TCAMIL.validate`, `python -m TCAMIL.test`, and `python -m TCAMIL.external_test`. These replace the earlier `--phase` CLI.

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
TCAMIL/                        # repository root
  train.py                     # training + per-epoch validation
  validate.py                  # saved-checkpoint validation
  test.py                      # held-out internal test
  external_test.py             # frozen independent external evaluation
  TCAMIL/                      # importable package
    Cluster/                   # original local clustering framework and license
      local_clustering.py      # feature-based local clustering CLI
      global_alignment.py      # training-only global landmark-spectral alignment
      extract_features.py      # exact-encoder adapter
    models/tcamil.py           # TCAMIL architecture and gated attention
    datasets/wsi_dataset.py    # WSI bags
    utils/
      trainer.py               # training and checkpoint selection
      metrics.py               # metrics and evaluation
      data.py                  # input contracts and coordinates
      splits.py                # new-data split generator
      seed.py                  # random seed setup
      experiment.py            # shared experiment orchestration
    analysis/
      attention_analysis.py    # hierarchical attention export
      crossfold_ot.py          # exact OT correspondence
      visualize.py             # spatial maps and representative tiles
    clustering_pipeline.py    # old LSC pickle import path only
  docs/                        # data format and reproducibility
  tests/                       # synthetic CPU regression tests
  examples/                    # example input schemas
```

See [REORGANIZATION.md](docs/REORGANIZATION.md) for the directory migration and regression tests, and [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for release limitations, historical checkpoint migration and author checklist. The reused framework is integrated in `TCAMIL/Cluster/`, with original license and attribution in `TCAMIL/Cluster/LICENSE.md` and `TCAMIL/Cluster/NOTICE.md`. TCAMIL uses the supplied authors’ morphology-organisation and hierarchical aggregation method within the reused engineering framework. The upstream license and attribution are retained. The repository-level license for the authors' own code requires author approval before public distribution. This research implementation is not a clinically validated diagnostic device.
