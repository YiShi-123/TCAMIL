# TCAMIL

**TCAMIL (Two-stage Cluster-aware Aligned Multiple Instance Learning)** predicts KRAS mutation status from colorectal cancer H&E whole-slide images. Morphological features organise tiles into shared phenotype groups; discriminative features and phenotype identities then enter a hierarchical attention model.

**Paper:** Zirong Li, Yi Shi, Nan Yang, Jiacheng Yang, Fenglei Liu, and Jiangping He. *Morphological phenotype organisation across whole-slide images for KRAS mutation prediction in colorectal cancer*. Computer Methods and Programs in Biomedicine, 289 (2027), 109716. [DOI: 10.1016/j.cmpb.2026.109716](https://doi.org/10.1016/j.cmpb.2026.109716).

<p align="center">
  <img src="TCAMIL.png" width="95%" alt="TCAMIL framework">
</p>

## Included code

The existing directory layout and model implementation are retained.

| File or directory | Role |
| --- | --- |
| `TCAMIL/DeepCluster-main/` | Adapted local feature-extraction and within-slide clustering framework |
| `TCAMIL/DeepCluster-main/run_clustering.py` | Local-clustering entry point |
| `TCAMIL/DeepCluster-main/Encoders/` | Restored upstream AE_CRC architecture and adapter |
| `TCAMIL/clustering_pipeline.py` | Training-fold global vocabulary and frozen validation/test assignments |
| `TCAMIL/run_tcamil.py` | Entry point for one-fold training or held-out evaluation |
| `TCAMIL/tcamil_runner.py` | H5 data loading, training, checkpoint selection and metrics |
| `TCAMIL/models/tcamil.py` | Phenotype embedding and two-level gated attention |

**This package does not contain every component used in the paper.** The AE_CRC architecture and adapter have been restored from the upstream source cited below. The AE_CRC pretrained checkpoint, UNI2-h feature-export pipeline, WSI tiling code, independent external-cohort evaluation script, and attention/cross-fold OT analysis scripts are not bundled. Private images, patient labels, original split files and trained TCAMIL checkpoints are also not included.

If you already have the local feature/assignment CSV files and the discriminative-feature H5 files described below, you can start directly with global clustering and MIL training. Running from raw tiles requires the compatible AE_CRC checkpoint described below. The restored upstream code is identified by commit; its historical identity with the exact files used in the published experiments has not been established.

## Installation

Use a Python 3.10 environment. Install a matched PyTorch/torchvision pair for your hardware using the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/), then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The supplied legacy local-clustering environment specified PyTorch 2.0.1 and torchvision 0.15.2. For example, the corresponding CPU installation is:

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For GPU use, select the appropriate CUDA build of the same matched pair from the official instructions. The dependency bounds in `requirements.txt` are conservative installation constraints, **not a recovered lockfile of the published experiments**. Optional alternative encoder modules may require their own additional packages.

CuPy/cuML are optional for local PCA acceleration. Local spectral clustering uses the supplied scikit-learn implementation. The older `DeepCluster-main/environment.yml` is retained as historical context; it is not the installation specification for this full repository.

## Data format

The following examples illustrate file formats only. `slide_A` and similar names are synthetic identifiers. Use one stable identifier across the label CSV, split CSV, local-output folder and H5 basename. For the paper's one-slide-per-patient setting, run with `--dataset CustomDataset`.

### 1. Slide labels

`labels.csv`:

```csv
ID,label
slide_A,0
slide_B,1
slide_C,0
slide_D,1
slide_E,0
slide_F,1
```

For binary KRAS prediction, use a consistent definition such as `0 = wild type` and `1 = mutant`. AUC and binary precision/recall/F1 use class 1 as the positive class.

### 2. Patient-disjoint splits

Prepare `splits_0.csv` through `splits_9.csv`. Each file contains `train`, `val` and `test` columns. Unequal column lengths are padded with empty cells. An illustrative file is:

```csv
train,val,test
slide_A,slide_C,slide_E
slide_B,slide_D,slide_F
```

A patient must not appear in more than one subset in the same fold. Use sufficiently sized subsets containing both classes; the six-row illustration is not a meaningful training dataset. The code reads your existing splits and does not generate them. The published protocol used an 8:1:1 patient allocation over ten folds.

### 3. Local morphology features and assignments

For each slide, place these two files together, for example:

- `local_output/features/slide_A/features.csv`
- `local_output/features/slide_A/cluster_assignments.csv`

`features.csv` contains numerical columns `Feature_1` through `Feature_D` and a `File_Path` column. `D` is the morphology-encoder dimension (512 for the paper's AE_CRC features). Save the original morphology feature vectors: slide-specific PCA is used for local clustering, while global prototypes are computed from the original feature vectors.

`cluster_assignments.csv` contains:

```csv
File_Path,Cluster
/path/to/patches/slide_A/x0_y0.png,0
/path/to/patches/slide_A/x256_y0.png,1
```

The two CSVs must have matching, unique `File_Path` entries. `Cluster` is the local integer cluster ID. Keep a single pair of local-output files per slide under `--cluster_root`.

Tile filenames must encode coordinates that agree with the H5 coordinates, for example `x256_y512.png`. All files must use the same coordinate reference, scale and orientation. The CSV paths serve as merge keys and coordinate carriers during global clustering; raw image loading is only needed for local feature extraction or image-based visualization.

### 4. Discriminative features

Each slide has one file, for example `uni2_features/slide_A.h5`, with:

| H5 dataset | Shape | Meaning |
| --- | --- | --- |
| `features` | `(N, feature_dim)` | One discriminative feature vector per tile; 1536 dimensions for UNI2-h |
| `coords` | `(N, 2)` | Corresponding integer `(x, y)` tile coordinates in the same row order |

Every H5 tile must have a matching local cluster assignment. Missing coordinates must be resolved in preprocessing rather than assigning an arbitrary phenotype. AE_CRC morphology features and UNI2-h prediction features are separate inputs.

## Run local clustering

Skip this step if the required local CSV files are already available.

The AE_CRC architecture and adapter are restored from DeepCluster commit `531db15b8af7324c9fa787c871674103962dba88`. Download the [upstream AE_CRC checkpoint archive](https://github.com/rathinaraja/DeepCluster/blob/531db15b8af7324c9fa787c871674103962dba88/Encoders/AE_CRC.zip), extract `AE_CRC.pth`, and pass its path with `--model`. The network and feature processing follow the upstream implementation: 256-pixel input resizing, ImageNet normalisation, and adaptive pooling to a 512-dimensional feature. Keep this encoder and preprocessing consistent across all local feature files. Other optional encoder names require their own compatible modules and weights; they have not been added to this release.

The upstream `AE_CRC.zip` has SHA-256 `69518531a412269e132358fccdc9395ef5066fc75c82d4d708161be0a745aaad` and contains `AE_CRC.pth`. This identifies the downloaded upstream weights; it does not authenticate them as the exact historical experiment checkpoint.

Run from the repository root:

```bash
python TCAMIL/DeepCluster-main/run_clustering.py \
    --input_path /path/to/patches \
    --output_path /path/to/local_output \
    --feature_ext ae_crc \
    --model /path/to/AE_CRC.pth \
    --gpu_ids 0 \
    --batch_size 128 \
    --dim_reduce 256 \
    --store_features true \
    --use_gpu_clustering false
```

The input directory contains one folder per slide. Keep `--store_features true` so that subsequent global clustering can read both CSV outputs. The local routine standardises features, applies PCA, and uses landmark-based spectral clustering with `K = ceil(0.25 * sqrt(N))`. If a slide has no more tiles than the requested PCA dimension, the existing implementation places its tiles in one local cluster.

`--use_gpu_clustering false` selects the CPU PCA path; it does not disable GPU feature extraction. Add `--device cpu` for CPU-only feature extraction. The original local PCA and spectral routines use random state 42.

Image loading retains the original default of four workers on CUDA and two on CPU. Set `--num_workers 0` for single-process loading when multiprocessing is unavailable. This changes loading concurrency, not preprocessing or feature calculations.

## Global clustering and MIL training

For one fold:

```bash
python TCAMIL/run_tcamil.py \
    --phase train \
    --dataset CustomDataset \
    --pretrain UNI2 \
    --k 0 \
    --fold 10 \
    --cluster_root /path/to/local_output \
    --feature_dir /path/to/uni2_features \
    --label_csv /path/to/labels.csv \
    --split_dir /path/to/splits \
    --output_dir /path/to/experiments \
    --num_clusters 14 \
    --feature_dim 1536
```

`--pretrain` names a directory in the experiment output path; it does not load or select a feature extractor. The model reads the features already stored in `--feature_dir`.

For each fold, the pipeline:

1. Averages the original morphology features within each local cluster to obtain prototypes.
2. Fits standardisation, global PCA, size-weighted prototype replication and global spectral clustering using training slides only.
3. Assigns validation and test prototypes using the frozen training vocabulary.
4. Matches H5 tiles to their global phenotype IDs by slide and coordinate.
5. Trains the hierarchical MIL model, selects the checkpoint with the highest validation AUC, and evaluates that checkpoint on the held-out test set.

To run ten folds, repeat the command with `--k 0` through `--k 9`, retaining the other settings. The default `--fold 10` describes the split scheme; a single invocation processes only `--k`.

For validation or internal testing, use the same command and configuration, changing only `--phase` to `val` or `test`. The saved clustering vocabulary and selected model checkpoint must be available. Evaluation does not fit a new global vocabulary.

### Outputs and cache reuse

Global clustering writes to `<cluster_root>/val_<num_clusters>/global_clustering_fold_<k>/`, including:

- `global_cluster_model_train_only.pkl`
- `coord_to_global_cluster_train.pkl`, `coord_to_global_cluster_val.pkl`, `coord_to_global_cluster_test.pkl`
- `local_cluster_to_global_train_val_test.csv`
- `patch_to_global_cluster_train_val_test.csv`

Coordinate maps use `dict[slide_id][(x, y)] = global_cluster`. Experiment subdirectories below `--output_dir` contain logs and `ckpts/fold-<k>/best_val_auc.pth`. Training records `epoch_history_fold<k>.csv` and `fold_metrics.csv`; evaluation records `val_metrics_only.csv` or `test_metrics_only.csv`.

Cache reuse requires matching clustering settings and recorded input files. An incomplete or incompatible cache is rejected. Archive the previous output and choose a fresh location when deliberately changing a clustering experiment; do not overwrite phenotype mappings associated with an existing checkpoint. Preserve the checkpoint, mapping files, split files and run configuration together.

Legacy clustering caches without the recorded configuration/input metadata are rejected. Legacy model state dictionaries remain loadable, but their pairing with phenotype maps cannot be verified automatically. Newly saved checkpoints record their model settings and coordinate-map hashes.

## Implementation and reproduction notes

- **Sampling:** the supplied model retains at most 300 tiles per phenotype during training by default (`--max_patches_per_cluster 300`). The runner disables this cap for validation and testing, which use all loaded tiles. The paper describes 30% phenotype-wise training sampling; that is a different rule and is not implemented by this fixed cap.
- **Seeds:** the supplied global-clustering/training entry defaults to `--seed 0`; the local PCA/spectral routines use 42. The paper reports seed 1. Retain and report the actual settings used for each run. Changing the training seed alone does not reproduce a different sampling rule or recover historical features and splits.
- **Model:** the default uses phenotype embeddings and intra-/inter-phenotype gated attention. Legacy histogram/ID-dropout arguments have no implementation in the supplied model; unsupported settings are rejected instead of silently ignored. Legacy output-directory tokens are retained for compatibility.
- **Fold identity:** a fold-specific checkpoint must use its corresponding global phenotype vocabulary. Raw IDs such as `G3` in different folds need not represent the same morphology. Cross-fold correspondence requires separate analysis.
- **Evaluation scope:** `--phase test` evaluates the internal test column of the selected split file. It is not an independent external-cohort evaluation command.

The paper used 349 Gansu patients from Gansu Provincial Hospital for internal validation and a 350-patient eligible subset of the Scottish SurGen resource for external evaluation. External results were obtained by applying each of the ten fixed source models to the same external cohort without retraining. The scripts and assets needed to reproduce that complete external workflow are not present in this archive. This source release therefore does not establish numerical reproduction of the paper's results. Maintenance checks use a separate Python 3.12 / PyTorch 2.6 CPU environment; they do not certify a full GPU experiment or the suggested Python 3.10 installation.

## Attribution and license

The local-clustering directory is adapted from [DeepCluster++](https://github.com/rathinaraja/DeepCluster), associated with *STARC-9: A Large-scale Dataset for Multi-Class Tissue Classification for CRC Histopathology*. Its original documentation and [license notice](TCAMIL/DeepCluster-main/License.md) are retained. `Encoders/Auto_encoder.py` and `Encoders/AECRCEncoder.py` were restored from upstream commit `531db15b8af7324c9fa787c871674103962dba88`; the adapter has path/device handling adjustments, while its network and numerical feature-processing operations are preserved. The bundled sample logs describe upstream demonstrations, not TCAMIL experiments. The adaptation uses local spectral clustering in place of the upstream workflow described in that README.

No repository-wide license for the TCAMIL-authored files was supplied. The repository owner should specify their license before describing the whole repository as licensed open source. The third-party notice must not be replaced by an assumed TCAMIL license; pretrained encoders and weights retain their own terms.
