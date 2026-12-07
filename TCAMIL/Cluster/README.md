# Cluster: within-slide phenotype discovery

This package integrates the supplied public TCAMIL clustering framework (formerly `DeepCluster-main`). See [NOTICE.md](NOTICE.md) and [LICENSE.md](LICENSE.md) for origin and terms. The TCAMIL clustering method remains the supplied adaptive landmark/anchor-based spectral method; this directory name is an engineering namespace, not the name of an upstream algorithm.

## Recommended reproducible route (pre-extracted AE_CRC features)

From the repository root, after installing the root requirements:

```bash
python -m TCAMIL.Cluster \
  --feature_root data/gansu/morphology \
  --output_root data/gansu/local \
  --morph_dim 512 --pca_dim 256 --seed 42
```

The equivalent `python -m TCAMIL.Cluster.local_clustering` remains supported. Input and output follow [DATA_FORMAT.md](../../docs/DATA_FORMAT.md); the local cluster CSVs feed `train.py`. Both entry points use the numerical kernel in `Clustering.py`. Local clustering uses `ceil(0.25 * sqrt(N))` clusters for `N > pca_dim` and the historical one-cluster fallback otherwise. The optional `--pca_backend cuml` requires a compatible RAPIDS installation.

## Original tile-based workflow (optional)

All original Python workflow modules are included. To use them with images, install the optional dependencies (`python -m pip install -e '.[cluster]'`) and provide the exact trusted historical `Encoders/` package and weights, with its original preprocessing and pooling. The original archive references but does not include those encoder modules or checkpoints. The `--encoder_root` argument points to the **parent directory** of `Encoders/`; it does not automatically download or copy weights. The encoder wrapper must load its own correct checkpoint. Alternatively, use the root `TCAMIL.Cluster.extract_features` adapter for exact user-supplied encoders.

```bash
python -m TCAMIL.Cluster.run_clustering \
  --input_path data/gansu/tiles \
  --output_path outputs/gansu_cluster \
  --encoder_root /path/to/original_encoder_package_parent \
  --feature_ext ae_crc --device cpu \
  --batch_size 128 --dim_reduce 256 --seed 42 \
  --store_features true --store_clusters false \
  --store_plots false --store_samples false
```

Use `--gpu_ids 0` for a visible CUDA device; GPU identifiers are logical indices. `--use_gpu_clustering true` requests the original optional cuML PCA path, with its original CPU fallback. Use `--store_clusters true`, `--store_plots true`, or `--store_samples true` for optional images, plots and representative-tile sampling. The output directory must be new; it contains `features/<slide>/features.csv` and `cluster_assignments.csv` (when `--store_features true`), plus `Summary.csv`. Set `--cluster_root outputs/gansu_cluster/features` for the training CLI. Prediction features must come from the same valid tile set. The legacy PCA and spectral kernels use seed 42. This optional workflow does not replace the main paper training sampling configuration.

The supplied `environment_legacy.yml` and `UPSTREAM_README.md` are archival references, not current installation instructions. The original upstream examples, sample outputs and illustration are not included. Actual AE_CRC/UNI2-h weights, their preprocessing and GPU/multi-GPU execution require validation in the original environment.

## Files

| File | Purpose |
| --- | --- |
| `Clustering.py` | Original local spectral clustering, PCA, output and visualization |
| `Config.py`, `Dataset.py` | Original configuration and input utilities |
| `Feature_extraction.py` | Original feature workflow, with lazy external encoder imports |
| `Cluster_framework.py` | Original slide-level orchestration |
| `Sampling.py` | Original distance-bin representative tile sampling |
| `Logging.py` | Original CSV logging |
| `Parallel_processing_handler.py` | Original serial and parallel workflow, with shared lock and logical GPU fixes |
| `Main.py`, `run_clustering.py` | Parameterized tile-based entry points |
