# Reproducibility and release notes

## Source basis and scope

This package was revised from the supplied `TCAMIL-main.zip` and checked against the previously supplied `TCAMIL_original_full_code.zip`, including the original `models/hdmil.py` and historical attention-export implementation. The published paper's main configuration uses 14 global phenotypes and ten mutually exclusive 8:1:1 patient-level iterations. Earlier exploratory scripts used different phenotype counts and split protocols; these have not been silently substituted for the final published configuration.

## Preserved implementation

- Architecture: the original cluster embedding table (K+1 rows, including the reserved unknown ID), 8-dimensional default embedding, feature fusion, two gated attention modules, 512- and 256-dimensional projections, slide dropout and classifier. All original trainable parameter names/shapes and initialization are preserved. The validated public data pipeline requires every tile to map to a valid learned ID in `[0,K)`; the reserved row remains for weight compatibility.
- Local clustering: original standardization, PCA, `ceil(0.25*sqrt(N))`, MiniBatchKMeans anchors, nearest-anchor Gaussian affinity, randomized SVD, row normalization, final MiniBatchKMeans, and original small-slide branch. The optional GPU PCA backend is explicit and does not silently fall back.
- Global alignment: original prototype mean in morphology feature space, training-only scaling/PCA, square-root abundance replication and majority vote, landmark selection, affinity construction, column normalization, dense SVD retaining K+1 components, omission of the leading spectral component, normalized embedding and K-means. In particular, the original global kernel uses Euclidean distance (not squared distance) in its exponent; it was not silently changed to a textbook Gaussian kernel.
- Training: one slide per bag, one-time training bag shuffle, class-balanced `WeightedRandomSampler` with replacement, Adam, 100-step linear warmup, label-smoothed cross entropy, gradient clipping at 1.0, and validation-AUC checkpoint selection. All-tile evaluation is deterministic in the tested CPU setting, with no threshold tuning.

## Important differences and decisions

| Item | Supplied archive | Revised release |
|---|---|---|
| Per-phenotype stochastic sampling | Fixed maximum 300 | `--sampling legacy_cap` preserves the original rule; `--sampling paper` (default) retains max(1,floor(0.30*N)) per phenotype to match the stated paper protocol. The exact original run's sampler must be confirmed. |
| Global training seed | CLI default 0 | CLI default 1, as stated in the final paper. Use `--seed 0` if checking an older run. Local clustering retains its source default of 42. |
| Global clustering cache | Hard-coded `val_14/` and format-only reuse | Fresh fold-specific output, saved model/coordinate-map hashes, no implicit cache reuse or refitting for evaluation. |
| Dataset traversal | Filesystem-dependent order | Sorted slide discovery; label CSV order remains the MIL bag order. This can affect numerical cluster labels and stochastic results. |
| Missing features/coordinates | Some paths could be skipped, legacy maps accepted | Fail explicitly on missing slides/tiles, duplicate coordinates, unknown IDs, mismatched sets or leakage. |
| Optional flags | Histogram/ID-dropout switches could be silently ignored by model signature | Removed unsupported switches. The main embedding-only architecture is used. |
| Feature extraction | Missing encoder imports and local path assumptions | Standard pre-extracted feature interface and optional explicitly configured encoder adapter. |
| Attention | Original forward returned phenotype attention only | Optional native tile attention weights without modifying logits, and recovered historical display normalization. |
| Cross-fold OT | Not included in public archive | New post-hoc exact balanced OT implementation with explicitly defined training-patch-weighted centroids in a shared PCA space; not verified against exact historical figure data. |
| Plotting | Missing reproducible standalone public path | New coordinate-aware overlays and top-attention tile montage; plotting is not used for training. |
| External evaluation | No standalone frozen-source CLI | Independent evaluation of every source fold on the full external cohort. |

The original `--max_patches_per_cluster` cap and the new fractional sampler have different effects on training. Neither can be advertised as reproducing the published numerical results until compared with the authors' actual training logs and checkpoint configuration. Scikit-learn, BLAS, PyTorch, CPU/GPU backends, and sample order can also change cluster assignments and learned parameters. The published results (mean AUC 0.7917 internal and 0.6566 external) are reference values, not results of the synthetic tests.

## Historical checkpoint migration

The model parameter keys remain compatible with the historical embedding-only `HierarchicalMILModel` for identical `I`, `num_clusters`, `cluster_emb_dim`, `slide_dropout` and class count. Historical checkpoint formats may use a bare state dict, `best_epoch.pth`, or `model_state_dict`. However, older checkpoints generally do not bind the associated phenotype vocabulary, exact feature set, or split identity. Do **not** pair an old checkpoint with newly fitted clusters based solely on matching K. Use the original fold model and original coordinate map, verify source identities and dimensions, and create a separately audited migration manifest before using it. The new CLI deliberately rejects legacy checkpoints without the required release metadata. A strict state-dict load into the preserved model class is available for an independently verified conversion; no automatic conversion or fabricated provenance is included.

## Attention and interpretation

The recovered visualization normalization uses per-slide log1p, percentile clipping, min-max and gamma=0.15. It was read from a historical reconstruction script; it is not proof that a specific previously generated `matched.csv` used that pipeline. `--scope all` must be reported as representative-fold descriptive analysis, not OOF evidence. In cross-fold OT, row-normalized Top-1 matches can be many-to-one; the release does not treat them as a canonical one-to-one taxonomy. The published restricted-input experiment, exact historical phenotype-selection artifact, and seven baseline implementations are not included or claimed reproduced here. If adding the restricted-input experiment, specify whether it uses frozen inference or retraining and how empty bags and many-to-one phenotype correspondences are handled.

## Data, memory and dependencies

The release expects original AE_CRC and UNI2-h features or the exact original encoders/weights/preprocessing supplied by the authors. WSI tiling, trained clinical checkpoints, patient labels, and original study partitions are not supplied. The original eager bag-loading approach is retained; millions of 1536-dimensional tiles require substantial CPU RAM (4.9 million float32 vectors alone occupy roughly 30 GB). Allow additional memory for maps and intermediate arrays. GPU PCA is optional and has not been tested in this environment. Reuse matching package versions when loading scikit-learn pickle artifacts. Pickle files and model checkpoints are trusted local artifacts only; never accept untrusted pickle files or arbitrary encoder factories. Saved hashes detect accidental artifact mismatch, not malicious tampering.

## Validation performed

Python 3.13.5; PyTorch 2.10.0+cpu; NumPy 2.3.5; pandas 2.2.3; SciPy 1.17.0; scikit-learn 1.8.0; h5py 3.15.1; Pillow 12.3.0; matplotlib 3.10.8; tqdm 4.67.3.

The synthetic unit tests run through local clustering, new three-fold patient split generation, training, internal evaluation, independent external evaluation, attention export and exact OT. The tests verify slide-scoped coordinate matching, rejection of split leakage, repeated internal prediction equality, unchanged source vocabulary during external testing, attention mass conservation, and exact OT marginal constraints. In a separate release regression check, the original uploaded `hmil.py` and historical `hdmil.py` were loaded side-by-side with the revised class: state-dict keys, initial tensor values, legacy-cap train forward outputs (same seed) and full-tile eval outputs matched exactly on a synthetic input. Clinical 10-fold runs, GPU runs, original encoder extraction and published metrics were not rerun here.

## Author checklist before GitHub publication

- [ ] Confirm the actual paper training seed and 30% versus 300-cap sampling against original logs. If the paper/source differ, resolve this transparently; do not edit the method to force reference metrics.
- [ ] Confirm the original AE_CRC encoder code, preprocessing and weight access; provide an authorized link or exact versioned setup instructions for UNI2-h. Include the original tiling command and coordinate convention.
- [ ] Provide approved anonymized original splits (or a documented access process) and the original local-clustering backend/version. Do not upload identifiable labels, raw images or unauthorized clinical data.
- [ ] Rerun every fold and frozen external evaluation on the original features; archive exact configuration and report deviations from the paper.
- [ ] If releasing historical trained weights, pair each with the correct fold-specific alignment, preprocessing and split provenance. Confirm permissions first.
- [ ] Confirm the authors' repository-wide licensing decision and figure redistribution rights. Retain the upstream attribution and CC BY-NC license in `TCAMIL/Cluster/`; do not override them with a blanket permissive license. Confirm software authorship in CITATION.cff.
- [ ] Review `git status` and staged files for private paths, clinical data, credentials, checkpoints and generated outputs. Run the tests on the intended environment before tagging a release.

## Integrated Cluster workflow

The original public TCAMIL framework is included as `TCAMIL/Cluster/`. The validated feature-based route calls the original anchor-spectral kernel directly; the optional historical image-folder workflow requires the missing original external encoder wrappers and weights. The latter's dependency profile, including GPU PCA and parallel processing, should be verified on the original environment. See `TCAMIL/Cluster/README.md` for the exact scope and known limitations.

### Cluster integration verification

The six CPU tests in `tests/` passed in the release environment. The additional tests verify the shared local numerical kernel, the historical one-cluster fallback, the restored tile-based workflow using a temporary synthetic encoder, identical local assignments from both CPU routes on the same 64-tile feature CSV, and creation of the original plots, grouped images, samples and CSV summary. The test encoder is not a substitute for AE_CRC. The five original local numerical functions (`calc_num_clusters`, `_anchor_spectral_clustering`, `perform_pca`, `perform_kmeans`, and `perform_pca_visualization`) were checked for AST equality against the uploaded public archive; the previous release's ten core training, alignment, model, data, analysis and feature adapter source files were checked for byte equality. Actual-cohort reproducibility and CUDA/RAPIDS multi-GPU behavior remain unverified here. The original paper-versus-legacy training sampling discrepancy remains unchanged and is documented above.

## 0.1.1 reorganisation verification

See [REORGANIZATION.md](REORGANIZATION.md) for the new entry points and exact synthetic old/new regression checks. The numerical routines and dependency environment are unchanged.
