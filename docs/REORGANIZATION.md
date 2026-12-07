# Repository reorganisation (0.1.1)

The starting point is the previous Cluster-integrated TCAMIL release candidate. This revision changes package organisation, names, and command boundaries. It does not change the numerical model, clustering algorithms, sampling rules, optimizer, loss, learning-rate schedule, or evaluation calculations.

| Earlier location | Current location |
| --- | --- |
| `TCAMIL/baseline.py` | Root `train.py`, `validate.py`, `test.py`, `external_test.py`, with shared orchestration in `TCAMIL/utils/experiment.py` |
| `TCAMIL/DMIN.py` | `TCAMIL/utils/trainer.py`, `TCAMIL/utils/metrics.py`, `TCAMIL/datasets/wsi_dataset.py` |
| `TCAMIL/models/hmil.py` / `HierarchicalMILModel` | `TCAMIL/models/tcamil.py` / `TCAMIL` |
| `TCAMIL/clustering_pipeline.py` | `TCAMIL/Cluster/global_alignment.py` |
| `TCAMIL/local_clustering.py` | `TCAMIL/Cluster/local_clustering.py` |
| `TCAMIL/extract_features.py` | `TCAMIL/Cluster/extract_features.py` |
| `TCAMIL/data.py` | `TCAMIL/utils/data.py` |
| `TCAMIL/make_splits.py` | `TCAMIL/utils/splits.py` |
| `TCAMIL/attention.py` | `TCAMIL/analysis/attention_analysis.py` |
| `TCAMIL/crossfold_ot.py` | `TCAMIL/analysis/crossfold_ot.py` |
| `TCAMIL/visualize.py` | `TCAMIL/analysis/visualize.py` |

## Execution boundary

`train.py` fits each global vocabulary using training prototypes, applies it without refitting to validation and test prototypes, and saves the three coordinate maps. Input feature file hashes are retained for provenance. Only training and validation WSI bags are loaded into the model training pipeline. Checkpoints are chosen using validation AUC. Training writes validation predictions and never calculates held-out test predictions. Run `test.py` separately for held-out evaluation, and `external_test.py` for independent external evaluation using each frozen source model and vocabulary. `validate.py` optionally repeats saved-checkpoint validation. All use the same numerical evaluation function. The earlier combined `--phase` CLI has been replaced by the four explicit commands; see the README.

The previous `TCAMIL.clustering_pipeline.LSCModel` pickle import path remains as a small compatibility alias. No algorithm is duplicated. Earlier metadata-bearing release checkpoints and their matching trusted alignment artifacts can be loaded without refitting. Legacy clinical checkpoints lacking provenance remain subject to the migration restrictions in REPRODUCIBILITY.md.

## Verification performed

- Six synthetic CPU tests passed after reorganisation, including a check that training does not create internal test predictions or metrics.
- Compared the exact previous integrated archive with this revision on identical synthetic data: 12 source patients, 4 external patients, three stratified folds, two epochs per fold, seed 1, CPU. Repeated for the 30% sampler and the fixed-cap sampler (cap 3 in this small regression fixture to exercise subsampling). The previous and reorganised runs matched exactly in checkpoint selection, all state-dict tensor values and keys, epoch history, train/validation/test coordinate maps, and validation, internal test and external prediction CSVs. The fixed-cap comparison used an isolated renamed import namespace for the earlier package, with import paths as the only changes.
- Verified that an alignment pickle produced by the previous package can be loaded by the new external test entry point, reproducing the previous external predictions without changing the source vocabulary file.

These tests verify the reorganisation on synthetic CPU inputs. They are not a rerun of the original clinical experiments, a GPU validation, or proof of the published metrics. The original encoders and weights, original split lists, the paper-versus-historical sampling setting, figure permissions and licensing decision remain author-side release prerequisites. No private cohort data is included.
