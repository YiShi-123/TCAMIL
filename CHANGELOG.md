## 0.1.2 — simpler public entry points

- Keep four root scripts with direct train, validation, internal test and external test logic.
- Remove the duplicated package scripts, two Cluster launch aliases and console-script aliases.
- Centralize data paths and experiment settings in `TCAMIL/config.py`. Default: all ten folds; optional CLI overrides remain.
- Preserve the numerical implementation, artifact checks, existing checkpoint formats and license notices.

## 0.1.1 — repository and entry-point reorganisation

- Rename the model class to `TCAMIL` and trainer to `TCAMILTrainer`; preserve state-dict names and numerical operations.
- Separate training with validation-AUC checkpoint selection, standalone validation, held-out internal testing and frozen external evaluation.
- Move alignment and feature tools to `Cluster/`, WSI bags to `datasets/`, experiment utilities to `utils/`, and post-hoc tools to `analysis/`.
- Keep a compatibility alias for trusted old `LSCModel` pickles. Preserve dependencies and third-party attribution.
- Training produces validation predictions only; run `test.py` separately. Frozen validation/test coordinate maps are still prepared using the training-only alignment.

## Cluster integration

- Restore the supplied public clustering framework under `TCAMIL/Cluster/`, keeping its numerical kernel and local-cluster count rule intact.
- Consolidate the feature-based entry point around that kernel. Retain historical image-folder workflow, optional plots, representative sampling and GPU orchestration.
- Update package imports, CLI paths, feature validation and shared logging; no changes to TCAMIL global alignment or hierarchical MIL.
- Retain upstream CC BY-NC 4.0 license and attribution.

# Changes in the public-release candidate

- Preserve TCAMIL's numerical model architecture and local/global clustering cores; expose paper-fraction versus legacy-cap training explicitly.
- Replace incomplete encoder-dependent scripts with a documented feature interface and optional trusted encoder adapter.
- Enforce patient-level split disjointness, exact slide-scoped coordinate coverage and training-only alignment.
- Add validation-selected checkpoint metadata, strict artifact checks, independent external evaluation and aggregate fold summaries.
- Add native patch attention export, exact OT correspondence and spatial visualization as separately labeled post-hoc tools.
- Add dependency specifications, citation metadata, upstream license and attribution, CPU tests and GitHub Actions test workflow.
- Remove stale bytecode, unused third-party drivers and personal absolute paths from the distributable source.
