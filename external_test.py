"""Evaluate each frozen source model and vocabulary on an independent cohort."""
from pathlib import Path

from TCAMIL.Cluster.global_alignment import collect_prototypes, assign_vocabulary, build_coord_map
from TCAMIL.datasets.wsi_dataset import WSIDataset
from TCAMIL.utils.data import sha256, write_json
from TCAMIL.utils.experiment import (
    prepare_experiment, start_fold, load_fold_model, load_pickle,
    save_evaluation, summarize,
)
from TCAMIL.utils.metrics import evaluate


def evaluate_external_fold(args, records, k):
    fold_dir = start_fold(args, k)
    model, ck, alignment = load_fold_model(args, fold_dir)
    # Transform external prototypes using the frozen source vocabulary.
    state = load_pickle(alignment / 'global_cluster_model_train_only.pkl')
    out = Path(args.external_output) / f'fold-{k}'
    out.mkdir(parents=True, exist_ok=False)
    x, meta, tiles = collect_prototypes(args.cluster_root, [s for _, s, _ in records],
                                        state['morph_dim'])
    path = build_coord_map(meta, assign_vocabulary(state, x), tiles, out, 'external')
    write_json(out / 'provenance.json', {
        'source_fold': k,
        'checkpoint_sha256': sha256(fold_dir / 'best_val_auc.pth'),
        'alignment_sha256': ck['alignment_sha256'],
        'external_label_sha256': sha256(args.label_csv),
        'external_map_sha256': sha256(path),
    })
    mc = ck['model_config']
    dataset = WSIDataset(records, args.feature_dir, load_pickle(path),
                         mc['I'], mc['num_clusters'], 'external')
    metrics = evaluate(model, dataset, args.device, ck['label_smoothing'],
                       out / 'external_predictions.csv')
    return save_evaluation(out, k, 'external', metrics)


def main(argv=None):
    args, records, folds = prepare_experiment('external', argv)
    results = [evaluate_external_fold(args, records, k) for k in folds]
    summarize(args, results)


if __name__ == '__main__':
    main()
