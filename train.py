"""Train TCAMIL; save the checkpoint with highest validation AUC.
Edit TCAMIL/config.py and run python train.py.
"""
from pathlib import Path
import torch

from TCAMIL.Cluster.global_alignment import run_fold_clustering
from TCAMIL.datasets.wsi_dataset import WSIDataset
from TCAMIL.utils.data import splits, sha256, write_json
from TCAMIL.utils.experiment import prepare_experiment, start_fold, load_pickle, subset, summarize
from TCAMIL.utils.trainer import TCAMILTrainer


def train_fold(args, records, k):
    fold_dir = start_fold(args, k)
    split_path = Path(args.split_dir) / f'splits_{k}.csv'
    split = splits(split_path, records)
    fold_dir.mkdir(parents=True, exist_ok=False)

    # Record input identity to guard against evaluation with mismatched files.
    cfg = {key: str(value) if isinstance(value, (Path, torch.device)) else value
           for key, value in vars(args).items()}
    cfg.update(label_sha256=sha256(args.label_csv), split_sha256=sha256(split_path))
    cfg['prediction_features_sha256'] = {
        slide: sha256(Path(args.feature_dir) / f'{slide}.h5') for _, slide, _ in records
    }
    write_json(fold_dir / 'run_config.json', cfg)

    # Fit the global vocabulary on training prototypes only.
    paths = run_fold_clustering(args, records, split)
    train_set = WSIDataset(subset(records, split['train']), args.feature_dir,
                           load_pickle(paths['train']), args.feature_dim,
                           args.num_clusters, 'train')
    val_set = WSIDataset(subset(records, split['val']), args.feature_dir,
                         load_pickle(paths['val']), args.feature_dim,
                         args.num_clusters, 'val')

    # Validation selects the checkpoint; held-out prediction is a separate task.
    alignment_hash = sha256(fold_dir / 'alignment/global_cluster_model_train_only.pkl')
    trainer = TCAMILTrainer(args, train_set, val_set, alignment_hash)
    result = trainer.train()
    write_json(fold_dir / 'metrics.json', result)
    return result


def main(argv=None):
    args, records, folds = prepare_experiment('train', argv)
    results = [train_fold(args, records, k) for k in folds]
    summarize(args, results)


if __name__ == '__main__':
    main()
