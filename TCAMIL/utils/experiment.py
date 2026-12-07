"""Shared configuration, data checks and reporting. Execution lives in root scripts."""
import argparse
import json
import logging
import pickle
from pathlib import Path

import pandas as pd
import torch

from TCAMIL import config
from TCAMIL.utils.data import labels, splits, validate_tenfold, sha256, write_json
from TCAMIL.datasets.wsi_dataset import WSIDataset
from TCAMIL.utils.trainer import load_model
from TCAMIL.utils.seed import seed_torch


def parse_args(phase, argv=None):
    descriptions = {
        'train': 'Train TCAMIL and select checkpoints by validation AUC only.',
        'val': 'Evaluate saved checkpoints on validation patients.',
        'test': 'Evaluate saved checkpoints on held-out internal test patients.',
        'external': 'Evaluate frozen source-fold models on an independent external cohort.',
    }
    p=argparse.ArgumentParser(description=descriptions[phase],formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--feature_dir',help='Prediction feature H5 directory')
    p.add_argument('--label_csv')
    p.add_argument('--output_dir',help='Source experiment root containing fold-* directories')
    p.add_argument('--fold',type=int)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--k',type=int,help='Run only this fold')
    selection.add_argument('--all_folds',action='store_true',help='Run all folds')
    p.add_argument('--device'); p.add_argument('--seed',type=int)
    if phase != 'external': p.add_argument('--split_dir')
    if phase in ('train','external'): p.add_argument('--cluster_root')
    if phase == 'external': p.add_argument('--external_output',help='New output root for external evaluation')
    if phase == 'train':
        p.add_argument('--feature_dim',type=int); p.add_argument('--morph_dim',type=int)
        p.add_argument('--num_clusters',type=int); p.add_argument('--global_pca_dim',type=int)
        p.add_argument('--p_landmarks',type=int); p.add_argument('--r_neighbors',type=int)
        p.add_argument('--lsc_mode',choices=['random','kmeans'])
        p.add_argument('--center_weight_mode',choices=['none','sqrt','log','linear','pow'])
        p.add_argument('--center_weight_alpha',type=float); p.add_argument('--center_weight_base_rep',type=int)
        p.add_argument('--center_weight_max_rep',type=int); p.add_argument('--center_weight_max_total',type=int)
        p.add_argument('--cluster_emb_dim',type=int); p.add_argument('--n_epochs',type=int)
        p.add_argument('--lr',type=float); p.add_argument('--wd',type=float)
        p.add_argument('--label_smoothing',type=float); p.add_argument('--slide_dropout',type=float)
        p.add_argument('--sampling',choices=['paper','legacy_cap'],help='30%% per phenotype as reported, or legacy fixed cap')
        p.add_argument('--patch_fraction',type=float); p.add_argument('--max_patches_per_cluster',type=int)
    settings = dict(config.EXPERIMENT)
    settings.update(config.EXTERNAL if phase == 'external' else config.SOURCE)
    if phase == 'train':
        settings.update(config.TRAINING)
    p.set_defaults(**{key: value for key, value in settings.items()
                      if key not in ('k', 'all_folds') and
                      (key != 'cluster_root' or phase in ('train', 'external'))})
    p.set_defaults(k=None, all_folds=None)
    a = p.parse_args(argv)
    if a.k is not None:
        a.all_folds = False
    elif a.all_folds is None:
        a.all_folds = settings['all_folds']
    if a.k is None:
        a.k = settings['k']
    a.phase = phase
    if phase == 'train' and (a.sampling not in ('paper','legacy_cap') or
            a.lsc_mode not in ('random','kmeans') or
            a.center_weight_mode not in ('none','sqrt','log','linear','pow')):
        p.error('Invalid training configuration')
    if a.fold<3 or not 0<=a.k<a.fold: p.error('Invalid fold count or fold index')
    if phase=='train' and (min(a.feature_dim,a.morph_dim,a.num_clusters,a.global_pca_dim,a.p_landmarks,a.r_neighbors,a.cluster_emb_dim,a.n_epochs,a.center_weight_base_rep,a.center_weight_max_rep,a.center_weight_max_total)<1 or a.num_clusters<2 or not 0<a.patch_fraction<=1 or not 0<=a.slide_dropout<1 or not 0<=a.label_smoothing<=1 or a.lr<=0 or a.wd<0): p.error('Invalid numerical configuration')
    return a

def load_pickle(path):
    # Alignment pickle contains fitted sklearn estimators: never load untrusted artifacts.
    with open(path,'rb') as f: return pickle.load(f)


def subset(records,ids):
    ids=set(ids); return [r for r in records if r[0] in ids]


def verify_alignment(fold_dir,ck):
    root=fold_dir/'alignment'; manifest=json.loads((root/'manifest.json').read_text())
    if manifest['fit_scope']!='train_only' or manifest['fold']!=ck['fold'] or manifest['num_clusters']!=ck['model_config']['num_clusters']: raise ValueError('Checkpoint/alignment fold or K mismatch')
    for name,digest in manifest['files'].items():
        if sha256(root/name)!=digest: raise ValueError(f'Alignment file changed: {name}')
    if sha256(root/'global_cluster_model_train_only.pkl')!=ck['alignment_sha256']: raise ValueError('Checkpoint and vocabulary do not match')
    return root



def prepare_experiment(phase, argv=None):
    args = parse_args(phase, argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    args.device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                               else 'cpu' if args.device == 'auto' else args.device)
    records = labels(args.label_csv)
    if len({y for _, _, y in records}) != 2:
        raise ValueError('Evaluation cohort must contain both classes')
    if phase != 'external' and args.all_folds:
        validate_tenfold(args.split_dir, records, args.fold)
    folds = range(args.fold) if args.all_folds else [args.k]
    return args, records, folds


def start_fold(args, k):
    args.k = k
    args.fold_dir = Path(args.output_dir) / f'fold-{k}'
    seed_torch(args.seed)
    return args.fold_dir


def load_fold_model(args, fold_dir):
    model, ck = load_model(fold_dir / 'best_val_auc.pth', args.device)
    if ck['fold'] != args.k:
        raise ValueError('Checkpoint fold mismatch')
    return model, ck, verify_alignment(fold_dir, ck)


def internal_dataset(args, records, fold_dir, alignment, ck, phase):
    """Load the exact split using its frozen phenotype assignments."""
    cfg = json.loads((fold_dir / 'run_config.json').read_text())
    split_path = Path(args.split_dir) / f'splits_{args.k}.csv'
    if cfg['label_sha256'] != sha256(args.label_csv) or cfg['split_sha256'] != sha256(split_path):
        raise ValueError('Internal label or split file differs from training run')
    records = subset(records, splits(split_path, records)[phase])
    for _, slide, _ in records:
        if sha256(Path(args.feature_dir) / f'{slide}.h5') != cfg['prediction_features_sha256'][slide]:
            raise ValueError(f'Prediction feature changed: {slide}')
    mapping = load_pickle(alignment / f'coord_to_global_cluster_{phase}.pkl')
    mc = ck['model_config']
    return WSIDataset(records, args.feature_dir, mapping, mc['I'], mc['num_clusters'], phase)


def save_evaluation(out, fold, phase, metrics):
    result = {'fold': fold, phase: metrics}
    write_json(out / f'{phase}_metrics.json', result)
    return result


def summarize(args, results):
    if not args.all_folds:
        print(json.dumps(results[0], indent=2))
        return
    root = Path(args.external_output if args.phase == 'external' else args.output_dir)
    rows = []
    for r in results:
        rows.append({'fold': r['fold'], **{
            f'{phase}_{m}': v for phase in ('val', 'test', 'external')
            if phase in r for m, v in r[phase].items()}})
    df = pd.DataFrame(rows)
    df.to_csv(root / f'{args.phase}_fold_metrics.csv', index=False)
    summary = df.drop(columns='fold').agg(['mean', 'std', 'count'])
    summary.to_csv(root / f'{args.phase}_summary.csv')
    print(summary.to_string())
