"""Public CLI for internal training, validation/test, and frozen external evaluation."""
import argparse
import json
import logging
import pickle
import random
import sys
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from TCAMIL.data import labels,splits,validate_tenfold,sha256,write_json
from TCAMIL.clustering_pipeline import run_fold_clustering,collect_prototypes,assign_vocabulary,build_coord_map
from TCAMIL.DMIN import WSIDataset,DMINMIL,load_model,evaluate


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--phase',choices=['train','val','test','external'],default='train')
    p.add_argument('--feature_dir',required=True); p.add_argument('--label_csv',required=True)
    p.add_argument('--split_dir'); p.add_argument('--cluster_root')
    p.add_argument('--output_dir',required=True,help='Experiment root; train creates a new fold directory')
    p.add_argument('--external_output',help='New output root for external evaluation (required for external)')
    p.add_argument('--k',type=int,default=0); p.add_argument('--fold',type=int,default=10); p.add_argument('--all_folds',action='store_true')
    p.add_argument('--device',default='auto'); p.add_argument('--seed',type=int,default=1)
    p.add_argument('--feature_dim',type=int,default=1536); p.add_argument('--morph_dim',type=int,default=512)
    p.add_argument('--num_clusters',type=int,default=14); p.add_argument('--global_pca_dim',type=int,default=32)
    p.add_argument('--p_landmarks',type=int,default=128); p.add_argument('--r_neighbors',type=int,default=5)
    p.add_argument('--lsc_mode',choices=['random','kmeans'],default='random')
    p.add_argument('--center_weight_mode',choices=['none','sqrt','log','linear','pow'],default='sqrt')
    p.add_argument('--center_weight_alpha',type=float,default=.5); p.add_argument('--center_weight_base_rep',type=int,default=1)
    p.add_argument('--center_weight_max_rep',type=int,default=10); p.add_argument('--center_weight_max_total',type=int,default=200000)
    p.add_argument('--cluster_emb_dim',type=int,default=8); p.add_argument('--n_epochs',type=int,default=50)
    p.add_argument('--lr',type=float,default=5e-4); p.add_argument('--wd',type=float,default=1e-4)
    p.add_argument('--label_smoothing',type=float,default=.05); p.add_argument('--slide_dropout',type=float,default=.3)
    p.add_argument('--sampling',choices=['paper','legacy_cap'],default='paper',help='30%% per phenotype as reported, or legacy fixed cap')
    p.add_argument('--patch_fraction',type=float,default=.3); p.add_argument('--max_patches_per_cluster',type=int,default=300)
    a=p.parse_args(argv)
    if a.fold<3 or not 0<=a.k<a.fold: p.error('Invalid fold count or fold index')
    if a.phase!='external' and not a.split_dir: p.error('--split_dir is required for internal phases')
    if a.phase in ('train','external') and not a.cluster_root: p.error('--cluster_root is required for train/external')
    if a.phase=='external' and not a.external_output: p.error('--external_output is required')
    if min(a.feature_dim,a.morph_dim,a.num_clusters,a.global_pca_dim,a.p_landmarks,a.r_neighbors,a.cluster_emb_dim,a.n_epochs,a.center_weight_base_rep,a.center_weight_max_rep,a.center_weight_max_total)<1 or a.num_clusters<2 or not 0<a.patch_fraction<=1 or not 0<=a.slide_dropout<1 or not 0<=a.label_smoothing<=1 or a.lr<=0 or a.wd<0: p.error('Invalid numerical configuration')
    return a


def seed_torch(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True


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


def run(a,records):
    fold_dir=Path(a.output_dir)/f'fold-{a.k}'; a.fold_dir=fold_dir
    seed_torch(a.seed)
    if a.phase=='train':
        split_path=Path(a.split_dir)/f'splits_{a.k}.csv'; split=splits(split_path,records)
        fold_dir.mkdir(parents=True,exist_ok=False)
        config={k:str(v) if isinstance(v,(Path,torch.device)) else v for k,v in vars(a).items()}
        config.update(label_sha256=sha256(a.label_csv),split_sha256=sha256(split_path))
        # File fingerprints prevent accidental reuse of an altered feature directory.
        config['prediction_features_sha256']={slide:sha256(Path(a.feature_dir)/f'{slide}.h5') for _,slide,_ in records}
        write_json(fold_dir/'run_config.json',config)
        paths=run_fold_clustering(a,records,split)
        ds={name:WSIDataset(subset(records,split[name]),a.feature_dir,load_pickle(paths[name]),a.feature_dim,a.num_clusters,name) for name in ('train','val','test')}
        result=DMINMIL(a,ds['train'],ds['val'],ds['test'],sha256(fold_dir/'alignment/global_cluster_model_train_only.pkl')).train()
        write_json(fold_dir/'metrics.json',result); return result
    model,ck=load_model(fold_dir/'best_val_auc.pth',a.device)
    if ck['fold']!=a.k: raise ValueError('Checkpoint fold mismatch')
    root=verify_alignment(fold_dir,ck); dim=ck['model_config']['I']; k=ck['model_config']['num_clusters']
    if a.phase=='external':
        state=load_pickle(root/'global_cluster_model_train_only.pkl')
        # Label/case identifiers may legitimately be reused by different hospitals; dataset identity is the user's responsibility.
        out=Path(a.external_output)/f'fold-{a.k}'; out.mkdir(parents=True,exist_ok=False)
        x,meta,tiles=collect_prototypes(a.cluster_root,[s for _,s,_ in records],state['morph_dim'])
        path=build_coord_map(meta,assign_vocabulary(state,x),tiles,out,'external')
        use=records
        write_json(out/'provenance.json',{'source_fold':a.k,'checkpoint_sha256':sha256(fold_dir/'best_val_auc.pth'),'alignment_sha256':ck['alignment_sha256'],'external_label_sha256':sha256(a.label_csv),'external_map_sha256':sha256(path)})
    else:
        config=json.loads((fold_dir/'run_config.json').read_text()); sp=Path(a.split_dir)/f'splits_{a.k}.csv'
        if config['label_sha256']!=sha256(a.label_csv) or config['split_sha256']!=sha256(sp): raise ValueError('Internal label or split file differs from training run')
        split=splits(sp,records); use=subset(records,split[a.phase]); path=root/f'coord_to_global_cluster_{a.phase}.pkl'; out=fold_dir
        for _,slide,_ in use:
            if sha256(Path(a.feature_dir)/f'{slide}.h5')!=config['prediction_features_sha256'][slide]: raise ValueError(f'Prediction feature changed: {slide}')
    ds=WSIDataset(use,a.feature_dir,load_pickle(path),dim,k,a.phase)
    result=evaluate(model,ds,a.device,ck['label_smoothing'],out/f'{a.phase}_predictions.csv')
    result={'fold':a.k,a.phase:result}; write_json(out/f'{a.phase}_metrics.json',result); return result


def main(argv=None):
    a=parse_args(argv); logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    a.device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    records=labels(a.label_csv)
    if len({y for _,_,y in records})!=2: raise ValueError('Evaluation cohort must contain both classes')
    if a.phase!='external' and a.all_folds: validate_tenfold(a.split_dir,records,a.fold)
    results=[]
    for k in (range(a.fold) if a.all_folds else [a.k]):
        a.k=k; results.append(run(a,records))
    if a.all_folds:
        root=Path(a.external_output if a.phase=='external' else a.output_dir); rows=[]
        for r in results:
            rows.append({'fold':r['fold'],**{f'{phase}_{m}':v for phase in ('val','test','external') if phase in r for m,v in r[phase].items()}})
        df=pd.DataFrame(rows); df.to_csv(root/f'{a.phase}_fold_metrics.csv',index=False)
        summary=df.drop(columns='fold').agg(['mean','std','count']); summary.to_csv(root/f'{a.phase}_summary.csv')
        print(summary.to_string())
    else: print(json.dumps(results[0],indent=2))

if __name__=='__main__': main()
