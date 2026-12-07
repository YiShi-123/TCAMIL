"""Export native hierarchical attention for one trained fold; no cross-fold ID pooling."""
import argparse
import csv
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from TCAMIL.utils.data import labels,splits,read_h5,match_coords,sha256,write_json
from TCAMIL.utils.trainer import load_model
from TCAMIL.utils.experiment import verify_alignment


def normalize_attention(w,gamma=.15,p_low=2.,p_high=98.):
    """Historical visualization rule, not a calibrated probability."""
    w=np.asarray(w,dtype=np.float32)
    if not w.size: return w
    x=np.log1p(w*w.size); lo,hi=np.percentile(x,[p_low,p_high])
    if hi<=lo+1e-12: return np.zeros_like(x,dtype=np.float32)
    x=(np.clip(x,lo,hi)-lo)/(hi-lo+1e-12)
    if gamma>0: x=np.power(x,gamma)
    return np.clip(x,0,1).astype(np.float32)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',required=True); p.add_argument('--k',type=int,required=True)
    p.add_argument('--label_csv',required=True); p.add_argument('--split_dir',required=True); p.add_argument('--feature_dir',required=True)
    p.add_argument('--scope',choices=['train','val','test','all'],default='test'); p.add_argument('--output_dir',required=True)
    p.add_argument('--threshold',type=float,default=.833); p.add_argument('--gamma',type=float,default=.15); p.add_argument('--p_low',type=float,default=2.); p.add_argument('--p_high',type=float,default=98.); p.add_argument('--device',default='auto')
    a=p.parse_args(argv)
    if not 0<=a.threshold<=1 or not 0<=a.p_low<a.p_high<=100 or a.gamma<0: p.error('Invalid attention normalization parameters')
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    fold=Path(a.run_dir)/f'fold-{a.k}'; model,ck=load_model(fold/'best_val_auc.pth',device); root=verify_alignment(fold,ck)
    if ck['fold']!=a.k: raise ValueError('Checkpoint fold mismatch')
    config=json.loads((fold/'run_config.json').read_text()); sp=Path(a.split_dir)/f'splits_{a.k}.csv'
    if config['label_sha256']!=sha256(a.label_csv) or config['split_sha256']!=sha256(sp): raise ValueError('Internal cohort or split differs from training')
    records=labels(a.label_csv); split=splits(sp,records); k=ck['model_config']['num_clusters']; dim=ck['model_config']['I']
    scopes=('train','val','test') if a.scope=='all' else (a.scope,); maps={}; scope_by_case={}
    for s in scopes:
        with open(root/f'coord_to_global_cluster_{s}.pkl','rb') as f: maps[s]=pickle.load(f)
        scope_by_case.update({c:s for c in split[s]})
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    counts=np.zeros(k,dtype=np.int64); high=np.zeros(k,dtype=np.int64); slides=[]
    with open(out/'patch_attention.csv','w',newline='',encoding='utf8') as f,torch.inference_mode():
        w=csv.writer(f); w.writerow(['fold','scope','case_id','slide_id','x','y','global_cluster','raw_attention','normalized_attention','true_label','prob_mutant'])
        for case,slide,y in tqdm([r for r in records if r[0] in scope_by_case],desc='Attention'):
            if sha256(Path(a.feature_dir)/f'{slide}.h5')!=config['prediction_features_sha256'][slide]: raise ValueError(f'Prediction feature changed: {slide}')
            s=scope_by_case[case]; x,xy=read_h5(Path(a.feature_dir)/f'{slide}.h5',dim); c=match_coords(maps[s],xy,slide,k)
            logits,info=model(torch.from_numpy(x)[None].to(device),torch.from_numpy(c)[None].to(device),return_attn=True)
            raw=info[0]['patch_weights'].numpy(); norm=normalize_attention(raw,a.gamma,a.p_low,a.p_high); prob=torch.softmax(logits,dim=1)[0,1].item(); mask=norm>=a.threshold
            if not np.isclose(raw.sum(),1.,atol=1e-5): raise RuntimeError('Attention mass must sum to one per slide')
            counts+=np.bincount(c,minlength=k); high+=np.bincount(c[mask],minlength=k)
            w.writerows((a.k,s,case,slide,int(p[0]),int(p[1]),int(g),float(r),float(n),y,prob) for p,g,r,n in zip(xy,c,raw,norm))
            slides.append({'slide_id':slide,'scope':s,'n_tiles':len(c),'n_high':int(mask.sum()),'true_label':y,'prob_mutant':prob})
    rate=np.divide(high,counts,out=np.zeros(k,float),where=counts>0); overall=high.sum()/counts.sum()
    summary=pd.DataFrame({'global_cluster':range(k),'n_tiles':counts,'n_high_attention':high,'share_of_high_attention':high/high.sum() if high.sum() else np.nan,'within_phenotype_high_rate':rate,'enrichment':rate/overall if overall else np.nan})
    summary.sort_values('n_high_attention',ascending=False).to_csv(out/'phenotype_attention.csv',index=False); pd.DataFrame(slides).to_csv(out/'slide_summary.csv',index=False)
    write_json(out/'config.json',{**vars(a),'checkpoint_sha256':sha256(fold/'best_val_auc.pth'),'note':'all scope is descriptive, not out-of-fold; never pool raw cluster IDs across folds'})

if __name__=='__main__': main()
