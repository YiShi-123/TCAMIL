"""Post-hoc exact OT between independently learned fold phenotype vocabularies.

Reference implementation of the paper's correspondence idea. Original-space centroids
are weighted by training patch abundance, then represented in one shared PCA space.
This centroid construction is explicit; exact historical analysis files were not supplied.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from TCAMIL.utils.data import write_json,sha256


def exact_ot(p,q,cost):
    n,m=cost.shape; a=np.zeros((n+m,n*m))
    for i in range(n): a[i,i*m:(i+1)*m]=1
    for j in range(m): a[n+j,j::m]=1
    res=linprog(cost.ravel(),A_eq=a,b_eq=np.r_[p,q],bounds=(0,None),method='highs')
    if not res.success: raise RuntimeError(res.message)
    t=res.x.reshape(n,m)
    if not np.allclose(t.sum(1),p,atol=1e-7) or not np.allclose(t.sum(0),q,atol=1e-7): raise RuntimeError('OT marginal constraint violated')
    return t


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run_dir',required=True); p.add_argument('--output_dir',required=True); p.add_argument('--folds',type=int,default=10); p.add_argument('--num_clusters',type=int,default=14); p.add_argument('--pca_dim',type=int,default=32); p.add_argument('--seed',type=int,default=1); a=p.parse_args(argv)
    if min(a.folds,a.num_clusters,a.pca_dim)<2: p.error('Invalid dimensions')
    centers=[]; masses=[]; k=a.num_clusters
    for f in range(a.folds):
        root=Path(a.run_dir)/f'fold-{f}'/'alignment'
        manifest=json.loads((root/'manifest.json').read_text())
        if manifest['fold']!=f or manifest['num_clusters']!=k or manifest['fit_scope']!='train_only': raise ValueError('Invalid fold manifest')
        for name in ('train_local_prototypes.npy','train_local_prototypes.csv'):
            if sha256(root/name)!=manifest['files'][name]: raise ValueError(f'Prototype file changed: {name}')
        x=np.load(root/'train_local_prototypes.npy',allow_pickle=False); meta=pd.read_csv(root/'train_local_prototypes.csv')
        if len(x)!=len(meta): raise ValueError(f'Fold {f}: prototype rows do not match metadata')
        c=meta.global_cluster.to_numpy(int); w=meta['size'].to_numpy(float)
        if (c<0).any() or (c>=k).any() or (w<=0).any(): raise ValueError('Invalid phenotype metadata')
        mass=np.bincount(c,weights=w,minlength=k)
        if (mass==0).any(): raise ValueError(f'Fold {f}: empty phenotype; cannot define centroid')
        centers.append(np.stack([np.average(x[c==j],axis=0,weights=w[c==j]) for j in range(k)])); masses.append(mass/mass.sum())
    all_c=np.concatenate(centers); ncomp=min(a.pca_dim,*all_c.shape); z=PCA(n_components=ncomp,random_state=a.seed).fit_transform(all_c).reshape(a.folds,k,ncomp)
    if (np.linalg.norm(z,axis=-1)<=1e-12).any(): raise ValueError('Zero centroid in common PCA space')
    d=np.zeros((a.folds,a.folds)); plans={}
    for i in range(a.folds):
        for j in range(i+1,a.folds):
            cost=cdist(z[i],z[j],metric='cosine'); t=exact_ot(masses[i],masses[j],cost); plans[i,j]=t; plans[j,i]=t.T; d[i,j]=d[j,i]=(cost*t).sum()
    ref=int(np.argmin(d.sum(1)/(a.folds-1))); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(d,index=range(a.folds),columns=range(a.folds)).to_csv(out/'pairwise_ot_cost.csv'); rows=[]
    for f in range(a.folds):
        t=np.diag(masses[ref]) if f==ref else plans[ref,f]; weights=t/masses[ref][:,None]
        np.save(out/f'transport_{ref}_to_{f}.npy',t,allow_pickle=False)
        for j in range(k): rows.append({'reference_fold':ref,'reference_cluster':j,'target_fold':f,'target_cluster':int(weights[j].argmax()),'transport_fraction':float(weights[j].max())})
    pd.DataFrame(rows).to_csv(out/'top1_correspondences.csv',index=False); write_json(out/'config.json',{**vars(a),'reference_fold':ref,'centroid_definition':'training-patch-weighted mean of original-space local prototypes; shared PCA fitted on fold centroids','warning':'post-hoc descriptive comparison only; top-1 is many-to-one, not a canonical bijection'})

if __name__=='__main__': main()
