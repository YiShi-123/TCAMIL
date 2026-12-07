"""Generate NEW stratified rotating patient splits (not the original published split files)."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from TCAMIL.utils.data import labels,validate_tenfold


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label_csv',required=True); p.add_argument('--output_dir',required=True)
    p.add_argument('--folds',type=int,default=10); p.add_argument('--seed',type=int,default=1)
    a=p.parse_args(argv); records=labels(a.label_csv)
    if a.folds<3: p.error('At least three folds required')
    ids=np.array([c for c,_,_ in records]); y=np.array([y for _,_,y in records]);
    if min(np.bincount(y,minlength=2))<a.folds: p.error('Too few cases per class for stratified folds')
    folds=[test for _,test in StratifiedKFold(n_splits=a.folds,shuffle=True,random_state=a.seed).split(ids,y)]
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    for k in range(a.folds):
        v=(k+1)%a.folds; train=np.concatenate([f for j,f in enumerate(folds) if j not in (k,v)])
        pd.DataFrame({'train':pd.Series(ids[train]),'val':pd.Series(ids[folds[v]]),'test':pd.Series(ids[folds[k]])}).to_csv(out/f'splits_{k}.csv',index=False)
    validate_tenfold(out,records,a.folds)

if __name__=='__main__': main()
