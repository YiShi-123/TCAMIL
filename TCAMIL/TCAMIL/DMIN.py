"""Training/evaluation wrapper for the original hierarchical MIL architecture."""
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler,SequentialSampler
from sklearn.metrics import roc_auc_score,accuracy_score,precision_score,recall_score,f1_score
from tqdm import tqdm
from TCAMIL.data import read_h5, match_coords
from TCAMIL.models.hmil import HierarchicalMILModel


class WSIDataset(Dataset):
    def __init__(self, records, feature_dir, mapping, dim, k, phase):
        self.records=list(records); self.infold_features=[]; self.infold_cluster_ids=[]; self.infold_labels=[]
        # Eager loading and one-time training shuffle retained from original DMIN.
        for case,slide,label in tqdm(self.records,desc=f'Load {phase} WSIs'):
            x,xy=read_h5(Path(feature_dir)/f'{slide}.h5',dim)
            cid=match_coords(mapping,xy,slide,k)
            x=torch.from_numpy(x); cid=torch.from_numpy(cid)
            if phase=='train':
                perm=torch.randperm(len(x)); x=x[perm]; cid=cid[perm]
            self.infold_features.append(x); self.infold_cluster_ids.append(cid); self.infold_labels.append(label)
        if not len(self.records): raise ValueError(f'Empty {phase} dataset')
    def __len__(self): return len(self.records)
    def __getitem__(self,idx):
        return self.infold_features[idx],torch.tensor(self.infold_labels[idx],dtype=torch.long),self.infold_cluster_ids[idx]


def make_model(config,device):
    return HierarchicalMILModel(**config).to(device)


def model_config(args):
    return dict(I=args.feature_dim,num_clusters=args.num_clusters,n_classes=2,dropout=True,cluster_emb_dim=args.cluster_emb_dim,use_cluster_emb=True,max_patches_per_cluster=(args.max_patches_per_cluster if args.sampling=='legacy_cap' and args.max_patches_per_cluster>0 else None),slide_dropout=args.slide_dropout,patch_fraction=(args.patch_fraction if args.sampling=='paper' else None))


def metrics(labels,probs,loss):
    y=np.asarray(labels,dtype=int); p=np.asarray(probs,dtype=float)
    pred=p.argmax(axis=1)
    auc=float(roc_auc_score(y,p[:,1])) if len(np.unique(y))==2 else None
    return dict(loss=float(loss),auc=auc,acc=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)))


def evaluate(model,dataset,device,smoothing=0.05,output=None):
    model.eval(); ys=[]; ps=[]; losses=[]
    with torch.no_grad():
        for x,y,c in tqdm(DataLoader(dataset,batch_size=1,sampler=SequentialSampler(dataset)),desc='Evaluate'):
            x,y,c=x.to(device),y.to(device),c.to(device)
            logits=model(x,c); loss=F.cross_entropy(logits,y,label_smoothing=smoothing)
            if not torch.isfinite(logits).all(): raise RuntimeError('Non-finite evaluation logits')
            losses.append(loss.item()); ys.append(y.item()); ps.append(F.softmax(logits,dim=1)[0].cpu().numpy())
    result=metrics(ys,ps,np.mean(losses))
    if output is not None:
        p=np.asarray(ps)
        pd.DataFrame({'case_id':[r[0] for r in dataset.records],'slide_id':[r[1] for r in dataset.records],'true_label':ys,'prob_wild_type':p[:,0],'prob_mutant':p[:,1],'predicted_label':p.argmax(1)}).to_csv(output,index=False)
    return result


def load_model(checkpoint,device):
    # Only load checkpoints from trusted sources; weights_only avoids arbitrary pickle code.
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if not isinstance(ck,dict) or 'model_config' not in ck or 'model_state_dict' not in ck:
        raise ValueError('Expected release checkpoint containing model_config; see docs/REPRODUCIBILITY.md for older checkpoints')
    model=make_model(ck['model_config'],device); model.load_state_dict(ck['model_state_dict'],strict=True); model.eval()
    return model,ck


class DMINMIL:
    """Validation-AUC selection, original Adam/warm-up/sampler/gradient clipping."""
    def __init__(self,args,train_set,val_set,test_set,alignment_sha):
        self.args=args; self.train_set=train_set; self.val_set=val_set; self.test_set=test_set
        self.config=model_config(args); self.model=make_model(self.config,args.device)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=args.lr,weight_decay=args.wd)
        self.loss=torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        n=len(train_set); counts=np.bincount(train_set.infold_labels,minlength=2)
        if (counts==0).any(): raise ValueError('Training split lacks one class')
        weights=torch.DoubleTensor([n/counts[y] for y in train_set.infold_labels])
        self.train_loader=DataLoader(train_set,batch_size=1,sampler=WeightedRandomSampler(weights,n,replacement=True))
        self.alignment_sha=alignment_sha
    def train(self):
        a=self.args; out=Path(a.fold_dir); best=-np.inf; step=0; history=[]; ckpt=out/'best_val_auc.pth'
        for epoch in range(1,a.n_epochs+1):
            self.model.train(); train_losses=[]
            for x,y,c in tqdm(self.train_loader,desc=f'Fold {a.k} epoch {epoch}'):
                step+=1; x,y,c=x.to(a.device),y.to(a.device),c.to(a.device)
                self.optimizer.zero_grad()
                for group in self.optimizer.param_groups: group['lr']=a.lr*min(step/100,1.)
                loss=self.loss(self.model(x,c),y)
                if not torch.isfinite(loss): raise RuntimeError(f'Non-finite training loss in fold {a.k}, epoch {epoch}')
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); self.optimizer.step(); train_losses.append(loss.item())
            val=evaluate(self.model,self.val_set,a.device,a.label_smoothing)
            history.append({'epoch':epoch,'train_loss':float(np.mean(train_losses)),**{f'val_{k}':v for k,v in val.items()}})
            logging.info('Fold %s epoch %s train_loss=%.6f val_auc=%s',a.k,epoch,history[-1]['train_loss'],val['auc'])
            if val['auc'] is not None and val['auc']>best:
                best=val['auc']; best_epoch=epoch; best_metrics=val
                torch.save(dict(epoch=epoch,best_val_auc=best,val_metrics=val,model_config=self.config,model_state_dict=self.model.state_dict(),optimizer_state_dict=self.optimizer.state_dict(),fold=a.k,alignment_sha256=self.alignment_sha,label_smoothing=a.label_smoothing),ckpt)
        pd.DataFrame(history).to_csv(out/'epoch_history.csv',index=False)
        if not ckpt.exists(): raise RuntimeError('No validation-selected checkpoint')
        selected,ck=load_model(ckpt,a.device)
        val=evaluate(selected,self.val_set,a.device,a.label_smoothing,out/'val_predictions.csv')
        test=evaluate(selected,self.test_set,a.device,a.label_smoothing,out/'test_predictions.csv')
        return {'fold':a.k,'best_epoch':best_epoch,'val':val,'test':test}
