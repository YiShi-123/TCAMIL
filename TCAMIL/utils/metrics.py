"""Binary classification metrics and full-bag evaluation."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, SequentialSampler
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm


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


