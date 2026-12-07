"""Patient/WSI bags with strict coordinate-to-phenotype matching."""
from pathlib import Path
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from TCAMIL.utils.data import read_h5, match_coords


class WSIDataset(Dataset):
    def __init__(self, records, feature_dir, mapping, dim, k, phase):
        self.records=list(records); self.infold_features=[]; self.infold_cluster_ids=[]; self.infold_labels=[]
        # Eager loading and one-time training shuffle retained from original training implementation.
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


