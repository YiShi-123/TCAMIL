"""Optional adapter for already tiled WSIs and trusted, user-supplied TorchScript encoders.

This is an interface, not a reconstruction of the missing AE_CRC/UNI2-h encoders.
The caller must export the exact frozen encoders and specify their original preprocessing.
"""
import argparse
from pathlib import Path
import csv
import importlib
import numpy as np
import h5py
import torch
from PIL import Image
from tqdm import tqdm
from TCAMIL.utils.data import canonical_id,parse_xy,sha256,write_json


class TileDataset(torch.utils.data.Dataset):
    def __init__(self,paths,size,mean,std,interpolation):
        self.paths=paths; self.size=size
        self.mean=np.asarray(mean,dtype=np.float32)[:,None,None]; self.std=np.asarray(std,dtype=np.float32)[:,None,None]
        self.resample={'bilinear':Image.Resampling.BILINEAR,'bicubic':Image.Resampling.BICUBIC,'nearest':Image.Resampling.NEAREST}[interpolation]
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im:
            im=im.convert('RGB')
            if im.size!=(self.size,self.size): im=im.resize((self.size,self.size),self.resample)
            x=np.asarray(im,dtype=np.float32).transpose(2,0,1)/255.
        return torch.from_numpy((x-self.mean)/self.std)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--patch_root',required=True); p.add_argument('--output_root',required=True)
    p.add_argument('--encoder',required=True,help='Trusted TorchScript encoder or checkpoint for an explicit factory')
    p.add_argument('--encoder_factory',help='Optional trusted module:function; receives the checkpoint path and returns nn.Module')
    p.add_argument('--kind',required=True,choices=['morphology','prediction'])
    p.add_argument('--feature_dim',type=int,required=True); p.add_argument('--image_size',type=int,required=True)
    p.add_argument('--mean',type=float,nargs=3,required=True); p.add_argument('--std',type=float,nargs=3,required=True)
    p.add_argument('--interpolation',required=True,choices=['bilinear','bicubic','nearest'])
    p.add_argument('--batch_size',type=int,default=128); p.add_argument('--workers',type=int,default=0); p.add_argument('--device',default='auto')
    a=p.parse_args(argv)
    if min(a.std)<=0 or min(a.feature_dim,a.image_size,a.batch_size)<=0 or a.workers<0: p.error('Invalid preprocessing configuration')
    root=Path(a.patch_root); out=Path(a.output_root)
    slides=sorted(d for d in root.iterdir() if d.is_dir());
    if not slides: raise ValueError('Expected one tile directory per WSI')
    out.mkdir(parents=True,exist_ok=False)
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    if a.encoder_factory:
        module,name=a.encoder_factory.split(':',1)
        encoder=getattr(importlib.import_module(module),name)(a.encoder)
        if not isinstance(encoder,torch.nn.Module): raise TypeError('Encoder factory must return torch.nn.Module')
        encoder=encoder.to(device).eval()
    else:
        encoder=torch.jit.load(a.encoder,map_location=device).eval()
    write_json(out/'extraction_config.json',{**vars(a),'encoder_sha256':sha256(a.encoder)})
    for slide in tqdm(slides,desc='Extract WSIs'):
        name=canonical_id(slide.name)
        paths=sorted(f for f in slide.rglob('*') if f.is_file() and f.suffix.lower() in {'.png','.jpg','.jpeg','.tif','.tiff','.bmp'})
        if not paths: raise ValueError(f'{slide}: no tiles')
        xy=np.asarray([parse_xy(f.name) for f in paths],dtype=np.int64)
        if len(np.unique(xy,axis=0))!=len(xy): raise ValueError(f'{slide}: duplicate coordinates')
        ds=TileDataset(paths,a.image_size,a.mean,a.std,a.interpolation)
        chunks=[]
        with torch.inference_mode():
            for x in torch.utils.data.DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.workers):
                z=encoder(x.to(device))
                if not isinstance(z,torch.Tensor) or tuple(z.shape)!=(len(x),a.feature_dim): raise ValueError('Export encoder to return pooled [B,D] tensor; do not assume automatic token pooling')
                if not torch.isfinite(z).all(): raise ValueError('Non-finite encoder output')
                chunks.append(z.float().cpu().numpy())
        z=np.concatenate(chunks,axis=0)
        if a.kind=='prediction':
            with h5py.File(out/f'{name}.h5','x') as f:
                f.create_dataset('features',data=z); f.create_dataset('coords',data=xy)
        else:
            d=out/name; d.mkdir()
            with open(d/'features.csv','w',newline='',encoding='utf8') as f:
                w=csv.writer(f); w.writerow([f'Feature_{i+1}' for i in range(a.feature_dim)]+['File_Path'])
                w.writerows([*v,p.relative_to(slide).as_posix()] for v,p in zip(z,paths))

if __name__=='__main__': main()
