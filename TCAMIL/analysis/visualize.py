"""Render tile-coordinate maps and representative tile grids from exported attention CSVs.
Coordinates must be in level-0 pixels; the caller supplies the true level-0 tile width.
These maps are descriptive model attention, not molecular ground truth.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from matplotlib import colormaps
from TCAMIL.utils.data import parse_xy


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attention_csv',required=True); p.add_argument('--slide_id',required=True)
    p.add_argument('--output_dir',required=True); p.add_argument('--tile_size_level0',type=int,required=True)
    p.add_argument('--wsi',help='Optional native WSI file, requires openslide-python and OpenSlide runtime')
    p.add_argument('--patch_dir',help='Optional <slide_id> tile directory for high-attention example montage')
    p.add_argument('--threshold',type=float,default=.833); p.add_argument('--max_dim',type=int,default=1600); p.add_argument('--examples',type=int,default=12)
    a=p.parse_args(argv)
    if min(a.tile_size_level0,a.max_dim,a.examples)<1 or not 0<=a.threshold<=1: p.error('Invalid visualization parameters')
    parts=[]
    for chunk in pd.read_csv(a.attention_csv,dtype={'slide_id':str},chunksize=100000):
        q=chunk[chunk.slide_id==a.slide_id];
        if len(q): parts.append(q)
    if not parts: raise ValueError('No requested slide in attention CSV')
    df=pd.concat(parts,ignore_index=True)
    if df.fold.nunique()!=1 or df[['x','y']].duplicated().any(): raise ValueError('Use one fold and one occurrence per slide')
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    if a.wsi:
        import openslide
        with openslide.OpenSlide(a.wsi) as slide:
            width,height=slide.dimensions; base=slide.get_thumbnail((a.max_dim,a.max_dim)).convert('RGB')
        origin=(0,0)
    else:
        origin=(int(df.x.min()),int(df.y.min())); width=int(df.x.max())-origin[0]+a.tile_size_level0; height=int(df.y.max())-origin[1]+a.tile_size_level0
        scale=min(a.max_dim/max(width,height),1.); base=Image.new('RGB',(max(1,round(width*scale)),max(1,round(height*scale))),'white')
    sx,sy=base.width/width,base.height/height
    if a.wsi: base.save(out/'wsi_thumbnail.png')
    for kind,cmap in [('global_cluster',colormaps['tab20']),('normalized_attention',colormaps['turbo'])]:
        overlay=base.copy(); draw=ImageDraw.Draw(overlay,'RGBA')
        for r in df.itertuples():
            val=getattr(r,kind); rgb=cmap(int(val)%20 if kind=='global_cluster' else float(val))[:3]; color=tuple(round(x*255) for x in rgb)+(155,)
            x=(r.x-origin[0])*sx; y=(r.y-origin[1])*sy
            if x<0 or y<0 or x>=base.width or y>=base.height: raise ValueError('Tile coordinates outside WSI canvas; verify level-0 convention')
            draw.rectangle((x,y,x+a.tile_size_level0*sx,y+a.tile_size_level0*sy),fill=color)
        overlay.save(out/f'{kind}.png')
    if a.patch_dir:
        paths={}
        for path in Path(a.patch_dir).rglob('*'):
            if path.is_file() and path.suffix.lower() in {'.png','.jpg','.jpeg','.tif','.tiff'}:
                key=parse_xy(path.name)
                if key in paths: raise ValueError('Duplicate coordinate in patch_dir')
                paths[key]=path
        top=df[df.normalized_attention>=a.threshold].nlargest(a.examples,'normalized_attention')
        if len(top):
            cols=min(6,len(top)); size=160; canvas=Image.new('RGB',(cols*size,((len(top)+cols-1)//cols)*(size+23)),'white'); draw=ImageDraw.Draw(canvas)
            for i,r in enumerate(top.itertuples()):
                path=paths[(r.x,r.y)]
                with Image.open(path) as im: im=im.convert('RGB'); im.thumbnail((size,size)); canvas.paste(im,(i%cols*size,i//cols*(size+23)))
                draw.text((i%cols*size+3,i//cols*(size+23)+size),f'G{r.global_cluster} | {r.normalized_attention:.3f}',fill='black')
            canvas.save(out/'high_attention_tiles.png')
    # An explicit color key for interpretation.
    legend=Image.new('RGB',(340,40+24*df.global_cluster.nunique()),'white'); draw=ImageDraw.Draw(legend)
    for i,g in enumerate(sorted(df.global_cluster.unique())):
        color=tuple(round(x*255) for x in colormaps['tab20'](int(g)%20)[:3]); draw.rectangle((10,10+24*i,31,29+24*i),fill=color); draw.text((40,10+24*i),f'Phenotype G{g}',fill='black')
    legend.save(out/'phenotype_legend.png')
    bar=Image.new('RGB',(330,50),'white'); draw=ImageDraw.Draw(bar)
    for x in range(300): draw.line((15+x,5,15+x,23),fill=tuple(round(v*255) for v in colormaps['turbo'](x/299)[:3]))
    draw.text((15,28),'0',fill='black'); draw.text((308,28),'1',fill='black'); bar.save(out/'attention_colorbar.png')

if __name__=='__main__': main()
