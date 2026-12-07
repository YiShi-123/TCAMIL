"""Validated data contracts for the published one-WSI-per-patient protocol."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd
import h5py


def canonical_id(value):
    value = str(value).strip()
    # Historical split CSVs sometimes contain integral floats because of padding.
    if re.fullmatch(r'[0-9]+\.0+', value):
        value = value.split('.')[0]
    if not value or value in {'.', '..'} or '/' in value or '\\' in value or '\x00' in value:
        raise ValueError(f'Invalid identifier: {value!r}')
    return value


def labels(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if {'case_id', 'slide_id', 'label'} <= set(df):
        c, s = df.case_id, df.slide_id
    elif {'ID', 'label'} <= set(df):
        c = s = df.ID
    else:
        raise ValueError('Labels require ID,label or case_id,slide_id,label')
    out=[]
    for a,b,y in zip(c,s,df.label):
        if str(y).strip() not in ('0','1','0.0','1.0'):
            raise ValueError(f'Invalid binary label: {y!r}')
        out.append((canonical_id(a),canonical_id(b),int(float(y))))
    if not out or any(y not in (0,1) for _,_,y in out):
        raise ValueError('Binary labels must be 0 (wild-type) or 1 (mutant)')
    if len({a for a,_,_ in out}) != len(out) or len({b for _,b,_ in out}) != len(out):
        raise ValueError('Expected one unique WSI per patient, as in the paper; multi-slide patients require a separate aggregation protocol')
    return out


def splits(path, records):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {'train','val','test'} <= set(df):
        raise ValueError(f'{path}: expected train,val,test columns')
    result = {k:[canonical_id(x) for x in df[k] if str(x).strip()] for k in ('train','val','test')}
    known = {c for c,_,_ in records}
    seen = set()
    for k, vals in result.items():
        if not vals or len(vals) != len(set(vals)):
            raise ValueError(f'{path}: empty or duplicate {k} split')
        if seen.intersection(vals):
            raise ValueError(f'{path}: patient leakage between splits')
        if not set(vals) <= known:
            raise ValueError(f'{path}: unknown case IDs in {k}')
        seen.update(vals)
        if len({y for c,_,y in records if c in set(vals)}) != 2:
            raise ValueError(f'{path}: {k} must contain both classes for AUC evaluation')
    if seen != known:
        raise ValueError(f'{path}: split does not cover the supplied cohort')
    return result


def validate_tenfold(split_dir, records, n_folds=10):
    all_splits = [splits(Path(split_dir)/f'splits_{f}.csv', records) for f in range(n_folds)]
    known = {c for c,_,_ in records}
    for key in ('test','val'):
        seq = [c for s in all_splits for c in s[key]]
        if len(seq) != len(known) or set(seq) != known:
            raise ValueError(f'{key} folds are not a mutually exclusive exhaustive partition')
    # Verify each validation/test set is itself one of the fixed folds.
    fixed = {frozenset(s['test']) for s in all_splits}
    if any(frozenset(s['val']) not in fixed for s in all_splits):
        raise ValueError('Validation sets must rotate among the same fixed patient folds')
    return all_splits


def parse_xy(path):
    name = re.split(r'[/\\]', str(path))[-1].rsplit('.',1)[0]
    m = re.search(r'x(-?\d+)_?y(-?\d+)', name, re.I)
    if m:
        return tuple(map(int, m.groups()))
    mx,my = re.search(r"x(-?\d+)",name,re.I),re.search(r"y(-?\d+)",name,re.I)
    if mx and my: return int(mx.group(1)),int(my.group(1))
    # Last two underscore/hyphen-separated nonnegative integer tokens (legacy convention).
    nums = [p for p in re.split(r'[_-]',name) if p.isdigit()]
    if len(nums) >= 2:
        return int(nums[-2]), int(nums[-1])
    raise ValueError(f'Cannot parse coordinates from {path!r}; use x123_y456.png')


def read_h5(path, dim):
    with h5py.File(path,'r') as f:
        if not {'features','coords'} <= set(f):
            raise ValueError(f'{path}: missing features or coords')
        x, xy = f['features'][:], f['coords'][:]
    if x.ndim != 2 or x.shape[1] != dim or not len(x) or xy.shape != (len(x),2):
        raise ValueError(f'{path}: expected nonempty features [N,{dim}] and coords [N,2], got {x.shape}, {xy.shape}')
    if not np.isfinite(x).all() or not np.isfinite(xy).all() or not np.equal(xy,np.round(xy)).all():
        raise ValueError(f'{path}: non-finite features or non-integral coordinates')
    xy = xy.astype(np.int64)
    if len(np.unique(xy,axis=0)) != len(xy):
        raise ValueError(f'{path}: duplicate coordinates')
    return x.astype(np.float32,copy=False), xy


def match_coords(mapping, xy, slide, k):
    if slide not in mapping:
        raise ValueError(f'{slide}: no slide-scoped phenotype map')
    m = mapping[slide]
    missing = [tuple(p) for p in xy if tuple(p) not in m]
    if missing:
        raise ValueError(f'{slide}: {len(missing)} H5 coordinates absent from phenotype map; example {missing[0]}')
    if len(m) != len(xy):
        raise ValueError(f'{slide}: phenotype/H5 coordinate sets differ ({len(m)} versus {len(xy)})')
    ids = np.fromiter((m[tuple(p)] for p in xy), dtype=np.int64,count=len(xy))
    if ((ids<0)|(ids>=k)).any():
        raise ValueError(f'{slide}: phenotype ID outside [0,{k})')
    return ids


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
