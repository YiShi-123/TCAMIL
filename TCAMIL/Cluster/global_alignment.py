"""Fold-specific landmark spectral alignment. Numerical LSC core retained from the supplied repository."""
import logging
import pickle
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from scipy.sparse import coo_matrix, diags



def _compute_replication_factors(
    sizes: np.ndarray,
    mode: str = "sqrt",
    alpha: float = 0.5,
    base_rep: int = 1,
    max_rep: int = 10,
    min_rep: int = 1,
    max_total_rep: int = 200000,
):
    sizes = np.asarray(sizes, dtype=np.float64)
    sizes[sizes < 1] = 1.0

    if mode is None:
        mode = "sqrt"

    mode = mode.lower()
    if mode == "none":
        rep = np.ones_like(sizes, dtype=np.int64)
    else:
        if mode == "sqrt":
            w = np.sqrt(sizes)
        elif mode == "log":
            w = np.log1p(sizes)
        elif mode == "linear":
            w = np.power(sizes, alpha if alpha is not None else 1.0)
        elif mode == "pow":
            w = np.power(sizes, alpha if alpha is not None else 0.5)
        else:
            logging.warning(f"[Clustering] Unknown center_weight_mode={mode}, fallback to sqrt")
            w = np.sqrt(sizes)

        med = np.median(w)
        if not np.isfinite(med) or med <= 0:
            med = 1.0

        rep_float = (w / (med + 1e-12)) * float(base_rep)
        rep = np.rint(rep_float).astype(np.int64)
        rep = np.clip(rep, min_rep, max_rep)

    total = int(rep.sum())
    if total > max_total_rep:
        scale = max_total_rep / float(total)
        rep = np.maximum(min_rep, np.floor(rep.astype(np.float64) * scale)).astype(np.int64)
        rep = np.clip(rep, min_rep, max_rep)
        logging.info(
            f"[Clustering] Replication capped: original_total={total}, "
            f"scaled_total={int(rep.sum())}, scale={scale:.4f}"
        )

    return rep


def _majority_vote_labels(rep_labels: np.ndarray, rep_to_orig: np.ndarray, n_orig: int):
    rep_labels = np.asarray(rep_labels, dtype=np.int64)
    rep_to_orig = np.asarray(rep_to_orig, dtype=np.int64)

    out = np.zeros((n_orig,), dtype=np.int64)
    for i in range(n_orig):
        idx = np.where(rep_to_orig == i)[0]
        if idx.size == 0:
            out[i] = 0
        else:
            labs = rep_labels[idx].tolist()
            out[i] = Counter(labs).most_common(1)[0][0]
    return out


class LSCModel:
    def __init__(self,
                 k: int,
                 p: int = 128,
                 r: int = 5,
                 mode: str = "random",
                 random_state: int = 42,
                 max_iter: int = 100,
                 n_init: int = 10):
        self.k = k
        self.p = p
        self.r = r
        self.mode = mode
        self.random_state = random_state
        self.max_iter = max_iter
        self.n_init = n_init

        self.marks = None
        self.sigma = None
        self.feaSum = None
        self.inv_feaSum = None
        self.S = None
        self.Vt = None
        self.kmeans = None

        self.is_fitted = False

    def _select_landmarks(self, X: np.ndarray) -> np.ndarray:
        n_smp = X.shape[0]
        p = min(self.p, n_smp)

        if self.mode == "random":
            rng = np.random.RandomState(self.random_state)
            idx = rng.choice(n_smp, size=p, replace=False)
            marks = X[idx]
        elif self.mode == "kmeans":
            km = KMeans(
                n_clusters=p,
                random_state=self.random_state,
                n_init=5,
                max_iter=20,
                verbose=0
            )
            km.fit(X)
            marks = km.cluster_centers_
        else:
            raise ValueError(f"Unsupported LSC mode: {self.mode}")

        return marks

    def _build_Z(self,
                 X: np.ndarray,
                 marks: np.ndarray,
                 sigma: float = None,
                 r: int = 5):
        logging.info("[LSC] Step 2/5: computing pairwise distances X->landmarks ...")
        D = pairwise_distances(X, marks, metric="euclidean")

        if sigma is None or sigma <= 0:
            sigma = np.mean(D)
            if sigma <= 0:
                sigma = 1.0

        n_smp, p = D.shape
        if r > p:
            r = p

        idx_r = np.argpartition(D, kth=r - 1, axis=1)[:, :r]
        dump = D[np.arange(n_smp)[:, None], idx_r]

        weights = np.exp(-dump / (2.0 * sigma * sigma))
        sumD = np.sum(weights, axis=1, keepdims=True) + 1e-12
        Gsdx = weights / sumD

        row_idx = np.repeat(np.arange(n_smp), r)
        col_idx = idx_r.reshape(-1)
        data_vals = Gsdx.reshape(-1)

        Z = coo_matrix(
            (data_vals, (row_idx, col_idx)),
            shape=(n_smp, marks.shape[0])
        ).tocsr()

        return Z, sigma

    def _compute_embedding_from_Z(self, Z_norm):
        if self.S is None or self.Vt is None:
            raise RuntimeError("S and Vt are not set. Fit LSCModel first.")

        V = self.Vt.T

        if hasattr(Z_norm, "dot"):
            U_approx = Z_norm.dot(V)
        else:
            U_approx = Z_norm @ V

        U_approx = U_approx / (self.S.reshape(1, -1) + 1e-12)
        U_eig = U_approx[:, 1:]

        row_norm = np.linalg.norm(U_eig, axis=1, keepdims=True)
        row_norm[row_norm == 0] = 1.0
        Y = U_eig / row_norm
        return Y

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)

        with tqdm(
            total=5,
            desc="[LSC] Global clustering (fit)",
            unit="step",
            ncols=120,
            bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} '
                       '[{elapsed}<{remaining}, {rate_fmt}]'
        ) as pbar:
            logging.info("[LSC] Step 1/5: selecting landmarks ...")
            self.marks = self._select_landmarks(X)
            pbar.update(1)

            logging.info("[LSC] Step 2/5: building sparse Z ...")
            Z, sigma = self._build_Z(X, self.marks, sigma=None, r=self.r)
            self.sigma = sigma
            pbar.update(1)

            logging.info("[LSC] Step 3/5: column normalization of Z ...")
            feaSum = np.sqrt(np.array(Z.sum(axis=0)).ravel())
            feaSum[feaSum < 1e-12] = 1e-12
            inv_feaSum = 1.0 / feaSum
            self.feaSum = feaSum
            self.inv_feaSum = inv_feaSum

            Z_norm = Z.dot(diags(inv_feaSum, offsets=0))
            pbar.update(1)

            logging.info("[LSC] Step 4/5: SVD on Z_norm (dense) ...")
            n_components = self.k + 1

            Z_dense = Z_norm.toarray() if hasattr(Z_norm, "toarray") else np.asarray(Z_norm)

            U_full, S_full, Vt_full = np.linalg.svd(Z_dense, full_matrices=False)
            self.S = S_full[:n_components]
            self.Vt = Vt_full[:n_components, :]
            pbar.update(1)

            logging.info("[LSC] Step 5/5: compute embedding + KMeans ...")
            Y_train = self._compute_embedding_from_Z(Z_norm)

            km = KMeans(
                n_clusters=self.k,
                random_state=self.random_state,
                n_init=self.n_init,
                max_iter=self.max_iter,
                verbose=0
            )
            km.fit(Y_train)
            self.kmeans = km
            self.is_fitted = True
            pbar.update(1)

        labels = self.kmeans.labels_
        return labels

    def transform(self, X: np.ndarray):
        if not self.is_fitted:
            raise RuntimeError("LSCModel must be fit before calling transform().")

        X = np.asarray(X, dtype=np.float64)
        Z_new, _ = self._build_Z(X, self.marks, sigma=self.sigma, r=self.r)
        Z_new_norm = Z_new.dot(diags(self.inv_feaSum, offsets=0))

        Y_new = self._compute_embedding_from_Z(Z_new_norm)
        return Y_new

    def predict(self, X: np.ndarray):
        Y_new = self.transform(X)
        labels = self.kmeans.predict(Y_new)
        return labels



# Release orchestration: the numerical LSC implementation above is unchanged.
from pathlib import Path
from TCAMIL.utils.data import canonical_id, parse_xy, sha256, write_json


def discover_local(root, slide_ids):
    """Find exactly one paired feature/assignment CSV per requested slide."""
    root=Path(root)
    if not root.is_dir(): raise FileNotFoundError(root)
    requested=set(slide_ids)
    found={}
    for path in sorted(root.rglob('cluster_assignments.csv')):
        slide=canonical_id(path.parent.name)
        if slide not in requested: continue
        if slide in found: raise ValueError(f'Duplicate local clustering directory for {slide}')
        feat=path.parent/'features.csv'
        if not feat.is_file():
            candidates=[]
            for f in sorted(path.parent.glob('*.csv')):
                if f==path: continue
                cols=pd.read_csv(f,nrows=0).columns
                if 'File_Path' in cols and 'Cluster' not in cols and len(cols)>=10: candidates.append(f)
            if len(candidates)!=1: raise ValueError(f'{slide}: expected exactly one morphology feature CSV')
            feat=candidates[0]
        found[slide]=(feat,path)
    missing=requested-set(found)
    if missing: raise FileNotFoundError(f'Missing local clustering for {len(missing)} slides: {sorted(missing)[:5]}')
    return found


def local_prototypes(feat_path, cluster_path, morph_dim):
    f=pd.read_csv(feat_path); c=pd.read_csv(cluster_path)
    if 'File_Path' not in f or not {'File_Path','Cluster'}<=set(c):
        raise ValueError(f'Invalid local clustering schema: {feat_path}, {cluster_path}')
    if f.File_Path.isna().any() or c.File_Path.isna().any() or f.File_Path.duplicated().any() or c.File_Path.duplicated().any():
        raise ValueError(f'{feat_path}: missing or duplicate File_Path')
    if set(f.File_Path)!=set(c.File_Path): raise ValueError(f'{feat_path}: feature and assignment file sets differ')
    cols=[x for x in f if x!='File_Path']
    if len(cols)!=morph_dim: raise ValueError(f'{feat_path}: expected {morph_dim} morphology features, got {len(cols)}')
    df=c[['File_Path','Cluster']].merge(f,on='File_Path',validate='one_to_one',sort=False)
    if not len(df): raise ValueError(f'{feat_path}: no tiles')
    vals=pd.to_numeric(df.Cluster,errors='raise').to_numpy(float)
    if not np.isfinite(vals).all() or not np.equal(vals,np.round(vals)).all() or (vals<0).any():
        raise ValueError(f'{cluster_path}: local IDs must be nonnegative integers')
    df['Cluster']=vals.astype(np.int64)
    x=df[cols].to_numpy(np.float32)
    if not np.isfinite(x).all(): raise ValueError(f'{feat_path}: non-finite features')
    xy=[parse_xy(p) for p in df.File_Path]
    if len(set(xy))!=len(xy): raise ValueError(f'{feat_path}: duplicate parsed coordinates')
    proto=[]; meta=[]
    for cid,g in df.groupby('Cluster',sort=True):
        a=g[cols].to_numpy(np.float32)
        proto.append(a.mean(axis=0)); meta.append((int(cid),len(a)))
    return np.vstack(proto),meta,xy,df.Cluster.to_numpy(np.int64),df.File_Path.tolist()


def collect_prototypes(root, slide_ids, morph_dim):
    # Deterministic slide order rather than filesystem traversal; documented in release notes.
    found=discover_local(root,slide_ids)
    arrays=[]; metadata=[]; tiles={}
    for slide in tqdm(sorted(found),desc='Local prototypes'):
        x,meta,xy,labs,paths=local_prototypes(*found[slide],morph_dim)
        arrays.append(x)
        metadata.extend({'wsi':slide,'local_cluster':cid,'size':size} for cid,size in meta)
        tiles[slide]=(xy,labs,paths)
    return np.vstack(arrays),pd.DataFrame(metadata),tiles


def fit_vocabulary(x,meta,args):
    """Fit only on training slides. Replication, LSC kernel, dense SVD and K-means are retained."""
    if len(x)<args.num_clusters+1: raise ValueError('Too few training local prototypes for global K+1 spectral components')
    scaler=StandardScaler(); scaled=scaler.fit_transform(x)
    pca=None
    if scaled.shape[1]>args.global_pca_dim:
        if len(x)<args.global_pca_dim: raise ValueError('Too few training prototypes for requested global PCA dimension')
        pca=PCA(n_components=args.global_pca_dim,random_state=args.seed)
        z=pca.fit_transform(scaled)
    else: z=scaled
    rep=_compute_replication_factors(meta['size'].to_numpy(),mode=args.center_weight_mode,alpha=args.center_weight_alpha,base_rep=args.center_weight_base_rep,max_rep=args.center_weight_max_rep,max_total_rep=args.center_weight_max_total)
    idx=np.repeat(np.arange(len(x),dtype=np.int64),rep)
    if min(len(idx),args.p_landmarks)<args.num_clusters+1: raise ValueError('Global LSC needs at least K+1 landmarks')
    lsc=LSCModel(k=args.num_clusters,p=args.p_landmarks,r=args.r_neighbors,mode=args.lsc_mode,random_state=args.seed,max_iter=100,n_init=10)
    rep_labs=lsc.fit(z[idx]); labs=_majority_vote_labels(rep_labs,idx,len(x))
    state={'fit_scope':'train_only','fold':args.k,'scaler':scaler,'pca':pca,'lsc':lsc,'morph_dim':args.morph_dim,'num_clusters':args.num_clusters,'training_slides':sorted(meta.wsi.unique().tolist())}
    return state,labs


def assign_vocabulary(state,x):
    if state.get('fit_scope')!='train_only': raise ValueError('Expected training-only vocabulary')
    z=state['scaler'].transform(x.astype(np.float64))
    if state['pca'] is not None: z=state['pca'].transform(z)
    return state['lsc'].predict(z)


def build_coord_map(meta,labs,tiles,out_dir,split):
    meta=meta.copy(); meta['global_cluster']=np.asarray(labs,dtype=np.int64)
    meta.to_csv(out_dir/f'local_cluster_to_global_{split}.csv',index=False)
    lookup={(r.wsi,int(r.local_cluster)):int(r.global_cluster) for r in meta.itertuples()}
    mapping={}
    # Stream one slide at a time rather than building a multi-million-row Python list.
    with open(out_dir/f'patch_to_global_cluster_{split}.csv','w',encoding='utf8',newline='') as f:
        import csv
        w=csv.writer(f); w.writerow(['wsi','x','y','File_Path','local_cluster','global_cluster'])
        for slide,(xy,local,paths) in tiles.items():
            mapping[slide]={}
            for p,c,path in zip(xy,local,paths):
                g=lookup[(slide,int(c))]; mapping[slide][p]=g
                # Keep a relocatable basename, not a private absolute path.
                import re
                w.writerow([slide,*p,re.split(r'[/\\]',str(path))[-1],int(c),g])
    path=out_dir/f'coord_to_global_cluster_{split}.pkl'
    with open(path,'wb') as f: pickle.dump(mapping,f,protocol=pickle.HIGHEST_PROTOCOL)
    return path


def run_fold_clustering(args,records,split):
    out=Path(args.fold_dir)/'alignment'; out.mkdir(parents=True,exist_ok=False)
    case_to_slide={c:s for c,s,_ in records}
    x,m,t=collect_prototypes(args.cluster_root,[case_to_slide[c] for c in split['train']],args.morph_dim)
    state,labs=fit_vocabulary(x,m,args)
    model_path=out/'global_cluster_model_train_only.pkl'
    with open(model_path,'wb') as f: pickle.dump(state,f,protocol=pickle.HIGHEST_PROTOCOL)
    # Preserve original-space local prototypes for post-hoc cross-fold OT (not spectral coordinates).
    paths={'train':build_coord_map(m,labs,t,out,'train')}
    del t
    m=m.copy(); m['global_cluster']=labs
    np.save(out/'train_local_prototypes.npy',x,allow_pickle=False); m.to_csv(out/'train_local_prototypes.csv',index=False)
    for name in ('val','test'):
        z,meta,tiles=collect_prototypes(args.cluster_root,[case_to_slide[c] for c in split[name]],args.morph_dim)
        assigned=assign_vocabulary(state,z)
        paths[name]=build_coord_map(meta,assigned,tiles,out,name)
        del tiles,z,meta
    write_json(out/'manifest.json',{'fit_scope':'train_only','fold':args.k,'num_clusters':args.num_clusters,'training_slides':state['training_slides'],'files':{p.name:sha256(p) for p in [model_path,*paths.values(),out/'train_local_prototypes.npy',out/'train_local_prototypes.csv']}})
    return paths
