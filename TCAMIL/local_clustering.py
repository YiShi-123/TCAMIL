"""Within-slide clustering adapted from the supplied DeepCluster-based implementation.
See third_party/DeepCluster/LICENSE.md and NOTICE.md (CC BY-NC 4.0).
"""
import math
import shutil
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

def calc_num_clusters(n_samples):
    return math.ceil(0.25 * math.sqrt(n_samples))


def _pbar(desc, total=1, unit="step"):
    return tqdm(
        total=total, desc=desc, unit=unit, leave=True, ncols=120,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                   "[{elapsed}<{remaining}, {rate_fmt}]",
    )


def _anchor_spectral_clustering(X, n_clusters, n_anchors=None, n_neighbors=5, random_state=42):
    n_samples, _ = X.shape

    if n_samples <= n_clusters:
        return np.zeros(n_samples, dtype=np.int32)

    if n_anchors is None:
        n_anchors = min(max(2 * n_clusters, 32), max(n_clusters, 256), n_samples)

    anchor_km = MiniBatchKMeans(
        n_clusters=n_anchors, random_state=random_state,
        batch_size=min(2048, n_samples), max_iter=50, n_init=1,
    )
    anchor_km.fit(X)
    anchors = anchor_km.cluster_centers_

    n_neighbors = min(n_neighbors, n_anchors)
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="auto").fit(anchors)
    distances, indices = nn.kneighbors(X)

    sigma = np.mean(distances[:, -1]) + 1e-8
    rows = np.repeat(np.arange(n_samples), n_neighbors)
    weights = np.exp(-(distances.ravel() ** 2) / (2.0 * sigma ** 2)).astype(np.float32)

    Z = np.zeros((n_samples, n_anchors), dtype=np.float32)
    Z[rows, indices.ravel()] = weights

    row_sums = Z.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    B = Z / np.sqrt(row_sums)

    n_comp = min(n_clusters, B.shape[0], B.shape[1])
    if n_comp < 1:
        fallback = MiniBatchKMeans(
            n_clusters=n_clusters, random_state=random_state,
            batch_size=min(2048, n_samples), max_iter=100, n_init=3,
        )
        return fallback.fit_predict(X)

    U, _, _ = randomized_svd(B, n_components=n_comp, random_state=random_state)
    Y = U[:, :n_clusters]
    Y = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8)
    Y = np.nan_to_num(Y)

    final_km = MiniBatchKMeans(
        n_clusters=n_clusters, random_state=random_state,
        batch_size=min(2048, n_samples), max_iter=100, n_init=5,
    )
    return final_km.fit_predict(Y).astype(np.int32)



def cluster_features(features, pca_dim=256, seed=42, pca_backend="cpu"):
    """Keep original small-slide rule, standardization, PCA and anchor spectral clustering."""
    x=np.asarray(features,dtype=np.float32)
    if x.ndim!=2 or len(x)==0 or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty morphology features [N,D]')
    scaled=StandardScaler().fit_transform(x)
    if len(x)<=pca_dim:
        return np.zeros(len(x),dtype=np.int32)
    if pca_dim>x.shape[1]:
        raise ValueError('PCA dimension exceeds morphology feature dimension')
    if pca_backend == 'cuml':
        # Original optional GPU PCA path; RAPIDS is not part of the CPU environment.
        import cupy as cp
        from cuml.decomposition import PCA as cuPCA
        reduced=cp.asnumpy(cuPCA(n_components=pca_dim,random_state=seed).fit_transform(cp.asarray(scaled,dtype=cp.float32)))
    else:
        reduced=PCA(n_components=pca_dim,random_state=seed).fit_transform(scaled)
    return _anchor_spectral_clustering(reduced,calc_num_clusters(len(x)),random_state=seed)


def main(argv=None):
    p=argparse.ArgumentParser(description='Local phenotype discovery from pre-extracted AE_CRC CSV features')
    p.add_argument('--feature_root',required=True,help='Root containing <slide_id>/features.csv')
    p.add_argument('--output_root',required=True)
    p.add_argument('--pca_dim',type=int,default=256)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--morph_dim',type=int,default=512)
    p.add_argument('--pca_backend',choices=['cpu','cuml'],default='cpu')
    a=p.parse_args(argv)
    src,dst=Path(a.feature_root),Path(a.output_root)
    from TCAMIL.data import canonical_id,parse_xy
    if a.pca_dim<1 or a.morph_dim<1: p.error('Dimensions must be positive')
    paths=sorted(src.glob('*/features.csv'))
    if not paths: raise FileNotFoundError('No <slide_id>/features.csv under feature_root')
    if src.resolve()==dst.resolve(): raise ValueError('Use a separate output_root')
    dst.mkdir(parents=True,exist_ok=False)
    from TCAMIL.data import write_json
    write_json(dst/'local_config.json',vars(a))
    for path in tqdm(paths,desc='Local clustering'):
        df=pd.read_csv(path)
        if 'File_Path' not in df or df.File_Path.duplicated().any(): raise ValueError(f'{path}: missing or duplicate File_Path')
        x=df.drop(columns='File_Path').to_numpy(np.float32)
        if x.shape[1]!=a.morph_dim: raise ValueError(f'{path}: expected {a.morph_dim} morphology dimensions')
        coords=[parse_xy(v) for v in df.File_Path]
        if len(set(coords))!=len(coords): raise ValueError(f'{path}: duplicate coordinates')
        out=dst/canonical_id(path.parent.name)
        out.mkdir(parents=True,exist_ok=False)
        labs=cluster_features(x,a.pca_dim,a.seed,a.pca_backend)
        # Use the original CSV precision/order for prototype construction.
        shutil.copy2(path,out/'features.csv')
        pd.DataFrame({'File_Path':df.File_Path,'Cluster':labs}).to_csv(out/'cluster_assignments.csv',index=False)

if __name__=='__main__': main()
