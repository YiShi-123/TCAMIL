# clustering_pipeline.py
import os
import logging
import pickle
import re
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from scipy.sparse import coo_matrix, diags



def normalize_id(value):
    """Keep identifier spelling, removing only a numeric ``.0`` suffix."""
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    match = re.fullmatch(r"([+-]?\d+)\.0+", text)
    return match.group(1) if match else text


def read_split_cases(args):
    """Read one patient-disjoint fold without converting identifiers to floats."""
    split_csv = os.path.join(args.split_dir, f"splits_{args.k}.csv")
    df = pd.read_csv(split_csv, dtype=str, keep_default_na=False)
    required = ("train", "val", "test")
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"{split_csv}: missing split columns {missing}")

    splits = []
    for name in required:
        ids = [normalize_id(value) for value in df[name]]
        ids = [sid for sid in ids if sid]
        duplicates = [sid for sid, count in Counter(ids).items() if count > 1]
        if duplicates:
            raise ValueError(f"{split_csv}: duplicate {name} IDs: {duplicates[:10]}")
        if not ids:
            raise ValueError(f"{split_csv}: {name} split is empty")
        splits.append(set(ids))

    train, val, test = splits
    if train & val or train & test or val & test:
        raise ValueError(f"{split_csv}: train, val and test IDs must be disjoint")
    return train, val, test


def find_wsi_feature_and_cluster_files(root_dir, cases=None):
    """Find the existing local CSV pair for each requested WSI."""
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Local clustering directory not found: {root_dir}")
    result = []
    seen = set()
    for dirpath, _, filenames in os.walk(root_dir):
        if "cluster_assignments.csv" not in filenames:
            continue
        wsi_id = normalize_id(os.path.basename(dirpath))
        if cases is not None and wsi_id not in cases:
            continue
        if wsi_id in seen:
            raise ValueError(f"Duplicate local clustering folders for WSI {wsi_id}")

        candidates = []
        for fname in filenames:
            if not fname.endswith(".csv") or fname == "cluster_assignments.csv":
                continue
            path = os.path.join(dirpath, fname)
            head = pd.read_csv(path, nrows=0)
            if "File_Path" in head.columns and "Cluster" not in head.columns and len(head.columns) >= 2:
                candidates.append(path)
        if len(candidates) != 1:
            raise ValueError(
                f"WSI {wsi_id}: expected one feature CSV beside cluster_assignments.csv, "
                f"found {len(candidates)}: {candidates}"
            )
        seen.add(wsi_id)
        result.append({
            "wsi": wsi_id,
            "feature_csv": candidates[0],
            "cluster_csv": os.path.join(dirpath, "cluster_assignments.csv"),
        })
    if cases is not None and seen != cases:
        raise FileNotFoundError(f"Missing local clustering CSVs for WSI IDs: {sorted(cases - seen)}")
    logging.info("[Clustering] WSI CSV pairs: %d", len(result))
    return result


def parse_xy_from_filepath(file_path):
    import re
    fname = os.path.basename(file_path)
    name, _ = os.path.splitext(fname)

    m = re.search(r'x(\d+)_y(\d+)', name)
    if m:
        x, y = m.group(1), m.group(2)
        return int(x), int(y)

    mx = re.search(r'x(\d+)', name)
    my = re.search(r'y(\d+)', name)
    if mx and my:
        return int(mx.group(1)), int(my.group(1))

    parts = re.split(r'[_\-]', name)
    nums = [p for p in parts if p.isdigit()]
    if len(nums) >= 2:
        return int(nums[-2]), int(nums[-1])

    logging.warning(f"[Clustering] Cannot parse patch coordinates: {file_path}")
    return None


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


def _is_new_coord_map_format(obj) -> bool:

    if not isinstance(obj, dict):
        return False
    if len(obj) == 0:
        return True
    any_val = next(iter(obj.values()))
    return isinstance(any_val, dict)


def _cache_metadata(args, splits, wsi_files):
    """Record the inputs/configuration needed to safely reuse a fold vocabulary."""
    defaults = {
        "global_pca_dim": 32, "p_landmarks": 128, "r_neighbors": 5,
        "lsc_mode": "random", "center_weight_mode": "sqrt",
        "center_weight_alpha": 0.5, "center_weight_base_rep": 1,
        "center_weight_max_rep": 10, "center_weight_max_total": 200000,
    }
    parameters = {"num_clusters": args.num_clusters, "seed": args.seed}
    parameters.update({key: getattr(args, key, value) for key, value in defaults.items()})
    sources = []
    for record in sorted(wsi_files, key=lambda item: item["wsi"]):
        for kind in ("feature_csv", "cluster_csv"):
            path = os.path.abspath(record[kind])
            stat = os.stat(path)
            sources.append((record["wsi"], kind, path, stat.st_size, stat.st_mtime_ns))
    return {
        "version": 1,
        "parameters": parameters,
        "splits": {name: sorted(ids) for name, ids in splits.items()},
        "sources": sources,
    }


def _validate_coord_map(mapping, cases, num_clusters, split_name):
    if not isinstance(mapping, dict) or set(mapping) != cases:
        raise ValueError(f"{split_name} coordinate-map WSI IDs differ from the current split")
    for sid, coordinates in mapping.items():
        if not isinstance(coordinates, dict) or not coordinates:
            raise ValueError(f"{split_name} WSI {sid}: coordinate map is empty or invalid")
        for xy, label in coordinates.items():
            if (not isinstance(xy, tuple) or len(xy) != 2
                    or any(not isinstance(v, (int, np.integer)) for v in xy)
                    or not isinstance(label, (int, np.integer))
                    or not 0 <= label < num_clusters):
                raise ValueError(f"{split_name} WSI {sid}: invalid coordinate or cluster ID")


# ========================
# 1. Landmark-based spectral clustering
# ========================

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


# ========================
# 2. Fold-specific clustering entry point
# ========================

def run_fold_clustering(args):

    root_dir = args.cluster_root
    train_cases, val_cases, test_cases = read_split_cases(args)
    splits = {"train": train_cases, "val": val_cases, "test": test_cases}
    all_cases = train_cases | val_cases | test_cases
    wsi_files = find_wsi_feature_and_cluster_files(root_dir, all_cases)
    metadata = _cache_metadata(args, splits, wsi_files)

    global_res_dir = os.path.join(root_dir, f"val_{args.num_clusters}/global_clustering_fold_{args.k}")
    coord_pkl_train_path = os.path.join(global_res_dir, "coord_to_global_cluster_train.pkl")
    coord_pkl_val_path = os.path.join(global_res_dir, "coord_to_global_cluster_val.pkl")
    coord_pkl_test_path = os.path.join(global_res_dir, "coord_to_global_cluster_test.pkl")
    model_pkl_path = os.path.join(global_res_dir, "global_cluster_model_train_only.pkl")
    map_paths = (coord_pkl_train_path, coord_pkl_val_path, coord_pkl_test_path)
    cache_paths = [model_pkl_path, *map_paths]
    present = [os.path.exists(path) for path in cache_paths]

    if not any(present) and os.path.isdir(global_res_dir) and os.listdir(global_res_dir):
        raise RuntimeError(f"Clustering output exists without a complete cache: {global_res_dir}")
    if any(present):
        if not all(present):
            raise RuntimeError(
                f"Incomplete clustering cache: {global_res_dir}. Preserve the existing files "
                "and use a separate cluster_root for a fresh run."
            )
        try:
            with open(model_pkl_path, "rb") as handle:
                saved = pickle.load(handle)
            if (saved.get("fit_scope") != "train_only" or saved.get("fold") != int(args.k)
                    or saved.get("cache_metadata") != metadata):
                raise ValueError("legacy cache or changed split, parameters, or local CSV files")
            if not saved["lsc"].is_fitted or saved["lsc"].k != args.num_clusters:
                raise ValueError("saved clustering model does not match the requested vocabulary")
            for (name, cases), path in zip(splits.items(), map_paths):
                with open(path, "rb") as handle:
                    mapping = pickle.load(handle)
                _validate_coord_map(mapping, cases, args.num_clusters, name)
        except Exception as error:
            raise RuntimeError(
                f"Cannot reuse clustering cache at {global_res_dir}: {error}. "
                "Use the original matching inputs, or a separate cluster_root for a fresh run; "
                "do not mix regenerated cluster IDs with an existing checkpoint."
            ) from error
        logging.info("[Clustering] Fold-%s: reusing verified TRAIN-only vocabulary", args.k)
        args.coord_pkl_train_path, args.coord_pkl_val_path, args.coord_pkl_test_path = map_paths
        if not getattr(args, "coord_pkl_path", ""):
            args.coord_pkl_path = coord_pkl_train_path
        return

    if getattr(args, "phase", "train") != "train":
        raise FileNotFoundError(
            f"No matching training vocabulary at {global_res_dir}. "
            "Validation/test must reuse the cluster maps produced during training."
        )
    os.makedirs(global_res_dir, exist_ok=True)
    logging.info("[Clustering] Fold-%s: fit on TRAIN only under %s", args.k, global_res_dir)
    logging.info("[Clustering] train=%d, val=%d, test=%d", len(train_cases), len(val_cases), len(test_cases))

    centers_train, meta_train = [], []
    centers_val, meta_val = [], []
    centers_test, meta_test = [], []
    feature_dimension = None
    feature_schema = None

    for rec in tqdm(wsi_files, desc="[Clustering] Collect local cluster centers"):
        wsi_id = str(rec["wsi"])
        if wsi_id not in all_cases:
            continue

        feature_csv = rec["feature_csv"]
        cluster_csv = rec["cluster_csv"]

        df_feat = pd.read_csv(feature_csv)
        df_clu = pd.read_csv(cluster_csv)
        if ("File_Path" not in df_feat.columns or "File_Path" not in df_clu.columns
                or "Cluster" not in df_clu.columns):
            raise ValueError(f"WSI {wsi_id}: expected feature File_Path and assignment File_Path, Cluster columns")
        if df_feat.empty or df_clu.empty:
            raise ValueError(f"WSI {wsi_id}: local feature/assignment CSV is empty")
        for name, table in (("features", df_feat), ("assignments", df_clu)):
            paths = table["File_Path"]
            if paths.isna().any() or paths.astype(str).str.strip().eq("").any() or paths.duplicated().any():
                raise ValueError(f"WSI {wsi_id}: {name} has empty or duplicate File_Path values")
        if set(df_feat["File_Path"]) != set(df_clu["File_Path"]):
            raise ValueError(f"WSI {wsi_id}: feature and assignment File_Path sets differ")
        if set(df_clu.columns) != {"File_Path", "Cluster"}:
            raise ValueError(f"WSI {wsi_id}: assignment CSV must contain only File_Path and Cluster")
        local_ids = pd.to_numeric(df_clu["Cluster"], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(local_ids).all() or (local_ids < 0).any() or (local_ids != np.floor(local_ids)).any():
            raise ValueError(f"WSI {wsi_id}: local Cluster IDs must be nonnegative integers")
        feature_cols = [column for column in df_feat.columns if column != "File_Path"]
        if feature_schema is None:
            feature_schema = feature_cols
        elif feature_cols != feature_schema:
            raise ValueError(f"WSI {wsi_id}: ordered feature columns differ across local CSVs")
        features = df_feat[feature_cols].to_numpy(dtype=np.float32)
        if not feature_cols or not np.isfinite(features).all():
            raise ValueError(f"WSI {wsi_id}: feature columns must be finite numeric values")
        if feature_dimension is None:
            feature_dimension = features.shape[1]
        elif features.shape[1] != feature_dimension:
            raise ValueError(f"WSI {wsi_id}: feature dimension differs across local CSVs")
        coordinates = [parse_xy_from_filepath(path) for path in df_clu["File_Path"]]
        if any(xy is None for xy in coordinates) or len(set(coordinates)) != len(coordinates):
            raise ValueError(f"WSI {wsi_id}: patch coordinates are invalid or duplicated")
        df = pd.merge(df_clu, df_feat, on="File_Path", how="inner", validate="one_to_one")

        for local_c, g in df.groupby("Cluster"):
            local_c = int(local_c)
            g_feats = g[feature_cols].values.astype(np.float32)
            if g_feats.shape[0] == 0:
                continue

            center_vec = g_feats.mean(axis=0)
            cluster_size = int(g_feats.shape[0])
            center_idx = int(g.index[0])

            meta = {
                "wsi": wsi_id,
                "local_cluster": local_c,
                "size": cluster_size,
                "center_idx": center_idx,
            }

            if wsi_id in train_cases:
                centers_train.append(center_vec)
                meta_train.append(meta)
            elif wsi_id in val_cases:
                centers_val.append(center_vec)
                meta_val.append(meta)
            elif wsi_id in test_cases:
                centers_test.append(center_vec)
                meta_test.append(meta)

    if len(centers_train) == 0:
        raise RuntimeError("[Clustering] No TRAIN local centers collected.")
    if len(centers_val) == 0:
        raise RuntimeError("[Clustering] No VAL local centers collected.")
    if len(centers_test) == 0:
        raise RuntimeError("[Clustering] No TEST local centers collected.")

    X_train = np.vstack(centers_train)
    logging.info(
        f"[Clustering] TRAIN-only local centers: {X_train.shape[0]}, feat_dim={X_train.shape[1]}"
    )

    global_pca_dim = getattr(args, "global_pca_dim", 32)

    # ----- FIT preprocessing on TRAIN only -----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    if X_train_scaled.shape[1] > global_pca_dim:
        logging.info(f"[Clustering] PCA(TRAIN fit): {X_train_scaled.shape[1]} -> {global_pca_dim}")
        pca = PCA(n_components=global_pca_dim, random_state=args.seed)
        X_train_pca = pca.fit_transform(X_train_scaled)
    else:
        logging.info(f"[Clustering] feat_dim <= global_pca_dim={global_pca_dim}; skipping PCA")
        pca = None
        X_train_pca = X_train_scaled

    # ----- Size-aware replication: TRAIN only -----
    center_weight_mode = getattr(args, "center_weight_mode", "sqrt")
    center_weight_alpha = getattr(args, "center_weight_alpha", 0.5)
    center_weight_base_rep = getattr(args, "center_weight_base_rep", 1)
    center_weight_max_rep = getattr(args, "center_weight_max_rep", 10)
    center_weight_max_total = getattr(args, "center_weight_max_total", 200000)

    sizes_train = np.array([m["size"] for m in meta_train], dtype=np.float64)
    rep = _compute_replication_factors(
        sizes_train,
        mode=center_weight_mode,
        alpha=center_weight_alpha,
        base_rep=center_weight_base_rep,
        max_rep=center_weight_max_rep,
        min_rep=1,
        max_total_rep=center_weight_max_total,
    )

    if center_weight_mode.lower() != "none":
        logging.info(
            f"[Clustering] Size-aware weighting enabled on TRAIN only: mode={center_weight_mode}, "
            f"alpha={center_weight_alpha}, base_rep={center_weight_base_rep}, "
            f"max_rep={center_weight_max_rep}, total_rep={int(rep.sum())}, orig={len(meta_train)}"
        )
    else:
        logging.info("[Clustering] Size-aware weighting disabled (mode=none).")

    rep_to_orig = np.repeat(np.arange(X_train_pca.shape[0], dtype=np.int64), rep)
    X_train_pca_rep = X_train_pca[rep_to_orig]

    k_global = args.num_clusters
    p_landmarks = getattr(args, "p_landmarks", 128)
    r_neighbors = getattr(args, "r_neighbors", 5)
    lsc_mode = getattr(args, "lsc_mode", "random")

    logging.info(
        f"[Clustering] LSC TRAIN fit: K={k_global}, p={p_landmarks}, r={r_neighbors}, mode={lsc_mode}"
    )

    lsc = LSCModel(
        k=k_global,
        p=p_landmarks,
        r=r_neighbors,
        mode=lsc_mode,
        random_state=args.seed,
        max_iter=100,
        n_init=10,
    )

    train_labels_rep = lsc.fit(X_train_pca_rep)
    train_labels = _majority_vote_labels(
        rep_labels=train_labels_rep,
        rep_to_orig=rep_to_orig,
        n_orig=len(meta_train),
    )
    for i, lab in enumerate(train_labels):
        meta_train[i]["global_cluster"] = int(lab)

    model_state = {
        "fit_scope": "train_only",
        "fold": int(args.k),
        "cache_metadata": metadata,
        "scaler": scaler,
        "pca": pca,
        "lsc": lsc,
        "weighting": {
            "center_weight_mode": center_weight_mode,
            "center_weight_alpha": center_weight_alpha,
            "center_weight_base_rep": center_weight_base_rep,
            "center_weight_max_rep": center_weight_max_rep,
            "center_weight_max_total": center_weight_max_total,
        },
    }
    with open(model_pkl_path, "wb") as f:
        pickle.dump(model_state, f)
    logging.info(f"[Clustering] Saved TRAIN-only global clustering model to: {model_pkl_path}")

    def assign_heldout(centers, meta, split_name):
        if len(centers) == 0:
            logging.info(f"[Clustering] No {split_name} local centers to assign.")
            return

        X = np.vstack(centers).astype(np.float64)
        X_scaled = scaler.transform(X)
        X_pca = pca.transform(X_scaled) if pca is not None else X_scaled
        labels = lsc.predict(X_pca)
        for i, lab in enumerate(labels):
            meta[i]["global_cluster"] = int(lab)
        logging.info(
            f"[Clustering] Assigned frozen TRAIN vocabulary to {len(centers)} {split_name} local centers."
        )

    # VAL and TEST are held-out mappings only; they never refit scaler/PCA/LSC.
    assign_heldout(centers_val, meta_val, "VAL")
    assign_heldout(centers_test, meta_test, "TEST")

    meta_records = meta_train + meta_val + meta_test
    df_local = pd.DataFrame(meta_records)[
        ["wsi", "local_cluster", "size", "center_idx", "global_cluster"]
    ]
    local_csv_path = os.path.join(global_res_dir, "local_cluster_to_global_train_val_test.csv")
    df_local.to_csv(local_csv_path, index=False)
    logging.info(
        f"[Clustering] Saved local_cluster_to_global to: {local_csv_path}, shape={df_local.shape}"
    )

    logging.info("[Clustering] Building patch_to_global_cluster.csv for this fold only ...")

    local2global = {}
    for _, row in df_local.iterrows():
        key = (str(row["wsi"]), int(row["local_cluster"]))
        local2global[key] = int(row["global_cluster"])

    patch_records = []
    for rec in tqdm(wsi_files, desc="[Clustering] Build patch->global mapping"):
        wsi_id = str(rec["wsi"])
        if wsi_id not in all_cases:
            continue

        cluster_csv = rec["cluster_csv"]
        df_clu = pd.read_csv(cluster_csv)
        for _, row in df_clu.iterrows():
            fp = row["File_Path"]
            lc = int(row["Cluster"])
            key = (wsi_id, lc)
            gc = local2global[key]

            patch_records.append({
                "wsi": wsi_id,
                "File_Path": fp,
                "local_cluster": lc,
                "global_cluster": gc,
            })

    df_patch = pd.DataFrame(patch_records)
    patch_csv_path = os.path.join(global_res_dir, "patch_to_global_cluster_train_val_test.csv")
    df_patch.to_csv(patch_csv_path, index=False)
    logging.info(
        f"[Clustering] Saved patch_to_global_cluster to: {patch_csv_path}, shape={df_patch.shape}"
    )

    logging.info("[Clustering] Building separate WSI-aware TRAIN / VAL / TEST coord maps ...")

    coord_maps = {
        "train": {},
        "val": {},
        "test": {},
    }

    for _, row in df_patch.iterrows():
        wsi = str(row["wsi"])
        fp = row["File_Path"]
        gc = int(row["global_cluster"])

        xy = parse_xy_from_filepath(fp)
        if xy is None:
            raise ValueError(f"WSI {wsi}: cannot parse patch coordinates from {fp}")
        xy_key = (int(xy[0]), int(xy[1]))

        if wsi in train_cases:
            split_name = "train"
        elif wsi in val_cases:
            split_name = "val"
        elif wsi in test_cases:
            split_name = "test"
        else:
            continue

        coord_maps[split_name].setdefault(wsi, {})[xy_key] = gc

    for split_name, path in (
        ("train", coord_pkl_train_path),
        ("val", coord_pkl_val_path),
        ("test", coord_pkl_test_path),
    ):
        _validate_coord_map(coord_maps[split_name], splits[split_name], args.num_clusters, split_name)
        with open(path, "wb") as f:
            pickle.dump(coord_maps[split_name], f)
        logging.info(
            f"[Clustering] Saved {split_name.upper()} coord map to: {path}, "
            f"n_wsi={len(coord_maps[split_name])}, "
            f"total_coords={sum(len(v) for v in coord_maps[split_name].values())}"
        )

    args.coord_pkl_train_path = coord_pkl_train_path
    args.coord_pkl_val_path = coord_pkl_val_path
    args.coord_pkl_test_path = coord_pkl_test_path
    args.coord_pkl_path = coord_pkl_train_path

