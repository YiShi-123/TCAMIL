import os
import hashlib
import logging
import pickle

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler, SequentialSampler, Dataset
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

from clustering_pipeline import normalize_id


def _is_new_coord_map_format(obj) -> bool:
    if not isinstance(obj, dict):
        return False
    if len(obj) == 0:
        return True
    any_val = next(iter(obj.values()))
    return isinstance(any_val, dict)


def _cluster_ids_for_coords(coord_map, coords, slide_id, case_id, num_clusters, wsi_aware):
    """Look up existing labels in coordinate order; require IDs in [0, K)."""
    if wsi_aware:
        if slide_id in coord_map:
            mapping = coord_map[slide_id]
        elif case_id in coord_map:
            mapping = coord_map[case_id]
        else:
            raise KeyError(
                f"No coordinate map for slide={slide_id}, case={case_id}. "
                "Check the fold-specific clustering output and slide IDs."
            )
    else:
        mapping = coord_map

    if not isinstance(mapping, dict):
        raise ValueError(f"Coordinate map for slide={slide_id} must be a dictionary.")

    def lookup(coord):
        xy = (int(coord[0]), int(coord[1]))
        if xy not in mapping:
            raise KeyError(
                f"Missing cluster label for slide={slide_id}, coordinate={xy}. "
                "The morphology and MIL features must describe the same patches."
            )
        value = mapping[xy]
        try:
            label = int(value)
            if label != float(value):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Non-integer cluster label for slide={slide_id}, coordinate={xy}: {value!r}"
            ) from exc
        return label

    cluster_ids = np.fromiter(
        (lookup(coord) for coord in coords),
        dtype=np.int64,
        count=len(coords),
    )
    invalid = (cluster_ids < 0) | (cluster_ids >= int(num_clusters))
    if np.any(invalid):
        invalid_ids = np.unique(cluster_ids[invalid]).tolist()
        raise ValueError(
            f"Invalid cluster IDs for slide={slide_id}: {invalid_ids}; "
            f"expected integers from 0 to {int(num_clusters) - 1}."
        )
    return cluster_ids


class WSIDataset(Dataset):

    def __init__(self,
                 args,
                 wsi_labels,
                 infold_cases,
                 phase=None,
                 target_cluster=None,
                 coord_pkl_path=None):
        self.args = args
        self.phase = phase
        self.target_cluster = target_cluster

        self.infold_features = []
        self.infold_labels = []
        self.infold_cluster_ids = []

        if coord_pkl_path is None:
            if not hasattr(self.args, "coord_pkl_path") or not self.args.coord_pkl_path:
                raise ValueError("WSIDataset needs coord_pkl_path (or args.coord_pkl_path).")
            coord_map_path = self.args.coord_pkl_path
        else:
            coord_map_path = coord_pkl_path

        logging.info(f"[WSIDataset-{phase}] coord map: {coord_map_path}")

        if not os.path.exists(coord_map_path):
            raise FileNotFoundError(f"coord_to_global_cluster.pkl not found: {coord_map_path}")

        with open(coord_map_path, 'rb') as f:
            self.coord_to_cluster = pickle.load(f)

        self.coord_map_is_new = _is_new_coord_map_format(self.coord_to_cluster)
        fmt = "NEW dict[wsi][(x,y)]" if self.coord_map_is_new else "OLD dict[(x,y)]"
        logging.info(f"[WSIDataset-{phase}] coord map format: {fmt}")

        for case_id, slide_id, label in wsi_labels:
            case_id = normalize_id(case_id)
            slide_id = normalize_id(slide_id)

            if case_id not in infold_cases:
                continue

            h5_path = os.path.join(args.feature_dir, f"{slide_id}.h5")
            if not os.path.exists(h5_path):
                raise FileNotFoundError(f"Missing features for slide={slide_id}: {h5_path}")

            with h5py.File(h5_path, 'r') as f:
                if "features" not in f or "coords" not in f:
                    raise ValueError(f"H5 file must contain features and coords: {h5_path}")
                feats = f['features'][:]  # (N, D)
                coords = f['coords'][:]   # (N, 2)

            if feats.ndim != 2 or feats.shape[0] == 0 or feats.shape[1] != args.feature_dim:
                raise ValueError(
                    f"Expected nonempty features [N, {args.feature_dim}] for slide={slide_id}; "
                    f"got {feats.shape}."
                )
            if coords.ndim != 2 or coords.shape[1] != 2:
                raise ValueError(f"Expected coords [N, 2] for slide={slide_id}; got {coords.shape}.")
            for name, array in (("features", feats), ("coords", coords)):
                if (not np.issubdtype(array.dtype, np.number)
                        or np.iscomplexobj(array) or not np.isfinite(array).all()):
                    raise ValueError(f"{name} must be finite real numbers for slide={slide_id}.")
            if not np.equal(coords, np.floor(coords)).all():
                raise ValueError(f"Coordinates must be integers for slide={slide_id}.")
            if feats.shape[0] != coords.shape[0]:
                raise ValueError(
                    f"Feature/coordinate count mismatch for slide={slide_id}: "
                    f"features={feats.shape[0]}, coords={coords.shape[0]}"
                )
            cluster_ids = _cluster_ids_for_coords(
                self.coord_to_cluster, coords, slide_id, case_id,
                self.args.num_clusters, self.coord_map_is_new,
            )

            # optional filter by target_cluster
            if self.target_cluster is not None:
                mask = (cluster_ids == self.target_cluster)
                if mask.sum() == 0:
                    continue
                feats = feats[mask]
                cluster_ids = cluster_ids[mask]
                if feats.shape[0] < 10:
                    continue

            feats_tensor = torch.from_numpy(feats.astype(np.float32))
            if not torch.isfinite(feats_tensor).all():
                raise ValueError(f"Features overflow float32 for slide={slide_id}.")
            cluster_ids_tensor = torch.from_numpy(cluster_ids.astype(np.int64))

            if self.phase == 'train':
                perm = torch.randperm(feats_tensor.shape[0])
                feats_tensor = feats_tensor[perm]
                cluster_ids_tensor = cluster_ids_tensor[perm]

            self.infold_features.append(feats_tensor)
            self.infold_labels.append(int(label))
            self.infold_cluster_ids.append(cluster_ids_tensor)

        logging.info("[WSIDataset-%s] Loaded %s WSIs", phase, len(self.infold_features))


    def __len__(self):
        return len(self.infold_features)

    def __getitem__(self, idx):
        feats = self.infold_features[idx]
        label = torch.tensor(self.infold_labels[idx], dtype=torch.long)
        cluster_ids = self.infold_cluster_ids[idx]
        return feats, label, cluster_ids


class TCAMILRunner:
    METRIC_NAMES = ["loss", "auc", "acc", "precision", "recall", "f1"]

    def __init__(self, args):
        self.args = args

        if args.dataset in ['Camelyon16', 'TCGA-NSCLC', 'TCGA-BRCA', 'TCGA-RCC', 'CustomDataset']:
            self.train_loader, self.val_loader, self.test_loader = self.init_data_wsi()
        else:
            raise NotImplementedError

        self.model = self.init_model()
        if self.model is None:
            raise RuntimeError("init_model() returned None.")

        print(self.model)
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total trainable parameters: {total_params / 1e6:.3f} M")

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=args.lr, weight_decay=args.wd
        )

        self.loss = torch.nn.CrossEntropyLoss(
            reduction='mean',
            label_smoothing=getattr(self.args, "label_smoothing", 0.0)
        )

        self.best_val_auc = -np.inf
        self.best_val_metrics = None
        self.best_epoch = None
        self.final_test_metrics = None
        self.ckpt_name = os.path.join(self.args.ckpt_dir, 'best_val_auc.pth')
        self.coord_map_hashes = self._coord_map_hashes()

        self.step = 0
        self.warmup_steps = 100

    def read_wsi_label(self):
        data = pd.read_csv(self.args.label_csv, dtype=str, keep_default_na=False)
        id_columns = ["ID"] if self.args.dataset == "CustomDataset" else ["case_id", "slide_id"]
        missing = set(id_columns + ["label"]).difference(data.columns)
        if missing:
            raise ValueError(f"Label CSV is missing columns {sorted(missing)}: {self.args.label_csv}")
        if data.empty:
            raise ValueError(f"Label CSV is empty: {self.args.label_csv}")
        for column in id_columns:
            data[column] = data[column].map(normalize_id)
            if data[column].eq("").any():
                raise ValueError(f"Label CSV contains an empty {column}: {self.args.label_csv}")
        slide_column = "ID" if self.args.dataset == "CustomDataset" else "slide_id"
        duplicates = data.loc[data[slide_column].duplicated(), slide_column].tolist()
        if duplicates:
            raise ValueError(f"Duplicate slide IDs in label CSV: {duplicates[:10]}")
        numeric_labels = pd.to_numeric(data["label"], errors="coerce")
        if not numeric_labels.isin([0, 1]).all():
            raise ValueError("Labels must be binary integers: 0 (wild type), 1 (KRAS mutant).")
        data["label"] = numeric_labels.astype(int)

        wsi_labels = []
        for i in range(len(data)):
            if self.args.dataset == 'CustomDataset':
                case_id = str(data.loc[i, "ID"])
                slide_id = str(data.loc[i, "ID"])
                label = int(data.loc[i, "label"])
            else:
                case_id = str(data.loc[i, "case_id"])
                slide_id = str(data.loc[i, "slide_id"])
                label = int(data.loc[i, "label"])
            wsi_labels.append([case_id, slide_id, label])
        return wsi_labels

    def read_in_fold_cases(self, fold_csv):
        data = pd.read_csv(fold_csv, dtype=str, keep_default_na=False)
        required = {"train", "val", "test"}
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(
                f"Split CSV must contain train/val/test columns. Missing: {sorted(missing)}; file={fold_csv}"
            )

        cases = []
        for column in ("train", "val", "test"):
            ids = [normalize_id(value) for value in data[column]]
            ids = [value for value in ids if value]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate IDs in {column} split: {fold_csv}")
            cases.append(ids)
        train_cases, valid_cases, test_cases = cases

        st, sv, ss = set(train_cases), set(valid_cases), set(test_cases)
        if (st & sv) or (st & ss) or (sv & ss):
            raise ValueError(
                f"Split leakage in {fold_csv}: "
                f"train∩val={len(st & sv)}, train∩test={len(st & ss)}, val∩test={len(sv & ss)}"
            )

        if len(train_cases) == 0 or len(valid_cases) == 0 or len(test_cases) == 0:
            raise ValueError(
                f"Empty split in {fold_csv}: train={len(train_cases)}, "
                f"val={len(valid_cases)}, test={len(test_cases)}"
            )

        return train_cases, valid_cases, test_cases

    def make_weights_for_balanced_classes_split(self, data_set):
        N = float(len(data_set))
        classes = {}
        for label in data_set.infold_labels:
            classes[label] = classes.get(label, 0) + 1

        weight = [0.0] * int(N)
        for idx in range(len(data_set)):
            y = data_set.infold_labels[idx]
            weight[idx] = N / classes[y]
        return torch.DoubleTensor(weight)

    def init_data_wsi(self):
        wsi_labels = self.read_wsi_label()
        split_csv = os.path.join(self.args.split_dir, f'splits_{self.args.k}.csv')

        train_cases, valid_cases, test_cases = self.read_in_fold_cases(split_csv)
        known_cases = {case_id for case_id, _, _ in wsi_labels}
        requested_cases = set(train_cases) | set(valid_cases) | set(test_cases)
        missing_cases = requested_cases - known_cases
        if missing_cases:
            raise ValueError(f"Split IDs missing from label CSV: {sorted(missing_cases)[:10]}")

        coord_pkl_train = getattr(
            self.args, "coord_pkl_train_path", getattr(self.args, "coord_pkl_path", None)
        )
        coord_pkl_val = getattr(
            self.args, "coord_pkl_val_path", getattr(self.args, "coord_pkl_path", None)
        )
        coord_pkl_test = getattr(
            self.args, "coord_pkl_test_path", getattr(self.args, "coord_pkl_path", None)
        )

        train_set = WSIDataset(
            self.args, wsi_labels, train_cases, phase='train',
            target_cluster=None, coord_pkl_path=coord_pkl_train
        )
        val_set = WSIDataset(
            self.args, wsi_labels, valid_cases, phase='val',
            target_cluster=None, coord_pkl_path=coord_pkl_val
        )
        test_set = WSIDataset(
            self.args, wsi_labels, test_cases, phase='test',
            target_cluster=None, coord_pkl_path=coord_pkl_test
        )

        if len(train_set) == 0:
            raise ValueError("Train set is empty. Check case_id matching or feature paths.")
        if len(val_set) == 0:
            raise ValueError("Validation set is empty. Check case_id matching or feature paths.")
        if len(test_set) == 0:
            raise ValueError("Test set is empty. Check case_id matching or feature paths.")

        logging.info(
            f"[Fold {self.args.k}] loaded WSI bags: "
            f"train={len(train_set)}, val={len(val_set)}, test={len(test_set)}"
        )

        weights = self.make_weights_for_balanced_classes_split(train_set)
        train_loader = DataLoader(
            train_set,
            batch_size=1,
            sampler=WeightedRandomSampler(weights, len(weights), replacement=True),
        )
        val_loader = DataLoader(
            val_set, batch_size=1, sampler=SequentialSampler(val_set)
        )
        test_loader = DataLoader(
            test_set, batch_size=1, sampler=SequentialSampler(test_set)
        )
        return train_loader, val_loader, test_loader

    def init_model(self):
        from models.tcamil import TCAMIL

        mppc = getattr(self.args, "max_patches_per_cluster", None)
        if mppc is not None and mppc <= 0:
            mppc = None

        model = TCAMIL(
            I=self.args.feature_dim,
            num_clusters=self.args.num_clusters,
            n_classes=self.args.n_classes,
            dropout=True,

            cluster_emb_dim=getattr(self.args, "cluster_emb_dim", 8),
            use_cluster_emb=bool(getattr(self.args, "use_cluster_emb", True)),
            max_patches_per_cluster=mppc,
            slide_dropout=getattr(self.args, "slide_dropout", 0.0),
        ).to(self.args.device)
        return model

    def _coord_map_hashes(self):
        """Bind checkpoints to the exact fold-specific labels used by the model."""
        hashes = {}
        for split in ("train", "val", "test"):
            path = getattr(
                self.args, f"coord_pkl_{split}_path", getattr(self.args, "coord_pkl_path", None)
            )
            if not path:
                raise ValueError(f"No coordinate-map path configured for {split}.")
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            hashes[split] = digest.hexdigest()
        return hashes

    def _model_config(self):
        return {
            "feature_dim": int(self.args.feature_dim),
            "num_clusters": int(self.args.num_clusters),
            "n_classes": int(self.args.n_classes),
            "cluster_emb_dim": int(getattr(self.args, "cluster_emb_dim", 8)),
            "use_cluster_emb": bool(getattr(self.args, "use_cluster_emb", True)),
            "slide_dropout": float(getattr(self.args, "slide_dropout", 0.0)),
        }

    def _save_best_checkpoint(self, epoch, val_metrics):
        checkpoint = {
            "epoch": int(epoch),
            "best_val_auc": float(val_metrics[1]),
            "val_metrics": [float(x) for x in val_metrics],
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "coord_map_sha256": self.coord_map_hashes,
            "model_config": self._model_config(),
        }
        torch.save(checkpoint, self.ckpt_name)
        logging.info(
            f"[Fold {self.args.k}] SAVE BEST: epoch={epoch}, "
            f"val_auc={val_metrics[1]:.6f} -> {self.ckpt_name}"
        )

    def _load_best_checkpoint(self):
        if not os.path.exists(self.ckpt_name):
            raise FileNotFoundError(f"Checkpoint not found: {self.ckpt_name}")

        checkpoint = torch.load(self.ckpt_name, map_location=self.args.device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            if "coord_map_sha256" in checkpoint and "model_config" in checkpoint:
                if checkpoint["coord_map_sha256"] != self._coord_map_hashes():
                    raise ValueError(
                        "Checkpoint coordinate maps do not match this run. "
                        "Use the original fold-specific maps; raw cluster IDs cannot be interchanged."
                    )
                if checkpoint["model_config"] != self._model_config():
                    raise ValueError("Checkpoint model configuration differs from the requested configuration.")
            else:
                logging.warning(
                    "Legacy checkpoint has no map/config provenance. "
                    "Its pairing with the current fold-specific cluster IDs cannot be verified."
                )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.best_epoch = checkpoint.get("epoch", self.best_epoch)
            self.best_val_auc = checkpoint.get("best_val_auc", self.best_val_auc)
            self.best_val_metrics = checkpoint.get("val_metrics", self.best_val_metrics)
            return checkpoint

        logging.warning(
            "Loading a legacy raw state dict without map/config provenance. "
            "Its pairing with the current fold-specific cluster IDs cannot be verified."
        )
        self.model.load_state_dict(checkpoint)
        return {"model_state_dict": checkpoint}

    def train(self):
        history = []

        for epoch in range(1, self.args.n_epochs + 1):
            self.model.train()
            train_loss_sum = 0.0
            train_batches = 0

            for fea, label, cluster_ids in tqdm(
                self.train_loader, desc=f"Fold {self.args.k} Train E{epoch}"
            ):
                self.step += 1
                fea = fea.to(self.args.device)
                label = label.to(self.args.device)
                cluster_ids = cluster_ids.to(self.args.device)

                self.optimizer.zero_grad()

                if self.step < self.warmup_steps:
                    lr_scale = self.step / self.warmup_steps
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = lr_scale * self.args.lr
                elif self.step == self.warmup_steps:
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = self.args.lr

                loss = self.train_inference(fea, label, cluster_ids)
                if torch.isnan(loss):
                    logging.warning(
                        f"[Fold {self.args.k}] NaN train loss at epoch={epoch}; skip batch."
                    )
                    continue

                train_loss_sum += loss.item()
                train_batches += 1
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            if train_batches == 0:
                raise RuntimeError(f"Fold {self.args.k} epoch {epoch}: no valid training batches.")
            avg_train_loss = train_loss_sum / train_batches

            val_metrics = self.evaluate_loader(self.val_loader, split_name='val')
            val_loss, val_auc, val_acc, val_precision, val_recall, val_f1 = val_metrics

            history.append({
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": val_loss,
                "val_auc": val_auc,
                "val_acc": val_acc,
                "val_precision": val_precision,
                "val_recall": val_recall,
                "val_f1": val_f1,
            })

            logging.info(
                f"[Fold {self.args.k}] Epoch {epoch:03d}/{self.args.n_epochs}: "
                f"train_loss={avg_train_loss:.6f}, val_loss={val_loss:.6f}, "
                f"val_auc={val_auc:.6f}, val_acc={val_acc:.6f}, val_f1={val_f1:.6f}"
            )

            if np.isfinite(val_auc) and val_auc > self.best_val_auc:
                self.best_val_auc = float(val_auc)
                self.best_val_metrics = [float(x) for x in val_metrics]
                self.best_epoch = int(epoch)
                self._save_best_checkpoint(epoch, val_metrics)

        history_path = os.path.join(
            self.args.log_dir, f"epoch_history_fold{self.args.k}.csv"
        )
        pd.DataFrame(history).to_csv(history_path, index=False)
        logging.info(f"[Fold {self.args.k}] Saved epoch history: {history_path}")

        if self.best_epoch is None:
            raise RuntimeError(
                f"Fold {self.args.k}: no checkpoint was selected because validation AUC was never finite. "
                "Check that the validation split contains both classes."
            )

        self._load_best_checkpoint()
        self.final_test_metrics = [
            float(x) for x in self.evaluate_loader(self.test_loader, split_name='test')
        ]

        logging.info(
            f"[Fold {self.args.k}] FINAL: best_epoch={self.best_epoch}, "
            f"best_val_auc={self.best_val_auc:.6f}, test_auc={self.final_test_metrics[1]:.6f}"
        )

        return {
            "best_epoch": int(self.best_epoch),
            "best_val_metrics": [float(x) for x in self.best_val_metrics],
            "test_metrics": self.final_test_metrics,
            "checkpoint": self.ckpt_name,
        }

    def evaluate_loader(self, loader, split_name='val'):
        if loader is None or len(loader) == 0:
            raise ValueError(f"{split_name} loader is empty.")

        loss_sum = 0.0
        n_batches = 0

        has_mppc = hasattr(self.model, "max_patches_per_cluster")
        old_mppc = None
        if has_mppc:
            old_mppc = self.model.max_patches_per_cluster
            self.model.max_patches_per_cluster = None

        self.model.eval()
        labels, probs = [], []

        try:
            with torch.no_grad():
                for fea, label, cluster_ids in tqdm(
                    loader, desc=f"Fold {self.args.k} {split_name.upper()}"
                ):
                    fea = fea.to(self.args.device)
                    label = label.to(self.args.device)
                    cluster_ids = cluster_ids.to(self.args.device)

                    loss, y_prob = self.test_inference(fea, label, cluster_ids)
                    labels.append(label.detach().cpu().numpy())
                    probs.append(y_prob.detach().cpu().numpy())
                    loss_sum += loss.item()
                    n_batches += 1
        finally:
            if has_mppc:
                self.model.max_patches_per_cluster = old_mppc

        if n_batches == 0:
            raise RuntimeError(f"No samples evaluated for split={split_name}.")

        avg_loss = loss_sum / n_batches
        labels = np.concatenate(labels, axis=0)
        probs = np.concatenate(probs, axis=0)

        auc = self.cal_AUC(probs, labels, self.args.n_classes)
        acc, precision, recall, f1 = self.cal_ACC(probs, labels, self.args.n_classes)

        return avg_loss, auc, acc, precision, recall, f1

    def evaluate_on_val(self, epoch=None):
        return self.evaluate_loader(self.val_loader, split_name='val')

    def evaluate_on_test(self, epoch=None):
        return self.evaluate_loader(self.test_loader, split_name='test')

    def validate(self):
        self._load_best_checkpoint()
        return self.evaluate_loader(self.val_loader, split_name='val')

    def test(self):
        self._load_best_checkpoint()
        self.model.eval()
        return self.evaluate_loader(self.test_loader, split_name='test')

    def train_inference(self, fea, label, cluster_ids):
        bag_logit = self.model(fea, cluster_ids)
        loss = self.loss(bag_logit, label)
        return loss

    def test_inference(self, fea, label, cluster_ids):
        bag_logit = self.model(fea, cluster_ids)
        loss = self.loss(bag_logit, label)
        y_prob = F.softmax(bag_logit, dim=1)
        return loss, y_prob

    def cal_AUC(self, probs, labels, nclasses):
        try:
            if nclasses == 2:
                return float(roc_auc_score(labels, probs[:, 1]))
            return float(roc_auc_score(labels, probs, multi_class='ovr'))
        except ValueError as e:
            logging.warning(f"AUC is undefined for this split: {e}")
            return float('nan')

    def cal_ACC(self, probs, labels, nclasses):
        pred_hat = np.argmax(probs, 1)
        labels = labels.astype(np.int32)

        acc = accuracy_score(labels, pred_hat)
        if nclasses == 2:
            precision = precision_score(labels, pred_hat, average='binary', zero_division=0)
            recall = recall_score(labels, pred_hat, average='binary', zero_division=0)
            f1 = f1_score(labels, pred_hat, average='binary', zero_division=0)
        else:
            precision = precision_score(labels, pred_hat, average='macro', zero_division=0)
            recall = recall_score(labels, pred_hat, average='macro', zero_division=0)
            f1 = f1_score(labels, pred_hat, average='macro', zero_division=0)

        return float(acc), float(precision), float(recall), float(f1)


