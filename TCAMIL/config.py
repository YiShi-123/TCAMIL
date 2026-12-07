"""Paths and experiment settings. Edit this file before running the root scripts.
Paths are relative to the repository root, or may be absolute paths.
"""

SOURCE = {
    "cluster_root": "data/gansu/local",
    "feature_dir": "data/gansu/prediction",
    "label_csv": "data/gansu/labels.csv",
    "split_dir": "data/gansu/splits",
}

EXTERNAL = {
    "cluster_root": "data/surgen/local",
    "feature_dir": "data/surgen/prediction",
    "label_csv": "data/surgen/labels.csv",
    "external_output": "runs/surgen",
}

# Set all_folds=False and k=0..9 for a single fold.
EXPERIMENT = {
    "output_dir": "runs/gansu",
    "all_folds": True,
    "fold": 10,
    "k": 0,
    "device": "auto",
    "seed": 1,
}

TRAINING = {
    # Morphology and prediction feature dimensions
    "feature_dim": 1536,
    "morph_dim": 512,
    "num_clusters": 14,
    "global_pca_dim": 32,
    "p_landmarks": 128,
    "r_neighbors": 5,
    "lsc_mode": "random",
    "center_weight_mode": "sqrt",
    "center_weight_alpha": 0.5,
    "center_weight_base_rep": 1,
    "center_weight_max_rep": 10,
    "center_weight_max_total": 200000,
    # Hierarchical MIL and optimization
    "cluster_emb_dim": 8,
    "n_epochs": 50,
    "lr": 0.0005,
    "wd": 0.0001,
    "label_smoothing": 0.05,
    "slide_dropout": 0.3,
    # Paper mode: retain 30%; historical alternative: legacy_cap (300 tiles).
    "sampling": "paper",
    "patch_fraction": 0.30,
    "max_patches_per_cluster": 300,
}
