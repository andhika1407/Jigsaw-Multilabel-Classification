import os
import json
import pandas as pd
import numpy as np
from typing import Tuple, Dict

from .config import DATA_DIR, LABEL_COLS, VAL_SPLIT_RATIO, SEED
from .download_data import download_file_stream

def load_train_data() -> pd.DataFrame:
    """
    Loads raw train.csv.
    """
    path = os.path.join(DATA_DIR, "train.csv")
    if not os.path.exists(path):
        download_file_stream("train.csv")
    df = pd.read_csv(path)

    # Filter data yang LABEL_COLS nya 0 semua agar tidak terpilih
    mask = df[LABEL_COLS].sum(axis=1) > 0
    df = df[mask].reset_index(drop=True)

    return df

def load_test_data() -> pd.DataFrame:
    """
    Loads test.csv and merges with test_labels.csv by 'id'.
    Discards rows where label values are -1 (Kaggle un-evaluated test rows).
    """
    test_path = os.path.join(DATA_DIR, "test.csv")
    test_labels_path = os.path.join(DATA_DIR, "test_labels.csv")

    if not os.path.exists(test_path):
        download_file_stream("test.csv")
    if not os.path.exists(test_labels_path):
        download_file_stream("test_labels.csv")

    df_test = pd.read_csv(test_path)
    df_labels = pd.read_csv(test_labels_path)

    # Merge comments and labels on 'id'
    df_merged = pd.merge(df_test, df_labels, on="id")

    # Filter out unscored Kaggle test rows (where labels are -1)
    unscored_mask = (df_merged[LABEL_COLS] == -1).any(axis=1)
    df_merged = df_merged[~unscored_mask].reset_index(drop=True)

    # Group and aggregate if there are duplicates by 'id'
    text_df = (
        df_merged[df_merged['comment_text'].notna()]
        .groupby('id', as_index=False)['comment_text']
        .first()
    )
    label_df = (
        df_merged.groupby('id', as_index=False)[LABEL_COLS]
        .max()
    )
    df_merged = text_df.merge(label_df, on='id', how='inner')

    # Filter: keep rows with at least one active toxic label
    mask = df_merged[LABEL_COLS].sum(axis=1) > 0
    df_merged = df_merged[mask].reset_index(drop=True)

    return df_merged

def get_train_val_split(val_ratio: float = VAL_SPLIT_RATIO, force_recreate: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Creates or loads a reproducible train/validation split using Multilabel Stratified Shuffle Split (ML-T4-01).
    Saves split indices to data/split_ids.json (ML-T4-02).
    """
    split_file = os.path.join(DATA_DIR, "split_ids.json")
    df_train_full = load_train_data()

    if os.path.exists(split_file) and not force_recreate:
        with open(split_file, "r") as f:
            split_ids = json.load(f)
        train_idx = split_ids["train_indices"]
        val_idx = split_ids["val_indices"]
        df_train = df_train_full.iloc[train_idx].reset_index(drop=True)
        df_val = df_train_full.iloc[val_idx].reset_index(drop=True)
        return df_train, df_val

    # Create stratified multi-label split
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
        msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=SEED)
        X = df_train_full["comment_text"].values
        Y = df_train_full[LABEL_COLS].values

        train_idx, val_idx = next(msss.split(X, Y))
    except ImportError:
        # Fallback if iterative-stratification is not installed
        np.random.seed(SEED)
        indices = np.random.permutation(len(df_train_full))
        val_size = int(len(df_train_full) * val_ratio)
        val_idx = indices[:val_size]
        train_idx = indices[val_size:]

    split_ids = {
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "seed": SEED,
        "val_ratio": val_ratio
    }

    with open(split_file, "w") as f:
        json.dump(split_ids, f, indent=2)

    df_train = df_train_full.iloc[train_idx].reset_index(drop=True)
    df_val = df_train_full.iloc[val_idx].reset_index(drop=True)

    return df_train, df_val