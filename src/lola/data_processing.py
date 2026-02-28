from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


RAW_FILENAMES = [
    "upworthy-archive-exploratory-packages-03.12.2020.csv",
    "upworthy-archive-confirmatory-packages-03.12.2020.csv",
    "upworthy-archive-holdout-packages-03.12.2020.csv",
]


@dataclass
class SplitResult:
    ctr_all: pd.DataFrame
    train: pd.DataFrame
    calibrate: pd.DataFrame
    test: pd.DataFrame


def load_raw_upworthy(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    missing = [fn for fn in RAW_FILENAMES if not (raw_dir / fn).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing raw CSVs in raw_dir. Expected: "
            + ", ".join(missing)
            + f" (raw_dir={raw_dir})"
        )

    dfs = []
    for fn in RAW_FILENAMES:
        dfs.append(pd.read_csv(raw_dir / fn))
    df = pd.concat(dfs, ignore_index=True)
    return df


def _filter_groups_headline_tests(group: pd.DataFrame) -> pd.DataFrame | None:
    # Keep group if it contains >=2 unique headlines. Otherwise it's likely image-only test.
    if group["headline"].nunique(dropna=True) > 1:
        return group
    return None


def preprocess_to_ctr_all(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Replicate the authors' notebook:
    - compute CTR
    - group by (clickability_test_id, eyecatcher_id)
    - keep groups with >1 unique headline
    - drop duplicates
    """
    df = df_raw.copy()

    # Type casting (match notebook)
    df["clicks"] = df["clicks"].astype(float)
    df["impressions"] = df["impressions"].astype(float)
    df["CTR"] = df["clicks"] / df["impressions"]

    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")

    # Filter headline tests (same clickability_test_id & eyecatcher_id but multiple headlines)
    # grouped = df.groupby(["clickability_test_id", "eyecatcher_id"], group_keys=False)
    # filtered = grouped.apply(_filter_groups_headline_tests)
    filtered = (
        df.groupby(["clickability_test_id", "eyecatcher_id"], group_keys=False)
          .filter(lambda g: g["headline"].nunique(dropna=True) > 1)
    )

    if filtered is None or filtered.empty:
        raise RuntimeError("Filtering produced empty dataframe. Check raw dataset columns.")

    if hasattr(filtered, "index") and getattr(filtered.index, "names", None):
        names = list(filtered.index.names)
        to_reset = [n for n in ["clickability_test_id", "eyecatcher_id"] if n in names]
        if to_reset:
            filtered = filtered.reset_index(level=to_reset)

    if filtered is None:
        raise RuntimeError("Filtering produced empty dataframe. Check raw dataset columns.")

    # Keep key columns and drop duplicates (match notebook)
    keep_cols = [
        "clickability_test_id",
        "eyecatcher_id",
        "created_at" if "created_at" in filtered.columns else None,
        "headline",
        "CTR",
        "clicks",
        "impressions",
    ]
    keep_cols = [c for c in keep_cols if c is not None]

    ctr_all = filtered[keep_cols].drop_duplicates().reset_index(drop=True)

    # Assign integer test_id (group ngroup, match notebook)
    ctr_all["test_id"] = ctr_all.groupby(["clickability_test_id", "eyecatcher_id"]).ngroup()

    return ctr_all


def split_train_calibrate_test(
    ctr_all: pd.DataFrame,
    train_ratio: float = 0.7,
    calibrate_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
    drop_headline_leakage: bool = True,
) -> SplitResult:
    """
    Group-wise split by test_id, match notebook:
    - use GroupShuffleSplit with random_state=42
    - train vs temp (calibrate+test)
    - temp split into calibrate vs test
    - remove headlines appearing in train from calibrate/test (to avoid leakage)
    """
    assert abs(train_ratio + calibrate_ratio + test_ratio - 1.0) < 1e-9

    df = ctr_all.copy()
    if "test_id" not in df.columns:
        df["test_id"] = df.groupby(["clickability_test_id", "eyecatcher_id"]).ngroup()

    # For downstream scripts we keep impressions/clicks too
    df = df[["clickability_test_id", "eyecatcher_id", "test_id", "headline", "impressions", "clicks", "CTR"]].copy()
    df["CTR"] = df["clicks"] / df["impressions"]

    gss = GroupShuffleSplit(
        n_splits=1, test_size=test_ratio + calibrate_ratio, random_state=seed
    )
    train_idx, temp_idx = next(gss.split(df, groups=df["test_id"]))
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    gss2 = GroupShuffleSplit(
        n_splits=1,
        test_size=test_ratio / (test_ratio + calibrate_ratio),
        random_state=seed,
    )
    calibrate_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["test_id"]))
    calibrate_df = temp_df.iloc[calibrate_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    # Drop leakage (match notebook)
    if drop_headline_leakage:
        train_headlines = set(train_df["headline"].dropna().unique())
        calibrate_df = calibrate_df[~calibrate_df["headline"].isin(train_headlines)].copy()
        test_df = test_df[~test_df["headline"].isin(train_headlines)].copy()

    # Sort by test_id for convenience
    train_df = train_df.sort_values(["test_id"]).reset_index(drop=True)
    calibrate_df = calibrate_df.sort_values(["test_id"]).reset_index(drop=True)
    test_df = test_df.sort_values(["test_id"]).reset_index(drop=True)

    return SplitResult(ctr_all=df, train=train_df, calibrate=calibrate_df, test=test_df)


def save_split_result(split: SplitResult, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split.ctr_all.to_csv(out_dir / "ctr-all.csv", index=False)
    split.train.to_csv(out_dir / "train.csv", index=False)
    split.calibrate.to_csv(out_dir / "calibrate.csv", index=False)
    split.test.to_csv(out_dir / "test.csv", index=False)

    # Also create the "Code Dataset" style files used in the authors' finetuning code
    code_dir = out_dir / "code_dataset"
    code_dir.mkdir(parents=True, exist_ok=True)
    split.train.to_csv(code_dir / "LoRA_CTR_train.csv", index=False)
    split.test.to_csv(code_dir / "LoRA_CTR_test.csv", index=False)
    split.calibrate.to_csv(code_dir / "LoRA_CTR_calibrate.csv", index=False)


def summarize_dataset(ctr_all: pd.DataFrame) -> dict:
    """
    Return summary stats comparable to paper:
    - number of tests
    - number of packages (rows)
    - avg headlines per test
    """
    n_tests = ctr_all["test_id"].nunique()
    n_packages = len(ctr_all)
    avg_k = ctr_all.groupby("test_id")["headline"].nunique().mean()

    total_impressions = float(ctr_all["impressions"].sum())
    total_clicks = float(ctr_all["clicks"].sum())
    avg_ctr = total_clicks / total_impressions if total_impressions > 0 else float("nan")

    return {
        "n_tests": int(n_tests),
        "n_packages": int(n_packages),
        "avg_headlines_per_test": float(avg_k),
        "total_impressions": total_impressions,
        "total_clicks": total_clicks,
        "avg_CTR": avg_ctr,
    }
