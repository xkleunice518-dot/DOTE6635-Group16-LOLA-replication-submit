import argparse
from pathlib import Path
import pandas as pd

KEYS = ["test_id", "headline"]

def make_unique(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    # normalize
    df = df.copy()
    df["headline"] = df["headline"].astype(str).str.strip()
    df["test_id"] = pd.to_numeric(df["test_id"], errors="coerce")
    if df["test_id"].isna().any():
        bad = df[df["test_id"].isna()].head(10)
        raise SystemExit(f"[{kind}] some test_id could not be parsed:\n{bad}")
    df["test_id"] = df["test_id"].astype(int)

    n_before = len(df)
    n_unique = df.drop_duplicates(KEYS).shape[0]
    n_dup = n_before - n_unique

    # aggregate duplicates deterministically
    agg = {}
    for c in df.columns:
        if c in KEYS:
            continue
        if pd.api.types.is_bool_dtype(df[c]):
            agg[c] = "max"
        elif pd.api.types.is_numeric_dtype(df[c]):
            if c in ("clicks", "impressions"):
                agg[c] = "sum"
            elif c.lower() in ("winner", "first_place"):
                agg[c] = "max"
            else:
                agg[c] = "mean"
        else:
            agg[c] = "first"

    out = df.groupby(KEYS, as_index=False).agg(agg)

    # recompute CTR if possible
    if "clicks" in out.columns and "impressions" in out.columns:
        out["CTR"] = out["clicks"] / out["impressions"].where(out["impressions"] != 0, pd.NA)

    assert not out.duplicated(KEYS).any()
    print(f"[{kind}] rows: {n_before} -> {len(out)} (dup rows removed via aggregation: {n_dup})")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--pred_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    test_path = Path(args.test_csv)
    pred_path = Path(args.pred_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(test_path)
    pred_df = pd.read_csv(pred_path)

    test_u = make_unique(test_df, "test")
    pred_u = make_unique(pred_df, "pred")

    test_u_path = out_dir / "test_unique.csv"
    pred_u_path = out_dir / "predictions_test_unique.csv"
    test_u.to_csv(test_u_path, index=False)
    pred_u.to_csv(pred_u_path, index=False)

    print("wrote:", test_u_path)
    print("wrote:", pred_u_path)

if __name__ == "__main__":
    main()
