"""Non-destructive data preprocessing helpers for modeling copies."""

import pandas as pd


def apply_preprocessing(df: pd.DataFrame, preprocessing_config: dict) -> tuple[pd.DataFrame, dict]:
    """Apply configured preprocessing to a modeling copy without modifying the original file."""
    work_df = df.copy()
    excluded = [c for c in preprocessing_config.get("excluded_columns", []) if c in work_df.columns]
    if excluded:
        work_df = work_df.drop(columns=excluded)

    strategy = preprocessing_config.get("missing_strategy", "keep")
    rows_before = len(work_df)
    if strategy == "drop_rows":
        work_df = work_df.dropna().reset_index(drop=True)
    elif strategy == "impute_median_mode":
        for col in work_df.columns:
            if work_df[col].isna().any():
                if pd.api.types.is_numeric_dtype(work_df[col]):
                    work_df[col] = work_df[col].fillna(work_df[col].median())
                else:
                    mode_vals = work_df[col].mode(dropna=True)
                    work_df[col] = work_df[col].fillna(mode_vals.iloc[0] if len(mode_vals) else "UNKNOWN")

    decisions = {
        "missing_strategy": strategy,
        "excluded_columns": excluded,
        "rows_before_preprocessing": rows_before,
        "rows_after_preprocessing": len(work_df),
    }
    return work_df, decisions


_apply_preprocessing = apply_preprocessing
