"""Non-destructive data preprocessing helpers for modeling copies.

Supports:
- Missing-value strategies (keep / drop_rows / impute_median_mode)
- Column exclusion
- Outlier treatment (retain / remove_rows / cap) per column
- Category standardisation (accepted user-reviewed mappings)

All operations are applied to a working copy; the original uploaded file is never modified.
Every operation is recorded in the returned decisions dict for reproducibility.
"""

import pandas as pd


def apply_preprocessing(df: pd.DataFrame, preprocessing_config: dict) -> tuple[pd.DataFrame, dict]:
    """Apply configured preprocessing to a single DataFrame without modifying the original file.

    Handles: excluded_columns, missing_strategy, outlier_treatments, category_standardisations.
    Returns (processed_df, decisions_dict).
    """
    work_df = df.copy()
    decisions: dict = {}

    # 1. Column exclusion
    excluded = [c for c in preprocessing_config.get("excluded_columns", []) if c in work_df.columns]
    if excluded:
        work_df = work_df.drop(columns=excluded)
    decisions["excluded_columns"] = excluded

    # 2. Category standardisation — apply accepted mappings before imputation
    cat_std = preprocessing_config.get("category_standardisations", [])
    std_applied: list[dict] = []
    for rule in cat_std:
        col = rule.get("column")
        mapping = rule.get("mapping", {})  # {original_value: canonical_value}
        if not col or col not in work_df.columns or not mapping:
            continue
        before_counts = work_df[col].value_counts().to_dict()
        work_df[col] = work_df[col].map(lambda v, m=mapping: m.get(str(v), v) if pd.notna(v) else v)
        std_applied.append({
            "column": col,
            "mapping": mapping,
            "rows_affected": sum(
                int(before_counts.get(k, 0)) for k in mapping
            ),
        })
    decisions["category_standardisations_applied"] = std_applied

    # 3. Missing-value treatment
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
    decisions["missing_strategy"] = strategy
    decisions["rows_before_preprocessing"] = rows_before

    # 4. Outlier treatment — applied after missing-value handling
    outlier_treatments = preprocessing_config.get("outlier_treatments", [])
    outlier_ops: list[dict] = []
    rows_removed_by_outliers = 0
    drop_mask = pd.Series([False] * len(work_df), index=work_df.index)

    for treatment in outlier_treatments:
        col = treatment.get("column")
        operation = treatment.get("operation", "retain")  # retain | remove_rows | cap
        lower = treatment.get("lower_bound")
        upper = treatment.get("upper_bound")

        if not col or col not in work_df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(work_df[col]):
            continue
        if operation == "retain":
            outlier_ops.append({"column": col, "operation": "retain"})
            continue

        col_mask = pd.Series([False] * len(work_df), index=work_df.index)
        if lower is not None:
            col_mask |= work_df[col] < float(lower)
        if upper is not None:
            col_mask |= work_df[col] > float(upper)

        affected = int(col_mask.sum())
        if operation == "remove_rows":
            drop_mask |= col_mask
            outlier_ops.append({
                "column": col, "operation": "remove_rows",
                "lower_bound": lower, "upper_bound": upper,
                "rows_affected": affected,
            })
        elif operation == "cap":
            if any(
                bound is not None and not float(bound).is_integer()
                for bound in (lower, upper)
            ):
                work_df[col] = work_df[col].astype(float)
            if lower is not None:
                work_df.loc[work_df[col] < float(lower), col] = float(lower)
            if upper is not None:
                work_df.loc[work_df[col] > float(upper), col] = float(upper)
            outlier_ops.append({
                "column": col, "operation": "cap",
                "lower_bound": lower, "upper_bound": upper,
                "rows_affected": affected,
            })

    if drop_mask.any():
        rows_removed_by_outliers = int(drop_mask.sum())
        work_df = work_df[~drop_mask].reset_index(drop=True)

    decisions["outlier_treatments_applied"] = outlier_ops
    decisions["rows_removed_by_outlier_treatment"] = rows_removed_by_outliers
    decisions["rows_after_preprocessing"] = len(work_df)

    return work_df, decisions


def apply_preprocessing_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preprocessing_config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit imputation parameters strictly on train_df and apply them to both.

    Configured outlier caps apply to both splits; remove_rows only removes from
    train_df so the independent holdout remains intact.
    Category standardisations use the same mapping on both splits.
    """
    tr = train_df.copy()
    te = test_df.copy()

    # 1. Column exclusion
    excluded = [c for c in preprocessing_config.get("excluded_columns", []) if c in tr.columns]
    if excluded:
        tr = tr.drop(columns=excluded)
        te = te.drop(columns=[c for c in excluded if c in te.columns])

    # 2. Category standardisation
    for rule in preprocessing_config.get("category_standardisations", []):
        col = rule.get("column")
        mapping = rule.get("mapping", {})
        if not col or not mapping:
            continue
        if col in tr.columns:
            tr[col] = tr[col].map(lambda v, m=mapping: m.get(str(v), v) if pd.notna(v) else v)
        if col in te.columns:
            te[col] = te[col].map(lambda v, m=mapping: m.get(str(v), v) if pd.notna(v) else v)

    # 3. Missing-value treatment — fit on train only
    strategy = preprocessing_config.get("missing_strategy", "keep")
    if strategy == "drop_rows":
        tr = tr.dropna().reset_index(drop=True)
        te = te.dropna().reset_index(drop=True)
    elif strategy == "impute_median_mode":
        for col in tr.columns:
            if pd.api.types.is_numeric_dtype(tr[col]):
                fill_val = tr[col].median()
            else:
                mode_vals = tr[col].mode(dropna=True)
                fill_val = mode_vals.iloc[0] if len(mode_vals) else "UNKNOWN"
            if tr[col].isna().any():
                tr[col] = tr[col].fillna(fill_val)
            if col in te.columns and te[col].isna().any():
                te[col] = te[col].fillna(fill_val)

    # 4. Outlier treatment — bounds from train, applied to both
    for treatment in preprocessing_config.get("outlier_treatments", []):
        col = treatment.get("column")
        operation = treatment.get("operation", "retain")
        lower = treatment.get("lower_bound")
        upper = treatment.get("upper_bound")
        if not col or operation == "retain":
            continue
        if operation == "remove_rows":
            if col in tr.columns and pd.api.types.is_numeric_dtype(tr[col]):
                row_mask = pd.Series(False, index=tr.index)
                if lower is not None:
                    row_mask |= tr[col] < float(lower)
                if upper is not None:
                    row_mask |= tr[col] > float(upper)
                tr = tr.loc[~row_mask].reset_index(drop=True)
            continue
        for frame in [tr, te]:
            if col not in frame.columns or not pd.api.types.is_numeric_dtype(frame[col]):
                continue
            if operation == "cap":
                if any(
                    bound is not None and not float(bound).is_integer()
                    for bound in (lower, upper)
                ):
                    frame[col] = frame[col].astype(float)
                if lower is not None:
                    frame.loc[frame[col] < float(lower), col] = float(lower)
                if upper is not None:
                    frame.loc[frame[col] > float(upper), col] = float(upper)

    return tr, te


_apply_preprocessing = apply_preprocessing
