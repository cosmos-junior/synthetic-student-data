"""Dataset validation, CSV formula-injection protection, profiling, and SDV metadata helpers."""

import copy
import csv
import hashlib
import io
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sdv.metadata import Metadata


MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".csv"}
ALLOWED_MIME_TYPES = {
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
    "text/plain",
    "",
}
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

IDENTIFIER_NAME_PATTERNS = re.compile(
    r"(^|_)(id|reg|registration|student_id|student_reg|email|phone|mobile|national_id|ssn|passport|name|full_name)($|_)",
    re.IGNORECASE,
)
SENSITIVE_NAME_PATTERNS = re.compile(
    r"(grade|status|score|gpa|salary|income|diagnosis|medical|disease|disability|ethnicity|religion)",
    re.IGNORECASE,
)


def sanitize_csv_cell(value: Any) -> Any:
    """Prevent CSV formula injection by prefixing dangerous leading characters."""
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def sanitize_dataframe_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with string cells neutralized against CSV formula injection."""
    safe_df = df.copy()
    for col in safe_df.select_dtypes(include=["object", "string"]).columns:
        safe_df[col] = safe_df[col].map(sanitize_csv_cell)
    return safe_df


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 fingerprint of a dataset file."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_uploaded_csv(
    file_path: Path,
    original_filename: str,
    content_type: str = "",
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate an uploaded CSV file for safety, encoding, structure, and data quality.

    Returns (dataframe, warnings_list). Raises ValueError on hard validation failures.
    """
    ext = Path(original_filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}'. Only .csv files are currently supported.")

    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    if normalized_mime and normalized_mime not in ALLOWED_MIME_TYPES:
        raise ValueError(f"Unsupported MIME type '{normalized_mime}'. Expected text/csv.")

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise ValueError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise ValueError(f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.")

    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes[:4096]:
        raise ValueError("Binary content detected in CSV upload.")

    df = None
    last_err = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            break
        except Exception as exc:
            last_err = exc

    if df is None:
        raise ValueError(f"Unable to parse CSV file: {last_err}")

    if df.empty or len(df.columns) == 0:
        raise ValueError("CSV file contains no data rows or columns.")

    # Check duplicate column names using csv.reader (handles quoted commas safely)
    decoded_text = raw_bytes.decode("utf-8", errors="replace")
    header_reader = csv.reader(io.StringIO(decoded_text))
    raw_headers = [h.strip() for h in next(header_reader, [])]
    if len(raw_headers) != len(set(raw_headers)):
        raise ValueError("CSV file contains duplicate column names.")

    empty_cols = [col for col in df.columns if df[col].isna().all()]
    if empty_cols:
        raise ValueError(f"CSV contains completely empty columns: {empty_cols}")

    warnings_list: list[str] = []
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        warnings_list.append(f"Dataset contains {dup_count} duplicate rows.")

    missing_total = int(df.isna().sum().sum())
    if missing_total > 0:
        warnings_list.append(f"Dataset contains {missing_total} missing values.")

    for col in df.select_dtypes(include=["object", "string"]).columns:
        unique_ratio = df[col].nunique(dropna=True) / max(len(df), 1)
        if unique_ratio > 0.9 and len(df) >= 20 and not IDENTIFIER_NAME_PATTERNS.search(str(col)):
            warnings_list.append(
                f"Column '{col}' has very high cardinality ({df[col].nunique()} unique values)."
            )

    return df, warnings_list


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a comprehensive statistical and structural profile of a DataFrame."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    duplicate_rows = int(df.duplicated().sum())
    missing_total = int(df.isna().sum().sum())
    total_cells = max(row_count * col_count, 1)

    numerical_cols: list[str] = []
    categorical_cols: list[str] = []
    boolean_cols: list[str] = []
    datetime_cols: list[str] = []
    constant_cols: list[str] = []
    invalid_numeric_cols: list[str] = []
    identifier_candidates: list[str] = []
    sensitive_candidates: list[str] = []
    quasi_identifier_candidates: list[dict[str, str]] = []
    privacy_suggestion_reasons: dict[str, dict[str, str]] = {}

    column_profiles: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        is_constant = unique_count <= 1
        if is_constant:
            constant_cols.append(col)

        is_bool = pd.api.types.is_bool_dtype(series)
        is_datetime = pd.api.types.is_datetime64_any_dtype(series)
        is_numeric = pd.api.types.is_numeric_dtype(series) and not is_bool

        has_invalid_numeric = False
        if not is_bool and not is_datetime and not is_numeric:
            non_null = series.dropna().astype(str)
            if len(non_null) >= 5:
                parsed_num = pd.to_numeric(non_null, errors="coerce")
                num_ratio = float(parsed_num.notna().mean())
                if 0.70 <= num_ratio < 1.0:
                    has_invalid_numeric = True
                    invalid_numeric_cols.append(col)
                elif unique_count >= 3:
                    parsed_dt = pd.to_datetime(non_null.head(50), errors="coerce", format="mixed")
                    if float(parsed_dt.notna().mean()) >= 0.85:
                        is_datetime = True

        if is_bool:
            detected_type = "boolean"
            boolean_cols.append(col)
        elif is_datetime:
            detected_type = "datetime"
            datetime_cols.append(col)
        elif is_numeric:
            if col == "year_of_study" or (unique_count <= 10 and (series.dropna() % 1 == 0).all() and unique_count >= 2 and "year" in col.lower()):
                detected_type = "ordinal"
            else:
                detected_type = "numerical"
            numerical_cols.append(col)
        else:
            detected_type = "categorical"
            categorical_cols.append(col)

        is_identifier = bool(
            IDENTIFIER_NAME_PATTERNS.search(str(col))
            or (detected_type == "categorical" and row_count >= 10 and unique_count == row_count)
        )
        if is_identifier:
            identifier_candidates.append(col)

        is_sensitive = bool(SENSITIVE_NAME_PATTERNS.search(str(col)))
        if is_sensitive:
            sensitive_candidates.append(col)

        privacy_reasons: dict[str, str] = {}
        if is_identifier:
            privacy_reasons["direct_identifier"] = "Column name or values match the identifier profiling rule."
        if is_sensitive:
            privacy_reasons["sensitive_attribute"] = "Column name matches a broad sensitive-term rule."
        quasi_max_unique = max(10, int(row_count * 0.5))
        if not is_sensitive and 2 <= unique_count <= quasi_max_unique:
            reason = (
                f"Moderate cardinality ({unique_count} distinct values in {row_count} rows) "
                "may narrow record combinations."
            )
            quasi_identifier_candidates.append({"column": str(col), "reason": reason})
            privacy_reasons["quasi_identifier"] = reason
        if privacy_reasons:
            privacy_suggestion_reasons[str(col)] = privacy_reasons

        rare_category_count = 0
        if detected_type == "categorical" and row_count > 0:
            freqs = series.dropna().astype(str).value_counts(normalize=True)
            rare_category_count = int((freqs < 0.05).sum())

        col_info: dict[str, Any] = {
            "name": col,
            "detected_sdtype": "id" if is_identifier else detected_type,
            "pandas_dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_pct": round((missing_count / max(row_count, 1)) * 100, 2),
            "unique_count": unique_count,
            "is_constant": is_constant,
            "has_invalid_numeric": has_invalid_numeric,
            "rare_category_count": rare_category_count,
            "is_identifier": is_identifier,
            "is_sensitive": is_sensitive,
        }

        if is_numeric:
            clean = series.dropna()
            outlier_count = 0
            iqr_lower: float | None = None
            iqr_upper: float | None = None
            sample_outlier_values: list[float] = []
            if len(clean) >= 4:
                q1 = float(clean.quantile(0.25))
                q3 = float(clean.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    iqr_lower = round(q1 - 1.5 * iqr, 4)
                    iqr_upper = round(q3 + 1.5 * iqr, 4)
                    outlier_mask = (clean < iqr_lower) | (clean > iqr_upper)
                    outlier_count = int(outlier_mask.sum())
                    sample_outlier_values = [
                        round(float(v), 4)
                        for v in clean[outlier_mask].head(5).tolist()
                    ]
            col_info["stats"] = {
                "min": round(float(clean.min()), 4) if len(clean) else None,
                "max": round(float(clean.max()), 4) if len(clean) else None,
                "mean": round(float(clean.mean()), 4) if len(clean) else None,
                "median": round(float(clean.median()), 4) if len(clean) else None,
                "std": round(float(clean.std()), 4) if len(clean) > 1 else 0.0,
                "outlier_count": outlier_count,
                "outlier_pct": round(outlier_count / max(len(clean), 1) * 100, 2),
                "iqr_lower_bound": iqr_lower,
                "iqr_upper_bound": iqr_upper,
                "sample_outlier_values": sample_outlier_values,
            }
        else:
            top_counts = series.astype(str).value_counts().head(10).to_dict()
            col_info["top_categories"] = {str(k): int(v) for k, v in top_counts.items()}

        column_profiles.append(col_info)

    corr_matrix: dict[str, dict[str, float]] = {}
    if len(numerical_cols) >= 2:
        corr_df = df[numerical_cols].corr().round(3).fillna(0.0)
        corr_matrix = {
            str(r): {str(c): float(corr_df.loc[r, c]) for c in corr_df.columns}
            for r in corr_df.index
        }

    modeling_cols = [c for c in df.columns if c not in identifier_candidates and c not in constant_cols]
    suitability_notes: list[str] = []
    if row_count < 50:
        suitability_notes.append(f"Small dataset ({row_count} rows): deep learning models (CTGAN/TVAE) may underfit.")
    if not modeling_cols:
        suitability_notes.append("No non-constant modeling columns remain.")

    return {
        "row_count": row_count,
        "column_count": col_count,
        "duplicate_rows": duplicate_rows,
        "missing_count": missing_total,
        "missing_pct": round((missing_total / total_cells) * 100, 2),
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "boolean_columns": boolean_cols,
        "datetime_columns": datetime_cols,
        "constant_columns": constant_cols,
        "invalid_numeric_columns": invalid_numeric_cols,
        "identifier_candidates": identifier_candidates,
        "sensitive_candidates": sensitive_candidates,
        "quasi_identifier_candidates": quasi_identifier_candidates,
        "privacy_suggestion_reasons": privacy_suggestion_reasons,
        "columns": column_profiles,
        "correlation_matrix": corr_matrix,
        "suitability": {
            "suitable_for_synthesis": len(modeling_cols) > 0 and row_count >= 10,
            "modeling_column_count": len(modeling_cols),
            "notes": suitability_notes,
        },
    }


def detect_category_inconsistencies(
    df: pd.DataFrame,
    categorical_columns: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Detect potentially inconsistent categorical labels within each column.

    Groups values that differ only by case or whitespace. Returns candidate groups
    for user review; punctuation and wording are preserved to avoid semantic merges.

    Never automatically merges categories — only reports candidates.
    """
    cols = categorical_columns or [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_datetime64_any_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]

    results: list[dict[str, Any]] = []
    for col in cols:
        if col not in df.columns:
            continue
        series = df[col].dropna().astype(str)
        if series.empty:
            continue

        value_counts = series.value_counts().to_dict()
        # Only normalise casing and whitespace; punctuation/wording may be meaningful.
        norm_map: dict[str, list[str]] = {}
        for val in value_counts:
            key = " ".join(val.split()).casefold()
            norm_map.setdefault(key, []).append(val)

        for norm_key, variants in norm_map.items():
            if len(variants) <= 1:
                continue
            # Only report if variants differ (not just duplicates of same string)
            unique_variants = list(dict.fromkeys(variants))  # preserve order, deduplicate
            if len(unique_variants) <= 1:
                continue

            # Recommend the most frequent variant as the canonical form
            recommended = max(unique_variants, key=lambda v: value_counts.get(v, 0))
            results.append({
                "column": col,
                "normalised_key": norm_key,
                "variants": [
                    {"value": v, "count": int(value_counts.get(v, 0))}
                    for v in unique_variants
                ],
                "recommended": recommended,
                "total_affected": sum(value_counts.get(v, 0) for v in unique_variants),
            })

    return results


def build_metadata_warnings(
    profile: dict[str, Any],
    column_overrides: dict[str, str],
) -> list[str]:
    """Generate warnings for metadata review (identifiers, constants, invalid numerics, missingness, cardinality)."""
    warnings_list: list[str] = []
    cols = [c["name"] for c in profile.get("columns", [])]
    id_cols = [c for c in cols if column_overrides.get(c) == "id"]
    modeling_cols = [c for c in cols if c not in id_cols]

    if cols and len(id_cols) == len(cols):
        warnings_list.append("All columns are classified as identifiers; no modeling columns remain.")
    elif not modeling_cols:
        warnings_list.append("No useful modeling columns remain after identifier exclusion.")

    if profile.get("constant_columns"):
        warnings_list.append(
            f"Constant columns detected (no variance): {', '.join(profile['constant_columns'])}."
        )
    if profile.get("invalid_numeric_columns"):
        warnings_list.append(
            f"Mixed/invalid numeric values detected in string columns: {', '.join(profile['invalid_numeric_columns'])}."
        )

    sens = profile.get("sensitive_candidates", [])
    if sens:
        warnings_list.append(f"Potential sensitive columns detected: {', '.join(sens)}.")

    if profile.get("missing_pct", 0) > 20:
        warnings_list.append(
            f"Dataset has excessive missing values ({profile['missing_pct']}% of all cells)."
        )

    row_count = max(profile.get("row_count", 0), 1)
    for col_info in profile.get("columns", []):
        col_name = col_info["name"]
        if (
            column_overrides.get(col_name, col_info["detected_sdtype"]) == "categorical"
            and row_count >= 20
            and (col_info["unique_count"] / row_count) > 0.85
        ):
            warnings_list.append(
                f"Categorical column '{col_name}' has suspiciously high cardinality ({col_info['unique_count']} unique)."
            )

    return warnings_list


COMMON_DATETIME_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%m-%d-%Y",
)


def infer_datetime_format(series: pd.Series) -> str:
    """Infer a strftime format string for a datetime or date-string Series."""
    if pd.api.types.is_datetime64_any_dtype(series):
        clean = series.dropna()
        if not clean.empty and ((clean.dt.hour != 0).any() or (clean.dt.minute != 0).any() or (clean.dt.second != 0).any()):
            return "%Y-%m-%d %H:%M:%S"
        return "%Y-%m-%d"

    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return "%Y-%m-%d"

    for fmt in COMMON_DATETIME_FORMATS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, format=fmt, errors="coerce")
        if float(parsed.notna().mean()) >= 0.85:
            return fmt
    return "%Y-%m-%d"


def prepare_sdmetrics_inputs(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata_dict: dict[str, Any],
    table_name: str = "records",
    holdout_data: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame | None]:
    """Ensure datetime columns have metadata datetime_format and parsed datetime64 dtypes for SDMetrics."""
    meta = copy.deepcopy(metadata_dict)
    r_df = real_data.copy()
    s_df = synthetic_data.copy()
    h_df = holdout_data.copy() if holdout_data is not None else None

    cols_meta = meta.get("tables", {}).get(table_name, {}).get("columns", {})
    for col, col_meta in cols_meta.items():
        if col_meta.get("sdtype") != "datetime":
            continue
        if col in r_df.columns and not col_meta.get("datetime_format"):
            col_meta["datetime_format"] = infer_datetime_format(r_df[col])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if col in r_df.columns and not pd.api.types.is_datetime64_any_dtype(r_df[col]):
                r_df[col] = pd.to_datetime(r_df[col], errors="coerce")
            if col in s_df.columns and not pd.api.types.is_datetime64_any_dtype(s_df[col]):
                s_df[col] = pd.to_datetime(s_df[col], errors="coerce")
            if h_df is not None and col in h_df.columns and not pd.api.types.is_datetime64_any_dtype(h_df[col]):
                h_df[col] = pd.to_datetime(h_df[col], errors="coerce")

    return r_df, s_df, meta, h_df


def build_sdv_metadata(
    df: pd.DataFrame,
    table_name: str = "records",
    column_overrides: dict[str, str] | None = None,
) -> Metadata:
    """Build and validate an SDV Metadata object compatible with SDV 2.x."""
    metadata = Metadata.detect_from_dataframes(
        {table_name: df},
        infer_sdtypes=True,
        infer_keys=None,
        verbose=False,
    )
    if column_overrides:
        valid_sdtypes = {"numerical", "categorical", "ordinal", "datetime", "boolean", "id"}
        for col, sdtype in column_overrides.items():
            if col in df.columns and sdtype in valid_sdtypes:
                if sdtype == "datetime":
                    metadata.update_column(
                        col,
                        table_name=table_name,
                        sdtype="datetime",
                        datetime_format=infer_datetime_format(df[col]),
                    )
                else:
                    metadata.update_column(col, table_name=table_name, sdtype=sdtype)

    cols_meta = metadata.to_dict().get("tables", {}).get(table_name, {}).get("columns", {})
    for col, col_meta in cols_meta.items():
        if col_meta.get("sdtype") == "datetime" and not col_meta.get("datetime_format") and col in df.columns:
            metadata.update_column(
                col,
                table_name=table_name,
                sdtype="datetime",
                datetime_format=infer_datetime_format(df[col]),
            )

    metadata.validate()
    return metadata
