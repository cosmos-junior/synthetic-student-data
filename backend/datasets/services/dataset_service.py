"""Dataset ingestion, validation, profiling, and audit logging services."""

import uuid
from pathlib import Path
from django.conf import settings

from src.synthetic_data.profiling import (
    build_metadata_warnings,
    build_sdv_metadata,
    compute_file_sha256,
    profile_dataframe,
    validate_uploaded_csv,
)
from ..models import AuditLog, InstitutionalDataset


def log_audit_event(user, action: str, resource_type: str, resource_id: str = "", details: dict | None = None):
    AuditLog.objects.create(
        user=user if (user and user.is_authenticated) else None,
        action=action,
        resource_type=resource_type,
        resource_id=str(resource_id),
        details=details or {},
    )


def ingest_uploaded_dataset(
    user,
    uploaded_file,
    name: str,
    description: str,
    category: str,
    authorization_confirmed: bool,
    workspace=None,
) -> InstitutionalDataset:
    """Validate, store privately, profile, and build SDV metadata for an uploaded CSV."""

    if not authorization_confirmed:
        raise ValueError("Authorization confirmation is required before processing institutional data.")

    dataset_id = uuid.uuid4()
    safe_dir = settings.PROJECT_ROOT / "data" / "uploads" / str(user.id)
    safe_dir.mkdir(parents=True, exist_ok=True)
    dest_path = safe_dir / f"{dataset_id}.csv"

    with open(dest_path, "wb+") as destination:
        for chunk in uploaded_file.chunks():
            destination.write(chunk)

    try:
        df, warnings_list = validate_uploaded_csv(
            dest_path,
            original_filename=uploaded_file.name,
            content_type=getattr(uploaded_file, "content_type", ""),
        )
    except Exception:
        if dest_path.exists():
            dest_path.unlink()
        raise

    profile = profile_dataframe(df)
    overrides = {
        col_info["name"]: col_info["detected_sdtype"]
        for col_info in profile["columns"]
    }
    all_warnings = list(dict.fromkeys(warnings_list + build_metadata_warnings(profile, overrides)))
    model_df = df.drop(columns=profile["identifier_candidates"], errors="ignore")
    metadata = build_sdv_metadata(
        model_df,
        table_name="records",
        column_overrides={k: v for k, v in overrides.items() if k in model_df.columns and v != "id"},
    )

    dataset = InstitutionalDataset.objects.create(
        id=dataset_id,
        workspace=workspace,
        name=name or Path(uploaded_file.name).stem,
        description=description,
        category=category,
        original_filename=Path(uploaded_file.name).name,
        file_path=f"data/uploads/{user.id}/{dataset_id}.csv",
        file_size_bytes=dest_path.stat().st_size,
        file_sha256=compute_file_sha256(dest_path),
        row_count=profile["row_count"],
        column_count=profile["column_count"],
        authorization_confirmed=True,
        profile_json=profile,
        metadata_json=metadata.to_dict(),
        column_overrides=overrides,
        preprocessing_config={"missing_strategy": "keep", "excluded_columns": []},
        metadata_confirmed=False,
        validation_warnings=all_warnings,
        owner=user,
    )
    log_audit_event(
        user,
        "upload_dataset",
        "InstitutionalDataset",
        str(dataset.id),
        {"filename": dataset.original_filename, "rows": dataset.row_count},
    )
    return dataset
