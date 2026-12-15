"""REST API views with auth lifecycle, workspaces, uploads, profiling, Celery jobs, and reports."""

import uuid
import math
from datetime import timedelta
import pandas as pd
from django.contrib.auth import get_user_model, logout as django_logout
from django.conf import settings
from django.db import transaction
from django.http import FileResponse, HttpResponse
from django.middleware.csrf import get_token
from django.utils import timezone
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import ensure_csrf_cookie
from rest_framework import status, viewsets
from rest_framework.authentication import SessionAuthentication
from rest_framework.authtoken.models import Token
from rest_framework.decorators import action
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from src.synthetic_data.profiling import (
    build_metadata_warnings,
    build_sdv_metadata,
    compute_file_sha256,
    detect_category_inconsistencies,
)

from .models import (
    AuditLog,
    EvaluationResult,
    GenerationJob,
    InstitutionalDataset,
    MLUtilityEvaluation,
    Workspace,
)
from .serializers import (
    AuditLogSerializer,
    ChangePasswordSerializer,
    EvaluationResultSerializer,
    GenerationJobCreateSerializer,
    GenerationJobSerializer,
    InstitutionalDatasetSerializer,
    LoginSerializer,
    MetadataConfirmSerializer,
    MLUtilityEvaluationSerializer,
    MLUtilityRunSerializer,
    RegisterSerializer,
    RefreshTokenSerializer,
    UserProfileSerializer,
    WorkspaceSerializer,
)
from .services import (
    _apply_preprocessing,
    build_experiment_pdf_report,
    evaluate_existing_job,
    ingest_uploaded_dataset,
    log_audit_event,
)
from .tasks import (
    run_comparative_evaluation_task,
    run_generation_experiment_task,
    run_ml_utility_task,
)
from src.synthetic_data.evaluate_models import recommend_ml_targets

from .authentication import ExpiringTokenAuthentication


def _issue_auth_token(user):
    with transaction.atomic():
        locked_user = get_user_model().objects.select_for_update().get(pk=user.pk)
        token, created = Token.objects.get_or_create(user=locked_user)
        expires_at = token.created + timedelta(seconds=settings.API_TOKEN_TTL_SECONDS)
        if not created and expires_at <= timezone.now():
            token.delete()
            token = Token.objects.create(user=locked_user)
    return token


def _rotate_auth_token(user):
    with transaction.atomic():
        locked_user = get_user_model().objects.select_for_update().get(pk=user.pk)
        Token.objects.filter(user=locked_user).delete()
        return Token.objects.create(user=locked_user)


def _auth_token_response(token):
    expires_at = token.created + timedelta(seconds=settings.API_TOKEN_TTL_SECONDS)
    return {"expires_at": expires_at.isoformat()}


def _set_auth_cookie(response, token, remember_me=True):
    response.set_cookie(
        settings.AUTH_TOKEN_COOKIE_NAME,
        token.key,
        max_age=settings.API_TOKEN_TTL_SECONDS if remember_me else None,
        httponly=True,
        secure=settings.AUTH_TOKEN_COOKIE_SECURE,
        samesite=settings.AUTH_TOKEN_COOKIE_SAMESITE,
        path="/",
    )
    response["Cache-Control"] = "no-store"
    return response


def _clear_auth_cookie(response):
    response.delete_cookie(
        settings.AUTH_TOKEN_COOKIE_NAME,
        path="/",
        samesite=settings.AUTH_TOKEN_COOKIE_SAMESITE,
    )
    return response


def _job_dataset_snapshots(dataset):
    if dataset is None:
        preprocessing = {"missing_strategy": "keep", "excluded_columns": ["student_id"]}
        privacy = {
            "direct_identifier_columns": ["student_id"],
            "quasi_identifier_columns": ["age", "gender", "programme", "year_of_study"],
            "sensitive_attribute_columns": ["grade", "academic_status"],
            "excluded_columns": ["student_id"],
            "privacy_excluded_columns": [],
        }
        return preprocessing, privacy, {}, 1, ""

    preprocessing = dict(dataset.preprocessing_config or {})
    direct_ids = list(dataset.direct_identifier_columns or [])
    if not direct_ids:
        direct_ids = [column for column, sdtype in dataset.column_overrides.items() if sdtype == "id"]
    privacy = {
        "direct_identifier_columns": direct_ids,
        "quasi_identifier_columns": list(dataset.quasi_identifier_columns or []),
        "sensitive_attribute_columns": list(dataset.sensitive_attribute_columns or []),
        "excluded_columns": list(preprocessing.get("excluded_columns", [])),
        "privacy_excluded_columns": list(preprocessing.get("privacy_excluded_columns", [])),
    }
    return (
        preprocessing,
        privacy,
        dict(dataset.column_overrides or {}),
        dataset.metadata_version,
        dataset.file_sha256,
    )


class HealthCheckView(APIView):
    """Public health-check endpoint."""

    permission_classes = [AllowAny]

    def get(self, request):
        return Response({"status": "ok", "service": "synthetic-student-data-api"})


@method_decorator(ensure_csrf_cookie, name="dispatch")
class AuthCsrfView(APIView):
    """Issue a CSRF token for browser requests that use cookie authentication."""

    authentication_classes = []
    permission_classes = [AllowAny]

    def get(self, request):
        return Response({"csrf_token": get_token(request._request)})


class RegisterView(APIView):
    """Register a new user and issue an HttpOnly authentication cookie."""

    permission_classes = [AllowAny]
    authentication_classes = []
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "auth"

    def post(self, request):
        SessionAuthentication().enforce_csrf(request)
        serializer = RegisterSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.save()
        token = _issue_auth_token(user)
        response = Response(
            {**_auth_token_response(token), "user": UserProfileSerializer(user).data},
            status=status.HTTP_201_CREATED,
        )
        return _set_auth_cookie(response, token)


class LoginView(APIView):
    """Authenticate via username or email and issue a rate-limited HttpOnly cookie."""

    permission_classes = [AllowAny]
    authentication_classes = []
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "auth"

    def post(self, request):
        SessionAuthentication().enforce_csrf(request)
        serializer = LoginSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.validated_data["user"]
        token = _issue_auth_token(user)
        response = Response(
            {**_auth_token_response(token), "user": UserProfileSerializer(user).data},
            status=status.HTTP_200_OK,
        )
        return _set_auth_cookie(response, token, serializer.validated_data["remember_me"])


class LegacyTokenLoginView(LoginView):
    """Keep JSON-token login for existing non-browser API clients."""

    def post(self, request):
        response = super().post(request)
        if response.status_code == status.HTTP_200_OK:
            response.data["token"] = response.cookies[settings.AUTH_TOKEN_COOKIE_NAME].value
        return response


class AuthStatusView(APIView):
    """Return current authentication status."""

    permission_classes = [AllowAny]

    def get(self, request):
        if request.user and request.user.is_authenticated:
            return Response({"authenticated": True, "user": UserProfileSerializer(request.user).data})
        return Response({"authenticated": False, "user": None})


class LogoutView(APIView):
    """Invalidate the caller's DRF token and clear its browser cookie."""

    def post(self, request):
        if isinstance(request.auth, Token):
            request.auth.delete()
        else:
            django_logout(request)
        return _clear_auth_cookie(Response({"detail": "Signed out successfully."}))


class RefreshTokenView(APIView):
    """Rotate a valid token and refresh its HttpOnly cookie."""

    authentication_classes = [ExpiringTokenAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request):
        serializer = RefreshTokenSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        token = _rotate_auth_token(request.user)
        response = Response(_auth_token_response(token))
        if request.META.get("HTTP_AUTHORIZATION"):
            response.data["token"] = token.key
        return _set_auth_cookie(response, token, serializer.validated_data["remember_me"])


class ProfileView(APIView):
    """Return the authenticated user's profile."""

    def get(self, request):
        return Response(UserProfileSerializer(request.user).data)


class ChangePasswordView(APIView):
    """Change password for the authenticated user and rotate their token."""

    def post(self, request):
        serializer = ChangePasswordSerializer(data=request.data, context={"request": request})
        serializer.is_valid(raise_exception=True)
        user = request.user
        user.set_password(serializer.validated_data["new_password"])
        user.save()
        new_token = _rotate_auth_token(user)
        response = Response(
            {
                "detail": "Password updated successfully.",
                **_auth_token_response(new_token),
            }
        )
        if request.META.get("HTTP_AUTHORIZATION"):
            response.data["token"] = new_token.key
        return _set_auth_cookie(response, new_token, serializer.validated_data["remember_me"])


class WorkspaceViewSet(viewsets.ModelViewSet):
    """Manage user-owned research workspaces."""

    serializer_class = WorkspaceSerializer

    def get_queryset(self):
        qs = Workspace.objects.all()
        if not self.request.user.is_staff:
            qs = qs.filter(owner=self.request.user)
        return qs

    def perform_create(self, serializer):
        serializer.save(owner=self.request.user)


class InstitutionalDatasetViewSet(viewsets.ModelViewSet):
    """Upload, profile, explore, confirm metadata, and delete institutional datasets."""

    serializer_class = InstitutionalDatasetSerializer
    parser_classes = [MultiPartParser, FormParser]
    http_method_names = ["get", "post", "delete", "head", "options"]

    def get_queryset(self):
        qs = InstitutionalDataset.objects.all()
        if not self.request.user.is_staff:
            qs = qs.filter(owner=self.request.user)
        search = self.request.query_params.get("search")
        if search:
            qs = qs.filter(name__icontains=search)
        category = self.request.query_params.get("category")
        if category:
            qs = qs.filter(category=category)
        workspace_id = self.request.query_params.get("workspace")
        if workspace_id:
            qs = qs.filter(workspace_id=workspace_id)
        return qs

    def create(self, request, *args, **kwargs):
        uploaded_file = request.FILES.get("file")
        if not uploaded_file:
            return Response({"file": "A CSV file is required."}, status=status.HTTP_400_BAD_REQUEST)

        auth_raw = str(request.data.get("authorization_confirmed", "")).lower()
        auth_confirmed = auth_raw in {"true", "1", "yes", "on"}

        workspace = None
        workspace_id = request.data.get("workspace")
        if workspace_id:
            workspace = Workspace.objects.filter(id=workspace_id, owner=request.user).first()
            if not workspace:
                return Response({"workspace": "Invalid workspace."}, status=status.HTTP_400_BAD_REQUEST)

        try:
            dataset = ingest_uploaded_dataset(
                user=request.user,
                uploaded_file=uploaded_file,
                name=request.data.get("name", ""),
                description=request.data.get("description", ""),
                category=request.data.get("category", InstitutionalDataset.Category.STUDENT_ACADEMIC),
                authorization_confirmed=auth_confirmed,
                workspace=workspace,
            )
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        return Response(
            InstitutionalDatasetSerializer(dataset).data,
            status=status.HTTP_201_CREATED,
        )

    def destroy(self, request, *args, **kwargs):
        dataset = self.get_object()
        file_path = settings.PROJECT_ROOT / dataset.file_path
        dataset_id = str(dataset.id)
        if file_path.exists():
            file_path.unlink()
        dataset.delete()
        log_audit_event(request.user, "delete_dataset", "InstitutionalDataset", dataset_id)
        return Response(status=status.HTTP_204_NO_CONTENT)

    @action(detail=True, methods=["get"])
    def preview(self, request, pk=None):
        dataset = self.get_object()
        file_path = settings.PROJECT_ROOT / dataset.file_path
        df = pd.read_csv(file_path)

        search = request.query_params.get("search", "").strip().lower()
        if search:
            mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(search, na=False)).any(axis=1)
            df = df[mask]

        sort_by = request.query_params.get("sort_by")
        sort_dir = request.query_params.get("sort_dir", "asc")
        if sort_by and sort_by in df.columns:
            df = df.sort_values(by=sort_by, ascending=(sort_dir != "desc"), kind="mergesort")

        try:
            page = max(int(request.query_params.get("page", 1)), 1)
            page_size = min(max(int(request.query_params.get("page_size", 25)), 1), 100)
        except ValueError:
            return Response({"detail": "page and page_size must be integers."}, status=status.HTTP_400_BAD_REQUEST)
        total_rows = len(df)
        start = (page - 1) * page_size
        end = start + page_size

        page_df = df.iloc[start:end].where(pd.notna(df.iloc[start:end]), None)
        return Response(
            {
                "dataset_id": str(dataset.id),
                "total_rows": total_rows,
                "page": page,
                "page_size": page_size,
                "columns": list(df.columns),
                "rows": page_df.to_dict(orient="records"),
            }
        )

    @action(detail=True, methods=["get"], url_path="outlier-details")
    def outlier_details(self, request, pk=None):
        """Return per-column outlier details from the stored profile."""
        dataset = self.get_object()
        profile = dataset.profile_json or {}
        outliers = []
        for col_info in profile.get("columns", []):
            stats = col_info.get("stats")
            if not stats or not stats.get("outlier_count"):
                continue
            outliers.append({
                "column": col_info["name"],
                "detection_method": "IQR (1.5 × IQR rule)",
                "lower_bound": stats.get("iqr_lower_bound"),
                "upper_bound": stats.get("iqr_upper_bound"),
                "outlier_count": stats["outlier_count"],
                "outlier_pct": stats.get("outlier_pct", 0),
                "sample_values": stats.get("sample_outlier_values", []),
                "col_min": stats.get("min"),
                "col_max": stats.get("max"),
            })
        return Response({"dataset_id": str(dataset.id), "outliers": outliers})

    @action(detail=True, methods=["get"], url_path="category-inconsistencies")
    def category_inconsistencies(self, request, pk=None):
        """Detect potentially inconsistent categorical labels in the uploaded dataset."""
        dataset = self.get_object()
        file_path = settings.PROJECT_ROOT / dataset.file_path
        df = pd.read_csv(file_path)
        cat_cols = dataset.profile_json.get("categorical_columns", [])
        inconsistencies = detect_category_inconsistencies(df, cat_cols)
        return Response({
            "dataset_id": str(dataset.id),
            "inconsistencies": inconsistencies,
        })

    @action(
        detail=True,
        methods=["post"],
        url_path="confirm-metadata",
        parser_classes=[JSONParser],
    )
    @transaction.atomic
    def confirm_metadata(self, request, pk=None):
        dataset = self.get_object()
        dataset = InstitutionalDataset.objects.select_for_update().get(pk=dataset.pk)
        serializer = MetadataConfirmSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        overrides = serializer.validated_data["column_overrides"]
        file_path = settings.PROJECT_ROOT / dataset.file_path
        if (
            serializer.validated_data.get("metadata_version") is not None
            and serializer.validated_data["metadata_version"] != dataset.metadata_version
        ):
            return Response(
                {"metadata_version": "The dataset metadata version changed. Refresh and retry."},
                status=status.HTTP_409_CONFLICT,
            )
        if compute_file_sha256(file_path) != dataset.file_sha256:
            return Response(
                {"detail": "The uploaded dataset has changed since profiling. Re-upload it before saving."},
                status=status.HTTP_409_CONFLICT,
            )
        df = pd.read_csv(file_path)

        valid_sdtypes = {"numerical", "categorical", "ordinal", "datetime", "boolean", "id"}
        invalid_cols = [c for c in overrides if c not in df.columns]
        if invalid_cols:
            return Response(
                {"column_overrides": f"Unknown columns: {invalid_cols}"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        invalid_types = [t for t in overrides.values() if t not in valid_sdtypes]
        if invalid_types:
            return Response(
                {"column_overrides": f"Unsupported types: {invalid_types}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if "direct_identifier_columns" in serializer.validated_data:
            direct_id_cols = serializer.validated_data["direct_identifier_columns"]
        else:
            direct_id_cols = [
                c for c, sdtype in overrides.items() if sdtype == "id"
            ] or list(dataset.direct_identifier_columns or [])
        if len(set(direct_id_cols)) != len(direct_id_cols):
            return Response(
                {"direct_identifier_columns": "Duplicate column selections are not allowed."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        quasi_id_cols = serializer.validated_data.get(
            "quasi_identifier_columns", dataset.quasi_identifier_columns or []
        )
        sensitive_cols = serializer.validated_data.get(
            "sensitive_attribute_columns", dataset.sensitive_attribute_columns or []
        )
        for field_name, values in (
            ("direct_identifier_columns", direct_id_cols),
            ("quasi_identifier_columns", quasi_id_cols),
            ("sensitive_attribute_columns", sensitive_cols),
        ):
            invalid = sorted(set(values) - set(df.columns))
            if invalid:
                return Response(
                    {field_name: f"Unknown columns: {invalid}"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        override_ids = {column for column, sdtype in overrides.items() if sdtype == "id"}
        if override_ids - set(direct_id_cols):
            return Response(
                {"direct_identifier_columns": "Columns classified as SDV identifiers must also be selected as direct identifiers."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        preprocessing_config = dict(dataset.preprocessing_config or {})
        preprocessing_config.update(serializer.validated_data.get("preprocessing_config", {}))
        if "outlier_treatments" in serializer.validated_data:
            preprocessing_config["outlier_treatments"] = serializer.validated_data["outlier_treatments"]
        if "category_standardisations" in serializer.validated_data:
            preprocessing_config["category_standardisations"] = serializer.validated_data["category_standardisations"]
        if "privacy_excluded_columns" in serializer.validated_data:
            preprocessing_config["privacy_excluded_columns"] = serializer.validated_data["privacy_excluded_columns"]
        excluded_cols = preprocessing_config.get("excluded_columns", [])
        privacy_excluded_cols = preprocessing_config.get("privacy_excluded_columns", [])
        if not isinstance(excluded_cols, list):
            return Response(
                {"preprocessing_config": "excluded_columns must be a list."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if not isinstance(privacy_excluded_cols, list):
            return Response(
                {"privacy_excluded_columns": "privacy_excluded_columns must be a list."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        invalid_excluded = sorted(set(excluded_cols) - set(df.columns))
        if invalid_excluded:
            return Response(
                {"excluded_columns": f"Unknown columns: {invalid_excluded}"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        invalid_privacy_excluded = sorted(set(privacy_excluded_cols) - set(df.columns))
        if invalid_privacy_excluded:
            return Response(
                {"privacy_excluded_columns": f"Unknown columns: {invalid_privacy_excluded}"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if preprocessing_config.get("missing_strategy", "keep") not in {
            "keep", "drop_rows", "impute_median_mode"
        }:
            return Response(
                {"missing_strategy": "Unsupported missing-value strategy."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        role_sets = {
            "direct_identifier_columns": set(direct_id_cols),
            "quasi_identifier_columns": set(quasi_id_cols),
            "sensitive_attribute_columns": set(sensitive_cols),
            "excluded_columns": set(excluded_cols),
            "privacy_excluded_columns": set(privacy_excluded_cols),
        }
        role_names = list(role_sets)
        for index, role in enumerate(role_names):
            for other in role_names[index + 1:]:
                overlap = sorted(role_sets[role] & role_sets[other])
                if overlap:
                    return Response(
                        {"privacy_configuration": f"Columns cannot overlap between {role} and {other}: {overlap}"},
                        status=status.HTTP_400_BAD_REQUEST,
                    )

        outlier_treatments = preprocessing_config.get("outlier_treatments", [])
        for treatment in outlier_treatments:
            col = treatment.get("column")
            operation = treatment.get("operation", "retain")
            if col not in df.columns:
                return Response({"outlier_treatments": f"Unknown column: {col}"}, status=status.HTTP_400_BAD_REQUEST)
            if not pd.api.types.is_numeric_dtype(df[col]):
                return Response(
                    {"outlier_treatments": f"Outlier treatment requires a numeric column: {col}"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            if operation not in {"retain", "remove_rows", "cap"}:
                return Response(
                    {"outlier_treatments": f"Unsupported operation for {col}: {operation}"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            try:
                lower = treatment.get("lower_bound")
                upper = treatment.get("upper_bound")
                if lower is not None and upper is not None and float(lower) >= float(upper):
                    raise ValueError
                if lower is not None and not math.isfinite(float(lower)):
                    raise ValueError
                if upper is not None and not math.isfinite(float(upper)):
                    raise ValueError
                if operation != "retain" and lower is None and upper is None:
                    raise ValueError
            except (TypeError, ValueError):
                return Response(
                    {"outlier_treatments": f"Invalid boundaries for {col}."},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        category_rules = preprocessing_config.get("category_standardisations", [])
        for rule in category_rules:
            col = rule.get("column")
            mapping = rule.get("mapping")
            if col not in df.columns or not isinstance(mapping, dict) or not mapping:
                return Response(
                    {"category_standardisations": "Each rule needs an existing column and non-empty mapping."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            if any(not isinstance(value, str) or not value.strip() for value in mapping.values()):
                return Response(
                    {"category_standardisations": "Standardised values must be non-empty strings."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            if not set(mapping).issubset(set(df[col].dropna().astype(str))):
                return Response(
                    {"category_standardisations": f"Mapping contains values not present in {col}."},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        for col in direct_id_cols:
            overrides[col] = "id"
        if "direct_identifier_columns" in serializer.validated_data:
            prior_ids = set(dataset.direct_identifier_columns or [])
            for col in prior_ids - set(direct_id_cols):
                if overrides.get(col) == "id":
                    profile_col = next(
                        (item for item in dataset.profile_json.get("columns", []) if item["name"] == col),
                        {},
                    )
                    overrides[col] = profile_col.get("detected_sdtype", "categorical")
                    if overrides[col] == "id":
                        overrides[col] = "categorical"

        id_cols = list(dict.fromkeys(direct_id_cols + [c for c, t in overrides.items() if t == "id"]))
        model_df = df.drop(columns=id_cols, errors="ignore")
        if model_df.empty or len(model_df.columns) == 0:
            return Response(
                {"column_overrides": "At least one non-identifier column is required for modeling."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        metadata = build_sdv_metadata(
            model_df,
            table_name="records",
            column_overrides={k: v for k, v in overrides.items() if k in model_df.columns and v != "id"},
        )
        dataset.column_overrides = overrides
        dataset.preprocessing_config = preprocessing_config
        dataset.quasi_identifier_columns = quasi_id_cols
        dataset.sensitive_attribute_columns = sensitive_cols
        dataset.direct_identifier_columns = direct_id_cols
        dataset.metadata_json = metadata.to_dict()
        dataset.metadata_version = dataset.metadata_version + 1
        dataset.metadata_confirmed = True
        dataset.validation_warnings = build_metadata_warnings(dataset.profile_json, overrides)
        history = list(dataset.preprocessing_history or [])
        history.append(
            {
                "metadata_version": dataset.metadata_version,
                "saved_at": timezone.now().isoformat(),
                "config": preprocessing_config,
            }
        )
        dataset.preprocessing_history = history
        dataset.save(
            update_fields=[
                "column_overrides",
                "preprocessing_config",
                "preprocessing_history",
                "quasi_identifier_columns",
                "sensitive_attribute_columns",
                "direct_identifier_columns",
                "metadata_json",
                "metadata_version",
                "metadata_confirmed",
                "validation_warnings",
                "updated_at",
            ]
        )
        log_audit_event(request.user, "confirm_metadata", "InstitutionalDataset", str(dataset.id))
        return Response(InstitutionalDatasetSerializer(dataset).data)


class GenerationJobViewSet(viewsets.ModelViewSet):
    """Create, inspect, rerun, cancel, preview, and download synthetic generation experiments."""

    http_method_names = ["get", "post", "delete", "head", "options"]

    def get_queryset(self):
        qs = GenerationJob.objects.select_related("dataset", "created_by", "workspace").all()
        if not self.request.user.is_staff:
            qs = qs.filter(created_by=self.request.user)
        dataset_id = self.request.query_params.get("dataset")
        if dataset_id:
            qs = qs.filter(dataset_id=dataset_id)
        workspace_id = self.request.query_params.get("workspace")
        if workspace_id:
            qs = qs.filter(workspace_id=workspace_id)
        return qs

    def get_serializer_class(self):
        if self.action == "create":
            return GenerationJobCreateSerializer
        return GenerationJobSerializer

    def _dispatch_job(self, job: GenerationJob):
        job_id = str(job.id)
        if settings.CELERY_TASK_ALWAYS_EAGER:
            run_generation_experiment_task.delay(job_id)
        else:
            transaction.on_commit(lambda: run_generation_experiment_task.delay(job_id))

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        with transaction.atomic():
            dataset = serializer.validated_data.get("dataset")
            if dataset:
                dataset = InstitutionalDataset.objects.select_for_update().get(pk=dataset.pk)
                expected_version = serializer.validated_data.get("metadata_version")
                if expected_version is not None and expected_version != dataset.metadata_version:
                    return Response(
                        {"metadata_version": "The dataset metadata version changed. Refresh and retry."},
                        status=status.HTTP_409_CONFLICT,
                    )
            preprocessing, privacy, overrides, version, fingerprint = _job_dataset_snapshots(dataset)
            job = serializer.save(
                dataset=dataset,
                created_by=request.user,
                status=GenerationJob.Status.QUEUED,
                preprocessing_config_snapshot=preprocessing,
                privacy_config_snapshot=privacy,
                column_overrides_snapshot=overrides,
                metadata_version=version,
                dataset_fingerprint=fingerprint,
            )
            log_audit_event(
                request.user,
                "start_experiment",
                "GenerationJob",
                str(job.id),
                {"model_type": job.model_type, "num_rows": job.num_rows},
            )
            if not settings.CELERY_TASK_ALWAYS_EAGER:
                self._dispatch_job(job)
        if settings.CELERY_TASK_ALWAYS_EAGER:
            self._dispatch_job(job)
        job.refresh_from_db()
        http_status = (
            status.HTTP_201_CREATED
            if job.status != GenerationJob.Status.FAILED
            else status.HTTP_500_INTERNAL_SERVER_ERROR
        )
        return Response(GenerationJobSerializer(job).data, status=http_status)

    @action(detail=False, methods=["post"])
    def batch(self, request):
        """Transaction-safe launch of multiple selected models using identical configuration."""
        model_types = request.data.get("model_types", ["gaussian_copula", "ctgan", "tvae"])
        created_jobs = []
        with transaction.atomic():
            for mtype in model_types:
                payload = {**request.data, "model_type": mtype}
                serializer = GenerationJobCreateSerializer(data=payload, context={"request": request})
                serializer.is_valid(raise_exception=True)
                dataset = serializer.validated_data.get("dataset")
                if dataset:
                    dataset = InstitutionalDataset.objects.select_for_update().get(pk=dataset.pk)
                    expected_version = serializer.validated_data.get("metadata_version")
                    if expected_version is not None and expected_version != dataset.metadata_version:
                        return Response(
                            {"metadata_version": "The dataset metadata version changed. Refresh and retry."},
                            status=status.HTTP_409_CONFLICT,
                        )
                preprocessing, privacy, overrides, version, fingerprint = _job_dataset_snapshots(dataset)
                job = serializer.save(
                    dataset=dataset,
                    created_by=request.user,
                    status=GenerationJob.Status.QUEUED,
                    preprocessing_config_snapshot=preprocessing,
                    privacy_config_snapshot=privacy,
                    column_overrides_snapshot=overrides,
                    metadata_version=version,
                    dataset_fingerprint=fingerprint,
                )
                created_jobs.append(job)
                if not settings.CELERY_TASK_ALWAYS_EAGER:
                    self._dispatch_job(job)
        if settings.CELERY_TASK_ALWAYS_EAGER:
            for job in created_jobs:
                self._dispatch_job(job)
        for job in created_jobs:
            job.refresh_from_db()
        return Response(GenerationJobSerializer(created_jobs, many=True).data, status=status.HTTP_201_CREATED)

    @action(detail=True, methods=["post"])
    def rerun(self, request, pk=None):
        """Clone an existing experiment into a fresh GenerationJob without overwriting history."""
        source_job = self.get_object()
        with transaction.atomic():
            new_job = GenerationJob.objects.create(
                workspace=source_job.workspace,
                dataset=source_job.dataset,
                model_type=source_job.model_type,
                num_rows=source_job.num_rows,
                epochs=source_job.epochs,
                batch_size=source_job.batch_size,
                random_seed=source_job.random_seed,
                model_config=source_job.model_config,
                preprocessing_config_snapshot=source_job.preprocessing_config_snapshot,
                privacy_config_snapshot=source_job.privacy_config_snapshot,
                column_overrides_snapshot=source_job.column_overrides_snapshot,
                preprocessing_decisions=source_job.preprocessing_decisions,
                dataset_fingerprint=source_job.dataset_fingerprint,
                metadata_version=source_job.metadata_version,
                status=GenerationJob.Status.QUEUED,
                created_by=request.user,
            )
            if not settings.CELERY_TASK_ALWAYS_EAGER:
                self._dispatch_job(new_job)
        if settings.CELERY_TASK_ALWAYS_EAGER:
            self._dispatch_job(new_job)
        new_job.refresh_from_db()
        return Response(GenerationJobSerializer(new_job).data, status=status.HTTP_201_CREATED)

    @action(detail=True, methods=["post"])
    def cancel(self, request, pk=None):
        job = self.get_object()
        cancellable = {
            GenerationJob.Status.PENDING,
            GenerationJob.Status.QUEUED,
            GenerationJob.Status.PROFILING,
            GenerationJob.Status.TRAINING,
            GenerationJob.Status.SAMPLING,
            GenerationJob.Status.VALIDATING,
            GenerationJob.Status.EVALUATING,
        }
        if job.status in cancellable:
            job.status = GenerationJob.Status.CANCELLED
            job.save(update_fields=["status"])
        return Response(GenerationJobSerializer(job).data)

    def destroy(self, request, *args, **kwargs):
        job = self.get_object()
        if job.output_file:
            path = settings.PROJECT_ROOT / job.output_file
            if path.exists():
                path.unlink()
        job_id = str(job.id)
        job.delete()
        log_audit_event(request.user, "delete_experiment", "GenerationJob", job_id)
        return Response(status=status.HTTP_204_NO_CONTENT)

    @action(detail=True, methods=["get"])
    def preview(self, request, pk=None):
        job = self.get_object()
        if job.status != GenerationJob.Status.COMPLETED or not job.output_file:
            return Response(
                {
                    "detail": f"Dataset is not available for preview (status: {job.status}). {job.error_message}".strip()
                },
                status=status.HTTP_400_BAD_REQUEST,
            )
        file_path = settings.PROJECT_ROOT / job.output_file
        if not file_path.exists():
            return Response(
                {"detail": "Generated CSV file could not be found on disk."},
                status=status.HTTP_404_NOT_FOUND,
            )
        try:
            limit = min(max(int(request.query_params.get("limit", 10)), 1), 100)
        except ValueError:
            return Response({"detail": "limit must be an integer."}, status=status.HTTP_400_BAD_REQUEST)
        df = pd.read_csv(file_path)
        return Response(
            {
                "job_id": str(job.id),
                "total_rows": len(df),
                "columns": list(df.columns),
                "rows": df.head(limit).to_dict(orient="records"),
            }
        )

    @action(detail=True, methods=["get"])
    def download(self, request, pk=None):
        job = self.get_object()
        if job.status != GenerationJob.Status.COMPLETED or not job.output_file:
            return Response(
                {
                    "detail": f"Dataset is not available for download (status: {job.status}). {job.error_message}".strip()
                },
                status=status.HTTP_400_BAD_REQUEST,
            )
        file_path = settings.PROJECT_ROOT / job.output_file
        if not file_path.exists():
            return Response(
                {"detail": "Generated CSV file could not be found on disk."},
                status=status.HTTP_404_NOT_FOUND,
            )
        log_audit_event(request.user, "download_dataset", "GenerationJob", str(job.id))
        return FileResponse(
            open(file_path, "rb"),
            as_attachment=True,
            filename=file_path.name,
            content_type="text/csv",
        )

    @action(detail=True, methods=["get"], url_path="report-pdf")
    def report_pdf(self, request, pk=None):
        job = self.get_object()
        if job.status != GenerationJob.Status.COMPLETED:
            return Response(
                {"detail": "Report is only available for completed experiments."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        pdf_bytes = build_experiment_pdf_report(job)
        log_audit_event(request.user, "export_report", "GenerationJob", str(job.id))
        response = HttpResponse(pdf_bytes, content_type="application/pdf")
        response["Content-Disposition"] = f'attachment; filename="experiment_{job.id}_report.pdf"'
        return response


class MLUtilityEvaluationListView(APIView):
    """List persisted ML utility evaluations scoped to the authenticated user."""

    def get(self, request):
        qs = MLUtilityEvaluation.objects.select_related("dataset", "generation_job").all()
        if not request.user.is_staff:
            qs = qs.filter(created_by=request.user)
        dataset_id = request.query_params.get("dataset")
        if dataset_id == "builtin":
            qs = qs.filter(dataset__isnull=True)
        elif dataset_id:
            qs = qs.filter(dataset_id=dataset_id)
        job_id = request.query_params.get("job")
        if job_id:
            qs = qs.filter(generation_job_id=job_id)
        group_id = request.query_params.get("experiment_group")
        if group_id:
            qs = qs.filter(experiment_group=group_id)
        return Response(MLUtilityEvaluationSerializer(qs, many=True).data)


class MLUtilityTargetsView(APIView):
    """Return recommended target variables and task types for a dataset."""

    def get(self, request):
        dataset_id = request.query_params.get("dataset")
        if dataset_id and dataset_id != "builtin":
            qs = InstitutionalDataset.objects.all()
            if not request.user.is_staff:
                qs = qs.filter(owner=request.user)
            dataset = qs.filter(id=dataset_id).first()
            if not dataset:
                return Response({"detail": "Dataset not found."}, status=status.HTTP_404_NOT_FOUND)
            raw_df = pd.read_csv(settings.PROJECT_ROOT / dataset.file_path)
            df, _ = _apply_preprocessing(raw_df, dataset.preprocessing_config or {})
            id_cols = [
                col for col, sdtype in dataset.column_overrides.items() if sdtype == "id"
            ] or dataset.profile_json.get("identifier_candidates", [])
            targets = recommend_ml_targets(df, identifier_columns=id_cols)
            return Response({"dataset_id": str(dataset.id), "targets": targets})

        default_path = settings.PROJECT_ROOT / "data" / "processed" / "student_training_data.csv"
        df = pd.read_csv(default_path)
        targets = recommend_ml_targets(df, identifier_columns=["student_id"])
        return Response({"dataset_id": "builtin", "targets": targets})


class MLUtilityRunView(APIView):
    """Run leak-free TRTR vs TSTR ML utility evaluation for one or more generation jobs."""

    def post(self, request):
        serializer = MLUtilityRunSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        jobs_qs = GenerationJob.objects.select_related("dataset").filter(id__in=data["job_ids"])
        if not request.user.is_staff:
            jobs_qs = jobs_qs.filter(created_by=request.user)
        jobs = list(jobs_qs)
        if len(jobs) != len(set(data["job_ids"])):
            return Response(
                {"detail": "One or more requested generation jobs were not found or are not accessible."},
                status=status.HTTP_404_NOT_FOUND,
            )

        non_completed = [str(j.id) for j in jobs if j.status != GenerationJob.Status.COMPLETED]
        if non_completed:
            return Response(
                {"detail": f"All compared jobs must be completed before ML utility evaluation: {non_completed}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        dataset_ids = {str(j.dataset_id) if j.dataset_id else "builtin" for j in jobs}
        if len(dataset_ids) > 1:
            return Response(
                {"detail": "Compared generation jobs must belong to the same dataset."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        fingerprints = {j.dataset_fingerprint for j in jobs}
        metadata_versions = {j.metadata_version for j in jobs}
        prep_configs = {repr(sorted((j.preprocessing_decisions or {}).items())) for j in jobs}
        if len(fingerprints) > 1 or len(metadata_versions) > 1 or len(prep_configs) > 1:
            return Response(
                {
                    "detail": (
                        "Compared generation jobs must share the same dataset version, fingerprint, "
                        "and preprocessing configuration."
                    )
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        seeds = data.get("seeds") or [data["random_seed"]]
        group_id = uuid.uuid4()
        created_evals = []
        with transaction.atomic():
            for job in jobs:
                ev = MLUtilityEvaluation.objects.create(
                    experiment_group=group_id,
                    dataset=job.dataset,
                    dataset_version=job.metadata_version,
                    dataset_fingerprint=job.dataset_fingerprint,
                    preprocessing_config=job.preprocessing_decisions or {},
                    generation_job=job,
                    model_name=job.get_model_type_display(),
                    target_column=data["target_column"],
                    task_type=data["task_type"],
                    algorithm=data["algorithm"],
                    test_size=data["test_size"],
                    random_seed=seeds[0],
                    seeds=seeds,
                    trtr_metrics={"seeds": seeds},
                    status=MLUtilityEvaluation.Status.PENDING,
                    created_by=request.user,
                )
                created_evals.append(ev)
                if not settings.CELERY_TASK_ALWAYS_EAGER:
                    ev_id = str(ev.id)
                    transaction.on_commit(lambda eid=ev_id: run_ml_utility_task.delay(eid))

        if settings.CELERY_TASK_ALWAYS_EAGER:
            for ev in created_evals:
                run_ml_utility_task.delay(str(ev.id))
                ev.refresh_from_db()

        return Response(
            MLUtilityEvaluationSerializer(created_evals, many=True).data,
            status=status.HTTP_201_CREATED,
        )


def _serialize_job_evaluation(job: GenerationJob) -> dict:
    """Serialize persisted evaluation metrics directly from GenerationJob.evaluation_json."""
    ej = job.evaluation_json if isinstance(job.evaluation_json, dict) else {}
    fidelity = ej.get("fidelity") if isinstance(ej.get("fidelity"), dict) else {}
    privacy = ej.get("privacy") if isinstance(ej.get("privacy"), dict) else {}
    ml_utility = ej.get("ml_utility") if isinstance(ej.get("ml_utility"), dict) else {}
    trtr = ml_utility.get("trtr") if isinstance(ml_utility.get("trtr"), dict) else {}
    tstr = ml_utility.get("tstr") if isinstance(ml_utility.get("tstr"), dict) else {}

    return {
        "id": str(job.id),
        "job_id": str(job.id),
        "dataset": str(job.dataset_id) if job.dataset_id else None,
        "dataset_name": job.dataset.name if job.dataset else "Built-in Student Training Data",
        "dataset_version": job.metadata_version,
        "metadata_version": job.metadata_version,
        "dataset_fingerprint": job.dataset_fingerprint,
        "model_type": job.model_type,
        "model_name": job.get_model_type_display(),
        "status": job.status,
        "training_row_count": job.training_row_count,
        "num_rows": job.num_rows,
        "random_seed": job.random_seed,
        "output_file": job.output_file,
        "evaluation_error": ej.get("evaluation_error") or None,
        "fidelity": fidelity or None,
        "privacy": privacy or None,
        "ml_utility": ml_utility or None,
        "suitability_assessment": ej.get("suitability_assessment") or None,
        "quality_overall": fidelity.get("quality_overall"),
        "column_shapes": fidelity.get("column_shapes"),
        "column_pair_trends": fidelity.get("column_pair_trends"),
        "data_validity": fidelity.get("data_validity"),
        "data_structure": fidelity.get("data_structure"),
        "wasserstein_mean": fidelity.get("wasserstein_mean"),
        "correlation_mae": fidelity.get("correlation_mae"),
        "rare_category_preservation": fidelity.get("rare_category_preservation"),
        "missing_value_similarity": fidelity.get("missing_value_similarity"),
        "new_row_synthesis": privacy.get("new_row_synthesis"),
        "dcr_baseline_protection": privacy.get("dcr_baseline_protection"),
        "disclosure_protection": privacy.get("disclosure_protection"),
        "dcr_mean": privacy.get("dcr_mean"),
        "dcr_min": privacy.get("dcr_min"),
        "dcr_p05": privacy.get("dcr_p05"),
        "exact_duplicate_rate": privacy.get("exact_duplicate_rate"),
        "near_duplicate_rate": privacy.get("near_duplicate_rate"),
        "membership_inference_risk": privacy.get("membership_inference_risk"),
        "privacy_risk_label": privacy.get("privacy_risk_label") or "",
        "status_accuracy": tstr.get("status_accuracy") if tstr.get("status_accuracy") is not None else trtr.get("status_accuracy"),
        "status_macro_f1": tstr.get("status_macro_f1") if tstr.get("status_macro_f1") is not None else trtr.get("status_macro_f1"),
        "final_score_r2": tstr.get("final_score_r2") if tstr.get("final_score_r2") is not None else trtr.get("final_score_r2"),
        "final_score_rmse": tstr.get("final_score_rmse") if tstr.get("final_score_rmse") is not None else trtr.get("final_score_rmse"),
        "evaluated_at": job.completed_at or job.created_at,
    }


def _filter_completed_evaluation_jobs(request, dataset_param: str | None, version_param: str | None):
    """Query completed GenerationJobs scoped by authenticated ownership, dataset, and metadata version."""
    qs = GenerationJob.objects.select_related("dataset", "created_by").filter(
        status=GenerationJob.Status.COMPLETED
    )
    if not request.user.is_staff:
        qs = qs.filter(created_by=request.user)

    if dataset_param == "builtin":
        qs = qs.filter(dataset__isnull=True)
    elif dataset_param and dataset_param != "all":
        uuid.UUID(str(dataset_param))
        qs = qs.filter(dataset_id=dataset_param)

    if version_param and version_param != "all":
        qs = qs.filter(metadata_version=int(version_param))

    return qs.order_by("-completed_at", "-created_at")


class EvaluationResultListView(APIView):
    """List persisted model evaluations from user-owned completed GenerationJobs."""

    def get(self, request):
        dataset_param = request.query_params.get("dataset")
        version_param = request.query_params.get("dataset_version") or request.query_params.get("metadata_version")
        try:
            jobs_qs = _filter_completed_evaluation_jobs(request, dataset_param, version_param)
        except ValueError:
            return Response(
                {"detail": "Invalid dataset UUID or dataset_version parameter."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if dataset_param is not None or version_param is not None or jobs_qs.exists():
            return Response([_serialize_job_evaluation(job) for job in jobs_qs])

        queryset = EvaluationResult.objects.all()
        serializer = EvaluationResultSerializer(queryset, many=True)
        return Response(serializer.data)


class RunEvaluationView(APIView):
    """Trigger re-evaluation of completed dataset jobs or comparative benchmark evaluation."""

    def post(self, request):
        payload = request.data if isinstance(request.data, dict) else {}
        dataset_param = payload.get("dataset")
        version_param = payload.get("dataset_version") or payload.get("metadata_version")
        job_ids = payload.get("job_ids")

        if dataset_param is not None or version_param is not None or job_ids:
            try:
                jobs_qs = _filter_completed_evaluation_jobs(
                    request,
                    str(dataset_param) if dataset_param is not None else None,
                    str(version_param) if version_param is not None else None,
                )
                if job_ids:
                    parsed_ids = [str(uuid.UUID(str(jid))) for jid in job_ids]
                    jobs_qs = jobs_qs.filter(id__in=parsed_ids)
            except ValueError:
                return Response(
                    {"detail": "Invalid dataset UUID, job_ids, or dataset_version parameter."},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            refreshed = []
            for job in jobs_qs:
                try:
                    evaluate_existing_job(job)
                except Exception as exc:
                    job.evaluation_json = {"evaluation_error": str(exc)}
                    job.save(update_fields=["evaluation_json"])
                refreshed.append(_serialize_job_evaluation(job))
            return Response(refreshed, status=status.HTTP_200_OK)

        run_comparative_evaluation_task.delay()
        results = EvaluationResult.objects.all()
        serializer = EvaluationResultSerializer(results, many=True)
        return Response(serializer.data, status=status.HTTP_200_OK)


class DashboardSummaryView(APIView):
    """Live overview metrics and recent activity scoped to the authenticated user."""

    def get(self, request):
        datasets_qs = InstitutionalDataset.objects.all()
        jobs_qs = GenerationJob.objects.all()
        logs_qs = AuditLog.objects.all()

        if not request.user.is_staff:
            datasets_qs = datasets_qs.filter(owner=request.user)
            jobs_qs = jobs_qs.filter(created_by=request.user)
            logs_qs = logs_qs.filter(user=request.user)

        return Response(
            {
                "total_datasets": datasets_qs.count(),
                "total_experiments": jobs_qs.count(),
                "completed_jobs": jobs_qs.filter(status=GenerationJob.Status.COMPLETED).count(),
                "failed_jobs": jobs_qs.filter(status=GenerationJob.Status.FAILED).count(),
                "latest_evaluations": EvaluationResultSerializer(
                    EvaluationResult.objects.all(), many=True
                ).data,
                "recent_experiments": GenerationJobSerializer(jobs_qs[:5], many=True).data,
                "recent_activity": AuditLogSerializer(logs_qs[:10], many=True).data,
            }
        )
