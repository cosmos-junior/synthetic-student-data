"""DRF serializers for auth, workspaces, datasets, experiments, and evaluations."""

from django.contrib.auth import authenticate, get_user_model
from django.core.exceptions import ValidationError as DjangoValidationError
from django.contrib.auth.password_validation import validate_password
from rest_framework import serializers

from .models import (
    AuditLog,
    EvaluationResult,
    GenerationJob,
    InstitutionalDataset,
    MLUtilityEvaluation,
    Workspace,
)

User = get_user_model()
ACCOUNT_DETAILS_UNAVAILABLE = "The supplied account details could not be used."


def validate_password_for_user(password: str, user) -> None:
    try:
        validate_password(password, user=user)
    except DjangoValidationError as exc:
        raise serializers.ValidationError({"password": exc.messages}) from exc


class RegisterSerializer(serializers.ModelSerializer):
    """Registers a new researcher account with full name, unique email, and password confirmation."""

    full_name = serializers.CharField(max_length=150, required=False, allow_blank=True, write_only=True)
    username = serializers.CharField(
        min_length=3,
        max_length=User._meta.get_field("username").max_length,
        validators=User._meta.get_field("username").validators,
    )
    email = serializers.EmailField(required=True)
    password = serializers.CharField(write_only=True, min_length=12)
    confirm_password = serializers.CharField(write_only=True)
    terms_accepted = serializers.BooleanField(write_only=True)

    class Meta:
        model = User
        fields = ["id", "full_name", "username", "email", "password", "confirm_password", "terms_accepted"]

    def validate_email(self, value: str) -> str:
        return value.strip().lower()

    def validate(self, attrs: dict) -> dict:
        if (
            User.objects.filter(username__iexact=attrs["username"]).exists()
            or User.objects.filter(email__iexact=attrs["email"]).exists()
        ):
            raise serializers.ValidationError(ACCOUNT_DETAILS_UNAVAILABLE)
        if attrs.get("password") != attrs.get("confirm_password"):
            raise serializers.ValidationError({"confirm_password": "Passwords do not match."})
        if not attrs.get("terms_accepted"):
            raise serializers.ValidationError({"terms_accepted": "You must accept the terms and privacy notice."})
        candidate = User(username=attrs["username"], email=attrs["email"])
        validate_password_for_user(attrs["password"], candidate)
        return attrs

    def create(self, validated_data: dict):
        full_name = validated_data.pop("full_name", "").strip()
        validated_data.pop("confirm_password", None)
        validated_data.pop("terms_accepted", None)
        parts = full_name.split(None, 1) if full_name else []
        first_name = parts[0] if parts else ""
        last_name = parts[1] if len(parts) > 1 else ""

        return User.objects.create_user(
            username=validated_data["username"],
            email=validated_data["email"],
            password=validated_data["password"],
            first_name=first_name,
            last_name=last_name,
        )


class LoginSerializer(serializers.Serializer):
    """Authenticates a user via username or email and password."""

    identifier = serializers.CharField(required=False)
    username = serializers.CharField(required=False)
    password = serializers.CharField(write_only=True)
    remember_me = serializers.BooleanField(required=False, default=True)

    def validate(self, attrs: dict) -> dict:
        ident = (attrs.get("identifier") or attrs.get("username") or "").strip()
        password = attrs.get("password", "")
        if not ident or not password:
            raise serializers.ValidationError("Invalid username/email or password.")

        lookup_username = ident
        if "@" in ident:
            matched = User.objects.filter(email__iexact=ident).first()
            if matched:
                lookup_username = matched.username

        user = authenticate(username=lookup_username, password=password)
        if not user or not user.is_active:
            raise serializers.ValidationError("Invalid username/email or password.")
        attrs["user"] = user
        return attrs


class ChangePasswordSerializer(serializers.Serializer):
    current_password = serializers.CharField(write_only=True)
    new_password = serializers.CharField(write_only=True, min_length=12)
    confirm_password = serializers.CharField(write_only=True)
    remember_me = serializers.BooleanField(required=False, default=True, write_only=True)

    def validate(self, attrs: dict) -> dict:
        user = self.context["request"].user
        if not user.check_password(attrs["current_password"]):
            raise serializers.ValidationError({"current_password": "Current password is incorrect."})
        if attrs["new_password"] != attrs["confirm_password"]:
            raise serializers.ValidationError({"confirm_password": "New passwords do not match."})
        validate_password_for_user(attrs["new_password"], user)
        return attrs


class RefreshTokenSerializer(serializers.Serializer):
    remember_me = serializers.BooleanField(required=False, default=True)


class UserProfileSerializer(serializers.ModelSerializer):
    full_name = serializers.SerializerMethodField()

    class Meta:
        model = User
        fields = ["id", "username", "email", "full_name", "is_staff", "date_joined"]
        read_only_fields = fields

    def get_full_name(self, obj) -> str:
        return f"{obj.first_name} {obj.last_name}".strip()


class WorkspaceSerializer(serializers.ModelSerializer):
    dataset_count = serializers.IntegerField(source="datasets.count", read_only=True)
    experiment_count = serializers.IntegerField(source="experiments.count", read_only=True)

    class Meta:
        model = Workspace
        fields = ["id", "name", "description", "dataset_count", "experiment_count", "created_at"]
        read_only_fields = ["id", "dataset_count", "experiment_count", "created_at"]


class InstitutionalDatasetSerializer(serializers.ModelSerializer):
    owner_username = serializers.CharField(source="owner.username", read_only=True)
    category_display = serializers.CharField(source="get_category_display", read_only=True)

    class Meta:
        model = InstitutionalDataset
        fields = [
            "id",
            "workspace",
            "name",
            "description",
            "category",
            "category_display",
            "original_filename",
            "file_size_bytes",
            "file_sha256",
            "row_count",
            "column_count",
            "authorization_confirmed",
            "profile_json",
            "metadata_json",
            "column_overrides",
            "preprocessing_config",
            "preprocessing_history",
            "metadata_version",
            "metadata_confirmed",
            "validation_warnings",
            "quasi_identifier_columns",
            "sensitive_attribute_columns",
            "direct_identifier_columns",
            "owner_username",
            "created_at",
            "updated_at",
        ]
        read_only_fields = fields


class MetadataConfirmSerializer(serializers.Serializer):
    column_overrides = serializers.DictField(child=serializers.CharField())
    preprocessing_config = serializers.DictField(required=False)
    quasi_identifier_columns = serializers.ListField(
        child=serializers.CharField(), required=False
    )
    sensitive_attribute_columns = serializers.ListField(
        child=serializers.CharField(), required=False
    )
    direct_identifier_columns = serializers.ListField(
        child=serializers.CharField(), required=False
    )
    privacy_excluded_columns = serializers.ListField(
        child=serializers.CharField(), required=False
    )
    metadata_version = serializers.IntegerField(required=False, min_value=1)
    outlier_treatments = serializers.ListField(
        child=serializers.DictField(), required=False
    )
    category_standardisations = serializers.ListField(
        child=serializers.DictField(), required=False
    )


class GenerationJobCreateSerializer(serializers.ModelSerializer):
    """Validates parameters for launching a synthetic data generation experiment."""

    dataset = serializers.PrimaryKeyRelatedField(
        queryset=InstitutionalDataset.objects.all(),
        required=False,
        allow_null=True,
    )
    workspace = serializers.PrimaryKeyRelatedField(
        queryset=Workspace.objects.all(),
        required=False,
        allow_null=True,
    )
    random_seed = serializers.IntegerField(required=False, default=42)
    model_config = serializers.JSONField(required=False, default=dict)
    metadata_version = serializers.IntegerField(required=False, min_value=1)

    class Meta:
        model = GenerationJob
        fields = [
            "workspace",
            "dataset",
            "model_type",
            "num_rows",
            "epochs",
            "batch_size",
            "random_seed",
            "model_config",
            "metadata_version",
        ]

    def validate_num_rows(self, value: int) -> int:
        if not 10 <= value <= 10000:
            raise serializers.ValidationError("num_rows must be between 10 and 10000.")
        return value

    def validate_epochs(self, value: int) -> int:
        if not 1 <= value <= 2000:
            raise serializers.ValidationError("epochs must be between 1 and 2000.")
        return value

    def validate(self, attrs: dict) -> dict:
        request = self.context.get("request")
        dataset = attrs.get("dataset")
        if dataset and request and not request.user.is_staff and dataset.owner != request.user:
            raise serializers.ValidationError({"dataset": "You do not have access to this dataset."})
        if dataset and attrs.get("metadata_version") not in (None, dataset.metadata_version):
            raise serializers.ValidationError(
                {"metadata_version": "The dataset metadata version changed. Refresh and retry."}
            )
        workspace = attrs.get("workspace")
        if workspace and request and not request.user.is_staff and workspace.owner != request.user:
            raise serializers.ValidationError({"workspace": "You do not have access to this workspace."})

        model_type = attrs.get("model_type")
        batch_size = attrs.get("batch_size", 500)
        if batch_size < 10:
            raise serializers.ValidationError({"batch_size": "batch_size must be at least 10."})
        if model_type == GenerationJob.ModelType.CTGAN and batch_size % 10 != 0:
            raise serializers.ValidationError(
                {"batch_size": "CTGAN requires batch_size to be divisible by pac (10)."}
            )
        return attrs


class GenerationJobSerializer(serializers.ModelSerializer):
    """Full representation of a generation experiment."""

    model_type_display = serializers.CharField(source="get_model_type_display", read_only=True)
    created_by_username = serializers.CharField(source="created_by.username", read_only=True)
    dataset_name = serializers.CharField(
        source="dataset.name", read_only=True, default="Built-in Student Training Data"
    )

    class Meta:
        model = GenerationJob
        fields = [
            "id",
            "workspace",
            "dataset",
            "dataset_name",
            "dataset_fingerprint",
            "metadata_version",
            "preprocessing_decisions",
            "preprocessing_config_snapshot",
            "privacy_config_snapshot",
            "column_overrides_snapshot",
            "model_type",
            "model_type_display",
            "num_rows",
            "epochs",
            "batch_size",
            "random_seed",
            "training_row_count",
            "sdv_version",
            "model_config",
            "status",
            "output_file",
            "validation_passed",
            "validation_errors",
            "summary_stats",
            "evaluation_json",
            "error_message",
            "duration_seconds",
            "fidelity_eval_version",
            "privacy_eval_version",
            "created_by_username",
            "created_at",
            "started_at",
            "completed_at",
        ]
        read_only_fields = fields


class EvaluationResultSerializer(serializers.ModelSerializer):
    """Serializes comparative model evaluation metrics."""

    class Meta:
        model = EvaluationResult
        fields = [
            "id",
            "model_name",
            "quality_overall",
            "column_shapes",
            "column_pair_trends",
            "data_validity",
            "data_structure",
            "new_row_synthesis",
            "dcr_baseline_protection",
            "disclosure_protection",
            "dcr_mean",
            "dcr_min",
            "dcr_p05",
            "exact_duplicate_rate",
            "near_duplicate_rate",
            "membership_inference_risk",
            "privacy_risk_label",
            "status_accuracy",
            "status_macro_f1",
            "final_score_r2",
            "final_score_rmse",
            "evaluated_at",
        ]


class MLUtilityEvaluationSerializer(serializers.ModelSerializer):
    dataset_name = serializers.CharField(
        source="dataset.name", read_only=True, default="Built-in Student Training Data"
    )

    class Meta:
        model = MLUtilityEvaluation
        fields = [
            "id",
            "experiment_group",
            "dataset",
            "dataset_name",
            "dataset_version",
            "dataset_fingerprint",
            "preprocessing_config",
            "generation_job",
            "model_name",
            "target_column",
            "task_type",
            "algorithm",
            "test_size",
            "random_seed",
            "seeds",
            "successful_repetitions",
            "trtr_metrics",
            "tstr_metrics",
            "status",
            "error_message",
            "created_at",
            "completed_at",
        ]
        read_only_fields = fields


class MLUtilityRunSerializer(serializers.Serializer):
    job_ids = serializers.ListField(
        child=serializers.UUIDField(),
        min_length=1,
    )
    target_column = serializers.CharField(max_length=128)
    task_type = serializers.ChoiceField(choices=MLUtilityEvaluation.TaskType.choices)
    algorithm = serializers.ChoiceField(
        choices=["random_forest", "logistic_regression", "ridge", "gradient_boosting"],
        default="random_forest",
    )
    test_size = serializers.FloatField(default=0.2, min_value=0.1, max_value=0.5)
    random_seed = serializers.IntegerField(default=42)
    seeds = serializers.ListField(
        child=serializers.IntegerField(),
        required=False,
        min_length=1,
        max_length=5,
    )


class AuditLogSerializer(serializers.ModelSerializer):
    username = serializers.CharField(source="user.username", read_only=True)

    class Meta:
        model = AuditLog
        fields = ["id", "username", "action", "resource_type", "resource_id", "details", "created_at"]
