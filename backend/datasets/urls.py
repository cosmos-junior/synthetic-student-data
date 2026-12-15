"""URL routing for the datasets REST API."""

from django.urls import include, path
from rest_framework.routers import DefaultRouter

from .views import (
    AuthStatusView,
    AuthCsrfView,
    ChangePasswordView,
    DashboardSummaryView,
    EvaluationResultListView,
    GenerationJobViewSet,
    HealthCheckView,
    InstitutionalDatasetViewSet,
    LoginView,
    LogoutView,
    MLUtilityEvaluationListView,
    MLUtilityRunView,
    MLUtilityTargetsView,
    ProfileView,
    RegisterView,
    RefreshTokenView,
    RunEvaluationView,
    WorkspaceViewSet,
)

router = DefaultRouter()
router.register("workspaces", WorkspaceViewSet, basename="workspace")
router.register("datasets", InstitutionalDatasetViewSet, basename="institutional-dataset")
router.register("jobs", GenerationJobViewSet, basename="generation-job")

urlpatterns = [
    path("health/", HealthCheckView.as_view(), name="health-check"),
    path("auth/csrf/", AuthCsrfView.as_view(), name="auth-csrf"),
    path("auth/register/", RegisterView.as_view(), name="auth-register"),
    path("auth/login/", LoginView.as_view(), name="auth-login"),
    path("auth/status/", AuthStatusView.as_view(), name="auth-status"),
    path("auth/logout/", LogoutView.as_view(), name="auth-logout"),
    path("auth/refresh/", RefreshTokenView.as_view(), name="auth-refresh"),
    path("auth/me/", ProfileView.as_view(), name="auth-profile"),
    path("auth/change-password/", ChangePasswordView.as_view(), name="auth-change-password"),
    path("dashboard/summary/", DashboardSummaryView.as_view(), name="dashboard-summary"),
    path("ml-utility/", MLUtilityEvaluationListView.as_view(), name="ml-utility-list"),
    path("ml-utility/run/", MLUtilityRunView.as_view(), name="ml-utility-run"),
    path("ml-utility/targets/", MLUtilityTargetsView.as_view(), name="ml-utility-targets"),
    path("evaluations/", EvaluationResultListView.as_view(), name="evaluation-list"),
    path("evaluations/run/", RunEvaluationView.as_view(), name="evaluation-run"),
    path("", include(router.urls)),
]
