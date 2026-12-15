"""Root URL configuration for the synthetic student data backend."""

from django.contrib import admin
from django.urls import include, path
from drf_spectacular.views import SpectacularAPIView, SpectacularSwaggerView
from datasets.views import LegacyTokenLoginView

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/auth/token/", LegacyTokenLoginView.as_view(), name="api-token-auth"),
    path("api/schema/", SpectacularAPIView.as_view(), name="api-schema"),
    path("api/docs/", SpectacularSwaggerView.as_view(url_name="api-schema"), name="api-docs"),
    path("api/", include("datasets.urls")),
]
