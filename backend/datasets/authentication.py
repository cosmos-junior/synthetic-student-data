from datetime import timedelta

from django.conf import settings
from django.utils import timezone
from rest_framework.authentication import (
    SessionAuthentication,
    TokenAuthentication,
    get_authorization_header,
)
from rest_framework.exceptions import AuthenticationFailed


class ExpiringTokenAuthentication(TokenAuthentication):
    def authenticate(self, request):
        if get_authorization_header(request):
            return super().authenticate(request)

        key = request._request.COOKIES.get(settings.AUTH_TOKEN_COOKIE_NAME)
        if not key:
            return None

        user, token = self.authenticate_credentials(key)
        if request.method not in ("GET", "HEAD", "OPTIONS", "TRACE"):
            SessionAuthentication().enforce_csrf(request)
        return user, token

    def authenticate_credentials(self, key):
        user, token = super().authenticate_credentials(key)
        expires_at = token.created + timedelta(seconds=settings.API_TOKEN_TTL_SECONDS)
        if expires_at <= timezone.now():
            raise AuthenticationFailed(
                "Authentication token expired. Sign in again to continue.",
                code="token_expired",
            )
        return user, token
