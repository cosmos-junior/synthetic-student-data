"""Django settings for the synthetic student data backend."""

import os
import sys
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from django.core.exceptions import ImproperlyConfigured

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Neon writes connection variables to .env.local. Django does not load dotenv
# files itself, so load only values that are not already set in the process.
ENV_LOCAL_PATH = PROJECT_ROOT / ".env.local"
if not os.environ.get("NEON_SKIP_ENV_LOCAL_LOAD", "").strip() and ENV_LOCAL_PATH.is_file():
    for line in ENV_LOCAL_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"").strip("'")
        if key:
            os.environ.setdefault(key, value)

DEPLOYMENT_ENV = os.environ.get("DJANGO_ENV", "development").strip().lower()
if DEPLOYMENT_ENV not in {"development", "test", "production"}:
    raise ImproperlyConfigured("DJANGO_ENV must be development, test, or production.")
IS_PRODUCTION = DEPLOYMENT_ENV == "production"
IS_TEST = DEPLOYMENT_ENV == "test" or (
    not IS_PRODUCTION and len(sys.argv) > 1 and sys.argv[1] == "test"
)
_TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}
USE_NEON_DATABASE = (
    os.environ.get("USE_NEON_DATABASE", "false").strip().lower() in _TRUTHY_ENV_VALUES
)
IS_DEVELOPMENT_NEON = DEPLOYMENT_ENV == "development" and not IS_TEST and USE_NEON_DATABASE
DEBUG = not IS_PRODUCTION and os.environ.get("DJANGO_DEBUG", "true").lower() == "true"

_DEFAULT_DEV_SECRET = "dev-only-insecure-key-change-in-production"
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", _DEFAULT_DEV_SECRET)
if IS_PRODUCTION and (
    not SECRET_KEY
    or SECRET_KEY == _DEFAULT_DEV_SECRET
    or len(SECRET_KEY) < 50
    or len(set(SECRET_KEY)) < 16
):
    raise ImproperlyConfigured(
        "Production requires a strong DJANGO_SECRET_KEY of at least 50 characters."
    )

_allowed_hosts = os.environ.get(
    "DJANGO_ALLOWED_HOSTS",
    "" if IS_PRODUCTION else "localhost,127.0.0.1",
)
ALLOWED_HOSTS = [
    host.strip()
    for host in _allowed_hosts.split(",")
    if host.strip()
]
if IS_PRODUCTION and (not ALLOWED_HOSTS or "*" in ALLOWED_HOSTS):
    raise ImproperlyConfigured(
        "Production requires an explicit DJANGO_ALLOWED_HOSTS list without wildcards."
    )

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "corsheaders",
    "rest_framework",
    "rest_framework.authtoken",
    "drf_spectacular",
    "datasets",
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

def _parse_postgres_url(url_value: str, env_var: str = "DATABASE_URL") -> dict:
    """Parse and validate a PostgreSQL connection URL without exposing credentials."""
    try:
        parsed = urlparse(url_value)
        scheme = (parsed.scheme or "").strip().lower()
        if scheme not in {"postgres", "postgresql"}:
            raise ValueError("Unsupported URL scheme.")
        db_name = unquote(parsed.path.lstrip("/"))
        user = unquote(parsed.username or "")
        password = unquote(parsed.password or "")
        host = parsed.hostname or ""
        port = parsed.port or 5432
        sslmode = parse_qs(parsed.query).get("sslmode", ["require"])[0].strip().lower()
    except (TypeError, ValueError) as exc:
        raise ImproperlyConfigured(
            f"{env_var} must be a valid PostgreSQL connection URL."
        ) from exc

    if not all((db_name, user, password, host)):
        raise ImproperlyConfigured(
            f"{env_var} must include database, user, password, and host."
        )
    if not 1 <= port <= 65535:
        raise ImproperlyConfigured(
            "PostgreSQL port must be an integer between 1 and 65535."
        )
    if sslmode not in {"require", "verify-ca", "verify-full"}:
        raise ImproperlyConfigured(
            f"PostgreSQL SSL mode in {env_var} must require TLS: use require, verify-ca, or verify-full."
        )
    return {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": db_name,
        "USER": user,
        "PASSWORD": password,
        "HOST": host,
        "PORT": port,
        "CONN_MAX_AGE": 0,
        "OPTIONS": {"sslmode": sslmode},
    }


def _build_split_postgres_config() -> dict:
    """Build and validate PostgreSQL configuration from split environment variables."""
    required_postgres_vars = (
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_SSLMODE",
    )
    missing_postgres_vars = [
        name for name in required_postgres_vars if not os.environ.get(name, "").strip()
    ]
    if missing_postgres_vars:
        raise ImproperlyConfigured(
            "Production requires PostgreSQL settings: "
            + ", ".join(missing_postgres_vars)
            + ". Obtain connection values from the Neon or Supabase dashboard."
        )

    postgres_db = os.environ["POSTGRES_DB"].strip()
    postgres_user = os.environ["POSTGRES_USER"].strip()
    postgres_password = os.environ["POSTGRES_PASSWORD"]
    postgres_host = os.environ["POSTGRES_HOST"].strip()
    postgres_port = os.environ["POSTGRES_PORT"].strip()
    try:
        postgres_port_number = int(postgres_port)
    except ValueError as exc:
        raise ImproperlyConfigured(
            "POSTGRES_PORT must be an integer between 1 and 65535."
        ) from exc
    postgres_sslmode = os.environ["POSTGRES_SSLMODE"].strip().lower()

    if not 1 <= postgres_port_number <= 65535:
        raise ImproperlyConfigured(
            "POSTGRES_PORT must be an integer between 1 and 65535."
        )
    if postgres_sslmode not in {"require", "verify-ca", "verify-full"}:
        raise ImproperlyConfigured(
            "Production POSTGRES_SSLMODE must require TLS: use require, "
            "verify-ca, or verify-full."
        )
    return {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": postgres_db,
        "USER": postgres_user,
        "PASSWORD": postgres_password,
        "HOST": postgres_host,
        "PORT": postgres_port_number,
        "CONN_MAX_AGE": 0,
        "OPTIONS": {"sslmode": postgres_sslmode},
    }


def _resolve_databases() -> dict:
    """Resolve SQLite or PostgreSQL database settings with fail-closed validation."""
    if IS_TEST or not (IS_PRODUCTION or IS_DEVELOPMENT_NEON):
        return {
            "default": {
                "ENGINE": "django.db.backends.sqlite3",
                "NAME": BASE_DIR / "db.sqlite3",
            }
        }

    database_url = os.environ.get("DATABASE_URL", "").strip()
    unpooled_url = os.environ.get("DATABASE_URL_UNPOOLED", "").strip()
    split_postgres_configured = all(
        os.environ.get(name, "").strip()
        for name in (
            "POSTGRES_DB",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
            "POSTGRES_HOST",
            "POSTGRES_PORT",
            "POSTGRES_SSLMODE",
        )
    )

    if IS_DEVELOPMENT_NEON:
        if not database_url:
            raise ImproperlyConfigured(
                "Development Neon mode (USE_NEON_DATABASE=true) requires a valid PostgreSQL DATABASE_URL."
            )
        databases = {"default": _parse_postgres_url(database_url, "DATABASE_URL")}
    elif database_url and not split_postgres_configured:
        databases = {"default": _parse_postgres_url(database_url, "DATABASE_URL")}
    else:
        databases = {"default": _build_split_postgres_config()}

    # Use Neon's pooled URL as 'default' for runtime traffic while keeping the
    # unpooled endpoint available via the 'direct' alias for direct DB ops/migrations.
    if unpooled_url:
        databases["direct"] = _parse_postgres_url(unpooled_url, "DATABASE_URL_UNPOOLED")

    return databases


DATABASES = _resolve_databases()

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
        "OPTIONS": {"min_length": 12},
    },
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

CORS_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "CORS_ALLOWED_ORIGINS",
        "" if IS_PRODUCTION else "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if o.strip()
]
if DEBUG:
    CORS_ALLOWED_ORIGIN_REGEXES = [r"^http://(localhost|127\.0\.0\.1):\d+$"]
CSRF_TRUSTED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "CSRF_TRUSTED_ORIGINS",
        "" if IS_PRODUCTION else "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
CORS_ALLOW_CREDENTIALS = True

# Security headers & cookie hardening
SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = "DENY"
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
CSRF_COOKIE_HTTPONLY = True
CSRF_COOKIE_SAMESITE = "Lax"
SECURE_REFERRER_POLICY = "same-origin"
SECURE_CROSS_ORIGIN_OPENER_POLICY = "same-origin"
AUTH_TOKEN_COOKIE_NAME = "synthlab_auth"
AUTH_TOKEN_COOKIE_SAMESITE = os.environ.get("AUTH_TOKEN_COOKIE_SAMESITE", "Lax").strip()
if AUTH_TOKEN_COOKIE_SAMESITE not in {"Lax", "Strict", "None"}:
    raise ImproperlyConfigured("AUTH_TOKEN_COOKIE_SAMESITE must be Lax, Strict, or None.")
AUTH_TOKEN_COOKIE_SECURE = IS_PRODUCTION
if IS_PRODUCTION:
    SECURE_SSL_REDIRECT = os.environ.get("DJANGO_SECURE_SSL_REDIRECT", "true").lower() == "true"
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_HSTS_SECONDS = 31536000
    SECURE_HSTS_INCLUDE_SUBDOMAINS = True

try:
    API_TOKEN_TTL_SECONDS = int(os.environ.get("API_TOKEN_TTL_SECONDS", "604800"))
except ValueError as exc:
    raise ImproperlyConfigured("API_TOKEN_TTL_SECONDS must be a positive integer.") from exc
if API_TOKEN_TTL_SECONDS <= 0:
    raise ImproperlyConfigured("API_TOKEN_TTL_SECONDS must be a positive integer.")

REDIS_URL = os.environ.get("REDIS_URL", "").strip()
if IS_PRODUCTION and not REDIS_URL:
    raise ImproperlyConfigured("Production requires REDIS_URL for shared throttling.")
if REDIS_URL:
    redis_parts = urlparse(REDIS_URL)
    if redis_parts.scheme not in {"redis", "rediss"} or not redis_parts.netloc:
        raise ImproperlyConfigured("REDIS_URL must be a redis:// or rediss:// URL.")
if REDIS_URL:
    CACHES = {
        "default": {
            "BACKEND": "django.core.cache.backends.redis.RedisCache",
            "LOCATION": REDIS_URL,
        }
    }
else:
    CACHES = {
        "default": {
            "BACKEND": "django.core.cache.backends.locmem.LocMemCache",
            "LOCATION": "synthlab-default-cache",
        }
    }

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [
        "datasets.authentication.ExpiringTokenAuthentication",
        "rest_framework.authentication.SessionAuthentication",
    ],
    "DEFAULT_PERMISSION_CLASSES": [
        "rest_framework.permissions.IsAuthenticated",
    ],
    "DEFAULT_THROTTLE_CLASSES": [
        "rest_framework.throttling.AnonRateThrottle",
        "rest_framework.throttling.UserRateThrottle",
    ],
    "DEFAULT_THROTTLE_RATES": {
        "anon": "60/minute",
        "user": "300/minute",
        "auth": "15/minute",
    },
    "DEFAULT_SCHEMA_CLASS": "drf_spectacular.openapi.AutoSchema",
}

SPECTACULAR_SETTINGS = {
    "TITLE": "Synthetic Student Data Platform API",
    "DESCRIPTION": "Privacy-aware synthetic tabular data generation, profiling, and evaluation API.",
    "VERSION": "1.0.0",
}

# Celery & Redis configuration (eager mode enabled by default for local/test without Redis)
CELERY_BROKER_URL = os.environ.get("CELERY_BROKER_URL", "redis://127.0.0.1:6379/0")
CELERY_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", "redis://127.0.0.1:6379/0")
CELERY_TASK_ALWAYS_EAGER = os.environ.get("CELERY_TASK_ALWAYS_EAGER", "true").lower() == "true"
CELERY_TASK_EAGER_PROPAGATES = True

# Private upload limits
DATA_UPLOAD_MAX_MEMORY_SIZE = 26 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 26 * 1024 * 1024

