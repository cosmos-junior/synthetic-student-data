import json
import os
import subprocess
import sys
from pathlib import Path

from django.test import SimpleTestCase


BACKEND_DIR = Path(__file__).resolve().parents[1]
SETTINGS_PROBE = """
import json
from django.core.exceptions import ImproperlyConfigured

try:
    from config import settings
except ImproperlyConfigured as exc:
    print(str(exc), file=__import__("sys").stderr)
    raise SystemExit(2)

database = settings.DATABASES["default"]
direct = settings.DATABASES.get("direct")
print(json.dumps({
    "engine": database["ENGINE"],
    "name": str(database["NAME"]),
    "host": database.get("HOST", ""),
    "port": database.get("PORT", ""),
    "sslmode": database.get("OPTIONS", {}).get("sslmode", ""),
    "conn_max_age": database.get("CONN_MAX_AGE"),
    "aliases": sorted(settings.DATABASES.keys()),
    "direct_host": direct.get("HOST", "") if direct else "",
}))
"""

PRODUCTION_ENV = {
    "DJANGO_ENV": "production",
    "DJANGO_SECRET_KEY": "test-only-secret-key-with-sufficient-length-1234567890",
    "DJANGO_ALLOWED_HOSTS": "api.example.test",
    "REDIS_URL": "redis://localhost:6379/0",
    "POSTGRES_DB": "synthlab_test",
    "POSTGRES_USER": "synthlab_test_user",
    "POSTGRES_PASSWORD": "test-only-password",
    "POSTGRES_HOST": "db.example.test",
    "POSTGRES_PORT": "5432",
    "POSTGRES_SSLMODE": "require",
}


class DatabaseSettingsTests(SimpleTestCase):
    def run_settings_probe(self, overrides):
        env = os.environ.copy()
        env["NEON_SKIP_ENV_LOCAL_LOAD"] = "true"
        for key in (
            "DJANGO_ENV",
            "DJANGO_SECRET_KEY",
            "DJANGO_DEBUG",
            "DJANGO_ALLOWED_HOSTS",
            "REDIS_URL",
            "POSTGRES_DB",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
            "POSTGRES_HOST",
            "POSTGRES_PORT",
            "POSTGRES_SSLMODE",
            "DATABASE_URL",
            "DATABASE_URL_UNPOOLED",
            "USE_NEON_DATABASE",
        ):
            env.pop(key, None)
        env.update(overrides)
        return subprocess.run(
            [sys.executable, "-c", SETTINGS_PROBE],
            cwd=BACKEND_DIR,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_production_configuration_error(self, overrides, expected_message):
        result = self.run_settings_probe({**PRODUCTION_ENV, **overrides})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(expected_message, result.stderr)
        self.assertNotIn(PRODUCTION_ENV["POSTGRES_PASSWORD"], result.stderr)

    def test_development_without_postgres_variables_uses_existing_sqlite_path(self):
        result = self.run_settings_probe({"DJANGO_ENV": "development"})
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(result.stdout)
        self.assertEqual(config["engine"], "django.db.backends.sqlite3")
        self.assertEqual(Path(config["name"]).name, "db.sqlite3")
        self.assertEqual(Path(config["name"]).parent.name, "backend")

    def test_development_ignores_postgres_variables_and_keeps_sqlite(self):
        result = self.run_settings_probe(
            {
                "DJANGO_ENV": "development",
                "POSTGRES_DB": "must_not_be_selected",
                "POSTGRES_HOST": "db.example.test",
            }
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout)["engine"],
            "django.db.backends.sqlite3",
        )

    def test_production_without_database_name_fails_instead_of_using_sqlite(self):
        self.assert_production_configuration_error(
            {"POSTGRES_DB": ""},
            "POSTGRES_DB",
        )

    def test_production_requires_database_user(self):
        self.assert_production_configuration_error(
            {"POSTGRES_USER": ""},
            "POSTGRES_USER",
        )

    def test_production_requires_database_password(self):
        self.assert_production_configuration_error(
            {"POSTGRES_PASSWORD": ""},
            "POSTGRES_PASSWORD",
        )

    def test_production_requires_database_host(self):
        self.assert_production_configuration_error(
            {"POSTGRES_HOST": ""},
            "POSTGRES_HOST",
        )

    def test_production_requires_database_port(self):
        self.assert_production_configuration_error(
            {"POSTGRES_PORT": ""},
            "POSTGRES_PORT",
        )

    def test_production_rejects_invalid_port(self):
        for port in ("not-a-port", "0", "65536"):
            with self.subTest(port=port):
                self.assert_production_configuration_error(
                    {"POSTGRES_PORT": port},
                    "POSTGRES_PORT must be an integer",
                )

    def test_production_requires_ssl_mode(self):
        self.assert_production_configuration_error(
            {"POSTGRES_SSLMODE": ""},
            "POSTGRES_SSLMODE",
        )

    def test_production_rejects_ssl_modes_that_do_not_require_tls(self):
        self.assert_production_configuration_error(
            {"POSTGRES_SSLMODE": "prefer"},
            "must require TLS",
        )

    def test_valid_production_configuration_uses_postgresql_and_ssl(self):
        result = self.run_settings_probe(PRODUCTION_ENV)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(result.stdout)
        self.assertEqual(config["engine"], "django.db.backends.postgresql")
        self.assertEqual(config["name"], PRODUCTION_ENV["POSTGRES_DB"])
        self.assertEqual(config["host"], PRODUCTION_ENV["POSTGRES_HOST"])
        self.assertEqual(config["port"], 5432)
        self.assertEqual(config["sslmode"], "require")
        self.assertEqual(config["conn_max_age"], 0)

    def test_valid_production_configuration_accepts_neon_database_url(self):
        neon_url = (
            "postgresql://neon_user:neon-password"
            "@db.example.test:5432/neon_database?sslmode=require"
        )
        result = self.run_settings_probe(
            {
                "DJANGO_ENV": "production",
                "DJANGO_SECRET_KEY": "test-only-secret-key-with-sufficient-length-1234567890",
                "DJANGO_ALLOWED_HOSTS": "api.example.test",
                "REDIS_URL": "redis://localhost:6379/0",
                "DATABASE_URL": neon_url,
            }
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(result.stdout)
        self.assertEqual(config["engine"], "django.db.backends.postgresql")
        self.assertEqual(config["name"], "neon_database")
        self.assertEqual(config["host"], "db.example.test")
        self.assertEqual(config["port"], 5432)
        self.assertEqual(config["sslmode"], "require")
        self.assertEqual(config["conn_max_age"], 0)

    def test_production_can_use_stronger_ssl_verification_modes(self):
        for sslmode in ("verify-ca", "verify-full"):
            with self.subTest(sslmode=sslmode):
                result = self.run_settings_probe(
                    {**PRODUCTION_ENV, "POSTGRES_SSLMODE": sslmode}
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["sslmode"], sslmode)

    def test_development_with_use_neon_database_truthy_uses_postgresql_and_pooled_default(self):
        pooled_url = (
            "postgresql://neon_user:test-only-pw"
            "@ep-example-pooler.us-east-2.aws.neon.tech:5432/neondb?sslmode=require"
        )
        unpooled_url = (
            "postgresql://neon_user:test-only-pw"
            "@ep-example.us-east-2.aws.neon.tech:5432/neondb?sslmode=require"
        )
        for truthy in ("1", "true", "yes", "on", "TRUE", " Yes "):
            with self.subTest(use_neon=truthy):
                result = self.run_settings_probe(
                    {
                        "DJANGO_ENV": "development",
                        "USE_NEON_DATABASE": truthy,
                        "DATABASE_URL": pooled_url,
                        "DATABASE_URL_UNPOOLED": unpooled_url,
                    }
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                config = json.loads(result.stdout)
                self.assertEqual(config["engine"], "django.db.backends.postgresql")
                self.assertEqual(config["name"], "neondb")
                self.assertEqual(config["host"], "ep-example-pooler.us-east-2.aws.neon.tech")
                self.assertEqual(config["port"], 5432)
                self.assertEqual(config["sslmode"], "require")
                self.assertEqual(config["aliases"], ["default", "direct"])
                self.assertEqual(config["direct_host"], "ep-example.us-east-2.aws.neon.tech")

        for falsy in ("false", "0", "no", "off", ""):
            with self.subTest(use_neon=falsy):
                result = self.run_settings_probe(
                    {
                        "DJANGO_ENV": "development",
                        "USE_NEON_DATABASE": falsy,
                        "DATABASE_URL": pooled_url,
                    }
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                config = json.loads(result.stdout)
                self.assertEqual(config["engine"], "django.db.backends.sqlite3")
                self.assertEqual(config["aliases"], ["default"])

    def test_development_with_neon_enabled_and_missing_or_invalid_database_url_raises(self):
        for bad_env in (
            {"DJANGO_ENV": "development", "USE_NEON_DATABASE": "true"},
            {"DJANGO_ENV": "development", "USE_NEON_DATABASE": "true", "DATABASE_URL": ""},
            {"DJANGO_ENV": "development", "USE_NEON_DATABASE": "true", "DATABASE_URL": "sqlite:///db.sqlite3"},
            {"DJANGO_ENV": "development", "USE_NEON_DATABASE": "true", "DATABASE_URL": "postgresql://host-only/db"},
            {
                "DJANGO_ENV": "development",
                "USE_NEON_DATABASE": "true",
                "DATABASE_URL": "postgresql://u:secret-pw@ep-example.neon.tech/db?sslmode=disable",
            },
        ):
            with self.subTest(bad_env=bad_env):
                result = self.run_settings_probe(bad_env)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr.strip())
                self.assertNotIn("secret-pw", result.stderr)

    def test_test_environment_remains_sqlite_even_when_neon_is_enabled(self):
        pooled_url = (
            "postgresql://neon_user:test-only-pw"
            "@ep-example-pooler.us-east-2.aws.neon.tech:5432/neondb?sslmode=require"
        )
        result = self.run_settings_probe(
            {
                "DJANGO_ENV": "test",
                "USE_NEON_DATABASE": "true",
                "DATABASE_URL": pooled_url,
                "DATABASE_URL_UNPOOLED": pooled_url,
            }
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(result.stdout)
        self.assertEqual(config["engine"], "django.db.backends.sqlite3")
        self.assertEqual(config["aliases"], ["default"])

        # Also verify manage.py test CLI keeps SQLite even if DJANGO_ENV defaults to development
        env = os.environ.copy()
        env["NEON_SKIP_ENV_LOCAL_LOAD"] = "true"
        env["DJANGO_ENV"] = "development"
        env["USE_NEON_DATABASE"] = "true"
        env["DATABASE_URL"] = pooled_url
        cli_probe = subprocess.run(
            [sys.executable, "-c", "import sys; sys.argv=['manage.py','test']; " + SETTINGS_PROBE],
            cwd=BACKEND_DIR,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cli_probe.returncode, 0, cli_probe.stderr)
        cli_config = json.loads(cli_probe.stdout)
        self.assertEqual(cli_config["engine"], "django.db.backends.sqlite3")
        self.assertEqual(cli_config["aliases"], ["default"])

    def test_production_continues_requiring_postgresql_when_use_neon_database_is_false(self):
        result = self.run_settings_probe(
            {
                "DJANGO_ENV": "production",
                "DJANGO_SECRET_KEY": "test-only-secret-key-with-sufficient-length-1234567890",
                "DJANGO_ALLOWED_HOSTS": "api.example.test",
                "REDIS_URL": "redis://localhost:6379/0",
                "USE_NEON_DATABASE": "false",
            }
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Production requires PostgreSQL settings", result.stderr)
