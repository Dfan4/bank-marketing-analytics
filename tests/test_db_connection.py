"""Pruebas unitarias offline para la capa de conexión PostgreSQL (Neon)."""

from __future__ import annotations

from pathlib import Path
import ssl
from typing import Any

import pytest

import bank_marketing.db.connection as db_connection
from bank_marketing.db.connection import (
    DatabaseConfigError,
    DatabaseConnectionError,
    build_ssl_context,
    check_connection,
    format_health_report,
    get_connection,
    get_database_url,
    main,
    parse_database_url,
)

FAKE_PASSWORD_RAW = "S3cr3t!P@ss/w#rd%2026"
FAKE_PASSWORD_ENCODED = "S3cr3t%21P%40ss%2Fw%23rd%252026"
FAKE_USER_RAW = "neon@owner#1"
FAKE_USER_ENCODED = "neon%40owner%231"
FAKE_NEON_URL = (
    f"postgresql://{FAKE_USER_ENCODED}:{FAKE_PASSWORD_ENCODED}"
    "@ep-synthetic-pooler.eu-central-1.aws.neon.tech:5432/neondb"
    "?sslmode=require&channel_binding=require"
)


class _FakeCursor:
    """Cursor DB-API 2.0 en memoria para pruebas offline."""

    def __init__(
        self,
        row: tuple[Any, ...] | None = ("neondb", "PostgreSQL 16.4 (Neon synthetic)"),
        execute_error: Exception | None = None,
    ) -> None:
        self._row = row
        self._execute_error = execute_error
        self.executed_queries: list[str] = []
        self.closed = False

    def execute(self, query: str) -> None:
        self.executed_queries.append(query)
        if self._execute_error is not None:
            raise self._execute_error

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row

    def close(self) -> None:
        self.closed = True


class _FakeConnection:
    """Conexión DB-API 2.0 en memoria para verificar apertura y cierre limpio."""

    def __init__(self, cursor: _FakeCursor | None = None) -> None:
        self.cursor_obj = cursor or _FakeCursor()
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def isolate_env_from_workspace_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Aísla todos los tests para no leer nunca el archivo .env real ni heredar DATABASE_URL."""
    monkeypatch.setattr(db_connection, "ENV_FILE", tmp_path / "isolated.env")
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_parse_database_url_valid_neon_and_encoded_credentials() -> None:
    params = parse_database_url(FAKE_NEON_URL)

    assert params.host == "ep-synthetic-pooler.eu-central-1.aws.neon.tech"
    assert params.port == 5432
    assert params.database == "neondb"
    assert params.user == FAKE_USER_RAW
    assert params.password == FAKE_PASSWORD_RAW
    assert params.sslmode == "require"
    assert params.timeout is None
    assert FAKE_PASSWORD_RAW not in repr(params)
    assert FAKE_PASSWORD_ENCODED not in repr(params)


def test_parse_database_url_supports_postgres_scheme_defaults_and_timeout() -> None:
    url = "postgres://analyst:dummy_pass@db.example.local/analytics_db?connect_timeout=15"
    params = parse_database_url(url)

    assert params.host == "db.example.local"
    assert params.port == 5432
    assert params.database == "analytics_db"
    assert params.user == "analyst"
    assert params.password == "dummy_pass"
    assert params.sslmode == "require"
    assert params.timeout == 15.0


@pytest.mark.parametrize(
    ("invalid_url", "expected_match"),
    [
        ("", "no vacía"),
        ("   ", "no vacía"),
        (
            f"mysql://user:{FAKE_PASSWORD_ENCODED}@host.example.com/db",
            "Esquema inválido",
        ),
        (
            f"http://user:{FAKE_PASSWORD_ENCODED}@host.example.com/db",
            "Esquema inválido",
        ),
        (
            f"postgresql://user:{FAKE_PASSWORD_ENCODED}@/neondb",
            "Falta el host",
        ),
        (
            f"postgresql://:{FAKE_PASSWORD_ENCODED}@host.example.com/neondb",
            "usuario",
        ),
        (
            f"postgresql://user:{FAKE_PASSWORD_ENCODED}@host.example.com/",
            "base de datos",
        ),
        (
            f"postgresql://user:{FAKE_PASSWORD_ENCODED}@host.example.com:notaport/neondb",
            "Puerto inválido",
        ),
        (
            f"postgresql://user:{FAKE_PASSWORD_ENCODED}@host.example.com:70000/neondb",
            "Puerto inválido",
        ),
        (
            f"postgresql://user:{FAKE_PASSWORD_ENCODED}@host.example.com/neondb?sslmode=bogus",
            "sslmode",
        ),
        (
            f"postgresql://user:{FAKE_PASSWORD_ENCODED}@host.example.com/neondb?connect_timeout=-5",
            "connect_timeout",
        ),
    ],
)
def test_parse_database_url_rejects_invalid_urls_without_leaking_secrets(
    invalid_url: str,
    expected_match: str,
) -> None:
    with pytest.raises(DatabaseConfigError, match=expected_match) as exc_info:
        parse_database_url(invalid_url)

    error_message = str(exc_info.value)
    assert FAKE_PASSWORD_RAW not in error_message
    assert FAKE_PASSWORD_ENCODED not in error_message
    if invalid_url.strip():
        assert invalid_url not in error_message


def test_build_ssl_context_modes_match_pg8000_contract() -> None:
    assert build_ssl_context("disable") is False
    assert build_ssl_context("allow") is None
    assert build_ssl_context("prefer") is None

    require_ctx = build_ssl_context("require")
    assert isinstance(require_ctx, ssl.SSLContext)
    assert require_ctx.verify_mode == ssl.CERT_REQUIRED
    assert require_ctx.check_hostname is True

    verify_full_ctx = build_ssl_context("verify-full")
    assert isinstance(verify_full_ctx, ssl.SSLContext)
    assert verify_full_ctx.verify_mode == ssl.CERT_REQUIRED
    assert verify_full_ctx.check_hostname is True

    verify_ca_ctx = build_ssl_context("verify-ca")
    assert isinstance(verify_ca_ctx, ssl.SSLContext)
    assert verify_ca_ctx.verify_mode == ssl.CERT_REQUIRED
    assert verify_ca_ctx.check_hostname is False

    with pytest.raises(DatabaseConfigError, match="Modo SSL no soportado"):
        build_ssl_context("invalid-mode")


def test_get_database_url_raises_when_missing_or_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(DatabaseConfigError, match="DATABASE_URL"):
        get_database_url(load_env=False)

    monkeypatch.setenv("DATABASE_URL", "   ")
    with pytest.raises(DatabaseConfigError, match="DATABASE_URL"):
        get_database_url(load_env=False)


def test_get_database_url_loads_from_synthetic_dotenv_file(tmp_path: Path) -> None:
    synthetic_env = tmp_path / ".env.synthetic"
    synthetic_env.write_text(f'DATABASE_URL="{FAKE_NEON_URL}"\n', encoding="utf-8")

    loaded_url = get_database_url(env_file=synthetic_env, load_env=True)
    assert loaded_url == FAKE_NEON_URL


def test_get_connection_passes_parsed_params_and_always_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: dict[str, Any] = {}
    fake_conn = _FakeConnection()

    def _fake_connect(**kwargs: Any) -> _FakeConnection:
        captured_kwargs.update(kwargs)
        return fake_conn

    monkeypatch.setattr(db_connection.pg8000.dbapi, "connect", _fake_connect)

    with get_connection(database_url=FAKE_NEON_URL, timeout=7.5) as conn:
        assert conn is fake_conn
        assert fake_conn.closed is False

    assert fake_conn.closed is True
    assert captured_kwargs["user"] == FAKE_USER_RAW
    assert captured_kwargs["password"] == FAKE_PASSWORD_RAW
    assert captured_kwargs["host"] == "ep-synthetic-pooler.eu-central-1.aws.neon.tech"
    assert captured_kwargs["port"] == 5432
    assert captured_kwargs["database"] == "neondb"
    assert isinstance(captured_kwargs["ssl_context"], ssl.SSLContext)
    assert captured_kwargs["timeout"] == 7.5


def test_get_connection_closes_cleanly_on_body_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_conn = _FakeConnection()
    monkeypatch.setattr(
        db_connection.pg8000.dbapi,
        "connect",
        lambda **kwargs: fake_conn,
    )

    with pytest.raises(RuntimeError, match="fallo simulado"):
        with get_connection(database_url=FAKE_NEON_URL):
            raise RuntimeError("fallo simulado")

    assert fake_conn.closed is True


def test_check_connection_returns_status_database_and_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cursor = _FakeCursor(
        row=("neondb", "PostgreSQL 16.4 on x86_64-pc-linux-gnu")
    )
    fake_conn = _FakeConnection(cursor=fake_cursor)

    monkeypatch.setattr(
        db_connection.pg8000.dbapi,
        "connect",
        lambda **kwargs: fake_conn,
    )

    result = check_connection(database_url=FAKE_NEON_URL)

    assert result == {
        "status": "ok",
        "database": "neondb",
        "version": "PostgreSQL 16.4 on x86_64-pc-linux-gnu",
    }
    assert fake_cursor.executed_queries == ["SELECT current_database(), version();"]
    assert fake_cursor.closed is True
    assert fake_conn.closed is True


def test_connection_and_query_errors_never_leak_password_or_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _failing_connect(**kwargs: Any) -> Any:
        raise RuntimeError(
            f"auth failed for {FAKE_NEON_URL} with password={FAKE_PASSWORD_RAW}"
        )

    monkeypatch.setattr(db_connection.pg8000.dbapi, "connect", _failing_connect)

    with pytest.raises(DatabaseConnectionError) as exc_info:
        check_connection(database_url=FAKE_NEON_URL)

    error_message = str(exc_info.value)
    assert FAKE_PASSWORD_RAW not in error_message
    assert FAKE_PASSWORD_ENCODED not in error_message
    assert FAKE_NEON_URL not in error_message
    assert "***" in error_message

    failing_cursor = _FakeCursor(
        execute_error=RuntimeError(
            f"query error exposing {FAKE_PASSWORD_RAW} and {FAKE_NEON_URL}"
        )
    )
    fake_conn = _FakeConnection(cursor=failing_cursor)
    monkeypatch.setattr(
        db_connection.pg8000.dbapi,
        "connect",
        lambda **kwargs: fake_conn,
    )

    with pytest.raises(DatabaseConnectionError) as query_exc_info:
        check_connection(database_url=FAKE_NEON_URL)

    query_error_message = str(query_exc_info.value)
    assert FAKE_PASSWORD_RAW not in query_error_message
    assert FAKE_PASSWORD_ENCODED not in query_error_message
    assert FAKE_NEON_URL not in query_error_message
    assert failing_cursor.closed is True
    assert fake_conn.closed is True


def test_cli_main_prints_only_status_database_and_version(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    fake_conn = _FakeConnection(
        cursor=_FakeCursor(row=("neondb", "PostgreSQL 16.4 (synthetic)"))
    )
    monkeypatch.setattr(
        db_connection.pg8000.dbapi,
        "connect",
        lambda **kwargs: fake_conn,
    )

    exit_code = main([])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    expected_output = format_health_report(
        {
            "status": "ok",
            "database": "neondb",
            "version": "PostgreSQL 16.4 (synthetic)",
        }
    )
    assert captured.out.strip() == expected_output
    assert FAKE_PASSWORD_RAW not in captured.out
    assert FAKE_PASSWORD_ENCODED not in captured.out
    assert FAKE_USER_RAW not in captured.out
    assert "neon.tech" not in captured.out


def test_cli_main_failure_returns_nonzero_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)

    def _failing_connect(**kwargs: Any) -> Any:
        raise RuntimeError(
            f"cannot connect using {FAKE_NEON_URL} pwd={FAKE_PASSWORD_RAW}"
        )

    monkeypatch.setattr(db_connection.pg8000.dbapi, "connect", _failing_connect)

    exit_code = main([])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Error de conexión a PostgreSQL" in captured.err
    assert FAKE_PASSWORD_RAW not in captured.err
    assert FAKE_PASSWORD_ENCODED not in captured.err
    assert FAKE_NEON_URL not in captured.err
