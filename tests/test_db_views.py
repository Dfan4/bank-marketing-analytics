"""Pruebas unitarias offline (100 % en memoria) para las vistas semánticas BI."""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import pg8000.dbapi
import pytest

from bank_marketing.config import BI_VIEWS_SQL_FILE
import bank_marketing.db.connection as db_connection
import bank_marketing.db.views as db_views
from bank_marketing.db.views import (
    EXPECTED_BI_VIEWS,
    BiViewsValidationError,
    DatabaseViewsError,
    apply_bi_views,
    format_views_report,
    load_and_validate_bi_views,
    main,
    run_views_pipeline,
    validate_bi_view_statement,
    validate_bi_views_sql,
)

FAKE_SECRET_PASSWORD = "Top$ecret!Views#2026"
FAKE_SECRET_PASSWORD_ENCODED = "Top%24ecret%21Views%232026"
FAKE_DB_URL = (
    f"postgresql://analyst:{FAKE_SECRET_PASSWORD_ENCODED}"
    "@ep-synthetic-views.eu-central-1.aws.neon.tech:5432/neondb?sslmode=require"
)


@pytest.fixture(autouse=True)
def isolate_offline_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Aísla todas las pruebas: sin .env, sin DATABASE_URL y sin red real."""
    monkeypatch.setattr(db_connection, "ENV_FILE", tmp_path / "nonexistent.env")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    def _forbid_real_connect(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Prohibido abrir conexiones reales a PostgreSQL en pruebas offline.")

    monkeypatch.setattr(pg8000.dbapi, "connect", _forbid_real_connect)


class _FakeCursor:
    """Cursor DB-API 2.0 sintético para probar aplicación atómica y conteos."""

    def __init__(
        self,
        *,
        counts: dict[str, int] | None = None,
        reconciliation_row: tuple[Any, ...] | None = None,
        fail_on_substring: str | None = None,
        error_message: str = "Simulated DB failure",
    ) -> None:
        self.counts = counts or {
            "clients": 41188,
            "macro_indicators": 26,
            "campaigns": 41188,
            "vw_dim_clients": 41188,
            "vw_dim_macro": 26,
            "vw_fact_campaigns": 41188,
            "vw_bi_kpi_reconciliation": 1,
        }
        self.reconciliation_row = reconciliation_row or (
            41188,
            4640,
            Decimal("11.27"),
            Decimal("2954.17"),
            Decimal("2241.36"),
            Decimal("75.87"),
        )
        self.fail_on_substring = fail_on_substring
        self.error_message = error_message
        self.executed_sql: list[str] = []
        self.closed = False
        self._next_row: tuple[Any, ...] | None = None

    def execute(self, sql: str) -> None:
        self.executed_sql.append(sql)
        if self.fail_on_substring and self.fail_on_substring in sql:
            raise RuntimeError(self.error_message)

        stripped = sql.strip()
        if stripped.startswith("SELECT COUNT(*) FROM "):
            relation = stripped.removeprefix("SELECT COUNT(*) FROM ").strip()
            self._next_row = (self.counts[relation],)
        elif "FROM vw_bi_kpi_reconciliation" in stripped:
            self._next_row = self.reconciliation_row
        else:
            self._next_row = None

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._next_row

    def close(self) -> None:
        self.closed = True


class _FakeConnection:
    """Conexión DB-API 2.0 sintética que registra commit y rollback."""

    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor
        self.commit_calls = 0
        self.rollback_calls = 0

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def commit(self) -> None:
        self.commit_calls += 1

    def rollback(self) -> None:
        self.rollback_calls += 1


# =============================================================================
# 1. Validación del archivo real sql/bi_views.sql
# =============================================================================


def test_real_bi_views_sql_parses_and_satisfies_star_schema_contract() -> None:
    script = load_and_validate_bi_views(BI_VIEWS_SQL_FILE)

    assert script.views == EXPECTED_BI_VIEWS
    assert script.create_view_count == 4
    assert script.comment_count == 4
    assert len(script.statements) == 8

    sql_by_view = {
        stmt.view_name: stmt.sql
        for stmt in script.statements
        if stmt.kind == "create_or_replace_view"
    }
    comment_by_view = {
        stmt.view_name: stmt.sql for stmt in script.statements if stmt.kind == "comment_on_view"
    }

    # vw_dim_clients
    dim_clients_sql = sql_by_view["vw_dim_clients"]
    for token in (
        "client_id",
        "age_group",
        "age_group_order",
        "credit_default",
        "housing",
        "loan",
        "is_housing_loan_unknown",
    ):
        assert token in dim_clients_sql
    assert "duration" not in dim_clients_sql.lower()

    # vw_dim_macro (tramos alineados con sql/business_queries.sql)
    dim_macro_sql = sql_by_view["vw_dim_macro"]
    for token in (
        "macro_id",
        "euribor3m",
        "euribor_regime",
        "euribor_regime_order",
        "'< 1%'",
        "'1% a < 4%'",
        "'>= 4%'",
        "cons_conf_idx",
        "emp_var_rate",
        "nr_employed",
    ):
        assert token in dim_macro_sql
    assert "duration" not in dim_macro_sql.lower()

    # vw_fact_campaigns (tramos alineados con sql/business_queries.sql + ex-post explícito)
    fact_sql = sql_by_view["vw_fact_campaigns"]
    for token in (
        "campaign_id",
        "client_id",
        "macro_id",
        "contact",
        "month",
        "month_order",
        "day_of_week",
        "day_of_week_order",
        "campaign",
        "campaign_bucket",
        "campaign_bucket_order",
        "'3-5'",
        "'6+'",
        "pdays",
        "was_previously_contacted",
        "previous",
        "poutcome",
        "AS subscribed",
        "AS duration_seconds_ex_post",
    ):
        assert token in fact_sql

    # vw_bi_kpi_reconciliation
    recon_sql = sql_by_view["vw_bi_kpi_reconciliation"]
    for token in (
        "total_calls",
        "total_subscriptions",
        "conversion_rate_pct",
        "non_converted_hours_pct",
        "vw_fact_campaigns",
    ):
        assert token in recon_sql

    # COMMENT ON VIEW advirtiendo sobre EX-POST / DATA LEAKAGE
    assert "EX-POST" in comment_by_view["vw_fact_campaigns"].upper()
    assert "duration_seconds_ex_post" in comment_by_view["vw_fact_campaigns"]


# =============================================================================
# 2. Prohibición de sentencias destructivas y reglas de gobierno SQL
# =============================================================================


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE campaigns;",
        "DROP VIEW vw_dim_clients;",
        "DELETE FROM campaigns WHERE campaign_id = 1;",
        "TRUNCATE TABLE clients;",
        "UPDATE clients SET job = 'admin.';",
        "INSERT INTO clients (client_id) VALUES (999999);",
        "ALTER TABLE campaigns ADD COLUMN extra INT;",
        "CREATE VIEW vw_dim_clients AS SELECT client_id FROM clients;",
        "CREATE OR REPLACE VIEW vw_dim_clients AS SELECT * FROM clients FOR UPDATE;",
        "CREATE OR REPLACE VIEW vw_dim_clients AS SELECT $$abc$$ AS x;",
        "CREATE OR REPLACE VIEW vw_dim_clients AS SELECT client_id, duration FROM campaigns;",
        "CREATE OR REPLACE VIEW vw_dim_macro AS SELECT macro_id, duration FROM campaigns;",
        "CREATE OR REPLACE VIEW vw_fact_campaigns AS SELECT campaign_id, duration FROM campaigns;",
        "SELECT COUNT(*) FROM campaigns;",
    ],
)
def test_validate_bi_view_statement_rejects_destructive_or_invalid_sql(bad_sql: str) -> None:
    with pytest.raises(BiViewsValidationError):
        validate_bi_view_statement(bad_sql)


def test_validate_bi_views_sql_rejects_missing_duplicate_or_misordered_views() -> None:
    # Falta alguna vista obligatoria
    incomplete_sql = "CREATE OR REPLACE VIEW vw_dim_clients AS SELECT client_id FROM clients;"
    with pytest.raises(BiViewsValidationError, match="Faltan vistas BI obligatorias"):
        validate_bi_views_sql(incomplete_sql)

    # Vista duplicada
    duplicate_sql = (
        "CREATE OR REPLACE VIEW vw_dim_clients AS SELECT client_id FROM clients;\n"
        "CREATE OR REPLACE VIEW vw_dim_clients AS SELECT client_id FROM clients;"
    )
    with pytest.raises(BiViewsValidationError, match="Definición duplicada"):
        validate_bi_views_sql(duplicate_sql, require_expected_views=False)

    # COMMENT ON VIEW antes de CREATE OR REPLACE VIEW
    comment_first_sql = (
        "COMMENT ON VIEW vw_dim_clients IS 'Orden inválido';\n"
        "CREATE OR REPLACE VIEW vw_dim_clients AS SELECT client_id FROM clients;"
    )
    with pytest.raises(BiViewsValidationError, match="aparece antes"):
        validate_bi_views_sql(comment_first_sql, require_expected_views=False)

    # Vista no registrada
    unknown_view_sql = "CREATE OR REPLACE VIEW vw_other AS SELECT 1 AS id;"
    with pytest.raises(BiViewsValidationError, match="Vista no registrada"):
        validate_bi_views_sql(unknown_view_sql, require_expected_views=True)


def test_validate_bi_views_sql_rejects_unclosed_quote_and_empty_script() -> None:
    with pytest.raises(BiViewsValidationError):
        validate_bi_views_sql("")

    with pytest.raises(BiViewsValidationError):
        validate_bi_views_sql("CREATE OR REPLACE VIEW vw_dim_clients AS SELECT 'sin cerrar;")


# =============================================================================
# 3. Modo --dry-run offline (sin .env ni conexión)
# =============================================================================


def test_run_views_pipeline_dry_run_is_fully_offline() -> None:
    summary = run_views_pipeline(sql_path=BI_VIEWS_SQL_FILE, dry_run=True)

    assert summary["mode"] == "dry_run"
    assert summary["views"] == list(EXPECTED_BI_VIEWS)
    assert summary["create_view_count"] == 4
    assert summary["comment_count"] == 4
    assert summary["validation"]["idempotent_create_or_replace"] is True
    assert summary["validation"]["destructive_statements_blocked"] is True

    report = format_views_report(summary)
    assert "SIMULACIÓN LOCAL (dry-run)" in report
    for view_name in EXPECTED_BI_VIEWS:
        assert view_name in report


def test_views_module_cli_dry_run_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--dry-run"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "SIMULACIÓN LOCAL (dry-run)" in out
    assert "vw_bi_kpi_reconciliation" in out


def test_views_module_cli_fails_on_destructive_sql(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_file = tmp_path / "bad_views.sql"
    bad_file.write_text("DROP TABLE campaigns;\n", encoding="utf-8")

    exit_code = main(["--sql-file", str(bad_file), "--dry-run"])
    err = capsys.readouterr().err

    assert exit_code == 1
    assert "DROP" in err


# =============================================================================
# 4. Ejecución atómica mockeada, verificación de conteos y rollback seguro
# =============================================================================


def test_apply_bi_views_commits_atomically_and_verifies_counts() -> None:
    script = load_and_validate_bi_views(BI_VIEWS_SQL_FILE)
    cursor = _FakeCursor()
    conn = _FakeConnection(cursor)

    summary = apply_bi_views(conn, script)

    assert conn.commit_calls == 1
    assert conn.rollback_calls == 0
    assert cursor.closed is True
    assert summary["mode"] == "apply"
    assert summary["statements_applied"] == 8
    assert summary["view_counts"] == {
        "vw_dim_clients": 41188,
        "vw_dim_macro": 26,
        "vw_fact_campaigns": 41188,
        "vw_bi_kpi_reconciliation": 1,
    }
    assert summary["reconciliation"]["total_calls"] == 41188
    assert summary["reconciliation"]["total_subscriptions"] == 4640
    assert summary["reconciliation"]["conversion_rate_pct"] == 11.27
    assert summary["reconciliation"]["non_converted_hours_pct"] == 75.87

    report = format_views_report(summary)
    assert "DESPLIEGUE ATÓMICO COMPLETADO" in report
    assert "41,188" in report
    assert "11.27%" in report
    assert "75.87%" in report


def test_apply_bi_views_rolls_back_on_count_mismatch() -> None:
    script = load_and_validate_bi_views(BI_VIEWS_SQL_FILE)
    cursor = _FakeCursor(
        counts={
            "clients": 41188,
            "macro_indicators": 26,
            "campaigns": 41188,
            "vw_dim_clients": 41188,
            "vw_dim_macro": 26,
            "vw_fact_campaigns": 40000,  # Desajuste intencionado
            "vw_bi_kpi_reconciliation": 1,
        }
    )
    conn = _FakeConnection(cursor)

    with pytest.raises(DatabaseViewsError, match="Desajuste de conteos"):
        apply_bi_views(conn, script)

    assert conn.commit_calls == 0
    assert conn.rollback_calls == 1
    assert cursor.closed is True


def test_run_views_pipeline_mocked_connection_redacts_secrets_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _FakeCursor(
        fail_on_substring="vw_fact_campaigns",
        error_message=(
            f"Fallo en conexión {FAKE_DB_URL} con password {FAKE_SECRET_PASSWORD} "
            f"({FAKE_SECRET_PASSWORD_ENCODED})"
        ),
    )
    conn = _FakeConnection(cursor)

    @contextmanager
    def _fake_get_connection(**kwargs: Any):
        yield conn

    monkeypatch.setattr(db_views, "get_connection", _fake_get_connection)

    with pytest.raises(DatabaseViewsError) as exc_info:
        run_views_pipeline(
            sql_path=BI_VIEWS_SQL_FILE,
            dry_run=False,
            database_url=FAKE_DB_URL,
            load_env=False,
        )

    message = str(exc_info.value)
    assert conn.commit_calls == 0
    assert conn.rollback_calls == 1
    assert cursor.closed is True
    assert FAKE_SECRET_PASSWORD not in message
    assert FAKE_SECRET_PASSWORD_ENCODED not in message
    assert FAKE_DB_URL not in message
    assert "***" in message
