"""Pruebas unitarias offline (100 % en memoria) para las consultas SQL de negocio."""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
import re
from typing import Any

import pg8000.dbapi
import pytest

from bank_marketing.config import BUSINESS_QUERIES_SQL_FILE
import bank_marketing.db.analytics as db_analytics
from bank_marketing.db.analytics import (
    BusinessQuery,
    DatabaseAnalyticsError,
    EX_POST_BLOCK_NUMBER,
    ReadOnlyQueryValidationError,
    execute_business_queries,
    format_analytics_report,
    load_and_validate_catalog,
    main,
    parse_business_queries,
    run_analytics_pipeline,
    validate_business_query,
    validate_read_only_sql,
)
import bank_marketing.db.connection as db_connection

FAKE_SECRET_PASSWORD = "Top$ecret!Analytics#2026"
FAKE_SECRET_PASSWORD_ENCODED = "Top%24ecret%21Analytics%232026"
FAKE_DB_URL = (
    f"postgresql://analyst:{FAKE_SECRET_PASSWORD_ENCODED}"
    "@ep-synthetic.eu-central-1.aws.neon.tech:5432/neondb?sslmode=require"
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
        raise AssertionError(
            "Prohibido abrir conexiones reales a PostgreSQL en pruebas offline."
        )

    monkeypatch.setattr(pg8000.dbapi, "connect", _forbid_real_connect)


def _synthetic_result_for_sql(
    sql: str,
) -> tuple[tuple[tuple[str], ...], list[tuple[Any, ...]]]:
    """Devuelve columnas y filas sintéticas realistas según la consulta ejecutada."""
    lower = sql.lower()
    if "is_housing_loan_unknown" in lower:
        return (
            (
                ("total_calls",),
                ("housing_unknown_calls",),
                ("loan_unknown_calls",),
                ("both_unknown_calls",),
                ("only_housing_unknown_calls",),
                ("only_loan_unknown_calls",),
                ("both_unknown_pct",),
                ("is_exact_intersection",),
                ("unknown_gap_conv_rate_pct",),
                ("known_conv_rate_pct",),
            ),
            [
                (
                    41188,
                    990,
                    990,
                    990,
                    0,
                    0,
                    Decimal("2.40"),
                    True,
                    Decimal("10.81"),
                    Decimal("11.28"),
                )
            ],
        )
    if "credit_default" in lower and "poutcome" in lower:
        return (
            (
                ("credit_default",),
                ("poutcome",),
                ("contact",),
                ("euribor_band",),
                ("total_calls",),
                ("calls_share_pct",),
                ("conversions",),
                ("conversion_rate_pct",),
                ("lift_vs_global",),
            ),
            [
                (
                    "no",
                    "success",
                    "cellular",
                    "< 1%",
                    450,
                    Decimal("1.09"),
                    320,
                    Decimal("71.11"),
                    Decimal("6.31"),
                ),
                (
                    "no",
                    "nonexistent",
                    "cellular",
                    "< 1%",
                    2400,
                    Decimal("5.83"),
                    960,
                    Decimal("40.00"),
                    Decimal("3.55"),
                ),
            ],
        )
    if "credit_default" in lower:
        return (
            (
                ("credit_default",),
                ("total_calls",),
                ("calls_share_pct",),
                ("conversions",),
                ("conversion_rate_pct",),
            ),
            [
                ("no", 32588, Decimal("79.12"), 4197, Decimal("12.88")),
                ("unknown", 8597, Decimal("20.87"), 443, Decimal("5.15")),
                ("yes", 3, Decimal("0.01"), 0, Decimal("0.00")),
            ],
        )
    if "attempt_bucket" in lower:
        return (
            (
                ("attempt_bucket",),
                ("total_calls",),
                ("calls_share_pct",),
                ("conversions",),
                ("conversion_rate_pct",),
            ),
            [
                ("1", 17642, Decimal("42.83"), 2300, Decimal("13.04")),
                ("2", 10570, Decimal("25.66"), 1211, Decimal("11.46")),
                ("3-5", 9594, Decimal("23.29"), 925, Decimal("9.64")),
                ("6+", 3382, Decimal("8.21"), 204, Decimal("6.03")),
            ],
        )
    if "c.contact" in lower:
        return (
            (
                ("contact",),
                ("total_calls",),
                ("calls_share_pct",),
                ("conversions",),
                ("conversion_rate_pct",),
            ),
            [
                ("cellular", 26144, Decimal("63.47"), 3853, Decimal("14.74")),
                ("telephone", 15044, Decimal("36.53"), 787, Decimal("5.23")),
            ],
        )
    if "euribor_band" in lower:
        return (
            (
                ("euribor_band",),
                ("total_calls",),
                ("calls_share_pct",),
                ("conversions",),
                ("conversion_rate_pct",),
                ("avg_euribor3m",),
            ),
            [
                ("< 1%", 4096, Decimal("9.94"), 1986, Decimal("48.49"), Decimal("0.752")),
                ("1% a < 4%", 9443, Decimal("22.93"), 1356, Decimal("14.36"), Decimal("1.320")),
                (">= 4%", 27649, Decimal("67.13"), 1298, Decimal("4.69"), Decimal("4.892")),
            ],
        )
    if "month_order" in lower:
        return (
            (
                ("month",),
                ("total_calls",),
                ("calls_share_pct",),
                ("conversions",),
                ("conversion_rate_pct",),
                ("avg_euribor3m",),
            ),
            [
                ("mar", 546, Decimal("1.33"), 276, Decimal("50.55"), Decimal("1.163")),
                ("may", 13769, Decimal("33.43"), 886, Decimal("6.43"), Decimal("3.294")),
            ],
        )
    if "total_call_center_hours" in lower:
        return (
            (
                ("outcome",),
                ("outcome_label",),
                ("total_calls",),
                ("calls_share_pct",),
                ("avg_duration_sec",),
                ("outcome_hours",),
                ("total_call_center_hours",),
                ("hours_share_pct",),
            ),
            [
                (
                    "no",
                    "Sin contratación",
                    36548,
                    Decimal("88.73"),
                    Decimal("220.84"),
                    Decimal("2241.97"),
                    Decimal("2954.63"),
                    Decimal("75.88"),
                ),
                (
                    "yes",
                    "Con contratación",
                    4640,
                    Decimal("11.27"),
                    Decimal("553.19"),
                    Decimal("712.66"),
                    Decimal("2954.63"),
                    Decimal("24.12"),
                ),
            ],
        )
    return (
        (
            ("total_calls",),
            ("total_conversions",),
            ("total_non_conversions",),
            ("conversion_rate_pct",),
        ),
        [(41188, 4640, 36548, Decimal("11.27"))],
    )


class _InMemoryAnalyticsCursor:
    """Cursor DB-API 2.0 en memoria que solo admite consultas SELECT/WITH."""

    def __init__(self, conn: _InMemoryAnalyticsConnection) -> None:
        self._conn = conn
        self.description: tuple[tuple[str], ...] | None = None
        self._rows: list[tuple[Any, ...]] = []
        self.closed = False

    def execute(self, operation: str, args: Any = ()) -> None:
        assert not self.closed, "No se debe usar un cursor cerrado."
        sql = operation.strip()
        upper = sql.upper()
        assert upper.startswith(("SELECT", "WITH")), (
            f"El simulador de solo lectura rechazó una sentencia no SELECT/WITH: {sql[:60]}"
        )
        self._conn.executed_sql.append(sql)

        if self._conn.fail_on_substring and self._conn.fail_on_substring in sql:
            raise RuntimeError(self._conn.fail_error_message)

        self.description, self._rows = _synthetic_result_for_sql(sql)

    def fetchall(self) -> list[tuple[Any, ...]]:
        assert not self.closed, "No se debe leer de un cursor cerrado."
        return list(self._rows)

    def close(self) -> None:
        self.closed = True
        self._conn.cursors_closed += 1


class _InMemoryAnalyticsConnection:
    """Conexión DB-API 2.0 en memoria que garantiza cero invocaciones a commit()."""

    def __init__(
        self,
        *,
        fail_on_substring: str | None = None,
        fail_error_message: str = "Error simulado de PostgreSQL",
    ) -> None:
        self.fail_on_substring = fail_on_substring
        self.fail_error_message = fail_error_message
        self.executed_sql: list[str] = []
        self.commit_calls = 0
        self.rollback_calls = 0
        self.cursors_opened = 0
        self.cursors_closed = 0
        self.closed = False

    def cursor(self) -> _InMemoryAnalyticsCursor:
        assert not self.closed, "No se debe abrir cursor en una conexión cerrada."
        self.cursors_opened += 1
        return _InMemoryAnalyticsCursor(self)

    def commit(self) -> None:
        self.commit_calls += 1
        raise AssertionError(
            "conn.commit() NO debe invocarse nunca en consultas analíticas de solo lectura."
        )

    def rollback(self) -> None:
        self.rollback_calls += 1

    def close(self) -> None:
        self.closed = True


# =============================================================================
# 1. Validación del catálogo SQL real (sql/business_queries.sql)
# =============================================================================


def test_real_sql_catalog_loads_and_covers_all_five_business_blocks() -> None:
    """Valida que sql/business_queries.sql exista, sea solo lectura y cubra los 5 bloques."""
    assert BUSINESS_QUERIES_SQL_FILE.is_file()

    catalog = load_and_validate_catalog(BUSINESS_QUERIES_SQL_FILE)
    assert len(catalog) == 9
    assert {q.block for q in catalog} == {1, 2, 3, 4, 5}

    by_id = {q.query_id: q for q in catalog}
    expected_ids = {
        "b1_q1_global_baseline",
        "b1_q2_housing_loan_unknown_gap",
        "b1_q3_conversion_by_credit_default",
        "b2_q1_conversion_by_contact",
        "b2_q2_conversion_by_campaign_fatigue",
        "b3_q1_conversion_by_euribor_band",
        "b3_q2_monthly_seasonality_vs_euribor",
        "b4_q1_actionable_segmentation",
        "b5_q1_ex_post_call_duration_audit",
    }
    assert set(by_id) == expected_ids

    # Aritmética decimal segura en PostgreSQL (NUMERIC + NULLIF + ROUND) en todo el catálogo
    for query in catalog:
        assert "::NUMERIC" in query.sql.upper(), f"Falta cast ::NUMERIC en {query.query_id}"
        assert "NULLIF(" in query.sql.upper(), f"Falta NULLIF en {query.query_id}"
        assert "ROUND(" in query.sql.upper(), f"Falta ROUND en {query.query_id}"

    # Bloque 1: brecha is_housing_loan_unknown y credit_default
    assert "is_housing_loan_unknown" in by_id["b1_q2_housing_loan_unknown_gap"].sql
    assert "credit_default" in by_id["b1_q3_conversion_by_credit_default"].sql

    # Bloque 2: canal y tramos de intentos exactos (1, 2, 3-5, 6+)
    fatigue_sql = by_id["b2_q2_conversion_by_campaign_fatigue"].sql
    for bucket in ("'1'", "'2'", "'3-5'", "'6+'"):
        assert bucket in fatigue_sql

    # Bloque 3: tramos Euríbor (< 1%, 1% a < 4%, >= 4%) y vista mensual
    euribor_sql = by_id["b3_q1_conversion_by_euribor_band"].sql
    for band in ("'< 1%'", "'1% a < 4%'", "'>= 4%'"):
        assert band in euribor_sql
    monthly_sql = by_id["b3_q2_monthly_seasonality_vs_euribor"].sql
    assert "macro_indicators" in monthly_sql
    assert "avg_euribor3m" in monthly_sql

    # Bloque 4: cruce de las 3 tablas, HAVING >= 100, % volumen total y LIMIT 15
    seg_sql = by_id["b4_q1_actionable_segmentation"].sql
    assert "FROM campaigns" in seg_sql
    assert "JOIN clients" in seg_sql
    assert "JOIN macro_indicators" in seg_sql
    assert "HAVING COUNT(*) >= 100" in seg_sql
    assert "calls_share_pct" in seg_sql
    assert "ORDER BY conversion_rate_pct DESC, total_calls DESC" in seg_sql
    assert re.search(r"\bLIMIT\s+15\b", seg_sql, re.IGNORECASE)


# =============================================================================
# 2. Bloqueo de sentencias de escritura, DDL y multi-sentencias
# =============================================================================


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "INSERT INTO clients (client_id) VALUES (1)",
        "UPDATE campaigns SET y = 'yes' WHERE campaign_id = 1",
        "DELETE FROM campaigns WHERE campaign_id = 1",
        "DROP TABLE clients",
        "ALTER TABLE clients ADD COLUMN extra TEXT",
        "CREATE TABLE evil (id INT)",
        "TRUNCATE TABLE campaigns",
        "GRANT ALL ON campaigns TO public",
        "REVOKE SELECT ON campaigns FROM public",
        "COPY campaigns TO STDOUT",
        "SET search_path TO public",
        "CALL some_procedure()",
        "DO $$ BEGIN PERFORM 1; END $$",
        "SELECT * INTO temp_copy FROM campaigns",
        "SELECT * FROM campaigns FOR UPDATE",
        "SELECT * FROM campaigns FOR SHARE",
        "WITH wiped AS (DELETE FROM campaigns RETURNING *) SELECT * FROM wiped",
        "WITH edited AS (UPDATE clients SET age = 30 RETURNING *) SELECT * FROM edited",
        "SELECT COUNT(*) FROM campaigns; DROP TABLE clients",
        "   ",
        "SELECT 'unterminated",
    ],
)
def test_validate_read_only_sql_blocks_writes_and_unsafe_statements(
    malicious_sql: str,
) -> None:
    """Cualquier operación de escritura, DDL, bloqueo o multi-sentencia es rechazada."""
    with pytest.raises(ReadOnlyQueryValidationError):
        validate_read_only_sql(malicious_sql, query_id="test_unsafe")


def test_validate_read_only_sql_allows_keywords_inside_literals_and_comments() -> None:
    """No debe generar falsos positivos con palabras reservadas dentro de cadenas o comentarios."""
    safe_sql = """
    -- Comentario sobre update, delete y drop que debe ignorarse
    SELECT
        c.contact,
        'deleted or updated literal' AS note_label,
        COUNT(*) AS total_calls
    FROM campaigns AS c
    WHERE c.y <> 'drop';
    """
    cleaned = validate_read_only_sql(safe_sql, query_id="test_safe")
    assert cleaned.upper().startswith("SELECT")
    assert "--" not in cleaned


# =============================================================================
# 3. Aislamiento estricto de `duration` solo en el Bloque 5 (EX-POST)
# =============================================================================


def test_real_catalog_isolates_duration_strictly_to_block_5_ex_post() -> None:
    """Ninguna consulta de los Bloques 1 a 4 puede usar `duration`; solo Bloque 5 EX-POST."""
    catalog = load_and_validate_catalog(BUSINESS_QUERIES_SQL_FILE)

    ex_ante_queries = [q for q in catalog if q.block < EX_POST_BLOCK_NUMBER]
    ex_post_queries = [q for q in catalog if q.block == EX_POST_BLOCK_NUMBER]

    assert len(ex_ante_queries) == 8
    assert len(ex_post_queries) == 1

    for query in ex_ante_queries:
        assert query.scope == "EX-ANTE"
        assert not re.search(r"\bduration\b", query.sql, re.IGNORECASE)

    ex_post = ex_post_queries[0]
    assert ex_post.scope == "EX-POST"
    assert "EX-POST" in ex_post.title.upper()
    assert "DATA LEAKAGE" in ex_post.title.upper()
    assert re.search(r"\bduration\b", ex_post.sql, re.IGNORECASE)


@pytest.mark.parametrize(
    "leaking_sql",
    [
        "SELECT AVG(duration) AS avg_sec FROM campaigns",
        'SELECT AVG("duration") AS avg_sec FROM campaigns',
        "SELECT COUNT(*) FROM campaigns WHERE duration > 120",
        "WITH cte AS (SELECT duration FROM campaigns) SELECT COUNT(*) FROM cte",
    ],
)
def test_ex_ante_query_with_duration_is_rejected(leaking_sql: str) -> None:
    """Cualquier referencia a `duration` en Bloques 1..4 (EX-ANTE) debe fallar."""
    bad_query = BusinessQuery(
        query_id="b2_leaky_query",
        block=2,
        block_title="Eficiencia comercial",
        title="Consulta con fuga",
        scope="EX-ANTE",
        description="Debe ser rechazada por usar duration en EX-ANTE.",
        sql=leaking_sql,
    )
    with pytest.raises(ReadOnlyQueryValidationError, match="duration"):
        validate_business_query(bad_query)


def test_block_5_requires_ex_post_scope_leakage_label_and_duration() -> None:
    """El Bloque 5 exige clasificación EX-POST, etiqueta DATA LEAKAGE y uso de duration."""
    wrong_scope = BusinessQuery(
        query_id="b5_bad_scope",
        block=5,
        block_title="Auditoría operativa ex-post [EX-POST / DATA LEAKAGE]",
        title="[EX-POST / DATA LEAKAGE] Test",
        scope="EX-ANTE",
        description="Scope incorrecto.",
        sql="SELECT SUM(duration) FROM campaigns",
    )
    with pytest.raises(ReadOnlyQueryValidationError, match="EX-POST"):
        validate_business_query(wrong_scope)

    missing_label = BusinessQuery(
        query_id="b5_missing_label",
        block=5,
        block_title="Auditoría operativa",
        title="Horas de llamada",
        scope="EX-POST",
        description="Falta etiqueta EX-POST / DATA LEAKAGE.",
        sql="SELECT SUM(duration) FROM campaigns",
    )
    with pytest.raises(ReadOnlyQueryValidationError, match="DATA LEAKAGE"):
        validate_business_query(missing_label)

    missing_duration = BusinessQuery(
        query_id="b5_no_duration",
        block=5,
        block_title="Auditoría operativa ex-post [EX-POST / DATA LEAKAGE]",
        title="[EX-POST / DATA LEAKAGE] Sin duration",
        scope="EX-POST",
        description="No audita duration.",
        sql="SELECT COUNT(*) FROM campaigns",
    )
    with pytest.raises(ReadOnlyQueryValidationError, match="duration"):
        validate_business_query(missing_duration)


def test_parse_business_queries_rejects_missing_blocks_or_duplicate_ids() -> None:
    """El catálogo completo exige los 5 bloques y rechaza IDs duplicados."""
    partial_sql = """
    -- @id: only_b1
    -- @block: 1
    -- @block_title: Línea base
    -- @title: Conteo
    -- @scope: EX-ANTE
    -- @description: Conteo simple.
    SELECT COUNT(*) FROM campaigns;
    """
    with pytest.raises(ReadOnlyQueryValidationError, match="Faltan bloques"):
        parse_business_queries(partial_sql, require_all_blocks=True)

    duplicate_sql = partial_sql + "\n" + partial_sql
    with pytest.raises(ReadOnlyQueryValidationError, match="duplicado"):
        parse_business_queries(duplicate_sql, require_all_blocks=False)


# =============================================================================
# 4. Simulador DB-API 2.0 en memoria, informe ejecutivo y garantía cero commit
# =============================================================================


def test_execute_business_queries_in_memory_never_commits_and_formats_report() -> None:
    """Ejecuta las 9 consultas contra el simulador DB-API sin commit y genera informe."""
    catalog = load_and_validate_catalog(BUSINESS_QUERIES_SQL_FILE)
    fake_conn = _InMemoryAnalyticsConnection()

    results = execute_business_queries(fake_conn, catalog)

    assert len(results) == 9
    assert len(fake_conn.executed_sql) == 9
    assert fake_conn.commit_calls == 0
    assert fake_conn.rollback_calls == 1
    assert fake_conn.cursors_opened == 1
    assert fake_conn.cursors_closed == 1

    report = format_analytics_report(
        {
            "mode": "execute",
            "sql_path": str(BUSINESS_QUERIES_SQL_FILE),
            "total_queries": len(results),
            "results": results,
        }
    )

    for block_num in (1, 2, 3, 4, 5):
        assert f"[BLOQUE {block_num}]" in report
    assert "EX-POST / DATA LEAKAGE" in report
    assert "ADVERTENCIA EX-POST / DATA LEAKAGE" in report
    assert "is_exact_intersection" in report
    assert "calls_share_pct" in report
    assert "75.88%" in report
    assert "2,954.63" in report


def test_run_analytics_pipeline_execute_mode_uses_get_connection_without_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifica el flujo completo de ejecución simulado con cierre limpio y cero commit."""
    fake_conn = _InMemoryAnalyticsConnection()

    @contextmanager
    def _fake_get_connection(**kwargs: Any):
        try:
            yield fake_conn
        finally:
            fake_conn.close()

    monkeypatch.setattr(db_analytics, "get_connection", _fake_get_connection)

    summary = run_analytics_pipeline(
        sql_path=BUSINESS_QUERIES_SQL_FILE,
        blocks=[1, 4, 5],
        dry_run=False,
        database_url=FAKE_DB_URL,
        load_env=False,
    )

    assert summary["mode"] == "execute"
    assert summary["total_queries"] == 5
    assert [r.query.block for r in summary["results"]] == [1, 1, 1, 4, 5]
    assert fake_conn.commit_calls == 0
    assert fake_conn.rollback_calls == 1
    assert fake_conn.closed is True


def test_execute_business_queries_sanitizes_credentials_on_driver_error() -> None:
    """Si el driver falla exponiendo URL o contraseña, el error se sanea y no hay commit."""
    catalog = load_and_validate_catalog(BUSINESS_QUERIES_SQL_FILE)
    leaky_error = (
        f"Falló consulta en {FAKE_DB_URL} con clave {FAKE_SECRET_PASSWORD}"
    )
    fake_conn = _InMemoryAnalyticsConnection(
        fail_on_substring="is_housing_loan_unknown",
        fail_error_message=leaky_error,
    )

    with pytest.raises(DatabaseAnalyticsError) as exc_info:
        execute_business_queries(
            fake_conn,
            catalog,
            secrets_to_redact=(FAKE_DB_URL, FAKE_SECRET_PASSWORD),
        )

    message = str(exc_info.value)
    assert "b1_q2_housing_loan_unknown_gap" in message
    assert FAKE_SECRET_PASSWORD not in message
    assert FAKE_SECRET_PASSWORD_ENCODED not in message
    assert "ep-synthetic" not in message
    assert fake_conn.commit_calls == 0
    assert fake_conn.rollback_calls == 1
    assert fake_conn.cursors_closed == 1


def test_execute_business_queries_blocks_unsafe_query_before_cursor_execute() -> None:
    """La revalidación interna impide enviar SQL peligroso al cursor."""
    fake_conn = _InMemoryAnalyticsConnection()
    unsafe_query = BusinessQuery(
        query_id="bad_write",
        block=1,
        block_title="Bloque 1",
        title="Escritura ilegal",
        scope="EX-ANTE",
        description="Debe bloquearse antes de tocar el cursor.",
        sql="DELETE FROM campaigns",
    )

    with pytest.raises(ReadOnlyQueryValidationError):
        execute_business_queries(fake_conn, [unsafe_query])

    assert fake_conn.executed_sql == []
    assert fake_conn.cursors_opened == 0
    assert fake_conn.commit_calls == 0


# =============================================================================
# 5. Modo --dry-run (API y CLI sin .env ni conexión)
# =============================================================================


def test_dry_run_pipeline_and_cli_never_touch_env_or_connection(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--dry-run valida y lista las consultas sin leer .env ni llamar a get_connection()."""

    def _forbid_call(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("No debe llamarse en modo --dry-run.")

    monkeypatch.setattr(db_analytics, "get_database_url", _forbid_call)
    monkeypatch.setattr(db_analytics, "parse_database_url", _forbid_call)
    monkeypatch.setattr(db_analytics, "get_connection", _forbid_call)

    summary = run_analytics_pipeline(dry_run=True)
    assert summary["mode"] == "dry_run"
    assert summary["total_queries"] == 9
    assert summary["validation"] == {
        "read_only": True,
        "single_statement_per_query": True,
        "duration_isolated_to_ex_post": True,
        "blocks_covered": [1, 2, 3, 4, 5],
    }

    exit_code = main(["--dry-run"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "SIMULACIÓN LOCAL (dry-run)" in captured.out
    assert "solo_lectura=OK" in captured.out
    assert "aislamiento_duration=OK" in captured.out
    assert "b4_q1_actionable_segmentation [EX-ANTE]" in captured.out
    assert "b5_q1_ex_post_call_duration_audit [EX-POST / DATA LEAKAGE]" in captured.out


def test_cli_dry_run_supports_block_filter_and_reports_invalid_sql_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifica --block en --dry-run y el código de salida 1 ante SQL inválido."""
    exit_code = main(["--dry-run", "--block", "4"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "b4_q1_actionable_segmentation" in captured.out
    assert "b1_q1_global_baseline" not in captured.out

    bad_sql_file = tmp_path / "bad_queries.sql"
    bad_sql_file.write_text(
        "\n".join(
            [
                "-- @id: q_bad",
                "-- @block: 1",
                "-- @block_title: Bloque 1",
                "-- @title: Escritura",
                "-- @scope: EX-ANTE",
                "-- @description: Intento de escritura.",
                "DROP TABLE campaigns;",
            ]
        ),
        encoding="utf-8",
    )

    bad_exit = main(["--dry-run", "--sql-file", str(bad_sql_file)])
    bad_captured = capsys.readouterr()

    assert bad_exit == 1
    assert bad_captured.out == ""
    assert "Error en analítica SQL de PostgreSQL:" in bad_captured.err
    assert "SELECT o WITH" in bad_captured.err
