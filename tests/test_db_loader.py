"""Pruebas unitarias offline para el esquema SQL y cargador relacional PostgreSQL."""

from __future__ import annotations

from collections.abc import Sequence
import copy
import csv
import io
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from bank_marketing.config import RAW_CSV_SEPARATOR, SCHEMA_SQL_FILE
import bank_marketing.db.connection as db_connection
from bank_marketing.db.loader import (
    CAMPAIGN_STAGING_COLUMNS,
    CLIENT_COLUMNS,
    MACRO_STAGING_COLUMNS,
    DatabaseLoadError,
    format_load_report,
    iter_csv_batch_streams,
    load_schema_sql,
    load_tables_to_db,
    main,
    prepare_relational_tables,
    run_load_pipeline,
    split_sql_statements,
)

FAKE_SECRET_PASSWORD = "Top$ecret!Load#2026"
FAKE_SECRET_PASSWORD_ENCODED = "Top%24ecret%21Load%232026"
FAKE_DB_URL = (
    f"postgresql://analyst:{FAKE_SECRET_PASSWORD_ENCODED}"
    "@ep-synthetic.eu-central-1.aws.neon.tech:5432/neondb?sslmode=require"
)


@pytest.fixture(autouse=True)
def isolate_env_from_workspace_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Aísla todas las pruebas para no leer nunca .env ni heredar DATABASE_URL."""
    monkeypatch.setattr(db_connection, "ENV_FILE", tmp_path / "isolated.env")
    monkeypatch.delenv("DATABASE_URL", raising=False)


def _build_synthetic_raw_df() -> pd.DataFrame:
    """Construye un DataFrame crudo sintético (21 columnas) con casos clave del dataset.

    Incluye:
    - Edad mínima real del dataset (17 años).
    - Categorías 'unknown' (incluida intersección housing/loan = 'unknown').
    - Centinela pdays = 999 y pdays real (6).
    - Dos filas duplicadas exactas (como las 12 del CSV original).
    - Dos contextos macroeconómicos distintos repetidos entre filas.
    """
    rows = [
        {
            "age": 17,
            "job": "student",
            "marital": "single",
            "education": "unknown",
            "default": "no",
            "housing": "unknown",
            "loan": "unknown",
            "contact": "cellular",
            "month": "mar",
            "day_of_week": "mon",
            "duration": 240,
            "campaign": 1,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": -1.8,
            "cons.price.idx": 92.843,
            "cons.conf.idx": -50.0,
            "euribor3m": 1.299,
            "nr.employed": 5099.1,
            "y": "yes",
        },
        {
            "age": 45,
            "job": "admin.",
            "marital": "married",
            "education": "university.degree",
            "default": "unknown",
            "housing": "yes",
            "loan": "no",
            "contact": "telephone",
            "month": "may",
            "day_of_week": "wed",
            "duration": 0,
            "campaign": 3,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": 1.1,
            "cons.price.idx": 93.994,
            "cons.conf.idx": -36.4,
            "euribor3m": 4.857,
            "nr.employed": 5191.0,
            "y": "no",
        },
        # Duplicado exacto de la fila 2 (debe preservarse con client_id/campaign_id propio)
        {
            "age": 45,
            "job": "admin.",
            "marital": "married",
            "education": "university.degree",
            "default": "unknown",
            "housing": "yes",
            "loan": "no",
            "contact": "telephone",
            "month": "may",
            "day_of_week": "wed",
            "duration": 0,
            "campaign": 3,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": 1.1,
            "cons.price.idx": 93.994,
            "cons.conf.idx": -36.4,
            "euribor3m": 4.857,
            "nr.employed": 5191.0,
            "y": "no",
        },
        {
            "age": 68,
            "job": "retired",
            "marital": "divorced",
            "education": "high.school",
            "default": "no",
            "housing": "no",
            "loan": "yes",
            "contact": "cellular",
            "month": "oct",
            "day_of_week": "fri",
            "duration": 512,
            "campaign": 2,
            "pdays": 6,
            "previous": 2,
            "poutcome": "success",
            "emp.var.rate": -1.8,
            "cons.price.idx": 92.843,
            "cons.conf.idx": -50.0,
            "euribor3m": 1.299,
            "nr.employed": 5099.1,
            "y": "yes",
        },
        {
            "age": 33,
            "job": "unknown",
            "marital": "unknown",
            "education": "basic.9y",
            "default": "yes",
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "month": "jul",
            "day_of_week": "thu",
            "duration": 120,
            "campaign": 6,
            "pdays": 999,
            "previous": 1,
            "poutcome": "failure",
            "emp.var.rate": 1.1,
            "cons.price.idx": 93.994,
            "cons.conf.idx": -36.4,
            "euribor3m": 4.857,
            "nr.employed": 5191.0,
            "y": "no",
        },
    ]
    return pd.DataFrame(rows)


class _InMemoryPostgresState:
    """Estado persistente en memoria que emula tablas, PK/UNIQUE, FKs y transacciones."""

    def __init__(self) -> None:
        self.next_macro_id = 1
        self.macro_by_key: dict[tuple[str, ...], int] = {}
        self.macro_by_id: dict[int, tuple[str, ...]] = {}
        self.clients: dict[int, dict[str, Any]] = {}
        self.campaigns: dict[int, dict[str, Any]] = {}
        self.ddl_applied_count = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "next_macro_id": self.next_macro_id,
            "macro_by_key": copy.deepcopy(self.macro_by_key),
            "macro_by_id": copy.deepcopy(self.macro_by_id),
            "clients": copy.deepcopy(self.clients),
            "campaigns": copy.deepcopy(self.campaigns),
            "ddl_applied_count": self.ddl_applied_count,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.next_macro_id = snap["next_macro_id"]
        self.macro_by_key = copy.deepcopy(snap["macro_by_key"])
        self.macro_by_id = copy.deepcopy(snap["macro_by_id"])
        self.clients = copy.deepcopy(snap["clients"])
        self.campaigns = copy.deepcopy(snap["campaigns"])
        self.ddl_applied_count = snap["ddl_applied_count"]


class _InMemoryPostgresCursor:
    """Cursor DB-API 2.0 en memoria que valida COPY con stream.read() y ON CONFLICT."""

    def __init__(self, conn: _InMemoryPostgresConnection) -> None:
        self._conn = conn
        self._last_row: tuple[Any, ...] | None = None
        self.closed = False

    def execute(
        self,
        operation: str,
        args: Sequence[Any] = (),
        stream: Any = None,
    ) -> None:
        assert not self.closed, "Cursor ya cerrado."
        self._conn.ensure_tx_started()
        sql = operation.strip()
        self._conn.executed_sql.append(sql)

        if self._conn.fail_on_substring and self._conn.fail_on_substring in sql:
            raise RuntimeError(self._conn.fail_error_message)

        upper = sql.upper()

        if upper.startswith(("CREATE TABLE", "CREATE INDEX", "COMMENT ON")):
            self._conn.state.ddl_applied_count += 1
            self._last_row = None
            return

        if upper.startswith("DROP TABLE IF EXISTS TMP_"):
            self._conn.reset_temp_tables()
            self._last_row = None
            return

        if upper.startswith("CREATE TEMP TABLE"):
            self._last_row = None
            return

        if upper.startswith("COPY "):
            assert stream is not None, "COPY FROM STDIN requiere parámetro stream."
            assert hasattr(stream, "read"), (
                "El contrato de pg8000 prefiere un objeto file-like con .read()."
            )
            chunks: list[bytes] = []
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                assert isinstance(chunk, bytes), "El stream COPY debe producir bytes UTF-8."
                chunks.append(chunk)
            payload = b"".join(chunks).decode("utf-8")
            rows = list(csv.reader(io.StringIO(payload)))
            self._conn.copy_calls.append((sql, len(rows)))

            if "COPY TMP_MACRO_INDICATORS" in upper:
                for row in rows:
                    self._conn.tmp_macro[int(row[0])] = tuple(row[1:])
            elif "COPY TMP_CLIENTS" in upper:
                for row in rows:
                    self._conn.tmp_clients.append(
                        {
                            "client_id": int(row[0]),
                            "age": int(row[1]),
                            "job": row[2],
                            "marital": row[3],
                            "education": row[4],
                            "credit_default": row[5],
                            "housing": row[6],
                            "loan": row[7],
                        }
                    )
            elif "COPY TMP_CAMPAIGNS" in upper:
                for row in rows:
                    self._conn.tmp_campaigns.append(
                        {
                            "campaign_id": int(row[0]),
                            "client_id": int(row[1]),
                            "staging_macro_id": int(row[2]),
                            "contact": row[3],
                            "month": row[4],
                            "day_of_week": row[5],
                            "campaign": int(row[6]),
                            "pdays": int(row[7]),
                            "previous": int(row[8]),
                            "poutcome": row[9],
                            "duration": int(row[10]),
                            "y": row[11],
                        }
                    )
            else:
                raise AssertionError(f"Sentencia COPY inesperada: {sql}")
            self._last_row = None
            return

        if upper.startswith("INSERT INTO MACRO_INDICATORS"):
            for staging_id in sorted(self._conn.tmp_macro):
                key = self._conn.tmp_macro[staging_id]
                if key not in self._conn.state.macro_by_key:
                    macro_id = self._conn.state.next_macro_id
                    self._conn.state.next_macro_id += 1
                    self._conn.state.macro_by_key[key] = macro_id
                    self._conn.state.macro_by_id[macro_id] = key
            self._last_row = None
            return

        if upper.startswith("INSERT INTO CLIENTS"):
            for row in sorted(self._conn.tmp_clients, key=lambda item: item["client_id"]):
                self._conn.state.clients[row["client_id"]] = dict(row)
            self._last_row = None
            return

        if upper.startswith("INSERT INTO CAMPAIGNS"):
            for row in sorted(self._conn.tmp_campaigns, key=lambda item: item["campaign_id"]):
                macro_key = self._conn.tmp_macro[row["staging_macro_id"]]
                macro_id = self._conn.state.macro_by_key[macro_key]
                assert row["client_id"] in self._conn.state.clients, (
                    "Violación de FK client_id en campaigns."
                )
                stored = dict(row)
                stored.pop("staging_macro_id")
                stored["macro_id"] = macro_id
                self._conn.state.campaigns[row["campaign_id"]] = stored
            self._last_row = None
            return

        if upper == "SELECT COUNT(*) FROM MACRO_INDICATORS":
            self._last_row = (len(self._conn.state.macro_by_id),)
            return
        if upper == "SELECT COUNT(*) FROM CLIENTS":
            self._last_row = (len(self._conn.state.clients),)
            return
        if upper == "SELECT COUNT(*) FROM CAMPAIGNS":
            self._last_row = (len(self._conn.state.campaigns),)
            return

        raise AssertionError(f"Sentencia SQL no soportada por el simulador: {sql}")

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._last_row

    def close(self) -> None:
        self.closed = True


class _InMemoryPostgresConnection:
    """Conexión DB-API 2.0 transaccional en memoria para pruebas offline."""

    def __init__(
        self,
        state: _InMemoryPostgresState | None = None,
        *,
        fail_on_substring: str | None = None,
        fail_error_message: str = "error simulado en BD",
    ) -> None:
        self.state = state or _InMemoryPostgresState()
        self.fail_on_substring = fail_on_substring
        self.fail_error_message = fail_error_message
        self.executed_sql: list[str] = []
        self.copy_calls: list[tuple[str, int]] = []
        self.commit_count = 0
        self.rollback_count = 0
        self.closed = False
        self._tx_snapshot: dict[str, Any] | None = None
        self.tmp_macro: dict[int, tuple[str, ...]] = {}
        self.tmp_clients: list[dict[str, Any]] = []
        self.tmp_campaigns: list[dict[str, Any]] = []

    def ensure_tx_started(self) -> None:
        if self._tx_snapshot is None:
            self._tx_snapshot = self.state.snapshot()

    def reset_temp_tables(self) -> None:
        self.tmp_macro = {}
        self.tmp_clients = []
        self.tmp_campaigns = []

    def cursor(self) -> _InMemoryPostgresCursor:
        return _InMemoryPostgresCursor(self)

    def commit(self) -> None:
        self.commit_count += 1
        self._tx_snapshot = None
        self.reset_temp_tables()

    def rollback(self) -> None:
        self.rollback_count += 1
        if self._tx_snapshot is not None:
            self.state.restore(self._tx_snapshot)
            self._tx_snapshot = None
        self.reset_temp_tables()

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Validación de sql/schema.sql y del divisor de sentencias SQL
# ---------------------------------------------------------------------------


def test_schema_sql_contains_three_tables_constraints_and_governance_comments() -> None:
    sql_text = load_schema_sql(SCHEMA_SQL_FILE)
    statements = split_sql_statements(sql_text)

    assert len(statements) >= 15

    lowered = sql_text.lower()
    assert "create table if not exists macro_indicators" in lowered
    assert "create table if not exists clients" in lowered
    assert "create table if not exists campaigns" in lowered

    # PK, FK y clave natural
    assert "uq_macro_indicators_natural_key unique" in lowered
    assert "references clients (client_id)" in lowered
    assert "references macro_indicators (macro_id)" in lowered

    # Renombre default -> credit_default y columnas derivadas de calidad
    assert "credit_default varchar(16) not null" in lowered
    assert "is_housing_loan_unknown boolean generated always as" in lowered
    assert "pdays_not_contacted boolean generated always as (pdays = 999) stored" in lowered
    assert "subscribed boolean generated always as (y = 'yes') stored" in lowered

    # Restricciones CHECK obligatorias
    assert "check (age between 16 and 120)" in lowered
    assert "check (campaign >= 1)" in lowered
    assert "check (duration >= 0)" in lowered
    assert "check (pdays >= 0 and pdays <= 999)" in lowered
    assert "check (previous >= 0)" in lowered
    assert "check (y in ('no', 'yes'))" in lowered
    assert "'unknown'" in lowered

    # Documentación obligatoria: instantánea de clients y duration ex-post
    assert "instantánea del perfil del cliente por registro" in lowered
    assert "ex-post" in lowered
    assert "data leakage" in lowered
    assert "no usar para segmentación" in lowered


def test_split_sql_statements_handles_quotes_comments_and_unclosed_errors() -> None:
    sample_sql = """
    -- Comentario con punto y coma ; que no debe partir
    CREATE TABLE t1 (id INT);
    /* Bloque ; multilínea */
    COMMENT ON TABLE t1 IS 'Texto con ''comillas'' y ; dentro';
    """
    stmts = split_sql_statements(sample_sql)
    assert len(stmts) == 2
    assert stmts[0] == "CREATE TABLE t1 (id INT)"
    assert stmts[1] == "COMMENT ON TABLE t1 IS 'Texto con ''comillas'' y ; dentro'"

    with pytest.raises(ValueError, match="comillas simples"):
        split_sql_statements("SELECT 'sin cerrar;")

    with pytest.raises(ValueError, match="comentario de bloque"):
        split_sql_statements("/* bloque sin cerrar")


# ---------------------------------------------------------------------------
# 2. Preparación de tablas relacionales y validación fail-fast
# ---------------------------------------------------------------------------


def test_prepare_relational_tables_preserves_duplicates_unknowns_pdays_999_and_macro_dedup() -> (
    None
):
    raw_df = _build_synthetic_raw_df()
    prepared = prepare_relational_tables(raw_df)

    assert prepared.source_rows == 5
    assert list(prepared.macro_indicators.columns) == list(MACRO_STAGING_COLUMNS)
    assert list(prepared.clients.columns) == list(CLIENT_COLUMNS)
    assert list(prepared.campaigns.columns) == list(CAMPAIGN_STAGING_COLUMNS)

    # 5 filas pero solo 2 contextos macroeconómicos únicos
    assert len(prepared.macro_indicators) == 2
    assert len(prepared.clients) == 5
    assert len(prepared.campaigns) == 5

    # IDs deterministas 1..5 preservando las 2 filas duplicadas exactas
    assert prepared.clients["client_id"].tolist() == [1, 2, 3, 4, 5]
    assert prepared.campaigns["campaign_id"].tolist() == [1, 2, 3, 4, 5]
    assert prepared.campaigns["client_id"].tolist() == [1, 2, 3, 4, 5]

    # Edad mínima 17 aceptada, default -> credit_default, 'unknown' y pdays=999 preservados
    assert int(prepared.clients.loc[0, "age"]) == 17
    assert "credit_default" in prepared.clients.columns
    assert "default" not in prepared.clients.columns
    assert prepared.clients.loc[1, "credit_default"] == "unknown"
    assert prepared.clients.loc[0, "housing"] == "unknown"
    assert prepared.clients.loc[0, "loan"] == "unknown"
    assert int(prepared.campaigns.loc[0, "pdays"]) == 999
    assert int(prepared.campaigns.loc[3, "pdays"]) == 6

    # Filas 0 y 3 comparten el mismo contexto macro; filas 1, 2 y 4 comparten el otro
    assert (
        prepared.campaigns.loc[0, "staging_macro_id"]
        == prepared.campaigns.loc[3, "staging_macro_id"]
    )
    assert (
        prepared.campaigns.loc[1, "staging_macro_id"]
        == prepared.campaigns.loc[2, "staging_macro_id"]
        == prepared.campaigns.loc[4, "staging_macro_id"]
    )
    assert (
        prepared.campaigns.loc[0, "staging_macro_id"]
        != prepared.campaigns.loc[1, "staging_macro_id"]
    )


@pytest.mark.parametrize(
    ("column", "bad_value", "expected_match"),
    [
        ("age", 15, "age"),
        ("age", 121, "age"),
        ("campaign", 0, "campaign"),
        ("duration", -5, "duration"),
        ("pdays", -1, "pdays"),
        ("pdays", 1000, "pdays"),
        ("previous", -1, "previous"),
        ("y", "maybe", "'y'"),
        ("job", "astronaut", "'job'"),
        ("default", "invalid", "'credit_default'"),
        ("euribor3m", 45.0, "euribor3m"),
        ("cons.price.idx", 0.0, "cons_price_idx"),
        ("nr.employed", -10.0, "nr_employed"),
    ],
)
def test_prepare_relational_tables_rejects_invalid_values(
    column: str,
    bad_value: Any,
    expected_match: str,
) -> None:
    df = _build_synthetic_raw_df()
    df.loc[0, column] = bad_value

    with pytest.raises(ValueError, match=expected_match):
        prepare_relational_tables(df)


def test_prepare_relational_tables_rejects_empty_or_missing_columns() -> None:
    df = _build_synthetic_raw_df()
    with pytest.raises(ValueError, match="vacío"):
        prepare_relational_tables(df.iloc[0:0])

    with pytest.raises(ValueError, match="Faltan columnas"):
        prepare_relational_tables(df.drop(columns=["euribor3m"]))


# ---------------------------------------------------------------------------
# 3. Streaming CSV en bloques io.BytesIO (contrato pg8000==1.31.8)
# ---------------------------------------------------------------------------


def test_iter_csv_batch_streams_produces_bytesio_batches_with_fixed_macro_scales() -> None:
    prepared = prepare_relational_tables(_build_synthetic_raw_df())

    client_batches = list(iter_csv_batch_streams(prepared.clients, CLIENT_COLUMNS, batch_size=2))
    assert [count for count, _ in client_batches] == [2, 2, 1]
    for _count, stream in client_batches:
        assert isinstance(stream, io.BytesIO)
        assert hasattr(stream, "read")

    macro_batches = list(
        iter_csv_batch_streams(prepared.macro_indicators, MACRO_STAGING_COLUMNS, batch_size=10)
    )
    assert len(macro_batches) == 1
    csv_text = macro_batches[0][1].read().decode("utf-8")
    parsed_rows = list(csv.reader(io.StringIO(csv_text)))
    assert len(parsed_rows) == 2
    # Verificar escalas fijas (1, 3, 1, 3, 1 decimales)
    assert parsed_rows[0][1:] == ["-1.8", "92.843", "-50.0", "1.299", "5099.1"]
    assert parsed_rows[1][1:] == ["1.1", "93.994", "-36.4", "4.857", "5191.0"]

    with pytest.raises(ValueError, match="batch_size"):
        list(iter_csv_batch_streams(prepared.clients, CLIENT_COLUMNS, batch_size=0))


# ---------------------------------------------------------------------------
# 4. Carga atómica, COPY por lotes, idempotencia (doble ejecución) y rollback
# ---------------------------------------------------------------------------


def test_load_tables_to_db_uses_batched_copy_and_is_strictly_idempotent() -> None:
    prepared = prepare_relational_tables(_build_synthetic_raw_df())
    shared_state = _InMemoryPostgresState()

    # Primera ejecución con batch_size=2 (macro: 1 bloque, clients: 3, campaigns: 3)
    conn_run1 = _InMemoryPostgresConnection(state=shared_state)
    result_run1 = load_tables_to_db(conn_run1, prepared, batch_size=2)

    assert conn_run1.commit_count == 1
    assert conn_run1.rollback_count == 0
    assert result_run1["copy_batches"] == {
        "macro_indicators": 1,
        "clients": 3,
        "campaigns": 3,
    }
    assert result_run1["db_counts"] == {
        "macro_indicators": 2,
        "clients": 5,
        "campaigns": 5,
    }
    # Confirmar que se usó COPY por lotes y nunca INSERT VALUES fila a fila
    assert len(conn_run1.copy_calls) == 7
    assert not any("VALUES" in stmt.upper() for stmt in conn_run1.executed_sql)

    snapshot_after_run1 = shared_state.snapshot()

    # Segunda ejecución consecutiva sobre la misma BD -> cero duplicados, mismos conteos
    conn_run2 = _InMemoryPostgresConnection(state=shared_state)
    result_run2 = load_tables_to_db(conn_run2, prepared, batch_size=2)

    assert conn_run2.commit_count == 1
    assert conn_run2.rollback_count == 0
    assert (
        result_run2["db_counts"]
        == result_run1["db_counts"]
        == {
            "macro_indicators": 2,
            "clients": 5,
            "campaigns": 5,
        }
    )
    assert shared_state.macro_by_id == snapshot_after_run1["macro_by_id"]
    assert shared_state.clients == snapshot_after_run1["clients"]
    assert shared_state.campaigns == snapshot_after_run1["campaigns"]


def test_load_tables_to_db_rolls_back_atomically_and_sanitizes_secrets_on_error() -> None:
    prepared = prepare_relational_tables(_build_synthetic_raw_df())
    shared_state = _InMemoryPostgresState()

    # Carga inicial válida
    initial_conn = _InMemoryPostgresConnection(state=shared_state)
    load_tables_to_db(initial_conn, prepared, batch_size=5)
    state_before_failure = shared_state.snapshot()

    # Segunda carga con una fila modificada y un fallo simulado justo al fusionar campaigns
    modified_df = _build_synthetic_raw_df()
    modified_df.loc[0, "age"] = 99
    modified_prepared = prepare_relational_tables(modified_df)

    failing_conn = _InMemoryPostgresConnection(
        state=shared_state,
        fail_on_substring="INSERT INTO campaigns",
        fail_error_message=(f"fallo simulado usando {FAKE_DB_URL} pwd={FAKE_SECRET_PASSWORD}"),
    )

    with pytest.raises(DatabaseLoadError) as exc_info:
        load_tables_to_db(
            failing_conn,
            modified_prepared,
            batch_size=5,
            secrets_to_redact=(FAKE_DB_URL, FAKE_SECRET_PASSWORD),
        )

    assert failing_conn.commit_count == 0
    assert failing_conn.rollback_count == 1
    # El rollback revirtió incluso el UPDATE ya ejecutado sobre clients
    assert shared_state.clients == state_before_failure["clients"]
    assert shared_state.clients[1]["age"] == 17
    assert shared_state.campaigns == state_before_failure["campaigns"]

    error_message = str(exc_info.value)
    assert FAKE_SECRET_PASSWORD not in error_message
    assert FAKE_DB_URL not in error_message
    assert "***" in error_message


# ---------------------------------------------------------------------------
# 5. Pipeline end-to-end offline (--dry-run y CLI sin red ni .env)
# ---------------------------------------------------------------------------


def test_run_load_pipeline_dry_run_and_cli_never_connect_or_read_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = tmp_path / "synthetic_bank.csv"
    _build_synthetic_raw_df().to_csv(csv_path, sep=RAW_CSV_SEPARATOR, index=False)

    def _forbid_connect(**kwargs: Any) -> Any:
        raise AssertionError("No debe abrirse conexión a PostgreSQL en modo --dry-run.")

    monkeypatch.setattr(db_connection.pg8000.dbapi, "connect", _forbid_connect)

    summary = run_load_pipeline(
        data_path=csv_path,
        schema_path=SCHEMA_SQL_FILE,
        batch_size=2,
        dry_run=True,
    )
    assert summary["mode"] == "dry_run"
    assert summary["source_rows"] == 5
    assert summary["prepared_rows"] == {
        "macro_indicators": 2,
        "clients": 5,
        "campaigns": 5,
    }
    assert summary["copy_batches"] == {
        "macro_indicators": 1,
        "clients": 3,
        "campaigns": 3,
    }

    exit_code = main(["--path", str(csv_path), "--batch-size", "2", "--dry-run"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert captured.out.strip() == format_load_report(summary)


def test_run_load_pipeline_with_mocked_connection_executes_full_load_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "synthetic_bank.csv"
    _build_synthetic_raw_df().to_csv(csv_path, sep=RAW_CSV_SEPARATOR, index=False)

    shared_state = _InMemoryPostgresState()
    fake_conn = _InMemoryPostgresConnection(state=shared_state)

    monkeypatch.setattr(
        db_connection.pg8000.dbapi,
        "connect",
        lambda **kwargs: fake_conn,
    )

    summary = run_load_pipeline(
        data_path=csv_path,
        schema_path=SCHEMA_SQL_FILE,
        batch_size=2,
        dry_run=False,
        database_url=FAKE_DB_URL,
        load_env=False,
    )

    assert summary["mode"] == "load"
    assert summary["db_counts"] == {
        "macro_indicators": 2,
        "clients": 5,
        "campaigns": 5,
    }
    assert fake_conn.commit_count == 1
    assert fake_conn.closed is True
