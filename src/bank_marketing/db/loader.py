"""Preparación relacional y carga atómica/idempotente en PostgreSQL (Neon).

Reutiliza la ingesta y normalización de ``bank_marketing.data.audit`` (sin
modificar el CSV crudo) y la gestión segura de conexión de
``bank_marketing.db.connection`` usando exclusivamente ``pg8000`` y la
biblioteca estándar.

Notas de diseño verificadas contra ``pg8000==1.31.8``:
- ``COPY ... FROM STDIN WITH (FORMAT csv, ENCODING 'UTF8')`` recibe objetos
  tipo archivo ``io.BytesIO`` con método ``.read()`` por bloques de
  ``batch_size`` filas (nunca inserciones fila a fila).
- El DDL de ``sql/schema.sql`` se divide en sentencias individuales (respetando
  comillas simples y comentarios SQL) y se ejecuta sentencia por sentencia.
- Toda la carga se ejecuta en una única transacción atómica sobre tablas
  temporales ``ON COMMIT DROP`` consolidadas mediante ``INSERT ... ON CONFLICT``
  para garantizar idempotencia estricta (cero duplicados en re-ejecuciones).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Sequence
import csv
from dataclasses import dataclass
import io
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from bank_marketing.config import RAW_DATA_FILE, SCHEMA_SQL_FILE
from bank_marketing.data.audit import (
    EXPECTED_RAW_COLUMNS,
    PDAYS_NOT_CONTACTED_VALUE,
    load_raw_data,
    normalize_column_names,
)
from bank_marketing.db.connection import (
    DatabaseConfigError,
    DatabaseConnectionError,
    _sanitize_error_message,
    get_connection,
    get_database_url,
    parse_database_url,
)

DEFAULT_BATCH_SIZE = 5000

MIN_VALID_AGE = 16
MAX_VALID_AGE = 120
MIN_CAMPAIGN_CONTACTS = 1
MIN_PDAYS = 0
MAX_PDAYS = PDAYS_NOT_CONTACTED_VALUE
MIN_PREVIOUS_CONTACTS = 0
MIN_DURATION_SECONDS = 0
MIN_EURIBOR3M = -5.0
MAX_EURIBOR3M = 30.0

MACRO_VALUE_COLUMNS: tuple[str, ...] = (
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
)
MACRO_DECIMAL_SCALES: dict[str, int] = {
    "emp_var_rate": 1,
    "cons_price_idx": 3,
    "cons_conf_idx": 1,
    "euribor3m": 3,
    "nr_employed": 1,
}
MACRO_STAGING_COLUMNS: tuple[str, ...] = ("staging_macro_id", *MACRO_VALUE_COLUMNS)

CLIENT_COLUMNS: tuple[str, ...] = (
    "client_id",
    "age",
    "job",
    "marital",
    "education",
    "credit_default",
    "housing",
    "loan",
)

CAMPAIGN_STAGING_COLUMNS: tuple[str, ...] = (
    "campaign_id",
    "client_id",
    "staging_macro_id",
    "contact",
    "month",
    "day_of_week",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "duration",
    "y",
)

EXPECTED_NORMALIZED_COLUMNS: tuple[str, ...] = tuple(
    col.replace(".", "_") for col in EXPECTED_RAW_COLUMNS
)

ALLOWED_JOBS: frozenset[str] = frozenset(
    {
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    }
)
ALLOWED_MARITAL: frozenset[str] = frozenset(
    {"divorced", "married", "single", "unknown"}
)
ALLOWED_EDUCATION: frozenset[str] = frozenset(
    {
        "basic.4y",
        "basic.6y",
        "basic.9y",
        "high.school",
        "illiterate",
        "professional.course",
        "university.degree",
        "unknown",
    }
)
ALLOWED_YES_NO_UNKNOWN: frozenset[str] = frozenset({"no", "yes", "unknown"})
ALLOWED_CONTACT: frozenset[str] = frozenset({"cellular", "telephone"})
ALLOWED_MONTHS: frozenset[str] = frozenset(
    {
        "jan",
        "feb",
        "mar",
        "apr",
        "may",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    }
)
ALLOWED_DAYS_OF_WEEK: frozenset[str] = frozenset({"mon", "tue", "wed", "thu", "fri"})
ALLOWED_POUTCOME: frozenset[str] = frozenset({"failure", "nonexistent", "success"})
ALLOWED_TARGET_VALUES: frozenset[str] = frozenset({"no", "yes"})

_CATEGORICAL_DOMAINS: dict[str, frozenset[str]] = {
    "job": ALLOWED_JOBS,
    "marital": ALLOWED_MARITAL,
    "education": ALLOWED_EDUCATION,
    "credit_default": ALLOWED_YES_NO_UNKNOWN,
    "housing": ALLOWED_YES_NO_UNKNOWN,
    "loan": ALLOWED_YES_NO_UNKNOWN,
    "contact": ALLOWED_CONTACT,
    "month": ALLOWED_MONTHS,
    "day_of_week": ALLOWED_DAYS_OF_WEEK,
    "poutcome": ALLOWED_POUTCOME,
    "y": ALLOWED_TARGET_VALUES,
}

_INTEGER_COLUMNS: tuple[str, ...] = (
    "age",
    "campaign",
    "pdays",
    "previous",
    "duration",
)

_STAGING_SETUP_STATEMENTS: tuple[str, ...] = (
    "DROP TABLE IF EXISTS tmp_campaigns, tmp_clients, tmp_macro_indicators",
    """
    CREATE TEMP TABLE tmp_macro_indicators (
        staging_macro_id INTEGER NOT NULL,
        emp_var_rate NUMERIC(4, 1) NOT NULL,
        cons_price_idx NUMERIC(6, 3) NOT NULL,
        cons_conf_idx NUMERIC(5, 1) NOT NULL,
        euribor3m NUMERIC(5, 3) NOT NULL,
        nr_employed NUMERIC(6, 1) NOT NULL
    ) ON COMMIT DROP
    """.strip(),
    """
    CREATE TEMP TABLE tmp_clients (
        client_id INTEGER NOT NULL,
        age SMALLINT NOT NULL,
        job VARCHAR(32) NOT NULL,
        marital VARCHAR(16) NOT NULL,
        education VARCHAR(32) NOT NULL,
        credit_default VARCHAR(16) NOT NULL,
        housing VARCHAR(16) NOT NULL,
        loan VARCHAR(16) NOT NULL
    ) ON COMMIT DROP
    """.strip(),
    """
    CREATE TEMP TABLE tmp_campaigns (
        campaign_id INTEGER NOT NULL,
        client_id INTEGER NOT NULL,
        staging_macro_id INTEGER NOT NULL,
        contact VARCHAR(16) NOT NULL,
        month VARCHAR(3) NOT NULL,
        day_of_week VARCHAR(3) NOT NULL,
        campaign SMALLINT NOT NULL,
        pdays SMALLINT NOT NULL,
        previous SMALLINT NOT NULL,
        poutcome VARCHAR(16) NOT NULL,
        duration INTEGER NOT NULL,
        y VARCHAR(3) NOT NULL
    ) ON COMMIT DROP
    """.strip(),
)

_COPY_TMP_MACRO_SQL = (
    "COPY tmp_macro_indicators ("
    + ", ".join(MACRO_STAGING_COLUMNS)
    + ") FROM STDIN WITH (FORMAT csv, ENCODING 'UTF8')"
)
_COPY_TMP_CLIENTS_SQL = (
    "COPY tmp_clients ("
    + ", ".join(CLIENT_COLUMNS)
    + ") FROM STDIN WITH (FORMAT csv, ENCODING 'UTF8')"
)
_COPY_TMP_CAMPAIGNS_SQL = (
    "COPY tmp_campaigns ("
    + ", ".join(CAMPAIGN_STAGING_COLUMNS)
    + ") FROM STDIN WITH (FORMAT csv, ENCODING 'UTF8')"
)

_MERGE_MACRO_SQL = """
INSERT INTO macro_indicators (
    emp_var_rate,
    cons_price_idx,
    cons_conf_idx,
    euribor3m,
    nr_employed
)
SELECT
    emp_var_rate,
    cons_price_idx,
    cons_conf_idx,
    euribor3m,
    nr_employed
FROM tmp_macro_indicators
ORDER BY staging_macro_id
ON CONFLICT (
    emp_var_rate,
    cons_price_idx,
    cons_conf_idx,
    euribor3m,
    nr_employed
) DO NOTHING
""".strip()

_MERGE_CLIENTS_SQL = """
INSERT INTO clients (
    client_id,
    age,
    job,
    marital,
    education,
    credit_default,
    housing,
    loan
)
SELECT
    client_id,
    age,
    job,
    marital,
    education,
    credit_default,
    housing,
    loan
FROM tmp_clients
ORDER BY client_id
ON CONFLICT (client_id) DO UPDATE SET
    age = EXCLUDED.age,
    job = EXCLUDED.job,
    marital = EXCLUDED.marital,
    education = EXCLUDED.education,
    credit_default = EXCLUDED.credit_default,
    housing = EXCLUDED.housing,
    loan = EXCLUDED.loan
""".strip()

_MERGE_CAMPAIGNS_SQL = """
INSERT INTO campaigns (
    campaign_id,
    client_id,
    macro_id,
    contact,
    month,
    day_of_week,
    campaign,
    pdays,
    previous,
    poutcome,
    duration,
    y
)
SELECT
    tc.campaign_id,
    tc.client_id,
    m.macro_id,
    tc.contact,
    tc.month,
    tc.day_of_week,
    tc.campaign,
    tc.pdays,
    tc.previous,
    tc.poutcome,
    tc.duration,
    tc.y
FROM tmp_campaigns AS tc
INNER JOIN tmp_macro_indicators AS tm
    ON tc.staging_macro_id = tm.staging_macro_id
INNER JOIN macro_indicators AS m
    ON m.emp_var_rate = tm.emp_var_rate
    AND m.cons_price_idx = tm.cons_price_idx
    AND m.cons_conf_idx = tm.cons_conf_idx
    AND m.euribor3m = tm.euribor3m
    AND m.nr_employed = tm.nr_employed
ORDER BY tc.campaign_id
ON CONFLICT (campaign_id) DO UPDATE SET
    client_id = EXCLUDED.client_id,
    macro_id = EXCLUDED.macro_id,
    contact = EXCLUDED.contact,
    month = EXCLUDED.month,
    day_of_week = EXCLUDED.day_of_week,
    campaign = EXCLUDED.campaign,
    pdays = EXCLUDED.pdays,
    previous = EXCLUDED.previous,
    poutcome = EXCLUDED.poutcome,
    duration = EXCLUDED.duration,
    y = EXCLUDED.y
""".strip()


class DatabaseLoadError(DatabaseConnectionError):
    """Error durante la aplicación de esquema o carga masiva en PostgreSQL."""


@dataclass(frozen=True)
class PreparedTables:
    """Tablas relacionales preparadas en memoria listas para carga masiva."""

    macro_indicators: pd.DataFrame
    clients: pd.DataFrame
    campaigns: pd.DataFrame
    source_rows: int


def load_schema_sql(schema_path: Path | str = SCHEMA_SQL_FILE) -> str:
    """Lee el archivo DDL SQL en modo solo lectura."""
    path = Path(schema_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de esquema SQL: {path}")
    return path.read_text(encoding="utf-8")


def split_sql_statements(sql_text: str) -> list[str]:
    """Divide un script SQL en sentencias individuales seguras.

    Respeta cadenas entre comillas simples (incluidas comillas escapadas ``''``),
    comentarios de línea ``-- ...`` y comentarios de bloque ``/* ... */``.
    """
    statements: list[str] = []
    buffer: list[str] = []
    in_single_quote = False
    in_line_comment = False
    in_block_comment = False

    i = 0
    length = len(sql_text)
    while i < length:
        ch = sql_text[i]
        nxt = sql_text[i + 1] if i + 1 < length else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                buffer.append(ch)
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        if in_single_quote:
            buffer.append(ch)
            if ch == "'":
                if nxt == "'":
                    buffer.append(nxt)
                    i += 2
                    continue
                in_single_quote = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue

        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue

        if ch == "'":
            in_single_quote = True
            buffer.append(ch)
            i += 1
            continue

        if ch == ";":
            statement = "".join(buffer).strip()
            if statement:
                statements.append(statement)
            buffer.clear()
            i += 1
            continue

        buffer.append(ch)
        i += 1

    if in_single_quote:
        raise ValueError("Script SQL inválido: cadena entre comillas simples sin cerrar.")
    if in_block_comment:
        raise ValueError("Script SQL inválido: comentario de bloque /* ... */ sin cerrar.")

    trailing = "".join(buffer).strip()
    if trailing:
        statements.append(trailing)

    return statements


def _require_expected_columns(df: pd.DataFrame) -> None:
    """Valida que existan todas las columnas normalizadas requeridas."""
    actual = set(df.columns)
    missing = [col for col in EXPECTED_NORMALIZED_COLUMNS if col not in actual]
    if missing:
        raise ValueError(
            f"Faltan columnas requeridas para la carga relacional ({len(missing)}): {missing}."
        )


def _validate_and_coerce_integers(df: pd.DataFrame) -> pd.DataFrame:
    """Valida y convierte a entero estricto las columnas enteras del dataset."""
    out = df.copy()
    for col in _INTEGER_COLUMNS:
        numeric = pd.to_numeric(out[col], errors="coerce")
        if numeric.isna().any():
            raise ValueError(f"La columna '{col}' contiene valores nulos o no numéricos.")
        if not (numeric % 1 == 0).all():
            raise ValueError(f"La columna '{col}' contiene valores decimales no enteros.")
        out[col] = numeric.astype("int64")
    return out


def _validate_and_coerce_macro(df: pd.DataFrame) -> pd.DataFrame:
    """Valida y redondea a su escala exacta los 5 indicadores macroeconómicos."""
    out = df.copy()
    for col in MACRO_VALUE_COLUMNS:
        numeric = pd.to_numeric(out[col], errors="coerce")
        if numeric.isna().any():
            raise ValueError(
                f"La columna macroeconómica '{col}' contiene valores nulos o no numéricos."
            )
        scale = MACRO_DECIMAL_SCALES[col]
        out[col] = numeric.round(scale)
    return out


def _validate_quality_rules(df: pd.DataFrame) -> None:
    """Ejecuta validaciones fail-fast alineadas con los CHECK de sql/schema.sql."""
    if df.empty:
        raise ValueError("El DataFrame de entrada está vacío; no hay registros para cargar.")

    if ((df["age"] < MIN_VALID_AGE) | (df["age"] > MAX_VALID_AGE)).any():
        raise ValueError(
            f"Valores inválidos en 'age': deben estar entre {MIN_VALID_AGE} y {MAX_VALID_AGE}."
        )
    if (df["campaign"] < MIN_CAMPAIGN_CONTACTS).any():
        raise ValueError(
            f"Valores inválidos en 'campaign': deben ser >= {MIN_CAMPAIGN_CONTACTS}."
        )
    if ((df["pdays"] < MIN_PDAYS) | (df["pdays"] > MAX_PDAYS)).any():
        raise ValueError(
            f"Valores inválidos en 'pdays': deben estar entre {MIN_PDAYS} y {MAX_PDAYS}."
        )
    if (df["previous"] < MIN_PREVIOUS_CONTACTS).any():
        raise ValueError(
            f"Valores inválidos en 'previous': deben ser >= {MIN_PREVIOUS_CONTACTS}."
        )
    if (df["duration"] < MIN_DURATION_SECONDS).any():
        raise ValueError(
            f"Valores inválidos en 'duration': deben ser >= {MIN_DURATION_SECONDS}."
        )
    if (df["cons_price_idx"] <= 0).any():
        raise ValueError("Valores inválidos en 'cons_price_idx': deben ser > 0.")
    if ((df["euribor3m"] < MIN_EURIBOR3M) | (df["euribor3m"] > MAX_EURIBOR3M)).any():
        raise ValueError(
            f"Valores inválidos en 'euribor3m': deben estar entre "
            f"{MIN_EURIBOR3M} y {MAX_EURIBOR3M}."
        )
    if (df["nr_employed"] <= 0).any():
        raise ValueError("Valores inválidos en 'nr_employed': deben ser > 0.")

    for col, allowed in _CATEGORICAL_DOMAINS.items():
        series = df[col]
        if series.isna().any():
            raise ValueError(f"La columna '{col}' contiene valores nulos.")
        invalid_values = sorted(set(series.unique()) - allowed)
        if invalid_values:
            raise ValueError(
                f"Valores no permitidos en '{col}': {invalid_values}."
            )


def prepare_relational_tables(df: pd.DataFrame) -> PreparedTables:
    """Transforma el DataFrame (crudo o normalizado) en las 3 tablas relacionales.

    - Reutiliza ``normalize_column_names`` de ``bank_marketing.data.audit``.
    - Renombra ``default`` -> ``credit_default`` en ``clients``.
    - Preserva todas las filas de origen (incluidas las 12 duplicadas exactas)
      mediante identificadores deterministas 1-based ``client_id`` y
      ``campaign_id``.
    - Extrae y deduplica de forma determinista los contextos únicos de
      ``macro_indicators``.
    """
    normalized = normalize_column_names(df)
    _require_expected_columns(normalized)

    working = normalized.reset_index(drop=True).rename(
        columns={"default": "credit_default"}
    )

    for col in _CATEGORICAL_DOMAINS:
        if working[col].isna().any():
            raise ValueError(f"La columna '{col}' contiene valores nulos.")
        working[col] = working[col].astype(str).str.strip().str.lower()

    working = _validate_and_coerce_integers(working)
    working = _validate_and_coerce_macro(working)
    _validate_quality_rules(working)

    n_rows = len(working)
    row_ids = pd.RangeIndex(start=1, stop=n_rows + 1, step=1)

    macro_unique = (
        working.loc[:, list(MACRO_VALUE_COLUMNS)]
        .drop_duplicates()
        .sort_values(by=list(MACRO_VALUE_COLUMNS), kind="mergesort")
        .reset_index(drop=True)
    )
    macro_unique.insert(0, "staging_macro_id", range(1, len(macro_unique) + 1))

    macro_lookup = {
        tuple(row[1:]): int(row[0])
        for row in macro_unique.itertuples(index=False, name=None)
    }
    staging_macro_ids = [
        macro_lookup[tuple(row)]
        for row in working.loc[:, list(MACRO_VALUE_COLUMNS)].itertuples(
            index=False, name=None
        )
    ]

    clients_df = working.loc[:, list(CLIENT_COLUMNS[1:])].copy()
    clients_df.insert(0, "client_id", row_ids)

    campaigns_df = working.loc[:, list(CAMPAIGN_STAGING_COLUMNS[3:])].copy()
    campaigns_df.insert(0, "staging_macro_id", staging_macro_ids)
    campaigns_df.insert(0, "client_id", row_ids)
    campaigns_df.insert(0, "campaign_id", row_ids)

    return PreparedTables(
        macro_indicators=macro_unique.loc[:, list(MACRO_STAGING_COLUMNS)],
        clients=clients_df.loc[:, list(CLIENT_COLUMNS)],
        campaigns=campaigns_df.loc[:, list(CAMPAIGN_STAGING_COLUMNS)],
        source_rows=n_rows,
    )


def _format_cell_value(col: str, value: Any) -> Any:
    """Formatea valores decimales con su escala fija para COPY CSV exacto."""
    scale = MACRO_DECIMAL_SCALES.get(col)
    if scale is not None:
        return f"{float(value):.{scale}f}"
    return value


def iter_csv_batch_streams(
    df: pd.DataFrame,
    columns: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Iterator[tuple[int, io.BytesIO]]:
    """Genera bloques ``io.BytesIO`` UTF-8 en formato CSV para ``COPY FROM STDIN``.

    Cada elemento devuelto es ``(num_rows_in_batch, bytes_io_stream)`` con un
    objeto tipo archivo ``io.BytesIO`` que expone ``.read()``, conforme al
    contrato verificado de ``pg8000==1.31.8``.
    """
    if batch_size < 1:
        raise ValueError("El parámetro 'batch_size' debe ser un entero >= 1.")

    n_rows = len(df)
    if n_rows == 0:
        return

    cols = list(columns)
    has_macro_formatting = any(col in MACRO_DECIMAL_SCALES for col in cols)
    projected = df.loc[:, cols]

    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        chunk_df = projected.iloc[start:end]

        text_buffer = io.StringIO()
        writer = csv.writer(text_buffer, lineterminator="\n")
        if has_macro_formatting:
            for row in chunk_df.itertuples(index=False, name=None):
                writer.writerow(
                    [_format_cell_value(col, val) for col, val in zip(cols, row)]
                )
        else:
            writer.writerows(chunk_df.itertuples(index=False, name=None))

        payload = text_buffer.getvalue().encode("utf-8")
        yield end - start, io.BytesIO(payload)


def apply_schema(
    cursor: Any,
    schema_path: Path | str = SCHEMA_SQL_FILE,
) -> int:
    """Ejecuta una por una las sentencias DDL de ``sql/schema.sql``."""
    statements = split_sql_statements(load_schema_sql(schema_path))
    for statement in statements:
        cursor.execute(statement)
    return len(statements)


def _copy_dataframe_in_batches(
    cursor: Any,
    copy_sql: str,
    df: pd.DataFrame,
    columns: Sequence[str],
    batch_size: int,
) -> int:
    """Ejecuta ``COPY ... FROM STDIN`` por bloques ``io.BytesIO`` y devuelve el nº de bloques."""
    batches_sent = 0
    for _row_count, stream in iter_csv_batch_streams(df, columns, batch_size=batch_size):
        cursor.execute(copy_sql, stream=stream)
        batches_sent += 1
    return batches_sent


def _fetch_table_count(cursor: Any, table_name: str) -> int:
    """Consulta el conteo de filas de una tabla permitida."""
    allowed_tables = {"macro_indicators", "clients", "campaigns"}
    if table_name not in allowed_tables:
        raise ValueError(f"Tabla no permitida para conteo: {table_name}")
    cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
    row = cursor.fetchone()
    if row is None or len(row) < 1:
        raise DatabaseLoadError(
            f"No se pudo obtener el conteo de filas de la tabla '{table_name}'."
        )
    return int(row[0])


def load_tables_to_db(
    conn: Any,
    prepared: PreparedTables,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    apply_ddl: bool = True,
    schema_path: Path | str = SCHEMA_SQL_FILE,
    secrets_to_redact: Iterable[str | None] = (),
) -> dict[str, Any]:
    """Carga las 3 tablas en una única transacción atómica e idempotente.

    Flujo dentro de una sola transacción:
    1. Aplica ``sql/schema.sql`` sentencia por sentencia (opcional, por defecto sí).
    2. Crea tablas temporales ``ON COMMIT DROP``.
    3. Sube los datos en bloques mediante ``COPY ... FROM STDIN`` (``io.BytesIO``).
    4. Consolida mediante ``INSERT ... ON CONFLICT`` garantizando cero duplicados.
    5. Verifica conteos finales y ejecuta ``conn.commit()``.
       Ante cualquier excepción ejecuta ``conn.rollback()``.
    """
    if batch_size < 1:
        raise ValueError("El parámetro 'batch_size' debe ser un entero >= 1.")

    cursor = conn.cursor()
    try:
        ddl_statements = 0
        if apply_ddl:
            ddl_statements = apply_schema(cursor, schema_path=schema_path)

        for statement in _STAGING_SETUP_STATEMENTS:
            cursor.execute(statement)

        macro_batches = _copy_dataframe_in_batches(
            cursor,
            _COPY_TMP_MACRO_SQL,
            prepared.macro_indicators,
            MACRO_STAGING_COLUMNS,
            batch_size=batch_size,
        )
        client_batches = _copy_dataframe_in_batches(
            cursor,
            _COPY_TMP_CLIENTS_SQL,
            prepared.clients,
            CLIENT_COLUMNS,
            batch_size=batch_size,
        )
        campaign_batches = _copy_dataframe_in_batches(
            cursor,
            _COPY_TMP_CAMPAIGNS_SQL,
            prepared.campaigns,
            CAMPAIGN_STAGING_COLUMNS,
            batch_size=batch_size,
        )

        cursor.execute(_MERGE_MACRO_SQL)
        cursor.execute(_MERGE_CLIENTS_SQL)
        cursor.execute(_MERGE_CAMPAIGNS_SQL)

        db_counts = {
            "macro_indicators": _fetch_table_count(cursor, "macro_indicators"),
            "clients": _fetch_table_count(cursor, "clients"),
            "campaigns": _fetch_table_count(cursor, "campaigns"),
        }

        conn.commit()
    except Exception as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        sanitized_detail = _sanitize_error_message(
            str(exc),
            secrets=secrets_to_redact,
        )
        raise DatabaseLoadError(
            f"Falló la carga atómica en PostgreSQL (rollback ejecutado): {sanitized_detail}"
        ) from None
    finally:
        cursor.close()

    return {
        "mode": "load",
        "source_rows": prepared.source_rows,
        "ddl_statements": ddl_statements,
        "batch_size": batch_size,
        "copy_batches": {
            "macro_indicators": macro_batches,
            "clients": client_batches,
            "campaigns": campaign_batches,
        },
        "prepared_rows": {
            "macro_indicators": len(prepared.macro_indicators),
            "clients": len(prepared.clients),
            "campaigns": len(prepared.campaigns),
        },
        "db_counts": db_counts,
    }


def _count_batches(n_rows: int, batch_size: int) -> int:
    """Calcula el número de bloques necesarios para n_rows."""
    if n_rows <= 0:
        return 0
    return (n_rows + batch_size - 1) // batch_size


def run_load_pipeline(
    *,
    data_path: Path | str = RAW_DATA_FILE,
    schema_path: Path | str = SCHEMA_SQL_FILE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dry_run: bool = False,
    database_url: str | None = None,
    env_file: Path | str | None = None,
    load_env: bool = True,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Ejecuta el pipeline completo: lectura -> normalización -> carga o dry-run."""
    if batch_size < 1:
        raise ValueError("El parámetro 'batch_size' debe ser un entero >= 1.")

    raw_df = load_raw_data(filepath=data_path)
    normalized_df = normalize_column_names(raw_df)
    prepared = prepare_relational_tables(normalized_df)

    if dry_run:
        ddl_statements = len(split_sql_statements(load_schema_sql(schema_path)))
        return {
            "mode": "dry_run",
            "source_rows": prepared.source_rows,
            "ddl_statements": ddl_statements,
            "batch_size": batch_size,
            "copy_batches": {
                "macro_indicators": _count_batches(
                    len(prepared.macro_indicators), batch_size
                ),
                "clients": _count_batches(len(prepared.clients), batch_size),
                "campaigns": _count_batches(len(prepared.campaigns), batch_size),
            },
            "prepared_rows": {
                "macro_indicators": len(prepared.macro_indicators),
                "clients": len(prepared.clients),
                "campaigns": len(prepared.campaigns),
            },
        }

    resolved_url = (
        database_url
        if database_url is not None
        else get_database_url(env_file=env_file, load_env=load_env)
    )
    params = parse_database_url(resolved_url)

    with get_connection(
        database_url=resolved_url,
        load_env=False,
        timeout=timeout,
    ) as conn:
        return load_tables_to_db(
            conn,
            prepared,
            batch_size=batch_size,
            apply_ddl=True,
            schema_path=schema_path,
            secrets_to_redact=(resolved_url, params.password),
        )


def format_load_report(summary: dict[str, Any]) -> str:
    """Formatea el resumen de carga o dry-run sin incluir credenciales."""
    mode_label = (
        "SIMULACIÓN LOCAL (dry-run, sin conexión a BD)"
        if summary["mode"] == "dry_run"
        else "CARGA ATÓMICA COMPLETADA EN POSTGRESQL"
    )
    prepared = summary["prepared_rows"]
    batches = summary["copy_batches"]

    lines = [
        f"=== Carga Relacional Bank Marketing: {mode_label} ===",
        f"Filas origen validadas: {summary['source_rows']:,}",
        f"Sentencias DDL (sql/schema.sql): {summary['ddl_statements']}",
        f"Tamaño de bloque COPY: {summary['batch_size']:,} filas",
        "Tablas preparadas y bloques COPY:",
        (
            f"  - macro_indicators: {prepared['macro_indicators']:,} filas "
            f"({batches['macro_indicators']} bloque(s))"
        ),
        (
            f"  - clients (instantánea por registro): {prepared['clients']:,} filas "
            f"({batches['clients']} bloque(s))"
        ),
        (
            f"  - campaigns: {prepared['campaigns']:,} filas "
            f"({batches['campaigns']} bloque(s))"
        ),
    ]

    db_counts = summary.get("db_counts")
    if isinstance(db_counts, dict):
        lines.append("Conteos finales verificados en PostgreSQL:")
        lines.append(f"  - macro_indicators: {db_counts['macro_indicators']:,}")
        lines.append(f"  - clients: {db_counts['clients']:,}")
        lines.append(f"  - campaigns: {db_counts['campaigns']:,}")

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para la carga relacional a PostgreSQL."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepara las 3 tablas relacionales (macro_indicators, clients, campaigns) "
            "desde el CSV crudo y ejecuta una carga atómica e idempotente en PostgreSQL."
        )
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al CSV de entrada (por defecto data/raw/bank-additional-full.csv).",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=SCHEMA_SQL_FILE,
        help="Ruta al archivo DDL SQL (por defecto sql/schema.sql).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Número de filas por bloque COPY (por defecto {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida datos y esquema localmente sin leer .env ni conectar a PostgreSQL.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Tiempo máximo de espera en segundos para la conexión a PostgreSQL.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para `python -m bank_marketing.db.loader`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        summary = run_load_pipeline(
            data_path=args.path,
            schema_path=args.schema,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            timeout=args.timeout,
        )
    except (
        FileNotFoundError,
        ValueError,
        DatabaseConfigError,
        DatabaseConnectionError,
    ) as exc:
        print(f"Error en el cargador de PostgreSQL: {exc}", file=sys.stderr)
        return 1

    print(format_load_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
