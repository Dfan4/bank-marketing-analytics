"""Despliegue atómico y validación offline de vistas semánticas BI en PostgreSQL.

Valida ``sql/bi_views.sql`` de forma estricta (solo sentencias idempotentes
``CREATE OR REPLACE VIEW`` y ``COMMENT ON VIEW``, bloqueando cualquier DDL/DML
destructivo como ``DROP TABLE``, ``DELETE`` o ``TRUNCATE``), aplica las vistas
en PostgreSQL (Neon) dentro de una única transacción atómica y verifica los
conteos esperados de cada vista frente a las tablas base antes de confirmar.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import re
import sys
from typing import Any, Literal

from bank_marketing.config import BI_VIEWS_SQL_FILE
from bank_marketing.db.connection import (
    DatabaseConfigError,
    DatabaseConnectionError,
    _sanitize_error_message,
    get_connection,
    get_database_url,
    parse_database_url,
)
from bank_marketing.db.loader import split_sql_statements

ViewStatementKind = Literal["create_or_replace_view", "comment_on_view"]

EXPECTED_BI_VIEWS: tuple[str, ...] = (
    "vw_dim_clients",
    "vw_dim_macro",
    "vw_fact_campaigns",
    "vw_bi_kpi_reconciliation",
)

EX_ANTE_DIMENSION_VIEWS: frozenset[str] = frozenset(
    {
        "vw_dim_clients",
        "vw_dim_macro",
    }
)

VIEW_EXPECTED_BASE_TABLE: dict[str, str | None] = {
    "vw_dim_clients": "clients",
    "vw_dim_macro": "macro_indicators",
    "vw_fact_campaigns": "campaigns",
    "vw_bi_kpi_reconciliation": None,
}

FORBIDDEN_VIEW_SQL_KEYWORDS: frozenset[str] = frozenset(
    {
        "ALTER",
        "ANALYZE",
        "BEGIN",
        "CALL",
        "CHECKPOINT",
        "CLOSE",
        "CLUSTER",
        "COMMIT",
        "COPY",
        "DEALLOCATE",
        "DECLARE",
        "DELETE",
        "DISCARD",
        "DO",
        "DROP",
        "EXECUTE",
        "FETCH",
        "GRANT",
        "IMPORT",
        "INSERT",
        "INTO",
        "LISTEN",
        "LOAD",
        "LOCK",
        "MERGE",
        "MOVE",
        "NOTIFY",
        "PREPARE",
        "REASSIGN",
        "REFRESH",
        "REINDEX",
        "RESET",
        "REVOKE",
        "ROLLBACK",
        "SAVEPOINT",
        "SECURITY",
        "SET",
        "START",
        "TRUNCATE",
        "UNLISTEN",
        "UPDATE",
        "VACUUM",
    }
)

_CREATE_OR_REPLACE_VIEW_PATTERN = re.compile(
    r"^\s*CREATE\s+OR\s+REPLACE\s+VIEW\s+(?:public\.)?([A-Za-z_][A-Za-z0-9_]*)"
    r"\s+AS\s+(SELECT|WITH)\b",
    re.IGNORECASE,
)
_COMMENT_ON_VIEW_PATTERN = re.compile(
    r"^\s*COMMENT\s+ON\s+VIEW\s+(?:public\.)?([A-Za-z_][A-Za-z0-9_]*)\s+IS\s+''\s*$",
    re.IGNORECASE,
)
_FORBIDDEN_KEYWORD_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(FORBIDDEN_VIEW_SQL_KEYWORDS)) + r")\b",
    re.IGNORECASE,
)
_LOCKING_CLAUSE_PATTERN = re.compile(
    r"\bFOR\s+(?:NO\s+KEY\s+|KEY\s+)?(?:UPDATE|SHARE)\b",
    re.IGNORECASE,
)
_DOLLAR_QUOTE_PATTERN = re.compile(r"\$[A-Za-z0-9_]*\$")
_DURATION_IDENTIFIER_PATTERN = re.compile(r"\bduration\b", re.IGNORECASE)
_DURATION_EX_POST_ALIAS_PATTERN = re.compile(
    r"\bAS\s+duration_seconds_ex_post\b",
    re.IGNORECASE,
)

_RECONCILIATION_QUERY_SQL = (
    "SELECT "
    "total_calls, "
    "total_subscriptions, "
    "conversion_rate_pct, "
    "total_call_center_hours, "
    "non_converted_hours, "
    "non_converted_hours_pct "
    "FROM vw_bi_kpi_reconciliation"
)


class BiViewsValidationError(ValueError):
    """Error de validación sintáctica, de seguridad o de gobierno en ``sql/bi_views.sql``."""


class DatabaseViewsError(DatabaseConnectionError):
    """Error al aplicar o verificar vistas BI en PostgreSQL (mensaje saneado)."""


@dataclass(frozen=True)
class ValidatedViewStatement:
    """Sentencia individual validada del script de vistas BI."""

    kind: ViewStatementKind
    view_name: str
    sql: str


@dataclass(frozen=True)
class ValidatedBiViewsScript:
    """Resultado de la validación offline del script de vistas semánticas BI."""

    statements: tuple[ValidatedViewStatement, ...]
    views: tuple[str, ...]
    create_view_count: int
    comment_count: int
    sql_path: str | None = None


def load_bi_views_sql(sql_path: Path | str = BI_VIEWS_SQL_FILE) -> str:
    """Lee el archivo SQL de vistas semánticas BI en modo solo lectura."""
    path = Path(sql_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de vistas BI SQL: {path}")
    return path.read_text(encoding="utf-8")


def _strip_single_quoted_literals(sql_text: str) -> str:
    """Sustituye el contenido de cadenas entre comillas simples por ``''`` vacías."""
    out: list[str] = []
    in_single_quote = False
    i = 0
    length = len(sql_text)

    while i < length:
        ch = sql_text[i]
        nxt = sql_text[i + 1] if i + 1 < length else ""

        if in_single_quote:
            if ch == "'":
                if nxt == "'":
                    i += 2
                    continue
                in_single_quote = False
                out.append("'")
            i += 1
            continue

        if ch == "'":
            in_single_quote = True
            out.append("'")
            i += 1
            continue

        out.append(ch)
        i += 1

    if in_single_quote:
        raise BiViewsValidationError(
            "Script de vistas BI inválido: cadena entre comillas simples sin cerrar."
        )

    return "".join(out)


def validate_bi_view_statement(statement_sql: str, *, index: int = 1) -> ValidatedViewStatement:
    """Valida una sentencia individual de ``sql/bi_views.sql``."""
    statement = statement_sql.strip()
    if not statement:
        raise BiViewsValidationError(f"La sentencia #{index} está vacía.")

    scrubbed = _strip_single_quoted_literals(statement)

    if _DOLLAR_QUOTE_PATTERN.search(scrubbed):
        raise BiViewsValidationError(
            f"La sentencia #{index} utiliza bloques dollar-quoted ($...$), "
            "no permitidos en vistas semánticas BI."
        )

    forbidden_match = _FORBIDDEN_KEYWORD_PATTERN.search(scrubbed)
    if forbidden_match:
        raise BiViewsValidationError(
            f"La sentencia #{index} contiene la palabra clave prohibida "
            f"'{forbidden_match.group(1).upper()}'. Solo se permiten sentencias "
            "idempotentes CREATE OR REPLACE VIEW y COMMENT ON VIEW."
        )

    locking_match = _LOCKING_CLAUSE_PATTERN.search(scrubbed)
    if locking_match:
        raise BiViewsValidationError(
            f"La sentencia #{index} contiene una cláusula de bloqueo no permitida "
            f"('{locking_match.group(0).upper()}')."
        )

    create_match = _CREATE_OR_REPLACE_VIEW_PATTERN.match(scrubbed)
    if create_match:
        view_name = create_match.group(1).lower()
        remainder = scrubbed[create_match.end() :]
        if re.search(r"\b(?:CREATE|COMMENT)\b", remainder, re.IGNORECASE):
            raise BiViewsValidationError(
                f"La vista '{view_name}' (sentencia #{index}) contiene cláusulas DDL "
                "anidadas no permitidas en su definición."
            )

        if view_name in EX_ANTE_DIMENSION_VIEWS and _DURATION_IDENTIFIER_PATTERN.search(remainder):
            raise BiViewsValidationError(
                f"Violación anti-data-leakage en la vista dimensional '{view_name}': "
                "no debe referenciar la columna ex-post 'duration'."
            )

        if view_name == "vw_fact_campaigns" and not _DURATION_EX_POST_ALIAS_PATTERN.search(
            remainder
        ):
            raise BiViewsValidationError(
                "La vista 'vw_fact_campaigns' debe exponer la duración de llamada "
                "renombrada explícitamente como 'duration_seconds_ex_post'."
            )

        return ValidatedViewStatement(
            kind="create_or_replace_view",
            view_name=view_name,
            sql=statement,
        )

    comment_match = _COMMENT_ON_VIEW_PATTERN.match(scrubbed)
    if comment_match:
        view_name = comment_match.group(1).lower()
        return ValidatedViewStatement(
            kind="comment_on_view",
            view_name=view_name,
            sql=statement,
        )

    raise BiViewsValidationError(
        f"La sentencia #{index} no es una sentencia permitida. Solo se aceptan "
        "'CREATE OR REPLACE VIEW <vista> AS SELECT/WITH ...' y "
        "'COMMENT ON VIEW <vista> IS ...'."
    )


def validate_bi_views_sql(
    sql_text: str,
    *,
    require_expected_views: bool = True,
    sql_path: Path | str | None = None,
) -> ValidatedBiViewsScript:
    """Parsea y valida el script completo de vistas semánticas BI offline."""
    try:
        raw_statements = split_sql_statements(sql_text)
    except ValueError as exc:
        raise BiViewsValidationError(f"Error de sintaxis SQL en vistas BI: {exc}") from None

    if not raw_statements:
        raise BiViewsValidationError("El script de vistas BI no contiene ninguna sentencia SQL.")

    validated: list[ValidatedViewStatement] = []
    defined_views: list[str] = []
    seen_create_views: set[str] = set()
    comment_count = 0

    for idx, raw_stmt in enumerate(raw_statements, start=1):
        stmt = validate_bi_view_statement(raw_stmt, index=idx)

        if require_expected_views and stmt.view_name not in EXPECTED_BI_VIEWS:
            raise BiViewsValidationError(
                f"Vista no registrada '{stmt.view_name}' en la sentencia #{idx}. "
                f"Vistas permitidas: {', '.join(EXPECTED_BI_VIEWS)}."
            )

        if stmt.kind == "create_or_replace_view":
            if stmt.view_name in seen_create_views:
                raise BiViewsValidationError(
                    f"Definición duplicada de 'CREATE OR REPLACE VIEW {stmt.view_name}'."
                )
            seen_create_views.add(stmt.view_name)
            defined_views.append(stmt.view_name)
        else:
            if stmt.view_name not in seen_create_views:
                raise BiViewsValidationError(
                    f"La sentencia 'COMMENT ON VIEW {stmt.view_name}' aparece antes de "
                    "su correspondiente 'CREATE OR REPLACE VIEW'."
                )
            comment_count += 1

        validated.append(stmt)

    if require_expected_views:
        missing_views = [name for name in EXPECTED_BI_VIEWS if name not in seen_create_views]
        if missing_views:
            raise BiViewsValidationError(
                f"Faltan vistas BI obligatorias en el script SQL: {', '.join(missing_views)}."
            )

    return ValidatedBiViewsScript(
        statements=tuple(validated),
        views=tuple(defined_views),
        create_view_count=len(defined_views),
        comment_count=comment_count,
        sql_path=str(Path(sql_path)) if sql_path is not None else None,
    )


def load_and_validate_bi_views(
    sql_path: Path | str = BI_VIEWS_SQL_FILE,
    *,
    require_expected_views: bool = True,
) -> ValidatedBiViewsScript:
    """Carga ``sql/bi_views.sql`` desde disco y lo valida completamente offline."""
    sql_text = load_bi_views_sql(sql_path=sql_path)
    return validate_bi_views_sql(
        sql_text,
        require_expected_views=require_expected_views,
        sql_path=sql_path,
    )


def _fetch_relation_count(cursor: Any, relation_name: str) -> int:
    """Consulta ``COUNT(*)`` de una tabla o vista permitida."""
    allowed_relations = {
        "clients",
        "macro_indicators",
        "campaigns",
        *EXPECTED_BI_VIEWS,
    }
    if relation_name not in allowed_relations:
        raise ValueError(f"Relación no permitida para conteo: {relation_name}")

    cursor.execute(f"SELECT COUNT(*) FROM {relation_name}")
    row = cursor.fetchone()
    if row is None or len(row) < 1:
        raise DatabaseViewsError(
            f"No se pudo obtener el conteo de filas de la relación '{relation_name}'."
        )
    return int(row[0])


def _to_number(value: Any) -> int | float | None:
    """Convierte valores Decimal/numéricos devueltos por PostgreSQL para resumen."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (int, float)):
        return value
    return float(value)


def _fetch_reconciliation_metrics(cursor: Any) -> dict[str, Any]:
    """Lee la fila única de control de ``vw_bi_kpi_reconciliation``."""
    cursor.execute(_RECONCILIATION_QUERY_SQL)
    row = cursor.fetchone()
    if row is None or len(row) < 6:
        raise DatabaseViewsError(
            "No se pudo leer la fila de reconciliación desde 'vw_bi_kpi_reconciliation'."
        )
    return {
        "total_calls": int(row[0]),
        "total_subscriptions": int(row[1]) if row[1] is not None else 0,
        "conversion_rate_pct": _to_number(row[2]),
        "total_call_center_hours": _to_number(row[3]),
        "non_converted_hours": _to_number(row[4]),
        "non_converted_hours_pct": _to_number(row[5]),
    }


def apply_bi_views(
    conn: Any,
    script: ValidatedBiViewsScript,
    *,
    secrets_to_redact: Iterable[str | None] = (),
) -> dict[str, Any]:
    """Aplica las vistas BI en una única transacción atómica y verifica conteos.

    Flujo dentro de la transacción:
    1. Revalida las sentencias antes de ejecutarlas.
    2. Ejecuta cada ``CREATE OR REPLACE VIEW`` y ``COMMENT ON VIEW``.
    3. Compara el conteo de filas de cada vista contra su tabla base (y ``1``
       para ``vw_bi_kpi_reconciliation``); aborta con rollback si hay desajuste.
    4. Lee las métricas de reconciliación y confirma con ``conn.commit()``.
    """
    if not script.statements:
        raise BiViewsValidationError("No hay sentencias de vistas BI para aplicar.")

    for idx, stmt in enumerate(script.statements, start=1):
        validate_bi_view_statement(stmt.sql, index=idx)

    cursor = conn.cursor()
    try:
        for stmt in script.statements:
            cursor.execute(stmt.sql)

        base_counts: dict[str, int] = {
            "clients": _fetch_relation_count(cursor, "clients"),
            "macro_indicators": _fetch_relation_count(cursor, "macro_indicators"),
            "campaigns": _fetch_relation_count(cursor, "campaigns"),
        }

        view_counts: dict[str, int] = {}
        mismatches: list[str] = []
        for view_name in EXPECTED_BI_VIEWS:
            actual_count = _fetch_relation_count(cursor, view_name)
            view_counts[view_name] = actual_count

            base_table = VIEW_EXPECTED_BASE_TABLE[view_name]
            expected_count = base_counts[base_table] if base_table is not None else 1
            if actual_count != expected_count:
                mismatches.append(f"{view_name}={actual_count} (esperado {expected_count})")

        if mismatches:
            raise DatabaseViewsError(
                "Desajuste de conteos tras crear las vistas BI: " + ", ".join(mismatches)
            )

        reconciliation = _fetch_reconciliation_metrics(cursor)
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
        raise DatabaseViewsError(
            f"Falló la aplicación atómica de vistas BI en PostgreSQL "
            f"(rollback ejecutado): {sanitized_detail}"
        ) from None
    finally:
        cursor.close()

    return {
        "mode": "apply",
        "sql_path": script.sql_path,
        "views": list(script.views),
        "statements_applied": len(script.statements),
        "create_view_count": script.create_view_count,
        "comment_count": script.comment_count,
        "base_counts": base_counts,
        "view_counts": view_counts,
        "reconciliation": reconciliation,
    }


def run_views_pipeline(
    *,
    sql_path: Path | str = BI_VIEWS_SQL_FILE,
    dry_run: bool = False,
    database_url: str | None = None,
    env_file: Path | str | None = None,
    load_env: bool = True,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Valida ``sql/bi_views.sql`` offline (--dry-run) o lo despliega en PostgreSQL."""
    script = load_and_validate_bi_views(sql_path=sql_path, require_expected_views=True)

    if dry_run:
        return {
            "mode": "dry_run",
            "sql_path": script.sql_path,
            "views": list(script.views),
            "statements_validated": len(script.statements),
            "create_view_count": script.create_view_count,
            "comment_count": script.comment_count,
            "validation": {
                "idempotent_create_or_replace": True,
                "destructive_statements_blocked": True,
                "expected_views_present": True,
                "ex_post_duration_isolated": True,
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
        return apply_bi_views(
            conn,
            script,
            secrets_to_redact=(resolved_url, params.password),
        )


def format_views_report(summary: dict[str, Any]) -> str:
    """Formatea el resumen de validación (--dry-run) o despliegue real sin credenciales."""
    if summary.get("mode") == "dry_run":
        validation = summary["validation"]
        lines = [
            "=== Capa Semántica BI (PostgreSQL): SIMULACIÓN LOCAL (dry-run) ===",
            f"Script SQL validado: {summary['sql_path']}",
            "Modo: solo validación offline (sin lectura de .env ni conexión a PostgreSQL)",
            (
                "Controles superados: "
                f"idempotencia={'OK' if validation['idempotent_create_or_replace'] else 'FALLO'} | "
                "sin_destructivas="
                f"{'OK' if validation['destructive_statements_blocked'] else 'FALLO'} | "
                f"vistas_completas={'OK' if validation['expected_views_present'] else 'FALLO'} | "
                f"aislamiento_ex_post={'OK' if validation['ex_post_duration_isolated'] else 'FALLO'}"
            ),
            (
                f"Sentencias validadas: {summary['statements_validated']} "
                f"({summary['create_view_count']} CREATE OR REPLACE VIEW, "
                f"{summary['comment_count']} COMMENT ON VIEW)"
            ),
            "Vistas en modelo en estrella detectadas:",
        ]
        for view_name in summary["views"]:
            lines.append(f"  - {view_name}")
        return "\n".join(lines)

    view_counts = summary.get("view_counts", {})
    reconciliation = summary.get("reconciliation", {})
    lines = [
        "=== Capa Semántica BI (PostgreSQL): DESPLIEGUE ATÓMICO COMPLETADO ===",
        f"Script SQL aplicado: {summary['sql_path']}",
        (
            f"Sentencias aplicadas en transacción: {summary['statements_applied']} "
            f"({summary['create_view_count']} CREATE OR REPLACE VIEW, "
            f"{summary['comment_count']} COMMENT ON VIEW)"
        ),
        "Conteos verificados en PostgreSQL:",
    ]
    for view_name in summary["views"]:
        count_val = view_counts.get(view_name, 0)
        lines.append(f"  - {view_name}: {count_val:,} fila(s)")

    if isinstance(reconciliation, dict) and reconciliation:
        conv_pct = reconciliation.get("conversion_rate_pct")
        non_conv_pct = reconciliation.get("non_converted_hours_pct")
        conv_str = f"{conv_pct:.2f}%" if isinstance(conv_pct, (int, float)) else "N/A"
        non_conv_str = f"{non_conv_pct:.2f}%" if isinstance(non_conv_pct, (int, float)) else "N/A"
        lines.append("Reconciliación BI (vw_bi_kpi_reconciliation):")
        lines.append(
            f"  - Llamadas: {reconciliation.get('total_calls', 0):,} | "
            f"Contrataciones: {reconciliation.get('total_subscriptions', 0):,} | "
            f"Conversión: {conv_str} | "
            f"Horas sin contratación (EX-POST): {non_conv_str}"
        )

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para el despliegue y validación de vistas BI."""
    parser = argparse.ArgumentParser(
        description=(
            "Valida offline las vistas semánticas BI (sql/bi_views.sql) y las "
            "aplica de forma atómica e idempotente en PostgreSQL (Neon)."
        )
    )
    parser.add_argument(
        "--sql-file",
        type=Path,
        default=BI_VIEWS_SQL_FILE,
        help="Ruta al script de vistas BI SQL (por defecto sql/bi_views.sql).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Valida sentencias CREATE OR REPLACE VIEW y reglas de gobierno "
            "offline sin leer .env ni conectar a PostgreSQL."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Tiempo máximo de espera en segundos para la conexión a PostgreSQL.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para ``python -m bank_marketing.db.views``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        summary = run_views_pipeline(
            sql_path=args.sql_file,
            dry_run=args.dry_run,
            timeout=args.timeout,
        )
    except (
        FileNotFoundError,
        ValueError,
        DatabaseConfigError,
        DatabaseConnectionError,
    ) as exc:
        print(f"Error en vistas BI de PostgreSQL: {exc}", file=sys.stderr)
        return 1

    print(format_views_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
