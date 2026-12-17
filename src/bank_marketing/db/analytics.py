"""Capa de consultas SQL de negocio de solo lectura sobre PostgreSQL (Neon).

Carga y valida el catálogo ``sql/business_queries.sql``, garantiza mediante
doble control que ninguna consulta realice escrituras ni invoque
``conn.commit()``, aplica aislamiento estricto anti-*data-leakage* para la
columna ``duration`` (permitida exclusivamente en el Bloque 5 ``EX-POST``) y
presenta un informe ejecutivo limpio en consola.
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

from bank_marketing.config import BUSINESS_QUERIES_SQL_FILE
from bank_marketing.db.connection import (
    DatabaseConfigError,
    DatabaseConnectionError,
    _sanitize_error_message,
    get_connection,
    get_database_url,
    parse_database_url,
)
from bank_marketing.db.loader import split_sql_statements

QueryScope = Literal["EX-ANTE", "EX-POST"]

EXPECTED_BUSINESS_BLOCKS: tuple[int, ...] = (1, 2, 3, 4, 5)
EX_POST_BLOCK_NUMBER = 5
VALID_SCOPES: frozenset[str] = frozenset({"EX-ANTE", "EX-POST"})

EX_POST_LEAKAGE_WARNING = (
    "ADVERTENCIA EX-POST / DATA LEAKAGE: 'duration' solo se conoce al finalizar "
    "la llamada y determina fuertemente 'y'. Este bloque audita exclusivamente "
    "el coste operativo del call center y NUNCA debe usarse en segmentación ni "
    "decisiones comerciales ex-ante."
)

REQUIRED_METADATA_FIELDS: tuple[str, ...] = (
    "id",
    "block",
    "block_title",
    "title",
    "scope",
    "description",
)

ALLOWED_LEADING_KEYWORDS: frozenset[str] = frozenset({"SELECT", "WITH"})

FORBIDDEN_SQL_KEYWORDS: frozenset[str] = frozenset(
    {
        "ALTER",
        "ANALYZE",
        "BEGIN",
        "CALL",
        "CHECKPOINT",
        "CLOSE",
        "CLUSTER",
        "COMMENT",
        "COMMIT",
        "COPY",
        "CREATE",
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

_METADATA_DIRECTIVE_PATTERN = re.compile(r"^\s*--\s*@([a-z_]+)\s*:\s*(.*?)\s*$")
_LEADING_KEYWORD_PATTERN = re.compile(r"^\s*([A-Za-z_]+)\b")
_FORBIDDEN_KEYWORD_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(FORBIDDEN_SQL_KEYWORDS)) + r")\b",
    re.IGNORECASE,
)
_LOCKING_CLAUSE_PATTERN = re.compile(
    r"\bFOR\s+(?:NO\s+KEY\s+|KEY\s+)?(?:UPDATE|SHARE)\b",
    re.IGNORECASE,
)
_DOLLAR_QUOTE_PATTERN = re.compile(r"\$[A-Za-z0-9_]*\$")
_DURATION_IDENTIFIER_PATTERN = re.compile(r"\bduration\b", re.IGNORECASE)


class ReadOnlyQueryValidationError(ValueError):
    """Error de validación de formato, solo lectura o gobierno anti-leakage SQL."""


class DatabaseAnalyticsError(DatabaseConnectionError):
    """Error al ejecutar consultas analíticas en PostgreSQL (mensaje saneado)."""


@dataclass(frozen=True)
class BusinessQuery:
    """Definición validada de una consulta SQL de negocio de solo lectura."""

    query_id: str
    block: int
    block_title: str
    title: str
    scope: QueryScope
    description: str
    sql: str


@dataclass(frozen=True)
class QueryResult:
    """Resultado tabular devuelto por la ejecución de una consulta SQL."""

    query: BusinessQuery
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]


def load_business_queries_sql(
    sql_path: Path | str = BUSINESS_QUERIES_SQL_FILE,
) -> str:
    """Lee el archivo del catálogo de consultas SQL en modo solo lectura."""
    path = Path(sql_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró el catálogo de consultas SQL: {path}"
        )
    return path.read_text(encoding="utf-8")


def _strip_single_quoted_literals(sql_text: str) -> str:
    """Sustituye el contenido de cadenas entre comillas simples por '' vacías.

    Preserva los identificadores entre comillas dobles (como ``"duration"``)
    para que sigan siendo inspeccionados por las reglas de seguridad y
    anti-*data-leakage*, evitando falsos positivos sobre texto literal.
    """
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
        raise ReadOnlyQueryValidationError(
            "Consulta SQL inválida: cadena entre comillas simples sin cerrar."
        )

    return "".join(out)


def validate_read_only_sql(sql_text: str, *, query_id: str = "<inline>") -> str:
    """Valida que el SQL sea una única sentencia estrictamente de solo lectura."""
    try:
        statements = split_sql_statements(sql_text)
    except ValueError as exc:
        raise ReadOnlyQueryValidationError(
            f"Error de sintaxis en la consulta '{query_id}': {exc}"
        ) from None

    if not statements:
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query_id}' no contiene ninguna sentencia SQL."
        )

    if len(statements) > 1:
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query_id}' contiene {len(statements)} sentencias SQL; "
            "solo se permite una única sentencia SELECT/WITH por consulta."
        )

    statement = statements[0].strip()
    scrubbed = _strip_single_quoted_literals(statement)

    if _DOLLAR_QUOTE_PATTERN.search(scrubbed):
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query_id}' utiliza bloques dollar-quoted ($...$), "
            "no permitidos en consultas analíticas de solo lectura."
        )

    leading_match = _LEADING_KEYWORD_PATTERN.match(scrubbed)
    leading_keyword = leading_match.group(1).upper() if leading_match else ""
    if leading_keyword not in ALLOWED_LEADING_KEYWORDS:
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query_id}' debe comenzar por SELECT o WITH "
            f"(se encontró '{leading_keyword or 'desconocido'}')."
        )

    forbidden_match = _FORBIDDEN_KEYWORD_PATTERN.search(scrubbed)
    if forbidden_match:
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query_id}' contiene la palabra clave prohibida "
            f"'{forbidden_match.group(1).upper()}' en modo solo lectura."
        )

    locking_match = _LOCKING_CLAUSE_PATTERN.search(scrubbed)
    if locking_match:
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query_id}' contiene una cláusula de bloqueo no "
            f"permitida ('{locking_match.group(0).upper()}')."
        )

    return statement


def validate_business_query(query: BusinessQuery) -> BusinessQuery:
    """Valida metadatos, solo lectura y aislamiento estricto de ``duration``."""
    if not query.query_id.strip():
        raise ReadOnlyQueryValidationError("El identificador '@id' no puede estar vacío.")
    if query.block not in EXPECTED_BUSINESS_BLOCKS:
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query.query_id}' tiene un bloque inválido ({query.block}); "
            f"debe estar entre 1 y {EXPECTED_BUSINESS_BLOCKS[-1]}."
        )
    if not query.block_title.strip():
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query.query_id}' debe definir '@block_title'."
        )
    if not query.title.strip():
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query.query_id}' debe definir '@title'."
        )
    if query.scope not in VALID_SCOPES:
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query.query_id}' tiene un '@scope' inválido "
            f"('{query.scope}'); debe ser 'EX-ANTE' o 'EX-POST'."
        )

    clean_sql = validate_read_only_sql(query.sql, query_id=query.query_id)
    scrubbed_sql = _strip_single_quoted_literals(clean_sql)
    uses_duration = bool(_DURATION_IDENTIFIER_PATTERN.search(scrubbed_sql))

    if query.block < EX_POST_BLOCK_NUMBER:
        if query.scope != "EX-ANTE":
            raise ReadOnlyQueryValidationError(
                f"La consulta '{query.query_id}' (Bloque {query.block}) debe estar "
                "clasificada como 'EX-ANTE'."
            )
        if uses_duration:
            raise ReadOnlyQueryValidationError(
                f"Violación anti-data-leakage en '{query.query_id}' "
                f"(Bloque {query.block}, EX-ANTE): la columna 'duration' está "
                "estrictamente prohibida en los Bloques 1 a 4."
            )
    else:
        if query.scope != "EX-POST":
            raise ReadOnlyQueryValidationError(
                f"La consulta '{query.query_id}' (Bloque {EX_POST_BLOCK_NUMBER}) "
                "debe estar clasificada explícitamente como 'EX-POST'."
            )
        combined_labels = f"{query.block_title} {query.title}".upper()
        if "EX-POST" not in combined_labels or "DATA LEAKAGE" not in combined_labels:
            raise ReadOnlyQueryValidationError(
                f"La consulta '{query.query_id}' (Bloque {EX_POST_BLOCK_NUMBER}) "
                "debe etiquetarse explícitamente como 'EX-POST' y 'DATA LEAKAGE'."
            )
        if not uses_duration:
            raise ReadOnlyQueryValidationError(
                f"La consulta '{query.query_id}' (Bloque {EX_POST_BLOCK_NUMBER}, "
                "EX-POST) debe auditar explícitamente la columna 'duration'."
            )

    return BusinessQuery(
        query_id=query.query_id.strip(),
        block=query.block,
        block_title=query.block_title.strip(),
        title=query.title.strip(),
        scope=query.scope,
        description=query.description.strip(),
        sql=clean_sql,
    )


def _finalize_parsed_query(
    metadata: dict[str, str],
    sql_lines: Sequence[str],
) -> BusinessQuery:
    """Construye y valida una ``BusinessQuery`` a partir de sus metadatos y cuerpo SQL."""
    missing = [field for field in REQUIRED_METADATA_FIELDS if not metadata.get(field)]
    if missing:
        query_ref = metadata.get("id", "<sin_id>")
        raise ReadOnlyQueryValidationError(
            f"La consulta '{query_ref}' omite metadatos obligatorios: {', '.join(missing)}."
        )

    try:
        block_num = int(metadata["block"])
    except ValueError:
        raise ReadOnlyQueryValidationError(
            f"La consulta '{metadata['id']}' tiene un '@block' no numérico: "
            f"'{metadata['block']}'."
        ) from None

    scope_raw = metadata["scope"].strip().upper()
    if scope_raw not in VALID_SCOPES:
        raise ReadOnlyQueryValidationError(
            f"La consulta '{metadata['id']}' tiene un '@scope' inválido: '{scope_raw}'."
        )

    query = BusinessQuery(
        query_id=metadata["id"].strip(),
        block=block_num,
        block_title=metadata["block_title"].strip(),
        title=metadata["title"].strip(),
        scope=scope_raw,  # type: ignore[arg-type]
        description=metadata["description"].strip(),
        sql="\n".join(sql_lines),
    )
    return validate_business_query(query)


def parse_business_queries(
    sql_text: str,
    *,
    require_all_blocks: bool = True,
) -> list[BusinessQuery]:
    """Parsea y valida el catálogo completo de consultas SQL de negocio."""
    queries: list[BusinessQuery] = []
    current_meta: dict[str, str] | None = None
    current_sql_lines: list[str] = []
    has_sql_body = False

    for raw_line in sql_text.splitlines():
        directive_match = _METADATA_DIRECTIVE_PATTERN.match(raw_line)
        if directive_match:
            key = directive_match.group(1).strip().lower()
            value = directive_match.group(2).strip()

            if key == "id":
                if current_meta is not None:
                    queries.append(_finalize_parsed_query(current_meta, current_sql_lines))
                current_meta = {"id": value}
                current_sql_lines = []
                has_sql_body = False
                continue

            if current_meta is None:
                raise ReadOnlyQueryValidationError(
                    f"Metadato '@{key}' encontrado antes de declarar '@id'."
                )
            if has_sql_body:
                raise ReadOnlyQueryValidationError(
                    f"Metadato '@{key}' encontrado después del cuerpo SQL en "
                    f"la consulta '{current_meta.get('id', '<sin_id>')}'."
                )
            current_meta[key] = value
            continue

        stripped = raw_line.strip()
        if current_meta is None:
            if stripped and not stripped.startswith("--"):
                raise ReadOnlyQueryValidationError(
                    "Se encontró código SQL antes de la primera cabecera '-- @id:'."
                )
            continue

        current_sql_lines.append(raw_line)
        if stripped and not stripped.startswith("--"):
            has_sql_body = True

    if current_meta is not None:
        queries.append(_finalize_parsed_query(current_meta, current_sql_lines))

    return validate_query_catalog(queries, require_all_blocks=require_all_blocks)


def validate_query_catalog(
    queries: Sequence[BusinessQuery],
    *,
    require_all_blocks: bool = True,
) -> list[BusinessQuery]:
    """Valida unicidad de IDs, reglas individuales y cobertura de los 5 bloques."""
    if not queries:
        raise ReadOnlyQueryValidationError(
            "El catálogo SQL no contiene ninguna consulta válida."
        )

    validated: list[BusinessQuery] = []
    seen_ids: set[str] = set()
    blocks_present: set[int] = set()

    for query in queries:
        checked = validate_business_query(query)
        if checked.query_id in seen_ids:
            raise ReadOnlyQueryValidationError(
                f"Identificador de consulta duplicado en el catálogo: '{checked.query_id}'."
            )
        seen_ids.add(checked.query_id)
        blocks_present.add(checked.block)
        validated.append(checked)

    if require_all_blocks:
        missing_blocks = [
            block for block in EXPECTED_BUSINESS_BLOCKS if block not in blocks_present
        ]
        if missing_blocks:
            raise ReadOnlyQueryValidationError(
                f"Faltan bloques de negocio obligatorios en el catálogo SQL: {missing_blocks}."
            )

    return validated


def load_and_validate_catalog(
    sql_path: Path | str = BUSINESS_QUERIES_SQL_FILE,
    *,
    require_all_blocks: bool = True,
) -> list[BusinessQuery]:
    """Carga ``sql/business_queries.sql`` desde disco y valida todas sus consultas."""
    sql_text = load_business_queries_sql(sql_path=sql_path)
    return parse_business_queries(sql_text, require_all_blocks=require_all_blocks)


def execute_business_queries(
    conn: Any,
    queries: Sequence[BusinessQuery],
    *,
    secrets_to_redact: Iterable[str | None] = (),
) -> list[QueryResult]:
    """Ejecuta consultas SQL validadas de solo lectura sin invocar ``conn.commit()``.

    Doble garantía de solo lectura:
    1. Revalida cada consulta antes de enviarla al cursor (SELECT/WITH único,
       cero sentencias de escritura y aislamiento de ``duration``).
    2. Nunca invoca ``conn.commit()`` y realiza ``conn.rollback()`` limpio al
       finalizar o ante cualquier error para no dejar transacciones abiertas.
    """
    validated_queries = validate_query_catalog(queries, require_all_blocks=False)
    results: list[QueryResult] = []
    current_query_id = "<none>"

    cursor = conn.cursor()
    try:
        for query in validated_queries:
            current_query_id = query.query_id
            cursor.execute(query.sql)
            description = cursor.description or ()
            columns = tuple(str(col[0]) for col in description)
            fetched = cursor.fetchall()
            rows = tuple(tuple(row) for row in fetched)
            results.append(
                QueryResult(
                    query=query,
                    columns=columns,
                    rows=rows,
                )
            )
    except Exception as exc:
        sanitized_detail = _sanitize_error_message(
            str(exc),
            secrets=secrets_to_redact,
        )
        raise DatabaseAnalyticsError(
            f"Error al ejecutar la consulta '{current_query_id}' en PostgreSQL: "
            f"{sanitized_detail}"
        ) from None
    finally:
        try:
            cursor.close()
        finally:
            rollback = getattr(conn, "rollback", None)
            if callable(rollback):
                try:
                    rollback()
                except Exception:
                    pass

    return results


def _filter_queries_by_blocks(
    queries: Sequence[BusinessQuery],
    blocks: Sequence[int] | None,
) -> list[BusinessQuery]:
    """Filtra el catálogo validado por los bloques solicitados."""
    if not blocks:
        return list(queries)

    requested = set(blocks)
    invalid = sorted(requested - set(EXPECTED_BUSINESS_BLOCKS))
    if invalid:
        raise ValueError(
            f"Bloques solicitados inválidos: {invalid}. "
            f"Valores permitidos: {list(EXPECTED_BUSINESS_BLOCKS)}."
        )

    return [query for query in queries if query.block in requested]


def run_analytics_pipeline(
    *,
    sql_path: Path | str = BUSINESS_QUERIES_SQL_FILE,
    blocks: Sequence[int] | None = None,
    dry_run: bool = False,
    database_url: str | None = None,
    env_file: Path | str | None = None,
    load_env: bool = True,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Ejecuta la validación local (--dry-run) o las consultas reales contra Neon."""
    catalog = load_and_validate_catalog(sql_path=sql_path, require_all_blocks=True)
    selected_queries = _filter_queries_by_blocks(catalog, blocks)

    if dry_run:
        return {
            "mode": "dry_run",
            "sql_path": str(Path(sql_path)),
            "total_queries": len(selected_queries),
            "queries": selected_queries,
            "validation": {
                "read_only": True,
                "single_statement_per_query": True,
                "duration_isolated_to_ex_post": True,
                "blocks_covered": sorted({q.block for q in catalog}),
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
        results = execute_business_queries(
            conn,
            selected_queries,
            secrets_to_redact=(resolved_url, params.password),
        )

    return {
        "mode": "execute",
        "sql_path": str(Path(sql_path)),
        "total_queries": len(results),
        "results": results,
    }


def _is_numeric_value(value: Any) -> bool:
    """Devuelve True para valores numéricos (excluyendo bool)."""
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def _format_cell(value: Any, column_name: str) -> str:
    """Formatea un valor SQL de forma legible y consistente para consola."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "SÍ" if value else "NO"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, (float, Decimal)):
        col_lower = column_name.lower()
        numeric_val = float(value)
        if col_lower.endswith("_pct"):
            return f"{numeric_val:.2f}%"
        if "euribor" in col_lower:
            return f"{numeric_val:.3f}"
        return f"{numeric_val:,.2f}"
    return str(value)


def _format_result_table(result: QueryResult) -> list[str]:
    """Formatea un ``QueryResult`` como tabla de texto plano alineada."""
    if not result.columns:
        return ["  (Sin columnas devueltas)"]
    if not result.rows:
        return ["  (Sin registros)"]

    formatted_rows = [
        [_format_cell(val, col) for val, col in zip(row, result.columns)]
        for row in result.rows
    ]
    col_numeric = [
        any(_is_numeric_value(row[idx]) for row in result.rows if row[idx] is not None)
        for idx in range(len(result.columns))
    ]
    widths = [
        max(
            len(result.columns[idx]),
            max(len(f_row[idx]) for f_row in formatted_rows),
        )
        for idx in range(len(result.columns))
    ]

    header_cells = [
        f"{col:>{widths[idx]}}" if col_numeric[idx] else f"{col:<{widths[idx]}}"
        for idx, col in enumerate(result.columns)
    ]
    header_line = " | ".join(header_cells)
    separator_line = "-" * len(header_line)

    lines = [header_line, separator_line]
    for f_row in formatted_rows:
        row_cells = [
            f"{val:>{widths[idx]}}" if col_numeric[idx] else f"{val:<{widths[idx]}}"
            for idx, val in enumerate(f_row)
        ]
        lines.append(" | ".join(row_cells))

    return lines


def format_dry_run_report(summary: dict[str, Any]) -> str:
    """Formatea el informe de validación local (--dry-run) sin conexión a BD."""
    queries: Sequence[BusinessQuery] = summary["queries"]
    validation = summary["validation"]

    lines = [
        "=== Analítica SQL de Negocio (Bank Marketing): SIMULACIÓN LOCAL (dry-run) ===",
        f"Catálogo SQL validado: {summary['sql_path']}",
        "Modo: solo validación local (sin lectura de .env ni conexión a PostgreSQL)",
        (
            "Controles de gobierno superados: "
            f"solo_lectura={'OK' if validation['read_only'] else 'FALLO'} | "
            f"sentencia_unica={'OK' if validation['single_statement_per_query'] else 'FALLO'} | "
            f"aislamiento_duration={'OK' if validation['duration_isolated_to_ex_post'] else 'FALLO'} | "
            f"bloques={validation['blocks_covered']}"
        ),
        f"Consultas listadas: {summary['total_queries']}",
    ]

    current_block: int | None = None
    for query in queries:
        if query.block != current_block:
            current_block = query.block
            lines.append("")
            lines.append(f"[BLOQUE {query.block}] {query.block_title}")
            if query.scope == "EX-POST":
                lines.append(f"  ! {EX_POST_LEAKAGE_WARNING}")
        scope_tag = (
            "EX-POST / DATA LEAKAGE" if query.scope == "EX-POST" else "EX-ANTE"
        )
        lines.append(f"  - {query.query_id} [{scope_tag}]: {query.title}")
        lines.append(f"    {query.description}")

    return "\n".join(lines)


def format_analytics_report(summary: dict[str, Any]) -> str:
    """Formatea el informe ejecutivo completo (modo ejecución o dry-run)."""
    if summary.get("mode") == "dry_run":
        return format_dry_run_report(summary)

    results: Sequence[QueryResult] = summary["results"]
    lines = [
        "=== Informe Ejecutivo SQL de Negocio: Bank Marketing Analytics (PostgreSQL) ===",
        f"Catálogo SQL: {summary['sql_path']}",
        f"Consultas ejecutadas (solo lectura, sin commit): {summary['total_queries']}",
    ]

    current_block: int | None = None
    for result in results:
        query = result.query
        if query.block != current_block:
            current_block = query.block
            lines.append("")
            lines.append("=" * 78)
            lines.append(f"[BLOQUE {query.block}] {query.block_title}")
            lines.append("=" * 78)
            if query.scope == "EX-POST":
                lines.append(f"  ! {EX_POST_LEAKAGE_WARNING}")

        scope_tag = (
            "EX-POST / DATA LEAKAGE" if query.scope == "EX-POST" else "EX-ANTE"
        )
        lines.append("")
        lines.append(f"--- {query.query_id} [{scope_tag}] :: {query.title} ---")
        lines.append(f"Detalle: {query.description}")
        lines.extend(_format_result_table(result))

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para la ejecución de consultas SQL de negocio."""
    parser = argparse.ArgumentParser(
        description=(
            "Valida y ejecuta el catálogo de consultas SQL de negocio de solo "
            "lectura sobre PostgreSQL (Neon) e imprime un informe ejecutivo."
        )
    )
    parser.add_argument(
        "--sql-file",
        type=Path,
        default=BUSINESS_QUERIES_SQL_FILE,
        help=(
            "Ruta al catálogo de consultas SQL "
            "(por defecto sql/business_queries.sql)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Valida y lista las consultas localmente sin leer .env ni abrir "
            "conexión a PostgreSQL."
        ),
    )
    parser.add_argument(
        "--block",
        type=int,
        choices=EXPECTED_BUSINESS_BLOCKS,
        action="append",
        dest="blocks",
        help=(
            "Ejecuta o lista únicamente el bloque indicado (1..5). "
            "Puede repetirse varias veces."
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
    """Punto de entrada CLI para ``python -m bank_marketing.db.analytics``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        summary = run_analytics_pipeline(
            sql_path=args.sql_file,
            blocks=args.blocks,
            dry_run=args.dry_run,
            timeout=args.timeout,
        )
    except (
        FileNotFoundError,
        ValueError,
        DatabaseConfigError,
        DatabaseConnectionError,
    ) as exc:
        print(f"Error en analítica SQL de PostgreSQL: {exc}", file=sys.stderr)
        return 1

    print(format_analytics_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
