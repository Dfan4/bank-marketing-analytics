"""Capa de conexión segura a PostgreSQL (Neon) mediante pg8000 (DB-API 2.0)."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import ssl
import sys
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

from dotenv import load_dotenv
import pg8000.dbapi

from bank_marketing.config import ENV_FILE

DATABASE_URL_ENV_VAR = "DATABASE_URL"
SUPPORTED_SCHEMES: tuple[str, ...] = ("postgresql", "postgres")
DEFAULT_PORT = 5432
DEFAULT_SSLMODE = "require"
DEFAULT_HEALTHCHECK_TIMEOUT = 10.0
SUPPORTED_SSLMODES: tuple[str, ...] = (
    "disable",
    "allow",
    "prefer",
    "require",
    "verify-ca",
    "verify-full",
)

_POSTGRES_URI_PATTERN = re.compile(r"postgres(?:ql)?://\S+", re.IGNORECASE)


class DatabaseConfigError(ValueError):
    """Error de configuración o validación en DATABASE_URL."""


class DatabaseConnectionError(RuntimeError):
    """Error al establecer conexión o consultar PostgreSQL (mensaje saneado)."""


@dataclass(frozen=True)
class DatabaseConnectionParams:
    """Parámetros estructurados de conexión extraídos de DATABASE_URL."""

    host: str
    port: int
    database: str
    user: str
    password: str | None = field(default=None, repr=False)
    sslmode: str = DEFAULT_SSLMODE
    timeout: float | None = None


def _sanitize_error_message(
    message: str,
    secrets: Iterable[str | None] = (),
) -> str:
    """Elimina cualquier rastro de contraseñas o URLs de PostgreSQL de un mensaje."""
    sanitized = _POSTGRES_URI_PATTERN.sub("postgresql://***", message)

    candidates: set[str] = set()
    for secret in secrets:
        if secret:
            candidates.add(secret)
            encoded = quote(secret, safe="")
            if encoded:
                candidates.add(encoded)

    for candidate in sorted(candidates, key=len, reverse=True):
        sanitized = sanitized.replace(candidate, "***")

    return sanitized


def get_database_url(
    env_file: Path | str | None = None,
    *,
    load_env: bool = True,
) -> str:
    """Obtiene DATABASE_URL del entorno, cargando opcionalmente .env desde la raíz."""
    if load_env:
        dotenv_path = Path(env_file) if env_file is not None else ENV_FILE
        load_dotenv(dotenv_path=dotenv_path, override=False)

    raw_url = os.getenv(DATABASE_URL_ENV_VAR)
    if raw_url is None or not raw_url.strip():
        raise DatabaseConfigError(
            f"La variable de entorno {DATABASE_URL_ENV_VAR} no está definida o está vacía."
        )

    return raw_url.strip()


def parse_database_url(database_url: str) -> DatabaseConnectionParams:
    """Valida y extrae los parámetros de conexión desde una URL PostgreSQL."""
    if not isinstance(database_url, str) or not database_url.strip():
        raise DatabaseConfigError(
            f"{DATABASE_URL_ENV_VAR} debe ser una cadena no vacía."
        )

    raw_url = database_url.strip()
    try:
        parsed = urlsplit(raw_url)
    except ValueError:
        raise DatabaseConfigError(
            f"El formato de {DATABASE_URL_ENV_VAR} no es una URL válida."
        ) from None

    if parsed.scheme.lower() not in SUPPORTED_SCHEMES:
        raise DatabaseConfigError(
            f"Esquema inválido en {DATABASE_URL_ENV_VAR}: "
            "se requiere 'postgresql://' o 'postgres://'."
        )

    if not parsed.hostname:
        raise DatabaseConfigError(f"Falta el host en {DATABASE_URL_ENV_VAR}.")

    try:
        port = parsed.port if parsed.port is not None else DEFAULT_PORT
    except ValueError:
        raise DatabaseConfigError(
            f"Puerto inválido en {DATABASE_URL_ENV_VAR}: "
            "debe ser un número entero entre 1 y 65535."
        ) from None

    if not (1 <= port <= 65535):
        raise DatabaseConfigError(
            f"Puerto inválido en {DATABASE_URL_ENV_VAR}: "
            "debe estar comprendido entre 1 y 65535."
        )

    if parsed.username is None:
        raise DatabaseConfigError(f"Falta el usuario en {DATABASE_URL_ENV_VAR}.")
    user = unquote(parsed.username)
    if not user.strip():
        raise DatabaseConfigError(f"El usuario en {DATABASE_URL_ENV_VAR} está vacío.")

    password = unquote(parsed.password) if parsed.password is not None else None

    raw_path = parsed.path.lstrip("/")
    if not raw_path or "/" in raw_path:
        raise DatabaseConfigError(
            f"Falta el nombre de la base de datos en {DATABASE_URL_ENV_VAR} "
            "o la ruta es inválida."
        )
    database = unquote(raw_path).strip()
    if not database:
        raise DatabaseConfigError(
            f"El nombre de la base de datos en {DATABASE_URL_ENV_VAR} está vacío."
        )

    query_params = parse_qs(parsed.query, keep_blank_values=False)

    sslmode_values = query_params.get("sslmode")
    sslmode = sslmode_values[-1].strip().lower() if sslmode_values else DEFAULT_SSLMODE
    if sslmode not in SUPPORTED_SSLMODES:
        raise DatabaseConfigError(
            f"Parámetro 'sslmode' no soportado en {DATABASE_URL_ENV_VAR}."
        )

    timeout: float | None = None
    timeout_values = query_params.get("connect_timeout")
    if timeout_values:
        try:
            timeout = float(timeout_values[-1])
        except ValueError:
            raise DatabaseConfigError(
                f"Parámetro 'connect_timeout' inválido en {DATABASE_URL_ENV_VAR}: "
                "debe ser numérico."
            ) from None
        if timeout <= 0:
            raise DatabaseConfigError(
                f"Parámetro 'connect_timeout' inválido en {DATABASE_URL_ENV_VAR}: "
                "debe ser mayor que 0."
            )

    return DatabaseConnectionParams(
        host=parsed.hostname,
        port=port,
        database=database,
        user=user,
        password=password,
        sslmode=sslmode,
        timeout=timeout,
    )


def build_ssl_context(sslmode: str = DEFAULT_SSLMODE) -> ssl.SSLContext | bool | None:
    """Traduce sslmode de PostgreSQL al argumento ssl_context esperado por pg8000.

    En pg8000 (ver pg8000.core._make_socket):
    - False omite la negociación TLS por completo (sslmode=disable).
    - None negocia TLS de forma oportunista y permite fallback (sslmode=allow/prefer).
    - Un objeto ssl.SSLContext exige TLS con verificación y falla si el servidor lo rechaza.
    """
    normalized = sslmode.strip().lower()
    if normalized not in SUPPORTED_SSLMODES:
        raise DatabaseConfigError(
            f"Modo SSL no soportado: debe ser uno de {', '.join(SUPPORTED_SSLMODES)}."
        )

    if normalized == "disable":
        return False

    if normalized in ("allow", "prefer"):
        return None

    context = ssl.create_default_context()
    if normalized == "verify-ca":
        context.check_hostname = False
    return context


def create_connection(
    database_url: str | None = None,
    *,
    env_file: Path | str | None = None,
    load_env: bool = True,
    timeout: float | None = None,
) -> Any:
    """Crea y devuelve una conexión DB-API 2.0 a PostgreSQL usando pg8000."""
    resolved_url = (
        database_url
        if database_url is not None
        else get_database_url(env_file=env_file, load_env=load_env)
    )
    params = parse_database_url(resolved_url)
    ssl_context = build_ssl_context(params.sslmode)
    effective_timeout = timeout if timeout is not None else params.timeout

    try:
        return pg8000.dbapi.connect(
            user=params.user,
            password=params.password,
            host=params.host,
            port=params.port,
            database=params.database,
            ssl_context=ssl_context,
            timeout=effective_timeout,
        )
    except Exception as exc:
        sanitized_detail = _sanitize_error_message(
            str(exc),
            secrets=(resolved_url, params.password),
        )
        raise DatabaseConnectionError(
            f"No se pudo establecer la conexión con PostgreSQL: {sanitized_detail}"
        ) from None


@contextmanager
def get_connection(
    database_url: str | None = None,
    *,
    env_file: Path | str | None = None,
    load_env: bool = True,
    timeout: float | None = None,
) -> Iterator[Any]:
    """Context manager que abre una conexión DB-API 2.0 y garantiza su cierre limpio."""
    conn = create_connection(
        database_url=database_url,
        env_file=env_file,
        load_env=load_env,
        timeout=timeout,
    )
    try:
        yield conn
    finally:
        conn.close()


def check_connection(
    database_url: str | None = None,
    *,
    env_file: Path | str | None = None,
    load_env: bool = True,
    timeout: float | None = DEFAULT_HEALTHCHECK_TIMEOUT,
) -> dict[str, str]:
    """Ejecuta un diagnóstico mínimo de conectividad y devuelve estado, BD y versión."""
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
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT current_database(), version();")
            row = cursor.fetchone()
        except Exception as exc:
            sanitized_detail = _sanitize_error_message(
                str(exc),
                secrets=(resolved_url, params.password),
            )
            raise DatabaseConnectionError(
                f"Falló la consulta de diagnóstico en PostgreSQL: {sanitized_detail}"
            ) from None
        finally:
            cursor.close()

    if row is None or len(row) < 2:
        raise DatabaseConnectionError(
            "La consulta de diagnóstico en PostgreSQL no devolvió resultados válidos."
        )

    return {
        "status": "ok",
        "database": str(row[0]),
        "version": str(row[1]),
    }


def format_health_report(health: dict[str, str]) -> str:
    """Formatea el resultado del diagnóstico sin incluir credenciales ni la URL."""
    lines = [
        f"Estado: {health['status']}",
        f"Base de datos: {health['database']}",
        f"Versión de PostgreSQL: {health['version']}",
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para el diagnóstico de conexión a PostgreSQL."""
    parser = argparse.ArgumentParser(
        description=(
            "Verifica la conectividad a PostgreSQL (Neon) configurada en DATABASE_URL "
            "e imprime únicamente estado, base de datos y versión."
        )
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HEALTHCHECK_TIMEOUT,
        help="Tiempo máximo de espera en segundos para la conexión (por defecto 10.0).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para `python -m bank_marketing.db.connection`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        health = check_connection(timeout=args.timeout)
    except (DatabaseConfigError, DatabaseConnectionError) as exc:
        print(f"Error de conexión a PostgreSQL: {exc}", file=sys.stderr)
        return 1

    print(format_health_report(health))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
