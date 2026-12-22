"""Configuración de logging estructurado estándar y sanitización de credenciales."""

from __future__ import annotations

from collections.abc import Iterable
import logging
import os
import sys
from typing import Any
from urllib.parse import unquote, urlsplit

from bank_marketing.db.connection import DATABASE_URL_ENV_VAR, _sanitize_error_message

PACKAGE_LOGGER_NAME = "bank_marketing"
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
VALID_LOG_LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

_CLI_HANDLER_ATTR = "_bank_marketing_cli_handler"


def _collect_runtime_secrets(
    extra_secrets: Iterable[str | None] = (),
) -> tuple[str, ...]:
    """Recopila secretos conocidos (DATABASE_URL y contraseña) para redactarlos."""
    secrets: list[str] = []

    def _add(value: str | None) -> None:
        if value and value not in secrets:
            secrets.append(value)

    for item in extra_secrets:
        _add(item)

    env_url = os.getenv(DATABASE_URL_ENV_VAR)
    if env_url:
        stripped = env_url.strip()
        _add(stripped)
        try:
            parsed = urlsplit(stripped)
            if parsed.password:
                _add(parsed.password)
                _add(unquote(parsed.password))
        except ValueError:
            pass

    return tuple(secrets)


def sanitize_exception_message(
    exc: BaseException | str,
    *,
    secrets: Iterable[str | None] = (),
) -> str:
    """Sanea cualquier mensaje o excepción eliminando URIs PostgreSQL y credenciales."""
    return _sanitize_error_message(
        str(exc),
        secrets=_collect_runtime_secrets(secrets),
    )


class CredentialSanitizingFilter(logging.Filter):
    """Filtro de ``logging`` que redacta URIs PostgreSQL y credenciales en cada registro."""

    def __init__(self, extra_secrets: Iterable[str | None] = ()) -> None:
        super().__init__()
        self._extra_secrets: tuple[str, ...] = tuple(
            secret for secret in extra_secrets if secret
        )

    def filter(self, record: logging.LogRecord) -> bool:
        secrets = _collect_runtime_secrets(self._extra_secrets)
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)

        record.msg = _sanitize_error_message(rendered, secrets=secrets)
        record.args = ()

        if record.exc_text:
            record.exc_text = _sanitize_error_message(
                record.exc_text,
                secrets=secrets,
            )
        return True


def _ensure_sanitizing_filter(target: logging.Logger | logging.Handler) -> None:
    """Adjunta ``CredentialSanitizingFilter`` evitando duplicados."""
    if not any(isinstance(flt, CredentialSanitizingFilter) for flt in target.filters):
        target.addFilter(CredentialSanitizingFilter())


def get_logger(name: str = PACKAGE_LOGGER_NAME) -> logging.Logger:
    """Devuelve un logger con filtro de sanitización de credenciales adjunto."""
    logger = logging.getLogger(name)
    _ensure_sanitizing_filter(logger)
    return logger


def configure_logging(
    level: str = "INFO",
    *,
    stream: Any | None = None,
    logger_name: str = PACKAGE_LOGGER_NAME,
) -> logging.Logger:
    """Configura el logging estructurado estándar para ``bank_marketing``.

    - Adjunta :class:`CredentialSanitizingFilter` tanto al logger ``bank_marketing``
      (y sus subloggers ya instanciados) como al ``StreamHandler`` para evitar
      fugas incluso en ``caplog`` u otros handlers externos.
    - Reutiliza el handler propio del CLI si se invoca varias veces (sin duplicar
      líneas de salida).
    """
    normalized_level = level.strip().upper()
    if normalized_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"Nivel de logging inválido: '{level}'. "
            f"Valores permitidos: {', '.join(VALID_LOG_LEVELS)}."
        )

    numeric_level = getattr(logging, normalized_level)
    logger = logging.getLogger(logger_name)
    logger.setLevel(numeric_level)
    _ensure_sanitizing_filter(logger)

    # Protege también subloggers ya registrados (en Python los filtros de un logger
    # padre no se ejecutan al propagar desde un sublogger).
    prefix = f"{logger_name}."
    for existing_name, existing_obj in list(logging.root.manager.loggerDict.items()):
        if isinstance(existing_obj, logging.Logger) and existing_name.startswith(prefix):
            _ensure_sanitizing_filter(existing_obj)

    target_stream = stream if stream is not None else sys.stderr
    cli_handler: logging.StreamHandler[Any] | None = None
    for handler in logger.handlers:
        if getattr(handler, _CLI_HANDLER_ATTR, False) and isinstance(
            handler, logging.StreamHandler
        ):
            cli_handler = handler
            break

    if cli_handler is None:
        cli_handler = logging.StreamHandler(target_stream)
        setattr(cli_handler, _CLI_HANDLER_ATTR, True)
        cli_handler.setFormatter(
            logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
        )
        _ensure_sanitizing_filter(cli_handler)
        logger.addHandler(cli_handler)
    else:
        if getattr(cli_handler.stream, "closed", False):
            cli_handler.stream = target_stream
        else:
            try:
                cli_handler.setStream(target_stream)
            except ValueError:
                cli_handler.stream = target_stream
        _ensure_sanitizing_filter(cli_handler)

    cli_handler.setLevel(numeric_level)
    return logger
