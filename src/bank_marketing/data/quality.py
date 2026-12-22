"""Quality gates explícitos y fail-fast para el dataset Bank Marketing.

Centraliza las reglas de validación de archivo, esquema, tipos, rangos numéricos
y dominios categóricos alineados con ``sql/schema.sql`` y ``bank_marketing.db.loader``,
separando explícitamente:

- **Checks bloqueantes** (errores que abortan con :class:`DataQualityError` antes
  de ejecutar analítica posterior o tocar PostgreSQL/Neon).
- **Métricas y avisos informativos** (no bloqueantes, p. ej. duplicados exactos,
  porcentaje de valores encubiertos ``'unknown'`` y centinela ``pdays == 999``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from bank_marketing.config import RAW_CSV_SEPARATOR, RAW_DATA_FILE
from bank_marketing.data.audit import (
    EXPECTED_RAW_COLUMNS,
    PDAYS_NOT_CONTACTED_VALUE,
    UNKNOWN_TOKEN,
    count_real_nulls,
    load_raw_data,
    normalize_column_names,
    run_quality_audit,
)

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

CATEGORICAL_DOMAINS: dict[str, frozenset[str]] = {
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

INTEGER_COLUMNS: tuple[str, ...] = (
    "age",
    "campaign",
    "pdays",
    "previous",
    "duration",
)

CRITICAL_NON_NULL_COLUMNS: tuple[str, ...] = EXPECTED_NORMALIZED_COLUMNS


@dataclass(frozen=True)
class QualityCheckResult:
    """Resultado individual de un check de calidad (bloqueante o informativo)."""

    name: str
    passed: bool
    severity: Literal["blocking", "warning", "info"]
    message: str


@dataclass(frozen=True)
class QualityGateReport:
    """Informe estructurado del resultado de los quality gates."""

    source_path: str | None
    passed: bool
    rows: int
    columns: int
    checks: tuple[QualityCheckResult, ...]
    blocking_errors: tuple[str, ...]
    warnings: tuple[str, ...]
    metrics: dict[str, Any]
    audit: dict[str, Any] | None = None


class DataQualityError(ValueError):
    """Error de dominio lanzado cuando falla un quality gate bloqueante."""

    def __init__(
        self,
        message: str,
        *,
        report: QualityGateReport | None = None,
    ) -> None:
        super().__init__(message)
        self.report = report


def validate_input_file(filepath: Path | str) -> Path:
    """Valida que el archivo de entrada exista, sea regular y no esté vacío."""
    path = Path(filepath)
    if not path.is_file():
        raise DataQualityError(
            f"Quality gate fallido (archivo inexistente): no se encontró '{path}'."
        )
    if path.stat().st_size == 0:
        raise DataQualityError(
            f"Quality gate fallido (archivo vacío): '{path}' tiene 0 bytes."
        )
    return path


def require_expected_columns(df: pd.DataFrame) -> None:
    """Valida que existan todas las columnas normalizadas requeridas."""
    actual = set(df.columns)
    missing = [col for col in EXPECTED_NORMALIZED_COLUMNS if col not in actual]
    if missing:
        raise DataQualityError(
            f"Faltan columnas requeridas para la carga relacional ({len(missing)}): {missing}."
        )


def validate_and_coerce_integers(df: pd.DataFrame) -> pd.DataFrame:
    """Valida y convierte a entero estricto las columnas enteras del dataset."""
    out = df.copy()
    for col in INTEGER_COLUMNS:
        numeric = pd.to_numeric(out[col], errors="coerce")
        if numeric.isna().any() or not np.isfinite(numeric).all():
            raise DataQualityError(
                f"La columna '{col}' contiene valores nulos o no numéricos."
            )
        if not (numeric % 1 == 0).all():
            raise DataQualityError(
                f"La columna '{col}' contiene valores decimales no enteros."
            )
        out[col] = numeric.astype("int64")
    return out


def validate_and_coerce_macro(df: pd.DataFrame) -> pd.DataFrame:
    """Valida y redondea a su escala exacta los 5 indicadores macroeconómicos."""
    out = df.copy()
    for col in MACRO_VALUE_COLUMNS:
        numeric = pd.to_numeric(out[col], errors="coerce")
        if numeric.isna().any() or not np.isfinite(numeric).all():
            raise DataQualityError(
                f"La columna macroeconómica '{col}' contiene valores nulos o no numéricos."
            )
        scale = MACRO_DECIMAL_SCALES[col]
        out[col] = numeric.round(scale)
    return out


def validate_quality_rules(df: pd.DataFrame) -> None:
    """Ejecuta validaciones fail-fast alineadas con los CHECK de ``sql/schema.sql``."""
    if df.empty:
        raise DataQualityError(
            "El DataFrame de entrada está vacío; no hay registros para cargar."
        )

    if ((df["age"] < MIN_VALID_AGE) | (df["age"] > MAX_VALID_AGE)).any():
        raise DataQualityError(
            f"Valores inválidos en 'age': deben estar entre {MIN_VALID_AGE} y {MAX_VALID_AGE}."
        )
    if (df["campaign"] < MIN_CAMPAIGN_CONTACTS).any():
        raise DataQualityError(
            f"Valores inválidos en 'campaign': deben ser >= {MIN_CAMPAIGN_CONTACTS}."
        )
    if ((df["pdays"] < MIN_PDAYS) | (df["pdays"] > MAX_PDAYS)).any():
        raise DataQualityError(
            f"Valores inválidos en 'pdays': deben estar entre {MIN_PDAYS} y {MAX_PDAYS}."
        )
    if (df["previous"] < MIN_PREVIOUS_CONTACTS).any():
        raise DataQualityError(
            f"Valores inválidos en 'previous': deben ser >= {MIN_PREVIOUS_CONTACTS}."
        )
    if (df["duration"] < MIN_DURATION_SECONDS).any():
        raise DataQualityError(
            f"Valores inválidos en 'duration': deben ser >= {MIN_DURATION_SECONDS}."
        )
    if (df["cons_price_idx"] <= 0).any():
        raise DataQualityError(
            "Valores inválidos en 'cons_price_idx': deben ser > 0."
        )
    if ((df["euribor3m"] < MIN_EURIBOR3M) | (df["euribor3m"] > MAX_EURIBOR3M)).any():
        raise DataQualityError(
            f"Valores inválidos en 'euribor3m': deben estar entre "
            f"{MIN_EURIBOR3M} y {MAX_EURIBOR3M}."
        )
    if (df["nr_employed"] <= 0).any():
        raise DataQualityError(
            "Valores inválidos en 'nr_employed': deben ser > 0."
        )

    for col, allowed in CATEGORICAL_DOMAINS.items():
        actual_col = col
        if actual_col not in df.columns and col == "credit_default" and "default" in df.columns:
            actual_col = "default"
        series = df[actual_col]
        if series.isna().any():
            raise DataQualityError(
                f"La columna '{actual_col}' contiene valores nulos."
            )
        invalid_values = sorted(set(series.unique()) - allowed)
        if invalid_values:
            raise DataQualityError(
                f"Valores no permitidos en '{actual_col}': {invalid_values}."
            )


def _normalize_categoricals_for_validation(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza espacios y minúsculas en columnas categóricas sobre una copia."""
    working = df.copy()
    if "default" in working.columns and "credit_default" not in working.columns:
        working = working.rename(columns={"default": "credit_default"})

    for col in CATEGORICAL_DOMAINS:
        if working[col].isna().any():
            raise DataQualityError(f"La columna '{col}' contiene valores nulos.")
        working[col] = working[col].astype(str).str.strip().str.lower()

    return working


def evaluate_quality_gates(
    df: pd.DataFrame,
    *,
    source_path: Path | str | None = None,
    audit: dict[str, Any] | None = None,
) -> QualityGateReport:
    """Evalúa todos los quality gates bloqueantes e informativos sin mutar ``df``."""
    normalized = normalize_column_names(df)
    n_rows = int(normalized.shape[0])
    n_cols = int(normalized.shape[1])

    checks: list[QualityCheckResult] = []
    blocking_errors: list[str] = []
    warnings: list[str] = []

    # 1. Columnas obligatorias exactas
    actual_cols = [str(col) for col in normalized.columns]
    actual_set = set(actual_cols)
    expected_set = set(EXPECTED_NORMALIZED_COLUMNS)
    missing = [col for col in EXPECTED_NORMALIZED_COLUMNS if col not in actual_set]
    unexpected = [col for col in actual_cols if col not in expected_set]

    schema_errors: list[str] = []
    if missing:
        schema_errors.append(f"faltan columnas ({len(missing)}): {missing}")
    if unexpected:
        schema_errors.append(f"columnas inesperadas ({len(unexpected)}): {unexpected}")
    if not missing and not unexpected and len(actual_cols) != len(EXPECTED_NORMALIZED_COLUMNS):
        schema_errors.append(
            f"número de columnas inválido: se esperaban {len(EXPECTED_NORMALIZED_COLUMNS)}, "
            f"se recibieron {len(actual_cols)}"
        )

    if schema_errors:
        msg = f"Esquema de columnas inválido: {'; '.join(schema_errors)}."
        blocking_errors.append(msg)
        checks.append(QualityCheckResult("required_columns", False, "blocking", msg))
        return QualityGateReport(
            source_path=str(source_path) if source_path is not None else None,
            passed=False,
            rows=n_rows,
            columns=n_cols,
            checks=tuple(checks),
            blocking_errors=tuple(blocking_errors),
            warnings=tuple(warnings),
            metrics={"rows": n_rows, "columns": n_cols},
            audit=audit,
        )

    checks.append(
        QualityCheckResult(
            "required_columns",
            True,
            "blocking",
            f"Las {len(EXPECTED_NORMALIZED_COLUMNS)} columnas obligatorias están presentes.",
        )
    )

    computed_audit = audit if audit is not None else run_quality_audit(normalized)

    # 2. Mínimo de filas > 0
    if n_rows <= 0:
        msg = "El dataset no contiene filas (se requiere al menos 1 registro)."
        blocking_errors.append(msg)
        checks.append(QualityCheckResult("min_rows", False, "blocking", msg))
        return QualityGateReport(
            source_path=str(source_path) if source_path is not None else None,
            passed=False,
            rows=n_rows,
            columns=n_cols,
            checks=tuple(checks),
            blocking_errors=tuple(blocking_errors),
            warnings=tuple(warnings),
            metrics={"rows": n_rows, "columns": n_cols},
            audit=computed_audit,
        )

    checks.append(
        QualityCheckResult("min_rows", True, "blocking", f"Filas válidas > 0 ({n_rows:,}).")
    )

    # 3. Ausencia de nulos reales en campos críticos
    real_nulls = count_real_nulls(normalized)
    null_cols = {
        col: cnt
        for col, cnt in real_nulls.items()
        if col in CRITICAL_NON_NULL_COLUMNS and cnt > 0
    }
    if null_cols:
        msg = f"Nulos reales detectados en campos críticos: {null_cols}."
        blocking_errors.append(msg)
        checks.append(QualityCheckResult("no_real_nulls", False, "blocking", msg))
    else:
        checks.append(
            QualityCheckResult(
                "no_real_nulls",
                True,
                "blocking",
                "Sin nulos reales (NaN) en campos críticos.",
            )
        )

    # 4. Tipos numéricos (enteros y macro), rangos y dominios categóricos
    working = normalized.reset_index(drop=True)
    coercion_ok = True

    try:
        working = _normalize_categoricals_for_validation(working)
    except DataQualityError as exc:
        coercion_ok = False
        blocking_errors.append(str(exc))
        checks.append(
            QualityCheckResult("categorical_types", False, "blocking", str(exc))
        )

    if coercion_ok:
        try:
            working = validate_and_coerce_integers(working)
            checks.append(
                QualityCheckResult(
                    "integer_types",
                    True,
                    "blocking",
                    "Columnas enteras válidas y finitas.",
                )
            )
        except DataQualityError as exc:
            coercion_ok = False
            blocking_errors.append(str(exc))
            checks.append(
                QualityCheckResult("integer_types", False, "blocking", str(exc))
            )

    if coercion_ok:
        try:
            working = validate_and_coerce_macro(working)
            checks.append(
                QualityCheckResult(
                    "macro_types",
                    True,
                    "blocking",
                    "Indicadores macroeconómicos numéricos y finitos.",
                )
            )
        except DataQualityError as exc:
            coercion_ok = False
            blocking_errors.append(str(exc))
            checks.append(
                QualityCheckResult("macro_types", False, "blocking", str(exc))
            )

    if coercion_ok:
        try:
            validate_quality_rules(working)
            checks.append(
                QualityCheckResult(
                    "ranges_and_domains",
                    True,
                    "blocking",
                    "Rangos numéricos y dominios categóricos conformes a sql/schema.sql.",
                )
            )
        except DataQualityError as exc:
            blocking_errors.append(str(exc))
            checks.append(
                QualityCheckResult("ranges_and_domains", False, "blocking", str(exc))
            )

    # 5. Métricas y avisos informativos (NO bloqueantes)
    duplicates = computed_audit["exact_duplicates"]
    dup_count = int(duplicates["count"])
    dup_pct = float(duplicates["pct"])
    if dup_count > 0:
        warn_msg = (
            f"Duplicados exactos detectados: {dup_count:,} ({dup_pct:.4f}%); "
            "informativo (se preservan por trazabilidad del dataset)."
        )
        warnings.append(warn_msg)
        checks.append(QualityCheckResult("exact_duplicates", True, "warning", warn_msg))
    else:
        checks.append(
            QualityCheckResult(
                "exact_duplicates", True, "info", "Sin filas duplicadas exactas."
            )
        )

    disguised = computed_audit["disguised_nulls"]
    unknown_by_col: dict[str, int] = disguised["unknown_by_column"]
    unknown_total = int(disguised["unknown_total"])
    unknown_pct_by_col = {
        col: round((cnt / n_rows) * 100.0, 2)
        for col, cnt in unknown_by_col.items()
        if cnt > 0
    }
    if unknown_total > 0:
        summary_cols = ", ".join(
            f"{col}={pct:.2f}%" for col, pct in unknown_pct_by_col.items()
        )
        warn_msg = (
            f"Valores encubiertos '{UNKNOWN_TOKEN}' presentes ({unknown_total:,} celdas): "
            f"{summary_cols} (preservados explícitamente sin imputación)."
        )
        warnings.append(warn_msg)
        checks.append(QualityCheckResult("unknown_values", True, "warning", warn_msg))
    else:
        checks.append(
            QualityCheckResult(
                "unknown_values", True, "info", f"Sin valores '{UNKNOWN_TOKEN}'."
            )
        )

    pdays_999 = disguised["pdays_999"]
    pdays_msg = (
        f"Centinela pdays == {PDAYS_NOT_CONTACTED_VALUE}: "
        f"{int(pdays_999['count']):,} ({float(pdays_999['pct']):.2f}%)."
    )
    checks.append(QualityCheckResult("pdays_sentinel", True, "info", pdays_msg))

    metrics = {
        "rows": n_rows,
        "columns": n_cols,
        "exact_duplicates_count": dup_count,
        "exact_duplicates_pct": dup_pct,
        "real_nulls_total": int(computed_audit["real_nulls"]["total"]),
        "unknown_total": unknown_total,
        "unknown_pct_by_column": unknown_pct_by_col,
        "pdays_999_pct": float(pdays_999["pct"]),
        "conversion_rate_pct": float(
            computed_audit["target_distribution"]["conversion_rate_pct"]
        ),
    }

    return QualityGateReport(
        source_path=str(source_path) if source_path is not None else None,
        passed=len(blocking_errors) == 0,
        rows=n_rows,
        columns=n_cols,
        checks=tuple(checks),
        blocking_errors=tuple(blocking_errors),
        warnings=tuple(warnings),
        metrics=metrics,
        audit=computed_audit,
    )


def run_quality_gates(
    filepath: Path | str = RAW_DATA_FILE,
    *,
    sep: str = RAW_CSV_SEPARATOR,
) -> tuple[pd.DataFrame, QualityGateReport]:
    """Ejecuta ingesta solo lectura, auditoría y quality gates fail-fast sobre un CSV.

    Lanza :class:`DataQualityError` ante cualquier violación bloqueante antes de
    permitir que continúen etapas posteriores (EDA, figuras o carga a BD).
    """
    path = validate_input_file(filepath)

    try:
        raw_df = load_raw_data(filepath=path, sep=sep)
    except (
        FileNotFoundError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as exc:
        raise DataQualityError(
            f"Quality gate fallido al cargar '{path}': {exc}"
        ) from None

    normalized_df = normalize_column_names(raw_df)
    audit = run_quality_audit(normalized_df)
    report = evaluate_quality_gates(normalized_df, source_path=path, audit=audit)

    if not report.passed:
        detail = "; ".join(report.blocking_errors)
        raise DataQualityError(
            f"Quality gates bloqueantes fallidos ({len(report.blocking_errors)}): {detail}",
            report=report,
        )

    return normalized_df, report


def format_quality_gate_report(report: QualityGateReport) -> str:
    """Formatea un resumen legible del resultado de quality gates."""
    status = "APROBADO" if report.passed else "BLOQUEADO"
    lines = [f"=== Quality Gates Bank Marketing: {status} ==="]
    if report.source_path is not None:
        lines.append(f"Fuente: {report.source_path}")
    lines.append(f"Dimensiones: {report.rows:,} filas x {report.columns} columnas")

    if report.blocking_errors:
        lines.append(f"Errores bloqueantes ({len(report.blocking_errors)}):")
        for err in report.blocking_errors:
            lines.append(f"  - [ERROR] {err}")
    else:
        lines.append("Errores bloqueantes: 0")

    if report.warnings:
        lines.append(f"Avisos informativos ({len(report.warnings)}):")
        for warn in report.warnings:
            lines.append(f"  - [AVISO] {warn}")
    else:
        lines.append("Avisos informativos: 0")

    return "\n".join(lines)
