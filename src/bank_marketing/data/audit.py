"""Ingesta en solo lectura y auditoría de calidad de datos para Bank Marketing."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from bank_marketing.config import RAW_CSV_SEPARATOR, RAW_DATA_FILE

EXPECTED_RAW_COLUMNS: tuple[str, ...] = (
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "y",
)

UNKNOWN_TOKEN = "unknown"
PDAYS_NOT_CONTACTED_VALUE = 999
TARGET_COLUMN = "y"
TARGET_POSITIVE_VALUE = "yes"


def validate_columns(
    columns: Iterable[str],
    expected: Sequence[str] = EXPECTED_RAW_COLUMNS,
) -> None:
    """Valida que las columnas cargadas coincidan exactamente con las esperadas."""
    actual_list = [str(col) for col in columns]
    expected_set = set(expected)
    actual_set = set(actual_list)

    missing = [col for col in expected if col not in actual_set]
    unexpected = [col for col in actual_list if col not in expected_set]

    errors: list[str] = []
    if missing:
        errors.append(f"faltan columnas ({len(missing)}): {missing}")
    if unexpected:
        errors.append(f"columnas inesperadas ({len(unexpected)}): {unexpected}")
    if not missing and not unexpected and len(actual_list) != len(expected):
        errors.append(
            f"número de columnas inválido: se esperaban {len(expected)}, "
            f"se recibieron {len(actual_list)} (posibles columnas duplicadas)"
        )

    if errors:
        detail = "; ".join(errors)
        raise ValueError(f"Esquema de columnas inválido: {detail}.")


def load_raw_data(
    filepath: Path | str = RAW_DATA_FILE,
    sep: str = RAW_CSV_SEPARATOR,
) -> pd.DataFrame:
    """Carga el CSV original en modo solo lectura validando existencia y esquema."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de datos: {path}")

    df = pd.read_csv(path, sep=sep)
    validate_columns(df.columns)
    return df


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una copia del DataFrame sustituyendo '.' por '_' en los encabezados."""
    normalized = df.copy()
    normalized.columns = [str(col).replace(".", "_") for col in normalized.columns]
    return normalized


def count_exact_duplicates(df: pd.DataFrame) -> dict[str, int | float]:
    """Calcula el número y porcentaje de filas duplicadas exactas."""
    n_rows = len(df)
    count = int(df.duplicated().sum())
    pct = round((count / n_rows) * 100, 4) if n_rows > 0 else 0.0
    return {"count": count, "pct": pct}


def count_real_nulls(df: pd.DataFrame) -> dict[str, int]:
    """Cuenta valores nulos reales (NaN) por columna."""
    return {str(col): int(count) for col, count in df.isna().sum().items()}


def count_unknown_values(
    df: pd.DataFrame,
    token: str = UNKNOWN_TOKEN,
) -> dict[str, int]:
    """Cuenta ocurrencias del valor encubierto 'unknown' por columna."""
    normalized_token = token.strip().lower()
    unknown_counts: dict[str, int] = {}

    for col in df.columns:
        series = df[col]
        if (
            pd.api.types.is_string_dtype(series)
            or pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            matches = (
                series.astype("string")
                .str.strip()
                .str.lower()
                .eq(normalized_token)
            )
            unknown_counts[str(col)] = int(matches.sum())
        else:
            unknown_counts[str(col)] = 0

    return unknown_counts


def compute_pdays_sentinel_stats(
    df: pd.DataFrame,
    sentinel: int = PDAYS_NOT_CONTACTED_VALUE,
) -> dict[str, int | float]:
    """Calcula conteo y porcentaje de registros con pdays == 999."""
    if "pdays" not in df.columns:
        raise ValueError("La columna 'pdays' no existe en el DataFrame.")

    n_rows = len(df)
    count = int((df["pdays"] == sentinel).sum())
    pct = round((count / n_rows) * 100, 4) if n_rows > 0 else 0.0
    return {"count": count, "pct": pct}


def compute_target_distribution(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    positive_label: str = TARGET_POSITIVE_VALUE,
) -> dict[str, Any]:
    """Calcula la distribución base de la variable objetivo y su tasa de conversión."""
    if target_col not in df.columns:
        raise ValueError(f"La columna objetivo '{target_col}' no existe en el DataFrame.")

    n_rows = len(df)
    counts = {
        str(label): int(count)
        for label, count in df[target_col].value_counts(dropna=False).items()
    }
    positive_count = int((df[target_col] == positive_label).sum())
    conversion_rate = round(positive_count / n_rows, 6) if n_rows > 0 else 0.0
    conversion_rate_pct = round((positive_count / n_rows) * 100, 4) if n_rows > 0 else 0.0

    return {
        "counts": counts,
        "positive_label": positive_label,
        "positive_count": positive_count,
        "conversion_rate": conversion_rate,
        "conversion_rate_pct": conversion_rate_pct,
    }


def run_quality_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Ejecuta el diagnóstico completo de calidad de datos y devuelve un dict estructurado."""
    real_nulls_by_col = count_real_nulls(df)
    unknown_by_col = count_unknown_values(df)

    return {
        "shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },
        "exact_duplicates": count_exact_duplicates(df),
        "real_nulls": {
            "total": sum(real_nulls_by_col.values()),
            "by_column": real_nulls_by_col,
        },
        "disguised_nulls": {
            "unknown_total": sum(unknown_by_col.values()),
            "unknown_by_column": unknown_by_col,
            "pdays_999": compute_pdays_sentinel_stats(df),
        },
        "target_distribution": compute_target_distribution(df),
    }


def format_audit_report(
    audit: dict[str, Any],
    source_path: Path | str | None = None,
) -> str:
    """Formatea el diccionario de auditoría en un resumen legible para terminal."""
    rows = audit["shape"]["rows"]
    cols = audit["shape"]["columns"]
    duplicates = audit["exact_duplicates"]
    real_nulls = audit["real_nulls"]
    disguised_nulls = audit["disguised_nulls"]
    pdays_999 = disguised_nulls["pdays_999"]
    target = audit["target_distribution"]

    lines = ["=== Auditoría de Calidad de Datos: Bank Marketing ==="]
    if source_path is not None:
        lines.append(f"Fuente: {source_path}")
    lines.append(f"Dimensiones: {rows:,} filas x {cols} columnas")
    lines.append(
        f"Duplicados exactos: {duplicates['count']:,} ({duplicates['pct']:.2f}%)"
    )

    lines.append(f"\nNulos reales (NaN) - Total: {real_nulls['total']:,}")
    non_zero_nulls = {
        col: cnt for col, cnt in real_nulls["by_column"].items() if cnt > 0
    }
    if non_zero_nulls:
        for col, cnt in non_zero_nulls.items():
            pct = (cnt / rows * 100) if rows > 0 else 0.0
            lines.append(f"  - {col}: {cnt:,} ({pct:.2f}%)")
    else:
        lines.append("  - Ninguno")

    lines.append(
        f"\nNulos encubiertos ('{UNKNOWN_TOKEN}') - Total: {disguised_nulls['unknown_total']:,}"
    )
    non_zero_unknowns = {
        col: cnt
        for col, cnt in disguised_nulls["unknown_by_column"].items()
        if cnt > 0
    }
    if non_zero_unknowns:
        for col, cnt in non_zero_unknowns.items():
            pct = (cnt / rows * 100) if rows > 0 else 0.0
            lines.append(f"  - {col}: {cnt:,} ({pct:.2f}%)")
    else:
        lines.append("  - Ninguno")

    lines.append(
        f"pdays == {PDAYS_NOT_CONTACTED_VALUE} (sin contacto previo): "
        f"{pdays_999['count']:,} ({pdays_999['pct']:.2f}%)"
    )

    lines.append("\nDistribución variable objetivo (y):")
    for label, cnt in target["counts"].items():
        pct = (cnt / rows * 100) if rows > 0 else 0.0
        lines.append(f"  - {label}: {cnt:,} ({pct:.2f}%)")
    lines.append(
        f"Tasa de conversión (y == '{target['positive_label']}'): "
        f"{target['conversion_rate_pct']:.2f}%"
    )

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos CLI para la auditoría de datos."""
    parser = argparse.ArgumentParser(
        description=(
            "Carga en solo lectura el dataset Bank Marketing y ejecuta "
            "una auditoría de calidad de datos."
        )
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al archivo CSV de entrada (por defecto data/raw/bank-additional-full.csv).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para `python -m bank_marketing.data.audit`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_df = load_raw_data(filepath=args.path)
    normalized_df = normalize_column_names(raw_df)
    audit = run_quality_audit(normalized_df)
    print(format_audit_report(audit, source_path=args.path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
