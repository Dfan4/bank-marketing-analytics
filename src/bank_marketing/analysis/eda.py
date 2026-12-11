"""Análisis Exploratorio de Negocio (EDA) para Bank Marketing.

Reutiliza la ingesta y normalización de ``bank_marketing.data.audit`` y separa
estrictamente las métricas **EX-ANTE** (aptas para decisión comercial, sin
``duration``) del análisis **EX-POST** de coste operativo basado en ``duration``
(sujeto a *data leakage*).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from bank_marketing.config import RAW_DATA_FILE
from bank_marketing.data.audit import (
    TARGET_COLUMN,
    TARGET_POSITIVE_VALUE,
    UNKNOWN_TOKEN,
    compute_target_distribution,
    load_raw_data,
    normalize_column_names,
)

MONTH_CALENDAR_ORDER: tuple[str, ...] = (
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
)
DEFAULT_CATEGORY_ORDER: tuple[str, ...] = ("no", "unknown", "yes")
CAMPAIGN_BINS: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 5.0, float("inf"))
CAMPAIGN_LABELS: tuple[str, ...] = ("1", "2", "3", "4-5", "6+")
EURIBOR_BINS: tuple[float, ...] = (float("-inf"), 1.0, 2.0, 4.0, float("inf"))
EURIBOR_LABELS: tuple[str, ...] = ("< 1%", "1% - 2%", "2% - 4%", ">= 4%")
EX_POST_OUTCOME_ORDER: tuple[str, ...] = ("no", "yes")

EX_POST_LEAKAGE_WARNING = (
    "ADVERTENCIA DE DATA LEAKAGE: 'duration' solo se conoce una vez finalizada "
    "la llamada y determina fuertemente 'y'. Este bloque sirve únicamente para "
    "estimar coste operativo ex-post y NO debe usarse en segmentación ni modelos "
    "de decisión comercial ex-ante."
)


def _require_columns(df: pd.DataFrame, required: Sequence[str]) -> None:
    """Valida que el DataFrame contenga todas las columnas necesarias."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Faltan columnas requeridas en el DataFrame: {', '.join(missing)}."
        )


def _matches_token(series: pd.Series, token: str) -> pd.Series:
    """Devuelve una máscara booleana para ocurrencias de un token textual."""
    normalized_token = token.strip().lower()
    if (
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        return (
            series.astype("string")
            .str.strip()
            .str.lower()
            .eq(normalized_token)
            .fillna(False)
            .astype("bool")
        )
    return pd.Series(False, index=series.index, dtype="bool")


def check_housing_loan_unknown_intersection(
    df: pd.DataFrame,
    token: str = UNKNOWN_TOKEN,
) -> dict[str, Any]:
    """Verifica la intersección exacta entre housing == 'unknown' y loan == 'unknown'."""
    _require_columns(df, ("housing", "loan"))

    housing_unknown = _matches_token(df["housing"], token)
    loan_unknown = _matches_token(df["loan"], token)

    both_unknown = housing_unknown & loan_unknown
    only_housing_unknown = housing_unknown & ~loan_unknown
    only_loan_unknown = ~housing_unknown & loan_unknown

    n_rows = len(df)
    both_count = int(both_unknown.sum())
    only_housing_count = int(only_housing_unknown.sum())
    only_loan_count = int(only_loan_unknown.sum())
    both_pct = round((both_count / n_rows) * 100, 4) if n_rows > 0 else 0.0

    return {
        "housing_unknown_count": int(housing_unknown.sum()),
        "loan_unknown_count": int(loan_unknown.sum()),
        "both_unknown_count": both_count,
        "only_housing_unknown_count": only_housing_count,
        "only_loan_unknown_count": only_loan_count,
        "both_unknown_pct": both_pct,
        "is_exact_match": only_housing_count == 0 and only_loan_count == 0,
    }


def compute_conversion_by_series(
    df: pd.DataFrame,
    group_series: pd.Series,
    *,
    category_order: Sequence[str] | None = None,
    sort_by: Literal["order", "conversion_rate_pct", "calls"] = "conversion_rate_pct",
    include_empty_categories: bool = False,
    target_col: str = TARGET_COLUMN,
    positive_label: str = TARGET_POSITIVE_VALUE,
) -> list[dict[str, Any]]:
    """Calcula volumen de llamadas, conversiones y tasa (%) por segmento."""
    _require_columns(df, (target_col,))
    if len(group_series) != len(df):
        raise ValueError(
            "La serie de agrupación debe tener la misma longitud que el DataFrame."
        )

    if len(df) == 0:
        if include_empty_categories and category_order is not None:
            return [
                {
                    "segment": str(cat),
                    "calls": 0,
                    "conversions": 0,
                    "conversion_rate_pct": 0.0,
                    "calls_share_pct": 0.0,
                }
                for cat in category_order
            ]
        return []

    aligned_group = group_series.reindex(df.index)
    if category_order is not None:
        observed_values = [
            str(val) for val in aligned_group.dropna().unique().tolist()
        ]
        ordered_categories = list(category_order) + [
            val for val in observed_values if val not in category_order
        ]
        segment_series = pd.Categorical(
            aligned_group.astype("string"),
            categories=ordered_categories,
            ordered=True,
        )
    elif isinstance(aligned_group.dtype, pd.CategoricalDtype):
        segment_series = aligned_group
    else:
        segment_series = aligned_group.astype("string")

    is_positive = df[target_col].eq(positive_label).fillna(False).astype("int64")
    working = pd.DataFrame(
        {"segment": segment_series, "is_positive": is_positive.to_numpy()},
        index=df.index,
    )

    grouped = working.groupby(
        "segment",
        observed=not include_empty_categories,
        sort=(sort_by == "order"),
    )["is_positive"].agg(calls="count", conversions="sum")

    total_calls = len(df)
    rows: list[dict[str, Any]] = []
    for segment, stats in grouped.iterrows():
        calls = int(stats["calls"])
        conversions = int(stats["conversions"])
        conversion_rate_pct = (
            round((conversions / calls) * 100, 4) if calls > 0 else 0.0
        )
        calls_share_pct = (
            round((calls / total_calls) * 100, 4) if total_calls > 0 else 0.0
        )
        rows.append(
            {
                "segment": str(segment),
                "calls": calls,
                "conversions": conversions,
                "conversion_rate_pct": conversion_rate_pct,
                "calls_share_pct": calls_share_pct,
            }
        )

    if sort_by == "conversion_rate_pct":
        rows.sort(
            key=lambda item: (
                -item["conversion_rate_pct"],
                -item["calls"],
                item["segment"],
            )
        )
    elif sort_by == "calls":
        rows.sort(
            key=lambda item: (
                -item["calls"],
                -item["conversion_rate_pct"],
                item["segment"],
            )
        )

    return rows


def assign_campaign_buckets(campaign: pd.Series) -> pd.Series:
    """Agrupa el número de contactos en tramos de fatiga comercial (1, 2, 3, 4-5, 6+)."""
    return pd.cut(
        campaign,
        bins=CAMPAIGN_BINS,
        labels=CAMPAIGN_LABELS,
        right=True,
        ordered=True,
    )


def assign_euribor_buckets(euribor3m: pd.Series) -> pd.Series:
    """Agrupa euribor3m en tramos claros de tipos de interés."""
    return pd.cut(
        euribor3m,
        bins=EURIBOR_BINS,
        labels=EURIBOR_LABELS,
        right=False,
        ordered=True,
    )


def analyze_conversion_by_contact(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> list[dict[str, Any]]:
    """Analiza conversión EX-ANTE por canal de contacto."""
    _require_columns(df, ("contact", target_col))
    return compute_conversion_by_series(
        df,
        df["contact"].astype("string").str.strip().str.lower(),
        sort_by="conversion_rate_pct",
        target_col=target_col,
    )


def analyze_conversion_by_month(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> list[dict[str, Any]]:
    """Analiza conversión EX-ANTE por mes en orden cronológico de calendario."""
    _require_columns(df, ("month", target_col))
    normalized_months = df["month"].astype("string").str.strip().str.lower()
    return compute_conversion_by_series(
        df,
        normalized_months,
        category_order=MONTH_CALENDAR_ORDER,
        sort_by="order",
        include_empty_categories=False,
        target_col=target_col,
    )


def analyze_conversion_by_job(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> list[dict[str, Any]]:
    """Analiza conversión EX-ANTE por perfil profesional ordenado por tasa descendente."""
    _require_columns(df, ("job", target_col))
    normalized_jobs = df["job"].astype("string").str.strip().str.lower()
    return compute_conversion_by_series(
        df,
        normalized_jobs,
        sort_by="conversion_rate_pct",
        target_col=target_col,
    )


def analyze_conversion_by_default(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> list[dict[str, Any]]:
    """Analiza conversión EX-ANTE por riesgo crediticio preservando 'unknown'."""
    _require_columns(df, ("default", target_col))
    normalized_default = df["default"].astype("string").str.strip().str.lower()
    return compute_conversion_by_series(
        df,
        normalized_default,
        category_order=DEFAULT_CATEGORY_ORDER,
        sort_by="order",
        include_empty_categories=False,
        target_col=target_col,
    )


def analyze_conversion_by_poutcome(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> list[dict[str, Any]]:
    """Analiza conversión EX-ANTE según resultado de la campaña previa."""
    _require_columns(df, ("poutcome", target_col))
    normalized_poutcome = df["poutcome"].astype("string").str.strip().str.lower()
    return compute_conversion_by_series(
        df,
        normalized_poutcome,
        sort_by="conversion_rate_pct",
        target_col=target_col,
    )


def analyze_conversion_by_campaign_fatigue(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> list[dict[str, Any]]:
    """Analiza conversión EX-ANTE por tramos de fatiga comercial."""
    _require_columns(df, ("campaign", target_col))
    buckets = assign_campaign_buckets(df["campaign"])
    return compute_conversion_by_series(
        df,
        buckets,
        category_order=CAMPAIGN_LABELS,
        sort_by="order",
        include_empty_categories=False,
        target_col=target_col,
    )


def analyze_conversion_by_euribor(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> list[dict[str, Any]]:
    """Analiza conversión EX-ANTE por tramos de Euribor a 3 meses."""
    _require_columns(df, ("euribor3m", target_col))
    buckets = assign_euribor_buckets(df["euribor3m"])
    return compute_conversion_by_series(
        df,
        buckets,
        category_order=EURIBOR_LABELS,
        sort_by="order",
        include_empty_categories=False,
        target_col=target_col,
    )


def analyze_ex_post_duration_cost(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Calcula el coste operativo EX-POST (duration) separado por y (no vs. yes).

    Nota: ``duration`` conlleva *data leakage* y no debe usarse ex-ante.
    """
    _require_columns(df, ("duration", target_col))

    total_seconds = float(df["duration"].sum()) if len(df) > 0 else 0.0
    duration_by_outcome: dict[str, dict[str, int | float]] = {}

    for outcome in EX_POST_OUTCOME_ORDER:
        subset = df.loc[df[target_col] == outcome, "duration"].dropna()
        calls = int(len(subset))
        if calls > 0:
            outcome_seconds = float(subset.sum())
            mean_seconds = round(float(subset.mean()), 2)
            median_seconds = round(float(subset.median()), 2)
            total_hours = round(outcome_seconds / 3600.0, 4)
            hours_share_pct = (
                round((outcome_seconds / total_seconds) * 100, 4)
                if total_seconds > 0
                else 0.0
            )
        else:
            mean_seconds = 0.0
            median_seconds = 0.0
            total_hours = 0.0
            hours_share_pct = 0.0

        duration_by_outcome[outcome] = {
            "calls": calls,
            "mean_seconds": mean_seconds,
            "median_seconds": median_seconds,
            "total_hours": total_hours,
            "hours_share_pct": hours_share_pct,
        }

    return {
        "leakage_warning": EX_POST_LEAKAGE_WARNING,
        "duration_by_outcome": duration_by_outcome,
        "total_duration_hours": round(total_seconds / 3600.0, 4),
    }


def run_business_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Ejecuta el análisis exploratorio de negocio completo y devuelve un dict estructurado."""
    target = compute_target_distribution(df)

    return {
        "summary": {
            "total_calls": int(len(df)),
            "total_conversions": int(target["positive_count"]),
            "conversion_rate_pct": float(target["conversion_rate_pct"]),
        },
        "quality_checks": {
            "housing_loan_unknown_intersection": check_housing_loan_unknown_intersection(
                df
            ),
        },
        "ex_ante": {
            "by_contact": analyze_conversion_by_contact(df),
            "by_month": analyze_conversion_by_month(df),
            "by_job": analyze_conversion_by_job(df),
            "by_default": analyze_conversion_by_default(df),
            "by_poutcome": analyze_conversion_by_poutcome(df),
            "by_campaign_fatigue": analyze_conversion_by_campaign_fatigue(df),
            "by_euribor3m": analyze_conversion_by_euribor(df),
        },
        "ex_post": analyze_ex_post_duration_cost(df),
    }


def _format_segment_table(
    title: str,
    rows: Sequence[dict[str, Any]],
    segment_header: str = "Segmento",
) -> list[str]:
    """Formatea una lista de métricas de segmento como tabla alineada en texto plano."""
    lines = [f"\n--- {title} ---"]
    if not rows:
        lines.append("  (Sin registros)")
        return lines

    segment_width = max(
        len(segment_header),
        max(len(str(row["segment"])) for row in rows),
    )
    header = (
        f"{segment_header:<{segment_width}} | {'Llamadas':>10} | "
        f"{'% Total':>8} | {'Conv. (yes)':>11} | {'Tasa Conv.':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for row in rows:
        lines.append(
            f"{str(row['segment']):<{segment_width}} | "
            f"{row['calls']:>10,} | "
            f"{row['calls_share_pct']:>7.2f}% | "
            f"{row['conversions']:>11,} | "
            f"{row['conversion_rate_pct']:>9.2f}%"
        )

    return lines


def format_eda_report(
    eda: dict[str, Any],
    source_path: Path | str | None = None,
) -> str:
    """Formatea el diccionario de resultados EDA en un reporte legible para terminal."""
    summary = eda["summary"]
    hl_check = eda["quality_checks"]["housing_loan_unknown_intersection"]
    ex_ante = eda["ex_ante"]
    ex_post = eda["ex_post"]

    lines = ["=== Análisis Exploratorio de Negocio (EDA): Bank Marketing ==="]
    if source_path is not None:
        lines.append(f"Fuente: {source_path}")
    lines.append(
        f"Resumen global: {summary['total_calls']:,} llamadas | "
        f"{summary['total_conversions']:,} conversiones (yes) | "
        f"Tasa de conversión: {summary['conversion_rate_pct']:.2f}%"
    )

    lines.append("\n[1] VERIFICACIÓN DE CALIDAD CRUZADA (housing vs. loan == 'unknown')")
    match_label = "SÍ (intersección exacta)" if hl_check["is_exact_match"] else "NO"
    lines.append(
        f"  - housing == 'unknown': {hl_check['housing_unknown_count']:,} | "
        f"loan == 'unknown': {hl_check['loan_unknown_count']:,}"
    )
    lines.append(
        f"  - Ambos 'unknown': {hl_check['both_unknown_count']:,} "
        f"({hl_check['both_unknown_pct']:.2f}% del total)"
    )
    lines.append(
        f"  - Solo housing 'unknown': {hl_check['only_housing_unknown_count']:,} | "
        f"Solo loan 'unknown': {hl_check['only_loan_unknown_count']:,}"
    )
    lines.append(f"  - Coincidencia exacta: {match_label}")

    lines.append(
        "\n[2] BLOQUE EX-ANTE (Apto para decisión comercial — SIN variable duration)"
    )
    lines.extend(
        _format_segment_table(
            "2.1 Canal de contacto (contact)",
            ex_ante["by_contact"],
            segment_header="Canal",
        )
    )
    lines.extend(
        _format_segment_table(
            "2.2 Estacionalidad mensual (month, orden calendario)",
            ex_ante["by_month"],
            segment_header="Mes",
        )
    )
    lines.extend(
        _format_segment_table(
            "2.3 Perfil profesional (job, ordenado por tasa de conversión)",
            ex_ante["by_job"],
            segment_header="Profesión",
        )
    )
    lines.extend(
        _format_segment_table(
            "2.4 Riesgo crediticio (default, categoría 'unknown' preservada)",
            ex_ante["by_default"],
            segment_header="Default",
        )
    )
    lines.extend(
        _format_segment_table(
            "2.5 Resultado de campaña previa (poutcome)",
            ex_ante["by_poutcome"],
            segment_header="Resultado previo",
        )
    )
    lines.extend(
        _format_segment_table(
            "2.6 Fatiga comercial (campaign: 1, 2, 3, 4-5, 6+)",
            ex_ante["by_campaign_fatigue"],
            segment_header="Intentos",
        )
    )
    lines.extend(
        _format_segment_table(
            "2.7 Contexto macroeconómico (euribor3m)",
            ex_ante["by_euribor3m"],
            segment_header="Tramo Euribor 3m",
        )
    )

    lines.append("\n[3] BLOQUE EX-POST — COSTE OPERATIVO [ADVERTENCIA: DATA LEAKAGE]")
    lines.append(f"  ! {ex_post['leakage_warning']}")
    header = (
        f"{'Resultado (y)':<13} | {'Llamadas':>10} | {'Media (s)':>10} | "
        f"{'Mediana (s)':>11} | {'Horas totales':>13} | {'% Horas':>8}"
    )
    lines.append("")
    lines.append(header)
    lines.append("-" * len(header))
    for outcome, stats in ex_post["duration_by_outcome"].items():
        lines.append(
            f"{outcome:<13} | "
            f"{stats['calls']:>10,} | "
            f"{stats['mean_seconds']:>10.2f} | "
            f"{stats['median_seconds']:>11.2f} | "
            f"{stats['total_hours']:>13,.2f} | "
            f"{stats['hours_share_pct']:>7.2f}%"
        )
    lines.append(
        f"Total horas invertidas en llamadas: {ex_post['total_duration_hours']:,.2f} h"
    )

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos CLI para el EDA de negocio."""
    parser = argparse.ArgumentParser(
        description=(
            "Carga en solo lectura el dataset Bank Marketing y ejecuta el "
            "Análisis Exploratorio de Negocio (EX-ANTE y EX-POST)."
        )
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=RAW_DATA_FILE,
        help=(
            "Ruta al archivo CSV de entrada "
            "(por defecto data/raw/bank-additional-full.csv)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para `python -m bank_marketing.analysis.eda`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_df = load_raw_data(filepath=args.path)
    normalized_df = normalize_column_names(raw_df)
    eda = run_business_eda(normalized_df)
    print(format_eda_report(eda, source_path=args.path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
