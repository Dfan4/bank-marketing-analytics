"""Estadística inferencial EX-ANTE para Bank Marketing.

Valida estadísticamente las hipótesis de negocio del EDA mediante pruebas
paramétricas y no paramétricas estrictamente **EX-ANTE** (prohibiendo la
variable ``duration`` por *data leakage* y tratando el centinela ``pdays = 999``
como indicador binario de contacto previo, alineado con ADR 0003):

- **Intervalos de confianza de Wilson (95 %)** para tasas de conversión global
  y por segmentos clave EX-ANTE.
- **Contrastes de dos proporciones (prueba Z + diferencia en pp + lift)** para
  las brechas ejecutivas principales, ajustados por multiplicidad
  (Holm-Bonferroni).
- **Pruebas Chi-cuadrado de independencia (:math:`\\chi^2`) y V de Cramér**
  para variables categóricas y tramos EX-ANTE frente a ``y``.
- **Pruebas no paramétricas Mann-Whitney U y correlación rank-biserial** para
  variables numéricas EX-ANTE comparando contrataciones (``yes``) vs. no
  contrataciones (``no``).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from bank_marketing.analysis.eda import (
    assign_campaign_buckets,
    assign_euribor_buckets,
)
from bank_marketing.config import RAW_DATA_FILE
from bank_marketing.data.audit import (
    PDAYS_NOT_CONTACTED_VALUE,
    TARGET_COLUMN,
    TARGET_POSITIVE_VALUE,
    UNKNOWN_TOKEN,
    load_raw_data,
    normalize_column_names,
)

DEFAULT_ALPHA = 0.05
DEFAULT_CONFIDENCE = 0.95

FORBIDDEN_EX_POST_COLUMNS: frozenset[str] = frozenset({"duration"})

NUMERIC_EX_ANTE_COLUMNS: tuple[str, ...] = (
    "age",
    "campaign",
    "previous",
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
)

CATEGORICAL_FEATURE_LABELS: dict[str, str] = {
    "contact": "Canal de contacto",
    "poutcome": "Resultado de campaña previa",
    "euribor3m_bucket": "Tramo de Euríbor 3M",
    "campaign_bucket": "Tramo de fatiga comercial (intentos)",
    "month": "Mes de contacto (confounding macro)",
    "default": "Historial de impago crediticio",
    "job": "Perfil profesional",
    "education": "Nivel educativo",
    "marital": "Estado civil",
    "housing": "Préstamo hipotecario",
    "loan": "Préstamo personal",
    "day_of_week": "Día de la semana",
    "was_previously_contacted": "Contacto previo (pdays != 999)",
}

NUMERIC_FEATURE_LABELS: dict[str, str] = {
    "age": "Edad del cliente",
    "campaign": "Intentos en campaña actual",
    "previous": "Contactos en campañas previas",
    "emp_var_rate": "Tasa de variación del empleo",
    "cons_price_idx": "Índice de precios al consumo",
    "cons_conf_idx": "Índice de confianza del consumidor",
    "euribor3m": "Euríbor a 3 meses",
    "nr_employed": "Número de empleados (macro)",
}


def _assert_no_leakage_columns(columns: Iterable[str]) -> None:
    """Bloquea cualquier intento de incluir columnas EX-POST como ``duration``."""
    normalized = {str(col).strip().lower() for col in columns}
    forbidden = sorted(normalized & FORBIDDEN_EX_POST_COLUMNS)
    if forbidden:
        raise ValueError(
            "Violación de aislamiento anti-data-leakage (ADR 0003): "
            f"columnas EX-POST prohibidas en estadística EX-ANTE: {', '.join(forbidden)}."
        )


def _resolve_default_column(df: pd.DataFrame) -> str:
    """Devuelve el nombre de columna de impago presente ('default' o 'credit_default')."""
    if "default" in df.columns:
        return "default"
    if "credit_default" in df.columns:
        return "credit_default"
    raise ValueError("Falta la columna de riesgo crediticio ('default' o 'credit_default').")


def _require_columns(df: pd.DataFrame, required: Sequence[str]) -> None:
    """Valida que el DataFrame contenga todas las columnas solicitadas."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el DataFrame: {', '.join(missing)}.")


def _normalize_text_series(series: pd.Series) -> pd.Series:
    """Normaliza cadenas eliminando espacios y pasando a minúsculas."""
    return series.astype("string").str.strip().str.lower()


def _classify_cramers_v(value: float) -> str:
    """Clasifica la magnitud práctica de la V de Cramér en español de negocio."""
    if value < 0.05:
        return "despreciable"
    if value < 0.15:
        return "débil"
    if value < 0.25:
        return "moderada"
    return "fuerte"


def _classify_rank_biserial(value: float) -> str:
    """Clasifica la magnitud práctica de |r| rank-biserial en español de negocio."""
    abs_val = abs(value)
    if abs_val < 0.10:
        return "despreciable"
    if abs_val < 0.30:
        return "pequeño"
    if abs_val < 0.50:
        return "mediano"
    return "grande"


def _format_p_value(p_value: float) -> str:
    """Formatea p-valores evitando confusiones visuales cuando son extremadamente pequeños."""
    if p_value < 1e-4:
        return "< 0.0001"
    return f"{p_value:.4f}"


def compute_wilson_ci(
    successes: int,
    total: int,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, float]:
    """Calcula la proporción y su intervalo de confianza de Wilson en porcentaje."""
    if total < 0:
        raise ValueError("El tamaño muestral 'total' no puede ser negativo.")
    if successes < 0 or successes > total:
        raise ValueError("'successes' debe cumplir 0 <= successes <= total.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("'confidence' debe estar estrictamente entre 0 y 1.")

    if total == 0:
        return {
            "rate_pct": 0.0,
            "ci_low_pct": 0.0,
            "ci_high_pct": 0.0,
        }

    p_hat = successes / total
    z = float(scipy_stats.norm.ppf(0.5 + confidence / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat) / total) + (z2 / (4.0 * total * total)))) / (
        denom
    )

    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return {
        "rate_pct": round(p_hat * 100.0, 4),
        "ci_low_pct": round(low * 100.0, 4),
        "ci_high_pct": round(high * 100.0, 4),
    }


def apply_holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Aplica la corrección secuencial de Holm-Bonferroni respetando el orden original."""
    n = len(p_values)
    if n == 0:
        return []

    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * n
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = n - rank
        candidate = min(1.0, max(0.0, p_val * factor))
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = running_max

    return adjusted


def compare_two_proportions(
    successes_a: int,
    total_a: int,
    successes_b: int,
    total_b: int,
    *,
    contrast_name: str,
    label_a: str,
    label_b: str,
    confidence: float = DEFAULT_CONFIDENCE,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Ejecuta una prueba Z bilateral de dos proporciones con IC de diferencia y lift."""
    ci_a = compute_wilson_ci(successes_a, total_a, confidence=confidence)
    ci_b = compute_wilson_ci(successes_b, total_b, confidence=confidence)

    if total_a == 0 or total_b == 0:
        return {
            "contrast": contrast_name,
            "group_a": label_a,
            "group_b": label_b,
            "calls_a": int(total_a),
            "conversions_a": int(successes_a),
            "rate_a_pct": ci_a["rate_pct"],
            "ci_a_low_pct": ci_a["ci_low_pct"],
            "ci_a_high_pct": ci_a["ci_high_pct"],
            "calls_b": int(total_b),
            "conversions_b": int(successes_b),
            "rate_b_pct": ci_b["rate_pct"],
            "ci_b_low_pct": ci_b["ci_low_pct"],
            "ci_b_high_pct": ci_b["ci_high_pct"],
            "diff_pp": 0.0,
            "diff_ci_low_pp": 0.0,
            "diff_ci_high_pp": 0.0,
            "relative_lift": None,
            "z_statistic": 0.0,
            "p_value": 1.0,
            "p_value_adjusted": 1.0,
            "is_significant": False,
        }

    p_a = successes_a / total_a
    p_b = successes_b / total_b
    diff = p_a - p_b

    z_crit = float(scipy_stats.norm.ppf(0.5 + confidence / 2.0))
    se_unpooled = math.sqrt((p_a * (1.0 - p_a) / total_a) + (p_b * (1.0 - p_b) / total_b))
    diff_ci_low = (diff - z_crit * se_unpooled) * 100.0
    diff_ci_high = (diff + z_crit * se_unpooled) * 100.0

    p_pool = (successes_a + successes_b) / (total_a + total_b)
    se_pooled = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / total_a + 1.0 / total_b))
    if se_pooled > 0.0:
        z_stat = diff / se_pooled
        p_value = float(2.0 * scipy_stats.norm.sf(abs(z_stat)))
    else:
        z_stat = 0.0
        p_value = 1.0

    relative_lift = round(p_a / p_b, 4) if p_b > 0.0 else None

    return {
        "contrast": contrast_name,
        "group_a": label_a,
        "group_b": label_b,
        "calls_a": int(total_a),
        "conversions_a": int(successes_a),
        "rate_a_pct": ci_a["rate_pct"],
        "ci_a_low_pct": ci_a["ci_low_pct"],
        "ci_a_high_pct": ci_a["ci_high_pct"],
        "calls_b": int(total_b),
        "conversions_b": int(successes_b),
        "rate_b_pct": ci_b["rate_pct"],
        "ci_b_low_pct": ci_b["ci_low_pct"],
        "ci_b_high_pct": ci_b["ci_high_pct"],
        "diff_pp": round(diff * 100.0, 4),
        "diff_ci_low_pp": round(diff_ci_low, 4),
        "diff_ci_high_pp": round(diff_ci_high, 4),
        "relative_lift": relative_lift,
        "z_statistic": round(z_stat, 4),
        "p_value": p_value,
        "p_value_adjusted": p_value,
        "is_significant": bool(p_value < alpha),
    }


def run_chi_square_test(
    df: pd.DataFrame,
    group_series: pd.Series,
    *,
    feature_name: str,
    feature_label: str | None = None,
    target_col: str = TARGET_COLUMN,
    positive_label: str = TARGET_POSITIVE_VALUE,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Ejecuta Chi-cuadrado de independencia y V de Cramér frente a la variable objetivo."""
    _assert_no_leakage_columns((feature_name,))
    _require_columns(df, (target_col,))
    if len(group_series) != len(df):
        raise ValueError("La serie categórica debe tener la misma longitud que el DataFrame.")

    label = feature_label or CATEGORICAL_FEATURE_LABELS.get(feature_name, feature_name)
    valid_mask = group_series.notna() & df[target_col].notna()
    n_valid = int(valid_mask.sum())

    if n_valid == 0:
        return {
            "feature": feature_name,
            "label": label,
            "n": 0,
            "categories": 0,
            "chi2_statistic": 0.0,
            "dof": 0,
            "p_value": 1.0,
            "p_value_adjusted": 1.0,
            "cramers_v": 0.0,
            "effect_size": "despreciable",
            "min_expected_freq": 0.0,
            "low_expected_warning": False,
            "is_significant": False,
        }

    aligned_group = group_series.loc[valid_mask].astype("string")
    target_binary = df.loc[valid_mask, target_col].eq(positive_label).astype("int64")
    contingency = pd.crosstab(aligned_group, target_binary)

    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return {
            "feature": feature_name,
            "label": label,
            "n": n_valid,
            "categories": int(contingency.shape[0]),
            "chi2_statistic": 0.0,
            "dof": 0,
            "p_value": 1.0,
            "p_value_adjusted": 1.0,
            "cramers_v": 0.0,
            "effect_size": "despreciable",
            "min_expected_freq": float(contingency.to_numpy().min()),
            "low_expected_warning": False,
            "is_significant": False,
        }

    chi2_stat, p_value, dof, expected = scipy_stats.chi2_contingency(
        contingency,
        correction=False,
    )
    min_dim = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = math.sqrt(float(chi2_stat) / (n_valid * min_dim)) if min_dim > 0 else 0.0
    min_expected = float(np.min(expected))

    return {
        "feature": feature_name,
        "label": label,
        "n": n_valid,
        "categories": int(contingency.shape[0]),
        "chi2_statistic": round(float(chi2_stat), 4),
        "dof": int(dof),
        "p_value": float(p_value),
        "p_value_adjusted": float(p_value),
        "cramers_v": round(cramers_v, 4),
        "effect_size": _classify_cramers_v(cramers_v),
        "min_expected_freq": round(min_expected, 4),
        "low_expected_warning": bool(min_expected < 5.0),
        "is_significant": bool(p_value < alpha),
    }


def run_mann_whitney_test(
    df: pd.DataFrame,
    column: str,
    *,
    feature_label: str | None = None,
    target_col: str = TARGET_COLUMN,
    positive_label: str = TARGET_POSITIVE_VALUE,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Ejecuta Mann-Whitney U bilateral y tamaño del efecto rank-biserial (yes vs. no)."""
    _assert_no_leakage_columns((column,))
    _require_columns(df, (column, target_col))

    label = feature_label or NUMERIC_FEATURE_LABELS.get(column, column)
    numeric_series = pd.to_numeric(df[column], errors="coerce")
    is_positive = df[target_col].eq(positive_label)

    pos_vals = numeric_series.loc[is_positive].dropna().to_numpy(dtype=float)
    neg_vals = numeric_series.loc[~is_positive].dropna().to_numpy(dtype=float)

    n_yes = int(len(pos_vals))
    n_no = int(len(neg_vals))

    if n_yes == 0 or n_no == 0:
        return {
            "feature": column,
            "label": label,
            "n_yes": n_yes,
            "n_no": n_no,
            "median_yes": round(float(np.median(pos_vals)), 4) if n_yes > 0 else 0.0,
            "median_no": round(float(np.median(neg_vals)), 4) if n_no > 0 else 0.0,
            "iqr_yes": round(float(np.percentile(pos_vals, 75) - np.percentile(pos_vals, 25)), 4)
            if n_yes > 0
            else 0.0,
            "iqr_no": round(float(np.percentile(neg_vals, 75) - np.percentile(neg_vals, 25)), 4)
            if n_no > 0
            else 0.0,
            "mean_yes": round(float(np.mean(pos_vals)), 4) if n_yes > 0 else 0.0,
            "mean_no": round(float(np.mean(neg_vals)), 4) if n_no > 0 else 0.0,
            "u_statistic": 0.0,
            "p_value": 1.0,
            "p_value_adjusted": 1.0,
            "rank_biserial_r": 0.0,
            "abs_rank_biserial_r": 0.0,
            "effect_size": "despreciable",
            "is_significant": False,
        }

    test_res = scipy_stats.mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
    u_stat = float(test_res.statistic)
    p_value = float(test_res.pvalue)
    rank_biserial = (2.0 * u_stat) / (n_yes * n_no) - 1.0

    return {
        "feature": column,
        "label": label,
        "n_yes": n_yes,
        "n_no": n_no,
        "median_yes": round(float(np.median(pos_vals)), 4),
        "median_no": round(float(np.median(neg_vals)), 4),
        "iqr_yes": round(float(np.percentile(pos_vals, 75) - np.percentile(pos_vals, 25)), 4),
        "iqr_no": round(float(np.percentile(neg_vals, 75) - np.percentile(neg_vals, 25)), 4),
        "mean_yes": round(float(np.mean(pos_vals)), 4),
        "mean_no": round(float(np.mean(neg_vals)), 4),
        "u_statistic": round(u_stat, 2),
        "p_value": p_value,
        "p_value_adjusted": p_value,
        "rank_biserial_r": round(rank_biserial, 4),
        "abs_rank_biserial_r": round(abs(rank_biserial), 4),
        "effect_size": _classify_rank_biserial(rank_biserial),
        "is_significant": bool(p_value < alpha),
    }


def _compute_segment_wilson_table(
    df: pd.DataFrame,
    group_series: pd.Series,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    target_col: str = TARGET_COLUMN,
    positive_label: str = TARGET_POSITIVE_VALUE,
    category_order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Calcula tasas de conversión con IC de Wilson al 95 % para cada segmento."""
    if len(df) == 0:
        return []

    is_pos = df[target_col].eq(positive_label).fillna(False).astype("int64")
    working = pd.DataFrame(
        {"segment": group_series.astype("string"), "is_pos": is_pos.to_numpy()},
        index=df.index,
    )
    grouped = working.groupby("segment", observed=True)["is_pos"].agg(calls="count", conv="sum")

    rows: list[dict[str, Any]] = []
    for segment, stats_row in grouped.iterrows():
        calls = int(stats_row["calls"])
        conv = int(stats_row["conv"])
        ci = compute_wilson_ci(conv, calls, confidence=confidence)
        rows.append(
            {
                "segment": str(segment),
                "calls": calls,
                "conversions": conv,
                "conversion_rate_pct": ci["rate_pct"],
                "ci_low_pct": ci["ci_low_pct"],
                "ci_high_pct": ci["ci_high_pct"],
            }
        )

    if category_order is not None:
        order_index = {cat: idx for idx, cat in enumerate(category_order)}
        rows.sort(key=lambda item: (order_index.get(item["segment"], 999), item["segment"]))
    else:
        rows.sort(key=lambda item: (-item["conversion_rate_pct"], -item["calls"], item["segment"]))
    return rows


def run_key_business_contrasts(
    df: pd.DataFrame,
    *,
    alpha: float = DEFAULT_ALPHA,
    confidence: float = DEFAULT_CONFIDENCE,
    target_col: str = TARGET_COLUMN,
    positive_label: str = TARGET_POSITIVE_VALUE,
) -> list[dict[str, Any]]:
    """Contrasta las 6 hipótesis comerciales clave EX-ANTE con ajuste Holm-Bonferroni."""
    default_col = _resolve_default_column(df)
    _require_columns(
        df,
        (
            "contact",
            default_col,
            "campaign",
            "euribor3m",
            "poutcome",
            "housing",
            "loan",
            target_col,
        ),
    )

    is_pos = df[target_col].eq(positive_label).fillna(False)
    contact_norm = _normalize_text_series(df["contact"])
    default_norm = _normalize_text_series(df[default_col])
    poutcome_norm = _normalize_text_series(df["poutcome"])
    housing_norm = _normalize_text_series(df["housing"])
    loan_norm = _normalize_text_series(df["loan"])
    campaign_num = pd.to_numeric(df["campaign"], errors="coerce")
    euribor_num = pd.to_numeric(df["euribor3m"], errors="coerce")

    contrast_specs: list[tuple[str, str, str, pd.Series, pd.Series]] = [
        (
            "Canal de contacto",
            "Móvil (cellular)",
            "Teléfono fijo (telephone)",
            contact_norm.eq("cellular").fillna(False),
            contact_norm.eq("telephone").fillna(False),
        ),
        (
            "Riesgo crediticio (impago)",
            "Sin impago (no)",
            "Sin dato CRM (unknown)",
            default_norm.eq("no").fillna(False),
            default_norm.eq(UNKNOWN_TOKEN).fillna(False),
        ),
        (
            "Fatiga comercial",
            "1 intento",
            "6+ intentos",
            campaign_num.eq(1).fillna(False),
            campaign_num.ge(6).fillna(False),
        ),
        (
            "Ciclo de tipos (Euríbor 3M)",
            "Euríbor < 1 %",
            "Euríbor >= 4 %",
            euribor_num.lt(1.0).fillna(False),
            euribor_num.ge(4.0).fillna(False),
        ),
        (
            "Historial de campaña previa",
            "Éxito previo (success)",
            "Sin contacto previo (nonexistent)",
            poutcome_norm.eq("success").fillna(False),
            poutcome_norm.eq("nonexistent").fillna(False),
        ),
        (
            "Brecha CRM hipoteca/préstamo",
            "Ambos sin dato (unknown)",
            "Registros informados",
            (housing_norm.eq(UNKNOWN_TOKEN) & loan_norm.eq(UNKNOWN_TOKEN)).fillna(False),
            ~(housing_norm.eq(UNKNOWN_TOKEN) & loan_norm.eq(UNKNOWN_TOKEN)).fillna(False),
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, label_a, label_b, mask_a, mask_b in contrast_specs:
        total_a = int(mask_a.sum())
        succ_a = int((mask_a & is_pos).sum())
        total_b = int(mask_b.sum())
        succ_b = int((mask_b & is_pos).sum())
        results.append(
            compare_two_proportions(
                succ_a,
                total_a,
                succ_b,
                total_b,
                contrast_name=name,
                label_a=label_a,
                label_b=label_b,
                confidence=confidence,
                alpha=alpha,
            )
        )

    adjusted_p = apply_holm_bonferroni([row["p_value"] for row in results])
    for row, p_adj in zip(results, adjusted_p):
        row["p_value_adjusted"] = p_adj
        row["is_significant"] = bool(p_adj < alpha)

    return results


def run_inferential_stats(
    df: pd.DataFrame,
    *,
    alpha: float = DEFAULT_ALPHA,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """Ejecuta el paquete completo de estadística inferencial EX-ANTE sin mutar ``df``."""
    default_col = _resolve_default_column(df)
    required_cols = (
        *NUMERIC_EX_ANTE_COLUMNS,
        "contact",
        "poutcome",
        "month",
        "day_of_week",
        "job",
        "education",
        "marital",
        "housing",
        "loan",
        default_col,
        "pdays",
        TARGET_COLUMN,
    )
    _require_columns(df, required_cols)
    _assert_no_leakage_columns(NUMERIC_EX_ANTE_COLUMNS)

    total_rows = int(len(df))
    conversions = int(df[TARGET_COLUMN].eq(TARGET_POSITIVE_VALUE).sum())
    global_ci = compute_wilson_ci(conversions, total_rows, confidence=confidence)

    euribor_buckets = assign_euribor_buckets(df["euribor3m"])
    campaign_buckets = assign_campaign_buckets(df["campaign"])
    was_prev_contacted = pd.Series(
        np.where(df["pdays"].eq(PDAYS_NOT_CONTACTED_VALUE), "no", "yes"),
        index=df.index,
        dtype="string",
    )

    categorical_series_map: list[tuple[str, pd.Series]] = [
        ("contact", _normalize_text_series(df["contact"])),
        ("poutcome", _normalize_text_series(df["poutcome"])),
        ("euribor3m_bucket", euribor_buckets),
        ("campaign_bucket", campaign_buckets),
        ("month", _normalize_text_series(df["month"])),
        ("default", _normalize_text_series(df[default_col])),
        ("job", _normalize_text_series(df["job"])),
        ("education", _normalize_text_series(df["education"])),
        ("marital", _normalize_text_series(df["marital"])),
        ("housing", _normalize_text_series(df["housing"])),
        ("loan", _normalize_text_series(df["loan"])),
        ("day_of_week", _normalize_text_series(df["day_of_week"])),
        ("was_previously_contacted", was_prev_contacted),
    ]

    categorical_tests = [
        run_chi_square_test(
            df,
            series,
            feature_name=feature_name,
            alpha=alpha,
        )
        for feature_name, series in categorical_series_map
    ]
    cat_p_adj = apply_holm_bonferroni([row["p_value"] for row in categorical_tests])
    for row, p_adj in zip(categorical_tests, cat_p_adj):
        row["p_value_adjusted"] = p_adj
        row["is_significant"] = bool(p_adj < alpha)
    categorical_tests.sort(key=lambda item: (-item["cramers_v"], item["p_value"], item["feature"]))

    numeric_tests = [run_mann_whitney_test(df, col, alpha=alpha) for col in NUMERIC_EX_ANTE_COLUMNS]
    num_p_adj = apply_holm_bonferroni([row["p_value"] for row in numeric_tests])
    for row, p_adj in zip(numeric_tests, num_p_adj):
        row["p_value_adjusted"] = p_adj
        row["is_significant"] = bool(p_adj < alpha)
    numeric_tests.sort(
        key=lambda item: (-item["abs_rank_biserial_r"], item["p_value"], item["feature"])
    )

    key_contrasts = run_key_business_contrasts(df, alpha=alpha, confidence=confidence)

    segment_wilson_cis = {
        "by_contact": _compute_segment_wilson_table(
            df,
            _normalize_text_series(df["contact"]),
            confidence=confidence,
        ),
        "by_default": _compute_segment_wilson_table(
            df,
            _normalize_text_series(df[default_col]),
            confidence=confidence,
            category_order=("no", "unknown", "yes"),
        ),
        "by_poutcome": _compute_segment_wilson_table(
            df,
            _normalize_text_series(df["poutcome"]),
            confidence=confidence,
        ),
        "by_campaign_fatigue": _compute_segment_wilson_table(
            df,
            campaign_buckets,
            confidence=confidence,
            category_order=("1", "2", "3", "4-5", "6+"),
        ),
        "by_euribor3m": _compute_segment_wilson_table(
            df,
            euribor_buckets,
            confidence=confidence,
            category_order=("< 1%", "1% - 2%", "2% - 4%", ">= 4%"),
        ),
    }

    return {
        "metadata": {
            "total_rows": total_rows,
            "alpha": float(alpha),
            "confidence": float(confidence),
            "multiple_testing_correction": "Holm-Bonferroni",
            "excluded_leakage_columns": sorted(FORBIDDEN_EX_POST_COLUMNS),
            "pdays_sentinel_handling": (
                f"pdays == {PDAYS_NOT_CONTACTED_VALUE} evaluado como indicador binario "
                "'was_previously_contacted' y excluido de Mann-Whitney continuo."
            ),
        },
        "global_conversion": {
            "calls": total_rows,
            "conversions": conversions,
            "conversion_rate_pct": global_ci["rate_pct"],
            "ci_low_pct": global_ci["ci_low_pct"],
            "ci_high_pct": global_ci["ci_high_pct"],
        },
        "key_contrasts": key_contrasts,
        "categorical_tests": categorical_tests,
        "numeric_tests": numeric_tests,
        "segment_wilson_cis": segment_wilson_cis,
    }


def format_stats_report(
    stats_result: dict[str, Any],
    source_path: Path | str | None = None,
) -> str:
    """Formatea los resultados de estadística inferencial EX-ANTE en informe ejecutivo."""
    meta = stats_result["metadata"]
    glob = stats_result["global_conversion"]
    conf_pct = int(round(meta["confidence"] * 100))

    lines = ["=== Estadística Inferencial EX-ANTE: Bank Marketing ==="]
    if source_path is not None:
        lines.append(f"Fuente: {source_path}")
    lines.append(
        f"Muestra: {glob['calls']:,} llamadas | {glob['conversions']:,} contrataciones | "
        f"Conversión global: {glob['conversion_rate_pct']:.2f}% "
        f"(IC {conf_pct}% Wilson: [{glob['ci_low_pct']:.2f}%, {glob['ci_high_pct']:.2f}%])"
    )
    lines.append(
        f"Gobierno anti-leakage: excluidas {meta['excluded_leakage_columns']} | "
        f"Alpha = {meta['alpha']:.2f} | Corrección por multiplicidad: "
        f"{meta['multiple_testing_correction']}"
    )
    lines.append(f"Tratamiento centinela: {meta['pdays_sentinel_handling']}")

    # 1. Contrastes clave de negocio
    lines.append("\n[1] CONTRASTES CLAVE DE NEGOCIO (Prueba Z de dos proporciones)")
    for row in stats_result["key_contrasts"]:
        sig_tag = "SIGNIFICATIVO" if row["is_significant"] else "NO significativo"
        lift_txt = f"{row['relative_lift']:.2f}x" if row["relative_lift"] is not None else "N/A"
        lines.append(
            f"  - {row['contrast']}: {row['group_a']} ({row['rate_a_pct']:.2f}%, "
            f"n={row['calls_a']:,}) vs. {row['group_b']} ({row['rate_b_pct']:.2f}%, "
            f"n={row['calls_b']:,})"
        )
        lines.append(
            f"    Dif: {row['diff_pp']:+.2f} pp (IC {conf_pct}%: [{row['diff_ci_low_pp']:+.2f}, "
            f"{row['diff_ci_high_pp']:+.2f}] pp) | Lift: {lift_txt} | "
            f"z = {row['z_statistic']:.2f} | p_adj = {_format_p_value(row['p_value_adjusted'])} "
            f"[{sig_tag}]"
        )

    # 2. Chi-cuadrado + V de Cramér
    lines.append("\n[2] ASOCIACIÓN CATEGÓRICA EX-ANTE (Chi-cuadrado + V de Cramér)")
    cat_header = (
        f"{'Variable EX-ANTE':<38} | {'Chi2':>10} | {'gl':>3} | "
        f"{'p_adj':>9} | {'V Cramér':>8} | {'Efecto':<12} | {'Sig.'}"
    )
    lines.append(cat_header)
    lines.append("-" * len(cat_header))
    for row in stats_result["categorical_tests"]:
        sig_str = "Sí" if row["is_significant"] else "No"
        warn_flag = " (*)" if row["low_expected_warning"] else ""
        lines.append(
            f"{row['label']:<38} | "
            f"{row['chi2_statistic']:>10,.2f} | "
            f"{row['dof']:>3d} | "
            f"{_format_p_value(row['p_value_adjusted']):>9} | "
            f"{row['cramers_v']:>8.4f} | "
            f"{row['effect_size']:<12} | "
            f"{sig_str}{warn_flag}"
        )
    if any(row["low_expected_warning"] for row in stats_result["categorical_tests"]):
        lines.append(
            "  (*) Alguna celda presenta frecuencia esperada < 5 (p. ej. categorías muy minoritarias)."
        )

    # 3. Mann-Whitney U + Rank-Biserial r
    lines.append("\n[3] DISTRIBUCIONES NUMÉRICAS EX-ANTE (Mann-Whitney U + r rank-biserial)")
    num_header = (
        f"{'Variable numérica':<34} | {'Med. Sí':>8} | {'Med. No':>8} | "
        f"{'p_adj':>9} | {'r rank-b.':>9} | {'Efecto':<12} | {'Sig.'}"
    )
    lines.append(num_header)
    lines.append("-" * len(num_header))
    for row in stats_result["numeric_tests"]:
        sig_str = "Sí" if row["is_significant"] else "No"
        lines.append(
            f"{row['label']:<34} | "
            f"{row['median_yes']:>8.2f} | "
            f"{row['median_no']:>8.2f} | "
            f"{_format_p_value(row['p_value_adjusted']):>9} | "
            f"{row['rank_biserial_r']:>+9.4f} | "
            f"{row['effect_size']:<12} | "
            f"{sig_str}"
        )

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para el módulo de estadística inferencial."""
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta el bloque de estadística inferencial EX-ANTE "
            "(IC Wilson, prueba Z, Chi-cuadrado + V de Cramér y Mann-Whitney U)."
        )
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al archivo CSV de entrada (por defecto data/raw/bank-additional-full.csv).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Nivel de significación estadística (por defecto {DEFAULT_ALPHA}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para ``python -m bank_marketing.analysis.stats``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_df = load_raw_data(filepath=args.path)
    normalized_df = normalize_column_names(raw_df)
    result = run_inferential_stats(normalized_df, alpha=args.alpha)
    print(format_stats_report(result, source_path=args.path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
