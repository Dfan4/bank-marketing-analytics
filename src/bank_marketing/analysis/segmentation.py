"""Segmentación no supervisada EX-ANTE de clientes con K-Means y proyección PCA 2D.

Construye segmentos accionables de cartera utilizando exclusivamente variables
conocidas **antes de realizar la llamada** (prohibiendo explícitamente
``duration`` y la variable objetivo ``y`` durante el entrenamiento, la
proyección PCA y la asignación de clústeres, conforme a ADR 0003).

Preprocesamiento gobernado:
- ``StandardScaler`` aplicado **únicamente** a las variables numéricas EX-ANTE.
- ``OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist')``
  aplicado a las variables categóricas EX-ANTE sin reescalado posterior,
  preservando las señales relevantes de ``'unknown'`` y agrupando categorías
  ultra-minoritarias (< 1 %).
- La variable objetivo ``y`` se utiliza únicamente **a posteriori** para
  perfilar la propensión comercial (tasa de conversión, IC de Wilson 95 % y
  *lift* frente a la media global) de cada segmento descubierto.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bank_marketing.analysis.stats import DEFAULT_CONFIDENCE, compute_wilson_ci
from bank_marketing.config import (
    FIGURE_EX_ANTE_PCA,
    FIGURE_EX_ANTE_SEGMENTATION,
    FIGURES_DIR,
    RAW_DATA_FILE,
)
from bank_marketing.data.audit import (
    PDAYS_NOT_CONTACTED_VALUE,
    TARGET_COLUMN,
    TARGET_POSITIVE_VALUE,
    UNKNOWN_TOKEN,
    load_raw_data,
    normalize_column_names,
)

FORBIDDEN_CLUSTERING_COLUMNS: frozenset[str] = frozenset({"duration", TARGET_COLUMN})

NUMERIC_SEGMENTATION_FEATURES: tuple[str, ...] = (
    "age",
    "campaign",
    "previous",
    "euribor3m",
    "cons_conf_idx",
)

CATEGORICAL_SEGMENTATION_FEATURES: tuple[str, ...] = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "poutcome",
)

DEFAULT_MIN_FREQUENCY = 0.01
DEFAULT_K_RANGE: tuple[int, ...] = (3, 4, 5, 6)
DEFAULT_RANDOM_STATE = 42
DEFAULT_N_INIT = 10
DEFAULT_SILHOUETTE_SAMPLE_SIZE = 5000
DEFAULT_PCA_COMPONENTS = 2
DEFAULT_PCA_TOP_LOADINGS = 5

NUMERIC_FEATURE_SPANISH_LABELS: dict[str, str] = {
    "age": "Edad",
    "campaign": "Intentos de contacto",
    "previous": "Contactos previos",
    "euribor3m": "Euríbor 3M",
    "cons_conf_idx": "Confianza del consumidor",
}

CATEGORICAL_FEATURE_SPANISH_LABELS: dict[str, str] = {
    "job": "Ocupación",
    "marital": "Estado civil",
    "education": "Educación",
    "default": "Impago",
    "housing": "Hipoteca",
    "loan": "Préstamo personal",
    "contact": "Canal",
    "poutcome": "Resultado previo",
}

MARITAL_SPANISH_LABELS: dict[str, str] = {
    "married": "Casado",
    "single": "Soltero",
    "divorced": "Divorciado",
    "unknown": "Sin dato",
}

EDUCATION_SPANISH_LABELS: dict[str, str] = {
    "university.degree": "Universitaria",
    "high.school": "Bachillerato",
    "basic.9y": "Básica (9 años)",
    "professional.course": "Formación profesional",
    "basic.4y": "Básica (4 años)",
    "basic.6y": "Básica (6 años)",
    "illiterate": "Sin estudios",
    "unknown": "Sin dato",
}

BINARY_SPANISH_LABELS: dict[str, str] = {
    "yes": "Sí",
    "no": "No",
    "unknown": "Sin dato",
}

JOB_SPANISH_LABELS: dict[str, str] = {
    "admin.": "Administrativo",
    "blue-collar": "Operario industrial",
    "entrepreneur": "Emprendedor",
    "housemaid": "Empleo del hogar",
    "management": "Dirección / gestión",
    "retired": "Jubilado",
    "self-employed": "Autónomo",
    "services": "Servicios",
    "student": "Estudiante",
    "technician": "Técnico",
    "unemployed": "Desempleado",
    "unknown": "Sin dato",
}

CONTACT_SPANISH_LABELS: dict[str, str] = {
    "cellular": "Móvil",
    "telephone": "Teléfono fijo",
}

POUTCOME_SPANISH_LABELS: dict[str, str] = {
    "success": "Éxito previo",
    "failure": "Intento fallido previo",
    "nonexistent": "Sin contacto previo",
}


def _assert_no_forbidden_columns(columns: Iterable[str]) -> None:
    """Impide incluir ``duration`` o la variable objetivo ``y`` en el clustering."""
    normalized = {str(col).strip().lower() for col in columns}
    forbidden = sorted(normalized & FORBIDDEN_CLUSTERING_COLUMNS)
    if forbidden:
        raise ValueError(
            "Violación de aislamiento EX-ANTE en segmentación: "
            f"columnas prohibidas en clustering: {', '.join(forbidden)}."
        )


def _prepare_working_frame(
    df: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> pd.DataFrame:
    """Prepara una copia normalizada sin mutar el DataFrame original."""
    working = df.copy()
    if "default" not in working.columns and "credit_default" in working.columns:
        working["default"] = working["credit_default"]

    required = set(numeric_features) | set(categorical_features) | {TARGET_COLUMN}
    missing = [col for col in sorted(required) if col not in working.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas para la segmentación: {', '.join(missing)}.")

    for col in numeric_features:
        working[col] = pd.to_numeric(working[col], errors="raise").astype(float)

    for col in categorical_features:
        working[col] = working[col].astype("string").str.strip().str.lower().fillna(UNKNOWN_TOKEN)

    return working


def build_segmentation_preprocessor(
    numeric_features: Sequence[str] = NUMERIC_SEGMENTATION_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_SEGMENTATION_FEATURES,
    *,
    min_frequency: float | int = DEFAULT_MIN_FREQUENCY,
) -> ColumnTransformer:
    """Construye el ``ColumnTransformer`` EX-ANTE: StandardScaler solo en numéricas + OHE.

    - ``num``: ``StandardScaler()`` exclusivamente sobre variables numéricas.
    - ``cat``: ``OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist',
      sparse_output=False)`` sin escalado posterior.
    - ``remainder='drop'`` para blindar contra cualquier fuga de columnas no declaradas.
    """
    _assert_no_forbidden_columns(numeric_features)
    _assert_no_forbidden_columns(categorical_features)

    if isinstance(min_frequency, float) and not (0.0 < min_frequency < 1.0):
        raise ValueError("'min_frequency' como proporción debe estar entre 0 y 1.")
    if isinstance(min_frequency, int) and min_frequency < 1:
        raise ValueError("'min_frequency' como entero debe ser >= 1.")

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(numeric_features)),
            (
                "cat",
                OneHotEncoder(
                    min_frequency=min_frequency,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
                list(categorical_features),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _compute_safe_silhouette(
    matrix: np.ndarray,
    labels: np.ndarray,
    *,
    sample_size: int,
    random_state: int,
) -> float:
    """Calcula el índice de silueta con muestreo determinista cuando N es grande."""
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(labels) <= len(unique_labels):
        return 0.0

    effective_sample = min(len(labels), sample_size) if sample_size > 0 else None
    if effective_sample is not None and effective_sample < len(labels):
        return float(
            silhouette_score(
                matrix,
                labels,
                sample_size=effective_sample,
                random_state=random_state,
            )
        )
    return float(silhouette_score(matrix, labels))


def _infer_business_segment_name(
    profile: dict[str, Any],
    *,
    global_mean_campaign: float,
) -> str:
    """Deriva un nombre comercial descriptivo en español a partir del perfil EX-ANTE."""
    mean_campaign = float(profile["mean_campaign"])
    mean_previous = float(profile["mean_previous"])
    prior_contact_pct = float(profile["prior_contact_pct"])
    mean_euribor = float(profile["mean_euribor3m"])
    cellular_pct = float(profile["cellular_pct"])
    mean_age = float(profile["mean_age"])

    if mean_campaign >= max(6.0, global_mean_campaign * 2.5):
        return "Fatiga comercial extrema"

    if prior_contact_pct >= 50.0 or mean_previous >= 0.5:
        if cellular_pct >= 70.0:
            return "Clientes recurrentes en móvil"
        return "Clientes recurrentes multicanal"

    if mean_euribor < 2.0:
        if cellular_pct >= 70.0:
            return "Nuevos contactos móviles · tipos bajos"
        return "Captación en ciclo de tipos bajos"

    if cellular_pct < 30.0:
        return "Base en teléfono fijo · tipos altos"
    if mean_age >= 47.0:
        return "Base sénior sin historial · tipos altos"
    if mean_age <= 35.0:
        return "Base joven sin historial · tipos altos"
    return "Base masiva sin historial · tipos altos"


def _assign_business_action(profile: dict[str, Any]) -> tuple[str, str]:
    """Asigna oleada comercial y recomendación operativa en español de negocio."""
    lift = float(profile["lift"])
    mean_campaign = float(profile["mean_campaign"])

    if lift >= 1.8:
        return (
            "Oleada 1 — Prioridad máxima",
            "Asignar cola telefónica prioritaria y guion de vinculación/renovación.",
        )
    if lift >= 1.2:
        return (
            "Oleada 2 — Motor de escala",
            "Concentrar volumen productivo en móvil con tope de 3–4 intentos.",
        )
    if mean_campaign >= 6.0 or lift < 0.45:
        return (
            "Oleada 3 — Tope de intentos / recorte",
            "Aplicar freno operativo de marcación para liberar horas de call center.",
        )
    return (
        "Oleada 3 — Optimización y filtrado",
        "Sustituir barrido masivo por filtrado estricto y canales digitales de bajo coste.",
    )


def _deduplicate_segment_labels(profiles: list[dict[str, Any]]) -> None:
    """Garantiza que cada segmento tenga un nombre único y claro en español."""
    seen: dict[str, list[dict[str, Any]]] = {}
    for prof in profiles:
        seen.setdefault(prof["label"], []).append(prof)

    for base_label, group in seen.items():
        if len(group) <= 1:
            continue
        for idx, prof in enumerate(group, start=1):
            prof["label"] = f"{base_label} (Perfil {idx})"


def _format_encoded_feature_label(encoded_name: str) -> str:
    """Traduce un atributo codificado del ``ColumnTransformer`` a etiqueta de negocio."""
    if encoded_name.startswith("num__"):
        raw_col = encoded_name.removeprefix("num__")
        return NUMERIC_FEATURE_SPANISH_LABELS.get(raw_col, raw_col)

    if encoded_name.startswith("cat__"):
        rest = encoded_name.removeprefix("cat__")
        for col in CATEGORICAL_SEGMENTATION_FEATURES:
            prefix = f"{col}_"
            if rest.startswith(prefix):
                category = rest.removeprefix(prefix)
                col_label = CATEGORICAL_FEATURE_SPANISH_LABELS.get(col, col)
                if category == "infrequent_sklearn":
                    return f"{col_label}: Minoritarias (<1%)"
                if col == "job":
                    val_label = JOB_SPANISH_LABELS.get(category, category)
                elif col == "contact":
                    val_label = CONTACT_SPANISH_LABELS.get(category, category)
                elif col == "poutcome":
                    val_label = POUTCOME_SPANISH_LABELS.get(category, category)
                elif col == "marital":
                    val_label = MARITAL_SPANISH_LABELS.get(category, category)
                elif col == "education":
                    val_label = EDUCATION_SPANISH_LABELS.get(category, category)
                elif col in {"default", "housing", "loan"}:
                    val_label = BINARY_SPANISH_LABELS.get(category, category)
                else:
                    val_label = category
                return f"{col_label}: {val_label}"

    return encoded_name


def _compute_pca_projection(
    feature_matrix: np.ndarray,
    encoded_feature_names: Sequence[str],
    cluster_centers: np.ndarray,
    segments: Sequence[dict[str, Any]],
    *,
    n_components: int = DEFAULT_PCA_COMPONENTS,
    top_loadings: int = DEFAULT_PCA_TOP_LOADINGS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Proyecta la matriz EX-ANTE y los centroides K-Means en 2 componentes principales."""
    if feature_matrix.shape[0] < n_components or feature_matrix.shape[1] < n_components:
        raise ValueError(
            "Dimensiones insuficientes para proyección PCA 2D: "
            f"matriz {feature_matrix.shape} con n_components={n_components}."
        )

    pca = PCA(n_components=n_components, random_state=random_state)
    coordinates = np.asarray(pca.fit_transform(feature_matrix), dtype=float)
    projected_raw_centers = np.asarray(pca.transform(cluster_centers), dtype=float)

    ratios = np.asarray(pca.explained_variance_ratio_, dtype=float)
    pc1_ratio = float(ratios[0])
    pc2_ratio = float(ratios[1])
    cumulative_ratio = float(min(1.0, pc1_ratio + pc2_ratio))

    def _extract_top_loadings(component_weights: np.ndarray) -> list[dict[str, Any]]:
        limit = min(int(top_loadings), len(component_weights))
        order = np.argsort(-np.abs(component_weights), kind="mergesort")[:limit]
        items: list[dict[str, Any]] = []
        for idx in order:
            feat_idx = int(idx)
            feat_name = str(encoded_feature_names[feat_idx])
            weight = float(component_weights[feat_idx])
            items.append(
                {
                    "feature": feat_name,
                    "business_label": _format_encoded_feature_label(feat_name),
                    "loading": round(weight, 4),
                    "abs_loading": round(abs(weight), 4),
                }
            )
        return items

    centroids: list[dict[str, Any]] = []
    for seg in segments:
        raw_id = int(seg["raw_cluster_id"])
        center_xy = projected_raw_centers[raw_id]
        centroids.append(
            {
                "segment_id": int(seg["segment_id"]),
                "label": str(seg["label"]),
                "pc1": round(float(center_xy[0]), 4),
                "pc2": round(float(center_xy[1]), 4),
            }
        )

    return {
        "n_components": int(n_components),
        "random_state": int(random_state),
        "explained_variance_ratio": {
            "pc1": pc1_ratio,
            "pc2": pc2_ratio,
            "cumulative": cumulative_ratio,
        },
        "explained_variance_pct": {
            "pc1": round(pc1_ratio * 100.0, 2),
            "pc2": round(pc2_ratio * 100.0, 2),
            "cumulative": round(cumulative_ratio * 100.0, 2),
        },
        "top_loadings": {
            "pc1": _extract_top_loadings(pca.components_[0]),
            "pc2": _extract_top_loadings(pca.components_[1]),
        },
        "coordinates": coordinates,
        "centroids": centroids,
    }


def run_customer_segmentation(
    df: pd.DataFrame,
    *,
    n_clusters: int | None = None,
    k_range: Sequence[int] = DEFAULT_K_RANGE,
    numeric_features: Sequence[str] = NUMERIC_SEGMENTATION_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_SEGMENTATION_FEATURES,
    min_frequency: float | int = DEFAULT_MIN_FREQUENCY,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_init: int = DEFAULT_N_INIT,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """Ejecuta el pipeline completo de segmentación EX-ANTE con K-Means sin mutar ``df``."""
    _assert_no_forbidden_columns(numeric_features)
    _assert_no_forbidden_columns(categorical_features)

    working = _prepare_working_frame(df, numeric_features, categorical_features)
    n_rows = int(len(working))
    if n_rows < 3:
        raise ValueError(
            f"Se requieren al menos 3 registros para ejecutar la segmentación (recibidos: {n_rows})."
        )

    candidate_ks = [int(n_clusters)] if n_clusters is not None else [int(k) for k in k_range]
    valid_ks = sorted({k for k in candidate_ks if 2 <= k < n_rows})
    if not valid_ks:
        raise ValueError(
            f"Ningún valor de k en {candidate_ks} es válido para N={n_rows} registros "
            "(se requiere 2 <= k < N)."
        )

    preprocessor = build_segmentation_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        min_frequency=min_frequency,
    )
    feature_matrix = np.asarray(preprocessor.fit_transform(working), dtype=float)
    encoded_feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    k_evaluations: list[dict[str, Any]] = []
    fitted_models: dict[int, KMeans] = {}

    for k in valid_ks:
        model = KMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=n_init,
        )
        labels = model.fit_predict(feature_matrix)
        sil = _compute_safe_silhouette(
            feature_matrix,
            labels,
            sample_size=silhouette_sample_size,
            random_state=random_state,
        )
        ch = (
            float(calinski_harabasz_score(feature_matrix, labels))
            if len(np.unique(labels)) >= 2
            else 0.0
        )
        k_evaluations.append(
            {
                "k": k,
                "silhouette_score": round(sil, 4),
                "calinski_harabasz_score": round(ch, 2),
                "inertia": round(float(model.inertia_), 2),
            }
        )
        fitted_models[k] = model

    if n_clusters is not None:
        selected_k = int(n_clusters)
    else:
        best_eval = max(
            k_evaluations,
            key=lambda item: (item["silhouette_score"], -item["k"]),
        )
        selected_k = int(best_eval["k"])

    selected_model = fitted_models[selected_k]
    selected_eval = next(item for item in k_evaluations if item["k"] == selected_k)
    raw_labels = selected_model.labels_

    # Perfilado a posteriori (EX-ANTE en características, y evaluada solo para impacto)
    is_positive = working[TARGET_COLUMN].eq(TARGET_POSITIVE_VALUE).fillna(False).to_numpy()
    total_conversions = int(is_positive.sum())
    global_ci = compute_wilson_ci(total_conversions, n_rows, confidence=confidence)
    global_rate_pct = float(global_ci["rate_pct"])
    global_mean_campaign = float(working["campaign"].mean())

    has_pdays = "pdays" in working.columns
    if has_pdays:
        pdays_num = pd.to_numeric(working["pdays"], errors="coerce")
        prior_contact_mask = pdays_num.ne(PDAYS_NOT_CONTACTED_VALUE).fillna(False)
    else:
        prior_contact_mask = working["previous"].gt(0)

    profiles: list[dict[str, Any]] = []
    for raw_id in sorted(int(cid) for cid in np.unique(raw_labels)):
        mask = raw_labels == raw_id
        subset = working.loc[mask]
        size = int(len(subset))
        conversions = int(is_positive[mask].sum())
        ci = compute_wilson_ci(conversions, size, confidence=confidence)
        conv_rate_pct = float(ci["rate_pct"])
        lift = round(conv_rate_pct / global_rate_pct, 4) if global_rate_pct > 0.0 else 0.0
        share_pct = round((size / n_rows) * 100.0, 4)
        conversions_share_pct = (
            round((conversions / total_conversions) * 100.0, 4) if total_conversions > 0 else 0.0
        )

        top_job_raw = str(subset["job"].mode().iloc[0])
        top_contact_raw = str(subset["contact"].mode().iloc[0])
        top_poutcome_raw = str(subset["poutcome"].mode().iloc[0])

        profile: dict[str, Any] = {
            "raw_cluster_id": raw_id,
            "size": size,
            "share_pct": share_pct,
            "conversions": conversions,
            "conversions_share_pct": conversions_share_pct,
            "conversion_rate_pct": conv_rate_pct,
            "ci_low_pct": float(ci["ci_low_pct"]),
            "ci_high_pct": float(ci["ci_high_pct"]),
            "lift": lift,
            "mean_age": round(float(subset["age"].mean()), 2),
            "median_age": round(float(subset["age"].median()), 2),
            "mean_campaign": round(float(subset["campaign"].mean()), 2),
            "median_campaign": round(float(subset["campaign"].median()), 2),
            "mean_previous": round(float(subset["previous"].mean()), 2),
            "mean_euribor3m": round(float(subset["euribor3m"].mean()), 2),
            "median_euribor3m": round(float(subset["euribor3m"].median()), 2),
            "mean_cons_conf_idx": round(float(subset["cons_conf_idx"].mean()), 2),
            "cellular_pct": round(float(subset["contact"].eq("cellular").mean() * 100.0), 2),
            "default_unknown_pct": round(
                float(subset["default"].eq(UNKNOWN_TOKEN).mean() * 100.0), 2
            ),
            "prior_contact_pct": round(float(prior_contact_mask.loc[mask].mean() * 100.0), 2),
            "prior_success_pct": round(float(subset["poutcome"].eq("success").mean() * 100.0), 2),
            "top_job": JOB_SPANISH_LABELS.get(top_job_raw, top_job_raw),
            "dominant_contact": CONTACT_SPANISH_LABELS.get(top_contact_raw, top_contact_raw),
            "dominant_poutcome": POUTCOME_SPANISH_LABELS.get(top_poutcome_raw, top_poutcome_raw),
        }
        profile["label"] = _infer_business_segment_name(
            profile,
            global_mean_campaign=global_mean_campaign,
        )
        action_tier, recommended_action = _assign_business_action(profile)
        profile["action_tier"] = action_tier
        profile["recommended_action"] = recommended_action
        profiles.append(profile)

    # Orden determinista por propensión comercial (tasa de conversión descendente)
    profiles.sort(key=lambda item: (-item["conversion_rate_pct"], -item["size"]))
    _deduplicate_segment_labels(profiles)

    raw_to_ordered: dict[int, int] = {}
    for ordered_id, prof in enumerate(profiles, start=1):
        prof["segment_id"] = ordered_id
        raw_to_ordered[int(prof["raw_cluster_id"])] = ordered_id

    ordered_assignments = np.array(
        [raw_to_ordered[int(raw_id)] for raw_id in raw_labels],
        dtype=int,
    )

    pca_projection = _compute_pca_projection(
        feature_matrix=feature_matrix,
        encoded_feature_names=encoded_feature_names,
        cluster_centers=selected_model.cluster_centers_,
        segments=profiles,
        n_components=DEFAULT_PCA_COMPONENTS,
        top_loadings=DEFAULT_PCA_TOP_LOADINGS,
        random_state=random_state,
    )

    ohe_transformer = preprocessor.named_transformers_["cat"]
    infrequent_summary: dict[str, list[str]] = {}
    if hasattr(ohe_transformer, "infrequent_categories_"):
        for col_name, infreq in zip(categorical_features, ohe_transformer.infrequent_categories_):
            if infreq is not None and len(infreq) > 0:
                infrequent_summary[str(col_name)] = [str(val) for val in infreq]

    return {
        "metadata": {
            "total_rows": n_rows,
            "total_conversions": total_conversions,
            "global_conversion_rate_pct": global_rate_pct,
            "global_ci_low_pct": float(global_ci["ci_low_pct"]),
            "global_ci_high_pct": float(global_ci["ci_high_pct"]),
            "selected_k": selected_k,
            "silhouette_score": float(selected_eval["silhouette_score"]),
            "calinski_harabasz_score": float(selected_eval["calinski_harabasz_score"]),
            "inertia": float(selected_eval["inertia"]),
            "random_state": int(random_state),
            "excluded_columns": sorted(FORBIDDEN_CLUSTERING_COLUMNS),
        },
        "preprocessing": {
            "numeric_features": list(numeric_features),
            "categorical_features": list(categorical_features),
            "numeric_scaler": "StandardScaler (solo variables numéricas)",
            "categorical_encoder": (
                f"OneHotEncoder(min_frequency={min_frequency}, "
                "handle_unknown='infrequent_if_exist')"
            ),
            "min_frequency": min_frequency,
            "n_encoded_features": int(feature_matrix.shape[1]),
            "encoded_feature_names": encoded_feature_names,
            "grouped_infrequent_categories": infrequent_summary,
        },
        "k_evaluations": k_evaluations,
        "segments": profiles,
        "assignments": ordered_assignments,
        "pca": pca_projection,
    }


def format_segmentation_report(
    segmentation: dict[str, Any],
    source_path: Path | str | None = None,
    figure_path: Path | str | None = None,
    pca_figure_path: Path | str | None = None,
) -> str:
    """Formatea el resultado de segmentación EX-ANTE en informe ejecutivo en español."""
    meta = segmentation["metadata"]
    prep = segmentation["preprocessing"]
    k_evals = segmentation["k_evaluations"]
    segments = segmentation["segments"]

    lines = ["=== Segmentación EX-ANTE de Clientes (K-Means): Bank Marketing ==="]
    if source_path is not None:
        lines.append(f"Fuente: {source_path}")
    lines.append(
        f"Base analizada: {meta['total_rows']:,} llamadas | "
        f"{meta['total_conversions']:,} contrataciones | "
        f"Conversión global: {meta['global_conversion_rate_pct']:.2f}%"
    )
    lines.append(
        f"Modelo seleccionado: k = {meta['selected_k']} | "
        f"Silueta = {meta['silhouette_score']:.4f} | "
        f"Calinski-Harabasz = {meta['calinski_harabasz_score']:,.2f} | "
        f"Semilla = {meta['random_state']}"
    )
    lines.append(
        f"Gobierno EX-ANTE: excluidas {meta['excluded_columns']} del clustering | "
        f"Preprocesamiento: {prep['numeric_scaler']} + {prep['categorical_encoder']} "
        f"-> {prep['n_encoded_features']} atributos codificados"
    )
    if prep["grouped_infrequent_categories"]:
        grouped_txt = "; ".join(
            f"{col}: {', '.join(vals)}"
            for col, vals in prep["grouped_infrequent_categories"].items()
        )
        lines.append(f"Categorías agrupadas (< {prep['min_frequency']}): {grouped_txt}")

    # 1. Evaluación de k candidatos
    lines.append("\n[1] SELECCIÓN DE NÚMERO DE SEGMENTOS (k)")
    k_header = (
        f"{'k':>3} | {'Silueta':>9} | {'Calinski-Harabasz':>18} | {'Inercia':>14} | {'Estado'}"
    )
    lines.append(k_header)
    lines.append("-" * len(k_header))
    for item in k_evals:
        marker = "SELECCIONADO" if item["k"] == meta["selected_k"] else ""
        lines.append(
            f"{item['k']:>3d} | "
            f"{item['silhouette_score']:>9.4f} | "
            f"{item['calinski_harabasz_score']:>18,.2f} | "
            f"{item['inertia']:>14,.2f} | "
            f"{marker}"
        )

    # 2. Tabla ejecutiva de segmentos
    lines.append("\n[2] PERFIL COMERCIAL DE SEGMENTOS (ordenados por tasa de conversión)")
    label_width = max(
        len("Segmento de negocio"),
        max((len(str(seg["label"])) for seg in segments), default=0),
    )
    seg_header = (
        f"{'ID':>2} | {'Segmento de negocio':<{label_width}} | {'Llamadas':>8} | "
        f"{'% Vol.':>7} | {'Conv.':>7} | {'% Capt.':>7} | {'Lift':>6}"
    )
    lines.append(seg_header)
    lines.append("-" * len(seg_header))
    for seg in segments:
        lines.append(
            f"{seg['segment_id']:>2d} | "
            f"{str(seg['label']):<{label_width}} | "
            f"{seg['size']:>8,} | "
            f"{seg['share_pct']:>6.2f}% | "
            f"{seg['conversion_rate_pct']:>6.2f}% | "
            f"{seg['conversions_share_pct']:>6.2f}% | "
            f"{seg['lift']:>5.2f}x"
        )

    # 3. Ficha operativa por segmento
    lines.append("\n[3] FICHAS OPERATIVAS Y ACCIÓN COMERCIAL POR SEGMENTO")
    for seg in segments:
        lines.append(f"  [Segmento {seg['segment_id']}] {seg['label']} — {seg['action_tier']}")
        lines.append(
            f"    Propensión: {seg['conversion_rate_pct']:.2f}% "
            f"(IC 95%: [{seg['ci_low_pct']:.2f}%, {seg['ci_high_pct']:.2f}%]) | "
            f"Lift: {seg['lift']:.2f}x | "
            f"Volumen: {seg['size']:,} ({seg['share_pct']:.2f}%) | "
            f"Contrataciones: {seg['conversions']:,} ({seg['conversions_share_pct']:.2f}%)"
        )
        lines.append(
            f"    Perfil EX-ANTE: Edad media {seg['mean_age']:.1f} años | "
            f"Intentos medios {seg['mean_campaign']:.2f} | "
            f"Euríbor medio {seg['mean_euribor3m']:.2f}% | "
            f"Móvil {seg['cellular_pct']:.1f}% | "
            f"Contacto previo {seg['prior_contact_pct']:.1f}% | "
            f"Impago sin dato {seg['default_unknown_pct']:.1f}%"
        )
        lines.append(
            f"    Predominante: {seg['top_job']} · {seg['dominant_contact']} · "
            f"{seg['dominant_poutcome']}"
        )
        lines.append(f"    Acción recomendada: {seg['recommended_action']}")

    # 4. Proyección PCA 2D EX-ANTE (varianza explicada y principales pesos)
    pca = segmentation.get("pca")
    if pca is not None:
        var_pct = pca["explained_variance_pct"]
        top_loadings = pca["top_loadings"]
        lines.append("\n[4] PROYECCIÓN PCA 2D EX-ANTE (INTERPRETACIÓN DE EJES)")
        lines.append(
            f"  Varianza explicada: PC1 = {var_pct['pc1']:.2f}% | "
            f"PC2 = {var_pct['pc2']:.2f}% | "
            f"Acumulada (PC1+PC2) = {var_pct['cumulative']:.2f}%"
        )
        for axis_key, axis_label in (("pc1", "PC1"), ("pc2", "PC2")):
            entries = top_loadings.get(axis_key, [])
            formatted_entries = ", ".join(
                f"{item['business_label']} [{item['feature']}] ({item['loading']:+.3f})"
                for item in entries
            )
            lines.append(f"  Top {len(entries)} pesos {axis_label}: {formatted_entries}")

    if figure_path is not None:
        lines.append(f"\nFigura generada: {figure_path}")
    if pca_figure_path is not None:
        lines.append(f"Figura PCA generada: {pca_figure_path}")

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para el módulo de segmentación EX-ANTE."""
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta la segmentación EX-ANTE de clientes con K-Means "
            "(StandardScaler solo en numéricas + OneHotEncoder con min_frequency=0.01)."
        )
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al archivo CSV de entrada (por defecto data/raw/bank-additional-full.csv).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Número fijo de segmentos K (si se omite, se selecciona por silueta en 3..6).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directorio de salida para la figura PNG de segmentación (por defecto reports/figures).",
    )
    parser.add_argument(
        "--skip-figure",
        action="store_true",
        help="Omite la exportación del gráfico PNG de segmentación.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para ``python -m bank_marketing.analysis.segmentation``."""
    from bank_marketing.analysis.visualizations import (
        plot_ex_ante_customer_segmentation,
        plot_ex_ante_pca_projection,
    )

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_df = load_raw_data(filepath=args.path)
    normalized_df = normalize_column_names(raw_df)
    segmentation = run_customer_segmentation(normalized_df, n_clusters=args.k)

    figure_path: Path | None = None
    pca_figure_path: Path | None = None
    if not args.skip_figure:
        figure_path = plot_ex_ante_customer_segmentation(
            segmentation,
            Path(args.output_dir) / FIGURE_EX_ANTE_SEGMENTATION,
        )
        pca_figure_path = plot_ex_ante_pca_projection(
            segmentation,
            Path(args.output_dir) / FIGURE_EX_ANTE_PCA,
        )

    print(
        format_segmentation_report(
            segmentation,
            source_path=args.path,
            figure_path=figure_path,
            pca_figure_path=pca_figure_path,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
