"""Pruebas unitarias sintéticas (offline) para segmentación EX-ANTE con K-Means."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bank_marketing.analysis.segmentation import (
    CATEGORICAL_SEGMENTATION_FEATURES,
    DEFAULT_MIN_FREQUENCY,
    DEFAULT_PCA_TOP_LOADINGS,
    NUMERIC_SEGMENTATION_FEATURES,
    build_segmentation_preprocessor,
    format_segmentation_report,
    main,
    run_customer_segmentation,
)
from bank_marketing.analysis.visualizations import plot_ex_ante_pca_projection
from bank_marketing.config import FIGURE_EX_ANTE_PCA, FIGURE_EX_ANTE_SEGMENTATION
from bank_marketing.data.audit import EXPECTED_RAW_COLUMNS, normalize_column_names

PNG_MAGIC_HEADER = b"\x89PNG\r\n\x1a\n"


def _make_row(**overrides: object) -> dict[str, object]:
    """Construye una fila base válida con el esquema completo de 21 columnas."""
    row: dict[str, object] = {
        "age": 40,
        "job": "admin.",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "day_of_week": "mon",
        "duration": 210,
        "campaign": 2,
        "pdays": 999,
        "previous": 0,
        "poutcome": "nonexistent",
        "emp.var.rate": 1.1,
        "cons.price.idx": 93.994,
        "cons.conf.idx": -36.4,
        "euribor3m": 4.857,
        "nr.employed": 5191.0,
        "y": "no",
    }
    row.update(overrides)
    return row


@pytest.fixture
def synthetic_segmentation_raw_df() -> pd.DataFrame:
    """Dataset sintético de 120 filas con 3 arquetipos claros y 1 categoría rara (< 1%)."""
    rows: list[dict[str, object]] = []
    # Arquetipo A: recurrentes en móvil, tipos bajos -> alta conversión
    for idx in range(40):
        rows.append(
            _make_row(
                age=35 + (idx % 5),
                job="admin.",
                marital="single",
                education="university.degree",
                default="no",
                housing="yes",
                loan="no",
                contact="cellular",
                campaign=1,
                pdays=6,
                previous=2,
                poutcome="success",
                euribor3m=0.80,
                y="yes" if idx < 30 else "no",
                **{"cons.conf.idx": -31.4 - (idx % 3)},
            )
        )
    # Arquetipo B: base masiva en fijo, tipos altos -> baja conversión
    for idx in range(40):
        rows.append(
            _make_row(
                age=50 + (idx % 6),
                job="blue-collar",
                marital="married",
                education="basic.9y",
                default="unknown",
                housing="no",
                loan="no",
                contact="telephone",
                campaign=2,
                pdays=999,
                previous=0,
                poutcome="nonexistent",
                euribor3m=4.85,
                y="yes" if idx < 4 else "no",
                **{"cons.conf.idx": -41.8 - (idx % 3)},
            )
        )
    # Arquetipo C: fatiga comercial extrema -> mínima conversión
    for idx in range(40):
        rows.append(
            _make_row(
                age=41 + (idx % 4),
                job="services",
                marital="divorced",
                education="high.school",
                default="unknown",
                housing="unknown",
                loan="unknown",
                contact="telephone",
                campaign=14 + (idx % 3),
                pdays=999,
                previous=0,
                poutcome="nonexistent",
                euribor3m=4.90,
                y="yes" if idx < 1 else "no",
                **{"cons.conf.idx": -46.2 - (idx % 2)},
            )
        )

    # Inyectar categoría ultra-minoritaria (< 1% sobre 120 filas -> 1 fila = 0.83%)
    rows[0]["education"] = "illiterate"

    return pd.DataFrame(rows, columns=EXPECTED_RAW_COLUMNS)


@pytest.fixture
def synthetic_segmentation_df(synthetic_segmentation_raw_df: pd.DataFrame) -> pd.DataFrame:
    return normalize_column_names(synthetic_segmentation_raw_df)


def test_preprocessor_scales_only_numeric_and_uses_ohe_min_frequency(
    synthetic_segmentation_df: pd.DataFrame,
) -> None:
    preprocessor = build_segmentation_preprocessor()
    transformed = np.asarray(preprocessor.fit_transform(synthetic_segmentation_df), dtype=float)
    feature_names = list(preprocessor.get_feature_names_out())

    num_transformer = preprocessor.named_transformers_["num"]
    cat_transformer = preprocessor.named_transformers_["cat"]
    assert isinstance(num_transformer, StandardScaler)
    assert isinstance(cat_transformer, OneHotEncoder)
    assert cat_transformer.min_frequency == DEFAULT_MIN_FREQUENCY
    assert cat_transformer.handle_unknown == "infrequent_if_exist"
    assert cat_transformer.sparse_output is False

    # Numéricas estandarizadas (media ~ 0, desviación ~ 1)
    n_num = len(NUMERIC_SEGMENTATION_FEATURES)
    num_block = transformed[:, :n_num]
    assert np.allclose(num_block.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(num_block.std(axis=0), 1.0, atol=1e-7)

    # Categóricas estrictamente binarias {0, 1} (NUNCA escaladas con StandardScaler)
    cat_block = transformed[:, n_num:]
    assert set(np.unique(cat_block)).issubset({0.0, 1.0})

    # La categoría rara 'illiterate' (1/120 = 0.83% < 1%) debe haberse agrupado en infrequent
    assert any("infrequent_sklearn" in name for name in feature_names)
    assert not any("duration" in name for name in feature_names)
    assert not any(name.endswith("__y") for name in feature_names)


def test_preprocessor_blocks_duration_and_target_columns() -> None:
    with pytest.raises(ValueError, match="EX-ANTE"):
        build_segmentation_preprocessor(
            numeric_features=("age", "duration"),
            categorical_features=CATEGORICAL_SEGMENTATION_FEATURES,
        )

    with pytest.raises(ValueError, match="EX-ANTE"):
        build_segmentation_preprocessor(
            numeric_features=NUMERIC_SEGMENTATION_FEATURES,
            categorical_features=("job", "y"),
        )


def test_run_customer_segmentation_deterministic_ordered_and_non_mutating(
    synthetic_segmentation_df: pd.DataFrame,
) -> None:
    snapshot = synthetic_segmentation_df.copy(deep=True)

    res_a = run_customer_segmentation(
        synthetic_segmentation_df,
        k_range=(3, 4),
        random_state=42,
    )
    res_b = run_customer_segmentation(
        synthetic_segmentation_df,
        k_range=(3, 4),
        random_state=42,
    )

    pd.testing.assert_frame_equal(synthetic_segmentation_df, snapshot)
    assert np.array_equal(res_a["assignments"], res_b["assignments"])
    assert res_a["metadata"]["excluded_columns"] == ["duration", "y"]
    assert res_a["metadata"]["selected_k"] in (3, 4)
    assert len(res_a["k_evaluations"]) == 2

    segments = res_a["segments"]
    assert len(segments) == res_a["metadata"]["selected_k"]
    assert [seg["segment_id"] for seg in segments] == list(range(1, len(segments) + 1))

    # Orden descendente por tasa de conversión
    rates = [seg["conversion_rate_pct"] for seg in segments]
    assert rates == sorted(rates, reverse=True)

    # Suma de tamaños y cuotas consistente
    assert sum(seg["size"] for seg in segments) == len(synthetic_segmentation_df)
    assert sum(seg["share_pct"] for seg in segments) == pytest.approx(100.0, abs=0.05)
    assert sum(seg["conversions"] for seg in segments) == res_a["metadata"]["total_conversions"]

    # Etiquetas de negocio únicas en español
    labels = [seg["label"] for seg in segments]
    assert len(labels) == len(set(labels))
    assert all(isinstance(lbl, str) and len(lbl) > 0 for lbl in labels)


def test_run_customer_segmentation_supports_fixed_k_and_rejects_too_few_rows(
    synthetic_segmentation_df: pd.DataFrame,
) -> None:
    res = run_customer_segmentation(synthetic_segmentation_df, n_clusters=3)
    assert res["metadata"]["selected_k"] == 3
    assert len(res["segments"]) == 3

    tiny_df = synthetic_segmentation_df.iloc[:2].copy()
    with pytest.raises(ValueError, match="al menos 3 registros"):
        run_customer_segmentation(tiny_df)


def test_segmentation_cli_main_generates_png_and_supports_skip_figure(
    synthetic_segmentation_raw_df: pd.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = tmp_path / "synthetic_segment.csv"
    output_dir = tmp_path / "figures"
    synthetic_segmentation_raw_df.to_csv(csv_path, sep=";", index=False)

    exit_code = main(["--path", str(csv_path), "--k", "3", "--output-dir", str(output_dir)])
    stdout = capsys.readouterr().out

    assert exit_code == 0
    assert "Segmentación EX-ANTE de Clientes (K-Means)" in stdout
    assert "StandardScaler (solo variables numéricas)" in stdout
    assert "min_frequency=0.01" in stdout
    assert "PROYECCIÓN PCA 2D EX-ANTE" in stdout
    fig_path = output_dir / FIGURE_EX_ANTE_SEGMENTATION
    assert fig_path.is_file()
    assert fig_path.read_bytes().startswith(PNG_MAGIC_HEADER)
    pca_fig_path = output_dir / FIGURE_EX_ANTE_PCA
    assert pca_fig_path.is_file()
    assert pca_fig_path.read_bytes().startswith(PNG_MAGIC_HEADER)

    # Con --skip-figure no debe crear el directorio ni la figura
    skipped_dir = tmp_path / "skipped_figures"
    exit_skip = main(
        [
            "--path",
            str(csv_path),
            "--k",
            "3",
            "--output-dir",
            str(skipped_dir),
            "--skip-figure",
        ]
    )
    out_skip = capsys.readouterr().out
    assert exit_skip == 0
    assert not skipped_dir.exists()
    assert "Figura generada:" not in out_skip
    assert "Figura PCA generada:" not in out_skip
    assert format_segmentation_report(
        run_customer_segmentation(
            normalize_column_names(synthetic_segmentation_raw_df), n_clusters=3
        )
    )


def test_pca_explained_variance_loadings_and_determinism(
    synthetic_segmentation_df: pd.DataFrame,
) -> None:
    res_a = run_customer_segmentation(
        synthetic_segmentation_df,
        k_range=(3, 4),
        random_state=42,
    )
    res_b = run_customer_segmentation(
        synthetic_segmentation_df,
        k_range=(3, 4),
        random_state=42,
    )

    pca_a = res_a["pca"]
    pca_b = res_b["pca"]

    assert pca_a["n_components"] == 2
    ratios = pca_a["explained_variance_ratio"]
    assert 0.0 < ratios["pc1"] <= 1.0
    assert 0.0 < ratios["pc2"] <= 1.0
    assert 0.0 < ratios["cumulative"] <= 1.0
    assert ratios["pc1"] + ratios["pc2"] == pytest.approx(ratios["cumulative"], abs=1e-12)

    pct = pca_a["explained_variance_pct"]
    assert pct["pc1"] == pytest.approx(ratios["pc1"] * 100.0, abs=0.01)
    assert pct["pc2"] == pytest.approx(ratios["pc2"] * 100.0, abs=0.01)
    assert pct["cumulative"] == pytest.approx(ratios["cumulative"] * 100.0, abs=0.01)

    for axis in ("pc1", "pc2"):
        loadings = pca_a["top_loadings"][axis]
        assert len(loadings) == DEFAULT_PCA_TOP_LOADINGS
        abs_weights = [item["abs_loading"] for item in loadings]
        assert abs_weights == sorted(abs_weights, reverse=True)
        for item in loadings:
            assert "duration" not in item["feature"]
            assert not item["feature"].endswith("__y")
            assert isinstance(item["business_label"], str) and len(item["business_label"]) > 0

    assert pca_a["coordinates"].shape == (len(synthetic_segmentation_df), 2)
    assert len(pca_a["centroids"]) == res_a["metadata"]["selected_k"]

    # Determinismo estricto con el mismo random_state
    assert np.array_equal(pca_a["coordinates"], pca_b["coordinates"])
    assert pca_a["explained_variance_ratio"] == pca_b["explained_variance_ratio"]
    assert pca_a["top_loadings"] == pca_b["top_loadings"]
    assert pca_a["centroids"] == pca_b["centroids"]


def test_pca_coordinates_invariant_to_duration_and_target_perturbation(
    synthetic_segmentation_df: pd.DataFrame,
) -> None:
    baseline = run_customer_segmentation(
        synthetic_segmentation_df,
        n_clusters=3,
        random_state=42,
    )

    perturbed_df = synthetic_segmentation_df.copy(deep=True)
    perturbed_df["duration"] = perturbed_df["duration"] * 17 + 999
    perturbed_df["y"] = np.where(perturbed_df["y"].eq("yes"), "no", "yes")

    perturbed = run_customer_segmentation(
        perturbed_df,
        n_clusters=3,
        random_state=42,
    )

    assert np.allclose(
        baseline["pca"]["coordinates"],
        perturbed["pca"]["coordinates"],
        atol=1e-12,
    )
    assert (
        baseline["pca"]["explained_variance_ratio"] == perturbed["pca"]["explained_variance_ratio"]
    )
    assert baseline["pca"]["top_loadings"] == perturbed["pca"]["top_loadings"]


def test_plot_ex_ante_pca_projection_generates_png_in_tmp_path(
    synthetic_segmentation_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    segmentation = run_customer_segmentation(
        synthetic_segmentation_df,
        n_clusters=3,
        random_state=42,
    )
    output_path = tmp_path / FIGURE_EX_ANTE_PCA

    generated_path = plot_ex_ante_pca_projection(segmentation, output_path=output_path)
    assert generated_path == output_path
    assert generated_path.is_file()
    assert generated_path.read_bytes().startswith(PNG_MAGIC_HEADER)

    # También debe generar figura válida cuando se activa el muestreo determinista (n > límite)
    sampled_path = tmp_path / "sampled_pca.png"
    generated_sampled = plot_ex_ante_pca_projection(
        segmentation,
        output_path=sampled_path,
        max_sample_size=50,
    )
    assert generated_sampled.is_file()
    assert generated_sampled.read_bytes().startswith(PNG_MAGIC_HEADER)

    # Manejo defensivo sin datos PCA
    empty_path = tmp_path / "empty_pca.png"
    generated_empty = plot_ex_ante_pca_projection(
        {"metadata": {}, "segments": [], "pca": None},
        output_path=empty_path,
    )
    assert generated_empty.is_file()
    assert generated_empty.read_bytes().startswith(PNG_MAGIC_HEADER)
