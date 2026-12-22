"""Pruebas unitarias sintéticas para el módulo de visualizaciones ejecutivas."""

from pathlib import Path

import matplotlib
import pandas as pd
import pytest

from bank_marketing.analysis.segmentation import run_customer_segmentation
from bank_marketing.analysis.visualizations import (
    generate_executive_figures,
    main,
    plot_ex_ante_customer_segmentation,
)
from bank_marketing.config import (
    FIGURE_EX_ANTE_CHANNEL_FATIGUE,
    FIGURE_EX_ANTE_MACRO_RISK,
    FIGURE_EX_ANTE_SEGMENTATION,
    FIGURE_EX_POST_DURATION_COST,
)
from bank_marketing.data.audit import EXPECTED_RAW_COLUMNS, normalize_column_names

PNG_MAGIC_HEADER = b"\x89PNG\r\n\x1a\n"

EXPECTED_FIGURE_FILENAMES = (
    FIGURE_EX_ANTE_CHANNEL_FATIGUE,
    FIGURE_EX_ANTE_MACRO_RISK,
    FIGURE_EX_POST_DURATION_COST,
)


def _make_row(**overrides: object) -> dict[str, object]:
    """Construye una fila base válida con el esquema completo de 21 columnas."""
    row: dict[str, object] = {
        "age": 42,
        "job": "admin.",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "day_of_week": "mon",
        "duration": 180,
        "campaign": 1,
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
def synthetic_raw_df() -> pd.DataFrame:
    """DataFrame sintético en memoria que cubre todos los bloques EX-ANTE y EX-POST."""
    rows = [
        _make_row(
            contact="cellular",
            campaign=1,
            euribor3m=0.72,
            default="no",
            duration=480,
            y="yes",
        ),
        _make_row(
            contact="cellular",
            campaign=2,
            euribor3m=1.25,
            default="unknown",
            duration=620,
            y="yes",
        ),
        _make_row(
            contact="cellular",
            campaign=3,
            euribor3m=2.50,
            default="no",
            duration=210,
            y="no",
        ),
        _make_row(
            contact="cellular",
            campaign=4,
            euribor3m=4.85,
            default="unknown",
            duration=540,
            y="yes",
        ),
        _make_row(
            contact="telephone",
            campaign=5,
            euribor3m=4.90,
            default="yes",
            duration=120,
            y="no",
        ),
        _make_row(
            contact="telephone",
            campaign=6,
            euribor3m=0.85,
            default="no",
            duration=180,
            y="no",
        ),
        _make_row(
            contact="telephone",
            campaign=9,
            euribor3m=1.40,
            default="unknown",
            duration=90,
            y="no",
        ),
        _make_row(
            contact="cellular",
            campaign=1,
            euribor3m=0.95,
            default="no",
            duration=360,
            y="yes",
        ),
    ]
    return pd.DataFrame(rows, columns=EXPECTED_RAW_COLUMNS)


@pytest.fixture
def synthetic_df(synthetic_raw_df: pd.DataFrame) -> pd.DataFrame:
    """Versión normalizada del dataset sintético en memoria."""
    return normalize_column_names(synthetic_raw_df)


def _assert_valid_png(path: Path) -> None:
    """Verifica que el archivo existe, no está vacío y tiene cabecera PNG válida."""
    assert path.is_file(), f"No se encontró la figura esperada: {path}"
    raw_bytes = path.read_bytes()
    assert len(raw_bytes) > 0, f"La figura generada está vacía: {path}"
    assert raw_bytes.startswith(PNG_MAGIC_HEADER), (
        f"El archivo no tiene cabecera PNG válida: {path}"
    )


def test_matplotlib_uses_non_interactive_agg_backend() -> None:
    assert matplotlib.get_backend().lower() == "agg"


def test_generate_executive_figures_creates_three_non_empty_pngs(
    synthetic_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    snapshot = synthetic_df.copy(deep=True)
    output_dir = tmp_path / "nested" / "figures"

    generated = generate_executive_figures(synthetic_df, output_dir=output_dir)

    pd.testing.assert_frame_equal(synthetic_df, snapshot)
    assert len(generated) == 3

    created_pngs = sorted(p.name for p in output_dir.glob("*.png"))
    assert created_pngs == sorted(EXPECTED_FIGURE_FILENAMES)

    for fig_path in generated.values():
        assert fig_path.parent == output_dir
        _assert_valid_png(fig_path)


def test_generate_executive_figures_handles_empty_dataframe(tmp_path: Path) -> None:
    empty_df = normalize_column_names(pd.DataFrame(columns=EXPECTED_RAW_COLUMNS))

    generated = generate_executive_figures(empty_df, output_dir=tmp_path)

    assert len(generated) == 3
    for filename in EXPECTED_FIGURE_FILENAMES:
        _assert_valid_png(tmp_path / filename)


def test_cli_main_generates_three_pngs_from_synthetic_csv(
    synthetic_raw_df: pd.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = tmp_path / "synthetic_bank.csv"
    output_dir = tmp_path / "cli_figures"
    synthetic_raw_df.to_csv(csv_path, sep=";", index=False)

    exit_code = main(["--path", str(csv_path), "--output-dir", str(output_dir)])
    stdout = capsys.readouterr().out

    assert exit_code == 0
    assert "Visualizaciones ejecutivas generadas" in stdout
    for filename in EXPECTED_FIGURE_FILENAMES:
        assert filename in stdout
        _assert_valid_png(output_dir / filename)


def test_plot_ex_ante_customer_segmentation_generates_valid_png(
    synthetic_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    segmentation = run_customer_segmentation(synthetic_df, n_clusters=3)
    output_path = tmp_path / FIGURE_EX_ANTE_SEGMENTATION

    result_path = plot_ex_ante_customer_segmentation(segmentation, output_path=output_path)

    assert result_path == output_path
    _assert_valid_png(result_path)


def test_plot_ex_ante_customer_segmentation_handles_empty_segments(tmp_path: Path) -> None:
    empty_segmentation = {
        "metadata": {
            "total_rows": 0,
            "total_conversions": 0,
            "global_conversion_rate_pct": 0.0,
            "selected_k": 0,
            "silhouette_score": 0.0,
        },
        "segments": [],
    }
    output_path = tmp_path / FIGURE_EX_ANTE_SEGMENTATION

    result_path = plot_ex_ante_customer_segmentation(empty_segmentation, output_path=output_path)

    assert result_path == output_path
    _assert_valid_png(result_path)
