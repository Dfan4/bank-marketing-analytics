"""Pruebas unitarias sintéticas (offline) para estadística inferencial EX-ANTE."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bank_marketing.analysis.stats import (
    apply_holm_bonferroni,
    compare_two_proportions,
    compute_wilson_ci,
    format_stats_report,
    main,
    run_chi_square_test,
    run_inferential_stats,
    run_mann_whitney_test,
)
from bank_marketing.data.audit import EXPECTED_RAW_COLUMNS, normalize_column_names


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
        "duration": 200,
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
    """Dataset sintético balanceado con señales claras EX-ANTE para pruebas inferenciales."""
    rows: list[dict[str, object]] = []
    # Grupo 1: móvil, euríbor bajo, éxito previo -> alta conversión
    for idx in range(20):
        rows.append(
            _make_row(
                age=32 + (idx % 6),
                job="student" if idx % 2 == 0 else "admin.",
                marital="single",
                education="university.degree",
                default="no",
                housing="yes",
                loan="no",
                contact="cellular",
                month="mar",
                day_of_week="thu",
                duration=450,
                campaign=1,
                pdays=6,
                previous=2,
                poutcome="success",
                emp_var_rate=-1.8,
                euribor3m=0.82,
                nr_employed=5008.7,
                y="yes" if idx < 16 else "no",
            )
        )
    # Fix dotted raw column names used above
    for r in rows:
        r["emp.var.rate"] = -1.8
        r["nr.employed"] = 5008.7
        r.pop("emp_var_rate", None)
        r.pop("nr_employed", None)

    # Grupo 2: fijo, euríbor alto, fatiga alta, sin dato impago -> baja conversión
    for idx in range(20):
        rows.append(
            _make_row(
                age=48 + (idx % 7),
                job="blue-collar" if idx % 2 == 0 else "retired",
                marital="married",
                education="basic.9y",
                default="unknown",
                housing="unknown" if idx < 4 else "no",
                loan="unknown" if idx < 4 else "yes",
                contact="telephone",
                month="may",
                day_of_week="mon",
                duration=120,
                campaign=7,
                pdays=999,
                previous=0,
                poutcome="nonexistent",
                euribor3m=4.86,
                y="yes" if idx < 2 else "no",
            )
        )

    return pd.DataFrame(rows, columns=EXPECTED_RAW_COLUMNS)


@pytest.fixture
def synthetic_df(synthetic_raw_df: pd.DataFrame) -> pd.DataFrame:
    return normalize_column_names(synthetic_raw_df)


def test_compute_wilson_ci_bounds_and_edge_cases() -> None:
    ci = compute_wilson_ci(50, 100, confidence=0.95)
    assert ci["rate_pct"] == 50.0
    assert 39.0 < ci["ci_low_pct"] < 41.0
    assert 59.0 < ci["ci_high_pct"] < 61.0

    ci_zero = compute_wilson_ci(0, 100)
    assert ci_zero["rate_pct"] == 0.0
    assert ci_zero["ci_low_pct"] == 0.0
    assert ci_zero["ci_high_pct"] > 0.0

    ci_full = compute_wilson_ci(100, 100)
    assert ci_full["rate_pct"] == 100.0
    assert ci_full["ci_high_pct"] == 100.0
    assert ci_full["ci_low_pct"] < 100.0

    ci_empty = compute_wilson_ci(0, 0)
    assert ci_empty == {"rate_pct": 0.0, "ci_low_pct": 0.0, "ci_high_pct": 0.0}

    with pytest.raises(ValueError, match="successes"):
        compute_wilson_ci(10, 5)
    with pytest.raises(ValueError, match="confidence"):
        compute_wilson_ci(1, 5, confidence=1.0)


def test_apply_holm_bonferroni_monotonic_and_clamped() -> None:
    assert apply_holm_bonferroni([]) == []

    adjusted = apply_holm_bonferroni([0.04, 0.001, 0.03, 0.5])
    # Orden: 0.001*4=0.004, 0.03*3=0.09, 0.04*2=0.08 -> max(0.09,0.08)=0.09, 0.5*1=0.5
    assert adjusted == pytest.approx([0.09, 0.004, 0.09, 0.5])
    assert all(0.0 <= p <= 1.0 for p in adjusted)


def test_compare_two_proportions_detects_difference_and_handles_empty() -> None:
    res = compare_two_proportions(
        80,
        100,
        20,
        100,
        contrast_name="Canal",
        label_a="Móvil",
        label_b="Fijo",
    )
    assert res["diff_pp"] == 60.0
    assert res["relative_lift"] == 4.0
    assert res["is_significant"] is True
    assert res["p_value"] < 0.001

    empty_res = compare_two_proportions(
        0,
        0,
        5,
        10,
        contrast_name="Vacío",
        label_a="A",
        label_b="B",
    )
    assert empty_res["is_significant"] is False
    assert empty_res["relative_lift"] is None


def test_anti_leakage_blocks_duration_in_chi_square_and_mann_whitney(
    synthetic_df: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="anti-data-leakage"):
        run_chi_square_test(synthetic_df, synthetic_df["duration"], feature_name="duration")

    with pytest.raises(ValueError, match="anti-data-leakage"):
        run_mann_whitney_test(synthetic_df, "duration")


def test_chi_square_and_mann_whitney_detect_expected_effects(
    synthetic_df: pd.DataFrame,
) -> None:
    chi_res = run_chi_square_test(synthetic_df, synthetic_df["contact"], feature_name="contact")
    assert chi_res["is_significant"] is True
    assert 0.5 < chi_res["cramers_v"] <= 1.0
    assert chi_res["effect_size"] == "fuerte"

    mw_res = run_mann_whitney_test(synthetic_df, "euribor3m")
    assert mw_res["is_significant"] is True
    # Euríbor más bajo en 'yes' -> rank-biserial negativo
    assert mw_res["rank_biserial_r"] < -0.5
    assert mw_res["median_yes"] < mw_res["median_no"]


def test_run_inferential_stats_does_not_mutate_and_supports_credit_default(
    synthetic_df: pd.DataFrame,
) -> None:
    snapshot = synthetic_df.copy(deep=True)
    result = run_inferential_stats(synthetic_df)

    pd.testing.assert_frame_equal(synthetic_df, snapshot)
    assert result["metadata"]["excluded_leakage_columns"] == ["duration"]
    assert result["metadata"]["multiple_testing_correction"] == "Holm-Bonferroni"
    assert result["global_conversion"]["calls"] == 40
    assert result["global_conversion"]["conversions"] == 18
    assert len(result["key_contrasts"]) == 6
    assert len(result["categorical_tests"]) == 13
    assert len(result["numeric_tests"]) == 8
    assert all(row["feature"] != "duration" for row in result["numeric_tests"])

    # También debe funcionar si la columna viene renombrada como 'credit_default'
    renamed_df = synthetic_df.rename(columns={"default": "credit_default"})
    renamed_res = run_inferential_stats(renamed_df)
    assert renamed_res["global_conversion"] == result["global_conversion"]


def test_run_inferential_stats_handles_empty_dataframe() -> None:
    empty_df = normalize_column_names(pd.DataFrame(columns=EXPECTED_RAW_COLUMNS))
    result = run_inferential_stats(empty_df)

    assert result["global_conversion"]["calls"] == 0
    assert all(not row["is_significant"] for row in result["key_contrasts"])
    assert all(not row["is_significant"] for row in result["categorical_tests"])
    assert all(not row["is_significant"] for row in result["numeric_tests"])


def test_stats_cli_main_and_report_formatting(
    synthetic_raw_df: pd.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = tmp_path / "synthetic_stats.csv"
    synthetic_raw_df.to_csv(csv_path, sep=";", index=False)

    exit_code = main(["--path", str(csv_path), "--alpha", "0.05"])
    stdout = capsys.readouterr().out

    assert exit_code == 0
    assert "Estadística Inferencial EX-ANTE" in stdout
    assert "CONTRASTES CLAVE DE NEGOCIO" in stdout
    assert "ASOCIACIÓN CATEGÓRICA EX-ANTE" in stdout
    assert "DISTRIBUCIONES NUMÉRICAS EX-ANTE" in stdout
    assert "Holm-Bonferroni" in stdout
    assert format_stats_report(run_inferential_stats(normalize_column_names(synthetic_raw_df)))
