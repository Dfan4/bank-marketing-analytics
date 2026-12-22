"""Pruebas unitarias para el módulo de Análisis Exploratorio de Negocio (EDA)."""

from pathlib import Path

import pandas as pd
import pytest

from bank_marketing.analysis.eda import (
    EX_POST_LEAKAGE_WARNING,
    analyze_conversion_by_campaign_fatigue,
    analyze_conversion_by_contact,
    analyze_conversion_by_default,
    analyze_conversion_by_euribor,
    analyze_conversion_by_job,
    analyze_conversion_by_month,
    analyze_conversion_by_poutcome,
    analyze_ex_post_duration_cost,
    assign_campaign_buckets,
    assign_euribor_buckets,
    check_housing_loan_unknown_intersection,
    compute_conversion_by_series,
    format_eda_report,
    main,
    run_business_eda,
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
            job="student",
            default="no",
            housing="unknown",
            loan="unknown",
            contact="cellular",
            month="dec",
            duration=360,
            campaign=1,
            poutcome="success",
            euribor3m=0.75,
            y="yes",
        ),
        _make_row(
            job="student",
            default="unknown",
            housing="yes",
            loan="no",
            contact="cellular",
            month="mar",
            duration=720,
            campaign=2,
            poutcome="success",
            euribor3m=1.0,
            y="yes",
        ),
        _make_row(
            job="retired",
            default="no",
            housing="no",
            loan="no",
            contact="cellular",
            month="oct",
            duration=180,
            campaign=3,
            poutcome="failure",
            euribor3m=1.999,
            y="no",
        ),
        _make_row(
            job="retired",
            default="unknown",
            housing="unknown",
            loan="unknown",
            contact="cellular",
            month="may",
            duration=540,
            campaign=4,
            poutcome="failure",
            euribor3m=2.0,
            y="yes",
        ),
        _make_row(
            job="blue-collar",
            default="yes",
            housing="no",
            loan="yes",
            contact="telephone",
            month="may",
            duration=120,
            campaign=5,
            poutcome="nonexistent",
            euribor3m=3.999,
            y="no",
        ),
        _make_row(
            job="unknown",
            default="no",
            housing="yes",
            loan="no",
            contact="telephone",
            month="oct",
            duration=240,
            campaign=6,
            poutcome="nonexistent",
            euribor3m=4.0,
            y="no",
        ),
        _make_row(
            job="unknown",
            default="no",
            housing="yes",
            loan="yes",
            contact="telephone",
            month="mar",
            duration=900,
            campaign=10,
            poutcome="nonexistent",
            euribor3m=4.95,
            y="yes",
        ),
        _make_row(
            job="blue-collar",
            default="unknown",
            housing="no",
            loan="no",
            contact="telephone",
            month="dec",
            duration=60,
            campaign=1,
            poutcome="nonexistent",
            euribor3m=0.999,
            y="no",
        ),
    ]
    return pd.DataFrame(rows, columns=EXPECTED_RAW_COLUMNS)


@pytest.fixture
def synthetic_df(synthetic_raw_df: pd.DataFrame) -> pd.DataFrame:
    """Versión normalizada (como tras normalize_column_names) del dataset sintético."""
    return normalize_column_names(synthetic_raw_df)


def test_housing_loan_unknown_intersection_exact_match(
    synthetic_df: pd.DataFrame,
) -> None:
    result = check_housing_loan_unknown_intersection(synthetic_df)

    assert result == {
        "housing_unknown_count": 2,
        "loan_unknown_count": 2,
        "both_unknown_count": 2,
        "only_housing_unknown_count": 0,
        "only_loan_unknown_count": 0,
        "both_unknown_pct": 25.0,
        "is_exact_match": True,
    }


def test_housing_loan_unknown_intersection_detects_mismatch() -> None:
    df = pd.DataFrame(
        {
            "housing": ["unknown", "unknown", "no", "yes"],
            "loan": ["unknown", "no", "unknown", "yes"],
        }
    )

    result = check_housing_loan_unknown_intersection(df)

    assert result["housing_unknown_count"] == 2
    assert result["loan_unknown_count"] == 2
    assert result["both_unknown_count"] == 1
    assert result["only_housing_unknown_count"] == 1
    assert result["only_loan_unknown_count"] == 1
    assert result["both_unknown_pct"] == 25.0
    assert result["is_exact_match"] is False


def test_ex_ante_by_contact(synthetic_df: pd.DataFrame) -> None:
    result = analyze_conversion_by_contact(synthetic_df)

    assert [row["segment"] for row in result] == ["cellular", "telephone"]
    assert result[0]["calls"] == 4
    assert result[0]["conversions"] == 3
    assert result[0]["conversion_rate_pct"] == 75.0
    assert result[1]["calls"] == 4
    assert result[1]["conversions"] == 1
    assert result[1]["conversion_rate_pct"] == 25.0


def test_ex_ante_by_month_follows_calendar_order(synthetic_df: pd.DataFrame) -> None:
    result = analyze_conversion_by_month(synthetic_df)

    assert [row["segment"] for row in result] == ["mar", "may", "oct", "dec"]
    by_month = {row["segment"]: row for row in result}
    assert by_month["mar"]["calls"] == 2
    assert by_month["mar"]["conversions"] == 2
    assert by_month["mar"]["conversion_rate_pct"] == 100.0
    assert by_month["oct"]["calls"] == 2
    assert by_month["oct"]["conversions"] == 0
    assert by_month["oct"]["conversion_rate_pct"] == 0.0


def test_ex_ante_by_job_sorted_by_conversion_rate_and_preserves_unknown(
    synthetic_df: pd.DataFrame,
) -> None:
    result = analyze_conversion_by_job(synthetic_df)

    assert [row["segment"] for row in result] == [
        "student",
        "retired",
        "unknown",
        "blue-collar",
    ]
    rates = {row["segment"]: row["conversion_rate_pct"] for row in result}
    assert rates == {
        "student": 100.0,
        "retired": 50.0,
        "unknown": 50.0,
        "blue-collar": 0.0,
    }


def test_ex_ante_by_default_fixed_order_and_preserves_unknown(
    synthetic_df: pd.DataFrame,
) -> None:
    result = analyze_conversion_by_default(synthetic_df)

    assert [row["segment"] for row in result] == ["no", "unknown", "yes"]
    by_default = {row["segment"]: row for row in result}
    assert by_default["no"]["calls"] == 4
    assert by_default["no"]["conversions"] == 2
    assert by_default["no"]["conversion_rate_pct"] == 50.0
    assert by_default["unknown"]["calls"] == 3
    assert by_default["unknown"]["conversions"] == 2
    assert by_default["unknown"]["conversion_rate_pct"] == 66.6667
    assert by_default["yes"]["calls"] == 1
    assert by_default["yes"]["conversions"] == 0
    assert by_default["yes"]["conversion_rate_pct"] == 0.0


def test_ex_ante_by_poutcome(synthetic_df: pd.DataFrame) -> None:
    result = analyze_conversion_by_poutcome(synthetic_df)

    assert [row["segment"] for row in result] == ["success", "failure", "nonexistent"]
    rates = {row["segment"]: row["conversion_rate_pct"] for row in result}
    assert rates == {"success": 100.0, "failure": 50.0, "nonexistent": 25.0}


def test_campaign_buckets_and_fatigue_analysis(synthetic_df: pd.DataFrame) -> None:
    buckets = assign_campaign_buckets(pd.Series([1, 2, 3, 4, 5, 6, 15]))
    assert list(buckets.astype(str)) == ["1", "2", "3", "4-5", "4-5", "6+", "6+"]

    result = analyze_conversion_by_campaign_fatigue(synthetic_df)
    assert [row["segment"] for row in result] == ["1", "2", "3", "4-5", "6+"]
    by_bucket = {row["segment"]: row for row in result}
    assert by_bucket["1"]["calls"] == 2
    assert by_bucket["1"]["conversions"] == 1
    assert by_bucket["4-5"]["calls"] == 2
    assert by_bucket["4-5"]["conversions"] == 1
    assert by_bucket["6+"]["calls"] == 2
    assert by_bucket["6+"]["conversions"] == 1


def test_euribor_buckets_and_macro_analysis(synthetic_df: pd.DataFrame) -> None:
    buckets = assign_euribor_buckets(pd.Series([0.65, 0.999, 1.0, 1.999, 2.0, 3.999, 4.0, 5.0]))
    assert list(buckets.astype(str)) == [
        "< 1%",
        "< 1%",
        "1% - 2%",
        "1% - 2%",
        "2% - 4%",
        "2% - 4%",
        ">= 4%",
        ">= 4%",
    ]

    result = analyze_conversion_by_euribor(synthetic_df)
    assert [row["segment"] for row in result] == [
        "< 1%",
        "1% - 2%",
        "2% - 4%",
        ">= 4%",
    ]
    for row in result:
        assert row["calls"] == 2
        assert row["conversions"] == 1
        assert row["conversion_rate_pct"] == 50.0


def test_ex_post_duration_cost_by_outcome(synthetic_df: pd.DataFrame) -> None:
    # 'no' durations: [180, 120, 240, 60] -> sum=600s (0.1667h), mean=150.0, median=150.0
    # 'yes' durations: [360, 720, 540, 900] -> sum=2520s (0.7h), mean=630.0, median=630.0
    # total: 3120s (0.8667h)
    result = analyze_ex_post_duration_cost(synthetic_df)

    assert result["leakage_warning"] == EX_POST_LEAKAGE_WARNING
    assert result["total_duration_hours"] == round(3120 / 3600, 4)

    no_stats = result["duration_by_outcome"]["no"]
    assert no_stats["calls"] == 4
    assert no_stats["mean_seconds"] == 150.0
    assert no_stats["median_seconds"] == 150.0
    assert no_stats["total_hours"] == round(600 / 3600, 4)
    assert no_stats["hours_share_pct"] == round((600 / 3120) * 100, 4)

    yes_stats = result["duration_by_outcome"]["yes"]
    assert yes_stats["calls"] == 4
    assert yes_stats["mean_seconds"] == 630.0
    assert yes_stats["median_seconds"] == 630.0
    assert yes_stats["total_hours"] == round(2520 / 3600, 4)
    assert yes_stats["hours_share_pct"] == round((2520 / 3120) * 100, 4)


def test_run_business_eda_does_not_mutate_input_and_returns_expected_structure(
    synthetic_df: pd.DataFrame,
) -> None:
    snapshot = synthetic_df.copy(deep=True)

    eda = run_business_eda(synthetic_df)

    pd.testing.assert_frame_equal(synthetic_df, snapshot)
    assert set(eda.keys()) == {"summary", "quality_checks", "ex_ante", "ex_post"}
    assert eda["summary"] == {
        "total_calls": 8,
        "total_conversions": 4,
        "conversion_rate_pct": 50.0,
    }
    assert set(eda["ex_ante"].keys()) == {
        "by_contact",
        "by_month",
        "by_job",
        "by_default",
        "by_poutcome",
        "by_campaign_fatigue",
        "by_euribor3m",
    }


def test_run_business_eda_handles_empty_dataframe() -> None:
    empty_df = normalize_column_names(pd.DataFrame(columns=EXPECTED_RAW_COLUMNS))

    eda = run_business_eda(empty_df)

    assert eda["summary"] == {
        "total_calls": 0,
        "total_conversions": 0,
        "conversion_rate_pct": 0.0,
    }
    assert eda["quality_checks"]["housing_loan_unknown_intersection"]["is_exact_match"] is True
    for dimension_rows in eda["ex_ante"].values():
        assert dimension_rows == []
    assert eda["ex_post"]["total_duration_hours"] == 0.0
    assert eda["ex_post"]["duration_by_outcome"]["no"]["calls"] == 0
    assert eda["ex_post"]["duration_by_outcome"]["yes"]["calls"] == 0


def test_missing_columns_and_length_mismatch_raise_value_error() -> None:
    incomplete_df = pd.DataFrame({"age": [30, 40]})

    with pytest.raises(ValueError, match="housing, loan"):
        check_housing_loan_unknown_intersection(incomplete_df)

    with pytest.raises(ValueError, match="duration"):
        analyze_ex_post_duration_cost(incomplete_df)

    valid_small_df = pd.DataFrame({"y": ["yes", "no"]})
    with pytest.raises(ValueError, match="misma longitud"):
        compute_conversion_by_series(valid_small_df, pd.Series(["a"]))


def test_cli_main_and_report_format_with_synthetic_csv(
    tmp_path: Path,
    synthetic_raw_df: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = tmp_path / "synthetic_bank_eda.csv"
    synthetic_raw_df.to_csv(csv_path, sep=";", index=False)

    exit_code = main(["--path", str(csv_path)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert (
        "Resumen global: 8 llamadas | 4 conversiones (yes) | Tasa de conversión: 50.00%" in output
    )
    assert "VERIFICACIÓN DE CALIDAD CRUZADA" in output
    assert "Coincidencia exacta: SÍ (intersección exacta)" in output
    assert "BLOQUE EX-ANTE" in output
    assert "BLOQUE EX-POST" in output
    assert "ADVERTENCIA DE DATA LEAKAGE" in output
    assert format_eda_report(run_business_eda(normalize_column_names(synthetic_raw_df)))
