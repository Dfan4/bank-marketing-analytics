"""Pruebas unitarias para el módulo de ingesta y auditoría de calidad de datos."""

from pathlib import Path

import pandas as pd
import pytest

from bank_marketing.data.audit import (
    EXPECTED_RAW_COLUMNS,
    compute_pdays_sentinel_stats,
    compute_target_distribution,
    count_exact_duplicates,
    count_real_nulls,
    count_unknown_values,
    format_audit_report,
    load_raw_data,
    main,
    normalize_column_names,
    run_quality_audit,
    validate_columns,
)


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """DataFrame sintético en memoria con el esquema completo de 21 columnas."""
    base_row = {
        "age": 56,
        "job": "housemaid",
        "marital": "married",
        "education": "basic.4y",
        "default": "no",
        "housing": "no",
        "loan": "no",
        "contact": "telephone",
        "month": "may",
        "day_of_week": "mon",
        "duration": 261,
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
    rows = [
        base_row.copy(),
        base_row.copy(),  # Duplicado exacto de la fila 0
        {
            "age": 40,
            "job": "unknown",
            "marital": "single",
            "education": None,
            "default": "unknown",
            "housing": "yes",
            "loan": "no",
            "contact": "cellular",
            "month": "jun",
            "day_of_week": "tue",
            "duration": 180,
            "campaign": 2,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": 1.4,
            "cons.price.idx": 94.465,
            "cons.conf.idx": -41.8,
            "euribor3m": 4.961,
            "nr.employed": 5228.1,
            "y": "yes",
        },
        {
            "age": 35,
            "job": "admin.",
            "marital": "married",
            "education": "university.degree",
            "default": "unknown",
            "housing": "yes",
            "loan": "yes",
            "contact": "cellular",
            "month": "jul",
            "day_of_week": "wed",
            "duration": 320,
            "campaign": 1,
            "pdays": 6,
            "previous": 1,
            "poutcome": "success",
            "emp.var.rate": -1.8,
            "cons.price.idx": 92.893,
            "cons.conf.idx": -46.2,
            "euribor3m": 1.299,
            "nr.employed": 5099.1,
            "y": "yes",
        },
        {
            "age": 45,
            "job": "services",
            "marital": "divorced",
            "education": "high.school",
            "default": "no",
            "housing": "no",
            "loan": None,
            "contact": "telephone",
            "month": "aug",
            "day_of_week": "thu",
            "duration": 120,
            "campaign": 3,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": 1.4,
            "cons.price.idx": 93.444,
            "cons.conf.idx": -36.1,
            "euribor3m": 4.965,
            "nr.employed": 5228.1,
            "y": "no",
        },
    ]
    return pd.DataFrame(rows, columns=EXPECTED_RAW_COLUMNS)


def test_load_raw_data_valid_csv(
    tmp_path: Path, sample_raw_df: pd.DataFrame
) -> None:
    csv_path = tmp_path / "synthetic_bank.csv"
    sample_raw_df.to_csv(csv_path, sep=";", index=False)

    loaded = load_raw_data(csv_path)

    assert loaded.shape == (5, 21)
    assert tuple(loaded.columns) == EXPECTED_RAW_COLUMNS


def test_load_raw_data_raises_when_file_missing(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError):
        load_raw_data(missing_path)


def test_load_raw_data_raises_on_wrong_separator(
    tmp_path: Path, sample_raw_df: pd.DataFrame
) -> None:
    csv_path = tmp_path / "comma_separated.csv"
    sample_raw_df.to_csv(csv_path, sep=",", index=False)

    with pytest.raises(ValueError, match="Esquema de columnas inválido"):
        load_raw_data(csv_path)


def test_validate_columns_detects_missing_and_unexpected() -> None:
    incomplete_cols = [col for col in EXPECTED_RAW_COLUMNS if col != "y"]
    with pytest.raises(ValueError, match="faltan columnas"):
        validate_columns(incomplete_cols)

    extra_cols = [*EXPECTED_RAW_COLUMNS, "extra_col"]
    with pytest.raises(ValueError, match="columnas inesperadas"):
        validate_columns(extra_cols)


def test_normalize_column_names_replaces_dots_without_mutating(
    sample_raw_df: pd.DataFrame,
) -> None:
    original_columns = list(sample_raw_df.columns)

    normalized = normalize_column_names(sample_raw_df)

    assert list(sample_raw_df.columns) == original_columns
    assert all("." not in col for col in normalized.columns)
    for expected_col in (
        "emp_var_rate",
        "cons_price_idx",
        "cons_conf_idx",
        "nr_employed",
    ):
        assert expected_col in normalized.columns


def test_quality_audit_helpers_and_full_report(sample_raw_df: pd.DataFrame) -> None:
    df = normalize_column_names(sample_raw_df)

    assert count_exact_duplicates(df) == {"count": 1, "pct": 20.0}

    real_nulls = count_real_nulls(df)
    assert real_nulls["education"] == 1
    assert real_nulls["loan"] == 1
    assert sum(real_nulls.values()) == 2

    unknowns = count_unknown_values(df)
    assert unknowns["job"] == 1
    assert unknowns["default"] == 2
    assert unknowns["age"] == 0
    assert sum(unknowns.values()) == 3

    assert compute_pdays_sentinel_stats(df) == {"count": 4, "pct": 80.0}

    target = compute_target_distribution(df)
    assert target["counts"] == {"no": 3, "yes": 2}
    assert target["positive_count"] == 2
    assert target["conversion_rate"] == 0.4
    assert target["conversion_rate_pct"] == 40.0

    audit = run_quality_audit(df)
    assert audit["shape"] == {"rows": 5, "columns": 21}
    assert audit["exact_duplicates"] == {"count": 1, "pct": 20.0}
    assert audit["real_nulls"]["total"] == 2
    assert audit["disguised_nulls"]["unknown_total"] == 3
    assert audit["disguised_nulls"]["pdays_999"] == {"count": 4, "pct": 80.0}
    assert audit["target_distribution"]["conversion_rate_pct"] == 40.0


def test_run_quality_audit_handles_empty_dataframe() -> None:
    empty_df = normalize_column_names(pd.DataFrame(columns=EXPECTED_RAW_COLUMNS))

    audit = run_quality_audit(empty_df)

    assert audit["shape"] == {"rows": 0, "columns": 21}
    assert audit["exact_duplicates"] == {"count": 0, "pct": 0.0}
    assert audit["real_nulls"]["total"] == 0
    assert audit["disguised_nulls"]["unknown_total"] == 0
    assert audit["disguised_nulls"]["pdays_999"] == {"count": 0, "pct": 0.0}
    assert audit["target_distribution"]["conversion_rate_pct"] == 0.0


def test_missing_required_columns_for_specific_metrics_raise_value_error() -> None:
    df_without_required = pd.DataFrame({"age": [30, 40]})

    with pytest.raises(ValueError, match="pdays"):
        compute_pdays_sentinel_stats(df_without_required)

    with pytest.raises(ValueError, match="objetivo"):
        compute_target_distribution(df_without_required)


def test_cli_main_prints_formatted_audit_report(
    tmp_path: Path,
    sample_raw_df: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = tmp_path / "synthetic_bank.csv"
    sample_raw_df.to_csv(csv_path, sep=";", index=False)

    exit_code = main(["--path", str(csv_path)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Dimensiones: 5 filas x 21 columnas" in output
    assert "Duplicados exactos: 1 (20.00%)" in output
    assert "pdays == 999 (sin contacto previo): 4 (80.00%)" in output
    assert "Tasa de conversión (y == 'yes'): 40.00%" in output
    assert format_audit_report(run_quality_audit(normalize_column_names(sample_raw_df)))
