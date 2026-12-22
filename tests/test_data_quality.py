"""Pruebas unitarias offline para los quality gates fail-fast de Bank Marketing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from bank_marketing.config import RAW_CSV_SEPARATOR
from bank_marketing.data.audit import EXPECTED_RAW_COLUMNS
from bank_marketing.data.quality import (
    DataQualityError,
    evaluate_quality_gates,
    format_quality_gate_report,
    run_quality_gates,
    validate_input_file,
)


def _make_valid_row(**overrides: Any) -> dict[str, Any]:
    """Construye una fila sintética válida conforme al contrato del dataset real."""
    row: dict[str, Any] = {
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


def _build_valid_raw_df() -> pd.DataFrame:
    """Dataset sintético que cubre bordes reales del CSV (age=17/98, duration=0, unknown, duplicados)."""
    duplicate_row = _make_valid_row(
        age=17,
        job="student",
        marital="single",
        education="unknown",
        default="unknown",
        housing="unknown",
        loan="unknown",
        duration=0,
        pdays=999,
        emp_var_rate=-3.4,
        y="yes",
    )
    # Corregir clave macro a nombre crudo con punto
    duplicate_row.pop("emp_var_rate")
    duplicate_row["emp.var.rate"] = -3.4
    duplicate_row["cons.price.idx"] = 92.201
    duplicate_row["cons.conf.idx"] = -50.8
    duplicate_row["euribor3m"] = 0.634
    duplicate_row["nr.employed"] = 4963.6

    rows = [
        duplicate_row,
        dict(duplicate_row),  # Duplicado exacto (informativo, NO bloqueante)
        _make_valid_row(
            age=98,
            job="retired",
            marital="divorced",
            education="high.school",
            default="yes",
            contact="telephone",
            month="dec",
            day_of_week="fri",
            duration=4918,
            campaign=56,
            pdays=0,
            previous=7,
            poutcome="success",
            y="no",
        ),
    ]
    return pd.DataFrame(rows, columns=EXPECTED_RAW_COLUMNS)


def test_run_quality_gates_passes_valid_csv_and_emits_non_blocking_warnings(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "valid_bank.csv"
    df_raw = _build_valid_raw_df()
    df_raw.to_csv(csv_path, sep=RAW_CSV_SEPARATOR, index=False)

    normalized_df, report = run_quality_gates(csv_path)

    assert report.passed is True
    assert report.blocking_errors == ()
    assert report.rows == 3
    assert report.columns == 21
    assert len(normalized_df) == 3
    assert "emp_var_rate" in normalized_df.columns

    # Duplicados exactos y 'unknown' se reportan como avisos informativos, sin bloquear
    assert len(report.warnings) == 2
    assert any("Duplicados exactos" in w for w in report.warnings)
    assert any("unknown" in w for w in report.warnings)
    assert report.metrics["exact_duplicates_count"] == 1
    assert report.metrics["unknown_total"] > 0
    assert report.metrics["real_nulls_total"] == 0

    rendered = format_quality_gate_report(report)
    assert "APROBADO" in rendered
    assert "Errores bloqueantes: 0" in rendered


def test_validate_input_file_rejects_missing_and_zero_byte_files(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.csv"
    with pytest.raises(DataQualityError, match="archivo inexistente"):
        validate_input_file(missing)

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(DataQualityError, match="archivo vacío"):
        validate_input_file(empty_file)


def test_run_quality_gates_rejects_header_only_csv(tmp_path: Path) -> None:
    header_only = tmp_path / "header_only.csv"
    pd.DataFrame(columns=EXPECTED_RAW_COLUMNS).to_csv(
        header_only, sep=RAW_CSV_SEPARATOR, index=False
    )

    with pytest.raises(DataQualityError, match="no contiene filas") as exc_info:
        run_quality_gates(header_only)

    assert exc_info.value.report is not None
    assert exc_info.value.report.passed is False


def test_run_quality_gates_rejects_missing_column_and_wrong_separator(
    tmp_path: Path,
) -> None:
    df_missing = _build_valid_raw_df().drop(columns=["euribor3m"])
    missing_csv = tmp_path / "missing_col.csv"
    df_missing.to_csv(missing_csv, sep=RAW_CSV_SEPARATOR, index=False)

    with pytest.raises(DataQualityError, match="faltan columnas"):
        run_quality_gates(missing_csv)

    comma_csv = tmp_path / "comma.csv"
    _build_valid_raw_df().to_csv(comma_csv, sep=",", index=False)
    with pytest.raises(DataQualityError, match="Esquema de columnas inválido"):
        run_quality_gates(comma_csv)


@pytest.mark.parametrize(
    ("column", "bad_value", "expected_match"),
    [
        ("age", 15, "age"),
        ("age", 121, "age"),
        ("age", "cuarenta", "age"),
        ("age", 30.5, "decimales no enteros"),
        ("y", "maybe", "'y'"),
        ("y", None, "Nulos reales"),
        ("campaign", 0, "campaign"),
        ("pdays", 1000, "pdays"),
        ("duration", -1, "duration"),
        ("euribor3m", 45.0, "euribor3m"),
        ("euribor3m", float("inf"), "euribor3m"),
        ("cons.price.idx", 0.0, "cons_price_idx"),
        ("nr.employed", -100.0, "nr_employed"),
        ("job", "astronaut", "'job'"),
        ("education", None, "Nulos reales"),
    ],
)
def test_run_quality_gates_rejects_corrupt_values_from_csv(
    tmp_path: Path,
    column: str,
    bad_value: Any,
    expected_match: str,
) -> None:
    df = _build_valid_raw_df()
    df[column] = df[column].astype(object)
    df.loc[0, column] = bad_value

    corrupt_csv = tmp_path / f"corrupt_{column.replace('.', '_')}.csv"
    df.to_csv(corrupt_csv, sep=RAW_CSV_SEPARATOR, index=False)

    with pytest.raises(DataQualityError, match=expected_match):
        run_quality_gates(corrupt_csv)


def test_evaluate_quality_gates_does_not_mutate_input_dataframe() -> None:
    df = _build_valid_raw_df()
    snapshot = df.copy(deep=True)

    report = evaluate_quality_gates(df)

    assert report.passed is True
    pd.testing.assert_frame_equal(df, snapshot)
