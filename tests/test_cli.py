"""Pruebas de integración offline para el orquestador CLI único y logging seguro."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pg8000.dbapi
import pytest

import bank_marketing.cli as cli
from bank_marketing.cli import (
    EXIT_OK,
    EXIT_QUALITY_GATE_ERROR,
    EXIT_STAGE_ERROR,
    main,
)
from bank_marketing.config import RAW_CSV_SEPARATOR
from bank_marketing.data.audit import EXPECTED_RAW_COLUMNS
import bank_marketing.db.connection as db_connection
from bank_marketing.db.connection import DatabaseConnectionError
from bank_marketing.logging_utils import PACKAGE_LOGGER_NAME, configure_logging

FAKE_PASSWORD_RAW = "Sup3r$ecret!Cli#2026"
FAKE_PASSWORD_ENCODED = "Sup3r%24ecret%21Cli%232026"
FAKE_DB_URL = (
    f"postgresql://analyst:{FAKE_PASSWORD_ENCODED}"
    "@ep-cli-test.eu-central-1.aws.neon.tech:5432/neondb?sslmode=require"
)


@pytest.fixture(autouse=True)
def isolate_offline_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Garantiza ejecución 100 % offline sin .env ni conexiones reales a Neon."""
    monkeypatch.setattr(db_connection, "ENV_FILE", tmp_path / "isolated.env")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    def _forbid_real_connect(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Prohibido abrir conexiones reales a PostgreSQL en pruebas offline.")

    monkeypatch.setattr(pg8000.dbapi, "connect", _forbid_real_connect)


def _write_valid_synthetic_csv(csv_path: Path) -> Path:
    """Crea un CSV sintético válido con 21 columnas en ``csv_path``."""
    base: dict[str, Any] = {
        "age": 38,
        "job": "admin.",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "day_of_week": "mon",
        "duration": 240,
        "campaign": 1,
        "pdays": 999,
        "previous": 0,
        "poutcome": "nonexistent",
        "emp.var.rate": 1.1,
        "cons.price.idx": 93.994,
        "cons.conf.idx": -36.4,
        "euribor3m": 4.857,
        "nr.employed": 5191.0,
        "y": "yes",
    }
    rows = [
        dict(base),
        {
            **base,
            "age": 52,
            "job": "retired",
            "default": "unknown",
            "housing": "unknown",
            "loan": "unknown",
            "contact": "telephone",
            "month": "oct",
            "duration": 90,
            "campaign": 3,
            "euribor3m": 0.85,
            "y": "no",
        },
        dict(base),  # Duplicado exacto informativo (no bloqueante)
    ]
    pd.DataFrame(rows, columns=EXPECTED_RAW_COLUMNS).to_csv(
        csv_path,
        sep=RAW_CSV_SEPARATOR,
        index=False,
    )
    return csv_path


# =============================================================================
# 1. Casos negativos de quality gates en `run` (fail-fast antes de tocar BD)
# =============================================================================


@pytest.mark.parametrize(
    "corruption_case",
    [
        "empty_file",
        "missing_column",
        "invalid_age_range",
        "invalid_age_text",
        "invalid_y",
    ],
)
def test_cli_run_aborts_on_corrupt_csv_without_touching_db(
    corruption_case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    corrupt_csv = tmp_path / f"{corruption_case}.csv"
    if corruption_case == "empty_file":
        corrupt_csv.write_text("", encoding="utf-8")
    else:
        valid_csv = _write_valid_synthetic_csv(tmp_path / "seed.csv")
        df = pd.read_csv(valid_csv, sep=RAW_CSV_SEPARATOR)
        if corruption_case == "missing_column":
            df = df.drop(columns=["euribor3m"])
        elif corruption_case == "invalid_age_range":
            df.loc[0, "age"] = 10
        elif corruption_case == "invalid_age_text":
            df["age"] = df["age"].astype(object)
            df.loc[0, "age"] = "not_a_number"
        elif corruption_case == "invalid_y":
            df.loc[0, "y"] = "maybe"
        df.to_csv(corrupt_csv, sep=RAW_CSV_SEPARATOR, index=False)

    invoked_stages: list[str] = []

    def _forbid_stage(name: str) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            invoked_stages.append(name)
            raise AssertionError(f"La etapa '{name}' no debe ejecutarse si falla el gate.")

        return _inner

    monkeypatch.setattr(cli, "run_business_eda", _forbid_stage("eda"))
    monkeypatch.setattr(cli, "generate_executive_figures", _forbid_stage("figures"))
    monkeypatch.setattr(cli, "check_connection", _forbid_stage("db_check"))
    monkeypatch.setattr(cli, "run_load_pipeline", _forbid_stage("db_load"))
    monkeypatch.setattr(cli, "run_analytics_pipeline", _forbid_stage("db_analytics"))

    with caplog.at_level(logging.INFO, logger=PACKAGE_LOGGER_NAME):
        exit_code = main(
            [
                "run",
                "--input",
                str(corrupt_csv),
                "--output-dir",
                str(tmp_path / "figures"),
            ]
        )

    assert exit_code == EXIT_QUALITY_GATE_ERROR
    assert exit_code != 0
    assert invoked_stages == []
    assert any("stage=quality_gates status=failed" in rec.message for rec in caplog.records)


# =============================================================================
# 2. Orquestador `run`: --dry-run (sin efectos en disco ni BD) y --skip-db
# =============================================================================


def test_cli_run_dry_run_has_no_disk_or_db_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    csv_path = _write_valid_synthetic_csv(tmp_path / "valid.csv")
    output_dir = tmp_path / "figures_should_remain_untouched"

    def _forbid_figures(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("En --dry-run no se deben generar ni sobrescribir figuras.")

    def _forbid_db_check(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("En --dry-run no se debe invocar check_connection.")

    monkeypatch.setattr(cli, "generate_executive_figures", _forbid_figures)
    monkeypatch.setattr(cli, "check_connection", _forbid_db_check)

    with caplog.at_level(logging.INFO, logger=PACKAGE_LOGGER_NAME):
        exit_code = main(
            [
                "run",
                "--input",
                str(csv_path),
                "--output-dir",
                str(output_dir),
                "--dry-run",
                "--log-level",
                "INFO",
            ]
        )

    assert exit_code == EXIT_OK
    assert not output_dir.exists()

    messages = [rec.message for rec in caplog.records]
    assert any("stage=quality_gates status=ok" in m for m in messages)
    assert any("stage=eda status=ok" in m for m in messages)
    assert any("stage=figures status=skipped" in m and "--dry-run" in m for m in messages)
    assert any("stage=db_check status=skipped" in m and "--dry-run" in m for m in messages)
    assert any("stage=db_load status=ok" in m and "mode=dry_run" in m for m in messages)
    assert any("stage=db_analytics status=ok" in m and "mode=dry_run" in m for m in messages)
    assert any("pipeline=ok" in m for m in messages)


def test_cli_run_skip_db_executes_only_local_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    csv_path = _write_valid_synthetic_csv(tmp_path / "valid.csv")
    output_dir = tmp_path / "local_figs"
    executed: list[str] = []

    def _fake_figures(df: pd.DataFrame, output_dir: Path | str = output_dir) -> dict[str, Path]:
        executed.append("figures")
        return {"fig1": Path(output_dir) / "dummy.png"}

    def _forbid_db(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Con --skip-db no debe ejecutarse ninguna etapa de BD.")

    monkeypatch.setattr(cli, "generate_executive_figures", _fake_figures)
    monkeypatch.setattr(cli, "check_connection", _forbid_db)
    monkeypatch.setattr(cli, "run_load_pipeline", _forbid_db)
    monkeypatch.setattr(cli, "run_analytics_pipeline", _forbid_db)

    with caplog.at_level(logging.INFO, logger=PACKAGE_LOGGER_NAME):
        exit_code = main(
            [
                "run",
                "--input",
                str(csv_path),
                "--output-dir",
                str(output_dir),
                "--skip-db",
            ]
        )

    assert exit_code == EXIT_OK
    assert executed == ["figures"]

    messages = [rec.message for rec in caplog.records]
    assert any("stage=figures status=ok" in m for m in messages)
    assert any("stage=db_check status=skipped" in m for m in messages)
    assert any("stage=db_load status=skipped" in m for m in messages)
    assert any("stage=db_analytics status=skipped" in m for m in messages)


# =============================================================================
# 3. Corte fail-fast cuando falla una etapa intermedia
# =============================================================================


def test_cli_run_fail_fast_stops_subsequent_stages_on_eda_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_valid_synthetic_csv(tmp_path / "valid.csv")
    called: list[str] = []

    def _failing_eda(df: pd.DataFrame) -> dict[str, Any]:
        called.append("eda")
        raise RuntimeError("fallo simulado en EDA")

    def _record_never(stage: str) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            called.append(stage)
            raise AssertionError(f"La etapa '{stage}' no debió ejecutarse tras fallo en EDA.")

        return _inner

    monkeypatch.setattr(cli, "run_business_eda", _failing_eda)
    monkeypatch.setattr(cli, "generate_executive_figures", _record_never("figures"))
    monkeypatch.setattr(cli, "check_connection", _record_never("db_check"))
    monkeypatch.setattr(cli, "run_load_pipeline", _record_never("db_load"))
    monkeypatch.setattr(cli, "run_analytics_pipeline", _record_never("db_analytics"))

    exit_code = main(["run", "--input", str(csv_path)])

    assert exit_code == EXIT_STAGE_ERROR
    assert called == ["eda"]


def test_cli_run_fail_fast_stops_analytics_when_db_load_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_valid_synthetic_csv(tmp_path / "valid.csv")
    called: list[str] = []

    def _fake_check(*args: Any, **kwargs: Any) -> dict[str, str]:
        called.append("db_check")
        return {"status": "ok", "database": "neondb", "version": "PostgreSQL 16"}

    def _failing_load(*args: Any, **kwargs: Any) -> dict[str, Any]:
        called.append("db_load")
        raise DatabaseConnectionError("fallo simulado en carga")

    def _forbid_analytics(*args: Any, **kwargs: Any) -> dict[str, Any]:
        called.append("db_analytics")
        raise AssertionError("db_analytics no debe ejecutarse si falla db_load.")

    monkeypatch.setattr(cli, "check_connection", _fake_check)
    monkeypatch.setattr(cli, "run_load_pipeline", _failing_load)
    monkeypatch.setattr(cli, "run_analytics_pipeline", _forbid_analytics)

    exit_code = main(["run", "--input", str(csv_path), "--skip-figures"])

    assert exit_code == EXIT_STAGE_ERROR
    assert called == ["db_check", "db_load"]


# =============================================================================
# 4. Sanitización de credenciales en errores de BD y en `caplog` / `stderr`
# =============================================================================


def test_cli_sanitizes_credentials_in_logs_and_stderr_on_db_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = _write_valid_synthetic_csv(tmp_path / "valid.csv")
    monkeypatch.setenv("DATABASE_URL", FAKE_DB_URL)

    def _leaky_check(*args: Any, **kwargs: Any) -> dict[str, str]:
        raise RuntimeError(
            f"connection error against {FAKE_DB_URL} with raw password={FAKE_PASSWORD_RAW}"
        )

    monkeypatch.setattr(cli, "check_connection", _leaky_check)

    with caplog.at_level(logging.INFO, logger=PACKAGE_LOGGER_NAME):
        exit_code = main(["run", "--input", str(csv_path), "--skip-figures"])

    captured = capsys.readouterr()
    combined_caplog = "\n".join(rec.getMessage() for rec in caplog.records)
    combined_streams = captured.out + "\n" + captured.err

    assert exit_code == EXIT_STAGE_ERROR
    for secret in (FAKE_PASSWORD_RAW, FAKE_PASSWORD_ENCODED, FAKE_DB_URL, "ep-cli-test"):
        assert secret not in combined_caplog
        assert secret not in combined_streams
    assert "***" in combined_caplog
    assert "***" in combined_streams


def test_sanitizing_filter_attached_to_package_logger_protects_caplog(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifica que incluso un log directo en `bank_marketing` queda saneado en `caplog`."""
    monkeypatch.setenv("DATABASE_URL", FAKE_DB_URL)
    pkg_logger = configure_logging("INFO")

    with caplog.at_level(logging.INFO, logger=PACKAGE_LOGGER_NAME):
        pkg_logger.error(
            "Fallo conectando a %s con clave %s",
            FAKE_DB_URL,
            FAKE_PASSWORD_RAW,
        )

    logged = "\n".join(rec.getMessage() for rec in caplog.records)
    assert FAKE_DB_URL not in logged
    assert FAKE_PASSWORD_RAW not in logged
    assert FAKE_PASSWORD_ENCODED not in logged
    assert "postgresql://***" in logged
    assert "***" in logged


# =============================================================================
# 5. Subcomandos individuales y --log-level DEBUG
# =============================================================================


def test_cli_individual_subcommands_offline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    csv_path = _write_valid_synthetic_csv(tmp_path / "valid.csv")

    with caplog.at_level(logging.DEBUG, logger=PACKAGE_LOGGER_NAME):
        assert main(["audit", "--input", str(csv_path), "--log-level", "DEBUG"]) == EXIT_OK
    out_audit = capsys.readouterr().out
    assert "Quality Gates Bank Marketing: APROBADO" in out_audit

    assert main(["eda", "--input", str(csv_path)]) == EXIT_OK
    out_eda = capsys.readouterr().out
    assert "Análisis Exploratorio de Negocio (EDA)" in out_eda

    assert main(["db-load", "--input", str(csv_path), "--dry-run"]) == EXIT_OK
    out_load = capsys.readouterr().out
    assert "SIMULACIÓN LOCAL (dry-run" in out_load

    assert main(["--log-level", "WARNING", "db-analytics", "--dry-run"]) == EXIT_OK
    out_analytics = capsys.readouterr().out
    assert "SIMULACIÓN LOCAL (dry-run)" in out_analytics

    assert main(["db-views", "--dry-run"]) == EXIT_OK
    out_views = capsys.readouterr().out
    assert "Capa Semántica BI (PostgreSQL): SIMULACIÓN LOCAL (dry-run)" in out_views
    assert "vw_dim_clients" in out_views
    assert "vw_fact_campaigns" in out_views

    assert main(["stats", "--input", str(csv_path)]) == EXIT_OK
    out_stats = capsys.readouterr().out
    assert "Estadística Inferencial EX-ANTE" in out_stats

    # Para `segment` usamos >= 4 filas distintas para permitir clustering k=2..3
    seg_csv = tmp_path / "valid_segment.csv"
    base_df = pd.read_csv(csv_path, sep=RAW_CSV_SEPARATOR)
    extra_rows = pd.concat(
        [
            base_df,
            base_df.assign(age=base_df["age"] + 10, campaign=5, euribor3m=1.25),
        ],
        ignore_index=True,
    )
    extra_rows.to_csv(seg_csv, sep=RAW_CSV_SEPARATOR, index=False)

    seg_out_dir = tmp_path / "seg_figs"
    assert (
        main(
            [
                "segment",
                "--input",
                str(seg_csv),
                "--k",
                "3",
                "--output-dir",
                str(seg_out_dir),
            ]
        )
        == EXIT_OK
    )
    out_segment = capsys.readouterr().out
    assert "Segmentación EX-ANTE de Clientes (K-Means)" in out_segment
    assert (seg_out_dir / "04_ex_ante_customer_segmentation.png").is_file()


def test_cli_stats_and_segment_fail_fast_on_corrupt_csv(tmp_path: Path) -> None:
    corrupt_csv = tmp_path / "empty.csv"
    corrupt_csv.write_text("", encoding="utf-8")

    assert main(["stats", "--input", str(corrupt_csv)]) == EXIT_QUALITY_GATE_ERROR
    assert (
        main(
            [
                "segment",
                "--input",
                str(corrupt_csv),
                "--output-dir",
                str(tmp_path / "unused_figs"),
            ]
        )
        == EXIT_QUALITY_GATE_ERROR
    )


def test_cli_db_views_rejects_destructive_sql_offline(tmp_path: Path) -> None:
    bad_views_sql = tmp_path / "bad_bi_views.sql"
    bad_views_sql.write_text("DROP TABLE campaigns;\n", encoding="utf-8")

    assert main(["db-views", "--sql-file", str(bad_views_sql), "--dry-run"]) == EXIT_STAGE_ERROR
