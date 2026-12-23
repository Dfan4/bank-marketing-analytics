"""Orquestador CLI único para el pipeline v1 de Bank Marketing Analytics.

Punto de entrada: ``python -m bank_marketing.cli``

Flujo principal (``run``) con corte fail-fast y logging estructurado estándar:
  1. ``audit + quality-gates`` (validación bloqueante previa a cualquier etapa).
  2. ``eda`` (análisis exploratorio EX-ANTE y EX-POST).
  3. ``figures`` (generación de PNGs ejecutivos; omitido con ``--skip-figures``
     o ``--dry-run`` para evitar efectos secundarios en disco).
  4. ``db-check`` (verificación de conectividad; omitido con ``--skip-db`` o
     ``--dry-run``).
  5. ``db-load`` (carga atómica/idempotente o simulación ``dry_run``; omitido
     con ``--skip-db``).
  6. ``db-analytics`` (catálogo SQL de solo lectura o validación ``dry_run``;
     omitido con ``--skip-db``).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import time

from bank_marketing.analysis.eda import format_eda_report, run_business_eda
from bank_marketing.analysis.segmentation import (
    format_segmentation_report,
    run_customer_segmentation,
)
from bank_marketing.analysis.stats import (
    DEFAULT_ALPHA,
    format_stats_report,
    run_inferential_stats,
)
from bank_marketing.analysis.visualizations import (
    generate_executive_figures,
    plot_ex_ante_customer_segmentation,
    plot_ex_ante_pca_projection,
)
from bank_marketing.config import (
    BI_VIEWS_SQL_FILE,
    BUSINESS_QUERIES_SQL_FILE,
    FIGURE_EX_ANTE_PCA,
    FIGURE_EX_ANTE_SEGMENTATION,
    FIGURES_DIR,
    RAW_DATA_FILE,
    SCHEMA_SQL_FILE,
)
from bank_marketing.data.audit import format_audit_report
from bank_marketing.data.quality import (
    DataQualityError,
    format_quality_gate_report,
    run_quality_gates,
)
from bank_marketing.db.analytics import (
    EXPECTED_BUSINESS_BLOCKS,
    format_analytics_report,
    run_analytics_pipeline,
)
from bank_marketing.db.connection import (
    DEFAULT_HEALTHCHECK_TIMEOUT,
    check_connection,
    format_health_report,
)
from bank_marketing.db.loader import (
    DEFAULT_BATCH_SIZE,
    format_load_report,
    run_load_pipeline,
)
from bank_marketing.db.views import (
    format_views_report,
    run_views_pipeline,
)
from bank_marketing.logging_utils import (
    configure_logging,
    get_logger,
    sanitize_exception_message,
)

EXIT_OK = 0
EXIT_STAGE_ERROR = 1
EXIT_QUALITY_GATE_ERROR = 3

CLI_LOG_LEVEL_CHOICES: tuple[str, ...] = ("INFO", "DEBUG", "WARNING")

logger = get_logger("bank_marketing.cli")


def _parse_log_level(value: str) -> str:
    """Normaliza y valida el nivel de logging recibido por CLI."""
    normalized = value.strip().upper()
    if normalized not in CLI_LOG_LEVEL_CHOICES:
        raise argparse.ArgumentTypeError(
            f"Nivel de log inválido '{value}'. Usa uno de: {', '.join(CLI_LOG_LEVEL_CHOICES)}."
        )
    return normalized


def _resolve_log_level(args: argparse.Namespace) -> str:
    """Resuelve --log-level independientemente de si se pasó antes o después del subcomando."""
    return str(
        getattr(args, "subcommand_log_level", None)
        or getattr(args, "root_log_level", None)
        or "INFO"
    )


def _log_stage_skipped(stage: str, reason: str) -> None:
    logger.info("stage=%s status=skipped reason=%s", stage, reason)


def _handle_stage_exception(
    stage: str,
    exc: BaseException,
    started_at: float,
) -> int:
    """Sanea el error, registra el fallo de etapa y devuelve el exit code determinista."""
    elapsed = time.perf_counter() - started_at
    sanitized = sanitize_exception_message(exc)
    exit_code = EXIT_QUALITY_GATE_ERROR if isinstance(exc, DataQualityError) else EXIT_STAGE_ERROR
    logger.error(
        "stage=%s status=failed elapsed_s=%.3f exit_code=%d error=%s",
        stage,
        elapsed,
        exit_code,
        sanitized,
    )
    return exit_code


def _execute_run(args: argparse.Namespace) -> int:
    """Ejecuta el pipeline end-to-end con corte fail-fast por etapa."""
    pipeline_start = time.perf_counter()
    logger.info(
        "pipeline=start input=%s dry_run=%s skip_db=%s skip_figures=%s",
        args.input,
        args.dry_run,
        args.skip_db,
        args.skip_figures,
    )

    # 1. Audit + Quality Gates (bloqueante / fail-fast)
    stage_start = time.perf_counter()
    logger.info("stage=quality_gates status=start input=%s", args.input)
    try:
        normalized_df, quality_report = run_quality_gates(filepath=args.input)
    except Exception as exc:
        return _handle_stage_exception("quality_gates", exc, stage_start)

    for warning_msg in quality_report.warnings:
        logger.warning("stage=quality_gates warning=%s", warning_msg)
    logger.info(
        "stage=quality_gates status=ok elapsed_s=%.3f rows=%d columns=%d warnings=%d",
        time.perf_counter() - stage_start,
        quality_report.rows,
        quality_report.columns,
        len(quality_report.warnings),
    )
    if quality_report.audit is not None:
        logger.debug(
            "Resumen de auditoría:\n%s",
            format_audit_report(quality_report.audit, source_path=args.input),
        )

    # 2. EDA de negocio (EX-ANTE y EX-POST)
    stage_start = time.perf_counter()
    logger.info("stage=eda status=start rows=%d", len(normalized_df))
    try:
        eda_result = run_business_eda(normalized_df)
    except Exception as exc:
        return _handle_stage_exception("eda", exc, stage_start)

    eda_summary = eda_result["summary"]
    logger.info(
        "stage=eda status=ok elapsed_s=%.3f calls=%d conversions=%d conversion_rate_pct=%.2f",
        time.perf_counter() - stage_start,
        eda_summary["total_calls"],
        eda_summary["total_conversions"],
        eda_summary["conversion_rate_pct"],
    )

    # 3. Figuras ejecutivas (omitidas con --skip-figures o --dry-run para no escribir en disco)
    if args.skip_figures:
        _log_stage_skipped("figures", "--skip-figures activo")
    elif args.dry_run:
        _log_stage_skipped(
            "figures",
            "--dry-run activo (sin efectos secundarios en disco)",
        )
    else:
        stage_start = time.perf_counter()
        logger.info("stage=figures status=start output_dir=%s", args.output_dir)
        try:
            generated_figures = generate_executive_figures(
                normalized_df,
                output_dir=args.output_dir,
            )
        except Exception as exc:
            return _handle_stage_exception("figures", exc, stage_start)

        logger.info(
            "stage=figures status=ok elapsed_s=%.3f count=%d output_dir=%s",
            time.perf_counter() - stage_start,
            len(generated_figures),
            args.output_dir,
        )

    # 4-6. Etapas de base de datos (omitidas con --skip-db)
    if args.skip_db:
        _log_stage_skipped("db_check", "--skip-db activo")
        _log_stage_skipped("db_load", "--skip-db activo")
        _log_stage_skipped("db_analytics", "--skip-db activo")
    else:
        # 4. Healthcheck de conectividad (solo en ejecución real contra Neon)
        if args.dry_run:
            _log_stage_skipped("db_check", "--dry-run activo (sin conexión a BD)")
        else:
            stage_start = time.perf_counter()
            logger.info("stage=db_check status=start")
            try:
                health = check_connection(
                    timeout=(
                        args.timeout if args.timeout is not None else DEFAULT_HEALTHCHECK_TIMEOUT
                    )
                )
            except Exception as exc:
                return _handle_stage_exception("db_check", exc, stage_start)

            logger.info(
                "stage=db_check status=ok elapsed_s=%.3f database=%s",
                time.perf_counter() - stage_start,
                health.get("database", "unknown"),
            )

        # 5. Carga relacional (o validación dry-run de tablas y DDL)
        stage_start = time.perf_counter()
        logger.info(
            "stage=db_load status=start dry_run=%s batch_size=%d schema=%s",
            args.dry_run,
            args.batch_size,
            args.schema,
        )
        try:
            load_summary = run_load_pipeline(
                data_path=args.input,
                schema_path=args.schema,
                batch_size=args.batch_size,
                dry_run=args.dry_run,
                timeout=args.timeout,
            )
        except Exception as exc:
            return _handle_stage_exception("db_load", exc, stage_start)

        prepared_rows = load_summary.get("prepared_rows", {})
        logger.info(
            "stage=db_load status=ok elapsed_s=%.3f mode=%s ddl_statements=%d "
            "macro=%d clients=%d campaigns=%d",
            time.perf_counter() - stage_start,
            load_summary.get("mode", "unknown"),
            int(load_summary.get("ddl_statements", 0)),
            int(prepared_rows.get("macro_indicators", 0)),
            int(prepared_rows.get("clients", 0)),
            int(prepared_rows.get("campaigns", 0)),
        )

        # 6. Analítica SQL de solo lectura (o validación dry-run del catálogo SQL)
        stage_start = time.perf_counter()
        logger.info(
            "stage=db_analytics status=start dry_run=%s sql_file=%s",
            args.dry_run,
            args.sql_file,
        )
        try:
            analytics_summary = run_analytics_pipeline(
                sql_path=args.sql_file,
                dry_run=args.dry_run,
                timeout=args.timeout,
            )
        except Exception as exc:
            return _handle_stage_exception("db_analytics", exc, stage_start)

        logger.info(
            "stage=db_analytics status=ok elapsed_s=%.3f mode=%s queries=%d",
            time.perf_counter() - stage_start,
            analytics_summary.get("mode", "unknown"),
            int(analytics_summary.get("total_queries", 0)),
        )

    logger.info(
        "pipeline=ok elapsed_s=%.3f dry_run=%s skip_db=%s skip_figures=%s",
        time.perf_counter() - pipeline_start,
        args.dry_run,
        args.skip_db,
        args.skip_figures,
    )
    return EXIT_OK


def _execute_audit(args: argparse.Namespace) -> int:
    stage_start = time.perf_counter()
    logger.info("stage=audit status=start input=%s", args.input)
    try:
        _df, report = run_quality_gates(filepath=args.input)
    except Exception as exc:
        return _handle_stage_exception("audit", exc, stage_start)

    for warning_msg in report.warnings:
        logger.warning("stage=audit warning=%s", warning_msg)
    if report.audit is not None:
        print(format_audit_report(report.audit, source_path=args.input))
    print("")
    print(format_quality_gate_report(report))
    logger.info(
        "stage=audit status=ok elapsed_s=%.3f rows=%d warnings=%d",
        time.perf_counter() - stage_start,
        report.rows,
        len(report.warnings),
    )
    return EXIT_OK


def _execute_eda(args: argparse.Namespace) -> int:
    stage_start = time.perf_counter()
    logger.info("stage=eda status=start input=%s", args.input)
    try:
        normalized_df, _report = run_quality_gates(filepath=args.input)
        eda_result = run_business_eda(normalized_df)
    except Exception as exc:
        return _handle_stage_exception("eda", exc, stage_start)

    print(format_eda_report(eda_result, source_path=args.input))
    logger.info(
        "stage=eda status=ok elapsed_s=%.3f calls=%d",
        time.perf_counter() - stage_start,
        eda_result["summary"]["total_calls"],
    )
    return EXIT_OK


def _execute_figures(args: argparse.Namespace) -> int:
    stage_start = time.perf_counter()
    logger.info(
        "stage=figures status=start input=%s output_dir=%s",
        args.input,
        args.output_dir,
    )
    try:
        normalized_df, _report = run_quality_gates(filepath=args.input)
        generated = generate_executive_figures(
            normalized_df,
            output_dir=args.output_dir,
        )
    except Exception as exc:
        return _handle_stage_exception("figures", exc, stage_start)

    for key, fig_path in generated.items():
        print(f"[{key}] {fig_path}")
    logger.info(
        "stage=figures status=ok elapsed_s=%.3f count=%d",
        time.perf_counter() - stage_start,
        len(generated),
    )
    return EXIT_OK


def _execute_stats(args: argparse.Namespace) -> int:
    stage_start = time.perf_counter()
    logger.info("stage=stats status=start input=%s alpha=%.4f", args.input, args.alpha)
    try:
        normalized_df, _report = run_quality_gates(filepath=args.input)
        stats_result = run_inferential_stats(normalized_df, alpha=args.alpha)
    except Exception as exc:
        return _handle_stage_exception("stats", exc, stage_start)

    print(format_stats_report(stats_result, source_path=args.input))
    logger.info(
        "stage=stats status=ok elapsed_s=%.3f rows=%d contrasts=%d cat_tests=%d num_tests=%d",
        time.perf_counter() - stage_start,
        stats_result["metadata"]["total_rows"],
        len(stats_result["key_contrasts"]),
        len(stats_result["categorical_tests"]),
        len(stats_result["numeric_tests"]),
    )
    return EXIT_OK


def _execute_segment(args: argparse.Namespace) -> int:
    stage_start = time.perf_counter()
    logger.info(
        "stage=segment status=start input=%s k=%s skip_figure=%s output_dir=%s",
        args.input,
        args.k,
        args.skip_figure,
        args.output_dir,
    )
    try:
        normalized_df, _report = run_quality_gates(filepath=args.input)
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
    except Exception as exc:
        return _handle_stage_exception("segment", exc, stage_start)

    print(
        format_segmentation_report(
            segmentation,
            source_path=args.input,
            figure_path=figure_path,
            pca_figure_path=pca_figure_path,
        )
    )
    logger.info(
        "stage=segment status=ok elapsed_s=%.3f rows=%d k=%d silhouette=%.4f "
        "pca_var_pct=%.2f figure=%s pca_figure=%s",
        time.perf_counter() - stage_start,
        segmentation["metadata"]["total_rows"],
        segmentation["metadata"]["selected_k"],
        segmentation["metadata"]["silhouette_score"],
        segmentation["pca"]["explained_variance_pct"]["cumulative"],
        str(figure_path) if figure_path is not None else "skipped",
        str(pca_figure_path) if pca_figure_path is not None else "skipped",
    )
    return EXIT_OK


def _execute_db_check(args: argparse.Namespace) -> int:
    stage_start = time.perf_counter()
    logger.info("stage=db_check status=start")
    try:
        health = check_connection(timeout=args.timeout)
    except Exception as exc:
        return _handle_stage_exception("db_check", exc, stage_start)

    print(format_health_report(health))
    logger.info(
        "stage=db_check status=ok elapsed_s=%.3f database=%s",
        time.perf_counter() - stage_start,
        health.get("database", "unknown"),
    )
    return EXIT_OK


def _execute_db_load(args: argparse.Namespace) -> int:
    stage_start = time.perf_counter()
    logger.info(
        "stage=db_load status=start input=%s dry_run=%s batch_size=%d",
        args.input,
        args.dry_run,
        args.batch_size,
    )
    try:
        run_quality_gates(filepath=args.input)
        summary = run_load_pipeline(
            data_path=args.input,
            schema_path=args.schema,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            timeout=args.timeout,
        )
    except Exception as exc:
        return _handle_stage_exception("db_load", exc, stage_start)

    print(format_load_report(summary))
    logger.info(
        "stage=db_load status=ok elapsed_s=%.3f mode=%s",
        time.perf_counter() - stage_start,
        summary.get("mode", "unknown"),
    )
    return EXIT_OK


def _execute_db_analytics(args: argparse.Namespace) -> int:
    stage_start = time.perf_counter()
    logger.info(
        "stage=db_analytics status=start sql_file=%s dry_run=%s",
        args.sql_file,
        args.dry_run,
    )
    try:
        summary = run_analytics_pipeline(
            sql_path=args.sql_file,
            blocks=args.blocks,
            dry_run=args.dry_run,
            timeout=args.timeout,
        )
    except Exception as exc:
        return _handle_stage_exception("db_analytics", exc, stage_start)

    print(format_analytics_report(summary))
    logger.info(
        "stage=db_analytics status=ok elapsed_s=%.3f mode=%s queries=%d",
        time.perf_counter() - stage_start,
        summary.get("mode", "unknown"),
        int(summary.get("total_queries", 0)),
    )
    return EXIT_OK


def _execute_db_views(args: argparse.Namespace) -> int:
    stage_start = time.perf_counter()
    logger.info(
        "stage=db_views status=start sql_file=%s dry_run=%s",
        args.sql_file,
        args.dry_run,
    )
    try:
        summary = run_views_pipeline(
            sql_path=args.sql_file,
            dry_run=args.dry_run,
            timeout=args.timeout,
        )
    except Exception as exc:
        return _handle_stage_exception("db_views", exc, stage_start)

    print(format_views_report(summary))
    logger.info(
        "stage=db_views status=ok elapsed_s=%.3f mode=%s views=%d",
        time.perf_counter() - stage_start,
        summary.get("mode", "unknown"),
        len(summary.get("views", ())),
    )
    return EXIT_OK


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI unificado para ``python -m bank_marketing.cli``."""
    common_log_parser = argparse.ArgumentParser(add_help=False)
    common_log_parser.add_argument(
        "--log-level",
        dest="subcommand_log_level",
        type=_parse_log_level,
        default=None,
        help="Nivel de logging (INFO, DEBUG, WARNING). Por defecto INFO.",
    )

    parser = argparse.ArgumentParser(
        prog="python -m bank_marketing.cli",
        description=(
            "Orquestador CLI de Bank Marketing Analytics con quality gates "
            "fail-fast y logging estructurado."
        ),
    )
    parser.add_argument(
        "--log-level",
        dest="root_log_level",
        type=_parse_log_level,
        default=None,
        help="Nivel de logging global (INFO, DEBUG, WARNING). Por defecto INFO.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        help="Subcomando a ejecutar.",
    )

    # Subcomando principal: run
    run_parser = subparsers.add_parser(
        "run",
        parents=[common_log_parser],
        help=(
            "Ejecuta el pipeline completo fail-fast: "
            "audit+quality-gates -> eda -> figures -> db-load -> db-analytics."
        ),
    )
    run_parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_FILE,
        help=("Ruta al archivo CSV de entrada (por defecto data/raw/bank-additional-full.csv)."),
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Valida quality gates, EDA, preparación de tablas, DDL y catálogo SQL "
            "sin escribir figuras en disco ni conectar/modificar Neon DB."
        ),
    )
    run_parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Ejecuta únicamente el flujo local omitiendo las etapas de PostgreSQL.",
    )
    run_parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Omite la generación de gráficos PNG ejecutivos.",
    )
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directorio de salida para las figuras PNG (por defecto reports/figures).",
    )
    run_parser.add_argument(
        "--schema",
        type=Path,
        default=SCHEMA_SQL_FILE,
        help="Ruta al archivo DDL SQL (por defecto sql/schema.sql).",
    )
    run_parser.add_argument(
        "--sql-file",
        type=Path,
        default=BUSINESS_QUERIES_SQL_FILE,
        help="Ruta al catálogo SQL de negocio (por defecto sql/business_queries.sql).",
    )
    run_parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Número de filas por bloque COPY (por defecto {DEFAULT_BATCH_SIZE}).",
    )
    run_parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Tiempo máximo de espera en segundos para operaciones con PostgreSQL.",
    )
    run_parser.set_defaults(handler=_execute_run)

    # Subcomandos individuales reutilizando funciones existentes
    audit_parser = subparsers.add_parser(
        "audit",
        parents=[common_log_parser],
        help="Ejecuta auditoría de calidad y quality gates bloqueantes sobre el CSV.",
    )
    audit_parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al archivo CSV de entrada.",
    )
    audit_parser.set_defaults(handler=_execute_audit)

    eda_parser = subparsers.add_parser(
        "eda",
        parents=[common_log_parser],
        help="Ejecuta quality gates y el Análisis Exploratorio de Negocio (EDA).",
    )
    eda_parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al archivo CSV de entrada.",
    )
    eda_parser.set_defaults(handler=_execute_eda)

    figures_parser = subparsers.add_parser(
        "figures",
        parents=[common_log_parser],
        help="Valida quality gates y genera las 3 figuras ejecutivas PNG.",
    )
    figures_parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al archivo CSV de entrada.",
    )
    figures_parser.add_argument(
        "--output-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directorio de salida para las figuras PNG.",
    )
    figures_parser.set_defaults(handler=_execute_figures)

    stats_parser = subparsers.add_parser(
        "stats",
        parents=[common_log_parser],
        help=(
            "Valida quality gates y ejecuta el análisis de estadística inferencial EX-ANTE "
            "(IC Wilson, contrastes Z, Chi-cuadrado + V de Cramér y Mann-Whitney U)."
        ),
    )
    stats_parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al archivo CSV de entrada.",
    )
    stats_parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Nivel de significación estadística (por defecto {DEFAULT_ALPHA}).",
    )
    stats_parser.set_defaults(handler=_execute_stats)

    segment_parser = subparsers.add_parser(
        "segment",
        parents=[common_log_parser],
        help=(
            "Valida quality gates, segmenta clientes EX-ANTE con K-Means y genera la "
            "figura ejecutiva de segmentación."
        ),
    )
    segment_parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al archivo CSV de entrada.",
    )
    segment_parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Número fijo de segmentos K (si se omite, se selecciona por silueta en 3..6).",
    )
    segment_parser.add_argument(
        "--output-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directorio de salida para la figura PNG de segmentación.",
    )
    segment_parser.add_argument(
        "--skip-figure",
        action="store_true",
        help="Omite la generación del gráfico PNG de segmentación.",
    )
    segment_parser.set_defaults(handler=_execute_segment)

    db_check_parser = subparsers.add_parser(
        "db-check",
        parents=[common_log_parser],
        help="Comprueba la conectividad contra PostgreSQL (Neon) sin exponer credenciales.",
    )
    db_check_parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HEALTHCHECK_TIMEOUT,
        help="Tiempo máximo de espera en segundos para la conexión.",
    )
    db_check_parser.set_defaults(handler=_execute_db_check)

    db_load_parser = subparsers.add_parser(
        "db-load",
        parents=[common_log_parser],
        help="Ejecuta quality gates y carga atómica/idempotente (o --dry-run) en PostgreSQL.",
    )
    db_load_parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_FILE,
        help="Ruta al archivo CSV de entrada.",
    )
    db_load_parser.add_argument(
        "--schema",
        type=Path,
        default=SCHEMA_SQL_FILE,
        help="Ruta al archivo DDL SQL.",
    )
    db_load_parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Número de filas por bloque COPY (por defecto {DEFAULT_BATCH_SIZE}).",
    )
    db_load_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulación local sin leer .env ni conectar a PostgreSQL.",
    )
    db_load_parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Tiempo máximo de espera en segundos para la conexión.",
    )
    db_load_parser.set_defaults(handler=_execute_db_load)

    db_analytics_parser = subparsers.add_parser(
        "db-analytics",
        parents=[common_log_parser],
        help="Valida y ejecuta el catálogo SQL de negocio de solo lectura.",
    )
    db_analytics_parser.add_argument(
        "--sql-file",
        type=Path,
        default=BUSINESS_QUERIES_SQL_FILE,
        help="Ruta al catálogo SQL de negocio.",
    )
    db_analytics_parser.add_argument(
        "--block",
        type=int,
        choices=EXPECTED_BUSINESS_BLOCKS,
        action="append",
        dest="blocks",
        help="Filtra la ejecución a un bloque de negocio concreto (1..5).",
    )
    db_analytics_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida y lista consultas localmente sin conectar a PostgreSQL.",
    )
    db_analytics_parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Tiempo máximo de espera en segundos para la conexión.",
    )
    db_analytics_parser.set_defaults(handler=_execute_db_analytics)

    db_views_parser = subparsers.add_parser(
        "db-views",
        parents=[common_log_parser],
        help=(
            "Valida offline y despliega de forma atómica las vistas semánticas "
            "BI en modelo en estrella sobre PostgreSQL (Neon)."
        ),
    )
    db_views_parser.add_argument(
        "--sql-file",
        type=Path,
        default=BI_VIEWS_SQL_FILE,
        help="Ruta al script de vistas BI SQL (por defecto sql/bi_views.sql).",
    )
    db_views_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida vistas BI offline sin leer .env ni conectar a PostgreSQL.",
    )
    db_views_parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Tiempo máximo de espera en segundos para la conexión.",
    )
    db_views_parser.set_defaults(handler=_execute_db_views)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada principal para ``python -m bank_marketing.cli``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    configure_logging(level=_resolve_log_level(args))
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
