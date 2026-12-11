"""Generación reproducible de visualizaciones ejecutivas para Bank Marketing.

Reutiliza íntegramente la carga y normalización de ``bank_marketing.data.audit``
y el cálculo de métricas de ``bank_marketing.analysis.eda`` (cero lógica duplicada),
exportando tres figuras PNG ejecutivas con Matplotlib en modo no interactivo
(``Agg``):

1. ``01_ex_ante_channel_and_fatigue.png``: canal de contacto y fatiga comercial.
2. ``02_ex_ante_macro_and_risk.png``: contexto macroeconómico (Euríbor 3m) y
   señal de riesgo crediticio (``default``, preservando ``'unknown'``).
3. ``03_ex_post_call_duration_cost.png``: reparto de horas de *call center*
   entre llamadas fallidas (``no``) y contrataciones (``yes``), con advertencia
   explícita de *Data Leakage* (solo análisis de coste operativo EX-POST).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bank_marketing.analysis.eda import run_business_eda
from bank_marketing.config import (
    FIGURE_EX_ANTE_CHANNEL_FATIGUE,
    FIGURE_EX_ANTE_MACRO_RISK,
    FIGURE_EX_POST_DURATION_COST,
    FIGURES_DIR,
    RAW_DATA_FILE,
)
from bank_marketing.data.audit import load_raw_data, normalize_column_names

FIGURE_DPI = 150

COLOR_PRIMARY = "#1B365D"
COLOR_SECONDARY = "#3B6E8C"
COLOR_ACCENT = "#0F766E"
COLOR_MUTED = "#64748B"
COLOR_WARNING = "#D97706"
COLOR_DANGER = "#B91C1C"
COLOR_BASELINE = "#334155"
COLOR_GRID = "#CBD5E1"
COLOR_LEAKAGE_BG = "#FEF2F2"
COLOR_LEAKAGE_BORDER = "#DC2626"

CONTACT_DISPLAY_LABELS: dict[str, str] = {
    "cellular": "Móvil",
    "telephone": "Teléfono fijo",
}

DEFAULT_DISPLAY_LABELS: dict[str, str] = {
    "no": "Sin impago",
    "unknown": "Sin dato",
    "yes": "Con impago",
}

OUTCOME_DISPLAY_LABELS: dict[str, str] = {
    "no": "Sin contratación",
    "yes": "Contratación",
}


def _style_axis(ax: plt.Axes) -> None:
    """Aplica estilo ejecutivo limpio al eje (sin bordes innecesarios y rejilla sutil)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=COLOR_GRID, alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors="#1E293B", labelsize=9.5)


def _render_empty_panel(ax: plt.Axes, title: str) -> None:
    """Renderiza un panel informativo cuando un bloque no contiene registros."""
    _style_axis(ax)
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    ax.text(
        0.5,
        0.5,
        "Sin datos disponibles",
        ha="center",
        va="center",
        fontsize=10.5,
        color=COLOR_MUTED,
        transform=ax.transAxes,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _add_baseline_line(ax: plt.Axes, baseline_pct: float) -> None:
    """Dibuja la línea horizontal de tasa de conversión global."""
    ax.axhline(
        baseline_pct,
        color=COLOR_BASELINE,
        linestyle="--",
        linewidth=1.25,
        zorder=2,
        label=f"Media global ({baseline_pct:.2f}%)",
    )
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=8.8,
    )


def _annotate_conversion_bars(
    ax: plt.Axes,
    bars: Any,
    rows: Sequence[dict[str, Any]],
    *,
    y_max: float,
    extra_offset_ratio: float = 0.032,
) -> None:
    """Añade etiquetas con tasa de conversión (%) y volumen de llamadas (n)."""
    vertical_offset = max(y_max * extra_offset_ratio, 0.45)
    for bar, row in zip(bars, rows):
        height = float(bar.get_height())
        x_pos = bar.get_x() + bar.get_width() / 2.0
        rate = float(row["conversion_rate_pct"])
        calls = int(row["calls"])
        ax.text(
            x_pos,
            height + vertical_offset,
            f"{rate:.2f}%\n(n = {calls:,})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
            linespacing=1.25,
            zorder=5,
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )


def _compute_rate_ylim(rows: Sequence[dict[str, Any]], baseline_pct: float) -> float:
    """Calcula un límite superior del eje Y con holgura suficiente para etiquetas."""
    max_rate = max(
        [float(row["conversion_rate_pct"]) for row in rows] + [baseline_pct, 1.0]
    )
    return max(max_rate * 1.32, 5.0)


def _save_figure(fig: plt.Figure, output_path: Path) -> Path:
    """Guarda la figura asegurando la existencia del directorio destino."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    return output_path


def plot_ex_ante_channel_and_fatigue(
    eda: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Genera el gráfico 01 EX-ANTE: canal de contacto y curva de fatiga comercial."""
    target_path = Path(output_path)
    summary = eda["summary"]
    baseline_pct = float(summary["conversion_rate_pct"])
    total_calls = int(summary["total_calls"])
    contact_rows: list[dict[str, Any]] = eda["ex_ante"]["by_contact"]
    fatigue_rows: list[dict[str, Any]] = eda["ex_ante"]["by_campaign_fatigue"]

    fig, (ax_contact, ax_fatigue) = plt.subplots(1, 2, figsize=(13.5, 5.8))
    try:
        # Panel izquierdo: canal de contacto (contact)
        if contact_rows:
            _style_axis(ax_contact)
            labels = [
                CONTACT_DISPLAY_LABELS.get(row["segment"], str(row["segment"]))
                for row in contact_rows
            ]
            rates = [float(row["conversion_rate_pct"]) for row in contact_rows]
            colors = [
                COLOR_PRIMARY if row["segment"] == "cellular" else COLOR_MUTED
                for row in contact_rows
            ]
            x_positions = np.arange(len(contact_rows))
            bars = ax_contact.bar(
                x_positions,
                rates,
                width=0.52,
                color=colors,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            y_max = _compute_rate_ylim(contact_rows, baseline_pct)
            ax_contact.set_ylim(0, y_max)
            ax_contact.set_xticks(x_positions)
            ax_contact.set_xticklabels(labels)
            ax_contact.set_ylabel("Tasa de conversión (%)", fontsize=10, color="#1E293B")
            ax_contact.set_title(
                "Conversión por canal de contacto",
                fontsize=11.5,
                fontweight="bold",
                color="#0F172A",
                pad=12,
            )
            _add_baseline_line(ax_contact, baseline_pct)
            _annotate_conversion_bars(ax_contact, bars, contact_rows, y_max=y_max)
        else:
            _render_empty_panel(ax_contact, "Conversión por canal de contacto")

        # Panel derecho: curva de fatiga comercial (campaign: 1 a 6+)
        if fatigue_rows:
            _style_axis(ax_fatigue)
            labels = [str(row["segment"]) for row in fatigue_rows]
            rates = [float(row["conversion_rate_pct"]) for row in fatigue_rows]
            fatigue_palette = {
                "1": COLOR_PRIMARY,
                "2": COLOR_SECONDARY,
                "3": "#5B8DB8",
                "4-5": COLOR_WARNING,
                "6+": COLOR_DANGER,
            }
            colors = [
                fatigue_palette.get(str(row["segment"]), COLOR_SECONDARY)
                for row in fatigue_rows
            ]
            x_positions = np.arange(len(fatigue_rows))
            bars = ax_fatigue.bar(
                x_positions,
                rates,
                width=0.58,
                color=colors,
                alpha=0.88,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            ax_fatigue.plot(
                x_positions,
                rates,
                color="#0F172A",
                marker="o",
                markersize=5.5,
                linewidth=1.8,
                zorder=4,
            )
            y_max = _compute_rate_ylim(fatigue_rows, baseline_pct)
            ax_fatigue.set_ylim(0, y_max)
            ax_fatigue.set_xticks(x_positions)
            ax_fatigue.set_xticklabels(labels)
            ax_fatigue.set_xlabel(
                "Intentos de contacto",
                fontsize=10,
                color="#1E293B",
                labelpad=8,
            )
            ax_fatigue.set_ylabel("Tasa de conversión (%)", fontsize=10, color="#1E293B")
            ax_fatigue.set_title(
                "Curva de fatiga comercial",
                fontsize=11.5,
                fontweight="bold",
                color="#0F172A",
                pad=12,
            )
            _add_baseline_line(ax_fatigue, baseline_pct)
            _annotate_conversion_bars(
                ax_fatigue,
                bars,
                fatigue_rows,
                y_max=y_max,
                extra_offset_ratio=0.045,
            )
        else:
            _render_empty_panel(ax_fatigue, "Curva de fatiga comercial")

        fig.suptitle(
            "Análisis EX-ANTE — Canal de Contacto y Fatiga Comercial",
            fontsize=14,
            fontweight="bold",
            color="#0F172A",
            y=0.99,
        )
        fig.text(
            0.5,
            0.915,
            (
                f"Apto para decisión comercial previa a la llamada | "
                f"Base global: {total_calls:,} llamadas · Tasa global: {baseline_pct:.2f}%"
            ),
            ha="center",
            va="top",
            fontsize=9.8,
            color="#475569",
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
        return _save_figure(fig, target_path)
    finally:
        plt.close(fig)


def plot_ex_ante_macro_and_risk(
    eda: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Genera el gráfico 02 EX-ANTE: contexto macro (euribor3m) y riesgo (default)."""
    target_path = Path(output_path)
    summary = eda["summary"]
    baseline_pct = float(summary["conversion_rate_pct"])
    total_calls = int(summary["total_calls"])
    euribor_rows: list[dict[str, Any]] = eda["ex_ante"]["by_euribor3m"]
    default_rows: list[dict[str, Any]] = eda["ex_ante"]["by_default"]

    fig, (ax_macro, ax_risk) = plt.subplots(1, 2, figsize=(13.5, 5.8))
    try:
        # Panel izquierdo: contexto macroeconómico (euribor3m)
        if euribor_rows:
            _style_axis(ax_macro)
            labels = [str(row["segment"]) for row in euribor_rows]
            rates = [float(row["conversion_rate_pct"]) for row in euribor_rows]
            euribor_palette = {
                "< 1%": COLOR_ACCENT,
                "1% - 2%": COLOR_SECONDARY,
                "2% - 4%": "#94A3B8",
                ">= 4%": COLOR_MUTED,
            }
            colors = [
                euribor_palette.get(str(row["segment"]), COLOR_SECONDARY)
                for row in euribor_rows
            ]
            x_positions = np.arange(len(euribor_rows))
            bars = ax_macro.bar(
                x_positions,
                rates,
                width=0.55,
                color=colors,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            y_max = _compute_rate_ylim(euribor_rows, baseline_pct)
            ax_macro.set_ylim(0, y_max)
            ax_macro.set_xticks(x_positions)
            ax_macro.set_xticklabels(labels)
            ax_macro.set_xlabel(
                "Tramo de Euríbor 3M",
                fontsize=10,
                color="#1E293B",
                labelpad=8,
            )
            ax_macro.set_ylabel("Tasa de conversión (%)", fontsize=10, color="#1E293B")
            ax_macro.set_title(
                "Contexto macroeconómico: Euríbor 3M",
                fontsize=11.5,
                fontweight="bold",
                color="#0F172A",
                pad=12,
            )
            _add_baseline_line(ax_macro, baseline_pct)
            _annotate_conversion_bars(ax_macro, bars, euribor_rows, y_max=y_max)
        else:
            _render_empty_panel(ax_macro, "Contexto macroeconómico: Euríbor 3M")

        # Panel derecho: riesgo crediticio (default, preservando 'unknown')
        if default_rows:
            _style_axis(ax_risk)
            labels = [
                DEFAULT_DISPLAY_LABELS.get(str(row["segment"]), str(row["segment"]))
                for row in default_rows
            ]
            rates = [float(row["conversion_rate_pct"]) for row in default_rows]
            default_palette = {
                "no": COLOR_PRIMARY,
                "unknown": COLOR_WARNING,
                "yes": COLOR_DANGER,
            }
            colors = [
                default_palette.get(str(row["segment"]), COLOR_MUTED)
                for row in default_rows
            ]
            x_positions = np.arange(len(default_rows))
            bars = ax_risk.bar(
                x_positions,
                rates,
                width=0.52,
                color=colors,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            y_max = _compute_rate_ylim(default_rows, baseline_pct)
            ax_risk.set_ylim(0, y_max)
            ax_risk.set_xticks(x_positions)
            ax_risk.set_xticklabels(labels)
            ax_risk.set_xlabel(
                "Historial de impago crediticio",
                fontsize=10,
                color="#1E293B",
                labelpad=8,
            )
            ax_risk.set_ylabel("Tasa de conversión (%)", fontsize=10, color="#1E293B")
            ax_risk.set_title(
                "Señal de riesgo crediticio",
                fontsize=11.5,
                fontweight="bold",
                color="#0F172A",
                pad=12,
            )
            _add_baseline_line(ax_risk, baseline_pct)
            _annotate_conversion_bars(ax_risk, bars, default_rows, y_max=y_max)
        else:
            _render_empty_panel(ax_risk, "Señal de riesgo crediticio")

        fig.suptitle(
            "Análisis EX-ANTE — Contexto Macroeconómico y Señal de Riesgo Crediticio",
            fontsize=14,
            fontweight="bold",
            color="#0F172A",
            y=0.99,
        )
        fig.text(
            0.5,
            0.915,
            (
                f"Producto de pasivo (depósito a plazo) | "
                f"Base global: {total_calls:,} llamadas · Tasa global: {baseline_pct:.2f}%"
            ),
            ha="center",
            va="top",
            fontsize=9.8,
            color="#475569",
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
        return _save_figure(fig, target_path)
    finally:
        plt.close(fig)


def plot_ex_post_call_duration_cost(
    eda: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Genera el gráfico 03 EX-POST: reparto de horas de call center con alerta de Data Leakage."""
    target_path = Path(output_path)
    summary = eda["summary"]
    ex_post = eda["ex_post"]
    total_calls = int(summary["total_calls"])
    baseline_pct = float(summary["conversion_rate_pct"])
    total_hours = float(ex_post["total_duration_hours"])
    duration_by_outcome: dict[str, dict[str, int | float]] = ex_post[
        "duration_by_outcome"
    ]

    outcomes = ("no", "yes")
    has_data = total_calls > 0 and total_hours > 0.0

    fig, (ax_hours, ax_duration) = plt.subplots(1, 2, figsize=(13.5, 6.4))
    try:
        if has_data:
            # Panel izquierdo: reparto de horas totales de call center
            _style_axis(ax_hours)
            x_positions = np.arange(len(outcomes))
            hours_values = [
                float(duration_by_outcome[o]["total_hours"]) for o in outcomes
            ]
            hours_shares = [
                float(duration_by_outcome[o]["hours_share_pct"]) for o in outcomes
            ]
            call_counts = [int(duration_by_outcome[o]["calls"]) for o in outcomes]
            colors = [COLOR_MUTED, COLOR_ACCENT]

            bars_hours = ax_hours.bar(
                x_positions,
                hours_values,
                width=0.50,
                color=colors,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            max_hours = max(hours_values + [1.0])
            ax_hours.set_ylim(0, max_hours * 1.34)
            ax_hours.set_xticks(x_positions)
            ax_hours.set_xticklabels(
                [OUTCOME_DISPLAY_LABELS[o] for o in outcomes], fontsize=9.8
            )
            ax_hours.set_ylabel(
                "Horas totales de call center", fontsize=10, color="#1E293B"
            )
            ax_hours.set_title(
                f"Reparto de horas totales ({total_hours:,.1f} h acumuladas)",
                fontsize=11.3,
                fontweight="bold",
                color="#0F172A",
                pad=12,
            )

            offset_h = max(max_hours * 0.025, 0.05)
            for bar, outcome, hrs, h_share, calls in zip(
                bars_hours, outcomes, hours_values, hours_shares, call_counts
            ):
                call_pct = (calls / total_calls) * 100.0 if total_calls > 0 else 0.0
                rate_note = (
                    f"Conv. global: {baseline_pct:.2f}%"
                    if outcome == "yes"
                    else f"No conv.: {call_pct:.2f}%"
                )
                ax_hours.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    hrs + offset_h,
                    f"{hrs:,.1f} h ({h_share:.1f}% horas)\nn = {calls:,} | {rate_note}",
                    ha="center",
                    va="bottom",
                    fontsize=8.7,
                    fontweight="bold",
                    color="#0F172A",
                    linespacing=1.28,
                )

            # Panel derecho: duración media y mediana por llamada (evidencia de Data Leakage)
            _style_axis(ax_duration)
            means = [float(duration_by_outcome[o]["mean_seconds"]) for o in outcomes]
            medians = [
                float(duration_by_outcome[o]["median_seconds"]) for o in outcomes
            ]
            bar_width = 0.34
            bars_mean = ax_duration.bar(
                x_positions - bar_width / 2.0,
                means,
                width=bar_width,
                color=COLOR_PRIMARY,
                edgecolor="white",
                linewidth=0.8,
                label="Media",
                zorder=3,
            )
            bars_median = ax_duration.bar(
                x_positions + bar_width / 2.0,
                medians,
                width=bar_width,
                color=COLOR_SECONDARY,
                edgecolor="white",
                linewidth=0.8,
                label="Mediana",
                zorder=3,
            )
            max_sec = max(means + medians + [1.0])
            ax_duration.set_ylim(0, max_sec * 1.30)
            ax_duration.set_xticks(x_positions)
            ax_duration.set_xticklabels(
                [
                    f"{OUTCOME_DISPLAY_LABELS[o]}\n(n = {duration_by_outcome[o]['calls']:,})"
                    for o in outcomes
                ],
                fontsize=9.3,
            )
            ax_duration.set_ylabel(
                "Duración por llamada (segundos)", fontsize=10, color="#1E293B"
            )
            ax_duration.set_title(
                "Duración media vs. mediana por resultado",
                fontsize=11.3,
                fontweight="bold",
                color="#0F172A",
                pad=12,
            )
            ax_duration.legend(
                loc="upper left",
                frameon=True,
                facecolor="white",
                edgecolor="#E2E8F0",
                fontsize=8.8,
            )

            offset_s = max(max_sec * 0.022, 1.0)
            for bars_group in (bars_mean, bars_median):
                for bar in bars_group:
                    val = float(bar.get_height())
                    ax_duration.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + offset_s,
                        f"{val:,.0f} s\n({val / 60.0:.1f} min)",
                        ha="center",
                        va="bottom",
                        fontsize=8.4,
                        fontweight="bold",
                        color="#0F172A",
                        linespacing=1.2,
                    )
        else:
            _render_empty_panel(ax_hours, "Reparto de horas totales de call center")
            _render_empty_panel(ax_duration, "Duración media vs. mediana por resultado")

        fig.suptitle(
            "Análisis EX-POST — Coste Operativo de Call Center por Resultado",
            fontsize=14,
            fontweight="bold",
            color="#0F172A",
            y=0.985,
        )
        fig.text(
            0.5,
            0.915,
            (
                "ADVERTENCIA DE DATA LEAKAGE — SOLO COSTE OPERATIVO EX-POST\n"
                "La duración solo se conoce al finalizar la llamada y está condicionada por el resultado. "
                "PROHIBIDO su uso en segmentación o modelos de decisión comercial EX-ANTE."
            ),
            ha="center",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color=COLOR_DANGER,
            linespacing=1.35,
            bbox={
                "boxstyle": "round,pad=0.55",
                "facecolor": COLOR_LEAKAGE_BG,
                "edgecolor": COLOR_LEAKAGE_BORDER,
                "linewidth": 1.5,
            },
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.80))
        return _save_figure(fig, target_path)
    finally:
        plt.close(fig)


def generate_executive_figures(
    df: pd.DataFrame,
    output_dir: Path | str = FIGURES_DIR,
) -> dict[str, Path]:
    """Calcula el EDA de negocio y genera los 3 gráficos PNG ejecutivos en ``output_dir``."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    eda = run_business_eda(df)

    return {
        "ex_ante_channel_and_fatigue": plot_ex_ante_channel_and_fatigue(
            eda,
            target_dir / FIGURE_EX_ANTE_CHANNEL_FATIGUE,
        ),
        "ex_ante_macro_and_risk": plot_ex_ante_macro_and_risk(
            eda,
            target_dir / FIGURE_EX_ANTE_MACRO_RISK,
        ),
        "ex_post_call_duration_cost": plot_ex_post_call_duration_cost(
            eda,
            target_dir / FIGURE_EX_POST_DURATION_COST,
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos CLI para la generación de visualizaciones."""
    parser = argparse.ArgumentParser(
        description=(
            "Genera los 3 gráficos PNG ejecutivos (EX-ANTE y EX-POST) del proyecto "
            "Bank Marketing reutilizando audit y eda."
        )
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=RAW_DATA_FILE,
        help=(
            "Ruta al archivo CSV de entrada "
            "(por defecto data/raw/bank-additional-full.csv)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FIGURES_DIR,
        help=(
            "Directorio donde se exportarán las 3 figuras PNG "
            "(por defecto reports/figures)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para ``python -m bank_marketing.analysis.visualizations``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_df = load_raw_data(filepath=args.path)
    normalized_df = normalize_column_names(raw_df)
    generated = generate_executive_figures(normalized_df, output_dir=args.output_dir)

    print("=== Visualizaciones ejecutivas generadas ===")
    print(f"Fuente: {args.path}")
    print(f"Directorio de salida: {args.output_dir}")
    for key, fig_path in generated.items():
        print(f"  - [{key}] {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
