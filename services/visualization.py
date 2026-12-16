"""Модуль визуализации данных и построения обобщённого аналитического дашборда."""

import base64
import io
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.entities import (
    ForecastSummary,
    QualityReport,
    TransportationSolution,
)

# Единая палитра графиков
PALETTE = ["#1B4F72", "#2874A6", "#1ABC9C", "#E67E22", "#8E44AD", "#C0392B"]
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8


class VisualizationService:
    """Генератор графиков (PNG-файлы и base64 для веб-интерфейса)."""

    @staticmethod
    def _fig_to_base64(fig: plt.Figure, save_path: Optional[str] = None) -> str:
        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("ascii")

    def plot_quality_radar(
        self, report: QualityReport, save_path: Optional[str] = None
    ) -> str:
        labels = [c.label for c in report.criteria]
        n = len(labels)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(6.8, 5.2), subplot_kw=dict(polar=True))
        for idx, item in enumerate(report.items):
            vals = [item.relative_values[c.key] for c in report.criteria]
            vals += vals[:1]
            color = PALETTE[idx % len(PALETTE)]
            ax.plot(angles, vals, linewidth=2.0, label=item.name, color=color)
            ax.fill(angles, vals, alpha=0.10, color=color)

        # Эталонный контур q_i = 1.0
        ax.plot(angles, [1.0] * (n + 1), linestyle="--", linewidth=1.2, color="#7F8C8D", label="Эталон (q = 1.0)")

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8.5, color="#555555")
        ax.set_title(
            f"Относительные характеристики: {report.product_type_label}",
            fontsize=11.5,
            fontweight="bold",
            pad=18,
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False, fontsize=9)
        return self._fig_to_base64(fig, save_path)

    def plot_quality_bar(
        self, report: QualityReport, save_path: Optional[str] = None
    ) -> str:
        # Элементы уже отсортированы по убыванию
        names = [item.name for item in report.items]
        scores = [item.technical_level for item in report.items]

        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        colors = [PALETTE[0] if i == 0 else PALETTE[1] for i in range(len(names))]
        bars = ax.bar(names, scores, color=colors, width=0.55, edgecolor="none")
        ax.set_ylim(0, max(scores) * 1.18 if scores else 1.1)
        ax.set_ylabel("Показатель технического уровня K", fontsize=10)
        ax.set_title(
            f"Рейтинг технического уровня (по убыванию): {report.product_type_label}",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=9.5)

        for bar, sc in zip(bars, scores):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                sc + max(scores) * 0.02,
                f"{sc:.4f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#1B4F72",
            )
        return self._fig_to_base64(fig, save_path)

    def plot_correlation_heatmap(
        self, df: pd.DataFrame, save_path: Optional[str] = None
    ) -> str:
        corr = df.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(6.8, 5.0))
        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        labels = list(corr.columns)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = corr.values[i, j]
                txt_color = "white" if abs(val) > 0.55 else "#111111"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("Матрица парных корреляций Пирсона", fontsize=11.5, fontweight="bold", pad=12)
        return self._fig_to_base64(fig, save_path)

    def plot_model_comparison(
        self, summary: ForecastSummary, save_path: Optional[str] = None
    ) -> str:
        names = [f"Степень {m.degree}" for m in summary.models]
        train_r2 = [m.train_r2 for m in summary.models]
        test_r2 = [m.test_r2 for m in summary.models]

        x = np.arange(len(names))
        w = 0.34
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        b1 = ax.bar(x - w / 2, train_r2, width=w, label="Train R²", color="#2874A6")
        b2 = ax.bar(x + w / 2, test_r2, width=w, label="Test R²", color="#1ABC9C")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10)
        ax.set_ylabel("Коэффициент детерминации R²", fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_title("Сравнение моделей регрессии (оценка переобучения)", fontsize=11, fontweight="bold", pad=14)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=9.5)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
        return self._fig_to_base64(fig, save_path)

    def plot_interval_forecast(
        self,
        xs: List[float],
        ys: List[float],
        feature_name: str,
        target_name: str,
        degree: int,
        save_path: Optional[str] = None,
    ) -> str:
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        ax.plot(xs, ys, color="#1B4F72", linewidth=2.4, marker="o", markersize=3.5)
        ax.fill_between(xs, ys, min(ys) * 0.96, color="#2874A6", alpha=0.10)
        ax.set_xlabel(f"Изменяемый признак: {feature_name}", fontsize=10)
        ax.set_ylabel(f"Прогноз: {target_name}", fontsize=10)
        ax.set_title(
            f"Зависимость {target_name} от {feature_name} (полином степени {degree})",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.4)
        return self._fig_to_base64(fig, save_path)

    def plot_optimization_plan(
        self, sol: TransportationSolution, save_path: Optional[str] = None
    ) -> str:
        alloc = np.array(sol.allocation, dtype=float)
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        im = ax.imshow(alloc, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(sol.consumers)))
        ax.set_yticks(range(len(sol.suppliers)))
        ax.set_xticklabels(sol.consumers, fontsize=10, fontweight="bold")
        ax.set_yticklabels(sol.suppliers, fontsize=10, fontweight="bold")
        ax.set_xlabel("Операторы связи (потребители)", fontsize=10)
        ax.set_ylabel("Производственные линии", fontsize=10)
        ax.set_title(
            f"Оптимальный план поставок ({sol.unit_volume}) | Затраты: {sol.total_cost:,.0f} тыс. руб.",
            fontsize=10.5,
            fontweight="bold",
            pad=12,
        )
        max_v = alloc.max() if alloc.max() > 0 else 1.0
        for i in range(alloc.shape[0]):
            for j in range(alloc.shape[1]):
                val = alloc[i, j]
                txt_color = "white" if val > max_v * 0.55 else "#111111"
                cost_str = f"\n({sol.costs[i][j]:.0f} т.р.)" if sol.costs else ""
                ax.text(j, i, f"{val:.0f}{cost_str}", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=sol.unit_volume)
        return self._fig_to_base64(fig, save_path)

    def plot_capacity_utilization(
        self, sol: TransportationSolution, save_path: Optional[str] = None
    ) -> str:
        x = np.arange(len(sol.suppliers))
        w = 0.35
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
        b1 = ax.bar(x - w / 2, sol.supplier_capacity, width=w, label="Мощность линии", color="#BDC3C7")
        b2 = ax.bar(x + w / 2, sol.supplier_used, width=w, label="Фактическая загрузка", color="#1B4F72")
        ax.set_xticks(x)
        ax.set_xticklabels(sol.suppliers, fontsize=10, fontweight="bold")
        ax.set_ylabel(f"Объём ({sol.unit_volume})", fontsize=10)
        ax.set_ylim(0, max(sol.supplier_capacity) * 1.2)
        ax.set_title("Загрузка производственных линий базовых станций", fontsize=11, fontweight="bold", pad=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", frameon=False, fontsize=9.5)

        for i, bar in enumerate(b2):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + max(sol.supplier_capacity) * 0.02,
                f"{h:.0f} ({sol.supplier_utilization_pct[i]:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1B4F72",
            )
        return self._fig_to_base64(fig, save_path)

    def plot_summary_dashboard(
        self,
        quality_report: QualityReport,
        forecast_summary: ForecastSummary,
        opt_solution: TransportationSolution,
        interval_xy: Dict[str, List[float]],
        save_path: Optional[str] = None,
    ) -> str:
        """Строит обобщённый аналитический дашборд по всем трём задачам ИАС."""
        fig = plt.figure(figsize=(12.0, 8.2))
        fig.suptitle(
            "Обобщённый аналитический дашборд ИАС «РадиоАналитика» (Вариант 23)",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )
        gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28)

        # Панель 1: Рейтинг технического уровня
        ax1 = fig.add_subplot(gs[0, 0])
        names = [it.name for it in quality_report.items]
        scores = [it.technical_level for it in quality_report.items]
        ax1.barh(names[::-1], scores[::-1], color="#2874A6")
        ax1.set_xlim(0, max(scores) * 1.18)
        ax1.set_title(f"1. Технический уровень ({quality_report.product_type_label})", fontsize=10.5, fontweight="bold")
        ax1.set_xlabel("Комплексный показатель K", fontsize=9)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        for i, sc in enumerate(scores[::-1]):
            ax1.text(sc + 0.015, i, f"{sc:.3f}", va="center", fontsize=8.5, fontweight="bold")

        # Панель 2: Сравнение моделей регрессии (Test R2)
        ax2 = fig.add_subplot(gs[0, 1])
        degs = [f"Степ. {m.degree}" for m in forecast_summary.models]
        tr = [m.train_r2 for m in forecast_summary.models]
        te = [m.test_r2 for m in forecast_summary.models]
        x = np.arange(len(degs))
        ax2.bar(x - 0.18, tr, width=0.34, label="Train R²", color="#2874A6")
        ax2.bar(x + 0.18, te, width=0.34, label="Test R²", color="#1ABC9C")
        ax2.set_xticks(x)
        ax2.set_xticklabels(degs, fontsize=9)
        ax2.set_ylim(0, 1.15)
        ax2.set_title("2. Качество моделей прогноза (R²)", fontsize=10.5, fontweight="bold")
        ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        # Панель 3: Интервальный прогноз
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(interval_xy["x"], interval_xy["y"], color="#E67E22", linewidth=2.2)
        ax3.set_title(f"3. Прогноз {forecast_summary.target_column} от {interval_xy['feature']}", fontsize=10.5, fontweight="bold")
        ax3.set_xlabel(interval_xy["feature"], fontsize=9)
        ax3.set_ylabel(forecast_summary.target_column, fontsize=9)
        ax3.grid(True, linestyle="--", alpha=0.4)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)

        # Панель 4: Загрузка производственных линий по оптимальному плану
        ax4 = fig.add_subplot(gs[1, 1])
        x4 = np.arange(len(opt_solution.suppliers))
        ax4.bar(x4 - 0.18, opt_solution.supplier_capacity, width=0.34, label="Мощность", color="#BDC3C7")
        ax4.bar(x4 + 0.18, opt_solution.supplier_used, width=0.34, label="План", color="#1B4F72")
        ax4.set_xticks(x4)
        ax4.set_xticklabels(opt_solution.suppliers, fontsize=9.5, fontweight="bold")
        ax4.set_title(f"4. Оптимизация: мин. затраты {opt_solution.total_cost:,.0f} т.р.", fontsize=10.5, fontweight="bold")
        ax4.set_ylabel(opt_solution.unit_volume, fontsize=9)
        ax4.legend(frameon=False, fontsize=8.5)
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)

        return self._fig_to_base64(fig, save_path)
