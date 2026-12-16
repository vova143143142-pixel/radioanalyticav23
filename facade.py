"""Фасад информационно-аналитической системы (шаблон Facade)."""

from dataclasses import asdict
import os
from typing import Any, Dict, List, Optional

import pandas as pd

from data.repository import DataRepository
from models.entities import (
    ForecastSummary,
    ProductSample,
    QualityReport,
    TransportationProblem,
    TransportationSolution,
)
from services.forecast import ForecastService
from services.optimization import TransportationOptimizer
from services.quality import ProductCatalogFactory, QualityEvaluator
from services.visualization import VisualizationService


class WirelessIASFacade:
    """Единая точка управления всеми аналитическими модулями ИАС (Вариант 23)."""

    def __init__(self, datasets_dir: str) -> None:
        self.repo = DataRepository(datasets_dir)
        self.quality_evaluator = QualityEvaluator(strategy_key="additive")
        self.forecast_service = ForecastService(test_ratio=0.2, random_seed=42)
        self.optimizer = TransportationOptimizer()
        self.visualizer = VisualizationService()

        # Текущее состояние (кэш последних расчётов для сводного дашборда)
        self.current_samples: Dict[str, List[ProductSample]] = {}
        self.last_quality_report: Optional[QualityReport] = None
        self.last_forecast_summary: Optional[ForecastSummary] = None
        self.last_opt_problem: Optional[TransportationProblem] = None
        self.last_opt_solution: Optional[TransportationSolution] = None
        self.last_interval: Dict[str, Any] = {}

        self._bootstrap_defaults()

    def _bootstrap_defaults(self) -> None:
        """Загружает стартовые наборы данных варианта 23 при запуске системы."""
        for spec in ProductCatalogFactory.get_types():
            ptype = spec["key"]
            _, default_file, criteria = ProductCatalogFactory.get_spec(ptype)
            self.current_samples[ptype] = self.repo.load_product_samples(
                default_file, [c.key for c in criteria]
            )
        self.evaluate_quality("base_stations", "additive")

        df_forecast = self.repo.load_csv("forecast_v23_wireless.csv")
        self.last_forecast_summary = self.forecast_service.fit_dataset(df_forecast, "unit_cost_krub")
        # Стартовый интервальный прогноз по ключевому признаку throughput_gbps
        means = {c: self.last_forecast_summary.feature_stats[c]["mean"] for c in self.last_forecast_summary.feature_columns}
        st = self.last_forecast_summary.feature_stats["throughput_gbps"]
        xs, ys = self.forecast_service.predict_interval(means, "throughput_gbps", st["min"], st["max"], steps=40)
        self.last_interval = {"feature": "throughput_gbps", "x": xs, "y": ys}

        self.last_opt_problem = self.repo.load_transportation_problem("transport_v23.json")
        self.last_opt_solution = self.optimizer.solve(self.last_opt_problem)

    # ── Задача 1: Оценка технического уровня ──
    def get_product_catalog(self) -> Dict[str, Any]:
        out = {}
        for spec in ProductCatalogFactory.get_types():
            ptype = spec["key"]
            label, default_file, criteria = ProductCatalogFactory.get_spec(ptype)
            out[ptype] = {
                "label": label,
                "default_file": default_file,
                "criteria": [asdict(c) for c in criteria],
                "samples": [asdict(s) for s in self.current_samples.get(ptype, [])],
            }
        return out

    def evaluate_quality(
        self,
        product_type: str,
        strategy_key: str = "additive",
        samples: Optional[List[ProductSample]] = None,
    ) -> Dict[str, Any]:
        if samples is not None:
            self.current_samples[product_type] = samples
        self.quality_evaluator.set_strategy(strategy_key)
        report = self.quality_evaluator.evaluate(product_type, self.current_samples[product_type])
        self.last_quality_report = report
        return {
            "report": asdict(report),
            "radar_b64": self.visualizer.plot_quality_radar(report),
            "bar_b64": self.visualizer.plot_quality_bar(report),
        }

    # ── Задача 2: Прогноз динамики показателей ──
    def get_forecast_overview(self) -> Dict[str, Any]:
        assert self.last_forecast_summary is not None and self.forecast_service.df is not None
        return {
            "summary": asdict(self.last_forecast_summary),
            "active_degree": self.forecast_service.active_degree,
            "heatmap_b64": self.visualizer.plot_correlation_heatmap(self.forecast_service.df),
            "comparison_b64": self.visualizer.plot_model_comparison(self.last_forecast_summary),
        }

    def load_custom_forecast_df(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Dict[str, Any]:
        self.last_forecast_summary = self.forecast_service.fit_dataset(df, target_col)
        return self.get_forecast_overview()

    def predict_point(self, feature_values: Dict[str, float], degree: Optional[int] = None) -> Dict[str, Any]:
        deg = degree or self.forecast_service.active_degree
        pred = self.forecast_service.predict_point(feature_values, deg)
        return {
            "target": self.forecast_service.target_col,
            "degree": deg,
            "predicted_value": pred,
        }

    def predict_interval(
        self,
        fixed_values: Dict[str, float],
        varied_feature: str,
        start_val: float,
        end_val: float,
        steps: int = 40,
        degree: Optional[int] = None,
    ) -> Dict[str, Any]:
        deg = degree or self.forecast_service.active_degree
        xs, ys = self.forecast_service.predict_interval(
            fixed_values, varied_feature, start_val, end_val, steps, deg
        )
        self.last_interval = {"feature": varied_feature, "x": xs, "y": ys}
        chart = self.visualizer.plot_interval_forecast(
            xs, ys, varied_feature, self.forecast_service.target_col, deg
        )
        return {"x": xs, "y": ys, "chart_b64": chart, "degree": deg}

    # ── Задача 3: Оптимизация поставок ──
    def solve_optimization(self, problem: Optional[TransportationProblem] = None) -> Dict[str, Any]:
        if problem is not None:
            self.last_opt_problem = problem
        assert self.last_opt_problem is not None
        sol = self.optimizer.solve(self.last_opt_problem)
        self.last_opt_solution = sol
        return {
            "problem": asdict(self.last_opt_problem),
            "solution": asdict(sol),
            "plan_b64": self.visualizer.plot_optimization_plan(sol),
            "utilization_b64": self.visualizer.plot_capacity_utilization(sol),
        }

    # ── Задача 4: Обобщённый дашборд ──
    def get_dashboard(self) -> Dict[str, Any]:
        assert (
            self.last_quality_report is not None
            and self.last_forecast_summary is not None
            and self.last_opt_solution is not None
        )
        dash_b64 = self.visualizer.plot_summary_dashboard(
            self.last_quality_report,
            self.last_forecast_summary,
            self.last_opt_solution,
            self.last_interval,
        )
        best_prod = self.last_quality_report.items[0]
        best_model = next(
            m for m in self.last_forecast_summary.models
            if m.degree == self.forecast_service.active_degree
        )
        return {
            "dashboard_b64": dash_b64,
            "kpis": {
                "best_product": best_prod.name,
                "best_product_score": best_prod.technical_level,
                "product_type": self.last_quality_report.product_type_label,
                "best_model": best_model.model_name,
                "best_model_r2": best_model.test_r2,
                "best_model_rmse": best_model.test_rmse,
                "min_total_cost": self.last_opt_solution.total_cost,
                "total_shipped": sum(self.last_opt_solution.supplier_used),
                "total_capacity": self.last_opt_solution.total_supply,
            },
        }
