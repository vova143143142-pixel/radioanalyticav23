"""Модуль прогнозирования динамики показателей (линейная и полиномиальная регрессия)."""

from itertools import combinations_with_replacement
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from models.entities import ForecastSummary, RegressionModelMetrics


class PolynomialDesignMatrix:
    """Генератор матрицы полиномиальных признаков заданной степени без внешних зависимостей."""

    def __init__(self, degree: int, feature_names: List[str]) -> None:
        self.degree = degree
        self.feature_names = feature_names
        self.term_indices: List[Tuple[int, ...]] = []
        self.term_names: List[str] = ["1"]
        n_f = len(feature_names)
        for d in range(1, degree + 1):
            for comb in combinations_with_replacement(range(n_f), d):
                self.term_indices.append(comb)
                self.term_names.append(self._format_comb(comb))

    def _format_comb(self, comb: Tuple[int, ...]) -> str:
        counts: Dict[int, int] = {}
        for idx in comb:
            counts[idx] = counts.get(idx, 0) + 1
        parts = []
        for idx, p in counts.items():
            name = self.feature_names[idx]
            parts.append(f"{name}^{p}" if p > 1 else name)
        return "*".join(parts)

    def transform(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        cols = [np.ones((n_samples, 1), dtype=float)]
        for comb in self.term_indices:
            col = np.ones(n_samples, dtype=float)
            for idx in comb:
                col = col * X[:, idx]
            cols.append(col.reshape(-1, 1))
        return np.hstack(cols)


class RegressionModel:
    """Обучаемая модель регрессии (МНК на базе сингулярного разложения numpy.linalg.lstsq)."""

    def __init__(self, degree: int, feature_names: List[str]) -> None:
        self.degree = degree
        self.feature_names = feature_names
        self.builder = PolynomialDesignMatrix(degree, feature_names)
        self.coef_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegressionModel":
        # Стандартизация признаков для численной устойчивости полиномиальной регрессии
        self.means_ = X.mean(axis=0)
        self.stds_ = np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
        X_norm = (X - self.means_) / self.stds_
        Phi = self.builder.transform(X_norm)
        self.coef_, _, _, _ = np.linalg.lstsq(Phi, y, rcond=None)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None and self.means_ is not None and self.stds_ is not None
        X_norm = (X - self.means_) / self.stds_
        Phi = self.builder.transform(X_norm)
        return Phi @ self.coef_

    def get_raw_linear_formula(self, X: np.ndarray, y: np.ndarray, target_name: str) -> str:
        """Возвращает уравнение регрессии в исходном масштабе признаков."""
        Phi_raw = self.builder.transform(X)
        raw_coef, _, _, _ = np.linalg.lstsq(Phi_raw, y, rcond=None)
        terms = [f"{raw_coef[0]:.4f}"]
        for coef, tname in zip(raw_coef[1:], self.builder.term_names[1:]):
            if abs(coef) < 1e-6:
                continue
            sign = " + " if coef >= 0 else " - "
            terms.append(f"{sign}{abs(coef):.4f}·{tname}")
        return f"{target_name} = " + "".join(terms)


class ForecastService:
    """Сервис разведочного анализа данных, выбора регрессионной модели и прогнозирования."""

    def __init__(self, test_ratio: float = 0.2, random_seed: int = 42) -> None:
        self.test_ratio = test_ratio
        self.random_seed = random_seed
        self.df: pd.DataFrame | None = None
        self.target_col: str = ""
        self.feature_cols: List[str] = []
        self.models: Dict[int, RegressionModel] = {}
        self.summary: ForecastSummary | None = None
        self.active_degree: int = 2
        self.split_data: Dict[str, np.ndarray] = {}

    @staticmethod
    def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
        residuals = y_true - y_pred
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        mae = float(np.mean(np.abs(residuals)))
        return round(r2, 4), round(rmse, 4), round(mae, 4)

    def fit_dataset(self, df: pd.DataFrame, target_col: str | None = None) -> ForecastSummary:
        numeric_df = df.select_dtypes(include=[np.number]).dropna().reset_index(drop=True)
        if numeric_df.shape[1] < 2:
            raise ValueError("Датасет должен содержать как минимум 1 признак и 1 целевую переменную.")

        self.df = numeric_df
        self.target_col = target_col if (target_col and target_col in numeric_df.columns) else numeric_df.columns[-1]
        self.feature_cols = [c for c in numeric_df.columns if c != self.target_col]

        # Парные корреляции Пирсона с целевой переменной
        corr_series = numeric_df.corr(numeric_only=True)[self.target_col].drop(self.target_col)
        correlations = {k: round(float(v), 4) for k, v in corr_series.items()}

        # Описательные статистики признаков
        feature_stats: Dict[str, Dict[str, float]] = {}
        for col in self.feature_cols:
            s = numeric_df[col]
            feature_stats[col] = {
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
                "mean": round(float(s.mean()), 2),
                "std": round(float(s.std()), 2),
                "median": round(float(s.median()), 2),
            }

        # Разделение на обучающую и тестовую выборки
        X = numeric_df[self.feature_cols].to_numpy(dtype=float)
        y = numeric_df[self.target_col].to_numpy(dtype=float)
        rng = np.random.default_rng(self.random_seed)
        idx = np.arange(len(numeric_df))
        rng.shuffle(idx)
        n_test = max(10, int(len(idx) * self.test_ratio))
        test_idx, train_idx = idx[:n_test], idx[n_test:]
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        self.split_data = {
            "X_train": X_train, "y_train": y_train,
            "X_test": X_test, "y_test": y_test,
        }

        # Обучение и сравнение линейной (d=1) и полиномиальных (d=2, d=3) моделей
        self.models = {}
        metrics_list: List[RegressionModelMetrics] = []
        degree_names = {
            1: "Линейная регрессия (степень 1)",
            2: "Полиномиальная регрессия (степень 2)",
            3: "Полиномиальная регрессия (степень 3)",
        }

        for deg in (1, 2, 3):
            model = RegressionModel(deg, self.feature_cols).fit(X_train, y_train)
            self.models[deg] = model
            tr_r2, tr_rmse, tr_mae = self._metrics(y_train, model.predict(X_train))
            te_r2, te_rmse, te_mae = self._metrics(y_test, model.predict(X_test))
            formula = model.get_raw_linear_formula(X_train, y_train, self.target_col)
            metrics_list.append(
                RegressionModelMetrics(
                    model_name=degree_names[deg],
                    degree=deg,
                    train_r2=tr_r2,
                    test_r2=te_r2,
                    train_rmse=tr_rmse,
                    test_rmse=te_rmse,
                    train_mae=tr_mae,
                    test_mae=te_mae,
                    overfit_gap=round(tr_r2 - te_r2, 4),
                    n_features_poly=len(model.builder.term_names),
                    formula_text=formula,
                )
            )

        # Выбор лучшей модели по максимальному R2 на тесте при контроле переобучения
        best = max(metrics_list, key=lambda m: (m.test_r2 - max(0.0, m.overfit_gap - 0.05)))
        self.active_degree = best.degree

        self.summary = ForecastSummary(
            target_column=self.target_col,
            feature_columns=self.feature_cols,
            n_rows=len(numeric_df),
            correlations=correlations,
            feature_stats=feature_stats,
            models=metrics_list,
            recommended_model=best.model_name,
        )
        return self.summary

    def predict_point(self, feature_values: Dict[str, float], degree: int | None = None) -> float:
        deg = degree or self.active_degree
        model = self.models[deg]
        row = np.array([[float(feature_values[c]) for c in self.feature_cols]], dtype=float)
        return round(float(model.predict(row)[0]), 2)

    def predict_interval(
        self,
        fixed_values: Dict[str, float],
        varied_feature: str,
        start_val: float,
        end_val: float,
        steps: int = 50,
        degree: int | None = None,
    ) -> Tuple[List[float], List[float]]:
        if varied_feature not in self.feature_cols:
            raise ValueError(f"Неизвестный признак: {varied_feature}")
        deg = degree or self.active_degree
        model = self.models[deg]
        grid = np.linspace(float(start_val), float(end_val), max(5, int(steps)))
        X_grid = np.zeros((len(grid), len(self.feature_cols)), dtype=float)
        for j, col in enumerate(self.feature_cols):
            X_grid[:, j] = grid if col == varied_feature else float(fixed_values[col])
        preds = model.predict(X_grid)
        return [round(float(x), 3) for x in grid], [round(float(y), 2) for y in preds]
