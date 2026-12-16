"""Модели предметной области ИАС предприятия-производителя оборудования беспроводной связи."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CriterionSpec:
    """Описание характеристики (показателя) продукции."""

    key: str
    label: str
    unit: str
    direction: str  # "max" (больше — лучше) или "min" (меньше — лучше)
    weight: float


@dataclass
class ProductSample:
    """Образец продукции с набором количественных характеристик."""

    name: str
    values: Dict[str, float]


@dataclass
class QualityEvaluationItem:
    """Результат оценки одного образца продукции."""

    name: str
    raw_values: Dict[str, float]
    relative_values: Dict[str, float]
    technical_level: float
    rank: int = 0


@dataclass
class QualityReport:
    """Сводный результат оценки технического уровня по выбранному типу продукции."""

    product_type: str
    product_type_label: str
    model_name: str
    criteria: List[CriterionSpec]
    reference_values: Dict[str, float]
    items: List[QualityEvaluationItem] = field(default_factory=list)


@dataclass
class RegressionModelMetrics:
    """Метрики качества регрессионной модели на обучающей и тестовой выборках."""

    model_name: str
    degree: int
    train_r2: float
    test_r2: float
    train_rmse: float
    test_rmse: float
    train_mae: float
    test_mae: float
    overfit_gap: float
    n_features_poly: int
    formula_text: str


@dataclass
class ForecastSummary:
    """Сводные результаты анализа и моделирования динамики показателя."""

    target_column: str
    feature_columns: List[str]
    n_rows: int
    correlations: Dict[str, float]
    feature_stats: Dict[str, Dict[str, float]]
    models: List[RegressionModelMetrics]
    recommended_model: str


@dataclass
class TransportationProblem:
    """Входные данные транспортной задачи линейного программирования."""

    suppliers: List[str]
    consumers: List[str]
    supply: List[float]
    demand: List[float]
    costs: List[List[float]]
    unit_volume: str = "ед./год"
    unit_cost: str = "тыс. руб./ед."


@dataclass
class TransportationSolution:
    """Результат решения транспортной задачи."""

    success: bool
    status_message: str
    total_cost: float
    allocation: List[List[float]]
    supplier_used: List[float]
    supplier_capacity: List[float]
    supplier_utilization_pct: List[float]
    consumer_received: List[float]
    consumer_demand: List[float]
    total_supply: float
    total_demand: float
    balance_type: str  # "closed", "excess_supply", "excess_demand"
    suppliers: List[str]
    consumers: List[str]
    unit_volume: str = "ед./год"
    unit_cost: str = "тыс. руб./ед."
    costs: Optional[List[List[float]]] = None
