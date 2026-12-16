"""Модуль оценки технического уровня (качества продукции) — шаблоны Strategy и Factory Method."""

from abc import ABC, abstractmethod
import math
from typing import Dict, List, Tuple

from models.entities import (
    CriterionSpec,
    ProductSample,
    QualityEvaluationItem,
    QualityReport,
)


class QualityModelStrategy(ABC):
    """Абстрактная стратегия вычисления комплексного показателя технического уровня."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Наименование расчётной модели."""

    @abstractmethod
    def aggregate(
        self, relative_values: Dict[str, float], criteria: List[CriterionSpec]
    ) -> float:
        """Вычисляет интегральный показатель качества по относительным характеристикам."""


class WeightedAdditiveStrategy(QualityModelStrategy):
    """Средневзвешенная арифметическая модель: K = sum(w_i * q_i)."""

    @property
    def name(self) -> str:
        return "Комплексный средневзвешенный арифметический метод"

    def aggregate(
        self, relative_values: Dict[str, float], criteria: List[CriterionSpec]
    ) -> float:
        total_w = sum(c.weight for c in criteria)
        if total_w <= 0:
            return 0.0
        return sum(c.weight * relative_values[c.key] for c in criteria) / total_w


class GeometricIntegralStrategy(QualityModelStrategy):
    """Средневзвешенная геометрическая модель: K = prod(q_i ** w_i)."""

    @property
    def name(self) -> str:
        return "Комплексный средневзвешенный геометрический метод"

    def aggregate(
        self, relative_values: Dict[str, float], criteria: List[CriterionSpec]
    ) -> float:
        total_w = sum(c.weight for c in criteria)
        if total_w <= 0:
            return 0.0
        acc = 1.0
        for c in criteria:
            q = max(relative_values[c.key], 1e-9)
            acc *= q ** (c.weight / total_w)
        return acc


class RadarAreaStrategy(QualityModelStrategy):
    """Метод относительной площади многоугольника качества (радиальной диаграммы)."""

    @property
    def name(self) -> str:
        return "Метод относительной площади радиальной диаграммы"

    def aggregate(
        self, relative_values: Dict[str, float], criteria: List[CriterionSpec]
    ) -> float:
        n = len(criteria)
        if n < 3:
            return WeightedAdditiveStrategy().aggregate(relative_values, criteria)
        qs = [relative_values[c.key] for c in criteria]
        sin_a = math.sin(2.0 * math.pi / n)
        area = 0.5 * sin_a * sum(qs[i] * qs[(i + 1) % n] for i in range(n))
        ref_area = 0.5 * n * sin_a  # Площадь эталонного многоугольника с q_i = 1
        return area / ref_area if ref_area > 0 else 0.0


class ProductCatalogFactory:
    """Фабрика конфигураций типов продукции варианта 23 (шаблон Factory Method)."""

    CATALOG: Dict[str, Tuple[str, str, List[CriterionSpec]]] = {
        "base_stations": (
            "Базовые станции 4G/5G",
            "base_stations.csv",
            [
                CriterionSpec("throughput_gbps", "Пропускная способность", "Гбит/с", "max", 0.25),
                CriterionSpec("tx_power_w", "Выходная мощность", "Вт", "max", 0.15),
                CriterionSpec("power_consumption_w", "Энергопотребление", "Вт", "min", 0.20),
                CriterionSpec("mtbf_khours", "Наработка на отказ (MTBF)", "тыс. ч", "max", 0.15),
                CriterionSpec("weight_kg", "Масса блока", "кг", "min", 0.10),
                CriterionSpec("latency_ms", "Задержка обработки", "мс", "min", 0.15),
            ],
        ),
        "antennas": (
            "Антенны",
            "antennas.csv",
            [
                CriterionSpec("gain_dbi", "Коэффициент усиления", "дБи", "max", 0.25),
                CriterionSpec("vswr", "КСВН", "отн. ед.", "min", 0.20),
                CriterionSpec("bandwidth_mhz", "Ширина полосы частот", "МГц", "max", 0.20),
                CriterionSpec("front_to_back_db", "Подавление задн. лепестка", "дБ", "max", 0.15),
                CriterionSpec("wind_load_kmh", "Макс. ветровая нагрузка", "км/ч", "max", 0.10),
                CriterionSpec("weight_kg", "Масса антенны", "кг", "min", 0.10),
            ],
        ),
        "wifi_routers": (
            "Роутеры Wi-Fi",
            "wifi_routers.csv",
            [
                CriterionSpec("speed_mbps", "Суммарная скорость Wi-Fi", "Мбит/с", "max", 0.25),
                CriterionSpec("mimo_streams", "Потоки MIMO", "шт.", "max", 0.15),
                CriterionSpec("coverage_m2", "Площадь покрытия", "м²", "max", 0.20),
                CriterionSpec("latency_ms", "Средняя задержка", "мс", "min", 0.15),
                CriterionSpec("power_w", "Энергопотребление", "Вт", "min", 0.10),
                CriterionSpec("price_krub", "Стоимость", "тыс. руб.", "min", 0.15),
            ],
        ),
    }

    @classmethod
    def get_types(cls) -> List[Dict[str, str]]:
        return [
            {"key": k, "label": v[0], "default_file": v[1]}
            for k, v in cls.CATALOG.items()
        ]

    @classmethod
    def get_spec(cls, product_type: str) -> Tuple[str, str, List[CriterionSpec]]:
        if product_type not in cls.CATALOG:
            raise ValueError(f"Неизвестный тип продукции: {product_type}")
        return cls.CATALOG[product_type]


class QualityEvaluator:
    """Сервис оценки и ранжирования технического уровня образцов продукции."""

    STRATEGIES: Dict[str, QualityModelStrategy] = {
        "additive": WeightedAdditiveStrategy(),
        "geometric": GeometricIntegralStrategy(),
        "radar_area": RadarAreaStrategy(),
    }

    def __init__(self, strategy_key: str = "additive") -> None:
        self.set_strategy(strategy_key)

    def set_strategy(self, strategy_key: str) -> None:
        if strategy_key not in self.STRATEGIES:
            raise ValueError(f"Неизвестная модель оценки: {strategy_key}")
        self._strategy = self.STRATEGIES[strategy_key]

    def evaluate(
        self,
        product_type: str,
        samples: List[ProductSample],
        custom_reference: Dict[str, float] | None = None,
    ) -> QualityReport:
        label, _, criteria = ProductCatalogFactory.get_spec(product_type)
        if not samples:
            raise ValueError("Список образцов для оценки не может быть пустым.")

        # Определение базовых (эталонных) значений по лучшим показателям среди выборки
        ref: Dict[str, float] = {}
        for c in criteria:
            if custom_reference and c.key in custom_reference:
                ref[c.key] = float(custom_reference[c.key])
            else:
                vals = [s.values[c.key] for s in samples]
                ref[c.key] = max(vals) if c.direction == "max" else min(vals)

        items: List[QualityEvaluationItem] = []
        for s in samples:
            rel: Dict[str, float] = {}
            for c in criteria:
                val = s.values[c.key]
                base_val = ref[c.key]
                if c.direction == "max":
                    q = val / base_val if base_val != 0 else 0.0
                else:
                    q = base_val / val if val != 0 else 0.0
                rel[c.key] = round(q, 4)

            score = round(self._strategy.aggregate(rel, criteria), 4)
            items.append(
                QualityEvaluationItem(
                    name=s.name,
                    raw_values=dict(s.values),
                    relative_values=rel,
                    technical_level=score,
                )
            )

        # Сортировка по убыванию показателя технического уровня
        items.sort(key=lambda x: x.technical_level, reverse=True)
        for idx, item in enumerate(items, start=1):
            item.rank = idx

        return QualityReport(
            product_type=product_type,
            product_type_label=label,
            model_name=self._strategy.name,
            criteria=criteria,
            reference_values=ref,
            items=items,
        )
