"""Репозиторий для чтения и сохранения данных в форматах CSV, JSON и TXT (шаблон Repository)."""

import json
import os
from typing import Any, Dict, List

import pandas as pd

from models.entities import ProductSample, TransportationProblem


class DataRepository:
    """Единая точка доступа к файловому хранилищу входных и выходных данных."""

    def __init__(self, base_dir: str) -> None:
        self.base_dir = base_dir

    def resolve_path(self, filename: str) -> str:
        if os.path.isabs(filename):
            return filename
        return os.path.join(self.base_dir, filename)

    def load_csv(self, filename: str) -> pd.DataFrame:
        path = self.resolve_path(filename)
        return pd.read_csv(path, encoding="utf-8")

    def save_csv(self, df: pd.DataFrame, filename: str) -> str:
        path = self.resolve_path(filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")
        return path

    def load_json(self, filename: str) -> Dict[str, Any]:
        path = self.resolve_path(filename)
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_json(self, payload: Dict[str, Any], filename: str) -> str:
        path = self.resolve_path(filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path

    def load_txt(self, filename: str) -> str:
        path = self.resolve_path(filename)
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def load_product_samples(self, filename: str, criteria_keys: List[str]) -> List[ProductSample]:
        path = self.resolve_path(filename)
        if path.lower().endswith(".json"):
            raw = self.load_json(path)
            records = raw if isinstance(raw, list) else raw.get("samples", [])
            return [
                ProductSample(
                    name=str(rec["name"]),
                    values={k: float(rec[k]) for k in criteria_keys},
                )
                for rec in records
            ]
        df = self.load_csv(path)
        samples: List[ProductSample] = []
        for _, row in df.iterrows():
            samples.append(
                ProductSample(
                    name=str(row["name"]),
                    values={k: float(row[k]) for k in criteria_keys},
                )
            )
        return samples

    def load_transportation_problem(self, filename: str) -> TransportationProblem:
        data = self.load_json(filename)
        return TransportationProblem(
            suppliers=list(data["suppliers"]),
            consumers=list(data["consumers"]),
            supply=[float(x) for x in data["supply"]],
            demand=[float(x) for x in data["demand"]],
            costs=[[float(v) for v in row] for row in data["costs"]],
            unit_volume=data.get("unit_volume", "ед./год"),
            unit_cost=data.get("unit_cost", "тыс. руб./ед."),
        )
