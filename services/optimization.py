"""Модуль оптимизации процесса поставок (транспортная задача линейного программирования)."""

from typing import List

import numpy as np
from scipy.optimize import linprog

from models.entities import TransportationProblem, TransportationSolution


class TransportationOptimizer:
    """Решатель транспортной задачи линейного программирования на базе SciPy HiGHS."""

    def solve(self, problem: TransportationProblem) -> TransportationSolution:
        m = len(problem.suppliers)
        n = len(problem.consumers)
        if m == 0 or n == 0:
            raise ValueError("Число поставщиков и потребителей должно быть больше нуля.")

        supply = np.array(problem.supply, dtype=float)
        demand = np.array(problem.demand, dtype=float)
        costs = np.array(problem.costs, dtype=float)
        if costs.shape != (m, n):
            raise ValueError(f"Размер матрицы затрат {costs.shape} не соответствует ({m}, {n}).")

        total_supply = float(np.sum(supply))
        total_demand = float(np.sum(demand))

        if abs(total_supply - total_demand) < 1e-6:
            balance_type = "closed"
        elif total_supply > total_demand:
            balance_type = "excess_supply"
        else:
            balance_type = "excess_demand"

        # Вектор целевой функции c (разворачиваем матрицу затрат построчно)
        c = costs.flatten()

        # Ограничения по мощностям поставщиков: sum_j x_ij <= supply_i
        A_ub = np.zeros((m, m * n), dtype=float)
        for i in range(m):
            A_ub[i, i * n : (i + 1) * n] = 1.0
        b_ub = supply.copy()

        # Ограничения по спросу потребителей:
        # Если суммарная мощность >= спроса — полное удовлетворение спроса: sum_i x_ij = demand_j
        # Если дефицит мощности — удовлетворяем максимально возможный объём, но не выше спроса
        if balance_type in ("closed", "excess_supply"):
            A_eq = np.zeros((n, m * n), dtype=float)
            for j in range(n):
                A_eq[j, j::n] = 1.0
            b_eq = demand.copy()
            res = linprog(
                c=c,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=(0, None),
                method="highs",
            )
        else:
            # Дефицит мощности: все мощности используются полностью, спрос ограничен сверху
            A_cons = np.zeros((n, m * n), dtype=float)
            for j in range(n):
                A_cons[j, j::n] = 1.0
            A_eq = A_ub
            b_eq = supply.copy()
            res = linprog(
                c=c,
                A_ub=A_cons,
                b_ub=demand.copy(),
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=(0, None),
                method="highs",
            )

        if not res.success or res.x is None:
            return TransportationSolution(
                success=False,
                status_message=f"Решение не найдено: {res.message}",
                total_cost=0.0,
                allocation=[[0.0] * n for _ in range(m)],
                supplier_used=[0.0] * m,
                supplier_capacity=list(problem.supply),
                supplier_utilization_pct=[0.0] * m,
                consumer_received=[0.0] * n,
                consumer_demand=list(problem.demand),
                total_supply=total_supply,
                total_demand=total_demand,
                balance_type=balance_type,
                suppliers=list(problem.suppliers),
                consumers=list(problem.consumers),
                unit_volume=problem.unit_volume,
                unit_cost=problem.unit_cost,
                costs=[list(r) for r in problem.costs],
            )

        alloc_matrix = np.round(res.x.reshape((m, n)), 2)
        # Убираем отрицательный ноль (-0.0)
        alloc_matrix[np.abs(alloc_matrix) < 1e-6] = 0.0

        supplier_used: List[float] = [round(float(x), 2) for x in alloc_matrix.sum(axis=1)]
        consumer_received: List[float] = [round(float(x), 2) for x in alloc_matrix.sum(axis=0)]
        util_pct = [
            round(100.0 * u / cap, 1) if cap > 0 else 0.0
            for u, cap in zip(supplier_used, problem.supply)
        ]

        return TransportationSolution(
            success=True,
            status_message="Оптимальный план поставок успешно найден (метод HiGHS).",
            total_cost=round(float(res.fun), 2),
            allocation=alloc_matrix.tolist(),
            supplier_used=supplier_used,
            supplier_capacity=list(problem.supply),
            supplier_utilization_pct=util_pct,
            consumer_received=consumer_received,
            consumer_demand=list(problem.demand),
            total_supply=total_supply,
            total_demand=total_demand,
            balance_type=balance_type,
            suppliers=list(problem.suppliers),
            consumers=list(problem.consumers),
            unit_volume=problem.unit_volume,
            unit_cost=problem.unit_cost,
            costs=[list(r) for r in problem.costs],
        )
