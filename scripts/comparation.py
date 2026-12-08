
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.crr import (
    build_stock_tree,
    risk_neutral_probabilities,
    build_gap_price_tree,
    build_gap_hedge_tree,
    crr_step_parameters,
    simulate_sparse_hedge_path,
    simulate_hedge_with_costs,
)


SPOT = 100.0
RATE = 0.05
VOLATILITY = 0.20
MATURITY = 1.0

PAY_STRIKE = 100.0
TRIGGER = 110.0


def build_model(steps):
    up, down, dt = crr_step_parameters(
        VOLATILITY, MATURITY, steps
    )

    stock_tree = build_stock_tree(
        SPOT, up, down, steps
    )

    q = risk_neutral_probabilities(
        SPOT, up, down, RATE, dt
    )

    value_tree = build_gap_price_tree(
        stock_tree, q, RATE, dt,
        PAY_STRIKE, TRIGGER,
    )

    return stock_tree, value_tree, q, dt


def main():
    print("Gap option price by tree size:")

    for steps in [2, 10, 50, 100]:
        _, value_tree, _, _ = build_model(steps)

        print(
            f"N={steps:3d}: "
            f"price={value_tree[0][0]:.4f}"
        )

    print("\nHedging errors for N=10:")

    steps = 10
    stock_tree, value_tree, q, dt = build_model(steps)

    delta_tree, cash_tree = build_gap_hedge_tree(
        stock_tree, value_tree
    )

    q_down, q_up = q

    for interval in [1, 2, 5, 10]:
        expected_abs_error = 0.0
        max_abs_error = 0.0

        for moves in product("DU", repeat=steps):
            path = "".join(moves)

            _, _, error = simulate_sparse_hedge_path(
                stock_tree,
                delta_tree,
                cash_tree,
                path,
                RATE,
                dt,
                PAY_STRIKE,
                TRIGGER,
                rebalance_every=interval,
            )

            weight = (
                q_up ** path.count("U")
                * q_down ** path.count("D")
            )

            expected_abs_error += weight * abs(error)
            max_abs_error = max(max_abs_error, abs(error))

        print(
            f"Every {interval:2d} steps: "
            f"E_Q|error|={expected_abs_error:.4f}, "
            f"max|error|={max_abs_error:.4f}"
        )


def compare_with_costs():
    steps = 10

    stock_tree, value_tree, q, dt = build_model(steps)

    delta_tree, cash_tree = build_gap_hedge_tree(
        stock_tree, value_tree
    )

    q_down, q_up = q

    # Generate all paths and their risk-neutral probabilities.
    paths = []

    for moves in product("DU", repeat=steps):
        path = "".join(moves)

        weight = (
            q_up ** path.count("U")
            * q_down ** path.count("D")
        )

        paths.append((path, weight))

    print("\nTransaction cost experiment:")
    print(
        f"{'Fee':>6} {'Every':>6} "
        f"{'MeanAbs':>10} {'MaxAbs':>10} "
        f"{'MeanErr':>10} {'MeanFees':>10}"
    )

    for fee_rate in [0.0, 0.001, 0.005]:
        for interval in [1, 2, 5, 10]:
            mean_abs_error = 0.0
            mean_error = 0.0
            max_abs_error = 0.0
            mean_fees = 0.0

            for path, weight in paths:
                wealth, payoff, error, fees = (
                    simulate_hedge_with_costs(
                        stock_tree=stock_tree,
                        delta_tree=delta_tree,
                        cash_tree=cash_tree,
                        path=path,
                        rate=RATE,
                        dt=dt,
                        pay_strike=PAY_STRIKE,
                        trigger=TRIGGER,
                        rebalance_every=interval,
                        fee_rate=fee_rate,
                    )
                )

                mean_abs_error += weight * abs(error)
                mean_error += weight * error
                mean_fees += weight * fees

                max_abs_error = max(
                    max_abs_error, abs(error)
                )

            print(
                f"{fee_rate * 100:5.1f}% "
                f"{interval:6d} "
                f"{mean_abs_error:10.4f} "
                f"{max_abs_error:10.4f} "
                f"{mean_error:10.4f} "
                f"{mean_fees:10.4f}"
            )


if __name__ == "__main__":
    main()
    compare_with_costs()