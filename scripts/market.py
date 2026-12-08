
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.crr import (
    build_stock_tree,
    risk_neutral_probabilities,
    build_gap_price_tree,
    crr_step_parameters,
    build_gap_hedge_tree,
    simulate_hedge_with_costs,
)
from math import comb
from scipy.optimize import minimize_scalar
from scipy.stats import binom

def main():
    with (ROOT / "config_market.json").open() as f:
        config = json.load(f)

    with (ROOT / "results_market/summary.json").open() as f:
        summary = json.load(f)

    spot = float(config["spot"])
    rate = float(config["rate"])
    maturity = float(config["maturity"])
    pay_strike = float(config["pay_strike"])
    trigger = float(config["trigger"])

    # Recovered distribution from experiment 6 (401 states).
    probability_file = (
        ROOT / "results_market/probabilities_experiment_6.csv"
    )

    states = []
    probabilities = []

    with probability_file.open(newline="") as f:
        for row in csv.DictReader(f):
            states.append(float(row["terminal_price"]))
            probabilities.append(
                float(row["risk_neutral_probability"])
            )

    states = np.array(states)
    probabilities = np.array(probabilities)
    probabilities /= probabilities.sum()

    # Logarithm is undefined at zero.
    if np.any((states <= 0) & (probabilities > 1e-12)):
        raise ValueError("Positive probability at nonpositive price")

    mask = states > 0
    log_returns = np.log(states[mask] / spot)
    weights = probabilities[mask]

    mean_log_return = np.sum(weights * log_returns)

    log_variance = np.sum(
        weights * (log_returns - mean_log_return) ** 2
    )

    volatility = np.sqrt(log_variance / maturity)

    recovered_price = float(summary["runs"][6]["gap_price"])

    print(f"Recovered gap price: {recovered_price:.4f}")
    print(f"Effective volatility: {volatility:.2%}")
    print()
    print("CRR comparison:")

    for steps in [25, 50, 100, 200]:
        up, down, dt = crr_step_parameters(
            volatility, maturity, steps
        )

        stock_tree = build_stock_tree(
            spot, up, down, steps
        )

        q = risk_neutral_probabilities(
            spot, up, down, rate, dt
        )

        value_tree = build_gap_price_tree(
            stock_tree,
            q,
            rate,
            dt,
            pay_strike,
            trigger,
        )

        crr_price = float(value_tree[0][0])
        difference = crr_price - recovered_price

        print(
            f"N={steps:3d} "
            f"CRR={crr_price:10.4f} "
            f"Difference={difference:+10.4f}"
        )

    def print_tail_stats(name, prices, weights):
        active = prices > trigger

        probability = float(weights[active].sum())

        if probability > 0:
            mean_payoff = float(
                np.sum(
                    weights[active]
                    * (prices[active] - pay_strike)
                ) / probability
            )
        else:
            mean_payoff = 0.0

        price = (
            np.exp(-rate * maturity)
            * probability
            * mean_payoff
        )

        print(f"\n{name}:")
        print(f"  P(ST > {trigger:.0f}): {probability:.4%}")
        print(f"  Conditional payoff: {mean_payoff:.4f}")
        print(f"  Option price: {price:.4f}")

    # Recovered risk-neutral distribution.
    print_tail_stats(
        "Recovered distribution",
        states,
        probabilities,
    )

    # CRR distribution from the last iteration (N=200).
    q_down, q_up = q

    terminal_probabilities = np.array([
        comb(steps, j)
        * q_up**j
        * q_down**(steps - j)
        for j in range(steps + 1)
    ])

    terminal_probabilities /= terminal_probabilities.sum()

    print_tail_stats(
        f"CRR distribution (N={steps})",
        stock_tree[-1],
        terminal_probabilities,
    )


    # Compare CRR call prices with observed market quotes.
    with (ROOT / config["quotes"]).open(newline="") as f:
        quotes = list(csv.DictReader(f))

    strikes = np.array([
        float(row["strike"]) for row in quotes
    ])
    bids = np.array([
        float(row["bid"]) for row in quotes
    ])
    asks = np.array([
        float(row["ask"]) for row in quotes
    ])

    mids = (bids + asks) / 2.0

    # CRR terminal prices and their probabilities
    # were calculated above for N=200.
    terminal_prices = stock_tree[-1]

    call_payoffs = np.maximum(
        terminal_prices[None, :] - strikes[:, None],
        0.0,
    )

    model_prices = np.exp(-rate * maturity) * np.sum(
        call_payoffs * terminal_probabilities[None, :],
        axis=1,
    )

    errors = model_prices - mids
    inside_spread = (
        (model_prices >= bids)
        & (model_prices <= asks)
    )

    print("\nCRR fit to market call prices:")
    print(f"Mean absolute error: {np.mean(np.abs(errors)):.4f}")
    print(f"Maximum absolute error: {np.max(np.abs(errors)):.4f}")
    print(f"Inside bid-ask: {np.mean(inside_spread):.2%}")

    print("\nSelected strikes:")
    print("Strike    Market mid    CRR price    Difference")

    for strike in [3800, 3900, 4000, 4100, 4200]:
        indices = np.where(np.isclose(strikes, strike))[0]

        if len(indices) == 0:
            continue

        i = indices[0]

        print(
            f"{strikes[i]:6.0f} "
            f"{mids[i]:13.4f} "
            f"{model_prices[i]:12.4f} "
            f"{errors[i]:+12.4f}"
        )


    # Calibrate CRR volatility to market call prices.
    n_steps = 200
    discount = np.exp(-rate * maturity)

    def evaluate_sigma(sigma):
        up, down, dt = crr_step_parameters(
            sigma, maturity, n_steps
        )

        tree = build_stock_tree(
            spot, up, down, n_steps
        )

        q = risk_neutral_probabilities(
            spot, up, down, rate, dt
        )

        q_down, q_up = q

        weights = binom.pmf(
            np.arange(n_steps + 1),
            n_steps,
            q_up,
        )

        call_payoffs = np.maximum(
            tree[-1][None, :] - strikes[:, None],
            0.0,
        )

        call_prices = discount * np.sum(
            call_payoffs * weights[None, :],
            axis=1,
        )

        return call_prices, tree, q, dt

    def objective(sigma):
        prices, _, _, _ = evaluate_sigma(sigma)
        return float(np.mean((prices - mids) ** 2))

    result = minimize_scalar(
        objective,
        bounds=(0.05, 0.60),
        method="bounded",
        options={"xatol": 1e-5},
    )

    if not result.success:
        raise RuntimeError(result.message)

    fitted_sigma = float(result.x)

    prices, tree, q, dt = evaluate_sigma(fitted_sigma)

    errors = prices - mids
    inside = (prices >= bids) & (prices <= asks)

    fitted_values = build_gap_price_tree(
        tree,
        q,
        rate,
        dt,
        pay_strike,
        trigger,
    )

    fitted_gap_price = float(fitted_values[0][0])

    print("\nCalibrated CRR:")
    print(f"Volatility: {fitted_sigma:.2%}")
    print(f"Call MAE: {np.mean(np.abs(errors)):.4f}")
    print(f"Inside bid-ask: {np.mean(inside):.2%}")
    print(f"Gap CRR price: {fitted_gap_price:.4f}")
    print(f"Gap recovered price: {recovered_price:.4f}")
    print(
        f"Gap difference: "
        f"{fitted_gap_price - recovered_price:+.4f}"
    )


    # Hedging experiment with calibrated CRR parameters.
    delta_tree, cash_tree = build_gap_hedge_tree(
        tree,
        fitted_values,
    )

    rng = np.random.default_rng(42)
    n_paths = 5000

    q_down, q_up = q

    # Generate the same paths for all strategies.
    random_moves = (
        rng.random((n_paths, n_steps)) < q_up
    )

    paths = [
        "".join("U" if move else "D" for move in row)
        for row in random_moves
    ]

    print("\nCalibrated CRR hedging experiment:")
    print(
        f"{'Fee':>6} {'Every':>6} "
        f"{'MeanAbs':>12} {'MaxAbs':>12} "
        f"{'MeanErr':>12} {'MeanFees':>12}"
    )

    hedge_results = []

    for fee_rate in [0.0, 0.001]:
        for interval in [1, 5, 20, n_steps]:
            errors = []
            fees = []

            for path in paths:
                wealth, payoff, error, total_fees = (
                    simulate_hedge_with_costs(
                        stock_tree=tree,
                        delta_tree=delta_tree,
                        cash_tree=cash_tree,
                        path=path,
                        rate=rate,
                        dt=dt,
                        pay_strike=pay_strike,
                        trigger=trigger,
                        rebalance_every=interval,
                        fee_rate=fee_rate,
                    )
                )

                errors.append(error)
                fees.append(total_fees)

            errors = np.array(errors)
            fees = np.array(fees)


            abs_errors = np.abs(errors)

            standard_error = (
                np.std(abs_errors, ddof=1)
                / np.sqrt(len(abs_errors))
            )

            print(
                f"95% CI for mean absolute error: "
                f"{np.mean(abs_errors) - 1.96 * standard_error:.4f} "
                f"to "
                f"{np.mean(abs_errors) + 1.96 * standard_error:.4f}"
            )

            hedge_results.append({
                "fee_rate": fee_rate,
                "rebalance_every": interval,
                "mean_abs_error": float(np.mean(np.abs(errors))),
                "max_abs_error": float(np.max(np.abs(errors))),
                "mean_error": float(np.mean(errors)),
                "mean_fees": float(np.mean(fees)),
            })


            print(
                f"{fee_rate * 100:5.1f}% "
                f"{interval:6d} "
                f"{np.mean(np.abs(errors)):12.4f} "
                f"{np.max(np.abs(errors)):12.4f} "
                f"{np.mean(errors):12.4f} "
                f"{np.mean(fees):12.4f}"
            )

    output_dir = ROOT / "results_market"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "crr_hedging_experiment.csv"

    fieldnames = [
        "fee_rate",
        "rebalance_every",
        "mean_abs_error",
        "max_abs_error",
        "mean_error",
        "mean_fees",
    ]

    with output_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(hedge_results)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
