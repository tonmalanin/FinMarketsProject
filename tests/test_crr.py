
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)
from crr import (
    build_stock_tree,
    risk_neutral_probabilities,
    gap_payoff,
    build_gap_price_tree,
)
from crr import build_gap_hedge_tree
from crr import simulate_hedge_path
from crr import simulate_static_hedge_path
from crr import (
    crr_step_parameters,
    simulate_sparse_hedge_path,
)
from crr import simulate_hedge_with_costs


def test_two_step_tree():
    tree = build_stock_tree(
        spot=100.0,
        up=1.2,
        down=0.8,
        steps=2,
    )

    assert len(tree) == 3

    np.testing.assert_allclose(tree[0], [100.0])
    np.testing.assert_allclose(tree[1], [80.0, 120.0])
    np.testing.assert_allclose(tree[2], [64.0, 96.0, 144.0])



def test_risk_neutral_probabilities():
    q = risk_neutral_probabilities(
        spot=100.0,
        up=1.2,
        down=0.8,
        rate=0.0,
        dt=1.0,
    )

    np.testing.assert_allclose(
        q,
        [0.5, 0.5],
        atol=1e-8,
    )


def test_gap_option_pricing():
    stock_tree = build_stock_tree(
        spot=100.0,
        up=1.2,
        down=0.8,
        steps=2,
    )

    q = risk_neutral_probabilities(
        spot=100.0,
        up=1.2,
        down=0.8,
        rate=0.0,
        dt=1.0,
    )

    value_tree = build_gap_price_tree(
        stock_tree=stock_tree,
        probabilities=q,
        rate=0.0,
        dt=1.0,
        pay_strike=100.0,
        trigger=110.0,
    )

    np.testing.assert_allclose(
        value_tree[2],
        [0.0, 0.0, 44.0],
        atol=1e-8,
    )

    np.testing.assert_allclose(
        value_tree[1],
        [0.0, 22.0],
        atol=1e-8,
    )

    np.testing.assert_allclose(
        value_tree[0],
        [11.0],
        atol=1e-8,
    )


def test_gap_hedging():
    stock_tree = build_stock_tree(
        spot=100.0,
        up=1.2,
        down=0.8,
        steps=2,
    )

    q = risk_neutral_probabilities(
        spot=100.0,
        up=1.2,
        down=0.8,
        rate=0.0,
        dt=1.0,
    )

    value_tree = build_gap_price_tree(
        stock_tree=stock_tree,
        probabilities=q,
        rate=0.0,
        dt=1.0,
        pay_strike=100.0,
        trigger=110.0,
    )

    delta_tree, cash_tree = build_gap_hedge_tree(
        stock_tree,
        value_tree,
    )

    # Initial replicating portfolio.
    np.testing.assert_allclose(delta_tree[0], [0.55])
    np.testing.assert_allclose(cash_tree[0], [-44.0])

    # Portfolios after the first price movement.
    np.testing.assert_allclose(
        delta_tree[1],
        [0.0, 11.0 / 12.0],
    )
    np.testing.assert_allclose(
        cash_tree[1],
        [0.0, -88.0],
    )

    # Verify replication in both possible next states
    # at every nonterminal node.
    for t in range(len(delta_tree)):
        for j in range(len(delta_tree[t])):
            delta = delta_tree[t][j]
            cash = cash_tree[t][j]

            down_value = (
                delta * stock_tree[t + 1][j] + cash
            )
            up_value = (
                delta * stock_tree[t + 1][j + 1] + cash
            )

            np.testing.assert_allclose(
                down_value,
                value_tree[t + 1][j],
                atol=1e-8,
            )

            np.testing.assert_allclose(
                up_value,
                value_tree[t + 1][j + 1],
                atol=1e-8,
            )


def test_hedge_all_paths():
    for rate in [0.0, 0.05]:
        stock_tree = build_stock_tree(
            spot=100.0,
            up=1.2,
            down=0.8,
            steps=2,
        )

        q = risk_neutral_probabilities(
            spot=100.0,
            up=1.2,
            down=0.8,
            rate=rate,
            dt=1.0,
        )

        value_tree = build_gap_price_tree(
            stock_tree=stock_tree,
            probabilities=q,
            rate=rate,
            dt=1.0,
            pay_strike=100.0,
            trigger=110.0,
        )

        delta_tree, cash_tree = build_gap_hedge_tree(
            stock_tree,
            value_tree,
        )

        for path in ["DD", "DU", "UD", "UU"]:
            wealth, payoff, error = simulate_hedge_path(
                stock_tree=stock_tree,
                delta_tree=delta_tree,
                cash_tree=cash_tree,
                path=path,
                rate=rate,
                dt=1.0,
                pay_strike=100.0,
                trigger=110.0,
            )

            np.testing.assert_allclose(
                wealth,
                payoff,
                atol=1e-6,
            )

            np.testing.assert_allclose(
                error,
                0.0,
                atol=1e-6,
            )

def test_static_vs_dynamic_hedge():
    stock_tree = build_stock_tree(
        spot=100.0,
        up=1.2,
        down=0.8,
        steps=2,
    )

    q = risk_neutral_probabilities(
        spot=100.0,
        up=1.2,
        down=0.8,
        rate=0.0,
        dt=1.0,
    )

    value_tree = build_gap_price_tree(
        stock_tree=stock_tree,
        probabilities=q,
        rate=0.0,
        dt=1.0,
        pay_strike=100.0,
        trigger=110.0,
    )

    delta_tree, cash_tree = build_gap_hedge_tree(
        stock_tree,
        value_tree,
    )

    expected_static_errors = {
        "DD": -8.8,
        "DU": 8.8,
        "UD": 8.8,
        "UU": -8.8,
    }

    for path, expected_error in expected_static_errors.items():
        dynamic_wealth, payoff, dynamic_error = simulate_hedge_path(
            stock_tree, delta_tree, cash_tree,
            path, 0.0, 1.0, 100.0, 110.0,
        )

        static_wealth, _, static_error = simulate_static_hedge_path(
            stock_tree, delta_tree, cash_tree,
            path, 0.0, 1.0, 100.0, 110.0,
        )

        # Dynamic hedging must replicate the payoff.
        np.testing.assert_allclose(
            dynamic_wealth, payoff, atol=1e-8
        )
        np.testing.assert_allclose(
            dynamic_error, 0.0, atol=1e-8
        )

        # Static hedging generally produces an error.
        np.testing.assert_allclose(
            static_error, expected_error, atol=1e-8
        )


def test_sparse_rebalancing():
    for rate in [0.0, 0.05]:
        stock_tree = build_stock_tree(
            spot=100.0,
            up=1.2,
            down=0.8,
            steps=2,
        )

        q = risk_neutral_probabilities(
            spot=100.0,
            up=1.2,
            down=0.8,
            rate=rate,
            dt=1.0,
        )

        value_tree = build_gap_price_tree(
            stock_tree, q, rate, 1.0, 100.0, 110.0
        )

        delta_tree, cash_tree = build_gap_hedge_tree(
            stock_tree, value_tree
        )

        for path in ["DD", "DU", "UD", "UU"]:
            # Rebalancing every step: exact replication.
            _, _, error = simulate_sparse_hedge_path(
                stock_tree, delta_tree, cash_tree,
                path, rate, 1.0, 100.0, 110.0,
                rebalance_every=1,
            )

            np.testing.assert_allclose(
                error, 0.0, atol=1e-8
            )

            # With two steps, interval=2 means no trades.
            static = simulate_static_hedge_path(
                stock_tree, delta_tree, cash_tree,
                path, rate, 1.0, 100.0, 110.0,
            )

            sparse = simulate_sparse_hedge_path(
                stock_tree, delta_tree, cash_tree,
                path, rate, 1.0, 100.0, 110.0,
                rebalance_every=2,
            )

            np.testing.assert_allclose(
                sparse, static, atol=1e-8
            )


def test_hedge_with_transaction_costs():
    stock_tree = build_stock_tree(
        spot=100.0,
        up=1.2,
        down=0.8,
        steps=1,
    )

    q = risk_neutral_probabilities(
        spot=100.0,
        up=1.2,
        down=0.8,
        rate=0.0,
        dt=1.0,
    )

    value_tree = build_gap_price_tree(
        stock_tree=stock_tree,
        probabilities=q,
        rate=0.0,
        dt=1.0,
        pay_strike=100.0,
        trigger=110.0,
    )

    delta_tree, cash_tree = build_gap_hedge_tree(
        stock_tree, value_tree
    )

    wealth, payoff, error, fees = simulate_hedge_with_costs(
        stock_tree=stock_tree,
        delta_tree=delta_tree,
        cash_tree=cash_tree,
        path="U",
        rate=0.0,
        dt=1.0,
        pay_strike=100.0,
        trigger=110.0,
        rebalance_every=1,
        fee_rate=0.01,
    )

    np.testing.assert_allclose(wealth, 18.9)
    np.testing.assert_allclose(payoff, 20.0)
    np.testing.assert_allclose(error, -1.1)
    np.testing.assert_allclose(fees, 1.1)

    # Without transaction costs, replication is exact.
    _, _, zero_fee_error, zero_fees = simulate_hedge_with_costs(
        stock_tree, delta_tree, cash_tree,
        "U", 0.0, 1.0, 100.0, 110.0,
        rebalance_every=1,
        fee_rate=0.0,
    )

    np.testing.assert_allclose(zero_fee_error, 0.0, atol=1e-8)
    np.testing.assert_allclose(zero_fees, 0.0)
