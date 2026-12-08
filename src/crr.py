
import numpy as np
from src.measure import recover



def build_stock_tree(
    spot: float,
    up: float,
    down: float,
    steps: int,
) -> list[np.ndarray]:
    """Build a recombining binomial stock-price tree."""

    if spot <= 0:
        raise ValueError("Spot price must be positive")

    if not 0 < down < up:
        raise ValueError("Expected 0 < down < up")

    if not isinstance(steps, int) or steps < 0:
        raise ValueError("Steps must be a non-negative integer")

    tree = []

    for t in range(steps + 1):
        prices = []

        for j in range(t + 1):
            price = spot * up**j * down**(t - j)
            prices.append(price)

        tree.append(np.array(prices, dtype=float))

    return tree


def risk_neutral_probabilities(
    spot: float,
    up: float,
    down: float,
    rate: float,
    dt: float,
) -> np.ndarray:
    """Recover risk-neutral probabilities for one CRR step."""

    if spot <= 0 or dt <= 0:
        raise ValueError("spot and dt must be positive")

    growth = np.exp(rate * dt)

    if not 0 < down < growth < up:
        raise ValueError("Arbitrage-free condition is violated")

    states = np.array([
        spot * down,
        spot * up,
    ])

    result = recover(
        payoffs=np.zeros((0, 2)),
        target_prices=np.array([]),
        exact_payoffs=states[None, :],
        exact_targets=np.array([spot]),
        discount=np.exp(-rate * dt),
    )

    return result.probabilities


def gap_payoff(
    prices: np.ndarray,
    pay_strike: float,
    trigger: float,
) -> np.ndarray:
    """Calculate terminal gap option payoffs."""

    prices = np.asarray(prices, dtype=float)

    return np.where(
        prices > trigger,
        prices - pay_strike,
        0.0,
    )


def build_gap_price_tree(
    stock_tree: list[np.ndarray],
    probabilities: np.ndarray,
    rate: float,
    dt: float,
    pay_strike: float,
    trigger: float,
) -> list[np.ndarray]:
    """Price a gap option using backward induction."""

    q_down, q_up = probabilities
    discount = np.exp(-rate * dt)

    value_tree = [
        np.zeros_like(prices)
        for prices in stock_tree
    ]

    # Terminal option payoffs.
    value_tree[-1] = gap_payoff(
        stock_tree[-1],
        pay_strike,
        trigger,
    )

    # Move backward through the tree.
    for t in range(len(stock_tree) - 2, -1, -1):
        next_values = value_tree[t + 1]

        value_tree[t] = discount * (
            q_down * next_values[:-1]
            + q_up * next_values[1:]
        )

    return value_tree


def build_gap_hedge_tree(
    stock_tree: list[np.ndarray],
    value_tree: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build replicating stock and cash positions at each node."""

    delta_tree = []
    cash_tree = []

    for t in range(len(stock_tree) - 1):
        current_prices = stock_tree[t]
        next_prices = stock_tree[t + 1]
        next_values = value_tree[t + 1]

        # Number of shares needed for replication.
        delta = (
            next_values[1:] - next_values[:-1]
        ) / (
            next_prices[1:] - next_prices[:-1]
        )

        # Current market value of the risk-free position.
        cash = value_tree[t] - delta * current_prices

        delta_tree.append(delta)
        cash_tree.append(cash)

    return delta_tree, cash_tree


def simulate_hedge_path(
    stock_tree: list[np.ndarray],
    delta_tree: list[np.ndarray],
    cash_tree: list[np.ndarray],
    path: str,
    rate: float,
    dt: float,
    pay_strike: float,
    trigger: float,
) -> tuple[float, float, float]:
    """Simulate a self-financing hedge along one CRR path."""

    steps = len(stock_tree) - 1

    if steps < 1:
        raise ValueError("Tree must have at least one step")

    if len(delta_tree) != steps or len(cash_tree) != steps:
        raise ValueError("Invalid hedge tree sizes")

    if len(path) != steps or any(move not in "UD" for move in path):
        raise ValueError("Path must contain U or D for each step")

    # Initial replicating portfolio.
    index = 0
    shares = float(delta_tree[0][0])
    cash = float(cash_tree[0][0])

    growth = np.exp(rate * dt)

    for t, move in enumerate(path):
        # Move to the next node.
        if move == "U":
            index += 1

        next_spot = float(stock_tree[t + 1][index])

        # Portfolio value before rebalancing.
        wealth = shares * next_spot + cash * growth

        # Rebalance if the option has not expired.
        if t < steps - 1:
            next_shares = float(delta_tree[t + 1][index])

            cash = wealth - next_shares * next_spot
            shares = next_shares

    # Final payoff of the gap option.
    payoff = float(
        gap_payoff(
            np.array([next_spot]),
            pay_strike,
            trigger,
        )[0]
    )

    error = wealth - payoff

    return wealth, payoff, error


def simulate_static_hedge_path(
    stock_tree: list[np.ndarray],
    delta_tree: list[np.ndarray],
    cash_tree: list[np.ndarray],
    path: str,
    rate: float,
    dt: float,
    pay_strike: float,
    trigger: float,
) -> tuple[float, float, float]:
    """Simulate a hedge without rebalancing."""

    steps = len(stock_tree) - 1

    if steps < 1:
        raise ValueError("Tree must have at least one step")

    if len(path) != steps or any(move not in "UD" for move in path):
        raise ValueError("Invalid path")

    # Initial hedge positions remain unchanged.
    shares = float(delta_tree[0][0])
    cash = float(cash_tree[0][0])

    # The final node depends on the number of up moves.
    up_moves = path.count("U")
    terminal_spot = float(stock_tree[-1][up_moves])

    # The cash position accrues interest until maturity.
    terminal_cash = cash * np.exp(rate * dt * steps)

    wealth = shares * terminal_spot + terminal_cash

    payoff = float(
        gap_payoff(
            np.array([terminal_spot]),
            pay_strike,
            trigger,
        )[0]
    )

    error = wealth - payoff

    return wealth, payoff, error


def crr_step_parameters(
    volatility: float,
    maturity: float,
    steps: int,
) -> tuple[float, float, float]:
    """Calculate CRR up/down factors and step duration."""

    if volatility <= 0:
        raise ValueError("Volatility must be positive")

    if maturity <= 0:
        raise ValueError("Maturity must be positive")

    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("Steps must be a positive integer")

    dt = maturity / steps

    up = float(np.exp(volatility * np.sqrt(dt)))
    down = float(np.exp(-volatility * np.sqrt(dt)))

    return up, down, dt


def simulate_sparse_hedge_path(
    stock_tree: list[np.ndarray],
    delta_tree: list[np.ndarray],
    cash_tree: list[np.ndarray],
    path: str,
    rate: float,
    dt: float,
    pay_strike: float,
    trigger: float,
    rebalance_every: int,
) -> tuple[float, float, float]:
    """Simulate a hedge with periodic rebalancing."""

    steps = len(stock_tree) - 1

    if steps < 1:
        raise ValueError("Tree must have at least one step")

    if not isinstance(rebalance_every, int) or rebalance_every < 1:
        raise ValueError("rebalance_every must be positive")

    if len(delta_tree) != steps or len(cash_tree) != steps:
        raise ValueError("Invalid hedge tree sizes")

    if len(path) != steps or any(move not in "UD" for move in path):
        raise ValueError("Invalid path")

    shares = float(delta_tree[0][0])
    cash = float(cash_tree[0][0])

    index = 0
    growth = float(np.exp(rate * dt))

    for t, move in enumerate(path, start=1):
        if move == "U":
            index += 1

        spot = float(stock_tree[t][index])

        # Accrue interest on the cash position.
        cash *= growth

        wealth = shares * spot + cash

        # Rebalance only at the chosen intervals.
        if t < steps and t % rebalance_every == 0:
            new_shares = float(delta_tree[t][index])

            cash = wealth - new_shares * spot
            shares = new_shares

    payoff = float(
        gap_payoff(
            np.array([spot]),
            pay_strike,
            trigger,
        )[0]
    )

    return wealth, payoff, wealth - payoff


def simulate_hedge_with_costs(
    stock_tree: list[np.ndarray],
    delta_tree: list[np.ndarray],
    cash_tree: list[np.ndarray],
    path: str,
    rate: float,
    dt: float,
    pay_strike: float,
    trigger: float,
    rebalance_every: int,
    fee_rate: float,
) -> tuple[float, float, float, float]:
    """Simulate hedging with proportional transaction costs."""

    steps = len(stock_tree) - 1

    if steps < 1:
        raise ValueError("Tree must have at least one step")

    if len(path) != steps or any(move not in "UD" for move in path):
        raise ValueError("Invalid path")

    if not isinstance(rebalance_every, int) or rebalance_every < 1:
        raise ValueError("Invalid rebalance interval")

    if not 0 <= fee_rate < 1:
        raise ValueError("Fee rate must be in [0, 1)")

    shares = float(delta_tree[0][0])
    initial_spot = float(stock_tree[0][0])

    # Pay commission when opening the hedge.
    entry_fee = fee_rate * abs(shares) * initial_spot
    total_fees = entry_fee

    # Start with the same option premium as in the
    # frictionless model, paying fees from that capital.
    cash = float(cash_tree[0][0]) - entry_fee

    index = 0
    growth = float(np.exp(rate * dt))

    for t, move in enumerate(path, start=1):
        if move == "U":
            index += 1

        spot = float(stock_tree[t][index])

        # Interest accrues on the cash position.
        cash *= growth

        if t < steps and t % rebalance_every == 0:
            new_shares = float(delta_tree[t][index])

            traded_shares = new_shares - shares
            traded_amount = traded_shares * spot

            fee = fee_rate * abs(traded_amount)

            # Buy/sell shares and pay the commission.
            cash -= traded_amount + fee
            shares = new_shares

            total_fees += fee

    # Close the stock position at maturity.
    exit_fee = fee_rate * abs(shares) * spot
    total_fees += exit_fee

    wealth = shares * spot + cash - exit_fee

    payoff = float(
        gap_payoff(
            np.array([spot]),
            pay_strike,
            trigger,
        )[0]
    )

    error = wealth - payoff

    return wealth, payoff, error, total_fees
