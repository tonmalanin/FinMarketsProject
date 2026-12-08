"""Out-of-model stress tests for a cash-settled call-type gap option.

The CRR *hedging rule* uses one fixed calibrated volatility.  The realised
price process may be CRR, lognormal diffusion, or jump-diffusion.  Positions
are rebalanced self-financingly, with proportional costs for trades and exit.

Only NumPy and SciPy are required. Compatible with Python 3.9+.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.stats import binom


@dataclass(frozen=True)
class CRRModel:
    spot: float
    rate: float
    maturity: float
    sigma: float
    steps: int
    pay_strike: float
    trigger: float

    def __post_init__(self) -> None:
        if self.spot <= 0 or self.maturity <= 0 or self.sigma <= 0:
            raise ValueError("spot, maturity and sigma must be positive")
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if self.trigger <= 0:
            raise ValueError("trigger must be positive")
        if not self.pay_strike <= self.trigger:
            raise ValueError("requires pay_strike <= trigger")
        if not self.down < self.growth < self.up:
            raise ValueError("CRR no-arbitrage condition violated")

    @property
    def dt(self) -> float:
        return self.maturity / self.steps

    @property
    def up(self) -> float:
        return float(np.exp(self.sigma * np.sqrt(self.dt)))

    @property
    def down(self) -> float:
        return float(np.exp(-self.sigma * np.sqrt(self.dt)))

    @property
    def growth(self) -> float:
        return float(np.exp(self.rate * self.dt))

    @property
    def q_up(self) -> float:
        return (self.growth - self.down) / (self.up - self.down)

    def payoff(self, spot: np.ndarray) -> np.ndarray:
        s = np.asarray(spot, dtype=float)
        return np.where(s > self.trigger, s - self.pay_strike, 0.0)

    def price(self, spot: np.ndarray, remaining: int) -> np.ndarray:
        """CRR price at arbitrary positive spot, with 'remaining' steps.

        Closed-form binomial tails replace rebuilding a 200-level tree after
        every off-grid price observation. Strict trigger S_T > B is respected.
        """
        s = np.asarray(spot, dtype=float)
        if np.any(s <= 0):
            raise ValueError("spot must be positive")
        if not 0 <= remaining <= self.steps:
            raise ValueError("invalid remaining steps")
        if remaining == 0:
            return self.payoff(s)

        # Terminal price after j up moves:
        # S_T = s * up**j * down**(remaining-j)
        # Find the smallest integer j for which S_T > trigger.
        threshold = (
            np.log(self.trigger / s) - remaining * np.log(self.down)
        ) / np.log(self.up / self.down)
        first_up = np.floor(threshold).astype(np.int64) + 1

        q = self.q_up
        q_share = q * self.up / self.growth
        p_exercise = binom.sf(first_up - 1, remaining, q)
        p_share = binom.sf(first_up - 1, remaining, q_share)

        return (
            s * p_share
            - self.pay_strike * np.exp(-self.rate * self.dt * remaining) * p_exercise
        )

    def delta(self, spot: np.ndarray, remaining: int) -> np.ndarray:
        """Shares held in the local two-state CRR replicating portfolio."""
        if not 1 <= remaining <= self.steps:
            raise ValueError("delta is undefined at maturity")
        s = np.asarray(spot, dtype=float)
        vu = self.price(s * self.up, remaining - 1)
        vd = self.price(s * self.down, remaining - 1)
        return (vu - vd) / (s * (self.up - self.down))

    @property
    def initial_price(self) -> float:
        return float(self.price(np.array(self.spot), self.steps))


def make_paths(
    model: CRRModel,
    scenario: str,
    n_paths: int,
    rng: np.random.Generator,
    sigma_actual: float | None = None,
    jump_intensity: float = 3.0,
    jump_mean: float = -0.06,
    jump_std: float = 0.08,
) -> np.ndarray:
    """Generate synthetic paths with risk-neutral drift; not historical data.

    scenario: 'crr', 'gbm', 'jump_gbm'. For jump_gbm, jump sizes in log price
    are Normal(jump_mean, jump_std**2), jump counts are Poisson(lambda*dt),
    and drift is compensated by -lambda*E[exp(Y)-1].
    """
    if n_paths < 1:
        raise ValueError("n_paths must be positive")
    n = model.steps
    if scenario == "crr":
        moves_up = rng.random((n_paths, n)) < model.q_up
        increments = np.where(moves_up, np.log(model.up), np.log(model.down))
    elif scenario in ("gbm", "jump_gbm"):
        sigma = model.sigma if sigma_actual is None else sigma_actual
        if sigma <= 0:
            raise ValueError("sigma_actual must be positive")
        z = rng.standard_normal((n_paths, n))
        drift = model.rate - 0.5 * sigma * sigma
        increments = drift * model.dt + sigma * np.sqrt(model.dt) * z
        if scenario == "jump_gbm":
            if jump_intensity < 0 or jump_std < 0:
                raise ValueError("jump intensity/std must be nonnegative")
            kappa = np.exp(jump_mean + 0.5 * jump_std**2) - 1.0
            increments -= jump_intensity * kappa * model.dt
            counts = rng.poisson(jump_intensity * model.dt, size=(n_paths, n))
            jumps = counts * jump_mean + np.sqrt(counts) * jump_std * rng.standard_normal((n_paths, n))
            increments += jumps
    else:
        raise ValueError("scenario must be 'crr', 'gbm', or 'jump_gbm'")

    paths = np.empty((n_paths, n + 1), dtype=float)
    paths[:, 0] = model.spot
    paths[:, 1:] = model.spot * np.exp(np.cumsum(increments, axis=1))
    return paths


def hedging_errors(
    model: CRRModel,
    paths: np.ndarray,
    rebalance_every: int,
    fee_rate: float,
) -> Dict[str, np.ndarray]:
    """Apply the same fixed-parameter CRR hedge to arbitrary positive paths.

    Budget at inception = model.initial_price. All portfolio trades, including
    initial purchase and terminal liquidation, are paid from the cash account.
    No external capital injections. No option-side transaction cost assumed.
    """
    if not isinstance(rebalance_every, int) or isinstance(rebalance_every, bool) or rebalance_every < 1:
        raise ValueError("rebalance_every must be positive")
    if not 0 <= fee_rate < 1:
        raise ValueError("fee_rate must belong to [0,1)")
    paths = np.asarray(paths, dtype=float)
    if paths.ndim != 2 or paths.shape[1] != model.steps + 1 or np.any(paths <= 0):
        raise ValueError("paths must be a positive (n_paths, steps+1) array")
    if not np.allclose(paths[:, 0], model.spot):
        raise ValueError("all paths must start at model.spot")

    n = len(paths)
    shares = np.full(n, float(model.delta(np.array(model.spot), model.steps)))
    initial_fee = fee_rate * np.abs(shares) * model.spot
    total_fees = initial_fee.copy()
    cash = np.full(n, model.initial_price) - shares * model.spot - initial_fee

    for t in range(1, model.steps + 1):
        cash *= model.growth
        if t < model.steps and t % rebalance_every == 0:
            spot = paths[:, t]
            new_shares = model.delta(spot, model.steps - t)
            change = new_shares - shares
            trade_fee = fee_rate * np.abs(change) * spot
            cash -= change * spot + trade_fee
            total_fees += trade_fee
            shares = new_shares

    terminal = paths[:, -1]
    exit_fee = fee_rate * np.abs(shares) * terminal
    total_fees += exit_fee
    wealth = shares * terminal + cash - exit_fee
    payoff = model.payoff(terminal)
    error = wealth - payoff
    return {"error": error, "wealth": wealth, "payoff": payoff, "fees": total_fees}


def unhedged_errors(model: CRRModel, paths: np.ndarray) -> np.ndarray:
    """Benchmark: hold the received CRR premium entirely on the cash account."""
    terminal_wealth = model.initial_price * np.exp(model.rate * model.maturity)
    return terminal_wealth - model.payoff(np.asarray(paths)[:, -1])


def error_statistics(error: np.ndarray, fees: np.ndarray | None = None) -> Dict[str, float]:
    error = np.asarray(error, dtype=float)
    absolute = np.abs(error)
    deficit = np.maximum(-error, 0.0)
    out = {
        "mean_abs_error": float(np.mean(absolute)),
        "mean_error": float(np.mean(error)),
        "p95_abs_error": float(np.percentile(absolute, 95)),
        "max_abs_error": float(np.max(absolute)),
        "prob_shortfall": float(np.mean(error < -1e-8)),
        "mean_shortfall": float(np.mean(deficit)),
        "mean_fees": 0.0 if fees is None else float(np.mean(fees)),
    }
    return out


def paired_difference_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Approximate 95% CI for E(|error_a|-|error_b|) on common paths."""
    diff = np.abs(a) - np.abs(b)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan")
    return mean, mean - 1.96 * se, mean + 1.96 * se
