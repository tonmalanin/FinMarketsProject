"""Connect recovered terminal risk-neutral probabilities (part I) to CRR hedge (part II).

Fits a ONE-volatility, recombining CRR tree to the FULL terminal law Q using
1-Wasserstein distance in INDEX POINTS (not to gap-option price or market calls).
This is an approximate projection: matching the terminal distribution exactly
with a single-parameter CRR tree is generally impossible.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binom, wasserstein_distance

from src.crr_stress import CRRModel


@dataclass(frozen=True)
class TerminalMeasure:
    states: np.ndarray
    probabilities: np.ndarray


def load_terminal_measure(path: str | Path, *, spot: float, rate: float, maturity: float) -> TerminalMeasure:
    """Use exactly the two output columns from Part I's probabilities_experiment_6.csv."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"terminal_price", "risk_neutral_probability"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected columns {sorted(required)}; got {reader.fieldnames}")
        rows = list(reader)
    if not rows:
        raise ValueError("Terminal measure has no rows")
    states = np.array([float(row["terminal_price"]) for row in rows])
    p = np.array([float(row["risk_neutral_probability"]) for row in rows])
    if np.any(~np.isfinite(states)) or np.any(~np.isfinite(p)):
        raise ValueError("Non-finite states or probabilities")
    if np.any(states < 0):
        raise ValueError("Negative terminal price")
    if np.any(p < -1e-10):
        raise ValueError("Negative risk-neutral probability beyond round-off")
    p = np.maximum(p, 0.0)
    total = p.sum()
    if total <= 0:
        raise ValueError("Probabilities sum to zero")
    if abs(total - 1.0) > 1e-5:
        raise ValueError(f"Probabilities are not normalized: total = {total:.8g}")
    p = p / total
    if np.any(np.diff(states) <= 0):
        raise ValueError("Terminal state prices must be strictly increasing")
    discounted_spot = float(np.exp(-rate * maturity) * np.dot(states, p))
    if abs(discounted_spot - spot) > 1e-3:
        raise ValueError(f"First-part Q violates E_Q[e^(-rT) S_T]=S0: {discounted_spot} != {spot}")
    return TerminalMeasure(states=states, probabilities=p)


def gap_payoff(states: np.ndarray, *, strike: float, trigger: float) -> np.ndarray:
    s = np.asarray(states, dtype=float)
    return np.where(s > trigger, s - strike, 0.0)


def measure_gap_price(measure: TerminalMeasure, *, strike: float, trigger: float, rate: float, maturity: float) -> float:
    return float(np.exp(-rate * maturity) * np.dot(measure.probabilities, gap_payoff(measure.states, strike=strike, trigger=trigger)))


def terminal_crr_distribution(*, spot: float, rate: float, maturity: float, steps: int, sigma: float) -> TerminalMeasure:
    if not (spot > 0 and maturity > 0 and steps >= 1 and sigma > 0):
        raise ValueError("Invalid CRR inputs")
    dt = maturity / steps
    up = np.exp(sigma * np.sqrt(dt))
    down = 1.0 / up
    q = (np.exp(rate * dt) - down) / (up - down)
    if not 0.0 < q < 1.0:
        raise ValueError("CRR violates no-arbitrage condition")
    j = np.arange(steps + 1)
    states = spot * np.exp((2.0 * j - steps) * np.log(up))
    p = binom.pmf(j, steps, q)
    p = p / np.sum(p)
    return TerminalMeasure(states=states, probabilities=p)


def terminal_wasserstein(q_target: TerminalMeasure, *, spot: float, rate: float, maturity: float, steps: int, sigma: float) -> float:
    q_crr = terminal_crr_distribution(spot=spot, rate=rate, maturity=maturity, steps=steps, sigma=sigma)
    return float(wasserstein_distance(q_target.states, q_crr.states, q_target.probabilities, q_crr.probabilities))


def volatility_from_log_variance(measure: TerminalMeasure, maturity: float) -> float:
    """Descriptive moment-based sigma from Part I; zeros with zero mass are fine."""
    mask = measure.probabilities > 0
    if np.any(measure.states[mask] <= 0):
        raise ValueError("Positive probability at price zero: log-return variance undefined")
    log_st = np.log(measure.states[mask])
    p = measure.probabilities[mask]
    mean = float(np.dot(p, log_st))
    var = float(np.dot(p, np.square(log_st - mean)))
    return float(np.sqrt(var / maturity))


@dataclass(frozen=True)
class CRRProjection:
    model: CRRModel
    sigma_moment: float
    sigma_fit: float
    distance: float
    target_gap: float
    crr_gap: float
    initial_delta: float
    initial_cash: float


def project_q_onto_crr(
    measure: TerminalMeasure,
    *,
    spot: float,
    rate: float,
    maturity: float,
    steps: int,
    strike: float,
    trigger: float,
    sigma_min: float = 0.05,
    sigma_max: float = 0.60,
) -> CRRProjection:
    """Choose sigma by terminal-law W1, then derive gap price and hedge; do not fit gap price."""
    if not 0 < sigma_min < sigma_max:
        raise ValueError("Invalid sigma bounds")

    def objective(sigma: float) -> float:
        return terminal_wasserstein(measure, spot=spot, rate=rate, maturity=maturity, steps=steps, sigma=float(sigma))

    # Coarse scan + refinement prevents relying on a global unimodality assumption.
    candidates = np.linspace(sigma_min, sigma_max, 101)
    losses = np.asarray([objective(x) for x in candidates])
    idx = int(np.argmin(losses))
    left = float(candidates[max(0, idx - 1)])
    right = float(candidates[min(len(candidates) - 1, idx + 1)])
    refined = minimize_scalar(objective, bounds=(left, right), method="bounded", options={"xatol": 1e-10})
    if not refined.success:
        raise RuntimeError(f"W1 calibration failed: {refined.message}")
    tries = [(float(candidates[idx]), float(losses[idx])), (float(refined.x), float(refined.fun))]
    sigma_fit, loss = min(tries, key=lambda x: x[1])

    model = CRRModel(
        spot=spot, rate=rate, maturity=maturity, sigma=sigma_fit,
        steps=steps, pay_strike=strike, trigger=trigger,
    )
    crr_gap = model.initial_price
    delta = float(model.delta(np.array(spot), steps))
    cash = crr_gap - delta * spot
    return CRRProjection(
        model=model,
        sigma_moment=volatility_from_log_variance(measure, maturity),
        sigma_fit=sigma_fit,
        distance=loss,
        target_gap=measure_gap_price(measure, strike=strike, trigger=trigger, rate=rate, maturity=maturity),
        crr_gap=crr_gap,
        initial_delta=delta,
        initial_cash=cash,
    )
