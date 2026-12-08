"""Multiple historical 36-day SPX paths: out-of-model hedge backtest.

Historical INPUT = daily closes from FRED SP500 (read from CSV or download).
The option in each window is H(S_T)=(S_T-Kpay)*1_{S_T>trigger}, with
Kpay/S0=3900/3901.35 and trigger/S0=4000/3901.35.
The contract CASH-SETTLES at the LAST observed close in a window, i.e. a
hypothetical PM-style payoff, not the actual 2022 AM SET contract.
We hedge a SHADOW tradable index, not futures/ETF transaction prices.

Reproduce from project root:
 python scripts/multi_period_backtest.py --download
 python scripts/multi_period_backtest.py --csv data/sp500_fred.csv

Needs src/crr_stress.py (CRRModel) from the earlier project patch.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List
from urllib.request import Request, urlopen

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.crr_stress import CRRModel

ANCHORS = [(2022, 9, 15)] + [
    (year, month, 15) for year in (2023, 2024, 2025) for month in (3, 9)
]
FRED_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv?"
    "id=SP500&cosd=2022-01-01&coed=2025-12-31"
)
PAY_RATIO = 3900.0 / 3901.35
TRIGGER_RATIO = 4000.0 / 3901.35


@dataclass(frozen=True)
class Observation:
    day: date
    close: float


def load_daily_csv(path: Path) -> List[Observation]:
    """Accept FRED graph DATE/SP500 or observation_date/SP500, and date/close."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        cols = set(reader.fieldnames or [])
        date_col = next((x for x in ("observation_date", "DATE", "date") if x in cols), None)
        price_col = next((x for x in ("SP500", "close", "Close") if x in cols), None)
        if date_col is None or price_col is None:
            raise ValueError(f"Expected date and SP500/close columns, got: {reader.fieldnames}")
        result = []
        for row in reader:
            day_s, price_s = row[date_col], row[price_col]
            if not day_s or not price_s or price_s.strip() in (".", "nan", "NaN"):
                continue
            close = float(price_s)
            if np.isfinite(close) and close > 0:
                result.append(Observation(date.fromisoformat(day_s.strip()), close))
    result.sort(key=lambda x: x.day)
    if len(result) != len({x.day for x in result}):
        raise ValueError("Duplicate dates in SPX data")
    return result


def download_fred(path: Path) -> Path:
    """Download from FRED on the user's own computer; no credentials required."""
    path.parent.mkdir(parents=True, exist_ok=True)
    req = Request(FRED_URL, headers={"User-Agent": "FinMarketsProject-education/1.0"})
    with urlopen(req, timeout=40) as response:
        data = response.read()
    if not (b"SP500" in data[:300] and (b"DATE" in data[:300] or b"observation_date" in data[:300])):
        raise RuntimeError("Unexpected FRED response format; download CSV manually")
    path.write_bytes(data)
    return path


def select_windows(data: List[Observation], days: int = 36) -> List[List[Observation]]:
    """Precommitted 15 Mar/Sep anchors; next trade day on/after start+36d."""
    if days < 1:
        raise ValueError("days must be positive")
    windows: List[List[Observation]] = []
    for y, m, d in ANCHORS:
        anchor = date(y, m, d)
        starts = [x for x in data if anchor <= x.day <= anchor + timedelta(days=7)]
        if not starts:
            continue
        start = starts[0].day
        goal = start + timedelta(days=days)
        ends = [x for x in data if goal <= x.day <= goal + timedelta(days=7)]
        if not ends:
            continue
        end = ends[0].day
        window = [x for x in data if start <= x.day <= end]
        if len(window) < 18 or any((b.day - a.day).days > 6 for a, b in zip(window, window[1:])):
            continue
        windows.append(window)
    return windows


def select_sequential_windows(data: List[Observation], days: int = 36,
                              first: date = date(2022, 9, 15)) -> List[List[Observation]]:
    """All non-overlapping 36-day windows starting no earlier than the 2022 calibration.

    This is the recommended expanded robustness check on a FULL FRED CSV.
    After each maturity, next contract opens on the following trading close.
    """
    if days < 1:
        raise ValueError("days must be positive")
    data = [x for x in data if x.day >= first]
    result = []
    i = 0
    while i < len(data):
        start = data[i].day
        goal = start + timedelta(days=days)
        candidates = [j for j in range(i+1, len(data))
                      if goal <= data[j].day <= goal+timedelta(days=7)]
        if not candidates:
            break
        end_idx = candidates[0]
        window = data[i:end_idx+1]
        if (len(window) >= 18 and
            all((b.day-a.day).days <= 6 for a,b in zip(window, window[1:]))):
            result.append(window)
        i = end_idx+1
    return result


def build_model(spot: float, current: date, expiry: date, reference_spot: float,
                sigma: float, rate: float, steps: int) -> CRRModel:
    left = (expiry - current).days
    if left <= 0:
        raise ValueError("Model cannot be rebuilt at expiry")
    return CRRModel(
        spot=spot, rate=rate, maturity=left / 365.0,
        sigma=sigma, steps=steps,
        pay_strike=reference_spot * PAY_RATIO,
        trigger=reference_spot * TRIGGER_RATIO,
    )


def run_strategy(window: List[Observation], interval: int, fee_rate: float,
                 sigma: float = 0.2417, rate: float = 0.0275625,
                 steps: int = 200) -> Dict:
    """Self-financing hedge on historical closes; terminal *close* as settlement."""
    if not 0 <= fee_rate < 1 or interval < 1 or steps < 1:
        raise ValueError("Invalid fee, interval or steps")
    start, last = window[0], window[-1]
    if len(window) < 2 or not (start.day < last.day):
        raise ValueError("Window requires at least two different dates")
    m0 = build_model(start.close, start.day, last.day, start.close, sigma, rate, steps)
    premium = m0.initial_price
    shares = float(m0.delta(np.array(start.close), steps))
    opening_fee = fee_rate * abs(shares) * start.close
    cash = premium - shares * start.close - opening_fee
    fees = opening_fee
    prev = start.day
    ledger = [{"date": start.day.isoformat(), "spx": start.close,
               "delta": shares, "wealth": premium - opening_fee,
               "fee": opening_fee, "action": "open"}]

    for i, current in enumerate(window[1:], 1):
        cash *= float(np.exp(rate * (current.day - prev).days / 365.0))
        trade_fee = 0.0
        action = "hold"
        if current.day < last.day and i % interval == 0:
            m = build_model(current.close, current.day, last.day,
                            start.close, sigma, rate, steps)
            target = float(m.delta(np.array(current.close), steps))
            change = target - shares
            trade_fee = fee_rate * abs(change) * current.close
            fees += trade_fee
            cash -= change * current.close + trade_fee
            shares = target
            action = "rebalance"
        ledger.append({"date": current.day.isoformat(), "spx": current.close,
                       "delta": shares, "wealth": shares * current.close + cash,
                       "fee": trade_fee, "action": action})
        prev = current.day

    exit_fee = fee_rate * abs(shares) * last.close
    fees += exit_fee
    wealth = shares * last.close + cash - exit_fee
    payoff = float(m0.payoff(np.array(last.close)))
    error = wealth - payoff
    return {
        "start": start.day.isoformat(), "expiry": last.day.isoformat(),
        "n_closes": len(window), "days": (last.day-start.day).days,
        "s0": start.close, "sT": last.close,
        "return_pct": 100 * (last.close/start.close-1),
        "trigger": m0.trigger, "pay_strike": m0.pay_strike,
        "premium": premium, "payoff": payoff,
        "fee_rate": fee_rate, "interval": interval,
        "wealth": wealth, "error": error,
        "error_pct_s0": 100 * error / start.close,
        "abs_error_pct_s0": 100 * abs(error) / start.close,
        "shortfall_pct_s0": 100 * max(-error, 0) / start.close,
        "fees": fees,
        "ledger": ledger,
    }


def run_no_hedge(window: List[Observation], sigma: float = 0.2417,
                 rate: float = 0.0275625, steps: int = 200) -> Dict:
    start, last = window[0], window[-1]
    m = build_model(start.close, start.day, last.day, start.close, sigma, rate, steps)
    wealth = m.initial_price * np.exp(rate * m.maturity)
    payoff = float(m.payoff(np.array(last.close)))
    error = float(wealth - payoff)
    return {"start": start.day.isoformat(), "expiry": last.day.isoformat(),
            "interval": "none", "fee_rate": 0., "s0": start.close, "sT": last.close,
            "return_pct": 100*(last.close/start.close-1),
            "premium": m.initial_price, "payoff": payoff, "wealth": wealth,
            "error": error, "error_pct_s0": 100 * error / start.close,
            "abs_error_pct_s0": 100 * abs(error) / start.close,
            "shortfall_pct_s0": 100 * max(-error,0) / start.close, "fees": 0.}


def aggregate(results: List[Dict]) -> List[Dict]:
    groups = sorted({(x['fee_rate'], x['interval']) for x in results if x['interval'] != 'none'})
    summary = []
    for fee, interval in groups:
        subset = [r for r in results if r['interval'] == interval and r['fee_rate'] == fee]
        x = np.array([r['error_pct_s0'] for r in subset], dtype=float)
        summary.append({"fee_rate": fee, "interval": interval, "n": len(subset),
                        "mae_pct_s0": np.mean(abs(x)),
                        "max_abs_pct_s0": np.max(abs(x)),
                        "mean_signed_pct_s0": np.mean(x),
                        "shortfall_share": np.mean(x < -1e-8),
                        "mean_shortfall_pct_s0": np.mean(np.maximum(-x,0.0)),
                        "avg_commission_pct_s0": np.mean([100 * r['fees']/r['s0'] for r in subset])})
    return summary


def save_outputs(results: List[Dict], summary: List[Dict], output: Path,
                 windows: List[List[Observation]]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    def save_csv(name, rows, fields):
        with (output/name).open('w', newline='') as f:
            writer=csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for x in rows:
                writer.writerow({k: x.get(k, '') for k in fields})
    fields = ['start','expiry','n_closes','days','s0','sT','return_pct','trigger',
              'pay_strike','premium','payoff','fee_rate','interval','wealth',
              'error','error_pct_s0','abs_error_pct_s0','shortfall_pct_s0','fees']
    save_csv('period_results.csv', results, fields)
    save_csv('strategy_summary.csv', summary,
             ['fee_rate','interval','n','mae_pct_s0','max_abs_pct_s0','mean_signed_pct_s0',
              'shortfall_share','mean_shortfall_pct_s0','avg_commission_pct_s0'])
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    labels = [r['start'][2:] for r in results if r['fee_rate']==0.0 and r['interval']==1]
    fig,ax=plt.subplots(figsize=(11,4.7))
    positions=np.arange(len(labels))
    for j, interval in enumerate((1,5,20,999)):
        vals=[r['abs_error_pct_s0'] for r in results if r['fee_rate']==0.001 and r['interval']==interval]
        ax.bar(positions + (j-1.5)*.19, vals, width=.19,
               label='Daily' if interval==1 else ('5 days' if interval==5 else ('20 days' if interval==20 else 'Hold')))
    ax.set_xticks(positions,labels)
    ax.set_ylabel('Absolute replication error, % of starting SPX')
    ax.set_title('Historical SPX: hedging error by window (fee 0.1%)')
    ax.grid(axis='y',alpha=.25)
    ax.legend(ncol=4,fontsize=9)
    fig.tight_layout(); fig.savefig(output/'period_errors.png',dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.4))
    sub=[r for r in summary if r['fee_rate']==0.001]
    labs=['daily','5 days','20 days','hold']
    x=np.arange(len(sub))
    ax.bar(x-.17,[r['mae_pct_s0'] for r in sub],width=.34,label='Mean |error|')
    ax.bar(x+.17,[r['mean_shortfall_pct_s0'] for r in sub],width=.34,label='Mean shortfall')
    ax.set_xticks(x,labs)
    ax.set_ylabel('% of initial SPX')
    ax.set_title('Seven historical windows: error vs uncovered obligation')
    ax.legend();ax.grid(axis='y',alpha=.25)
    fig.tight_layout();fig.savefig(output/'strategy_risk.png',dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10.5,4.2))
    for w in windows:
        base=w[0].close
        ax.plot(np.linspace(0,1,len(w)),[x.close/base for x in w],
                label=w[0].day.strftime('%Y-%m-%d'))
    ax.axhline(TRIGGER_RATIO,ls='--',lw=1,label='Trigger / start SPX')
    ax.set_title('Actual SPX paths, normalized to S0=1')
    ax.set_xlabel('Fraction of observation window')
    ax.set_ylabel('SPX / initial SPX')
    ax.legend(ncol=4,fontsize=8)
    ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(output/'historical_paths.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',type=Path,default=ROOT/'data'/'sp500_fred_2022_2025.csv')
    parser.add_argument('--download',action='store_true',help='Download FRED SP500 directly to --csv')
    parser.add_argument('--output',type=Path,default=ROOT/'results_market'/'multi_period')
    parser.add_argument('--sigma',type=float,default=0.2417)
    parser.add_argument('--rate',type=float,default=0.0275625)
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--selection',choices=['fixed-seven','sequential'],default='fixed-seven',
                        help='fixed seven March/September windows, or all consecutive windows')
    args=parser.parse_args()
    if args.download:
        print('Downloading FRED SP500 from:', FRED_URL)
        download_fred(args.csv)
    if not args.csv.exists():
        parser.error('No CSV file. Run --download or save a FRED SP500 CSV with --csv PATH')
    data=load_daily_csv(args.csv)
    windows=(select_windows(data) if args.selection=='fixed-seven'
             else select_sequential_windows(data))
    if not windows:
        parser.error('No complete Mar/Sep historical windows found in CSV')
    if args.selection=='fixed-seven' and len(windows)!=len(ANCHORS):
        print(f'WARNING: only {len(windows)}/{len(ANCHORS)} selected windows available')
    results=[]
    for w in windows:
        for fee in (0.,0.001):
            for interval in (1,5,20,999):
                results.append(run_strategy(w,interval,fee,args.sigma,args.rate,args.steps))
        results.append(run_no_hedge(w,args.sigma,args.rate,args.steps))
    summary=aggregate(results)
    save_outputs(results,summary,args.output,windows)
    print('\nHISTORICAL MULTI-WINDOW STRESS TEST: close-to-close hypothetical gap option')
    print('model: fixed sigma',args.sigma,'rate',args.rate, 'steps',args.steps)
    print('NOT original 2022 AM SET; index is not tradable; premium = model price each episode')
    print(f'{len(windows)} selected periods ({args.selection}); moneyness kept constant (trigger/S0={TRIGGER_RATIO:.5f})')
    print('Period                 SPX return  Gap payoff  Err daily/0.1%  Err 5d/0.1%')
    for w in windows:
        row=next(x for x in results if x['start']==w[0].day.isoformat() and x['interval']==1 and x['fee_rate']==0.001)
        five=next(x for x in results if x['start']==row['start'] and x['interval']==5 and x['fee_rate']==0.001)
        print(f"{row['start']}..{row['expiry']}  {row['return_pct']:+8.2f}%  {row['payoff']:10.2f} {row['error_pct_s0']:+12.3f}% {five['error_pct_s0']:+12.3f}%")
    print('\nStrategy summary: errors as % of opening SPX, all periods equal-weighted')
    print('Fee   Interval  MeanAbs  MaxAbs  Shortfall prob  Mean shortfall  Mean fees')
    for row in summary:
        print(f"{row['fee_rate']:4.1%} {row['interval']:>7} {row['mae_pct_s0']:8.3f}% {row['max_abs_pct_s0']:7.3f}% {row['shortfall_share']:12.1%} {row['mean_shortfall_pct_s0']:12.3f}% {row['avg_commission_pct_s0']:10.3f}%")
    if len(windows) >= 5:
        dates=[w[0].day.isoformat() for w in windows]
        a=np.array([abs(next(r['error_pct_s0'] for r in results
            if r['start']==d and r['fee_rate']==0.001 and r['interval']==1)) for d in dates])
        b=np.array([abs(next(r['error_pct_s0'] for r in results
            if r['start']==d and r['fee_rate']==0.001 and r['interval']==5)) for d in dates])
        diff=a-b
        rng=np.random.default_rng(42)
        boots=np.mean(rng.choice(diff, size=(30000,len(diff)),replace=True), axis=1)
        lo,hi=np.percentile(boots,[2.5,97.5])
        print(f'Paired bootstrap (daily MAE - 5-day MAE), {len(diff)} windows: '
              f'{diff.mean():+.4f} percentage points, 95% interval [{lo:+.4f}, {hi:+.4f}]')
        print('Small sample; overlapping 0 does not establish a universal best frequency.')
    print('Results:',args.output)

if __name__=='__main__':
    main()
