"""Random reproducible multi-period SPX hedge backtest.

Selects exactly 50 non-overlapping 36-calendar-day windows from the real FRED
SP500 daily close series. Uses the identical CRR hedging mechanics as
scripts/multi_period_backtest.py, with a different period-selection protocol.

Run from the root of FinMarketsProject:
    python scripts/random_50_backtest.py --download --n-periods 50 --seed 42
    python scripts/random_50_backtest.py --n-periods 50 --seed 42

Requires the pre-existing files src/crr_stress.py and
scripts/multi_period_backtest.py (from the earlier patches).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import sys
from typing import Dict, List
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.multi_period_backtest import (  # noqa: E402
    Observation,
    load_daily_csv,
    run_no_hedge,
    run_strategy,
    aggregate,
)

FRED_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv"
    "?id=SP500&cosd=2017-01-01&coed=2025-12-31"
)
INTERVALS = (1, 5, 20, 999)
FEES = (0.0, 0.001)


def download_fred_history(path: Path) -> Path:
    """Download authentic historical FRED SP500 closes to the user's computer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(FRED_URL, headers={"User-Agent": "Mozilla/5.0 FinMarketsProject educational research"})
    with urlopen(request, timeout=60) as response:
        raw = response.read()
    if not (b"SP500" in raw[:500] and (b"DATE" in raw[:500] or b"observation_date" in raw[:500])):
        raise RuntimeError("Unexpected FRED response format; download CSV manually")
    path.write_bytes(raw)
    return path


def eligible_windows(
    observations: List[Observation],
    calendar_days: int = 36,
    first: date = date(2017, 1, 1),
    last: date = date(2025, 12, 31),
    min_closes: int = 18,
) -> List[List[Observation]]:
    """All valid [start, first close >= start+36d] windows without data gaps.

    Candidate dates use actual closes, excluding incomplete windows. All
    candidates are enumerated BEFORE random selection; this does not use
    returns or future payoffs to decide whether to retain a valid window.
    """
    if calendar_days < 1:
        raise ValueError("calendar_days must be positive")
    data = [x for x in observations if first <= x.day <= last]
    if any(b.day <= a.day for a, b in zip(data, data[1:])):
        raise ValueError("Observations must be sorted and have unique dates")
    results: List[List[Observation]] = []
    end_idx = 1
    for i, obs in enumerate(data):
        target = obs.day + timedelta(days=calendar_days)
        while end_idx < len(data) and data[end_idx].day < target:
            end_idx += 1
        if end_idx >= len(data):
            break
        end = data[end_idx].day
        if end > target + timedelta(days=7):
            continue
        candidate = data[i:end_idx + 1]
        if (len(candidate) >= min_closes and
                all((b.day - a.day).days <= 6 for a, b in zip(candidate, candidate[1:]))):
            results.append(candidate)
    return results


def select_random_nonoverlap(
    candidates: List[List[Observation]],
    n_periods: int = 50,
    seed: int = 42,
) -> List[List[Observation]]:
    """Deterministic random sequential packing of disjoint candidate windows.

    Candidates are shuffled using seed; a window is selected only when its
    [first,last] dates do not intersect any previously selected interval.
    This is randomized greedy selection, not a uniform draw over all sets
    of 50 disjoint intervals.
    """
    if n_periods < 1:
        raise ValueError("n_periods must be positive")
    if not candidates:
        raise ValueError("No valid windows in provided data")
    rng = np.random.default_rng(seed)
    chosen: List[List[Observation]] = []
    for i in rng.permutation(len(candidates)):
        candidate = candidates[int(i)]
        lo, hi = candidate[0].day, candidate[-1].day
        if all(hi < w[0].day or lo > w[-1].day for w in chosen):
            chosen.append(candidate)
            if len(chosen) == n_periods:
                break
    if len(chosen) != n_periods:
        raise ValueError(
            f"Could select only {len(chosen)} disjoint windows; requested {n_periods}. "
            "Supply a longer continuous SP500 history or request fewer periods."
        )
    return sorted(chosen, key=lambda w: w[0].day)


def summarize_pairing(results: List[Dict], interval_a: int, interval_b: int,
                      fee_rate: float = 0.001, seed: int = 2026,
                      n_bootstrap: int = 20000) -> Dict:
    """Paired bootstrap CI for mean(|error_a|-|error_b|), in % opening SPX."""
    by_key = {(r["start"], r["interval"], r["fee_rate"]): r
              for r in results if r["interval"] != "none"}
    dates = sorted({r["start"] for r in results if r["interval"] != "none"})
    differences = np.array([
        by_key[(d, interval_a, fee_rate)]["abs_error_pct_s0"] -
        by_key[(d, interval_b, fee_rate)]["abs_error_pct_s0"]
        for d in dates
    ], dtype=float)
    rng = np.random.default_rng(seed)
    sample_ids = rng.integers(0, len(differences), size=(n_bootstrap, len(differences)))
    avg = differences[sample_ids].mean(axis=1)
    lo, hi = np.quantile(avg, [0.025, 0.975])
    return {"a": interval_a, "b": interval_b, "n": len(differences),
            "mean_difference_pp": float(np.mean(differences)),
            "ci_low_pp": float(lo), "ci_high_pp": float(hi)}


def save_csv(path: Path, rows: List[Dict], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def plot_results(results: List[Dict], summary: List[Dict], output: Path) -> None:
    import matplotlib.pyplot as plt
    fee_sub = [r for r in summary if r['fee_rate'] == 0.001]
    lookup = {int(r['interval']):r for r in fee_sub}
    labels = ['Daily', '5-day', '20-day', 'Hold']
    x = np.arange(4)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(x - 0.2,[lookup[k]['mae_pct_s0'] for k in INTERVALS],0.4,label='Mean |error|')
    ax.bar(x + 0.2,[lookup[k]['mean_shortfall_pct_s0'] for k in INTERVALS],0.4,
           label='Mean shortfall')
    ax.set_xticks(x,labels)
    ax.set_ylabel('% of initial SPX')
    ax.set_title('50 randomly selected SPX windows: hedging performance (0.1% fee)')
    ax.grid(axis='y',alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/'random50_strategy_comparison.png',dpi=180)
    plt.close(fig)

    # Keep one point per historical period so variation is not hidden by averages.
    period_names=sorted({r['start'] for r in results if r['interval'] != 'none'})
    fig,ax=plt.subplots(figsize=(11,4.8))
    for strategy,label in [(1,'Daily'),(5,'5-day'),(20,'20-day'),(999,'Hold')]:
        sub={r['start']:r['abs_error_pct_s0'] for r in results
             if r['fee_rate']==0.001 and r['interval']==strategy}
        ax.plot(np.arange(len(period_names)), [sub[d] for d in period_names],'.-',
                linewidth=1,label=label,markersize=3)
    ax.set_xlabel('Randomly selected period (chronological order)')
    ax.set_ylabel('Absolute hedging error, % of initial SPX')
    ax.set_title('Historical path-by-path errors, transaction fee 0.1%')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/'random50_period_errors.png',dpi=180)
    plt.close(fig)


def run_experiment(windows: List[List[Observation]], sigma: float,
                   rate: float, steps: int, output: Path, seed: int) -> Dict:
    results = []
    for window in windows:
        for fee in FEES:
            for interval in INTERVALS:
                results.append(run_strategy(window, interval, fee, sigma, rate, steps))
        results.append(run_no_hedge(window, sigma, rate, steps))
    summary = aggregate(results)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output/'selected_windows.csv',
             [{"start":w[0].day.isoformat(), "expiry":w[-1].day.isoformat(),
               "n_closes":len(w),"s0":w[0].close,"sT":w[-1].close,
               "return_pct":100*(w[-1].close/w[0].close-1)} for w in windows],
             ['start','expiry','n_closes','s0','sT','return_pct'])
    save_csv(output/'period_results.csv',results,
             ['start','expiry','n_closes','days','s0','sT','return_pct',
              'trigger','pay_strike','premium','payoff','fee_rate','interval',
              'wealth','error','error_pct_s0','abs_error_pct_s0','shortfall_pct_s0','fees'])
    save_csv(output/'strategy_summary.csv',summary,
             ['fee_rate','interval','n','mae_pct_s0','max_abs_pct_s0',
              'mean_signed_pct_s0','shortfall_share','mean_shortfall_pct_s0',
              'avg_commission_pct_s0'])
    pairs=[summarize_pairing(results,1,5,seed=seed),
           summarize_pairing(results,5,20,seed=seed),
           summarize_pairing(results,5,999,seed=seed)]
    save_csv(output/'paired_bootstrap.csv',pairs,
             ['a','b','n','mean_difference_pp','ci_low_pp','ci_high_pp'])
    plot_results(results,summary,output)
    count_exercised=sum(r['payoff']>0 for r in results if r['fee_rate']==0 and r['interval']==1)
    unhedged = [r for r in results if r['interval'] == 'none']
    benchmark = {
        'mae_pct_s0': float(np.mean([r['abs_error_pct_s0'] for r in unhedged])),
        'mean_shortfall_pct_s0': float(np.mean([r['shortfall_pct_s0'] for r in unhedged])),
        'shortfall_share': float(np.mean([r['error_pct_s0'] < -1e-8 for r in unhedged])),
    }

    lines=[
        '# Random 50-window historical SPX backtest',
        '',
        f'- Periods: {len(windows)} random non-overlapping windows; seed={seed}; horizon approximately 36 calendar days.',
        f'- Date range: {windows[0][0].day} through {windows[-1][-1].day}.',
        f'- Calibrated CRR hedge volatility held fixed: {sigma:.4%}; constant interest rate: {rate:.4%}.',
        '- Each contract: Kpay / S0 = 3900 / 3901.35, trigger / S0 = 4000 / 3901.35.',
        f'- Periods with positive gap payoff: {count_exercised} / {len(windows)}.',
        '- Instrument: hypothetical cash-settled PM-style gap option; benchmark uses SPX close as if tradable.',
        '- Averages normalize each period by its initial SPX, then equally weight periods.',
        '- **Model risk**: this is a retrospective historical stress test, not an executable-trading P&L.',
        '- **Look-ahead**: the volatility calibrated in September 2022 is kept fixed, including for earlier dates; earlier periods are not out-of-sample.',
        '',
        '## Strategy results', '',
        '| Commission | Frequency | Mean absolute error (% S0) | Mean shortfall (% S0) | Shortfall frequency | Mean fees (% S0) |',
        '|---:|:---|---:|---:|---:|---:|',
    ]
    labels={1:'Daily',5:'Every 5 closes',20:'Every 20 closes',999:'Hold'}
    for r in sorted(summary,key=lambda x:(x['fee_rate'],INTERVALS.index(x['interval']))):
        lines.append(f"| {r['fee_rate']:.1%} | {labels[r['interval']]} | {r['mae_pct_s0']:.4f} | {r['mean_shortfall_pct_s0']:.4f} | {r['shortfall_share']:.1%} | {r['avg_commission_pct_s0']:.4f} |")
    lines.append(f"| 0.0% | No hedge (premium in cash) | {benchmark['mae_pct_s0']:.4f} | {benchmark['mean_shortfall_pct_s0']:.4f} | {benchmark['shortfall_share']:.1%} | 0.0000 |")
    lines.extend(['','## Paired bootstrap (0.1% commission)','',
        'Positive difference means strategy A has a **higher** absolute hedging error than B.','',
        '| A | B | Mean difference, percentage points | 95% bootstrap interval |',
        '|:---|:---|---:|:---|'])
    for p in pairs:
        lines.append(f"| {labels[p['a']]} | {labels[p['b']]} | {p['mean_difference_pp']:+.4f} | [{p['ci_low_pp']:+.4f}, {p['ci_high_pp']:+.4f}] |")
    (output/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return {'results':results,'summary':summary,'pairs':pairs,'exercise_count':count_exercised,'benchmark':benchmark}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,default=ROOT/'data'/'sp500_fred_2017_2025.csv')
    p.add_argument('--download',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'results_market'/'random_50')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--n-periods',type=int,default=50)
    p.add_argument('--days',type=int,default=36)
    p.add_argument('--first',type=date.fromisoformat,default=date(2017,1,1))
    p.add_argument('--last',type=date.fromisoformat,default=date(2025,12,31))
    p.add_argument('--sigma',type=float,default=0.2417)
    p.add_argument('--rate',type=float,default=0.0275625)
    p.add_argument('--steps',type=int,default=200)
    args=p.parse_args()
    if args.download:
        print('Downloading daily S&P500 from FRED (2017–2025)...')
        try:
            download_fred_history(args.csv)
        except Exception as exc:
            p.error(f'Download failed: {exc}. Download {FRED_URL} manually to {args.csv}.')
    if not args.csv.exists():
        p.error(f'No market data at {args.csv}; run with --download or provide --csv PATH')
    data=load_daily_csv(args.csv)
    candidates=eligible_windows(data,args.days,args.first,args.last)
    print(f'Valid windows before random selection: {len(candidates)}')
    windows=select_random_nonoverlap(candidates,args.n_periods,args.seed)
    output=run_experiment(windows,args.sigma,args.rate,args.steps,args.output,args.seed)
    print(f'\n{len(windows)} RANDOM NON-OVERLAPPING HISTORICAL SPX WINDOWS; seed={args.seed}; span={args.days} days')
    print('Cash-settled hypothetical close-to-close option. Shadow index hedge; not real execution.')
    print(f'Gap payoff positive in {output["exercise_count"]}/{len(windows)} periods.')
    print('Fee     Frequency    MeanAbs %S0    Mean shortfall %S0   Shortfall freq   Mean fees %S0')
    for s in sorted(output['summary'], key=lambda x:(x['fee_rate'],INTERVALS.index(x['interval']))):
        print(f"{s['fee_rate']:5.1%} {str(s['interval']):>9} {s['mae_pct_s0']:13.4f} "
              f"{s['mean_shortfall_pct_s0']:20.4f} {s['shortfall_share']:15.1%} {s['avg_commission_pct_s0']:14.4f}")
    b = output['benchmark']
    print(f"No-hedge benchmark: MeanAbs={b['mae_pct_s0']:.4f}% S0; "
          f"mean shortfall={b['mean_shortfall_pct_s0']:.4f}% S0; "
          f"shortfall freq={b['shortfall_share']:.1%}")
    print('\nPaired bootstrap of 0.1% fee strategies (mean difference in absolute error, percentage points)')
    for r in output['pairs']:
        print(f"{r['a']:>3} vs {r['b']:>3}: {r['mean_difference_pp']:+.4f} "
              f"95% CI [{r['ci_low_pp']:+.4f},{r['ci_high_pp']:+.4f}]")
    print('Files:',args.output.resolve())

if __name__=='__main__':
    main()
