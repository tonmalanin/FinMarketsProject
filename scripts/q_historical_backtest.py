"""Historical SPX stress test of the Q-fitted CRR *only*.

Input 1: Part I's terminal measure Q (from a dated option chain).
Input 2: REAL FRED SP500 daily closing-price history.
The fitted sigma is frozen; no use of post-start history in setting delta.
This is a hypothetical cash-settled index-based hedge, not a tradeable strategy.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.crr_stress import CRRModel
from src.q_linked_crr import load_terminal_measure, project_q_onto_crr

ANCHORED_DATES = [(2022, 9, 15)] + [(y, m, 15) for y in (2023, 2024, 2025) for m in (3, 9)]
INTERVALS = (1, 5, 20, 999)
FEES = (0., .001)


@dataclass(frozen=True)
class Close:
    day: date
    value: float


def load_closes(filename: Path) -> list[Close]:
    with filename.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        dcol = next((x for x in ("observation_date", "DATE", "date") if x in cols), None)
        vcol = next((x for x in ("SP500", "close", "Close") if x in cols), None)
        if not (dcol and vcol):
            raise ValueError(f"Expected date+SP500 / date+close columns; got {reader.fieldnames}")
        result = []
        for row in reader:
            val = row[vcol].strip()
            if val in ("", ".", "nan", "NaN"):
                continue
            p = float(val)
            if not (p > 0 and np.isfinite(p)):
                raise ValueError("Invalid SPX close")
            result.append(Close(date.fromisoformat(row[dcol].strip()), p))
    result.sort(key=lambda c: c.day)
    if len(result) != len({x.day for x in result}):
        raise ValueError("Duplicate SPX dates")
    return result


def is_valid_window(window: list[Close], min_closes: int = 18) -> bool:
    return (len(window) >= min_closes and
            all(0 < (b.day - a.day).days <= 6 for a, b in zip(window, window[1:])))


def fixed_seven(data: list[Close], days: int = 36) -> list[list[Close]]:
    out = []
    for y, m, d in ANCHORED_DATES:
        anchor = date(y, m, d)
        start = next((i for i, x in enumerate(data) if anchor <= x.day <= anchor+timedelta(days=7)), None)
        if start is None:
            continue
        goal = data[start].day+timedelta(days=days)
        stop = next((i for i in range(start+1, len(data)) if goal <= data[i].day <= goal+timedelta(days=7)), None)
        if stop is not None and is_valid_window(data[start:stop+1]):
            out.append(data[start:stop+1])
    return out


def eligible_windows(data: list[Close], days: int = 36, first: date = date(2022, 9, 15),
                     last: date = date(2025, 12, 31)) -> list[list[Close]]:
    data = [x for x in data if first <= x.day <= last]
    result = []
    j = 1
    for i, v in enumerate(data):
        goal = v.day+timedelta(days=days)
        j=max(j,i+1)
        while j<len(data) and data[j].day < goal:
            j+=1
        if j >= len(data):
            break
        if data[j].day > goal+timedelta(days=7):
            continue
        w=data[i:j+1]
        if is_valid_window(w):
            result.append(w)
    return result


def choose_random_nonoverlap(candidates: list[list[Close]], n: int, seed: int) -> list[list[Close]]:
    if n < 1:
        raise ValueError("n must be >=1")
    rng=np.random.default_rng(seed)
    result=[]
    for idx in rng.permutation(len(candidates)):
        w=candidates[int(idx)]
        if all(w[-1].day < prev[0].day or w[0].day > prev[-1].day for prev in result):
            result.append(w)
            if len(result)==n:
                break
    if len(result)!=n:
        raise ValueError(f"Only {len(result)} disjoint 36-day windows selected, requested {n}. "
                         "Use a longer date range, fewer periods, or --allow-pre-2022 (retrospective only).")
    return sorted(result, key=lambda x:x[0].day)


def start_model(start: Close, finish: Close, *, sigma: float, rate: float, steps: int,
                pay_ratio: float, trigger_ratio: float) -> CRRModel:
    T=(finish.day-start.day).days/365.
    return CRRModel(spot=start.value, rate=rate, maturity=T, sigma=sigma, steps=steps,
                    pay_strike=start.value*pay_ratio, trigger=start.value*trigger_ratio)


def delta_at(spot: float, current: date, expiry: date, *, sigma: float, rate: float, steps: int,
             pay_strike: float, trigger: float) -> float:
    # Model recomputed at the observed spot, with only time-to-expiry changing.
    m=CRRModel(spot=spot,rate=rate,maturity=(expiry-current).days/365.,sigma=sigma,
               steps=steps,pay_strike=pay_strike,trigger=trigger)
    return float(m.delta(np.asarray(spot), steps))


def hedge_window(window: list[Close], *, sigma: float, rate: float, steps: int,
                 pay_ratio: float, trigger_ratio: float, interval: int, fee_rate: float) -> dict:
    if not is_valid_window(window,2):
        raise ValueError("Historical window is empty, noncontiguous or unordered")
    if interval < 1 or not 0 <= fee_rate < 1:
        raise ValueError("Invalid interval or fee")
    first,last=window[0],window[-1]
    model=start_model(first,last,sigma=sigma,rate=rate,steps=steps,
                      pay_ratio=pay_ratio,trigger_ratio=trigger_ratio)
    premium=model.initial_price
    shares=float(model.delta(np.asarray(first.value),steps))
    opening_fee=fee_rate*abs(shares)*first.value
    cash=premium-shares*first.value-opening_fee
    paid=opening_fee
    ledger=[{"date":first.day.isoformat(),"spx":first.value,"delta":shares,
             "cash":cash,"portfolio_value":shares*first.value+cash,"fee":opening_fee,"action":"open"}]
    prev=first
    for i, obs in enumerate(window[1:],1):
        cash*=np.exp(rate*(obs.day-prev.day).days/365.)
        action="hold"
        fee=0.
        if obs.day < last.day and i%interval==0:
            new_delta=delta_at(obs.value,obs.day,last.day,sigma=sigma,rate=rate,steps=steps,
                               pay_strike=model.pay_strike,trigger=model.trigger)
            trade=new_delta-shares
            fee=fee_rate*abs(trade)*obs.value
            cash-=trade*obs.value+fee
            shares=new_delta
            paid+=fee
            action="rebalance"
        ledger.append({"date":obs.day.isoformat(),"spx":obs.value,"delta":shares,
                       "cash":cash,"portfolio_value":shares*obs.value+cash,"fee":fee,"action":action})
        prev=obs
    liquidation_fee=fee_rate*abs(shares)*last.value
    paid+=liquidation_fee
    terminal=shares*last.value+cash-liquidation_fee
    payoff=float(model.payoff(np.asarray(last.value)))
    err=terminal-payoff
    return {"start":first.day.isoformat(),"end":last.day.isoformat(),"n_closes":len(window),
            "s0":first.value,"sT":last.value,"return_pct":100*(last.value/first.value-1),
            "strike":model.pay_strike,"trigger":model.trigger,"premium":premium,"payoff":payoff,
            "interval":interval,"fee_rate":fee_rate,"wealth":terminal,"error":err,
            "error_pct_s0":100*err/first.value,"abs_error_pct_s0":100*abs(err)/first.value,
            "shortfall_pct_s0":100*max(-err,0)/first.value,"fees_pct_s0":100*paid/first.value,
            "ledger":ledger}


def no_hedge(window: list[Close], *, sigma: float, rate: float, steps: int,
             pay_ratio:float, trigger_ratio:float) -> dict:
    model=start_model(window[0],window[-1],sigma=sigma,rate=rate,steps=steps,
                      pay_ratio=pay_ratio,trigger_ratio=trigger_ratio)
    payoff=float(model.payoff(np.asarray(window[-1].value)))
    wealth=float(model.initial_price*np.exp(rate*model.maturity))
    error=wealth-payoff
    return {"start":window[0].day.isoformat(),"interval":"none","fee_rate":0.,
            "s0":window[0].value,"payoff":payoff,"wealth":wealth,
            "error":error,"error_pct_s0":100*error/window[0].value,
            "abs_error_pct_s0":100*abs(error)/window[0].value,
            "shortfall_pct_s0":100*max(-error,0)/window[0].value,"fees_pct_s0":0.}


def summarize(rows:list[dict]) -> list[dict]:
    groups=sorted({(r["fee_rate"],r["interval"]) for r in rows if r["interval"]!="none"})
    out=[]
    for fee,interval in groups:
        sub=[r for r in rows if r["fee_rate"]==fee and r["interval"]==interval]
        x=np.array([r["error_pct_s0"] for r in sub]); cost=np.array([r["fees_pct_s0"] for r in sub])
        out.append({"fee_rate":fee,"interval":interval,"periods":len(sub),
                    "mean_abs_error_pct_s0":float(np.abs(x).mean()),
                    "median_abs_error_pct_s0":float(np.median(np.abs(x))),
                    "mean_shortfall_pct_s0":float(np.maximum(-x,0).mean()),
                    "shortfall_frequency":float(np.mean(x < -1e-8)),
                    "mean_fees_pct_s0":float(cost.mean()),
                    "max_abs_error_pct_s0":float(np.max(np.abs(x)))})
    return out


def paired_bootstrap(rows:list[dict],a:int,b:int,fee:float=.001,seed:int=42,reps:int=10000)->dict:
    sub={(r["start"],r["interval"]):r for r in rows if r["fee_rate"]==fee and r["interval"]!="none"}
    dates=sorted({r["start"] for r in rows if r["fee_rate"]==fee and r["interval"]!="none"})
    diff=np.array([sub[(d,a)]["abs_error_pct_s0"]-sub[(d,b)]["abs_error_pct_s0"] for d in dates])
    r=np.random.default_rng(seed)
    samples=r.integers(0,len(dates),size=(reps,len(dates)))
    avg=diff[samples].mean(axis=1)
    lo,hi=np.quantile(avg,[.025,.975])
    return {"a":a,"b":b,"fee":fee,"mean_difference_pp":float(np.mean(diff)),
            "ci_low_pp":float(lo),"ci_high_pp":float(hi)}


def write_csv(path:Path,rows:list[dict],cols:list[str]):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c:row.get(c,"") for c in cols})


def plot_results(summary:list[dict],rows:list[dict],output:Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel=[r for r in summary if r["fee_rate"]==.001]
    title={1:"Daily",5:"5-day",20:"20-day",999:"Hold"}
    sel.sort(key=lambda r:INTERVALS.index(r["interval"]))
    x=np.arange(len(sel))
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(x-.2,[r["mean_abs_error_pct_s0"] for r in sel],.4,label="Mean |hedging error|")
    ax.bar(x+.2,[r["mean_shortfall_pct_s0"] for r in sel],.4,label="Mean funding shortfall")
    ax.set_xticks(x,[title[r["interval"]] for r in sel]);ax.set_ylabel("% of initial SPX")
    ax.set_title("Q-fitted CRR on historical SPX paths (0.1% fee)")
    ax.grid(axis="y",alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(output/"q_historical_strategy_comparison.png",dpi=160);plt.close(fig)

    pts=sorted({r['start'] for r in rows})
    fig,ax=plt.subplots(figsize=(11,4.7))
    for k in INTERVALS:
        per={r['start']:r['abs_error_pct_s0'] for r in rows if r['interval']==k and r['fee_rate']==.001}
        ax.plot(pts,[per[d] for d in pts],"o-",markersize=3,label=title[k])
    ax.set_ylabel("|hedging error|, % of initial SPX");ax.set_xlabel("Historical period start")
    ax.set_title("Q-fitted CRR: errors by historical episode (0.1% fee)")
    ax.tick_params(axis="x",labelrotation=40);ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(output/"q_historical_period_errors.png",dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure",type=Path,default=ROOT/"results_market"/"probabilities_experiment_6.csv")
    p.add_argument("--csv",type=Path,default=ROOT/"data"/"spx_seven_historical_windows_2022_2025.csv")
    p.add_argument("--config",type=Path,default=ROOT/"config_market.json")
    p.add_argument("--output",type=Path,default=ROOT/"results_market"/"q_historical")
    p.add_argument("--selection",choices=("fixed-seven","random"),default="fixed-seven")
    p.add_argument("--n-periods",type=int,default=50)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--days",type=int,default=36)
    p.add_argument("--first",type=date.fromisoformat,default=date(2022,9,15))
    p.add_argument("--last",type=date.fromisoformat,default=date(2025,12,31))
    p.add_argument("--allow-pre-2022",action="store_true",help="Allow history before Q calibration (EX-POST retrospective stress only)")
    p.add_argument("--steps",type=int,default=200)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8"))
    s_ref=float(cfg["spot"]);rate=float(cfg["rate"]);t_ref=float(cfg["maturity"])
    measure=load_terminal_measure(args.measure,spot=s_ref,rate=rate,maturity=t_ref)
    fit=project_q_onto_crr(measure,spot=s_ref,rate=rate,maturity=t_ref,steps=args.steps,
                           strike=float(cfg["pay_strike"]),trigger=float(cfg["trigger"]))
    sigma=fit.sigma_fit
    daily=load_closes(args.csv)
    if args.selection=="fixed-seven":
        windows=fixed_seven(daily,args.days)
        if len(windows)!=7:
            p.error(f"Only found {len(windows)}/7 complete historical windows in input CSV")
    else:
        if args.first < date(2022,9,15) and not args.allow_pre_2022:
            p.error("Q was estimated 2022-09-15. For earlier historical windows add --allow-pre-2022 (EX-POST stress only)")
        candidates=eligible_windows(daily,args.days,args.first,args.last)
        windows=choose_random_nonoverlap(candidates,args.n_periods,args.seed)
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    pay_ratio=float(cfg["pay_strike"])/s_ref
    trigger_ratio=float(cfg["trigger"])/s_ref
    results=[]
    for w in windows:
        for fee in FEES:
            for interval in INTERVALS:
                results.append(hedge_window(w,sigma=sigma,rate=rate,steps=args.steps,pay_ratio=pay_ratio,
                                            trigger_ratio=trigger_ratio,interval=interval,fee_rate=fee))
        results.append(no_hedge(w,sigma=sigma,rate=rate,steps=args.steps,
                                pay_ratio=pay_ratio,trigger_ratio=trigger_ratio))
    summary=summarize(results)
    bootstrap=[paired_bootstrap(results,1,5,seed=args.seed),
               paired_bootstrap(results,5,20,seed=args.seed),
               paired_bootstrap(results,5,999,seed=args.seed)]
    fields=["start","end","n_closes","s0","sT","return_pct","strike","trigger","premium","payoff",
            "interval","fee_rate","wealth","error","error_pct_s0","abs_error_pct_s0","shortfall_pct_s0","fees_pct_s0"]
    write_csv(output/"historical_period_results.csv",results,fields)
    write_csv(output/"historical_summary.csv",summary,["fee_rate","interval","periods","mean_abs_error_pct_s0",
              "median_abs_error_pct_s0","mean_shortfall_pct_s0","shortfall_frequency","mean_fees_pct_s0","max_abs_error_pct_s0"])
    write_csv(output/"paired_bootstrap.csv",bootstrap,["a","b","fee","mean_difference_pp","ci_low_pp","ci_high_pp"])
    write_csv(output/"selected_windows.csv",[
        {"start":w[0].day.isoformat(),"expiry":w[-1].day.isoformat(),"n_closes":len(w),
         "s0":w[0].value,"sT":w[-1].value,"return_pct":100*(w[-1].value/w[0].value-1)}
        for w in windows], ["start","expiry","n_closes","s0","sT","return_pct"])
    plot_results(summary,results,output)
    with (output/"hedge_ledger_first_window.csv").open("w",newline="",encoding="utf-8") as f:
        cols=["date","spx","delta","cash","portfolio_value","fee","action"]
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
        first=next(r for r in results if r["interval"]==5 and r["fee_rate"]==.001)
        for r in first["ledger"]: writer.writerow(r)
    text=["# Real SPX paths — Q → CRR hedge ONLY","",
          f"Part I recovered Q: {len(measure.states)} states; reference date 2022-09-15",
          f"W1-fitted sigma = {sigma:.8%}; W1 = {fit.distance:.4f} SPX points; no price matching",
          f"Q gap value on 2022-09-15 = {fit.target_gap:.4f}; CRR shadow premium = {fit.crr_gap:.4f}",
          f"Historical windows = {len(windows)}, selection = {args.selection}; fee includes opening, rebalancing, liquidation",
          f"Positive gap payoffs = {sum(next(r['payoff'] for r in results if r['start']==w[0].day.isoformat() and r['interval']==1)>0 for w in windows)}/{len(windows)}",
          "", "All metrics are percentages of each starting SPX; lower is better.",
          "| Fee | Rebalance | Mean absolute error | Mean shortfall | Shortfall frequency | Mean fees |",
          "|---|---|---:|---:|---:|---:|"]
    for r in sorted(summary,key=lambda x:(x["fee_rate"],INTERVALS.index(x["interval"]))):
        text.append(f"| {r['fee_rate']:.1%} | {r['interval']} | {r['mean_abs_error_pct_s0']:.4f}% | "
                    f"{r['mean_shortfall_pct_s0']:.4f}% | {r['shortfall_frequency']:.1%} | {r['mean_fees_pct_s0']:.4f}% |")
    text.extend(["", "Methodological caveats:",
       "- Real FRED daily closing SPX prices, but HYPOTHETICAL PM close-to-close cash-settled gap contracts.",
       "- Index is not directly tradable; executions are a frictional shadow hedge at official closes.",
       "- Fixed Q from 2022-09-15 throughout; frozen sigma and interest rate, no daily recalibration.",
       "- Starts before 2022-09-15 (when explicitly allowed) use future information. EX-POST retrospective stress only.",
       "- No hedging intra-day, no dividends, futures basis, bid/ask spreads or funding constraints.",
       "- For 7 windows the intervals are exploratory; CI will be wide.",
       "- Delta is recomputed by a CRR tree with fixed step count and changing remaining maturity, not exact rebalancing along one original tree."])
    (output/"SUMMARY.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print("\nQ → CRR → HISTORICAL SPX ONLY")
    print(f"Q states={len(measure.states)}; W1-fitted sigma={sigma:.6%}; model gap premium at reference={fit.crr_gap:.4f}")
    print(f"Real historical windows={len(windows)}; payoff positive in {sum(w[-1].value > w[0].value*trigger_ratio for w in windows)}")
    print("Fee   Rebalance  MeanAbs%S0  MeanShortfall%S0  ShortfallFreq  MeanFees%S0")
    for r in sorted(summary,key=lambda x:(x["fee_rate"],INTERVALS.index(x["interval"]))):
        print(f"{r['fee_rate']:4.1%} {r['interval']:>9} {r['mean_abs_error_pct_s0']:12.4f} "
              f"{r['mean_shortfall_pct_s0']:17.4f} {r['shortfall_frequency']:14.1%} {r['mean_fees_pct_s0']:13.4f}")
    print(f"Results written to: {output.resolve()}")

if __name__=="__main__":
    main()
