"""Tests for the historical *strategy engine*, independent of FRED access."""

import csv
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.multi_period_backtest import (
    Observation, aggregate, build_model, load_daily_csv, run_no_hedge,
    run_strategy, select_windows, select_sequential_windows, PAY_RATIO, TRIGGER_RATIO
)


def sample_window(multiplier=1.0, last_multiplier=1.0):
    start=date(2023,3,15)
    spot=[3901.35, 3890., 3920., 3950., 4020., 4000., 4045., 4090., 4130.]
    result=[Observation(start+timedelta(days=i*4),s*multiplier)
            for i,s in enumerate(spot)]
    result[-1]=Observation(result[-1].day, result[-1].close*last_multiplier)
    return result


def test_fred_csv_loader(tmp_path):
    p=tmp_path/'fred.csv'
    p.write_text('observation_date,SP500\n2023-03-15,3891.93\n2023-03-16,.\n2023-03-17,3916.64\n')
    obs=load_daily_csv(p)
    assert len(obs)==2 and obs[0].close==3891.93
    assert obs[1].day.isoformat()=='2023-03-17'


def test_anchors_do_not_cherry_pick_and_require_coverage():
    records=[Observation(date(2023,3,15)+timedelta(days=k),3901.35)
             for k in range(40)]
    windows=select_windows(records)
    assert len(windows)==1
    assert windows[0][0].day==date(2023,3,15)
    assert windows[0][-1].day==date(2023,4,20)
    assert len(windows[0])==37


def test_fixed_relative_strikes_and_terminal_payoff():
    w=sample_window()
    r=run_strategy(w,5,0.0)
    assert r['pay_strike']==pytest.approx(w[0].close*PAY_RATIO)
    assert r['trigger']==pytest.approx(w[0].close*TRIGGER_RATIO)
    assert r['payoff']==pytest.approx(w[-1].close-r['pay_strike'])
    assert r['premium']>0 and np.isfinite(r['error'])


def test_fees_reduce_terminal_wealth_on_same_path():
    w=sample_window()
    for interval in (1,5,20,999):
        a=run_strategy(w,interval,0.0)
        b=run_strategy(w,interval,0.001)
        assert b['wealth'] <= a['wealth'] + 1e-8
        assert b['fees']>=0
        assert b['payoff']==a['payoff']


def test_not_looking_ahead_at_maturity():
    w=sample_window()
    w2=sample_window(last_multiplier=1.15)
    a=run_strategy(w,1,0.0)
    b=run_strategy(w2,1,0.0)
    assert a['premium']==pytest.approx(b['premium'])
    # All pre-settlement positions and wealth must be identical.
    for x,y in zip(a['ledger'][:-1],b['ledger'][:-1]):
        assert x==y
    assert a['payoff'] != b['payoff']


def test_scale_invariance_of_normalized_error():
    w=sample_window()
    scaled=sample_window(multiplier=1.75)
    for interval in (1,5,999):
        a=run_strategy(w,interval,0.001)
        b=run_strategy(scaled,interval,0.001)
        assert a['error_pct_s0']==pytest.approx(b['error_pct_s0'],abs=1e-9)
        assert b['payoff']==pytest.approx(a['payoff']*1.75,abs=1e-7)


def test_zero_fee_and_high_fee_controls():
    w=sample_window()
    with pytest.raises(ValueError):
        run_strategy(w,0,0.001)
    with pytest.raises(ValueError):
        run_strategy(w,1,1.0)
    r=run_no_hedge(w)
    m=build_model(w[0].close,w[0].day,w[-1].day,w[0].close,.2417,.0275625,200)
    assert r['wealth']==pytest.approx(m.initial_price*np.exp(m.rate*m.maturity))


def test_aggregate_metrics():
    w=sample_window()
    w2=sample_window(last_multiplier=1.08)
    r=[run_strategy(x,i,fee) for x in (w,w2) for fee in (0.,0.001) for i in (1,5)]
    a=aggregate(r)
    assert len(a)==4
    assert all(x['n']==2 for x in a)
    assert all(x['mae_pct_s0']>=0 for x in a)
    assert all(0<=x['shortfall_share']<=1 for x in a)


def test_sequential_windows_nonoverlapping():
    start=date(2023,1,1)
    records=[Observation(start+timedelta(days=k),3901.35) for k in range(120)]
    w=select_sequential_windows(records,days=36,first=start)
    assert len(w)==3
    assert all(a[-1].day<b[0].day for a,b in zip(w,w[1:]))
    assert all((x[-1].day-x[0].day).days>=36 for x in w)
