import json
from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.q_historical_backtest import (
    Close, load_closes, fixed_seven, eligible_windows, choose_random_nonoverlap,
    hedge_window, summarize, start_model, paired_bootstrap
)
from src.q_linked_crr import load_terminal_measure, project_q_onto_crr

CONFIG = json.loads((ROOT/'config_market.json').read_text())

def param():
    return dict(sigma=0.22425234028654434,rate=CONFIG['rate'],steps=200,
                pay_ratio=CONFIG['pay_strike']/CONFIG['spot'],
                trigger_ratio=CONFIG['trigger']/CONFIG['spot'])


def test_first_part_q_is_actual_calibration_input():
    q=load_terminal_measure(ROOT/'results_market/probabilities_experiment_6.csv',
        spot=CONFIG['spot'],rate=CONFIG['rate'],maturity=CONFIG['maturity'])
    fitted=project_q_onto_crr(q, spot=CONFIG['spot'],rate=CONFIG['rate'],
        maturity=CONFIG['maturity'],steps=200,
        strike=CONFIG['pay_strike'],trigger=CONFIG['trigger'])
    assert len(q.states)==401
    assert fitted.sigma_fit == pytest.approx(.22425234028654434,abs=1e-6)
    assert fitted.target_gap == pytest.approx(117.77818, abs=1e-3)


def test_actual_seven_windows_are_complete_and_disjoint():
    data=load_closes(ROOT/'data/spx_seven_historical_windows_2022_2025.csv')
    windows=fixed_seven(data)
    assert len(windows)==7
    assert all(w[-1].day < windows[i+1][0].day for i,w in enumerate(windows[:-1]))
    assert windows[0][0].day==date(2022,9,15)


def test_zero_cost_hedge_self_financing_initially():
    w=fixed_seven(load_closes(ROOT/'data/spx_seven_historical_windows_2022_2025.csv'))[0]
    result=hedge_window(w,interval=5,fee_rate=0.,**param())
    assert result['ledger'][0]['portfolio_value']==pytest.approx(result['premium'])
    assert result['premium']==pytest.approx(108.75536,abs=.01)


def test_higher_transaction_cost_never_increases_terminal_wealth_for_fixed_path():
    w=fixed_seven(load_closes(ROOT/'data/spx_seven_historical_windows_2022_2025.csv'))[1]
    a=hedge_window(w,interval=5,fee_rate=0.,**param())
    b=hedge_window(w,interval=5,fee_rate=.001,**param())
    assert b['wealth'] <= a['wealth']
    assert b['fees_pct_s0']>0
    assert a['payoff']==b['payoff']


def test_random_sample_no_overlap_deterministic():
    data=[Close(date(2023,1,1)+timedelta(days=i),100+i*.1) for i in range(250)]
    candidates=eligible_windows(data,days=36,first=date(2023,1,1),last=date(2023,9,1))
    first=choose_random_nonoverlap(candidates,5,seed=42)
    second=choose_random_nonoverlap(candidates,5,seed=42)
    assert [w[0].day for w in first]==[w[0].day for w in second]
    assert all(a[-1].day < b[0].day for a,b in zip(first,first[1:]))


def test_insufficient_data_fails_rather_than_reusing_windows():
    data=[Close(date(2023,1,1)+timedelta(days=i),100) for i in range(100)]
    c=eligible_windows(data,days=36,first=date(2023,1,1),last=date(2023,12,31))
    with pytest.raises(ValueError,match='requested'):
        choose_random_nonoverlap(c,20,seed=42)


def test_bootstrap_paired_by_dates():
    rows=[]
    for i in range(8):
        for k in (1,5):
            rows.append({'start':str(i),'interval':k,'fee_rate':.001,
                         'abs_error_pct_s0':float(i+k/10)})
    r=paired_bootstrap(rows,1,5,seed=4,reps=1000)
    assert r['mean_difference_pp']==pytest.approx(-.4)
    assert r['ci_low_pp']==pytest.approx(-.4)


def test_moneyness_ratio_preserved_across_windows():
    w=fixed_seven(load_closes(ROOT/'data/spx_seven_historical_windows_2022_2025.csv'))
    a=start_model(w[0][0],w[0][-1],**param())
    b=start_model(w[-1][0],w[-1][-1],**param())
    assert a.trigger/a.spot ==pytest.approx(b.trigger/b.spot)
    assert a.pay_strike/a.spot ==pytest.approx(b.pay_strike/b.spot)
