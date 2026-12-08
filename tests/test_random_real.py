"""Deterministic tests for period selection, pairing and hedge calculations."""

from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.test_real_data import (
    Observation,
    eligible_windows,
    select_random_nonoverlap,
    summarize_pairing,
    run_experiment,
)


def fabricated_daily_data():
    """Synthetic weekdays only: testing selection logic, NEVER historical results."""
    out=[]
    day=date(2017,1,1)
    while day<=date(2025,12,31):
        if day.weekday()<5:
            t=(day-date(2017,1,1)).days
            out.append(Observation(day, 3901.35*np.exp(0.00007*t+0.02*np.sin(t/40))))
        day+=timedelta(days=1)
    return out


def test_50_nonoverlap_and_deterministic():
    candidates=eligible_windows(fabricated_daily_data())
    x=select_random_nonoverlap(candidates, 50, seed=42)
    y=select_random_nonoverlap(candidates, 50, seed=42)
    assert len(x)==len(y)==50
    assert [w[0].day for w in x] == [w[0].day for w in y]
    assert all(x[i][-1].day < x[i+1][0].day for i in range(49))
    assert all((w[-1].day - w[0].day).days>=36 for w in x)
    assert all(len(w)>=18 for w in x)


def test_seed_changes_selection():
    candidates=eligible_windows(fabricated_daily_data())
    a=select_random_nonoverlap(candidates, 50, seed=42)
    b=select_random_nonoverlap(candidates, 50, seed=43)
    assert [w[0].day for w in a] != [w[0].day for w in b]


def test_insufficient_data_fails_instead_of_reusing_windows():
    candidates=eligible_windows(fabricated_daily_data()[:100])
    with pytest.raises(ValueError,match='Could select only'):
        select_random_nonoverlap(candidates, 50, seed=42)


def test_paired_bootstrap_zero_when_strategies_identical():
    records=[]
    for i in range(50):
        for k in (1,5):
            records.append({"start":f"2022-01-{i+1:02d}","interval":k,"fee_rate":0.001,
                            "abs_error_pct_s0":float(i%7)})
    result=summarize_pairing(records,1,5)
    assert result['mean_difference_pp']==0
    assert result['ci_low_pp']==0
    assert result['ci_high_pp']==0


def test_backtest_smoke_and_csv(tmp_path):
    candidates=eligible_windows(fabricated_daily_data()[:280])
    windows=select_random_nonoverlap(candidates, 3, seed=42)
    result=run_experiment(windows,sigma=0.2417,rate=0.0275625,steps=50,
                          output=tmp_path,seed=42)
    assert len(result['results'])==27
    assert len(result['summary'])==8
    assert len(result['pairs'])==3
    assert all(np.isfinite(r['mae_pct_s0']) for r in result['summary'])
    assert (tmp_path/'SUMMARY.md').exists()
    assert (tmp_path/'period_results.csv').exists()
    assert (tmp_path/'selected_windows.csv').exists()
    assert (tmp_path/'paired_bootstrap.csv').exists()
