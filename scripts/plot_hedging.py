
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_market"

with (RESULTS / "crr_hedging_experiment.csv").open() as f:
    rows = list(csv.DictReader(f))

intervals = [1, 5, 20, 200]
fee_rates = [0.0, 0.001]


def plot_metric(metric, title, filename):
    fig, ax = plt.subplots(figsize=(9, 5))

    for fee_rate in fee_rates:
        values = []

        for interval in intervals:
            row = next(
                row for row in rows
                if float(row["fee_rate"]) == fee_rate
                and int(row["rebalance_every"]) == interval
            )
            values.append(float(row[metric]))

        ax.plot(
            range(len(intervals)),
            values,
            marker="o",
            linewidth=2,
            label=f"Commission {fee_rate:.1%}",
        )

    ax.set_xticks(range(len(intervals)))
    ax.set_xticklabels([
        "Every step",
        "Every 5 steps",
        "Every 20 steps",
        "No rebalancing",
    ])

    ax.set_xlabel("Rebalancing frequency")
    ax.set_ylabel("SPX index points")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=200)
    plt.close(fig)


plot_metric(
    "mean_abs_error",
    "Mean absolute hedging error",
    "crr_hedging_error.png",
)

plot_metric(
    "mean_fees",
    "Mean transaction costs",
    "crr_transaction_costs.png",
)

print("Charts saved to results_market/")
