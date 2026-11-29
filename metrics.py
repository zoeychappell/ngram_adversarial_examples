'''
Zoey Chappell and Jonah Whitney
Tri-gram adversarial examples. 
'''

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def graph_attack_results(summary_csv, 
                         save_path="./fool_result/attack_comparison.png",
                         show=True
                        ):
    df = pd.read_csv(summary_csv)

    # Use the most recent run for each method.
    # This prevents older experiments from being mixed into
    # the current comparison.
    latest_runs = (
        df.sort_values("run_id")
          .groupby("method", as_index=False)
          .tail(1)
    )

    method_order = ["bigram_only", "trigram_only", "combined"]
    latest_runs["method"] = pd.Categorical(
        latest_runs["method"],
        categories=method_order,
        ordered=True
    )
    latest_runs = latest_runs.sort_values("method")

    labels = {
        "bigram_only": "Bigrams only",
        "trigram_only": "Trigrams only",
        "combined": "Combined"
    }

    methods = [labels[m] for m in latest_runs["method"]]

    # Primary metrics are calculated over successful attacks.
    metrics = [
        ("ASR", "ASR", "Attack Success Rate", "%", 100),
        ("AWR_rate", "AWR", "Average Word Replacement Rate", "%", 100),
        ("USE", "USE", "Semantic Similarity (USE)", "", 1)
    ]

    colors = ["#4285F4", "#A142F4", "#34A853"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (column, short_name, title, suffix, multiplier) in zip(
        axes, metrics
    ):
        values = latest_runs[column].astype(float).to_numpy() * multiplier

        bars = ax.bar(
            methods,
            values,
            color=colors,
            width=0.6
        )

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(short_name + (" (%)" if suffix == "%" else ""))
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

        # Show exact values above each bar, plus successful/eligible
        # counts for ASR.
        for i, (bar, value) in enumerate(zip(bars, values)):
            if np.isnan(value):
                label = "N/A"
            elif column == "ASR":
                successful = int(latest_runs.iloc[i]["successful_attacks"])
                eligible = int(latest_runs.iloc[i]["eligible_samples"])
                label = f"{value:.1f}%\n({successful}/{eligible})"
            elif suffix == "%":
                label = f"{value:.2f}%"
            else:
                label = f"{value:.4f}"

            ax.annotate(
                label,
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

        # Keep rates within sensible ranges.
        if column == "ASR":
            ax.set_ylim(0, 110)
        elif column == "USE":
            ax.set_ylim(0, 1.1)

    fig.suptitle(
        "Adversarial Attack Method Comparison",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)
    print(f"Graph saved to: {save_path}")

def main(): 
    summary_csv = 'fool_result\\imdb\\word_bdlstm\\metrics_summary.csv'
    graph_attack_results(summary_csv)

if __name__ == '__main__': 
    main()