"""Elo bar chart — BT-MLE computation rendered as a matplotlib bar plot
with vertical 95% CI lines. Appears alongside the table in the HTML report.
"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from benchopt import BasePlot

from benchmark_utils.elo_utils import (
    ELO_ANCHOR,
    N_BOOTSTRAP,
    build_task_aware_pivot,
    elo_table,
)


class Plot(BasePlot):
    name = "Elo bar"
    type = "image"
    options = {}

    def plot(self, df):
        pivot = build_task_aware_pivot(df)

        if pivot.empty or pivot.shape[0] < 2 or pivot.shape[1] < 2:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center",
                    transform=ax.transAxes)
            fig.tight_layout()
        else:
            table = elo_table(pivot)

            labels = [f"{i+1:02d}. {row.solver}"
                      for i, row in enumerate(table.itertuples(index=False))]
            ratings = table["elo"].tolist()
            lows    = table["ci_low"].tolist()
            highs   = table["ci_high"].tolist()
            solvers = table["solver"].tolist()

            n = len(labels)
            x = np.arange(n)
            colors = [self.get_style(s)["color"] for s in solvers]

            fig, ax = plt.subplots(figsize=(max(6, n * 1.2), 5))

            ax.bar(x, ratings, color=colors, alpha=0.85, zorder=2)

            # Vertical CI lines with end caps.
            for xi, low, high, color in zip(x, lows, highs, colors):
                ax.vlines(xi, low, high, colors=color, linewidth=2.5, zorder=3)
                ax.hlines([low, high], xi - 0.15, xi + 0.15,
                          colors=color, linewidth=1.5, zorder=3)

            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
            ax.set_ylabel("ELO rating")
            ax.set_title(
                "Task-aware ELO ranking\n"
                "(forecasting: wql · classification: balanced_accuracy"
                " · anomaly: auc_pr)"
            )
            ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=1)
            ax.annotate(
                f"datasets={pivot.shape[1]}, bootstrap_rounds={N_BOOTSTRAP}, "
                f"CI=2.5–97.5%, mean anchored at {ELO_ANCHOR:.0f}",
                xy=(0.01, 0.01), xycoords="axes fraction",
                fontsize=7, color="grey",
            )
            fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        img_array = (
            np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
        )
        plt.close(fig)
        return [{"image": img_array}]

    def get_metadata(self, df):
        return {
            "title": (
                "Task-aware ELO bar chart "
                "(forecasting: wql, classification: balanced_accuracy, "
                f"anomaly: auc_pr) — bootstrap N={N_BOOTSTRAP}, "
                f"mean anchored at {ELO_ANCHOR:.0f}"
            ),
        }
