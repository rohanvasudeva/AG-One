"""Generate comparison charts for PDF reports from verified metrics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from project_facts import METRICS

ASSETS = Path(__file__).resolve().parent / "assets"


def _bar(names, values, ylabel, title, path, color="#2c7fb8"):
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(names))
    ax.barh(y, values, color=color)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel(ylabel)
    ax.set_title(title)
    ax.invert_yaxis()
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    names = [m[0] for m in METRICS]
    mae = [m[1] for m in METRICS]
    rmse = [m[2] for m in METRICS]
    r2 = [m[3] for m in METRICS]
    _bar(names, mae, "MAE (t/ha)", "Test MAE comparison (lower better)", ASSETS / "cmp_mae.png", "#66c2a5")
    _bar(names, rmse, "RMSE (t/ha)", "Test RMSE comparison (lower better)", ASSETS / "cmp_rmse.png", "#fc8d62")
    _bar(names, r2, "R²", "Test R² comparison (higher better)", ASSETS / "cmp_r2.png", "#8da0cb")

    # Combined overview
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    short = [n.replace("Hybrid — ", "H-") for n in names]
    for ax, vals, title, c in zip(
        axes,
        [mae, rmse, r2],
        ["MAE (t/ha)", "RMSE (t/ha)", "R²"],
        ["#66c2a5", "#fc8d62", "#8da0cb"],
    ):
        ax.barh(np.arange(len(short)), vals, color=c)
        ax.set_yticks(np.arange(len(short)))
        ax.set_yticklabels(short, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(title)
    fig.suptitle("Overall model performance (chronological test ≥2016)")
    fig.tight_layout()
    fig.savefig(ASSETS / "cmp_overview.png", dpi=140)
    plt.close(fig)

    # Timeline split diagram
    fig, ax = plt.subplots(figsize=(10, 2.2))
    ax.broken_barh([(1997, 19)], (0.35, 0.3), facecolors="#2c7fb8", label="Train ≤2015")
    ax.broken_barh([(2016, 5)], (0.35, 0.3), facecolors="#fc8d62", label="Test ≥2016")
    ax.set_xlim(1996, 2022)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Agricultural year start")
    ax.set_title("Chronological train/test split")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(ASSETS / "timeline_split.png", dpi=140)
    plt.close(fig)

    # Hybrid architecture (simple boxes via text plot)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    boxes = [
        (3.5, 9, "Agricultural features"),
        (1, 7, "MLP"),
        (4, 7, "TabNet"),
        (7, 7, "CatBoost"),
        (3.5, 5, "Base predictions (p1,p2,p3)"),
        (3.5, 3.2, "OOF → Ridge / Weighted / Mean"),
        (3.5, 1.4, "Final yield (t/ha)"),
    ]
    for x, y, t in boxes:
        ax.add_patch(plt.Rectangle((x - 1.4, y - 0.45), 2.8, 0.9, fill=True, facecolor="#e8f4f8", edgecolor="#2c7fb8"))
        ax.text(x, y, t, ha="center", va="center", fontsize=9)
    for x in [1, 4, 7]:
        ax.annotate("", xy=(x, 7.45), xytext=(3.5, 8.55), arrowprops=dict(arrowstyle="->", color="#555"))
        ax.annotate("", xy=(3.5, 5.45), xytext=(x, 6.55), arrowprops=dict(arrowstyle="->", color="#555"))
    ax.annotate("", xy=(3.5, 3.65), xytext=(3.5, 4.55), arrowprops=dict(arrowstyle="->", color="#555"))
    ax.annotate("", xy=(3.5, 1.85), xytext=(3.5, 2.75), arrowprops=dict(arrowstyle="->", color="#555"))
    ax.set_title("Hybrid stacking architecture")
    fig.tight_layout()
    fig.savefig(ASSETS / "hybrid_arch.png", dpi=140)
    plt.close(fig)

    # Workflow
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.axis("off")
    steps = [
        "Data collection (scripts/data_collection)",
        "Cleaning & QC (MoA APY)",
        "Compatible joins → modeling table",
        "Chronological split (≤2015 / ≥2016)",
        "Baseline sklearn (LR / DT / RF)",
        "MLP · TabNet · CatBoost",
        "Hybrid OOF stacking",
        "Test evaluation (MAE / RMSE / R²)",
    ]
    for i, s in enumerate(steps):
        y = 9.2 - i * 1.1
        ax.add_patch(plt.Rectangle((1, y - 0.35), 8, 0.7, facecolor="#f7f7f7", edgecolor="#333"))
        ax.text(5, y, s, ha="center", va="center", fontsize=9)
        if i < len(steps) - 1:
            ax.annotate("", xy=(5, y - 0.75), xytext=(5, y - 0.4), arrowprops=dict(arrowstyle="->", color="#333"))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title("End-to-end project workflow")
    fig.tight_layout()
    fig.savefig(ASSETS / "workflow.png", dpi=140)
    plt.close(fig)

    print("Charts written to", ASSETS)


if __name__ == "__main__":
    main()
