from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

FEATURE_COLS = ["empty_ratio", "solid_ratio", "hazard_ratio", "climb_ratio", "vertical_balance", "height_std"]

def explain_clusters(csv_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(csv_path)
    required = set(FEATURE_COLS + ["game", "cluster"])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"No data found in: {csv_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = df.groupby("cluster")[FEATURE_COLS].mean().sort_index()
    proportions = pd.crosstab(df["game"], df["cluster"], normalize="index").reindex(columns=profile.index, fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    proportions.plot(kind="bar", stacked=True, ax=axes[0], colormap="tab20")
    axes[0].set_title("Cluster Mix by Game (Proportion of Windows)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Proportion of Windows")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    im = axes[1].imshow(profile.values, aspect="auto", cmap="YlGnBu")
    axes[1].set_title("Mean Feature Values per Cluster")
    axes[1].set_xticks(range(len(FEATURE_COLS)))
    axes[1].set_xticklabels(FEATURE_COLS, rotation=25, ha="right", fontsize=8)
    axes[1].set_yticks(range(len(profile.index)))
    axes[1].set_yticklabels([f"Cluster {c}" for c in profile.index], fontsize=8)
    for r in range(profile.shape[0]):
        for c in range(profile.shape[1]):
            axes[1].text(c, r, f"{profile.iloc[r, c]:.2f}", ha="center", va="center", color="black", fontsize=7)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    chart_path = out_dir / "spatial_model_explanation.png"
    fig.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    profile.to_csv(out_dir / "archetype_summary.csv")
    print(f"Saved spatial explanation chart to: {chart_path}")

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    explain_clusters(project_root / "outputs" / "clustered_windows.csv", project_root / "outputs")
