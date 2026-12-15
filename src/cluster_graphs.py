from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from graph_features import build_graph_dataset

GRAPH_FEATURE_COLS = [
    "nodes",
    "edges",
    "avg_degree",
    "density",
    "cycle_ratio",
    "avg_clustering",
    "max_betweenness",
    "mean_betweenness",
    "enemy_ratio",
    "puzzle_ratio",
    "key_node_ratio",
    "item_node_ratio",
    "locked_edge_ratio",
    "barrier_edge_ratio",
]

KEY_DISPLAY_COLS = [
    "nodes",
    "edges",
    "avg_degree",
    "cycle_ratio",
    "max_betweenness",
    "key_node_ratio",
    "locked_edge_ratio",
]


def choose_best_k(X_scaled: np.ndarray, k_min: int = 2, k_max: int = 6) -> tuple[int, pd.DataFrame]:
    max_valid_k = min(k_max, len(X_scaled) - 1)
    rows = []
    for k in range(k_min, max_valid_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 else -1.0
        rows.append({
            "k": k,
            "inertia": round(float(model.inertia_), 1),
            "silhouette": round(sil, 3),
        })
    sweep_df = pd.DataFrame(rows)
    best_row = sweep_df.sort_values(["silhouette", "inertia"], ascending=[False, True]).iloc[0]
    return int(best_row["k"]), sweep_df


def run_graph_clustering(out_dir: Path, k: int | None = None) -> None:
    df = build_graph_dataset()
    if df.empty:
        print("No graph data extracted.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[GRAPH_FEATURE_COLS])

    selected_k, sweep_df = choose_best_k(X_scaled, k_min=2, k_max=6)
    if k is not None:
        selected_k = k

    print("=== Graph K Sweep ===")
    print(sweep_df.to_string(index=False))
    print(f"\nSelected k = {selected_k}\n")

    model = KMeans(n_clusters=selected_k, random_state=42, n_init=20)
    df["cluster"] = model.fit_predict(X_scaled)
    df.to_csv(out_dir / "clustered_graphs.csv", index=False)

    # Archetype summary table
    profile = df.groupby("cluster")[KEY_DISPLAY_COLS].mean().round(3)
    counts = df.groupby(["cluster", "game"]).size().unstack(fill_value=0)
    summary = profile.join(counts)
    print("=== Graph Archetype Summary ===")
    print(summary.to_string())
    summary.to_csv(out_dir / "graph_archetype_summary.csv")

    # Proportions per game across clusters
    props = pd.crosstab(df["game"], df["cluster"], normalize="index")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    props.plot(kind="bar", stacked=True, ax=axes[0], colormap="Set2")
    axes[0].set_title("Dungeon Archetype Mix by Game Folder")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Proportion of Dungeons")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=15, labelsize=8)
    axes[0].legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    means_matrix = df.groupby("cluster")[KEY_DISPLAY_COLS].mean().values
    # Normalize each column 0-1 only for color shading so large counts (nodes/edges) don't wash out ratios
    col_min = means_matrix.min(axis=0, keepdims=True)
    col_max = means_matrix.max(axis=0, keepdims=True)
    denom = np.where((col_max - col_min) == 0, 1.0, col_max - col_min)
    norm_matrix = (means_matrix - col_min) / denom

    im = axes[1].imshow(norm_matrix, aspect="auto", cmap="YlGnBu")
    axes[1].set_title("Cluster Feature Profiles (Raw Values Labeled)")
    axes[1].set_xticks(range(len(KEY_DISPLAY_COLS)))
    axes[1].set_xticklabels(KEY_DISPLAY_COLS, rotation=25, ha="right", fontsize=8)
    axes[1].set_yticks(range(selected_k))
    axes[1].set_yticklabels([f"Cluster {i}" for i in range(selected_k)], fontsize=8)

    for r in range(means_matrix.shape[0]):
        for c in range(means_matrix.shape[1]):
            axes[1].text(c, r, f"{means_matrix[r, c]:.2f}", ha="center", va="center", color="black", fontsize=7)

    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Relative Column Scale")
    plt.tight_layout()

    chart_path = out_dir / "graph_model_explanation.png"
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved clustered graphs to: {out_dir / 'clustered_graphs.csv'}")
    print(f"Saved summary table to: {out_dir / 'graph_archetype_summary.csv'}")
    print(f"Saved chart to: {chart_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    run_graph_clustering(project_root / "outputs")