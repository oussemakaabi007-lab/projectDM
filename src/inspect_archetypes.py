from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from cluster_compare import FEATURE_COLS, resolve_game_level_dir
from inspect_levels import VGLC_ROOT, load_grid


def show_representative_windows(
    csv_path: Path,
    n_clusters: int = 5,
    top_n: int = 2,
) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        print("CSV is empty:", csv_path)
        return

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURE_COLS])

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    labels = model.fit_predict(X_scaled)
    df = df.copy()
    df["cluster"] = labels
    centers = model.cluster_centers_
    dists = np.linalg.norm(X_scaled - centers[labels], axis=1)
    df["dist_to_center"] = dists
    grid_cache: dict[tuple[str, str], np.ndarray] = {}

    for c in range(n_clusters):
        sub = df[df["cluster"] == c].sort_values("dist_to_center").head(top_n)
        print("=" * 72)
        print(f"CLUSTER {c}  (total windows: {(df['cluster'] == c).sum()})")
        means = df[df["cluster"] == c][FEATURE_COLS].mean().round(3).to_dict()
        print("Mean profile:", means)
        print("-" * 72)

        for _, row in sub.iterrows():
            game = str(row["game"])
            level_id = str(row["level"])
            x0 = int(row["x_start"])
            x1 = int(row["x_end"]) if "x_end" in row and pd.notna(row["x_end"]) else x0 + 16

            key = (game, level_id)
            if key not in grid_cache:
                level_dir = resolve_game_level_dir(VGLC_ROOT, game)
                txt_path = (level_dir / f"{level_id}.txt") if level_dir else None
                if txt_path and txt_path.exists():
                    grid_cache[key] = load_grid(txt_path)
                else:
                    grid_cache[key] = np.empty((0, 0), dtype="<U1")

            print(
                f"  -> {game} | {level_id} | x=[{x0}:{x1}] | "
                f"solid={row['solid_ratio']:.2f}, climb={row['climb_ratio']:.2f}, "
                f"haz={row['hazard_ratio']:.2f}, v_bal={row['vertical_balance']:.2f}, "
                f"h_std={row['height_std']:.2f}"
            )

            grid = grid_cache[key]
            if grid.size > 0:
                slice_2d = grid[:, max(0, x0) : min(grid.shape[1], x1)]
                for line in slice_2d:
                    print("     " + "".join(line.tolist()))
            print()


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    csv_file = project_root / "outputs" / "clustered_windows.csv"
    show_representative_windows(csv_file, n_clusters=5, top_n=2)