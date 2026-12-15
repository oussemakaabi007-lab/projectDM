from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from features import extract_grid_windows
from inspect_levels import VGLC_ROOT, load_grid
from legend import classify_symbols, load_game_legend

FEATURE_COLS = [
    "empty_ratio",
    "solid_ratio",
    "hazard_ratio",
    "climb_ratio",
    "vertical_balance",
    "height_std",
]


def resolve_game_level_dir(vglc_root: Path, game_name: str) -> Path | None:
    """Locate the directory containing .txt level grids for a VGLC game."""
    processed = vglc_root / game_name / "Processed"
    if processed.is_dir():
        return processed

    direct = vglc_root / game_name
    if direct.is_dir():
        return direct

    return None


def build_dataset_windows(
    games: list[str],
    vglc_root: Path = VGLC_ROOT,
    window_width: int = 16,
    stride: int = 8,
) -> pd.DataFrame:
    """Extract sliding-window features across multiple games using per-game JSON legends."""
    all_rows: list[dict] = []

    for game in games:
        level_dir = resolve_game_level_dir(vglc_root, game)
        if level_dir is None:
            print(f"[Warning] Level directory not found for '{game}'")
            continue

        legend = load_game_legend(vglc_root, game)
        categories = classify_symbols(legend)

        txt_files = sorted(level_dir.glob("*.txt"))
        for txt_path in txt_files:
            grid = load_grid(txt_path)
            if grid.size == 0:
                continue
            rows = extract_grid_windows(
                grid=grid,
                game=game,
                level_id=txt_path.stem,
                categories=categories,
                window_width=window_width,
                stride=stride,
            )
            all_rows.extend(rows)

    return pd.DataFrame(all_rows)


def fit_kmeans_archetypes(
    df: pd.DataFrame,
    n_clusters: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Standardize features, fit K-Means, and return clustered rows, centroids, and silhouette score."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURE_COLS])

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    clustered = df.copy()
    clustered["cluster"] = model.fit_predict(X_scaled)

    sil_score = float(silhouette_score(X_scaled, clustered["cluster"])) if len(clustered) > n_clusters else 0.0
    centroids = clustered.groupby("cluster")[FEATURE_COLS].mean().round(3)

    return clustered, centroids, sil_score


def compare_games(clustered_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute counts, normalized cluster proportions per game, and pairwise cosine similarity."""
    counts = pd.crosstab(clustered_df["game"], clustered_df["cluster"])
    proportions = pd.crosstab(clustered_df["game"], clustered_df["cluster"], normalize="index").round(3)

    similarity = pd.DataFrame(
        cosine_similarity(proportions.values),
        index=proportions.index,
        columns=proportions.index,
    ).round(3)

    return counts, proportions, similarity