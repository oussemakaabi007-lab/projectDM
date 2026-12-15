from pathlib import Path
from cluster_compare import build_dataset_windows, compare_games, fit_kmeans_archetypes


def main() -> None:
    target_games = ["Super Mario Bros", "Lode Runner","Super Mario Kart","Rainbow Islands","Doom","MegaMan"]
    df = build_dataset_windows(target_games, window_width=16, stride=8)

    if df.empty:
        print("No window features extracted. Check game names and VGLC paths.")
        return

    print(f"Total sliding windows extracted: {len(df)}")
    print(df["game"].value_counts().to_string())

    clustered, centroids, sil_score = fit_kmeans_archetypes(df, n_clusters=5)
    print(f"\nSilhouette score (k=5): {sil_score:.3f}")

    print("\n=== Cluster Feature Means (Archetype Profiles) ===")
    print(centroids.to_string())

    counts, proportions, similarity = compare_games(clustered)

    print("\n=== Window Counts by Game & Cluster ===")
    print(counts.to_string())

    print("\n=== Cluster Proportion per Game (Archetype Mix) ===")
    print(proportions.to_string())

    print("\n=== Cosine Similarity Between Games ===")
    print(similarity.to_string())

    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    clustered.to_csv(out_dir / "clustered_windows.csv", index=False)
    print(f"\nSaved full window assignments to: {out_dir / 'clustered_windows.csv'}")


if __name__ == "__main__":
    main()