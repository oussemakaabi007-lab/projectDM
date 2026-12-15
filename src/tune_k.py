import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from cluster_compare import FEATURE_COLS, build_dataset_windows


def sweep_k(df: pd.DataFrame, k_values: range = range(2, 9)) -> pd.DataFrame:
    X_scaled = StandardScaler().fit_transform(df[FEATURE_COLS])
    results = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X_scaled)
        results.append({
            "k": k,
            "inertia": round(float(model.inertia_), 1),
            "silhouette": round(float(silhouette_score(X_scaled, labels)), 3),
        })
    return pd.DataFrame(results)


if __name__ == "__main__":
    df = build_dataset_windows(["Super Mario Bros", "Lode Runner"], window_width=16, stride=8)
    print(sweep_k(df).to_string(index=False))