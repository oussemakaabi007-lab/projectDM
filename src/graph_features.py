from pathlib import Path
import networkx as nx
import pandas as pd

from audit_graphs import find_all_dot_files, load_dot_as_digraph
from inspect_levels import VGLC_ROOT


def _tokenize_labels(values: list[str]) -> set[str]:
    tokens: set[str] = set()
    for val in values:
        for part in str(val).split(","):
            tok = part.strip()
            if tok:
                tokens.add(tok)
    return tokens


def extract_graph_features(G: nx.DiGraph, game: str, dungeon_id: str) -> dict:
    """Extract topological and room/edge semantic features from a dungeon DiGraph."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    U = G.to_undirected()
    if n_nodes > 0:
        avg_degree = sum(dict(U.degree()).values()) / n_nodes
        avg_clustering = nx.average_clustering(U)
        betw = nx.betweenness_centrality(U, normalized=True)
        max_betweenness = max(betw.values()) if betw else 0.0
        mean_betweenness = sum(betw.values()) / n_nodes
        n_components = nx.number_connected_components(U)
    else:
        avg_degree = 0.0
        avg_clustering = 0.0
        max_betweenness = 0.0
        mean_betweenness = 0.0
        n_components = 0
    cycle_rank = max(0, n_edges - n_nodes + n_components)
    cycle_ratio = (cycle_rank / n_edges) if n_edges > 0 else 0.0
    density = nx.density(G) if n_nodes > 1 else 0.0

    node_token_sets = [_tokenize_labels([G.nodes[n].get("label", "")]) for n in G.nodes()]
    denom = max(1, n_nodes)
    enemy_ratio = sum(1 for ts in node_token_sets if "e" in ts) / denom
    puzzle_ratio = sum(1 for ts in node_token_sets if "p" in ts) / denom
    key_node_ratio = sum(1 for ts in node_token_sets if ("k" in ts or "K" in ts)) / denom
    item_node_ratio = sum(1 for ts in node_token_sets if ("i" in ts or "I" in ts)) / denom
    edge_token_sets = [_tokenize_labels([d.get("label", "")]) for _, _, d in G.edges(data=True)]
    e_denom = max(1, n_edges)
    locked_edge_ratio = sum(1 for ts in edge_token_sets if ("l" in ts or "k" in ts or "I" in ts)) / e_denom
    barrier_edge_ratio = sum(1 for ts in edge_token_sets if ("b" in ts or "s" in ts)) / e_denom

    return {
        "game": game,
        "dungeon": dungeon_id,
        "nodes": n_nodes,
        "edges": n_edges,
        "avg_degree": round(float(avg_degree), 3),
        "density": round(float(density), 3),
        "cycle_ratio": round(float(cycle_ratio), 3),
        "avg_clustering": round(float(avg_clustering), 3),
        "max_betweenness": round(float(max_betweenness), 3),
        "mean_betweenness": round(float(mean_betweenness), 3),
        "enemy_ratio": round(float(enemy_ratio), 3),
        "puzzle_ratio": round(float(puzzle_ratio), 3),
        "key_node_ratio": round(float(key_node_ratio), 3),
        "item_node_ratio": round(float(item_node_ratio), 3),
        "locked_edge_ratio": round(float(locked_edge_ratio), 3),
        "barrier_edge_ratio": round(float(barrier_edge_ratio), 3),
    }


def build_graph_dataset(vglc_root: Path = VGLC_ROOT) -> pd.DataFrame:
    grouped = find_all_dot_files(vglc_root)
    rows: list[dict] = []
    for game, files in grouped.items():
        for dot_path in files:
            G = load_dot_as_digraph(dot_path)
            rows.append(extract_graph_features(G, game=game, dungeon_id=dot_path.stem))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_graph_dataset()
    print(f"Extracted {len(df)} dungeon graphs across {df['game'].nunique()} game folders:\n")
    print(df.groupby("game")[["nodes", "edges", "avg_degree", "cycle_ratio", "locked_edge_ratio"]].mean().round(3).to_string())