from __future__ import annotations

import argparse
from pathlib import Path

from run_clustering import main as run_spatial
from explain_model import explain_clusters
from cluster_graphs import run_graph_clustering

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze spatial level patterns and dungeon graph structures from The VGLC."
    )
    parser.add_argument(
        "--mode",
        choices=("all", "spatial", "graph"),
        default="all",
        help="Analysis to execute (default: all).",
    )
    args = parser.parse_args()

    if args.mode in ("all", "spatial"):
        print("\n" + "=" * 72)
        print("SPATIAL PATTERN MINING")
        print("=" * 72)
        run_spatial()
        explain_clusters(OUTPUT_DIR / "clustered_windows.csv", OUTPUT_DIR)

    if args.mode in ("all", "graph"):
        print("\n" + "=" * 72)
        print("DUNGEON GRAPH PATTERN MINING")
        print("=" * 72)
        run_graph_clustering(OUTPUT_DIR)


if __name__ == "__main__":
    main()
