from pathlib import Path
from collections import defaultdict
import re
import networkx as nx
from inspect_levels import VGLC_ROOT


NODE_RE = re.compile(r'^\s*"?([^"\s;\-\>]+)"?\s*(?:\[([^\]]*)\])?\s*;?\s*$')
EDGE_RE = re.compile(r'^\s*"?([^"\s;]+)"?\s*-[->]\s*"?([^"\s;]+)"?\s*(?:\[([^\]]*)\])?\s*;?\s*$')
ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def load_dot_as_digraph(dot_path: Path) -> nx.DiGraph:
    """Parse a VGLC .dot file directly into a NetworkX DiGraph without pydot."""
    G = nx.DiGraph()
    text = dot_path.read_text(encoding="utf-8", errors="ignore")

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("//", "#", "/*", "*", "digraph", "graph", "strict", "subgraph", "}")):
            continue
        if line.startswith(("node ", "node[", "edge ", "edge[", "graph ", "graph[", "rankdir", "size", "bgcolor")):
            continue

        edge_match = EDGE_RE.match(line)
        if edge_match:
            src, dst, attr_str = edge_match.group(1), edge_match.group(2), edge_match.group(3) or ""
            attrs = dict(ATTR_RE.findall(attr_str))
            G.add_edge(src, dst, **attrs)
            continue

        node_match = NODE_RE.match(line)
        if node_match:
            node_id, attr_str = node_match.group(1), node_match.group(2) or ""
            if node_id in ("{", "}"):
                continue
            attrs = dict(ATTR_RE.findall(attr_str))
            if node_id in G:
                G.nodes[node_id].update(attrs)
            else:
                G.add_node(node_id, **attrs)

    return G


def find_all_dot_files(vglc_root: Path) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(vglc_root.rglob("*.dot")):
        rel_parts = p.relative_to(vglc_root).parts
        game_name = rel_parts[0] if len(rel_parts) > 1 else p.parent.name
        grouped[game_name].append(p)
    return dict(grouped)


def audit_all_graphs(vglc_root: Path = VGLC_ROOT) -> None:
    grouped = find_all_dot_files(vglc_root)
    if not grouped:
        print("No .dot files found under:", vglc_root)
        return

    print(f"Found .dot graphs across {len(grouped)} game folder(s):\n")
    for game, files in grouped.items():
        print(f"=== {game} ({len(files)} .dot files) ===")
        for p in files[:5]:
            G = load_dot_as_digraph(p)
            sample_nodes = [f"{n}:{G.nodes[n].get('label', '')}" for n in list(G.nodes())[:4]]
            sample_edges = [f"{u}->{v}:{d.get('label', '')}" for u, v, d in list(G.edges(data=True))[:3]]
            print(
                f"  {p.name:<28} | nodes={G.number_of_nodes():<3} | edges={G.number_of_edges():<3} "
                f"| nodes_ex={sample_nodes} | edges_ex={sample_edges}"
            )
        if len(files) > 5:
            print(f"  ... ({len(files) - 5} more files)")
        print()


if __name__ == "__main__":
    audit_all_graphs()