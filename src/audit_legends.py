import json
from pathlib import Path

from inspect_levels import VGLC_ROOT
from legend import classify_symbols, load_game_legend


def audit_all_legends(vglc_root: Path) -> None:
    if not vglc_root.exists():
        print("VGLC root not found:", vglc_root)
        return

    game_dirs = sorted(p for p in vglc_root.iterdir() if p.is_dir())
    for gdir in game_dirs:
        legend = load_game_legend(vglc_root, gdir.name)
        if not legend:
            continue

        roles = classify_symbols(legend)
        assigned = set().union(*roles.values())
        unmapped = {sym: tags for sym, tags in legend.items() if sym not in assigned}

        print(f"=== {gdir.name} ({len(legend)} symbols) ===")
        for role, syms in roles.items():
            if syms:
                print(f"  {role}: {sorted(syms)}")
        if unmapped:
            print(f"  [UNMAPPED]: {unmapped}")
        print()


if __name__ == "__main__":
    audit_all_legends(VGLC_ROOT)