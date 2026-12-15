import json
from pathlib import Path

DEFAULT_ROLES: dict[str, set[str]] = {
    "empty": {"-"},
    "solid": {"X", "S", "#", "B", "Q", "[", "]"},
    "hazard": {"E"},
    "climbable": set(),
    "collectible": set(),
    "walkable": set(),
}


def load_game_legend(vglc_root: Path, game_name: str) -> dict[str, list[str]]:
    """Load symbol -> tag list from a game's VGLC JSON legend."""
    game_root = vglc_root / game_name
    if not game_root.exists():
        return {}

    for json_path in sorted(game_root.rglob("*.json")):
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"[Skip bad JSON] {game_name} -> {json_path.name}: {exc}")
            continue

        if not isinstance(raw, dict):
            continue
        tiles_obj = raw.get("tiles", raw)
        if not isinstance(tiles_obj, dict):
            continue

        legend: dict[str, list[str]] = {}
        for sym, tags in tiles_obj.items():
            if len(str(sym)) == 1:
                if isinstance(tags, list):
                    legend[str(sym)] = [str(t).lower() for t in tags]
                elif isinstance(tags, str):
                    legend[str(sym)] = [tags.lower()]
        if legend:
            return legend

    return {}


def classify_symbols(legend: dict[str, list[str]]) -> dict[str, set[str]]:
    """Map tile symbols to structural roles using their JSON tag lists."""
    if not legend:
        return {k: set(v) for k, v in DEFAULT_ROLES.items()}

    roles: dict[str, set[str]] = {
        "empty": set(),
        "solid": set(),
        "hazard": set(),
        "climbable": set(),
        "collectible": set(),
        "walkable": set(),
    }

    for sym, tags in legend.items():
        joined = " ".join(tags)

        if "climbable" in tags or any(w in joined for w in ("ladder", "rope")):
            roles["climbable"].add(sym)
        elif any(w in tags for w in ("hazard", "damaging", "enemy")) or "explosive" in joined:
            roles["hazard"].add(sym)
        elif any(w in tags for w in ("collectable", "pickupable")) or any(
            w in joined for w in ("coin", "gold", "key", "health", "ammo", "weapon")
        ):
            roles["collectible"].add(sym)
        elif "empty" in tags or "out of bounds" in joined:
            roles["empty"].add(sym)
        elif any(
            w in joined
            for w in ("solid", "solidtop", "platform", "nondrivable", "ground", "wall", "pipe", "cannon", "locked")
        ):
            roles["solid"].add(sym)
        elif any(w in tags for w in ("walkable", "drivable")) or any(
            w in joined for w in ("floor", "road", "grass")
        ):
            roles["walkable"].add(sym)

    return roles