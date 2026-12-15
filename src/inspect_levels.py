from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VGLC_ROOT = PROJECT_ROOT / "data" / "TheVGLC"
def load_grid(txt_path: Path) -> np.ndarray:
    raw_lines = [line.rstrip("\r\n") for line in txt_path.read_text(encoding="utf-8").splitlines()]
    non_empty = [line for line in raw_lines if line.strip() != ""]
    if not non_empty:
        return np.empty((0, 0), dtype="<U1")
    width = max(len(line) for line in non_empty)
    height = len(non_empty)

    grid = np.full((height, width), "-", dtype="<U1")
    for r, line in enumerate(non_empty):
        for c, ch in enumerate(line):
            grid[r, c] = ch
    return grid


def summarize_game(vglc_dir: Path, game_name: str) -> pd.DataFrame:
    game_path = vglc_dir / game_name / "Processed"
    if not game_path.exists():
        game_path = vglc_dir / game_name
    records = []
    for file_path in sorted(game_path.glob("*.txt")):
        grid = load_grid(file_path)
        h, w = grid.shape
        values, counts = np.unique(grid, return_counts=True)
        top_chars = ", ".join(
            f"{ch}:{cnt}" for ch, cnt in sorted(zip(values, counts), key=lambda x: -x[1])[:4]
        )
        records.append({
            "game": game_name,
            "level": file_path.stem,
            "height_H": h,
            "width_W": w,
            "total_tiles": h * w,
            "top_tiles": top_chars,
        })
    return pd.DataFrame(records)


if __name__ == "__main__":
    root = VGLC_ROOT
    df_mario = summarize_game(root, "Super Mario Bros")
    df_lode = summarize_game(root, "Lode Runner")
    summary = pd.concat([df_mario, df_lode], ignore_index=True)

    print(summary.head(15).to_string(index=False))
    print("\nTotal levels loaded:", len(summary))