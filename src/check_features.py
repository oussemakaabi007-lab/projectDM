import numpy as np
import pandas as pd

from features import extract_grid_windows
from inspect_levels import load_grid, VGLC_ROOT, summarize_game
from legend import classify_symbols, load_game_legend


def inspect_game_features(game_name: str, max_levels: int = 2) -> pd.DataFrame:
    summary_df = summarize_game(VGLC_ROOT, game_name)
    if summary_df.empty:
        print(f"No levels found for {game_name} under {VGLC_ROOT}")
        return pd.DataFrame()

    game_path = VGLC_ROOT / game_name / "Processed"
    if not game_path.exists():
        game_path = VGLC_ROOT / game_name

    rows: list[dict] = []
    categories = classify_symbols(load_game_legend(VGLC_ROOT, game_name))
    for txt_file in sorted(game_path.glob("*.txt"))[:max_levels]:
        grid = load_grid(txt_file)
        rows.extend(extract_grid_windows(grid, game=game_name, level_id=txt_file.stem, categories=categories))

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df_mario = inspect_game_features("Super Mario Bros", max_levels=2)
    df_lode = inspect_game_features("Lode Runner", max_levels=2)
    df = pd.concat([d for d in (df_mario, df_lode) if not d.empty], ignore_index=True)

    feature_cols = [
        "empty_ratio",
        "solid_ratio",
        "hazard_ratio",
        "vertical_balance",
        "height_std",
    ]
    display_cols = ["game", "level", "x_start"] + feature_cols

    print(df[display_cols].head(15).to_string(index=False))
    print("\nMissing values per feature:", df[feature_cols].isna().sum().to_dict())
    print("\nFeature averages by game:")
    print(df.groupby("game")[feature_cols].mean().round(3).to_string())