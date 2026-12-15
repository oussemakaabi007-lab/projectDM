from pathlib import Path
import numpy as np
import pandas as pd

SOLID_TILES = {"X", "S", "#", "B", "Q", "L", "|", "[", "]"}
HAZARD_TILES = {"E", "g", "k", "*"}
EMPTY_TILES = {"-", "."}



def extract_grid_windows(
    grid: np.ndarray,
    game: str,
    level_id: str,
    categories: dict[str, set[str]],
    window_width: int = 16,
    stride: int = 8,
) -> list[dict]:
    height, width = grid.shape
    if height == 0 or width == 0:
        return []

    empty_set = categories.get("empty", {"-"})
    solid_set = categories.get("solid", set())
    hazard_set = categories.get("hazard", set())
    climb_set = categories.get("climbable", set())

    eff_w = min(window_width, width)
    max_start = max(1, width - eff_w + 1)
    starts = list(range(0, max_start, stride)) or [0]

    empty_mask = np.isin(grid, list(empty_set))
    solid_mask = np.isin(grid, list(solid_set))
    hazard_mask = np.isin(grid, list(hazard_set))
    climb_mask = np.isin(grid, list(climb_set))

    mid_y = max(1, height // 2)
    records: list[dict] = []

    for x0 in starts:
        x1 = min(width, x0 + eff_w)
        w_emp = empty_mask[:, x0:x1]
        w_sol = solid_mask[:, x0:x1]
        w_haz = hazard_mask[:, x0:x1]
        w_clm = climb_mask[:, x0:x1]
        w_sub = grid[:, x0:x1]

        total_cells = max(1, w_sub.size)
        top_sol = float(w_sol[:mid_y, :].sum())
        bot_sol = float(w_sol[mid_y:, :].sum())
        sol_total = top_sol + bot_sol

        col_sol_norm = w_sol.sum(axis=0) / max(1, height)

        records.append({
            "game": game,
            "level": level_id,
            "x_start": x0,
            "x_end": x1,
            "window_w": x1 - x0,
            "empty_ratio": float(w_emp.sum()) / total_cells,
            "solid_ratio": float(w_sol.sum()) / total_cells,
            "hazard_ratio": float(w_haz.sum()) / total_cells,
            "climb_ratio": float(w_clm.sum()) / total_cells,
            "vertical_balance": (bot_sol - top_sol) / sol_total if sol_total > 0 else 0.0,
            "height_std": float(np.std(col_sol_norm)),
        })

    return records