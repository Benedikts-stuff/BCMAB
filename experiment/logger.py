"""Per-round log records of a bandit run and their CSV representation."""
import os
from typing import Dict, List, Union

import pandas as pd

#: Column order and dtypes of every experiment log CSV.
LOG_DTYPES: Dict[str, str] = {
    "algorithm": "string",
    "round": "int64",
    "reward": "float64",
    "cumulative_regret": "float64",
    "normalized_used_budget": "float64",
    "run_index": "int64",
    "seed": "int64",
}


class Logger:
    """Collects one record per round and writes them as CSV rows with the :data:`LOG_DTYPES` schema."""

    def __init__(self, filename: Union[str, os.PathLike] = "experiment_logs.csv"):
        self.filename = filename
        self.logs: List[dict] = []

    def log(self, algo_name: str, round_num: int, reward: float, regret: float,
            normalized_used_budget: float, run_index: int, seed: int) -> None:
        self.logs.append({
            "algorithm": algo_name,
            "round": round_num,
            "reward": reward,
            "cumulative_regret": regret,
            "normalized_used_budget": normalized_used_budget,
            "run_index": run_index,
            "seed": seed,
        })

    def to_frame(self) -> pd.DataFrame:
        """All collected records as a DataFrame with the log schema."""
        return pd.DataFrame(self.logs, columns=list(LOG_DTYPES)).astype(LOG_DTYPES)

    def save_to_csv(self) -> None:
        """Append the collected records to ``filename`` (with header if the file is new) and clear them."""
        if not self.logs:
            return
        append_to_csv(self.to_frame(), self.filename)
        self.logs = []


def append_to_csv(df: pd.DataFrame, filename: Union[str, os.PathLike]) -> None:
    """Append ``df`` to ``filename``; the header is written only when the file does not exist yet."""
    df.to_csv(filename, index=False, mode='a', header=not os.path.isfile(filename))
