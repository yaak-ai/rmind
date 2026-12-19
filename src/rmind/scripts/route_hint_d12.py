"""Write the training side's route hint (`rmind.data.d12.ROUTE_HINT`) of jobs as `route_hint.parquet` beside them, for the parity
check against the evaluator's planner (far_train/ROUTE_HINT_SPEC.md); prints per job the legs and the share of rows with a next
reversal.

    python -m rmind.scripts.route_hint_d12 <job dir>...
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

from rmind.data.d12 import ROUTE_HINT, row_table

CAMERAS = ("cam_fork", "cam_left_forward", "cam_right_forward")


def main(jobs: list[str]) -> None:
    for job in map(Path, jobs):
        table = row_table(job, cameras=CAMERAS, reference="cam_fork", traction_source="command", max_skew_s=1.0, include_route_hint=True)
        hint = np.stack(table[ROUTE_HINT].to_list())
        pl.DataFrame({"log_time": table["log_time"]} | {k: hint[:, i] for i, k in enumerate(("fwd", "lat", "cos", "sin", "shown", "leg"))}).write_parquet(
            job / "route_hint.parquet")
        legs = 1 + int((np.diff(hint[:, 5]) != 0).sum())
        sys.stdout.write(f"{job.name}: {legs} legs, first leg {'forks first' if hint[0, 5] > 0 else 'drive end first'}, "
                         f"next reversal shown in {hint[:, 4].mean():.2f} of {len(hint)} rows; row 0 {hint[0].round(2).tolist()}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
