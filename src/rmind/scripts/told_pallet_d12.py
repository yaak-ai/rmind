"""Write `told_pallet.parquet` for simulated far-pickup jobs: the pallet pose the policy is told (rmind.data.d12 reads it in
place of `rtls/pallet_pose`).

    python -m rmind.scripts.told_pallet_d12 <job dir>...

A job whose `sim_job.json` has a `belief` and a `switch` (cradle far_missions.py --switch-m, copper_bridge.BridgeOracle) gets
the request's pose until the switch, the oracle's own belief, and from there the live pallet with a pp-like error: per part
(along and across the pallet's axis, its yaw) a Gaussian AR(1) series with the spread of pp's error at the truck's distance
from the pallet, and its correlation from one 0.2 s policy step to the next (fitted to the 63 closed-loop drives of
perception/reliability/pp_error/steps.csv, before the forks entered the pallet). Once the pallet has moved `MOVED_M` it keeps
the nearest band. The draw is seeded by the job's name. Other jobs are left alone.
"""

import json
import sys
import zlib
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

from rmind.data.d12 import (
    MCAP_FILE,
    PALLET_TOPIC,
    POSE_TOPIC,
    TOLD_PALLET_FILE,
    _read_topics,
)

# pp_error sd per distance band (m from the truck's roller point to the pallet's centre): along cm, across cm, yaw deg
BANDS: Final = (1.0, 2.0, 3.0, 5.0, 8.0, np.inf)
SD: Final = np.array([(0.8, 1.2, 0.5), (1.3, 1.8, 1.2), (3.1, 2.9, 2.6), (3.0, 3.7, 2.3), (3.6, 2.8, 1.6), (3.8, 2.7, 1.6)])
SD_UNITS: Final = np.array([0.01, 0.01, np.pi / 180])
LAG_STEP: Final = np.array([0.87, 0.87, 0.98])     # correlation over one 0.2 s step
STEP_S: Final = 0.2
MOVED_M: Final = 0.3
TAG_M: Final = 0.5                                  # rtls/pallet_pose is the tag, 0.5 m along the pallet's x axis


def told(job: Path) -> pl.DataFrame | None:  # ruff: ignore[too-many-locals]
    meta = json.loads((job / "sim_job.json").read_text())
    belief, switch = meta.get("belief"), meta.get("switch")
    if not belief:
        return None
    fields = {"log_time": pl.Datetime("ns"), "x_m": pl.Float32(), "y_m": pl.Float32(), "heading_deg": pl.Float32()}
    topics = _read_topics(job / MCAP_FILE, {POSE_TOPIC: dict(fields), PALLET_TOPIC: dict(fields)})
    pallet = topics[PALLET_TOPIC].sort("log_time")
    ego = topics[POSE_TOPIC].sort("log_time")
    pallet = pallet.join_asof(ego.rename({"x_m": "ego_x", "y_m": "ego_y", "heading_deg": "ego_h"}), on="log_time", strategy="nearest")
    ns = pallet["log_time"].dt.epoch("ns").to_numpy()
    t = (ns - meta["clock_offset_ns"] - meta["start_ns"]) / 1e9
    yaw = np.radians(pallet["heading_deg"].to_numpy().astype(np.float64))
    axis = np.stack([np.cos(yaw), np.sin(yaw)], 1)
    centre = pallet.select("x_m", "y_m").to_numpy().astype(np.float64) - TAG_M * axis
    distance = np.hypot(*(centre - pallet.select("ego_x", "ego_y").to_numpy()).T)
    moved = np.maximum.accumulate(np.hypot(*(centre - centre[0]).T)) > MOVED_M
    band = np.where(moved, 0, np.searchsorted(BANDS, distance))
    rng = np.random.default_rng(zlib.crc32(job.name.encode()))
    dt = np.diff(t, prepend=t[0])
    rho = LAG_STEP[None] ** (dt[:, None] / STEP_S)
    error = np.empty((len(t), 3))
    unit = rng.standard_normal(3)
    for i in range(len(t)):
        unit = rho[i] * unit + np.sqrt(1 - rho[i] ** 2) * rng.standard_normal(3)
        error[i] = unit * SD[band[i]] * SD_UNITS
    out = centre + error[:, :1] * axis + error[:, 1:2] * np.stack([-axis[:, 1], axis[:, 0]], 1)
    out_yaw = yaw + error[:, 2]
    before = t < switch["t"] if switch else np.ones(len(t), bool)
    out[before] = belief["pallet"][:2]
    out_yaw[before] = belief["pallet"][2]
    tag = out + TAG_M * np.stack([np.cos(out_yaw), np.sin(out_yaw)], 1)
    return pl.DataFrame(
        {"log_time": pallet["log_time"], "x_m": tag[:, 0], "y_m": tag[:, 1],
         "heading_deg": (np.degrees(out_yaw) + 180) % 360 - 180},
        schema={"log_time": pl.Datetime("ns"), "x_m": pl.Float32, "y_m": pl.Float32, "heading_deg": pl.Float32},
    )


def main(jobs: list[str]) -> None:
    for job in map(Path, jobs):
        table = told(job)
        if table is not None:
            table.write_parquet(job / TOLD_PALLET_FILE)
        sys.stdout.write(f"{job.name}: {'told' if table is not None else 'no belief'}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
