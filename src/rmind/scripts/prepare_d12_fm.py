"""Audit the D12 split and fit action statistics using training jobs only."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from rmind.data.d12 import (
    HALL_DISTANCES,
    MCAP_FILE,
    RAW_HZ,
    D12EpisodeWindower,
    D12RowTableBuilder,
    DuckDBStage,
    simulated_mast,
    truck_look,
)
from rmind.scripts.d12_fm_config import configure_cameras, dataset_overrides

ACTION_ORDER = ["traction", "steering", "fork1"]
MAX_LOST_PICTURES = 2  # per simulated job; one shifts the actions after it by 0.1 s


def lost_pictures(job: Path, rows: pl.DataFrame, camera: str) -> int:
    """How many pictures the simulator dropped: `frame_idx` counts those that exist, so a
    lost one shows only as time (`log_time`) that the frames do not account for."""
    repeat = json.loads((job / "sim_job.json").read_text()).get("frame_repeat", 1)
    span = rows.select(
        pl.col("log_time", f"{camera}/frame_idx").last()
        - pl.col("log_time", f"{camera}/frame_idx").first()
    )
    time, frames = span.row(0)
    return round((time.total_seconds() * RAW_HZ - frames) / repeat)


def inspect_job(  # ruff: ignore[too-many-arguments]
    job: Path,
    *,
    split: str,
    builder: D12RowTableBuilder,
    positioner: DuckDBStage,
    windower: D12EpisodeWindower,
    cameras: tuple[str, ...],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None]:
    """One job's audit entry, raw actions and, where read, distances to the hall.

    Raises:
        ValueError: if its actions or images are unusable.
    """
    rows = builder(job_dir=job)
    samples = windower(frames=positioner(row_table=rows))
    actions = rows.select(ACTION_ORDER).to_numpy()
    if not np.isfinite(actions).all():  # a null reads as NaN
        msg = f"null or nonfinite actions in {job}"
        raise ValueError(msg)
    if (job / "sim_job.json").is_file():
        lost = lost_pictures(job, rows, cameras[0])
        if lost > MAX_LOST_PICTURES:
            msg = f"{job} lost {lost} pictures, at most {MAX_LOST_PICTURES} are allowed"
            raise ValueError(msg)
    for camera in cameras:
        directory = job / camera / "frames/256x144"
        indices = np.unique(samples[f"{camera}/frame_idx"].to_numpy())
        missing = {f"{index:06d}.jpg" for index in indices} - {
            path.name for path in directory.iterdir()
        }
        if missing:
            msg = f"missing images in {directory}: {sorted(missing)[:5]}"
            raise ValueError(msg)
    heights = np.stack(rows["fork_height"].to_list())
    audit = {
        "job": job.name,
        "split": split,
        "frames": len(rows),
        "windows": len(samples),
        "valid_height_frames": int(heights[:, 2].sum()),
        "height_fraction": float(heights[:, 2].mean()),
        "action_shape": list(samples["traction"].to_numpy().shape[1:]),
        "mcap_bytes": (job / MCAP_FILE).stat().st_size,
    }
    hall = np.stack(rows[HALL_DISTANCES].to_list()) if HALL_DISTANCES in rows else None
    return audit, actions, hall


def declared_mast_range(meta: Path) -> dict[str, tuple[float, float]]:
    """Field of `Mast` -> bounds, for a set whose episodes vary the mast on purpose."""
    return json.loads(meta.read_text(encoding="utf-8")).get("mast_range", {}) if meta.is_file() else {}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument(
        "--camera-layout", choices=("forward", "backward", "fork"), default="forward"
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--datamodule",
        help="e.g. palletjack/d12_fm_sim (simulated jobs; default: the layout's real one)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="jobs inspected at once (processes; parsing an mcap holds the GIL)",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "config",
        help="rendered Hydra configuration (default: the repository's)",
    )
    parser.add_argument(
        "--table-cache", type=Path, help="reuse the jobs' row tables from here"
    )
    parser.add_argument("overrides", nargs="*")
    arguments = parser.parse_args(argv)
    arguments.output.mkdir(parents=True, exist_ok=True)
    config_dir = arguments.config_dir.resolve()
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="train",
            overrides=[
                "experiment=palletjack/patch_policy/d12_fm",
                f"action_horizon={arguments.horizon}",
                "action_mean=[0,0,0]",
                "action_std=[1,1,1]",
                *dataset_overrides(arguments.camera_layout),
                *(
                    [f"datamodule={arguments.datamodule}"]
                    if arguments.datamodule
                    else []
                ),
                *arguments.overrides,
            ],
        )
    configure_cameras(config, arguments.camera_layout)
    if arguments.data_root:
        config.paths.d12 = str(arguments.data_root.resolve())
    if arguments.table_cache:
        OmegaConf.update(
            config, "table_cache", str(arguments.table_cache.resolve()), force_add=True
        )
    splits = {}
    for split in ("train", "val"):
        dataset = config.datamodule[split].dataset
        splits[split] = [Path(path) for path in dataset.samples.inputs.job_dir]
    if set(splits["train"]) & set(splits["val"]):
        msg = "training and validation jobs overlap"
        raise ValueError(msg)
    looks = {truck_look(job) for jobs in splits.values() for job in jobs}
    if len(looks) > 1:
        msg = f"the jobs' images differ in how the truck looks: {sorted(looks)}"
        raise ValueError(msg)
    masts = {simulated_mast(job) for jobs in splits.values() for job in jobs} - {None}
    mast_range = declared_mast_range(Path(config.paths.d12).parent / "meta.json")
    if mast_range:
        masts = {
            mast
            for mast in masts
            if not all(
                low <= getattr(mast, name) <= high
                for name, (low, high) in mast_range.items()
            )
        }
    if len(masts) > (0 if mast_range else 1):
        msg = f"the jobs' masts differ, or leave the declared {mast_range}: {masts}"
        raise ValueError(msg)
    manifest: dict[str, Any] = {
        "action_order": ACTION_ORDER,
        "truck_look": looks.pop(),
        "mast": mast_range or (masts.pop()._asdict() if masts else None),
        "jobs": [],
    }
    train_actions, train_hall = [], []
    for split, jobs in splits.items():
        stages = config.datamodule[split].dataset.samples.pipeline.functions
        builder, positioner, windower = (
            instantiate(stage.func) for stage in stages[:3]
        )

        inspect = partial(
            inspect_job,
            split=split,
            builder=builder,
            positioner=positioner,
            windower=windower,
            cameras=tuple(config.cameras),
        )
        with ProcessPoolExecutor(
            arguments.workers, mp_context=get_context("forkserver")
        ) as pool:
            for audit, actions, hall in pool.map(inspect, jobs):
                manifest["jobs"].append(audit)
                if split == "train":
                    train_actions.append(actions)
                    if hall is not None:
                        train_hall.append(hall)
                sys.stdout.write(json.dumps(audit) + "\n")
    actions = np.concatenate(train_actions).astype(np.float64)
    statistics = {
        "action_mean": actions.mean(axis=0).tolist(),
        "action_std": actions.std(axis=0).clip(1e-3).tolist(),
    }
    if train_hall:
        hall = np.concatenate(train_hall).astype(np.float64)
        statistics |= {
            "hall_distances_mean": hall.mean(axis=0).tolist(),
            "hall_distances_std": hall.std(axis=0).clip(1e-3).tolist(),
        }
    manifest.update(statistics)
    manifest["action_horizon"] = arguments.horizon
    manifest["camera_layout"] = arguments.camera_layout
    manifest["cameras"] = list(config.cameras)
    manifest["data_root"] = str(config.paths.d12)
    if arguments.datamodule:
        manifest["datamodule"] = arguments.datamodule
    manifest["action_hz"] = 30
    manifest["observation_hz"] = 5
    (arguments.output / "audit.json").write_text(json.dumps(manifest, indent=2) + "\n")
    OmegaConf.save(OmegaConf.create(statistics), arguments.output / "action_stats.yaml")
    sys.stdout.write(json.dumps(statistics) + "\n")


if __name__ == "__main__":
    main()
